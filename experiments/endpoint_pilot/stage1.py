"""Pre-GPU verification and empirical sampling-budget audit; writes evidence."""
from __future__ import annotations
import argparse, copy, json, random, tempfile, time, traceback
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import torch
import dgl
import negsc, negat, data as baseline_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sparse_adj import SparseAdjacency
from .core import (ROOT,baseline_hashes,build_graph,endpoint_ids,Sampler,DetachedPairMeanModel,
                   new_model,prepare_data,pair_groups,evaluate,Readout,state_hash,write_json,sha_file,
                   source_sha_file,baseline_source_hashes,SOURCE_FINGERPRINT_FORMAT,CoverageAudit)

PROTOCOL=Path(__file__).with_name('protocol.json')

def fixture(raw):
    df=raw.head(600).copy().reset_index(drop=True);n=len(df)
    df['IPV4_SRC_ADDR']=[f'10.0.0.{i%4+1}' for i in range(n)]
    df['L4_SRC_PORT']=[1000+i%3 for i in range(n)]
    df['IPV4_DST_ADDR']=[f'10.1.0.{i%5+1}' for i in range(n)]
    df['L4_DST_PORT']=[80 if i%2 else 443 for i in range(n)]
    df['Attack']=[['Benign','DDoS','DoS','Reconnaissance','Theft'][i%5] for i in range(n)]
    df['Label']=(df.Attack!='Benign').astype(int)
    return df

def graph_fixture(counts=(1,1)):
    # Two eligible centers, each with three neighbors; optional multiplicities.
    source=[];dest=[]
    for center,neighbors in [('a',['b','c','d']),('e',['f','g','h'])]:
        for j,nb in enumerate(neighbors):
            n=counts[j] if j<2 else 1
            source += [center]*n;dest += [nb]*n
    rng=np.random.default_rng(7);n=len(source)
    return build_graph(source,dest,rng.normal(size=(n,39)),np.arange(n)%2,np.arange(n))

def mapped_subgraphs(fg):
    pos={name:i for i,name in enumerate(fg.nodes)}
    return [[pos['b'],pos['c'],pos['a']],[pos['f'],pos['g'],pos['e']]]

def audit_budget(csv,config):
    cols=['IPV4_SRC_ADDR','L4_SRC_PORT','IPV4_DST_ADDR','L4_DST_PORT','Attack']
    raw=pd.read_csv(csv,usecols=cols)
    labels=LabelEncoder().fit_transform(raw.Attack)
    train,_=train_test_split(np.arange(len(raw)),test_size=.3,random_state=123,stratify=labels)
    result={}
    for topology in ['native','random_dst']:
        src,dst=endpoint_ids(raw,topology,config['topology_seed']);chunks=[]
        for j in range(config['chunks']):
            ids=train[j*config['g_len']:(j+1)*config['g_len']]
            fg=build_graph(src[ids],dst[ids],np.zeros((len(ids),39),dtype=np.float32),labels[ids],ids)
            sm=Sampler(fg.graph,seed=90210+j)
            expected=config['default_node_draws']*len(sm.eligible)/sm.n
            # Exact default accepted-count distribution does not depend on
            # neighbor draws: count eligible IDs in 100 real uniform batches.
            mask=np.zeros(sm.n,dtype=bool);mask[sm.eligible]=True
            rng=np.random.default_rng(90210+j)
            counts=[int(mask[rng.integers(0,sm.n,size=config['default_node_draws'])].sum()) for _ in range(100)]
            sg,info=sm.sample('matched',accepted=config['matched_subgraphs'])
            chunks.append(dict(chunk=j,flows=len(ids),nodes=sm.n,eligible_centers=len(sm.eligible),
                expected_default_accepted=expected,simulated_default_100_batches=dict(mean=float(np.mean(counts)),min=min(counts),max=max(counts)),
                matched_accepted=info['accepted'],matched_unique_centers=info['unique_centers']))
        result[topology]=chunks
    return result

def run(csv,out,include_budget=True):
    start=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    before=baseline_hashes();protocol=json.loads(PROTOCOL.read_text());torch.set_num_threads(1);negsc.DEVICE=torch.device('cpu')
    results=[]
    def check(name,fn):
        t=time.perf_counter()
        try:
            detail=fn();results.append(dict(name=name,passed=True,seconds=time.perf_counter()-t,detail=detail))
            print('[PASS]',name,flush=True)
        except Exception:
            results.append(dict(name=name,passed=False,seconds=time.perf_counter()-t,error=traceback.format_exc()))
            print('[FAIL]',name,results[-1]['error'],flush=True)
    df=fixture(pd.read_csv(csv,nrows=600))
    with tempfile.TemporaryDirectory(prefix='negsc_stage1_') as temp:
        sample=Path(temp)/'fixture.csv';df.to_csv(sample,index=False)
        prepared=prepare_data(sample)

        def endpoint_parity():
            random.seed(42);native=baseline_data.build_ip_port_ids(df)
            a,b=endpoint_ids(df,'random_dst',42)
            assert np.array_equal(a,native.IPV4_SRC_ADDR) and np.array_equal(b,native.IPV4_DST_ADDR)
            return {'rows':len(df),'independent_topology_rng':True}
        check('random_dst_matches_baseline_endpoint_ids',endpoint_parity)

        def preprocessing():
            random.seed(42);base=baseline_data.build_ip_port_ids(df);base,le=baseline_data.encode_labels(base)
            a,b,ya,yb=baseline_data.split_data(base)
            te=baseline_data.fit_target_encoder(a,ya)
            a=baseline_data.transform_with_encoder(a,te);a,scaler,cols=baseline_data.fit_scale_and_build_feature_vector(a)
            b=baseline_data.scale_and_build_feature_vector(baseline_data.transform_with_encoder(b,te),scaler,cols)
            assert cols==prepared['feature_columns'] and len(cols)==39 and 'row_id' not in cols
            assert np.array_equal(a.index,prepared['train_ids']) and np.array_equal(b.index,prepared['test_ids'])
            assert np.array_equal(np.asarray(a.h.tolist(),dtype=np.float32),prepared['x_train'])
            assert np.array_equal(np.asarray(b.h.tolist(),dtype=np.float32),prepared['x_test'])
            return {'baseline_target_encoder_y_train_preserved':True,'feature_order_and_split_exact':True}
        check('baseline_target_encoding_scaling_and_split_exact',preprocessing)

        def mapping():
            src=np.array(['a','a','b','z']);dst=np.array(['b','b','a','z']);rows=np.array([91,7,800,33]);y=np.array([0,1,2,3]);x=np.arange(156).reshape(4,39)
            fg=build_graph(src,dst,x,y,rows);g=fg.graph
            frame=pd.DataFrame({'s':src,'d':dst,'row_id':rows,'label':y,'h':x.tolist()})
            old=nx.from_pandas_edgelist(frame,'s','d',['row_id','label','h'],create_using=nx.MultiGraph()).to_directed()
            want=Counter((a,b,int(v['row_id']),int(v['label']),tuple(v['h'])) for a,b,v in old.edges(data=True))
            u,v=g.edges();got=Counter((str(fg.nodes[a]),str(fg.nodes[b]),int(g.edata['row_id'][i]),int(g.edata['label'][i]),tuple(g.edata['h'][i].tolist())) for i,(a,b) in enumerate(zip(u.tolist(),v.tolist())))
            assert got==want and g.num_edges()==7
            assert np.array_equal(g.edata['row_id'][fg.original_eids],rows)
            assert np.array_equal(g.edata['row_id'][fg.reverse_eids],rows)
            assert fg.reverse_eids[-1]==fg.original_eids[-1]
            return {'original_flows':4,'graph_arcs':7,'self_loop_single_arc':True,'opposite_observed_directions_keep_distinct_rows':True}
        check('networkx_multigraph_row_direction_self_loop_mapping',mapping)

        def grouping():
            groups=pair_groups(np.array(['a','a','b','c']),np.array(['b','b','a','d']),np.array([0,1,0,1]))
            assert groups['single'].tolist()==[False,False,False,True]
            assert groups['conflict'].tolist()==[True,True,True,False]
            p=np.array([[5,0],[0,5],[5,0],[0,5]],dtype=np.float32)
            met=evaluate(np.array([0,1,0,1]),p,p+1,['Benign','Attack'],groups)
            assert met['overall']['support']==4 and met['overall']['accuracy']==1 and met['overall']['benign_fpr']==0
            assert met['conflict']['support']==3 and met['single']['support']==1
            assert met['reverse_direction_logit_delta']['max']==1
            return {'row_level_support':4,'conflict_is_subset_of_repeated':True}
        check('flow_only_metrics_grouping_and_reverse_delta',grouping)

        def sampler_validity():
            fg=graph_fixture();s=Sampler(fg.graph,13);sg,info=s.sample('matched',64)
            assert len(sg)==64 and all(len(set(x))==3 for x in sg)
            assert all(x[-1] in s.eligible for x in sg)
            # Original safe-domain candidate list: compare accepted centers.
            draws=[int(s.eligible[0]),1,int(s.eligible[1]),2,1]
            random.seed(11)
            old=negsc.sub_sam(torch.tensor(draws),{i:set(n) for i,n in enumerate(s.adj)},3)
            new=s.from_draws(draws)
            assert [x[-1] for x in old]==[x[-1] for x in new]
            # New sampler handles all eligible candidates, unlike old boundary write.
            all_valid=s.from_draws(s.eligible)
            assert len(all_valid)==len(s.eligible)
            centers=s.rng.choice(s.eligible,size=10000,replace=True)
            freq=np.array([(centers==c).mean() for c in s.eligible])
            assert np.max(np.abs(freq-1/len(s.eligible)))<.03
            return {'matched_accepted':64,'eligible_centers':len(s.eligible),'with_replacement':True,'conditional_uniformity_checked':True}
        check('sampler_budget_distribution_and_boundary_safety',sampler_validity)

        def no_centers():
            g=build_graph(['a'],['b'],np.zeros((1,39)),[0],[1]).graph
            try:Sampler(g).sample('matched')
            except RuntimeError:return {'empty_eligibility_rejected':True}
            raise AssertionError('Empty eligibility was silently accepted')
        check('no_eligible_center_fails_explicitly',no_centers)

        def legacy_equivalence():
            errors=[]
            for counts in [(1,1),(2,2),(1,2)]:
                fg=graph_fixture(counts);g=fg.graph;sg=mapped_subgraphs(fg)
                torch.manual_seed(12);z=torch.randn(g.num_nodes(),39);zg=torch.randn_like(z)
                old=negsc.Model(negat.GAT(39,39,39,3),negat.GAT(39,39,39,3));new=new_model(3,'cpu')
                torch.manual_seed(17);a,b=old._edge_features(g,g,sg,z,zg)
                torch.manual_seed(17);c,d=new._edge_features(g,g,sg,z,zg)
                assert a.shape==c.shape and torch.allclose(a,c,atol=1e-6) and torch.allclose(b,d,atol=1e-6)
                errors.append(float((a-c).abs().max()))
            return {'multiplicities':[[1,1],[2,2],[1,2]],'maximum_error':max(errors)}
        check('detached_pair_mean_matches_legacy_valid_multiplicities',legacy_equivalence)

        def ragged():
            fg=graph_fixture((3,4));g=fg.graph;sg=mapped_subgraphs(fg);m=new_model(1,'cpu');z=torch.randn(g.num_nodes(),39)
            a,b=m._edge_features(g,g,sg,z,z)
            assert a.shape==(2,2,39) and not a.requires_grad and not b.requires_grad
            return {'mixed_multiplicity':[3,4],'shape':list(a.shape),'still_detached':True}
        check('arbitrary_parallel_multiplicity_safe_and_detached',ragged)

        def gradients():
            fg=graph_fixture((1,2));g=fg.graph;sg=mapped_subgraphs(fg);model=new_model(17,'cpu');z,zg,eg,gg=model(g,torch.ones(g.num_nodes(),39),g.edata['h'])
            losses=[];original=negsc.b_xent
            def capture(a,b):
                loss=original(a,b);losses.append(loss);return loss
            try:
                negsc.b_xent=capture;loss=model.loss(z,zg,SparseAdjacency.from_dgl(g),sg,eg,gg)
            finally:negsc.b_xent=original
            params=list(model.parameters());edge=torch.autograd.grad(losses[2],params,allow_unused=True,retain_graph=True)
            whole=torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True)
            topo=torch.autograd.grad(.5*losses[1],params,allow_unused=True,retain_graph=True)
            assert all(x is None for x in edge)
            assert all((a is None and b is None) or (a is not None and b is not None and torch.allclose(a,b,atol=1e-6)) for a,b in zip(whole,topo))
            assert torch.isfinite(loss)
            loss.backward() # no retained graph needed by the isolated runner
            return {'edge_term_parameter_tensors_with_grad':0,'total_gradient_equals_half_topology':True,'finite_backward':True}
        check('existing_edge_gradient_behavior_preserved',gradients)

        def frozen_heads():
            fg=graph_fixture((3,4));g=fg.graph;m=new_model(1,'cpu');before_hash=state_hash(m.encoder.state_dict())
            with torch.no_grad():h=m.embed(g,torch.ones(g.num_nodes(),39),g.edata['h']).detach()
            u,v=g.edges();pair=torch.cat([h[u],h[v]],1);x=g.edata['h'];y=g.edata['label']
            for kind in ['linear_pair','mlp_pair','mlp_pair_flow']:
                torch.manual_seed(31);head=Readout(kind,2);opt=torch.optim.Adam(head.parameters(),lr=.001)
                for _ in range(2):opt.zero_grad();loss=torch.nn.functional.cross_entropy(head(pair,x),y);loss.backward();opt.step()
            assert before_hash==state_hash(m.encoder.state_dict()) and all(p.grad is None for p in m.encoder.parameters())
            n=new_model(1,'cpu');assert state_hash(n.encoder.state_dict())==before_hash
            p0=torch.cat([h[u[:2]],h[v[:2]]],1)
            assert torch.equal(p0[0],p0[1])
            return {'encoder_frozen_for_all_three_heads':True,'common_initial_encoder_hash':before_hash}
        check('zero_epoch_control_frozen_and_initialization_paired',frozen_heads)

        def relabeling():
            fg=graph_fixture((1,2));g=fg.graph;m=new_model(9,'cpu')
            perm=np.array([5,3,7,0,4,1,6,2]);u,v=g.edges();gp=dgl.graph((perm[u.numpy()],perm[v.numpy()]),num_nodes=8)
            with torch.no_grad():
                h=m.embed(g,torch.ones(8,39),g.edata['h'])
                hp=m.embed(gp,torch.ones(8,39),g.edata['h'])
            assert torch.allclose(h,hp[perm],atol=1e-6)
            return {'whole_shared_node_space_bijection_invariant':True}
        check('topology_preserving_relabeling_control',relabeling)

        def affine_readout_parity():
            fg=graph_fixture();g=fg.graph;torch.manual_seed(91);h=torch.randn(g.num_nodes(),39)
            old=negsc.MLPPredictor(39,5);head=Readout('linear_pair',5)
            head.net.load_state_dict(old.W.state_dict());u,v=g.edges()
            with torch.no_grad():
                a=old(g,h);b=head(torch.cat([h[u],h[v]],1),g.edata['h'])
            assert torch.equal(a,b)
            return {'same_weights_same_logits':True}
        check('experimental_linear_readout_matches_baseline',affine_readout_parity)

        def stage3_gate():
            from .pilot import validate_pilot_config
            for field,value in [('model_seed',2),('chunks',23),('steps_per_chunk',300)]:
                changed=copy.deepcopy(protocol);changed['pilot'][field]=value
                try:validate_pilot_config(changed)
                except AssertionError:continue
                raise AssertionError(f'Unauthorized pilot expansion accepted: {field}')
            return {'alternate_seed_full_chunk_run_and_300_epoch_run_rejected':True}
        check('stage3_and_pilot_expansion_rejected',stage3_gate)

        def integration():
            from .pilot import run_suite
            print('[STAGE 1 CPU FIXTURE] Synthetic integration scores below are not dataset pilot results.',flush=True)
            result=run_suite(sample,Path(temp)/'integration',cpu_smoke=True)
            assert 'NOT a GPU pilot' in result['stage'] and not result['stage3_started']
            assert result['train_flows']==420 and result['test_flows']==180
            untrained=[r for r in result['results'] if r['encoder_state']=='0_epochs' and r['head']!='mlp_flow_only']
            assert len(untrained)==6 and all(r['budget']['optimizer_steps']==0 for r in untrained)
            assert len(set(result['encoder_initial_hashes'].values()))==1
            for kind in ['linear_pair','mlp_pair','mlp_pair_flow']:
                heads=[r for r in result['results'] if r['head']==kind]
                assert len({r['training']['initial_head_sha256'] for r in heads})==1
                assert len({r['training']['minibatch_row_sequence_sha256'] for r in heads})==1
                assert all(r['metrics']['overall']['support']==180 for r in heads)
            budgets=result['trained_encoder_budgets']
            assert all(b['optimizer_steps']==2 for b in budgets.values())
            assert budgets['native_matched']['total_accepted_subgraphs']==8
            assert budgets['random_dst_matched']['total_accepted_subgraphs']==8
            for r in result['results']:
                if r['head'] in ['linear_pair','mlp_pair']:
                    assert r['metrics']['within_ordered_pair_logit_delta']['max']<1e-5
            from .review_results import review
            verified=review(Path(temp)/'integration',allow_smoke=True)
            assert verified['conditions_verified']==19 and verified['zero_epoch_node_dependent_controls']==6
            return {'cpu_fixture_only':True,'untrained_node_readouts':6,'total_result_rows':len(result['results']),
                'frozen_encoder_and_identical_head_batches_verified':True,'native_default_diagnostic_executed':True,
                'test_support_counts_original_flows_not_reverse_arcs':True,'copied_result_reviewer_tested':True,
                'resource_phases_recorded':len(result['resources']['phases'])}
        check('whole_pilot_cpu_fixture_integration',integration)

        def portable_fingerprints():
            a=Path(temp)/'lf.py';b=Path(temp)/'crlf.py'
            a.write_bytes(b'value=1\n# source\n');b.write_bytes(a.read_bytes().replace(b'\n',b'\r\n'))
            assert sha_file(a)!=sha_file(b) and source_sha_file(a)==source_sha_file(b)
            b.write_bytes(b.read_bytes()+b'value=2\r\n')
            assert source_sha_file(a)!=source_sha_file(b)
            return {'CRLF_LF_equivalent':True,'real_edits_detected':True,'dataset_hashing_byte_exact':True}
        check('cross_platform_source_fingerprints',portable_fingerprints)

        def coverage_audit():
            sampler=Sampler(graph_fixture().graph,seed=23);audit=CoverageAudit(sampler)
            for _ in range(30):
                sg,info=sampler.sample('matched',64);audit.update(sg)
                assert info['center_sampling_with_replacement'] and not info['neighbors_with_replacement']
            s=audit.summary()
            assert s['accepted_subgraphs']==1920 and s['optimizer_steps']==30
            assert s['unique_eligible_nodes']==2 and s['unique_eligible_nodes_sampled']==2
            assert s['unique_subgraphs']==s['possible_unique_subgraphs']==6
            first=mapped_subgraphs(graph_fixture())[0];again=first[:-1][::-1]+first[-1:]
            other=CoverageAudit(sampler);other.update([first,again]);assert other.summary()['unique_subgraphs']==1
            return s
        check('thirty_step_unique_subgraph_coverage',coverage_audit)

    budget=audit_budget(csv,protocol['pilot']) if include_budget else None
    if budget:
        def budget_guard():
            largest=max(c['expected_default_accepted'] for c in budget['native'])
            assert largest<=2*protocol['pilot']['matched_subgraphs'],'Native would be substantially capped; review matching rule before Stage 2'
            assert all(c['eligible_centers']>0 for t in budget.values() for c in t)
            return {'native_max_expected_default':largest,'matched':64,'native_default_diagnostic_required':True}
        check('actual_cache_budget_does_not_starve_native',budget_guard)
    after=baseline_hashes()
    check('baseline_source_hashes_unchanged',lambda: (_ for _ in ()).throw(AssertionError('Baseline changed')) if before!=after else {'files':len(before)})
    report=dict(stage='Stage 1',passed=all(r['passed'] for r in results),checks=results,
        passed_count=sum(r['passed'] for r in results),failed_count=sum(not r['passed'] for r in results),
        baseline_hashes=after,source_fingerprint_format=SOURCE_FINGERPRINT_FORMAT,canonical_baseline_hashes=baseline_source_hashes(),
        canonical_protocol_sha256=source_sha_file(PROTOCOL),
        canonical_experiment_code_hashes={p.name:source_sha_file(p) for p in Path(__file__).parent.glob('*.py')},protocol_sha256=sha_file(PROTOCOL),data_sha256=sha_file(csv),
        experiment_code_hashes={p.name:sha_file(p) for p in Path(__file__).parent.glob('*.py')},
        budget_audit=budget,wall_seconds=time.perf_counter()-start,stage3_authorized=False,
        environment={'torch':torch.__version__,'dgl':dgl.__version__,'device':'cpu'})
    write_json(out/'stage1_report.json',report)
    print(json.dumps({'passed':report['passed'],'passed_count':report['passed_count'],'failed_count':report['failed_count'],'report':str(out/'stage1_report.json')},indent=2),flush=True)
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',default='data_raw/sample_3pct.csv');ap.add_argument('--out',default='outputs/endpoint_stage1')
    args=ap.parse_args();r=run(args.data,args.out)
    if not r['passed']:raise SystemExit(1)

if __name__=='__main__':main()
