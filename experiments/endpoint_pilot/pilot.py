"""Only the authorized single-seed Stage 2 pilot; no Stage 3 scheduler.

python -m experiments.endpoint_pilot.pilot --stage1-report outputs/endpoint_stage1/stage1_report.json
"""
from __future__ import annotations
import argparse, copy, gc, hashlib, json, os, pickle, platform, subprocess, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import dgl
from sparse_adj import SparseAdjacency
from .core import (ROOT,HEADS,baseline_hashes,write_json,sha_file,state_hash,seed_all,Sampler,
                   new_model,prepare_data,graph_for,pair_groups,evaluate,Readout,summarize_budget,
                   source_sha_file,baseline_source_hashes,SOURCE_FINGERPRINT_FORMAT,CoverageAudit)
from .profile import Profile

PROTOCOL=Path(__file__).with_name('protocol.json')

def release(device):
    gc.collect()
    if torch.device(device).type=='cuda':torch.cuda.empty_cache()

def require_gpu():
    if not torch.cuda.is_available():raise RuntimeError('Stage 2 requires the LAB GPU. No silent CPU fallback. Run Stage 1 here; use the lab instructions.')
    device=torch.device('cuda:0');torch.cuda.set_device(device)
    g=dgl.graph(([0],[1]),num_nodes=2).to(device)
    source_features=torch.ones(2,1,device=device,requires_grad=True)
    g.ndata['x']=source_features
    g.update_all(dgl.function.copy_u('x','m'),dgl.function.sum('m','y'))
    assert g.ndata['y'][1].item()==1
    g.ndata['y'].sum().backward()
    assert source_features.grad.flatten().tolist()==[1.,0.]
    audit={'dgl_update_all_cuda_backward':True,'device':str(g.device),'source_grad':[1.,0.]}
    print('[CUDA PREFLIGHT] '+json.dumps(audit),flush=True)
    return device,audit

def stage1_gate(report_path,csv):
    report=json.loads(Path(report_path).read_text())
    assert report['passed'],'Stage 1 did not pass'
    assert report['source_fingerprint_format']==SOURCE_FINGERPRINT_FORMAT
    assert report['canonical_baseline_hashes']==baseline_source_hashes(),'Baseline source differs from audited source'
    assert report['canonical_protocol_sha256']==source_sha_file(PROTOCOL),'Protocol changed; rerun Stage 1'
    assert report['data_sha256']==sha_file(csv),'Dataset changed; rerun Stage 1'
    for name,digest in report['canonical_experiment_code_hashes'].items():
        assert source_sha_file(Path(__file__).parent/name)==digest,f'Experimental code changed: {name}; rerun Stage 1'
    return report

def validate_pilot_config(protocol):
    assert protocol['authorization']['stage3'] is False and protocol['authorization']['stage4'] is False
    cfg=protocol['pilot']
    assert cfg['model_seed']==1,'Only the approved single model seed is allowed'
    assert cfg['chunks']==2 and cfg['steps_per_chunk']==30 and cfg['g_len']==35000,'This entrypoint is capped at the approved 60-step pilot'
    assert cfg['head_steps']==500 and cfg['matched_subgraphs']==64 and cfg['default_node_draws']==20000
    return copy.deepcopy(cfg)

def embed_pairs(model,prepared,topology,split,device,out,prefix,profile):
    before=state_hash(model.encoder.state_dict())
    with profile.phase(f'{prefix}/embed_{split}'):
        fg=graph_for(prepared,topology,split);cpu=fg.graph
        g=cpu.to(device)
        with torch.no_grad():
            z=model.embed(g,torch.ones(g.num_nodes(),39,device=device),g.edata['h']).detach().cpu()
        u,v=cpu.edges();n=len(fg.row_ids);u=u[:n];v=v[:n]
        pairs=torch.cat([z[u],z[v]],1).detach()
        folder=out/'embeddings';folder.mkdir(exist_ok=True)
        torch.save({'node_embeddings':z,'flow_source_node':u,'flow_destination_node':v,'row_id':fg.row_ids,
            'encoder_hash':before,'node_name_sha256':hashlib.sha256('\n'.join(fg.nodes).encode()).hexdigest(),
            'frozen':True,'topology':topology,'split':split},folder/f'{prefix.replace("/","_")}_{split}.pt')
        assert len(pairs)==len(prepared[f'{split}_ids']) and not pairs.requires_grad
        del g,fg,cpu,z
    assert state_hash(model.encoder.state_dict())==before
    release(device)
    return pairs

def predict_batches(head,pairs,x,device,batch=8192,reverse=False):
    head.eval();out=[]
    with torch.no_grad():
        for start in range(0,len(x),batch):
            pair=pairs[start:start+batch].to(device);features=x[start:start+batch].to(device)
            if reverse:pair=torch.cat([pair[:,39:],pair[:,:39]],1)
            out.append(head(pair,features).cpu().numpy())
    return np.concatenate(out)

def fit_head(kind,pairs_train,pairs_test,prepared,device,out,name,cfg,profile):
    # Identical initialization for this head kind in both encoder states/topologies.
    seed_all(50000+cfg['model_seed']*100+HEADS.index(kind))
    head=Readout(kind,len(prepared['classes']),cfg['hidden']).to(device)
    initial=state_hash(head.state_dict())
    optimizer=torch.optim.Adam(head.parameters(),lr=cfg['head_lr'],weight_decay=cfg['head_weight_decay'])
    xtrain=torch.from_numpy(prepared['x_train']);xtest=torch.from_numpy(prepared['x_test']);y=torch.from_numpy(prepared['y_train'])
    # Same row minibatches across all heads, states and topologies.
    rng=np.random.default_rng(8000+cfg['model_seed']);batch_digest=hashlib.sha256();losses=[]
    folder=out/'readouts'/name;folder.mkdir(parents=True)
    with profile.phase(name+'/head_train'):
        for step in range(cfg['head_steps']):
            ids=rng.integers(0,len(y),size=cfg['head_batch'],dtype=np.int64);batch_digest.update(ids.tobytes());idx=torch.from_numpy(ids)
            head.train();optimizer.zero_grad(set_to_none=True)
            logits=head(pairs_train[idx].to(device),xtrain[idx].to(device))
            loss=nn.functional.cross_entropy(logits,y[idx].to(device))
            if not torch.isfinite(loss):raise RuntimeError('Non-finite readout loss')
            loss.backward();optimizer.step();losses.append(float(loss.detach().cpu()))
    with profile.phase(name+'/head_predict'):
        forward=predict_batches(head,pairs_test,xtest,device)
        reverse=predict_batches(head,pairs_test,xtest,device,reverse=True)
    torch.save(head.state_dict(),folder/'head.pt')
    np.savez_compressed(folder/'predictions.npz',row_id=prepared['test_ids'],y_true=prepared['y_test'],logits_original=forward,logits_reverse=reverse)
    info=dict(kind=kind,artifact_dir=folder.relative_to(out).as_posix(),parameters=sum(p.numel() for p in head.parameters()),head_optimizer_steps=cfg['head_steps'],
        initial_head_sha256=initial,minibatch_row_sequence_sha256=batch_digest.hexdigest(),loss_first=losses[0],loss_last=losses[-1],
        frozen_encoder=True,train_rows=len(y),test_rows=len(forward))
    write_json(folder/'training.json',info)
    del head,optimizer;release(device)
    return forward,reverse,info

def train_encoder(prepared,topology,mode,cfg,device,out,arm,profile):
    model=new_model(cfg['model_seed'],device);initial=state_hash(model.encoder.state_dict())
    optimizer=torch.optim.Adam(model.parameters()) # baseline defaults unchanged
    rows=[];chunk_coverage=[]
    with profile.phase(arm+'/encoder_train'):
        for chunk in range(cfg['chunks']):
            ix=slice(chunk*cfg['g_len'],(chunk+1)*cfg['g_len'])
            fg=graph_for(prepared,topology,'train',ix);cpu=fg.graph
            sampler=Sampler(cpu,seed=6000+cfg['model_seed']+chunk)
            coverage=CoverageAudit(sampler)
            print(f'[{arm}] chunk={chunk} unique_eligible_nodes={len(sampler.eligible)} centers_with_replacement=True neighbors_with_replacement=False',flush=True)
            adj=SparseAdjacency.from_dgl(cpu)
            g=cpu.to(device);ones=torch.ones(g.num_nodes(),39,device=device);features=g.edata['h']
            for step in range(cfg['steps_per_chunk']):
                sg,budget=sampler.sample(mode,cfg['matched_subgraphs'],cfg['default_node_draws'])
                started=time.perf_counter();model.train();optimizer.zero_grad(set_to_none=True)
                z,zg,eg,gg=model(g,ones,features)
                loss=model.loss(z,zg,adj,sg,eg,gg)
                if not torch.isfinite(loss):raise RuntimeError('Non-finite encoder loss')
                loss.backward();optimizer.step()
                # Edge term stays disconnected; no optimizer/target-encoding fix.
                row=dict(arm=arm,chunk=chunk,step=step,optimizer_step=len(rows)+1,loss=float(loss.detach().cpu()),
                    step_wall_seconds=time.perf_counter()-started,graph_flow_rows=len(fg.row_ids),**budget,**coverage.update(sg))
                rows.append(row)
                with open(out/f'{arm}_samples.jsonl','a',encoding='utf-8') as f:
                    f.write(json.dumps({'chunk':chunk,'step':step,'subgraphs':sg})+'\n')
                with open(out/f'{arm}_steps.jsonl','a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
                if step==0 or (step+1)%10==0:print(f'[{arm}] chunk={chunk} step={step+1} accepted={len(sg)} loss={row["loss"]:.6f}',flush=True)
                del loss,z,zg,eg,gg
            c=coverage.summary();c['chunk']=chunk;chunk_coverage.append(c)
            write_json(out/f'{arm}_coverage.json',chunk_coverage)
            print(f'[{arm}] CHUNK COVERAGE '+json.dumps(c),flush=True)
            del g,cpu,fg,ones,features,adj,sampler,coverage
            release(device)
    budget=summarize_budget(rows);budget.update(initial_encoder_sha256=initial,final_encoder_sha256=state_hash(model.encoder.state_dict()),
        mode=mode,center_sampling_with_replacement=True,neighbors_with_replacement=False,chunk_coverage=chunk_coverage,training_flow_rows=cfg['g_len']*cfg['chunks'])
    torch.save(model.state_dict(),out/f'{arm}_model.pt');write_json(out/f'{arm}_budget.json',budget)
    return model,budget

def run_suite(csv,out,stage1_report=None,cpu_smoke=False):
    suite_started=time.perf_counter()
    protocol=json.loads(PROTOCOL.read_text());cfg=validate_pilot_config(protocol);before=baseline_hashes()
    if cpu_smoke:
        device=torch.device('cpu');gpu_audit={'cpu_fixture_only':True};cfg.update(chunks=1,g_len=100,steps_per_chunk=2,matched_subgraphs=4,default_node_draws=20,head_steps=2,head_batch=16)
    else:
        stage1_gate(stage1_report,csv)
        if sha_file(csv)!=protocol['data_sha256']:raise RuntimeError('Only the audited cache is authorized')
        device,gpu_audit=require_gpu()
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise RuntimeError('Output directory is not empty; choose a new directory, never overwrite evidence')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1 if cpu_smoke else min(4,os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True,warn_only=True)
    profile=Profile(device);results=[];budgets={};encoder_initial_hashes={};status='running'
    write_json(out/'status.json',{'status':status,'stage':'CPU integration smoke' if cpu_smoke else 'Stage 2 single-seed pilot','stage3_started':False})
    try:
        with profile.phase('data_preprocessing'):
            prepared=prepare_data(csv,cfg['topology_seed'])
            np.savez_compressed(out/'split_row_ids.npz',train_row_id=prepared['train_ids'],test_row_id=prepared['test_ids'])
            with open(out/'preprocessing.pkl','wb') as f:pickle.dump({k:prepared[k] for k in ['target_encoder','scaler','label_encoder','feature_columns']},f)
        if not cpu_smoke:assert len(prepared['train_ids'])+len(prepared['test_ids'])==protocol['data_rows']
        groups={}
        for topology in ['native','random_dst']:
            s,d=prepared['ids'][topology];ids=prepared['test_ids']
            groups[topology]=pair_groups(s[ids],d[ids],prepared['y_test'])
            np.savez_compressed(out/f'test_groups_{topology}.npz',**groups[topology])
        # Graph-free control has no encoder and is trained once only.
        zero_train=torch.zeros(1,78).expand(len(prepared['y_train']),-1)
        zero_test=torch.zeros(1,78).expand(len(prepared['y_test']),-1)
        flow_forward,flow_reverse,flow_info=fit_head('mlp_flow_only',zero_train,zero_test,prepared,device,out,'flow_only',cfg,profile)
        for topology in ['native','random_dst']:
            for state in ['0_epochs','pilot_trained']:
                if state=='0_epochs':
                    model=new_model(cfg['model_seed'],device);budget=summarize_budget([])
                    encoder_initial_hashes[topology]=state_hash(model.encoder.state_dict())
                else:
                    model,budget=train_encoder(prepared,topology,'matched',cfg,device,out,topology+'_matched',profile)
                    assert budget['initial_encoder_sha256']==encoder_initial_hashes[topology]
                    budgets[topology+'_matched']=budget
                prefix=topology+'_'+state
                pairs_train=embed_pairs(model,prepared,topology,'train',device,out,prefix,profile)
                pairs_test=embed_pairs(model,prepared,topology,'test',device,out,prefix,profile)
                frozen=state_hash(model.encoder.state_dict())
                for kind in ['linear_pair','mlp_pair','mlp_pair_flow']:
                    forward,reverse,info=fit_head(kind,pairs_train,pairs_test,prepared,device,out,prefix+'/'+kind,cfg,profile)
                    assert state_hash(model.encoder.state_dict())==frozen
                    metrics=evaluate(prepared['y_test'],forward,reverse,prepared['classes'],groups[topology])
                    result=dict(topology=topology,encoder_state=state,sampling='matched',head=kind,budget=budget,training=info,metrics=metrics)
                    results.append(result);write_json(out/'results_partial.json',results)
                    print(f'[{prefix}/{kind}] accuracy={metrics["overall"]["accuracy"]:.4f} macro_f1={metrics["overall"]["macro_f1"]:.4f}',flush=True)
                results.append(dict(topology=topology,encoder_state=state,sampling='matched',head='mlp_flow_only',budget=summarize_budget([]),training=flow_info,
                    shared_graph_free_control=True,metrics=evaluate(prepared['y_test'],flow_forward,flow_reverse,prepared['classes'],groups[topology])))
                del model,pairs_train,pairs_test;release(device)
        assert len(set(encoder_initial_hashes.values()))==1
        # Required equal-step native-default diagnostic. Its zero-epoch result
        # is exactly the already recorded native zero-epoch control.
        model,budget=train_encoder(prepared,'native','default',cfg,device,out,'native_default',profile)
        assert budget['initial_encoder_sha256']==encoder_initial_hashes['native'];budgets['native_default']=budget
        pair_train=embed_pairs(model,prepared,'native','train',device,out,'native_default_trained',profile)
        pair_test=embed_pairs(model,prepared,'native','test',device,out,'native_default_trained',profile)
        frozen=state_hash(model.encoder.state_dict())
        for kind in ['linear_pair','mlp_pair','mlp_pair_flow']:
            forward,reverse,info=fit_head(kind,pair_train,pair_test,prepared,device,out,'native_default_trained/'+kind,cfg,profile)
            assert state_hash(model.encoder.state_dict())==frozen
            results.append(dict(topology='native',encoder_state='pilot_trained',sampling='default',head=kind,budget=budget,training=info,
                metrics=evaluate(prepared['y_test'],forward,reverse,prepared['classes'],groups['native'])))
        del model,pair_train,pair_test;release(device)
        assert before==baseline_hashes()
        status='complete_awaiting_user_review'
        resource=profile.finish()
        by_phase={p['name']:p for p in resource['phases']}
        for r in results:
            artifact=r['training']['artifact_dir'].removeprefix('readouts/')
            if r['head']=='mlp_flow_only':embed_prefix=None;encoder_arm=None
            elif r['sampling']=='default':embed_prefix='native_default_trained';encoder_arm='native_default'
            else:
                embed_prefix=r['topology']+'_'+r['encoder_state']
                encoder_arm=r['topology']+'_matched' if r['encoder_state']=='pilot_trained' else None
            labels=[artifact+'/head_train',artifact+'/head_predict']
            if embed_prefix:labels += [embed_prefix+'/embed_train',embed_prefix+'/embed_test']
            if encoder_arm:labels += [encoder_arm+'/encoder_train']
            relevant=[by_phase[n] for n in labels]
            r['resource_profile']={'shared_encoder_and_embedding_costs':True,
                'phases':relevant,'wall_seconds_for_listed_phases':sum(p['wall_seconds'] for p in relevant),
                'peak_gpu_allocated_bytes':max((p['peak_gpu_allocated_bytes'] or 0 for p in relevant),default=0) if device.type=='cuda' else None,
                'peak_gpu_reserved_bytes':max((p['peak_gpu_reserved_bytes'] or 0 for p in relevant),default=0) if device.type=='cuda' else None}
        manifest=dict(stage='Stage 1 CPU integration smoke; NOT a GPU pilot' if cpu_smoke else 'Stage 2 single-seed GPU pilot',
            status=status,stage3_started=False,stage3_authorized=False,cuda_preflight=gpu_audit,
            source_fingerprint_format=SOURCE_FINGERPRINT_FORMAT,canonical_baseline_hashes=baseline_source_hashes(),
            canonical_protocol_sha256=source_sha_file(PROTOCOL),
            canonical_experiment_code_hashes={p.name:source_sha_file(p) for p in Path(__file__).parent.glob('*.py')},protocol_version=protocol['version'],protocol_sha256=sha_file(PROTOCOL),
            git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            pilot_config=cfg,baseline_hashes=before,baseline_source_unchanged=True,data_sha256=sha_file(csv),
            classes=prepared['classes'],feature_columns=prepared['feature_columns'],preprocessing_policy=prepared['preprocess_policy'],
            train_flows=len(prepared['y_train']),test_flows=len(prepared['y_test']),encoder_initial_hashes=encoder_initial_hashes,
            trained_encoder_budgets=budgets,results=results,resources=resource,
            environment=dict(python=platform.python_version(),torch=torch.__version__,dgl=dgl.__version__,numpy=np.__version__,pandas=pd.__version__,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')),
            limitations=protocol['stage2_limitations'],wall_seconds_from_suite_entry=time.perf_counter()-suite_started,
            test_predictions_unit='original CSV row_id; reverse copies excluded from metric support')
        write_json(out/'pilot_results.json',manifest)
        flat=[]
        for r in results:
            m=r['metrics']['overall'];flat.append(dict(topology=r['topology'],encoder_state=r['encoder_state'],sampling=r['sampling'],head=r['head'],
                accuracy=m['accuracy'],macro_f1=m['macro_f1'],benign_fpr=m['benign_fpr'],optimizer_steps=r['budget']['optimizer_steps'],
                total_accepted_subgraphs=r['budget']['total_accepted_subgraphs']))
        pd.DataFrame(flat).to_csv(out/'summary.csv',index=False)
        write_json(out/'status.json',{'status':status,'stage3_started':False,'review_required':True})
        if cpu_smoke:print('[CPU FIXTURE COMPLETE] Integration only; the lab-GPU Stage 2 pilot has NOT run.',flush=True)
        else:print('[STOP] Stage 2 pilot finished. Review metrics, VRAM, timing and budgets. Stage 3 was NOT started.',flush=True)
        return manifest
    except BaseException:
        write_json(out/'failure.json',{'stage3_started':False,'status':'failed','traceback':traceback.format_exc(),'resources':profile.finish(),'partial_results':results})
        raise

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',default='data_raw/sample_3pct.csv')
    ap.add_argument('--out',default='outputs/endpoint_stage2_pilot')
    ap.add_argument('--stage1-report',default='outputs/endpoint_stage1/stage1_report.json')
    args=ap.parse_args();run_suite(args.data,args.out,args.stage1_report)

if __name__=='__main__':main()
