"""Trace original GAT computation and intervene on frozen graph context only."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .core import (Readout, baseline_source_hashes, build_graph, new_model,
                   pair_groups, sha_file, source_sha_file, state_hash, write_json)
from .destination_swap import array_sha
from .train_test_audit import (compare_saved_metrics, grouped_metrics, infer,
                               metrics, reconstruct, verify_embedding)

PROTOCOL = Path(__file__).with_name('attention_mechanism_protocol.json')


def remove_context(graph, row_id):
    result = graph.clone()
    selected = torch.nonzero(graph.edata['row_id'] == row_id, as_tuple=True)[0]
    if not len(selected):
        raise ValueError('Context row is absent')
    result.remove_edges(selected)
    assert result.num_nodes() == graph.num_nodes()
    assert result.num_edges() == graph.num_edges() - len(selected)
    assert not torch.any(result.edata['row_id'] == row_id)
    return result, selected.tolist()


def cap_context(graph, row_id, columns, bounds):
    result = graph.clone()
    result.edata['h'] = graph.edata['h'].clone()
    selected = torch.nonzero(graph.edata['row_id'] == row_id, as_tuple=True)[0]
    if not len(selected):
        raise ValueError('Context row is absent')
    for col, bound in zip(columns, bounds):
        result.edata['h'][selected, col] = torch.minimum(result.edata['h'][selected, col], torch.tensor(bound))
    changed = result.edata['h'] != graph.edata['h']
    allowed = torch.zeros_like(changed)
    for col in columns:
        allowed[selected, col] = True
    assert not torch.any(changed & ~allowed)
    return result, int(changed.sum())


def self_checks():
    x = np.arange(4*39, dtype=np.float32).reshape(4, 39)
    fg = build_graph(['a','a','b','c'], ['b','b','c','c'], x, np.array([0,1,0,1]), np.arange(4))
    before = fg.graph.edata['h'].clone()
    removed, arcs = remove_context(fg.graph, 1)
    assert len(arcs) == 2 and removed.num_edges() == 5
    capped, count = cap_context(fg.graph, 1, [0,1], [0.,1.])
    assert count == 4 and torch.equal(fg.graph.edata['h'], before)
    assert np.array_equal(x, np.arange(4*39, dtype=np.float32).reshape(4,39))
    loop_removed, loop_arcs = remove_context(fg.graph, 3)
    assert len(loop_arcs) == 1 and loop_removed.num_nodes() == fg.graph.num_nodes()
    return dict(passed=True, checks=['Parallel-flow identity removal', 'Both reverse arcs removed',
        'Self-loop removed once', 'Node IDs preserved', 'Only allowed cap coordinates changed',
        'Original graph unchanged', 'Query features unchanged'])


def trace_encoder(model, cpu_graph, target_id, folder, feature_names, raw, feature_train_max):
    """Observers call the original methods and return their unmodified outputs."""
    folder.mkdir(parents=True, exist_ok=True)
    graph = cpu_graph.to('cuda')
    graph.edata['_audit_eid'] = torch.arange(graph.num_edges(), device='cuda')
    graph.edata['_audit_target'] = graph.edges()[1] == target_id
    degree = int(graph.edata['_audit_target'].sum())
    stores = [dict(score=[], message=[], output=None) for _ in range(3)]
    originals, hooks = [], []
    for i, head in enumerate(model.encoder.layer1.heads):
        old_score, old_message = head.edge_attention, head.message_func
        originals.append((head, old_score, old_message))
        def score_observer(edges, old=old_score, store=stores[i]):
            value = old(edges)
            mask = edges.data['_audit_target']
            store['score'].append((edges.data['_audit_eid'][mask].cpu(), value['e'][mask].cpu()))
            return value
        def message_observer(edges, old=old_message, store=stores[i]):
            value = old(edges)
            mask = edges.data['_audit_target']
            store['message'].append((edges.data['_audit_eid'][mask].cpu(), value['x'][mask].cpu(), value['h'][mask].cpu()))
            return value
        def output_observer(module, arguments, value, store=stores[i]):
            store['output'] = value[target_id].cpu().numpy().copy()
        head.edge_attention, head.message_func = score_observer, message_observer
        hooks.append(head.register_forward_hook(output_observer))
    try:
        with torch.inference_mode():
            z = model.embed(graph, torch.ones(graph.num_nodes(), 39, device='cuda'), graph.edata['h']).cpu()
    finally:
        for head, old_score, old_message in originals:
            head.edge_attention, head.message_func = old_score, old_message
        for hook in hooks:
            hook.remove()
    eids = np.flatnonzero(cpu_graph.edges()[1].numpy() == target_id)
    row_ids = cpu_graph.edata['row_id'][eids].numpy()
    original_direction = cpu_graph.edata['original_direction'][eids].numpy()
    features = cpu_graph.edata['h'][eids].numpy()
    arrays = dict(edge_id=eids, row_id=row_ids, original_direction=original_direction)
    info = dict(incoming_arcs=degree, target_vector=z[target_id].numpy().tolist(),
                target_norm=float(torch.linalg.vector_norm(z[target_id].double())), heads=[])
    pretraining_rows = set(np.load(folder.parents[1]/'pretraining_rows.npz')['row_id'].tolist())
    for i, (head, store) in enumerate(zip(model.encoder.layer1.heads, stores)):
        se = torch.cat([a for a,b in store['score']]).numpy()
        scores = torch.cat([b for a,b in store['score']]).numpy().ravel()
        mi = torch.cat([a for a,b,c in store['message']]).numpy()
        alpha = torch.cat([b for a,b,c in store['message']]).numpy().ravel()
        message = torch.cat([c for a,b,c in store['message']]).numpy()
        si, ii = np.argsort(se), np.argsort(mi)
        assert np.array_equal(se[si], eids) and np.array_equal(mi[ii], eids) and len(eids) == degree
        scores, alpha, message = scores[si], alpha[ii], message[ii]
        arrays[f'scores_{i}'], arrays[f'attention_{i}'] = scores, alpha
        weighted = alpha.astype(np.float64)[:,None] * message.astype(np.float64)
        precise_sum, absolute_sum = weighted.sum(0), np.abs(weighted).sum(0)
        ref = np.maximum(precise_sum, 0)
        u = 2**-24
        reduction_bound = ((degree+1)*u/(1-(degree+1)*u))*absolute_sum
        error = np.abs(store['output'].astype(np.float64)-ref)
        assert np.all(error <= reduction_bound + 1e-12)
        order = np.lexsort((eids, -alpha.astype(np.float64)))
        aw = head.a.detach().cpu().double().numpy().ravel()
        w = head.W.weight.detach().cpu().double().numpy()
        coeff = w[:,78:].T @ aw
        constant = (w[:,:78]@np.ones(78)+head.W.bias.detach().cpu().double().numpy())@aw
        top = []
        for idx in order[:8]:
            row = int(row_ids[idx])
            contribution = coeff*features[idx].astype(np.float64)
            most = np.argsort(np.abs(contribution))[::-1][:6]
            top.append(dict(row_id=row, edge_id=int(eids[idx]), original_direction=bool(original_direction[idx]),
                source=str(raw.IPV4_SRC_ADDR.iloc[row])+':'+str(raw.L4_SRC_PORT.iloc[row]),
                destination=str(raw.IPV4_DST_ADDR.iloc[row])+':'+str(raw.L4_DST_PORT.iloc[row]),
                attack=str(raw.Attack.iloc[row]), seen_in_pretraining=row in pretraining_rows,
                attention=float(alpha[idx]), attention_logit=float(scores[idx]),
                message_norm=float(np.linalg.norm(message[idx].astype(np.float64))),
                weighted_message_norm=float(np.linalg.norm(weighted[idx])),
                largest_pre_leaky_score_contributions=[dict(feature=feature_names[c], scaled=float(features[idx,c]),
                    raw=float(raw.iloc[row][feature_names[c]]), contribution=float(contribution[c]),
                    train_scaled_max=float(feature_train_max[c])) for c in most]))
        alpha64 = alpha.astype(np.float64)
        normal = alpha64 / alpha64.sum()
        hinfo = dict(head=i, attention_sum=float(alpha64.sum()),
            top1_mass=float(alpha64[order[0]]), top5_mass=float(alpha64[order[:5]].sum()),
            top10_mass=float(alpha64[order[:10]].sum()),
            effective_neighbors=float(1/(normal@normal)),
            normalized_entropy=float(-(normal[normal>0]*np.log(normal[normal>0])).sum()/np.log(degree)),
            output_vector=store['output'].tolist(), output_norm=float(np.linalg.norm(store['output'].astype(np.float64))),
            exact_weighted_message_sum=precise_sum.tolist(), absolute_weighted_message_sum=absolute_sum.tolist(),
            reduction_error_max=float(error.max()), reduction_bound_max=float(reduction_bound.max()),
            attention_feature_coefficients=coeff.tolist(), attention_constant=float(constant), top=top)
        info['heads'].append(hinfo)
    # The GAT averages post-ReLU outputs from all three heads.
    reconstructed = np.mean([np.array(h['output_vector'],dtype=np.float32) for h in info['heads']], axis=0)
    assert np.allclose(reconstructed, z[target_id].numpy(), atol=1e-6, rtol=1e-6)
    np.savez_compressed(folder/'attention.npz', **arrays)
    write_json(folder/'trace.json', info)
    del graph
    return z, info


def evaluations(y, logits, classes, groups, target_mask, context_row_mask):
    result = grouped_metrics(y, logits, classes, groups)
    result['target'] = metrics(y[target_mask], logits[target_mask], classes)
    result['outside_target'] = metrics(y[~target_mask], logits[~target_mask], classes)
    result['excluding_changed_context_query'] = metrics(y[~context_row_mask], logits[~context_row_mask], classes)
    result['target_excluding_changed_context_query'] = metrics(y[target_mask & ~context_row_mask], logits[target_mask & ~context_row_mask], classes)
    dos = target_mask & (y == classes.index('DoS'))
    ddos, dosid = classes.index('DDoS'), classes.index('DoS')
    margin = logits[dos,ddos].astype(np.float64)-logits[dos,dosid]
    result['target_true_dos_ddos_minus_dos_margin'] = dict(mean=float(margin.mean()),median=float(np.median(margin)))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run'); ap.add_argument('--csv'); ap.add_argument('--out')
    ap.add_argument('--self-check', action='store_true')
    args = ap.parse_args()
    checks = self_checks()
    if args.self_check:
        print(json.dumps(checks,indent=2)); return
    assert args.run and args.csv and args.out
    run, out, csv_path = Path(args.run).resolve(), Path(args.out).resolve(), Path(args.csv).resolve()
    assert out != run and run not in out.parents
    assert not out.exists() or not any(out.iterdir()), 'Use a fresh output directory'
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(PROTOCOL.read_text());write_json(out/'protocol.json',cfg)
    assert cfg['prefixes']==['native_0_epochs','native_pilot_trained'] and cfg['suspect_row_id']==675337
    assert cfg['cap_features']==['OUT_PKTS','OUT_BYTES'] and not cfg['optimizer_steps']
    assert not cfg['stage3'] and not cfg['stage4'] and torch.cuda.is_available()
    torch.set_num_threads(4);torch.set_grad_enabled(False);torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter();m=json.loads((run/'pilot_results.json').read_text());source_before=baseline_source_hashes()
    assert source_before==m['canonical_baseline_hashes'] and not m['stage3_started']
    for name,digest in m['canonical_experiment_code_hashes'].items():assert source_sha_file(Path(__file__).parent/name)==digest
    files=json.loads((run/'ARTIFACT_SHA256.json').read_text())['files']
    for name,item in files.items():assert sha_file(run/name)==item['sha256'],name
    assert sha_file(csv_path)==m['data_sha256']
    data,ids,classes=reconstruct(csv_path,run,m);raw=pd.read_csv(csv_path)
    source,dest=ids['native'];fg={};names={};target={};saved={}
    for split in ['train','test']:
        rows=data[split]['row_id'];fg[split]=build_graph(source[rows],dest[rows],data[split]['x'],data[split]['y'],rows)
        names[split]=fg[split].nodes;index=np.flatnonzero(names[split]==cfg['target_endpoint']);assert len(index)==1;target[split]=int(index[0])
    np.savez_compressed(out/'pretraining_rows.npz',row_id=data['train']['row_id'][:70000])
    rows=data['test']['row_id'];x=data['test']['x'];y=data['test']['y'];g0=fg['test'].graph
    target_mask=dest[rows]==cfg['target_endpoint'];suspect_pos=np.flatnonzero(rows==cfg['suspect_row_id']);assert len(suspect_pos)==1
    si=int(suspect_pos[0]);assert target_mask[si]
    s,v=g0.edges();s=s[:len(rows)].numpy();v=v[:len(rows)].numpy()
    degree=g0.in_degrees().numpy();wanted=degree[s[si]]
    candidate=np.flatnonzero(target_mask & (rows!=cfg['suspect_row_id']) & (s!=v))
    distance=np.abs(degree[s[candidate]]-wanted);pool=candidate[distance==distance.min()]
    ri=int(np.random.default_rng(cfg['random_control_seed']).choice(pool));random_row=int(rows[ri])
    feature_max=data['train']['x'].max(0);columns=[m['feature_columns'].index(c) for c in cfg['cap_features']]
    bounds=[float(feature_max[c]) for c in columns]
    graphs={'original':g0}
    graphs['remove_suspect_context'],suspect_arcs=remove_context(g0,cfg['suspect_row_id'])
    graphs['remove_matched_random_context'],random_arcs=remove_context(g0,random_row)
    graphs['cap_suspect_context_features'],cap_changes=cap_context(g0,cfg['suspect_row_id'],columns,bounds)
    assert len(suspect_arcs)==len(random_arcs)==2 and cap_changes==4
    immutable=dict(query_features=array_sha(x),labels=array_sha(y),row_id=array_sha(rows),original_graph_features=array_sha(g0.edata['h'].numpy()))
    groups=pair_groups(source[rows],dest[rows],y)
    report=dict(experiment=cfg['experiment'],started_utc=datetime.now(timezone.utc).isoformat(),protocol=cfg,
        source_sha256=sha_file(__file__),protocol_sha256=sha_file(PROTOCOL),original_pilot_commit=m['git_commit'],
        data_sha256=m['data_sha256'],classes=classes,feature_columns=m['feature_columns'],
        query_flows=len(rows),target_query_flows=int(target_mask.sum()),suspect_row_id=cfg['suspect_row_id'],random_row_id=random_row,
        random_control=dict(seed=cfg['random_control_seed'],suspect_source_degree=int(wanted),random_source_degree=int(degree[s[ri]]),
            candidate_pool_size=len(pool),degree_distance=int(distance.min()),selection_uses_labels=False),
        cap_features=[dict(feature=m['feature_columns'][c],column=c,old_scaled=float(x[si,c]),train_scaled_max=bounds[j],
            raw_value=float(raw.iloc[cfg['suspect_row_id']][m['feature_columns'][c]]),
            raw_train_max=float(raw.iloc[data['train']['row_id']][m['feature_columns'][c]].max())) for j,c in enumerate(columns)],
        immutable_input_sha256=immutable,self_checks=checks,optimizer_steps=0,preprocessing_fit_calls=0,
        stage3_started=False,stage4_started=False,results=[],
        caveats=[cfg['interpretation'],'Original direct readout features remain unchanged even for a removed or graph-capped context flow.',
            'Source and destination node embeddings are both recomputed by the frozen original GAT on each modified graph; this is not a destination-only vector transplant.',
            'Attention top flows are selected without labels; class labels are attached only for explanation and evaluation.'])
    for prefix in cfg['prefixes']:
        print('Tracing',prefix,flush=True)
        model=new_model(m['pilot_config']['model_seed'],'cuda')
        if prefix=='native_pilot_trained':model.load_state_dict(torch.load(run/'native_matched_model.pt',map_location='cuda',weights_only=False))
        model.eval().requires_grad_(False);encoder_before=state_hash(model.encoder.state_dict())
        base_emb=torch.load(run/'embeddings'/f'{prefix}_test.pt',map_location='cpu',weights_only=False)
        assert encoder_before==base_emb['encoder_hash']
        train_saved=torch.load(run/'embeddings'/f'{prefix}_train.pt',map_location='cpu',weights_only=False)
        ztrain,ttrain=trace_encoder(model,fg['train'].graph,target['train'],out/prefix/'train_original',m['feature_columns'],raw,feature_max)
        assert torch.equal(ztrain,train_saved['node_embeddings']), 'Train embedding replay differs'
        head=Readout('mlp_pair_flow',len(classes),m['pilot_config']['hidden']).to('cuda')
        folder=run/'readouts'/prefix/'mlp_pair_flow'
        head.load_state_dict(torch.load(folder/'head.pt',map_location='cuda',weights_only=False));head.eval().requires_grad_(False)
        torch.save({k:v.detach().cpu() for k,v in model.encoder.state_dict().items()},out/prefix/'encoder_state.pt')
        torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},out/prefix/'readout_state.pt')
        head_before=state_hash(head.state_dict());baseline_logits=None
        state=dict(prefix=prefix,encoder_sha256=encoder_before,head_sha256=head_before,train_trace=ttrain,conditions={})
        for condition,graph in graphs.items():
            p=out/prefix/condition
            z,trace=trace_encoder(model,graph,target['test'],p,m['feature_columns'],raw,feature_max)
            pair=torch.cat([z[torch.from_numpy(s)],z[torch.from_numpy(v)]],1).numpy()
            logits,_=infer(head,pair,x,'cuda')
            if condition=='original':
                assert torch.equal(z,base_emb['node_embeddings']),'Test embedding replay differs'
                original=np.load(folder/'predictions.npz')
                assert np.array_equal(logits,original['logits_original']),'Baseline logits replay differs'
                baseline_logits=logits.copy()
                original_record=next(r for r in m['results'] if r['training']['artifact_dir']==f'readouts/{prefix}/mlp_pair_flow')
                compare_saved_metrics(grouped_metrics(y,logits,classes,groups),original_record['metrics'])
            context_row= random_row if condition=='remove_matched_random_context' else cfg['suspect_row_id']
            context_mask=rows==context_row if condition!='original' else np.zeros(len(rows),dtype=bool)
            evals=evaluations(y,logits,classes,groups,target_mask,context_mask)
            before,after=baseline_logits.argmax(1),logits.argmax(1)
            changes=dict(changed=int((before!=after).sum()),corrected=int(((before!=y)&(after==y)).sum()),
                harmed=int(((before==y)&(after!=y)).sum()),outside_target_changed=int((before[~target_mask]!=after[~target_mask]).sum()))
            direct= (s==s[si])|(v==s[si])|(s==v[si])|(v==v[si]) if condition!='remove_matched_random_context' else (s==s[ri])|(v==s[ri])|(s==v[ri])|(v==v[ri])
            if condition=='original':direct=np.zeros(len(rows),dtype=bool)
            changes['changed_outside_one_hop_support']=int((before[~direct]!=after[~direct]).sum())
            assert changes['changed_outside_one_hop_support']==0,'Unexpected non-local prediction changes'
            np.savez_compressed(p/'predictions.npz',row_id=rows,y_true=y,target_mask=target_mask,logits_original=logits)
            if condition!='original':np.savez_compressed(p/'node_embeddings.npz',node_embeddings=z.numpy())
            info=dict(metrics=evals,trace=trace,changes=changes,graph_edges=graph.num_edges(),graph_nodes=graph.num_nodes())
            state['conditions'][condition]=info;write_json(p/'condition.json',info)
            print(json.dumps(dict(prefix=prefix,condition=condition,target_accuracy=evals['target']['accuracy'],overall_accuracy=evals['overall']['accuracy'],head0_top1=trace['heads'][0]['top1_mass'],head0_top_row=trace['heads'][0]['top'][0]['row_id'],target_norm=trace['target_norm'],changes=changes)),flush=True)
        assert state_hash(model.encoder.state_dict())==encoder_before and state_hash(head.state_dict())==head_before
        state.update(encoder_weights_unchanged=True,readout_weights_unchanged=True,baseline_embeddings_and_logits_bit_identical=True)
        report['results'].append(state)
        del model,head,z,ztrain,train_saved,base_emb
    assert immutable==dict(query_features=array_sha(x),labels=array_sha(y),row_id=array_sha(rows),original_graph_features=array_sha(g0.edata['h'].numpy()))
    for name,item in files.items():assert sha_file(run/name)==item['sha256'],name
    assert baseline_source_hashes()==source_before
    report.update(verified=True,original_artifact_files_verified=len(files),original_inputs_and_source_unchanged=True,
        wall_seconds=time.perf_counter()-started,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    write_json(out/'attention_mechanism_results.json',report)
    write_json(out/'status.json',dict(status='complete_awaiting_review',optimizer_steps=0,stage3_started=False,stage4_started=False))
    print('COMPLETE: frozen attention/context diagnostic verified',flush=True)


if __name__=='__main__':main()
