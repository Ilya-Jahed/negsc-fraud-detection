"""Validate copied pilot results and print the review table. Never starts jobs."""
from pathlib import Path
import argparse, json, time
import numpy as np
from .core import evaluate,write_json,baseline_hashes,sha_file
from .pilot import PROTOCOL,validate_pilot_config

def same_metrics(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(same_metrics(a[k],b[k]) for k in a)
    if isinstance(a,float):return bool(np.isclose(a,b,atol=1e-12,rtol=0))
    return a==b

def review(run,allow_smoke=False):
    start=time.perf_counter();run=Path(run);m=json.loads((run/'pilot_results.json').read_text())
    assert m['status']=='complete_awaiting_user_review' and not m['stage3_started'] and not m['stage3_authorized']
    smoke='NOT a GPU pilot' in m['stage']
    if not allow_smoke:assert not smoke,'CPU fixture results are not lab-GPU pilot results'
    if not smoke:
        assert m['resources']['hardware']['device'].startswith('cuda')
        assert m['protocol_sha256']==sha_file(PROTOCOL)
        assert m['pilot_config']==validate_pilot_config(json.loads(PROTOCOL.read_text()))
        assert m['baseline_hashes']==baseline_hashes(),'Copied results used different baseline source'
    ids=np.load(run/'split_row_ids.npz',allow_pickle=False)
    train,test=ids['train_row_id'],ids['test_row_id']
    assert len(np.unique(train))==len(train) and len(np.unique(test))==len(test)
    assert not np.intersect1d(train,test).size
    assert m['test_flows']==len(test) and len(set(m['encoder_initial_hashes'].values()))==1
    groups={t:dict(np.load(run/f'test_groups_{t}.npz',allow_pickle=False)) for t in ['native','random_dst']}
    zero=[r for r in m['results'] if r['encoder_state']=='0_epochs' and r['head']!='mlp_flow_only']
    assert len(zero)==6 and all(r['budget']['optimizer_steps']==0 for r in zero)
    for head in ['linear_pair','mlp_pair','mlp_pair_flow']:
        rows=[r for r in m['results'] if r['head']==head]
        assert len({r['training']['initial_head_sha256'] for r in rows})==1
        assert len({r['training']['minibatch_row_sequence_sha256'] for r in rows})==1
    checked=0
    for result in m['results']:
        saved=np.load(run/result['training']['artifact_dir']/'predictions.npz',allow_pickle=False)
        assert np.array_equal(saved['row_id'],test)
        assert saved['logits_original'].shape==(len(test),len(m['classes']))
        assert np.isfinite(saved['logits_original']).all() and np.isfinite(saved['logits_reverse']).all()
        metrics=evaluate(saved['y_true'],saved['logits_original'],saved['logits_reverse'],m['classes'],groups[result['topology']])
        assert same_metrics(metrics,result['metrics']),'Saved predictions do not reproduce reported metrics'
        assert metrics['overall']['support']==len(test)
        if result['head'] in ['linear_pair','mlp_pair']:
            assert metrics['within_ordered_pair_logit_delta']['max']<1e-5
        checked+=1
    for arm,b in m['trained_encoder_budgets'].items():
        lines=[json.loads(s) for s in (run/f'{arm}_steps.jsonl').read_text().splitlines() if s]
        assert len(lines)==b['optimizer_steps'] and sum(x['accepted'] for x in lines)==b['total_accepted_subgraphs']
        if arm.endswith('_matched'):
            assert all(x['accepted']==m['pilot_config']['matched_subgraphs'] for x in lines)
        else:assert all(x['candidate_draws']==m['pilot_config']['default_node_draws'] for x in lines)
    result={'verified':True,'cpu_smoke_only':smoke,'original_test_rows':len(test),'conditions_verified':checked,
        'zero_epoch_node_dependent_controls':len(zero),'stage3_started':False,'stage3_requires_user_review':True,
        'peak_gpu_allocated_bytes':m['resources']['peak_gpu_allocated_bytes'],
        'peak_gpu_reserved_bytes':m['resources']['peak_gpu_reserved_bytes'],
        'wall_seconds':m['resources']['wall_seconds'],'review_seconds':time.perf_counter()-start}
    write_json(run/'review_verification.json',result)
    print('topology, encoder, sampling, head, accuracy, macro_f1, benign_fpr, encoder_steps, accepted_total')
    for r in m['results']:
        p=r['metrics']['overall'];b=r['budget']
        print(', '.join(str(v) for v in [r['topology'],r['encoder_state'],r['sampling'],r['head'],round(p['accuracy'],5),round(p['macro_f1'],5),p['benign_fpr'],b['optimizer_steps'],b['total_accepted_subgraphs']]))
    print(json.dumps(result,indent=2));print('STOP: Stage 3 is disabled. Review this pilot with the user.')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',required=True);ap.add_argument('--allow-cpu-smoke',action='store_true')
    a=ap.parse_args();review(a.run,a.allow_cpu_smoke)
