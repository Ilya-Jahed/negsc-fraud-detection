"""Inference-only audit of a completed pilot; never trains or modifies its inputs.

Reuses saved preprocessing, node embeddings and readout weights. All labels are
used for post-hoc diagnostics only. No fitting, normalization or model selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .core import (ROOT, Readout, baseline_source_hashes, endpoint_ids, pair_groups,
                   sha_file, source_sha_file, state_hash, write_json)


def metrics(y, logits, classes):
    """Independent row-level confusion matrix and stable, full-split CE loss."""
    y = np.asarray(y, dtype=np.int64)
    if not len(y):
        return {"support": 0}
    k = len(classes)
    pred = logits.argmax(1)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(1)
    predicted = cm.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(k), where=(precision + recall) != 0)
    a = logits.astype(np.float64)
    peak = a.max(1)
    loss = peak + np.log(np.exp(a - peak[:, None]).sum(1)) - a[np.arange(len(y)), y]
    benign = classes.index("Benign")
    return dict(support=len(y), accuracy=float(tp.sum() / len(y)),
                macro_f1=float(f1.mean()), weighted_f1=float(f1 @ support / len(y)),
                benign_fpr=float(1 - recall[benign]) if support[benign] else None,
                cross_entropy=float(loss.mean()), confusion_matrix=cm.tolist(),
                per_class={c: dict(precision=float(precision[i]), recall=float(recall[i]),
                                  **{"f1-score": float(f1[i])}, support=int(support[i]),
                                  cross_entropy=float(loss[y == i].mean()) if support[i] else None)
                           for i, c in enumerate(classes)})


def quantiles(x):
    return {str(q): float(v) for q, v in zip(
        [0, .01, .1, .5, .9, .95, .99, 1],
        np.quantile(x, [0, .01, .1, .5, .9, .95, .99, 1]))}


def matrix_stats(x):
    """Population statistics, exact quantiles, covariance and effective rank."""
    n, d = x.shape
    assert n and np.isfinite(x).all()
    total = np.zeros(d)
    square = np.zeros((d, d))
    norms = np.empty(n)
    zeros = 0
    for start in range(0, n, 32768):
        a = np.asarray(x[start:start + 32768], dtype=np.float64)
        total += a.sum(0)
        square += a.T @ a
        norms[start:start + len(a)] = np.linalg.norm(a, axis=1)
        zeros += int(np.count_nonzero(a == 0))
    mean = total / n
    cov = square / n - np.outer(mean, mean)
    cov = (cov + cov.T) / 2
    var = np.maximum(np.diag(cov), 0)
    eigen = np.maximum(np.linalg.eigvalsh(cov), 0)
    positive = eigen[eigen > 0]
    prob = positive / positive.sum() if len(positive) else positive
    rank = float(np.exp(-(prob * np.log(prob)).sum())) if len(prob) else 0.
    return dict(count=n, dimensions=d, mean=mean.tolist(), std=np.sqrt(var).tolist(),
                covariance=cov.tolist(), total_variance=float(var.sum()),
                effective_rank=rank, rms=float(np.sqrt(np.trace(square) / (n * d))),
                l2_norm_mean=float(norms.mean()), l2_norm_quantiles=quantiles(norms),
                zero_fraction=zeros / (n * d), zero_variance_dimensions=int((var <= 1e-16).sum()))


def shift(train, test):
    tm, ts = np.array(train['mean']), np.array(train['std'])
    vm, vs = np.array(test['mean']), np.array(test['std'])
    active = ts > 1e-8
    denom = float(np.linalg.norm(ts))
    return dict(mean_shift_l2_over_train_std_l2=float(np.linalg.norm(vm - tm) / denom) if denom else None,
                active_dimensions=int(active.sum()),
                standardized_mean_shift_rms=float(np.sqrt(np.mean(((vm[active] - tm[active]) / ts[active]) ** 2))) if active.any() else None,
                test_over_train_total_variance=float(test['total_variance'] / train['total_variance']) if train['total_variance'] else None,
                test_over_train_mean_norm=float(test['l2_norm_mean'] / train['l2_norm_mean']) if train['l2_norm_mean'] else None,
                max_absolute_mean_shift=float(np.abs(vm - tm).max()))


def grouped_metrics(y, logits, classes, groups):
    result = {'overall': metrics(y, logits, classes)}
    for key in ['single', 'repeated', 'conflict']:
        result[key] = metrics(y[groups[key]], logits[groups[key]], classes)
    return result


def compare_saved_metrics(actual, expected):
    for group in ['overall', 'single', 'repeated', 'conflict']:
        for key in ['accuracy', 'macro_f1', 'weighted_f1', 'benign_fpr']:
            a, b = actual[group].get(key), expected[group].get(key)
            assert (a is None and b is None) or np.isclose(a, b, atol=1e-12, rtol=0), (group, key, a, b)
        assert actual[group]['support'] == expected[group]['support']
        if actual[group]['support']:
            for name in actual[group]['per_class']:
                for key in ['precision', 'recall', 'f1-score', 'support']:
                    assert np.isclose(actual[group]['per_class'][name][key],
                                      expected[group]['per_class'][name][key], atol=1e-12, rtol=0)


def reconstruct(csv_path, run, manifest):
    """Transform only: do not call fit or regenerate any fitted object."""
    with (run / 'preprocessing.pkl').open('rb') as f:
        prep = pickle.load(f)
    raw = pd.read_csv(csv_path)
    assert len(raw) == manifest['train_flows'] + manifest['test_flows']
    classes = prep['label_encoder'].classes_.tolist()
    assert classes == manifest['classes'] and prep['feature_columns'] == manifest['feature_columns']
    ids = {t: endpoint_ids(raw, t, manifest['pilot_config']['topology_seed'])
           for t in ['native', 'random_dst']}
    working = raw.drop(columns=['L4_SRC_PORT', 'L4_DST_PORT', 'Label']).rename(columns={'Attack': 'label'})
    working['IPV4_SRC_ADDR'], working['IPV4_DST_ADDR'] = ids['native']
    working['label'] = prep['label_encoder'].transform(working['label'])
    splits = np.load(run / 'split_row_ids.npz', allow_pickle=False)
    data = {}
    for split in ['train', 'test']:
        row_ids = splits[f'{split}_row_id']
        frame = prep['target_encoder'].transform(working.iloc[row_ids].copy())
        x = prep['scaler'].transform(frame[prep['feature_columns']]).astype(np.float32)
        y = working['label'].to_numpy(dtype=np.int64)[row_ids]
        assert x.shape == (len(row_ids), 39) and np.isfinite(x).all()
        data[split] = dict(x=x, y=y, row_id=row_ids)
    assert not np.intersect1d(data['train']['row_id'], data['test']['row_id']).size
    return data, ids, classes


def verify_embedding(run, prefix, split, data, ids):
    emb = torch.load(run / 'embeddings' / f'{prefix}_{split}.pt', map_location='cpu', weights_only=False)
    assert emb['frozen'] and np.array_equal(emb['row_id'], data[split]['row_id'])
    s, d = (v[data[split]['row_id']] for v in ids[emb['topology']])
    nodes = np.unique(np.r_[s, d])
    assert hashlib.sha256('\n'.join(nodes).encode()).hexdigest() == emb['node_name_sha256']
    u, v = emb['flow_source_node'].numpy(), emb['flow_destination_node'].numpy()
    assert np.array_equal(nodes[u], s) and np.array_equal(nodes[v], d)
    z = emb['node_embeddings'].numpy()
    assert z.shape == (len(nodes), 39) and np.isfinite(z).all()
    pair = np.concatenate([z[u], z[v]], axis=1)
    # Incoming arc degree in the symmetrized multigraph; a loop is counted once.
    degree = np.bincount(np.r_[u, v[u != v]], minlength=len(nodes))
    return emb, nodes, pair, degree


def common_node_stats(a, b, an, bn, ad, bd):
    common, ia, ib = np.intersect1d(an, bn, return_indices=True)
    za = a['node_embeddings'].numpy()[ia].astype(np.float64)
    zb = b['node_embeddings'].numpy()[ib].astype(np.float64)
    na, nb = np.linalg.norm(za, axis=1), np.linalg.norm(zb, axis=1)
    valid = na * nb > 0
    cosine = np.einsum('ij,ij->i', za[valid], zb[valid]) / (na[valid] * nb[valid])
    delta = np.linalg.norm(zb - za, axis=1)
    top = np.argsort(ad[ia] + bd[ib])[-10:][::-1]
    return dict(common_endpoints=len(common), cosine_valid_count=int(valid.sum()),
                cosine_mean=float(cosine.mean()), cosine_quantiles=quantiles(cosine),
                l2_difference_quantiles=quantiles(delta),
                relative_l2_difference_quantiles=quantiles(delta[na > 0] / na[na > 0]),
                train_degree_quantiles=quantiles(ad[ia]), test_degree_quantiles=quantiles(bd[ib]),
                highest_incidence_examples=[dict(endpoint=str(common[i]), train_degree=int(ad[ia[i]]),
                    test_degree=int(bd[ib[i]]), train_norm=float(na[i]), test_norm=float(nb[i]),
                    cosine=float(za[i] @ zb[i] / (na[i] * nb[i])) if na[i] * nb[i] else None)
                    for i in top])


def infer(head, pair, x, device, batch=8192):
    out = []
    branch_e2 = branch_x2 = 0.
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            p = torch.from_numpy(pair[start:start + batch]).to(device)
            f = torch.from_numpy(x[start:start + batch]).to(device)
            out.append(head(p, f).cpu().numpy())
            if head.kind == 'mlp_pair_flow':
                w = head.net[0].weight
                e = p @ w[:, :78].T
                a = f @ w[:, 78:].T
                branch_e2 += float(e.double().square().sum())
                branch_x2 += float(a.double().square().sum())
    branch = None
    if head.kind == 'mlp_pair_flow':
        count = len(x) * head.net[0].out_features
        branch = dict(embedding_preactivation_rms=float(np.sqrt(branch_e2 / count)),
                      flow_preactivation_rms=float(np.sqrt(branch_x2 / count)),
                      embedding_over_flow_rms=float(np.sqrt(branch_e2 / branch_x2)) if branch_x2 else None,
                      definition='Separate additive contributions to first hidden layer, excluding bias; descriptive, not causal importance')
    return np.concatenate(out), branch


def readout_audit(record, run, out, data, pairs, classes, groups, device, hidden):
    folder = record['training']['artifact_dir']
    head = Readout(record['head'], len(classes), hidden).to(device)
    head.load_state_dict(torch.load(run / folder / 'head.pt', map_location=device, weights_only=False))
    head.eval()
    before = state_hash(head.state_dict())
    row = {key: record[key] for key in ['topology', 'encoder_state', 'sampling', 'head']}
    row['artifact_dir'] = folder
    row['splits'] = {}
    for split in ['train', 'test']:
        logits, branch = infer(head, pairs[split], data[split]['x'], device)
        result = grouped_metrics(data[split]['y'], logits, classes, groups[split])
        result['first_layer_branch_contributions'] = branch
        row['splits'][split] = result
        if split == 'train':
            dest = out / folder.removeprefix('readouts/')
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest / 'train_predictions.npz', row_id=data[split]['row_id'],
                                y_true=data[split]['y'], logits_original=logits)
        else:
            saved = np.load(run / folder / 'predictions.npz', allow_pickle=False)
            assert np.array_equal(saved['row_id'], data[split]['row_id'])
            assert np.array_equal(saved['y_true'], data[split]['y'])
            compare_saved_metrics(result, record['metrics'])
            identical = np.array_equal(logits, saved['logits_original'])
            diff = np.abs(logits.astype(np.float64) - saved['logits_original'])
            assert identical, 'GPU replay differs from saved logits; investigate before reporting completion'
            row['test_replay'] = dict(bit_identical_logits=identical, maximum_absolute_logit_difference=float(diff.max()),
                                      original_metrics_reproduced=True, original_predictions_unmodified=True)
    assert before == state_hash(head.state_dict())
    row['head_weights_unchanged'] = True
    row['train_test_accuracy_gap'] = row['splits']['train']['overall']['accuracy'] - row['splits']['test']['overall']['accuracy']
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', choices=['cuda'], default='cuda', help='Exact replay uses the pilot CUDA environment')
    args = ap.parse_args()
    run, out, csv_path = Path(args.run).resolve(), Path(args.out).resolve(), Path(args.csv).resolve()
    assert out != run and run not in out.parents, 'Audit output must be outside the original pilot'
    assert not out.exists() or not any(out.iterdir()), 'Use a fresh output directory'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    source_before = baseline_source_hashes()
    m = json.loads((run / 'pilot_results.json').read_text())
    assert not m['stage3_started'] and source_before == m['canonical_baseline_hashes']
    for name, digest in m['canonical_experiment_code_hashes'].items():
        assert source_sha_file(Path(__file__).parent / name) == digest
    artifacts = json.loads((run / 'ARTIFACT_SHA256.json').read_text())['files']
    print(f'Checking {len(artifacts)} original artifacts and byte-exact cache SHA...', flush=True)
    for name, item in artifacts.items():
        assert (run / name).stat().st_size == item['bytes'] and sha_file(run / name) == item['sha256'], name
    assert sha_file(csv_path) == m['data_sha256']
    data, ids, classes = reconstruct(csv_path, run, m)
    groups = {t: {s: pair_groups(*(v[data[s]['row_id']] for v in ids[t]), data[s]['y'])
                  for s in ['train', 'test']} for t in ids}
    report = dict(audit='Frozen-checkpoint full train/test inference and distribution audit',
        started_utc=datetime.now(timezone.utc).isoformat(), original_pilot_commit=m['git_commit'],
        audit_source_sha256=sha_file(__file__), input_data_sha256=m['data_sha256'],
        input_artifact_count=len(artifacts), classes=classes, train_flows=len(data['train']['y']), test_flows=len(data['test']['y']),
        optimizer_steps=0, encoder_training_steps=0, readout_training_steps=0,
        preprocessing_fit_calls=0, stage3_started=False, stage4_started=False,
        graph_policy='Original separately embedded full train/test graphs; no graph reconstruction or encoder forward pass',
        preprocessing_policy='Saved TargetEncoder and StandardScaler transform only; no refit; original supervised target encoding retained',
        statistics_policy='Original row_id flows only. Endpoint-role statistics weight nodes by flow incidence; node statistics count every node once. Class-conditioned statistics describe flows, never assign a single label to a mixed-label node.',
        caveats=['Descriptive post-hoc audit of one seed; test labels used for diagnosis only.',
                 'No new training, normalization, early stopping, hyperparameter selection or causal intervention.',
                 'Separately embedded graphs differ in context and size. Observed distribution shifts alone do not prove the cause of an error.',
                 'Training metrics reuse in-sample target encoding; they are not validation estimates.',
                 'No saved per-step learning curve: original first/last minibatch losses do not establish convergence.'],
        environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                         pandas=pd.__version__, device=torch.cuda.get_device_name(0)),
        feature_stats={}, embedding_stats={}, readouts=[])
    for s in ['train', 'test']:
        report['feature_stats'][s] = matrix_stats(data[s]['x'])
    report['feature_stats']['shift'] = shift(report['feature_stats']['train'], report['feature_stats']['test'])
    for prefix in ['native_0_epochs', 'native_pilot_trained', 'native_default_trained',
                   'random_dst_0_epochs', 'random_dst_pilot_trained']:
        topo = 'random_dst' if prefix.startswith('random_dst') else 'native'
        print(f'Auditing embeddings: {prefix}', flush=True)
        embeddings, names, pairs, degrees = {}, {}, {}, {}
        stat = {'topology': topo}
        for s in ['train', 'test']:
            embeddings[s], names[s], pairs[s], degrees[s] = verify_embedding(run, prefix, s, data, ids)
            stat[s] = dict(nodes=matrix_stats(embeddings[s]['node_embeddings'].numpy()),
                           source=matrix_stats(pairs[s][:, :39]), destination=matrix_stats(pairs[s][:, 39:]),
                           pair=matrix_stats(pairs[s]), class_conditional={})
            for i, c in enumerate(classes):
                stat[s]['class_conditional'][c] = matrix_stats(pairs[s][data[s]['y'] == i])
        assert embeddings['train']['encoder_hash'] == embeddings['test']['encoder_hash']
        stat['shift'] = {role: shift(stat['train'][role], stat['test'][role])
                         for role in ['nodes', 'source', 'destination', 'pair']}
        stat['class_conditional_shift'] = {c: shift(stat['train']['class_conditional'][c], stat['test']['class_conditional'][c]) for c in classes}
        stat['common_endpoints'] = common_node_stats(embeddings['train'], embeddings['test'], names['train'], names['test'], degrees['train'], degrees['test'])
        report['embedding_stats'][prefix] = stat
        records = [r for r in m['results'] if r['head'] != 'mlp_flow_only' and
                   ('native_default_trained' if r['sampling'] == 'default' else r['topology'] + '_' + r['encoder_state']) == prefix]
        assert len(records) == 3
        for record in records:
            r = readout_audit(record, run, out, data, pairs, classes, groups[topo], args.device, m['pilot_config']['hidden'])
            report['readouts'].append(r)
            print(f'  {record["head"]}: train={r["splits"]["train"]["overall"]["accuracy"]:.6f} test={r["splits"]["test"]["overall"]["accuracy"]:.6f}', flush=True)
        del embeddings, names, pairs, degrees
    zeros = {s: np.zeros((len(data[s]['y']), 78), dtype=np.float32) for s in ['train', 'test']}
    flow = next(r for r in m['results'] if r['head'] == 'mlp_flow_only')
    r = readout_audit(flow, run, out, data, zeros, classes, groups['native'], args.device, m['pilot_config']['hidden'])
    r['shared_graph_free_control'] = True
    report['readouts'].append(r)
    assert len(report['readouts']) == 16
    print('Rechecking original artifact hashes after inference...', flush=True)
    for name, item in artifacts.items():
        assert sha_file(run / name) == item['sha256'], name
    assert baseline_source_hashes() == source_before
    report.update(verified=True, original_artifacts_unchanged=True, original_baseline_unchanged=True,
                  readouts_verified=16, all_test_replays_bit_identical=True,
                  wall_seconds=time.perf_counter() - started,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    write_json(out / 'audit_results.json', report)
    fields = ['topology', 'encoder_state', 'sampling', 'head', 'split', 'support',
              'accuracy', 'macro_f1', 'weighted_f1', 'benign_fpr', 'cross_entropy']
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in report['readouts']:
            for s in ['train', 'test']:
                w.writerow({**{k: r[k] for k in ['topology', 'encoder_state', 'sampling', 'head']},
                            'split': s, **{k: r['splits'][s]['overall'][k] for k in fields[5:]}})
    write_json(out / 'status.json', dict(status='complete_awaiting_review', optimizer_steps=0,
                                       stage3_started=False, stage4_started=False))
    print(json.dumps({k: report[k] for k in ['verified', 'readouts_verified', 'all_test_replays_bit_identical', 'optimizer_steps', 'wall_seconds']}), flush=True)


if __name__ == '__main__':
    main()
