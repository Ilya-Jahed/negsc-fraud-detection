"""Frozen-weight, single-destination input substitution; no training or fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .core import (Readout, baseline_source_hashes, pair_groups, sha_file,
                   source_sha_file, state_hash, write_json)
from .train_test_audit import (compare_saved_metrics, grouped_metrics, infer,
                               metrics, reconstruct, verify_embedding)

PROTOCOL = Path(__file__).with_name('destination_swap_protocol.json')


def substitute_destination(pair, mask, vector, width=39):
    pair, mask, vector = np.asarray(pair), np.asarray(mask), np.asarray(vector)
    if pair.ndim != 2 or pair.shape[1] != 2 * width:
        raise ValueError('Expected source/destination pair matrix')
    if mask.dtype != np.bool_ or mask.shape != (len(pair),) or vector.shape != (width,):
        raise ValueError('Invalid target mask or replacement shape')
    if vector.dtype != pair.dtype or not np.isfinite(vector).all():
        raise ValueError('Replacement must have the same finite floating dtype')
    changed = pair.copy()
    changed[mask, width:] = vector
    return changed


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def self_checks():
    """Hand-check the intervention boundary and reject ambiguous broadcasting."""
    original = np.arange(16, dtype=np.float32).reshape(4, 4)
    saved = original.copy()
    mask = np.array([False, True, True, False])
    replacement = np.array([101, 102], dtype=np.float32)
    actual = substitute_destination(original, mask, replacement, width=2)
    expected = original.copy()
    expected[1:3, 2:] = replacement
    assert np.array_equal(actual, expected) and np.array_equal(original, saved)
    assert not np.shares_memory(actual, original)
    same = np.array([[1, 2, 8, 9], [3, 4, 8, 9]], dtype=np.float32)
    assert np.array_equal(substitute_destination(same, np.ones(2, dtype=bool), same[0, 2:], 2), same)
    assert np.array_equal(substitute_destination(original, np.zeros(4, dtype=bool), replacement, 2), original)
    for badmask, badvector in [(mask.astype(int), replacement), (mask, replacement[:1])]:
        try:
            substitute_destination(original, badmask, badvector, 2)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid intervention boundary accepted')
    return dict(passed=True, checks=['Exact destination-only substitution', 'Original inputs not mutated',
                'No shared writable pair memory', 'Identity replacement', 'Empty-mask identity',
                'Integer-mask rejection', 'Wrong-vector-size rejection'])


def compare_conditions(y, baseline, counterfactual, classes, mask, groups):
    conditions = {}
    for name, logits in [('baseline', baseline), ('counterfactual', counterfactual)]:
        conditions[name] = dict(
            overall=metrics(y, logits, classes),
            target=metrics(y[mask], logits[mask], classes),
            outside=metrics(y[~mask], logits[~mask], classes),
            pair_groups={k: metrics(y[groups[k]], logits[groups[k]], classes)
                         for k in ['single', 'repeated', 'conflict']})
    p, q = baseline.argmax(1), counterfactual.argmax(1)
    k = len(classes)
    corrected = int(((p != y) & (q == y)).sum())
    harmed = int(((p == y) & (q != y)).sum())
    assert corrected - harmed == int((q == y).sum() - (p == y).sum())
    conditions['prediction_changes'] = dict(
        changed=int((p != q).sum()), corrected=corrected, harmed=harmed,
        changed_but_still_wrong=int(((p != q) & (p != y) & (q != y)).sum()),
        unchanged_correct=int(((p == q) & (q == y)).sum()),
        unchanged_wrong=int(((p == q) & (q != y)).sum()),
        changed_outside_target=int((p[~mask] != q[~mask]).sum()),
        maximum_absolute_logit_change=float(np.abs(baseline.astype(np.float64) - counterfactual).max()),
        class_transition_matrix=np.bincount(p * k + q, minlength=k*k).reshape(k, k).tolist(),
        target_class_transition_matrix=np.bincount(p[mask] * k + q[mask], minlength=k*k).reshape(k, k).tolist())
    return conditions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run')
    ap.add_argument('--csv')
    ap.add_argument('--out')
    ap.add_argument('--self-check', action='store_true')
    args = ap.parse_args()
    checks = self_checks()
    if args.self_check:
        print(json.dumps(checks, indent=2))
        return
    assert args.run and args.csv and args.out
    run, out, csv_path = Path(args.run).resolve(), Path(args.out).resolve(), Path(args.csv).resolve()
    assert run != out and run not in out.parents
    assert not out.exists() or not any(out.iterdir()), 'Use a fresh output directory'
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(PROTOCOL.read_text())
    assert cfg['prefixes'] == ['native_0_epochs', 'native_pilot_trained']
    assert cfg['target_endpoint'] == '192.168.100.5:80' and cfg['readout'] == 'mlp_pair_flow'
    assert not cfg['training_steps'] and not cfg['stage3'] and not cfg['stage4']
    write_json(out/'protocol.json', cfg)
    assert torch.cuda.is_available(), 'Exact baseline replay requires the verified CUDA environment'
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    manifest = json.loads((run/'pilot_results.json').read_text())
    source_before = baseline_source_hashes()
    assert source_before == manifest['canonical_baseline_hashes'] and not manifest['stage3_started']
    for name, digest in manifest['canonical_experiment_code_hashes'].items():
        assert source_sha_file(Path(__file__).parent/name) == digest
    input_files = json.loads((run/'ARTIFACT_SHA256.json').read_text())['files']
    print(f'Verifying {len(input_files)} original artifacts and input CSV...', flush=True)
    for name, item in input_files.items():
        assert (run/name).stat().st_size == item['bytes'] and sha_file(run/name) == item['sha256'], name
    assert sha_file(csv_path) == manifest['data_sha256']
    data, ids, classes = reconstruct(csv_path, run, manifest)
    rows = data['test']['row_id']
    x, y = data['test']['x'], data['test']['y']
    native_source, native_dest = ids['native']
    mask = native_dest[rows] == cfg['target_endpoint']
    assert len(rows) == cfg['original_test_flows'] and int(mask.sum()) == cfg['target_original_flows']
    assert not np.intersect1d(rows, data['train']['row_id']).size
    groups = pair_groups(native_source[rows], native_dest[rows], y)
    immutable = dict(flow_features=array_sha(x), labels=array_sha(y), row_id=array_sha(rows), target_mask=array_sha(mask))
    report = dict(experiment=cfg['experiment'], started_utc=datetime.now(timezone.utc).isoformat(),
        protocol=cfg, protocol_sha256=sha_file(PROTOCOL), audit_source_sha256=sha_file(__file__),
        helper_source_sha256=sha_file(Path(__file__).with_name('train_test_audit.py')),
        original_pilot_commit=manifest['git_commit'], input_data_sha256=manifest['data_sha256'],
        input_artifacts_verified=len(input_files), classes=classes, original_test_flows=len(rows),
        target_original_flows=int(mask.sum()), outside_original_flows=int((~mask).sum()),
        immutable_input_sha256=immutable, optimizer_steps=0, encoder_forward_passes=0,
        preprocessing_fit_calls=0, stage3_started=False, stage4_started=False,
        self_checks=checks, results=[],
        caveats=[cfg['interpretation'],
                 'Only the destination-role input of target-bound flows is changed. Flows with this endpoint only as source are unchanged.',
                 'Untrained and trained controls each use their own saved readout and their own encoder coordinates.',
                 'This mixes source/test and destination/train contexts; it does not reconstruct a natural graph or validate a deployment method.'])
    for prefix in cfg['prefixes']:
        print(f'Running frozen destination substitution: {prefix}', flush=True)
        train_emb, train_names, _, _ = verify_embedding(run, prefix, 'train', data, ids)
        test_emb, test_names, pair, _ = verify_embedding(run, prefix, 'test', data, ids)
        assert train_emb['encoder_hash'] == test_emb['encoder_hash']
        ti = np.flatnonzero(train_names == cfg['target_endpoint'])
        vi = np.flatnonzero(test_names == cfg['target_endpoint'])
        assert len(ti) == len(vi) == 1
        train_vector = train_emb['node_embeddings'][int(ti[0])].numpy().copy()
        test_vector = test_emb['node_embeddings'][int(vi[0])].numpy().copy()
        assert np.array_equal(mask, test_emb['flow_destination_node'].numpy() == vi[0])
        assert np.array_equal(pair[mask, 39:], np.broadcast_to(test_vector, (mask.sum(), 39)))
        baseline_input_hash = array_sha(pair)
        source_hash = array_sha(pair[:, :39])
        identity = substitute_destination(pair, mask, test_vector)
        assert np.array_equal(identity, pair)
        altered = substitute_destination(pair, mask, train_vector)
        assert np.array_equal(altered[:, :39], pair[:, :39]) and np.array_equal(altered[~mask], pair[~mask])
        assert np.array_equal(altered[mask, 39:], np.broadcast_to(train_vector, (mask.sum(), 39)))
        assert np.any(train_vector != test_vector)
        record = next(r for r in manifest['results'] if r['training']['artifact_dir'] == f'readouts/{prefix}/mlp_pair_flow')
        head = Readout('mlp_pair_flow', len(classes), manifest['pilot_config']['hidden']).to('cuda')
        head.load_state_dict(torch.load(run/record['training']['artifact_dir']/'head.pt', map_location='cuda', weights_only=False))
        head.eval().requires_grad_(False)
        head_before = state_hash(head.state_dict())
        baseline, baseline_branch = infer(head, pair, x, 'cuda', cfg['inference_batch_size'])
        saved = np.load(run/record['training']['artifact_dir']/'predictions.npz', allow_pickle=False)
        assert np.array_equal(saved['row_id'], rows) and np.array_equal(saved['y_true'], y)
        assert np.array_equal(baseline, saved['logits_original']), 'Original baseline replay is not exact'
        compare_saved_metrics(grouped_metrics(y, baseline, classes, groups), record['metrics'])
        identity_logits, _ = infer(head, identity, x, 'cuda', cfg['inference_batch_size'])
        assert np.array_equal(identity_logits, baseline), 'Identity replacement changed logits'
        counterfactual, counter_branch = infer(head, altered, x, 'cuda', cfg['inference_batch_size'])
        assert np.array_equal(counterfactual[~mask], baseline[~mask]), 'Outside-target logits changed'
        assert state_hash(head.state_dict()) == head_before
        assert array_sha(pair) == baseline_input_hash and array_sha(altered[:, :39]) == source_hash
        assert immutable == dict(flow_features=array_sha(x), labels=array_sha(y), row_id=array_sha(rows), target_mask=array_sha(mask))
        stats = compare_conditions(y, baseline, counterfactual, classes, mask, groups)
        folder = out/prefix
        folder.mkdir()
        np.savez_compressed(folder/'predictions.npz', row_id=rows, y_true=y, target_mask=mask,
                            logits_baseline=baseline, logits_counterfactual=counterfactual,
                            logits_identity=identity_logits)
        np.savez_compressed(folder/'replacement_vectors.npz', train_target_embedding=train_vector,
                            original_test_target_embedding=test_vector)
        stats.update(prefix=prefix, original_artifact_dir=record['training']['artifact_dir'],
            encoder_sha256=train_emb['encoder_hash'], head_state_sha256=head_before,
            head_weights_unchanged=True, original_test_logits_bit_identical=True,
            identity_logits_bit_identical=True, outside_target_logits_bit_identical=True,
            source_inputs_unchanged=True, flow_features_unchanged=True,
            original_pair_sha256=baseline_input_hash, counterfactual_pair_sha256=array_sha(altered),
            source_pair_sha256=source_hash, changed_destination_coordinates=int(np.count_nonzero(altered[:, 39:] != pair[:, 39:])),
            replacement=dict(train_node_index=int(ti[0]), test_node_index=int(vi[0]),
                original_test_vector=test_vector.tolist(), train_vector=train_vector.tolist(),
                train_norm=float(np.linalg.norm(train_vector.astype(np.float64))),
                test_norm=float(np.linalg.norm(test_vector.astype(np.float64))),
                cosine=float(train_vector.astype(np.float64) @ test_vector.astype(np.float64) /
                             (np.linalg.norm(train_vector.astype(np.float64))*np.linalg.norm(test_vector.astype(np.float64))))),
            branch_contributions=dict(baseline=baseline_branch, counterfactual=counter_branch))
        report['results'].append(stats)
        write_json(folder/'result.json', stats)
        print(json.dumps(dict(prefix=prefix,
            target_accuracy_before=stats['baseline']['target']['accuracy'],
            target_accuracy_after=stats['counterfactual']['target']['accuracy'],
            overall_accuracy_before=stats['baseline']['overall']['accuracy'],
            overall_accuracy_after=stats['counterfactual']['overall']['accuracy'],
            changes=stats['prediction_changes'])), flush=True)
        del train_emb, test_emb, pair, altered, identity, head
    for name, item in input_files.items():
        assert sha_file(run/name) == item['sha256'], name
    assert baseline_source_hashes() == source_before
    report.update(verified=True, original_input_artifacts_unchanged=True, original_baseline_unchanged=True,
                  wall_seconds=time.perf_counter()-started,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    write_json(out/'destination_swap_results.json', report)
    write_json(out/'status.json', dict(status='complete_awaiting_review', optimizer_steps=0,
                                      stage3_started=False, stage4_started=False))
    print(f'COMPLETE: verified, zero training steps, wall={report["wall_seconds"]:.2f}s', flush=True)


if __name__ == '__main__':
    main()
