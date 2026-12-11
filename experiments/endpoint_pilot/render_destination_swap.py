"""Render the verified destination-input diagnostic as an English offline report."""
import argparse
import csv
import html
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', required=True)
    ap.add_argument('--verification', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    j = json.loads(Path(args.results).read_text())
    v = json.loads(Path(args.verification).read_text())
    assert j['verified'] and v['verified'] and not j['optimizer_steps']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def pct(x):
        return 'N/A (no benign rows)' if x is None else f'{100*x:.2f}%'

    def table(headers, rows):
        def row(values, tag='td'):
            return '<tr>'+''.join(f'<{tag}>{html.escape(str(x))}</{tag}>' for x in values)+'</tr>'
        return '<div class="scroll"><table><thead>'+row(headers, 'th')+'</thead><tbody>'+''.join(row(r) for r in rows)+'</tbody></table></div>'

    def label(r):
        return 'Untrained encoder control' if r['prefix'] == 'native_0_epochs' else 'Matched-trained encoder'

    trained = next(r for r in j['results'] if r['prefix'] == 'native_pilot_trained')
    control = next(r for r in j['results'] if r['prefix'] == 'native_0_epochs')
    main_rows, metric_rows, vector_rows, dos_rows, validation_rows = [], [], [], [], []
    detail = []
    flat = []
    for r in j['results']:
        a, b = r['baseline'], r['counterfactual']
        changes = r['prediction_changes']
        main_rows.append([label(r), pct(a['target']['accuracy']), pct(b['target']['accuracy']),
                          pct(a['overall']['accuracy']), pct(b['overall']['accuracy']),
                          f'{changes["corrected"]:,}', f'{changes["harmed"]:,}'])
        for condition in ['baseline', 'counterfactual']:
            for cohort in ['overall', 'target', 'outside']:
                z = r[condition][cohort]
                metric_rows.append([label(r), condition, cohort, f'{z["support"]:,}', pct(z['accuracy']),
                                    pct(z['macro_f1']), pct(z['benign_fpr']), f'{z["cross_entropy"]:.5f}'])
                flat.append(dict(encoder=r['prefix'], condition=condition, cohort=cohort,
                                 **{k: z[k] for k in ['support', 'accuracy', 'macro_f1', 'weighted_f1', 'benign_fpr', 'cross_entropy']}))
        z = r['replacement']
        vector_rows.append([label(r), f'{z["test_norm"]:.5f}', f'{z["train_norm"]:.5f}', f'{z["cosine"]:.5f}',
                            r['changed_destination_coordinates']])
        dos_rows.append([label(r), r['baseline']['target']['per_class']['DoS']['support'],
                         pct(r['baseline']['target']['per_class']['DoS']['recall']),
                         pct(r['counterfactual']['target']['per_class']['DoS']['recall'])])
        validation_rows.append([label(r), r['original_test_logits_bit_identical'], r['identity_logits_bit_identical'],
                                r['outside_target_logits_bit_identical'], r['source_inputs_unchanged'],
                                r['flow_features_unchanged'], r['head_weights_unchanged']])
        class_rows, group_rows = [], []
        for condition in ['baseline', 'counterfactual']:
            for cohort in ['overall', 'target', 'outside']:
                for c, m in r[condition][cohort]['per_class'].items():
                    class_rows.append([condition, cohort, c, m['support'], pct(m['precision']), pct(m['recall']), pct(m['f1-score'])])
            for g, m in r[condition]['pair_groups'].items():
                group_rows.append([condition, g, m['support'], pct(m['accuracy']), pct(m['macro_f1']), pct(m['benign_fpr'])])
        confusions = ''
        for condition in ['baseline', 'counterfactual']:
            matrix = r[condition]['target']['confusion_matrix']
            confusions += '<p>Target confusion matrix: '+condition+'; rows are true classes, columns are predictions.</p>'
            confusions += table(['True / predicted']+j['classes'], [[c]+matrix[i] for i, c in enumerate(j['classes'])])
        transitions = table(['Before / after']+j['classes'], [[c]+r['prediction_changes']['target_class_transition_matrix'][i] for i, c in enumerate(j['classes'])])
        detail.append('<details><summary>'+label(r)+': class, pair-group and transition details</summary>'+table(
            ['Condition', 'Cohort', 'Class', 'Support', 'Precision', 'Recall', 'F1'], class_rows)+table(
            ['Condition', 'Unordered pair group', 'Flows', 'Accuracy', 'Macro-F1', 'Benign FPR'], group_rows)+
            confusions+'<p>Target prediction transition matrix; it includes both corrected and harmed predictions.</p>'+transitions+'</details>')
    after = trained['counterfactual']['overall']
    bounds = max(x['fp32_bound_max_ratio'] for x in v['numeric_replay'])
    disagreements = sum(x['fp64_predicted_class_disagreements'] for x in v['numeric_replay'])
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NEGSC - frozen destination-input substitution</title><style>body{max-width:1220px;margin:36px auto;padding:0 24px;font:17px/1.8 system-ui,Arial,sans-serif;color:#19363d}h1{font-size:33px;line-height:1.3}h2{font-size:23px;border-top:1px solid #d5e0dc;padding-top:22px;margin-top:35px}aside{background:#edf5f1;border-left:5px solid #217369;padding:18px}.warn{background:#fff3df;border-color:#b57a23}table{border-collapse:collapse;width:100%;font:13px/1.65 system-ui}th,td{text-align:left;padding:9px;border-bottom:1px solid #d5e0dc;vertical-align:top}th{background:#ecf2ef}.scroll{overflow-x:auto}details{border:1px solid #d5e0dc;padding:13px;margin:13px 0}summary{cursor:pointer;font-weight:bold}a{color:#086d7b}code{font:.9em Consolas,monospace}footer{margin-top:35px;border-top:1px solid #d5e0dc;padding-top:18px;font-size:14px;color:#52686e}</style>
<p>9 December 2026 - exploratory frozen-weight diagnostic</p><h1>Replacing one destination input removes most of the targeted errors</h1>
<aside>Zero optimizer steps. Saved readout weights, all flow features and all source embeddings are unchanged. Only the destination-role input of flows ending at 192.168.100.5:80 is substituted. Stage 3 and Stage 4 remain stopped.</aside>
<aside class="warn">This is a counterfactual input diagnostic, not a new benchmark result or an implemented repair. The substituted input mixes the test source embedding with a training-graph destination embedding. It need not correspond to a graph that could produce both embeddings simultaneously.</aside>
<h2>Fixed protocol</h2><p>The target was selected in the preceding post-hoc destination audit and fixed before execution. We ran exactly two saved native encoder/readout pairs: the untrained-encoder control and the matched-trained encoder, each with its own frozen <code>MLP([h_u,h_v,x_i])</code>. These are flow-aware experimental readouts, not the original endpoint-only linear classifier.</p>
<p>For all 96,470 original test flows whose destination is the fixed target, replace only <code>h_v(test graph)</code> with <code>h_v(train graph)</code> from the same encoder. Leave <code>h_u</code>, <code>x_i</code>, labels, row order and head parameters unchanged. All 242,872 other test flows retain their original inputs. Flows with the target only as their source are not modified.</p>
<h2>Main result</h2>'''
    page += table(['Encoder/readout pair', 'Target before', 'Target after', 'Overall before', 'Overall after', 'Corrected', 'Harmed'], main_rows)
    page += f'''<p>For the matched-trained pipeline, the substitution corrects {trained['prediction_changes']['corrected']:,} previously wrong predictions and harms {trained['prediction_changes']['harmed']:,} previously correct ones. Net recovery is {trained['prediction_changes']['corrected']-trained['prediction_changes']['harmed']:,} flows. Outside-target logits remain identical bit for bit.</p>
<p>The untrained control has a small accuracy change, but this does not mean all its metrics are invariant: its Benign FPR changes from {pct(control['baseline']['overall']['benign_fpr'])} to {pct(control['counterfactual']['overall']['benign_fpr'])}. Full class metrics and support counts are retained below.</p>
<h2>What changed for DoS at this destination?</h2>'''
    page += table(['Encoder/readout pair', 'True DoS flows', 'Recall before', 'Recall after'], dos_rows)
    page += '<p>The largest trained-head prediction transition is DDoS to DoS. This transition count includes both corrected DoS cases and harmed cases; use the confusion matrices below rather than treating every changed prediction as a correction.</p>'
    page += '<h2>Supported conclusion</h2><p>Within this fixed trained pipeline, changing only one destination-role input component is sufficient to remove most of the localized errors. The harmful behavior depends on the destination vector supplied to the frozen readout. The contrast with the untrained control shows different sensitivity in the two saved encoder/readout pairs; their readout weights are different, so this does not isolate encoder weights from readout learning.</p>'
    page += f'<p>The counterfactual still has overall Macro-F1 {pct(after["macro_f1"])} and Benign FPR {pct(after["benign_fpr"])}. It does not solve all classes or establish superiority to the graph-free baseline. It is not a generally validated inference procedure.</p>'
    page += '<h2>What remains unresolved?</h2><p>This intervention changes both the direction and magnitude of the destination vector. It does not prove a norm-only explanation, identify the flow messages that produced the vector, establish an attention/outlier mechanism, demonstrate an error in graph construction, or show multi-seed robustness. The target was selected after observing errors, so this is exploratory evidence and no tuning or model selection follows from its test score.</p>'
    page += table(['Encoder/readout pair', 'Original test norm', 'Replacement train norm', 'Cosine', 'Changed destination coordinates'], vector_rows)
    page += '<h2>Complete cohort metrics</h2><p>Macro-F1 uses the same fixed five-class list, including classes absent from a cohort. Compare before and after within the same cohort. Benign FPR is undefined when a cohort has no benign flows.</p>'
    page += table(['Encoder/readout pair', 'Condition', 'Cohort', 'Flows', 'Accuracy', 'Macro-F1', 'Benign FPR', 'Mean CE'], metric_rows)
    page += '<h2>Immutability and replay checks</h2>'+table(
        ['Encoder/readout pair', 'Original replay exact', 'Identity exact', 'Outside logits exact', 'Source fixed', 'Flow fixed', 'Head fixed'], validation_rows)
    page += f'<p>All 106 original pilot artifact hashes were unchanged before and after execution. Local checks verified all 13 transferred artifact hashes, rebuilt exact input hashes from the original CSV and saved preprocessing, and independently reproduced 24 cohort/group metric sets with scikit-learn/SciPy. NumPy FP64 replay with original weights verified all baseline and counterfactual logits against propagated FP32 rounding bounds; maximum observed error was {bounds:.5f} of its bound. FP64 versus saved FP32 predicted-class differences across these replays: {disagreements}.</p>'
    page += f'<p>Server execution took {j["wall_seconds"]:.2f} seconds; peak CUDA allocated {j["peak_cuda_allocated_bytes"]/2**20:.2f} MiB, reserved {j["peak_cuda_reserved_bytes"]/2**20:.2f} MiB. No encoder forward pass, fitting or readout update was performed.</p>'
    page += '<h2>Detailed evidence</h2>'+''.join(detail)
    page += '''<h2>Next question for joint review</h2><p>Why does the trained encoder produce this test vector, and why is its readout sensitive to it? A possible next diagnostic is to trace the saved encoder's attention and message contributions for this endpoint across the training and test graphs, then define a controlled mechanism test. No such attention experiment was executed here.</p>
<h2>Files</h2><p><a href="../../outputs_lab/endpoint_destination_swap_2026-12-09/destination_swap_results.json">Full results</a> | <a href="summary.csv">Summary CSV</a> | <a href="local_verification.json">Independent local verification</a> | <a href="transfer_verification.json">Transfer checksums</a> | <a href="../../outputs_lab/endpoint_destination_swap_2026-12-09/protocol.json">Executed fixed protocol</a> | <a href="../../experiments/endpoint_pilot/destination_swap.py">Experiment source</a> | <a href="../../outputs_lab/endpoint_destination_swap_2026-12-09/ARTIFACT_SHA256.json">Artifact checksum manifest</a> | <a href="../endpoint_train_test_audit_2026-12-09/NEGSC_train_test_audit.html">Preceding train/test audit</a></p>
<footer>Stopped for review. Original baseline and pilot artifacts are unchanged; Stage 3 and Stage 4 were not started.</footer></html>'''
    (out/'NEGSC_destination_swap_review.html').write_text(page, encoding='utf-8')
    with (out/'summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    print(out/'NEGSC_destination_swap_review.html')


if __name__ == '__main__':
    main()
