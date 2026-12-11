"""Render the verified inference-only audit as an offline review document."""
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--audit', required=True)
    ap.add_argument('--verification', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    audit = Path(args.audit).resolve()
    out = Path(args.out).resolve()
    j = json.loads(audit.read_text())
    v = json.loads(Path(args.verification).read_text())
    assert j['verified'] and v['verified'] and not j['optimizer_steps']
    out.mkdir(parents=True, exist_ok=True)

    def pct(x):
        return '—' if x is None else f'{100*x:.2f}%'

    def table(headers, rows):
        def row(values, tag='td'):
            return '<tr>' + ''.join(f'<{tag}>{html.escape(str(x))}</{tag}>' for x in values) + '</tr>'
        return '<div class="scroll"><table><thead>' + row(headers, 'th') + '</thead><tbody>' + ''.join(row(r) for r in rows) + '</tbody></table></div>'

    selected = [r for r in j['readouts'] if r['head'] in ['mlp_pair_flow', 'mlp_flow_only']]
    labels = ['native / 0 epochs', 'native / trained matched', 'native / trained default',
              'random_dst / 0 epochs', 'random_dst / trained', 'flow only']
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5), constrained_layout=True)
    y = np.arange(len(selected))
    for offset, split, color, label in [(-.18, 'train', '#437fbb', 'Train'), (.18, 'test', '#d9823c', 'Test')]:
        values = [100*r['splits'][split]['overall']['accuracy'] for r in selected]
        axes[0].barh(y+offset, values, height=.32, label=label, color=color)
    axes[0].set(yticks=y, yticklabels=labels, xlim=(0, 100), xlabel='Accuracy (%)', title='Frozen readouts with flow features')
    axes[0].invert_yaxis()
    axes[0].legend(loc='lower left')
    axes[0].grid(axis='x', alpha=.2)
    prefixes = list(j['embedding_stats'])
    for offset, split, color, label in [(-.18, 'train', '#437fbb', 'Train'), (.18, 'test', '#d9823c', 'Test')]:
        values = [j['embedding_stats'][p][split]['pair']['l2_norm_mean'] for p in prefixes]
        axes[1].barh(np.arange(5)+offset, values, height=.32, label=label, color=color)
    axes[1].set(yticks=np.arange(5), yticklabels=labels[:5], xlabel='Mean endpoint-pair L2 norm (log scale)',
                title='Flow-weighted embedding magnitude')
    axes[1].set_xscale('log')
    axes[1].invert_yaxis()
    axes[1].grid(axis='x', alpha=.2)
    fig.savefig(out/'train_test_comparison.png', dpi=170)
    fig.savefig(out/'train_test_comparison.svg')
    plt.close(fig)

    overview = []
    for r in selected:
        a, b = [r['splits'][s]['overall'] for s in ['train', 'test']]
        overview.append([r['artifact_dir'].removeprefix('readouts/'), pct(a['accuracy']), pct(b['accuracy']),
                         f'{100*(a["accuracy"]-b["accuracy"]):+.2f}', f'{a["cross_entropy"]:.4f}', f'{b["cross_entropy"]:.4f}'])
    allrows = []
    details = []
    for r in j['readouts']:
        title = r['artifact_dir'].removeprefix('readouts/')
        for split in ['train', 'test']:
            o = r['splits'][split]['overall']
            allrows.append([title, split, pct(o['accuracy']), pct(o['macro_f1']), pct(o['benign_fpr']), f'{o["cross_entropy"]:.4f}'])
        rows = []
        for c in j['classes']:
            for split in ['train', 'test']:
                o = r['splits'][split]['overall']['per_class'][c]
                rows.append([c, split, o['support'], pct(o['precision']), pct(o['recall']), pct(o['f1-score']), f'{o["cross_entropy"]:.4f}'])
        group_rows = []
        for split in ['train', 'test']:
            for g in ['single', 'repeated', 'conflict']:
                o = r['splits'][split][g]
                group_rows.append([split, g, o['support'], pct(o.get('accuracy')), pct(o.get('macro_f1')), pct(o.get('benign_fpr'))])
        details.append('<details><summary dir="ltr">'+html.escape(title)+'</summary>'+table(
            ['Class', 'Split', 'Flows', 'Precision', 'Recall', 'F1', 'Mean CE'], rows)+table(
            ['Split', 'Pair group', 'Flows', 'Accuracy', 'Macro-F1', 'Benign FPR'], group_rows)+'</details>')
    shifts = []
    norms = []
    common = []
    conditional = []
    for prefix, s in j['embedding_stats'].items():
        for role in ['source', 'destination', 'pair']:
            z = s['shift'][role]
            shifts.append([prefix, role, f'{z["mean_shift_l2_over_train_std_l2"]:.4f}',
                           f'{z["test_over_train_total_variance"]:.2f}', f'{z["test_over_train_mean_norm"]:.3f}'])
        for split in ['train', 'test']:
            z = s[split]['pair']
            norms.append([prefix, split, f'{z["l2_norm_mean"]:.3f}', f'{z["l2_norm_quantiles"]["0.5"]:.3f}',
                          f'{z["l2_norm_quantiles"]["0.99"]:.3f}', f'{z["l2_norm_quantiles"]["1"]:.3f}', f'{z["effective_rank"]:.3f}'])
        for item in s['common_endpoints']['highest_incidence_examples']:
            common.append([prefix, item['endpoint'], item['train_degree'], item['test_degree'],
                           f'{item["train_norm"]:.3f}', f'{item["test_norm"]:.3f}', f'{item["cosine"]:.4f}' if item['cosine'] is not None else '—'])
        for c, z in s['class_conditional_shift'].items():
            conditional.append([prefix, c, f'{z["mean_shift_l2_over_train_std_l2"]:.4f}',
                                f'{z["test_over_train_total_variance"]:.2f}', f'{z["test_over_train_mean_norm"]:.3f}'])
    branch = []
    for r in selected:
        if r['head'] != 'mlp_pair_flow':
            continue
        branch.append([r['artifact_dir'].removeprefix('readouts/'), *[f'{r["splits"][s]["first_layer_branch_contributions"]["embedding_over_flow_rms"]:.3f}' for s in ['train', 'test']]])
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NEGSC - frozen train/test audit</title><style>body{max-width:1220px;margin:35px auto;padding:0 24px;font:17px/1.8 system-ui,Arial,sans-serif;color:#19363d}h1{font-size:32px;line-height:1.35}h2{font-size:23px;margin-top:35px;border-top:1px solid #d5e0dc;padding-top:22px}aside{background:#edf5f1;border-left:5px solid #217369;padding:18px}.warn{background:#fff3df;border-color:#b57a23}a{color:#086d7b}table{border-collapse:collapse;width:100%;font:13px/1.65 system-ui}th,td{text-align:left;padding:9px;border-bottom:1px solid #d5e0dc;vertical-align:top}th{background:#ecf2ef}.scroll{overflow-x:auto}details{border:1px solid #d5e0dc;padding:13px;margin:13px 0}summary{cursor:pointer;font-weight:bold}img{width:100%;height:auto}footer{margin-top:35px;padding-top:18px;border-top:1px solid #d5e0dc;font-size:14px;color:#52686e}</style>
<p>9 December 2026 - inference-only audit after the single-seed pilot</p><h1>The native performance gap appears mainly when transferring to the test graph</h1>
<aside>No training was performed: zero optimizer steps, zero encoder updates and zero readout updates. Saved preprocessing objects were transformed without refitting. All 16 distinct readouts reproduced the original test logits bit for bit. Stage 3 and Stage 4 remain stopped.</aside>
<p>All 791,797 training flows and 339,342 test flows were evaluated by original CSV row_id; reverse message-passing arcs were not additional samples. The four flow-only records in the original manifest share one fitted model, so its 19 condition records correspond to 16 distinct readouts.</p>
<h2>Main finding and its limits</h2><p>For native with the flow-aware MLP, full-training accuracy is approximately 98.4% for the untrained, matched-trained and default-trained encoders. Test accuracy is respectively 95.12%, 79.99% and 85.25%. The large gap occurs in generalization to the separate test graph. This does not support a simple claim that this readout failed to fit the training data. It does not establish optimal convergence, exclude overfitting, or identify the cause of the gap.</p>
<p>The native distribution change is concentrated in destination embeddings. For matched training, the mean endpoint-pair norm changes from 54.80 to 230.50, and total variance is approximately 83.21 times larger on test. Random-destination mean norms change by about 1%, although its variance and extreme tails also change.</p>
<aside class="warn">This is a descriptive, single-seed audit. Co-occurring embedding changes and performance gaps do not establish causation. Raw-feature outliers, graph size and composition, attention, and readout optimization have not been separated by controlled interventions.</aside>
<h2>Direct train/test comparison</h2><img src="train_test_comparison.png" alt="Train/test accuracy and endpoint embedding mean norms"><p><a href="train_test_comparison.svg">Exportable SVG figure</a></p>'''
    page += table(['Frozen readout', 'Train accuracy', 'Test accuracy', 'Train-test pp', 'Train CE', 'Test CE'], overview)
    page += '<h2>Distribution shifts and large tails</h2><p>Source and destination statistics are weighted by original flow incidence. An endpoint therefore contributes once for each flow in which it occupies that role. Separate unweighted node statistics are retained in the JSON. Normalized mean shift is the distance between mean vectors divided by the square root of total training variance; it is not a statistical significance test.</p>'
    page += table(['Encoder', 'Role', 'Normalized mean shift', 'Test/train total variance', 'Test/train mean norm'], shifts)
    page += '<p>This is not a uniform scale change: for native matched, median pair norm decreases from 66.99 to 20.39, while the 99th percentile increases from 73.34 to 771.56. Both the distribution bulk and large tails change. Effective rank is descriptive and sensitive to variance and outliers; a lower value alone does not establish representation collapse or information loss.</p>'
    page += table(['Encoder', 'Split', 'Mean norm', 'Median norm', '99th percentile', 'Max norm', 'Effective rank'], norms)
    feature = j['feature_stats']['shift']
    page += f'<p>The flow features themselves are not identically distributed: normalized mean shift is {feature["mean_shift_l2_over_train_std_l2"]:.5f}, the mean-norm ratio is {feature["test_over_train_mean_norm"]:.3f}, and the test/train total-variance ratio is {feature["test_over_train_total_variance"]:.2f}. A small mean shift does not exclude influential outliers.</p>'
    page += '<h2>Identical endpoint names in different graph contexts</h2><p>Endpoint names are held fixed in this table, while neighborhoods, incident flow features and graph sizes differ between train and test. Degree counts incoming arcs in the symmetrized multigraph, retaining parallel multiplicity. Examples are selected by largest combined flow incidence, not largest error or lowest cosine similarity.</p>'
    page += table(['Encoder', 'Endpoint', 'Train degree', 'Test degree', 'Train norm', 'Test norm', 'Cosine'], common)
    page += '<h2>Contributions to the first readout layer</h2><p>This is the RMS ratio of the embedding and flow-feature contributions to the first hidden-layer preactivation, excluding bias. It is an algebraic decomposition of the existing model, not an ablation or a causal feature-importance measure. Native ratios are larger on test, but their magnitude is not a direct measure of information or predictive importance.</p>'
    page += table(['Readout', 'Train embedding/flow RMS', 'Test embedding/flow RMS'], branch)
    page += '<details><summary>Class-conditioned embedding shifts</summary>'+table(['Encoder', 'Class', 'Normalized mean shift', 'Variance ratio', 'Mean norm ratio'], conditional)+'</details>'
    page += '<h2>All readouts and main metrics</h2>'+table(['Readout', 'Split', 'Accuracy', 'Macro-F1', 'Benign FPR', 'Full-split CE'], allrows)
    page += '<h2>Per-class and endpoint-pair group details</h2><p>Conflict pairs are a subset of repeated pairs. These reporting groups are unordered; their definition must not be confused with the mathematical ceiling for an ordered endpoint readout.</p>'+''.join(details)
    page += f'''<h2>Verification and limitations</h2><p>All {j['input_artifact_count']} original artifact hashes were unchanged before and after the audit. Every original test logit was reproduced bit for bit. Local verification independently recomputed full-split metrics from saved logits. Server audit runtime was {j['wall_seconds']:.2f} seconds.</p>
<p>Training metrics are not validation estimates: the existing TargetEncoder used labels from these same training rows. Test errors were inspected only for post-hoc diagnosis. No fitting, normalization, model selection or early stopping used these results. The existing disconnected edge-loss behavior and baseline preprocessing were retained. The original pilot verifier failure remains in its archive; the present audit reproduced all its test logits exactly.</p>
<h2>Recommended joint-review decision</h2><p>Review this evidence before a multi-seed run, then define a small controlled diagnostic to separate graph-context sensitivity from readout effects. Longer readout training or standardization fitted only on train would not, by themselves, establish the cause. Neither was performed in this audit.</p>
<h2>Evidence files</h2><p><a href="../../outputs_lab/endpoint_train_test_audit_2026-12-09/audit_results.json">Full statistics, covariance and confusion matrices</a> | <a href="../../outputs_lab/endpoint_train_test_audit_2026-12-09/summary.csv">Summary CSV</a> | <a href="local_verification.json">Independent local verification</a> | <a href="transfer_verification.json">Transfer and checksum verification</a> | <a href="../../experiments/endpoint_pilot/train_test_audit.py">Audit source</a> | <a href="../endpoint_stage2_review_2026-12-09/NEGSC_stage2_pilot_review.html">Original pilot review</a></p>
<footer>Stopped for review. No new training stage or architecture change was executed.</footer></html>'''
    (out/'NEGSC_train_test_audit.html').write_text(page, encoding='utf-8')
    print(out/'NEGSC_train_test_audit.html')


if __name__ == '__main__':
    main()
