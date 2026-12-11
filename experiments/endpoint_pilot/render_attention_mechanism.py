"""English offline report for the verified frozen attention/context diagnostic."""
import argparse
import csv
import html
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',required=True);ap.add_argument('--verification',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();path=Path(args.results);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    j=json.loads(path.read_text());v=json.loads(Path(args.verification).read_text());assert j['verified'] and v['verified']
    states={s['prefix']:s for s in j['results']};trained=states['native_pilot_trained'];control=states['native_0_epochs']
    conditions=j['protocol']['conditions'];labels=['Original','Drop suspect','Drop matched random','Cap two fields']
    def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
    def label(prefix):return 'Untrained encoder' if prefix=='native_0_epochs' else 'Matched-trained encoder'
    def table(headers,rows):
        def row(values,tag='td'):return '<tr>'+''.join(f'<{tag}>{html.escape(str(x))}</{tag}>' for x in values)+'</tr>'
        return '<div class="scroll"><table><thead>'+row(headers,'th')+'</thead><tbody>'+''.join(row(r) for r in rows)+'</tbody></table></div>'
    fig,axes=plt.subplots(1,3,figsize=(15,5.2),constrained_layout=True)
    indexes=np.arange(4)
    for offset,prefix,color in [(-.18,'native_0_epochs','#437fbb'),(.18,'native_pilot_trained','#d9823c')]:
        state=states[prefix];values=[state['conditions'][c] for c in conditions]
        axes[0].bar(indexes+offset,[100*r['metrics']['target']['accuracy'] for r in values],width=.34,color=color,label=label(prefix))
        axes[1].bar(indexes+offset,[r['trace']['target_norm'] for r in values],width=.34,color=color)
        masses=[]
        for c in conditions:
            trace=np.load(path.parent/prefix/c/'attention.npz');selected=trace['row_id']==j['suspect_row_id']
            masses.append(float(trace['attention_0'][selected].sum())*100)
        axes[2].bar(indexes+offset,masses,width=.34,color=color)
    for ax in axes:
        ax.set_xticks(indexes,labels,rotation=25,ha='right');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set(title='Accuracy at the target destination',ylabel='Accuracy (%)',ylim=(0,105))
    axes[0].legend(loc='lower left',fontsize=8)
    axes[1].set(title='Target destination embedding magnitude',ylabel='L2 norm')
    axes[2].set(title='Head 0 attention on the suspect flow',ylabel='Attention share (%)',ylim=(0,105))
    fig.savefig(out/'attention_context_comparison.png',dpi=160);fig.savefig(out/'attention_context_comparison.svg');plt.close(fig)
    rows=[];flat=[];trace_rows=[];details=[]
    for prefix,state in states.items():
        for condition,r in state['conditions'].items():
            a=r['metrics']['overall'];t=r['metrics']['target'];ch=r['changes']
            rows.append([label(prefix),condition,pct(t['accuracy']),pct(a['accuracy']),pct(a['macro_f1']),pct(a['benign_fpr']),
                pct(t['per_class']['DoS']['recall']),f'{r["trace"]["target_norm"]:.3f}',ch['corrected'],ch['harmed'],ch['outside_target_changed']])
            flat.append(dict(encoder=prefix,condition=condition,target_accuracy=t['accuracy'],overall_accuracy=a['accuracy'],macro_f1=a['macro_f1'],benign_fpr=a['benign_fpr'],target_dos_recall=t['per_class']['DoS']['recall'],target_norm=r['trace']['target_norm'],**ch))
            pr=[]
            for cohort in ['overall','target','outside_target','excluding_changed_context_query','target_excluding_changed_context_query']:
                z=r['metrics'][cohort];pr.append([cohort,z['support'],pct(z['accuracy']),pct(z['macro_f1']),pct(z['benign_fpr']),f'{z["cross_entropy"]:.5f}'])
            cr=[]
            for c,z in t['per_class'].items():cr.append([c,z['support'],pct(z['precision']),pct(z['recall']),pct(z['f1-score'])])
            details.append('<details><summary>'+html.escape(label(prefix)+' / '+condition)+'</summary>'+table(
                ['Cohort','Flows','Accuracy','Macro-F1','Benign FPR','Mean CE'],pr)+table(
                ['Target class','Support','Precision','Recall','F1'],cr)+'</details>')
        for context,trace in [('train_original',state['train_trace']),('test_original',state['conditions']['original']['trace'])]:
            for h in trace['heads']:
                top=h['top'][0];trace_rows.append([label(prefix),context,h['head'],trace['incoming_arcs'],pct(h['top1_mass']),
                    pct(h['top5_mass']),f'{h["effective_neighbors"]:.3f}',top['row_id'],top['attack'],top['original_direction'],f'{h["output_norm"]:.3f}'])
    original=trained['conditions']['original'];dropped=trained['conditions']['remove_suspect_context'];capped=trained['conditions']['cap_suspect_context_features']
    original_trace=np.load(path.parent/'native_pilot_trained/original/attention.npz');capped_trace=np.load(path.parent/'native_pilot_trained/cap_suspect_context_features/attention.npz')
    scores=original_trace['scores_0'].astype(np.float64);gap=float(np.sort(scores)[-1]-np.sort(scores)[-2])
    cap_score=float(capped_trace['scores_0'][capped_trace['row_id']==j['suspect_row_id']][0])
    original_top=original['trace']['heads'][0]['top'][0]
    routing_rows=[]
    for prefix,state in states.items():
        values=[]
        for condition in ['original','cap_suspect_context_features']:
            a=np.load(path.parent/prefix/condition/'attention.npz');selected=a['row_id']==j['suspect_row_id']
            values.extend([f'{float(a["scores_0"][selected][0]):.5f}',f'{float(a["attention_0"][selected][0]):.6g}'])
        routing_rows.append([label(prefix)]+values)
    feature_rows=[[f['feature'],f'{f["raw_value"]:,.0f}',f'{f["raw_train_max"]:,.0f}',f'{f["old_scaled"]:.3f}',f'{f["train_scaled_max"]:.3f}'] for f in j['cap_features']]
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NEGSC - attention and context failure mechanism</title><style>body{max-width:1280px;margin:36px auto;padding:0 24px;font:17px/1.8 system-ui,Arial,sans-serif;color:#19363d}h1{font-size:33px;line-height:1.3}h2{font-size:23px;border-top:1px solid #d5e0dc;padding-top:22px;margin-top:35px}aside{background:#edf5f1;border-left:5px solid #217369;padding:18px}.warn{background:#fff3df;border-color:#b57a23}table{border-collapse:collapse;width:100%;font:13px/1.65 system-ui}th,td{text-align:left;padding:9px;border-bottom:1px solid #d5e0dc;vertical-align:top}th{background:#ecf2ef}.scroll{overflow-x:auto}details{border:1px solid #d5e0dc;padding:13px;margin:13px 0}summary{cursor:pointer;font-weight:bold}a{color:#086d7b}img{width:100%;height:auto}pre{white-space:pre-wrap;background:#f0f4f3;padding:16px;font:14px/1.7 Consolas,monospace}footer{margin-top:35px;border-top:1px solid #d5e0dc;padding-top:18px;font-size:14px;color:#52686e}</style>
<p>9 December 2026 - exploratory frozen-model mechanism diagnostic</p><h1>One ordinary context flow captures attention and changes thousands of other predictions</h1>
<aside>The trained checkpoint's localized failure is traced to the graph-context path: a single benign test flow with extreme numerical features captures head 0 attention at the shared destination. Removing that context flow, or capping only two of its graph-feature values using training maxima, restores most of the affected accuracy. A degree-matched random removal does not. No weights or direct query features were changed.</aside>
<aside class="warn">This identifies a mechanism in this saved encoder/readout pair. It is not a generally validated fix or a new benchmark result. The same interventions harm the untrained control. Attention concentration also exists before training and after recovery; concentration alone does not determine prediction quality.</aside>
<h2>The measured chain</h2>'''
    page+=f'''<p>The original CSV flow <code>row_id={j['suspect_row_id']}</code> is labeled <b>{html.escape(original_top['attack'])}</b>, from <code>{html.escape(original_top['source'])}</code> to <code>{html.escape(original_top['destination'])}</code>. It is an original incoming arc, not an artificial reverse arc. The target has {original['trace']['incoming_arcs']:,} incoming multigraph arcs and is the original destination of {j['target_query_flows']:,} evaluated flows.</p>'''
    page+=table(['Feature','Suspect raw value','Maximum raw train value','Suspect scaled value','Maximum scaled train value'],feature_rows)
    page+=f'''<p>These are correctly transformed but extreme held-out values. StandardScaler does not bound values to the training range. With the saved trained weights, this flow's head 0 attention logit is {original_top['attention_logit']:.5f}; its gap to the second-largest logit is {gap:.5f}. Its observed CUDA attention weight is exactly 1.0 at FP32 precision. Its message norm is {original_top['message_norm']:.3f}, and the shared destination embedding norm is {original['trace']['target_norm']:.3f}, compared with {trained['train_trace']['target_norm']:.3f} in the training graph.</p>
<p>All nodes start with the same constant features and the encoder has one GAT layer. For each head, flow features influence both attention scores and message contents. The destination representation therefore depends strongly on which incident flow wins this weighted aggregation; the same destination vector is then reused by many flow classifiers.</p>
<pre>score_j = LeakyReLU(a^T W [ones, ones, x_j])
alpha_j = softmax(score)_j over arcs entering the destination
head_output = ReLU(sum_j alpha_j * W_msg [ones, ones, x_j])
h_destination = mean of the three head outputs
readout_input_i = [h_source(i), h_destination(i), x_i]</pre>
<p>The direct x_i path does not force the fitted readout to ignore an unstable destination input. The preceding destination-transplant diagnostic already showed that replacing only that input could recover the localized errors; the present graph interventions identify a concrete context flow upstream of that vector.</p>
<h2>Controlled interventions</h2><p>All {j['query_flows']:,} original test queries remain in evaluation, including any flow removed from graph context. Every direct readout feature vector is unchanged. Full source and destination embeddings are recomputed by the frozen original GAT on each modified graph; this is not a mixed-context vector transplant.</p>
<p>Suspect removal deletes its two message-passing arcs. The random control deletes the same number of arcs for row {j['random_row_id']}, selected without labels using seed {j['random_control']['seed']}. Both source endpoints have degree {j['random_control']['suspect_source_degree']}; selection pool size is {j['random_control']['candidate_pool_size']}. Capping keeps every arc and changes only OUT_PKTS and OUT_BYTES for the suspect's original/reverse context copies: four scalar graph-feature values. Query features remain unchanged even for that same suspect flow.</p>
<img src="attention_context_comparison.png" alt="Target accuracy, embedding magnitude and suspect attention under frozen graph interventions"><p><a href="attention_context_comparison.svg">Exportable SVG figure</a>. A removed flow has zero attention contribution because it is absent from context.</p>'''
    norms=[h['output_norm'] for h in original['trace']['heads']]
    page+=f'<p>For the trained original test graph, post-ReLU head output norms are {norms[0]:.2f}, {norms[1]:.2f} and {norms[2]:.2f}. Averaging three unnormalized head outputs does not prevent the much larger first head from dominating the destination representation.</p>'
    page+=table(['Encoder','Suspect score before cap','Suspect attention before cap','Suspect score after cap','Suspect attention after cap'],routing_rows)
    page+='<p>The same two-feature cap changes routing differently in the two saved encoders. In the trained encoder it makes the suspect lose attention to other messages. In the untrained encoder the suspect remains the winner, while its message values change. This explains why capping is not a generally safe inference fix and why reduced vector norm alone is not an adequate explanation.</p>'
    page+=table(['Encoder','Context condition','Target accuracy','Overall accuracy','Macro-F1','Benign FPR','Target DoS recall','Target norm','Corrected','Harmed','Outside-target changes'],rows)
    support_path=out/'topology_influence_support.json'
    if support_path.exists():
        support=json.loads(support_path.read_text())
        page+='<h2>Potential spread under the two topologies</h2><p>For a one-layer encoder, changing this context flow can alter its two endpoint embeddings. The table counts original test queries incident to those endpoints. These are potential influence supports, not measured prediction changes in random_dst.</p>'+table(
            ['Topology','Queries incident to source','Queries incident to destination','Union of potentially affected queries'],
            [[name,z['source_incident_original_queries'],z['destination_incident_original_queries'],z['union_potentially_affected_queries']] for name,z in support['topologies'].items()])
        page+='<p>The native hub exposes many queries to one context flow; random destination reassignment greatly reduces this particular sharing. This structural observation helps interpret the topology comparison but does not by itself establish the cause of every performance difference. <a href="topology_influence_support.json">Exact support counts</a>.</p>'
    page+=f'''<p>For the trained checkpoint, suspect removal and two-feature capping produce the same predicted classes. Both change target accuracy from {pct(original['metrics']['target']['accuracy'])} to {pct(dropped['metrics']['target']['accuracy'])} and overall accuracy from {pct(original['metrics']['overall']['accuracy'])} to {pct(dropped['metrics']['overall']['accuracy'])}. The capped suspect's head 0 logit becomes {cap_score:.5f}; another context flow becomes dominant. The degree-matched random removal changes no predicted class.</p>
<p>The target's true DoS recall changes from {pct(original['metrics']['target']['per_class']['DoS']['recall'])} to {pct(dropped['metrics']['target']['per_class']['DoS']['recall'])}. Recovery persists when the altered context row is excluded from query metrics, as shown below. Five outside-target predictions change in the trained intervention: this endpoint can also be the source of a query. No prediction changes outside the one-hop support of the two context endpoints.</p>
<h2>What is established?</h2><p>In this trained pipeline, a single extreme benign context flow is a causal trigger for a large block of errors through its attention/message contribution to a shared node embedding. The effect survives full frozen-GAT replay, a same-degree random-removal control, unchanged direct query features, and evaluation excluding the altered context query. This is stronger evidence than observing a distribution shift or norm change alone.</p>
<h2>What this does not establish</h2><p>The flow is labeled benign; there is no evidence it was maliciously constructed. The measured failure is not proof of corrupted data, a scaler arithmetic bug, or incorrect row/reverse-arc mapping. It does not show that pretraining uniquely creates attention saturation: the untrained encoder also assigns this flow weight 1.0. It does not show that reducing norm, deleting outliers or capping features is generally beneficial: those interventions substantially harm the untrained control. Readout weights differ between the two encoder states, so their contrast does not isolate encoder learning from readout learning.</p>
<p>Attention remains highly concentrated on a different flow after the trained model recovers. The problem is the combination of context-dependent message selection, extreme feature/message magnitude and the fitted readout's sensitivity, rather than low attention entropy by itself. Single-seed, limited-pretraining-budget and supervised TargetEncoder limitations remain. No Stage 3/4 experiment or adopted repair has been launched.</p>
<h2>Baseline attention in train and test</h2>'''
    page+=table(['Encoder','Graph','Head','Incoming arcs','Top-1 mass','Top-5 mass','Effective neighbors','Top row','Post-hoc class','Original direction','Head output norm'],trace_rows)
    page+='<h2>Per-class and exclusion checks</h2>'+''.join(details)
    page+=f'''<h2>Verification</h2><p>Baseline train/test embeddings and original test logits replayed bit for bit for both saved encoder states. All 106 original artifact hashes and all direct query feature/row records remained intact. All weights stayed fixed. Seven boundary checks passed. Server runtime was {j['wall_seconds']:.2f} seconds.</p>
<p>Independent local verification reproduced {v['metric_sets_verified']} metric sets, checked all {v['attention_traces_verified']} actual attention traces against NumPy FP64 attention/message algebra with conservative FP32 rounding bounds, verified exact preprocessing/query hashes, and replayed every readout condition. Attention, message and head snapshots, original row IDs, weights and graph-intervention predictions are retained for audit.</p>
<h2>Next review decision</h2><p>Review and freeze this mechanism evidence. A subsequent robustness study should separate encoder from readout sensitivity and test repeated seeds and controlled graph contexts before choosing a repair. Potential interventions are hypotheses to compare, not changes justified solely by the present test score.</p>
<h2>Evidence files</h2><p><a href="../../outputs_lab/endpoint_attention_mechanism_2026-12-09/attention_mechanism_results.json">Full results and attention details</a> | <a href="summary.csv">Summary CSV</a> | <a href="local_verification.json">Independent local verification</a> | <a href="transfer_verification.json">Transfer checksums</a> | <a href="../../outputs_lab/endpoint_attention_mechanism_2026-12-09/protocol.json">Executed fixed protocol</a> | <a href="../../experiments/endpoint_pilot/attention_mechanism.py">Tracer/intervention source</a> | <a href="../../outputs_lab/endpoint_attention_mechanism_2026-12-09/ARTIFACT_SHA256.json">Artifact checksum manifest</a> | <a href="../endpoint_destination_swap_2026-12-09/NEGSC_destination_swap_review.html">Preceding destination transplant</a></p>
<footer>Exploratory mechanism evidence. Zero optimizer steps; original baseline and pilot artifacts unchanged. Stopped before Stage 3/4.</footer></html>'''
    (out/'NEGSC_attention_mechanism_review.html').write_text(page,encoding='utf-8')
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    print(out/'NEGSC_attention_mechanism_review.html')


if __name__=='__main__':main()
