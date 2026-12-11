# Endpoint pilot: Stage 1 and Stage 2 only

## Original linear readout context replication (2026-12-10)

The fixed protocol in `context_replication_protocol.json` specifies three
BoT-IoT seeds and one CSE seed, six destinations per seed, and paired trained
and zero-epoch encoders. The runner fits the original `negsc.MLPPredictor`
with 500 minibatches of original rows. It evaluates every original flow even
when its arcs are omitted from the encoder context. Use fresh output paths.

```bash
source /root/.venvs/negsc/bin/activate
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
python -m experiments.endpoint_pilot.context_replication \
  --dataset bot --csv data_raw/sample_3pct.csv --out outputs/context_replication_bot_new
python -m experiments.endpoint_pilot.context_replication \
  --dataset cse --cse-stable-arithmetic \
  --csv /root/datasets/negsc/raw/NF-CSE-CIC-IDS2018-v2/NF-CSE-CIC-IDS2018-v2.csv \
  --out outputs/context_replication_cse_new
```

The unmodified CSE run, without `--cse-stable-arithmetic`, encountered a
non-finite loss before its first update. In the completed diagnostic, the
flag rescales one numeric column by a reversible power of two before the
original scaler, preserving the mathematical z-score and all sampled rows.
The report records the failed run separately. No architecture, objective,
or robust aggregation change is part of this replication.

After retrieving the result directories, run
`python -m experiments.endpoint_pilot.verify_context_replication --out <review_directory> <bot_run> <cse_run>`
to reconstruct cohort metrics from saved baseline logits and sparse logit
differences. The completed English report is
`output/context_replication_2026-12-10/NEGSC_context_replication.html`.

## Frozen attention and graph-context mechanism (2026-12-09)

This diagnostic observes the original GAT's actual attention/message computation,
then runs the fixed conditions in `attention_mechanism_protocol.json`. It traces
the full original train/test graphs for both saved native encoder/readout pairs.
Baseline node embeddings and logits must replay bit for bit. Observational
callbacks return the original methods' outputs unchanged; baseline source files
are never edited.

```bash
python -m experiments.endpoint_pilot.attention_mechanism --self-check
source /root/.venvs/negsc/bin/activate
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -u -m experiments.endpoint_pilot.attention_mechanism \
  --run outputs/endpoint_stage2_dedicated_v21 \
  --csv data_raw/sample_3pct.csv \
  --out outputs/endpoint_attention_mechanism_NEW_RUN
```

The target is `192.168.100.5:80`, and suspect context flow is row 675337. Conditions
are original context, suspect removal, degree-matched random removal, and capping
only OUT_PKTS/OUT_BYTES of the suspect in the graph to their original training
maxima. Both arcs are handled together. All 339,342 original queries remain,
including any removed context row; their direct readout features are unchanged.
Metrics excluding the altered query are also saved. Modified graphs preserve
node IDs. Both endpoint embeddings are recomputed by the frozen original GAT;
this is not the earlier mixed-context destination transplant.

Random control uses seed 20261209, without labels. In the completed run it selects
row 706415 from 27 candidates; both source nodes have degree 12. Trained suspect
removal and capping restore target accuracy to 98.93%, while random removal does
not alter a prediction. These interventions substantially harm the untrained
control. Attention remains concentrated after recovery. No clipping rule or
architectural repair is adopted on the strength of this exploratory test score.

Completed evidence is under
`outputs_lab/endpoint_attention_mechanism_2026-12-09/`. The English report is
`output/endpoint_attention_mechanism_2026-12-09/NEGSC_attention_mechanism_review.html`;
its generator is `render_attention_mechanism.py`. Full attention arrays, per-head
score coefficients/aggregates, frozen weights, node embeddings, predictions,
protocol and checksums are retained. Independent local NumPy FP64 calculations
verify 10 attention/message traces and all readout conditions with conservative
FP32 rounding bounds; sklearn/SciPy reproduce 64 metric sets. Query feature and
row hashes, all 53 transferred artifacts and all 106 original artifacts pass.
Seven graph-boundary checks pass. Zero optimizer steps; Stage 3/4 remain stopped.

## Frozen destination-input replacement (2026-12-09)

This exploratory diagnostic fixes target `192.168.100.5:80` before execution.
It uses only the saved native untrained and matched-trained encoders' embeddings
and each one's saved flow-aware MLP. For target-bound original test flows, it
replaces only the destination-role readout input with the same encoder's saved
training-graph vector. Source embeddings, flow features, labels and all weights
stay fixed. No graph or encoder forward pass, fitting or optimizer update occurs.

Run the boundary checks locally, then use the verified CUDA server environment
for exact baseline and identity replay. Use a fresh output directory:

```bash
python -m experiments.endpoint_pilot.destination_swap --self-check
source /root/.venvs/negsc/bin/activate
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -u -m experiments.endpoint_pilot.destination_swap \
  --run outputs/endpoint_stage2_dedicated_v21 \
  --csv data_raw/sample_3pct.csv \
  --out outputs/endpoint_destination_swap_NEW_RUN
```

The fixed protocol is `destination_swap_protocol.json`. The runner rejects
non-identical baseline replay, any identity-control difference, changes outside
the target, source/flow input changes, or weight/source/artifact changes. All
metrics count original CSV flows only. It saves prediction logits, the original
and replacement vectors, confusion/transition matrices, corrected/harmed counts,
class/group metrics and provenance hashes.

The completed report is
`output/endpoint_destination_swap_2026-12-09/NEGSC_destination_swap_review.html`;
its source is `render_destination_swap.py`. Full downloaded evidence is under
`outputs_lab/endpoint_destination_swap_2026-12-09/`. Independent local checks
reconstructed the saved ordinal/target mappings and scaler without fitting,
matched exact feature/input hashes, reproduced 24 metric sets with sklearn/SciPy,
and checked all logits against saved-weight NumPy FP64 replay and FP32 bounds.
The explicit mapping reconstruction avoids incompatibility between the local
newer category_encoders API and the original fitted 2.8.1 object; no fitted object
or experimental result was changed.

This mixed-context substitution is not a new benchmark result or an implemented
repair. It does not identify why attention produced the test vector or separate
its direction from its scale. Stage 3/4 remain stopped. All new code, comments,
documentation and reports in this repository must be in English.

## Inference-only train/test follow-up (2026-12-09)

This separate audit reuses completed pilot artifacts. It does not train an
encoder or readout, refit preprocessing, normalize inputs, or launch Stage 3/4.
Use the verified CUDA environment to reproduce the original test logits exactly.
Run once into a fresh output directory:

```bash
cd /root/negsc-fraud-detection
source /root/.venvs/negsc/bin/activate
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -u -m experiments.endpoint_pilot.train_test_audit \
  --run outputs/endpoint_stage2_dedicated_v21 \
  --csv data_raw/sample_3pct.csv \
  --out outputs/endpoint_train_test_audit_NEW_RUN
```

The audit verifies original artifact and cache hashes before running, uses the
saved TargetEncoder/StandardScaler without fitting, and evaluates all 791,797
training and 339,342 test flows by original CSV row ID. It saves full training
logits, per-class/group metrics, cross-entropy, embedding distributions, common
endpoint comparisons, and readout branch contribution statistics. Original
artifact hashes are checked again after inference. A failed exact test replay
stops the audit instead of silently accepting a numerical discrepancy.

Completed evidence is retained locally under
`outputs_lab/endpoint_train_test_audit_2026-12-09/`. Independent local verification
reproduced 32 split-level metric sets with scikit-learn/SciPy and checked
embedding moments and norm quantiles. The English report is
`output/endpoint_train_test_audit_2026-12-09/NEGSC_train_test_audit.html`;
its generator is `render_train_test_audit.py` in this directory. Generated arrays,
reports and transfer archives remain ignored by Git. Stage 3/4 remain stopped.

## Dedicated remote: current execution phase (2026-12-09)

Use the dedicated server via SSH alias `lab`, project `/root/negsc-fraud-detection`,
and `source /root/.venvs/negsc/bin/activate`. Old shared-lab/MIG commands below
are historical. The current GPU is an RTX 3090 Ti, 24 GB class.

Protocol 2.1 retains all training budgets and objectives from 2.0. It additionally
records `unique_eligible_nodes` per chunk, center sampling WITH replacement,
neighbor sampling WITHOUT replacement, every accepted subgraph, and cumulative
unique ego-subgraph coverage across each chunk's 30 steps. Subgraph identity is
(center, sorted selected neighbors); coverage is reported relative both to all
accepted draws and to sum choose(non-self neighbor count, 2) over eligible centers.
Samples are saved to `*_samples.jsonl` and independently checked by the reviewer.

Source portability uses CRLF-to-LF canonical hashes alongside original raw hashes.
Dataset/model file hashes remain byte-exact. The canonical checks reject actual
source edits while allowing Linux/Windows line-ending differences.

Dedicated Stage 1 report: `outputs/endpoint_stage1_dedicated_v21/stage1_report.json`.
The authorized pilot stays at one model seed and 60 steps per trained encoder.
Stage 3 and Stage 4 remain disabled. A CUDA update_all/backward audit is logged
both by the environment verifier and the pilot GPU preflight.

See the [repository data setup](../../README.md#data) for linking the benchmark
CSVs and creating the GPU environment. Actual visible GPU capacity is recorded
at run time. The commands below use the `lab` SSH alias.

The source modules at the repository root stay untouched. This pilot keeps the
baseline target encoding and disconnected edge-loss behavior. Stage 3 is disabled.
There is no seed-loop or full-run command in this workflow.

## Preferred Git workflow after the experiment commit

The `reimplementation-complete` tag marks the baseline before this experiment.
The experiment modules and active roadmap belong in a later commit. Generated
`output/`, `tmp/`, `outputs/` and `outputs_lab/` directories remain local; they do
not travel through Git. The executable pilot lives in `experiments/endpoint_pilot/`.

After committing the experiment files locally, publish the branch and tag from
Windows PowerShell:

```powershell
git push origin main reimplementation-complete
ssh lab
```

Inside the lab terminal, inspect the checkout and update it:

```bash
cd ~/negsc-fraud-detection
git status --short
git fetch origin --tags
git pull --ff-only origin main
source ~/.venvs/negsc/bin/activate
mkdir -p outputs
nohup bash experiments/endpoint_pilot/run_stage2.sh \
  "$HOME/negsc-fraud-detection/data_raw/sample_3pct.csv" \
  outputs/endpoint_stage2_pilot_v2 \
  > outputs/endpoint_stage2_pilot_v2.console.log 2>&1 < /dev/null &
tail -f outputs/endpoint_stage2_pilot_v2.console.log
```

Use a new run-directory name if that directory already contains results. Do not
overwrite server source changes to make a pull succeed; inspect them first.

After completion, copy the results back from a **local PowerShell** terminal:

```powershell
Set-Location 'D:\AnomalyDetection_Lab\negsc-fraud-detection'
New-Item -ItemType Directory -Force '.\outputs_lab' | Out-Null
scp -r 'lab:~/negsc-fraud-detection/outputs/endpoint_stage2_pilot_v2' '.\outputs_lab\'
scp 'lab:~/negsc-fraud-detection/outputs/endpoint_stage2_pilot_v2.console.log' '.\outputs_lab\'
scp -r 'lab:~/negsc-fraud-detection/outputs/endpoint_stage1' '.\outputs_lab\'
python -m experiments.endpoint_pilot.review_results --run outputs_lab/endpoint_stage2_pilot_v2
```

The bundle-based workflow below remains available if you prefer a separate lab
workspace. Use one workflow consistently so the result-copy paths match.

## What will run

- Exact audited 3% cache; identical original-row train/test split and features.
- One model seed (1), topology seed 42, two 35,000-flow pretraining chunks.
- 30 optimizer steps per chunk: **60 total per trained encoder**.
- `native_matched` and `random_dst_matched`: **64 accepted subgraphs per step**,
  sampled uniformly from eligible centers **with replacement**, then two distinct
  neighbors. Each gets **3,840 accepted subgraphs**. No rejection-draw limit.
- `native_default`: the same 60 steps with 20,000 uniform node draws each step;
  keep every eligible draw without a cap. This audits any budget effect.
- Native and random-destination **0-epoch frozen encoder controls**, with all
  three node-dependent heads. Their initialization and head minibatches match
  their trained counterparts. Native-default reuses the native 0-epoch control.
- Same linear pair, pair MLP, pair-plus-flow MLP heads; graph-free MLP trained once.
  Each head gets 500 minibatches of 1,024 training rows. This is a pilot budget,
  not a claim of head convergence or a reproduction of the original full-batch probe.
- Full training/test graphs used for frozen inference, as in the baseline.
- Original CSV row_id evaluation; reverse arcs are diagnostics, never extra examples.

Group-wise macro-F1 uses the fixed five-class label list with zero-division set to
zero; per-class support is reported so absent classes in small groups are visible.
VRAM/timing profiles are attached to each condition, with shared encoder/embedding
costs explicitly marked rather than counted as independent reruns.

The real-chunk Stage 1 budget audit predicts native ~56.7 accepted per default
20,000 draws, versus random ~43.9/46.5. The assertion that native is much denser
applies to other graph scopes, not these exact chunks. B=64 does not cap native
below its expected default budget here. The native-default diagnostic still runs.

## 1. Local preparation in Windows PowerShell

Run from the repository root. These commands do not need a GPU:

```powershell
Set-Location 'D:\AnomalyDetection_Lab\negsc-fraud-detection'
python -m experiments.endpoint_pilot.stage1
python -m experiments.endpoint_pilot.create_lab_bundle
```

Stage 1 also runs a tiny complete CPU fixture through all pilot paths. It is
explicitly labeled **NOT a GPU pilot**; do not quote its scores as NF-BoT results.

## 2. Upload the isolated code bundle from PowerShell

The `lab` SSH host must be reachable from your terminal.
The bundle includes audited baseline copies in a **separate** remote workspace;
it does not overwrite the lab's existing baseline checkout.

```powershell
scp '.\output\negsc_endpoint_experiment\endpoint_pilot_v2.tar.gz' 'lab:~/'
scp '.\output\negsc_endpoint_experiment\endpoint_pilot_v2.tar.gz.sha256' 'lab:~/'
ssh lab
```

Use your normal SSH authentication. No password belongs in code or manifests.

## 3. Inside the lab's Linux SSH terminal

First check the existing environment and assigned GPU. If the environment has
yet to be created, run `bash setup_server.sh` from the repository checkout.

```bash
source ~/.venvs/negsc/bin/activate
nvidia-smi
cd ~
sha256sum -c endpoint_pilot_v2.tar.gz.sha256
```

Create a new directory. If this name already exists, inspect it and choose a new
workspace name; do not overwrite old results.

```bash
mkdir ~/negsc_endpoint_pilot_v2
tar -xzf ~/endpoint_pilot_v2.tar.gz -C ~/negsc_endpoint_pilot_v2
cd ~/negsc_endpoint_pilot_v2
mkdir -p outputs
```

The cache can stay in the original checkout; no 6 GB raw-file transfer is needed:

```bash
sha256sum ~/negsc-fraud-detection/data_raw/sample_3pct.csv
```

Expected SHA-256:

```text
e2157235acae8f34f35c7f81391dd143bf1fddeacb16c3c641eec2b9950ff0a9
```

Launch in the background using the repo's `nohup` approach:

```bash
nohup bash experiments/endpoint_pilot/run_stage2.sh \
  "$HOME/negsc-fraud-detection/data_raw/sample_3pct.csv" \
  outputs/endpoint_stage2_pilot_v2 \
  > outputs/endpoint_stage2_pilot_v2.console.log 2>&1 < /dev/null &
```

It reruns Stage 1 on the lab environment, tests Torch **and** DGL CUDA, runs only
the authorized single-seed pilot, verifies saved predictions, then stops for review.
If CUDA is unavailable or a gate fails, it stops; it never silently switches the
lab pilot to CPU. It refuses a nonempty run directory.

Watch progress:

```bash
tail -f outputs/endpoint_stage2_pilot_v2.console.log
```

Ctrl-C stops `tail`, not the background job. Completion is recorded as
`complete_awaiting_user_review` in `status.json`; a failed run writes `failure.json`.
Do not treat the earlier CPU fixture's `[STOP]` line as completion of Stage 2.

## 4. Copy results back from Windows PowerShell

Use a second local terminal or exit SSH first. You can copy complete results
directly; no manual spreadsheet entry or pasted JSON is required:

```powershell
Set-Location 'D:\AnomalyDetection_Lab\negsc-fraud-detection'
New-Item -ItemType Directory -Force '.\outputs_lab' | Out-Null
scp -r 'lab:~/negsc_endpoint_pilot_v2/outputs/endpoint_stage2_pilot_v2' '.\outputs_lab\'
scp 'lab:~/negsc_endpoint_pilot_v2/outputs/endpoint_stage2_pilot_v2.console.log' '.\outputs_lab\'
scp -r 'lab:~/negsc_endpoint_pilot_v2/outputs/endpoint_stage1' '.\outputs_lab\'
python -m experiments.endpoint_pilot.review_results --run outputs_lab/endpoint_stage2_pilot_v2
```

The readout reproducer verifies original row IDs, all reported metrics from saved
logits, zero-epoch controls, paired head seeds/minibatches, subgraph totals and the
Stage 3 gate. It prints a compact review table.

For a quick copy/paste status update in the lab terminal:

```bash
cat outputs/endpoint_stage2_pilot_v2/status.json
cat outputs/endpoint_stage2_pilot_v2/summary.csv
```

If the job fails, copy its `failure.json` and console log instead of restarting
with changed settings. An OOM is part of the requested VRAM review, not a reason
to silently shrink data, omit a control, or start Stage 3.

## Review artifacts

- `pilot_results.json`: per-class and pair-group metrics, both encoder states,
  per-arm budgets, exact settings, source hashes, phase wall time and VRAM.
- `summary.csv`: compact table for discussion.
- `*_steps.jsonl` and `*_budget.json`: every optimizer step, mean/min/max accepted
  subgraphs, total accepted subgraphs, unique centers and sampling time.
- `readouts/**/predictions.npz`: original row_id, y_true, forward/reverse logits.
- `embeddings/`: frozen node embeddings and row-to-endpoint maps.
- `review_verification.json`: copied-result validation.
- `status.json`: explicit completion/review gate; Stage 3 remains off.

These are generated outputs and belong in `outputs/` or `outputs_lab/`. The upload
bundle is small; copying full result embeddings back can be hundreds of MB.
