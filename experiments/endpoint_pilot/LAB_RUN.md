# Endpoint pilot: Stage 1 and Stage 2 only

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
