# Results

Every number here is traceable to a `run_id` and the commit that produced it.
Nothing is estimated or recalled.

**Status:** four full runs of variant A (the untouched reference port), seeds 42,
1, 2, 3. All other configuration identical. This is a reproduction study, not a
benchmark against a baseline of our own.

---

## 1. Runs

| Run | Seed | Wall clock | Commit |
|---|---|---|---|
| `full_v3` | 42 | 5,652 s (94 min) | `98edffe` |
| `seed_1` | 1 | 6,335 s (106 min) | `98edffe` |
| `seed_2` | 2 | 6,394 s (107 min) | `98edffe` |
| `seed_3` | 3 | 6,363 s (106 min) | `98edffe` |

Fixed for all four: `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
`data_raw/sample_3pct.csv` (sha256 `e2157235acae8f34…`), 70/30 stratified split
with `random_state=123`, 23 graph chunks, 300 epochs each, `k1=3`, `num=20000`,
τ=0.5, lr=1e-3, wd=0.

Device: **NVIDIA A100 80 GB PCIe, MIG 1g.10gb slice** (10.2 GB, 14 SMs),
`dgl_cuda: true` in all four manifests.

Test set: 339,342 flows → **678,684 directed edges**.

### What the seed changes

The reference seeds nothing, so `--seed` moves every random stream at once:
destination-IP randomisation (the graph topology itself), subgraph sampling, and
node batching. The split and the feature-column order stay fixed.

So each run is a *different graph*, not the same graph with a different shuffle.
The variance below therefore includes topology variance — the correct replication
unit for this code, but larger than training variance alone would be.

---

## 2. Reproducing the paper

Paper: Table 12, NF-BoT-IoT-v2, multiclass. Ours: mean ± sample standard
deviation over the four runs.

### Aggregates

| Metric | Paper | Ours (mean ± sd) | Range | \|Δ\| | \|Δ\| / sd |
|---|---|---|---|---|---|
| **Weighted recall** | **95.16%** | **94.92% ± 0.54** | 94.50 – 95.70 | **0.24** | **0.44** |
| **Weighted F1** | **95.15%** | **94.88% ± 0.57** | 94.48 – 95.69 | **0.27** | **0.47** |

### Per class

| Class | Paper R | Ours R | Paper F1 | Ours F1 | \|ΔF1\| / sd |
|---|---|---|---|---|---|
| Benign | 61.40% | 52.49% ± 26.89 | 71.83% | 62.07% ± 27.08 | 0.36 |
| DDoS | 97.46% | 97.21% ± 0.79 | 96.58% | 96.37% ± 0.32 | 0.66 |
| DoS | 93.56% | 93.63% ± 1.62 | 94.71% | 94.54% ± 0.60 | 0.28 |
| Reconnaissance | 91.11% | 89.43% ± 1.93 | 89.26% | 88.52% ± 1.69 | 0.44 |
| Theft | 31.82% | 25.00% ± 24.29 | 24.35% | 23.76% ± 23.49 | 0.03 |

**Every reported figure falls within one standard deviation of our measured
distribution**; the largest gap in standard-deviation units is DDoS F1 at 0.66.

That is a stronger statement than "we got close on one run". It says the paper's
numbers are statistically indistinguishable from what this code produces, under a
protocol we can rerun. It does not prove we match their computation — see §6.

⚠ With n=4 the standard deviation is itself very noisy (a 95% CI on an sd with
three degrees of freedom spans roughly 0.5× to 2× the point estimate). Treat the
± figures as order-of-magnitude, not as a calibrated uncertainty.

### 2.1 Retraction: the Theft discrepancy was noise

An earlier analysis in this project flagged Theft as "the one real discrepancy" —
8.33% against 31.82%, 4 of 48 test edges — and argued that at a true rate of 31.8%
the probability of 4 or fewer is ~0.1%, so it was unlikely to be chance.

**That reasoning was wrong**, because it assumed a fixed true rate. Across seeds
Theft recall is 8.33%, 45.83%, 0.00%, 45.83% — a range of 0 to 46 points on 48
edges. The paper's 31.82% sits comfortably inside that range.

With 48 test edges a single flip moves recall by 2.1 points. This metric cannot
discriminate anything at this support, and it should not have been used to accuse
the code.

---

## 3. What varies, and what does not

The four runs split into two groups. This determines which numbers can carry a
claim.

### Stable — safe to quote

| Metric | Mean ± sd | Coefficient of variation |
|---|---|---|
| Weighted recall | 94.92% ± 0.54 | 0.6% |
| Weighted F1 | 94.88% ± 0.57 | 0.6% |
| Accuracy | 94.92% ± 0.54 | 0.6% |
| DDoS F1 | 96.37% ± 0.32 | 0.3% |
| DoS F1 | 94.54% ± 0.60 | 0.6% |
| Reconnaissance F1 | 88.52% ± 1.69 | 1.9% |

### Unstable — cannot carry a claim

| Metric | Mean ± sd | Range | Coefficient of variation |
|---|---|---|---|
| Macro F1 | 73.05% ± 6.36 | 67.13 – 82.05 | **8.7%** |
| Benign F1 | 62.07% ± 27.08 | 21.62 – 77.85 | **44%** |
| Theft F1 | 23.76% ± 23.49 | 0.00 – 50.57 | **99%** |

Macro F1 varies **14× more** (relative) than weighted F1. That is structural:
macro F1 weights Benign and Theft as heavily as DDoS with its 328,938 edges, so it
inherits their instability completely.

**Practical consequence:** weighted recall/F1 is the only aggregate that can be
quoted as a stable result. Macro F1 should always be reported with its spread, and
never as a single number.

### Where the rare classes actually go

Correcting a hypothesis stated earlier in this project (that Benign and Theft were
trading errors with each other): the confusion matrices show otherwise. Both rare
classes are absorbed by *adjacent majority classes*, not by each other.

Row-normalised, fraction of each true class predicted as:

| Run | Benign → DDoS | Benign → Recon | Benign → Theft | Theft → DoS | Theft → Recon | Theft → Benign |
|---|---|---|---|---|---|---|
| `full_v3` | 4.0% | **30.9%** | 1.7% | 29.2% | **58.3%** | 4.2% |
| `seed_1` | 5.1% | 15.1% | 0.2% | **33.3%** | 12.5% | 8.3% |
| `seed_3` | **55.5%** | 22.2% | 1.8% | 25.0% | 20.8% | 8.3% |

The two failures are independent:

- **Benign** collapses when its boundary against DDoS and Reconnaissance moves —
  in `seed_3` it loses 55.5 points to DDoS alone.
- **Theft** oscillates between 0% and 45.8% across runs while Benign stays above
  60% in two of the three others.

So seed 3 is not "Benign and Theft swapping"; it is one boundary moving sharply
while the other happens to be at its best. Which boundary moves, and why, is
unknown — and with 48 Theft edges and 2,428 Benign edges out of 678,684, neither
is measurable without more rare-class data.

---

## 4. Finding: the contrastive loss does not converge

Verified on all four runs.

| Run | Mean loss | sd | Chunk-0 slope | Over 300 epochs | Rolling-25 drift |
|---|---|---|---|---|---|
| `full_v3` | 0.7842 | 0.0144 | −0.000012/epoch | −0.0037 | +0.0105 |
| `seed_1` | 0.7805 | 0.0166 | +0.000531/epoch | **+0.159** | −0.0213 |
| `seed_2` | 0.7848 | 0.0154 | −0.002669/epoch | −0.801 | −0.0040 |
| `seed_3` | 0.7806 | 0.0166 | +0.000024/epoch | +0.0071 | −0.0161 |

Slopes range from −0.8 to +0.16 over 300 epochs against an epoch-to-epoch standard
deviation of ~0.015. Two runs drift slightly *upward*. There is no consistent
downward trend in any of the four.

**Yet the downstream classifier reaches ~95%.** Two documented deviations predict
exactly this:

- **V2** — the edge-embedding `MLPPredictor` is re-instantiated with fresh random
  weights on every step and never optimised. Half the reported loss
  (`0.5 × edge_wd_loss`) is computed on noise and cannot decrease.
- **V13** — the sampler yields ~44 subgraphs per epoch, not 20,000. A chunk sees
  ~13,000 subgraph comparisons in total; across all 23 chunks, 304,274.

This is the single most important open question in the project. If the encoder
barely trains and the probe does the work, the word "self-supervised" describes
the *encoder* only, and every downstream claim needs that qualifier.

(Note: seeds logged every 25 epochs, so their curves have 276 points rather than
6,900. Enough to fit a slope, not enough to see within-epoch noise.)

---

## 5. Cost

| | |
|---|---|
| Wall clock per run | 94–107 min |
| Per chunk (300 epochs) | ≈ 245 s |
| Per training step | ≈ 0.82 s for ~44 subgraphs |
| Predict stage | < 2 min; peak GPU use ~0.3 GB of the 10.2 GB slice |
| Model size | encoder 343 KB, classifier 3 KB |
| Total for four runs | ≈ 6.5 GPU-hours |

The paper reports 3,685 s on a full RTX 4090 (Table 14). Our ~100 min on a
one-seventh MIG slice is the same order once the slice is accounted for.

---

## 6. What this does not establish

1. **Parity is not proven.** Four runs land near the paper. That is not the same
   as demonstrating our implementation computes what the released notebook
   computes, step for step. Phase 2 of the roadmap, still open, and it has a known
   obstacle: `sub_sam` samples from a sorted list while the reference samples from
   a set, so with the same RNG state the two choose different neighbours. Exact
   parity needs a `--legacy-sampling` switch used only in the Python 3.10
   reference environment.
2. **No firewall ablation.** All four runs used the reference's target encoder,
   fitted on `X_train, y_train`, so label information reaches the features. By
   this project's own definition these are **leaky** numbers. The honest figure is
   not yet measured, and this is now the largest threat to the headline result.
3. **Synthetic topology.** Every destination IP is randomised before the graph is
   built, so the model has never seen real network structure. Inherited from the
   reference; applies to any comparison with the paper.
4. **Unknown protocol gap.** We do not know why the paper's Table 5 and Table 14
   disagree on test-set size (≈339,871 implied vs 2,113,290 reported). The
   agreement in §2 is between our run and Table 12 only.
5. **Rare-class behaviour is not characterised.** Benign and Theft vary by tens of
   points across four seeds. No claim about them is supportable on this evidence.
6. **n = 4.** Enough to see that weighted metrics are stable and rare classes are
   not. Not enough to estimate a distribution.

---

## 7. Where the artifacts live

One directory per run, so a copy pulled from another machine keeps its structure:

```
outputs/
  full_v3/                 run_full_v3.json  loss_full_v3.csv
  seed_1/                  confusion_matrix_full_v3.png
  seed_2/                  model_full_v3.pt   log_full_v3.pt
  seed_3/                  full_v3.log
  gpu_smoke/               early harness checks (not results)
  real_smoke/
  real_step/
  _summary/seeds.out       console transcript of the three-seed batch
```

Each run directory holds: the manifest (`run_<id>.json`, the source of every number
above), the loss curve, the confusion matrix, both checkpoints, and the console
log. `outputs/` is gitignored — these stay local, but keeping them makes this
document's numbers re-derivable.

Pulling a fresh run from the server:

```powershell
scp -P 2003 -r "darchiny@192.168.1.12:~/negsc-fraud-detection/outputs/seed_4" outputs\
```

---

## 8. Run history

Two of the three early failures were harness bugs, not model problems. The fixes
are part of the codebase now.

| Run | Outcome | Cause | Fix |
|---|---|---|---|
| `full_lab` | ✗ wrong scale | `--sample-frac` defaulted to 0.03, so the already-sampled cache was sampled again: 33,934 rows, **one** chunk | default is `1.0`; warns if applied to a cache (`e0b5d0b`) |
| `full_lab_v2` | ✗ crashed at predict | 23 chunks trained, then the predict stage ran out of GPU memory under autograd — ~2.1 GB of retained activations across three heads on a 680k-edge graph. Surfaced as `NVML_SUCCESS == r INTERNAL ASSERT FAILED` because the allocator could not query device limits on MIG. Training was **lost**: the checkpoint was written only after predict. | `no_grad` in `embed_graphs`; checkpoint after every chunk; loss CSV before predict |
| `full_v3` | ✓ | — | — |
| `seed_1/2/3` | ✓ | — | — |

---

## 9. Next

| # | Step | Why |
|---|---|---|
| 1 | **Firewall ablation (L0 vs L1)** | the 94.92% is leaky; this is the largest threat to the result |
| 2 | Phase 2 parity gate (+ `--legacy-sampling`) | separates "similar number" from "same computation" |
| 3 | Phase 3 deviation audit | the flat loss (§4) is the first item to explain |

---

## Appendix — reproducing any run

```bash
cd ~/negsc-fraud-detection
source ~/.venvs/negsc/bin/activate
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python main.py --seed 42 --run-id full_v3 --log-every 1
```

Requires `data_raw/sample_3pct.csv` with sha256
`e2157235acae8f34f35c7f81391dd143bf1fddeacb16c3c641eec2b9950ff0a9`, commit
`98edffe`, and the environment in `ENV.md`. Verify a rerun by comparing
`outputs/<run_id>/loss_<run_id>.csv` row for row.