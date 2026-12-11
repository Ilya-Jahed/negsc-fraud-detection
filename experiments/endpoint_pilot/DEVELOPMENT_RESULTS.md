# BoT-IoT Development Record

The original baseline is tagged `reimplementation-complete`. The development
experiments compare a native NEGSC encoder and its flow-aware readout with a
flow-only MLP. The original affine endpoint readout is a secondary diagnostic.

## Evidence Before the Development Split

- The ordered-pair audit found 22,215 native pairs with conflicting labels and
  an endpoint-only accuracy ceiling of 93.3515% on 339,342 original test flows.
  Destination reassignment produced zero conflicting pairs in that split.
- The frozen attention audit traced a large single-flow effect in the archived
  checkpoint. Removing the selected context flow changed 58,144 predictions
  and corrected 57,158. The degree-matched control changed zero. The same
  intervention harmed the zero-epoch readout.
- The fresh original-linear BoT-IoT replication changed predictions in 13 of
  18 trained seed/destination cases. One case met its predefined strong
  harmful-context criterion. The separate CSE pilot ran after a numerical
  scaler correction and predicted only two of 15 classes. Its 13.10%
  Macro-F1 leaves the transfer question unresolved.

See the [historical runbook](LAB_RUN.md) for reproduction commands and evidence
locations. These earlier test rows served as diagnostic data during the
development study.

## Frozen BoT-IoT Development Split

The seed-13 raw-to-cache replay reproduced all 1,131,139 cache rows byte for
byte. The exposure ledger also covers exact predictor matches to the released
NEGSC test reference. Its union contains 1,241,723 raw IDs. Quarantine removed
3,466 additional candidates before assignment, including 210 duplicate
predictor matches under different raw IDs. The split uses separate row and
predictor-fingerprint checks for each partition and against that exposure
union. All checked overlaps were zero. Some sockets occur in multiple
partitions, consistent with the within-dataset evaluation.

| Partition | Original rows | Benign | Theft |
|---|---:|---:|---:|
| Train | 767,852 | 2,738 | 1,642 |
| Validation | 164,541 | 587 | 352 |
| Reserved confirmation | 164,540 | 587 | 352 |

Candidate sampling uses a 3% draw for the common classes and retains all
eligible Theft rows for minority support. The group-aware partition algorithm
uses seed 20261211 and a 70/15/15 target. The locked `split_manifest.json`
has SHA-256 `c2f9e7cc7fa00e26e93ebb3356bb8a63559464f00184301ffdd1c6e854449acf`.
It identifies the data, both 35,000-row pretraining chunks and the validation
sidecars. The complete package is kept locally under
`output/bot_development_split_2026-12-11/`.

The CPU entry points for the data ledger are
`python -m experiments.endpoint_pilot.bot_development_split --help` and
`python -m experiments.endpoint_pilot.bot_development_partition --help`.
The original release CSV is an explicit scan input. Use the already verified
split package for the baseline runner, which checks the published manifest
digest and the train/validation artifact hashes before preprocessing.

## Validation Baselines

Each seed used 60 encoder updates with 64 accepted subgraphs per update and
500 readout minibatches of 1,024 rows. The paired MLPs share initialization and
minibatches within a seed. All three seeds use the same split and chunk rows.

| Seed | Native flow-aware accuracy / Macro-F1 / Benign FPR | Flow-only accuracy / Macro-F1 / Benign FPR | Original linear accuracy / Macro-F1 / Benign FPR |
|---:|---|---|---|
| 1 | 94.80% / 73.26% / 57.92% | 98.27% / 86.29% / 34.07% | 18.38% / 9.91% / 98.98% |
| 2 | 95.60% / 74.98% / 41.91% | 98.24% / 85.94% / 36.29% | 67.93% / 38.90% / 96.25% |
| 3 | 94.55% / 72.40% / 78.19% | 98.27% / 87.44% / 34.41% | 36.81% / 22.10% / 98.98% |

The primary flow-aware head's mean harmful-context scores were 0, 0 and
0.0062 percentage points across the six validation destinations. Zero of
three seeds reached the proposed threshold of at least one point in two
seeds. The original linear head showed both directions at `192.168.100.3:80`.
Omitting the selected context changed accuracy from 83.53% to 70.54% in seed
2 and from 8.40% to 71.57% in seed 3. The controls gave the intact accuracy in
both cases. At `192.168.100.5:80`, the selected omission changed zero target
predictions for both readouts in all three seeds.

| Seed | Profiled wall time | Peak Torch allocated | Peak Torch reserved |
|---:|---:|---:|---:|
| 1 | 37.27 s | 2.04 GiB | 3.13 GiB |
| 2 | 37.40 s | 2.04 GiB | 3.13 GiB |
| 3 | 37.67 s | 2.04 GiB | 3.13 GiB |

Independent checks reconstructed 252 baseline and 42 flow-only cohort scores
per seed from the saved logits. The ignored result directories
`output/bot_development_seed{1,2,3}/` contain the full predictions, sampler
logs, profile and verification. The cross-seed report is indexed in
`output/RESEARCH_INDEX.html`. The repair arms passed synthetic CPU and CUDA
checks. Real-data repair runs remain pending and confirmation is reserved.

## Reproduce One Development Run

On the lab GPU activate the recorded environment and use a fresh output folder.
Run the command once per desired seed. The validation evaluator runs as part
of each authorized baseline execution.

```bash
source /root/.venvs/negsc/bin/activate
python -u -m experiments.endpoint_pilot.bot_development_seed1 \
  --seed 2 --split-dir /path/to/locked_development_split --out outputs/bot_dev_seed2
python -m experiments.endpoint_pilot.verify_development_baseline \
  --split-dir /path/to/locked_development_split --run outputs/bot_dev_seed2
```

See [validation evaluation](VALIDATION_CONTEXT.md) for the frozen inputs,
selection rules and standalone CPU check.
