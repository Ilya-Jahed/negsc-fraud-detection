# Validation Context Evaluation

The evaluator uses the validation CSV and its original raw-row ID sidecar from
the verified BoT-IoT split. It validates their checksums before processing them.
Both omission conditions start from the intact graph. Each keeps every original
query and the fixed direct flow features. The two conditions share the same
selected row IDs across all arms and encoder states.

Run the production destination selection without a model:

```powershell
python -m experiments.endpoint_pilot.validation_context --split-dir output/bot_development_split_2026-12-11 --out output/bot_validation_context_selection
```

Exercise selection, omission and scoring on a synthetic fixture:

```powershell
python -m experiments.endpoint_pilot.validation_context --smoke --out output/bot_validation_context_smoke
```

After development training, provide the frozen weights and prepared validation
features with `--bundle`. Use a fresh output directory for each paired seed.

```powershell
python -m experiments.endpoint_pilot.validation_context --split-dir output/bot_development_split_2026-12-11 --bundle outputs/paired_seed_1.pt --out output/bot_validation_context_seed_1
```

The bundle is a dictionary loadable with `torch.load(weights_only=True)`.
It contains these entries:

- `split_manifest_sha256` is the locked split manifest's byte-level digest.
- `validation_row_ids`, `direct_x` and `log_graph_x` are CPU tensors in the
  original validation CSV order. Use the corresponding arrays from
  `FittedFlowFeatures.transform` after fitting preprocessing on train.
- `classes` is the fitted label encoder's class list in class-index order.
- `feature_columns` is the fitted feature list in order. The evaluator checks
  that both feature arrays agree outside the two graph log1p columns.
- `model_seed` and `encoder_caps` record the paired seed and the three fixed
  caps calibrated from the raw baseline encoder's two training chunks.
- `arms` is keyed by the four arm names in `development_arms.py`. Each arm has
  `trained` and `zero_epoch` records. Each record contains `model`, the full
  model state dict, and `heads`, a dictionary with the fitted
  `mlp_pair_flow` and `linear_pair` state dicts. An optional `training`
  dictionary carries its recorded optimizer and sampling budget.
- `flow_only_head` is the fitted graph-free `mlp_flow_only` state dict.

The result JSON records the selected targets, original context rows, degree
distance, attention statistics, condition scores and resource measurements.
The query file provides the original row ID and label order for every saved
forward/reverse logit array. The evaluation runs with frozen weights and
performs zero optimizer updates.
