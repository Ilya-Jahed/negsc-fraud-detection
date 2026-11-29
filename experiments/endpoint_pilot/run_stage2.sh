#!/usr/bin/env bash
# The only lab entrypoint: Stage 1, single-seed Stage 2, then STOP.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
DATA_PATH="${1:-${HOME}/negsc-fraud-detection/data_raw/sample_3pct.csv}"
RUN_DIR="${2:-outputs/endpoint_stage2_pilot_v2}"
python -m experiments.endpoint_pilot.stage1 --data "${DATA_PATH}" --out outputs/endpoint_stage1
python -m experiments.endpoint_pilot.pilot --data "${DATA_PATH}" --out "${RUN_DIR}" --stage1-report outputs/endpoint_stage1/stage1_report.json
python -m experiments.endpoint_pilot.review_results --run "${RUN_DIR}"
