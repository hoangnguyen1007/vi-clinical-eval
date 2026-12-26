#!/usr/bin/env bash
# Pure-CPU Tier 1 batch evaluation for all 6 ViX-Ray model/stage runs on UIT HPC.
# Usage:
#   bash jobs/clinical_eval/run_tier1_all_cpu.sh val [optional_metadata_jsonl]
#   bash jobs/clinical_eval/run_tier1_all_cpu.sh test [optional_metadata_jsonl] --allow-frozen-test
#
# Note: Runs in < 30 seconds on CPU (no GPU slot needed).

set -euo pipefail

SPLIT="${1:-val}"
METADATA="${2:-}"
ALLOW_FROZEN="${3:-}"

if [[ "$SPLIT" != "val" && "$SPLIT" != "test" ]]; then
  echo "ERROR: split must be 'val' or 'test', got '$SPLIT'" >&2
  exit 1
fi

if [[ "$SPLIT" == "test" && "$ALLOW_FROZEN" != "--allow-frozen-test" ]]; then
  echo "ERROR: ZERO TEST LEAKAGE GUARD — pass --allow-frozen-test only after v2.0-frozen tag!" >&2
  exit 1
fi

REPO_ROOT="${REPO_ROOT:-/datastore/khanhnd/vixray/vi_clinical_eval}"
WS_ROOT="${WS_ROOT:-/datastore/khanhnd/vixray/workspaces}"
OUT_DIR="${OUT_DIR:-/datastore/khanhnd/vixray/results_clinical_eval/tier1_${SPLIT}}"
PYTHON_BIN="${PYTHON_BIN:-/datastore/khanhnd/miniconda3/envs/qwen35_env/bin/python}"

cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1

SPLIT_DIR="best_${SPLIT}"
RUN_ARGS=(
  --run "qwen35_s1_fnd=${WS_ROOT}/QuocNguyen/results/qwen35_stage1/${SPLIT_DIR}/predictions.jsonl:qwen35_4b:1:findings"
  --run "qwen35_s2_imp=${WS_ROOT}/HoangNguyen/results/qwen35_stage2/${SPLIT_DIR}/predictions.jsonl:qwen35_4b:2:impressions"
  --run "qwen35_s3_fnd=${WS_ROOT}/ThanhNguyen/results/qwen35_stage3/${SPLIT_DIR}/predictions.jsonl:qwen35_4b:3:findings"
  --run "qwen35_s3_imp=${WS_ROOT}/ThanhNguyen/results/qwen35_stage3/${SPLIT_DIR}/predictions.jsonl:qwen35_4b:3:impressions"
  --run "internvl25_s1_fnd=${WS_ROOT}/QuocNguyen/results/internvl25_stage1/${SPLIT_DIR}/predictions.jsonl:internvl25_1b:1:findings"
  --run "internvl25_s2_imp=${WS_ROOT}/HoangNguyen/results/internvl25_stage2/${SPLIT_DIR}/predictions.jsonl:internvl25_1b:2:impressions"
  --run "internvl25_s3_fnd=${WS_ROOT}/ThanhNguyen/results/internvl25_stage3/${SPLIT_DIR}/predictions.jsonl:internvl25_1b:3:findings"
  --run "internvl25_s3_imp=${WS_ROOT}/ThanhNguyen/results/internvl25_stage3/${SPLIT_DIR}/predictions.jsonl:internvl25_1b:3:impressions"
)

CMD=("$PYTHON_BIN" -m vi_clinical_eval.tier1_batch --split "$SPLIT" --output-dir "$OUT_DIR" "${RUN_ARGS[@]}")
if [[ -n "$METADATA" && "$METADATA" != "--allow-frozen-test" ]]; then
  CMD+=(--metadata "$METADATA")
fi
if [[ "$ALLOW_FROZEN" == "--allow-frozen-test" || "$METADATA" == "--allow-frozen-test" ]]; then
  CMD+=(--allow-frozen-test)
fi

echo "[run_tier1_all_cpu] Running: ${CMD[*]}"
"${CMD[@]}"
echo "[run_tier1_all_cpu] Summary written to ${OUT_DIR}/tier1_summary_all.csv"
