#!/usr/bin/env bash
# Pure-CPU Tier 1 batch evaluation for all 6 ViX-Ray model/stage runs on UIT HPC.
# Usage:
#   bash jobs/clinical_eval/run_tier1_all_cpu.sh val [optional_metadata_jsonl]
#   bash jobs/clinical_eval/run_tier1_all_cpu.sh test [optional_metadata_jsonl] --allow-frozen-test
#
# Spec: docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md (runs in < 30s on CPU; 0 GPU slots needed).

set -euo pipefail

SPLIT="${1:-val}"
ARG2="${2:-}"
ARG3="${3:-}"

METADATA=""
ALLOW_FROZEN=""
if [[ "$ARG2" == "--allow-frozen-test" ]]; then
  ALLOW_FROZEN="--allow-frozen-test"
elif [[ -n "$ARG2" ]]; then
  METADATA="$ARG2"
fi
if [[ "$ARG3" == "--allow-frozen-test" ]]; then
  ALLOW_FROZEN="--allow-frozen-test"
fi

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
RESULTS_ROOT="${RESULTS_ROOT:-/datastore/khanhnd/vixray/results_clinical_eval}"
OUT_DIR="${OUT_DIR:-${RESULTS_ROOT}/${SPLIT}/tier1}"
LOG_DIR="${LOG_DIR:-${RESULTS_ROOT}/logs/tier1}"
ENV_PREFIX="${ENV_PREFIX:-/datastore/khanhnd/miniconda3/envs/qwen35_env}"
PYTHON_BIN="${PYTHON_BIN:-${ENV_PREFIX}/bin/python}"

mkdir -p "$OUT_DIR" "$LOG_DIR"
RUN_TAG="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/tier1_${SPLIT}_${RUN_TAG}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

if [[ -z "$METADATA" && -f "${RESULTS_ROOT}/metadata/${SPLIT}_metadata_540.jsonl" ]]; then
  METADATA="${RESULTS_ROOT}/metadata/${SPLIT}_metadata_540.jsonl"
fi

GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "=================================================================="
echo "[Vi-Clinical-Eval v2.0 | Tier 1 CPU Batch]"
echo "TIMESTAMP    : $(date -Is)"
echo "HOSTNAME     : $(hostname)"
echo "GIT_SHA      : ${GIT_SHA}"
echo "PYTHON_BIN   : ${PYTHON_BIN}"
echo "SPLIT        : ${SPLIT}"
echo "METADATA     : ${METADATA:-<none>}"
echo "OUT_DIR      : ${OUT_DIR}"
echo "LOG_FILE     : ${LOG_FILE}"
echo "=================================================================="

cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1

resolve_pred_file() {
  local override="$1"
  local base_dir="$2"
  if [[ -n "$override" ]]; then
    echo "$override"
    return 0
  fi
  if [[ -f "${base_dir}/predictions.jsonl" ]]; then
    echo "${base_dir}/predictions.jsonl"
  elif [[ -f "${base_dir}/detailed_predictions.jsonl" ]]; then
    echo "${base_dir}/detailed_predictions.jsonl"
  else
    echo "${base_dir}/predictions.jsonl"
  fi
}

SPLIT_DIR="best_${SPLIT}"
Q_S1="$(resolve_pred_file "${QWEN_S1_PATH:-}" "${WS_ROOT}/QuocNguyen/results/qwen35_stage1/${SPLIT_DIR}")"
Q_S2="$(resolve_pred_file "${QWEN_S2_PATH:-}" "${WS_ROOT}/HoangNguyen/results/qwen35_stage2/${SPLIT_DIR}")"
Q_S3="$(resolve_pred_file "${QWEN_S3_PATH:-}" "${WS_ROOT}/ThanhNguyen/results/qwen35_stage3/${SPLIT_DIR}")"
I_S1="$(resolve_pred_file "${INTERNVL_S1_PATH:-}" "${WS_ROOT}/QuocNguyen/results/internvl25_stage1/${SPLIT_DIR}")"
I_S2="$(resolve_pred_file "${INTERNVL_S2_PATH:-}" "${WS_ROOT}/HoangNguyen/results/internvl25_stage2/${SPLIT_DIR}")"
I_S3="$(resolve_pred_file "${INTERNVL_S3_PATH:-}" "${WS_ROOT}/ThanhNguyen/results/internvl25_stage3/${SPLIT_DIR}")"

echo "[Input Check]"
for label_path in \
  "qwen35_s1:${Q_S1}" \
  "qwen35_s2:${Q_S2}" \
  "qwen35_s3:${Q_S3}" \
  "internvl25_s1:${I_S1}" \
  "internvl25_s2:${I_S2}" \
  "internvl25_s3:${I_S3}"; do
  lbl="${label_path%%:*}"
  pth="${label_path#*:}"
  if [[ -f "$pth" ]]; then
    echo "  [FOUND]   ${lbl} -> ${pth}"
  else
    echo "  [MISSING] ${lbl} -> ${pth}"
  fi
done

RUN_ARGS=(
  --run "qwen35_s1_fnd=${Q_S1}:qwen35_4b:1:findings"
  --run "qwen35_s2_imp=${Q_S2}:qwen35_4b:2:impressions"
  --run "qwen35_s3_fnd=${Q_S3}:qwen35_4b:3:findings"
  --run "qwen35_s3_imp=${Q_S3}:qwen35_4b:3:impressions"
  --run "internvl25_s1_fnd=${I_S1}:internvl25_1b:1:findings"
  --run "internvl25_s2_imp=${I_S2}:internvl25_1b:2:impressions"
  --run "internvl25_s3_fnd=${I_S3}:internvl25_1b:3:findings"
  --run "internvl25_s3_imp=${I_S3}:internvl25_1b:3:impressions"
)

CMD=("$PYTHON_BIN" -m vi_clinical_eval.tier1_batch --split "$SPLIT" --output-dir "$OUT_DIR" "${RUN_ARGS[@]}")
if [[ -n "$METADATA" ]]; then
  CMD+=(--metadata "$METADATA")
fi
if [[ "$ALLOW_FROZEN" == "--allow-frozen-test" ]]; then
  CMD+=(--allow-frozen-test)
fi

echo "[run_tier1_all_cpu] Running: ${CMD[*]}"
"${CMD[@]}"
echo "[run_tier1_all_cpu] Summary written to ${OUT_DIR}/tier1_summary_all.csv"
echo "[run_tier1_all_cpu] Full log saved to ${LOG_FILE}"
