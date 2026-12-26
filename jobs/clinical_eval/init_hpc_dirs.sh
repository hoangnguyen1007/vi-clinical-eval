#!/usr/bin/env bash
# Initialize the canonical off-Git UIT HPC directory tree for Vi-Clinical-Eval v2.0.
# Usage:
#   bash jobs/clinical_eval/init_hpc_dirs.sh
#   bash jobs/clinical_eval/init_hpc_dirs.sh --export-val-meta
#
# Spec: docs/HPC_OUTPUT_AND_LOGGING_SPEC.md

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/datastore/khanhnd/vixray/vi_clinical_eval}"
RESULTS_ROOT="${RESULTS_ROOT:-/datastore/khanhnd/vixray/results_clinical_eval}"
ENV_PREFIX="${ENV_PREFIX:-/datastore/khanhnd/miniconda3/envs/qwen35_env}"
EXPORT_VAL_META="${1:-}"

mkdir -p \
  "${RESULTS_ROOT}/logs/tier1" \
  "${RESULTS_ROOT}/logs/judge_mistral24b" \
  "${RESULTS_ROOT}/logs/judge_medgemma27b" \
  "${RESULTS_ROOT}/logs/judge_qwen27b_ctrl" \
  "${RESULTS_ROOT}/logs/probes" \
  "${RESULTS_ROOT}/metadata" \
  "${RESULTS_ROOT}/val/unified" \
  "${RESULTS_ROOT}/val/tier1" \
  "${RESULTS_ROOT}/val/radjudge" \
  "${RESULTS_ROOT}/val/tier2_mistral24b" \
  "${RESULTS_ROOT}/val/tier2_medgemma27b" \
  "${RESULTS_ROOT}/val/tier2_qwen27b_ctrl" \
  "${RESULTS_ROOT}/val/probes" \
  "${RESULTS_ROOT}/val/meta_eval" \
  "${RESULTS_ROOT}/test/unified" \
  "${RESULTS_ROOT}/test/tier1" \
  "${RESULTS_ROOT}/test/tier2_mistral24b" \
  "${RESULTS_ROOT}/test/tier2_medgemma27b" \
  "${RESULTS_ROOT}/test/tier2_qwen27b_ctrl" \
  "${RESULTS_ROOT}/test/probes" \
  "${RESULTS_ROOT}/test/final_report/figures"

GIT_SHA="unknown"
if [[ -d "${REPO_ROOT}/.git" ]]; then
  GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi

echo "=== [init_hpc_dirs] Vi-Clinical-Eval v2.0 ==="
echo "RESULTS_ROOT : ${RESULTS_ROOT}"
echo "REPO_ROOT    : ${REPO_ROOT} (git=${GIT_SHA})"
echo "ENV_PREFIX   : ${ENV_PREFIX} ($( [[ -x "${ENV_PREFIX}/bin/python" ]] && echo OK || echo MISSING ))"

VAL_META="${RESULTS_ROOT}/metadata/val_metadata_540.jsonl"
if [[ "$EXPORT_VAL_META" == "--export-val-meta" ]]; then
  if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    echo "ERROR: qwen35_env python not found at ${ENV_PREFIX}/bin/python" >&2
    exit 1
  fi
  NODE_TMP="${SLURM_TMPDIR:-/tmp}/${USER:-khanhnd}_vce_meta_$$"
  mkdir -p "${NODE_TMP}/hf" "${NODE_TMP}/tmp"
  cleanup() {
    rm -rf "$NODE_TMP"
  }
  trap cleanup EXIT
  export TMPDIR="${NODE_TMP}/tmp"
  export HF_HOME="${NODE_TMP}/hf"
  export HF_HUB_CACHE="${HF_HOME}/hub"
  export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
  export PYTHONDONTWRITEBYTECODE=1
  "${ENV_PREFIX}/bin/python" -m vi_clinical_eval.vocab_profiler \
    --export-metadata --split val --output "$VAL_META"
fi

echo "VAL_META     : ${VAL_META} ($( [[ -f "$VAL_META" ]] && echo PRESENT || echo MISSING — run with --export-val-meta inside sbatch/compute node ))"
echo "Directory tree ready!"
