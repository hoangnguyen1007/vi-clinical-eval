#!/bin/bash
#SBATCH --job-name=vce_qwen27b_ctrl
#SBATCH --output=/datastore/khanhnd/vixray/results_clinical_eval/logs/%x_%j.out
#SBATCH --error=/datastore/khanhnd/vixray/results_clinical_eval/logs/%x_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --chdir=/datastore/khanhnd/vixray/vi_clinical_eval

# =============================================================================
# Vi-Clinical-Eval v2.0 | Control Judge C: Qwen3.5-27B-AWQ (ONLY for Δ_self Bias Audit!)
# Do NOT use Qwen3.5-27B as a standalone judge for Qwen3.5-4B vs InternVL2.5-1B.
# Run `bash jobs/clinical_eval/init_hpc_dirs.sh` once before first `sbatch`.
# All outputs go strictly under RESULTS_ROOT (outside the Git repo).
# =============================================================================

set -euo pipefail
umask 077

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
REPO_ROOT="/datastore/khanhnd/vixray/vi_clinical_eval"
RESULTS_ROOT="${RESULTS_ROOT:-/datastore/khanhnd/vixray/results_clinical_eval}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

SPLIT="${SPLIT:-val}"
TARGET="${TARGET:-qwen35_s3_unified}"
LIMIT="${LIMIT:-}"
RESUME="${RESUME:-0}"
PROMPT_PATH="${PROMPT_PATH:-}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"
ALLOW_FROZEN_TEST="${ALLOW_FROZEN_TEST:-0}"

if [ "$SPLIT" != "val" ] && [ "$SPLIT" != "test" ]; then
    echo "ERROR: SPLIT must be 'val' or 'test', got '$SPLIT'" >&2
    exit 1
fi
if [ "$SPLIT" = "test" ] && [ "$ALLOW_FROZEN_TEST" != "1" ]; then
    echo "ERROR: ZERO TEST LEAKAGE GUARD — set ALLOW_FROZEN_TEST=1 only after v2.0-frozen!" >&2
    exit 1
fi

MODEL_ID="${JUDGE_MODEL_ID:-Qwen/Qwen3.5-27B-AWQ}"
if [ "$TARGET" = "radjudge" ]; then
    DEFAULT_INPUT="${RESULTS_ROOT}/val/radjudge/val_viradjudge_160.jsonl"
else
    DEFAULT_INPUT="${RESULTS_ROOT}/${SPLIT}/unified/${TARGET}.jsonl"
fi
INPUT_JSONL="${INPUT_JSONL:-$DEFAULT_INPUT}"
OUTPUT_JSONL="${OUTPUT_JSONL:-${RESULTS_ROOT}/${SPLIT}/tier2_qwen27b_ctrl/${TARGET}.jsonl}"

ENV_PREFIX="/datastore/khanhnd/miniconda3/envs/qwen35_env"
export CONDA_PREFIX="$ENV_PREFIX"
export PATH="$ENV_PREFIX/bin:$PATH"

NODE_TMP="${SLURM_TMPDIR:-/tmp}/${USER}_vce_qwenctrl_${SLURM_JOB_ID:-manual}"
mkdir -p "$NODE_TMP/models" "$NODE_TMP/hf" "$NODE_TMP/tmp"
cleanup() {
    echo "=== [CLEANUP] Removing $NODE_TMP ==="
    rm -rf "$NODE_TMP"
}
trap cleanup EXIT

# Preserve host HF token path BEFORE overriding HF_HOME to empty node scratch
DEFAULT_TOKEN_PATH="${HF_HOME:-$HOME/.cache/huggingface}/token"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$DEFAULT_TOKEN_PATH}"

export TMPDIR="$NODE_TMP/tmp"
export HF_HOME="$NODE_TMP/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$NODE_TMP/torch"
export TRITON_CACHE_DIR="$NODE_TMP/triton"

GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "=================================================================="
echo "[Vi-Clinical-Eval v2.0 | Control Judge C Qwen3.5-27B-AWQ]"
echo "TIMESTAMP    : $(date -Is)"
echo "SLURM_JOB_ID : ${SLURM_JOB_ID:-manual}"
echo "HOSTNAME     : $(hostname)"
echo "GIT_SHA      : ${GIT_SHA}"
echo "ENV_PREFIX   : ${ENV_PREFIX}"
echo "MODEL_ID     : ${MODEL_ID}"
echo "SPLIT/TARGET : ${SPLIT} / ${TARGET}"
echo "LIMIT/RESUME : ${LIMIT:-all} / ${RESUME}"
echo "LOAD_IN_4BIT : ${LOAD_IN_4BIT}"
echo "INPUT_JSONL  : ${INPUT_JSONL}"
echo "OUTPUT_JSONL : ${OUTPUT_JSONL}"
echo "NODE_TMP     : ${NODE_TMP}"
echo "=================================================================="

if [[ "${MODEL_ID,,}" == *awq* ]]; then
    echo "WARNING: AWQ models require 'gptqmodel' (currently missing in qwen35_env; only bitsandbytes 0.50.2 is installed). Consider overriding JUDGE_MODEL_ID with a bnb-4bit repo or non-AWQ repo + LOAD_IN_4BIT=1." >&2
fi

nvidia-smi
LOCAL_MODEL_DIR="$NODE_TMP/models/qwen27b_awq"
python3 - "$MODEL_ID" "$LOCAL_MODEL_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], max_workers=8)
print("Downloaded Qwen3.5-27B-AWQ control judge to node scratch!")
EOF

EXTRA_ARGS=()
if [ "$LOAD_IN_4BIT" = "1" ]; then
    EXTRA_ARGS+=(--load-in-4bit)
fi
if [ -n "$LIMIT" ]; then
    EXTRA_ARGS+=(--limit "$LIMIT")
fi
if [ "$RESUME" = "1" ]; then
    EXTRA_ARGS+=(--resume)
fi
if [ -n "$PROMPT_PATH" ]; then
    EXTRA_ARGS+=(--prompt "$PROMPT_PATH")
fi

mkdir -p "$(dirname "$OUTPUT_JSONL")"
python3 -m vi_clinical_eval.tier2_judge \
    --input "$INPUT_JSONL" \
    --output "$OUTPUT_JSONL" \
    --model-dir "$LOCAL_MODEL_DIR" \
    --max-new-tokens 768 \
    "${EXTRA_ARGS[@]}"

if [ "$TARGET" = "radjudge" ] && [ -z "$LIMIT" ]; then
    REPORT_JSON="${OUTPUT_JSONL%.jsonl}_gate1_report.json"
    python3 -m vi_clinical_eval.tier2_judge \
        --score-radjudge "$INPUT_JSONL" \
        --predictions "$OUTPUT_JSONL" \
        --evaluator-name "qwen35_27b_awq_ctrl" \
        --output "$REPORT_JSON"
fi
