#!/bin/bash
#SBATCH --job-name=vce_probes
#SBATCH --output=/datastore/khanhnd/vixray/results_clinical_eval/logs/probes/vce_probes_%j.out
#SBATCH --error=/datastore/khanhnd/vixray/results_clinical_eval/logs/probes/vce_probes_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --chdir=/datastore/khanhnd/vixray/vi_clinical_eval

# =============================================================================
# Vi-Clinical-Eval v2.0 | Slot 3 | 3 Diagnostic Probes (Zero Training Required!)
#   1. Blind-Image Visual Reliance (blank & shuffled -> Δ_vis)
#   2. S1-Findings -> S3-Turn2 Hybrid Decoupled Cascade
#   3. Oracle GT Findings -> S3-Turn2 Error Cascade Decomposition
# Run `bash jobs/clinical_eval/init_hpc_dirs.sh` once before first `sbatch`.
# All outputs go strictly under RESULTS_ROOT (outside the Git repo).
# =============================================================================

set -euo pipefail
umask 077

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="${SLURM_CPUS_TASK:-8}"
REPO_ROOT="/datastore/khanhnd/vixray/vi_clinical_eval"
RESULTS_ROOT="${RESULTS_ROOT:-/datastore/khanhnd/vixray/results_clinical_eval}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

SPLIT="${SPLIT:-val}"
ALLOW_FROZEN_TEST="${ALLOW_FROZEN_TEST:-0}"

if [ "$SPLIT" != "val" ] && [ "$SPLIT" != "test" ]; then
    echo "ERROR: SPLIT must be 'val' or 'test', got '$SPLIT'" >&2
    exit 1
fi
if [ "$SPLIT" = "test" ] && [ "$ALLOW_FROZEN_TEST" != "1" ]; then
    echo "ERROR: ZERO TEST LEAKAGE GUARD — set ALLOW_FROZEN_TEST=1 only after v2.0-frozen!" >&2
    exit 1
fi

S3_CKPT="${S3_CKPT:-/datastore/khanhnd/vixray/workspaces/ThanhNguyen/checkpoints/qwen35_stage3/checkpoint-best}"
S1_UNIFIED="${S1_UNIFIED:-${RESULTS_ROOT}/${SPLIT}/unified/qwen35_s1_${SPLIT}_unified.jsonl}"
OUT_DIR="${OUT_DIR:-${RESULTS_ROOT}/${SPLIT}/probes}"

ENV_PREFIX="/datastore/khanhnd/miniconda3/envs/qwen35_env"
export CONDA_PREFIX="$ENV_PREFIX"
export PATH="$ENV_PREFIX/bin:$PATH"

NODE_TMP="${SLURM_TMPDIR:-/tmp}/${USER}_vce_probes_${SLURM_JOB_ID:-manual}"
mkdir -p "$NODE_TMP/hf" "$NODE_TMP/tmp"
cleanup() {
    echo "=== [CLEANUP] Removing $NODE_TMP ==="
    rm -rf "$NODE_TMP"
}
trap cleanup EXIT

export TMPDIR="$NODE_TMP/tmp"
export HF_HOME="$NODE_TMP/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "=================================================================="
echo "[Vi-Clinical-Eval v2.0 | Slot 3 | 3 Diagnostic Probes]"
echo "TIMESTAMP    : $(date -Is)"
echo "SLURM_JOB_ID : ${SLURM_JOB_ID:-manual}"
echo "HOSTNAME     : $(hostname)"
echo "GIT_SHA      : ${GIT_SHA}"
echo "ENV_PREFIX   : ${ENV_PREFIX}"
echo "SPLIT        : ${SPLIT}"
echo "S3_CKPT      : ${S3_CKPT}"
echo "S1_UNIFIED   : ${S1_UNIFIED}"
echo "OUT_DIR      : ${OUT_DIR}"
echo "NODE_TMP     : ${NODE_TMP}"
echo "=================================================================="

nvidia-smi
mkdir -p "$OUT_DIR"

python3 -m vi_clinical_eval.diagnostic_probes blind-image \
    --model-dir "$S3_CKPT" --cache-dir "$HF_DATASETS_CACHE" \
    --split "$SPLIT" --stage 3 --perturb shuffled --output-dir "$OUT_DIR"

python3 -m vi_clinical_eval.diagnostic_probes oracle-cascade \
    --model-dir "$S3_CKPT" --cache-dir "$HF_DATASETS_CACHE" \
    --split "$SPLIT" --output-dir "$OUT_DIR"

if [ -f "$S1_UNIFIED" ]; then
    python3 -m vi_clinical_eval.diagnostic_probes s1-to-s3-hybrid \
        --model-dir "$S3_CKPT" --cache-dir "$HF_DATASETS_CACHE" \
        --split "$SPLIT" --s1-unified "$S1_UNIFIED" --output-dir "$OUT_DIR"
else
    echo "WARN: S1 unified file not found at $S1_UNIFIED — skipping s1-to-s3-hybrid."
fi
