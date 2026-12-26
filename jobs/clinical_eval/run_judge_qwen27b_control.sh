#!/bin/bash
#SBATCH --job-name=vce_qwen27b_ctrl
#SBATCH --output=/datastore/khanhnd/vixray/workspaces/HoangNguyen/logs/vce_qwen27b_ctrl_%j.out
#SBATCH --error=/datastore/khanhnd/vixray/workspaces/HoangNguyen/logs/vce_qwen27b_ctrl_%j.err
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
# =============================================================================

set -euo pipefail
umask 077

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="${SLURM_CPUS_TASK:-8}"
export PYTHONPATH="/datastore/khanhnd/vixray/vi_clinical_eval/src:${PYTHONPATH:-}"

MODEL_ID="${JUDGE_MODEL_ID:-Qwen/Qwen3.5-27B-AWQ}"
INPUT_JSONL="${INPUT_JSONL:-results_clinical_eval/test_qwen35_s3_unified.jsonl}"
OUTPUT_JSONL="${OUTPUT_JSONL:-results_clinical_eval/tier2_qwen27b_control.jsonl}"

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

export TMPDIR="$NODE_TMP/tmp"
export HF_HOME="$NODE_TMP/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$NODE_TMP/torch"
export TRITON_CACHE_DIR="$NODE_TMP/triton"

nvidia-smi
LOCAL_MODEL_DIR="$NODE_TMP/models/qwen27b_awq"
python3 - "$MODEL_ID" "$LOCAL_MODEL_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], max_workers=8)
print("Downloaded Qwen3.5-27B-AWQ control judge to node scratch!")
EOF

mkdir -p "$(dirname "$OUTPUT_JSONL")"
python3 -m vi_clinical_eval.tier2_judge \
    --input "$INPUT_JSONL" \
    --output "$OUTPUT_JSONL" \
    --model-dir "$LOCAL_MODEL_DIR" \
    --max-new-tokens 768
