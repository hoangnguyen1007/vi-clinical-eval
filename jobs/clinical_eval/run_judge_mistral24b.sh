#!/bin/bash
#SBATCH --job-name=vce_mistral24b
#SBATCH --output=/datastore/khanhnd/vixray/workspaces/HoangNguyen/logs/vce_mistral24b_%j.out
#SBATCH --error=/datastore/khanhnd/vixray/workspaces/HoangNguyen/logs/vce_mistral24b_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --chdir=/datastore/khanhnd/vixray/vi_clinical_eval

# =============================================================================
# Vi-Clinical-Eval v2.0 | Slot 1 | Judge B: Mistral-Small-24B-Instruct-2501 (AWQ/4-bit)
# Max 3 concurrent GPU jobs on khanhnd (NO 1-hour sbatch spacing rule).
# All model weights stay strictly inside $NODE_TMP and are deleted on EXIT.
# =============================================================================

set -euo pipefail
umask 077

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="${SLURM_CPUS_TASK:-8}"
export PYTHONPATH="/datastore/khanhnd/vixray/vi_clinical_eval/src:${PYTHONPATH:-}"

MODEL_ID="${JUDGE_MODEL_ID:-Qwen/Mistral-Small-24B-Placeholder}"
# Set default Hugging Face 4-bit repo or override via: sbatch --export=ALL,JUDGE_MODEL_ID=<repo>
if [ "$MODEL_ID" = "Qwen/Mistral-Small-24B-Placeholder" ]; then
    MODEL_ID="casperhansen/mistral-small-24b-instruct-2501-awq"
fi

INPUT_JSONL="${INPUT_JSONL:-results_clinical_eval/val_viradjudge_160.jsonl}"
OUTPUT_JSONL="${OUTPUT_JSONL:-results_clinical_eval/tier2_mistral24b_radjudge.jsonl}"

ENV_PREFIX="/datastore/khanhnd/miniconda3/envs/qwen35_env"
export CONDA_PREFIX="$ENV_PREFIX"
export PATH="$ENV_PREFIX/bin:$PATH"

NODE_TMP="${SLURM_TMPDIR:-/tmp}/${USER}_vce_mistral_${SLURM_JOB_ID:-manual}"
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
LOCAL_MODEL_DIR="$NODE_TMP/models/mistral24b"
python3 - "$MODEL_ID" "$LOCAL_MODEL_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], max_workers=8)
print("Downloaded judge model to node scratch!")
EOF

mkdir -p "$(dirname "$OUTPUT_JSONL")"
python3 -m vi_clinical_eval.tier2_judge \
    --input "$INPUT_JSONL" \
    --output "$OUTPUT_JSONL" \
    --model-dir "$LOCAL_MODEL_DIR" \
    --max-new-tokens 768
