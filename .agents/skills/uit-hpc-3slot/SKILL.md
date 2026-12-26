---
name: uit-hpc-3slot
description: >-
  UIT HPC Slurm execution playbook for Vi-Clinical-Eval v2.0 on account khanhnd.
  Covers 3 concurrent MIG 2g.35gb GPU slots (NO 1-hour sbatch spacing rule),
  qwen35_env activation, 3-zone storage quota safety ($NODE_TMP + trap cleanup EXIT),
  and LF line-ending hygiene for shell scripts edited on Windows.
---

# `uit-hpc-3slot` — UIT HPC Slurm & 3-Slot Parallel GPU Playbook

## 1. Hard Cluster Constraints (`khanhnd`)

- **Fixed partition & GPU:** `#SBATCH --account=uit --partition=normal --gres=gpu:2g.35gb:1 --cpus-per-task=8 --mem=48G` (never request `large`).
- **Concurrency limit:** Maximum **3 GPU jobs running simultaneously** on `khanhnd`.
- **NO 1-hour `sbatch` spacing rule:** Always check `squeue -u khanhnd` before submitting; keep total running GPU jobs ≤ 3.
- **No heavy compute or downloads on login node:** Always run inside `sbatch`.
- **Separate Conda environment:** Activate `/datastore/khanhnd/miniconda3/envs/qwen35_env`. **NEVER** use the `ribmapx` env and **NEVER** modify or upgrade the shared `vixray_env`.
- **Canonical Output & Logging Spec:** Always follow [docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md](../../../docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md) — store all logs and outputs strictly under `/datastore/khanhnd/vixray/results_clinical_eval/{logs,metadata,val,test}/` (outside the Git repo; subfolders created on demand by each task, never pre-created empty). Slurm GPU jobs default to `logs/%x_%j.{out,err}`.

## 2. Three-Zone Storage Safety

| Zone | Path | Allowed | Forbidden |
| :--- | :--- | :--- | :--- |
| **Home** | `/home/<user>` | Shell dotfiles only | Conda envs, weights, caches, datasets, logs |
| **Datastore (Code)** | `/datastore/khanhnd/vixray/vi_clinical_eval` | Git code, configs, `.sh`, small docs/summaries | Raw data, logs, `.jsonl` outputs, HF weights, caches |
| **Datastore (Results/Logs)** | `/datastore/khanhnd/vixray/results_clinical_eval` | `{logs,metadata,val,test}/` (task subfolders created on demand) | Pretrained HF weights, HF dataset caches, downloads |
| **Node Scratch** | `$SLURM_TMPDIR` (fallback `/tmp`) | **ONLY** place for HF weights, `HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `TORCH_HOME`, `TRITON_CACHE_DIR` | Persistent logs/outputs (deleted on `EXIT`) |

Every Slurm script **MUST** define:
```bash
NODE_TMP="${SLURM_TMPDIR:-/tmp}/${USER}_vce_${SLURM_JOB_ID:-manual}"
mkdir -p "$NODE_TMP/models" "$NODE_TMP/hf" "$NODE_TMP/tmp"
cleanup() { rm -rf "$NODE_TMP"; }
trap cleanup EXIT
```

## 3. Optimal 3-Slot Allocation (48h Rush)

- **Pre-flight:** `bash jobs/clinical_eval/init_hpc_dirs.sh` (creates `logs/<job_type>/`, `metadata/`, `val/`, `test/`).
- **CPU Tier 1 (< 30s, 0 GPU slot):** `bash jobs/clinical_eval/run_tier1_all_cpu.sh val` *(logs to `logs/tier1/`, outputs to `val/tier1/`)*.
- **Slot 1:** `jobs/clinical_eval/run_judge_mistral24b.sh` — Judge B (`casperhansen/mistral-small-24b-instruct-2501-awq`, ~15–19 GB VRAM).
- **Slot 2:** `jobs/clinical_eval/run_judge_medgemma27b.sh` — Judge A (`google/medgemma-27b-text-it` 4-bit, ~17–21 GB VRAM).
- **Slot 3:** `jobs/clinical_eval/run_diagnostic_probes.sh` — 3 Diagnostic Probes (`blind-image`, `oracle-cascade`, `s1-to-s3-hybrid`).
- **Backfill Slot 1/2:** `jobs/clinical_eval/run_judge_qwen27b_control.sh` — Control Judge C (`Qwen/Qwen3.5-27B-AWQ`) strictly for `Δ_self` bias audit.
- **Zero Test Leakage Bash Guard:** All scripts default to `SPLIT=val` and abort on `SPLIT=test` unless `ALLOW_FROZEN_TEST=1` (or `--allow-frozen-test`).
- **All-in-One Download Rule:** Batch Val/RadJudge/Test inputs inside a single job per Judge so weights are downloaded once to `$NODE_TMP`.

## 4. Windows → Linux Line-Ending Check

Slurm scripts edited on Windows **fail on Linux** if they have CRLF (`\r\n`). `.gitattributes` enforces `eol=lf`, and before submitting or merging verify:
```bash
git diff --check
# Linux check: file jobs/clinical_eval/*.sh   (must NOT say "CRLF line terminators")
```
