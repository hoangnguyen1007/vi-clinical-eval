# Quy Ước Môi Trường, Log & Thư Mục Kết Quả UIT HPC (`HPC_OUTPUT_AND_LOGGING_SPEC.md`)

> **Tài liệu bắt buộc (Single Source of Truth)** cho **cả 3 thành viên** và **mọi AI agent** (Antigravity, Claude Code, Codex, Cursor, Gemini CLI) khi viết script `.sh`/`.py`, nộp job `sbatch`, hoặc đọc/ghi kết quả **`vi-clinical-eval` (`Vi-Clinical-Eval v2.0`)** trên cụm **UIT HPC**.

---

## 1. Môi Trường Python Duy Nhất

| Môi trường | Đường dẫn | Quy định |
| :--- | :--- | :--- |
| **`qwen35_env`** *(Dùng cho toàn bộ `vi-clinical-eval`)* | `/datastore/khanhnd/miniconda3/envs/qwen35_env` | **Bắt buộc** cho cả job CPU (Tier 1) lẫn GPU (2 Judge, Control Judge, 3 Probes). |
| `vixray_env` *(Legacy)* | *(Shared cũ)* | **TUYỆT ĐỐI KHÔNG sửa/nâng cấp/cài đè** (đang pin `transformers 4.45–4.47`). |
| Env của `ribmapx` | *(Dự án khác)* | **KHÔNG dùng** cho dự án này. |

- Toàn bộ lõi CPU (`contracts.py`, `loader.py`, `vn_rad_normalizer.py`, `vocab_profiler.py`, `tier1_extractor.py`, `tier1_batch.py`, `viradjudge_builder.py`, `stats_meta_eval.py`) là **100% pure Python 3.10+ stdlib** — không cần cài thêm package mới.
- Thư viện `huggingface_hub` và `pyarrow` chỉ được lazy-import khi chạy `--from-hf-parquet` hoặc `--export-metadata`.

---

## 2. Một Gốc Output Duy Nhất Ngoài Repo Git (`RESULTS_ROOT`)

- **Code repo (chỉ chứa code/config/docs/tests):** `/datastore/khanhnd/vixray/vi_clinical_eval`
- **Gốc kết quả & log chung (NGOÀI Git repo):** **`/datastore/khanhnd/vixray/results_clinical_eval`**
- **Cấm tuyệt đối:** Không ghi log (`.out`/`.err`/`.log`), file `.jsonl`, `.csv` per-sample, hay checkpoints vào bên trong `/datastore/khanhnd/vixray/vi_clinical_eval/` hoặc `/home/<user>`. Không hardcode tên thành viên (`HoangNguyen`, `ThanhNguyen`, `QuocNguyen`) làm thư mục **ghi** cho các job `vi-clinical-eval` mới (chỉ **đọc** `workspaces/<Member>/results/...` và `checkpoints/...`).

```text
/datastore/khanhnd/vixray/results_clinical_eval/
├── logs/
│   ├── tier1/                # tier1_<split>_<YYYYMMDD_HHMMSS>.log
│   ├── judge_mistral24b/     # vce_mistral24b_<jobid>.out / .err
│   ├── judge_medgemma27b/    # vce_medgemma27b_<jobid>.out / .err
│   ├── judge_qwen27b_ctrl/   # vce_qwen27b_ctrl_<jobid>.out / .err
│   └── probes/               # vce_probes_<jobid>.out / .err
├── metadata/
│   ├── val_metadata_540.jsonl     # Xuất 1 lần bằng init_hpc_dirs.sh --export-val-meta
│   └── test_metadata_540.jsonl    # CHỈ xuất sau khi tag v2.0-frozen!
├── val/
│   ├── unified/              # <model>_s<stage>_val_unified.jsonl
│   ├── tier1/                # <run_name>/tier1_{metrics.json,per_sample.jsonl} + tier1_summary_all.{csv,json}
│   ├── radjudge/             # val_viradjudge_160.jsonl, val_human_audit_60.csv, tier1_radjudge_report.json
│   ├── tier2_mistral24b/     # <target>.jsonl (vd: radjudge.jsonl, qwen35_s3_val_unified.jsonl)
│   ├── tier2_medgemma27b/    # <target>.jsonl
│   ├── tier2_qwen27b_ctrl/   # <target>.jsonl (CHỈ đo thiên vị Δ_self)
│   ├── probes/               # probe_blind_image.json, probe_s1_to_s3_hybrid.json, probe_stage3_cascade.json
│   └── meta_eval/            # validation_gate_report.json, bias_delta_report.json
└── test/                     # KHÓA CỨNG cho tới khi tag v2.0-frozen (ALLOW_FROZEN_TEST=1 / --allow-frozen-test)
    ├── unified/
    ├── tier1/
    ├── tier2_mistral24b/
    ├── tier2_medgemma27b/
    ├── tier2_qwen27b_ctrl/
    ├── probes/
    └── final_report/         # summary_all_models.csv, bias_delta_report.json, figures/*.png
```

---

## 3. Quy Ước Đặt Tên & Bắt Buộc Khi Viết Script Mới (`.sh` / `.py`)

Mọi script Slurm/CPU mới trong `jobs/clinical_eval/` **bắt buộc** tuân thủ 8 điều sau:

1. **Line endings `LF` (`\n`):** Không để CRLF (`\r\n`).
2. **Header chuẩn & biến cấu hình:**
   - Dùng `REPO_ROOT="/datastore/khanhnd/vixray/vi_clinical_eval"` và `RESULTS_ROOT="${RESULTS_ROOT:-/datastore/khanhnd/vixray/results_clinical_eval}"`.
   - Với GPU job: `#SBATCH --account=uit --partition=normal --gres=gpu:2g.35gb:1 --cpus-per-task=8 --mem=48G --chdir=/datastore/khanhnd/vixray/vi_clinical_eval`.
3. **Phân tách log theo loại job:**
   - Slurm: `#SBATCH --output=/datastore/khanhnd/vixray/results_clinical_eval/logs/<job_type>/<job_name>_%j.out` (và `.err`).
   - Script chạy CPU trực tiếp: `exec > >(tee -a "${LOG_DIR}/<job_name>_${SPLIT}_${RUN_TAG}.log") 2>&1`.
4. **Banner truy vết ở đầu mọi log:** In rõ `TIMESTAMP`, `SLURM_JOB_ID`, `HOSTNAME`, `GIT_SHA`, `ENV_PREFIX`, `SPLIT` / `TARGET`, `INPUT`, `OUTPUT`, `NODE_TMP`.
5. **Zero Test Leakage Guard ở cả Bash lẫn Python:**
   - Mặc định `SPLIT="${SPLIT:-val}"`.
   - Chặn `SPLIT=test` nếu không truyền tường minh `ALLOW_FROZEN_TEST=1` (Slurm GPU) hoặc `--allow-frozen-test` (CLI CPU).
6. **Cache & weights chỉ nằm trong `$NODE_TMP`:** Mọi script GPU / tải HF bắt buộc tạo `NODE_TMP="${SLURM_TMPDIR:-/tmp}/${USER}_vce_<tag>_${SLURM_JOB_ID:-manual}"` và có `trap cleanup EXIT` (`rm -rf "$NODE_TMP"`).
7. **Tương thích cả `predictions.jsonl` và `detailed_predictions.jsonl`:** Khi đọc lại kết quả S1/S2/S3 cũ trong `workspaces/<Member>/results/...`, ưu tiên tự dò cả 2 tên file (giống hàm `resolve_pred_file` trong `run_tier1_all_cpu.sh`).
8. **Chạy `init_hpc_dirs.sh` trước `sbatch` lần đầu:** Slurm sẽ fail ngay lập tức nếu thư mục cha của `#SBATCH --output` chưa tồn tại.

---

## 4. Quickstart Copy-Paste Khi Lên UIT HPC

```bash
# Bước 1: Pull bản mới nhất từ main
cd /datastore/khanhnd/vixray/vi_clinical_eval
git pull origin main

# Bước 2: Khởi tạo toàn bộ cây thư mục log & results ngoài repo (+ xuất val_metadata_540.jsonl trên compute node)
bash jobs/clinical_eval/init_hpc_dirs.sh
# (Nếu muốn xuất val_metadata_540.jsonl ngay bằng non-image HF parquet: chạy với --export-val-meta)

# Bước 3: Chạy Tier 1 CPU cho cả 6 mốc Val (< 30 giây, 0 GPU slot, tự ghi log vào logs/tier1/)
bash jobs/clinical_eval/run_tier1_all_cpu.sh val
```

### Nộp 3 Slot GPU Song Song (khi đã chuẩn bị `val_viradjudge_160.jsonl` và `unified/*.jsonl`)

```bash
squeue -u khanhnd   # Giữ tối đa 3 job GPU chạy cùng lúc (KHÔNG có luật giãn cách 1 giờ)

# Slot 1 — Judge B (Mistral-Small-24B-AWQ)
sbatch --export=ALL,SPLIT=val,TARGET=radjudge jobs/clinical_eval/run_judge_mistral24b.sh

# Slot 2 — Judge A (MedGemma-27B 4-bit)
sbatch --export=ALL,SPLIT=val,TARGET=radjudge jobs/clinical_eval/run_judge_medgemma27b.sh

# Slot 3 — 3 Diagnostic Probes
sbatch --export=ALL,SPLIT=val jobs/clinical_eval/run_diagnostic_probes.sh
```

> **Chỉ mở tập Test sau khi đóng băng `v2.0-frozen`:** truyền thêm `--allow-frozen-test` (CPU) hoặc `SPLIT=test,ALLOW_FROZEN_TEST=1` (`sbatch`).
