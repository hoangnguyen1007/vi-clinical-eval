# Quy Ước Môi Trường, Log & Thư Mục Kết Quả UIT HPC (`HPC_OUTPUT_AND_LOGGING_SPEC.md`)

> Ngắn gọn, linh hoạt, dễ dùng chung cho cả 3 thành viên và mọi AI agent (`Antigravity`, `Claude Code`, `Codex`, `Cursor`, `Gemini CLI`).

---

## 1. Bốn Quy Tắc Cứng (Bắt Buộc)

1. **Một môi trường Python duy nhất:** `/datastore/khanhnd/miniconda3/envs/qwen35_env`
   - **Không** dùng env của `ribmapx`; **không** sửa/cài đè `vixray_env`.
   - Core CPU (`tier1_*`, `loader`, `viradjudge_builder`, `stats_meta_eval`) là **pure Python 3.10+ stdlib**.
2. **Một gốc output & log duy nhất (NGOÀI repo Git):**
   - Repo code: `/datastore/khanhnd/vixray/vi_clinical_eval`
   - Output & log: **`/datastore/khanhnd/vixray/results_clinical_eval/`**
   - Không ghi logs, `.jsonl`, hay weights vào trong Git repo hoặc `/home/<user>`.
   - Mọi HF weights / caches đặt trong `$NODE_TMP` (`$SLURM_TMPDIR` hoặc `/tmp`) và xóa sạch bằng `trap cleanup EXIT`.
3. **Tách biệt `val/` và `test/` (Zero Test Leakage):**
   - Mặc định mọi script chạy trên `val`.
   - Chỉ ghi/đọc `test/` sau khi đóng băng `v2.0-frozen` (`--allow-frozen-test` hoặc `ALLOW_FROZEN_TEST=1`).
4. **An toàn script Linux:** Mọi file `.sh` dùng line ending **`LF` (`\n`)**, `set -euo pipefail`, và max **3 job GPU chạy song song** trên `khanhnd` (**không có luật giãn cách 1 giờ**).

---

## 2. Cấu Trúc Thư Mục Linh Hoạt (Không Tạo Sẵn Folder Con Rỗng)

Chỉ khởi tạo **4 thư mục gốc** bằng `bash jobs/clinical_eval/init_hpc_dirs.sh`:

```text
/datastore/khanhnd/vixray/results_clinical_eval/
├── logs/        # Toàn bộ log Slurm/CPU (vd: %x_%j.out/.err hoặc logs/tier1/tier1_val_<ts>.log)
├── metadata/    # File metadata dùng chung (val_metadata_540.jsonl, sau này test_metadata_540.jsonl)
├── val/         # Mọi kết quả validation — mỗi task tự tạo folder con dễ hiểu khi chạy!
└── test/        # Mọi kết quả test (chỉ mở sau khi tag v2.0-frozen)
```

### Quy ước đặt tên linh hoạt bên trong `logs/`, `val/`, `test/`
- **Không bắt buộc** tạo sẵn hay khóa cứng tên folder con như `judge_medgemma27b/`, `tier2_qwen27b_ctrl/`.
- Khi script nào chạy thì **tự `mkdir -p`** folder con của riêng nó với tên **ngắn gọn, rõ nghĩa theo task/model**:
  - Ví dụ: `val/tier1/`, `val/mistral24b/`, `val/medgemma27b/`, `val/probes/`, `val/radjudge/`, `val/meta_eval/`…
- Với Slurm GPU job, mặc định ghi thẳng log vào **`logs/%x_%j.out`** và **`logs/%x_%j.err`** (`%x` là `--job-name`, `%j` là Job ID) để khỏi lỗi thiếu thư mục con và dễ nhìn toàn bộ log một chỗ. (Nếu muốn nhóm riêng như `logs/tier1/`, script tự `mkdir -p` khi chạy.)
- Không hardcode tên thành viên (`HoangNguyen`, `ThanhNguyen`, `QuocNguyen`) làm thư mục **ghi** cho kết quả `vi-clinical-eval` mới (chỉ **đọc** dữ liệu/checkpoint cũ từ `workspaces/<Member>/`).

---

## 3. Lệnh Dùng Nhanh Trên UIT HPC

```bash
cd /datastore/khanhnd/vixray/vi_clinical_eval
git pull origin main

# 1. Tạo 4 folder gốc (thêm --export-val-meta nếu chưa có metadata/val_metadata_540.jsonl)
bash jobs/clinical_eval/init_hpc_dirs.sh --export-val-meta

# 2. Chạy Tier 1 CPU (0 GPU slot, tự tạo val/tier1/ và logs/tier1/)
bash jobs/clinical_eval/run_tier1_all_cpu.sh val
# (Nếu file InternVL nằm chỗ khác, truyền override: INTERNVL_S1_PATH=/path/to/predictions.jsonl ...)

# 3. Chạy GPU song song (tối đa 3 job cùng lúc, log tự ghi vào logs/%x_%j.{out,err})
squeue -u khanhnd
sbatch --export=ALL,SPLIT=val,TARGET=radjudge jobs/clinical_eval/run_judge_mistral24b.sh
sbatch --export=ALL,SPLIT=val,TARGET=radjudge jobs/clinical_eval/run_judge_medgemma27b.sh
sbatch --export=ALL,SPLIT=val jobs/clinical_eval/run_diagnostic_probes.sh
```
