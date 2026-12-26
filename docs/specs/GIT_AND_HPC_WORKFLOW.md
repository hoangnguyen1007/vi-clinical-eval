# Hướng Dẫn GitHub & UIT HPC 3-Slot Song Song (`GIT_AND_HPC_WORKFLOW.md`)

> **Quy chuẩn chi tiết về môi trường, log và cây thư mục kết quả:** Xem [HPC_OUTPUT_AND_LOGGING_SPEC.md](HPC_OUTPUT_AND_LOGGING_SPEC.md) *(bắt buộc đọc trước khi chạy hoặc viết script mới)*.

## 1. Quy Tắc Git (`main` Tuyến Tính)

- Repo: `https://github.com/hoangnguyen1007/vi-clinical-eval` (nhánh `main` duy nhất theo thống nhất của nhóm).
- Mỗi thành viên làm đúng file thuộc vai mình (xem [PHAN_CONG_3_NGUOI.md](../planning/PHAN_CONG_3_NGUOI.md)) để tránh xung đột:
  1. `git pull origin main`
  2. Code, chạy `py_compile`, `unittest`, `git diff --check`
  3. Cập nhật `docs/handoffs/<nguoi>_task<N>_handoff.md` và `docs/handoffs/HANDOFF_INDEX.md` *(xem [docs/README.md](../README.md) để đặt file mới đúng thư mục)*
  4. `git add <files>`, `git commit`, `git push origin main`
- **Tuyệt đối không commit** dữ liệu bệnh viện, `*.jsonl` dự đoán, logs (`*.out`/`.err`/`.log`), hay trọng số mô hình.

## 2. Đồng Bộ & Khởi Tạo Trên UIT HPC

```bash
# Lần đầu clone (nếu chưa có)
cd /datastore/khanhnd/vixray
git clone https://github.com/hoangnguyen1007/vi-clinical-eval.git vi_clinical_eval

# Các lần sau
cd /datastore/khanhnd/vixray/vi_clinical_eval
git pull origin main

# Tạo 4 thư mục gốc (logs/, metadata/, val/, test/) — folder con tự tạo khi mỗi script chạy
bash jobs/clinical_eval/init_hpc_dirs.sh
# (Thêm --export-val-meta để xuất val_metadata_540.jsonl bằng non-image HF parquet)
```

**Lưu ý an toàn HPC bắt buộc:**
- **Chỉ đọc** kết quả cũ tại `/datastore/khanhnd/vixray/workspaces/<Member>/results/...` (không ghi đè, không sửa code train cũ).
- **Môi trường duy nhất:** `/datastore/khanhnd/miniconda3/envs/qwen35_env` (KHÔNG dùng `ribmapx` env, KHÔNG chạm `vixray_env`).
- **Mọi log & kết quả** ghi ra **`/datastore/khanhnd/vixray/results_clinical_eval/{logs,metadata,val,test}/`** (ngoài Git repo; folder con tự tạo theo từng task, log Slurm mặc định `logs/%x_%j.{out,err}`).
- **Toàn bộ HF weights / cache** tải vào `$NODE_TMP` (`$SLURM_TMPDIR` / `/tmp`) và xóa sạch khi `EXIT`.
- **Giới hạn tài khoản `khanhnd`:** Tối đa **3 job GPU chạy song song** trên `--account=uit --partition=normal --gres=gpu:2g.35gb:1`. **Không có luật giãn cách 1 giờ**.

## 3. Chạy Tier 1 CPU & 3 Slot GPU Song Song

```bash
# Tier 1 CPU (< 30 giây, 0 GPU slot, tự ghi log vào results_clinical_eval/logs/tier1/)
bash jobs/clinical_eval/run_tier1_all_cpu.sh val

# Kiểm tra hàng đợi trước khi nộp GPU
squeue -u khanhnd

# Slot 1 — Judge B (Mistral-Small-24B-AWQ)
sbatch --export=ALL,SPLIT=val,TARGET=radjudge jobs/clinical_eval/run_judge_mistral24b.sh

# Slot 2 — Judge A (google/medgemma-27b-text-it 4-bit)
sbatch --export=ALL,SPLIT=val,TARGET=radjudge jobs/clinical_eval/run_judge_medgemma27b.sh

# Slot 3 — 3 Diagnostic Probes (Blind-Image, S1→S3-Turn2, Oracle Cascade)
sbatch --export=ALL,SPLIT=val jobs/clinical_eval/run_diagnostic_probes.sh

# Sau khi Slot 1 hoặc 2 trống → đẩy Control Judge C đo Self-Preference Bias (Δ_self)
sbatch --export=ALL,SPLIT=val,TARGET=qwen35_s3_val_unified jobs/clinical_eval/run_judge_qwen27b_control.sh
```

> **Mở khóa tập Test (chỉ sau khi gắn tag `v2.0-frozen`):** truyền `--allow-frozen-test` cho `run_tier1_all_cpu.sh test` và `SPLIT=test,ALLOW_FROZEN_TEST=1` cho các script `sbatch`.
