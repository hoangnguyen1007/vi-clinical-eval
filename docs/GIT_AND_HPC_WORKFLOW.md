# Hướng Dẫn GitHub & UIT HPC 3-Slot Song Song (`GIT_AND_HPC_WORKFLOW.md`)

## 1. Đẩy Repo Mới Lên GitHub (Thực Hiện 1 Lần)

1. Tạo một repo **Private** mới trên GitHub tên `vi-clinical-eval` (không tick *Initialize with README*).
2. Chạy từ `d:\UIT\NCKH\finetunning_qwen3.5_4B\vi_clinical_eval`:

```powershell
git remote add origin https://github.com/<YOUR_ORG_OR_USER>/vi-clinical-eval.git
git push -u origin main
git push origin feat/quoc-tier1 feat/hoang-tier2 feat/thanh-probes
```

## 2. Quy Tắc Branch Không Xung Đột Git

| Branch | Chủ sở hữu | File được sửa chính | Khi nào merge vào `main` |
| :--- | :--- | :--- | :--- |
| `feat/quoc-tier1` | **Quốc Nguyên** | `config/*.json`, `src/vi_clinical_eval/{vocab_profiler,vn_rad_normalizer,tier1_extractor}.py` | Khi pass `unittest` & `Vi-RadJudge ≥ 90%` |
| `feat/hoang-tier2` | **Hoàng Nguyên** | `config/tier2_judge_prompt.txt`, `src/vi_clinical_eval/{tier2_judge,translate_baseline}.py`, `jobs/clinical_eval/run_judge_*.sh` | Khi 2 Judge pass `Vi-RadJudge ≥ 90%` |
| `feat/thanh-probes` | **Thành Nguyên** | `src/vi_clinical_eval/{loader,viradjudge_builder,diagnostic_probes,stats_meta_eval,plot_report}.py`, `jobs/clinical_eval/run_diagnostic_probes.sh` | Khi hoàn tất Gate 2A & 3 Probes |

```bash
# Quy trình chuẩn mỗi thành viên
git checkout feat/<branch-cua-ban>
git pull origin main
# ... code & test ...
git add <files-cua-ban>
git commit -m "feat: <mo ta ngan gon>"
git push origin feat/<branch-cua-ban>
```

## 3. Đồng Bộ Lên UIT HPC (Đúng Chuẩn `WORKSPACE_STRUCTURE.md`)

```bash
cd /datastore/khanhnd/vixray
git clone https://github.com/<YOUR_ORG_OR_USER>/vi-clinical-eval.git vi_clinical_eval
cd vi_clinical_eval
git checkout main
```

**Lưu ý an toàn HPC bắt buộc:**
- **Chỉ đọc** kết quả cũ tại `/datastore/khanhnd/vixray/workspaces/<Member>/results/...` (không ghi đè, không sửa code train cũ).
- Dùng môi trường riêng `/datastore/khanhnd/miniconda3/envs/qwen35_env` (tuyệt đối không chạm `vixray_env`).
- Toàn bộ HF weights tải vào `$NODE_TMP` (`$SLURM_TMPDIR` / `/tmp`) và xóa sạch khi `EXIT`.
- **Giới hạn tài khoản `khanhnd`:** Tối đa **3 job GPU chạy song song** trên `--account=uit --partition=normal --gres=gpu:2g.35gb:1`. **Không có luật giãn cách 1 giờ** — chỉ cần kiểm tra `squeue -u khanhnd` trước khi `sbatch`:

```bash
squeue -u khanhnd

# Slot 1 — Judge B (Mistral-Small-24B-AWQ)
sbatch jobs/clinical_eval/run_judge_mistral24b.sh

# Slot 2 — Judge A (google/medgemma-27b-text-it 4-bit)
sbatch jobs/clinical_eval/run_judge_medgemma27b.sh

# Slot 3 — 3 Diagnostic Probes (Blind-Image, S1→S3-Turn2, Oracle Cascade)
sbatch jobs/clinical_eval/run_diagnostic_probes.sh

# Sau khi Slot 1 hoặc 2 trống → đẩy Control Judge C đo Self-Preference Bias (Δ_self)
sbatch jobs/clinical_eval/run_judge_qwen27b_control.sh
```
