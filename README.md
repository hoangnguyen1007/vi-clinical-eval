# `vi-clinical-eval` (`Vi-Clinical-Eval v2.0` → `Vi-RadEval`)

Bộ công cụ đánh giá lâm sàng **có trọng số nguy kịch & ngữ cảnh** dành cho bài toán sinh báo cáo X-quang ngực tiếng Việt (**ViX-Ray**, LREC 2026) — **0 đồng API**, **Zero Test Leakage**, tương thích **UIT HPC (3× MIG `2g.35gb` chạy song song)**.

> **Cảnh báo Zero Test Leakage & IRB:** Repo này **chỉ chứa mã nguồn, cấu hình và tài liệu sạch**. Tuyệt đối **không** commit dữ liệu bệnh viện, `predictions.jsonl` gốc, model weights hay mở tập `Test (540 mẫu)` trước khi đóng băng `v2.0-frozen`.

## Kiến Trúc & Thành Phần Chính

- **`config/`**:
  - `vixray_clinical_schema.json` — 26 thực thể chuẩn ánh xạ `VinDr-CXR / CheXpert / RadLex`, 4 bậc trọng số nguy kịch `Vi-CRIMSON` (`1.0 / 0.5 / 0.25 / 0.0`), luật ngữ cảnh tuổi/tư thế nằm, pseudo-negation whitelist (`không đều`, `không đồng nhất`).
  - `vixray_typo_map.json` — Chuẩn hóa dấu thanh kiểu cũ/mới, sửa dính từ/typo & viết tắt bệnh viện BV175.
  - `fics_entailment_rules.json` — 12 luật suy luận lâm sàng `Findings → Impression` cho `FICS v2.0`.
  - `tier2_judge_prompt.txt` — Prompt chuẩn **Structured Short CoT JSON** cho Cross-Family Judge Panel (`MedGemma-27B`, `Mistral-Small-24B`, `Qwen3.5-27B` control).
- **`src/vi_clinical_eval/`** *(Lõi CPU thuần stdlib Python 3.10+, không cần `pip install` phụ thuộc ngoài)*:
  - `contracts.py` — Data contracts & chốt chặn chống rò rỉ `assert_no_test_split`.
  - `loader.py` — Chuẩn hóa mọi `predictions.jsonl` (`Qwen3.5-4B`, `InternVL2.5-1B`, Stage 1/2/3) → `unified_prediction.jsonl`.
  - `vn_rad_normalizer.py` — Vá đủ 6 bug văn bản thật (`NFC` + dấu thanh, dính từ, typo, `orphan_bullet_stitcher`, mở rộng dấu `+` chung chủ ngữ).
  - `vocab_profiler.py` — Thống kê tần suất Head/Medium/Rare (`<5%`, `<2%`) & lỗi văn bản trên Train/Val.
  - `tier1_extractor.py` — Trích xuất 4-tuple neo thực thể + **`Vi-CRIMSON`**, `Tier-1/Tier-2/Rare Recall`, `Abn F1`, `NER`, `LER`, **`FICS v2.0`**, `PCR`, `JSD`, Bootstrap 95% CI.
  - `viradjudge_builder.py` — Sinh & chấm bộ đối kháng **`Vi-RadJudge` (160 ca, 8 kịch bản)** + xuất `val_human_audit_60.csv`.
  - `tier2_judge.py` — Cross-Family Clinical Judge Panel + tính `Vi-CRIMSON_Judge` phía Python + **`Δ_self` (Self-Preference Bias Delta)**.
  - `diagnostic_probes.py` — 3 Diagnostic Probes: `blind-image` (`Δ_vis`), `s1-to-s3-hybrid`, `oracle-cascade`.
  - `translate_baseline.py` — Khung đối chứng *Translate-to-English + MedGemma-CRIMSON-4B / GREEN / RaTEScore*.
  - `stats_meta_eval.py` — `Krippendorff's α`, `Fleiss' κ`, `tie-aware blocked Kendall's τ_b` (chuẩn `RadEval` EMNLP 2025) + Bootstrap 95% CI.
  - `plot_report.py` — Vẽ 4 biểu đồ báo cáo 300 DPI.
- **`jobs/clinical_eval/`** — 4 Slurm script chuẩn UIT HPC (`--account=uit --partition=normal --gres=gpu:2g.35gb:1`, `$NODE_TMP` + `trap cleanup EXIT`, hỗ trợ **3 slot GPU chạy song song**, không có luật giãn cách 1h).
- **`tests/`** — Bộ unit test `unittest` kiểm chứng vá đủ 6 bug thật + công thức thống kê + Zero Test Leakage.
- **`docs/`** — Đã phân nhóm gọn trong 5 thư mục con (xem bản đồ tại [docs/README.md](docs/README.md)):
  - `docs/planning/` — [VI_CLINICAL_EVAL_PLAN_V2.md](docs/planning/VI_CLINICAL_EVAL_PLAN_V2.md) (`.pdf`), [PHAN_CONG_3_NGUOI.md](docs/planning/PHAN_CONG_3_NGUOI.md) (`.pdf`).
  - `docs/specs/` — [DATA_CONTRACTS.md](docs/specs/DATA_CONTRACTS.md), [HPC_OUTPUT_AND_LOGGING_SPEC.md](docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md), [GIT_AND_HPC_WORKFLOW.md](docs/specs/GIT_AND_HPC_WORKFLOW.md), [HUMAN_AUDIT_GUIDE.md](docs/specs/HUMAN_AUDIT_GUIDE.md).
  - `docs/handoffs/` — [HANDOFF_INDEX.md](docs/handoffs/HANDOFF_INDEX.md), [HANDOFF_TEMPLATE.md](docs/handoffs/HANDOFF_TEMPLATE.md), [nguoi1_task1_handoff.md](docs/handoffs/nguoi1_task1_handoff.md).
  - `docs/reports/` — [nguoi1_train_val_profile.md](docs/reports/nguoi1_train_val_profile.md), [nguoi1_clinical_cases_val.md](docs/reports/nguoi1_clinical_cases_val.md).
  - `docs/related_work/` — [RELATED_WORK_TRACKER.md](docs/related_work/RELATED_WORK_TRACKER.md), [related_work_branch1.md](docs/related_work/related_work_branch1.md), [references_branch1.bib](docs/related_work/references_branch1.bib).

## Quickstart (60 giây trên CPU Local)

```powershell
# 1. Chạy toàn bộ unit tests
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v

# 2. Chuyển đổi file dự đoán Val sang unified format (KHÔNG dùng Test trước khi freeze!)
python -m vi_clinical_eval.loader `
  --input "..\workspaces\HoangNguyen\results\qwen35_stage2\best_val\predictions.jsonl" `
  --model qwen35_4b --stage 2 --split val `
  --output "results_clinical_eval\_tmp_val_s2_unified.jsonl"

# 3. Chấm Tầng 1 (< 5 giây / 540 mẫu)
python -m vi_clinical_eval.tier1_extractor `
  --input "results_clinical_eval\_tmp_val_s2_unified.jsonl" `
  --output-dir "results_clinical_eval\_tmp_val_s2_tier1"

# 4. Sinh & chấm bộ đối kháng Vi-RadJudge (160 ca từ Val)
python -m vi_clinical_eval.viradjudge_builder build `
  --input "results_clinical_eval\_tmp_val_s2_unified.jsonl" `
  --output-dir "results_clinical_eval\_tmp_radjudge"
python -m vi_clinical_eval.viradjudge_builder score-tier1 `
  --radjudge "results_clinical_eval\_tmp_radjudge\val_viradjudge_160.jsonl" `
  --output "results_clinical_eval\_tmp_radjudge\validation_gate_report.json"
```

## Phân Công 3 Vai (`main` Tuyến Tính — Xem [PHAN_CONG_3_NGUOI.md](docs/planning/PHAN_CONG_3_NGUOI.md))

| Vai | Trụ cột | File chính | Slot GPU (HPC) |
| :--- | :--- | :--- | :--- |
| **Người 1** | Chuẩn hóa Y khoa & Tầng 1 CPU | `config/*`, `vocab_profiler`, `vn_rad_normalizer`, `tier1_extractor`, `tier1_batch` | CPU-first (0 slot GPU) |
| **Người 2** | Cross-Family Judge Tầng 2 & `Δ_self` | `tier2_judge`, `translate_baseline`, `jobs/clinical_eval/run_judge_*.sh` | **Slot 1 & Slot 2** (2 Judge song song) |
| **Người 3** | Kiểm chuẩn, 3 Probes & Biểu đồ | `loader`, `viradjudge_builder`, `diagnostic_probes`, `stats_meta_eval`, `plot_report`, `run_diagnostic_probes.sh` | **Slot 3** (3 Probes song song) |

Xem hướng dẫn GitHub & UIT HPC tại [docs/specs/GIT_AND_HPC_WORKFLOW.md](docs/specs/GIT_AND_HPC_WORKFLOW.md) và quy ước môi trường/log/folder tại [docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md](docs/specs/HPC_OUTPUT_AND_LOGGING_SPEC.md).
