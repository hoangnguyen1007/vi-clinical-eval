# Phân công 3 thành viên — Vi-Clinical-Eval v2.0

> Ba vai độc lập tự chọn (Người 1, Người 2, Người 3), khối lượng ngang nhau và không trùng file. Chỉ dùng tập Train/Val khi thiết kế và kiểm chuẩn; chốt xong mới chạy tập Test (tối đa 3 job GPU chạy song song).

## 1. Người 1 — Chuẩn hóa Y khoa & Bộ chấm Tầng 1 (CPU)

Phụ trách từ điển 26 bệnh lý, bộ trích xuất Tầng 1 (`Vi-CRIMSON`, `FICS v2.0`), phân tích ca lỗi lâm sàng và nhánh nghiên cứu liên quan về Ontology.

| Hạng mục | Công việc cụ thể | Đầu ra |
| :--- | :--- | :--- |
| Thống kê & Schema (`Train/Val`) | Chạy `vocab_profiler.py` chốt tần suất Head / Medium / Rare; hoàn thiện 26 thực thể, 4 bậc trọng số `w`, luật tuổi/tư thế nằm và từ đồng nghĩa BV175. | `vixray_clinical_schema.json`, `vixray_typo_map.json` |
| Bộ chuẩn hóa & Tầng 1 | Hoàn thiện `vn_rad_normalizer.py` (dấu thanh, gãy dòng, `không đều`, dấu `+`) và `tier1_extractor.py` (`Vi-CRIMSON`, `FICS v2.0`, `NER`, `LER`, `PCR`, `JSD`). | `unittest` & `Vi-RadJudge` PASS (≥ 90%, đơn điệu 100%) |
| Chấm Val & Test (6 mốc) | Chạy Tầng 1 (CPU) chấm toàn bộ 6 mốc (`Qwen3.5-4B` & `InternVL2.5-1B` S1/S2/S3); đối chiếu `S2 vs S3` (giải thích lặp `166/540`) và `S1 vs S3` ở Findings. | `tier1_metrics.json`, bảng so sánh S1/S2/S3 |
| Ca lỗi điển hình & Related Work 1 | Trích 6–8 ca lỗi nổi bật (`#39`, `#18`, `#28`, `#4`, ống NKQ lạc, FICS); tổng hợp 7 bài về Ontology & Entity Metrics (`CheXbert`, `RadGraph-XL`, `RaTEScore`, `SRR-BERT`, `VinDr-CXR`, `ViHealthBERT`, `ViX-Ray`). | Slide minh họa ca bệnh + mục Related Work 1 |
| Hướng mở rộng (Track 2) | Chưng cất `Vi-RadRM` (`ViHealthBERT` / `MedGemma-4B-LoRA`) & đóng gói thư viện `vi-clinical-eval`. | Reward Model chạy nhanh & package mở |

## 2. Người 2 — Giám khảo LLM Tầng 2 & Đối chứng SOTA (GPU Slot 1–2)

Phụ trách hội đồng 2 Judge khác họ, đo thiên vị cùng họ (`Δ_self`), ghép bảng kết quả tổng hợp và nhánh nghiên cứu liên quan về LLM-as-a-Judge.

| Hạng mục | Công việc cụ thể | Đầu ra |
| :--- | :--- | :--- |
| Smoke test 2 Judge khác họ | Chạy thử 10 ca song song **Slot 1** (`Mistral-Small-24B-AWQ`) và **Slot 2** (`MedGemma-27B` 4-bit) trên MIG 35 GB; kiểm tra VRAM và tỷ lệ xuất JSON hợp lệ. | Xác nhận 2 Judge chạy ổn định, JSON hợp lệ ≥ 98% |
| Chấm kiểm chuẩn Val | Tinh chỉnh `tier2_judge_prompt.txt` (bỏ câu bình thường, lý giải ngắn trước JSON); chạy song song 2 Judge trên `Vi-RadJudge` (160 ca) và 60 ca audit. | 2 file `tier2_*_radjudge.jsonl`, PASS ≥ 90% |
| Chấm tập Test & đo thiên vị | Chạy 2 Judge trên tập Test các mốc chính (`S3`, `S2`, `InternVL S3`); chạy thêm `Qwen3.5-27B` làm đối chứng để tính `Δ_self` (`--compute-bias-delta`). | `tier2_*.jsonl` (HPC) + `bias_delta_report.json` |
| Bảng tổng & Related Work 2 | Ghép bảng tổng `ROUGE/BLEU` vs `Vi-CRIMSON`, `Recall`, `NER`, `LER`, `FICS`, `Δ_self`; tổng hợp 7 bài về LLM-Judge & Bias (`GREEN`, `FineRadScore`, `MRScore`, `RadReason`, `CRIMSON`, `Self-Preference Bias`, *Non-English Scoping Review*). | `summary_all_models.csv` + mục Related Work 2 |
| Hướng mở rộng (Track 2) | Phối hợp BS BV175 chấm 100–150 ca (`Vi-ReXVal` / `Vi-RadPref`) và chạy đối chứng dịch tiếng Anh (`MedGemma-CRIMSON-4B`, `GREEN`, `RaTEScore`). | Bộ chuẩn vàng bác sĩ + `translate_comparison.json` |

## 3. Người 3 — Kiểm chuẩn, 3 Probes Chẩn đoán & Biểu đồ/Slide (GPU Slot 3)

Phụ trách chuẩn hóa dữ liệu đầu vào, bộ đối kháng `Vi-RadJudge`, thống kê kiểm chuẩn, chạy 3 Probes trên GPU Slot 3, vẽ biểu đồ/slide và nhánh Related Work 3.

| Hạng mục | Công việc cụ thể | Đầu ra |
| :--- | :--- | :--- |
| Chuẩn hóa dữ liệu & Bộ kiểm chuẩn | Chạy `loader.py` gom `predictions.jsonl` của 6 mốc về định dạng chung; chạy `viradjudge_builder.py` tạo bộ 160 ca đối kháng và bảng 60 ca chấm tay (30 chung + 30 riêng). | `unified_prediction.jsonl`, `val_viradjudge_160.jsonl`, `val_human_audit_60.csv` |
| Thống kê kiểm chuẩn | Gộp kết quả chấm tay của 3 người; chạy `stats_meta_eval.py` tính `Krippendorff's α`, `Fleiss' κ` và `blocked Kendall's τ_b` (Bootstrap 95% CI). | `validation_gate_report.json` (căn cứ mở khóa Test) |
| Chạy 3 Diagnostic Probes (Slot 3) | Chạy `run_diagnostic_probes.sh` trên Val và Test: (1) `Blind-Image` (`Δ_vis`), (2) ghép `S1 Findings → S3 Turn 2`, (3) `Oracle GT → S3 Turn 2` (tách lỗi Turn 1 vs Turn 2). | 3 file `probe_*.json` cho Val và Test |
| Biểu đồ, Slide & Related Work 3 | Chạy `plot_report.py` xuất 4 biểu đồ 300 DPI + ghép slide 6–8 trang; tổng hợp 6 nhóm bài (`ReXVal/ReXrank`, `RadEval`, `RadFact/MAIRA-2`, `RadCheck 8B/ICARE`, *Mode Collapse/Blind-Image*, `GRPO/MRG-R1/EditGRPO`). | 4 biểu đồ PNG + bộ slide báo cáo + mục Related Work 3 |
| Hướng mở rộng (Track 2) | Huấn luyện `ViRad-R1` (Severity-GRPO / Clinical-DPO từ checkpoint `S3 epoch 5`) để khắc phục Mode Collapse và tăng Recall bệnh cấp cứu/hiếm. | Mô hình `ViRad-R1` & bảng so sánh trước/sau RL |

## 4. Công việc làm chung của cả 3 người

| Hạng mục | Công việc cụ thể | Đầu ra |
| :--- | :--- | :--- |
| Chấm tay kiểm chuẩn | Mỗi người chấm độc lập 40 ca (30 ca chung + 10 ca riêng, ~50 phút) theo `docs/specs/HUMAN_AUDIT_GUIDE.md`. | 3 file CSV chấm tay hoàn chỉnh |
| Chốt đóng băng (`v2.0-frozen`) | Cùng duyệt `validation_gate_report.json` đạt chuẩn rồi mới chạy tập Test. | Phiên bản đóng băng để đánh giá Test |
| Review chéo & Handoff | Đọc chéo số liệu/slide và cập nhật file handoff trong `docs/handoffs/HANDOFF_INDEX.md`. | Bộ kết quả & báo cáo thống nhất |
