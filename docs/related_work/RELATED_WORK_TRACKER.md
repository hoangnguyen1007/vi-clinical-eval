# Theo Dõi Nghiên Cứu Liên Quan (`RELATED_WORK_TRACKER.md`)

Mỗi thành viên phụ trách **đúng 1 nhánh tài liệu cốt lõi (~5–7 bài)** để phục vụ cả slide phản biện lẫn **Section 2 (Related Work)** của bài báo sau này.

## Nhánh 1 — Người 1 (*Clinical Ontology, Entity Metrics & Y khoa Việt Nam*)

> Bản tổng hợp đầy đủ & BibTeX đã xác minh DOI: [related_work_branch1.md](related_work_branch1.md) · [references_branch1.bib](references_branch1.bib) (`8/8` entries valid, `0` errors, `0` warnings).

| Paper | Venue / Năm | Trạng thái | Điểm cốt lõi & Liên hệ `Vi-Clinical-Eval v2.0` |
| :--- | :--- | :-: | :--- |
| **CheXbert** (Smit et al.) | EMNLP 2020 | `[x]` | Chuẩn 14 nhãn X-quang tiếng Anh (từ `CheXpert` AAAI 2019); tiền đề cho `Abnormal Entity F1` |
| **RadGraph-XL** (Delbrouck et al.) | Findings ACL 2024 | `[x]` | Đồ thị thực thể–quan hệ X-quang/CT/MR (`>410k` nhãn chuyên gia) |
| **RaTEScore** (Zhao et al.) | EMNLP 2024 | `[x]` | Entity-aware (`RaTE-NER`) + synonym-robust + negation-sensitive |
| **SRR-BERT** (Delbrouck et al.) | ACL 2025 | `[x]` | 55 nhãn phân cấp → động lực mở rộng 18 → **26 thực thể** |
| **VinDr-CXR** (Nguyen et al.) | Sci. Data 2022 | `[x]` | 22 local + 6 global labels BV Việt Nam → bảng ánh xạ ontology |
| **ViHealthBERT** (Minh et al.) | LREC 2022 | `[x]` | Backbone y khoa tiếng Việt cho **`Vi-RadRM`** ở Track 2 |
| **ViX-Ray** (Nguyen et al.) | LREC 2026 | `[x]` | Bộ 5.400 ảnh BV175; chỉ ra 2 lỗ hổng Table 5 & Table 13 |

## Nhánh 2 — Hoàng Nguyên (*LLM-as-a-Judge, Severity Weighting, Bias & Đa ngôn ngữ*)

> Bản tổng hợp đầy đủ & BibTeX đã xác minh DOI: [related_work_branch2.md](related_work_branch2.md) · [references_branch2.bib](references_branch2.bib) (`7/7` entries parse sạch, `6/6` DOI live `OK` qua CrossRef / `doi.org`; `huang2024fineradscore` dùng URL PMLR v252).

| Paper | Venue / Năm | Trạng thái | Điểm cốt lõi & Liên hệ `Vi-Clinical-Eval v2.0` |
| :--- | :--- | :-: | :--- |
| **GREEN** (Ostmeier et al.) | EMNLP 2024 | `[x]` | LLM mở giải thích 6 loại lỗi (`τ ≈ 0.79`) |
| **FineRadScore** (Huang et al.) | MLHC 2024 | `[x]` | Chỉnh sửa theo dòng + 4 mức độ nặng |
| **MRScore** | MICCAI 2024 | `[x]` | Reward model cho báo cáo y khoa |
| **RadReason** (Li et al.) | arXiv 2025 | `[x]` | Tiểu mục + lý giải tường minh (`clinical_reasoning`) |
| **CRIMSON & MedGemma-CRIMSON** | arXiv 2026 | `[x]` | Bỏ normal boilerplate, 4 bậc `w`, tuổi/chỉ định, `(-1, 1]` |
| **Self-Preference Bias** (Panickssery et al.) | NeurIPS 2024 | `[x]` | Cơ sở dùng **Cross-Family Panel** & **`Δ_self`** |
| **Non-English Radiology LLMs Scoping Review** (Ito et al.) | *La radiol. med.* 2026 | `[x]` | Khẳng định khoảng trống tiếng Việt & khung `CLEAR-equity` |

## Nhánh 3 — Thành Nguyên (*Meta-Eval Benchmarks, Failure Modes & Clinical RLVR/GRPO*)

| Paper | Venue / Năm | Trạng thái | Điểm cốt lõi & Liên hệ `Vi-Clinical-Eval v2.0` |
| :--- | :--- | :-: | :--- |
| **ReXVal** (Yu et al.) & **ReXrank** | Stanford 2023 / 2024+ | `[ ]` | 6 loại lỗi lâm sàng × significant/insignificant |
| **RadEval** (Xu et al.) | **EMNLP 2025** | `[ ]` | Chuẩn **tie-aware blocked Kendall's `τ_b`** + TRL reward |
| **RadFact / MAIRA-2** (Microsoft) | arXiv 2024 | `[ ]` | Logical entailment Precision/Recall |
| **RadCheck 8B / ICARE** | arXiv 2026 | `[ ]` | Bắt bỏ sót/ảo giác riêng ở *Impressions* |
| **Mode Collapse / Blind-Image / Error Cascade** | 2025–2026 | `[ ]` | Cơ sở cho **3 Diagnostic Probes (`Δ_vis`, `S1→S3`, `Oracle`)** |
| **RadVLM-GRPO / MRG-R1 / EditGRPO / MediX-R1** | 2025–2026 | `[ ]` | 3 kiểu Reward Hacking & hàm thưởng cho **`ViRad-R1`** |

## Mẫu Tóm Tắt 5 Dòng / Paper

```markdown
- **Tên / Venue / Năm:** ...
- **Bài toán & Dữ liệu:** ...
- **Phương pháp & Metric chính:** ...
- **Hạn chế / Điểm mở cho ViX-Ray:** ...
- **Câu trích dẫn gợi ý cho Slide / Related Work:** ...
```
