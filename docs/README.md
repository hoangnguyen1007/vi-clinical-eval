# Bản Đồ Tài Liệu (`docs/README.md`)

> **Quy tắc cứng cho mọi thành viên & AI agent:** **KHÔNG** tạo file tài liệu mới nằm rời trực tiếp ở gốc `docs/`. Mọi tài liệu mới **bắt buộc** đặt đúng vào 1 trong 5 thư mục con dưới đây.

```text
docs/
├── README.md                  # File này — bản đồ thư mục & quy ước lưu docs
├── planning/                  # Kế hoạch tổng thể & phân công 3 vai
│   ├── VI_CLINICAL_EVAL_PLAN_V2.{md,pdf}
│   └── PHAN_CONG_3_NGUOI.{md,pdf}
├── specs/                     # Quy chuẩn kỹ thuật, giao ước dữ liệu, HPC & chấm tay
│   ├── DATA_CONTRACTS.md
│   ├── HPC_OUTPUT_AND_LOGGING_SPEC.md
│   ├── GIT_AND_HPC_WORKFLOW.md
│   └── HUMAN_AUDIT_GUIDE.md
├── handoffs/                  # Biên bản bàn giao giữa các task / AI agent / thành viên
│   ├── HANDOFF_INDEX.md
│   ├── HANDOFF_TEMPLATE.md
│   └── nguoi1_task1_handoff.md
├── reports/                   # Báo cáo thực nghiệm, hồ sơ dữ liệu & ca lỗi lâm sàng
│   ├── nguoi1_train_val_profile.md
│   └── nguoi1_clinical_cases_val.md
└── related_work/              # Tổng quan tài liệu (3 nhánh) & BibTeX đã kiểm chứng DOI
    ├── RELATED_WORK_TRACKER.md
    ├── related_work_branch1.md
    └── references_branch1.bib
```

## Quy Ước Đặt Tên File Mới

| Loại tài liệu | Thư mục bắt buộc | Mẫu đặt tên |
| :--- | :--- | :--- |
| **Biên bản bàn giao (Handoff)** | `docs/handoffs/` | `<nguoi>_task<N>_handoff.md` (vd: `nguoi2_task1_handoff.md`, `nguoi3_task1_handoff.md`) — dùng mẫu [HANDOFF_TEMPLATE.md](handoffs/HANDOFF_TEMPLATE.md) và cập nhật [HANDOFF_INDEX.md](handoffs/HANDOFF_INDEX.md) |
| **Báo cáo thực nghiệm / phân tích ca lỗi** | `docs/reports/` | `<nguoi>_<chu_de>.md` (vd: `nguoi2_judge_eval.md`, `nguoi3_probes_val.md`) |
| **Tài liệu nghiên cứu liên quan & BibTeX** | `docs/related_work/` | `related_work_branch<1\|2\|3>.md` và `references_branch<1\|2\|3>.bib` — cập nhật [RELATED_WORK_TRACKER.md](related_work/RELATED_WORK_TRACKER.md) |
| **Quy chuẩn / Contract / Hướng dẫn** | `docs/specs/` | `<TEN_QUY_CHUAN>.md` |
| **Kế hoạch / Phân công / Roadmap** | `docs/planning/` | `<TEN_KE_HOACH>.{md,pdf}` |

> **Nhắc nhở bảo mật:** Không lưu báo cáo thô bệnh viện, ảnh X-quang, `.jsonl` dự đoán hay log HPC trong `docs/`. Mọi output chạy thực nghiệm đặt ngoài Git repo tại `/datastore/khanhnd/vixray/results_clinical_eval/` (xem [HPC_OUTPUT_AND_LOGGING_SPEC.md](specs/HPC_OUTPUT_AND_LOGGING_SPEC.md)).
