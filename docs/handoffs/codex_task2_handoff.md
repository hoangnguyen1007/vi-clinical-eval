# Bàn giao Plan-Codex-2 · Kế hoạch V3 và phân tích ghép cặp trên Val

- **Phụ trách** · Codex hỗ trợ nhóm ba thành viên ở nhánh `main`.
- **Ngày và phiên bản** · 26–27/12/2026. Phân tích ban đầu dùng mã ở `9d36803`. Đã đọc bàn giao của Hoàng ở `c415a70` và đồng bộ `main` tới `b63f82e` trước khi đưa tài liệu V3 lên GitHub.
- **Trạng thái** · `READY_FOR_REVIEW` đối với kế hoạch. Đã lưu bản sao Canva sau khi người dùng duyệt.

## 1. Phạm vi

- Đã kiểm tra 540 cặp kết luận S2/S3 và tác động của trọng số rc1. Đã lập bảng thay đổi so với V2, phân công và tiêu chí tái sử dụng đầu ra. Mốc năm ngày trong kế hoạch là ước tính cho phần kỹ thuật.
- Bản trình bày V3 có 11 trang nội dung. Giữ nguyên ảnh, bảng và bố cục. Đã đối chiếu chữ và ghi chú sau lưu. Không đưa phân công hoặc mã job vào bản trình bày. Một số chữ trong ảnh gốc chỉ có thể đính chính bằng chú thích. Không đưa đường dẫn chỉnh sửa Canva vào Git.
- Chưa sửa mã tính điểm của ba thành viên, chạy lại từ văn bản, kiểm chứng với bác sĩ, vào Slurm, đổi lịch GPU, mở Test hay gắn thẻ đóng băng. Các đề xuất trong V3 chưa thay đổi hợp đồng dữ liệu.

## 2. Quy ước đã kiểm tra

- [x] Chỉ dùng hai tệp trích Val cố định và thông tin tổng hợp đã có. Chương trình gọi `assert_no_test_split`, kiểm tra đường dẫn và mã băm.
- [x] Khi so hai họ mô hình vẫn cần MedGemma và Mistral. Qwen chỉ dùng làm đối chứng cho độ lệch.
- [x] Chương trình kiểm tra chỉ dùng thư viện chuẩn và mã dự án. Không sửa lõi CPU hay tệp do từng thành viên sở hữu.
- [x] Không đưa dữ liệu bệnh viện, ảnh, đầu ra từng ca, trọng số hoặc log vào Git. Giữ LF ở tài liệu và mã đã viết.

## 3. Tệp và giao diện

| Tệp | Nội dung và phạm vi |
|---|---|
| [Kế hoạch V3](../planning/VI_CLINICAL_EVAL_PLAN_V3.md) · [PDF](../planning/VI_CLINICAL_EVAL_PLAN_V3.pdf) | Bốn phần. Trang 2 nêu việc cần làm lại ở Task 1. Trang 3 đối chiếu từng người theo V2 và V3. |
| [Đối chiếu phản biện](../reports/codex_doi_chieu_v3.md) | Nguồn, phân tích, kết quả Task 2 theo bàn giao và các kiểm tra Task 3. |
| [Phương pháp phân tích ghép cặp](../reports/codex_doi_chieu_v3.md#1-kiểm-tra-thực-nghiệm-bổ-sung) | Chương trình cục bộ nhận thư mục `val/tier1`. Chỉ in JSON tổng hợp. Giới hạn ở hai bản sao rc1 đã xác minh. |
| [Bản đồ tài liệu](../README.md) · [Chỉ mục](HANDOFF_INDEX.md) | Cập nhật liên kết và trạng thái. Không sửa API. |

## 4. Tệp ngoài Git

Mã băm dưới đây áp dụng cho bản sao cục bộ trong `../results_clinical_eval/val/tier1/`. Thư mục HPC tương ứng theo quy ước là `/datastore/khanhnd/vixray/results_clinical_eval/val/tier1/`. Chưa so mã băm trực tiếp trên cụm.

Chương trình phân tích cục bộ `scripts/val_pair_audit_rc1.py` có SHA-256 `2c55b6d3c2f0c567b76c46b90c69953019ea1f0f52e63506c5d47566d621751b`. Lần cập nhật này chỉ đưa tài liệu lên Git.

| Đường dẫn tương đối | Byte | SHA-256 |
|---|---:|---|
| `qwen35_s2_imp/tier1_per_sample.jsonl` | 643085 | `9d912a5c52e42d90742a40dfe7f868bc6ee5cc693ff28f58df6c3b4f4639c287` |
| `qwen35_s3_imp/tier1_per_sample.jsonl` | 724306 | `909040c1f9db85055e4f0b79e191c9f6c4e129ee6977c6df047a8d89d9c2d50f` |

## 5. Kiểm tra trực tiếp

Trên máy cục bộ, đặt `PYTHONPATH=src` và `PYTHONDONTWRITEBYTECODE=1`. Trích đầu ra của lần kiểm tra sau khi soạn kế hoạch.

```text
py_compile 15 passed
audit script py_compile passed
Ran 22 tests in 0.625s

OK
```

Sau khi đồng bộ tới `b63f82e`, `py_compile` thành công và cả 27 kiểm thử đều đạt, gồm 5 kiểm thử Tier 2 mới.

Chạy `python scripts/val_pair_audit_rc1.py ../results_clinical_eval/val/tier1` với 1.000 lần lấy mẫu, seed 42. Tái tạo 1.080/1.080 điểm khi làm tròn bốn chữ số. Trọng số phá hòa 28/540 cặp. Hiệu điểm tổng S3 trừ S2 là 0,025211, CI 95% [−0,010220 đến 0,058577]. Trong 424 ca có nhãn phổi kẽ, hiệu F1 các nhãn còn lại là 0,156924, CI 95% [0,104182 đến 0,210491]. Lấy mẫu theo ca vì thiếu khóa bệnh nhân. Chỉ diễn giải ở mức khớp tham chiếu trên Val.

Không đo GPU trực tiếp. [Bàn giao Task 2](https://github.com/hoangnguyen1007/vi-clinical-eval/blob/c415a70c444108a827a1811bdb414f19e19e3477/docs/handoffs/tier2_task1_handoff.md) ghi job 522152 đạt 160/160 JSON đọc được, 2.729,2 giây và 14,22 GB VRAM đỉnh. Hai nhóm kiểm tra chưa đạt. Job 522160 và Task 3 chưa được xác nhận trạng thái hiện tại.

## 6. Việc tiếp theo

1. Quốc viết kiểm thử hai chiều phủ định và thay kỳ vọng cũ coi AP là nằm. Bảo toàn điểm rc1 và chấm lại Val dưới phiên bản riêng.
2. Hoàng kiểm tra báo cáo job 522160 và từng nhóm lỗi trước khi quyết định chạy bù. Giữ prompt và đầu ra tách phiên bản.
3. Thành kiểm kê các job đã gửi, kiểm tra đủ hai lượt S3 ở cả hai điều kiện ảnh. Chuẩn bị phiếu mù, thống kê trong ca và tính lại F1 khi có bản trích mới.
4. Cả nhóm chốt phạm vi, số ca đọc độc lập, tiêu chí dừng và quy trình ký duyệt trước khi gắn `v2.0-frozen`.
