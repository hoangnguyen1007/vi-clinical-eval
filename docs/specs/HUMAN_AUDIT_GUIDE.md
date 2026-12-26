# Hướng Dẫn Chấm Tay Kiểm Chuẩn (`HUMAN_AUDIT_GUIDE.md`)

## A. Sync Gate Nội Bộ (`val_human_audit_60.csv` — Giờ 9–12, ~50 phút/người)

- **Cấu trúc:** 60 ca phân tầng trích từ tập **Val** across `InternVL2.5-1B` và `Qwen3.5-4B` (S1/S2/S3):
  - **30 ca chung (`shared_30`):** Cả 3 thành viên **chấm độc lập, không trao đổi trước** để tính `Krippendorff's α` & `Fleiss' κ`.
  - **30 ca riêng:** `quoc_10`, `hoang_10`, `thanh_10` (mỗi người tổng cộng **40 ca**).
- **Quy tắc bỏ qua câu bình thường:** Không cộng điểm hay phạt vì các câu mặc định như *"Lồng ngực cân đối, góc sườn hoành nhọn"* nếu hai bên chỉ khác cách diễn đạt mà không trái nghĩa lâm sàng.
- **6 cột đếm lỗi chuẩn ReXVal** *(điền số nguyên `0, 1, 2, ...`)*:
  1. `err_false_finding` — Ảo giác bệnh không có trong Ref.
  2. `err_omission` — Bỏ sót bệnh thật có trong Ref.
  3. `err_location` — Đúng bệnh nhưng sai bên/thùy (`trái` ↔ `phải`, sai `hai bên`).
  4. `err_severity` — Sai mức độ nghiêm trọng (*nhẹ* vs *nặng*, *ít dịch* vs *tràn dịch nhiều*).
  5. `err_negation` — Đảo phủ định (*không to* ↔ *to*, *nhọn* ↔ *tù*). *(Lưu ý: `"đám mờ không đều"` là dương tính!)*
  6. `err_uncertainty` — Sai độ chắc chắn (*nghi ngờ/theo dõi* vs *khẳng định* hoặc bỏ qua *phân biệt*).
- **`sig_error_count`:** Tổng số lỗi **ảnh hưởng đến chẩn đoán/xử trí** (bỏ qua lỗi đồng nghĩa hoặc vặt).
- **`quality_1to5`:**
  - `5`: Hoàn hảo lâm sàng (chỉ khác diễn đạt đồng nghĩa).
  - `4`: Gần như đúng, chỉ sót/sai chi tiết lành tính ít ảnh hưởng xử trí (T3).
  - `3`: Có lỗi trung bình (bỏ sót/ảo giác T2 hoặc sai bên nhẹ).
  - `2`: Bỏ sót/ảo giác nặng hoặc đảo phủ định quan trọng.
  - `1`: Sai hoàn toàn / bỏ sót cấp cứu đe dọa tính mạng (T1) như *tràn khí màng phổi*, *xẹp phổi*, *ống NKQ lạc vị trí*.

## B. Track 2 — Chuẩn Vàng Bác Sĩ BV175 (`Vi-ReXVal` & `Vi-RadPref`)

- Quy mô đề xuất: **100–150 cặp báo cáo đa mô hình**, mỗi ca **2–3 bác sĩ CĐHA** chấm độc lập (~3–4 giờ/bác sĩ).
- Bổ sung 2 câu hỏi ngắn cho mỗi cặp:
  1. Báo cáo nào an toàn & hữu ích lâm sàng hơn? (`A > B`, `B > A`, `Hòa`)
  2. Xác nhận bậc trọng số `w` (`1.0 / 0.5 / 0.25 / 0.0`) cho 26 thực thể `vixray_clinical_schema.json`.
