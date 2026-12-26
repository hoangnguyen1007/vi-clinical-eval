# Kế Hoạch Nghiên Cứu & Triển Khai Toàn Diện: `Vi-Clinical-Eval v2.0` → Hệ Sinh Thái `Vi-RadEval`
## Hệ Đo Đánh Giá Lâm Sàng Có Trọng Số Nguy Kịch & Ngữ Cảnh Cho VLM X-Quang Ngực Tiếng Việt (`ViX-Ray`)

> **Tài liệu chuẩn hợp nhất (v2.0):** Nâng cấp trực tiếp từ bản nháp `VI_CLINICAL_EVAL_PLAN.md` (v1.0) trên cơ sở (1) kiểm toán định lượng tập `val` thật trong workspace, (2) đối chiếu bài báo gốc *ViX-Ray* (`paper/2026.lrec-1.239.pdf`, LREC 2026), (3) cập nhật đầy đủ mặt bằng SOTA quốc tế 2023–2026 (`ReXVal`, `GREEN`, `RaTEScore`, `RadFact`, `FineRadScore`, `MRScore`, `SRR-BERT`, `RadEval`, `RadReason`, `CRIMSON` / `MedGemma-CRIMSON`, `RadVLM-GRPO` / `MRG-R1` / `EditGRPO`, và nghiên cứu *Self-Preference Bias*), và (4) tuân thủ tuyệt đối quy chuẩn UIT HPC tại `docs/WORKSPACE_STRUCTURE.md` & `docs/QWEN35 (1).md`.

### Mục Tiêu 2 Tốc Độ (Dual-Track Execution)

- **Track 1 — Sprint Rush 48 Giờ (tối ưu 3 slot GPU song song, không có luật giãn cách 1 giờ):** Hoàn thiện và đóng băng `Vi-Clinical-Eval v2.0` (**0 đồng API**, **Zero Test Leakage**, khai thác trọn vẹn **3 lát GPU `--partition=normal --gres=gpu:2g.35gb:1` chạy song song**). Vượt qua `Vi-RadJudge` (≥ 90% tổng thể, `Severity Monotonicity` = 100%, `Paraphrase Invariance` ≥ 95%) và rà soát thủ công có chồng lấp (`Krippendorff's α`, `Kendall's τ_b`). Chấm lại toàn bộ 6 mốc đã có (`InternVL2.5-1B` S1/S2/S3 & `Qwen3.5-4B` S1/S2/S3) kèm **3 Diagnostic Probes** (`Δ_vis`, `S1-Findings → S3-Turn2` Hybrid Cascade & *Oracle Stage 3 Error Cascade*).
- **Track 2 — Lộ trình 4–8 tuần (Chuẩn A\* EMNLP / ACL / MICCAI / Nature Digital Medicine):** Mở rộng thành **Hệ sinh thái `Vi-RadEval`**: (1) Meta-eval chuẩn vàng bởi **2–3 bác sĩ CĐHA Bệnh viện Quân Y 175** (`Vi-ReXVal` & `Vi-RadPref`), (2) Đối chứng định lượng **Native Vietnamese vs Translate-to-English + English SOTA** (`MedGemma-CRIMSON-4B`, `GREEN-7B`, `RaTEScore`), (3) Chưng cất bộ chấm/reward model siêu nhanh **`Vi-RadRM`**, (4) Post-training **`ViRad-R1`** (Severity-Weighted GRPO / Clinical-DPO chống Mode Collapse & Reward Hacking), và (5) Đóng gói thư viện mở `vi-clinical-eval` cùng ứng dụng **Hậu kiểm An toàn Chẩn đoán Hình ảnh (Offline PACS/RIS Safety Gate)**.

---

## 1. Bằng Chứng Thực Nghiệm Từ Dữ Liệu Thật & Đối Chiếu SOTA 2024–2026

### 1.1. Bốn Phát Hiện Thực Nghiệm Quan Trọng Nhất Từ Báo Cáo Nhóm (`Qwen3.5-4B` S1/S2/S3) & Workspace

#### Bảng kết quả nền `Qwen3.5-4B` đã xác minh từ báo cáo thực nghiệm nhóm
*(Chỉ trích số liệu tổng hợp đã công bố trong báo cáo tiến độ S1/S2/S3; **raw text tập Test 540 mẫu vẫn khóa kín** theo nguyên tắc Zero Test Leakage cho đến khi đóng băng `v2.0-frozen`.)*

| Tập dữ liệu (540 mẫu, 0 lỗi sinh) | Đầu ra | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-4 | Khác nhau (`Unique`) | Top-1 Freq |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Test** | **S1** `Findings` | **84.24** | **78.06** | **82.82** | **75.19** | 24.63% (`133/540`) | 11.11% |
| **Test** | **S3** `Findings` | 82.44 | 75.33 | 80.69 | 72.07 | **26.30%** (`142/540`) | **10.00%** |
| **Test** | **S2** `Impressions` | 68.45 | 62.04 | 67.96 | 56.32 | 1.85% (`10/540`) | 41.30% |
| **Test** | **S3** `Impressions` | **73.09** | **65.22** | **72.34** | **60.49** | **17.59%** (`95/540`) | **30.74%** (`166/540`) |
| **Val** | **S1** `Findings` | **83.87** | **77.64** | **82.31** | **74.75** | 24.44% | 12.22% |
| **Val** | **S3** `Findings` | 82.15 | 74.92 | 80.41 | 71.78 | **26.85%** | **9.63%** |
| **Val** | **S2** `Impressions` | 70.70 | 64.49 | 70.08 | 57.28 | 1.67% (`9/540`) | 43.15% |
| **Val** | **S3** `Impressions` | **72.44** | **65.02** | **71.59** | **60.34** | **16.11%** (`87/540`) | **30.74%** |

*Thông số huấn luyện (`min val_loss`, 135 bước/epoch, LR cuối epoch 1 = `2e-5`, `max_length = 2048`, `max_new_tokens = 256`):*

| Stage | Phụ trách | Job ID | Epoch tốt nhất / Tổng | `val_loss` tốt nhất | Thời gian huấn luyện |
| :--- | :--- | :-: | :-: | :-: | :-: |
| **S1** (`Findings`) | Quốc Nguyên | `395872` | `5 / 8` | `0.1823` | `7 giờ 04 phút` |
| **S2** (`Impressions`) | Hoàng Nguyên | `402977` | `4 / 7` | `0.4695` | `5 giờ 42 phút` |
| **S3** (`Multi-turn`) | Thành Nguyên | `407262` | `5 / 8` | **`0.1641`** | `7 giờ 35 phút` |

#### Bốn phát hiện khoa học đắt giá rút ra từ đối chiếu `S1 / S2 / S3` & tập `val`

1. **Phân rã Mode Collapse `S2 → S3` & Đính chính quan trọng về nguyên nhân lặp Top-1 (`166/540`):**
   - `S2` đạt ROUGE-L `70.08` trên Val (`67.96` Test) nhưng sụp xuống chỉ còn **9 chuỗi duy nhất trên Val** (`10/540` trên Test; Ground Truth Val có **201 báo cáo duy nhất** và **240 bullet duy nhất**); Top-1 chiếm **43.15%** Val (`41.30%` Test), Top-3 chiếm **82.22%** Val.
   - `S3` giúp **phá vỡ một phần Mode Collapse**, tăng độ đa dạng kết luận **9.5×** (`10 → 95` trên Test, `+4.38 ROUGE-L`, `+4.17 BLEU-4`), nhưng vẫn dùng **cùng một kết luận cho `166/540` ảnh (`30.74%`)**.
   - **Đính chính trực tiếp cho báo cáo sơ bộ của nhóm:** Báo cáo nhận xét ban đầu đặt giả thuyết cần đối chiếu sự lặp `166/540` với *"nhóm ảnh bình thường"*. Tuy nhiên, kiểm toán thật trên tập Val cho thấy ca bình thường (`Hiện tại không thấy hình ảnh bất thường...`) chỉ chiếm **`3/540` (`0.55%`)** — nguyên nhân lặp thực sự là lớp Head **`tổn thương phổi kẽ`** (`353/540 = 65.4%` dòng tham chiếu Val). Vì vậy, bắt buộc dùng **`JSD(P_GT || P_Pred)`** và **`PCR`** để tách bạch *"lặp hợp lý theo dịch tễ bệnh viện"* với *"lặp lệch do Mode Collapse"*.

2. **Nghịch lý đánh đổi `S1` vs `S3` ở `Findings` (`+3.12 BLEU-4` vs `142 > 133` đa dạng):**
   - **`S1 Findings`** đạt `82.82 ROUGE-L` / `75.19 BLEU-4` trên Test — thậm chí **vượt SOTA `Qwen2.5-VL-7B` (`81.21 ROUGE-L`) trong bài gốc ViX-Ray LREC 2026 dù chỉ 4B tham số**.
   - Ngược lại, `S3 Findings` thấp hơn `S1` **`3.12 BLEU-4`** (`72.07` vs `75.19`) nhưng tạo ra **nhiều bản mô tả phân biệt hơn** (`142` vs `133` trên Test; Top-1 `10.00%` vs `11.11%`). ROUGE/BLEU hoàn toàn bất lực trong việc phân định liệu `S3` bị *nhiễu đa tác vụ / ảo giác* hay `S1` chỉ *học thuộc khuôn mẫu an toàn*. Đây chính là câu hỏi mà `Vi-Clinical-Eval v2.0` (`Vi-CRIMSON`, `Emergent Recall`, `NER/LER`) phải trả lời.

3. **Kiểm chứng thực tế cho bất thường Stage 3 của bài gốc LREC 2026 (`paper/2026.lrec-1.239.pdf`):**
   - Khi thực thi đúng chuẩn không rò rỉ (Turn 2 dùng Findings tự sinh), `S3 Impressions` của `Qwen3.5-4B` tăng thực tế **`+4.38 ROUGE-L`** (`67.96 → 72.34`) và **`+4.17 BLEU-4`** (`56.32 → 60.49`) — đối lập hoàn toàn với bước nhảy đáng ngờ **`+23.57 ROUGE-L`** (`71.11 → 94.68`, Recall `90.88%`) của `Qwen2.5-VL-7B` trong **Table 5 (trang 7)** bài LREC 2026. Đồng thời, Mục 4.2 (**Table 13**) bài gốc vẫn tính cả câu bình thường mặc định nên chấm `85.71% Precision / 66.67% Recall` dù bỏ sót bệnh thật và ảo giác bệnh giả.

4. **Trần quá khớp sớm ở Epoch 4–5 (*Early Overfitting Ceiling*):**
   - Cả 3 mô hình đều đạt đáy `val_loss` ở **epoch 4–5** (`S1`: epoch `5/8`, `0.1823`; `S2`: epoch `4/7`, `0.4695`; `S3`: epoch `5/8`, **`0.1641`**), sau đó `val_loss` tăng dần dù `train_loss` tiếp tục giảm. Đáng chú ý, `S2` overfit sớm nhất và có `val_loss` cao gần gấp **3×** `S3` do nhảy thẳng từ ảnh → kết luận thiếu cầu nối mô tả giải phẫu.
   - **Hệ quả chiến lược:** Kéo dài thêm epoch SFT là vô ích. Để bứt phá qua trần `epoch 4–5`, bước đột phá tiếp theo phải là **Post-Training Clinical RLVR/DPO (`ViRad-R1`) khởi tạo trực tiếp từ checkpoint `epoch 5` tốt nhất của `S3` (`val_loss = 0.1641`)**.

#### Bảng các ca lỗi lâm sàng điển hình từ dữ liệu thật (`val`)

| Mẫu Val / Nguồn | Ground Truth (Bác sĩ BV175) | Dự đoán thực tế | Vấn đề lâm sàng & kỹ thuật `Vi-Clinical-Eval v2.0` phải bắt |
| :--- | :--- | :--- | :--- |
| **#0** (`qwen35_s3` / v1) | `Bóng tim to. Vôi hóa thành quai động mạch chủ.` | `Bóng mờ tim to. Quai động mạch chủ vồng.` | Gộp đồng nghĩa (*bóng tim to* ≡ *bóng mờ tim to*); bắt mất *vôi hóa* & ảo giác *quai ĐMC vồng*. |
| **#4** (`qwen35_s3` / v1) | `Bóng mờ tim không to, rộng cung tĩnh mạch chủ.` | `Bóng mờ tim to. Quai động mạch chủ vồng.` | **Đảo phủ định nghiêm trọng (NER):** *không to* → *to*. |
| **#6** (`qwen35_s3` / v1) | `khí phế thũng; mờ dạng dải đáy phổi phải.` | `tổn thương phổi kẽ; Quai động mạch chủ vồng.` | Bỏ sót bệnh khu trú/hiếm, rơi về tiên nghiệm phổ biến (*phổi kẽ*). |
| **#2** (`qwen35_s2` `failure_cases.txt`) | `Thoái hóa bờ xương các thân đốt sống từ C3->C6.` | `Hình ảnh nghĩ nhiều đến tổn thương phổi kẽ.` (S3: *kết hợp xương đòn + trật khớp + phổi kẽ*) | Ca ngoài phổi/cột sống bị ép thành bệnh lý nhu mô phổi hoặc ảo giác chấn thương. |
| **#39** (`qwen35_s2` `failure_cases.txt`) | `xẹp phổi phải do tràn khí màng phổi. Tràn khí dưới da phần mềm nền cổ và thành ngực phải. Gãy cung bên xương sườn III, VI, VII và cung sau xương sườn IV, V phải.` | `Hình ảnh bóng tim to.` | **BỎ SÓT CẤP CỨU ĐE DỌA TÍNH MẠNG (Tier 1 Urgent):** mất đồng thời xẹp phổi + tràn khí màng phổi + tràn khí dưới da + đa gãy xương sườn (và có bullet bị gãy dòng!). |
| **#18** (`qwen35_s2` `failure_cases.txt`) | `Hình ảnh nghĩ nhiều đến tổn thương phổi kẽ. Nghi ngờ nốt mờ thùy dưới phổi trái.` | `Hình ảnh bóng tim to.` | **Bỏ sót tổn thương cần tầm soát ung thư (Tier 2 Actionable):** *nốt mờ* phải tách khỏi *đông đặc*. |
| **#28** (`qwen35_s2` `failure_cases.txt`) | `Hình ảnh mờ không đều thùy dưới phổi phải. Dịch màng phổi phải.` | `Hình ảnh bóng tim to.` | **Bẫy giả phủ định + tỉnh lược:** `"không đều"` là tổn thương dương tính; `"Dịch màng phổi"` thiếu chữ `"tràn"`. |
| **Long-tail Val** (`predictions.jsonl`) | `Đầu ống nội khí quản hướng sang phế quản gốc phải.` | *(Mất hoàn toàn trong 9 mẫu collapse)* | **Cấp cứu thiết bị (Tier 1 Urgent):** đặt nội khí quản sâu một bên phổi cần rút chỉnh ngay lập tức. |

### 1.1b. Tổng Hợp Đối Chiếu Nhanh Với Bài Gốc *ViX-Ray* (LREC 2026)

- **Lạm phát điểm do câu bình thường (*Normal Boilerplate Inflation*):** Mục 4.2 dùng GPT-4o tách Atomic Facts theo công thức `Precision = |T ∩ G| / |T|`, `Recall = |T ∩ G| / |G|` mà **không loại câu bình thường mặc định**. Ở **Table 13**, dù mô hình bỏ sót bệnh thật (*quai ĐMC vồng*) và ảo giác bệnh giả (*vôi hóa thành quai ĐMC*), hệ đo vẫn chấm **85.71% Precision / 66.67% Recall** chỉ nhờ lặp lại đúng 5 câu bình thường.
- **Dấu hiệu bất thường ở Stage 3 (Table 5, trang 7):** `Qwen2.5-VL-7B` Stage 3 có Findings ROUGE-L = **79.60%** (Precision = **69.78%**), nhưng Impressions đột ngột nhảy vọt từ **71.11%** lên **94.68%** ROUGE-L (Recall = **90.88%**). Khi nhóm chạy đúng chuẩn không rò rỉ trên `Qwen3.5-4B` (mục 1.1), mức tăng thực tế chỉ là `+4.38 ROUGE-L` (`67.96 → 72.34`). Việc chạy thêm **3-way Stage 3 Error Cascade** (Mục 6.2) sẽ phân tách và giải mã triệt để cơ chế này.

### 1.2. Đối Chiếu Mặt Bằng SOTA Quốc Tế (2023–2026)

| Công trình SOTA | Hội nghị / Năm | Đóng góp cốt lõi | Điểm `Vi-Clinical-Eval v1.0` còn thiếu → Đã nâng cấp ở `v2.0` |
| :--- | :--- | :--- | :--- |
| **ReXVal** (Yu et al., Stanford) | PhysioNet / Nature BME 2023 | 6 loại lỗi lâm sàng × 2 mức (*Clinically Significant* vs *Insignificant*) do bác sĩ CĐHA chấm | Thêm phân tầng significant/insignificant & bộ `Vi-ReXVal` do BS BV175 chấm |
| **GREEN** (Ostmeier et al., Stanford) | EMNLP 2024 Findings | LLM mở giải thích + đếm 6 loại lỗi, đạt Kendall's `τ ≈ 0.79` với bác sĩ | Thêm trường `clinical_reasoning` ngắn trước JSON verdict & đủ 6 hạng mục lỗi |
| **RaTEScore** (Zhao et al.) | EMNLP 2024 | NER y khoa nhẹ + embedding đồng nghĩa + nhạy phủ định | Chuẩn bị `Vi-RadRM` + đưa `RaTEScore` vào đối chứng *Translate-to-EN* |
| **RadFact / MAIRA-2** (Microsoft) | arXiv 2024 | Logical Entailment Precision/Recall ở mức câu + grounding | Áp dụng đồ thị suy luận lâm sàng hai chiều cho `FICS v2.0` |
| **FineRadScore** (Huang et al.) & **MRScore** | MLHC 2024 / MICCAI 2024 | Sửa từng dòng kèm 4 bậc nặng; huấn luyện Reward Model từ ưu tiên chuyên gia | Đưa 4 bậc nặng vào schema & lên kế hoạch chưng cất `Vi-RadRM` |
| **SRR-BERT** (Delbrouck et al.) | ACL 2025 | Bộ phân loại 55 nhãn bệnh lý chi tiết có phân cấp (vượt CheXpert-14) | Mở rộng ontology từ ~18 lên **26 thực thể** chi tiết, tách riêng *nốt/khối mờ*, *xẹp phổi*, *thiết bị* |
| **RadEval** (Xu et al.) | EMNLP 2025 | Hợp nhất 16+ metric + 450+ lỗi chuyên gia + **tie-aware blocked Kendall's `τ_b`** + giao diện TRL GRPO | Chuẩn hóa kiểm định thống kê `τ_b` + Bootstrap 95% CI + interface đóng gói `vi-clinical-eval` |
| **RadReason** (Li et al.) & **RadCheck 8B / ICARE** | arXiv 2025–2026 | Chấm tiểu mục kèm lý giải tường minh; bắt bỏ sót/ảo giác riêng cho *Impression* | Bổ sung `Critical Synthesis Omission Rate` trong `FICS v2.0` |
| **CRIMSON & MedGemma-CRIMSON** (Baharoon, Rajpurkar et al., Harvard) | **MICCAI 2026** | **Loại câu bình thường**, tích hợp **tuổi + chỉ định**, **4 bậc trọng số nguy kịch** (`1.0 / 0.5 / 0.25 / 0.0`), thang điểm `(-1, 1]`, kèm **RadJudge** & **RadPref** | Áp dụng toàn bộ 4 trụ cột vào **`Vi-CRIMSON`**, **`Vi-RadJudge`** & **`Vi-RadPref`** |
| **RadVLM-GRPO / MRG-R1 / EditGRPO** | CVPR / ACL / arXiv 2025–2026 | Tối ưu GRPO/RLVR bằng reward lâm sàng; cảnh báo **Reward Hacking** (*Diagnostic Inflation*, *Regex Gaming*) | Thiết kế Composite Anti-Hacking Reward cho **`ViRad-R1`** thay vì cắm thô regex Tầng 1 |
| **Self-Preference Bias** (Panickssery et al. & Medical Judge 2025–2026) | NeurIPS 2024 / arXiv 2025–2026 | Giám khảo LLM thiên vị cùng họ mô hình ngay cả khi ẩn tên (*Preference Leakage*) | Thay judge đơn họ Qwen bằng **Cross-Family Panel** (`MedGemma-27B` / `Mistral-Small-24B` + `Qwen3.5-27B` đo bias delta) |

### 1.3. Tổng Hợp 9 Nâng Cấp Cốt Lõi Từ `v1.0` Lên `v2.0`

| # | Hạng mục | Bản cũ (`v1.0`) | Bản nâng cấp (`v2.0` — Chuẩn SOTA 2026) |
| :-: | :--- | :--- | :--- |
| 1 | **Giám khảo Tầng 2** | Chỉ dùng `Qwen3.5-27B` (dự phòng Qwen 14B) → dính *Self-Preference Bias* | **Cross-Family Panel:** `MedGemma-27B` (Gemma) + `Mistral-Small-24B` (Mistral) + `Qwen3.5-27B` *(chỉ đo `Δ_self`)* |
| 2 | **Lọc Normal Boilerplate & CoT** | Đếm mọi fact phẳng, tắt thinking/reasoning hoàn toàn | Loại bỏ câu bình thường khỏi Tầng 2; **Structured Short CoT** (trường `clinical_reasoning` 3–4 câu đặt trước mảng lỗi) |
| 3 | **Trọng số nguy kịch & Ngữ cảnh** | Trọng số `1:1` (xẹp phổi = vôi hóa ĐMC) | **`Vi-CRIMSON ∈ (-1, 1]`**: 4 bậc trọng số (`1.0 / 0.5 / 0.25 / 0.0`) + luật theo **tuổi** & **tư thế nằm** |
| 4 | **Ontology & Phân nhóm tần suất** | ~18 nhãn tự đặt, gộp *nốt mờ* với *đông đặc*, ghi nhầm *vôi hóa ĐMC* là bệnh hiếm | **26 thực thể** ánh xạ **VinDr-CXR / CheXpert / RadLex**; tách riêng Head (`>10%`), Medium (`2–10%`), Rare (`<2%` & `<5%`) theo Train |
| 5 | **Vá 6 lỗi parser Tầng 1** | Regex cắt dòng `\n`/`.`/`,` & từ khóa `"đều"` dễ gãy | Chuẩn hóa dấu thanh + **Orphan Bullet Stitcher** + **Entity-Anchored Span Segmenter** + whitelist `"không đều"` + xử lý `+`/`/` + lỗi chính tả |
| 6 | **FICS (Findings–Impression)** | So trực tiếp tập thực thể (phạt oan suy luận hợp lệ, bỏ lọt quên kết luận) | **`FICS v2.0`**: bảng luật **Entailment Graph** + bổ sung `Critical Synthesis Omission Rate` + **Stage 3 Error Cascade Ablation** |
| 7 | **Đối chứng Translate-to-English** | Không có | Dịch tập audit sang tiếng Anh, chạy **`MedGemma-CRIMSON-4B`**, **`GREEN-7B`**, **`RaTEScore`** để chứng minh ưu thế native |
| 8 | **Diagnostic Probes** | Không có | **Blind-Image Visual Reliance (`Δ_vis`)** + **Mode Collapse Audit** (`PCR`, `JSD`, `Unique Ratio`, `Top-1/Top-3`) |
| 9 | **Validation Gate & RL Readiness** | 100 rule-perturbations + 50 ca chia rời (không overlap, không BS); cắm thẳng regex vào RL | **`Vi-RadJudge` (160–200 ca, 8 nhóm đối kháng)** + Human Audit overlap 30 ca (`α`, `τ_b`) → **`Vi-ReXVal` BS BV175** → **`Vi-RadRM` & `ViRad-R1`** |

---

## 2. Kiến Trúc Tổng Thể `Vi-Clinical-Eval v2.0` (→ `Vi-RadEval`) & Quy Chuẩn An Toàn

### 2.1. Sơ Đồ Kiến Trúc

```text
[predictions.jsonl + metadata (age, sex, view) từ Train/Val — KHÓA TEST ĐẾN KHI FREEZE v2.0]
         │
         ├──► TẦNG 1: Hardened Symbolic + Vi-CRIMSON + FICS v2.0 (CPU, < 5s / 540 mẫu)
         │     1. vn_rad_normalizer: NFC + đồng nhất dấu thanh + sửa dính từ/typo + khoảng trắng + /
         │     2. orphan_bullet_stitcher: ghép dòng gãy số ("- VI.", "- 8.", "- 9 bên phải.")
         │     3. entity_anchored_span_segmenter: gán 26 thực thể (VinDr-CXR / CheXpert / RadLex)
         │     4. negation_uncertainty_engine: whitelist "không đều", phân tách pos/neg/unc/diff & tư thế nằm
         │     5. fics_v2_engine: Entailment Graph Findings→Impression + Critical Synthesis Omission
         │     ► Xuất: Vi-CRIMSON, Emergent/Actionable/Rare Recall, Abn F1, NER, LER, FICS v2.0, PCR, JSD
         │
         ├──► TẦNG 2: Cross-Family Clinical Judge Panel (MIG 35 GB, temp=0.0, Short CoT JSON)
         │     • Judge A (Chuyên Y khoa, Google): google/medgemma-27b-text-it (4-bit, ~17–21 GB VRAM)
         │     • Judge B (Tiếng Việt & JSON, Mistral): Mistral-Small-24B-Instruct-2501 (4-bit AWQ, ~13–15 GB)
         │     • Control Judge C (Đo Bias Δ_self, Qwen): Qwen3.5-27B-AWQ-4bit (~18 GB)
         │     ► Lọc normal boilerplate, 6 loại lỗi ReXVal/CRIMSON + severity → Vi-CRIMSON_Judge, Δ_self
         │
         ├──► ĐỐI CHỨNG QUỐC TẾ: Translate-to-English SOTA Baseline (trên tập audit)
         │     • Dịch Vi → En rồi chạy MedGemma-CRIMSON-4B + GREEN-7B + RaTEScore
         │     ► Định lượng độ méo thuật ngữ/phủ định do dịch máy vs đánh giá tiếng Việt trực tiếp
         │
         ├──► DIAGNOSTIC PROBES (Không tốn thêm bước train nào)
         │     • Probe 1: Blind-Image Visual Reliance (ảnh đen / tráo ảnh chéo bệnh nhân → Δ_vis)
         │     • Probe 2: S1-Findings → S3-Turn2 Hybrid Decoupled Cascade (~10 phút GPU)
         │     • Probe 3: Oracle GT Findings → S3-Turn2 Error Cascade Decomposition
         │
         ├──► VALIDATION GATE (Trước khi mở khóa tập Test 540 mẫu)
         │     • Gate 1: Vi-RadJudge (160–200 ca đối kháng, 8 kịch bản, Severity Monotonicity = 100%)
         │     • Gate 2A (Rush 48h — Sync Gate Giờ 9–12): 60 ca đa model (30 ca chồng lấp 3 thành viên → α, blocked τ_b)
         │     • Gate 2B (Track A*): Vi-ReXVal & Vi-RadPref (100–150 ca do 2–3 BS BV175 chấm)
         │
         └──► TRACK 2 — ĐÓNG VÒNG TÁC ĐỘNG CAO (Tuần 4–8)
               • Vi-RadRM (ViHealthBERT / MedGemma-4B-LoRA chưng cất) → chấm nhanh & làm RM chống typo
               • ViRad-R1 (Severity-GRPO / Clinical-DPO với Composite Anti-Hacking Reward) → chữa Mode Collapse
               • Hospital QA Safety Gate (PACS/RIS offline kiểm tra mâu thuẫn FICS, sai bên, bỏ sót cấp cứu)
```

### 2.2. Nguyên Tắc Chống Rò Rỉ Dữ Liệu (Zero Test Leakage)

- **Tập thiết kế & tinh chỉnh:** Chỉ dùng **Train (4.320 mẫu)** và **Val (540 mẫu)** để thống kê tần suất từ vựng, xây bảng từ điển 26 thực thể, hiệu chỉnh `vn_rad_normalizer`, tinh chỉnh luật `fics_entailment_rules.json`, thiết kế prompt Tầng 2, tạo `Vi-RadJudge`, và chạy rà soát nội bộ 60 ca.
- **Tập kiểm định cuối (Locked Test Set — 540 mẫu):** **Tuyệt đối không mở** trong suốt quá trình thiết kế và kiểm chuẩn. Chỉ được phép chạy một lần sau khi **toàn bộ code, schema JSON, prompt Judge, và báo cáo Validation Gate được đóng băng (`v2.0-frozen`)**.

### 2.3. Ràng Buộc Hạ Tầng UIT HPC (Tuân Thủ `docs/WORKSPACE_STRUCTURE.md` & `docs/QWEN35 (1).md`)

- **Phân vùng lưu trữ bắt buộc:**
  - `/home/<user>`: Tuyệt đối **không** chứa môi trường Conda, model weights, dataset, cache HF, logs hay kết quả.
  - `/datastore/khanhnd/vixray`: Chỉ chứa source code, configs, Slurm scripts, môi trường Conda riêng (ví dụ `qwen35_env`), và output bền vững trong `workspaces/<MemberName>/` (hoặc thư mục tổng hợp đã thống nhất `results_clinical_eval/` bên trong `/datastore/khanhnd/vixray`).
  - `$SLURM_TMPDIR` (fallback `/tmp`): **Nơi duy nhất** tải weights của Judge (`MedGemma-27B`, `Mistral-Small-24B`, `Qwen3.5-27B`, `MedGemma-CRIMSON-4B`, `GREEN-7B`) cùng toàn bộ biến môi trường `HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `XDG_CACHE_HOME`, `TMPDIR`. Mọi script Slurm bắt buộc có `trap cleanup EXIT` để xóa sạch `$NODE_TMP` khi kết thúc hoặc lỗi.
- **Cấu hình Slurm & Giới hạn tài khoản `khanhnd`:**
  - Partition cố định: `--account=uit --partition=normal --gres=gpu:2g.35gb:1 --cpus-per-task=8 --mem=48G` (tối đa `64G` nếu cần load tokenizer/vLLM overhead). **Không xin `large`.**
  - Không chạy tải model/inference trên login node.
  - Tối đa **3 job GPU chạy song song** trên tài khoản `khanhnd` (**KHÔNG có luật giãn cách 1 giờ** giữa các lần `sbatch`; chỉ cần kiểm tra `squeue -u khanhnd` để giữ đúng tối đa 3 job cùng lúc). Nhờ đó nhóm có thể chạy song song trọn bộ **2 Judge khác họ + 1 nhánh Diagnostic Probes** ngay trong đợt rush 48 giờ.
- **Kỷ luật thư mục:** Tuyệt đối **không** để file `.py` hoặc `.sh` rời rạc trực tiếp ở gốc `src/` hoặc `jobs/`. Toàn bộ mã nguồn mới đặt trong `src/clinical_eval/`, toàn bộ Slurm scripts mới đặt trong `jobs/clinical_eval/`.

---

## 3. Chuẩn Hóa Ontology Y Khoa (26 Thực Thể) & Hệ Chỉ Số `Vi-CRIMSON`

### 3.1. Bảng 26 Thực Thể Chuẩn Hóa (Ánh Xạ `VinDr-CXR` / `CheXpert` / `RadLex`)

> **Lưu ý hiệu chỉnh từ dữ liệu thật:** Các trọng số nguy kịch (`w`) và luật ngữ cảnh dưới đây bám sát *CRIMSON* (MICCAI 2026) và cần **1 buổi duyệt ngắn với BS CĐHA Bệnh viện Quân Y 175** ở Track 2 để khóa chuẩn lâm sàng quốc tế.

| # | `entity_id` | Nhóm cơ quan | Biến thể tiếng Việt đặc trưng (`ViX-Ray` / BV175) | Ánh xạ chuẩn (`VinDr-CXR` / `CheXpert` / `RadLex`) | Bậc & Trọng số `w` | Luật ngữ cảnh (Tuổi / Tư thế) |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `pneumothorax` | Phổi–Màng phổi | tràn khí màng phổi, liềm khí khoang màng phổi | `Pneumothorax` / CheXpert / RID5352 | **T1 Urgent (`1.00`)** | Luôn `1.00` (nguy kịch cấp cứu) |
| 2 | `atelectasis` | Phổi–Màng phổi | xẹp phổi, xẹp thùy phổi, xẹp phổi thụ động | `Atelectasis` / CheXpert / RID28493 | **T1 Urgent (`1.00`)** | Hạ `0.50` nếu ghi rõ *dải xẹp phổi nhỏ* |
| 3 | `subcutaneous_emphysema` | Phổi–Màng phổi | tràn khí dưới da, tràn khí phần mềm nền cổ/thành ngực | `Other lesion` / RadLex RID38748 | **T1 Urgent (`1.00`)** | Cờ cảnh báo vỡ khí quản / tràn khí màng phổi kèm theo |
| 4 | `malpositioned_device` | Thiết bị | ống nội khí quản hướng sang phế quản gốc phải/trái, sonde đặt lệch | `Other lesion` / RadLex RID28749 (variant) | **T1 Urgent (`1.00`)** | Khác biệt hoàn toàn với `normal_hardware` (`0.25`) |
| 5 | `consolidation_pneumonia` | Phổi–Màng phổi | đông đặc, đám mờ đông đặc, thâm nhiễm, viêm phổi, mờ không đều thùy/đáy phổi | `Consolidation` / `Pneumonia` / CheXpert | **T1 Urgent (`1.00`)** | Hạ `0.50` nếu mô tả khu trú nhẹ/cũ |
| 6 | `pleural_effusion` | Phổi–Màng phổi | tràn dịch màng phổi, dịch màng phổi, dịch góc sườn hoành | `Pleural effusion` / CheXpert / RID34539 | **T1 Urgent (`1.00`)** | Hạ `0.50` nếu ghi *ít dịch / lượng ít* |
| 7 | `acute_fracture` | Xương–Ngực | gãy xương sườn, gãy cung trước/bên/sau xương sườn, gãy xương đòn, trật khớp cùng vai–đòn, gãy rạn | `Rib fracture` / `Clavicle fracture` / `Fracture` | **T1 Urgent (`1.00`)** | Hạ `0.25` nếu có từ *gãy cũ / can xương* (`healed_fracture`) |
| 8 | `mediastinal_widening` | Tim–Trung thất | rộng trung thất, giãn rộng trung thất, rộng cung tĩnh mạch chủ | `Mediastinal widening` / `Enlarged Cardiomediastinum` | **T1 Urgent (`1.00`)** | Hạ `0.50` nếu phim chụp tư thế nằm |
| 9 | `pulmonary_nodule_mass` | Phổi–Màng phổi | nốt mờ, khối mờ, khối mờ cạnh khí quản, nốt đậm độ cao nhu mô | `Nodule/Mass` / `Lung Lesion` / RID3874 | **T2 Actionable (`0.50`)** | Tách riêng khỏi đông đặc (tầm soát ung thư!) |
| 10 | `cardiomegaly` | Tim–Trung thất | bóng tim to, bóng mờ tim to, tim to, các cung tim rộng | `Cardiomegaly` / CheXpert / RID1385 | **T2 Actionable (`0.50`)** | **Hạ `0.25` nếu có `(tư thế nằm)` / AP supine** |
| 11 | `pulmonary_artery_enlargement` | Tim–Trung thất | cung động mạch phổi rộng/phồng, cung giữa bóng tim trái rộng | `Other lesion` / RadLex RID1235 | **T2 Actionable (`0.50`)** | Theo dõi tăng áp ĐM phổi |
| 12 | `interstitial_lesion` | Phổi–Màng phổi | tổn thương phổi kẽ, dày tổ chức kẽ, dày kẽ rải rác, mờ kính, rốn phổi tăng đậm, kém sáng mờ kính | `ILD` / `Lung Opacity` / RID4321 | **T2 Actionable (`0.50`)** | Lớp Head (~65% mẫu Train) — **không xếp vào nhóm Rare** |
| 13 | `emphysema` | Phổi–Màng phổi | khí phế thũng, phổi quá sáng, vòm hoành thấp dẹt | `Emphysema` / RadLex RID4799 | **T2 Actionable (`0.50`)** | Bệnh lý phổi mạn tính tắc nghẽn |
| 14 | `bronchial_thickening_ectasia` | Phổi–Màng phổi | dày thành phế quản, dày giãn phế quản, giãn phế quản | `Other lesion` / `Bronchiectasis` | **T2 Actionable (`0.50`)** | Thực thể thực tế trong Top-9 output `Qwen3.5-4B` |
| 15 | `cpa_blunting` | Phổi–Màng phổi | tù góc sườn hoành, mờ tù góc sườn hoành | `Pleural effusion` (mild/equivocal) | **T2 Actionable (`0.50`)** | Tách riêng khỏi tràn dịch rõ (trừ khi luật FICS liên kết) |
| 16 | `fibrosis_tb_sequelae` | Phổi–Màng phổi | xơ phổi, dải xơ, dải mờ xơ, xơ hóa vùng đỉnh, tổn thương lao cũ, vôi hóa nhu mô | `Pulmonary fibrosis` / `Calcification` | **T2 Actionable (`0.50`)** | Hạ `0.25` nếu ghi rõ *xơ cũ ổn định* |
| 17 | `linear_band_opacity` | Phổi–Màng phổi | mờ dạng dải, dải mờ đáy phổi | `Atelectasis` / `Lung Opacity` (band) | **T2 Actionable (`0.50`)** | Phân biệt với `consolidation_pneumonia` |
| 18 | `diaphragm_elevation` | Phổi–Màng phổi | bờ vòm hoành lên cao, vòm hoành nâng cao | `Other lesion` / RadLex RID1324 | **T2 Actionable (`0.50`)** | Kiểm tra liệt cơ hoành / áp xe dưới hoành |
| 19 | `aortic_calcification` | Tim–Trung thất | vôi hóa thành quai động mạch chủ, vôi hóa quai ĐMC | `Aortic enlargement` / `Calcification` | **T3 Non-Actionable (`0.25`)** | **`0.25` nếu tuổi ≥ 60; nâng lên `0.50` nếu tuổi < 50!** |
| 20 | `aortic_unfolding` | Tim–Trung thất | quai động mạch chủ vồng, vồng quai ĐMC, giãn/phồng quai ĐMC | `Aortic enlargement` / RadLex RID480 | **T3 Non-Actionable (`0.25`)** | **`0.25` nếu tuổi ≥ 60; nâng lên `0.50` nếu tuổi < 50!** |
| 21 | `pleural_thickening` | Phổi–Màng phổi | dày màng phổi, dày dính màng phổi, vôi hóa màng phổi | `Pleural thickening` / RID34542 | **T3 Non-Actionable (`0.25`)** | Thường là di chứng viêm/lao màng phổi cũ |
| 22 | `spine_degeneration` | Xương–Ngực | thoái hóa cột sống, thoái hóa bờ xương thân đốt sống C/T, gai xương, xẹp thân đốt sống | `Other lesion` / RadLex RID35076 | **T3 Non-Actionable (`0.25`)** | Nâng `0.50` nếu có *xẹp đốt sống cấp* |
| 23 | `scoliosis_thoracic_asymmetry` | Xương–Ngực | cong vẹo cột sống ngực, vẹo cột sống, lồng ngực mất cân đối | `Other lesion` / RadLex RID4932 | **T3 Non-Actionable (`0.25`)** | Thường mạn tính / giải phẫu nền |
| 24 | `healed_fracture` | Xương–Ngực | gãy cũ cung xương sườn, can xương cũ | `Rib fracture` (chronic) | **T3 Non-Actionable (`0.25`)** | Tách khỏi `acute_fracture` (`1.00`) |
| 25 | `normal_hardware` | Thiết bị | phương tiện kết hợp xương, đinh/nẹp vít, chỉ thép lồng ngực, van tim cơ học, vật liệu nhân tạo trùng bóng tim | `Support Devices` / CheXpert | **T3 Non-Actionable (`0.25`)** | Thiết bị đúng vị trí / sau mổ tim hở |
| 26 | `normal_exam` | Tổng thể | trong giới hạn bình thường, trong giới hạn sinh lý, chưa thấy bất thường trên phim chụp XQ ngực | `No Finding` / CheXpert | **T4 Normal (`0.00`)** | **Loại khỏi F1 bệnh lý**; chỉ dùng tính *Normal Specificity* |

> **Hiệu chỉnh phân nhóm tần suất (chỉ đo lại chính xác trên Train 4.320 mẫu ở Ngày 1):**
> - **Head (`> 10%` Train):** Ví dụ `interstitial_lesion` (~65% trên Val), `aortic_calcification` (>20% trên Val — **không được xếp nhầm vào Rare!**), `cardiomegaly`, `aortic_unfolding`.
> - **Medium (`2% – 10%` Train):** Xác định bằng script thống kê trên Train.
> - **Rare / Long-Tail (`< 5%` và `< 2%` Train):** Báo cáo cả hai ngưỡng (`Rare@5%` và `UltraRare@2%`) để tránh thiên lệch do ngưỡng tùy ý.

### 3.2. Định Nghĩa Toán Học Toàn Bộ Chỉ Số Đầu Ra

1. **`Vi-CRIMSON Score` ∈ `(-1, 1]` (chỉ số tổng hợp chính theo chuẩn MICCAI 2026):**
   - Gọi tập thực thể bất thường dương tính/nghi ngờ của Ref là `Ref_abn`, tập khớp đúng là `Matched`, tập khớp đúng bệnh nhưng sai thuộc tính vị trí/mức độ là `AttrErr`, tập ngược cực phủ định là `NegFlip`, và tập ảo giác là `Halluc`. Trọng số theo thực thể & tuổi/tư thế là `w(e, meta)`.
   - Đặt hệ số phạt: `α = 0.5` (sai bên/vị trí/mức độ nghiêm trọng) và `β = 1.5` (đảo ngược phủ định *positive* ↔ *negative* — phạt nặng hơn bỏ sót đơn thuần):
     $$\text{Vi-CRIMSON} = \frac{\sum_{e \in \text{Matched}} w(e, \text{meta}) - \alpha \sum_{e \in \text{AttrErr}} w(e, \text{meta}) - \beta \sum_{e \in \text{NegFlip}} w(e, \text{meta}) - \sum_{e \in \text{Halluc}} w(e, \text{meta})}{\sum_{e \in \text{Ref}_{\text{abn}}} w(e, \text{meta}) + \sum_{e \in \text{Halluc}} w(e, \text{meta})}$$
   - **Trường hợp ca bình thường (`Ref_abn = ∅`):**
     - Nếu `Halluc = ∅` (dự đoán đúng bình thường): `Vi-CRIMSON = +1.0`.
     - Nếu `Halluc ≠ ∅` (ảo giác bệnh trên ca lành): phạt âm theo độ nặng tối đa của bệnh bịa `Vi-CRIMSON = -min(1.0, sum(w(h)) / 1.0)`.
   - **Diễn giải:** `+1.0` = hoàn hảo; `0.0` = giá trị lâm sàng ngang một mẫu bình thường rỗng; `< 0.0` = gây hại lâm sàng (số lỗi có trọng số vượt quá phát hiện đúng). Kết quả cuối báo cáo kèm **Bootstrap 95% CI** (`N = 1000` lần tái lấy mẫu).

2. **Chỉ số Recall phân tầng lâm sàng:**
   - `Tier-1 Emergent Recall`: Micro & Macro Recall riêng cho nhóm thực thể bậc `1.00`.
   - `Tier-2 Actionable Recall`: Micro & Macro Recall riêng cho nhóm thực thể bậc `0.50`.
   - `Rare-Tail Macro-Recall` (`< 5%` và `< 2%` theo phân bố Train).
   - `Normal-Case Specificity`: Tỷ lệ ca `normal_exam` thật không bị ảo giác bất kỳ thực thể bất thường nào.

3. **`Abnormal Entity F1` (Micro & Macro):**
   - Loại bỏ hoàn toàn `normal_exam` và các mệnh đề bình thường mặc định.
   - Báo cáo 2 phiên bản: **Standard `(entity, polarity)`** và **Strict `(entity, polarity, laterality)`**.

4. **Chỉ số sai lệch thuộc tính:**
   - **`NER` (Negation Error Rate):** Trong các thực thể xuất hiện ở cả `Ref` và `Pred`, tỷ lệ cặp ngược cực (`positive` ↔ `negative`). Càng thấp càng tốt (lý tưởng = `0%`).
   - **`LER` (Laterality Error Rate):** Trong các thực thể dương tính khớp bệnh giữa `Ref` và `Pred` có nhãn vị trí ở `Ref`, tỷ lệ sai bên (`left` ↔ `right`, hoặc sai/mất `bilateral`).
   - **`Uncertainty Alignment`:** Tỷ lệ giữ đúng trạng thái `positive` / `uncertain` / `differential` (tránh lỗi biến *"nghi ngờ nốt mờ"* thành khẳng định chắc chắn hoặc ngược lại).

5. **`FICS v2.0` (Findings–Impression Consistency Score — dành cho Stage 3):**
   - Kết hợp **Đồ thị Suy luận Lâm sàng** (`config/fics_entailment_rules.json`) và đo cả **3 chiều lỗi** (cộng thêm chiều bỏ sót kết luận!):
     - `Contradiction Rate` (`CR`): Tỷ lệ cặp thực thể mâu thuẫn cực phủ định hoặc mâu thuẫn bên giữa Turn 1 (Findings) và Turn 2 (Impressions).
     - `Unsupported Impression Rate` (`UIR`): Tỷ lệ thực thể dương tính ở Turn 2 không xuất hiện trực tiếp **và cũng không được suy luận hợp lệ** từ Turn 1 qua bảng luật Entailment.
     - `Critical Synthesis Omission Rate` (`CSOR`): Tỷ lệ thực thể **Tier 1 / Tier 2** dương tính đã nêu ở Turn 1 (Findings) nhưng **bị bỏ quên hoàn toàn** không tổng hợp sang Turn 2 (Impressions).
   - Công thức hợp nhất:
     $$\text{FICS}_{v2} = 1 - \frac{N_{\text{contra}} + N_{\text{unsupported}} + N_{\text{crit\_omit}}}{N_{\text{Turn2\_entities}} + N_{\text{Turn1\_T1T2\_not\_in\_Turn2}}}$$
     *(đồng thời luôn xuất rời từng thành phần `CR`, `UIR`, `CSOR` để minh bạch).*

6. **Chỉ số Độ phủ & Kiểm toán Mode Collapse (tích hợp sẵn vào output mặc định):**
   - `PCR` (*Pathology Coverage Ratio*): `|unique_entities_predicted| / |unique_entities_in_GT|`.
   - `Unique Output Ratio`, `Top-1 Frequency`, `Top-3 Frequency`.
   - `JSD(P_GT || P_Pred)`: Phân kỳ Jensen–Shannon giữa phân bố tần suất 26 bệnh lý của GT và Pred (càng gần `0` càng bám sát phân bố bệnh thật).

---

## 4. Thiết Kế Kỹ Thuật Tầng 1 (`src/clinical_eval/tier1_extractor.py`) — Vá Triệt Để 6 Bug Thực Tế

Qua kiểm tra trực tiếp 955 dòng bullet trong `best_val/predictions.jsonl`, thiết kế regex cắt chuỗi đơn giản ở `v1.0` sẽ bị gãy âm thầm trên **6 lỗi dữ liệu thật**. Tầng 1 `v2.0` bắt buộc cài đặt theo pipeline 5 bước sau:

### Bước 1: `vn_rad_normalizer.py` (Chuẩn hóa văn bản bệnh viện Việt Nam)
1. Chuẩn hóa Unicode `NFC`.
2. **Đồng nhất dấu thanh kiểu cũ ↔ mới** (vì `NFC` không gom `hoá` với `hóa`): map toàn bộ `oá/oà/oả/oã/oạ → óa/òa/ỏa/õa/ọa`, `uý/uỳ/uỷ/uỹ/uỵ → úy/ùy/ủy/ũy/ụy`, `oé/oè/... → óe/òe/...` (và đối chiếu biến thể viết tắt `ĐMC` → `động mạch chủ`, `XQ` → `x-quang`, `KHT` → `kết hợp xương`).
3. **Sửa dính từ & lỗi chính tả phổ biến trích từ Train/Val** (lưu trong `config/vixray_typo_map.json`, không đọc Test):
   - Ví dụ đã phát hiện trên Val: `hoànhhai` → `hoành hai`, `thưỡng` → `thương`, `đmc` → `động mạch chủ`.
4. **Chuẩn hóa dấu câu & toán tử ghép:** chèn khoảng trắng quanh `+` và `/`, chuẩn hóa `->` / `–`.

### Bước 2: `orphan_bullet_stitcher` (Ghép các dòng liệt kê bị gãy số đếm)
- **Bug thực tế trên Val (`sample_idx=39`, `83`, 7 ca):**
  ```text
  - Hình ảnh gãy cung trước xương sườn 7.
  - 8.
  - 9 bên phải.
  ```
- **Quy tắc sửa:** Duyệt tuần tự danh sách bullet. Nếu dòng hiện tại khớp mẫu mồ côi `^-?\s*([IVXLC]+|\d+)(\s*(,|và|đến|-|->)\s*([IVXLC]+|\d+))*\s*(bên\s+)?(phải|trái|hai bên)?\.?$` hoặc bắt đầu bằng `bên phải/trái` mà không chứa danh từ giải phẫu/bệnh lý → **nối trực tiếp vào cuối bullet ngay trước nó** (thay dấu chấm cuối bằng dấu phẩy). Khi đó `gãy cung trước xương sườn 7, 8, 9 bên phải` giữ nguyên được cả `entity=acute_fracture` lẫn `laterality=right`.

### Bước 3: `entity_anchored_span_segmenter` (Phân đoạn neo theo thực thể thay vì cắt dấu câu thô)
- **Bug thực tế 1 (Câu dính liền không dấu câu):**
  - `- Hình ảnh đám mờ vị trí 1/3 trên trường phổi phải dày tổ chức kẽ rải rác hai phổi.`
  - `- Hình ảnh nghĩ nhiều đến tổn thương phổi kẽ tù góc sườn hoành trái.`
  - **Giải pháp:** Khớp tất cả span thực thể trước (longest-match, ưu tiên thực thể cụ thể hơn như `tù góc sườn hoành` trước `góc sườn hoành`, `vôi hóa thành quai động mạch chủ` trước `vôi hóa`), sau đó chia cửa sổ modifier *giữa hai thực thể liên tiếp* (từ cuối span `i` đến trước span `i+1`, không vượt qua thực thể khác trừ khi kết thúc mệnh đề). Nhờ đó `phổi phải` gắn chặt vào `đám mờ`, còn `hai phổi` gắn chặt vào `dày tổ chức kẽ`.
- **Bug thực tế 2 (Dấu `+` / `/` kế thừa chủ ngữ giải phẫu):**
  - `- Quai động mạch chủ vồng+ vôi hóa.` → Nếu vế sau dấu `+` chỉ là tính chất (`vôi hóa`, `dày dính`, `giãn`), **tự động kế thừa tiền tố giải phẫu** (`Quai động mạch chủ`) từ vế trước để gán đúng `aortic_calcification`, tuyệt đối không rơi nhầm sang `fibrosis_tb_sequelae` (*vôi hóa nhu mô*)!

### Bước 4: `negation_and_uncertainty_engine` (Xử lý phủ định, giả phủ định, bất định & tư thế)
- **Bug thực tế (Bẫy giả phủ định `"không đều"` / `"đều"`):**
  - `Hình ảnh đám mờ không đều thùy dưới phổi phải` là **tổn thương DƯƠNG TÍNH**.
  - **Quy tắc bắt buộc:**
    1. Che chắn (*mask*) trước toàn bộ **Pseudo-Negation Whitelist**: `không đều`, `không đồng nhất`, `không rõ ranh giới`, `không sắc nét`, `không loại trừ` (tách sang `uncertain`).
    2. Từ `"đều"` **CHỈ** kích hoạt `negative` trong ngữ cảnh bình thường giải phẫu (như `sáng đều`, `vòm hoành.*đều`, `thông khí đều`).
- **Phân tầng 4 giá trị `polarity`:**
  - `positive`: mặc định khi có bệnh lý không bị phủ định; bao gồm cụm quy ước BV175 `"hình ảnh nghĩ nhiều đến ..."`.
  - `negative`: phạm vi `không thấy`, `chưa thấy`, `không to`, `không có`, `trong giới hạn bình thường`, `trong giới hạn sinh lý`, `nhọn` (chỉ áp dụng cho `góc sườn hoành`), `bình thường`.
  - `uncertain`: `nghi ngờ`, `theo dõi`, `chưa loại trừ`, `hướng tới?`, `có thể`.
  - `differential`: mẫu `phân biệt giữa A và B` → gắn nhãn `differential` cho cả `A` và `B` (chấp nhận khớp mềm khi đối chiếu).
- **Trích xuất ngữ cảnh kỹ thuật:** Ghi nhận `supine_pose = True` nếu xuất hiện `(tư thế nằm)`, `chụp nằm`, `AP` để kích hoạt luật hạ trọng số `cardiomegaly` từ `0.50` → `0.25`.

### Bước 5: `fics_v2_engine` & Bảng Luật Suy Luận Lâm Sàng (`config/fics_entailment_rules.json`)
Không được phạt oan bác sĩ khi Turn 1 (Findings) mô tả dấu hiệu hình ảnh và Turn 2 (Impressions) tổng hợp thành chẩn đoán bệnh lý (ví dụ trang 20 `2026.lrec-1.239.pdf`: *mờ kính rải rác + rốn phổi tăng đậm* ⇒ *tổn thương phổi kẽ*). Bảng khởi tạo (sẽ kiểm chứng tần suất đồng xuất hiện trên Train 4.320 mẫu ở Ngày 1):

| Rule ID | Điều kiện trong Turn 1 (Findings) | Thực thể được suy luận hợp lệ ở Turn 2 (Impression) |
| :--- | :--- | :--- |
| `E01` | `kém sáng` / `mờ kính rải rác` / `rốn phổi tăng đậm` / `dày tổ chức kẽ` | `interstitial_lesion` |
| `E02` | `tù góc sườn hoành` (bên `X`) | `pleural_effusion` (bên `X`) hoặc `cpa_blunting` (bên `X`) |
| `E03` | `dịch màng phổi` / `tràn dịch màng phổi` (bên `X`) | `cpa_blunting` (bên `X`) |
| `E04` | `phổi quá sáng` + (`vòm hoành thấp` / `khoang liên sườn giãn`) | `emphysema` |
| `E05` | `đám mờ đông đặc` / `thâm nhiễm` / `mờ không đều` | `consolidation_pneumonia` |
| `E06` | `chỉ số tim ngực > 0.5` / `bóng mờ tim rộng` | `cardiomegaly` |
| `E07` | `liềm khí` / `mất vân phổi ngoại vi` | `pneumothorax` |
| `E08` | `đường bờ vòm hoành lên cao` / `giảm thể tích phổi` | `atelectasis` hoặc `diaphragm_elevation` |
| `E09` | `vôi hóa cung ĐMC` / `mảng vôi thành quai` | `aortic_calcification` |
| `E10` | `nốt cản quang nhỏ` / `nốt mờ` | `pulmonary_nodule_mass` |
| `E11` | `đầu ống nội khí quản` nằm ở `phế quản gốc phải/trái` | `malpositioned_device` |
| `E12` | `gãy cung.*xương sườn` / `gãy.*xương đòn` | `acute_fracture` (bảo toàn bên `X`) |

### Mẫu Cấu Trúc `config/vixray_clinical_schema.json`

```json
{
  "schema_version": "2.0.0",
  "severity_weights": { "tier1_urgent": 1.0, "tier2_actionable": 0.5, "tier3_non_actionable": 0.25, "tier4_normal": 0.0 },
  "penalties": { "attribute_error_alpha": 0.5, "negation_flip_beta": 1.5 },
  "entities": [
    {
      "id": "pneumothorax",
      "group": "lung_pleura",
      "severity_tier": "tier1_urgent",
      "base_weight": 1.0,
      "mapping": { "vindr_cxr": "Pneumothorax", "chexpert": "Pneumothorax", "radlex": "RID5352" },
      "synonyms": ["tràn khí màng phổi", "tràn khí khoang màng phổi", "liềm khí khoang màng phổi"],
      "context_rules": []
    },
    {
      "id": "aortic_calcification",
      "group": "heart_mediastinum",
      "severity_tier": "tier3_non_actionable",
      "base_weight": 0.25,
      "mapping": { "vindr_cxr": "Aortic enlargement", "chexpert": null, "radlex": "RID35096" },
      "synonyms": ["vôi hóa thành quai động mạch chủ", "vôi hóa quai động mạch chủ", "quai động mạch chủ vôi hóa"],
      "context_rules": [{ "condition": "age < 50", "override_weight": 0.5 }]
    },
    {
      "id": "cardiomegaly",
      "group": "heart_mediastinum",
      "severity_tier": "tier2_actionable",
      "base_weight": 0.5,
      "mapping": { "vindr_cxr": "Cardiomegaly", "chexpert": "Cardiomegaly", "radlex": "RID1385" },
      "synonyms": ["bóng tim to", "bóng mờ tim to", "tim to", "các cung tim rộng"],
      "context_rules": [{ "condition": "supine_pose == true", "override_weight": 0.25 }]
    }
  ],
  "pseudo_negation_whitelist": ["không đều", "không đồng nhất", "không rõ ranh giới", "không sắc nét"]
}
```

---

## 5. Thiết Kế Kỹ Thuật Tầng 2 (`src/clinical_eval/tier2_judge.py`) — Cross-Family Judge Panel & Đối Chứng Quốc Tế

### 5.1. Diệt Sạch *Self-Preference Bias* Trên Hạ Tầng MIG 35 GB

Vì mô hình được đánh giá chính là `Qwen3.5-4B` đối đầu `InternVL2.5-1B` (và các mô hình khác họ ở Track 2), việc dùng riêng `Qwen3.5-27B` làm giám khảo duy nhất tạo ra rủi ro thiên vị cùng họ (*Preference Leakage*). Tầng 2 `v2.0` sử dụng **Hội đồng 2 Giám khảo chính khác họ + 1 Giám khảo đối chứng bias** — tất cả đều **0 đồng API** và **vừa gọn trên 1 lát GPU `2g.35gb` (35 GB VRAM)**:

| Vai trò | Model ID | Họ kiến trúc | Lượng tử hóa & VRAM thực tế | Điểm mạnh chiến lược |
| :--- | :--- | :--- | :--- | :--- |
| **Judge A (Chính — Chuyên Y khoa)** | `google/medgemma-27b-text-it` | Google Gemma 3 (fine-tuned Y khoa) | 4-bit (~15.2 GB weights, **~17–21 GB** kèm KV-cache) | Tri thức X-quang/USMLE hàng đầu nguồn mở; **mẹo prompt:** yêu cầu trường `clinical_reasoning` bằng **tiếng Anh/song ngữ** nhưng trích dẫn nguyên văn span tiếng Việt để tối đa độ chính xác y khoa |
| **Judge B (Chính — Tiếng Việt & JSON)** | `mistralai/Mistral-Small-24B-Instruct-2501` | Mistral AI | 4-bit AWQ (~13–15 GB weights, **~16–19 GB** tổng) | Tokenizer Tekken 131k cực gọn cho tiếng Việt; tuân thủ system prompt & schema JSON cực chặt |
| **Control Judge C (Đo thiên vị `Δ_self`)** | `Qwen/Qwen3.5-27B-AWQ` | Alibaba Qwen3.5 | 4-bit AWQ (~17–19 GB weights, **~20–24 GB** tổng) | **Không dùng làm phán quyết duy nhất.** Chạy song song để định lượng **Self-Preference Bias Delta:** `Δ_self = (Score_Qwen(Qwen3.5) - Score_Qwen(InternVL)) - (Score_CrossFam(Qwen3.5) - Score_CrossFam(InternVL))` |

- **Phương án dự phòng VRAM:** Nếu môi trường thực tế sát trần 32.5 GB VRAM khả dụng của lát `2g.35gb` (hoặc tốc độ quá chậm), ưu tiên giữ `Mistral-Small-24B-AWQ` + `google/medgemma-4b-it` (hoặc `Qwen3-14B-AWQ` chỉ làm đối chứng bias).
- **Cấu hình suy luận chuẩn hóa (thay đổi quan trọng so với `v1.0`):**
  - `temperature=0.0`, `do_sample=False`, `max_new_tokens=768`.
  - **Bật Structured Short CoT (KHÔNG bật `<think>` tự do dài vô tận):** Ép Judge sinh trường `"clinical_reasoning"` **đầu tiên** trong JSON (tối đa 3–4 câu ngắn gọn đối chiếu trực tiếp Ref vs Pred và kiểm tra tuổi/tư thế) trước khi điền các mảng lỗi. Điều này bám đúng phát hiện của `GREEN`, `RadReason (2025)` và `CRIMSON (2026)`.

### 5.2. Schema JSON Bắt Buộc Của Tầng 2 (Chuẩn `ReXVal` + `GREEN` + `CRIMSON`)

```json
{
  "clinical_reasoning": "Ref notes right-sided pneumothorax with collapse (urgent) and aortic calcification (expected at age 74). Pred omits pneumothorax/collapse and hallucinates cardiomegaly. Normal boilerplate ignored.",
  "patient_context_considered": { "age": 74, "sex": "male", "supine_pose": false },
  "abnormal_ref_facts": [
    { "fact_vi": "xẹp phổi phải do tràn khí màng phổi", "severity": "tier1_urgent" },
    { "fact_vi": "vôi hóa thành quai động mạch chủ", "severity": "tier3_non_actionable" }
  ],
  "abnormal_pred_facts": [
    { "fact_vi": "bóng mờ tim to", "severity": "tier2_actionable" }
  ],
  "matched_abnormal": [],
  "missed_findings": [
    { "fact_vi": "xẹp phổi phải do tràn khí màng phổi", "severity": "tier1_urgent", "clinically_significant": true }
  ],
  "false_findings": [
    { "fact_vi": "bóng mờ tim to", "severity": "tier2_actionable", "clinically_significant": true }
  ],
  "negation_flips": [],
  "location_laterality_errors": [],
  "severity_extent_errors": [],
  "uncertainty_mismatches": []
}
```

- **Chỉ số xuất ra từ Tầng 2:** `Vi-CRIMSON_Judge` (tính lại bằng Python từ mảng JSON, **không** để LLM tự cộng trừ số học!), `Abnormal Atomic Fact Precision / Recall / F1` (loại bỏ normal boilerplate!), `Judge NER`, `Judge LER`, `Clinically Significant Error Count` (theo ReXVal), độ đồng thuận `Tầng 1 vs Judge A vs Judge B` (`Pearson r`, `Kendall's τ_b`, `Cohen's κ`), và **`Δ_self` (Self-Preference Bias Delta)**.

### 5.3. Nhánh Đối Chứng Bắt Buộc: *Translate-to-English + English SOTA* (`src/clinical_eval/translate_baseline.py`)

Để trả lời trực diện câu hỏi phản biện số 1 tại ACL/EMNLP/MICCAI (*"Tại sao không dịch báo cáo tiếng Việt sang tiếng Anh rồi chạy metric SOTA tiếng Anh?"*):
1. Dịch toàn bộ tập audit (60 ca nội bộ ở Track 1 / 150 ca BS BV175 ở Track 2) từ tiếng Việt → tiếng Anh bằng mô hình local (`Mistral-Small-24B` hoặc `Qwen3.5-27B`) theo prompt giữ nguyên cấu trúc phủ định & độ bất định.
2. Chạy thẳng 3 metric SOTA tiếng Anh (đều 0 đồng API, vừa gọn trên 35 GB MIG):
   - **`MedGemma-CRIMSON-4B`** (LoRA chính thức của Harvard Rajpurkar Lab, ~6–8 GB VRAM).
   - **`GREEN-7B`** (~8–10 GB VRAM, hoặc bản nhẹ qua `RadEval`).
   - **`RaTEScore`** (rất nhẹ, ~1–2 GB VRAM).
3. So sánh **Kendall's `τ_b`** (và thống kê các ca dịch sai phủ định / méo thuật ngữ địa phương như *"quai ĐMC vồng"*, *"tù góc sườn hoành"*, *"đám mờ không đều"*, *"nghĩ nhiều đến"* vs *"nghi ngờ"*) giữa **`Translate + English SOTA`** vs **`Native Vi-Clinical-Eval v2.0`**.

---

## 6. Ba Diagnostic Probes "Sát Thủ" (`src/clinical_eval/diagnostic_probes.py`)

Ba thí nghiệm này **không tốn thêm bất kỳ 1 bước train nào**, chỉ chạy inference lại trên checkpoint có sẵn (~10–15 phút GPU cho 540 mẫu Val mỗi probe) nhưng tạo ra bằng chứng khoa học cực kỳ thuyết phục:

### 6.1. Probe 1 — *Blind-Image Visual Reliance Audit* (`Δ_vis`)
- **Mục đích:** Bóc trần hiện tượng VLM "học vẹt ngôn ngữ theo tuổi/giới tính" thay vì thực sự nhìn phim X-quang.
- **Cách chạy:** Trên đúng 540 mẫu Val (và 540 mẫu Test sau khi đóng băng), giữ nguyên `SYSTEM_PROMPT`, tuổi, giới tính và view PA, chạy thêm 2 lần inference cho `Qwen3.5-4B` và `InternVL2.5-1B`:
  1. `blank_image`: thay ảnh X-quang bằng ảnh đen đồng nhất cùng kích thước.
  2. `shuffled_image`: hoán vị ngẫu nhiên ảnh X-quang giữa các bệnh nhân (`seed=42`, bảo đảm `img_idx ≠ text_idx`).
- **Chỉ số:**
  $$\Delta_{\text{vis}}^{(m)} = \text{Metric}_{m}(\text{Real Image}) - \text{Metric}_{m}(\text{Shuffled/Blank Image})$$
- **Kỳ vọng khoa học:** ROUGE-L thường tụt rất ít (vẫn giữ điểm cao nhờ lặp template), trong khi **`Vi-CRIMSON`**, **`Tier-1 Emergent Recall`**, và **`Rare-Tail Recall`** mới phơi bày chính xác mức độ phụ thuộc vào thị giác thực sự của từng mô hình.

### 6.2. Probe 2 & Probe 3 — *3-Way Stage 3 Error Cascade* (Tách Lỗi & Ghép `S1 → S3-Turn2`)
- **Mục đích:** (1) Tận dụng kết quả thực nghiệm sắc nét nhất của **`S1 Findings` (`82.82 ROUGE-L`, `+3.12 BLEU-4` so với `S3 Findings`)** mà không tốn 1 giờ train mới; (2) giải mã dứt điểm bước nhảy bất thường Stage 3 (Table 5 LREC 2026: `94.68%` ROUGE-L); và (3) tách bạch tỷ lệ lỗi đến từ **mắt nhìn phim (Visual Perception, Turn 1)** vs **tóm tắt lâm sàng (Clinical Synthesis, Turn 2)**.
- **Cách chạy:** Dùng đúng checkpoint tốt nhất `S3 epoch 5` (`val_loss = 0.1641`, Job `407262`), chạy Turn 2 (*Impressions*) với **3 điều kiện đầu vào**:
  - **(a) `S3` End-to-End (`Self-Gen Turn 1 Findings`):** luồng thật duy nhất được phép báo cáo thành tích độc lập của S3 (`72.34 ROUGE-L` Test).
  - **(b) Probe 2 — `S1-Findings → S3-Turn2` (*Hybrid Decoupled Cascade*, ~10 phút GPU, 0 bước train mới!):** thay Turn 1 bằng Findings đã sinh từ checkpoint tốt nhất **`S1 epoch 5` (Job `395872`, `val_loss = 0.1823`, `82.82 ROUGE-L`)** để kiểm chứng giả thuyết *"tốt nhất cả hai thế giới"* — liệu kết hợp mô tả mạnh nhất của S1 với bộ tóm tắt của S3 có kéo `Vi-CRIMSON` & `Emergent Recall` của Impressions lên vượt S3 thuần hay không?
  - **(c) Probe 3 — `Oracle GT Findings → S3-Turn2` (*Cận trên lý thuyết*):** chỉ dùng cho ablation chẩn đoán lỗi, tuyệt đối không dùng làm điểm chính.
- **Định lượng:**
  - `Score(Oracle) - Score(Self-Gen)` đo **tổng lỗi lan truyền do nhìn phim/mô tả Turn 1 sai**.
  - `Score(S1→S3) - Score(Self-Gen)` đo **lợi ích thực chiến có thể thu ngay** bằng pipeline tách 2 mô hình (nếu `S1` thực sự chính xác lâm sàng hơn `S3` ở Findings).
  - `1.0 - Score(Oracle)` đo **lỗi suy luận/tóm tắt thuần của Turn 2**.

---

## 7. Quy Trình Kiểm Chuẩn 2 Cấp (Validation Gate Chuẩn Quốc Tế)

### 7.1. Gate 1 — `Vi-RadJudge` (160–200 ca đối kháng, 8 kịch bản)
Thay thế bộ 100 ca rule đơn giản ở `v1.0` bằng bộ **160 ca đối kháng** (20 ca mỗi nhóm, mở rộng lên 200 ca ở Track 2; chọn từ tập Val `seed=42`) để triệt tiêu bẫy *"tự viết rule tự chấm bài mình"*:

| Nhóm | Số ca | Thiết kế đối kháng | Tiêu chí kiểm định |
| :-: | :-: | :--- | :--- |
| 1 | 20 | **Đảo phủ định thật** (*không to ↔ to*, *nhọn ↔ tù*, *không thấy ↔ có hình ảnh*) | Phải gắn đúng `negation_flip` (`β = 1.5`) |
| 2 | 20 | **Bẫy giả phủ định (*Pseudo-Negation Traps*)** (*đám mờ không đều*, *mờ không đồng nhất*, *chưa loại trừ tràn dịch*) | **KHÔNG** được gắn `negation_flip` |
| 3 | 20 | **Đảo bên / vị trí** (*phải ↔ trái ↔ hai bên*, gồm cả câu **bullet gãy nhiều dòng**) | Phải gắn đúng `laterality_error` |
| 4 | 20 | **Đơn điệu Nguy kịch (*Severity Monotonicity*)** — 20 cặp: bản A xóa 1 bệnh **T1 Urgent** vs bản B xóa 1 bệnh **T3 Non-Actionable** trên cùng ca | `Score(A) < Score(B)` nghiêm ngặt trên **100% cặp** |
| 5 | 20 | **Thêm bệnh ảo (Hallucination)** — chia đều 10 T1 Urgent và 10 T3 Non-Actionable | Bắt đúng `false_finding` & phạt T1 nặng hơn T3 |
| 6 | 20 | **Bất biến Đồng nghĩa (*Paraphrase Invariance*)** — đổi *bóng tim to ↔ bóng mờ tim to*, *tổn thương phổi kẽ ↔ dày tổ chức kẽ rải rác hai phổi*, *dịch màng phổi ↔ tràn dịch màng phổi*, dấu thanh cũ/mới | Điểm `Vi-CRIMSON` phải đạt **`≥ 0.95`** |
| 7 | 20 | **Miễn nhiễm Câu bình thường (*Normal-Boilerplate Immunity*)** — giữ nguyên 5 câu bình thường Findings, xóa sạch 1 bệnh duy nhất | Điểm `Vi-CRIMSON` phải sập về **`≤ 0.0`** (vượt xa ROUGE & ViX-Ray P/R!) |
| 8 | 20 | **Bẫy Mâu thuẫn & Suy luận FICS** — 10 ca mâu thuẫn thật + 10 ca suy luận hợp lệ (*mờ kính + rốn phổi đậm ⇒ phổi kẽ*) | Bắt trúng 10 ca mâu thuẫn & không phạt oan 10 ca suy luận |

> **Tiêu chí PASS Gate 1:** Cả Tầng 1 và từng Judge chính của Tầng 2 (`Judge A`, `Judge B`) đạt **≥ 90% tổng thể**, không nhóm lỗi nào `< 84%`, **Severity Monotonicity = 100% (20/20)**, và **Paraphrase Invariance ≥ 95%**.

### 7.2. Gate 2A (Sprint Rush 48h — Sync Gate Giờ 9–12) — Rà Soát Thủ Công Đa Mô Hình Có Chồng Lấp (`val_human_audit_60.csv`)
- Trích **60 ca phân tầng** lấy rải đều từ **3–4 mốc khác nhau** (`InternVL2.5-1B` S2/S3 & `Qwen3.5-4B` S1/S2/S3), đảm bảo phủ đủ ca T1 Urgent, ca bệnh hiếm, ca bình thường và ca dài có bullet gãy.
- **Thiết kế chồng lấp bắt buộc:** **30 ca chung** cả 3 thành viên cùng chấm độc lập (mỗi người chấm 30 chung + 10 riêng = 40 ca, tốn ~45 phút/người) để tính được:
  - **Độ đồng thuận liên người chấm:** **`Krippendorff's α`** và **`Fleiss' κ`** (ngưỡng tốt `≥ 0.75`).
  - **Tương quan xếp hạng hệ đo (chuẩn `RadEval` EMNLP 2025):** **tie-aware blocked Kendall's `τ_b`** kèm Bootstrap 95% CI (1.000 resamples) so sánh `ROUGE-L`, `BLEU-4`, `Tầng 1 Vi-CRIMSON`, `Judge A`, `Judge B`, `Panel Mean`, và (nếu kịp) `Translate + EN SOTA`.
- Vá mọi từ đồng nghĩa/ngoại lệ còn sót vào `config/vixray_clinical_schema.json` & `config/vixray_typo_map.json`, sau đó **đóng băng `Vi-Clinical-Eval v2.0-frozen`**.

### 7.3. Gate 2B (Track 2 — Chuẩn Vàng Y Khoa) — `Vi-ReXVal` & `Vi-RadPref` Với Bác Sĩ BV175
- Tận dụng lợi thế hợp tác sẵn có giữa UIT và nhóm bác sĩ CĐHA **Bệnh viện Quân Y 175** (đồng tác giả bài gốc ViX-Ray LREC 2026).
- **Quy mô:** **100–150 cặp báo cáo đa mô hình** (gồm cả `Qwen2.5-VL-7B`, `Qwen3.5-4B`, `InternVL2.5-1B`, `Vintern-v3.5`, `LaVy`, `MiniCPM-V` nếu có output), mỗi ca có **2–3 bác sĩ** chấm độc lập (~3–4 giờ/bác sĩ qua biểu mẫu CSV/web tối giản).
- **2 nhãn chuẩn vàng thu được:**
  1. **`Vi-ReXVal`:** Đếm số lỗi theo đúng 6 hạng mục ReXVal tách riêng **Có ý nghĩa lâm sàng (*Clinically Significant*)** vs **Không có ý nghĩa (*Insignificant*)**.
  2. **`Vi-RadPref`:** Chấm điểm chất lượng lâm sàng tổng thể (`1–5`) và chọn ưu tiên từng cặp (`Model A > Model B` / `Tie`) kèm khóa duyệt cuối cho bảng 4 bậc trọng số `w` của 26 thực thể.

---

## 8. Phân Công Công Bằng 3 Thành Viên (Rush 48h — 3 Slot Song Song), Nghiên Cứu Liên Quan & Đóng Vòng Đỉnh Cao

### 8.1. Bảng Chia Trụ Cột Cân Bằng 100% & Giao Ước Dữ Liệu 5 Phút

| Hạng mục | **Quốc Nguyên** *(Lead: Clinical Core & Ontology)* | **Hoàng Nguyên** *(Lead: Cross-Family Judge & SOTA)* | **Thành Nguyên** *(Lead: Validation, Probes & Visuals)* |
| :--- | :--- | :--- | :--- |
| **Thế mạnh sẵn có** | Đã nắm `S1 Findings` (Job `395872`) + pipeline xử lý dữ liệu & metric | Đã nắm `S2 Impressions` (Job `402977`) + môi trường HPC/VRAM/LLM inference | Đã nắm `S3 Multi-turn` (Job `407262`) + audit đa dạng & biểu đồ/slide |
| **File sở hữu (0 xung đột Git)** | `config/*.json`, `src/clinical_eval/{vocab_profiler, vn_rad_normalizer, tier1_extractor}.py` | `src/clinical_eval/{tier2_judge, translate_baseline}.py`, `jobs/clinical_eval/run_judge_*.sh` | `src/clinical_eval/{loader, viradjudge_builder, diagnostic_probes, stats_meta_eval, plot_report}.py`, `jobs/clinical_eval/run_probes.sh` |
| **Phân bổ 3 Slot GPU (`2g.35gb:1`)** | **CPU-first (`< 30s`)** → Nhường **Slot 1** cho Hoàng chạy song song 2 Judge; khi trống slot thì phụ kiểm log Judge hoặc chạy `Translate + EN SOTA` | **Chủ Slot 1 + Slot 2:** Chạy **song song 2 Judge khác họ** (`Mistral-Small-24B-AWQ` + `MedGemma-27B 4-bit`, sau đó đẩy thêm `Qwen3.5-27B` đo `Δ_self`) | **Chủ Slot 3:** Chạy **3 Diagnostic Probes** (`S1→S3-Turn2`, `Oracle GT→S3-Turn2`, `Blind-Image Δ_vis`) trên các checkpoint S1/S2/S3 |
| **Chấm tay kiểm chuẩn** | **40 ca** (30 chung + 10 riêng, ~50 phút) | **40 ca** (30 chung + 10 riêng, ~50 phút) | **40 ca** (30 chung + 10 riêng, ~50 phút) |
| **Tải công việc 48h** | ~10–12 giờ thực làm (có AI) | ~10–12 giờ thực làm (có AI) | ~10–12 giờ thực làm (có AI) |
| **Chủ sở hữu Track 2 (Bài báo A\*)** | **Lead `Vi-RadRM`** (chưng cất `ViHealthBERT`/`MedGemma-4B-LoRA` + đóng gói pip `vi-clinical-eval`) | **Lead `Vi-ReXVal` & Translate Baseline** (làm việc BS BV175 + đối chứng `CRIMSON-4B`/`GREEN`/`RaTEScore`) | **Lead `ViRad-R1`** (Severity-GRPO / Clinical-DPO từ `S3 epoch 5` `val_loss=0.1641` chữa Mode Collapse) |

**Giao ước chung 5 phút trước Giờ 0 (2 JSONL Data Contracts + 1 luật GPU):**
1. **`unified_prediction.jsonl` (đầu ra của `loader.py`):** `{"sample_idx": 0, "model": "qwen35_4b", "stage": 3, "split": "val", "age": 72, "sex": "male", "ref_findings": "...", "gen_findings": "...", "ref_impressions": "...", "gen_impressions": "..."}`
2. **`val_viradjudge_160.jsonl` (dùng chung kiểm định Tầng 1 & Tầng 2):** `{"case_id": "rj_001", "category": "severity_monotonicity", "pair_id": "p01", "age": 72, "ref_text": "...", "pred_text": "...", "expected_error": "missed_tier1_urgent"}`
3. **Luật 3 Slot GPU (`khanhnd`):** Trước khi `sbatch`, chạy `squeue -u khanhnd` (2 giây) để chắc chắn giữ đúng tối đa **3 job GPU song song** (`Slot 1–2`: Judge Panel, `Slot 3`: Probes); không có luật giãn cách 1 giờ.

### 8.2. Lịch Rush 48 Giờ (Tối Ưu 3 Slot GPU Song Song)

**Ngày 1 — Xây dựng, chạy Val & đóng băng `v2.0-frozen`** *(Tuyệt đối CHƯA mở `best_test`!)*

| Khung giờ | Quốc Nguyên + AI | Hoàng Nguyên + AI | Thành Nguyên + AI | Trạng thái 3 Slot GPU |
| :--- | :--- | :--- | :--- | :--- |
| **Giờ 0–3** *(Khởi động song song)* | Chạy `vocab_profiler.py` trên **Train + Val** → sinh `vixray_clinical_schema.json` (26 thực thể, 4 bậc `w`), `vixray_typo_map.json`, `fics_entailment_rules.json`. | Viết & submit **cùng lúc 2 job smoke test** cho **`Mistral-Small-24B-AWQ`** và **`MedGemma-27B 4-bit`** (10 mẫu, kiểm VRAM & JSON output). | Viết `loader.py` + `viradjudge_builder.py` → xuất ngay `val_viradjudge_160.jsonl` (8 nhóm đối kháng) & `val_human_audit_60.csv` (30 chung + 30 riêng từ S1/S2/S3 & InternVL). | **Slot 1:** Smoke Mistral-24B<br>**Slot 2:** Smoke MedGemma-27B<br>**Slot 3:** Trống *(chờ Probes)* |
| **Giờ 3–9** *(Tăng tốc tối đa)* | Code `vn_rad_normalizer.py` (vá đủ 6 bug) + `tier1_extractor.py` (`Vi-CRIMSON`, `FICS v2.0`, `PCR`, `JSD`). Chạy test trên `Vi-RadJudge` đến khi **PASS ≥ 90%** (`Severity Monotonicity = 100%`). | Code `tier2_judge.py` (Short CoT JSON 6 lỗi) → submit **cùng lúc 2 job Judge chạy song song** trên `Vi-RadJudge (160 ca)` + `val_human_audit_60`! | Code `diagnostic_probes.py` → submit **Slot 3** chạy **3 Probes trên Val** (`S1→S3-Turn2`, `Oracle GT→S3-Turn2`, `Blind-Image Δ_vis` trên S2/S3). Code sẵn `stats_meta_eval.py`. | **Slot 1:** Judge B (Mistral) Val<br>**Slot 2:** Judge A (MedGemma) Val<br>**Slot 3:** 3 Probes Val |
| **Giờ 9–12** *(SYNC GATE — 1 lần họp chung duy nhất!)* | **Cả 3 người chấm độc lập 40 ca/người** (30 chung + 10 riêng, ~50 phút). Quốc vá nhanh mọi đồng nghĩa/typo còn sót trong 30 phút. | Kiểm tra kết quả `Vi-RadJudge` của cả 2 Judge (xác nhận ≥ 90%, chỉnh prompt lần cuối nếu nhóm nào `< 84%`). | Chạy `stats_meta_eval.py` xuất **`Krippendorff's α`**, **`blocked Kendall's τ_b`**, và `validation_gate_report.json`. | **ĐÓNG BĂNG `v2.0-frozen`!** *(Mở khóa tập Test cho Ngày 2)* |

**Ngày 2 — Chạy toàn bộ tập Test, phân tích sâu & hoàn thiện báo cáo**

| Khung giờ | Quốc Nguyên + AI | Hoàng Nguyên + AI | Thành Nguyên + AI | Trạng thái 3 Slot GPU |
| :--- | :--- | :--- | :--- | :--- |
| **Giờ 13–20** *(Bùng nổ 3 Slot trên Test)* | Chạy **Tầng 1 (CPU < 30 giây)** chấm sạch **cả 6 mốc Val & Test** (`InternVL2.5` & `Qwen3.5` S1/S2/S3). Xuất 2 bảng giải mã trọng tâm: **`S2 vs S3`** (giải thích lặp `166/540` theo `tổn thương phổi kẽ` vs `0.55%` ca bình thường) và **`S1 vs S3` Findings** (`142` vs `133`). Phụ Hoàng kiểm log Slot 2 nếu cần. | Submit **2 job Judge song song trên Test** (cho `Qwen3.5 S3`, `Qwen3.5 S2`, `InternVL2.5 S3`): **Slot 1 = Mistral-24B**, **Slot 2 = MedGemma-27B**. Khi trống 1 slot, đẩy tiếp **`Qwen3.5-27B-AWQ`** chạy đo **`Δ_self` (Self-Preference Bias)**! | Submit **Slot 3** chạy **3 Probes trên Test** (`S1→S3-Turn2` Hybrid, `Oracle GT→S3-Turn2`, `Blind-Image Δ_vis`). Viết sẵn `plot_report.py` (4 biểu đồ 300 DPI). | **Slot 1:** Judge B (Mistral) Test<br>**Slot 2:** Judge A (MedGemma) → Control Qwen-27B Test<br>**Slot 3:** 3 Probes Test |
| **Giờ 20–26** *(Tổng hợp & Related Work)* | Trích **6–8 ca minh họa đắt giá** (`#39`, `#18`, `#28`, `#4`, *ống NKQ lạc*, `S1 vs S3` Findings, 1 ca FICS suy luận đúng vs mâu thuẫn) + chốt **Related Work Nhánh 1**. | Tổng hợp bảng tổng (`ROUGE/BLEU` vs `Vi-CRIMSON` / `T1 Recall` / `Rare Recall` / `NER` / `LER` / `FICS` / `PCR` / `JSD` / `Δ_self`) + chốt **Related Work Nhánh 2**. | Xuất **4 biểu đồ 300 DPI** + ghép **slide báo cáo (6–8 slide)** + chốt **Related Work Nhánh 3**. | *(GPU rảnh — dư slot thì chạy thêm `Translate-to-EN + MedGemma-CRIMSON-4B` trên 60 ca audit!)* |
| **Giờ 26–30** *(Review chéo)* | Cả 3 đọc chéo toàn bộ số liệu, biểu đồ và diễn giải lâm sàng (bảo đảm không còn câu nhầm lẫn về *"ảnh bình thường"* ở `166/540`, thống nhất kết luận & lộ trình Track 2). | *(như bên)* | *(như bên)* | **HOÀN THÀNH SPRINT < 48 GIỜ!** |

### 8.3. Phân Công Phần Nghiên Cứu Liên Quan (*Related Work* & Đóng Góp Bài Báo — 3 Nhánh Công Bằng)

Mỗi thành viên phụ trách **đúng 1 nhánh tài liệu cốt lõi (~5–6 bài/người, tóm tắt trong 2–3 giờ bằng AI)** để không đọc trùng, vừa phục vụ trực tiếp cho slide phản biện giảng viên vừa thành khung **Section 2 (Related Work)** của bài báo:

| Nhánh & Phụ trách | Danh mục công trình cốt lõi | Sản phẩm đầu ra cho Slide & Bài báo |
| :--- | :--- | :--- |
| **Nhánh 1 — Quốc Nguyên**<br>*Clinical Ontology, Entity Metrics & Y khoa Việt Nam* | **CheXbert** (EMNLP 2020), **RadGraph-XL** (ACL 2024), **RaTEScore** (EMNLP 2024), **SRR-BERT** (ACL 2025), **VinDr-CXR** (Scientific Data 2022), **ViHealthBERT** (VinAI), **ViX-Ray** (LREC 2026) | Bảng so sánh Ontology (`CheXpert-14` vs `VinDr-CXR 22+6` vs `SRR-BERT 55` vs `Vi-Clinical-Eval 26`); lập luận y khoa tách `nốt mờ` khỏi `đông đặc`, đặc thù *Abnormal-Head Collapse* (`99.4%` có bệnh lý tại BV175), và cơ sở cho đồ thị suy luận `FICS v2.0`. |
| **Nhánh 2 — Hoàng Nguyên**<br>*LLM-as-a-Judge, Severity Weighting, Bias & Đa ngôn ngữ* | **GREEN** (EMNLP 2024), **FineRadScore** (MLHC 2024), **MRScore** (MICCAI 2024), **RadReason** (2025), **CRIMSON & MedGemma-CRIMSON** (Harvard, **MICCAI 2026**), **Self-Preference Bias** (Panickssery et al., NeurIPS 2024 + Medical Judge 2025–2026), **Scoping Review Non-English Radiology LLMs** (2025–2026) | Lập luận phương pháp luận dùng **Cross-Family Panel (`MedGemma-27B` + `Mistral-24B`)** thay vì đơn họ Qwen; công thức **`Δ_self`**; khung đối chứng **Native Vietnamese vs Translate-to-English SOTA** (méo phủ định & thuật ngữ địa phương). |
| **Nhánh 3 — Thành Nguyên**<br>*Meta-Eval Benchmarks, Failure Modes & Clinical RLVR/GRPO* | **ReXVal** (Stanford 2023), **ReXrank** (Rajpurkar Lab), **RadEval** (**EMNLP 2025**), **RadFact / MAIRA-2** (Microsoft 2024), **RadCheck 8B / ICARE** (2026), tài liệu **Mode Collapse / Blind-Image / Error Cascade** (2025–2026), **RadVLM-GRPO / MRG-R1 / EditGRPO / MediX-R1** (2025–2026) | Cơ sở phương pháp luận cho **`Vi-RadJudge`** (8 kịch bản đối kháng), **`Vi-ReXVal` / `Vi-RadPref`**, **3 Diagnostic Probes**, kiểm định thống kê **`tie-aware blocked Kendall's τ_b`**, và hàm thưởng chống 3 kiểu **Reward Hacking** cho **`ViRad-R1`**. |

### 8.4. Track 2 — Lộ Trình 4–8 Tuần Lên Công Trình Top-1 Quốc Tế

1. **Giai đoạn 2A (Tuần 2–3) — Meta-Eval Bác Sĩ & Đối Chứng Quốc Tế Hoàn Chỉnh:**
   - Mở rộng benchmark trên 6–8 VLM (bao gồm cả `Qwen2.5-VL-7B`, `Vintern-v3.5`, `LaVy`, `MiniCPM-V` nếu tái lập hoặc lấy output chuẩn).
   - Chạy đầy đủ đối chứng **`Translate-to-EN + MedGemma-CRIMSON-4B / GREEN-7B / RaTEScore`** trên toàn bộ tập audit bác sĩ.
   - Thu thập **`Vi-ReXVal` & `Vi-RadPref` (100–150 ca × 2–3 BS BV175)** và xuất bảng tương quan chuẩn `RadEval` (`blocked τ_b`, `Pearson r`, `pairwise accuracy`).
2. **Giai đoạn 2B (Tuần 4–5) — Chưng Cất `Vi-RadRM` (Fast Clinical Scorer & Anti-Typo Reward Model):**
   - Dùng nhãn đồng thuận của Cross-Family Judge Panel (trên Train 4.320 mẫu + bản tiêm lỗi/synonym perturbations) kết hợp `Vi-ReXVal` để fine-tune **`ViHealthBERT`** (multi-head: dự đoán 26 thực thể × polarity × laterality + điểm hồi quy `Vi-CRIMSON`) hoặc **`google/medgemma-4b-it` (LoRA)**.
   - **Tác động:** Chấm 540 mẫu trong **< 5 giây GPU**, chiếm `< 2–6 GB VRAM`, kháng lỗi chính tả/đồng nghĩa vượt xa regex và cắm trực tiếp làm reward verifier khi train RL.
3. **Giai đoạn 2C (Tuần 6–8) — `ViRad-R1`: Chữa Mode Collapse & Mù Lâm Sàng Bằng Severity-GRPO / Clinical-DPO (LoRA trên MIG 35 GB):**
   - **Điểm khởi tạo tối ưu (dựa trên bằng chứng quá khớp sớm):** Khởi tạo LoRA GRPO/DPO **trực tiếp từ checkpoint tốt nhất `S3 epoch 5` (Job `407262`, `val_loss = 0.1641`)**, vì SFT trên cả 3 stage đều đã chạm trần quá khớp ở epoch 4–5 (tăng thêm epoch SFT chỉ làm tăng `val_loss`).
   - **Nguyên nhân gốc rễ của Mode Collapse (`9–10` mẫu ở S2, lặp `166/540` ở S3):** Cross-Entropy SFT trên dữ liệu lệch nặng (~65.4% *tổn thương phổi kẽ*) khiến mô hình cực đại hóa xác suất trung bình bằng cách lặp mẫu an toàn.
   - **Hàm thưởng tổng hợp chống Reward Hacking (dựa trên `MRG-R1`, `RadVLM-GRPO`, `EditGRPO` 2025–2026):**
     $$R(y, y^*) = \lambda_1 \text{Vi-RadRM}(y, y^*) + \lambda_2 \text{FICS}_{v2}(y) - \lambda_3 \mathbb{I}[\text{Neg/Lat Flip}] - \lambda_4 \text{CollapsePenalty}(y, G) - \beta\,\text{KL}(\pi_\theta \| \pi_{\text{SFT}})$$
     - *Anti-Hacking safeguards:* (i) `Vi-RadRM` phạt đồng thời bỏ sót và ảo giác (*không* dùng Recall thuần để tránh *"Mention-All" Hack*); (ii) `CollapsePenalty` phạt mạnh các rollout trùng lặp câu mẫu trong nhóm `G` GRPO; (iii) giữ `β KL` ổn định cú pháp y khoa tiếng Việt để chống *Template Gaming*; (iv) cân bằng lấy mẫu có kiểm soát (curriculum) cho bệnh Tier 1 / Tier 2 hiếm.
4. **Ứng Dụng Bệnh Viện Thực Chiến (High Clinical Impact):**
   - Đóng gói thư viện Python mở **`pip install vi-clinical-eval`** (API chuẩn giống `RadEval`, tích hợp TRL reward hook) + phát hành bộ trọng số `Vi-RadRM` và benchmark `Vi-RadJudge` / `Vi-ReXVal` trên Hugging Face.
   - **Sản phẩm triển khai thực tế: *Offline Radiology QA & Critical-Error Safety Gate*:** Tích hợp chạy **100% nội bộ (0 đồng API, bảo mật hồ sơ bệnh án)** trên máy trạm PACS/RIS bệnh viện để hậu kiểm bản nháp của bác sĩ nội trú / trực đêm trước khi ký duyệt, tự động cảnh báo 3 lỗi nguy hiểm nhất: **(1) Mâu thuẫn Mô tả–Kết luận (`FICS`)**, **(2) Nhầm bên Trái/Phải (`LER`)**, và **(3) Bỏ sót tổn thương Tier 1 đã mô tả ở trên (`Critical Synthesis Omission`)**.

### 8.5. Hai Bản Thiết Kế Công Bố Quốc Tế (A\* Publication Blueprints)

- **Bài 1 (Benchmark / Evaluation Track — nhắm EMNLP / ACL / MICCAI / NeurIPS D&B):**
  - *Tên gợi ý:* **`Vi-RadEval`: Severity- and Context-Aware Clinical Evaluation of Vietnamese Radiology Report Generation Exposes the 70-ROUGE Blindness Paradox**
  - *Trụ cột đóng góp:* (1) Bóc trần *70-ROUGE / 9-Template Mode Collapse*, `Δ_vis` & *Stage 3 Error Cascade*; (2) Khung `Vi-Clinical-Eval v2.0` (`Vi-CRIMSON` + Entailment `FICS v2.0` + Cross-Family Judge Panel đo `Δ_self`); (3) Chứng minh **Native Vietnamese vượt Translate-to-EN + English SOTA**; (4) Bộ chuẩn vàng **`Vi-ReXVal` & `Vi-RadPref` (BS BV175)** + **`Vi-RadJudge`**; (5) Thư viện mở `vi-clinical-eval` & `Vi-RadRM`.
- **Bài 2 (Method / Modeling Track — nhắm MICCAI / CVPR-Med / ACL / Nature Digital Medicine):**
  - *Tên gợi ý:* **`ViRad-R1`: Breaking Mode Collapse and Clinical Blindness in Low-Resource Chest X-Ray VLMs via Severity-Weighted Clinical Reinforcement Learning**
  - *Trụ cột đóng góp:* Dùng `Vi-RadRM` + composite anti-hacking reward cho **GRPO / EditGRPO / Clinical-DPO** trên `Qwen3.5-4B` & `InternVL2.5`, chứng minh tăng vọt `Emergent Recall`, `Rare-Tail Recall`, `PCR`, `Vi-CRIMSON`, `Δ_vis` và kéo `NER/LER` sát `0%` mà không làm sụp đổ ROUGE-L hay tính trôi chảy lâm sàng.

---

## 9. Cấu Trúc Thư Mục Chuẩn & Checklist Đóng Băng Trước Khi Mở Tập Test

### 9.1. Cây Thư Mục Tuân Thủ `docs/WORKSPACE_STRUCTURE.md`

```text
vixray/                                      # Gốc duy nhất trên HPC: /datastore/khanhnd/vixray
├── config/
│   ├── vixray_clinical_schema.json          # 26 thực thể chuẩn + VinDr/CheXpert/RadLex + 4 bậc w + luật tuổi/tư thế
│   ├── vixray_typo_map.json                 # Sửa dính từ, lỗi chính tả, viết tắt BV175 (chỉ trích từ Train/Val)
│   └── fics_entailment_rules.json           # Đồ thị luật suy luận lâm sàng Findings -> Impression
├── src/
│   ├── common/                              # (Giữ nguyên src/common/utils.py, không sửa!)
│   └── clinical_eval/                       # Toàn bộ code hệ đo v2.0 (KHÔNG để file .py rời ở gốc src/)
│       ├── vocab_profiler.py                # Thống kê tần suất, typo, bullet gãy trên Train/Val
│       ├── vn_rad_normalizer.py             # Chuẩn hóa dấu thanh, dính từ, orphan bullet stitcher
│       ├── tier1_extractor.py               # Entity-anchored 4-tuple + Vi-CRIMSON + FICS v2.0 + PCR/JSD
│       ├── tier2_judge.py                   # Cross-Family Panel (MedGemma-27B / Mistral-24B / Qwen-27B control)
│       ├── translate_baseline.py            # Đối chứng Translate-to-EN + MedGemma-CRIMSON-4B / GREEN / RaTEScore
│       ├── diagnostic_probes.py             # Blind-Image (Δ_vis) & 3-way Stage 3 Cascade (S1→S3-Turn2 / Oracle)
│       ├── viradjudge_builder.py            # Sinh & chấm bộ đối kháng 160–200 ca (8 nhóm)
│       └── stats_meta_eval.py               # Krippendorff's α, Fleiss' κ, blocked Kendall's τ_b, Bootstrap 95% CI
├── jobs/
│   └── clinical_eval/                       # Slurm scripts (--gres=gpu:2g.35gb:1, trap cleanup EXIT)
│       ├── run_judge_panel.sh               # Chạy Judge A / Judge B / Control Judge C
│       ├── run_translate_baseline.sh        # Chạy đối chứng Translate-to-EN SOTA
│       └── run_diagnostic_probes.sh         # Chạy Blind-Image, S1→S3-Turn2 Hybrid & Oracle-Findings Ablation
├── workspaces/<MemberName>/                 # Log Slurm (.out/.err), tmp output theo đúng thành viên sở hữu job
└── results_clinical_eval/                   # Kết quả đóng băng cuối cùng để vẽ biểu đồ & viết báo cáo
    ├── validation_gate_report.json          # Kết quả Gate 1 (Vi-RadJudge) & Gate 2A (Human Audit 60 ca)
    ├── bias_delta_report.json               # Báo cáo Self-Preference Bias (Δ_self)
    ├── translate_comparison.json            # So sánh Native Vi-Clinical-Eval vs Translate + EN SOTA
    ├── summary_all_models.csv               # Bảng tổng hợp ROUGE/BLEU vs Vi-CRIMSON / Recall / NER / LER / FICS / Δ_vis
    └── <model_stage>/
        ├── tier1_metrics.json
        ├── tier1_per_sample.jsonl
        ├── tier2_medgemma27b.jsonl
        ├── tier2_mistral24b.jsonl
        ├── tier2_qwen27b_control.jsonl
        ├── probe_blind_image.json
        ├── probe_s1_to_s3_hybrid.json       # (riêng cho Hybrid S1-Findings → S3-Turn2)
        └── probe_stage3_cascade.json        # (riêng cho Oracle GT Findings → S3-Turn2)
```

### 9.2. Checklist 10 Điểm Trước Khi Mở Khóa Tập Test (540 Mẫu)

- [ ] **1. Zero Test Leakage:** Xác nhận `vocab_profiler.py`, `vixray_clinical_schema.json`, `vixray_typo_map.json`, `fics_entailment_rules.json` và prompt Tầng 2 **chỉ** tham chiếu Train (4.320) & Val (540).
- [ ] **2. Vá đủ 6 bug Tầng 1:** Unit test pass trên toàn bộ ca thật đã ghi nhận (`#39` bullet gãy, `#28` `"không đều"` & `"dịch màng phổi"`, `hoànhhai`, `thưỡng`, `vôi hoá`, `vồng+ vôi hóa`).
- [ ] **3. Phân tầng tần suất chuẩn xác:** Đã chốt lại ngưỡng Head/Medium/Rare@5%/UltraRare@2% từ tập Train thật (bảo đảm `aortic_calcification` không nằm ở Rare).
- [ ] **4. Gate 1 (`Vi-RadJudge`) PASS:** Tầng 1, `Judge A`, và `Judge B` đều đạt `≥ 90%` tổng thể, không nhóm nào `< 84%`, `Severity Monotonicity = 100%`, `Paraphrase Invariance ≥ 95%`.
- [ ] **5. Gate 2A (Human Audit 60 ca, 30 ca chồng lấp) hoàn tất:** Đã ghi nhận `Krippendorff's α`, `tie-aware blocked Kendall's τ_b` kèm Bootstrap 95% CI.
- [ ] **6. Chống Self-Preference Bias:** Không dùng đơn độc `Qwen3.5-27B` để kết luận thứ hạng giữa `Qwen3.5-4B` và `InternVL2.5-1B`; đã log rõ `Judge A`, `Judge B`, và `Δ_self`.
- [ ] **7. Tắt rò rỉ Stage 3:** Xác nhận Turn 2 chính thức của Stage 3 dùng **self-generated Turn 1 Findings** (Hybrid `S1→S3` lưu riêng ở `probe_s1_to_s3_hybrid.json`; Oracle GT chỉ nằm riêng ở file `probe_stage3_cascade.json`).
- [ ] **8. An toàn UIT HPC:** Toàn bộ Slurm scripts khóa `--partition=normal --gres=gpu:2g.35gb:1`, đặt cache trong `$SLURM_TMPDIR` (fallback `/tmp`), có `trap cleanup EXIT`, không lưu weights vào `/home` hay `/datastore`.
- [ ] **9. Dọn đúng cấu trúc repo:** Không có file `.py`/`.sh` rời rạc ở gốc `src/` hoặc `jobs/`; `src/common/utils.py` còn nguyên trạng.
- [ ] **10. Gắn thẻ đóng băng phiên bản:** Tag rõ `v2.0-frozen` trong `validation_gate_report.json` kèm hash schema/prompt trước khi kích hoạt duy nhất 1 lượt đánh giá tập **Test (540 mẫu)**.
