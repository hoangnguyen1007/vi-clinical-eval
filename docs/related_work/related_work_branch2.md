# Related Work — Nhánh 2: LLM-as-a-Judge, Severity Weighting, Bias & Đa Ngôn Ngữ

> Tổng hợp 7 công trình cốt lõi cho hội đồng giám khảo Tầng 2 (**Người 2**), lưu tại [references_branch2.bib](references_branch2.bib) (`7/7` entries parse sạch bằng `format_bibtex.py`; `6/6` DOI kiểm chứng live `OK` qua CrossRef / `doi.org`, mục `huang2024fineradscore` dùng URL chính thức PMLR v252 do không cấp DOI).

---

## 1. Bảng So Sánh Các Hệ Đo LLM-as-a-Judge vs `Vi-Clinical-Eval v2.0` (Tầng 2)

| Hệ đo / Nghiên cứu | Ngôn ngữ & Kiến trúc Judge | Lý giải lỗi (`Reasoning`) | Trọng số nguy kịch & Ngữ cảnh | Loại bỏ Normal Boilerplate | Kiểm soát thiên vị cùng họ (`Δ_self`) | Cách tính điểm cuối |
| :--- | :--- | :-: | :-: | :-: | :-: | :--- |
| **GREEN** (Ostmeier et al., Findings EMNLP 2024) | EN (LLM mở chuyên biệt) | Có (giải thích 6 loại lỗi) | Nhị phân/đếm significant vs insignificant, chưa có luật tuổi/tư thế | Chưa tách biệt rõ | Không | LLM đếm + công thức 0–1 |
| **FineRadScore** (Huang et al., MLHC 2024) | EN (GPT-4 / Claude-3 Opus) | Có (nhận xét chỉnh sửa theo dòng) | 4 mức độ nặng lỗi lâm sàng | Một phần qua edit tối thiểu | Không (đánh giá từng API đơn) | LLM gán nhãn + tổng hợp |
| **MRScore** (Liu et al., MICCAI 2024) | EN (LLM-based reward system) | Hạn chế (chấm reward) | Theo mức độ nghiêm trọng lỗi | Chưa đặc thù BV175 | Không | Learned reward score |
| **RadReason** (Li et al., arXiv 2025) | EN (RL/GRPO tuned LLM) | Có (rationale + 6 tiểu mục) | Trọng số động theo F1 từng nhóm lỗi khi train | Không | Không | LLM xuất 6 sub-scores |
| **CRIMSON / MedGemma-CRIMSON** (Baharoon et al., arXiv 2026) | EN (LoRA trên `MedGemma-4B-IT`) | Có (phân loại lỗi & thuộc tính) | **4 bậc `w`** + ngữ cảnh **tuổi / chỉ định** | **Có** | Không | Thang `(-1, 1]` |
| **Vi-Clinical-Eval v2.0 — Tier 2 Panel** *(đề xuất)* | **VI** (**Cross-Family**: `MedGemma-27B` 4-bit + `Mistral-Small-24B-AWQ`) | **Có** (`clinical_reasoning` 3–4 câu ngắn **trước JSON**) | **4 bậc `Vi-CRIMSON`** (`1.0 / 0.5 / 0.25 / 0.0`) + **`age < 50`** + **`supine_pose` (`AP`)** | **Có** (cấm đưa normal boilerplate vào danh sách bệnh lý) | **Có** (Control Judge C `Qwen3.5-27B-AWQ` đo **`Δ_self`**) | **100% Python xác định** (`compute_judge_metrics_from_json`) |

---

## 2. Tóm Tắt 5 Dòng Cho Từng Công Trình Nhánh 2

### 2.1. GREEN (`ostmeier2024green`)
- **Tên / Venue / Năm:** *GREEN: Generative Radiology Report Evaluation and Error Notation* — Findings of EMNLP 2024, pp. 374–390 (`DOI: 10.18653/v1/2024.findings-emnlp.21`, `ACL Anthology: 2024.findings-emnlp.21`).
- **Bài toán & Dữ liệu:** Thay thế các metric n-gram (BLEU/ROUGE) và metric F1 kém giải thích bằng một LLM mở đánh giá báo cáo X-quang ngực.
- **Phương pháp & Metric chính:** Huấn luyện mô hình mở để xác định, đếm và giải thích 6 loại lỗi lâm sàng có ý nghĩa, quy đổi về điểm định lượng `[0, 1]` tương quan chặt với chuyên gia.
- **Hạn chế / Điểm mở cho ViX-Ray:** Thiết kế cho tiếng Anh; chưa có luật ngữ cảnh theo tuổi/tư thế nằm (`AP`), chưa tách triệt để câu bình thường mặc định và dễ chịu ảnh hưởng khi dùng dịch máy `Vi → En`. Dùng làm baseline đối chứng *Translate-to-EN* ở Track 2.
- **Câu trích dẫn gợi ý cho Related Work:** *"GREEN establishes that open-source LLM judges can approximate expert error counting with interpretable rationales, yet its English-only training leaves Vietnamese radiology phrasing and patient-context severity rules unaddressed."*

### 2.2. FineRadScore (`huang2024fineradscore`)
- **Tên / Venue / Năm:** *FineRadScore: A Radiology Report Line-by-Line Evaluation Technique Generating Corrections with Severity Scores* — MLHC 2024, PMLR Vol. 252 (`URL: https://proceedings.mlr.press/v252/huang24a.html`).
- **Bài toán & Dữ liệu:** Đánh giá chi tiết chất lượng báo cáo X-quang ngực bằng cách đo công sức sửa chữa mà bác sĩ cần để biến bản dự đoán thành bản tham chiếu.
- **Phương pháp & Metric chính:** Dùng LLM (như GPT-4, Claude-3 Opus) đề xuất tập chỉnh sửa tối thiểu theo từng dòng (thêm/xóa/thay thế), kèm lời giải thích và **4 mức độ nghiêm trọng lâm sàng** (*Not actionable*, *Actionable nonurgent*, *Urgent*, *Emergent*).
- **Hạn chế / Điểm mở cho ViX-Ray:** Phụ thuộc API thương mại đắt tiền, khó tái lập off-grid/nội bộ bệnh viện (ràng buộc IRB) và chưa định lượng thiên vị cùng họ hay chống câu bình thường mặc định trong mẫu báo cáo Việt Nam.
- **Câu trích dẫn gợi ý cho Related Work:** *"FineRadScore highlights the clinical necessity of stratifying errors into four severity tiers rather than treating all report discrepancies equally, directly motivating our 4-tier Vietnamese scoring rubric."*

### 2.3. MRScore (`liu2024mrscore`)
- **Tên / Venue / Năm:** *MRScore: Evaluating Medical Report with LLM-based Reward System* — MICCAI 2024, Springer (`DOI: 10.1007/978-3-031-72384-1_27`).
- **Bài toán & Dữ liệu:** Xây dựng hệ thống phần thưởng (reward model) dựa trên LLM nhằm đánh giá báo cáo y khoa sát hơn với phản hồi bác sĩ thay cho metric bề mặt.
- **Phương pháp & Metric chính:** Huấn luyện bộ chấm reward học từ dữ liệu đánh giá lỗi để xuất điểm chất lượng toàn cục có thể tái sử dụng cho cả đánh giá lẫn tối ưu mô hình.
- **Hạn chế / Điểm mở cho ViX-Ray:** Tập trung vào tiếng Anh và xuất điểm hộp đen (ít minh bạch theo từng thuộc tính `laterality`/`negation`/`severity`); tuy nhiên tạo tiền đề trực tiếp cho định hướng chưng cất **`Vi-RadRM`** ở Track 2.
- **Câu trích dẫn gợi ý cho Related Work:** *"MRScore demonstrates the value of turning clinical evaluation into a reusable reward signal, bridging our offline Tier 2 judging panel with future RL post-training via Vi-RadRM."*

### 2.4. RadReason (`li2025radreason`)
- **Tên / Venue / Năm:** *RadReason: Radiology Report Evaluation Metric with Reasons and Sub-Scores* — arXiv:2508.15464 (2025) (`DOI: 10.48550/arXiv.2508.15464`).
- **Bài toán & Dữ liệu:** Khắc phục tính "hộp đen" của LLM-judge chỉ trả về 1 con số tổng hợp, đánh giá trên benchmark chuyên gia `ReXVal`.
- **Phương pháp & Metric chính:** Tối ưu bằng GRPO với *Sub-score Dynamic Weighting* và *Majority-Guided Advantage Scaling*, buộc mô hình xuất đồng thời **6 sub-scores theo loại lỗi** và **chuỗi lý giải (rationale)** tường minh.
- **Hạn chế / Điểm mở cho ViX-Ray:** Chưa hỗ trợ tiếng Việt và vẫn phụ thuộc khả năng cộng trừ nội tại của LLM. Trong `Vi-Clinical-Eval v2.0`, ta kế thừa nguyên lý *reasoning-first* (`clinical_reasoning` 3–4 câu ngắn sinh **trước** JSON) nhưng giao **100% phép tính điểm** cho Python xác định.
- **Câu trích dẫn gợi ý cho Related Work:** *"Echoing RadReason's finding that explicit rationales and structured error sub-scores improve alignment on ReXVal, our Tier 2 prompt enforces concise `clinical_reasoning` before JSON emission while computing final metrics deterministically in Python."*

### 2.5. CRIMSON & MedGemma-CRIMSON (`baharoon2026crimson`)
- **Tên / Venue / Năm:** *CRIMSON: A Clinically-Grounded LLM-Based Metric for Generative Radiology Report Evaluation* — arXiv:2603.06183 (2026) (`DOI: 10.48550/arXiv.2603.06183`).
- **Bài toán & Dữ liệu:** Chuẩn hóa đánh giá báo cáo X-quang ngực gắn chặt với ngữ cảnh bệnh nhân và an toàn lâm sàng; kiểm chứng trên `ReXVal`, `RadJudge`, và `RadPref` (kèm trọng số mở `rajpurkarlab/medgemma-4b-it-crimson`).
- **Phương pháp & Metric chính:** Phân rã lỗi thành bỏ sót, ảo giác và 8 lỗi thuộc tính; gắn **4 bậc trọng số nguy kịch** cùng ngữ cảnh tuổi/chỉ định; loại bỏ ảnh hưởng của các câu bình thường/dự kiến; đạt tương quan mạnh với bác sĩ tim-lồng ngực (`τ = 0.61–0.71`, `r = 0.71–0.84`).
- **Hạn chế / Điểm mở cho ViX-Ray:** Huấn luyện gốc trên báo cáo tiếng Anh (`ReXGradient-160K`); chưa bao phủ từ đồng nghĩa/bẫy phủ định giả của BV Quân Y 175 (`đám mờ không đều`, `nghĩ nhiều đến` vs `nghi ngờ`). Là khung lý thuyết trực tiếp của **`Vi-CRIMSON`** và bộ đối kháng **`Vi-RadJudge`** (`160` ca).
- **Câu trích dẫn gợi ý cho Related Work:** *"CRIMSON provides the clinical foundation for our scoring design—severity weighting, patient-context modulation, and boilerplate exclusion—which we adapt natively to Vietnamese chest X-ray reporting conventions."*

### 2.6. Self-Preference Bias (`panickssery2024selfpreference`)
- **Tên / Venue / Năm:** *LLM Evaluators Recognize and Favor Their Own Generations* — NeurIPS 2024, Vol. 37 (`DOI: 10.52202/079017-2197`, `arXiv:2404.13076`).
- **Bài toán & Dữ liệu:** Kiểm chứng hiện tượng **thiên vị cùng họ (self-preference bias)** khi dùng LLM làm giám khảo chấm chính đầu ra của nó hoặc họ mô hình liên quan.
- **Phương pháp & Metric chính:** Chứng minh các LLM tiên tiến có khả năng tự nhận diện văn bản do chính mình sinh ra ngay cả khi ẩn tên mô hình, và mức độ tự nhận diện tương quan tuyến tính với mức độ thiên vị khi chấm điểm.
- **Hạn chế / Điểm mở cho ViX-Ray:** Khi so sánh `Qwen3.5-4B` với `InternVL2.5-1B`, nếu chỉ dùng `Qwen3.5-27B` làm judge sẽ làm méo bảng xếp hạng. Do đó `Vi-Clinical-Eval v2.0` bắt buộc dùng **Cross-Family Panel (`MedGemma-27B` + `Mistral-Small-24B`)** và tách riêng `Qwen3.5-27B-AWQ` làm **Control Judge C** để định lượng **`Δ_self`**.
- **Câu trích dẫn gợi ý cho Related Work:** *"Following Panickssery et al.'s demonstration of self-recognition-driven preference leakage, we forbid single-family judging and explicitly measure `Δ_self` using an isolated Qwen3.5-27B control judge alongside Google and Mistral evaluators."*

### 2.7. Non-English Radiology LLMs Scoping Review (`ito2026nonenglish`)
- **Tên / Venue / Năm:** *AI and large language models for radiology reports in non-English and multilingual settings: a scoping review of patient-facing applications, enabling technologies, and the CLEAR-equity framework* — *La radiologia medica* (2026) (`DOI: 10.1007/s11547-026-02330-w`).
- **Bài toán & Dữ liệu:** Tổng quan phạm vi 151 bài báo (01/2018–02/2026 trên PubMed, Scopus, Web of Science) về AI/LLM cho báo cáo CĐHA ở ngôn ngữ ngoài tiếng Anh và đa ngôn ngữ.
- **Phương pháp & Metric chính:** Chỉ ra **64/151 bài (42.4%)** khảo sát bối cảnh phi tiếng Anh nhưng tập trung nặng ở ngôn ngữ giàu tài nguyên (Đức `n=16`, Nhật `n=14`, Trung `n=9`, Thổ Nhĩ Kỳ `n=8`); đề xuất khung **`CLEAR-equity`** (*Cultural sensitivity, Linguistic inclusivity, Economic accessibility, Adaptable regulation, Responsive evaluation*).
- **Hạn chế / Điểm mở cho ViX-Ray:** Tiếng Việt và các nước thu nhập thấp/trung bình gần như vắng bóng trong nghiên cứu đánh giá báo cáo CĐHA. `Vi-Clinical-Eval v2.0` trực tiếp hiện thực hóa trụ cột *Linguistic inclusivity* và *Responsive evaluation* của `CLEAR-equity` mà không cần gửi dữ liệu bệnh viện ra API thương mại.
- **Câu trích dẫn gợi ý cho Related Work:** *"As highlighted by Ito et al.'s 2026 scoping review and CLEAR-equity framework, non-English radiology evaluation remains heavily skewed toward high-resource languages—underscoring the need for native, locally deployable Vietnamese evaluation protocols."*

---

## 3. Ba Lập Luận Chiến Lược Cho Slide & Section 2 (Đóng Góp Nhánh 2)

1. **Vì sao bắt buộc dùng Hội đồng Judge Khác Họ + `Δ_self`:** Dựa trên *Panickssery et al. (NeurIPS 2024)*, đánh giá `Qwen3.5-4B` vs `InternVL2.5-1B` bằng riêng giám khảo `Qwen3.5-27B` có nguy cơ thiên vị cùng họ ngay cả khi ẩn tên. Panel **`MedGemma-27B` (Google, chuyên y khoa)** + **`Mistral-Small-24B` (Mistral, JSON nghiêm ngặt & tokenizer Tekken)** loại bỏ xung đột họ mô hình, còn `Qwen3.5-27B-AWQ` chỉ dùng làm thước đo **`Δ_self`**.
2. **Vì sao kết hợp *Reasoning-First* + *Loại Normal Boilerplate* + *Số học Python Xác định*:** Kế thừa *CRIMSON* và *RadReason*, giám khảo Tầng 2 bắt buộc giải thích ngắn 3–4 câu (`clinical_reasoning`) trích đúng cụm tiếng Việt **trước** khi liệt kê lỗi, cấm đưa câu bình thường mặc định vào danh sách bất thường (khắc phục lỗ hổng Table 13 ViX-Ray), và giao **100% phép tính `Vi-CRIMSON_Judge` / P / R / F1** cho Python để triệt tiêu ảo giác số học của LLM.
3. **Vì sao cần Đánh giá Bản địa Tiếng Việt thay vì chỉ Dịch Máy `Vi → En`:** Theo *CLEAR-equity (Ito et al., 2026)*, dịch máy sang tiếng Anh để chạy `GREEN`/`RaTEScore`/`MedGemma-CRIMSON` rất dễ làm sai lệch phủ định giả (`đám mờ không đều`), mức độ chắc chắn (`nghĩ nhiều đến` vs `nghi ngờ`) và thuật ngữ nội bộ BV175 (`tù góc sườn hoành`, `quai ĐMC vồng`). Chạy bản địa tiếng Việt (kèm đối chứng `translate_baseline.py` ở Track 2) giúp định lượng trực tiếp mất mát do dịch thuật.
