# Related Work — Nhánh 1: Clinical Ontology, Entity Metrics & Y Khoa Việt Nam

> Tổng hợp 7 công trình cốt lõi (kèm `CheXpert` nền tảng), **100% DOI/metadata đã kiểm chứng live** bằng `validate_citations.py --check-dois` (`8/8` entries, `0` errors, `0` warnings) tại [references_branch1.bib](references_branch1.bib).

---

## 1. Bảng So Sánh Ontology Chuẩn Quốc Tế vs `Vi-Clinical-Eval v2.0`

| Hệ đo / Dataset | Ngôn ngữ & Quy mô | Số nhãn / Thực thể | Trọng số nguy kịch & Ngữ cảnh | Xử lý Phủ định / Bất định | Vị trí / Bên (`Laterality`) | Suy luận `Findings→Impression` |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| **CheXpert** (Irvin et al., AAAI 2019) / **CheXbert** (Smit et al., EMNLP 2020) | EN (`224k` ảnh CXR) | **14** (13 bệnh + `No Finding`) | Phẳng (`1:1`), không phụ thuộc tuổi/tư thế | 4 lớp (`pos`, `neg`, `unc`, `blank`) | Không | Không |
| **VinDr-CXR** (Nguyen et al., *Sci. Data* 2022) | EN / VN (`18,000` ảnh BV Việt Nam) | **22 local + 6 global** | Phẳng (bounding-box / phân loại ảnh) | Nhị phân có/không | Bounding box 2D | Không (không có báo cáo tự do) |
| **RadGraph-XL** (Delbrouck et al., Findings ACL 2024) | EN (`2,300` báo cáo, 4 giải phẫu–kỹ thuật) | Đồ thị thực thể–quan hệ (`>410k` annotations) | Phẳng (F1 thực thể/quan hệ) | Có (`OBS-DP`, `OBS-DA`, `OBS-U`) | Quan hệ `located_at` | Không |
| **RaTEScore** (Zhao et al., EMNLP 2024) | EN (dựa trên `RaTE-NER`) | Mở (thực thể động từ NER) | Trọng số theo loại thực thể (chẩn đoán vs giải phẫu), chưa có luật tuổi/tư thế | Nhạy phủ định + đồng nghĩa y khoa | Qua thực thể `ANAT` | Không |
| **SRR-BERT** (Delbrouck et al., ACL 2025) | EN (MIMIC-CXR có cấu trúc) | **55** nhãn phân cấp | Phẳng theo bậc F1 lá/nhánh | Có (`present/absent/uncertain`) | Không trọng số riêng | Không |
| **Vi-Clinical-Eval v2.0** *(đề xuất)* | **VI** (`ViX-Ray`, BV175: `4,320` Train / `540` Val / `540` Test) | **26** thực thể (ánh xạ `VinDr-CXR` / `CheXpert` / `RadLex`) | **4 bậc `Vi-CRIMSON`** (`1.0 / 0.5 / 0.25 / 0.0`) + luật **tuổi `< 50`** & **tư thế nằm `AP`** | 4 lớp (`pos`/`neg`/`unc`/`diff`) + **Pseudo-Negation Whitelist** (`không đều`, `không đồng nhất`) | Phân biệt **`lateralized`** vs **`diffuse_or_midline`** (`LER` không thiên vị) | **`FICS v2.0`** (13 luật suy luận + `Critical Synthesis Omission`) |

---

## 2. Tóm Tắt 5 Dòng Cho Từng Công Trình Nhánh 1

### 2.1. CheXpert (`irvin2019chexpert`) & CheXbert (`smit2020chexbert`)
- **Tên / Venue / Năm:** *Combining Automatic Labelers and Expert Annotations for Accurate Radiology Report Labeling Using BERT* — EMNLP 2020, pp. 1500–1519 (`DOI: 10.18653/v1/2020.emnlp-main.117`). Nền tảng 14 nhãn từ *CheXpert* (AAAI 2019, `DOI: 10.1609/aaai.v33i01.3301590`).
- **Bài toán & Dữ liệu:** Tự động gán nhãn 14 quan sát X-quang ngực tiếng Anh (gồm `No Finding` và 13 bất thường) trên báo cáo tự do.
- **Phương pháp & Metric chính:** Kết hợp labeler dựa trên luật (CheXpert) và dữ liệu chuyên gia để fine-tune BERT; tiền thân của chỉ số `CheXbert F1` đánh giá độ đúng lâm sàng thay cho BLEU/ROUGE.
- **Hạn chế / Điểm mở cho ViX-Ray:** 14 nhãn quá thô (không tách *nốt mờ* tầm soát ung thư khỏi *đông đặc*, thiếu *tràn khí dưới da*, *vôi hóa ĐMC*, *gãy cũ vs mới*, không gắn vị trí trái/phải hay trọng số nguy kịch), và chỉ hỗ trợ tiếng Anh.
- **Câu trích dẫn gợi ý cho Related Work:** *"Early factual metrics such as CheXbert established the importance of moving beyond surface n-gram overlap, yet their coarse 14-label English schema cannot capture critical Vietnamese radiographic distinctions or patient-specific severity."*

### 2.2. RadGraph-XL (`delbrouck2024radgraphxl`)
- **Tên / Venue / Năm:** *RadGraph-XL: A Large-Scale Expert-Annotated Dataset for Entity and Relation Extraction from Radiology Reports* — Findings of ACL 2024, pp. 12902–12915 (`DOI: 10.18653/v1/2024.findings-acl.765`).
- **Bài toán & Dữ liệu:** Trích xuất thực thể và quan hệ lâm sàng trên 2.300 báo cáo X-quang/CT/MR (hơn 410.000 nhãn chuyên gia).
- **Phương pháp & Metric chính:** Mô hình Transformer chuyên biệt trích xuất bộ ba `(entity, relation, entity)` và đánh giá `RadGraph F1` vượt trội GPT-4 trong tác vụ trích xuất có cấu trúc tiếng Anh.
- **Hạn chế / Điểm mở cho ViX-Ray:** Phụ thuộc văn phong tiếng Anh chuẩn hóa; chưa có bộ dữ liệu đồ thị tiếng Việt quy mô tương đương và vẫn đối xử bình đẳng giữa bỏ sót *tràn khí màng phổi* với bỏ sót *thoái hóa cột sống*.
- **Câu trích dẫn gợi ý cho Related Work:** *"Graph-based extraction (RadGraph-XL) advances factual grounding over flat classification, motivating our entity-anchored 4-tuple representation `(entity, polarity, laterality, weight)` tailored to Vietnamese reporting templates."*

### 2.3. RaTEScore (`zhao2024ratescore`)
- **Tên / Venue / Năm:** *RaTEScore: A Metric for Radiology Report Generation* — EMNLP 2024, pp. 15004–15019 (`DOI: 10.18653/v1/2024.emnlp-main.836`).
- **Bài toán & Dữ liệu:** Thiết kế metric đánh giá báo cáo X-quang tương quan cao với đánh giá bác sĩ trên benchmark công khai và `RaTE-Eval`.
- **Phương pháp & Metric chính:** Xây dựng `RaTE-NER` bóc tách thực thể y khoa, tính tương đồng embedding chống biến thể đồng nghĩa và nhạy phủ định (entity-aware, synonym-robust, negation-sensitive).
- **Hạn chế / Điểm mở cho ViX-Ray:** Thiết kế gốc cho tiếng Anh; nếu dịch máy `Vi → En` dễ làm méo phủ định/bẫy giả phủ định (`đám mờ không đều`, `nghĩ nhiều đến` vs `nghi ngờ`). Do đó Track 2 sẽ dùng `RaTEScore` làm đối chứng *Translate-to-EN*.
- **Câu trích dẫn gợi ý cho Related Work:** *"While RaTEScore demonstrates that synonym-robust and negation-sensitive entity scoring improves alignment with radiologists, Vietnamese-specific conventions such as pseudo-negations ('mờ không đều') require native linguistic handling."*

### 2.4. SRR-BERT (`delbrouck2025srrbert`)
- **Tên / Venue / Năm:** *Automated Structured Radiology Report Generation* — ACL 2025 (Volume 1: Long Papers), pp. 26813–26829 (`DOI: 10.18653/v1/2025.acl-long.1301`).
- **Bài toán & Dữ liệu:** Chuyển đổi báo cáo X-quang ngực tự do (MIMIC-CXR) sang định dạng có cấu trúc chuẩn hóa (*Structured Radiology Report Generation — SRRG*).
- **Phương pháp & Metric chính:** Huấn luyện `SRR-BERT` trên **55 nhãn bệnh lý phân cấp** và đề xuất metric **`F1-SRR-BERT`** phản ánh cấu trúc cây bệnh học chi tiết.
- **Hạn chế / Điểm mở cho ViX-Ray:** Khẳng định giới hạn của 14 nhãn CheXpert truyền thống — là động lực trực tiếp để nhóm mở rộng ontology ViX-Ray từ ~18 nhãn nháp lên **26 thực thể chi tiết**, tách riêng `pulmonary_nodule_mass` (`tier2_actionable`) khỏi `consolidation_pneumonia` (`tier1_urgent`), `acute_fracture` khỏi `healed_fracture`, và `malpositioned_device` khỏi `normal_hardware`.
- **Câu trích dẫn gợi ý cho Related Work:** *"Following SRR-BERT's shift toward fine-grained hierarchical taxonomies, we expand Vietnamese chest X-ray evaluation to 26 clinically distinct entities mapped to VinDr-CXR, CheXpert, and RadLex."*

### 2.5. VinDr-CXR (`nguyen2022vindrcxr`)
- **Tên / Venue / Năm:** *VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations* — *Scientific Data* 9, 429 (2022) (`DOI: 10.1038/s41597-022-01498-w`).
- **Bài toán & Dữ liệu:** 18.000 ảnh X-quang ngực thu thập từ các bệnh viện lớn tại Việt Nam, gán nhãn thủ công bởi 17 bác sĩ CĐHA.
- **Phương pháp & Metric chính:** Bộ chuẩn **22 nhãn cục bộ (`local` bounding boxes)** và **6 nhãn toàn cục (`global` image-level)** phục vụ phát hiện & phân loại bệnh lý lồng ngực tại Việt Nam.
- **Hạn chế / Điểm mở cho ViX-Ray:** Không có cặp báo cáo văn bản tự do `Findings` / `Impressions` để đánh giá sinh văn bản VLM; tuy nhiên ontology 22+6 của VinDr-CXR là cầu nối trực tiếp để ánh xạ chuẩn hóa 26 thực thể `Vi-Clinical-Eval`.
- **Câu trích dẫn gợi ý cho Related Work:** *"VinDr-CXR anchors our 26-entity Vietnamese taxonomy to an established local hospital standard, bridging image-level bounding-box labels with free-text Vietnamese reporting."*

### 2.6. ViHealthBERT (`minh2022vihealthbert`)
- **Tên / Venue / Năm:** *ViHealthBERT: Pre-trained Language Models for Vietnamese in Health Text Mining* — LREC 2022, pp. 328–337 (`DOI: 10.63317/4qdrjbdsv9zt`).
- **Bài toán & Dữ liệu:** Mô hình ngôn ngữ tiền huấn luyện đầu tiên chuyên sâu cho miền y tế tiếng Việt (đánh giá trên NER COVID-19/ViMQ, phân giải từ viết tắt `acrDrAid`, tóm tắt FAQ y khoa).
- **Phương pháp & Metric chính:** Tiếp nối kiến trúc PhoBERT trên ngữ liệu y khoa tiếng Việt (cả biến thể `word` và `syllable`), vượt PhoBERT tổng quát trên nhiều tác vụ NER/NLP y tế.
- **Hạn chế / Điểm mở cho ViX-Ray:** Chưa được fine-tune cho văn bản CĐHA X-quang ngực nội trú BV175 hoặc xuất điểm nguy kịch `Vi-CRIMSON`. Đây là backbone lý tưởng để chưng cất **`Vi-RadRM`** ở Track 2 (chống typo/đồng nghĩa, chạy `< 5s / 540` mẫu làm Reward Model cho `ViRad-R1`).
- **Câu trích dẫn gợi ý cho Related Work:** *"To transcend brittle symbolic matching in future reinforcement learning loops, ViHealthBERT provides the domain-pretrained Vietnamese backbone for distilling Vi-RadRM."*

### 2.7. ViX-Ray (`nguyen2026vixray`)
- **Tên / Venue / Năm:** *ViX-Ray: A Vietnamese Chest X-Ray Dataset for Vision-Language Models* — LREC 2026, pp. 3055–3074 (`ACL Anthology: 2026.lrec-1.239`).
- **Bài toán & Dữ liệu:** 5.400 ảnh X-quang ngực BV Quân Y 175 kèm báo cáo tiếng Việt 2 phần (`Findings`, `Impressions`) và metadata `Ages`, `sex`, `view`.
- **Phương pháp & Metric chính:** Fine-tune và đánh giá các VLM mở và thương mại (gồm `Qwen2.5-VL-7B`, GPT-4V, Gemini) bằng ROUGE/BLEU và phép tách atomic facts (Mục 4.2).
- **Hạn chế / Điểm mở cho ViX-Ray:** (1) Table 13 tính gộp câu bình thường mặc định nên vẫn chấm `85.71% P / 66.67% R` khi bỏ sót/ảo giác bệnh lý thật; (2) Table 5 ghi nhận bước nhảy đáng ngờ `+23.57 ROUGE-L` ở Stage 3 (`71.11 → 94.68`), đối lập mức tăng thực `+4.38 ROUGE-L` không rò rỉ của `Qwen3.5-4B`.
- **Câu trích dẫn gợi ý cho Related Work:** *"Building directly on ViX-Ray, our work addresses two structural evaluation gaps—normal-boilerplate inflation in atomic-fact metrics and uncalibrated Stage 3 synthesis—while uncovering severe abnormal-head mode collapse."*

---

## 3. Ba Lập Luận Chiến Lược Cho Slide & Section 2 (Đóng Góp Nhánh 1)

1. **Vì sao bắt buộc tách `pulmonary_nodule_mass` khỏi `consolidation_pneumonia` & dùng 4 bậc `w`:** Bỏ sót *nốt mờ* (nguy cơ ung thư phổi, cần theo dõi CT) khác hoàn toàn *viêm phổi đông đặc* (xử trí kháng sinh cấp cứu) hay *vôi hóa quai ĐMC ở bệnh nhân 80 tuổi* (lành tính theo tuổi, `w = 0.25`).
2. **Đính chính dịch tễ học BV175 — *Abnormal-Head Collapse*:** Kiểm toán toàn bộ **4.860 báo cáo thật (Train 4.320 + Val 540)** chứng minh ca bình thường thực sự rất hiếm (`< 1%`), trong khi `interstitial_lesion` chiếm **`> 80%`** Train Impressions. Do đó, sự lặp Top-1 (`166/540 = 30.74%` ở S3 Test) là **Abnormal-Head Collapse**, không phải *"lặp ca bình thường"* — chứng minh tính tất yếu của `JSD` và `PCR`.
3. **Tính cần thiết của `FICS v2.0` Entailment Graph:** Trong thực tế bác sĩ CĐHA thường mô tả dấu hiệu hình ảnh ở `Findings` (`mờ kính + rốn phổi tăng đậm rộng`, `phổi quá sáng + vòm hoành thấp`, `tù góc sườn hoành`) rồi tổng hợp chẩn đoán ở `Impressions` (`tổn thương phổi kẽ`, `khí phế thũng`, `tràn dịch màng phổi`). Không có đồ thị suy luận 13 luật, metric sẽ phạt oan ngay cả bác sĩ thật.
