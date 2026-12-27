# V3 · Đối chiếu các nhận xét và kiểm tra tính khả thi

**27/12/2026 · Dành cho buổi chốt phương pháp**

Đọc cùng [kế hoạch V3](../planning/VI_CLINICAL_EVAL_PLAN_V3.md). Lần kiểm tra đầu dùng mã ở `9d36803`. Đã đối chiếu [main ở b63f82e](https://github.com/hoangnguyen1007/vi-clinical-eval/commit/b63f82e52f20a756e6678186ad842759ddd9e537) và [bàn giao Task 2 ở c415a70](https://github.com/hoangnguyen1007/vi-clinical-eval/blob/c415a70c444108a827a1811bdb414f19e19e3477/docs/handoffs/tier2_task1_handoff.md). Phân tích Val thuộc rc1, mốc HPC `a52cc9d`. Các phiên bản prompt của Mistral được ghi riêng ở mục 3.

**Nhận định.** Hướng đánh giá còn đáng làm. Rủi ro lớn nhất là đầu tư nhiều vào một bộ trọng số ít khi đổi quyết định, rồi dùng một mẫu nhỏ để tuyên bố tốt hơn. Tôi đề xuất lấy lỗi ở các nhãn đi kèm làm kết quả kỹ thuật chính, giữ giá trị của trọng số thành câu hỏi kiểm định độc lập. Không lấy hai mô hình chấm làm đáp án của bác sĩ.

## 1. Kiểm tra thực nghiệm bổ sung

Tôi ghép đúng 540 mã ca duy nhất của hai tệp kết luận S2/S3 trong bản sao Val ngoài Git. Tất cả các cặp có danh sách phát hiện tham chiếu giống nhau. Công thức rc1 tái tạo đủ 1.080 điểm đã lưu ở bốn chữ số thập phân. Đối chứng dùng cùng sự kiện và cùng cách phạt, đặt trọng số bất thường bằng 1. So thứ tự trước làm tròn. Chưa chạy lại từ văn bản.

| Bản đều so với bản có trọng số | S2 thắng khi có trọng số | Hòa khi có trọng số | S3 thắng khi có trọng số |
|---|---:|---:|---:|
| Bản đều chọn S2 | 89 | 0 | 0 |
| Bản đều cho hòa | 17 | 284 | 11 |
| Bản đều chọn S3 | 0 | 0 | 139 |

- Trọng số phá hòa ở **28/540 ca (5,19%)**. Không có ca đảo trực tiếp bên thắng. Ở 28 ca này, 17 nghiêng về S2 và 11 nghiêng về S3. Chưa biết thay đổi nào đúng. Đây là phép thử tác dụng của trọng số, tách biệt với việc so chất lượng S2 và S3.
- Hiệu điểm trung bình Vi-CRIMSON rc1 của S3 trừ S2 là **+0,0252**, CI 95% **[−0,0102 đến +0,0586]**. Khoảng chứa 0. Đây là CI trực tiếp từ các cặp, không suy ra từ hai CI riêng. Hai tệp không ghi nhận lỗi đảo phủ định nào. Lỗi đã tái hiện trên câu tổng hợp vẫn cần sửa, nhưng chưa thể quy chênh lệch này cho lỗi đó.
- Đối chứng tráo kết luận trong 424 ca cùng có nhãn phổi kẽ ở tham chiếu giữ cố định tần suất nhãn. Bỏ nhãn phổi kẽ. Với S2, số lượt khớp thực tế là 140, so với khoảng giữa 95% của các lần tráo là 51–74. S3 đạt 219, khoảng tráo 61–86. Đây là phân bố của phép hoán vị, khác với CI của hiệu F1. Tín hiệu có thể đến từ ảnh, tuổi, mẫu câu hay yếu tố khác.
- Ở S2, **140 TP, 129 FP, 230 FN** cho F1 bằng 280/639. Ở S3, **219 TP, 147 FP, 151 FN** cho 438/736. F1 của nhãn đi kèm tăng 0,1569 [0,1042 đến 0,2105]. Kết quả này có thể đồng thời tồn tại với CI hiệu điểm tổng chứa 0 vì tiêu chí và quần thể khác nhau.

**Lệnh đã chạy trên máy phân tích.** Chương trình và hai tệp Val nằm ngoài bản tài liệu này. [Biên bản bàn giao](../handoffs/codex_task2_handoff.md) ghi mã SHA-256 để nhận diện đúng phiên bản. Chương trình kiểm tra phân tập, đường dẫn, khóa ghép và mã băm trước khi tính. Không xuất văn bản hoặc ID từng ca.

```powershell
$env:PYTHONPATH = "src"
$env:PYTHONDONTWRITEBYTECODE = "1"
python scripts/val_pair_audit_rc1.py ../results_clinical_eval/val/tier1
```

Dùng 1.000 lần lấy mẫu, seed 42. Mỗi thống kê khởi tạo lại bộ sinh số. CI lấy hạng 25 và 975 của 1.000 hiệu đã sắp xếp. Lấy cùng cặp hoặc cùng phép tráo ở hai giai đoạn. Cho phép điểm bất động trong hoán vị. Không có khóa bệnh nhân trong bản trích này nên bootstrap theo ca. Kết quả trên Val đã được dùng xây dựng giả thuyết. Cần khóa phép đo trước khi đánh giá độc lập.

## 2. Những nhận xét đúng và phần cần sửa cách hiểu

| Nhận xét được gửi | Kết quả đối chiếu | Xử lý |
|---|---|---|
| Vi-CRIMSON trả −1,50 | Đúng với điểm thô của một ví dụ. [Mã rc1](../../src/vi_clinical_eval/tier1_extractor.py#L361) cắt thành −1, vẫn vi phạm biên mở. Chiều ngược có thể được +1. | Kiểm tra cả hai chiều, mức phạt và cờ bình thường. Việc cộng β vào mẫu số đơn thuần không xử lý được nhánh không có bất thường. |
| FICS của máy cao hơn bác sĩ | Đúng về số, 0,9640 so với 0,9453. Đây là nhất quán mô tả–kết luận. 65/540 cặp tham chiếu bị gắn cờ bỏ sót, chưa biết bao nhiêu ca là lược bỏ hợp lý. | Đưa vào phụ lục. Gọi là kiểm tra nhất quán nội bộ. Duyệt cả ca có cờ lẫn không cờ. Trùng tên viết tắt ít quan trọng hơn định nghĩa. |
| Số liệu và luật không đồng bộ | Dùng [hồ sơ thực nghiệm](nguoi1_train_val_profile.md) cho 424/540 kết luận có nhãn phổi kẽ, 4 kết luận và 3 mô tả bình thường tường minh. [Cấu hình](../../config/fics_entailment_rules.json) có 13 luật, V2 liệt kê tới E12. | Ghi tên trường và bản trích ở mọi bảng. Còn một điểm cần rà, `normal_exam.train_doc_count` trong JSON là 0 trong khi hồ sơ ghi 12 kết luận Train. Xác định trường này có chủ ý loại nhãn bình thường hay không. |
| Hai chẩn đoán bị bỏ sót | Không có hai mã riêng, nhưng có chuỗi nhận dạng. [Dòng 217](../../config/vixray_clinical_schema.json#L217) gộp tràn khí trung thất vào khí dưới da. [Dòng 461](../../config/vixray_clinical_schema.json#L461) gộp suy tim vào tim to. | Đây là vấn đề gộp khái niệm. Giữ văn bản trong danh sách cần duyệt, không tự thêm hai nhãn rồi tuyên bố đã xử lý. |
| Val đã bị ép khớp | 36 kết luận Train chưa khớp và 0 trên Val. Có 7/25 nhãn bất thường xuất hiện tối đa 15 lần trên Train. Một nhãn có 0 trên Train và 1 trên Val. Từng vá theo Val tạo rủi ro lạc quan. Các tỷ lệ này chưa đo được mức quá khớp. | Xem toàn Val là dữ liệu phát triển. Ghi nguồn từng luật. Không xóa nhãn hiếm để làm đẹp F1. Báo k/n, lớp vắng ghi NA và công khai số lớp có hỗ trợ. |
| 160/160 chứng minh đúng | Có 10/20 cặp đảo phủ định vẫn được +1 vì [bài thử](../../src/vi_clinical_eval/viradjudge_builder.py#L291-L293) kiểm tra nhận dạng lỗi nhưng bỏ qua hệ quả trên điểm. | Tách kiểm thử hồi quy, câu viết mới ngoài mẫu cũ và phiếu bác sĩ. 0/4 ca bình thường cho CI nhị thức chính xác hai phía khoảng 0–60,2% nếu độc lập. Bootstrap thông thường không tạo được thành công chưa từng quan sát. |
| Trọng số chưa được bác sĩ xác nhận | Đúng trong phạm vi tài liệu đã xem. Dữ liệu cho biết 72 lượt nhãn theo luật, gồm 49 lượt thuộc hai nhóm đông đặc hoặc viêm phổi và tràn dịch màng phổi. | Bác sĩ duyệt bậc và mức quan trọng của từng sai khác riêng. Tránh suy ra 72 ca cấp cứu. Ghi riêng hướng chiếu và tư thế theo [DICOM](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.3.html). |

## 3. Cập nhật cho hai nhánh đã gửi job

**Hai nguồn khác nhau.** [Lịch sử mã](https://github.com/hoangnguyen1007/vi-clinical-eval/commit/0663c2812a38b4d56c19a46dc18ee161c242bbaf) cho biết tính năng nào có thể đã được dùng. Trạng thái từng lần chạy cần Slurm và tệp đầu ra của chính lần đó. Thư mục cục bộ có log Tier 1. Không có log Task 2 hoặc 3 tại đó. Chưa xác minh hàng đợi. Không có thao tác gửi hay hủy job trong lần rà soát này.

### Hoàng · Task 2

Theo [bàn giao Task 2](https://github.com/hoangnguyen1007/vi-clinical-eval/blob/c415a70c444108a827a1811bdb414f19e19e3477/docs/handoffs/tier2_task1_handoff.md), Mistral chạy được với bản 4-bit dùng bitsandbytes. **Job 522152, prompt v2 ở 0663c28, chưa đạt điều kiện chấm tiếp.** Các điều kiện trong [mã chấm](https://github.com/hoangnguyen1007/vi-clinical-eval/blob/0663c2812a38b4d56c19a46dc18ee161c242bbaf/src/vi_clinical_eval/tier2_judge.py) phải đồng thời thỏa mãn. Số đếm được quy đổi từ tỷ lệ và kích thước từng nhóm.

| Phép kiểm tra | Job 522152 | Yêu cầu | Đánh giá |
|---|---:|---:|---|
| JSON đọc được | 160/160 | ≥ 98% | Đạt |
| Toàn bộ câu thử | 149/160 | ≥ 90% | Đạt |
| Nhóm thấp nhất | 80% | ≥ 84% | Chưa đạt, cùng nhóm diễn đạt tương đương bên dưới |
| Diễn đạt khác nhưng cùng nghĩa | 16/20 | ≥ 19/20 | Chưa đạt |
| Bỏ sót nhãn ưu tiên cao phải bị phạt nặng hơn | 9/10 cặp | 10/10 cặp | Chưa đạt |

**Kiểm tra 522160 trước khi gửi thêm job.** Lúc viết bàn giao, job dùng prompt v3 ở `ea43e85` đang chờ và MedGemma còn chờ xác thực. Chưa có bằng chứng về trạng thái hiện tại. Đối chiếu `sacct`, `vce_mistral24b_522160.out` và `radjudge_gate1_report.json` theo thời điểm, hash và mã job. Không lấy kết quả cũ để điền cho lần mới. Bài thử từng dùng để sửa prompt chỉ là kiểm thử hồi quy. Đánh giá khả năng khái quát bằng 32 cặp mới đã khóa đáp án.

- Nhánh 2 đã có [tài liệu và BibTeX](https://github.com/hoangnguyen1007/vi-clinical-eval/blob/0663c2812a38b4d56c19a46dc18ee161c242bbaf/docs/related_work/related_work_branch2.md). [Mã mới](https://github.com/hoangnguyen1007/vi-clinical-eval/blob/0663c2812a38b4d56c19a46dc18ee161c242bbaf/src/vi_clinical_eval/tier2_judge.py) đã hỗ trợ 4-bit, tiếp tục lần chạy và kiểm tra bộ ca. Gỡ nhận định cũ rằng phải bổ sung các tính năng này từ đầu. Nhánh 3 vẫn cần tài liệu riêng.
- Đã thử trực tiếp hàm tính điểm Python ở `0663c28` với hai JSON tự tạo. Chỉ có trường `clinical_reasoning` cho điểm 1 và F1 bằng 1. Với danh sách bất thường tham chiếu rỗng, một bất thường dự đoán, một đảo phủ định và không có lỗi nêu thừa, hàm ghi một lỗi nhưng điểm vẫn là 1. Bản `b63f82e` giới hạn precision và recall ở 1 nhưng giữ nguyên nhánh chấm này. Chưa biết các tình huống trên xảy ra bao nhiêu lần trong đầu ra thật.
- Kiểm tra khóa gồm mã ca, mô hình sinh, giai đoạn, phần báo cáo và mô hình chấm. Soát kiểu dữ liệu, trường bắt buộc, mức độ hợp lệ và tính nhất quán giữa lỗi và sự kiện. Loại câu bình thường khuôn mẫu khỏi danh sách bất thường. Đếm số dòng dự kiến, nhận được, bị trùng, hợp lệ và thiếu. Báo riêng tỷ lệ đọc được JSON và tỷ lệ đúng lược đồ. Bổ sung kiểm thử buộc điểm âm khi đảo mệnh đề duy nhất. Các ngưỡng kỹ thuật chưa chứng minh giá trị lâm sàng.
- Chế độ tiếp tục bỏ qua ID đã gặp, kể cả khi bản trước lỗi. Với cặp cùng `sample_idx`, cần khóa phân biệt ứng viên, tệp đầu ra tách nguồn và danh sách chạy bù riêng. Không nối mù vào kết quả cũ. Chỉ khi khớp cấu hình mới tận dụng `parsed`. Mã hiện lưu `raw_output` chủ yếu khi không phân tích được. Không thể phục hồi trường chưa từng lưu từ một điểm số.
- Prompt mới vẫn xem AP như nằm và có thể dùng cả câu dự đoán để đặt ngữ cảnh. Nếu prompt đổi, lưu kết quả cũ để phân tích và chạy lại phần so sánh bị tác động theo cùng phiên bản. [Google](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) nêu giới hạn đánh giá chủ yếu bằng lời nhắc tiếng Anh. [Ví dụ của hãng](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card-v1) dùng BF16. Hai điều này chưa chứng minh mọi cấu hình FP16 đều lỗi. Kiểm tra câu tiếng Việt mới, loại số thực, VRAM, lỗi số học và tốc độ thực.
- Qwen đối chứng cho biết độ lệch giữa các bộ chấm. [InternVL2.5-1B](https://huggingface.co/OpenGVLab/InternVL2_5-1B) cũng có thành phần ngôn ngữ Qwen2.5. Không diễn giải một chênh lệch là bằng chứng nhân quả về thiên vị.

### Thành · Task 3

- Kiểm tra phiên bản thực chạy của [script](../../jobs/clinical_eval/run_diagnostic_probes.sh) và [mã thử ảnh](../../src/vi_clinical_eval/diagnostic_probes.py). Ở bản đã xem, nhánh tráo ảnh dùng một lượt cho S3, có chỗ cố định PA, lấy tuổi chưa đúng trường `Ages` và thiếu đầu vào `--real-metrics-json`. Có tệp ảnh tráo chưa đủ để tính chênh lệch có ý nghĩa. Cần hai lượt, cùng metadata, chỉ đổi ảnh, giữ cùng cặp ở mọi phép so. Nếu không có khóa bệnh nhân chỉ nói khác ca. Không suy diễn quan hệ nhân quả từ hoán vị văn bản.
- [Sổ bàn giao mới](https://github.com/hoangnguyen1007/vi-clinical-eval/blob/0663c2812a38b4d56c19a46dc18ee161c242bbaf/docs/handoffs/HANDOFF_INDEX.md) cảnh báo về đường dẫn adapter S3 và ghi nhận 2/3 tệp Val InternVL `paper_clean` tại máy của người kiểm tra. Xác minh checkpoint, hash, nhật ký tải thành công và tệp multi-turn Val trên HPC. Không kết luận đã mất checkpoint, tự chạy lại SFT hoặc thay bằng bản `paper`. Oracle chỉ là điều kiện có mô tả tham chiếu.
- Giữ tệp chấm nội bộ. Tạo phiếu A/B riêng chỉ chứa mã mù, ngữ cảnh đã duyệt, tham chiếu và hai ứng viên. Lưu khóa nối ngoài Git. Cập nhật hợp đồng theo phiên bản trước khi đổi CSV chung. Trên mẫu nhỏ, ghi số lỗi cho từng câu rồi chọn A, B hoặc hòa. Chấm độc lập trước khi thảo luận. Tham khảo [ReXVal](https://physionet.org/content/rexval-dataset/1.0.0/).
- Theo cách so trong ca của [RadEval](https://aclanthology.org/2025.emnlp-demos.40.pdf#page=7), cộng C thuận, D nghịch, Tx và Ty hòa riêng một phía trong từng ca. Hai phía cùng hòa báo riêng. Tính τ_b = (C − D) / √((C + D + Tx)(C + D + Ty)). Khi bootstrap, giữ mọi hệ và người chấm trong cùng khối. Ví dụ hai ca có điểm máy (1,2), (3,4) và điểm người (2,1), (4,3) phải cho −1. Hàm nối dòng cũ cho +1/3. Kiểm thử cả mẫu toàn hòa và mẫu thiếu ứng viên. α thứ bậc phải dùng khoảng cách thứ bậc.

### Ghi nhận tối thiểu trước khi chạy bù

Dùng `squeue -u khanhnd` và `sacct` trên cụm cho các mã job thực tế. Ghi trạng thái, ExitCode, thời lượng, SHA Git, mã băm prompt và đầu vào, mô hình, adapter, split, số dòng và hash đầu ra. Đối chiếu [quy ước HPC](../specs/HPC_OUTPUT_AND_LOGGING_SPEC.md). Giữ tối đa ba job GPU đồng thời, môi trường `qwen35_env`, log và kết quả ngoài Git. Nếu thấy dấu hiệu phạm vi Test trước đóng băng, cách ly kết quả và báo người phụ trách, không mở văn bản để kiểm tra.

## 4. Tài liệu và phạm vi đóng góp

- Đối chứng gần nhất là [ViMed-Bench, Phụ lục F](https://arxiv.org/html/2612.32104v1). [Trang đầu bản PDF](https://arxiv.org/pdf/2612.32104#page=1) ghi ICLR 2027. Bản kế hoạch dẫn thẳng nội dung phương pháp. [ViBMR](https://arxiv.org/abs/2610.29905) liên quan ngôn ngữ và báo cáo MRI não, mức độ so sánh với X-quang ngực thấp hơn.
- [VERT](https://arxiv.org/abs/2604.03376) hữu ích cho độ tin cậy của mô hình chấm. [RadSEM](https://arxiv.org/abs/2606.17062) và [RadMatch](https://arxiv.org/abs/2609.01470) liên quan đối chiếu từng phát hiện. RadMatch có bản đầu tháng 9 và bản sửa tháng 11. Đọc để định vị, chưa cần chạy hết. [RadHiera](https://papers.miccai.org/miccai-2026/0848-Paper1791.html) gần nhánh huấn luyện hơn.
- Tạm hoãn cả DPO, GRPO và mô hình phần thưởng. Chưa có bằng chứng cho phép áp đặt thứ tự huấn luyện hay kết luận chắc chắn tràn bộ nhớ. Cũng chưa có căn cứ suy đoán lý do chấm điểm một bài tại hội nghị. V3 giữ một câu hỏi kỹ thuật, một kiểm định với bác sĩ, một bảng quyết định chạy lại và một tên dự án.
