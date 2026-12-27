# ViX-Ray V3 · Đánh giá kết luận X-quang ngực tiếng Việt

**Kế hoạch nghiên cứu và phân công ba người · 27/12/2026**

Phạm vi triển khai đề xuất cho vòng kế tiếp. Kết quả bên dưới thuộc bản rc1. V3 là phiên bản kế hoạch. Mốc mở Test của dự án vẫn là `v2.0-frozen`.

## 1. Mô hình có nêu đúng bất thường đi kèm của từng ca?

**Quyết định.** Dùng lại kết luận Qwen3.5-4B đã sinh cho 540 ca Val. S2 sinh kết luận trực tiếp. S3 sinh mô tả rồi dùng mô tả đó để sinh kết luận. Đo xem S3 còn hơn S2 bao nhiêu sau khi bỏ nhãn phổ biến nhất. Kiểm tra riêng liệu trọng số có giúp chọn câu ít lỗi đáng kể hơn theo bác sĩ.

### Tín hiệu trên Val

Nhãn tổn thương phổi kẽ xuất hiện trong 3.504/4.320 kết luận Train và 424/540 kết luận Val theo rc1. Trong 424 ca này, 250 ca có thêm 370 lượt nhãn khác. Bỏ nhãn phổi kẽ ở cả hai phía. Giữ cả 174 ca còn lại để tính những nhãn mô hình nêu thêm ngoài tham chiếu.

| Trong 424 ca có nhãn phổi kẽ | S2 | S3 |
|---|---:|---:|
| Lượt nhãn đi kèm khớp tham chiếu | 140/370 | 219/370 |
| Lượt nêu thêm / bỏ sót | 129 / 230 | 147 / 151 |
| Ca không khớp được nhãn đi kèm nào | 128/250 | 72/250 |
| F1 micro của các nhãn đi kèm | 0,4382 | 0,5951 |
| Lượt khớp trung bình sau khi tráo kết luận | 62,6 | 73,4 |

**S3 khớp thêm 79 lượt và nêu thêm 18 lượt ngoài tham chiếu so với S2.** Chênh lệch F1 là +0,1569, khoảng tin cậy 95% ghép cặp theo ca [0,1042 đến 0,2105]. Đây là phân tích thăm dò sau khi đã xem Val. Bộ trích có thể sai. Khớp báo cáo chưa chứng minh mô hình đọc ảnh đúng hay giảm tác hại cho bệnh nhân.

### Khi nào trọng số thay đổi lựa chọn?

Trên 540 ca, 284 cặp hòa ở cả hai cách chấm, 228 cặp giữ nguyên bên thắng. **Chỉ 28 cặp chuyển từ hòa sang có bên thắng** (17 chọn S2, 11 chọn S3). Không cặp nào đổi trực tiếp bên thắng. Điểm Vi-CRIMSON rc1 trung bình của S3 cao hơn S2 0,0252. CI 95% [−0,0102 đến 0,0586] vẫn chứa 0. Phải xem từng ca đổi hạng trước khi kết luận về giá trị của trọng số.

### Đóng góp cần kiểm chứng

[ViX-Ray](https://aclanthology.org/2026.lrec-1.239/) đã đánh giá sự kiện y khoa. [ViMed-Bench, phụ lục F](https://arxiv.org/html/2612.32104v1) có F1 tiếng Việt và dịch để chấm GREEN. [CRIMSON](https://arxiv.org/html/2603.06183v1) đã dùng phân bậc. [Đối chứng hoán vị](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0259639) cũng đã có tiền lệ.

Điểm đáng thử tại BV175 là **tráo kết luận trong cùng nhóm có một bất thường phổ biến**, chấm riêng các nhãn còn lại và đo xem **bác sĩ có đồng ý khi trọng số làm thay đổi thứ hạng**. Có thể báo cáo kết quả âm ở một hoặc cả hai câu hỏi. Chưa có cơ sở tuyên bố đứng đầu hoặc đầu tiên.

Nguồn nội bộ gồm [hồ sơ rc1](../reports/nguoi1_train_val_profile.md), [phân tích ghép cặp](../reports/codex_doi_chieu_v3.md#1-kiểm-tra-thực-nghiệm-bổ-sung) và [đối chiếu phản biện](../reports/codex_doi_chieu_v3.md#2-những-nhận-xét-đúng-và-phần-cần-sửa-cách-hiểu).

## 2. Task 1 cần làm lại những gì?

**Quốc Nguyên phụ trách.** Giữ sáu nhóm sửa lỗi tiếng Việt, mã của 26 nhãn, thống kê Train, dự đoán và bảng rc1. Không cần huấn luyện lại. Ưu tiên sửa điểm vì 10/20 cặp đảo phủ định vẫn được +1 dù bộ thử báo đạt 160/160. Khi đổi luật trích, chạy lại từ văn bản gốc.

### Thứ tự sửa và tiêu chí nghiệm thu

| Ưu tiên | Việc cần sửa | Dấu hiệu hoàn tất |
|---|---|---|
| 1 | Tách bình thường tường minh, phủ định riêng một bệnh, câu rỗng và ngoài từ điển. Kiểm tra đảo phủ định hai chiều. | Cặp có duy nhất một mệnh đề bị đảo phải âm ở cả hai chiều. Không tính bình thường đúng khi có mâu thuẫn. Lỗi đọc và ngoài phạm vi có mã lý do. |
| 2 | Ghép theo phát hiện, bên và trạng thái. Giữ hai bên khi câu nêu riêng từng bên. Tách nghi ngờ, khẳng định và độ nhiều ít. | Sai bên, đổi độ chắc chắn hoặc mức độ đã nhận diện đều mất điểm. Một sai khác chỉ chịu một hình phạt chính. Thuộc tính chưa hỗ trợ có cờ riêng. |
| 3 | Rà lại việc gộp tràn khí trung thất vào khí dưới da và suy tim vào tim to. Tách hướng chiếu AP khỏi tư thế nằm. | Chưa duyệt thì gắn ngoài phạm vi. Chỉ dùng tư thế có bằng chứng ở nguồn tin cậy. Cùng ca dùng cùng ngữ cảnh cho mọi ứng viên. Ẩn mã RadLex chưa xác minh. |
| 4 | Giữ 160 ca cũ để kiểm thử hồi quy. Hoàng và Thành viết bộ thử mới, giữ kín với người viết luật. | Thêm 32 cặp tự tạo, 4 cặp cho mỗi nhóm lỗi cũ. Khóa đáp án trước khi chạy. Báo từng nhóm và từng chiều sai. Tập đã dùng sửa lỗi trở thành dữ liệu phát triển. |

### Công thức ứng viên để kiểm thử

Giữ bốn mức 1 / 0,5 / 0,25 / 0, phạt sai thuộc tính với α = 0,5 và đảo phủ định với β = 1,5. Giữ luật tuổi dưới 50 và tư thế nằm khi có căn cứ. Ghép một đối một. Ghép trùng hoàn toàn trước, rồi xét phần còn lại cùng thực thể. Khi có nhiều loại lỗi trên một cặp, ưu tiên đảo phủ định, rồi sai thuộc tính. Chỉ tính thiếu hoặc thừa khi chưa ghép. Bỏ sót mất phần thưởng khớp.

Gọi R là tổng trọng số bất thường tham chiếu, M là phần khớp, A là sai thuộc tính, N là đảo phủ định và H là nêu thừa. Dùng trọng số của phát hiện liên quan, kể cả khi đảo từ phủ định sang khẳng định. Với R dương, đặt **q = (M − 0,5A − 1,5N − H) / R**. Khi q âm, trả **q / (1 − q)**. Các q khác giữ nguyên.

Khi R bằng 0 và có mâu thuẫn hoặc nêu thừa, dùng q = −1,5N − H rồi đổi nhánh âm như trên. Chỉ cho +1 khi hai bên cùng xác nhận bình thường hoặc khớp các phủ định cụ thể, không còn sai khác. Các trường hợp khác, kể cả câu trống hoặc không hiểu được, nhận NA. Báo số NA và tỷ lệ chấm được cho mỗi bên.

**Kiểm tra biên.** Vì M ≤ R nên điểm thuộc (−1, 1]. Đảo một nhãn trọng số 1 cho −0,60 ở cả hai chiều. Thêm lỗi thừa không tăng điểm. Tính trên số chưa làm tròn. Mẫu số cố định theo tham chiếu để tránh việc thêm lỗi làm tăng điểm. Đây là biến thể cần duyệt. Bản đối chứng chỉ đổi mọi trọng số bất thường thành 1.

## 3. Từ V2 sang V3, mỗi người đổi việc gì?

**Giữ vai trò và kết quả đã có.** [V2](PHAN_CONG_3_NGUOI.md) ưu tiên chấm nhiều mô hình và chạy đủ ba phép thử. V3 ưu tiên kiểm tra cách chấm rồi so sánh hai kết luận trên cùng ca. Không huấn luyện lại, hủy job, gửi trùng hay ghi đè đầu ra.

### Phân công dự kiến trong năm ngày kỹ thuật

| Phụ trách | Trọng tâm V2 | V3 · Ngày 1–2 | Bàn giao ngày 3–5 |
|---|---|---|---|
| **Quốc Nguyên** · Task 1 · CPU | Xây 26 nhãn, chuẩn hóa tiếng Việt, chấm nhiều mô hình và tính FICS. | Giữ bộ chuẩn hóa. Viết ca tái hiện lỗi. Sửa đảo phủ định hai chiều, sai bên, tư thế và câu chưa hiểu. Chốt cách ghép với Hoàng. | Chấm lại bốn đầu ra Val có sẵn, ưu tiên kết luận S2/S3. Giao bảng điểm cũ và mới, số ca đổi hạng và lý do. Đưa FICS vào phụ lục. |
| **Hoàng Nguyên** · Task 2 · GPU 1–2 | Chạy hai mô hình chấm, đo thiên vị và lập bảng so sánh rộng. | Kiểm tra job 522160 trước. Đối chiếu JSON, phiên bản prompt và từng nhóm lỗi. Soát cách chấm cùng Quốc. | Giao bảng đạt hay trượt theo nhóm, số dòng thiếu hoặc trùng và danh sách cần chạy bù. Tính lại bằng Python nếu JSON đủ trường. Hoãn đối chứng dịch. |
| **Thành Nguyên** · Task 3 · GPU 3 | Tạo bộ thử, chạy ba phép thử ảnh và chuỗi mô tả, làm thống kê và biểu đồ. | Kiểm tra cấu hình từng job. Ghép S2/S3 theo ca, ẩn tên mô hình, sửa cách tính thứ hạng trong ca. Rà tệp Val của InternVL. | Giao bảng F1, khoảng tin cậy, đối chứng tráo kết luận và 60 phiếu A/B. Ghi rõ kết quả ảnh nào dùng được. Hoãn chạy mới hai chuỗi S1 và oracle. |

**Việc chung.** Hoàng và Thành mỗi người viết 16 cặp mới, giữ kín đáp án với Quốc. Cả ba thử phiếu trước khi chấm độc lập. Thời gian chờ GPU và bác sĩ tính riêng. Giữ quyền sở hữu tệp theo [quy ước dự án](../../AGENTS.md).

### Xử lý các job đã gửi

- **Task 2.** Theo [bàn giao của Hoàng](https://github.com/hoangnguyen1007/vi-clinical-eval/blob/c415a70c444108a827a1811bdb414f19e19e3477/docs/handoffs/tier2_task1_handoff.md), Mistral 522152 đạt 149/160 nhưng còn hai nhóm lỗi dưới ngưỡng. Diễn đạt tương đương đạt 16/20, cần ít nhất 19/20. Thứ tự phạt theo mức độ đạt 9/10, cần 10/10. Giữ làm mốc thử. Job 522160 dùng prompt mới, chưa xác minh kết quả. Kiểm tra báo cáo trước khi chạy bù. Không trộn prompt.
- **Task 3.** Nhóm báo đã gửi job, chưa có mã để kiểm tra. Ảnh thật và ảnh tráo phải cùng checkpoint, hai lượt S3, cách giải mã, tuổi, giới và hướng chiếu. Chỉ thiếu điểm thì tính trên CPU. Thiếu đối chứng thì bổ sung đúng nhánh. Sai đầu vào thì chỉ dùng để kiểm tra kỹ thuật.
- **Dùng lại đầu ra.** Đổi luật trích thì trích lại từ văn bản. Nếu prompt đổi cách nhận định, chạy lại phần so sánh chịu ảnh hưởng theo cùng phiên bản. Lưu riêng kết quả từng lần.
- **So hai họ mô hình.** Chỉ công bố khi có InternVL2.5-1B tương ứng và đủ MedGemma-27B cùng Mistral-Small-24B. Qwen3.5-27B-AWQ chỉ làm đối chứng. Thiếu điều kiện thì chỉ báo cáo S2/S3 của Qwen. Không thay phiên bản InternVL để lấp ô trống.

**Thứ tự bàn giao.** Quốc chốt bản trích mới để Thành tính lại F1. Hoàng kiểm tra job song song, rồi cùng Quốc so cách chấm trên cùng câu. Thành khóa phiếu trước khi cả nhóm xem điểm từng ca.

## 4. Kiểm định và điều kiện kết luận

### Phép đo chính có thể thực hiện bằng CPU

**Chốt trước khi mở Test** hiệu F1 micro của S3 trừ S2 trên nhãn đi kèm trong nhóm có nhãn phổi kẽ ở tham chiếu. Chọn nhãn phổ biến theo Train. Đếm mỗi nhãn một lần mỗi ca, bỏ nhãn bình thường và phổi kẽ ở cả hai phía. Bản rc1 gộp khẳng định, nghi ngờ và chẩn đoán phân biệt khi tính sự hiện diện. Báo thêm kết quả chỉ tính khẳng định để kiểm tra độ nhạy.

Tính 2TP / (2TP + FP + FN) trên các cặp ca–nhãn. Báo kèm TP, FP, FN, cỡ nhóm, độ phủ và F1 toàn bộ. Ghi lý do khi không trích được. Đếm đầu ra rỗng là không dự đoán nhãn nào và kiểm tra độ nhạy khi loại các cặp không đọc được ở một trong hai phía. Không âm thầm loại ca.

Tráo nguyên kết luận giữa các ca trong nhóm, dùng cùng hoán vị cho S2 và S3, 1.000 lần. Báo phân bố ngẫu nhiên riêng. Tính CI 95% cho chênh lệch bằng 1.000 lần bootstrap ghép cặp, seed 42, lấy lại cả hai đầu ra theo bệnh nhân nếu có khóa, nếu thiếu thì theo ca và nêu hạn chế. Kiểm tra thủ công lỗi trích của dự đoán và tham chiếu, kể cả ca ngoài nhóm 424, để phát hiện lọt ca. Nếu CI chứa 0, chưa đủ bằng chứng về chiều khác biệt.

### Thí điểm trên Val và đối chiếu bác sĩ

1. **Thử quy trình với 60 ca.** Mẫu ngẫu nhiên 60 ca dự kiến chỉ chứa 3,1 cặp đổi hạng. Đếm lại sau sửa. Lấy 30 ca ngẫu nhiên để cả ba chấm, rồi ưu tiên tối đa 30 ca bất đồng chưa lấy, bù ngẫu nhiên cho đủ. Mỗi người chấm thêm 10 ca riêng, tổng 40 cặp, tức 80 kết luận. Báo riêng từng nhóm.
2. **Đo độ đồng thuận.** Ẩn nguồn và điểm, đảo A/B, giải mã trước thống kê. Trên 30 ca chung, báo Krippendorff α thứ bậc cho mức 1–5, Fleiss κ cho chọn A/B/hòa và tỷ lệ đồng thuận thô. Ba thành viên chỉ thử quy trình. Đếm riêng sai bộ trích và sai mô hình.
3. **Kiểm định trọng số.** Ít nhất hai bác sĩ chấm độc lập từng kết luận theo số lỗi đáng kể so với tham chiếu. Chốt cỡ mẫu bằng mô phỏng từ tỷ lệ hòa, tỷ lệ bất đồng và độ chính xác cần đạt. Lấy mẫu chính từ Test sau khi khóa, trước khi xem điểm. Có thể đọc thêm toàn bộ ca đổi hạng và báo riêng. Không tái dùng nhãn để chỉnh trọng số.
4. **So thứ hạng.** Tính Kendall τ_b có hòa chỉ trong cùng ca, cùng phần. Nhân số lỗi trung bình với −1 để điểm cao hơn tương ứng ít lỗi hơn. So bản có trọng số với bản đều bằng CI ghép cặp của Δτ_b. Chỉ kết luận tốt hơn khi cận dưới dương trên mẫu độc lập đủ thông tin. Báo NA nếu mẫu số bằng 0 và báo tỷ lệ lượt lấy mẫu không tính được. ROUGE-L và F1 thực thể là đối chứng. Chỉ so với dịch + GREEN khi chạy đủ cả hai bước.

### Phạm vi dừng

**Bỏ FICS khỏi bảng xếp hạng chính.** Hoãn chạy mới S1 → S3, oracle, huấn luyện bằng phần thưởng và tích hợp bệnh viện. Kết quả oracle hợp lệ chỉ đưa vào phụ lục. Khi chưa có bác sĩ, dừng ở kết luận kỹ thuật. Chỉ chạy Test 540 ca một lần sau khi kiểm thử đạt, cả ba ký duyệt giao thức, chốt phiên bản và gắn thẻ `v2.0-frozen`.
