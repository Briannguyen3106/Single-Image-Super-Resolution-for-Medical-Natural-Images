# Checklist phản biện đồ án Deep Learning

**Lưu ý:** File này theo dõi đợt review 7,5/10. Đợt review 7,8/10 mới hơn sử dụng hệ mã F01–F28 độc lập, xem [REPORT_FEEDBACK_LATEST.md](REPORT_FEEDBACK_LATEST.md).

Nguồn chính là feedback 7,5/10 trong `Pasted text(4).txt`, gồm 317 dòng. Mục **Nguyên văn feedback** ở cuối file lưu toàn bộ nội dung để đối chiếu. Các vị trí và số trang dưới đây dùng bản PDF mà nhóm dùng để bắt đầu rà soát, tại commit `62ffbd9`. Dùng tên mục, hình và bảng để định vị khi phân trang thay đổi.

Theo mô tả Track 1 mà nhóm cung cấp, hồ sơ cần đặt một vấn đề thực tế, xây hệ thống đầu cuối, chuẩn bị dữ liệu mở, thích nghi mô hình và đánh giá chất lượng theo miền cùng latency và bộ nhớ. Đây là căn cứ nhóm dùng để chốt F01. Các yêu cầu chi tiết về cách tính điểm và quy cách nộp vẫn được theo dõi ở F45–F46.

## Cách dùng

- Mỗi mã F là một nhóm nhận xét. Các hậu tố hoặc dải mã ghi nhận từng ý độc lập trong nhóm. Khi các ý có kết quả khác nhau, ghi trạng thái riêng cho từng hậu tố.
- Trạng thái hợp lệ: `NOT REVIEWED`, `ANALYZING`, `DISCUSSING`, `AGREED ON APPROACH`, `REVISION IN PROGRESS`, `VERIFIED`, `NEEDS FURTHER WORK`.
- Một mục đã được định vị trong báo cáo có thể vẫn là `NOT REVIEWED`. Chỉ đánh dấu ô khi đã so lại bản sửa với lời nhận xét gốc và tiêu chí kiểm tra. Nếu nhóm chọn giữ cách hiện tại, ghi lý do, bằng chứng và phần giới hạn đã thống nhất.
- Khi chốt một mục, ghi lại **quyết định**, **tệp/mục/hình thay đổi**, **bằng chứng kiểm tra** và **trạng thái** vào nhật ký. Tách phần có thể xử lý bằng nội dung hoặc dữ liệu sẵn có khỏi phần đòi hỏi đo hoặc huấn luyện mới khi lập kế hoạch.
- Mức Cao/Vừa/Thấp của các ý trong phần C theo reviewer. Với phần B, D–G, ưu tiên trong file là đề xuất để nhóm thảo luận. Những điểm reviewer đánh giá tốt và các câu vấn đáp vẫn nằm trong bản gốc ở cuối file.

## Nhật ký quyết định

| Mã | Trạng thái | Quyết định và phạm vi |
| --- | --- | --- |
| F01 | VERIFIED | Định vị sản phẩm là dịch vụ SR ×4 local cho người dùng chọn ảnh và mô hình theo nhu cầu, xem trước và tải PNG. Natural phục vụ ảnh thông thường. MRI T1 phục vụ quan sát trong nghiên cứu. Benchmark trên dữ liệu ghép cặp và phép đo latency/bộ nhớ hỗ trợ lựa chọn. Đã kiểm tra Abstract, Ch. 1, §3.4, §5.7 và mở đầu Kết luận trong PDF 44 trang. Cách mô tả đầu vào MRI một lát trên web và ba lát lân cận trong benchmark nhất quán với luồng triển khai. |
| F02a, F03a/b/d | VERIFIED | Ch. 2 bổ sung bối cảnh MRI 2D/3D với DCSRN và SynthSR. Bổ sung trích dẫn FSIM, Charbonnier và spectral normalization ở nơi sử dụng. |
| F02b, F03c/e/f | NEEDS FURTHER WORK | Đã bổ sung tài liệu về hallucination trong bài toán nghịch đảo. Nguồn trực tiếp về GAN trong MRI và các trích dẫn frequency loss, U-Net gốc, EMA cần đối chiếu riêng. |
| F04a–b, F05 | VERIFIED | §4.4 bỏ mức phạt 2,4 dB thiếu minh chứng. §5.5 mô tả FP32 cho FFT và SSIM theo cấu hình thực dùng. Split theo subject, có phân tầng theo site. |
| F07a–b, F11a–b | VERIFIED | §5.1 và §5.6 giải thích tỷ lệ MAC xấp xỉ và tensor minh họa 256 MiB. Sơ đồ D MRI ghi dense BCE. §6.5 đọc đường loss ở mức quan sát và bỏ quy kết ổn định chưa có đối chứng. |
| F08a–e | NEEDS FURTHER WORK | Đã nêu khác biệt công thức, lịch và ngân sách 20k/50k. Bản nộp có summary của control. Tính CI cặp cần kết quả từng ca của control. Các nhánh đối chứng và biến thiên giữa seed cần bằng chứng riêng. |
| F08f–g, F09a–b | VERIFIED | §6.4 ghi rõ chiều đổi NME theo từng nhóm LR và đánh đổi NME/LPIPS của mặc định SRGAN-Face. Bỏ tỷ lệ quy kết 63%/93% và giả thuyết jitter khỏi diễn giải kết quả. |
| F10a, F14a–b, F15a–c | VERIFIED | Hình 6.6 ghi HR reference do detector sinh. Hình 6.4 và 6.6 dùng cùng hai ví dụ FFHQ 65000 (LR 12) và 65017 (LR 16). Ca 65017 được chọn để minh họa chênh lệch NME lớn giữa SRGAN và SRGAN-Face. Bảng 6.2–6.4 và Hình 6.5 dùng cùng kết quả test chính thức cho SRGAN và SRGAN-Face. Hai số thống nhất là 0,05958 cho SRGAN ở LR 12 và 0,01834 cho NME tổng của SRGAN-Face. |
| F10b, F14c, F19d | NEEDS FURTHER WORK | Đã ghi quy tắc điểm thất bại và giới hạn của ví dụ. Ch. 4 thêm CI bootstrap cho NME trên 5.000 cặp SRGAN/SRGAN-Face. Phân bố cặp với control, điểm cùng phát hiện và ca lỗi MRI vẫn cần dữ liệu bổ sung. |
| F12a–c, F13a–b | VERIFIED | §6.2–6.3 và §6.5 ghi tiêu chí checkpoint và mức thay đổi ở cuối đường học. Bootstrap cặp trên 100 ảnh DIV2K cho hiệu +2,3192 dB, CI 95% [2,05 đến 2,60] dB, 10.000 lượt, seed 42. Bỏ diễn giải đường cong vượt quá phép đo. |
| F16, F17a | VERIFIED | Bảng 6.5–6.6 và Hình 6.9 mô tả subject giữ lại tại ba site. Đọc xếp hạng MRI theo từng metric và bỏ claim thắng mọi metric. |
| F17b | NEEDS FURTHER WORK | Kết quả theo site được trình bày ở Ch. 5. CI theo site cần điểm theo bệnh nhân. |
| F34a–b | VERIFIED | Các bảng MRI thống nhất tên mô hình, đơn vị PSNR và chữ đậm. Phụ lục A.5 ghi CI gộp toàn bộ tập test. |
| F18a–b | NEEDS FURTHER WORK | Đã xác minh hàng 2D 26,16 dB và phép đối chiếu 2D–2.5D +0,403 dB, CI 95% [0,388 đến 0,418]. Phép lặp một lát với cùng trọng số được giải thích riêng. Tách từng yếu tố trong đối chiếu MRI–DIV2K và đối chiếu thêm 3D vẫn cần thí nghiệm. |
| F19a–c | NEEDS FURTHER WORK | Ghi backbone, tiêu chí checkpoint DISTS và giới hạn đánh giá trên crop. Diễn giải hình trong phạm vi crop được trình bày. Bằng chứng độc lập về chất lượng giải phẫu còn để mở. |
| F33 | VERIFIED | Hình 6.8 dùng chung một thang sai số tuyệt đối. Mốc 0,20+ đánh dấu vùng bão hòa. MAE tính trước khi cắt thang hiển thị. Hình 6.9 báo cáo PSNR/MAE của cùng crop trong từng hàng. |
| F20a–c | VERIFIED | Bảng MRI đặt Fourier zero-fill sau nhóm chung LR Bicubic. §6.5 ghi rõ lấy trung bình ba kênh sau clamp của baseline zero-shot. Bỏ diễn giải zero RGB drift như một kết quả chất lượng. |
| F21a/c/e | VERIFIED | §6.6 tách điều kiện RTX 2050 và RTX 4090, ghi FP32/BF16 cùng kích thước MRI 64×64, sửa số phần tử 3.145.728 và 9.437.184, bỏ quy kết vào nhiệt độ. |
| F21b/d/f | NEEDS FURTHER WORK | Đã đối chiếu latency theo precision. Chất lượng FP32/BF16, peak full 384×512 và benchmark MRI trên RTX 2050 còn để mở. |
| F32a–b | VERIFIED | Hình 6.7 tách PSNR (dB) và SSIM gốc thành hai ô cùng trục bước Stage II. Đã kiểm tra chữ và giữ các ô loss có sẵn. |
| F36–F37, F40 | VERIFIED | Abstract còn khoảng 209 từ. Sửa các cách diễn đạt quá mức reviewer nêu. §5.5 phân định công thức Stage I và Stage II theo các trọng số thực dùng. |
| F22a–b, F23a | VERIFIED | Ch. 4 giải thích thiết kế noBN, trạng thái BN trong D và đạo hàm theo logit của non-saturating loss. |
| F23b–c | NEEDS FURTHER WORK | Hệ số 0,005 là giá trị trong cấu hình thực thi. Căn cứ thực nghiệm để chọn hệ số và phân tích động học sớm vẫn để mở. |
| F29a–b | VERIFIED | Ch. 2 giữ hình gốc và chú thích nguồn. Ch. 4 dùng sơ đồ Modified SRResNet mới với các block liên tiếp, hai bước PixelShuffle và nhánh Bilinear cộng ở đầu ra. |
| F31, F39 | VERIFIED | Hình landmark tập trung vào mốc mắt, mũi và miệng. Bảng lựa chọn mô hình nằm trong Ch. 6 thay vì dẫn sang Kết luận. |
| F38, F41 | VERIFIED | Giới hạn đặt sau kết quả từng miền. Nhánh Face là một mục trong Natural Images. Kết luận tóm tắt kết quả chính và hướng mở rộng. |
| F42 | NEEDS FURTHER WORK | Manifest đã qua kiểm tra SHA256. Bảy đường dẫn cũ có bản xác minh hoặc commit lịch sử. Chuẩn bị vấn đáp là việc riêng. |
| Các mục còn lại | NOT REVIEWED | Giữ từng ý trong checklist chi tiết và nguyên văn để tiếp tục đối chiếu. |

Đợt sửa diễn đạt đã build và kiểm tra bản PDF 41 trang. Báo cáo đối chiếu số liệu với CSV và JSON hiện có. Trạng thái VERIFIED áp dụng cho đúng tiểu mục ghi trong từng dòng. Dấu vết build và kiểm tra được lưu tại [validation.json](../submission/report/validation.json).

## Định vị trong báo cáo hiện tại

Báo cáo hiện có 41 trang. Ba chương đầu nêu động lực, công trình liên quan và bài toán chung. Chương 4 trình bày Natural Images từ DIV2K đến kết quả và mở rộng FFHQ. Chương 5 đi từ IXI T1 đến kiến trúc 2.5D, kết quả và giới hạn. Chương 6 tập hợp giao diện, các phép đo và lựa chọn mô hình. Các số mục trong checklist chi tiết bên dưới vẫn đối chiếu với bản reviewer đã đọc.

- Natural Images bắt đầu ở trang PDF 9; hình generator ở trang 11 và CI NME ở trang 19.
- Brain MRI bắt đầu ở trang PDF 23; bảng kết quả chính ở trang 26 và CI gộp ở trang 41. Bảng ablation hai loss MRI ở trang PDF 27.
- Application and Deployment bắt đầu ở trang PDF 30.

## Quan hệ giữa các đầu việc

- **F01 → F02, F19, F20, F25, F43.** Định vị sản phẩm quyết định phạm vi Related Work, giao thức dữ liệu, mục đích của metric và ranh giới của các kết luận ứng dụng.
- **F08, F10, F15 → F09, F14, F24.** Xác nhận điều kiện của control, cách tính NME và nguồn số trước khi diễn giải hiệu ứng, vẽ phân bố hoặc dùng ví dụ mặt. F08g liên quan cách trình bày lựa chọn model trong web.
- **F05, F17 → F16, F18.** Thiết kế split xác định tập hợp mà kết quả MRI nói tới. Kiểm tra xếp hạng metric, khái quát sang site và quy kết nguyên nhân bằng các phép kiểm riêng. F20a quyết định phạm vi so sánh trong cùng điều kiện đầu vào.
- **F06 → F12, F23, F28, F41.** Tách đóng góp của loss liên quan đến lựa chọn checkpoint, giải thích động học GAN, thước đo cảm nhận và dung lượng dành cho nhánh mặt.
- **F07, F21 → F01 và phần triển khai.** Con số latency và bộ nhớ chỉ hỗ trợ những kết luận đã xác định rõ kích thước, precision, thiết bị và phạm vi đo. 
- **F36–F38, F39–F41.** Chốt các claim và số liệu kỹ thuật trước khi rút gọn Abstract, chỉnh giọng văn, gộp hạn chế, sửa tham chiếu hoặc đổi bố cục.

## Checklist chi tiết

### Đặt bài toán, tổng quan và dữ liệu

- [x] **F01 · C-1, B, I.1 · Cao — Tình huống sử dụng và tiêu chí thành công.** §1.1–1.2, §3.4, §5.7, §6.7, Kết luận. Reviewer muốn biết vì sao cần SR, ai dùng, dùng để xem hay đo và tiêu chí nào phù hợp. Hướng đã chốt là chọn ảnh → chọn model → xem trước → tải ảnh ×4. Đã kiểm tra liên kết từ nhu cầu đến metric chất lượng, latency và bộ nhớ. PDF phân biệt PNG MRI một lát ở web với ba lát lân cận của benchmark. Thể tích hoặc tác vụ lâm sàng cần bằng chứng riêng nếu được đưa vào phạm vi.
- [ ] **F02a–b · C-2, D · Cao — Related Work về MRI.** Ch. 2 và §5.5. **a.** Thảo luận tài liệu SR MRI đa độ phân giải và vị trí của 2D/2.5D/3D, ví dụ DCSRN. **b.** Tìm nguồn đúng về chi tiết giải phẫu giả do GAN trong MRI. Khi chốt, kiểm tra từng tài liệu có hỗ trợ đúng lập luận và đối chiếu với F19b.
- [ ] **F03a–f · C-3, I.3 · Vừa — Trích dẫn thành phần phương pháp.** §2.2, §5.5, Bibliography. Kiểm tra riêng **a.** FSIM, **b.** Charbonnier, **c.** FFT/frequency loss, **d.** spectral normalization, **e.** U-Net discriminator, **f.** EMA. Nguồn HFEN và cách giải thích L1/L2, LPIPS đã được reviewer nhận xét là đúng. Xác minh mỗi citation gắn đúng thành phần và xuất hiện ở nơi sử dụng.
- [x] **F04a–b · C-4, G · Vừa — Hai quan sát kỹ thuật thiếu bằng chứng.** §4.4 và §5.5.3(2). **a.** Reviewer thấy lập luận lệch lưới 1,5 pixel hợp lý, nhưng chưa thấy bảng/hình cho mức phạt trên 2,4 dB. **b.** Chưa thấy minh chứng BF16 SSIM sinh artifact lưới 4×4. Hỏi nhóm còn cấu hình, log hoặc cặp ảnh nào có thể truy vết. Khi chốt, ghi điều kiện và phạm vi của quan sát hoặc điều chỉnh mức khẳng định theo bằng chứng.
- [x] **F05 · C-5 · Vừa — Mô tả split.** Đối chiếu §4.4 với §5.5.3(4). Cụm “split strictly by patient ID and scanner site” dễ được hiểu là giữ hẳn site ngoài tập train. Xác minh split thực tế, dùng nhất quán đơn vị subject và vai trò của site stratification. Xem F17a.

### Loss, kiến trúc và ablation mặt

- [ ] **F06a–b · C-6, B, I.2 · Cao — Tách perceptual VGG và adversarial.** §5.3, §6.3. **a.** Reviewer thiếu đối chứng L1 + VGG với GAN tắt. **b.** Hiện có ít điểm vận hành để khảo sát perception–distortion, reviewer nêu quét trọng số hoặc nội suy checkpoint. Thảo luận khả năng tái dùng checkpoint, kiểm soát ngân sách và ý nghĩa của từng thiết kế. Khi xác minh, phân biệt quan sát trade-off với bằng chứng riêng cho tác động của một loss.
- [x] **F07a–b · C-7, H.6 · Vừa — Tính toán và bộ nhớ theo tầng.** §5.1.1, §5.6, Bảng 6.8. **a.** Reviewer ước tính khoảng 52% MACs ở LR và 48% sau upsample. **b.** Họ liên hệ peak VRAM với activation độ phân giải cao, ví dụ tensor 256×512×512 FP32 khoảng 268 MiB. Đối chiếu shapes, batch và precision với code. Kiểm tra cách phân bổ MACs và cách giải thích memory peak riêng.
- [ ] **F08a–c · C-8, E, H.10 · Cao — Thiết kế control mặt.** §5.4, Hình 6.3, §6.4.3. **a.** Đối chứng 20k và SRGAN-Face 50k khác lịch LR. Kết quả validation 20k gần 50k chưa thay cho test. **b.** So control với SRGAN thay đồng thời miền, D, L1 và VGG đa tầng. **c.** Reviewer đề nghị nhánh fine-tune FFHQ vẫn giữ adversarial loss. Hỏi còn checkpoint và log nào; chốt phạm vi quy kết theo thiết kế hoặc xác định điều kiện cần giữ cố định nếu chạy nhánh mới.
- [ ] **F08d–g · C-8, E, F, I.1–2 · Cao — Thống kê và mặc định web.** Bảng 6.4, Hình 6.5, §3.4. **d.** Hiệu NME trên 5.000 cặp cần paired bootstrap. Kiểm tra có kết quả từng case cho cả control hay không. **e.** Một seed mỗi cấu hình giới hạn đánh giá biến thiên giữa các lần train. **f.** Chênh lệch khoảng 2% ở LR 24/32 chưa đủ cho chữ “decisively”. **g.** Control hơn ở face PSNR, SSIM, face-LPIPS, DIV2K-LPIPS; SRGAN-Face hơn NME tổng, tập trung ở LR 12/16. Chốt tiêu chí sản phẩm nếu giữ model mặc định. CI theo ca và biến thiên giữa seed là hai câu hỏi riêng.
- [x] **F09a–b · C-9, A, J · Cao — Quy kết 63%/93%.** §6.4.3, Abstract và Kết luận. **a.** Hai tỷ lệ lấy hai so sánh có chung mốc SRGAN và SRResNet-995k không nằm trên đường can thiệp dẫn tới control. Reviewer phản đối cách đọc như phân rã cộng tính. **b.** Cơ chế adversarial texture jitter làm detector mất ổn định chưa được kiểm tra trực tiếp. Khi đối chiếu bản sửa, kiểm tra mọi lần lặp claim trong bài và phân biệt mức giảm quan sát được với cơ chế giả định.
- [ ] **F10a–b · C-10, F, H.11 · Vừa — Ý nghĩa của NME.** §4.2, §5.4.1, §6.1.2 và Hình 6.6. **a.** Tọa độ tham chiếu lấy từ detector trên HR. Ở LR 12 ảnh HR 48×48 được resize trước khi đưa vào detector. Kiểm tra chú thích “ground truth”. **b.** Điểm SR phát hiện kém tin cậy nhận lỗi 1, nên NME trộn tỷ lệ phát hiện và độ lệch tọa độ. Thảo luận cách lưu confidence/thất bại và tập điểm chung dùng để so sai số phát hiện thành công.
- [x] **F11a–b · C-11, D, H.8 · Vừa — Diễn giải discriminator.** §5.5.2 và §6.5.2. **a.** Đối chiếu quy ước BCE, giá trị D-loss 0,39–0,48 và xu hướng G-adv-loss. Kiểm tra cách lập luận nhất quán với nhánh Natural. **b.** Xác định bằng chứng cho claim U-Net D tránh bất ổn của BN-VGG D. Tiêu chí là diễn giải điều thực sự đo được và tách giả thuyết về ổn định khỏi kết luận đã kiểm tra.

### Sai khác số liệu, đối chiếu ảnh tự nhiên và mặt

- [x] **F12a–c · C-12a, E · Vừa — CI và chọn checkpoint Natural.** §3.3, §6.2–6.3, Bảng 6.1. **a.** CI riêng lẻ không cho biết CI của hiệu PSNR +2,3192 dB trên cùng ảnh. **b.** Nhóm chọn SRResNet theo PSNR và SRGAN theo LPIPS. Xem cách diễn giải xếp hạng. **c.** Kiểm tra dao động LPIPS quanh 145k trước khi gọi vùng đó là plateau ổn định. Đối chiếu per-image CSV, tập dùng chọn và tập dùng báo cáo.
- [x] **F13a–b · C-12b · Vừa — Plateau và lịch learning rate.** §6.2, §5.5.3(3), §6.5.2. **a.** Khả năng lịch SGDR kết thúc rất thấp giải thích checkpoint SRResNet gần cuối. **b.** Lịch cosine của MRI ảnh hưởng cách đọc plateau và kết luận về underfitting/memorization. Chốt phần nào là quan sát từ đường học và điều gì cần đối chứng mới.
- [ ] **F14a–c · C-12c, F · Vừa — Ví dụ overlay.** Hình 6.4, 6.6. **a.** Cùng ID 65003 được gắn LR 32 và LR 16. Kiểm tra ID, kích thước và metadata. **b.** 65000 có control 0,0343 so với SRGAN 0,0340, còn 65003 có control 0,0224 so với SRGAN-Face 0,0230; xem lại lời kết luận từ từng ví dụ. **c.** Thảo luận chọn mẫu theo phân vị và histogram hiệu NME cặp. Việc đó phụ thuộc dữ liệu từng case ở F08d.
- [x] **F15a–c · C-12d, G, I.1 · Thấp — Thống nhất số và cross-reference.** Bảng 6.2–6.4, Abstract, Kết luận. **a.** NME tổng 0,01834/0,01833. **b.** SRGAN LR 12 là 0,05958/0,05960. **c.** Kiểm tra tham chiếu Bảng 6.3 hay Bảng 6.2 trong §6.4.3. Chốt nguồn chuẩn cho mỗi con số và giải thích nếu hai lượt đo thực sự khác nhau.

### Phạm vi kết luận MRI và benchmark hệ thống

- [x] **F16 · C-12, A, J · Cao — Claim thắng mọi metric.** §6.5.1(4), Bảng 6.5–6.6. DISTS của zero-shot SRGAN thấp hơn SRResNet-MRI ở Guy’s và HH. Bảng tổng có phản ví dụ DISTS và LPIPS. Kiểm tra từng phương pháp, metric, hướng tốt/xấu và site trước khi chốt phạm vi câu kết luận.
- [ ] **F17a–b · C-13, F · Cao/Vừa — Bệnh nhân giữ lại theo site và độ bất định.** §4.4, §6.5, Bảng 6.6 và Hình 6.9. **a.** Cả ba site có trong train, nên “unseen clinical sites” không khớp với thí nghiệm. Leave-one-site-out là thiết kế reviewer nêu cho câu hỏi khác. **b.** IOP có 8 bệnh nhân và chưa có CI theo site. Kiểm tra cả chữ trong hình và caption, rồi thảo luận báo cáo khoảng bất định hoặc giới hạn của cỡ mẫu.
- [ ] **F18a–b · C-14, D, E · Cao — Diễn giải chênh lệch +1,13 dB.** Abstract, §5.5, §6.5 và Kết luận. **a.** So sánh gộp domain, 2.5D, kênh, loss, EMA, batch và ngân sách. Reviewer gợi ý các nhánh 2D L1, thêm loss tần số, 2.5D rồi EMA. **b.** Thử [z,z,z] với cùng trọng số đo độ nhạy khi thiếu lát lân cận; câu hỏi so với model 2D/3D huấn luyện riêng cần thiết kế phù hợp. Xác minh mỗi phát biểu gắn đúng phép so sánh.
- [ ] **F19a–d · C-15, D, F, H.15 · Cao — Metric và độ tin cậy giải phẫu.** §2.2, §5.5.2, §6.5 và các hình MRI. **a.** Xác định feature backbone của loss, LPIPS, DISTS và việc DISTS dùng để chọn checkpoint. **b.** Kiểm tra [21,22] nghiên cứu artifact tái tạo hay ảo giác GAN. **c.** Đối chiếu claim sắc nét với HFEN, FSIM, crop MAE và khả năng thêm đánh giá độc lập, như Dice hoặc reader study. **d.** Thảo luận ca lỗi nặng theo tiêu chí xác định trước, ngoài ví dụ IXI363 z=59. Ghi rõ phạm vi mà metric hiện tại hỗ trợ.
- [x] **F20a–c · C-16, F, I.1 · Vừa — Điều kiện so sánh baseline MRI.** §4.4, Bảng 6.5–6.6, Kết luận. **a.** Zero-fill nhận LR từ cắt k-space. Các hàng chính nhận LR bicubic. **b.** Truy cách chuyển đầu ra RGB của zero-shot về ảnh xám cho metric. Reviewer đề xuất luminance. **c.** Xem lại việc nêu zero RGB drift cho đầu ra vốn một kênh như thành tựu. Kiểm tra bảng, caption, code đánh giá và Kết luận cùng mô tả thống nhất.
- [ ] **F21a–c · C-17, B, F · Vừa — Precision và nguồn biến thiên latency.** §6.6, Bảng 6.7–6.9. **a.** MRI đo BF16 ở 64×64, các hàng khác FP32 và kích thước khác. Giả thuyết kernel launch overhead và ngoại suy 1,9 ms cần được nhận diện đúng là ước tính. **b.** Chưa kiểm tra chất lượng MRI BF16 so với FP32. **c.** Khoảng chênh 7% ở RTX 2050 không có log nhiệt/thứ tự thực nghiệm để quy cho thermal throttling. Xác minh điều kiện đo, dữ liệu thô và mức kết luận cho từng ý.
- [ ] **F21d–f · C-17, B · Vừa — Tiling, số phần tử và phủ cấu hình.** §6.6, Bảng 6.8–6.9. **d.** Thiếu peak full ở 384×512. Tại 256×256 có trade-off khoảng 2,3× latency so với khoảng 12% memory. **e.** Kiểm tra 9,44 triệu phần tử ở 384×512 và khoảng 3,15 triệu ở 256×256. **f.** MRI chỉ có benchmark RTX 4090; thảo luận nhu cầu đo RTX 2050 theo mục tiêu triển khai. Tách so sánh đo trực tiếp và mức suy ra.

### Các nhận xét bổ sung về phương pháp và đánh giá

- [x] **F22a–b · D, H.5 · Vừa — Batch normalization.** §5.1–5.3. **a.** Giải thích vì sao bỏ BN khỏi G theo kiến trúc thực thi. **b.** Giải thích vì sao D có BN và kiểm tra thống kê batch khi cập nhật G, cùng chế độ D thực sự dùng.
- [ ] **F23a–c · D, H.7 · Vừa — Non-saturating GAN và giai đoạn đầu.** §5.3 và Hình 6.1. **a.** Giải thích gradient của non-saturating loss. **b.** Truy căn cứ chọn hệ số adversarial 0,005. **c.** Giải thích và giới hạn cách đọc PSNR rơi khoảng 2,5 dB trong 5k update đầu. Phân biệt động học đã đo với dự đoán từ lý thuyết.
- [ ] **F24 · D · Vừa — Heatmap và mức phân giải.** §5.4, §6.4.3. Thảo luận cơ chế tại sao tác dụng có vẻ tập trung ở LR 12, còn LR 24/32 khác. Kết nối F08, F09 và F10 để tránh gán chắc cho heatmap từ kết quả gộp.
- [ ] **F25 · D, H.12 · Vừa — Degradation MRI.** §4.4, Ch. 7. Giải thích bicubic trên ảnh độ lớn, mất dải tần khi cắt k-space, Gibbs ringing và những yếu tố như nhiễu Rician trong giới hạn mô phỏng. Nối với F04a, F20 và F43a.
- [ ] **F26 · E · Vừa — Baseline công khai.** Ch. 2, Bảng 6.1. Thảo luận có thêm ESRGAN/Real-ESRGAN pretrained để kiểm tra mức hợp lý hay không. Nếu có, ghi điều kiện LR, domain, precision và metric để diễn giải được sự tương đương.
- [ ] **F27 · E · Vừa — So sánh công bằng giữa các track.** Bảng 5.2, §5.5, Ch. 6. Kiểm tra batch, ngân sách, EMA, precision và tiêu chí chọn model. Chốt phép so sánh nào có cùng protocol và phép nào chỉ mô tả kết quả của hai pipeline.
- [ ] **F28a–c · E, H.9 · Vừa — Bộ metric và đánh giá Natural.** §6.1, Bảng 6.1/6.5, §6.8. **a.** Giải thích lựa chọn metric khác nhau giữa hai track, gồm DISTS/HFEN/FSIM trong MRI. **b.** Reviewer nêu NIQE/PI/FID như các hướng bổ sung. Kiểm tra chỉ số nào thực sự phù hợp với câu hỏi. **c.** Thảo luận đánh giá người dùng hoặc MOS nhỏ nếu muốn kết luận về cảm nhận của người xem.

### Các hình, bảng và trình bày

- [x] **F29a–b · F, I.3 · Thấp — Sơ đồ kiến trúc.** Hình 5.1–5.4, Bảng 5.1. **a.** Kiểm tra cách người đọc phân biệt sơ đồ Ledig có BN/PReLU với bản triển khai và bảng đối chiếu hiện có. **b.** Kiểm tra kênh, vị trí PixelShuffle và LeakyReLU trên Hình 5.2.
- [ ] **F30a–b · F · Vừa — Crop ảnh Natural.** Hình 6.2, §6.3. **a.** Kiểm tra khả năng xem crop và inset. **b.** Xác định từng vùng/artifact cần bình luận và bảo đảm so cùng tọa độ.
- [x] **F31 · F · Vừa — Kích thước điểm landmark.** Hình 6.6. Đọc hình ở kích thước in, kiểm tra điểm và chú giải. Nhãn pseudo-GT, ID và tiêu chí chọn mẫu thuộc F10a và F14.
- [x] **F32a–b · F · Vừa — Trục và chữ Hình 6.7.** **a.** Xem cách SSIM ×30 dùng chung trục PSNR. Cân nhắc trục phụ hoặc ô riêng. **b.** Kiểm tra khả năng đọc nhãn ở kích thước trang báo cáo.
- [x] **F33 · F · Vừa — Error map MRI.** Hình 6.8–6.9. Kiểm tra cùng dải màu, hệ số khuếch đại 5×, cách đọc thang sai số và khả năng so các crop. Ca lỗi nặng thuộc F19d, tên site thuộc F17a.
- [x] **F34a–b · F · Vừa — Bảng kết quả MRI.** Bảng 6.5. **a.** Quy ước bold/underline và việc các hàng dùng đầu vào khác nhau phải dễ đọc. **b.** Thảo luận CI cho các cột chính bằng dữ liệu subject-level. Hàng zero-fill khác degradation thuộc F20a. CI theo site thuộc F17b.
- [ ] **F35 · F, I.3 · Thấp — Khoảng trắng.** Kiểm tra bản in và vị trí float quanh trang cũ 12 và 22. Mục tiêu là đọc hình/bảng cùng đoạn tham chiếu mà vẫn giữ chữ đủ lớn.
- [x] **F36 · G, I.3 · Thấp — Dung lượng Abstract.** Reviewer ước lượng khoảng 1,3 trang và muốn 200–250 từ, 3–4 số chính. Bản repo khi rà soát là một trang in với khoảng 460 từ theo khoảng trắng. Chốt claim kỹ thuật trước, rồi kiểm tra số từ và những gì người đọc cần biết.
- [x] **F37 · G, I.3 · Thấp — Giọng văn.** Rà “clear, honest causal decomposition”, “decisively validates”, “rigorous” và các cách tự đánh giá tương tự. Sửa phần văn phong cùng các mã kỹ thuật tương ứng, nhất là F08f, F09, F16–F19.
- [x] **F38 · G, I.3 · Thấp — Hạn chế lặp lại.** §3.1–3.3, §6.7–6.8, Ch. 7. Thảo luận câu nào cần đứng cạnh claim và câu nào nên gom về một mục hạn chế để tránh lặp.
- [x] **F39 · G · Thấp — Tham chiếu xuôi.** §6.7 dẫn Bảng 7.1 trước Kết luận. Kiểm tra vị trí phù hợp và tính nhất quán sau khi phân trang lại. Tham chiếu Bảng 6.2/6.3 thuộc F15c.
- [x] **F40 · G, I.3 · Vừa — Ký hiệu loss MRI.** Eq. 5.13–5.14 ở §5.5.2. Đối chiếu công thức với code và ghi rõ Charbonnier, FFT, SSIM được dùng ở từng giai đoạn. Kiểm tra cùng một ký hiệu có cùng nghĩa ở mọi nơi nó xuất hiện.
- [x] **F41 · A, G, J · Vừa — Trọng tâm FFHQ.** §2.3, §4.2–4.3, §5.4, §6.4. Reviewer ước khoảng 8 trang và lo phần mở rộng chiếm chỗ của phân tích VGG/adversarial. Xem phần nào cần cho sản phẩm và kết quả, phần nào có thể đưa vào phụ lục sau khi chốt F06/F08/F09.

### Xác minh yêu cầu môn học, phạm vi và vấn đáp

- [ ] **F42 · G, H · Xác minh — Truy vết bằng chứng và vấn đáp.** Reviewer nói rõ chưa có bằng chứng để kết luận về AI. Họ đề nghị nhóm giải thích quy trình và các quan sát cụ thể. Chuẩn bị log, config, hình, phép tính và người phụ trách cho các mục cần vấn đáp, đặc biệt F04 và F08–F21.
- [ ] **F43a–b · B, E · Vừa — Phạm vi đại diện và protocol chuẩn.** §3.1, §4.4, §6.1 và §6.7–6.8. **a.** Phân biệt LR mô phỏng từ nguồn ảnh thật với đầu vào ngoài đời từ quá trình chụp hoặc thu nhận khác. **b.** Ghi giao thức đầy đủ, gồm RGB, clipping, crop/shave và tập ảnh, trước khi so số liệu với literature.
- [ ] **F44 · B · Xác minh — Trùng đề tài.** Reviewer không xác minh được. Đối chiếu danh sách đăng ký chính thức nếu nhóm có quyền truy cập.
- [ ] **F45a–b · B · Xác minh — Phân công và quy cách nộp.** **a.** Bìa cho biết thành viên. Kiểm tra cần công bố vai trò và đóng góp theo yêu cầu môn học hay không. **b.** Lấy hướng dẫn chính thức về cấu trúc, file cần nộp và định dạng trước khi xác nhận tuân thủ.
- [ ] **F46a–b · Giới hạn đầu review và B · Xác minh — Phạm vi nhận xét.** **a.** Reviewer chỉ có mô tả Track 1 và dòng đề tài 28, vì vậy điểm/đánh giá rubric là tạm thời. **b.** Reviewer không kiểm tra trực tiếp repo, code hoặc checkpoint. Báo cáo hiện dẫn repo và SHA256 trong Phụ lục A. Khi cần, đối chiếu các phát biểu với code, manifest, config và kết quả có phiên bản.

### Bản đồ 15 câu vấn đáp

| Câu nguồn | Điều cần chuẩn bị | Mã hoặc mục |
| --- | --- | --- |
| H.1 | Vì sao SRGAN có PSNR gần bicubic, SSIM thấp hơn nhưng LPIPS tốt hơn, và “tốt” theo mục tiêu nào. | F06, F28, §6.3 |
| H.2 | Chứng minh L1/L2 liên quan đến trung vị/trung bình có điều kiện và minh họa trường hợp đa mốt. | §2.2, phần reviewer xác nhận |
| H.3 | Tính receptive field 35 LR pixel, xét halo khi giảm 16 block xuống 8. | §5.6, F07/F21 |
| H.4 | Phép đổi shape của PixelShuffle và lý do chọn thay transposed convolution. | §5.1, F29b |
| H.5 | Lý do dùng/bỏ BN và tác động chế độ D khi cập nhật G. | F22 |
| H.6 | MACs theo tầng và activation chi phối peak VRAM. | F07 |
| H.7 | Non-saturating loss, hệ số 0,005 và dự đoán khi tăng adversarial weight. | F23 |
| H.8 | Cách đọc D-loss và G-adv-loss, điều kiện để nói về cân bằng. | F11 |
| H.9 | Hệ quả của chọn và báo cáo theo LPIPS, cách bổ sung bằng chứng cảm nhận. | F12b, F28 |
| H.10 | Các khác biệt giữa control 20k và model 50k, thí nghiệm tách heatmap. | F08, F09 |
| H.11 | Vì sao NME có thể giảm do detector dễ chạy hơn dù LPIPS tăng. | F10 |
| H.12 | LR bicubic so với thu nhận MRI và ý nghĩa zero-fill. | F04a, F20a, F25 |
| H.13 | Các yếu tố góp vào +1,13 dB và thiết kế đối chứng. | F18 |
| H.14 | FG-ROI PSNR khác full-FOV PSNR thế nào. Tính ảnh hưởng tỷ lệ nền. | §4.4, §6.5, F19 |
| H.15 | Kiểm tra độ đúng giải phẫu bên cạnh DISTS bằng đánh giá cấu trúc/downstream. | F02b, F19 |

## Nguyên văn feedback

Nội dung bên dưới được chép từ tệp người dùng gửi. Các đánh giá và lựa chọn của nhóm được ghi ở phần checklist phía trên.

# Đánh giá báo cáo cuối kỳ IT3320E – Đề tài 28: SISR cho ảnh tự nhiên và ảnh y tế (SRResNet / SRGAN ×4)

**Giới hạn của lần review này:**
- Tôi chỉ có phần mô tả Track 1 và dòng đề tài 28 (DIV2K & IXI Brain MRI; PSNR, SSIM, LPIPS), không có rubric chấm điểm hay yêu cầu cấu trúc báo cáo chi tiết. Đây là review tạm thời (provisional).
- Tôi không truy cập được repo, code hay checkpoint, nên mọi điều liên quan đến code đều là "Cannot Verify".
- Tôi đã tự tính lại nhiều con số (số tham số, GMACs, các tỷ lệ phần trăm, số lát cắt, receptive field). Phần lớn **khớp**, kể cả 1,517,571 tham số, 10.39 GMACs và bán kính receptive field 35 px. Các lỗi tôi nêu dưới đây là lỗi lập luận, thiết kế thí nghiệm, nhãn hình và overclaim, không phải lỗi số học.

---

## A. Executive Assessment

**Ấn tượng chung.** Báo cáo có chất lượng kỹ thuật cao so với mặt bằng đồ án môn học, chặt chẽ về quy trình và rất ý thức về giới hạn. Điểm yếu nằm ở lập luận nhân quả và kết luận. Một số claim vượt quá bằng chứng, một số claim bị chính bảng số của nhóm bác bỏ. Phần "ablation" bị confound, và trọng tâm bị lệch sang mở rộng khuôn mặt (FFHQ), vốn nằm ngoài đề tài 28.

**Điểm mạnh chính**
- Tách split rõ ràng: DIV2K có internal validation riêng, FFHQ có train/val/test riêng, IXI chia theo bệnh nhân (464/57/60), không rò rỉ lát cắt.
- Dùng bootstrap CI cấp subject cho MRI, báo cáo thêm FG-ROI để tránh PSNR bị thổi phồng bởi nền đen.
- Dùng bộ đánh giá landmark độc lập (WFLW-98) với bộ hướng dẫn huấn luyện (FAN-68).
- Có kiểm chứng tiled-vs-full bằng số, kèm phân tích receptive field. Tôi tính lại bán kính = 1 + 32 + 1 + 0.5 + 0.25 + 0.25 = 35 LR-px, đúng.
- Minh bạch về các khác biệt trong tiêu chí chọn checkpoint, về "không phải test set chính thức", và về việc không chứng minh danh tính hay lâm sàng.
- Có repo, SHA256 checkpoint, evidence manifest.

**Điểm yếu chính**
1. Claim sai so với bảng của chính nhóm: "SRResNet-MRI vượt mọi baseline zero-shot trên mọi metric ở cả ba máy quét" (xem C-12).
2. "Generalization trên unseen clinical sites" trong khi split được stratify theo site, nên cả ba site đều có mặt trong train (C-13).
3. Ablation khuôn mặt bị confound, phân rã "63%/93%" không hợp lệ về logic, không có kiểm định thống kê (C-8, C-9).
4. So sánh SRResNet-MRI với SRResNet-DIV2K gộp quá nhiều thay đổi (domain, 2.5D, loss, EMA, ngân sách), nên +1.13 dB không quy được cho "huấn luyện đúng miền" (C-14).
5. Thiếu ablation tách VGG loss khỏi adversarial loss, đúng thứ đề tài yêu cầu (C-6).
6. Đánh giá "perceptual" gần như hoàn toàn dựa trên các metric cùng họ VGG/ImageNet. Với MRI, DISTS còn được dùng để chọn checkpoint nên vòng lặp tự đánh giá (C-15).
7. Related Work không có tài liệu về SR y tế, dù tiêu đề báo cáo có "Medical".
8. Mục tiêu "formulate a real-world problem" của Track 1 được viết quá sơ sài.

**Sẵn sàng nộp chưa?** Chưa nên nộp nguyên trạng. Các lỗi trong mục I.1 đều sửa được mà không cần huấn luyện lại nhiều.

**Điểm tạm thời: 7.5/10**

| Thành phần | Nhận xét | 
|---|---|
| Tuân thủ đề bài | ~8.5: đủ DIV2K + IXI, đủ metric, có latency/memory. Trừ điểm vì phần formulate bài toán yếu và scope lệch |
| Đúng đắn kỹ thuật | ~7: công thức và số liệu đúng, nhưng một số diễn giải nhân quả sai hoặc thiếu căn cứ |
| Thực nghiệm | ~7: split tốt, CI tốt, nhưng thiếu ablation đúng trọng tâm, confound, đơn seed |
| Viết/trình bày | ~6.5: abstract quá dày số, tự khen ("honest", "decisively validates"), một số lỗi nhãn hình |

Tôi không cộng điểm cho độ dài hay số lượng metric. Điểm cộng đến từ tính cẩn trọng thực sự (split, CI, kiểm chứng số).

---

## B. Assignment Compliance Matrix

| Yêu cầu | Bằng chứng trong báo cáo | Đánh giá | Nhận xét |
|---|---|---|---|
| Đề tài 28: SRResNet + SRGAN ×4 | Ch.5.1–5.3, Bảng 5.2 | Satisfied | Generator khớp BasicSR MSRResNet (tôi đã đối chiếu số tham số) |
| Perceptual VGG loss + adversarial loss | Eq. 5.4–5.7 | Satisfied (cài đặt) | Nhưng không có ablation tách hai thành phần, nên phân tích chỉ Partially |
| Dataset DIV2K & IXI Brain MRI | Ch.4.1, 4.4 | Satisfied | IXI T1 581 volume, tổng số lát và site đều khớp nhau |
| Metric PSNR, SSIM, LPIPS | Bảng 6.1, 6.5 | Satisfied | Giao thức tự định nghĩa (RGB, không shave), không so được với literature, nhóm đã tự nêu |
| Formulate real-world problem | Ch.1.1 (một đoạn ngắn) | Partially Satisfied | Không có bối cảnh lâm sàng (rút ngắn thời gian quét, MRI trường thấp…), không có ràng buộc triển khai thực tế |
| Tải và tiền xử lý dataset cụ thể | Ch.4 | Satisfied | Chi tiết, có kiểm tra pairing/hash |
| Adapt/fine-tune kiến trúc | Ch.5.3–5.5 | Satisfied | Vượt yêu cầu |
| Chỉ số thực tế: latency, memory, domain-specific accuracy | Bảng 6.7–6.9, Bảng 6.5–6.6 | Mostly Satisfied | MRI chỉ đo BF16 trên 4090, không đo trên RTX 2050; so sánh giữa các hàng không cùng precision |
| Chứng minh giá trị thực tiễn bằng dataset đại diện + metric chuẩn | Ch.6, web app | Partially Satisfied | Chỉ có LR mô phỏng bicubic; "chuẩn" ở đây là giao thức riêng |
| Không trùng đề tài | — | Cannot Verify | |
| Phân công đóng góp, quy cách nộp | — | Cannot Verify | Tôi không thấy mục phân công trong báo cáo |

---

## C. Detailed Technical Review

### Ch.1–2: Introduction và Related Work

**C-1 | Ch.1.1 | MAJOR.** Mục motivation chỉ có vài câu về "người dùng thích chi tiết mịn hay khuôn mặt nhất quán". Đây là yêu cầu cốt lõi của Track 1 nhưng không có bài toán thực tế nào được xác lập, đặc biệt cho MRI (vì sao cần SR, ai dùng, sai số nào chấp nhận được). *Sửa:* thêm 1–2 đoạn nêu use-case cụ thể và tiêu chí thành công, ví dụ "ảnh được dùng để xem hay để đo thể tích", vì hai mục đích này cần tiêu chí khác nhau.

**C-2 | Ch.2 | MAJOR.** Related Work không có tài liệu SR cho MRI, ví dụ các hướng 3D/2.5D như DCSRN và các hướng SR đa độ phân giải. Cũng không có nghiên cứu về hallucination của GAN trong ảnh y tế. Một nửa tiêu đề báo cáo là "Medical". *Sửa:* thêm mục "SR cho ảnh y tế" và định vị 2.5D của nhóm so với 2D và 3D.

**C-3 | Ch.2.2, 5.5, Bibliography | MODERATE.** Thiếu trích dẫn cho nhiều thành phần dùng trực tiếp: FSIM, Charbonnier loss, FFT/frequency loss, spectral normalization, U-Net discriminator gốc, EMA. HFEN được trích đúng gốc [19]. Nhận xét ở Ch.2.2 về L1/L2 (median/mean có điều kiện) và về Blau & Michaeli (LPIPS là full-reference, không phải distributional) là **đúng**.

### Ch.3–4: Formulation và dữ liệu

**C-4 | Ch.4.4 | MODERATE.** Nhóm nêu hai "phát hiện phương pháp luận": FFT center-crop lệch 1.5 pixel so với bicubic center-aligned, và bicubic bị phạt > 2.4 dB. Lập luận hình học (4m so với 4m+1.5) hợp lý. Tuy nhiên **không có bằng chứng** nào trong báo cáo (bảng hoặc hình) cho con số 2.4 dB. Tương tự, claim ở Ch.5.5.3 rằng SSIM trong bf16 gây "artifact lưới 4×4" không có hình minh chứng. *Sửa:* thêm một bảng nhỏ hoặc hình, hoặc hạ giọng thành "chúng tôi quan sát".

**C-5 | Ch.4.4 so với Ch.5.5.3(4) | MODERATE.** Ch.4.4 nói chia stratified theo site (cả ba site đều có trong train). Ch.5.5.3(4) lại viết "split strictly by patient ID **and scanner site**", dễ hiểu thành site-disjoint. Hai câu mâu thuẫn nhau về nghĩa. Xem thêm C-13.

### Ch.5: Phương pháp

**C-6 | Ch.5.3 / toàn báo cáo | MAJOR.** Đề tài nhấn mạnh *perceptual VGG loss và adversarial loss*, nhưng không có mô hình nào chỉ dùng "L1 + VGG" (không GAN), cũng không có quét λ_adv hay λ_VGG. Với kết quả hiện tại, nhóm không thể nói cái gì tạo ra LPIPS thấp (VGG hay D), cũng như không vẽ được đường perception–distortion thực sự. Hiện chỉ có hai điểm vận hành (SRResNet và SRGAN). *Sửa:* thêm ít nhất một mô hình "SRResNet + VGG" (có thể fine-tune ngắn) và/hoặc nội suy trọng số mạng kiểu ESRGAN để vẽ đường cong.

**C-7 | Ch.5.1.1 | MODERATE (nội dung chưa đủ).** Nhóm viết rằng xử lý residual body trước khi upsample giúp convolution chạy trên feature map nhỏ. Theo tính toán của tôi từ kiến trúc: ~52% MACs nằm ở độ phân giải LR (conv_first, body, upconv1), còn ~48% nằm sau upsample (upconv2, conv_hr, conv_last). Về bộ nhớ, các activation sau upsample chiếm áp đảo (một tensor 256×512×512 float32 ≈ 268 MiB), khớp với peak 598.5 MiB ở Bảng 6.8. Phát biểu "tiết kiệm nhờ làm việc ở LR" chỉ đúng một phần. *Sửa:* tách tính toán và bộ nhớ theo từng giai đoạn của mạng.

**C-8 | Ch.5.4, 6.4.3 | MAJOR (thiết kế ablation).** Điểm này nhóm tự gọi là "controlled ablation", nhưng:
- Control chạy 20k update, SRGAN-Face chạy 50k, và lịch learning rate khác nhau. Hình 6.3 gợi ý NME validation ở 20k xấp xỉ 50k, nhưng đó là validation, chưa phải bằng chứng trên test.
- Control đổi cùng lúc nhiều thứ so với SRGAN: miền dữ liệu, bỏ D, khôi phục L1 mạnh, thêm VGG đa tầng. Do đó "FFHQ domain fine-tuning" chỉ là một nhãn gộp.
- Thiếu một nhánh kiểm soát rõ ràng cho yếu tố adversarial: fine-tune trên FFHQ **vẫn giữ** adversarial loss.
- Mỗi cấu hình chỉ một lần chạy (một seed), và không có CI cho hiệu NME dù có sẵn 5,000 cặp. Việc này làm được bằng paired bootstrap.
- Chênh lệch ở LR 24/32 (0.01417 so với 0.01446; 0.01028 so với 0.01044) chỉ ~2% nhưng bị mô tả là "decisively validates". Đây là overclaim.
- Control Pareto-tốt hơn SRGAN-Face trên PSNR (25.58 so với 25.37), SSIM (0.7986 so với 0.7909), face-LPIPS (0.10345 so với 0.10811) và DIV2K-LPIPS (0.1335 so với 0.1364). SRGAN-Face chỉ thắng NME (−4.5% tổng, chủ yếu ở LR 12/16). Việc dùng SRGAN-Face làm mặc định (Ch.3.4) chưa được bảng này ủng hộ.

**C-9 | Ch.6.4.3 (các mục 1–2), Abstract | MAJOR.** Phát biểu "bỏ adversarial giải thích 63%" và "fine-tune FFHQ không heatmap giải thích 93%" **không phải phân rã cộng tính**. Đây là hai can thiệp khác nhau cùng so với SRGAN (−25.3% khi chuyển sang SRResNet, −37.3% khi chuyển sang control), chúng chồng lấn, và 63% + 93% > 100%. Hơn nữa SRResNet-995k không nằm trên đường đi từ SRGAN tới control. Câu "xác nhận rằng adversarial texture jitter làm mất ổn định định vị landmark" là cơ chế **chưa được kiểm chứng trực tiếp** (ví dụ chưa đo độ biến thiên vị trí landmark theo dịch chuyển nhỏ của đầu vào). Câu mở đầu "clear, honest causal decomposition" là tự đánh giá, nên bỏ đi. *Sửa:* trình bày theo dạng "giảm NME so với SRGAN của từng cấu hình" và tránh ngôn ngữ nhân quả.

**C-10 | Ch.6.1.2, 5.4.1 | MODERATE.** NME được tính so với landmark do detector dự đoán trên ảnh HR (pseudo-label), trong khi ở LR 12 thì "HR" chỉ là ảnh 48×48 phóng lên 256. Hình 6.6 gọi chúng là "HR ground truth", chưa chính xác. Ngoài ra:
- Điểm SR bị không tin cậy sẽ nhận sai số 1, nên ảnh mượt (peak heatmap rõ hơn) có thể hạ NME nhờ **tỷ lệ detector thành công** chứ không chắc nhờ hình học chính xác hơn. Nhóm đã tự nhận rằng làm mượt giúp detector (Ch.6.4.2), nhưng không tách hai hiệu ứng.
- Cần báo cáo tỷ lệ thất bại và NME chỉ trên các điểm phát hiện thành công.

**C-11 | Ch.5.5.2, 6.5.2 | MODERATE (diễn giải GAN).** Báo cáo cho rằng discriminator "equilibrium ổn định (D-loss ≈ 0.39–0.48)". Với BCE, một D không phân biệt được sẽ cho loss ≈ ln 2 ≈ 0.69. D-loss 0.4 nghĩa là D vẫn phân biệt tốt hơn ngẫu nhiên, và theo Hình 6.7 (đọc bằng mắt) G-adv-loss tăng từ ~1.2 lên ~1.8, tức D dần mạnh hơn. Cần diễn giải thận trọng hơn. Ở phần ảnh tự nhiên nhóm lại *không* suy ra độ ổn định từ đường D-loss, nên cách xử lý giữa hai track không nhất quán. Thêm nữa, câu "U-Net D tránh bất ổn của BN-VGG D" chưa được thử nghiệm.

### Ch.6.1–6.3: Đánh giá DIV2K

**C-12a | Ch.6.3 | MODERATE.** CI được báo cho từng phương pháp riêng rẽ; "SRResNet hơn Bicubic 2.3192 dB" cần CI của **hiệu cặp** (paired). Ngoài ra, SRResNet được chọn theo PSNR và SRGAN theo LPIPS, nên "SRResNet thắng PSNR/SSIM, SRGAN thắng LPIPS" là điều gần như được định sẵn bởi tiêu chí chọn. Hình 6.1 giúp giảm lo ngại này, nhưng LPIPS dao động ±0.003 quanh điểm chọn (0.1312, 0.1348, 0.1311, 0.1343), nên "stable plateau" là diễn giải hơi mạnh: điểm min nằm trong nhiễu.

**C-12b | Ch.6.2 | MODERATE.** Claim "train thêm không cải thiện nên không phải do sai lệch" bị lẫn với lịch learning rate: SGDR kết thúc ở 1e-7, nên SRResNet chọn 995k (gần như checkpoint cuối) là hệ quả của lịch chứ không phải "bão hòa". Tương tự với MRI: cosine 2e-4 → 1e-6 trong 60k update tự gây plateau, nên không thể kết luận "tránh underfitting và memorization" (Ch.5.5.3 mục 3).

### Ch.6.4: Khuôn mặt

**C-12c | Hình 6.4 và 6.6 | MODERATE.** Hình 6.4 ghi ID 65003 có LR side 32. Hình 6.6 ghi 65003 là "LR 16 → 64". Hai chú thích mâu thuẫn. Theo quy tắc chu kỳ 12/16/24/32 thì có vẻ 6.6 sai, nhưng cần nhóm kiểm lại. Thêm nữa, hai ví dụ trong Hình 6.6 không ủng hộ kết luận của chú thích: ở 65000 control (0.0343) tệ hơn cả SRGAN gốc (0.0340); ở 65003 control (0.0224) tốt hơn SRGAN-Face (0.0230). Hai mẫu đơn lẻ không thể minh họa tác động của heatmap.

**C-12d | Bảng 6.2, 6.3, 6.4 | MINOR.** NME SRGAN-Face là 0.01834 ở Bảng 6.2 nhưng 0.01833 ở Bảng 6.4, abstract và kết luận. SRGAN ở LR 12 là 0.05958 so với 0.05960. Nhóm đã ghi chú "cross-check", nhưng cần chọn một nguồn số và giải thích nếu do tính không tất định. Ở Ch.6.4.3, "Bảng 6.3" nên là Bảng 6.2.

### Ch.6.5: MRI

**C-12 | Ch.6.5.1 mục 4 | MAJOR.** Câu "SRResNet-MRI outperforms all classical and zero-shot baselines on **every metric** across all three scanners" bị Bảng 6.6 bác bỏ: DISTS của SRGAN-DIV2K zero-shot (0.1587 Guy's, 0.1590 HH) **thấp hơn** SRResNet-MRI (0.1707, 0.1685). Ở Bảng 6.5 tổng thể, SRGAN-DIV2K cũng có DISTS (0.1589) và LPIPS (0.1127) tốt hơn SRResNet-MRI (0.1681 và 0.1511). Cần sửa thành "mọi metric *fidelity*" hoặc chỉ rõ phạm vi.

**C-13 | Hình 6.9, Ch.6.5.1 mục 4, Bảng 6.6 | MAJOR.** Tiêu đề hình ghi "Unseen Clinical Sites" và nhóm gọi là "multi-site generalization". Nhưng split được stratify theo site (Ch.4.4), nên cả Guy's, HH và IOP đều có bệnh nhân trong tập train. Đây là hiệu năng **theo site trên bệnh nhân chưa thấy**, không phải khái quát hóa sang máy quét mới. Muốn claim generalization cần leave-one-site-out. Ngoài ra IOP chỉ có n = 8 bệnh nhân và Bảng 6.6 không có CI.

**C-14 | Ch.6.5 và Abstract | MAJOR.** +1.13 dB giữa SRResNet-MRI và SRResNet-DIV2K gộp: miền dữ liệu, đầu vào 2.5D so với 2D, loss (Charbonnier+FFT+SSIM so với L1), EMA, batch/ngân sách, số kênh. Nhóm tự nhận rằng thí nghiệm [z, z, z] chỉ đo độ nhạy OOD chứ không chứng minh 2.5D tốt hơn (đúng, và đó là lập luận trung thực). Tuy nhiên, câu "domain-trained surpasses" vẫn bị đọc như một kết luận về *domain training*. *Sửa:* ablation tăng dần: (a) DIV2K → fine-tune MRI 2D, L1; (b) MRI 2D từ đầu, L1; (c) + loss tần số; (d) + 2.5D; (e) + EMA.

**C-15 | Ch.5.5.2, 6.5 | MAJOR (độ tin cậy của metric).** DISTS, LPIPS và shallow-VGG19 loss đều dựa trên đặc trưng ImageNet-VGG/AlexNet, DISTS lại là tiêu chí chọn checkpoint Stage II. Nhóm đã nêu hạn chế này, nhưng các con số headline (−45.8% DISTS, −61.5% LPIPS) vẫn được dùng như bằng chứng cải thiện. Các nghiên cứu [21, 22] bàn về artifact tái tạo, không phải ảo giác (hallucination) do GAN, nên việc ngoại suy cần nói rõ. Thêm nữa, HFEN và FSIM của SRGAN-MRI **không** tốt hơn SRResNet-MRI (0.4447 so với 0.4034), trong khi MAE crop cao hơn, nên "sắc nét hơn" chưa đồng nghĩa "đúng giải phẫu hơn". *Sửa:* thêm một đánh giá không dựa trên VGG, ví dụ phân đoạn mô xám/trắng (Dice) hoặc ít nhất một đánh giá thị giác độc lập; thêm phân tích lỗi cấu trúc (hallucination) cho các ca xấu nhất, không chỉ một lát (IXI363, z=59).

**C-16 | Bảng 6.5 | MODERATE.** Hàng "k-Space Zero-Fill" dùng LR khác (cắt k-space) so với năm hàng còn lại (LR bicubic, Ch.4.4). Xếp chung và so hạng là không công bằng; cần ghi rõ hoặc tách bảng. Hơn nữa, baseline zero-shot RGB có "color drift" (ΔRGB = 0.1710), và tôi không thấy báo cáo ghi cách chuyển đầu ra RGB về ảnh xám trước khi tính PSNR. Một baseline công bằng nên lấy luminance của đầu ra. Việc "zero RGB drift" của mô hình MRI là hệ quả trực tiếp của đầu ra đơn kênh nên không phải thành tựu, nhưng Kết luận trình bày như vậy.

### Ch.6.6: Latency

**C-17 | Bảng 6.7–6.9 | MODERATE.**
- Hàng MRI đo ở BF16, các hàng khác ở FP32, nên 3.87 ms không so sánh được. Với LR 64×64, thời gian có thể bị chi phối bởi chi phí khởi chạy kernel (FP32 ngoại suy tuyến tính từ 256×256 chỉ khoảng ~1.9 ms). Cũng chưa thấy kiểm chứng BF16 so với FP32 về chất lượng MRI.
- Phát biểu "≈7% chênh là do nhiễu và thermal throttling" không được kiểm chứng (5 lần lặp, không có độ lệch chuẩn ở RTX 2050). Thứ tự chạy cố định có thể gây hiệu ứng drift.
- Tiling được trình bày là giới hạn bộ nhớ GPU, nhưng không đo peak của chạy full-image ở 384×512 để so, nên lợi ích bộ nhớ chưa được chứng minh. Ở 256×256, tiling chậm hơn 2.3× (66.7 so với 29.5 ms) và chỉ tiết kiệm ~12% bộ nhớ (526.8 so với 598.6 MiB).
- "9.44×10⁶ giá trị ở cả hai kích thước" chỉ đúng cho 384×512 (256×256 là ~3.15×10⁶).

---

## D. Student Understanding Assessment

**Được thể hiện thuyết phục** (có cơ chế, có con số, có giới hạn)
- Sự khác biệt giữa fidelity và perceptual quality, kèm cảnh báo về Blau–Michaeli và L1/L2 trung vị/trung bình.
- Cách tính chi phí tính toán và receptive field; cơ chế tiling và halo (kiểm chứng bằng halo = 8 và 0 làm lỗi tăng).
- Rò rỉ theo bệnh nhân, nền đen thổi phồng PSNR, lý do dùng FG-ROI.
- Tách training loss khỏi chất lượng (loss khác thang đo giữa các stage).

**Giải thích còn nông**
- Vì sao bỏ BN trong generator và dùng BN trong D (và hệ quả của D ở chế độ train khi cập nhật G).
- Vì sao non-saturating loss, vì sao trọng số 0.005, vì sao PSNR rơi ~2.5 dB chỉ trong 5k update đầu của SRGAN (Hình 6.1) và điều đó nói gì về động học huấn luyện.
- Cơ chế vì sao heatmap loss giúp ở LR 12 nhưng không giúp ở LR 24/32.

**Khả năng hiểu sai**
- "Perceptual quality" được đồng nhất với LPIPS/DISTS (các metric cùng họ với loss huấn luyện).
- Phân rã 63%/93% như thể cộng tính; "generalization" cho sự phân tầng theo site.
- Nhìn "stable equilibrium" trong D-loss thấp.

**Thiếu liên kết khái niệm**
- Giữa mô hình suy giảm bicubic và vật lý thu nhận MRI (cắt k-space, Gibbs ringing, nhiễu Rician).
- Giữa "2.5D" và lợi ích thực tế (cần so với 2D và 3D).
- Giữa các metric "perceptual" và độ tin cậy chẩn đoán (hallucination).

Tôi không kết luận nhóm "không hiểu"; những điểm trên là *không đủ bằng chứng trong văn bản*, cần kiểm tra qua vấn đáp.

---

## E. Experimental Review

- **Dữ liệu & split:** Tốt. DIV2K 750/50/100, FFHQ 60k/5k/5k, IXI 464/57/60 theo bệnh nhân. Lưu ý: DIV2K validation chính thức được dùng làm test (nhóm đã nói rõ). FFHQ chia theo ảnh chứ không theo danh tính (đã nói rõ).
- **Reproducibility:** Tốt về tài liệu (config, SHA256, manifest, repo). Yếu về thống kê: mỗi cấu hình một lần chạy, một seed; chênh lệch 2–5% giữa các biến thể không có CI.
- **Baseline:** Có Bicubic và mô hình học; thiếu một số mốc tham chiếu công khai (ví dụ checkpoint ESRGAN/Real-ESRGAN pretrained) để kiểm tra độ hợp lý. Số liệu hiện tại có vẻ hợp lý theo xu hướng literature (SRGAN ≈ Bicubic về PSNR), nhưng nhóm tự nêu không thể so trực tiếp.
- **Công bằng so sánh:** Tiêu chí chọn checkpoint khác nhau giữa các mô hình; ngân sách và kỹ thuật huấn luyện (EMA, batch, precision) khác nhau giữa track tự nhiên và MRI; control 20k so với 50k.
- **Metric:** Bộ metric không nhất quán giữa hai track (DISTS/HFEN/FSIM chỉ cho MRI). Không có metric no-reference (NIQE, PI, FID) hoặc đánh giá người dùng cho ảnh tự nhiên.
- **Kết luận:** Phần lớn được diễn đạt thận trọng, nhưng các điểm ở C-8, C-9, C-12, C-13, C-14 vượt bằng chứng.

---

## F. Figures & Tables Review

| Hình/Bảng | Vấn đề | Cải thiện |
|---|---|---|
| Hình 5.1, 5.4 (trích từ Ledig et al.) | Cho thấy kiến trúc gốc (có BN/PReLU) trong khi mô hình dùng khác; đọc dễ nhầm | Vẽ lại kiến trúc thực dùng hoặc đặt cạnh Bảng 5.1 |
| Hình 5.2 | Quá sơ lược (thiếu kênh, LeakyReLU, vị trí PixelShuffle) | Bổ sung chú thích kích thước tensor |
| Hình 6.2 | Crop rất nhỏ, không có khung phóng đại, chỉ một câu bình luận | Thêm inset phóng đại, bình luận từng artifact cụ thể |
| Hình 6.5 | Hợp lý, nhưng không có error bar | Thêm CI bootstrap |
| Hình 6.6 | Chấm landmark quá nhỏ; nhãn 65003 mâu thuẫn Hình 6.4; "HR ground truth" nên là "pseudo-GT"; hai mẫu đơn lẻ | Chọn mẫu theo phân vị (median/worst), thêm histogram hiệu NME cặp |
| Hình 6.7 | "FG-ROI SSIM × 30" vẽ chung trục PSNR (gây hiểu lầm); chữ nhỏ | Dùng trục phụ (twin axis) |
| Hình 6.8, 6.9 | Một lát cắt đại diện/ba bệnh nhân; "unseen sites" sai; đường cong error map 5× khó so sánh | Thêm ca xấu nhất; đổi tiêu đề; thêm thang đo chung |
| Bảng 6.5 | Hàng zero-fill dùng LR khác; không thấy rõ cái "bold" | Tách hàng hoặc chú thích LR, thêm CI cho mọi cột chính |
| Bảng 6.6 | Không CI; IOP n = 8 | Thêm CI hoặc ghi chú độ tin cậy thấp |
| Bảng 6.9 | Trộn BF16 và FP32 | Báo cáo cùng precision hoặc tách bảng |
| Bố cục | Trang 12, 22 có khoảng trắng lớn giữa các hình | Gom hình, giảm khoảng trống |

---

## G. Academic Writing & Structure

- **Abstract** dài ~1.3 trang và dồn dập số thập phân, thực chất là bản tóm tắt kết quả. Nên rút xuống ~200–250 từ với 3–4 con số then chốt.
- **Tự khen** ("clear, honest causal decomposition", "decisively validates", "rigorous") làm giảm tính khách quan; để kết quả tự nói.
- **Phòng thủ quá mức:** nhiều câu "we do not claim…" lặp lại, làm loãng dòng chảy. Giữ các hạn chế quan trọng, gom lại một mục Limitations.
- **Tham chiếu chéo:** Ch.6.7 nhắc Bảng 7.1 ở trước Kết luận; "Bảng 6.3" sai thành "6.2".
- **Ký hiệu:** Eq. 5.13 và 5.14 dùng L_Charb+FFT không rõ có gồm SSIM hay không.
- **Phạm vi:** khoảng 8 trang cho mở rộng khuôn mặt (không thuộc đề tài 28), trong khi các phân tích đúng trọng tâm (VGG vs adversarial) bị thiếu.
- **Về khả năng nội dung do AI sinh:** tôi không có bằng chứng để kết luận. Có vài dấu hiệu cần kiểm chứng qua vấn đáp: giọng văn rất đồng đều, nhiều đoạn tự đánh giá, nhiều chi tiết rất cụ thể (như artifact lưới 4×4 trong bf16, mức lệch 2.4 dB) mà báo cáo không có bằng chứng đi kèm. Nên yêu cầu nhóm trình bày thực nghiệm đã chạy.

---

## H. Oral Defense Questions

**Nhóm 1 – Nền tảng SR và loss**

1. *Tại sao SRGAN có PSNR (26.74) xấp xỉ Bicubic (26.70) và SSIM còn thấp hơn, nhưng LPIPS tốt hơn hẳn? Điều này có nghĩa SRGAN "tốt hơn" không?*
   - **Kiểm tra:** perception–distortion trade-off.
   - **Câu trả lời tốt:** Giải thích mô hình tối ưu hóa phân phối (adversarial) chứ không phải trung bình/trung vị có điều kiện; PSNR phạt chi tiết "đúng kiểu nhưng sai vị trí"; "tốt hơn" phụ thuộc mục tiêu; nêu rõ LPIPS vẫn là full-reference.
   - **Cạm bẫy:** "LPIPS thấp nghĩa là ảnh chắc chắn đúng."

2. *Vì sao L1 chọn trung vị có điều kiện và L2 chọn trung bình? Hệ quả với ảnh mờ?*
   - **Kiểm tra:** ước lượng Bayes.
   - **Tốt:** minh họa với phân phối HR đa mốt; L2 trộn các mốt gây mờ.
   - **Cạm bẫy:** nhầm "L1 sắc hơn L2" mà không giải thích.

**Nhóm 2 – Kiến trúc**

3. *Chứng minh bán kính receptive field 35 LR-pixel. Nếu đổi 16 block thành 8, bạn dự đoán halo tối thiểu là bao nhiêu?*
   - **Kiểm tra:** tính receptive field.
   - **Tốt:** 1 + 2×16 + 1 + 0.5 + 0.25 + 0.25 + bilinear; với 8 block thì 1 + 16 + 1 + 1 + … ≈ 19.
   - **Cạm bẫy:** quên rằng convolution sau PixelShuffle chạy ở độ phân giải cao nên đóng góp phân số.

4. *PixelShuffle biến tensor B×4C×h×w thành gì? Vì sao dùng nó thay cho transposed convolution?*
   - **Tốt:** B×C×2h×2w; tránh checkerboard artifact; conv 64→256 học 4 pha sub-pixel.
   - **Cạm bẫy:** coi PixelShuffle là phép nội suy.

5. *Vì sao bỏ BN trong generator? Vì sao D lại dùng BN?*
   - **Tốt:** BN chuẩn hóa dải đặc trưng, gây artifact/biến thiên giữa train–test, EDSR; D thì cần chuẩn hóa để huấn luyện ổn định; nêu hệ quả khi D chạy ở train mode lúc cập nhật G (thống kê batch chỉ gồm ảnh giả).
   - **Cạm bẫy:** "BN luôn tốt vì ổn định."

6. *Hơn một nửa tham số/MACs nằm ở đâu trong mạng? Vì sao bộ nhớ đỉnh lại do phần sau upsample?*
   - **Tốt:** ~52% MACs ở LR, ~48% sau upsample; activation 256×(2H)×(2W) lớn nhất.
   - **Cạm bẫy:** nghĩ tham số quyết định VRAM.

**Nhóm 3 – GAN**

7. *Vì sao dùng non-saturating loss? Nếu tăng λ_adv từ 0.005 lên 0.05, bạn dự đoán gì?*
   - **Tốt:** gradient không biến mất khi D thắng; λ lớn làm chi tiết ảo và PSNR giảm, có thể bất ổn; liên hệ Hình 6.1 (PSNR rơi ngay khi bật GAN).
   - **Cạm bẫy:** không giải thích được vì sao chọn 0.005.

8. *D-loss ≈ 0.4 và G-adv-loss ≈ 1.8 trong Hình 6.7 nói gì về cân bằng D–G? Nhóm có tìm thấy "cân bằng" không?*
   - **Tốt:** loss ở cân bằng ≈ ln 2 ≈ 0.69; D-loss thấp nghĩa D vẫn phân biệt tốt; trọng số 0.005 nên G ít bị ảnh hưởng.
   - **Cạm bẫy:** coi D-loss thấp là "ổn định".

**Nhóm 4 – Thiết kế thí nghiệm và metric**

9. *SRGAN được chọn theo LPIPS và đánh giá bằng LPIPS. Nhóm xử lý rủi ro này thế nào? Bạn sẽ thêm gì để chứng minh chất lượng cảm nhận?*
   - **Tốt:** nêu Goodhart; đề xuất NIQE/PI/FID hoặc MOS nhỏ; tập validation tách khỏi tập báo cáo.
   - **Cạm bẫy:** "LPIPS đã được hiệu chuẩn bởi con người nên đủ."

10. *Control (20k, λ_hm = 0) và SRGAN-Face (50k, λ_hm = 0.05) khác nhau ở những gì? Bạn khẳng định tác dụng của heatmap loss bằng thí nghiệm nào?*
    - **Tốt:** chỉ ra khác biệt ngân sách và lịch LR; đề xuất cùng 50k, nhiều seed, paired bootstrap, nhánh giữ adversarial.
    - **Cạm bẫy:** bảo vệ "93%" như phân rã cộng tính.

11. *NME giảm 40% nhưng LPIPS tăng 55%. Làm mượt ảnh có thể làm giảm NME mà không cải thiện hình học thật không? Bạn kiểm tra thế nào?*
    - **Tốt:** nêu pseudo-label từ detector, quy tắc "sai số 1 khi không tin cậy", đề xuất tách tỷ lệ phát hiện thành công và NME trên điểm thành công, hoặc annotation tay một tập nhỏ.
    - **Cạm bẫy:** "NME thấp thì khuôn mặt đúng hơn."

**Nhóm 5 – MRI**

12. *Bicubic downsample của ảnh độ lớn khác gì so với thu nhận MRI độ phân giải thấp thực tế? Zero-fill k-space mô phỏng cái gì?*
    - **Tốt:** cắt k-space tạo Gibbs ringing và low-pass lý tưởng; bicubic là bộ lọc không gian; mô hình huấn luyện trên bicubic không đảm bảo trên LR thực; giải thích mức lệch 1.5 pixel.
    - **Cạm bẫy:** coi hai cách là tương đương.

13. *+1.13 dB của SRResNet-MRI so với SRResNet-DIV2K có thể do những yếu tố nào? Thiết kế ablation để quy lỗi.*
    - **Tốt:** liệt kê domain, 2.5D, loss, EMA, ngân sách; đề xuất ablation tăng dần.
    - **Cạm bẫy:** "do huấn luyện trên MRI" mà không tách yếu tố.

14. *FG-ROI PSNR khác full-FOV PSNR thế nào về mặt toán học? Nếu tỷ lệ nền tăng gấp đôi thì PSNR đổi ra sao?*
    - **Tốt:** MSE toàn ảnh = (1 − p)·MSE_vùng + p·MSE_nền với MSE_nền ≈ 0, nên PSNR tăng khi p tăng; FG-ROI vẫn còn da/xương/khí.
    - **Cạm bẫy:** nghĩ FG-ROI là "chỉ có não".

15. *DISTS giảm 45.8% khi dùng GAN. Làm thế nào để chứng minh ảnh GAN đúng giải phẫu chứ không chỉ "giống ảnh MRI"?*
    - **Tốt:** nêu vòng lặp VGG (loss, selection, metric), hallucination; đề xuất đánh giá downstream (phân đoạn, đo thể tích), reader study, phân tích lỗi cấu trúc.
    - **Cạm bẫy:** "DISTS tương quan với bác sĩ nên đủ."

---

## I. Prioritized Revision Plan

**1. Phải sửa trước khi nộp**
- Sửa claim "mọi metric" ở Ch.6.5.1 mục 4 (C-12).
- Đổi "unseen clinical sites / generalization" thành "held-out patients per site", hoặc chạy leave-one-site-out; sửa câu mâu thuẫn ở Ch.5.5.3(4) (C-13, C-5).
- Viết lại phần ablation khuôn mặt: bỏ phân rã 63%/93% và ngôn ngữ nhân quả; thêm CI cặp cho các hiệu NME; ghi rõ confound 20k/50k; sửa "decisively" (C-8, C-9).
- Điều chỉnh quyết định chọn SRGAN-Face làm mặc định hoặc thêm lập luận phù hợp, vì control thắng 4/5 metric (C-8).
- Sửa nhãn Hình 6.6 (65003), "GT" thành "pseudo-GT"; thống nhất số 0.01833/0.01834 và tham chiếu bảng (C-12c, C-12d).
- Viết lại Ch.1.1 với bài toán thực tế và tiêu chí thành công; thêm mục SR y tế vào Related Work (C-1, C-2).
- Làm rõ hàng k-space zero-fill và cách chuyển RGB → xám của baseline zero-shot (C-16).

**2. Nên cải thiện đáng kể**
- Thêm ablation VGG-only và/hoặc quét λ_adv, hoặc nội suy trọng số để vẽ đường perception–distortion (C-6).
- Thêm ablation tăng dần cho MRI (C-14).
- Thêm đánh giá không dựa trên VGG cho MRI (phân đoạn, reader study nhỏ) và phân tích ca xấu nhất (C-15).
- Bổ sung CI cho Bảng 6.6; chạy thêm seed nếu có thể.
- Báo cáo tỷ lệ detector thất bại và NME trên điểm thành công (C-10).
- Làm lại các hình có vấn đề (6.2, 6.6, 6.7).
- Sửa phần giải thích D-loss và "saturation" (C-11, C-12b).
- Thống nhất precision và nói rõ giới hạn của phép đo latency (C-17).

**3. Chỉnh sửa thêm nếu còn thời gian**
- Rút gọn abstract, bỏ ngôn ngữ tự khen, gom các câu "we do not claim".
- Bổ sung trích dẫn còn thiếu (C-3).
- Giảm khoảng trắng; vẽ lại Hình 5.1/5.4 theo kiến trúc thực dùng.
- Sửa chi tiết nhỏ (9.44×10⁶ chỉ cho 384×512; ký hiệu Eq. 5.13/5.14).

---

## J. Final Professor's Verdict

Đây là báo cáo của một nhóm có năng lực kỹ thuật thật: pipeline dữ liệu cẩn thận, split đúng, thống kê có CI, các phép kiểm tra tiled-vs-full và receptive field là loại chi tiết hiếm thấy ở bài cuối kỳ. Tôi tính lại các con số cơ sở và hầu hết đều chính xác.

Tuy nhiên, báo cáo đang bị trọng lượng của chính nó làm hại. Nó nhiều số, nhiều metric, nhiều "ablation", nhưng khi đào sâu thì nhiều kết luận nhân quả không đứng vững. Phân rã 63%/93% không hợp lệ về logic, "outperforms on every metric" bị Bảng 6.6 bác bỏ, "unseen sites" sai với thiết kế split, và +1.13 dB không thể quy cho một nguyên nhân. Đề tài hỏi trực tiếp về perceptual VGG loss và adversarial loss, nhưng không có thí nghiệm nào tách chúng. Phần "perceptual" được đánh giá gần như hoàn toàn bằng các metric cùng họ với loss huấn luyện. Phần mở rộng khuôn mặt, dù được làm tốt, lại chiếm chỗ của những phân tích đúng trọng tâm.

Nếu nhóm sửa danh sách "phải sửa" và trả lời được các câu vấn đáp ở nhóm 3–5, đây là một bài ở mức giỏi. Hiện tại, với giọng văn khẳng định chắc chắn hơn mức bằng chứng cho phép, tôi sẽ chấm khoảng **7.5/10**.
