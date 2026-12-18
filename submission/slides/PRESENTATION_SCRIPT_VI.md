# Project 28 — Kịch bản thuyết trình (20 phút)

**Deck:** `project28_beamer.pdf` (slide tiếng Anh) — 19 slide chính, 5 slide backup (B1–B5).

**Mục tiêu:** làm rõ kiến thức Deep Learning, lựa chọn thiết kế, kết quả có kiểm chứng và sản phẩm end-to-end. Không đọc lại toàn bộ slide, bảng số liệu hay công thức. Lời thoại và chỉ dẫn bằng tiếng Việt; giữ các thuật ngữ kỹ thuật tiếng Anh để khớp với slide. Tập nói chậm, rõ và dừng ngắn khi chỉ vào hình.

## 1. Timeline tổng thể

| Slide | Nội dung | Thời lượng | Mốc bắt đầu – kết thúc | Ưu tiên |
|---:|---|---:|---|---|
| 1 | Title | 0:15 | 00:00–00:15 | Giới thiệu |
| 2 | Problem Statement | 0:40 | 00:15–00:55 | Ngắn |
| 3 | Datasets and Metrics | 0:50 | 00:55–01:45 | Ngắn |
| 4 | SRResNet Architecture | 1:05 | 01:45–02:50 | Cao |
| 5 | SRResNet Training | 0:45 | 02:50–03:35 | Ngắn |
| 6 | SRGAN Framework | 0:55 | 03:35–04:30 | Cao |
| 7 | SRGAN Objectives | 0:55 | 04:30–05:25 | Cao |
| 8 | DIV2K Quantitative Results | 1:05 | 05:25–06:30 | Rất cao |
| 9 | DIV2K Visual Comparison | 0:45 | 06:30–07:15 | Cao |
| 10 | Landmark-Guided Face Adaptation | 1:05 | 07:15–08:20 | Rất cao |
| 11 | Face Adaptation Objectives | 1:00 | 08:20–09:20 | Rất cao |
| 12 | Face Results | 1:10 | 09:20–10:30 | Rất cao |
| 13 | IXI Data and Single-Image Generator | 1:05 | 10:30–11:35 | Rất cao |
| 14 | MRI Reconstruction Training | 1:05 | 11:35–12:40 | Rất cao |
| 15 | MRI SRGAN Training | 0:35 | 12:40–13:15 | Cao |
| 16 | IXI Quantitative Results | 1:20 | 13:15–14:35 | Rất cao |
| 17 | IXI Qualitative Results | 0:50 | 14:35–15:25 | Cao |
| 18 | Live Demo | 3:30 | 15:25–18:55 | Rất cao |
| 19 | Conclusion | 0:45 | 18:55–19:40 | Cao |
| | **Dự phòng chuyển người, thao tác, sự cố** | **0:20** | **19:40–20:00** | |
| | **Tổng cộng** | **20:00** | | |

### Phân bổ theo mạch nội dung

- 1:45 đầu: bài toán, dữ liệu và cách đánh giá.
- 5:30: kiến trúc, huấn luyện và kết quả Natural SR (slide 4–9).
- 3:15: Face Adaptation (slide 10–12), nhấn mạnh lý do lựa chọn heatmap, retention và kết quả.
- 4:20: MRI (slide 13–17), gồm Stage I, Stage II SRGAN-MRI, kết quả định lượng, định tính và vùng minh họa.
- 3:30: demo sản phẩm; 0:45 kết luận; 0:20 dự phòng.

Nếu cả bốn thành viên cùng trình bày, có thể chia theo mạch: người 1 slide 1–7 (5:25), người 2 slide 8–12 (5:05), người 3 slide 13–16 (4:05), người 4 slide 17–19 (5:05). Đây chỉ là gợi ý phân công, chưa gán tên thành viên. Các mốc đã tính cả việc chuyển slide; mỗi người nên tập với đồng hồ.

## 2. Kịch bản lời nói

> Phần **Lời thoại tiếng Việt** là nội dung để nói. Phần *Thao tác* là chỉ dẫn sân khấu, không đọc thành lời. Những chi tiết bổ sung trong mục Q&A không nằm trong 19:40 chính.

### Slide 1 — Title

**00:00–00:15 | 15 giây**

**Lời thoại tiếng Việt**

> Xin chào thầy và các bạn. Hôm nay, nhóm em trình bày Project 28: tăng độ phân giải ảnh đơn cho ảnh tự nhiên và ảnh y tế. Nhóm đã huấn luyện, đánh giá các mô hình super-resolution và tích hợp chúng vào một ứng dụng web hoàn chỉnh.

*Thao tác:* không đọc tên, mã sinh viên và tên môn học.

### Slide 2 — Problem Statement

**00:15–00:55 | 40 giây**

**Lời thoại tiếng Việt**

> Bài toán của nhóm là khôi phục ảnh độ phân giải cao từ một ảnh độ phân giải thấp. Trong ví dụ này, generator nhận ảnh 64 nhân 64 pixel và tạo ảnh 256 nhân 256 pixel, tức là tăng mỗi chiều lên bốn lần.
>
> Khó khăn là nhiều ảnh HR khác nhau có thể tạo ra cùng một ảnh LR. Với ảnh tự nhiên, nhóm mong muốn chi tiết và kết cấu trông chân thực. Với MRI não, nhóm ưu tiên độ trung thực về cấu trúc.

*Thao tác:* chỉ từ ảnh LR sang generator rồi ảnh SR. Không diễn giải từng ký hiệu trong biểu thức.

### Slide 3 — Datasets and Metrics

**00:55–01:45 | 50 giây**

**Lời thoại tiếng Việt**

> Nhóm sử dụng ba bộ dữ liệu: DIV2K cho ảnh tự nhiên, FFHQ128 cho khuôn mặt và IXI T1 cho MRI não. Dữ liệu huấn luyện, lựa chọn checkpoint và đánh giá cuối cùng được tách riêng. Với IXI, nhóm chia theo bệnh nhân và phân tầng theo cơ sở chụp để tránh rò rỉ dữ liệu giữa các lát cắt của cùng một người.
>
> PSNR và SSIM đo độ trung thực của ảnh, giá trị càng cao càng tốt. LPIPS và DISTS đo khoảng cách trong không gian đặc trưng đã học, càng thấp càng tốt. NME đo độ lệch các điểm mốc trên mặt, chuẩn hóa theo chiều rộng khuôn mặt. Các metric này bổ sung cho nhau.

*Thao tác:* chỉ các dataset và hướng mũi tên metric; không đọc từng số trong bảng.

### Slide 4 — SRResNet Architecture

**01:45–02:50 | 65 giây**

**Lời thoại tiếng Việt**

> Tại sao không dùng ResNet cổ điển? ResNet phân loại thường giảm độ phân giải không gian để dự đoán nhãn. Trong khi đó, super-resolution cần tạo một ảnh có cấu trúc tương ứng với input. Do vậy, nhóm dùng Modified SRResNet của BasicSR, xử lý đặc trưng trên lưới LR nhỏ hơn để giảm chi phí tính toán.
>
> So với SRResNet gốc, phiên bản này bỏ Batch Normalization để giữ độ linh hoạt về dải giá trị đặc trưng. Mười sáu residual block cung cấp đường truyền identity cho đặc trưng và gradient.
>
> Mỗi tầng convolution trong phần upsampling tạo 256 kênh. PixelShuffle sắp xếp chúng thành 64 kênh với độ phân giải gấp đôi, sau đó là LeakyReLU. Hai tầng như vậy cho hệ số phóng đại bốn. Nhánh skip bilinear cung cấp ảnh phóng đại thô, nên mạng học phần hiệu chỉnh thay vì tái tạo toàn bộ ảnh. Generator có khoảng 1,52 triệu tham số.

*Thao tác:* đi theo luồng chính, sau đó chỉ lần lượt sơ đồ b (Residual block), c (Upsampling stage) và công thức tổng đầu ra.

### Slide 5 — SRResNet Training

**02:50–03:35 | 45 giây**

**Lời thoại tiếng Việt**

> Nhóm huấn luyện SRResNet từ đầu bằng pixel-wise L1 loss. Khác với L2, L1 phạt sai số tuyến tính nên các sai số lớn không chi phối quá mạnh. Đây là mục tiêu tái tạo đơn giản, ưu tiên độ chính xác theo pixel.
>
> Nhóm dùng crop LR 32 pixel, HR 128 pixel, optimizer Adam và lịch cosine restart. Ngân sách là một triệu lần cập nhật optimizer, không phải một triệu epoch.
>
> Đường validation cho thấy mô hình hội tụ dần. Nhóm chọn checkpoint 995k theo PSNR cao nhất trên validation nội bộ, rồi dùng nó để khởi tạo SRGAN.

*Thao tác:* chỉ đỉnh 995k; không đọc lần lượt learning rate và mọi tham số.

### Slide 6 — SRGAN Framework

**03:35–04:30 | 55 giây**

**Lời thoại tiếng Việt**

> Tại sao huấn luyện SRGAN sau SRResNet? Khi nhiều kết cấu khác nhau cùng phù hợp với ảnh LR, mục tiêu chỉ dựa trên pixel thường tạo kết quả đại diện và làm ảnh bị mượt. Adversarial loss và feature loss giúp mô hình tạo kết cấu chân thực hơn.
>
> Nhóm giữ nguyên generator và khởi tạo từ checkpoint SRResNet đã chọn, thay vì huấn luyện GAN từ đầu. Như vậy mạng đã học được ánh xạ LR sang HR và các loss mới chỉ tinh chỉnh ánh xạ đó. Discriminator phân biệt HR thật và SR sinh ra, còn VGG19 đóng băng cung cấp đặc trưng tham chiếu.
>
> Khi inference, chúng ta chỉ cần generator. SRGAN không cần thêm discriminator hay VGG19 lúc chạy sản phẩm.

*Thao tác:* lần theo sơ đồ G, D, frozen VGG; chuyển luôn sang loss để giải thích cơ chế.

### Slide 7 — SRGAN Objectives

**04:30–05:25 | 55 giây**

**Lời thoại tiếng Việt**

> Ba hàm loss có vai trò khác nhau. Pixel loss ràng buộc ảnh SR với HR tương ứng. VGG loss so sánh các đặc trưng đã học để nhận biết khác biệt về cấu trúc và kết cấu mà sai số pixel có thể bỏ sót. Adversarial loss thúc đẩy ảnh SR trông chân thực đối với discriminator.
>
> Nếu chỉ dùng adversarial loss, ảnh sinh ra không nhất thiết khớp HR của chính input đó. Vì vậy nhóm giữ hai loss có giám sát theo cặp. Generator và discriminator được cập nhật luân phiên với các trọng số trên slide. Nhóm train 400k updates và chọn checkpoint 145k có LPIPS thấp nhất trên validation, phù hợp với mục tiêu cảm nhận thị giác.

*Thao tác:* chỉ ba thành phần và công thức tổng, không đọc triển khai logarithm.

### Slide 8 — DIV2K Quantitative Results

**05:25–06:30 | 65 giây**

**Lời thoại tiếng Việt**

> Nhóm đánh giá hai mô hình với nội suy Bicubic trên 100 ảnh DIV2K chưa tham gia training và chọn checkpoint.
>
> SRResNet có PSNR cao nhất, 29,01 dB, cao hơn Bicubic 2,32 dB. SSIM cũng cao nhất, khoảng 0,821.
>
> SRGAN có PSNR thấp hơn SRResNet, nhưng LPIPS giảm từ 0,271 xuống 0,125. Đáng chú ý, LPIPS giảm trên 99 trong 100 ảnh, cho thấy xu hướng này nhất quán trên tập đánh giá.
>
> Đây là sự đánh đổi: SRResNet ưu tiên độ trung thực theo pixel và cấu trúc, còn SRGAN ưu tiên độ tương đồng trong không gian đặc trưng. Slide tiếp theo cho thấy sự khác biệt trực quan.

*Thao tác:* chỉ 29,01 dB, +2,32 dB, 0,125 và 99/100. Không gọi SRGAN tốt hơn về tất cả metric.

### Slide 9 — Natural-Image Visual Comparison

**06:30–07:15 | 45 giây**

**Lời thoại tiếng Việt**

> Hai hàng bên trái so sánh cùng vùng ảnh trên các phương pháp. Ở hàng đầu, SRGAN tái tạo kết cấu lông rõ nét hơn, trong khi Bicubic và SRResNet trông mượt hơn.
>
> Tuy nhiên, nhìn vùng khoanh đỏ ở hàng thứ hai, một số nét chữ do SRGAN tạo ra khác với HR. Chi tiết sắc nét hơn chưa chắc là chi tiết chính xác hơn.
>
> Ở khuôn mặt bên phải, vấn đề tương tự xuất hiện khi mắt, mũi hoặc miệng bị biến dạng. Đây là lý do nhóm thực hiện face adaptation để cải thiện cấu trúc khuôn mặt.

*Thao tác:* chỉ cùng vùng khoanh đỏ ở hai cột SRGAN và HR; chuyển mạch sang ảnh mặt.

### Slide 10 — Landmark-Guided Face Adaptation

**07:15–08:20 | 65 giây**

**Lời thoại tiếng Việt**

> Tại sao tinh chỉnh SRGAN thay vì huấn luyện một mạng khôi phục mặt riêng? Generator có sẵn đã học super-resolution hệ số bốn và kết cấu ảnh tự nhiên. Fine-tuning tái sử dụng ánh xạ này để cải thiện cấu trúc mặt mà không phải thay kiến trúc inference.
>
> Pixel loss và VGG loss thông thường không giám sát trực tiếp vị trí điểm mốc. Vì vậy nhóm dùng Face Alignment Network, hay FAN, với 68 điểm và đóng băng tham số. FAN tạo heatmap từ ảnh SR và HR để giám sát vị trí mắt, mũi, miệng.
>
> Nếu chỉ train trên ảnh mặt, mô hình có thể thay đổi hành vi trên ảnh tự nhiên. Nhánh thứ hai dùng SRGAN gốc đã đóng băng làm teacher cho ảnh tự nhiên. Cả hai nhánh cập nhật cùng một generator; khi inference chỉ cần generator đó.

*Thao tác:* chỉ nhánh trên rồi nhánh dưới. Đây là một thiết kế quan trọng, không lướt qua cả hai nhánh.

### Slide 11 — Face Adaptation Objectives

**08:20–09:20 | 60 giây**

**Lời thoại tiếng Việt**

> Loss dành cho mặt gồm pixel loss, VGG loss đa tầng và landmark heatmap loss. Tại sao dùng heatmap? Heatmap biểu diễn vị trí có khả năng xuất hiện của mỗi điểm mốc, nhờ đó cung cấp giám sát không gian trực tiếp.
>
> Mask chọn các landmark HR đáng tin cậy. Sai số bình phương được chuẩn hóa theo năng lượng heatmap mục tiêu. FAN đóng băng để tạo mục tiêu ổn định, nhưng gradient vẫn truyền qua input của FAN về generator.
>
> Retention loss buộc ảnh đầu ra trên ảnh tự nhiên gần với SRGAN gốc. Mỗi update dùng sáu microbatch ảnh mặt và hai microbatch ảnh tự nhiên. Nhóm không dùng adversarial loss trong giai đoạn này vì ưu tiên tái tạo và độ khớp landmark.

*Thao tác:* chỉ mask và mẫu số phía trái, rồi teacher ở phía phải; nhấn mạnh tỷ lệ 6:2.

### Slide 12 — Face Results

**09:20–10:30 | 70 giây**

**Lời thoại tiếng Việt**

> Nhóm chọn checkpoint 50k bằng điểm validation ưu tiên landmark consistency, đồng thời xét khoảng cách đặc trưng trên cả ảnh mặt và ảnh tự nhiên. Sau đó đánh giá trên 5.000 ảnh mặt test.
>
> So với SRGAN gốc, NME giảm 40,1%, và so với SRResNet giảm 19,9%. SRResNet vẫn có PSNR và SSIM cao nhất, còn SRGAN có Face LPIPS thấp nhất. SRGAN-Face cho kết quả tốt nhất về độ chính xác landmark trong ba model.
>
> Quan sát ảnh minh họa, cấu trúc mặt gần hơn với ảnh HR. LPIPS tăng so với SRGAN, thể hiện sự đánh đổi với mục tiêu cảm nhận thị giác. NME đo độ khớp của các landmark do detector tìm được, không trực tiếp đo khả năng bảo toàn danh tính.
>
> Kết quả phản ánh toàn bộ quy trình adaptation. Vì ưu tiên cấu trúc mặt, nhóm chọn SRGAN-Face làm mô hình mặc định cho ảnh tự nhiên.

*Thao tác:* chỉ số -40,1% trước, rồi so ảnh theo thứ tự LR, SRGAN, Face, HR. Không quy toàn bộ mức giảm cho riêng heatmap loss; nếu được hỏi, mở B2.

### Slide 13 — IXI Data and Single-Image Generator

**10:30–11:35 | 65 giây**

> Nhóm chia 581 ca IXI T1 theo người tham gia. Mỗi lần, mô hình nhận một ảnh xám 64 × 64. Nhánh chính dùng cùng kiến trúc residual với ảnh tự nhiên, chỉ khác convolution đầu vào một kênh; tổng cộng 1.515.265 tham số. Nhánh tắt nội suy song tuyến tính chính ảnh đầu vào.

### Slide 14 — MRI Reconstruction Training

**11:35–12:40 | 65 giây**

> Nhóm huấn luyện từ đầu với Charbonnier cho cường độ, FFT cho thành phần tần số và SSIM cho cấu trúc. Sau mỗi 10.000 bước, nhóm đánh giá trên 57 người. Checkpoint 60.000 bước đạt PSNR vùng đầu 26,18 dB trên tập validation.

### Slide 15 — MRI SRGAN Training

**12:40–13:15 | 35 giây**

**Lời thoại tiếng Việt**

> Giai đoạn hai bắt đầu từ generator SRResNet-MRI đã chọn. Mô hình giữ loss tần số và thêm discriminator U-Net chuẩn hóa phổ, loss đặc trưng VGG19 nông và thành phần đối kháng nhỏ. Discriminator dẫn dắt texture, còn các loss tái tạo giữ cấu trúc. Nhóm huấn luyện 25.000 bước cập nhật, chọn bước có DISTS validation thấp nhất kèm điều kiện SSIM, và triển khai bước 15.000.

*Thao tác:* chỉ flow Stage II; nhấn mạnh cùng generator ảnh đơn, khác objective.

### Slide 16 — IXI Quantitative Results

**13:15–14:35 | 80 giây**

> Nhóm lấy trung bình các lát cắt của từng người rồi tính trung bình trên 60 người trong tập kiểm thử. Mô hình đạt 26,16 dB, cao hơn Bicubic 3,06 dB. Khoảng tin cậy 95% là 25,74 đến 26,61 dB. Khi làm tròn đầu vào và đầu ra về 8 bit, kết quả là 26,15 dB. SRGAN-MRI đạt 25,10 dB và SSIM 0,8003, với DISTS 0,1013 và LPIPS 0,0694 thấp hơn.

### Slide 17 — IXI Qualitative Results

**14:35–15:25 | 50 giây**

> Khung đỏ đánh dấu vùng 84 × 84 trên lát 59 của IXI363. Sai số tuyệt đối trung bình giảm từ 0,0816 với Bicubic xuống 0,0612 với SRResNet-MRI; SRGAN-MRI đạt 0,0685 và crop PSNR 20,17 dB. Hai bản đồ sai số dùng chung thang màu. Đây là kết quả riêng của vùng minh họa.

### Slide 18 — Live Demo

**15:25–18:55 | 3 phút 30 giây, gồm cả thao tác**

**Mục tiêu:** chứng minh hệ thống thực sự hoạt động từ input đến output, cho phép chọn mô hình theo mục đích và xử lý cả hai domain. Không dùng demo để giải thích lại kiến trúc.

| Đồng hồ demo | Thao tác | Lời thoại khi thực hiện |
|---|---|---|
| 0:00–0:20 | Chuyển từ PDF sang web đã mở sẵn. | "Cuối cùng, nhóm tích hợp các mô hình vào một ứng dụng web chạy local. Người dùng upload ảnh, chọn mô hình, so sánh kết quả và tải file PNG. Ứng dụng có hai tab Natural RGB và Brain MRI." |
| 0:20–1:20 | Natural RGB: dùng sample có sẵn hoặc ảnh LR đã chuẩn bị. Chọn SRResNet và SRGAN, chạy, so sánh cùng vùng chi tiết. Kéo slider LR/SR và zoom nếu cần. | "Với ảnh tự nhiên, người dùng có thể chạy nhiều model trên cùng input. SRResNet ưu tiên độ trung thực, còn SRGAN tăng chi tiết kết cấu. Ảnh đầu ra lớn gấp bốn lần mỗi chiều. Ta có thể đối chiếu trực tiếp, kéo thanh before-after và zoom cùng một vùng." |
| 1:20–2:15 | Upload ảnh mặt LR đã chuẩn bị, chọn SRGAN và SRGAN-Face. Quan sát mắt, mũi, miệng; không chờ quá lâu nếu xử lý chậm. | "Với ảnh chân dung, SRGAN-Face là mô hình mặc định cho ảnh tự nhiên. Mô hình ưu tiên độ khớp landmark. Ta có thể so sánh với SRGAN gốc, quan sát mắt, mũi và miệng. Quy trình sử dụng không đổi, chỉ khác checkpoint được chọn." |
| 2:15–3:10 | Mở tab MRI Não và chọn mẫu IXI019. Chạy SRResNet-MRI, rồi tick thêm SRGAN-MRI để so sánh cùng vùng; giữ HR để đối chiếu. | "Một ảnh xám đi qua SRResNet-MRI và SRGAN-MRI. Ta so sánh hai kết quả với ảnh HR tương ứng: SRResNet-MRI ưu tiên cấu trúc, còn SRGAN-MRI có nhiều texture hơn." |
| 3:10–3:30 | Download một PNG rồi quay về PDF để kết luận. | "Cuối cùng, người dùng tải kết quả xuống dưới dạng PNG. Như vậy quy trình từ input, chọn mô hình, inference, so sánh và export đã hoàn chỉnh." |

**Chuẩn bị trước giờ trình bày**

- Từ repo chạy `start_local_web.cmd`, kiểm tra `http://127.0.0.1:8765`. Giữ cửa sổ server hoạt động.
- Kiểm tra cả hai tab và chạy thử từng checkpoint ít nhất một lượt để warm up; không chờ load model lần đầu trong phần demo.
- Ảnh natural và MRI có sample tích hợp (DIV2K 0518, IXI T1). Chuẩn bị sẵn một ảnh LR chân dung có thể so sánh được với SRGAN-Face; chọn case dựa trên chạy thử thực tế, không dùng ảnh collage kết quả làm đầu vào.
- Nếu muốn hiện HR bên cạnh, chuẩn bị cặp HR phù hợp cho ảnh upload. Không tự nhận một ảnh HR khác là ground truth.
- Mở sẵn tab web, file PDF và ảnh demo, ghi nhớ cách chuyển nhanh. Chuẩn bị một video capture hoặc ảnh kết quả chạy thật làm phương án dự phòng; video chưa được cung cấp trong deck.
- Nếu một lần chạy chậm trên 10 giây, chuyển sang ảnh/sample đã chạy sẵn hoặc ảnh chụp slide 18, không để mất toàn bộ thời lượng demo.
- Nếu bị hỏi latency: ảnh chụp 2,37 giây là một lần demo tương tác riêng; B4 là median HTTP upload-to-PNG sau warm-up của 10 request local trên RTX 4090. Không dùng hai số như cùng một benchmark.

### Slide 19 — Conclusion

**18:55–19:40 | 45 giây**

**Lời thoại tiếng Việt**

> SRResNet đạt 29,01 dB trên DIV2K. SRGAN-Face giảm NME 40,1% so với SRGAN và 19,9% so với SRResNet. Mô hình MRI một lát cắt đạt 26,16 dB khi đánh giá offline và 26,15 dB với đầu vào và đầu ra 8 bit; SRGAN-MRI giảm khoảng cách đặc trưng nhưng giảm PSNR và SSIM.
>
> Ứng dụng cho phép chọn mô hình theo loại ảnh và mục tiêu tái tạo. Kết quả MRI chỉ phục vụ nghiên cứu. Cần kiểm chứng thêm trên ảnh độ phân giải thấp thu trực tiếp.
>
> Em xin cảm ơn thầy và các bạn đã lắng nghe.

*Thao tác:* chỉ ba con số lớn; không đọc lại tất cả các dòng của bảng lựa chọn model.

## 3. Nếu bị chậm giờ

Mục tiêu bắt đầu demo ở **15:25**. Mốc bắt buộc kết thúc demo khoảng **18:55**, chuyển sang kết luận, đừng dùng hết 20 phút cho thao tác web.

| Mức trễ | Cách rút gọn |
|---|---|
| ≤30 giây | Dùng thời gian dự phòng. Không cần nói nhanh hơn. |
| 30–60 giây | Rút phần setup slide 3/5 và phần phân tích chi tiết ảnh ở slide 9/16; giữ nguyên kết luận định lượng. |
| >60 giây khi đến demo | Chỉ chạy natural + face hoặc natural + MRI live, minh họa domain còn lại bằng kết quả đã chạy thật. Giữ thao tác chọn model, so sánh và download. |
| Demo lỗi | Dùng ảnh chụp ở slide 17 hoặc video dự phòng, trình bày đúng workflow rồi sang kết luận. Không gọi ảnh chụp là live output. |

## 4. Chuẩn bị Q&A — chỉ mở backup khi được hỏi

Không tính B1–B5 vào 19:40. Phần này để cả team thống nhất câu trả lời.

| Backup | Câu hỏi có thể gặp | Trả lời ngắn |
|---|---|---|
| B1 | Kết quả giữa các cơ sở chụp có nhất quán không? | Mô hình MRI dẫn đầu về PSNR và SSIM vùng đầu ở cả ba cơ sở. Nhóm nhỏ nhất chỉ có tám người. |
| B2 | Heatmap loss có giải thích toàn bộ mức giảm NME không? | Không. Tại 20k, NME là 0,01921 nếu không có heatmap loss và 0,01862 nếu có, nhưng hai run còn khác về độ chính xác số học khi forward. Mức giảm 40,1% phản ánh toàn bộ adaptation 50k so với SRGAN gốc. |
| B3 | Face adaptation có làm giảm hiệu năng trên ảnh tự nhiên không? | Trên DIV2K, PSNR tăng từ 26,74 lên 27,26 dB và SSIM tăng từ 0,749 lên 0,767, nhưng LPIPS tăng từ 0,125 lên 0,136. Khả năng SR ảnh tự nhiên vẫn được giữ lại, với sự đánh đổi khác giữa fidelity và perception. |
| B4 | Thời gian xử lý được đo như thế nào? | Trên RTX 4090 (Linux), API ấm cho 5 mô hình: natural 99,46–144,33 ms; MRI 25,69 ms (SRResNet-MRI) và 24,44 ms (SRGAN-MRI). Trên CPU một luồng: SRResNet-MRI 158,19 ms; SRGAN-MRI 150,92 ms. |
| B5 | Bảng RTX 2050 và tiling RTX 4090 gồm những gì? | Chỉ cho mô hình natural: RTX 2050 chạy full-runner 5 lần; RTX 4090 đo full/tiled cho SRGAN-Face và kiểm tra sai khác tối đa bằng 0. Không trộn với số MRI. |

**Các điểm cần nắm để giải thích thêm:**

- **Tại sao chọn Modified SRResNet thay vì ResNet cổ điển?** ResNet phân loại giảm độ phân giải qua các tầng và dùng classification head. Thiết kế đó không phù hợp với đầu ra là ảnh. Modified SRResNet giữ lưới LR trong phần trích xuất đặc trưng, học upsampling sub-pixel và cộng phần hiệu chỉnh vào ảnh bilinear. Đây là lý do thiết kế, không phải kết quả so sánh thực nghiệm với ResNet phân loại.
- **Tại sao chọn Modified SRResNet thay vì SRResNet gốc?** BasicSR bỏ Batch Normalization theo động cơ của EDSR là giữ dải giá trị đặc trưng linh hoạt khi tái tạo ảnh. Mạng dùng convolution 3×3 nhỏ hơn và skip bilinear trực tiếp trong không gian ảnh thay cho global shortcut đặc trưng của SRResNet gốc. SRResNet gốc đã dùng PixelShuffle; đây không phải đóng góp mới của nhóm. Nhóm không chạy ablation gốc và modified.
- **Tại sao dùng chung generator cho SRResNet, SRGAN và SRGAN-Face?** Giữ topology cố định giúp diễn giải ảnh hưởng của công thức training và làm triển khai inference gọn hơn. Face adaptation cũng tận dụng ánh xạ SR đã học. Các thực nghiệm so sánh công thức huấn luyện hoàn chỉnh, không khẳng định một kiến trúc vượt trội trong mọi trường hợp.

- Face checkpoint selection: score chuẩn hóa theo SRGAN gốc = 0,70 NME + 0,20 face LPIPS + 0,10 natural LPIPS (mỗi metric là tỷ số so với baseline), kèm các điều kiện kiểm soát landmark. Chọn checkpoint trên validation, không chọn trên test.
- SRGAN-Face có 1.517.571 trainable generator parameters như SRGAN và SRResNet; không cần FAN/VGG hay teacher khi inference.
- PixelShuffle x2 chuyển tensor từ 256 channels ở H×W thành 64 channels ở 2H×2W; không phải nội suy cố định.
- Số lần cập nhật optimizer khác số epoch. Không nói “400k epochs”.

- Khi được hỏi clinical use: thiết lập dùng simulated LR và healthy IXI subjects; không có clinical validation. Mục tiêu hiện tại là research visualization.
