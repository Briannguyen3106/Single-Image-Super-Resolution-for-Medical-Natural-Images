# Project 28 — Kịch bản thuyết trình (20 phút)

**Deck:** `project28_beamer.pdf` (slide tiếng Anh) — 18 slide chính, 7 slide backup (B1–B7).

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
| 13 | IXI Data and 2.5D Generator | 1:05 | 10:30–11:35 | Rất cao |
| 14 | Two-Stage MRI Training | 1:05 | 11:35–12:40 | Rất cao |
| 15 | IXI Quantitative Results | 1:20 | 12:40–14:00 | Rất cao |
| 16 | IXI Qualitative Results | 0:50 | 14:00–14:50 | Cao |
| 17 | Live Demo | 3:30 | 14:50–18:20 | Rất cao |
| 18 | Conclusion | 0:45 | 18:20–19:05 | Cao |
| | **Dự phòng chuyển người, thao tác, sự cố** | **0:55** | **19:05–20:00** | |
| | **Tổng cộng** | **20:00** | | |

### Phân bổ theo mạch nội dung

- 1:45 đầu: bài toán, dữ liệu và cách đánh giá.
- 5:30: kiến trúc, huấn luyện và kết quả Natural SR (slide 4–9).
- 3:15: Face Adaptation (slide 10–12), nhấn mạnh lý do lựa chọn heatmap, retention và kết quả.
- 4:20: Medical SR (slide 13–16), nhấn mạnh 2.5D, thiết kế loss theo domain và so sánh có kiểm soát.
- 3:30: demo sản phẩm; 0:45 kết luận; 0:55 dự phòng.

Nếu cả bốn thành viên cùng trình bày, có thể chia theo mạch: người 1 slide 1–7 (5:25), người 2 slide 8–12 (5:05), người 3 slide 13–16 (4:20), người 4 slide 17–18 (4:15). Đây chỉ là gợi ý phân công, chưa gán tên thành viên. Các mốc đã tính cả việc chuyển slide; mỗi người nên tập với đồng hồ.

## 2. Kịch bản lời nói

> Phần **Lời thoại tiếng Việt** là nội dung để nói. Phần *Thao tác* là chỉ dẫn sân khấu, không đọc thành lời. Những chi tiết bổ sung trong mục Q&A không nằm trong 19:05 chính.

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
> So với SRGAN gốc, NME giảm 40,1%, và so với SRResNet giảm 19,8%. SRResNet vẫn có PSNR và SSIM cao nhất, còn SRGAN có Face LPIPS thấp nhất. SRGAN-Face cho kết quả tốt nhất về độ chính xác landmark trong ba model.
>
> Quan sát ảnh minh họa, cấu trúc mặt gần hơn với ảnh HR. LPIPS tăng so với SRGAN, thể hiện sự đánh đổi với mục tiêu cảm nhận thị giác. NME đo độ khớp của các landmark do detector tìm được, không trực tiếp đo khả năng bảo toàn danh tính.
>
> Kết quả phản ánh toàn bộ quy trình adaptation. Vì ưu tiên cấu trúc mặt, nhóm chọn SRGAN-Face làm mô hình mặc định cho ảnh tự nhiên.

*Thao tác:* chỉ số -40,1% trước, rồi so ảnh theo thứ tự LR, SRGAN, Face, HR. Không quy toàn bộ mức giảm cho riêng heatmap loss; nếu được hỏi, mở B2.

### Slide 13 — IXI Data and 2.5D Generator

**10:30–11:35 | 65 giây**

**Lời thoại tiếng Việt**

> Dữ liệu MRI là một thể tích 3D gồm nhiều lát cắt 2D liên tiếp. Nhóm dùng MRI T1 từ 581 đối tượng IXI. Với mô hình 2D, đầu vào là một lát LR, convolution trượt theo chiều cao và chiều rộng để tạo một lát HR, nên không thấy các lát bên cạnh. Với mô hình 3D, convolution còn trượt theo chiều sâu, khai thác liên hệ giữa các lát nhưng tốn tài nguyên hơn.
>
> Nhóm chọn 2.5D để cân bằng hai cách trên: xếp lát trước, lát giữa và lát sau thành ba kênh, không phải ba kênh màu RGB. Convolution đầu tiên kết hợp thông tin từ ba lát; residual block và PixelShuffle chỉ tái tạo lát giữa. Nhánh bilinear skip cũng lấy lát giữa. Như vậy, mạng khai thác ngữ cảnh giải phẫu 3D cục bộ mà vẫn dùng convolution 2D.
>
> Nhóm so sánh với model 2D cùng thiết lập để đo lợi ích của thông tin từ các lát liền kề.

*Thao tác:* chỉ sơ đồ ba lát input và một lát output. Lưu ý offline 2.5D có các lát liền kề thực; chưa giải thích chế độ upload một lát cho đến demo.

### Slide 14 — Two-Stage MRI Training

**11:35–12:40 | 65 giây**

**Lời thoại tiếng Việt**

> Tại sao thay đổi công thức huấn luyện cho MRI? Độ chính xác cường độ và cấu trúc cục bộ quan trọng hơn kết cấu trông giống ảnh thật. Stage I dùng Charbonnier loss cho tái tạo, FFT loss cho sự tương đồng trong miền tần số và SSIM loss cho cấu trúc.
>
> Ở Stage II, VGG tầng sâu thiên về thông tin ngữ nghĩa của ảnh tự nhiên. Nhóm dùng tầng nông để so sánh biên và mẫu cục bộ. Discriminator của ảnh tự nhiên chỉ tạo một điểm cho cả crop. U-Net discriminator giữ chi tiết không gian nhờ skip connection và tạo dense logit map để phản hồi tại từng vùng, ví dụ ranh giới mô. Spectral normalization ràng buộc trọng số discriminator.
>
> Nhóm chọn checkpoint 20k theo DISTS validation thấp nhất, với điều kiện SSIM đạt một ngưỡng để giữ độ trung thực.

*Thao tác:* chỉ hai hàm loss và dense logit map. Nếu hỏi ngưỡng cụ thể, B4 có 0,7703.

### Slide 15 — IXI Quantitative Results

**12:40–14:00 | 80 giây**

**Lời thoại tiếng Việt**

> Nhóm đánh giá trên 60 đối tượng độc lập với hơn 7.000 lát cắt. Mỗi đối tượng có trọng số bằng nhau trong kết quả trung bình.
>
> SRResNet-MRI 2.5D có PSNR vùng foreground cao nhất là 26,56 dB, so với Bicubic là 23,10 dB. SSIM cũng cao nhất.
>
> So sánh đối chứng là điểm quan trọng: model 2D và 2.5D dùng cùng công thức train, cách chia dữ liệu và degradation. Các lát liền kề giúp PSNR trung bình tăng 0,40 dB. Khoảng tin cậy 95% theo từng đối tượng, từ 0,388 đến 0,418 dB, hoàn toàn dương. PSNR tăng trên cả 60 đối tượng. Kết quả này cho thấy giá trị của thông tin liền kề trong thiết lập offline.
>
> SRGAN-MRI có LPIPS và DISTS tốt hơn nhưng PSNR thấp hơn SRResNet-MRI 1,17 dB. Vì ưu tiên độ trung thực, nhóm chọn SRResNet-MRI làm mặc định và giữ SRGAN-MRI để đối chiếu. Các điểm trên sử dụng lát liền kề thực, không phải chế độ upload một lát của web.

*Thao tác:* chỉ 26,56 dB và +0,40 dB với CI trước, sau đó chỉ LPIPS/DISTS. ROI ở đây là bounding box vùng đầu, không phải phân đoạn riêng mô não. Đây là bằng chứng mạnh nhất cho thiết kế 2.5D; không bỏ qua.

### Slide 16 — IXI Qualitative Results

**14:00–14:50 | 50 giây**

**Lời thoại tiếng Việt**

> Ở đây nhóm so sánh cùng một vùng của lát MRI test với ảnh HR. Các mô hình đã học phục hồi nhiều chi tiết cục bộ hơn Bicubic.
>
> Hàng dưới biểu diễn bản đồ sai số tuyệt đối theo cùng thang đo. Trong crop minh họa này, SRResNet-MRI có MAE thấp nhất, khoảng 0,059, so với Bicubic là 0,082. Ví dụ này hỗ trợ kết quả định lượng.
>
> Ảnh MRI sắc nét hơn về thị giác vẫn có thể lệch khỏi ảnh tham chiếu. Vì vậy nhóm ưu tiên model hướng đến độ trung thực làm mặc định.

*Thao tác:* chỉ vùng ROI và error map. Các giá trị MAE là của crop minh họa, không phải trung bình toàn tập.

### Slide 17 — Live Demo

**14:50–18:20 | 3 phút 30 giây, gồm cả thao tác**

**Mục tiêu:** chứng minh hệ thống thực sự hoạt động từ input đến output, cho phép chọn mô hình theo mục đích và xử lý cả hai domain. Không dùng demo để giải thích lại kiến trúc.

| Đồng hồ demo | Thao tác | Lời thoại khi thực hiện |
|---|---|---|
| 0:00–0:20 | Chuyển từ PDF sang web đã mở sẵn. | "Cuối cùng, nhóm tích hợp các mô hình vào một ứng dụng web chạy local. Người dùng upload ảnh, chọn mô hình, so sánh kết quả và tải file PNG. Ứng dụng có hai tab Natural RGB và Brain MRI." |
| 0:20–1:20 | Natural RGB: dùng sample có sẵn hoặc ảnh LR đã chuẩn bị. Chọn SRResNet và SRGAN, chạy, so sánh cùng vùng chi tiết. Kéo slider LR/SR và zoom nếu cần. | "Với ảnh tự nhiên, người dùng có thể chạy nhiều model trên cùng input. SRResNet ưu tiên độ trung thực, còn SRGAN tăng chi tiết kết cấu. Ảnh đầu ra lớn gấp bốn lần mỗi chiều. Ta có thể đối chiếu trực tiếp, kéo thanh before-after và zoom cùng một vùng." |
| 1:20–2:15 | Upload ảnh mặt LR đã chuẩn bị, chọn SRGAN và SRGAN-Face. Quan sát mắt, mũi, miệng; không chờ quá lâu nếu xử lý chậm. | "Với ảnh chân dung, SRGAN-Face là mô hình mặc định cho ảnh tự nhiên. Mô hình ưu tiên độ khớp landmark. Ta có thể so sánh với SRGAN gốc, quan sát mắt, mũi và miệng. Quy trình sử dụng không đổi, chỉ khác checkpoint được chọn." |
| 2:15–3:10 | Chuyển sang Brain MRI. Dùng sample MRI tích hợp, chọn SRResNet-MRI mặc định, chạy và hiện LR/SR/HR nếu có. Chọn thêm SRGAN-MRI nếu còn thời gian. | "Tab MRI có hai model được huấn luyện riêng cho MRI. SRResNet-MRI là mặc định vì ưu tiên độ trung thực theo thiết kế. Khi upload một lát, ứng dụng lặp lát đó thành ba kênh. Khác benchmark offline, cách này không có ngữ cảnh của các lát liền kề thực." |
| 3:10–3:30 | Download một PNG rồi quay về PDF để kết luận. | "Cuối cùng, người dùng tải kết quả xuống dưới dạng PNG. Như vậy quy trình từ input, chọn mô hình, inference, so sánh và export đã hoàn chỉnh." |

**Chuẩn bị trước giờ trình bày**

- Từ repo chạy `start_local_web.cmd`, kiểm tra `http://127.0.0.1:8765`. Giữ cửa sổ server hoạt động.
- Kiểm tra cả hai tab và chạy thử từng checkpoint ít nhất một lượt để warm up; không chờ load model lần đầu trong phần demo.
- Ảnh natural và MRI có sample tích hợp (DIV2K 0518, IXI T1). Chuẩn bị sẵn một ảnh LR chân dung có thể so sánh được với SRGAN-Face; chọn case dựa trên chạy thử thực tế, không dùng ảnh collage kết quả làm đầu vào.
- Nếu muốn hiện HR bên cạnh, chuẩn bị cặp HR phù hợp cho ảnh upload. Không tự nhận một ảnh HR khác là ground truth.
- Mở sẵn tab web, file PDF và ảnh demo, ghi nhớ cách chuyển nhanh. Chuẩn bị một video capture hoặc ảnh kết quả chạy thật làm phương án dự phòng; video chưa được cung cấp trong deck.
- Nếu một lần chạy chậm trên 10 giây, chuyển sang ảnh/sample đã chạy sẵn hoặc ảnh chụp slide 17, không để mất toàn bộ thời lượng demo.
- Nếu bị hỏi latency: ảnh chụp 2,37 giây là một lần demo tương tác riêng; 236,1 ms ở B7 là median HTTP upload-to-PNG sau warm-up của 10 request local trên LR 192×128, bao gồm HTTP transport và tải PNG. Không dùng hai số như cùng một benchmark.

### Slide 18 — Conclusion

**18:20–19:05 | 45 giây**

**Lời thoại tiếng Việt**

> Tóm lại, dự án có ba kết quả chính. SRResNet đạt 29,01 dB trên DIV2K. Face adaptation giảm NME 40,1% so với SRGAN và 19,8% so với SRResNet. Trong benchmark MRI offline, thiết kế 2.5D giúp PSNR vùng foreground tăng 0,40 dB so với model 2D đối chứng.
>
> Nhóm tích hợp các mô hình vào một ứng dụng để người dùng chọn theo loại ảnh và mục tiêu tái tạo. Hướng phát triển tiếp theo là hỗ trợ upload một chuỗi lát MRI và đánh giá ảnh LR thu nhận thực tế. Kết quả MRI hiện tại phục vụ trực quan hóa nghiên cứu, không dùng để chẩn đoán lâm sàng.
>
> Em xin cảm ơn thầy và các bạn đã lắng nghe.

*Thao tác:* chỉ ba con số lớn; không đọc lại tất cả các dòng của bảng lựa chọn model.

## 3. Nếu bị chậm giờ

Mục tiêu bắt đầu demo ở **14:50**. Mốc bắt buộc kết thúc demo khoảng **18:20**, chuyển sang kết luận, đừng dùng hết 20 phút cho thao tác web.

| Mức trễ | Cách rút gọn |
|---|---|
| ≤30 giây | Dùng thời gian dự phòng. Không cần nói nhanh hơn. |
| 30–60 giây | Rút phần setup slide 3/5 và phần phân tích chi tiết ảnh ở slide 9/16; giữ nguyên kết luận định lượng. |
| >60 giây khi đến demo | Chỉ chạy natural + face hoặc natural + MRI live, minh họa domain còn lại bằng kết quả đã chạy thật. Giữ thao tác chọn model, so sánh và download. |
| Demo lỗi | Dùng ảnh chụp ở slide 17 hoặc video dự phòng, trình bày đúng workflow rồi sang kết luận. Không gọi ảnh chụp là live output. |

**Không cắt:** cơ chế residual/PixelShuffle và SRGAN, hai nhánh face adaptation, -40,1% NME, thiết kế MRI 2.5D và +0,40 dB với so sánh cùng recipe, việc lựa chọn model trong web, kết luận.

## 4. Chuẩn bị Q&A — chỉ mở backup khi được hỏi

Không tính B1–B7 vào 19:05. Phần này để cả team thống nhất câu trả lời.

| Backup | Câu hỏi có thể gặp | Trả lời ngắn |
|---|---|---|
| B1 | Tại sao dùng discriminator khác cho MRI? | Discriminator kiểu VGG của ảnh tự nhiên cho một logit trên mỗi crop. U-Net discriminator của MRI tạo dense logit map, phản hồi cục bộ, đặc biệt ở biên. Spectral normalization ràng buộc trọng số convolution. Điều đó không đảm bảo tuyệt đối chính xác về giải phẫu. |
| B2 | Heatmap loss có giải thích toàn bộ mức giảm NME không? | Không. Tại 20k, NME là 0,01921 nếu không có heatmap loss và 0,01862 nếu có, nhưng hai run còn khác về độ chính xác số học khi forward. Mức giảm 40,1% phản ánh toàn bộ adaptation 50k so với SRGAN gốc. |
| B3 | Face adaptation có làm giảm hiệu năng trên ảnh tự nhiên không? | Trên DIV2K, PSNR tăng từ 26,74 lên 27,26 dB và SSIM tăng từ 0,749 lên 0,767, nhưng LPIPS tăng từ 0,125 lên 0,136. Khả năng SR ảnh tự nhiên vẫn được giữ lại, với sự đánh đổi khác giữa fidelity và perception. |
| B4 | Tại sao chọn MRI Stage II ở 20k thay vì 25k? | Nhóm tối thiểu hóa DISTS validation với điều kiện SSIM foreground ít nhất 0,7703, khoảng 90% SSIM validation của Stage I. Checkpoint kết hợp được chọn tại 20k. Hai ablation riêng tại 25k nên không có cùng chính xác ngân sách update. |
| B5 | Kết quả có nhất quán giữa các cơ sở chụp không? | SRResNet-MRI 2.5D dẫn đầu PSNR và SSIM trong ROI trên cả ba cơ sở, SRGAN-MRI dẫn đầu DISTS. Fourier zero-fill thuộc thiết lập degradation khác, nên không coi đó là so sánh trực tiếp cùng điều kiện. |
| B6 | Web xử lý thế nào nếu chỉ nhận một lát MRI? | Ứng dụng lặp lát đó thành ba kênh. Kiểm tra với cùng checkpoint trên một lát giữa mỗi đối tượng cho PSNR 25,67 dB nếu dùng lát thực liền kề, và 25,05 dB nếu lặp lát. Đây là thử nghiệm riêng, không phải benchmark 2D và 2.5D đầy đủ; chưa có kết quả đối chứng 2D và 2.5D lặp lát trên toàn bộ test. |
| B7 | Inference nhanh thế nào và tại sao thời gian demo khác nhau? | Trên RTX 2050 với LR 256×256, SRGAN-Face có median runner 194,30 ms, peak CUDA allocated 598,5 MiB. Số 236,11 ms là median HTTP upload-to-PNG sau warm-up trên LR 192×128, gồm cả HTTP và tải PNG. Ảnh chụp 2,37 giây là một lần runner riêng, có thể gồm nạp model; chưa xác minh warm-up. Warm runner trên cùng input có median 92,0 ms. Tiling giảm bộ nhớ activation nhưng có thể tăng thời gian. |

**Các điểm cần nắm để giải thích thêm:**

- **Tại sao chọn Modified SRResNet thay vì ResNet cổ điển?** ResNet phân loại giảm độ phân giải qua các tầng và dùng classification head. Thiết kế đó không phù hợp với đầu ra là ảnh. Modified SRResNet giữ lưới LR trong phần trích xuất đặc trưng, học upsampling sub-pixel và cộng phần hiệu chỉnh vào ảnh bilinear. Đây là lý do thiết kế, không phải kết quả so sánh thực nghiệm với ResNet phân loại.
- **Tại sao chọn Modified SRResNet thay vì SRResNet gốc?** BasicSR bỏ Batch Normalization theo động cơ của EDSR là giữ dải giá trị đặc trưng linh hoạt khi tái tạo ảnh. Mạng dùng convolution 3×3 nhỏ hơn và skip bilinear trực tiếp trong không gian ảnh thay cho global shortcut đặc trưng của SRResNet gốc. SRResNet gốc đã dùng PixelShuffle; đây không phải đóng góp mới của nhóm. Nhóm không chạy ablation gốc và modified.
- **Tại sao dùng chung generator cho SRResNet, SRGAN và SRGAN-Face?** Giữ topology cố định giúp diễn giải ảnh hưởng của công thức training và làm triển khai inference gọn hơn. Face adaptation cũng tận dụng ánh xạ SR đã học. Các thực nghiệm so sánh công thức huấn luyện hoàn chỉnh, không khẳng định một kiến trúc vượt trội trong mọi trường hợp.
- **Tại sao dùng 2.5D thay vì 3D cho MRI?** 2.5D khai thác thông tin lát liền kề, giữ convolution 2D và quy trình tái tạo một lát. So sánh 2D và 2.5D cùng thiết lập kiểm tra ích lợi của ngữ cảnh liền kề. Nhóm không benchmark CNN 3D, nên lập luận chi phí tính toán là lý do thiết kế, không phải lợi thế đã đo so với 3D.

- Face checkpoint selection: score chuẩn hóa theo SRGAN gốc = 0,70 NME + 0,20 face LPIPS + 0,10 natural LPIPS (mỗi metric là tỷ số so với baseline), kèm các điều kiện kiểm soát landmark. Chọn checkpoint trên validation, không chọn trên test.
- SRGAN-Face có 1.517.571 trainable generator parameters như SRGAN và SRResNet; không cần FAN/VGG hay teacher khi inference.
- PixelShuffle x2 chuyển tensor từ 256 channels ở H×W thành 64 channels ở 2H×2W; không phải nội suy cố định.
- Số lần cập nhật optimizer khác số epoch. Không nói “400k epochs”.
- MRI 2.5D dùng convolution 2D và input là các lát cắt liền kề trong offline benchmark. Domain adaptation MRI được huấn luyện với data và objective riêng, không phải chỉ chạy các RGB checkpoint trên MRI.
- Khi được hỏi clinical use: thiết lập dùng simulated LR và healthy IXI subjects; không có clinical validation. Mục tiêu hiện tại là research visualization.
