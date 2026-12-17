# Project 28 — Kịch bản thuyết trình (20 phút)

**Deck:** `project28_beamer.pdf` — 18 slide chính, 7 slide backup (B1–B7).

**Mục tiêu:** làm rõ kiến thức Deep Learning, lựa chọn thiết kế, kết quả có kiểm chứng và sản phẩm end-to-end. Không đọc lại toàn bộ slide, bảng số liệu hay công thức. Lời thoại bằng tiếng Anh; chỉ dẫn sân khấu và mốc thời gian bằng tiếng Việt. Tập nói chậm, rõ và dừng ngắn khi chỉ vào hình.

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

> Phần **Lời thoại** là nội dung để nói. Phần *Thao tác* là chỉ dẫn sân khấu, không đọc thành lời. Những chi tiết bổ sung trong mục Q&A không nằm trong 19:05 chính.

### Slide 1 — Title

**00:00–00:15 | 15 giây**

**Lời thoại**

> Hello, everyone. Today, our team presents Project 28: Single-Image Super-Resolution for Medical and Natural Images. We trained and evaluated several super-resolution models and integrated them into a working web application.

*Thao tác:* không đọc tên, mã sinh viên và tên môn học.

### Slide 2 — Problem Statement

**00:15–00:55 | 40 giây**

**Lời thoại**

> The task is to reconstruct a high-resolution image from a single low-resolution observation. In this example, the generator takes a sixty-four by sixty-four image and produces a two-hundred-and-fifty-six by two-hundred-and-fifty-six image, increasing each dimension four times.
>
> The challenge is that several high-resolution images can correspond to the same low-resolution image. For natural images, we want convincing detail and texture. For brain MRI, we put greater emphasis on structural fidelity.

*Thao tác:* chỉ từ ảnh LR sang generator rồi ảnh SR. Không diễn giải từng ký hiệu trong biểu thức.

### Slide 3 — Datasets and Metrics

**00:55–01:45 | 50 giây**

**Lời thoại**

> We use three datasets: DIV2K for natural images, FFHQ128 for faces, and IXI T1 for brain MRI. Training, checkpoint selection, and final evaluation use separate data. For IXI, we split by subject and stratify by acquisition site to prevent leakage between slices from the same subject.
>
> PSNR and SSIM measure reconstruction fidelity; higher is better. LPIPS and DISTS measure learned feature distances; lower is better. For faces, normalized mean error, or NME, measures landmark displacement relative to face width. These complementary metrics reveal different aspects of reconstruction quality.

*Thao tác:* chỉ các dataset và hướng mũi tên metric; không đọc từng số trong bảng.

### Slide 4 — SRResNet Architecture

**01:45–02:50 | 65 giây**

**Lời thoại**

> Why not use a conventional ResNet? A classification ResNet reduces spatial resolution and ultimately predicts a class. Super-resolution requires a spatially aligned image output. We therefore adopt BasicSR's Modified SRResNet, which processes features on the smaller LR grid to reduce computation.
>
> Compared with the original SRResNet, the modified version removes batch normalization to preserve flexible feature ranges for reconstruction. Sixteen residual blocks retain identity paths for features and gradients.
>
> Each upsampling convolution predicts 256 channels. PixelShuffle rearranges them into 64 channels at twice the resolution, followed by LeakyReLU. Two stages give four-times SR. Finally, a bilinear image-level skip supplies the coarse image, so the network learns a correction rather than reconstructing the entire image from scratch. The generator contains about 1.52 million parameters.

*Thao tác:* đi theo luồng chính, sau đó chỉ lần lượt sơ đồ b (Residual block), c (Upsampling stage) và công thức tổng đầu ra.

### Slide 5 — SRResNet Training

**02:50–03:35 | 45 giây**

**Lời thoại**

> We train SRResNet from scratch using pixel-wise L1 loss. Unlike L2, L1 penalizes error linearly rather than quadratically, so large individual errors have less disproportionate influence. It provides a simple reconstruction objective that prioritizes pixel fidelity.
>
> Training uses thirty-two-pixel LR and one-hundred-and-twenty-eight-pixel HR crops, Adam, and cosine restarts. The budget is one million optimizer updates, not epochs.
>
> As shown in the validation curve, the model gradually converges. We select the 995k checkpoint by maximum internal validation PSNR, then use it to initialize SRGAN.

*Thao tác:* chỉ đỉnh 995k; không đọc lần lượt learning rate và mọi tham số.

### Slide 6 — SRGAN Framework

**03:35–04:30 | 55 giây**

**Lời thoại**

> Why use SRGAN after training SRResNet? A pixel-only objective favors a representative prediction when several textures fit the same LR observation. This can produce smooth images. Adversarial and feature supervision encourage more convincing textures.
>
> We retain exactly the same generator and initialize it from the selected SRResNet checkpoint rather than training a GAN from scratch. This provides an existing LR-to-HR mapping that the new objectives can refine. The discriminator learns to distinguish real HR from generated SR, while frozen VGG19 provides paired feature targets.
>
> Only the generator is needed during inference, so extending SRResNet to SRGAN introduces no extra inference networks.

*Thao tác:* lần theo sơ đồ G, D, frozen VGG; chuyển luôn sang loss để giải thích cơ chế.

### Slide 7 — SRGAN Objectives

**04:30–05:25 | 55 giây**

**Lời thoại**

> The three losses serve different purposes. Pixel loss anchors the prediction to the paired HR image. VGG loss compares learned features, which capture differences in structure and texture that pixel errors alone may miss. The adversarial loss encourages generated images to look realistic to the discriminator.
>
> Using adversarial loss alone would not require the output to match its particular reference, so we retain both paired losses. The generator and discriminator are updated alternately using the weights shown here. We train for 400k updates and select the 145k checkpoint by minimum validation LPIPS, reflecting the perceptual objective.

*Thao tác:* chỉ ba thành phần và công thức tổng, không đọc triển khai logarithm.

### Slide 8 — DIV2K Quantitative Results

**05:25–06:30 | 65 giây**

**Lời thoại**

> We evaluate both models against Bicubic interpolation on one hundred held-out DIV2K images.
>
> SRResNet achieves the highest PSNR, twenty-nine point zero one decibels, an improvement of two point three two decibels over Bicubic. It also achieves the highest SSIM, zero point eight two one.
>
> SRGAN has lower PSNR than SRResNet, but its LPIPS decreases from zero point two seven one to zero point one two five. Importantly, SRGAN achieves lower LPIPS on ninety-nine out of one hundred images, showing that this improvement is consistent across the evaluation set.
>
> These results demonstrate a trade-off. SRResNet prioritizes pixel and structural fidelity, while SRGAN prioritizes learned feature similarity. The next slide shows what this means visually.

*Thao tác:* chỉ 29,01 dB, +2,32 dB, 0,125 và 99/100. Không gọi SRGAN tốt hơn về tất cả metric.

### Slide 9 — DIV2K Visual Comparison

**06:30–07:15 | 45 giây**

**Lời thoại**

> Both rows compare matched regions from the same inputs and references. In the first row, SRGAN produces more distinct fur textures, while Bicubic and SRResNet appear smoother.
>
> However, look at the red boxes in the second row. Some text strokes generated by SRGAN differ from the ground truth. Sharper details are not necessarily accurate details.
>
> We observed a similar problem in portraits, where the eyes, nose, or mouth can be distorted. This motivates our face adaptation approach.

*Thao tác:* chỉ cùng vùng khoanh đỏ ở hai cột SRGAN và HR; chuyển mạch sang ảnh mặt.

### Slide 10 — Landmark-Guided Face Adaptation

**07:15–08:20 | 65 giây**

**Lời thoại**

> Why adapt SRGAN instead of training a separate face restoration network? Its pretrained generator already performs four-times super-resolution and models natural textures. Fine-tuning reuses this mapping while addressing facial structure, without changing inference architecture.
>
> Ordinary pixel and VGG losses do not explicitly supervise landmark locations. We therefore use a frozen 68-point Face Alignment Network, or FAN, to compare heatmaps from the SR and HR images. This provides spatial supervision for eyes, nose, and mouth.
>
> Training only on faces could change general-image behavior. To mitigate this, our second branch uses the frozen original SRGAN as a teacher on natural images. Both branches update the same generator, which remains the only network needed for inference.

*Thao tác:* chỉ nhánh trên rồi nhánh dưới. Đây là một thiết kế quan trọng, không lướt qua cả hai nhánh.

### Slide 11 — Face Adaptation Objectives

**08:20–09:20 | 60 giây**

**Lời thoại**

> The face objective combines pixel, multi-level VGG, and landmark heatmap losses. Why heatmaps rather than just pixel or feature loss? Heatmaps encode where each landmark should appear, providing direct spatial guidance.
>
> The mask selects reliable HR landmarks, and the squared error is normalized by target heatmap energy. FAN stays frozen to provide stable targets, but gradients flow through its input to the generator.
>
> The retention loss matches the adapted output to the original SRGAN on natural images. Each optimizer update uses six face microbatches and two natural-image microbatches. We omit adversarial training in this stage because our adaptation objective emphasizes reconstruction and landmark agreement.

*Thao tác:* chỉ mask và mẫu số phía trái, rồi teacher ở phía phải; nhấn mạnh tỷ lệ 6:2.

### Slide 12 — Face Results

**09:20–10:30 | 70 giây**

**Lời thoại**

> We select the 50k checkpoint using a validation score that prioritizes landmark consistency while accounting for feature distances on both face and natural images. We then evaluate it on five thousand held-out faces.
>
> Compared with the original SRGAN, NME falls by forty point one percent, and by nineteen point eight percent compared with SRResNet. SRResNet still achieves the highest PSNR and SSIM, while SRGAN has the lowest face LPIPS. SRGAN-Face achieves the best landmark consistency of the three.
>
> The example illustrates the change in facial structure compared with the HR reference. LPIPS increases, reflecting a trade-off with the perceptual objective. NME measures detector-based landmark agreement, not identity preservation.
>
> This improvement reflects the full adaptation procedure. We therefore choose SRGAN-Face as the default natural-image model in our application.

*Thao tác:* chỉ số -40,1% trước, rồi so ảnh theo thứ tự LR, SRGAN, Face, HR. Không quy toàn bộ mức giảm cho riêng heatmap loss; nếu được hỏi, mở B2.

### Slide 13 — IXI Data and 2.5D Generator

**10:30–11:35 | 65 giây**

**Lời thoại**

> MRI is a 3D volume made of consecutive 2D slices. We use T1 MRI from 581 IXI subjects. In single-slice 2D SR, one LR slice enters the network and a 2D convolution moves across height and width. It reconstructs one HR slice but cannot see neighboring anatomy. In full 3D SR, convolution also moves along depth, capturing relationships across slices at higher computational and memory cost.
>
> We choose 2.5D as a compromise: the previous, center and next LR slices are stacked as three channels, not RGB colors. The first 2D convolution mixes them; the residual blocks and PixelShuffle reconstruct only the center slice, with a bilinear skip from that slice. This exploits local 3D anatomical context without full 3D convolutions.
>
> We compare against a matched 2D model to measure the benefit of neighboring slices.

*Thao tác:* chỉ sơ đồ ba lát input và một lát output. Lưu ý offline 2.5D có các lát liền kề thực; chưa giải thích chế độ upload một lát cho đến demo.

### Slide 14 — Two-Stage MRI Training

**11:35–12:40 | 65 giây**

**Lời thoại**

> Why change the natural-image training recipe for MRI? Accurate intensity and local structure matter more than natural-looking texture. Stage I therefore combines Charbonnier reconstruction loss, FFT loss for frequency-domain agreement, and SSIM loss for structural similarity.
>
> For Stage II, deeper VGG features emphasize higher-level natural-image content. We instead use shallow VGG features to compare local edges and patterns. The natural-image discriminator produces one score for an entire crop. Our U-Net discriminator preserves spatial detail through skip connections and produces a dense logit map, supplying localized feedback on structures such as tissue boundaries. Spectral normalization constrains discriminator weights.
>
> We select the 20k checkpoint by minimum validation DISTS under an SSIM threshold to retain reference fidelity.

*Thao tác:* chỉ hai hàm loss và dense logit map. Nếu hỏi ngưỡng cụ thể, B4 có 0,7703.

### Slide 15 — IXI Quantitative Results

**12:40–14:00 | 80 giây**

**Lời thoại**

> We evaluate on sixty held-out subjects and more than seven thousand slices. Each subject has equal weight in the final averages.
>
> SRResNet-MRI 2.5D achieves the highest foreground-region PSNR, twenty-six point five six decibels, compared with twenty-three point one zero for Bicubic. It also achieves the highest SSIM.
>
> Our controlled comparison is especially important. The 2D and 2.5D models use the same training recipe, data split, and degradation. Neighboring slices improve mean PSNR by zero point four zero decibels. The paired ninety-five-percent confidence interval, from zero point three eight eight to zero point four one eight decibels, is entirely positive. PSNR improves for all sixty subjects. This supports the benefit of adjacent-slice context in our experimental setting.
>
> SRGAN-MRI achieves better LPIPS and DISTS, but loses one point one seven decibels of PSNR relative to SRResNet-MRI. Since MRI reconstruction prioritizes reference fidelity, we choose SRResNet-MRI as the default model and keep SRGAN-MRI as an alternative for comparison.

*Thao tác:* chỉ 26,56 dB và +0,40 dB với CI trước, sau đó chỉ LPIPS/DISTS. ROI ở đây là bounding box vùng đầu, không phải phân đoạn riêng mô não. Đây là bằng chứng mạnh nhất cho thiết kế 2.5D; không bỏ qua.

### Slide 16 — IXI Qualitative Results

**14:00–14:50 | 50 giây**

**Lời thoại**

> Here we compare the same region from a held-out MRI slice against its HR reference. The learned models recover more local detail than Bicubic.
>
> The lower row shows absolute-error maps on a common scale. For this particular crop, SRResNet-MRI achieves the lowest mean absolute error, about zero point zero five nine, compared with zero point zero eight two for Bicubic. This example supports the quantitative results.
>
> A visually sharper MRI reconstruction may still deviate from the reference, which reinforces our choice of a fidelity-oriented default model.

*Thao tác:* chỉ vùng ROI và error map. Các giá trị MAE là của crop minh họa, không phải trung bình toàn tập.

### Slide 17 — Live Demo

**14:50–18:20 | 3 phút 30 giây, gồm cả thao tác**

**Mục tiêu:** chứng minh hệ thống thực sự hoạt động từ input đến output, cho phép chọn mô hình theo mục đích và xử lý cả hai domain. Không dùng demo để giải thích lại kiến trúc.

| Đồng hồ demo | Thao tác | Lời thoại khi thực hiện |
|---|---|---|
| 0:00–0:20 | Chuyển từ PDF sang web đã mở sẵn. | "Finally, we integrate the models into a local web application. Users upload an image, select a model, compare the outputs, and download a PNG. The application has separate Natural RGB and Brain MRI tabs." |
| 0:20–1:20 | Natural RGB: dùng sample có sẵn hoặc ảnh LR đã chuẩn bị. Chọn SRResNet và SRGAN, chạy, so sánh cùng vùng chi tiết. Kéo slider LR/SR và zoom nếu cần. | "For natural images, users can run multiple models on the same input. Here, SRResNet prioritizes reference fidelity, while SRGAN enhances textures. The output is four times larger in each dimension. We can compare the results directly, move the before-and-after slider, and zoom into the same region." |
| 1:20–2:15 | Upload ảnh mặt LR đã chuẩn bị, chọn SRGAN và SRGAN-Face. Quan sát mắt, mũi, miệng; không chờ quá lâu nếu xử lý chậm. | "For portraits, we use SRGAN-Face, the default model for natural images. The adaptation prioritizes landmark consistency. We can compare it with the original SRGAN and inspect details around the eyes, nose, and mouth. The workflow stays the same; only the selected checkpoint changes." |
| 2:15–3:10 | Chuyển sang Brain MRI. Dùng sample MRI tích hợp, chọn SRResNet-MRI mặc định, chạy và hiện LR/SR/HR nếu có. Chọn thêm SRGAN-MRI nếu còn thời gian. | "The MRI tab contains two models trained specifically on MRI. SRResNet-MRI is the default because it achieves higher reference fidelity. For a single uploaded slice, the application repeats it across three input channels. Unlike the offline benchmark, this does not provide real adjacent-slice context." |
| 3:10–3:30 | Download một PNG rồi quay về PDF để kết luận. | "Finally, the user can download the result as a PNG. This completes our end-to-end workflow, from image input to model selection, inference, comparison, and export." |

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

**Lời thoại**

> To conclude, our project has three main results. SRResNet reaches twenty-nine point zero one decibels on DIV2K. Face adaptation reduces landmark error by forty point one percent relative to SRGAN, and nineteen point eight percent relative to SRResNet. Finally, 2.5D MRI reconstruction improves foreground-region PSNR by zero point four decibels over the matched 2D model.
>
> We integrate these models into one application, letting users select a model according to their image domain and reconstruction objective. Future work includes MRI slice-stack uploads and evaluation on acquired low-resolution data. Our current MRI results support research visualization, not clinical diagnosis.
>
> Thank you for listening.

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
| B1 | Why use a different discriminator for MRI? | The natural-image VGG-style discriminator gives one logit per crop. The MRI U-Net discriminator gives a dense logit map for local feedback, especially around boundaries. Spectral normalization constrains its convolution weights. This does not guarantee anatomical accuracy. |
| B2 | Does heatmap loss explain the entire NME reduction? | No. At 20k, NME is 0.01921 without heatmap loss and 0.01862 with it, but the runs also differ in forward precision. The 40.1% reduction represents the full 50k adaptation relative to the original SRGAN. |
| B3 | Does face adaptation reduce performance on general natural images? | On DIV2K, PSNR rises from 26.74 to 27.26 and SSIM from 0.749 to 0.767, while LPIPS increases from 0.125 to 0.136. General super-resolution capability is retained, with a different fidelity-perception trade-off. |
| B4 | Why select MRI Stage II at 20k rather than 25k? | We minimize validation DISTS subject to foreground-region SSIM of at least 0.7703, about 90% of Stage I validation SSIM. The selected combined model is at 20k. The two separate ablations are at 25k, so their endpoints are not perfectly matched. |
| B5 | Are the results consistent across acquisition sites? | SRResNet-MRI 2.5D leads in ROI PSNR and SSIM at all three sites, while SRGAN-MRI leads in DISTS. Fourier zero-fill uses a separate degradation, so we should not treat it as a directly matched comparison. |
| B6 | What happens when the web app receives only one MRI slice? | It repeats that slice across the three input channels. Using the same checkpoint on one middle slice per subject, true neighboring inputs achieve 25.67 dB and repeated-slice inputs achieve 25.05 dB. This is a separate test from the full 2D versus 2.5D benchmark. |
| B7 | How fast is local inference, and why does the demo time differ? | On an RTX 2050 with a 256 by 256 LR input, SRGAN-Face has 194.30 ms median runner latency and 598.5 MiB peak allocated CUDA memory. The 236.1 ms figure is a separate warm HTTP upload-to-PNG benchmark on a 192 by 128 input, including HTTP transport and PNG download. The 2.37-second screenshot reports one interactive runner measurement, which can include model loading; its warm-up state is unverified. The matching warm runner median is 92.0 ms. Tiling reduces peak activation memory but may increase latency. |

**Các điểm cần nắm để giải thích thêm:**

- **Why Modified SRResNet instead of classical ResNet?** Standard classification ResNet uses progressive downsampling and a classification head. These do not satisfy dense image reconstruction. Modified SRResNet preserves the LR spatial grid in the trunk, learns a sub-pixel upsampling head, and adds an image-space residual to a coarse bilinear estimate. This explains the design choice, not a measured comparison against an unmodified classifier.
- **Why Modified SRResNet instead of the original SRResNet?** The BasicSR variant removes batch normalization, following EDSR's motivation of preserving feature-range flexibility in image reconstruction. It uses smaller 3×3 convolutions and a direct bilinear image-space skip instead of the original feature-space global shortcut. The original SRResNet already uses PixelShuffle; it is not a new contribution introduced by our team. We did not run a separate original-vs-modified SRResNet ablation.
- **Why reuse one generator for SRResNet, SRGAN and SRGAN-Face rather than compare unrelated architectures?** The generator topology stays fixed, making differences in training objectives easier to interpret and keeping the inference implementation compact. The face adaptation also reuses an already trained SR mapping. Our experiments compare the trained recipes rather than claiming that one architecture is universally superior.
- **Why 2.5D rather than full 3D for MRI?** It incorporates adjacent-slice information while preserving a 2D network and single-plane reconstruction workflow. The matched 2D-vs-2.5D experiment tests the usefulness of the neighboring input. We did not benchmark a full 3D CNN, so the computational rationale is a design consideration, not a measured speed or quality advantage over 3D.

- Face checkpoint selection: score chuẩn hóa theo SRGAN gốc = 0,70 NME + 0,20 face LPIPS + 0,10 natural LPIPS (mỗi metric là tỷ số so với baseline), kèm các điều kiện kiểm soát landmark. Chọn checkpoint trên validation, không chọn trên test.
- SRGAN-Face có 1.517.571 trainable generator parameters như SRGAN và SRResNet; không cần FAN/VGG hay teacher khi inference.
- PixelShuffle x2 chuyển tensor từ 256 channels ở H×W thành 64 channels ở 2H×2W; không phải nội suy cố định.
- Số lần cập nhật optimizer khác số epoch. Không nói “400k epochs”.
- MRI 2.5D dùng convolution 2D và input là các lát cắt liền kề trong offline benchmark. Domain adaptation MRI được huấn luyện với data và objective riêng, không phải chỉ chạy các RGB checkpoint trên MRI.
- Khi được hỏi clinical use: thiết lập dùng simulated LR và healthy IXI subjects; không có clinical validation. Mục tiêu hiện tại là research visualization.
