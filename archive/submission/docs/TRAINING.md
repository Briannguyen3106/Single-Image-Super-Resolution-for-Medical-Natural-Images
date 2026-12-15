# Xây dựng và huấn luyện mô hình

Nhóm dùng Modified SRResNet noBN 16block/64feature ×4 tham chiếu BasicSR,
không phải bản tái lập nguyên xi kiến trúc SRResNet có BN trong paper SRGAN gốc.
[Nguồn và phần thích nghi](SOURCES.md).

## Hai giai đoạn đã hoàn tất

| Giai đoạn | Khởi tạo / mục tiêu | Cấu hình chính | Chọn checkpoint |
| --- | --- | --- | --- |
| SRResNet | G train từ đầu, L1 reconstruction | 1M update, batch16, Adam2e-4, cosine4×250k | Max meanPSNR:995k |
| SRGAN | G từ best995k; D khởi tạo mới, VGG19 pretrained cố định | 400k update, batch16, hai Adam1e-4, LR×0,5 tại50k/100k/200k/300k | Min meanLPIPS:145k |

GAN cập nhật **cả G và D**, VGG không học. Objective G:
`0.01 × L1_pixel + 1.0 × L1_VGG19_conv5_4_preReLU + 0.005 × GAN_BCE`.
D là VGGStyleDiscriminator128, phân biệt HR thật và ảnh G sinh ra;
GAN dùng BCEWithLogits. VGG nhận ImageNet normalization.
Cả hai giai đoạn FP32, Adam betas(0.9,0.99), không EMA, validation mỗi5k.
[Config SRResNet](../results/srresnet/config.json), [config SRGAN](../results/srgan/config.json)
là căn cứ tham số chính xác.

## Chạy lại trên Kaggle

1. Import [Notebook24](../source/lesson_24_msrresnet_baseline_kaggle.ipynb), gắn DIV2K
   theo [DATASET](DATASET.md). Dùng GPU T4. Cài phần phụ thuộc khi notebook yêu cầu.
2. Fresh: đặt `RESUME_FROM=None` rõ ràng trước setup. Chạy tuần tự các cell,
   chỉ bật `RUN_LONG_TRAINING=True` khi muốn huấn luyện. Xuất Output cuối phiên.
3. Resume: gắn ZIP Output đúng lượt vào Input, chọn `RESUME_FROM` đúng nguồn.
   Last giữ optimizer/scheduler/RNG/cursor/pending validation; best chỉ dùng inference.
4. GAN fresh: import [Notebook25](../source/lesson_25_msrgan_kaggle.ipynb), gắn cùng DIV2K
   và [lesson25_best995k_pretrain_input.zip](../source/training_inputs/lesson25_best995k_pretrain_input.zip).
   Đặt `RESUME_FROM=None`, `G_PRETRAIN_FROM='auto'` khi chỉ có một nguồn phù hợp.
5. Kiểm nguồn best995k, chạy tuần tự và bật training có chủ đích. Nếu train lại baseline
   tạo checkpoint mới thì cần tạo lại gói khởi tạo tương ứng, không dùng nhầm best của lượt cũ.
6. GAN resume cần OutputGAN đầy đủ và nguồn VGG. Không dùng bestG để resume.

Hai notebook có thể giữ lựa chọn resume từ quá trình nghiên cứu; kiểm cell thiết lập
trước khi chạy. Bộ bàn giao **không kèm last.pt/optimizer để nối lượt cũ**; có source
để chạy mới và bestG để demo. Trọng số VGG/LPIPS có thể cần tải phụ thuộc/Internet;
gói khởi tạo đã kèm VGG19 features. Web chỉ cần G, không cần D/VGG.

## Bằng chứng thực tế

[History SRResNet](../results/srresnet/history.json) có201mốc0–1M;
[history GAN](../results/srgan/history.json) có81mốc0–400k.
Runtime ở mỗi thư mục ghi phiên bản thực tế trên Kaggle; khác môi trường web local.
GPU được ghi là T4, device_count2 không có nghĩa code đã train đaGPU.
BestGAN145k không thay đổi đến400k; chọn theo tiêu chí LPIPS đã đặt trước.
Việc đóng gói này không chạy notebook, train hoặc benchmark mới.

## Biểu đồ theo tiến trình huấn luyện

![PSNR, SSIM, LPIPS trên50ảnh nội bộ theo update](../results/evaluation/figures/training_quality_curves.png)

Chấm tím là checkpoint được chọn:SRResNet995k theoPSNR vàSRGAN145k theoLPIPS. Đường ngang làBicubic.
50ảnh này dùng chọn checkpoint, không phải100ảnh officialvalidation.

![Training loss và lịch learning rate](../results/evaluation/figures/training_loss_lr.png)

Loss hai giai đoạn có định nghĩa khác nhau, không so trị số trực tiếp. History này chỉ có L1baseline/Gtotal, không có đường lossD.
[CSV vẽ hình](../results/evaluation/figures/training_curve_data.csv), [provenance](../results/evaluation/figures/provenance.json).

Phiên bản sản phẩm đã chốt11/12; xem [quyết định và giới hạn](FINAL_SCOPE.md).
