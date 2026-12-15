# Mục tiêu project

Project #28, IT3320E, Application Track. [Yêu cầu chính thức](docs/PROJECT_REQUIREMENTS.md).

## 1. Bài toán

Xây dựng hệ thống phóng lớn ảnh tự nhiên ×4 bằng SRResNet và SRGAN trên DIV2K.
Người dùng tải ảnh, xem trước–sau và tải kết quả qua web local.

## 2. Phương pháp

| Thành phần | Lựa chọn |
| --- | --- |
|Dữ liệu |DIV2K, LR Bicubic×4 và HR; split750/50, đánh giá100ảnh officialvalidation |
|Generator |Modified SRResNet noBN, 16block, 64feature |
|Giai đoạn1 |SRResNet, L1 loss, 1M update, best995k theo PSNR |
|Giai đoạn2 |SRGAN, G/D với VGG perceptual và adversarial loss, 400k update, best145k theo LPIPS |
|Đánh giá |PSNR, SSIM, LPIPS, latency và memory |

## 3. Đầu ra

Source code, checkpoint, báo cáo PDF, slide và demo end-to-end.
Web mặc định SRGAN fine-tune mặt50k; SRGAN145k/SRResNet/Bicubic ở mục so sánh nâng cao.
[Trạng thái](PROGRESS.md) và [dàn ý báo cáo/slide](docs/REPORT_SLIDES_PLAN.md).
