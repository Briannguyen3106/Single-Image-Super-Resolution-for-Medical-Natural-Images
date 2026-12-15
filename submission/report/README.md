# Báo cáo

Đọc [report.pdf](report.pdf). Source LaTeX ở [main.tex](main.tex), chia theo chương trong [sections](sections/).

| Phần | Nội dung |
| --- | --- |
|1 |Bài toán phóng lớn ảnh tự nhiên ×4 và nhu cầu người dùng |
|2 |SRResNet, SRGAN, perceptual loss và adversarial loss |
|3 |DIV2K, preprocessing và chia tập |
|4 |Huấn luyện hai giai đoạn và chọn checkpoint |
|5 |Thiết kế web và luồng sử dụng end-to-end |
|6 |PSNR/SSIM/LPIPS, NME theo kích thước LR, ảnh held-out và benchmark bốn phương pháp |
|7 |Kết luận |

Sử dụng số liệu và hình từ [results](../results/) theo [protocol đánh giá](../../docs/EVALUATION.md).

Build từ thư mục này bằng `powershell -File build.ps1` hoặc mở `main.tex` trong VS Code và dùng LaTeX Workshop. [Manifest bằng chứng](evidence_manifest.json) ghi nguồn và hash của các hình.
