# Báo cáo

Mở [report.pdf](report.pdf) hoặc xem [main.tex](main.tex) và các chương trong [sections](sections/).

| Chương | Nội dung |
| --- | --- |
| 1 | Động lực, phạm vi và đóng góp của hệ thống SR ×4 |
| 2 | Công trình liên quan về tái tạo, texture, ảnh mặt và MRI |
| 3 | Phát biểu bài toán và nguyên tắc đánh giá chung |
| 4 | Natural Images, từ DIV2K và thiết kế SRResNet/SRGAN đến đánh giá FFHQ và giới hạn |
| 5 | Brain MRI, từ IXI T1 và thiết kế 2D/2.5D đến kết quả và giới hạn |
| 6 | Luồng dùng web, chi phí tính toán, latency và bộ nhớ |
| 7 | Kết luận và hướng mở rộng |

Các bảng sử dụng số liệu đã lưu trong [results](../results/). [Phụ lục](sections/08_reproducibility.tex) liệt kê nguồn dữ liệu, cấu hình và kết quả có thể đối chiếu. [Manifest](evidence_manifest.json) ghi nguồn và SHA256 của các tài sản, kể cả nguồn ghim theo commit Git.

Build từ thư mục này bằng `powershell -File build.ps1` hoặc mở `main.tex` trong VS Code với LaTeX Workshop. Chạy `python draw_domain_architectures.py` để vẽ lại các sơ đồ SRGAN, SRGAN-Face, MRI và luồng ứng dụng. Các ảnh minh họa được cắt từ ảnh kết quả có sẵn trong thư mục `figures/`.
