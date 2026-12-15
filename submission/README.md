# Phóng lớn ảnh ×4 với SRResNet và SRGAN

> Khi clone từ GitHub, xem hướng dẫn tại [README ở root](../README.md). Thư mục này mô tả snapshot nộp chạy local với các checkpoint và ảnh mẫu đã đóng gói.

Ứng dụng web nhận ảnh PNG/JPEG, phóng lớn ×4, cho xem trước–sau và tải kết quả PNG.
SRGAN-Face 50k là lựa chọn mặc định. SRResNet, SRGAN và Bicubic có trong mục so sánh.

## Trình tự đọc

| Bước | Nội dung | Tài liệu |
| --- | --- | --- |
|1 |Dữ liệu và tiền xử lý |[DATASET](docs/DATASET.md) |
|2 |Mô hình và hệ thống |[ARCHITECTURE](docs/ARCHITECTURE.md) |
|3 |Huấn luyện và chọn checkpoint |[TRAINING](docs/TRAINING.md) |
|4 |Chất lượng và hiệu năng |[EVALUATION](docs/EVALUATION.md) |
|5 |Cài đặt và chạy demo |[SETUP](docs/SETUP.md) |
|6 |Nguồn tham chiếu và đóng góp |[SOURCES](docs/SOURCES.md) |

## Chạy nhanh

1. Cài thư viện theo [SETUP](docs/SETUP.md).
2. Mở [start_local_web.cmd](source/start_local_web.cmd).
3. Truy cập `http://127.0.0.1:8765`, chọn ảnh và bấm **Phóng lớn ảnh ×4**.

Ảnh demo: [0860x4.png](source/data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png).

## Cấu trúc

| Thư mục | Nội dung |
| --- | --- |
|`source/` |Source web, notebook huấn luyện, checkpoint và test |
|`docs/` |Dữ liệu, kiến trúc, huấn luyện, đánh giá và hướng dẫn chạy |
|`results/` |Cấu hình, history, metric, biểu đồ và ảnh kết quả |
|`report/` |Báo cáo PDF |
|`slides/` |Slide thuyết trình |

[MANIFEST.json](MANIFEST.json) ghi kích thước, SHA256 và nguồn của từng file.
