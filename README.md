# Image Super-Resolution ×4

Project #28 thuộc học phần IT3320E, theo hướng Application Track.
Đích đến là ứng dụng nhận ảnh RGB, upscale ×4 và cho phép xem, tải kết quả.
Ba phương pháp dự kiến trong ứng dụng là Bicubic, SRResNet và SRGAN.
Đề chính thức đã được đối chiếu; luồng giao diện và Bicubic là cách nhóm cụ thể hóa đề.

## Bắt đầu đọc

| Cần tìm | Tài liệu chuẩn |
| --- | --- |
| Mục tiêu, phạm vi và tiêu chí hoàn thành | [plainning.md](plainning.md) |
| Đề chính thức, số trang và phần nhóm tự chọn | [Yêu cầu project](docs/PROJECT_REQUIREMENTS.md) |
| Trạng thái hiện tại và việc tiếp theo | [PROGRESS.md](PROGRESS.md) |
| Quy tắc cho agent và đường dẫn đọc tiếp | [AGENTS.md](AGENTS.md) |
| Vai trò assistant và cách hướng dẫn | [TEACHING_GUIDE.md](TEACHING_GUIDE.md) |
| Checkpoint, kết quả và nguồn kỹ thuật | [Danh mục mô hình](docs/MODELS.md) |
| Quy trình nhận output và danh mục lượt chạy mới | [Quản lý output](docs/OUTPUTS.md) |
| Lý do các quyết định đã thay đổi | [Quyết định](docs/decisions/README.md) |
| Nhật ký cũ và lộ trình học ban đầu | [Lịch sử](docs/history/README.md) |

## Cấu trúc workspace

- `lesson_*.ipynb` chứa bài học, kiểm tra và thực nghiệm theo từng giai đoạn.
- `data/DIV2K/` chứa cặp ảnh HR/LR.
- `data/splits/` chứa manifest chia tập.
- `outputs/` chứa checkpoint, log, ảnh và báo cáo kiểm tra.
- `docs/` chứa danh mục kỹ thuật, quyết định và lịch sử.
- `tmp/` chứa công cụ hỗ trợ nội bộ theo từng công việc.

## Cách sử dụng hiện tại

Workspace đang có notebook và checkpoint đã chạy thực tế.
Trạng thái lựa chọn model và mức hoàn thiện ứng dụng được ghi ở PROGRESS.md.
Đang xét lại cách xây cả SRResNet/SRGAN; hiện đã chốt baseline Modified SRResNet noBN1Mupdate trên Kaggle T4.
[Lesson24](lesson_24_msrresnet_baseline_kaggle.ipynb) dành cho baseline mới; chạy/nối phiên trực tiếp, đã bỏ preflight theo yêu cầu20/11.
Đã nhận [kết quả phiên01](docs/runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md) của lượt mới:
last47.445, best45.000; cần ưu tiên khâu cấp batch trước phiên dài tiếp theo. Kết quả cũ giữ làm lịch sử.
Chọn notebook theo công việc đã thống nhất và dùng môi trường Python của project.
Đọc phần setup, đường dẫn và hành vi khởi tạo/resume trước khi chạy cell.
Hướng dẫn khởi chạy ứng dụng sẽ được bổ sung khi đã có bản ứng dụng được kiểm tra.

## Nguyên tắc tài liệu

File ở thư mục gốc giữ ngắn và dẫn tới chi tiết theo nhu cầu.
Mỗi loại thông tin có một tài liệu chuẩn để cập nhật.
Kết quả và lập luận kỹ thuật chi tiết được dẫn tới artifact tương ứng.
Nhật ký lịch sử được đọc theo câu hỏi đang cần giải quyết.
