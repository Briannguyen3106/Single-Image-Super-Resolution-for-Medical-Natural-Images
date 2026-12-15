# Image Super-Resolution ×4 — bộ bàn giao dự kiến

Ứng dụng web local phóng ảnh RGB ×4 bằng SRGAN, xem trước–sau bằng thanh kéo và tải PNG.
Có SRResNet và Bicubic trong mục so sánh nâng cao. Phạm vi: ảnh tự nhiên DIV2K Bicubic ×4.
Đây là bộ source và bằng chứng đã chọn lọc; **chưa phải bộ nộp hoàn tất**.

## Lộ trình đọc dành cho giảng viên

| Mục đích | Đọc / mở |
| --- | --- |
| Chạy demo ngay | [Cài đặt và demo](docs/SETUP.md) |
| Hiểu luồng hệ thống và vị trí source | [Kiến trúc](docs/ARCHITECTURE.md) |
| Xem dataset, preprocessing và split | [Dữ liệu](docs/DATASET.md) |
| Xem cách xây dựng và huấn luyện G/D | [Huấn luyện](docs/TRAINING.md) |
| Xem metric, bằng chứng và giới hạn | [Đánh giá](docs/EVALUATION.md) |
| Phân biệt phần tự làm và tái sử dụng | [Nguồn và giấy phép](docs/SOURCES.md) |
| Kiểm tra những gì còn thiếu trước nộp | [Checklist](CHECKLIST.md) |

## Chạy nhanh

1. Cài môi trường theo [SETUP.md](docs/SETUP.md).
2. Mở [source/start_local_web.cmd](source/start_local_web.cmd).
3. Truy cập http://127.0.0.1:8765, chọn ảnh, bấm phóng lớn, kéo so sánh và tải PNG.

Ví dụ LR có HR: [0860x4.png](source/data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png).
[Ảnh giao diện đã lưu](results/web/saved_result_preview.png) dùng kết quả suy luận cũ;
kiểm thử thanh kéo dùng API fixture, không phải phép đánh giá chất lượng mới.

## Nội dung bộ bàn giao

| Thư mục / file | Nội dung |
| --- | --- |
| `source/` | Source web, hai notebook chính, snapshot mã đã chạy, checkpoint, mẫu dữ liệu và test |
| `docs/` | Sáu tài liệu giúp đọc, chạy lại và kiểm tra phương pháp |
| `results/` | History/config/runtime, metric từng ảnh, preview và bằng chứng UI đã có |
| `report/` | Vị trí đặt báo cáo cuối; hiện chưa có báo cáo cuối |
| `slides/` | Vị trí đặt slide; hiện chưa có slide cuối |
| `MANIFEST.json` | Danh mục file, SHA256 và nguồn bản sao để đối chiếu |

## Trạng thái hiện tại

SRResNet đã train đủ 1.000.000 update, dùng best995k. GAN đã train đủ 400.000 update,
dùng best145k theo LPIPS; người dùng đã chốt model ngày11/12, giữ rõ các giới hạn về chữ/khuôn mặt. Đã tự động đối chiếu metric50ảnh nội bộ và đánh giá đủ100ảnh officialvalidation cho cả ba phương pháp.
Đã đo latency/memory tại LR64/128/256 trên máy local; xem EVALUATION để biết protocol/phạm vi.
Chưa có báo cáo, slide cuối hoặc xác nhận cài trên máy sạch khác.

Không kèm bài học 01–23, GFPGAN/CodeFormer, môi trường Python, cache hoặc toàn bộ DIV2K.
Các bản gốc được giữ trong workspace nghiên cứu. Bộ này được tạo bằng
`python tools/build_submission.py` từ workspace, không phải bằng cách di chuyển bản gốc.
Sau khi sửa source gốc cần tạo lại bộ bàn giao. Script sẽ dừng nếu phát hiện chỉnh tay
hoặc file mới trong bộ cũ, để tránh ghi đè công việc.
Ngoại lệ: `source/outputs/local_web/` là ảnh upload/kết quả sinh khi chạy demo;
giữ nguyên khi cập nhật, không nằm trongMANIFEST. Khi đóngZIP nộp, chỉ lấy các file
trongMANIFEST để không kèm lịch sử upload/kết quả riêng của người dùng.

Phiên bản sản phẩm đã chốt11/12; xem [quyết định và giới hạn](docs/FINAL_SCOPE.md).
