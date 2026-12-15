# Kiến trúc và bản đồ source code

## Luồng xử lý

Trình duyệt gửi ảnh → FastAPI kiểm định dạng/kích thước → áp dụng EXIF orientation,
chuyển RGB (alpha trên nền trắng) → tạo job → chạy phương pháp được chọn → lưu PNG,
metadata → trình duyệt lấy trạng thái và hiển thị / tải ảnh.

Một worker xử lý tuần tự. Hai generator được nạp khi cần; chọn CUDA nếu sẵn sàng,
nếu không dùng CPU. Model nhận float RGB [0,1], xuất ×4; đầu ra được clamp,
làm tròn về uint8 rồi lưu PNG. Tile có halo48 LR, ghép lõi trên CPU; khi OOM thử tile nhỏ hơn.

HR chỉ dùng đối chiếu: tên LR phải khớp và pixel đầu vào phải trùng LR trong dataset.
HR không được đưa vào generator. 100%/200% tính theo pixel màn hình, có xét DPR.

## Source web trong `source/`

| File | Trách nhiệm |
| --- | --- |
| [local_sr/__main__.py](../source/local_sr/__main__.py) | CLI, mở trình duyệt, chạy Uvicorn |
| [local_sr/app.py](../source/local_sr/app.py) | API, kiểm đầu vào, hàng chờ, job, PNG và metadata |
| [local_sr/inference.py](../source/local_sr/inference.py) | Kiểm SHA/config, nạp G, full/tiled inference |
| [local_sr/model_arch.py](../source/local_sr/model_arch.py) | Modified SRResNet noBN, dùng cho cả hai G |
| [local_sr/reference.py](../source/local_sr/reference.py) | Tìm đúng cặp HR theo tên và pixel |
| [local_sr/static/app.js](../source/local_sr/static/app.js) | Upload, chọn phương pháp, trạng thái, zoom và bố cục |
| [local_sr/static/before_after.js](../source/local_sr/static/before_after.js) | Thanh kéo chuột/cảm ứng/phím |
| [local_sr/static/index.html](../source/local_sr/static/index.html) | Giao diện |
| [local_sr/static/style.css](../source/local_sr/static/style.css) | Bố cục và trình bày |
| [tests](../source/tests/) | Kiểm API/job/PNG, xử lý ảnh, chọn model và HR |

`face_region.py` được giữ vì app còn import bộ kiểm tham số này; không chứa model mặt.
API còn nhánh bảo vệ/tương thích của thử nghiệm cũ nhưng chạy với `experimental_faces=False`.
Bộ nộp không chứa module/trọng số/UI mặt; không bật nhánh thử nghiệm trong bản này.

## Source huấn luyện

[Notebook24](../source/lesson_24_msrresnet_baseline_kaggle.ipynb): G, reader, sampler,
augmentation, L1, optimizer, scheduler, validation và checkpoint/resume.

[Notebook25](../source/lesson_25_msrgan_kaggle.ipynb): thêm D, VGG perceptual loss,
adversarial loss, hai optimizer và logic cập nhật G/D.

[training_executed](../source/training_executed/) giữ snapshot từ Output thực tế,
để đối chiếu implementation đã chạy. Đây là source provenance, không phải entry point
thay cho notebook. Các notebook tự chứa mã cần thiết, không cần các bài học 01–23.
