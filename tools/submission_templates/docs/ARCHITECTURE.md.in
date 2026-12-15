# Mô hình và hệ thống

## 1. Generator

SRResNet và SRGAN dùng Modified SRResNet noBN: 16 residual block, 64 feature, PixelShuffle ×4.
Đầu vào là RGB float32 [0,1]; đầu ra có chiều rộng và chiều cao gấp bốn lần.
[Source kiến trúc](../source/local_sr/model_arch.py).

## 2. Huấn luyện SRGAN

Generator G tạo ảnh SR từ LR. Discriminator D, VGGStyleDiscriminator128, phân biệt ảnh SR với HR.
VGG19 pretrained cung cấp đặc trưng conv5_4 trước ReLU cho perceptual loss.
G và D được cập nhật; VGG giữ cố định. [Cấu hình huấn luyện](TRAINING.md).

## 3. Luồng ứng dụng

Chọn ảnh → kiểm định dạng/kích thước → chuẩn hóa RGB → G suy luận ×4 → lưu PNG → xem và tải kết quả.

FastAPI quản lý hàng chờ với một worker. Model được nạp khi cần và chạy bằng CUDA hoặc CPU.
Ảnh lớn được xử lý theo tile, có halo48 pixel LR; các phần lõi được ghép trên CPU.
Đầu ra clamp [0,1], làm tròn uint8 và lưu PNG.

Trình duyệt hỗ trợ thanh kéo trước–sau, zoom/cuộn đồng bộ và so nhiều phương pháp cạnh nhau.
HR được tìm theo tên và pixel LR, hiển thị ngoài cùng bên phải.

## 4. Vị trí source

| File | Vai trò |
| --- | --- |
|[app.py](../source/local_sr/app.py) |API upload, job, trạng thái và PNG |
|[inference.py](../source/local_sr/inference.py) |Kiểm checkpoint, nạp G và tiled inference |
|[model_arch.py](../source/local_sr/model_arch.py) |Generator |
|[reference.py](../source/local_sr/reference.py) |Ghép HR đúng cặp |
|[static](../source/local_sr/static/) |HTML/CSS/JS của giao diện |
|[Notebook24](../source/lesson_24_msrresnet_baseline_kaggle.ipynb) |Huấn luyện SRResNet |
|[Notebook25](../source/lesson_25_msrgan_kaggle.ipynb) |Huấn luyện SRGAN |
|[training_executed](../source/training_executed/) |Snapshot mã đã chạy trên Kaggle |
