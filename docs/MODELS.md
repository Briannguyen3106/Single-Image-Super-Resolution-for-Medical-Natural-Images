# Mô hình sử dụng

| Phương pháp | Checkpoint | Vai trò |
| --- | ---: | --- |
|SRResNet |best995k |Tái tạo ảnh bằng pixel loss |
|SRGAN |best145k |Đối chiếu, chọn theo LPIPS |
|SRGAN mặt20k |last20k |Giữ checkpoint đối chiếu lịch sử; đã thay bằng50k trên web |
|SRGAN mặt50k |best50k |Model mặc định trên web từ14/12 |
|Bicubic |Nội suy |Đối chiếu |

G của hai mô hình dùng Modified SRResNet noBN, 16block/64feature, RGB×4.
Web suy luận FP32, tự chọn CUDA/CPU và hỗ trợ tiled inference.

- [Kiến trúc](../submission/docs/ARCHITECTURE.md).
- [Huấn luyện](../submission/docs/TRAINING.md).
- [Metric và hiệu năng](../submission/docs/EVALUATION.md).
- [Nguồn và SHA256](../submission/docs/SOURCES.md).

Checkpoint gốc nằm trong `outputs/runs/srresnet/` và `outputs/runs/srgan/`.

Bản mặt20k: `outputs/runs/face_sr/fb0a02ab3aa6650fac5fd67c/inference/last20k.pt`.
SHA256 `37442fcbb05e3ff5e61ddc291a09804e18e7a11363eb5bd2bea9276844b780ab`.
Đã kiểm tensor trùng last20k gốc và chạy CUDA/HTTP/PNG.
[Kết quả](runs/face_sr_fb0a02ab3aa6650fac5fd67c.md), [tiêu chí chọn model và học tiếp](decisions/2026-12-12-face-checkpoint-selection.md).

[Kết quả50k](runs/face_sr_45341c03c2e84c50ca440e91.md): best50k theo policy70/20/10; đã chấm test5.000mặt+100DIV2K cho G145k/G20k/G50k. NME mặt50k giảm1,53% so20k và40,12% soG145k. LPIPS mặt vẫn cao hơnG145k. Đã thay mặc định web14/12; chưa benchmark chuẩn.

Checkpoint web50k: `outputs/runs/face_sr/45341c03c2e84c50ca440e91/inference/best50k.pt`, SHA256 `9c6bdec28ae25b1e45f9f1c737ef79c2fc099fa82c16a859cb54125ecedd96ff`. Bản sao nguyên byte best50k. [Tích hợp và kiểm tra](decisions/2026-12-14-face50k-default-web.md).
