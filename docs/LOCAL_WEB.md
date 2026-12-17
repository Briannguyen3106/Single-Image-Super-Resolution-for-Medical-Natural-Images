# Local Web Workbench (`local_sr`)

## Khởi chạy

- **Windows**: mở [start_local_web.cmd](../start_local_web.cmd)
- **Linux / macOS**: `python -m local_sr` (mặc định bind trên `127.0.0.1:8765`)
- Truy cập `http://127.0.0.1:8765`, chọn tab miền ảnh (**Ảnh tự nhiên** hoặc **MRI Não 2.5D**), tải ảnh PNG/JPEG hoặc bấm nút ảnh mẫu, rồi bấm **Phóng lớn ảnh ×4**.

## Giao diện 2 tab miền ảnh

1. **Tab Ảnh tự nhiên (`Natural RGB`)**:
   - Mặc định: **SRGAN-Face** (`srgan_face50k`), kèm đối chiếu **SRResNet**, **SRGAN**, **Bicubic**.
   - Ảnh mẫu: `DIV2K 0518` (`192 × 128 px`); tự động khớp HR tham chiếu nếu tải ảnh LR trong `data/DIV2K`.
2. **Tab MRI Não 2.5D (`IXI T1`)**:
   - Mặc định: **SRResNet-MRI** (`srresnet_mri`), ưu tiên độ trung thực cường độ và cấu trúc. Chỉ có thêm lựa chọn **SRGAN-MRI** (`srgan_mri`) để đối chiếu chi tiết cảm nhận; có thể chọn cả hai.
   - Các mô hình RGB và Bicubic chỉ hiển thị ở tab ảnh tự nhiên. Đối chiếu zero-shot và Bicubic trên MRI vẫn là các baseline thí nghiệm, không phải lựa chọn của tab MRI.
   - Ảnh mẫu: lát cắt giữa não **IXI019** thuộc tập test (`64 × 64 → 256 × 256 px`), tự động hiển thị kèm ảnh **HR gốc thật** (`ixi_t1_sample_hr.png`) để đối chiếu trực tiếp.
   - Ghi chú 2.5D: với ảnh 2D PNG/JPEG đơn lát tải lên qua web, `SRRunner` chuyển sang mức xám luminance, lặp 3 kênh `[I, I, I]` đưa qua `MSRResNet25D`, rồi xuất ảnh PNG RGB ×4 tương thích hoàn toàn với thanh kéo trước–sau và phóng to đồng bộ.

## Các phương pháp hỗ trợ

| Method ID | Tên hiển thị | Kiến trúc | Mục đích |
|---|---|---|---|
| `srgan_face50k` | **SRGAN-Face** (mặc định Natural) | `MSRResNet` (3→3ch) | Ảnh tự nhiên / có người; ưu tiên giữ đường nét khuôn mặt |
| `srresnet` | **SRResNet** | `MSRResNet` (3→3ch) | Ảnh tự nhiên; ưu tiên độ trung thực pixel (PSNR/SSIM) |
| `srgan` | **SRGAN** | `MSRResNet` (3→3ch) | Ảnh tự nhiên; ưu tiên chi tiết và chất liệu bề mặt |
| `srresnet_mri` | **SRResNet-MRI** (mặc định MRI) | `MSRResNet25D` (3→1ch) | Lát cắt MRI não T1 (IXI); ưu tiên trung thực cấu trúc |
| `srgan_mri` | **SRGAN-MRI** | `MSRResNet25D` (3→1ch) | Lát cắt MRI não T1 (IXI); ưu tiên độ nét mô và biên ranh giới |
| `bicubic` | **Bicubic** | Pillow Bicubic ×4 (CPU) | Đối chiếu nhanh |

Xem đầy đủ danh sách model và SHA256 trong [MODELS.md](MODELS.md) và [models/manifest.json](../models/manifest.json).
