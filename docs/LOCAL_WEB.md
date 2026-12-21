# Local Web Workbench (`local_sr`)

## Khởi chạy

- **Windows**: mở [start_local_web.cmd](../start_local_web.cmd)
- **Linux / macOS**: `python -m local_sr` (mặc định bind trên `127.0.0.1:8765`)
- Truy cập `http://127.0.0.1:8765`, chọn tab miền ảnh (**Ảnh tự nhiên** hoặc **MRI Não**), tải ảnh PNG/JPEG hoặc bấm nút ảnh mẫu, rồi bấm **Phóng lớn ảnh ×4**.

## Giao diện 2 tab miền ảnh

1. **Tab Ảnh tự nhiên (`Natural RGB`)**:
   - Mặc định: **SRGAN-Face** (`srgan_face50k`), kèm đối chiếu **SRResNet**, **SRGAN**, **Bicubic**.
   - Ảnh mẫu: `DIV2K 0518` (`192 × 128 px`); tự động khớp HR tham chiếu nếu tải ảnh LR trong `data/DIV2K`.
2. **Tab MRI Não (`IXI T1`)**:
   - Mặc định: **SRResNet-MRI** (`srresnet_mri_2d`), kèm đối chiếu **SRGAN-MRI** (`srgan_mri_2d`). SRResNet-MRI ưu tiên độ trung thực cường độ và cấu trúc; SRGAN-MRI ưu tiên chi tiết và chất liệu bề mặt.
   - Các mô hình RGB và Bicubic chỉ hiển thị ở tab ảnh tự nhiên.
   - Ảnh mẫu: lát cắt giữa não **IXI019** thuộc tập test (`64 × 64 → 256 × 256 px`), tự động hiển thị kèm ảnh **HR gốc thật** (`ixi_t1_sample_hr.png`) để đối chiếu trực tiếp.
   - Ghi chú đầu vào: ảnh PNG/JPEG được chuyển sang mức xám luminance, đưa trực tiếp 1 kênh qua mô hình, rồi xuất ảnh PNG RGB ×4. Trên toàn bộ 7.059 lát test, SRResNet-MRI đạt 26.15 dB FG-ROI PSNR; xem `docs/EVALUATION.md` mục 3.

## Các phương pháp hỗ trợ

| Method ID | Tên hiển thị | Kiến trúc | Mục đích |
|---|---|---|---|
| `srgan_face50k` | **SRGAN-Face** (mặc định Natural) | `MSRResNet` (3→3ch) | Ảnh tự nhiên / có người; ưu tiên giữ đường nét khuôn mặt |
| `srresnet` | **SRResNet** | `MSRResNet` (3→3ch) | Ảnh tự nhiên; ưu tiên độ trung thực pixel (PSNR/SSIM) |
| `srgan` | **SRGAN** | `MSRResNet` (3→3ch) | Ảnh tự nhiên; ưu tiên chi tiết và chất liệu bề mặt |
| `srresnet_mri_2d` | **SRResNet-MRI** (mặc định MRI, tab web) | `MSRResNetMRI` (1→1ch) | Ảnh MRI não T1 (IXI); ưu tiên trung thực cấu trúc |
| `srgan_mri_2d` | **SRGAN-MRI** (MRI, tab web) | `MSRResNetMRI` (1→1ch) | Ảnh MRI não T1 (IXI); ưu tiên chi tiết bề mặt |
| `bicubic` | **Bicubic** | Pillow Bicubic ×4 (CPU) | Đối chiếu nhanh |

Xem đầy đủ danh sách model trong [MODELS.md](MODELS.md) và [models/manifest.json](../models/manifest.json).
