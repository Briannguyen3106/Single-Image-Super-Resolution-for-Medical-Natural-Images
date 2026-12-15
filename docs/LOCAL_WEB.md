# Local Web Workbench (`local_sr`)

## Khởi chạy

- **Windows**: mở [start_local_web.cmd](../start_local_web.cmd)
- **Linux / macOS**: `python -m local_sr` (mặc định bind trên `127.0.0.1:8765`)
- Truy cập `http://127.0.0.1:8765`, tải ảnh PNG/JPEG hoặc bấm nút ảnh mẫu (**DIV2K 0518** hoặc **MRI não IXI019**), rồi bấm **Phóng lớn ảnh ×4**.

## Các phương pháp hỗ trợ

| Method ID | Tên hiển thị | Kiến trúc | Mục đích |
|---|---|---|---|
| `srgan_face50k` | **SRGAN-Face** (mặc định) | `MSRResNet` (3-in → 3-out) | Ảnh có người; ưu tiên giữ đường nét khuôn mặt |
| `srresnet` | **SRResNet** | `MSRResNet` (3-in → 3-out) | Ảnh tự nhiên; ưu tiên độ trung thực pixel (PSNR/SSIM) |
| `srgan` | **SRGAN** | `MSRResNet` (3-in → 3-out) | Ảnh tự nhiên; ưu tiên chi tiết và chất liệu bề mặt |
| `srresnet_mri` | **SRResNet-MRI** | `MSRResNet25D` (3-ch → 1-ch) | Lát cắt MRI não T1 (IXI); ưu tiên trung thực cấu trúc |
| `srgan_mri` | **SRGAN-MRI** | `MSRResNet25D` (3-ch → 1-ch) | Lát cắt MRI não T1 (IXI); ưu tiên độ nét mô và biên ranh giới |
| `bicubic` | **Bicubic** | Pillow Bicubic ×4 (CPU) | Đối chiếu nhanh |

### Ghi chú triển khai
- Với lát cắt MRI đơn ảnh PNG/JPEG tải qua web, `SRRunner` tự động chuyển sang mức xám luminance, lặp thành 3 kênh `[I, I, I]` đưa qua `MSRResNet25D`, rồi xuất ảnh PNG RGB ×4 tương thích hoàn toàn với thanh kéo trước–sau và phóng to đồng bộ.
- Các checkbox `SRResNet-MRI` và `SRGAN-MRI` tự động bật ngay khi checkpoint `models/srresnet_mri_25d.pt` / `models/srgan_mri_25d.pt` (hoặc `outputs/runs/{srresnet_mri,srgan_mri}/bicubic_v1/best.pt`) sẵn sàng qua `/api/health`.
- Chọn 1 phương pháp để dùng thanh kéo trước–sau, hoặc chọn nhiều phương pháp để xem song song (HR tham chiếu từ `data/DIV2K` tự động hiện ở cột ngoài cùng bên phải nếu khớp cặp).
- Xem thêm danh sách model và SHA256 trong [MODELS.md](MODELS.md).
