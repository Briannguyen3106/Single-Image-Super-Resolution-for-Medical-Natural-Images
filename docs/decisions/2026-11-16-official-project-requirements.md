# Phân biệt yêu cầu chính thức với lựa chọn triển khai

Ngày: 16/11/2026. Người dùng đã gửi PDF đề chính thức và yêu cầu làm rõ các file Markdown.

Ghi nhận này mô tả thời điểm vừa nhận đề. Quyết định sau đó về noBN/1Mupdate ở
[baseline xây lại](2026-11-16-srresnet-baseline-rebuild.md); không hiểu trạng thái chưa chốt bên dưới là hiện tại.

## Căn cứ mới

Đã đọc toàn bộ text PDF và kiểm tra hình trang1/7/15.
Định danh, số trang, bảng nội dung và giới hạn diễn giải ở
[PROJECT_REQUIREMENTS.md](../PROJECT_REQUIREMENTS.md).

Tài liệu xác nhận Topic28 thuộc Application Track; nêu SRResNet/SRGAN, ×4,
VGG/perceptual và adversarial, PSNR/SSIM/LPIPS; yêu cầu chung có latency/memory,
đầu ra nộp có báo cáo/slide/source code.

## Điều được làm rõ trong tài liệu

- Dùng PDF này làm nguồn chính thức cho các nội dung trên, thay trạng thái chỉ có lời thuật lại.
- K1–K7 là tiêu chí nhóm đã thống nhất, không phải rubric chính thức.
- DIV2K Bicubic×4/RGB, split750/50, Bicubic baseline và luồng giao diện là lựa chọn nhóm.
- Reproduction/ablation hoặc cải tiến được nêu cho Research Track; không tự đưa thành nghĩa vụ Topic28.
- Đánh giá đại diện vẫn cần có; benchmark đủ100ảnh và phân tích sâu là quy mô bổ sung theo ngân sách.
- Người dùng muốn khảo sát lại nền SRResNet; chưa đồng ý cấu hình noBN hoặc ngân sách training mới.

## Ảnh hưởng và phần giữ lại

Làm rõ nguồn của [quyết định engineering](2026-11-16-engineering.md), không rút lại mục tiêu ứng dụng.
Không thay K1–K7 thành tiêu chí mới hoặc đánh dấu đạt; không đổi notebook/checkpoint.
Không yêu cầu thêm ảnh y tế, SOTA hay train1triệuupdate từ việc đọc đề.
Tiến độ và các lựa chọn còn mở tiếp tục ghi ở [PROGRESS.md](../../PROGRESS.md).
