# Thử ảnh với web local

Web dùng baseline SRResNet best995k đã train xong, phóng ảnh×4 trên máy local.
Ba chế độ là SRResNet, Bicubic và cả hai. Không cần train lại để xử lý ảnh mới.

## Mở web

1. Mở [start_local_web.cmd](../start_local_web.cmd) trong thư mục project.
2. Giữ cửa sổ chạy web mở và dùng địa chỉ `http://127.0.0.1:8765` trên trình duyệt.
3. Chọn ảnh PNG/JPG hoặc dùng nút thử ảnh mẫu, rồi chọn chế độ.
4. Bấm **Phóng lớn ảnh ×4**, xem kết quả và lưu từng ảnhPNG.

Đóng cửa sổ chạy web hoặc nhấn Ctrl+C trong cửa sổ đó để tắt.
Ảnh đầu ra và metadata được giữ dưới `outputs/local_web/`, mỗi lần xử lý một thư mục riêng.
Web không gửi ảnh lên dịch vụ bên ngoài.

## Chọn chế độ và xem chi tiết

| Chế độ | Kết quả được tạo |
| --- | --- |
| SRResNet |Ảnh từ model best995k |
| Bicubic |Ảnh resizeBicubic, không cần nạp model |
| Cả hai |Hai ảnh từ cùng nguồn, lưu riêng từng kết quả |

Ảnh đầu vào được hiển thị cùng không gian×4 để đối chiếu vị trí với kết quả.
Dùng chế độ vừa khung để xem tổng thể, phóng100% hoặc200% để kiểm tra biên và texture.
100%/200% tính theo kích thước đầu ra. Ở100%, ảnh đầu vào phóng4lần để so cùng vùng.
Các ảnh dùng cùng cách hiển thị ở mỗi mức phóng. Nhãn đầu vào không mặc định ảnh làLR.
Các khung xem giữ cùng mức phóng và vùng đang xem. Thời gian xử lý được hiển thị cho từng phương pháp.
Thời gian này gồm nạp model nếu là lần đầu, không gồm lưuPNG và không là benchmark.
Không có PSNR/SSIM/LPIPS trên ảnh tự chọn vì thiếuHR tham chiếu.

## Phạm vi bản thử

- PNG/JPG tối đa4triệu pixel và25MiB. Không tự thu nhỏ ảnh để vượt giới hạn.
- Phóng×4 mỗi chiều. Ví dụ400×300 thành1600×1200, sốpixel tăng16lần.
- EXIForientation được áp dụng trước xử lý. PNG có alpha được đặt trên nền trắng.
- Một yêu cầu chạy tại một thời điểm. Model được nạp một lần khi đầu tiên dùngSRResNet.
- Ưu tiênGPU local nếu cóCUDA, dùngCPU khi không cóGPU phù hợp.
- Ảnh lớn chia tile có halo48LR, ghép lõi trênCPU; thiếuVRAM sẽ thử tile nhỏ hơn.
- Kết quả làRGBPNG. Model học DIV2KBicubic×4 nên ảnh mờ/chụp/nén ngoài phạm vi đó có thể cho kết quả khác.

## Nguồn model và môi trường

Checkpoint mặc định nằm trong Output phiên04 của lượt2a65e9aa,
`outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/best.pt`.
SHA256 `be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664`.
[Tổng kết baseline](runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session04.md).
Không sửa hoặc di chuyển checkpoint khi ứng dụng đang dùng.

Python3.11 với Torch2.9.1+cu128, Pillow12.0.0, NumPy2.3.5,
FastAPI0.115.0 và uvicorn0.30.6 đã có trên máy khi triển khai.
Không cần cài frontend hoặc tải thư viện từCDN. Các phiên bản cần cho web nằm ở
[requirements-local-web.txt](../requirements-local-web.txt).

Nếu thiếu thư viện trên máy khác, cài dependency vào môi trường đã chọn trước khi mở web.
Torch/CUDA cần bản phù hợpGPU; launcher không tự cài lại hoặc thay Torch trên máy.

## Xác minh và giới hạn

Ngày22/11/2026 đã kiểm trên Windows/Python3.11, RTX2050 4GB:

- 8kiểm tra chức năng đạt, gồm7case fixture và1case checkpoint thật trênCUDA.
- Full/tiled trên101×109LR, core48/halo48: sai khác float tối đa1,13248825e-6, PNG tối đa1mứcuint8.
- HTTP thật đủ ba chế độ trên147×109LR, PNG588×436 và Bicubic khớp từng pixel vớiPillow.
- Đường tile thật chạy263×251LR, PNG1052×1004. Checkpoint SHA/config và nạp strict đều đạt.
- Trình duyệt đã thử ảnh mẫu, upload ảnh riêng, ba chế độ, phóng100/200%, cuộn đồng bộ và tảiPNG.
- Đã thử chuyển ảnh hợp lệ sang ảnh quá lớn rồi chọn ảnh hợp lệ lại. Nút xử lý và lỗi hiển thị đúng.
- Đã xem bố cục rộng và hẹp. Không thấy lỗi console trong lượt kiểm.
- EXIF/alpha, hàng chờ, lỗi suy luận và retry khi thiếuVRAM được kiểm bằng fixture.

Giới hạn4MP/25MiB là giới hạn tiếp nhận, chưa phải năng lực tối đa đã xác nhận bằng thực thi.
Chưa chạy model trênCPU thật, ảnh sát4MP hoặc benchmark latency/memory theo nhiều kích thước.
RetryOOM đã được mô phỏng, chưa gặpOOM thật trong các ảnh nhỏ.
Các phép suy luận kiểm chức năng không là benchmark tốc độ hoặc train mới.

Chạy lại các kiểm tra không nạp model bằng `python -m unittest discover -s tests -p test_local_sr.py -v`.
Case checkpoint thật chỉ chạy khi đặt biến môi trường `LOCAL_SR_REAL=1` và đã được cho phép suy luận nhỏ.
[Log8kiểm tra](../outputs/local_web_validation/test_results.txt),
[HTTP thật](../outputs/local_web_validation/live_http_checks.json),
[ảnh giao diện](../outputs/local_web_validation/web_comparison.jpg).
Các bằng chứng local nằm dưới `outputs/` và không được đưa vàoGit.
[Quyết định triển khai](decisions/2026-11-22-local-sr-web.md).

Đã kiểm ảnh mèo do người dùng báo ít lông trắng sau upscale.
Cách xem cũ làm ảnh đầu vào nổi chấm trắng khi thu nhỏ do khác chính sách hiển thị.
Đã sửa và kiểm cùng PNG trước/sau, kiểm lại luồng web chính bằng ảnh mẫu.
[Báo cáo, phép đo và giới hạn kết luận](reviews/2026-11-22-local-web-cat-display.md).
