# Web local để thử baseline SRResNet

Ngày22/11/2026. Người dùng đã đồng ý xây web local sau khi thảo luận chức năng và cách chia ảnh.
Mục tiêu là thử luồng chọn ảnh, xử lý, xem và lưu kết quả bằng checkpoint đã train.
Đây là triển khai ứng dụng, không mở lượt train hoặc thay recipe.

## Phạm vi đã thống nhất

- Ba chế độ độc lập: SRResNet, Bicubic, cả hai.
- Chọn PNG/JPG từ máy, xử lý×4, xem cùng vùng ở cùng tỷ lệ phóng và lưu từng PNG.
- SRResNet dùng best995k của lượt2a65e9aa, không nạp SRGAN cũ vào bản này.
- Ảnh vừa bộ nhớ có thể xử lý toàn ảnh; ảnh lớn chia tile với vùng chồng lấn thực từ ảnh nguồn.
- Một model nạp sẵn sau lần dùng đầu, một tác vụ xử lý tại một thời điểm.

## Cách triển khai

Cân nhắc giao diện framework có sẵn và backendPython với HTML/CSS/JS riêng.
Chọn FastAPI và giao diện không cần build để kiểm soát ba chế độ, tiến độ và phóng ảnh đồng bộ.
FastAPI/uvicorn/Torch/Pillow/NumPy đã có trong môi trườngPython3.11 local; không cài thêm framework giao diện.
Web chỉ lắng nghe127.0.0.1, không đăng ký hoặc đưa lên hosting.

API nhận bytes ảnh trực tiếp thay multipart, kiểm định dạng/kích thước ở đầu vào rồi tạo job riêng.
Job có trạng thái queued/running/done/error; mỗi job có thư mục output và kết quả riêng.
Một worker giữ quyền chạy suy luận để tránh nhiều request cùng tranh4GBVRAM của RTX2050.
Request đọc tiến độ không chặn GPU. ModeBicubic không cần nạp checkpoint.

Giữ đúng architecture/preprocessing RGB0..1/FP32, clamp và chuyểnuint8 khi xuấtPNG.
Model được đặt eval/inference_mode. Không đổi BN, precision, checkpoint hoặc thêm bước tăng nét hậu kỳ.
Giữ nguồn BasicSR b638e0e09efa150293423adab6f47a335fb8cd1a và Apache License khi tách code từ Lesson24.
Checkpoint chỉ đọc từ đường dẫn đã cấu hình, SHA256 được kiểm một lần khi nạp; người dùng chỉ upload ảnh.

Tilecore192, halo48LR là cấu hình bắt đầu cho máy local. Lấy halo từ ảnh thật,
cắt bỏ phần dư sau inference và ghép lõi trênCPU. Không giữ nguyên ảnh SR lớn trênGPU.
ThiếuVRAM thì thử tile nhỏ hơn; chỉ xuất kết quả sau khi xử lý xong.
Không tự tạo nhiều process/model hoặc khẳng định cấu hình này nhanh nhất khi chưa đo.

## Phạm vi bản đầu

Giới hạn đầu vào4triệu pixel và25MiB;×4 tạo16lần sốpixel đầu ra.
Giới hạn này là lựa chọn cho bản thử, được báo trong giao diện, không tự giảm kích thước ảnh để vượt giới hạn.
Hỗ trợ EXIForientation; ảnh có alpha được đặt trên nền trắng trước khi đưa vào modelRGB.
Không hiển thị PSNR/SSIM/LPIPS cho ảnh người dùng vì không cóHR tham chiếu.
Ảnh và kết quả lưu dưới `outputs/local_web/`; không xóa dữ liệu tự động.

## Kiểm chứng trước bàn giao

Kiểm đủ ba chế độ qua HTTP và trình duyệt, PNG đúng kích thước×4, tải kết quả và lỗi đầu vào.
Đối chiếu full/tiled bằng checkpoint thật trên ảnh nhỏ; kiểm vùng biên và kích thước lẻ.
Các phép suy luận nhỏ phục vụ xác nhận web đã được người dùng cho phép trong yêu cầu triển khai.
Không chạy cell notebook, training, benchmark tốc độ hoặc đánh giá lại toàn dataset.
Đã hoàn tất8kiểm tra chức năng, HTTP thật và trình duyệt trênGPU local.
[Kết quả và giới hạn](../LOCAL_WEB.md) ghi riêng phần đã thực thi và phần chưa xác minh.

## Nguồn

- [FastAPI nhận Request trực tiếp](https://fastapi.tiangolo.com/advanced/using-request-directly/).
- [FastAPI trả HTML và file](https://fastapi.tiangolo.com/advanced/custom-response/).
- [Baseline/checkpoint đã xác minh](../runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session04.md).
