# Chạy web

1. Mở [start_local_web.cmd](../start_local_web.cmd).
2. Truy cập `http://127.0.0.1:8765`.
3. Chọn PNG/JPEG, bấm **Phóng lớn ảnh ×4**.
4. Kéo trước–sau, zoom và tải PNG.

**SRGAN-Face (50k)** là mặc định: tải ảnh rồi bấm phóng lớn, không cần chọn model.
Model dùng bản fine-tune từ G145k, nhận trực tiếp LR và xuất×4.
Mục nâng cao có thêm SRResNet995k/SRGAN145k/Bicubic để đối chiếu.
Tick riêng để dùng thanh kéo, hoặc tick cùng SRGAN để đối chiếu cạnh nhau.
Chọn nhiều phương pháp sẽ hiện ảnh cạnh nhau; HR đúng cặp ở ngoài cùng bên phải.
Touchpad hoặc Ctrl+wheel điều khiển zoom, cuộn đồng bộ giữa các ảnh.
RestoreFormer đã bỏ khỏi danh sách lựa chọn và không tự bật khi khởi động web.

[Cài đặt, ảnh demo và xử lý lỗi](../submission/docs/SETUP.md).
Sau khi cập nhật source, mở lại backend và nhấn Ctrl+F5.

Mô tả dưới mỗi lựa chọn giúp người dùng chọn theo ưu tiên: SRResNet giữ gần bản gốc; SRGAN nhấn mạnh chi tiết/chất liệu; SRGAN-Face dành cho ảnh có người, ưu tiên đường nét khuôn mặt; Bicubic phóng lớn nhanh. Đây là hướng dẫn lựa chọn, không phải bảng xếp hạng đã đo riêng theo từng loại ảnh. Tên hiển thị SRGAN-Face thống nhất với report; method/checkpoint vẫn `srgan_face50k`/best50k.
