# SRGAN mặt20k là mặc định web

Ngày13/12/2026. Người dùng chấp nhận chất lượng fine-tune mặt và yêu cầu dùng trực tiếp trong luồng người dùng, đồng thời bỏ RestoreFormer khỏi lựa chọn.

Giao diện tick sẵn `srgan_face20k`; API `/api/jobs` không truyền mode/methods cũng chạy riêng model này. Chọn ảnh→phóng lớn×4→kéo đối chiếu→tải PNG. Chế độ so sánh nâng cao giữ SRResNet995k, SRGAN145k và Bicubic. Khi có nhiều kết quả, thanh kéo ưu tiên kết quả fine-tune; HR vẫn ở cuối hàng.

Đã bỏ checkbox/nhãn RestoreFormer và phần tự bật theo manifest trong `python -m local_sr`. Các tệp mô hình/source cũ được giữ nguyên; không xóa dữ liệu. Backend thử nghiệm chỉ còn có thể bật bằng tham số tường minh trong code, không qua launcher/giao diện chuẩn.

Checkpoint giữ nguyên last20k đã kiểm SHA256/tensor, không chạy train hoặc benchmark mới. Chưa nhận kết quả continuation50k. Bộ nộp snapshot cũ chưa tái tạo trong thay đổi này.

Kiểm tra: Chrome thật với HTML/JS/CSS hiện tại và API fixture đạt15tổ hợp, mặc định20k, không có RestoreFormer, thanh kéo/zoom/cuộn/PNG/HR cuối hàng. Bằng chứng `outputs/local_web_validation/face_default_20261213/browser.json`. Test backend kiểm upload không chọn model chỉ gọi runner20k và health không bật phục hồi mặt.
