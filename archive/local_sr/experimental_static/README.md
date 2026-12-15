# Giao diện phục hồi mặt đã tạm dừng

SnapshotHTML/JS/CSS trước khi thu gọn web ngày10/12/2026.
Đây là bản lưu phục vụ quay lại nghiên cứu, không được mount trong ứng dụng mặc định.
Mã backend và trọng sốGFPGAN/CodeFormer vẫn ở các vị trí cũ; không tự nạp từwebchính.

`tools/check_codeformer_integration.py --browser` tham chiếu snapshot này khi kiểmfixture nghiên cứu.
Backend nghiên cứu cần bật `experimental_faces=True` bằngcode khi người dùng yêu cầu tiếp tục.
Không có launcher/nút bật thử nghiệm trong luồng sử dụng thông thường.
