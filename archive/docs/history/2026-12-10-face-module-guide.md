# Hướng dẫn thử nghiệm mặt đã tạm dừng

Lưu ngày10/12/2026 từ hướng dẫn web trước khi thu gọn phạm vi.
Các bước dưới đây là tài liệu lịch sử, không áp dụng cho web chính hiện tại.
[Quyết định tạm dừng](../decisions/2026-12-10-pause-face-experiments.md).

### Phục hồi mặt với GFPGAN

Tick **GFPGAN** để tạo ảnhx4 riêng. Có thể tick thêm SRGAN để đối chiếu trực tiếp.
Ở **Nguồn mặt cho GFPGAN**, mặc định chọn **ẢnhSRGAN** theo yêu cầu của người dùng.
Có thể đổi sang **ẢnhLRgốc** để đối chiếu. NguồnSRGAN dùng ảnh đã phóng×4; GFPGAN không phóng thêm4lần nữa.
Mặt được căn chỉnh512×512, phục hồi rồi ghép bằng ParseNet lên nền SRGAN145k.
Không tìm được mặt đủ rõ thì ảnh GFPGAN giữ nguyên nền SRGAN và hiển thị thông báo tương ứng.
Quy tắc này áp dụng chế độ tự động. Khi chọn tay, vùng không căn chỉnh được giữ nguyênSRGAN và báo số vùng lỗi;
nếu không xử lý được vùng nào thì báo lỗi để bạn khoanh lại.
Mặt quá nhỏ, bị che hoặc nghiêng mạnh có thể không phát hiện được; ảnh phục hồi vẫn có thể thay đổi nét mặt.
Đây là model pretrained tái sử dụng, không phải model khuôn mặt nhóm đã tự train.

Checkpoint và SHA256 ghi sau khi tải nằm ở `outputs/pretrained/gfpgan-v1.4/manifest.json`.
Hash này ghi nhận lần tải đầu, không được mô tả là hash tác giả công bố.
Web không tự tải model khi xử lý ảnh; thiếu asset sẽ báo chạy setup trước khi tạo job.
GFPGAN ưu tiênCUDA và thử lại phần mặt trênCPU khi gặp CUDA OOM.
Thời gian GFPGAN gồm chi phí nềnSRGAN kể cả khi nền được dùng chung; không cộng các cột để suy ra tổng thời gian job.
[Nguồn, thiết kế và kiểm chứng](../reviews/2026-11-23-gfpgan-web.md).

### Khoanh tay nhiều khuôn mặt

Sau khi cập nhật, dừng web cũ và mở lại `start_local_web.cmd`, rồi tải lại trang.
Không cần chạy setupGFPGAN thêm lần nữa.

1. Chọn ảnh và tick **GFPGAN** hoặc **CodeFormer**; có thể tick cảhai cùngSRGAN để so sánh.
2. Bấm **Chọn vùng mặt** để mở ảnh lớn.
3. Kéo lần lượt quanh từng đầu người, chừa một ít viền. Mỗi lần kéo thêm một vùng, có số thứ tự.
4. Bấm nút **Vùng1×**, **Vùng2×**… để xóa riêng vùng sai; **Xóa tất cả** để khoanh lại.
5. Bấm **Dùng các vùng này**, rồi **Phóng lớn ảnh×4** để tạo kết quả.
6. **Bỏ các vùng** để trở về tự tìm mặt trên toàn ảnh. **Hủy** trong hộp thoại giữ lựa chọn cũ.

Tối đa10vùng không chồng nhau trong mỗi lượt. Đổi ảnh sẽ xóa các vùng cũ.
Dùng **Phóng to/Thu nhỏ/Toàn ảnh** khi cần chọn mặt nhỏ.
GFPGAN lấy mặt từ nguồnSRGAN/LR đã chọn; phần ngoài các vùng chọn giữ nguyênSRGAN từng pixel.
Mỗi vùng dùng cùng ảnh nguồn ban đầu, không lấy kết quảGFPGAN của vùng trước làm đầu vào vùng sau.
Nếu vùng chứa nhiều mặt, lấy mặt có tâm gần giữa vùng nhất. Nên khoanh riêng đúng một người.
Mặt quá nhỏ hoặc bị che vẫn có thể không căn chỉnh được, hoặc tạo nét/biểu cảm sai dù đã xử lý.
Trường hợp0860 đã xử lý được mặt phía sau nhưng chưa khớpHR; đây là tính năng thử, chưa đạt yêu cầu giữ đúng mặt.
[Kiểm tra bằng model thật và ảnh đối chiếu](../reviews/2026-11-23-gfpgan-manual-region.md).
[Nhiều vùng, chọn nguồn và bằng chứng mới nhất](../reviews/2026-11-23-gfpgan-multi-source.md).

### So sánh với CodeFormer

Máy hiện tại đã cài CodeFormer và kiểm nạp/suy luậnCUDA thật; chỉ cần mở lại launcher vàCtrl+F5.
Nếu chuyển máy hoặc thiếuasset, chạy [setup_codeformer.cmd](../../setup_codeformer.cmd) sau khi setupGFPGAN xong.
File này tảicode/checkpoint/license từrepo tác giả, dùng lại `.venv-gfpgan`, không thayTorch/CUDA/BasicSR.

1. Tick **SRGAN**, **GFPGAN**, **CodeFormer**; chọn **ẢnhSRGAN** làm nguồn mặt.
2. Khoanh cùng các vùng mặt; bắt đầu với mứcCodeFormer **0,5 · Cân bằng**.
3. Chạy và so hình dáng ngũquan/biểu cảm vớiHR nếu có.
4. Thử **1 · Ưu tiên bám nguồn** hoặc **0 · Ưu tiên phục hồi**, rồi chạy lại để so.

w cao ưu tiên bámảnhnguồn, có thể giữ cảlỗiSRGAN; w thấp có thể thayđổi nétmặt.
Cảhai model nhận cùngnềnSRGAN gốc, không nốiGFPGAN→CodeFormer. Ngoài vùng khoanh giữ nguyênSRGAN.
Kết quả đều×4, tảiPNG riêng vàHRởngoàicùng bênphải. Đổiw/source làm mất kết quảcũ trên giao diện để tránh nhầm.
Đã xửlý2mặt0860 ởw0/0,5/1, cả nguồnSRGAN/LR; chưa chấp nhận chấtlượng từ phépkiểm này.
[Nguồn, hash và bằng chứng](../reviews/2026-12-03-codeformer-web.md).

