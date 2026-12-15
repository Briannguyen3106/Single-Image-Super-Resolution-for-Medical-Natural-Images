# Checklist trước khi nộp

Đây là danh mục hoàn thiện nội bộ, không phải rubric bổ sung của giảng viên.

- [x] Gom source web HTML/CSS/JS/Python, launcher và dependency.
- [x] Kèm hai notebook chính24/25 và snapshot mã huấn luyện thực tế.
- [x] Kèm bestG SRResNet995k / SRGAN145k, nguồn và SHA256.
- [x] Kèm split, mẫuLR/HR, cấu hình, history, metric và preview hiện có.
- [x] Tách tài liệu theo cách chạy, kiến trúc, dữ liệu, train, đánh giá và nguồn.
- [x] Loại thử nghiệm mặt, bài học cũ, cache, môi trường và dataset đầy đủ khỏi bộ nộp.
- [ ] Điền tên đề tài cuối, thành viên/MSSV và phân công thật vàoREADME/report.
- [x] Chốt model/phạm vi theo người dùng:SRGAN145k, SRResNet995k/Bicubic; công bố rõ giới hạn chất lượng.
- [x] Hoàn tất bảng PSNR/SSIM/LPIPS cùng protocol cho cả ba phương pháp trên100ảnh officialvalidation.
- [x] Đo inference latency/memory trên RTX2050, LR64/128/256; không suy rộng đến ảnh4MP.
- [ ] Kiểm cài đặt từ bộ nộp trên môi trường sạch / máy khác.
- [ ] Hoàn thiện báo cáoPDF trong `report/`.
- [ ] Hoàn thiện slidePDF/PPTX trong `slides/`.
- [ ] Chuẩn bị kịch bản demo/video theo chỉ dẫn nộp chính thức nếu có.
- [ ] Kiểm link, manifest/hash và tạo ZIP cuối sau khi các file đã hoàn thiện.

Không xóa bản gốc trong workspace khi đóng gói. Không đưa notebook thử nghiệm,
history huấn luyện cũ chưa chọn hoặc GFPGAN/CodeFormer vào nội dung kết luận chính.
Trước khi công bố kết quả, giữ rõ validation chọn checkpoint khác với test độc lập.
