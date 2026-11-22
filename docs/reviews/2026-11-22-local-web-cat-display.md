# Đối chiếu ảnh mèo trong web local

Ngày22/11/2026. Người dùng báo ảnhHR của mèo có nhiều sợi trắng nổi bật hơn hai kết quả×4.
Mục tiêu là tách lỗi hiển thị khỏi thay đổi trong PNG. Không thay model hoặc recipe.

## Kết luận từ bằng chứng

Có lỗi so sánh ở giao diện. Ảnh đầu vào dùng `image-rendering: pixelated`,
hai kết quả dùng `auto`. Khi thu ảnh toàn cảnh, ảnh đầu vào có các chấm trắng nổi bật hơn.
Đã tái hiện trên chính ảnh mèo và PNGBicubic, sau đó đổi về cùng cách hiển thị.
Các chấm trắng nổi bật bất thường ở ảnh đầu vào giảm rõ khi cùng dùng `auto`.
Đây là quan sát trên trình duyệt đã kiểm, không là bảo đảm mọi trình duyệt có cùng cách lấy mẫu.

PNG có thay đổi chi tiết cục bộ thật. Số đo không cho thấy cả ảnh hoặc vùng ngực trắng bị tối đi rõ.
Không kết luận mọi sợi lông được bảo toàn hoặc mọi khác biệt đều do giao diện.

## File và phép đối chiếu

Job `8e48c5fed8014bc8a3047ab0a4a2d191` được nhận diện đúng ảnh mèo bằng xem ảnh.
Đầu vàoRGB1356×2040, hai kết quả5424×8160. Người dùng cho biết đầu vào làHR.
Các file nằm trong `outputs/local_web/`, giữ nguyên. Hash nằm ở báo cáoJSON bên dưới.

Đã chạy [công cụ audit](../../tools/audit_local_web_cat.py) trênCPU với các PNG đã lưu.
Bicubic được so toàn bộ với PillowBICUBIC×4. Đối chiếu pixel cho sai khác0 trên44.259.840pixel.
Để đo thay đổi theo cùng tọa độ, mỗi kết quả được đưa về1356×2040 một lần bằngLANCZOS.
Đầu vào giữ nguyên. Đây là phép kiểm thay đổi ảnh, không là điểm đánh giá phục hồiSR.

| Đại lượng trên thang0..255 | Đầu vào | SRResNet sau thu về | Bicubic sau thu về |
| --- | ---: | ---: | ---: |
| MAERGB so với đầu vào | 0 | 0,781 | 1,235 |
| Thay đổi trung bình chỉ số sáng so với đầu vào | 0 | −0,044 | −0,0018 |
| Chỉ số sáng trung bình vùng ngực trắng | 243,528 | 243,565 | 243,525 |
| Độ lệch chuẩn chỉ số sáng vùng trán | 60,248 | 63,442 | 57,100 |

Chỉ số sáng là0,2126R+0,7152G+0,0722B trênRGB đã mã hóa, không phải độ chói vật lý.
Vùng ngực `[655,955,805,1020]`, vùng trán `[600,330,800,510]` dùng tọa độxyxy của đầu vào.
Vùng được chọn từ ảnh đầu vào trước khi đo kết quả, không là mặt nạ tự nhận diện lông trắng.
Độ lệch chuẩn chỉ mô tả mức biến thiên trong vùng, không tự chứng minh chất lượng tốt hơn.
Việc thu về có thể che thay đổi chi tiết của ảnh×4. Cần xem crop ở tỷ lệ cố định khi đánh giá chất lượng.

Ba PNG đã lưu không cóICC/gAMA/sRGB/cHRM. Không thấy chênh lệch metadata màu giữa chúng.
File upload nguyên gốc chưa được đối chiếu trước decode, nên không kết luận pipelineICC tổng quát đã đúng.

## Sửa giao diện

- Vừa khung dùng `auto` cho mọi ảnh.
- 100% và200% dùng `pixelated` cho mọi ảnh để kiểm từng pixel.
- Bỏ nhánh hiển thị riêng của ảnh nguồn và nhãnLR mặc định.
- Đổi thành **Ảnh đầu vào**, ghi rõ mức phóng dựa trên kích thước đầu ra.
- Ở100%, đầu vào được phóng4lần để cùng vùng nhìn với kết quả.

Trạng thái trước sửa có cùng kích thước223×336 nhưng chính sách hiển thị khác nhau.
Sau sửa, cùng cácURLPNG và cùng kích thước đó đều dùng `auto`.
100% cho cả hai khung5424×8160,200% cho10848×16320 và cùng dùng `pixelated`.
Đã xem ảnh trước/sau trên trình duyệt, kiểm bằngDOM và lưu ảnh màn hình.
Trang phát lại dùngJS/CSS thật của ứng dụng với job đã lưu, không chạy lại model trên ảnh mèo.
Luồng web chính được thử lại bằng ảnh mẫu192×128 ở chế độcả hai, trảPNG768×512.

Chỉ sửa phần xem ảnh. Không đổi backend, preprocessing, model, checkpoint hoặc PNG của người dùng.
Không chạy cell, training, benchmark hoặc đánh giá lại dataset.

## Tái kiểm và bằng chứng

Chạy từ project root với `python tools/audit_local_web_cat.py`.
Lệnh đọc các PNG của job đã nêu và ghiJSON, không nạp model.

- [Báo cáo pixel và hash](../../outputs/local_web_validation/cat_audit/audit.json).
- [Trạng thái trước](../../outputs/local_web_validation/cat_audit/before_view_state.json) và [sau](../../outputs/local_web_validation/cat_audit/after_view_state.json).
- [Các mức phóng](../../outputs/local_web_validation/cat_audit/zoom_checks.json).
- [Ảnh trước](../../outputs/local_web_validation/cat_audit/before_replay.jpg) và [sau](../../outputs/local_web_validation/cat_audit/after.jpg).
- [Ba PNG mèo sau khi sửa cách xem](../../outputs/local_web_validation/cat_audit/after_all3.jpg).
- [Tổng hợp kiểm tra trước/sau](../../outputs/local_web_validation/cat_audit/verification_summary.json).

Các bằng chứng dưới `outputs/` giữ local, không đưa vàoGit.
