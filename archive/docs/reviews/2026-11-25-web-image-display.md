# Kiểm tra HR, mức phóng và favicon trong web

Ngày25/11/2026. Người dùng cung cấp ảnh log và báo HR ở100% có cảm giác mờ.
Không thay model, checkpoint, dữ liệu hoặc recipe training.

## Kết quả và thay đổi

Log được cung cấp có200OK,304NotModified và404/favicon.ico. Không có traceback hoặc lỗi xử lý ảnh trong ảnh log.
404 là thiếu biểu tượng tab. Đã thêm faviconICO local, liên kết trong head và route `/favicon.ico`.
200 là request thành công;304 là trình duyệt dùng lại tài nguyên cache sau khi kiểm tra với server.

HR trong backend không bị resize hoặc nén JPEG. Đối chiếu trực tiếp endpoint preview/asset với ảnhRGB gốc:

| DIV2K | Kích thước PNG web | Sai khác pixel lớn nhất | Crop |
| --- | --- | ---: | --- |
| train0001 |2040×1404 |0 |Không |
| valid0801 |2040×1356 |0 |Không |
| valid0860 |2040×1536 |0 |Không |

Trường hợp HR có viền dư1–3pixel vẫn giữ cơ chế modcrop ở góc trên trái, không nội suy; test hiện có xác nhận.
Không coi ba ảnh kiểm tra là bảo đảm mọi ảnh trong dataset đều nét hoặc không có vấn đề khác.

Mức100% trước đây lấy kích thước đầu ra theo CSSpixel. ỞDPR1,25, ảnh128pixel chiếm160pixel màn hình;
ởDPR1,5 chiếm192pixel. Nút100% chưa là1:1 theo pixel màn hình khi có scalingWindows/zoomtrình duyệt.
Đã sửa100% và200% dùng chung tỷ lệ chia `window.devicePixelRatio` cho LR/model/HR.
100% nay là1pixel ảnhHR/kết quả trên1pixel màn hình,200% là2pixel; LR vẫn phóng×4 tương đối để khớp vị trí.
Vừa khung giữ cách tính cũ. Cập nhật chú thích trên giao diện và thêm nút tảiPNG choHR.

Nguồn giải thích CSSpixel/DPR: [MDN devicePixelRatio](https://developer.mozilla.org/en-US/docs/Web/API/Window/devicePixelRatio),
[MDN image-rendering](https://developer.mozilla.org/en-US/docs/Web/CSS/Reference/Properties/image-rendering).
Đã đối chiếu tài liệu; không suy ra tỷ lệWindows/zoom thực tế của người dùng từ ảnh log.

## Xác minh đã thực hiện

[Công cụ kiểm tra](../../tools/check_local_web_display.py) đọc đúng endpointproduction và chạyChromeheadless vớiCSS/JS thật quafileURL.
Lệnh `python -X utf8 tools/check_local_web_display.py --label after` không chạy model.
Fixture là128×128 với các cộtđen/trắng rộng1pixel, nguồnLR32×32, dùng để tách phép scale khỏi độ nét ảnh tự nhiên.

| DPR thử nghiệm | Rộng ảnh ở100% trước, pixel màn hình | Sau | Rộng sau ở200% |
| --- | ---: | ---: | ---: |
|1 |128 |128 |256 |
|1,25 |160 |128 |256 |
|1,5 |192 |128 |256 |

Sau sửa, cảLR phóng×4 vàHR có cùng kích thước hiển thị ở100%/200%; Vừa khung nằm trongviewport.
Nút tảiHR xuất hiện đúngfilename. Crop trung tâm ảnh sọc sau sửa chỉ cóđen/trắng, không phát sinh màu trung gian.
Crop trung tâm bản trước cũng không có màu trung gian trongChrome đã thử. Vì vậy bằng chứng xác nhận sai khác tỷ lệ vật lý,
không chứng minh toàn bộ cảm giác mờ của người dùng do nội suy, và không hứa thay đổi này làm mọiHR nét hơn.
Phép lấy mẫu bỏ20pixel mỗi cạnh để tránh khác biệt layout scrollbar giữa DOMdump và screenshotCLI.
Không thêm snapvị trí/transform vì chưa có bằng chứng cần thay đổi đó trong các crop đã kiểm.

- [Kết quả trước](../../outputs/local_web_validation/display_20261125/before.json), [sau và assertions](../../outputs/local_web_validation/display_20261125/after.json).
- [Ảnh trình duyệt DPR1,25](../../outputs/local_web_validation/display_20261125/after_dpr1.25.png), [crop pixel](../../outputs/local_web_validation/display_20261125/after_dpr1.25_crop.png).
- [HR0860 thật trên trình duyệt](../../outputs/local_web_validation/display_20261125/hr0860_browser.png): đã tảiLR/HR từfile gốc để xem, không chạySRGAN.
- [Faviconcheck](../../outputs/local_web_validation/display_20261125/favicon_check.json): route trảFileResponse200,image/x-icon; ICO giải mã được16/32/48/64pixel.
- 8test `test_local_sr_selection_reference.py` đạt, gồm cặpDIV2K thật, modcrop, chọnmodel và assetwhitelist; model dùngfixture.
- `node tests/test_face_selection.cjs` đạt. Không đổi khoanh mặt hoặc nguồnGFPGAN.

## Giới hạn và cách dùng sau cập nhật

Socketlocal bị công cụ từ chối10013. Thử ASGI bị treo đã hủy, không ghi nhận làHTTPthật thành công.
Đã kiểm endpoint trực tiếp và giao diện trongChromeheadless bằngfileURL; không xác nhận phiênweb hiện đang mở của người dùng đã nạp code mới.
Không thực thi model, cellnotebook, training hoặc benchmark. Không đổi ảnhHR để tăngsharpness.
HR nghĩa là ảnh tham chiếu độ phân giải cao, không bảo đảm từng vùng được lấy nét hoàn hảo.
Không có ảnh chụp màn hìnhHR cụ thể trong yêu cầu này để kết luận vùng người dùng thấy mờ.

Dừng cửa sổweb cũ, mở lại `start_local_web.cmd` để nạp routefavicon, rồiCtrl+F5 trên trang.
Chọn lại ảnh và100%. Có thể tảiPNGHR mới thêm để đối chiếu bằng trình xem ảnh ở mức1:1.
NếuWindows/browser cóscaling, ảnh100% có thể nhỏ hơn trước vì nay giữ đúng sốpixel vật lý.

Gitlocal chưa stage/commit được vì `.git/index.lock` bị từ chối quyền ghi. Không thay quyền hoặc push.
