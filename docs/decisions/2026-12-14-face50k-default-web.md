# Dùng SRGAN mặt50k làm mặc định web

Người dùng yêu cầu ngày14/12/2026. Chuyển từ lựa chọn20k sang best50k của run `45341c03c2e84c50ca440e91`; giữ nguyên checkpoint20k gốc. [Kết quả lựa chọn50k và test](../runs/face_sr_45341c03c2e84c50ca440e91.md).

## Triển khai

- `local_sr/inference.py`: method `srgan_face50k`, checkpoint `outputs/runs/face_sr/45341c03c2e84c50ca440e91/inference/best50k.pt`; kiểm SHA256/run/step50.000/phase/parent trước strict-load. Checkpoint là bản sao nguyên byte best.pt đã audit, không đổi tensor hoặc config.
- `local_sr/app.py`: runner và API mặc định50k, metadata đúng nguồn/hash/step; SRGAN145k/SRResNet/Bicubic vẫn có để đối chiếu.
- HTML/JS: chọn sẵn50k, nhãn **SRGAN mặt50k**, tag **BEST50K**, thanh kéo ưu tiên50k; đổi version asset để tải JS mới. Giữ bố cục nhiều ảnh và HR cuối.
- Bản20k không còn trong danh sách lựa chọn hiện tại. Checkpoint và các kết quả cũ vẫn được giữ. Mã method phiên bản cũ không được trỏ âm thầm sang trọng số mới.

## Kiểm tra

- [Hai job HTTP/CUDA thật](../../outputs/local_web_checks/face50k_20261213T170406Z/summary.json): upload không truyền model dùng50k; chọn đồng thời SRGAN/50k dùng hai checkpoint riêng; PNG768×512 tải thành công; step/hash đúng; tensor inference trùng best50k đã audit. Đây là kiểm chức năng trên crop192×128, không phải benchmark chất lượng/latency.
- [Chrome với productionHTML/JS/CSS và API fixture](../../outputs/local_web_validation/face50k_default_20261214/browser.json):15tổ hợp, mặc định50k, tên/thanh kéo đúng, HRcuối, zoom100/200%, cuộn đồng bộ, tảiảnh; không lỗiJS.
- Backend:23test đạt,3test suy luận opt-in bỏ qua; kiểm suy luận thật đã chạy riêng ở trên. Các test kiểm upload mặc định, lựa chọn model, nguồn/hash/step, xử lý lỗi/hàng chờ, download và HR. Hai fixture cũ thay runner phải cập nhật cả bảng dispatch đã cache để kiểm đúng runner.

Chưa đổi PDF/report hoặc snapshot source/checkpoint trong submission. Không chạy training hoặc benchmark mới. Mở lại `start_local_web.cmd` và Ctrl+F5 để tiến trình/cache cũ tải phiên bản mới.
