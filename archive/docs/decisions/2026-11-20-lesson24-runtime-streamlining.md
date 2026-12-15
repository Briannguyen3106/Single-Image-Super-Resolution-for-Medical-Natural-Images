# Tối ưu đường chạy Notebook24

Ngày20/11/2026. **Đã được người dùng yêu cầu rõ**, không phải đề xuất thí nghiệm mới.
Người dùng phản ánh bước dữ liệu chờ lâu, yêu cầu bỏ kiểm tra dữ liệu rườm rà,
tối ưu toàn notebook và bỏ các bài kiểm tra trước training vì phải chạy nhiều phiên.

## Quyết định

- Bỏ hẳn scratch-model preflight, train thử4update, so save/load, direct/tiled và LPIPS CPU/GPU.
- Tin gói DIV2K Input đã kiểm ở local; không mở800cặp để rà RGB/shape/header/CRC hoặc tính lại catalog.
  CATALOG_SHA giữ ID đã xác minh của gói. data_source.json ghi rõ ID khai báo, không là kiểm chứng nội dung phiên mới.
- Giải nén chỉ khi cần; giữ file đã chép xong, chỉ đối chiếu kích thước khi dùng lại; ghi qua .part rồi đổi tên.
- Cache ảnh uint8 theo nhu cầu và giới hạn RAM; không nạp trước cả dataset.
- Ghép SR trên GPU rồi chuyển CPU một lần; OOM vẫn core64/CPU, không đổi batch training.
- PSNR/SSIM trên một CPU worker chồng với GPU; LPIPS nạp khi cần. Công thức/protocol giữ nguyên.
- Bicubic metric chỉ tính một lần mỗi logical run; những lần sau chỉ dựng ảnh cho preview đã chọn.
- Bỏ kiểm mọi gradient từng update và quét finite toàn ảnh sau tiled; loss vẫn được theo dõi khi training.
- Tránh ghi lại best khi không đổi; xuất ZIP_STORED, bỏ testzip/đọc lại last trong ZIP/hash cả ZIP ở Kaggle.
  Giữ last_sha256 để trợ giúp tiếp nhận và kiểm file sau khi tải.

## Phạm vi giữ nguyên

[Recipe đã chốt](2026-11-16-srresnet-baseline-rebuild.md) vẫn là chuẩn: B16F64 noBN×4,
L1 mean/FP32, batch16 LR32/HR128, Adam2e-4, cosine4×250k,750/50.
Không thay model, init, optimizer, scheduler hoặc thêm loss/EMA/AMP.
Giữ sample_index→ID/crop/augmentation, validation0 cho lượt fresh và lịch5k,
best theo mean PSNR50ảnh, checkpoint đầy đủ/atomic/pending và logical_run_id.
Kiểm recipe/catalog ID/scheduler/sample cursor khi nạp checkpoint vẫn giữ; không còn xác minh lại ảnh nguồn.

## Bằng chứng và giới hạn

- Gói Input đã kiểm trước khi giao; [manifest](../../deliverables/kaggle/lesson24_input_manifest.json).
- Model/scheduler cell và CONFIG được đối chiếu tĩnh với bản trước; outputs các cell còn lại giữ nguyên.
- Helper độc lập dùng ảnh nhỏ, crop hash chuẩn từ PIL cũ, metric CPU và metadata ZIP;
  không thực thi cell, khởi tạo ML model, forward/backward, training hoặc benchmark.
- [Audit hiện tại](../../outputs/code_audit/lesson24_streamlined_audit.json) ghi hash/phạm vi xác minh.
- Chưa đo tốc độ T4 hoặc thực thi đường GPU mới. Đây là giảm công việc theo code, chưa có hệ số tăng tốc đo được.
- Nếu đổi bộ ảnh, phải thiết lập lại nguồn/danh tính; không dùng ID gói cũ để nhận là đã kiểm dataset mới.

[Hướng dẫn chạy hiện tại](../experiments/lesson24-msrresnet-baseline.md).
