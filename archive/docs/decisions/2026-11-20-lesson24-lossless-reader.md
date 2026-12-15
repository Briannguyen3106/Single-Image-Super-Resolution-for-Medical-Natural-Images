# Dùng lại ảnh đã giải mã trong Notebook24

Ngày20/11/2026. Người dùng yêu cầu tối ưu ngay phần code gây lãng phí sau khi đọc báo cáo phiên01.
Đây là thay cách lưu/đọc dữ liệu, không mở thí nghiệm model mới hoặc đổi recipe.

## Bằng chứng và giới hạn

[Phiên01](../runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md) ghi89,02% wall time chờ batch.
Counter chưa phân biệt ổ đĩa, giải mã hoặc worker. Không coi89,02% là số đo thời gian riêng của PNGdecoder.
Code cũ lấy toàn ảnh PNG vào mảnguint8 trước khi cắtLR32/HR128. LRU512MiB mỗi worker phải loại ảnh
khi không đủ chỗ. Khi gặp lại ảnh bị loại, code đọc và giải mã toànPNG lần nữa.

## Lựa chọn

Đã xét tăng RAM/worker hoặc dùng lại bản pixel đã giải mã. Tăng RAM/worker vẫn có thể giải mã lặp
và phụ thuộc tài nguyênCPU/RAM. Chọn cache `.npy`uint8 theo nhu cầu để bỏ trực tiếp công việc lặp.
Không chuyển trước cả dataset trong mục2, không thêm preflight hoặc benchmark riêng.

- Lần cần ảnh mới, đọc PNG và giải mã RGBuint8, ghi file tạm riêngPID/UUID rồi publish bằng atomic replace.
- File hoàn chỉnh được chia sẻ giữa worker. Mỗi worker giữLRU64mapping chỉ đọc, không dùng lock/journal chung.
- Sau khi cache có sẵn, mở bằng `np.load(..., mmap_mode='r', allow_pickle=False)` và lấy đúng crop.
- Giữ nguyên giá trịpixel, ID/coordinate/augmentation theo seed+sample_index. Không thêm resize, đổi màu hoặc normalization.
- Cache nằm trongTEMP, theo ID gói đã xác minh và đường dẫn nguồn. Input phải cố định trong phiên.
  Sang phiên mới cache tạm có thể mất. Không xóa hay sửa PNG nguồn hoặc checkpoint.
- Chừa1GiB đĩa. Thiếu dung lượng hoặc ghi lỗi thì dùng RAM fallback512MiB mỗi worker và ghi counter.
- mmap bị loại khỏi LRU chỉ mất reference của store; không đóng mapping khi caller còn giữ view.
- Mảng đã publish không nằm trongRUN nên không được đóng vào ZIP checkpoint.

## Đo trong training thật

Sample mang thêm vector số liệuCPU, không đổi tensorLR/HR dùng cho loss. Log ngay update đầu rồi mỗi100update.
Có thời gian đọc PNG, giải mã, mở/ghi cache, crop và work counts. Thời gian mmap fault có thể nằm trongcrop.
`disk_cache_reads` đếm mở mmap, không là số lần ổ đĩa vật lý đọc. Cache hit nghĩa là tránh giải mãPNG.
Tổng worker-seconds có thể chồng nhau và chồngGPU, không cộng chúng thành wall time.

STATE giữ các tổng tích lũy của logical run. Checkpoint thêm `session_counters` lấy chênh lệch so đầu phiên.
Auditor dùng counter phiên, không lấy tổng9giờ của phiên01 chia cho wall time của phiên02.
Với checkpoint cũ đã resume nhưng không có counter phiên, tỷ lệ đó để trống thay vì suy diễn.

## Phạm vi giữ nguyên và xác minh

CONFIG, model/scheduler, RNG/cursor, optimizer, loss, metric và lịch lưu/validation giữ nguyên.
Last47.445 vẫn là mốc nối. Validation kế50.000, mục tiêu toàn recipe vẫn1Mupdate.
Giữ nguyên ZIP Input đã giao, không yêu cầu tải lại dataset. Chọn Notebook24 chuẩn cho resume.

[Reader](../../tools/lesson24_reader.py), [bộ đếm](../../tools/lesson24_counters.py),
[công cụ đồng bộ notebook](../../tools/sync_lesson24_reader.py).
28kiểm tra chức năng đạt trên fixture nhỏ và CPU collate. Pixel/crop khớp hash PIL cũ,
cache dùng lại mà không đọc PNG, ngắt/cạnh tranh/thiếu đĩa giữ kết quả đúng, counter nối phiên đúng phạm vi.
[Audit](../../outputs/code_audit/lesson24_reader_audit.json) ghi hash và phần giữ nguyên.
Không chạy cell, model, forward/backward, training hoặc benchmark. Tốc độ sau sửa trênT4 chưa được đo.
