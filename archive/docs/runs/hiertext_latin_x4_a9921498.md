# Tiếp nhận HierText Latin×4

Ngày11/12/2026. Đây là **output chuẩn bị dữ liệu**, không phải lượt train hoặc checkpoint mới.

## Gói đã nhận

- Nguồn: `F:\Downloads\_output_.zip`,1.471.939.508byte.
- SHA256: `3a240b22d6d283ae5c8af0d506d22ff55725831451dab3d70297cf3c3f0b3fea`.
- Signature dữ liệu: `a99214986291da8b13b5c05bae297deeb1247054ee5a524e19cd03bc96b9117a`.
- Bản ZIP gốc đã sao chép, kiểm hash và giữ dưới
  `outputs/datasets/hiertext_latin_x4/<signature>/archives/<sha256>.zip`.
- Hồ sơ máy đọc: `outputs/datasets/hiertext_latin_x4/<signature>/intake.json`.
- Metadata, manifest và source script nằm trong `payload/`; ảnh được đọc trực tiếp trong ZIP,
  không giải nén thêm143.838PNG. File Downloads được giữ nguyên.

## Kết quả kiểm tra thực tế

- CRC toàn bộ155.492file đạt; đường dẫn và loại file an toàn, không có tên trùng/collision.
- Đủ47.946record, mỗi record có HR128×128 và hai LR32×32: Bicubic/degraded nhẹ.
- SHA256, dung lượng, headerPNG/kích thước/modeRGB đạt trên toàn bộ143.838ảnh.
- Cả ba manifest khớp hash summary; config khớp recipe local và signature được tính lại đúng.
- Source downloader/processor trong ZIP khớp hash metadata và nội dung code local.
- Bbox focusword/crop, tỷ lệ tọa độ×4 và đường dẫn ảnh được đối chiếu trên toàn manifest.
- Decode đầy đủ18cặp (54ảnh) rải đều theo chỉ số ở ba split;
  LR bicubic khớp từng pixel khi tạo lại từ HR trên18cặp đó.
- Đã xem contact sheet18cặp: có chữ in/biển hiệu/logo/sách, nhiều font và góc nhìn;
  một số HR vẫn mờ. Chưa duyệt chất lượng thị giác toàn bộ dữ liệu.

Không có ảnhJPEG nguồn/annotation gốc trong ZIP nên chưa thể tự dựng lại các cropHR từ nguồn.
Hash nguồn trong manifest được dùng kiểm trùng, không phải bằng chứng đã đọc lại toàn JPEG gốc.
Chưa tái tạo từng pixel LRdegraded và không chạy model/training/benchmark.

## Crop trùng giữa các split và cách dùng

ID và SHA256 JPEG nguồn không giao nhau giữa train/validation/test.
Tuy nhiên có cropHRPNG giống hệt nhau xuất phát từ các ảnh nguồn khác nhau.
Có1hash HR chung train–validation,2hash chung train–test và2hash chung validation–test;
các tập giao này có phần chồng lên nhau, không cộng chúng thành số record phải loại.

Ưu tiên giữ test, sau đó validation. Danh sách bỏ qua gồm3sample train và2sample validation.
Phải bỏ cả hai biến thểLR của mỗi sample; không đếm hai LR là hai mẫu độc lập để chia split.
ZIP/manifest gốc không bị sửa; **reader fine-tune phải áp dụng danh sách này**.

| Split | Record trong ZIP | Bỏ qua | Dùng sau lọc |
| --- | ---: | ---: | ---: |
| train |37.389 |3 |37.386 |
| validation |5.431 |2 |5.429 |
| test |5.126 |0 |5.126 |
| Tổng |47.946 |5 |47.941 |

Danh sách gắn với signature và SHA256 gói ở
[training_exclusions.json](../../training/text_sr/training_exclusions.json).
Thông tin đầu vào nhỏ để dùng cho notebook sau này ở
[accepted_input.json](../../training/text_sr/accepted_input.json).
Chính sách này loại trùng **hashPNG chính xác**; không khẳng định đã tìm mọi ảnh gần giống hoặc cùng cảnh chụp.

## Tình trạng và bước tiếp theo

Dữ liệu đạt kiểm tra tính toàn vẹn; dùng với danh sách loại trùng đã lưu.
Giữ train để học, validation để chọn/dừng, test dành đánh giá sau cùng.
Đây là dữ liệuHRscene-text tạoLR tổng hợp, không phải datasetLR/HR chụp thật theo cặp.
Notebook chuẩn bị trênKaggle đã thực sự chạy theo output nhận được; chưa có kết quả fine-tune.

Giữ hướng [G145k + L1/gradient + HierText/DIV2K](../decisions/2026-12-11-text-sr-direction.md).
Trong lượt tiếp nhận này không soạn notebook train mới hoặc thay model web.
Không cần tải lại ảnh nguồn; outputKaggle có thể được dùng làmInput sau khi lưu phiên.
