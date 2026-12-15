# Dữ liệu và preprocessing

Dataset chính: [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/), ảnh tự nhiên RGB,
LR Bicubic ×4 ghép với HR. Nhóm chưa triển khai nhánh MRI/IXI.

## Chia tập

Từ 800 ảnh train chính thức, dùng 750 ảnh train và 50 ảnh validation nội bộ cố định.
Manifest: [div2k_750_50_seed42.json](../source/data/splits/div2k_750_50_seed42.json).
Split seed42 khác training seed0. Snapshot split dùng trong phiên chạy và cấu hình
lưu ở [results/srresnet](../results/srresnet/) và [results/srgan](../results/srgan/).
Đã đánh giá100ảnh officialvalidation0801–0900 với cả ba phương pháp; [kết quả và protocol](EVALUATION.md).

## Chuẩn bị để train lại

Tải DIV2K train HR và train LR Bicubic ×4 từ website dataset. Giữ cấu trúc
`DIV2K_train_HR/0001.png` và `DIV2K_train_LR_bicubic/X4/0001x4.png`.
Đưa thư mục/ZIP tương ứng vào Kaggle Input, đặt `DATA_ROOT_OVERRIDE` nếu cần.
[Manifest gói dữ liệu cũ](../source/training_inputs/lesson24_input_manifest.json)
ghi nguồn/hash tham chiếu; ZIP gốc nhiều GB không kèm bộ nộp.

Sampler chọn ảnh đều có hoàn lại; paired crop LR32×32 / HR128×128,
hflip/vflip/transpose đồng bộ với xác suất0,5. Reader cache uint8 lossless,
chuyển float [0,1] khi cần. Chi tiết thực thi nằm trong hai notebook.

Validation dùng ảnh đầy đủ theo protocol đã ghi, không áp augmentation train.
Khi ghép HR trên web, crop cạnh phải/dưới dưới4pixel nếu cần khớp kích thước ×4.

## Dữ liệu kèm để demo

Chỉ có ba cặp nguyên bản: train0001, valid0801 và valid0860; cùng crop0518
cho nút ảnh mẫu, có [provenance](../source/local_sr/static/assets/div2k_0518_crop.provenance.json).
Ba cặp không phải một tập test mới, crop0518 không phải ví dụ độc lập khỏi train.
Ảnh valid0860 từng dùng để xem thử web; không dùng bộ demo để tuyên bố test mù.
Ảnh crop mẫu không tự ghép HR toàn ảnh. Giữ attribution DIV2K; tham khảo điều khoản
dataset trước khi phân phối rộng hơn bộ bàn giao học phần.
