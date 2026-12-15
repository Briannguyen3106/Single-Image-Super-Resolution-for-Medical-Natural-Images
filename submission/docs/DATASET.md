# Dữ liệu

Sử dụng [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/): ảnh tự nhiên RGB với cặp LR Bicubic ×4 và HR tương ứng.

## 1. Chia tập

| Tập | Số ảnh HR/LR | Mục đích |
| --- | ---: | --- |
|Train |750 |Huấn luyện G và D |
|Validation nội bộ |50 |Theo dõi huấn luyện và chọn checkpoint |
|Official validation, 0801–0900 |100 |Đánh giá SRResNet, SRGAN và Bicubic sau huấn luyện |

750/50 được chia từ 800 ảnh train chính thức với seed42.
[Danh sách ID](../source/data/splits/div2k_750_50_seed42.json) được giữ cố định ở cả hai giai đoạn.

## 2. Tiền xử lý

1. Ghép LR/HR theo ID và kiểm tra quan hệ kích thước ×4.
2. Lấy crop đồng bộ LR32×32 và HR128×128.
3. Lật ngang, lật dọc và hoán vị trục đồng bộ với xác suất 0,5.
4. Chuyển RGB uint8 thành float32 trong [0,1].

Reader cache ảnh uint8 lossless. Validation dùng ảnh đầy đủ; HR được modcrop khi cần để khớp ×4.

## 3. Chuẩn bị dữ liệu trên Kaggle

Tải DIV2K train HR và LR Bicubic ×4; giữ cấu trúc:

```text
DIV2K_train_HR/0001.png
DIV2K_train_LR_bicubic/X4/0001x4.png
```

Gắn thư mục hoặc ZIP làm Kaggle Input. Notebook hỗ trợ chỉ định `DATA_ROOT_OVERRIDE`.
[Manifest dữ liệu](../source/training_inputs/lesson24_input_manifest.json) lưu nguồn và hash.

## 4. Ảnh demo

Ba cặp 0001, 0801, 0860 nằm trong [source/data/DIV2K](../source/data/DIV2K/).
Nút **Thử ảnh mẫu** dùng crop0518 với [thông tin nguồn](../source/local_sr/static/assets/div2k_0518_crop.provenance.json).
