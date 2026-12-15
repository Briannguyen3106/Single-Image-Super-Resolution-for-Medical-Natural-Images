# Huấn luyện

## 1. SRResNet

G khởi tạo từ đầu, học tái tạo HR bằng L1 loss.
Huấn luyện 1.000.000 update trên Kaggle T4; chọn best995k theo mean PSNR trên 50 ảnh validation nội bộ.

## 2. SRGAN

G khởi tạo từ SRResNet best995k; D khởi tạo mới. Huấn luyện 400.000 update,
chọn best145k theo mean LPIPS trên cùng 50 ảnh validation.

Objective của G:

`L_G = 0.01 L1_pixel + 1.0 L1_VGG19_conv5_4_preReLU + 0.005 GAN_BCE`.

D dùng BCEWithLogits để phân biệt HR thật và ảnh G sinh ra.
VGG19 dùng ImageNet normalization và giữ trọng số cố định.

| Tham số | SRResNet | SRGAN |
| --- | --- | --- |
|Batch |16 |16 |
|Crop LR/HR |32/128 |32/128 |
|Precision |FP32 |FP32 |
|Adam betas |(0,9; 0,99) |(0,9; 0,99) |
|Learning rate |2e-4; cosine 4×250k |1e-4; ×0,5 tại 50k/100k/200k/300k |
|Validation |Mỗi 5k update |Mỗi 5k update |

[Config SRResNet](../results/srresnet/config.json) và [config SRGAN](../results/srgan/config.json) ghi đầy đủ tham số.

## 3. Chạy trên Kaggle

1. Import [Notebook24](../source/lesson_24_msrresnet_baseline_kaggle.ipynb), gắn [DIV2K](DATASET.md), chọn GPU T4.
2. Đặt `RESUME_FROM=None` cho lượt đầu; chạy tuần tự và bật `RUN_LONG_TRAINING=True` để train.
3. Lưu Output cuối phiên. Khi nối, gắn Output đó và chọn đúng `RESUME_FROM`.
4. Import [Notebook25](../source/lesson_25_msrgan_kaggle.ipynb), gắn DIV2K và [gói G995k/VGG](../source/training_inputs/lesson25_best995k_pretrain_input.zip).
5. Đặt `RESUME_FROM=None`, `G_PRETRAIN_FROM='auto'` cho lượt GAN đầu tiên, rồi chạy tuần tự.

`last.pt` lưu optimizer, scheduler, RNG và cursor để nối phiên; `best.pt` phục vụ suy luận.

## 4. Kết quả theo thời gian

History gồm [201 mốc SRResNet](../results/srresnet/history.json) và [81 mốc SRGAN](../results/srgan/history.json).

![PSNR, SSIM, LPIPS theo update](../results/evaluation/figures/training_quality_curves.png)

Chấm đánh dấu là checkpoint995k/145k. Đường ngang là Bicubic.

![Training loss và learning rate](../results/evaluation/figures/training_loss_lr.png)

Loss được đọc theo định nghĩa của từng giai đoạn. [Dữ liệu biểu đồ](../results/evaluation/figures/training_curve_data.csv).
