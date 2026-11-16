# Checkpoint BasicSR MSRGAN 400k — kiểm tra ngày 16/11/2026

Trạng thái: đã tải file và kiểm tra tĩnh; chưa chạy G, strict-load hay benchmark.
Phục vụ K3/K4, chưa chọn model cuối. Không mở training mới.

## Nguồn và định danh

[Model Zoo tại commit đã lưu](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/docs/ModelZoo.md)
liệt kê `004_MSRGAN_x4_f64b16_DIV2K_400k_B16G1_wandb` và dẫn tới kho reproduced experiments.
Đã theo thư mục đó tới [thí nghiệm 004](https://drive.google.com/drive/folders/1S9sizGNLAEy3XPHxAbsIInG_B0MybU9O),
rồi tới thư mục models và file generator; không lấy file từ mirror không rõ nguồn.

Định danh Drive, URL tải, kích thước và SHA256 ở [manifest](basicsr_msrgan_400k.json).
SHA256 được tính tại chỗ để định danh file đã tải, chưa có checksum độc lập do upstream cung cấp.

- G: `outputs/srgan_reference_basicsr/net_g_400000.pth`, 6.083.374 byte.
- Log: `outputs/srgan_reference_basicsr/train_004_MSRGAN_20200711_154512.log`, 1.139.567 byte.
- [License mã BasicSR](LICENSE.BasicSR.txt): Apache-2.0. Chưa xác minh điều khoản riêng cho trọng số;
  cần làm rõ khi đóng gói/phân phối lại model. Hiện chỉ tải vào workspace để kiểm tra.

## Điều log thực sự cho biết

Log nguồn ghi BasicSR `1.0.0+b638e0e`, PyTorch 1.5.0. Chưa resolve SHA đầy đủ hay đọc mã lịch sử.
Yêu cầu tra commit qua mạng không thực hiện được vì hệ thống duyệt tự động hết hạn mức.

| Thành phần | Giá trị quan sát từ log nguồn |
| --- | --- |
| Dữ liệu | DIV2K HR_sub và LR_bicubic_X4_sub trong LMDB; 32.592 subimages |
| Crop/augmentation | HR128, batch16, flip và rotation bật |
| G | MSRResNet 64 feature, 16 block không BN, ×4; 1.517.571 tham số |
| Pretrain | Thí nghiệm 001 MSRResNet, checkpoint 1.000.000 update |
| D | VGGStyleDiscriminator128 |
| Loss | L1 pixel 0,01; VGG19 conv5_4 L1 trước ReLU, input norm bật, norm_img tắt; vanilla GAN 0,005 |
| Optimizer | Adam G/D 1e-4, betas 0,9/0,99 |
| Schedule | 400.000 update, mốc 50k/100k/200k/300k, gamma 0,5 |
| Cuối log | Có update 400.000 và thông báo lưu model; Set14 PSNR 24,7474 là số của upstream |
| EMA | Không thấy cấu hình EMA trong log hoặc khóa params_ema trong file |

Log và file nằm cùng thư mục công bố, tên tương ứng mốc 400k.
File trọng số không tự chứng minh đã được tạo bởi toàn bộ recipe ghi trong log.
Không gán số Set14 của upstream cho kết quả project.

## Kiểm tra file và adapter inference

Đã đọc opcode pickle bằng `pickletools`, không unpickle và không gọi PyTorch:
file có khóa `params`, tên tensor `conv_first`, `body.*.conv1/conv2`, `upconv1/2`,
`conv_hr`, `conv_last`. Không thấy `params_ema`. Đây chưa phải kiểm tra tensor values hoặc strict-load.

[Lesson23](../../lesson_23_basicsr_msrgan_checkpoint_preview.ipynb) chứa:

- G project từ lesson22 để nạp best792 bản inference epoch0000 và B260, giữ nguyên key/state.
- MSRResNet dựa trên mã đã lưu tại commit `8d56e3a...`, bỏ registry/khởi tạo riêng;
  helper residual tối thiểu viết lại, giữ ReLU, Conv3, không BN, cộng bilinear nền.
- Kiểm SHA, `weights_only=True`, `strict=True`, kiểm số tham số khi người dùng chạy.
- Adapter đọc PIL RGB → BCHW float32 [0,1] → G eval → clamp/round RGB uint8.
- Crop cùng input, halo48 đối chiếu halo56; không tiling, không benchmark thời gian ứng dụng.
- PSNR RGB uint8 trên crop, không cắt thêm biên; không so trực tiếp với bảng metrics full-image.

**Khoảng trống K3:** chưa đọc mã historical b638e0e để xác nhận toàn bộ preprocessing,
loss và lời gọi forward thực tế; chưa kiểm parity adapter với đúng phiên bản đó.
Strict-load nếu thành công chỉ kiểm key/shape, không xác nhận forward parity.
Recipe commit mới có EMA0,999 không đại diện mặc nhiên cho checkpoint công bố năm 2020 này.

## Bộ xem hữu hạn và điều kiện dừng

Đã xem ảnh HR gốc, chưa xem output MSRGAN. Gợi ý bốn ảnh:

| ID | Nội dung để kiểm tra |
| --- | --- |
| 0518 | Sơn vàng và biên xe, giữ crop đối chiếu cũ |
| 0007 | Cây/đá, vùng trời và texture tự nhiên |
| 0033 | Chữ và biên sân khấu; cần kiểm khung crop trước inference |
| 0759 | Lông chó và biên với nền đá |

Đây là ảnh DIV2K training, có thể trùng dữ liệu train model công khai; không gọi là holdout.
Các crop ban đầu là đề xuất; người dùng xác nhận vùng/ngưỡng trước quyết định K4.
Ngân sách: 1 crop khởi đầu, sau đó tối đa 4 ảnh, 4 phương pháp (Bicubic/SRResNet/B260/MSRGAN),
mỗi G kiểm hai halo; không training, không tải D/VGG, không chạy 50/100 ảnh.
Không có thời gian thực tế đã đo. Dừng sau bộ này để ghi nhận lợi ích chi tiết, sọc,
màu, chữ/biên và quyết định chấp nhận/loại; lỗi bộ nhớ thì giảm crop.

Đề xuất ngưỡng thảo luận: chi tiết hữu ích hơn SRResNet trên ít nhất hai vùng texture,
không có sọc hoặc biến dạng gây mất tập trung trên bộ vùng đã chọn. Người dùng chưa chốt ngưỡng.
Nếu đạt về thị giác, vẫn hoàn tất đối chiếu lịch sử/K3 rồi mới chốt tích hợp.

## Phân biệt phần đã làm

- Đã thực hiện: tải G/log, hash, đọc log, đọc opcode pickle, xem ảnh nguồn, soạn notebook.
- Đã kiểm tra tĩnh: JSON notebook và cú pháp Python các code cell, không chạy cell.
- Chưa thực hiện: nạp G, forward, kiểm halo/parity, PSNR mới, đánh giá chất lượng, timing.
- Checkpoint/log/output thuộc outputs bị Git ignore; manifest, báo cáo, license và notebook được theo dõi Git.
