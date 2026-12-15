# Mô hình, dữ liệu và bằng chứng

Cập nhật ngày22/11/2026. Đường dẫn dạng code trong tài liệu này tính từ project root.
Trạng thái công việc nằm ở [PROGRESS.md](../PROGRESS.md).

## Dữ liệu và protocol

- `data/DIV2K/` có 800 cặp training và 100 cặp official validation đã kiểm đếm.
- [Manifest](../data/splits/div2k_750_50_seed42.json) chia training thành 750/50.
- Các điểm trong bảng dưới là trung bình trên 50 ảnh validation nội bộ.
- Protocol hiện có dùng RGB toàn ảnh, clamp SR về [0,1], PSNR/SSIM/LPIPS.
- 100 ảnh official dành cho đánh giá cuối khi lựa chọn thực hiện phần mở rộng này.
- Với model công khai, xác minh dữ liệu train của nguồn trước khi gọi một phép đo là holdout.

## Baseline mới đã hoàn tất1M, đủ phiên01–04

- [Lesson24](../lesson_24_msrresnet_baseline_kaggle.ipynb): MSRResNet noBN B16F64×4, from scratch, T4 FP32.
- L1 mean, batch16 HR128/LR32, Adam2e-4 betas0,9/0,99, cosine4×250k, tổng1Mupdate; EMA tắt.
- Nguồn mã/log BasicSR b638e0e; split750/50 và sampler ảnh gốc là adaptation cần công bố.
- [Recipe và resume](decisions/2026-11-16-srresnet-baseline-rebuild.md); đã bỏ preflight theo quyết định20/11.
- Lượt `2a65e9aa59954cc4adfb4c6f0f0973e7`, last1M/pending=False, validation cuối đã commit; best995.000.
- Best mean50ảnh nội bộ:PSNR28,364258dB/SSIM0,819229/LPIPS0,256957; đây là mốc theo tiêu chíPSNR đã chốt.
- Last1M đã chấm28,363080/0,819245/0,256672; không đồng nhất metric last với best.
- Có đủ Adam/scheduler/RNG, cursor16.000.000, LR1e-7; đã xong recipe, không cần nối training.
- Phiên04 nối đúng hash935k, xử lý pending935k.32đối chiếu chuẩn+21mục bổ sung đạt.
- History201mốc0..1M,603preview. Best995k hơn Bicubic2,054646dB và hơn best750k0,002078dB.
- Tổng wall bốn phiên khoảng32giờ37phút; phiên04 khoảng1giờ32phút. Không là benchmarkA/B lặp hoặc GPUactive thuần.
- Dừng baseline này, giữ best995k làm đối chứng và khởi tạo lượtGAN đã được đồng ý.
- [Checkpoint/hash, metric, preview và tổng kết](runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md).
- Kết quả bên dưới thuộc lượt cũ, không dùng để đánh dấu hoàn thành lượt xây dựng mới.

## Notebook25 MSRGAN400k đã soạn, chưa chạy

- [Recipe đã đồng ý](decisions/2026-11-22-lesson25-msrgan.md), [Notebook25](../lesson_25_msrgan_kaggle.ipynb).
- GiữGnoBN best995k, D VGG128 mới, pixelL1/VGGconv5_4L1/vanillaGAN với hệ số0,01/1/0,005.
- AdamG/D1e-4, betas0,9/0,99; giảmLR×0,5 tại50k/100k/200k/300k, tổng400k; FP32/khôngEMA.
- GóiInput giữ nguyên best.pt gốc và trích32tensor VGG19 đếnconv5_4 từweightsImageNet chính thức.
- [Manifest/hash](../deliverables/kaggle/lesson25_pretrain_manifest.json) và [hướng dẫn](experiments/lesson25-msrgan-kaggle.md).
- Đã kiểm notebook tĩnh và fixturefile/trạng thái; chưa khởi tạo/chạyG/D/VGG, training hoặc benchmark.
- Chưa có logicalrunGAN mới, checkpointGAN mới hoặc metricchất lượng mới từ việc soạnNotebook25.

## Suy luận trong web local

Web dùng best995k của phiên04, giữ nguyên architecture/preprocessing FP32 từ Lesson24.
Kiến trúc sao chép có nguồn BasicSR b638e0e và Apache License trong `local_sr/`.
Đã chạy8kiểm tra chức năng, gồm checkpoint thật trên RTX2050 và full/tile trên101×109LR.
Sai khác full/tile tối đa1,13248825e-6 float, tối đa1mứcuint8 trên mẫu đó.
Đã kiểm HTTP và giao diện ba chế độ, PNG×4, tải ảnh, EXIF/alpha và lỗi đầu vào.
Đã chạy đường tile thật263×251LR. Chưa xác minh ảnh sát4MP, CPU thật hoặc benchmark latency/memory.
[Cách chạy, checkpoint và bằng chứng](LOCAL_WEB.md).

## Checkpoint cũ của project, giữ làm lịch sử

| Mốc | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Bicubic | 26,434334 | 0,754272 | 0,397461 |
| SRResNet best792 | 27,596301 | 0,793342 | 0,286067 |
| SRGAN B260 | 27,105517 | 0,780649 | 0,220549 |
| SRGAN B833 | 26,557635 | 0,782206 | 0,216447 |

### SRResNet

- Checkpoint tại `outputs/kaggle_transfer/batch32_recovery/best.pt`.
- SHA256 `6cf2b7b67509ae730aa975e3b6e91701b0724e94e5b451072ed77a189b292219`.
- [Lịch sử 800 epoch](../outputs/kaggle_transfer/batch32_recovery/history.json).
- Kiến trúc của project dùng residual có BN, PReLU và Conv9 đầu/cuối.

### SRGAN lesson21

- Run tại `outputs/lesson_21_srgan_long/kaggle_srgan_long21_b32_20261109T005326Z_ec9b3677/`.
- G inference tại `arms/B/candidates/epoch_0260_G.pt` và `epoch_0833_G.pt` trong run.
- Trạng thái resume tại `arms/B/last.pt`, đã đủ 19.992 update cho mỗi mạng G/D.
- B833 tốt nhất theo LPIPS trong các mốc đã đo của lesson21.
- B260/B833 vẫn có vân giả trong crop đã xem.
- Bản tự train hiện dùng pixel L1 hệ số54,19893214, VGG L1 hệ số1 và GAN0,005.
- G có BN, EMA tắt, batch32, LR24/HR96, Adam1e-4 và lịch giảm LR theo update.
- [Audit lesson21](../outputs/code_audit/lesson21_e0833_result_audit.json).

## Đối chứng và giới hạn kết luận

- A dùng pixel+VGG, B thêm adversarial, đã chạy cùng trace dữ liệu đến30 epoch.
- Mỗi nhánh có720 G update ở mốc chung này.
- Kết quả hỗ trợ lợi ích LPIPS bổ sung của B trong một cặp chạy.
- Phần dài hạn mới có B, nên mức cải thiện ở260/833 kết hợp pixel/VGG/GAN.
- [Phân tích A/B](../outputs/code_audit/lesson20_result_diagnosis.md).

## TensorLayer công khai

- File local `F:/Downloads/srgan-g-tensorflow.npz` do người dùng tải.
- SHA256 `2904d5924b29050f96d0ee1552fb4bf1fd507a7c2e73fe95501aafc05d09bd7b`.
- Đã kiểm173 tensor và đối chiếu forward TensorFlow/PyTorch trên input nhỏ.
- [Ảnh crop0518](../outputs/srgan_reference_tensorlayer/comparison_0518_crop.png).
- [Báo cáo phép so](../outputs/srgan_reference_tensorlayer/comparison_0518_crop.json).
- Phép so dùng LR Bicubic×4 của project. Mã nguồn TensorLayer hiện công bố tạo LR bilinear.
- NPZ chưa có provenance xác nhận recipe và commit training đã tạo checkpoint.
- Crop TensorLayer vẫn có sọc dọc trên sơn vàng.
- Một crop và forward parity chưa xác lập kết quả của toàn pipeline tham chiếu.

## Nguồn BasicSR đã đối chiếu

- [Repository BasicSR](https://github.com/XPixelGroup/BasicSR).
- Commit `8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a`.
- [Danh sách file và hash đã lưu](../outputs/code_audit/lesson18_reference/reference.json).
- Recipe MSRGAN dùng G không BN, EMA0,999, batch16, HR128.
- Loss pixel/VGG/GAN có hệ số0,01/1/0,005 và lịch400.000 GAN update.
- Kiến trúc và pretrain cần tương thích nếu chọn nguồn này để triển khai.
- [Rà soát toàn pipeline](../outputs/code_audit/srgan_pipeline_review_20261111.md).

## Đọc theo công việc

- Checkpoint BasicSR MSRGAN400k đã tải cùng log, chưa chạy inference.
- Log ghi phiên bản1.0.0+b638e0e, file có params, không thấy params_ema.
- Đã đối chiếu tĩnh mã lịch sử b638e0e09efa150293423adab6f47a335fb8cd1a; không EMA.
- Chưa strict-load/forward hay có kết quả chất lượng từ checkpoint này.
- [Manifest/hash](references/basicsr_msrgan_400k.json) và [audit/giới hạn](references/basicsr_msrgan_400k_audit.md).
- [Lesson23](../lesson_23_basicsr_msrgan_checkpoint_preview.ipynb) soạn để xem bốn ảnh, mới kiểm tra tĩnh.

- Xem model qua [lesson10](../lesson_10_srresnet_checkpoint_preview.ipynb).
- Xem driver GAN hiện có qua [lesson21](../lesson_21_srgan_B_continue_20k_kaggle_b32.ipynb).
- [Lesson22](../lesson_22_srgan_artifact_probe_local.ipynb) là đề xuất nội suy/ảnh phẳng đã soạn.
- Chưa có kết quả lesson22 được xác nhận. Việc tiếp theo được chọn từ PROGRESS.md.
