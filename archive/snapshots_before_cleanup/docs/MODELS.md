# Mô hình, dữ liệu và bằng chứng

Cập nhật ngày11/12/2026. Đường dẫn dạng code trong tài liệu này tính từ project root.
Trạng thái công việc nằm ở [PROGRESS.md](../PROGRESS.md).

## Dữ liệu và protocol

- `data/DIV2K/` có 800 cặp training và 100 cặp official validation đã kiểm đếm.
- [Manifest](../data/splits/div2k_750_50_seed42.json) chia training thành 750/50.
- Các điểm trong bảng dưới là trung bình trên 50 ảnh validation nội bộ.
- Protocol hiện có dùng RGB toàn ảnh, clamp SR về [0,1], PSNR/SSIM/LPIPS.
- Đã đánh giá100ảnh official0801–0900 cho cả ba phương pháp; [kết quả và benchmark](reviews/2026-12-10-final-evaluation.md), không dùng bộ này để chọn checkpoint.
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

## Notebook25 MSRGAN: đã hoàn tất400k qua năm gói

- [Recipe đã đồng ý](decisions/2026-11-22-lesson25-msrgan.md), [Notebook25](../lesson_25_msrgan_kaggle.ipynb).
- GiữGnoBN best995k, D VGG128 mới, pixelL1/VGGconv5_4L1/vanillaGAN với hệ số0,01/1/0,005.
- AdamG/D1e-4, betas0,9/0,99; giảmLR×0,5 tại50k/100k/200k/300k, tổng400k; FP32/khôngEMA.
- GóiInput giữ nguyên best.pt gốc và trích32tensor VGG19 đếnconv5_4 từweightsImageNet chính thức.
- [Manifest/hash](../deliverables/kaggle/lesson25_pretrain_manifest.json) và [hướng dẫn](experiments/lesson25-msrgan-kaggle.md).
- [Tổng kết lượtGAN d9b48f45](runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_completion400k.md): hai gói mới29/29mụcCPU mỗi gói đạt; nối đúng260k→336667→400k.
- Best145k: PSNR26,028791/SSIM0,743978/LPIPS0,131102; LPIPS tốt hơn best75k2,65%, PSNR giảm0,011648dB.
- Hashbest `3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33`; người dùng chốt làm model chính11/12.
- Last400k/pending=False, đủ81validation0–400k và243preview; không còn update/validation cần nối, giữlast và các gói cũ.
- Last400k: PSNR26,054639/SSIM0,746313/LPIPS0,132399; LPIPS kém145k0,989%,19/50ảnh tốt hơn145k.
- 51validation sau145k chưa vượtbest, kể cả sau giảmLR300k. G/D/Adam/scheduler/RNG đạt, chưa thấy lỗi lưu best.
- Đã dừng lượt này và chốtbest145k theoLPIPS; nêu giới hạn chữ/mặt nhỏ khi viết báo cáo, không mở thêm training/tuning.

## Fine-tune chữ từ SRGAN145k: hoàn tất20k trên T4

- [Kết quả và audit](runs/text_sr_b783cb8efe2ec13b40d37d0c.md), run `b783cb8efe2ec13b40d37d0c`.
- Người dùng chạy20.000update trong39,14phút; best=last20k, pending=False; không chạy lại model khi nhậngói.
- ChỉG, L1/gradient, AMPFP16/lossFP32, batch32; HierText trộnDIV2K. Không phải lượt adversarial mới.
- Validation cố định512textcrop×2LRvariant +50naturalcenterpatch: textobjective giảm25,17%; PSNR tăng2,21/2,05/1,79dB.
- Đây là metricpatch, không gộp với bảngPSNR/SSIM/LPIPS full-image của baseline.
- Preview chữ giảm vân/nét giả nhưng hai crop tự nhiên mất texture rõ. Người dùng đã loại bản20k khỏi phương án sử dụng; không dùng cho web, gói mới hoặc train tiếp. Giữ gói gốc làm lịch sử.
- [Rà soát phương pháp và validation đầy đủ](reviews/2026-12-11-srgan-text-methodology-correction.md): baseline G145k, code đã soạn; chưa có kết quả SR/training mới.
- Best SHA256 `f8b3ca3bf00382801a3cf2e7dbf04089d278639e22f9b89628fad9b1d145d5c7`; chưa đổi checkpointweb/bộ nộp.

## Fine-tune GAN+OCR v2: hoàn tất20k, đã bị loại sau khi dùng thử

- [Kết quả, audit và giới hạn](runs/text_sr_v2_cd769562ded56654083a6c1b.md), run `cd769562ded56654083a6c1b`; khác lượt L1/gradient20k đã loại.
- T4~121phút, last20k/pending=False,5mốc đầy đủ10.908case/mốc;54.540dòng đã tính lại. Best0 giữ đúngG145k.
- CER tổng83,23%→82,31%; LPIPS50ảnh tự nhiên0,131102→0,159439, cả50ảnh đều kém hơn. Chưa đạt điều kiện nâng cấp.
- Đã thêm `srgan_text` để người dùng thử; người dùng nhận xét tệ hơn và yêu cầu bỏ. Đã gỡ khỏiUI/API/registry; giữgói/model để lưu lịch sử, không train tiếp.

## Suy luận trong web local

**Chốt11/12:** SRGAN145k mặc định, SRResNet995k/Bicubic để đối chiếu; không còn bản20k. Module mặt vẫn tạm dừng. [Quyết định cuối](decisions/2026-12-11-final-model-freeze.md).
GFPGAN/CodeFormer đã tạm dừng theo yêu cầu; thông tin mặt dưới đây là hồ sơ thử nghiệm cũ.
Giữ mã/trọng số và bằng chứng, không nạp trong ứng dụng mặc định.
[Quyết định](decisions/2026-12-10-pause-face-experiments.md).

CodeFormer là lựa chọn thử pretrained của sczhou/S-Lab, không phải model tự train của nhóm.
Asset tại `outputs/pretrained/codeformer-v0.1.0/`, source ref `b33cc7d`, checkpoint releasev0.1.0 params_ema.
Checkpoint SHA256 `1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7`.
Đã strict-load và suy luậnCUDA thật0860,2vùng, cả nguồnSRGAN/LR; ba mứcw giữ nguyên ngoài vùng.
Đây là kiểm chức năng, chưa chứng minh tốt hơnGFPGAN hoặc khôi phục đúng biểu cảm/danh tính.
[Nguồn, adaptation, kiểm chứng và giới hạn](reviews/2026-12-03-codeformer-web.md).

Web dùng SRResNetbest995k và SRGANbest145k; giữ architecture/preprocessingFP32 tương thích nguồn.
[Kiểm model145k](runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_session02.md): strictload/full-tile/jobPNG thật và11testbackend đạt.
[Bổ sung SRGAN23/11](reviews/2026-11-23-srgan75k-web.md): strictload/full-tile/jobPNG thật đạt trênRTX2050.
Đã xác nhận lại HTTP/trình duyệt ngày23/11: SRGAN192×128→768×512RGBPNG trênCUDA. Không có training/benchmark mới.
Lựa chọn **GFPGAN** dùng nềnSRGAN145k cùng GFPGANv1.4 pretrained từTencentARC.
Trọng số dự kiến `outputs/pretrained/gfpgan-v1.4/`: GFPGANv1.4, RetinaFaceResNet50 và ParseNet.
Nguồn/SHA256 đã lưu trong manifest sau khi người dùng chạy setup thành công.
Đã nạp/chạyGFPGAN thật và giao diệnHTTP trênCUDA: ảnh mẫu128×128→512×512, phục hồi1mặt.
Chưa đo metric/đánh giá tập mặt. [Thiết kế, hash và giới hạn](reviews/2026-11-23-gfpgan-web.md).
Người dùng phản hồi0860: GFPGAN đổi biểu cảm mặt lớn, chưa sửa mặt nhỏ; chưa chấp nhận chất lượng phục hồi.
PNG/job cho thấy chỉ1mặt trước được tác động; vùng mặt nhỏ trong ảnh chụp giữ nguyênSRGAN.
Đã thêm tối đa10vùng mặt và nguồnSRGAN/LR; mặc địnhnguồnSRGAN theo yêu cầu người dùng.
Chọn tay dùng detectorngưỡng0.5; cropSRGAN ở kích thước sẵn có, cropLR phóngBicubic≤4lần để tìm mặt.
Thử0860 đã xử lý1mặt nhỏ, giữ nguyên pixelSRGAN ngoài vùng; mặt tạo ra vẫn khácHR, chưa chấp nhận chất lượng.
[Mã, job, phép so và giới hạn](reviews/2026-11-23-gfpgan-manual-region.md).
Hai jobmodelthật nhiều vùng xử lý2mặt0860 với cả nguồnSRGAN/LR, vẫn xuất2040×1536 và giữ nguyênngoài vùng.
[Bằng chứng mới và lựa chọn nguồn](reviews/2026-11-23-gfpgan-multi-source.md); chưa chốt nguồn nào tốt hơn trên tập ảnh.
Kiến trúc sao chép có nguồn BasicSR b638e0e và Apache License trong `local_sr/`.
Đã chạy8kiểm tra chức năng, gồm checkpoint thật trên RTX2050 và full/tile trên101×109LR.
Sai khác full/tile tối đa1,13248825e-6 float, tối đa1mứcuint8 trên mẫu đó.
Đã kiểm HTTP và giao diện ba chế độ, PNG×4, tải ảnh, EXIF/alpha và lỗi đầu vào.
Đã chạy đường tile thật263×251LR. Ngày10/12 đã benchmarkCUDA/RSS và latency ởLR64/128/256; chưa xác minh ảnh sát4MP hoặc modelCPU thật.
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
