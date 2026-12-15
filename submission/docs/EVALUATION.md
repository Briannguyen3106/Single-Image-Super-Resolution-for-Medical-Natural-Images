# Đánh giá chất lượng và hiệu năng

SRResNet best995k và SRGAN best145k được đối chiếu với Bicubic trên cùng dữ liệu.
Các bảng được sinh từ JSON/CSV đã lưu.

## 1. Chọn checkpoint trên 50 ảnh nội bộ

| Phương pháp | Số ảnh | PSNR(dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| bicubic | 50 | 26.309612 | 0.750021 | 0.391135 |
| srresnet | 50 | 28.364258 | 0.819229 | 0.256957 |
| srgan | 50 | 26.028791 | 0.743978 | 0.131102 |

SRResNet chọn theo PSNR, SRGAN chọn theo LPIPS. [Dữ liệu validation](../results/evaluation/recorded_validation.csv).

## 2. Đánh giá trên 100 ảnh official validation

Ảnh0801–0900 được tách khỏi tập750/50 và dùng đánh giá sau khi chọn checkpoint.

| Phương pháp | Số ảnh | PSNR(dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| bicubic | 100 | 26.695191 | 0.752680 | 0.408925 |
| srresnet | 100 | 29.014404 | 0.820646 | 0.270546 |
| srgan | 100 | 26.737006 | 0.749171 | 0.125364 |

![So sánh chất lượng](../results/evaluation/figures/official_validation_comparison.png)

SRResNet có PSNR/SSIM cao nhất; SRGAN có LPIPS thấp nhất trong ba phương pháp.
LPIPS của SRGAN thấp hơn SRResNet ở 99/100 ảnh.
[Metric từng ảnh](../results/evaluation/quality_per_image.csv), [summary](../results/evaluation/quality_summary.json).

## 3. Protocol

- RGB float32[0,1], clamp đầu ra; PSNR dùng MSEfloat64 và lấy trung bình theo ảnh.
- SSIM: Gaussian sigma1,5, win11, K1=0,01, K2=0,03; trung bình toàn bản đồ RGB.
- LPIPS Alexv0.1 với input[-1,1]. G suy luận FP32, tilecore192/halo48 LR, batch1.
- HR modcrop cạnh phải/dưới để khớp ×4. Bicubic dùng PillowBICUBIC.

[ID ảnh, nguồn weights và môi trường](../results/evaluation/quality_config.json).

## 4. Latency và memory

Thiết bị **NVIDIA GeForce RTX 2050**, VRAM4095.5MiB; Python3.11.8, PyTorch2.9.1+cu128.
Đo batch1, 2warm-up và5lần lặp cho mỗi kích thước LR.

| Phương pháp | LR → output | Thiết bị | Median(ms) | P95(ms) | CUDA allocated(MiB) | CUDA reserved(MiB) | RSS process(MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| bicubic | 64² → 256² | cpu | 0.65 | 0.94 | — | — | 493.4 |
| bicubic | 128² → 512² | cpu | 2.59 | 2.77 | — | — | 494.4 |
| bicubic | 256² → 1024² | cpu | 10.94 | 17.66 | — | — | 498.0 |
| srresnet | 64² → 256² | cuda | 11.47 | 12.48 | 42.8 | 64.0 | 773.7 |
| srresnet | 128² → 512² | cuda | 43.21 | 47.19 | 154.0 | 208.0 | 781.3 |
| srresnet | 256² → 1024² | cuda | 175.15 | 183.82 | 598.5 | 784.0 | 817.8 |
| srgan | 64² → 256² | cuda | 10.49 | 11.87 | 42.8 | 64.0 | 789.4 |
| srgan | 128² → 512² | cuda | 44.84 | 45.51 | 154.0 | 208.0 | 786.8 |
| srgan | 256² → 1024² | cuda | 172.98 | 181.32 | 598.5 | 784.0 | 815.6 |

Timing dùng SRRunner.run khi model đã nạp, gồm chuyển input/GPU, inference, hậu xử lý và tạo ảnhPIL.
Decode file, nạp model, lưu PNG và HTTP được tính ngoài khoảng đo; CUDA synchronize trước/sau mỗi lần.
CUDAallocated/reserved là peakPyTorch; RSS là peak của process, lấy mẫu5ms.
[Raw timing](../results/evaluation/benchmark_samples.csv), [summary](../results/evaluation/benchmark_summary.json).

## 5. Trọng số và thời gian nạp

| G | Số tham số | Trọng số tensor(MiB) | File bestG(MiB) | Nạp model(ms) |
| --- | ---: | ---: | ---: | ---: |
| srresnet | 1,517,571 | 5.8 | 5.8 | 810.48 |
| srgan | 1,517,571 | 5.8 | 5.8 | 55.54 |

Thời gian nạp gồm kiểmSHA/config, đọcweights và chuyển device; mỗi model được đo một lần.

## 6. Ảnh kết quả

Crop center64×64LR, thứ tự LR/Bicubic/SRResNet/SRGAN/HR:
[0801](../results/evaluation/previews/0801/comparison.png),
[0860](../results/evaluation/previews/0860/comparison.png),
[0900](../results/evaluation/previews/0900/comparison.png).

## 7. Chạy đánh giá

Từ thư mục source, cài `requirements-evaluation.txt`, chuẩn bị100cặp officialvalidation rồi chạy:

```powershell
python tools/evaluate_project.py --task all --data-root "D:\datasets\DIV2K" --output outputs/evaluation/my_run
```

Script lưu log, metric từng ảnh và tổng kết trong thư mục output.
[Mã đánh giá](../source/tools/evaluate_project.py), [mã vẽ đường học](../source/tools/plot_training_curves.py).


## SRGAN-Face 50k

[Chất lượng](../results/face50k/final_report.json), [bảng benchmark chung](../results/evaluation/face50k_benchmark/benchmark_summary.csv) và [các lần đo](../results/evaluation/face50k_benchmark/benchmark_samples.csv).
