# Đánh giá chất lượng và hiệu năng

Tài liệu sinh tự động từ JSON/CSV; không nhập tay số liệu. Hai checkpoint cố định:
SRResNet995k và SRGAN145k. Không train lại hoặc chọn lại checkpoint bằng bộ đánh giá mới.

## 1. Validation nội bộ dùng để chọn checkpoint

| Phương pháp | Số ảnh | PSNR(dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| bicubic | 50 | 26.309612 | 0.750021 | 0.391135 |
| srresnet | 50 | 28.364258 | 0.819229 | 0.256957 |
| srgan | 50 | 26.028791 | 0.743978 | 0.131102 |

50 ảnh trong split750/50 của DIV2K train. Đây **không phải test độc lập**.
Script tính lại trung bình từ metric từng ảnh và đối chiếu history; Bicubic được đọc từ
gói khởi tạo GAN đã lưu. Không suy luận lại các model cho bảng này.
Nguồn: [recorded_validation.json](../../outputs/evaluation/final_20261210/recorded_validation.json),
[CSV](../../outputs/evaluation/final_20261210/recorded_validation.csv).

### Diễn biến metric trong quá trình train

![PSNR, SSIM, LPIPS theo từng giai đoạn train](../../outputs/evaluation/final_20261210/figures/training_quality_curves.png)

201mốcvalidation của SRResNet và81mốc của SRGAN, không làm mượt đường học.
Chấm tím là checkpoint được chọn:SRResNet995k theoPSNR, SRGAN145k theoLPIPS;
không có nghĩa checkpoint này tối ưu cả ba metric. Đường ngang làBicubic.
Trụcupdate tính riêng trong từng giai đoạn, không ghép400kGAN thành phần tiếp của1MG.
[SVG](../../outputs/evaluation/final_20261210/figures/training_quality_curves.svg),
[dữ liệu vẽ](../../outputs/evaluation/final_20261210/figures/training_curve_data.csv),
[hash nguồn](../../outputs/evaluation/final_20261210/figures/provenance.json).

![Loss huấn luyện và lịch learning rate](../../outputs/evaluation/final_20261210/figures/training_loss_lr.png)

Loss là mean từ lầnvalidation trước. SRResNetL1 khác GAN_Gtotal nên không so trị số giữa hai giai đoạn.
History hiện có không lưu lossD theo từng mốc, nên không tạo đường lossD giả định.
Mã vẽ: [plot_training_curves.py](../../tools/plot_training_curves.py); không chạy model để tạo hình này.

## 2. Đánh giá mới trên 100 ảnh official validation

| Phương pháp | Số ảnh | PSNR(dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| bicubic | 100 | 26.695191 | 0.752680 | 0.408925 |
| srresnet | 100 | 29.014404 | 0.820646 | 0.270546 |
| srgan | 100 | 26.737006 | 0.749171 | 0.125364 |

![So sánh metric trên100ảnh officialvalidation](../../outputs/evaluation/final_20261210/figures/official_validation_comparison.png)

Đủ100 ảnh0801–0900, ba phương pháp dùng cùng cặp LR/HR. Các ID không giao với750 ảnh train
hoặc50 ảnh chọn checkpoint. Đây là tập giữ ngoài quá trình train/chọn checkpoint;
0801/0860 từng được xem trong demo, nên **không gọi là test mù** hay đánh giá trên miền dữ liệu mới.
Không dùng kết quả này để tuning trong lần đánh giá này.

Nguồn: [300 dòng metric từng ảnh](../../outputs/evaluation/final_20261210/quality_per_image.csv),
[summaryJSON](../../outputs/evaluation/final_20261210/quality_summary.json), [summaryCSV](../../outputs/evaluation/final_20261210/quality_summary.csv).
Danh sách ID, SHA256 đầu vào, checkpoint, mã nguồn và môi trường ở
[quality_config.json](../../outputs/evaluation/final_20261210/quality_config.json).

SRGAN có chênh lệch meanLPIPS so với SRResNet là **-0.145182**,
chênh lệch meanPSNR **-2.277398dB**; LPIPS thấp hơn ở **99/100 ảnh**.
Đây là đánh đổi giữa độ tương đồng pixel và metric cảm nhận; không kết luận SRGAN tốt hơn
ở mọi ảnh hoặc khôi phục đúng chi tiết thật. Metric không tự xác nhận khuôn mặt/texture là đúng.

## 3. Protocol chính xác

- RGBfloat32[0,1], outputG clamp[0,1], PSNR dùng MSEfloat64 và lấy mean theo ảnh.
- SSIM: scikit-image, gaussian sigma1,5, win11, K1=0,01/K2=0,03,
  use_sample_covariance=False, channel_axis=-1; mean toàn bản đồ SSIM gồm biên.
  Không thay bằng SSIMcrop hoặc Y-channel trong cùng bảng.
- LPIPSAlexv0.1, input chuyển[-1,1], CPUeval/no-grad; giữ hash weights/backbone.
- PSNRuint8crop4 là cột phụ trongCSV, không thay cho PSNRfloatfull trong bảng chính.
- G suy luậnFP32, tilecore192/halo48LR, batch1, ghépfloat trênCPU.
  Bicubic dùng PillowBICUBIC. HRmodcrop cạnh phải/dưới dưới4pixel nếu cần.
- Đây là metric trên outputfloat của model; PNG trên web có thêm lượng tửuint8.
  Phiên bản thư viện local khác Kaggle được ghi lại; không gộp hai tập thành một điểm số.

Công thức CPU đã được kiểm bằng fixture đối chiếu source_metrics.py thực sự dùng khi train.
Mã chạy lại: [evaluate_project.py](../../tools/evaluate_project.py).

## 4. Latency và memory suy luận thực tế

Thiết bị: **NVIDIA GeForce RTX 2050**, VRAM4095.5MiB,
RAM hệ thống11.7GiB; Python3.11.8,
PyTorch2.9.1+cu128. Benchmark dùng4CPUthread,
batch1; center crop của0801, 2warm-up và
5lần đo cho mỗi trường hợp.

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

Timing dùng đường **SRRunner.run thực tế của web** khi model đã nạp, hoặc Pillowresize với Bicubic.
Gồm chuyển đổi input/H2D, inference, D2H, clamp/uint8 và tạo ảnhPIL;
không gồm decodefile, nạpmodel, lưuPNG, HTTP hoặc chờ hàng đợi.
CUDA synchronize trước/sau mỗi lần đo. Mean/min/max/rawsample ở
[benchmark_samples.csv](../../outputs/evaluation/final_20261210/benchmark_samples.csv) và
[benchmark_summary.json](../../outputs/evaluation/final_20261210/benchmark_summary.json).

CUDAallocated/reserved là peakPyTorch, **không phải toàn bộ VRAM thiết bị**.
RSS là peak bộ nhớ toàn process lấy mẫu5ms, gồmPython/thư viện/model/output;
có thể bỏ lỡ đỉnh rất ngắn. DeltaRSS có trongCSV, không coi RSS như riêng bộ nhớweights.
LPIPS được chạy trong process chất lượng riêng, không nằm trong process benchmark.
P95 từ5mẫu chỉ mang tính mô tả; chưa phải cam kếtSLA/throughput hoặc năng lực ảnh4MP.

### Footprint và nạp model

| G | Số tham số | Trọng số tensor(MiB) | File bestG(MiB) | Nạp model(ms) |
| --- | ---: | ---: | ---: | ---: |
| srresnet | 1,517,571 | 5.8 | 5.8 | 810.48 |
| srgan | 1,517,571 | 5.8 | 5.8 | 55.54 |

Nạp model chỉ đo một lần mỗiG, gồmSHA/config, đọcweights và chuyểndevice;
không so sánh hai số này như benchmark cold-start độc lập. HaiG cùng kiến trúc.

## 5. Ảnh minh họa và kiểm chức năng

Ba crop center64×64LR được cố định trước khi so kết quả, thứ tựinputnearest/Bicubic/SRResNet/SRGAN/HR:

- [0801](../../outputs/evaluation/final_20261210/previews/0801/comparison.png)
- [0860](../../outputs/evaluation/final_20261210/previews/0860/comparison.png)
- [0900](../../outputs/evaluation/final_20261210/previews/0900/comparison.png)

Các ảnh này minh họa hữu hạn, không thay cho đánh giá trực quan đủ100ảnh.
KiểmUI bằngfixture và kiểm API/job trước đó là bằng chứng chức năng;
metric/benchmark trong tài liệu này là suy luận thực tế, không lấy số từfixture.

## 6. Những giới hạn còn lại

- Chưa kiểm cài đặt trên máy sạch khác hoặc suy luậnCPU thực tế đại diện.
- Benchmark chỉ ba kích thước64/128/256LR; chưa xác nhận ảnh sát4MP, nhiều người dùng hay tải đồng thời.
- Chưa có người dùng nghiệm thu chất lượng cuối, nhất là mặt nhỏ/texturegiả/sọc.
- Một seed và một dataset; chưa chứng minh tổng quát với nhòe/chụp/nén thực tế.
- Báo cáoPDF, slide và thông tin/phân công thành viên vẫn cần hoàn thiện.

## 7. Chạy tự động, ít output

Từ thư mục source/workspace, cài `requirements-evaluation.txt` trong môi trường phù hợpTorch/CUDA,
rồi chạy với đường dẫn đến **đủ100cặp** officialvalidation:

```powershell
python tools/evaluate_project.py --task all --data-root "D:\datasets\DIV2K" --output outputs/evaluation/my_run
```

Thay đường dẫn bằng vị trí dataset thật; bộ nộp chỉ kèm ba cặp để demo.
Script lưu log vào `all.log`, `quality.log`, `benchmark.log`; chỉ in tổng kết khi xong.
`status.json` ghi trạng thái; `rows/` lưu metric từngảnh/phươngpháp để resume.
Chạy lại cùnglệnh sẽ dùng lại row hợp lệ; nếu code/config/đầu vào thay đổi, phải dùng output mới.
Benchmark luôn đo lại để không trộn hai phiên đo.
`--limit 1` chỉ là smoke-test, không được trình bày như đánh giá100ảnh.
