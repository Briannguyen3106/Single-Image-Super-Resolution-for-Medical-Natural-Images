# Phiên03 Modified SRResNet trên Kaggle T4

Ngày21/11/2026. Phiên03 nối đúng checkpoint515.000/pending của phiên02, hoàn tất chấm515k rồi học tiếp.
Last hiện935.000update, pending_validation=True; bestPSNR ở750.000. Đã hoàn tất93,5%recipe1M,
còn65.000update. Chỉ kiểm outputCPU, không chạy cell, model, training hoặc benchmark.

## Gói và nguồn

- Nguồn `F:/Downloads/lesson24_2a65e9aa_u0935000_3af3705b.zip`,165.438.196byte,764file.
- [Bản ZIP nguyên gốc](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/archives/36a8c4b8fc6bbde8940225be28294797e6af972e8d81c33f571822e50cab3b07.zip), SHA256 `36a8c4b8fc6bbde8940225be28294797e6af972e8d81c33f571822e50cab3b07`.
- Giữ nguyên nguồn Downloads. CRC, đường dẫn an toàn, hash bản sao và last so manifest đều đạt.
- Logical run `2a65e9aa59954cc4adfb4c6f0f0973e7`; session `20261121T042550Z_u0935000`.
- [Receipt](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/intake.json), [audit32mục](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/audit.json),
  [đối chiếu nối20mục](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/continuity_audit.json), [payload](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/payload).

## Chuỗi nối và checkpoint

32đối chiếu chuẩn và20đối chiếu bổ sung đều đạt.

- Resume chain giữ mốc47.445 của phiên01 rồi nối đúng step515.000 và hash last phiên02
  `01e3f3c46d6ad72caa29829f5ca8c6b47097685f4de98da5fdd823818ce1b63a`.
- Session counter bắt đầu515.000/pending=True; có420.000update mới. Thời gian phiên03 tách đúng tổng các phiên trước.
- History187mốc0,5k,...930k.103record cũ và413artifact metric/preview/audit được giữ nguyên hash.
  Có84validation mới từ515k tới930k, mỗiCSV đúng50ID và mean khớp; mốc pending515k đã được xử lý.
- Có561preview trong history,252preview mới. Last935k đang chờ chấm, không gán metric930k cho last.
- CONFIG/split750/50/catalog, mã reader/execution/model/scheduler và backend khớp bản bàn giao.
  Vẫn noBN B16F64×4, FP32, batch16 LR32/HR128, L1 mean, Adam và cosine4×250k đã chốt.
- 74tensor/1.517.571tham số FP32 hữu hạn; cả74state Adam cùng935k, moment hữu hạn và đúng shape.
  Mọi tensor model đã thay đổi so last phiên02. Còn đủ Python/NumPy/Torch/CUDA RNG và scheduler để nối.
- Storage nguồn225CPU/148cuda:0; runtime Tesla T4/Torch2.11.0+cu130, package và execution policy như phiên02.
- `G_cycle_0750000.pt` là checkpoint inference, model khớp hoàn toàn bản best750k.
  Các milestone250k/500k vẫn ở gói phiên02, không được sao chép vào từng Output mới;
  notebook chỉ mang theo metrics/previews/audits và best nhúng để nối.

| Thành phần | Giá trị |
| --- | --- |
| Last resume |935.000, pending_validation=True |
| Best inference |750.000, theo primary meanPSNR |
| Validation cần làm trước |935.000 |
| Update học tiếp |935.001 |
| next_sample_index |14.960.000 |
| Adam/scheduler |935.000 |
| LR cho update tiếp |0,000031629516762427566 |
| Tiến độ |93,5%; còn65.000update |

[Last](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/payload/last.pt), SHA256 `5b56b3850015fe0c0c8a213be6b6ece8cc7be43345895c96585e9000c452fe47`.
[Best](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/payload/best.pt), SHA256 `f95d29937b3eb2d7821a5166f1bd341fe955a78aad2a514c1e6fc6bcc6effbfd`.

Loss counter còn5.000update từ930k→935k, meanL1=0,02392332, khớp phần train chưa commit validation.
Wall tại last còn516,87s so10,5giờ, thấp hơn reserve900s khi bắt đầu validation.
Điều này phù hợp dừng chủ động giữ pending; không có console/exit reason để khẳng định nguyên nhân dừng.

## Chất lượng đã chấm

Mean50ảnh validation nội bộ theo protocol RGBfloat toàn ảnh của Notebook24.

| Mốc | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Bicubic |26,309612 |0,750021 |0,391135 |
| Best phiên01,45k |28,132393 |0,811489 |0,270936 |
| Best tới phiên02,490k |28,355361 |0,818888 |0,258010 |
| Best tới phiên03,750k |28,362180 |0,819188 |0,256974 |
| Mốc chấm cuối930k |28,341574 |0,817909 |0,260293 |

So best490k, best750k tăng0,006819dB PSNR, tăng0,000300SSIM, giảm0,001037LPIPS.
Mức tăng PSNR nhỏ; chưa có nhiều seed để kết luận ý nghĩa thống kê hoặc điểm tối ưu toàn cục.
So Bicubic, PSNR750k cao hơn2,052569dB. LowestLPIPS trong history là835k,0,253363;
best vẫn được chọn theoPSNR như đã chốt.

MaxPSNR mỗi chu kỳ lần lượt28,323642/28,355361/28,362180 ở240k/490k/750k.
Chu kỳ4 chưa kết thúc; max tới930k là28,349245 ở925k. Đường học giảm sau mỗi restart rồi hồi,
khớp LR được đối chiếu với công thức trên mọi record. Mức tăng giữa các chu kỳ đang nhỏ dần trong lượt seed0 này;
hoàn tất65k còn lại sẽ đóng recipe đã chốt, không kéo dài hoặc đổi scheduler trong cùng lượt.

![Đường học tới930k](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/learning_curves.png)

Các trục metric phóng vùng cuối để thấy thay đổi nhỏ. Nét đứt là mốc250k/500k/750k;
nét chấm515k là đầu phiên03. Đã xem trực tiếp ba preview750k
[0007](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/payload/previews/update_0750000_499e3eed/0007.png), [0518](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/payload/previews/update_0750000_499e3eed/0518.png),
[0575](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/payload/previews/update_0750000_499e3eed/0575.png).
Biên cửa xe và lông sắc hơn Bicubic, texture vỏ cây/lông vẫn mịn hơnHR.
Không khẳng định thay đổi thị giác rõ so490k chỉ từ ba crop này.

## Thời gian chạy

Một phiên02 và một phiên03 cùng mã nguồn, khác vùng update và điều kiện phiên; không là benchmarkA/B lặp.
Bộ đếm bước học gộp truyền tensor, forward/backward/Adam và host overhead, không là GPUactive thuần.

| Bộ đếm | Phiên02 | Phiên03 |
| --- | ---: | ---: |
| Update mới |467.555 |420.000 |
| Wall tới last |36.992,15s |37.283,13s |
| Update/giây theo wall |12,6393 |11,2651 |
| Chờ batch |175,14s |239,79s |
| Chờ batch/wall |0,473% |0,643% |
| Bước học/update |0,067590s |0,076093s |
| Validation mới |93 |84 |
| Tổng validation |5.090,68s |4.883,48s |

Tốc độ wall phiên03 thấp hơn khoảng10,9% phiên02, trong khi mã nguồn và cấu hình giữ nguyên.
Chờ batch vẫn dưới1%; phần thời gian trong bước học tăng. Chưa có profiler/clock/resource trace để quy nguyên nhân
cho GPU hoặc CPU cụ thể, không coi đây là regression do thay code.
Reader ghi1.506giải mã/ghi cache trên13.440.000lượt đọc ảnh từ batch đã học,99,9888%lượt tránh giải mãPNG.
Không có cache_errors/cache_write_skips. Mở mmap12.862.690lượt, dùng mapping/RAM sẵn575.804lượt;
worker-stage times có chồng nhau/GPU, không cộng thành wall. Validation mới mất56,12–76,96s, LPIPS fallback ghi0.

## Hoàn tất phiên04

1. Giữ notebook hiện tại và bộ ảnh DIV2K. Gắn Output phiên03 này làm nguồn nối mới nhất.
2. RESUME_FROM='auto' khi chỉ có một Output; có nhiều bản thì chỉ định last.pt/ZIP phiên03.
3. Mục4 phải hiện935.000/pending=True. Mục6 chấm935k, rồi mục7 học từ935.001.
4. Giữ RUN_LONG_TRAINING=True. Notebook tự dừng khi đủ1.000.000update và hoàn tất validation cuối.
5. Mục8 xuất gói; giữ last1M, best do meanPSNR chọn và checkpoint chu kỳ cuối. Gửi Output để tổng kết baseline.

Thiếu65.000update và14lượt validation từ935k đến1M. Ngoại suy theo11,27update/s của phiên03
là5.770s, khoảng1giờ36phút; dành khoảng1,5–2giờ là ước tính, còn phụ thuộc cache lạnh/phần cứng/validation.
Mốc vận hành10,5giờ vẫn giữ; điều kiện kết thúc lượt là1M và validation cuối đã commit, không là hết10,5giờ.
Sau đó đọc best/đường học/preview trước khi quyết định cải tiến hoặc SRGAN. Chưa mở thí nghiệm mới.
