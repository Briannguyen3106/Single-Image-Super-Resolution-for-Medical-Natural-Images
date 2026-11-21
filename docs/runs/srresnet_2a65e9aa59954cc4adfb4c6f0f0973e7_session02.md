# Phiên02 Modified SRResNet trên Kaggle T4

Ngày21/11/2026. Mục tiêu là kiểm kết quả phiên02, hiệu quả tối ưu và checkpoint dùng nối phiên03.
Gói nhất quán với recipe đã chốt và nối đúng last47.445 của phiên01. Last đã tới515.000update,
pending_validation=True. Đây là mốc train đã lưu, còn chờ chấm validation515.000.

## Tiếp nhận và định danh

- Nguồn `F:/Downloads/lesson24_2a65e9aa_u0515000_dec0d8a1.zip`,113.664.828byte,429file.
- [Bản ZIP nguyên gốc](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/archives/c863d50e1a2da805c59e39d94919cc9968aa53c664d3ee200a20be7a1b42ef8a.zip); giữ nguyên file Downloads.
- SHA256 `c863d50e1a2da805c59e39d94919cc9968aa53c664d3ee200a20be7a1b42ef8a`.
- Logical run `2a65e9aa59954cc4adfb4c6f0f0973e7`; physical session `20261120T100926Z_u0515000`.
- [Receipt](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/intake.json), [audit32đối chiếu](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/audit.json),
  [đối chiếu nối phiên20mục](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/continuity_audit.json), [payload](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/payload).
- Đã kiểm SHA bản sao, CRC toàn ZIP, đường dẫn an toàn và hash last so bundle_manifest.
  Chỉ đọc metadata/CSV/tensorCPU. Không khởi tạo model, chạy forward/backward hoặc training.

## Chuỗi nối và tính đầy đủ

32đối chiếu chuẩn và20đối chiếu bổ sung đều đạt.

- Resume chain ghi đúng step47.445 và SHA last của phiên01
  `b5f279a149a6f39c2a871dc4d406b506968f195fec6eabbe93eb2382b2cd0168`.
- Phiên02 học thêm467.555update. Session counter bắt đầu47.445; thời gian phiên02 tách đúng tổng phiên01.
- CONFIG/model/scheduler/source/split750/50/catalog khớp. Vẫn B16F64 noBN×4, FP32,
  batch16 LR32/HR128, L1 mean, Adam2e-4 betas0,9/0,99 và cosine4×250k.
- 74tensor/1.517.571tham số FP32 hữu hạn.74Adam state cùng515.000, moment hữu hạn/đúng shape.
  Tất cả tensor model đã thay đổi so last phiên01. LR đúng0,00019822961071033245.
- Storage nguồn225CPU/148cuda:0, runtime Tesla T4, Torch2.11.0+cu130 như trước.
- Python/NumPy/Torch/CUDA RNG, scheduler, best/history và cursor8.240.000 đều có trong last.
- History103mốc0,5k,...510k. MỗiCSV đúng50ID và mean tính lại khớp, gồm93lượt validation mới.
 10record và41artifact metric/preview/audit từ phiên01 được giữ nguyên hash, không tính thành lượt mới.
- Có309preview cho103mốc, trong đó279preview mới. Hai checkpoint chu kỳ250k/500k có đủ tensor hữu hạn,
  đúng kind inference và CONFIG. Chúng không chứa đầy đủ optimizer để nối.
- Mã reader và execution trong gói khớp SHA runtime lẫn snapshot notebook đã bàn giao.
  Bộ đếm14.961.760lượt đọc ảnh khớp467.555×16×2.

## Checkpoint và bước tiếp

| Thành phần | Mốc hoặc trạng thái |
| --- | --- |
| Last để nối |515.000, pending_validation=True |
| Best để inference |490.000, chọn theo primary meanPSNR |
| Validation cần làm trước |515.000 |
| Update học tiếp sau khi chấm xong |515.001 |
| Cursor mẫu kế |8.240.000 |
| Tiến độ recipe |51,5%; còn485.000update |
| LR cho update tiếp |0,00019822961071033245 |

[Last](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/payload/last.pt), SHA256 `01e3f3c46d6ad72caa29829f5ca8c6b47097685f4de98da5fdd823818ce1b63a`.
[Best](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/payload/best.pt), SHA256 `3753bf35f45004d4b667d8e110df82917d3534abc6c9dcde2486c8d0962b0e7d`.

Mốc515k đã được lưu trước validation. History cuối510k và loss_count5000 khớp trạng thái này;
meanL1 của phần train510k→515k là0,02422785. Không gán metric490k hoặc510k cho last515k.
Wall tại last còn807,85s so ngân sách10,5giờ, thấp hơn reserve900s khi bắt đầu validation.
Điều này phù hợp code dừng chủ động để giữ pending. Không có console/exit reason để khẳng định nguyên nhân dừng.

## Chất lượng đã chấm

Mean50ảnh validation nội bộ, protocol RGBfloat toàn ảnh của Notebook24.

| Mốc | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Bicubic cùng lượt |26,309612 |0,750021 |0,391135 |
| Best phiên01,45k |28,132393 |0,811489 |0,270936 |
| Best tới phiên02,490k |28,355361 |0,818888 |0,258010 |
| Mốc chấm cuối510k |28,223979 |0,815536 |0,258329 |

BestPSNR tăng0,222968dB so45k và2,045749dB so Bicubic. LPIPS tại best490k giảm0,012925 so45k.
LowestLPIPS trong history là425k,0,253424; best vẫn chọn theoPSNR như đã chốt.
Chu kỳ đầu có maxPSNR28,323642 ở240k; chu kỳ hai đạt28,355361 ở490k, thêm0,031719dB.
Đây là một lượt seed0, chưa đủ1M; chưa gọi là vùng tối ưu hoặc kết quả model cuối.

PSNR giảm sau250k/500k trùng các lần LR restart từ1e-7 lên gần2e-4.
Các LR trong history đều khớp công thức scheduler. Mẫu giảm rồi hồi xuất hiện ở cả hai lần restart,
phù hợp lịch đã chốt; không suy riêng từ điểm510k rằng lượt train đã hỏng hoặc bị reset.

![Đường học tới510k](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/learning_curves.png)

Ba ômetric dùng trục tung phóng vùng cuối để thấy thay đổi nhỏ. Đường nét đứt đánh dấu250k/500k.
Đã xem trực tiếp preview490k [0007](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/payload/previews/update_0490000_b1c215e2/0007.png),
[0518](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/payload/previews/update_0490000_b1c215e2/0518.png),
[0575](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/payload/previews/update_0490000_b1c215e2/0575.png).
Biên cửa xe và lông rõ hơn Bicubic; vỏ cây và lông vẫn mịn hơn HR.
Ba crop không thay đánh giá đủ50ảnh hoặc xác nhận chất lượng ảnh ngoài dataset.

## Hiệu năng quan sát sau tối ưu

Một phiên trước và một phiên sau, khác vùng update và số lần validation; không là benchmarkA/B lặp lại.
Các số dưới lấy từ checkpoint counters, không đo lại model.

| Bộ đếm | Phiên01 | Phiên02 |
| --- | ---: | ---: |
| Update học trong phiên |47.445 |467.555 |
| Wall tới last |37.621,67s |36.992,15s |
| Update/giây theo wall |1,2611 |12,6393 |
| Chờ batch |33.489,76s |175,14s |
| Chờ batch/wall |89,02% |0,473% |
| Trung bình chờ/update |0,705865s |0,000375s |
| Trung bình bước học/update |0,071888s |0,067590s |
| Validation mới |10 |93 |
| Tổng validation |698,82s |5.090,68s |

Tốc độ wall quan sát cao hơn10,02lần. Không gán toàn tỷ lệ cho một thay đổi code hoặc hứa phiên sau giống hệt.
Counter cho thấy phần chờ cấp batch đã giảm mạnh, số update/Adam/CSV/profile xác nhận công việc thực sự đã chạy.
Trong phiên02, bước học chiếm85,43% wall, validation13,76%, chờ batch0,473%; phần còn lại124,26s.
Hiện cấp batch không còn chiếm phần lớn wall. Không có căn cứ từ phiên này để thay tiếp reader hoặc tăng worker.

Reader ghi1.501lần giải mã/ghi cache, gần số1.500file của750cặp train; worker có thể gặp cùng ảnh lần đầu.
Có14.322.550lần mở mmap và637.709lần dùng mapping/RAM sẵn.99,98997%lượt đọc tránh giải mãPNG.
Không ghi nhận cache_errors hoặc cache_write_skips. Việc mở mmap không đồng nghĩa ổ đĩa vật lý đọc.
Tổng worker-seconds đọc70,83/giải mã77,74/mởcache4.546,60/ghicache24,35/crop1.249,52 có chồng nhau và chồngGPU;
không cộng chúng thành wall. Các lần validation mới mất53,17–64,86s theo record; LPIPS fallback ghi0.

## Nối phiên03

1. Giữ notebook chuẩn hiện tại và bộ ảnh Input. Không cần sửa recipe hoặc tạo notebook mới.
2. Gắn Output phiên02 này làm Input, thay nguồn Output dùng để nối ở phiên03. Giữ gói phiên01 trong repo làm lịch sử.
3. Dùng RESUME_FROM='auto' khi chỉ có một nguồn Output; nếu nhiều bản thì đặt đường dẫn last.pt/ZIP phiên02.
4. Mục4 phải hiện logical run trên, completed515.000 và pending=True.
5. Mục6 hoàn tất validation515.000. Mục7 RUN_LONG_TRAINING=True sẽ học từ515.001.
6. Giữ ngân sách phiên10,5giờ và xuất Output khi dừng. Tiếp recipe tới1M trước khi quyết định cải tiến/SRGAN.

Điều còn thiếu là485.000update và các kết quả validation tương ứng của recipe đã chốt.
Việc rà này không thực thi resume phiên03, không kiểm lại800ảnh gốc và không đổi code notebook.
Công cụ audit cũ từng yêu cầu metric ở cả boundary đang pending; đã sửa cách tính lịch audit,
kiểm5case chức năng và chạy lại gói đạt32đối chiếu. Đây là sửa công cụ kiểm, không sửa checkpoint.
