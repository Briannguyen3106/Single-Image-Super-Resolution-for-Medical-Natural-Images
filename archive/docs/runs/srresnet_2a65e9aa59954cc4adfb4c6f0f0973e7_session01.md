# Phiên01 Modified SRResNet và cách nối phiên02

Ngày20/11/2026. Mục tiêu là xác nhận lượt mới chạy đúng recipe đã chốt và xác định cách nối phiên.
Model, cấu hình, trạng thái và metric trong gói nhất quán. Checkpoint có đủ thành phần để nối phiên.
Phần cấp batch đang chiếm phần lớn thời gian. Nên xử lý khâu này trước khi chạy tiếp cả phiên dài.
Chưa cần train lại hoặc đổi cấu hình thí nghiệm.

## Nguồn và định danh

- Người dùng cung cấp `F:/Downloads/lesson24_2a65e9aa_u0047445_21b9f158.zip`,37.377.576 byte.
- Đã sao chép nguyên gốc vào [kho ZIP](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/archives/3ce6049d8642eb2ef8475d4bb7513c0c25b69a07f72b87f39655fc551d2f7560.zip); giữ nguyên file nguồn Downloads.
- SHA256 ZIP `3ce6049d8642eb2ef8475d4bb7513c0c25b69a07f72b87f39655fc551d2f7560`.
- logical_run_id `2a65e9aa59954cc4adfb4c6f0f0973e7`. Phiên lấy ID từ thời điểm bắt đầu UTC và mốc đã lưu, không từ thời gian tải file.
- [Receipt](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261119T191521Z_u0047445/intake.json), [audit chi tiết](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261119T191521Z_u0047445/audit.json), [payload](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261119T191521Z_u0047445/payload).
- Công cụ đối chiếu [audit_lesson24_bundle.py](../../tools/audit_lesson24_bundle.py).
  Chạy lại cùng gói không tạo lượt mới hoặc ghi đè checkpoint khác. Đã kiểm lần chạy lại giữ nguyên hash.

## Những gì đã xác nhận

32 đối chiếu trong audit đạt. Chỉ đọc metadata, CSV và tensor lưu trênCPU bằng weights_only.
Không khởi tạo model, không forward/backward, không training hoặc chạy thử resume.

- CONFIG khớp notebook hiện tại, checkpoint và quyết định B16F64 noBN×4, L1 mean, FP32.
- Batch16 LR32/HR128, Adam2e-4 betas0,9/0,99, eps1e-8, weight_decay0, cosine4×250k, tổng1Mupdate.
- Mã model/scheduler trong gói khớp nguồn notebook và implementation_sha256.
- Đúng74 tensor tham số,1.517.571 giá trị FP32 hữu hạn, đúng tên/shape; không có buffer BN.
- Cả74 trạng thái Adam đã tới47.445, moment hữu hạn và đúng shape; LR khớp scheduler tại cùng update.
- Có225 storage nguồnCPU và148 storage nguồncuda:0 trong last.pt;148 khớp hai moment Adam cho74 tham số.
  Runtime ghi Tesla T4. Đây là bằng chứng train có sử dụngGPU0, không phải do nạp kiểm tra bằngCPU mà train thànhCPU.
- Split750/50 khớp manifest và notebook. Không chồng tập, đủ800 ID.
- History có10 lượt0,5k,...45k; mỗiCSV đúng50 ID, hữu hạn, mean tính lại khớp JSON.
- Đúng30 preview cho10 lượt. Cache Bicubic đủ50 ID và mean khớp các hàng đã lưu.
- best.pt đúng kind inference, step/metric/model khớp bản best nhúng trong last.pt và tiêu chí maxPSNR.
- RNG Python/NumPy/Torch/CUDA, Adam, scheduler và sample cursor đều có trong last.pt.
- resume_chain rỗng, history bắt đầu0, phù hợp lượt đầu từ đầu. Không thấy dấu nạp lượt SRResNet cũ.

## Mốc đã lưu và chất lượng

| Thành phần | Giá trị |
| --- | --- |
| Last để nối | update47.445, pending_validation=False |
| Best để inference | update45.000 |
| Update tiếp theo |47.446 |
| next_sample_index |759.120 |
| Adam/scheduler | cùng47.445 |
| LR cho bước tiếp theo |0,00018275551264119587 |
| Tiến độ recipe1M |4,7445%; còn952.555 update |
| Validation tiếp theo |50.000, sau2.555 update |

Mean trên50 ảnh validation nội bộ, RGB toàn ảnh theo protocol của Notebook24.

| Mốc | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Bicubic cùng gói |26,309612 |0,750021 |0,391135 |
| Model khởi tạo update0 |25,754135 |0,729809 |0,404318 |
| MSRResNet update45.000 |28,132393 |0,811489 |0,270936 |

PSNR45k cao hơn Bicubic1,822781dB. Best theoPSNR là45k dù LPIPS thấp nhất trong history ở40k,0,266294.
Đây là một lượt seed0, chưa đủ1M. Không gọi là vùng tối ưu hoặc so trực tiếp với model zoo khác protocol.
Last47.445 chưa được chấm tại chính mốc đó; điểm trên thuộc best45k, không gán cho last.

![Đường học phiên01](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261119T191521Z_u0047445/learning_curves.png)

Đã xem trực tiếp preview45k [0007](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261119T191521Z_u0047445/payload/previews/update_0045000_7f074768/0007.png),
[0518](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261119T191521Z_u0047445/payload/previews/update_0045000_7f074768/0518.png),
[0575](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261119T191521Z_u0047445/payload/previews/update_0045000_7f074768/0575.png).
Biên/chi tiết sắc hơn Bicubic. Texture vỏ cây và lông vẫn mịn hơn HR; ba crop này không thay đánh giá toàn50 ảnh.

## Thời gian và nút thắt

Đọc bộ đếm của một phiên trong last.pt. Không phải benchmarkA/B hoặc số đo GPUutil.

| Bộ đếm | Thời gian |
| --- | ---: |
| Tổng từ setup tới last |37.621,67 s, khoảng10 giờ 27 phút |
| Chờ nhận batch |33.489,76 s, khoảng9 giờ 18 phút |
| Trong bước học |3.410,74 s, khoảng56 phút 51 giây |
| Tổng validation |698,82 s, khoảng11 phút 39 giây |
| Phần còn lại |22,35 s |

Chờ batch chiếm89,02% thời gian. Bộ đếm này đo thời gian bị chặn lấy batch từ DataLoader.
Nó gộp chờ đọc file, giải mã, xử lý worker, collate và chuyển batch; chưa phân biệt từng phần.
Bộ đếm bước học gồm truyền tensor, forward/backward/Adam và overheadCPU; không là thời gian GPUactive thuần.
Tổng các phần khớp wall tới khoảng22s, phù hợp dữ liệu thời gian đã thực sự được ghi cho lượt này.

Còn178,33 s so mốc10,5 giờ khi lưu last. Điều này phù hợp require_time(180) dừng chủ động trước hết phiên.
Gói không chứa console log hoặc exit reason, nên đây là suy luận từ state và code, không là quan sát trực tiếp lệnh dừng.
Không có profiler để kết luận riêng PNGdecoder hay ổ đĩa là thủ phạm. Nút thắt đã xác định là khâu cấp batch.

## Cách tiếp tục

1. Giữ checkpoint và lượt này. Không bắt đầu lại, không đổi batch/crop/loss/LR/scheduler.
2. Đề xuất ưu tiên xử lý reader trước phiên02: đo tách đọc/giải mã/collate một lần trong luồng thật,
   rồi chọn cách cấp batch giữ nguyên pixel/crop/sample_index. Đây là đề xuất, chưa đổi notebook hoặc mở thí nghiệm mới.
3. Nếu nối ngay bằng code hiện tại, gắn gói Output này cùng bộ ảnh DIV2K vào Kaggle.
4. Dùng [Notebook24 chuẩn](../../lesson_24_msrresnet_baseline_kaggle.ipynb), không dùng bản phiên01 có chốt chỉ fresh.
5. Trong mục1 đặt RESUME_FROM tới last.pt của gói này hoặc ZIP Lesson24 này, không phải best.pt hay Input model cũ.
6. Chạy từ đầu phiên mới. Mục4 phải hiện đúng logical_run_id trên và đã hoàn tất47.445 update.
   pending=False nên mục6 bỏ qua validation đã hoàn tất, không chấm lại0 hoặc45k.
7. Mục7 RUN_LONG_TRAINING=True. Update tiếp47.446; validation tiếp50.000. Mục8xuất gói trước hết phiên.
8. Tiếp tục recipe hiện có tới1M rồi mới xét refinement/cải tiến/SRGAN. Không lấy phiên đầu làm cớ mở sweep mới.

[Last cần nối](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261119T191521Z_u0047445/payload/last.pt), SHA256 `b5f279a149a6f39c2a871dc4d406b506968f195fec6eabbe93eb2382b2cd0168`.
[Best inference](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261119T191521Z_u0047445/payload/best.pt), SHA256 `26cd73b8e12e0f71837ac91f1a9a16b0832dc2b1b3df90782bf54da6ce166bc7`.

## Giới hạn bằng chứng

- Đã kiểm gói, tensor, counters, metricCSV và các preview được nêu. Chưa thử thực thi resume trong phiên mới.
- Không có notebook thực thi đầy đủ trong ZIP. Mã model/scheduler khớp, nhưng phần code training thực tế chỉ được nhận diện bằng metadata revision.
- ID dữ liệu được khai báo theo gói đã xác minh trước. Theo yêu cầu, Notebook24 không hash lại800 ảnh trên Kaggle.
- Không có trace từng sample hoặc profiler. Không suy từ config thành chứng minh mọi phép tính hoặc mức sử dụngGPU.
- throughput checkpoint: n/a, read-only investigation. Không thay đổi notebook hoặc chạy thêm model trong lượt rà soát.
