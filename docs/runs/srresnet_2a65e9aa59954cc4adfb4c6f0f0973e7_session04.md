# Phiên04 và tổng kết baseline Modified SRResNet1M

Ngày22/11/2026. Recipe baseline đã hoàn tất đúng1.000.000update và validation cuối,
pending_validation=False. Best theo primary meanPSNR là995.000update.
Dừng training lượt này và giữ best995k làm mốc so sánh theo tiêu chí đã chốt.
Chưa mở refinement, cải tiến hoặc recipe SRGAN mới.

## Tiếp nhận và chuỗi nối

- Nguồn `F:/Downloads/lesson24_2a65e9aa_u1000000_3bf64303.zip`,175.083.386byte,820file.
- [ZIP nguyên gốc](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/archives/33c34efe853181eac85ff55038baf097c72456f20b7d467ce1d4a264b9cb9b54.zip), SHA256 `33c34efe853181eac85ff55038baf097c72456f20b7d467ce1d4a264b9cb9b54`.
- Giữ nguyên file Downloads. CRC, đường dẫn an toàn, hash bản sao và last so manifest đều đạt.
- Logical run `2a65e9aa59954cc4adfb4c6f0f0973e7`, session `20261121T200233Z_u1000000` theoUTC.
- [Receipt](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/intake.json), [audit32mục](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/audit.json),
  [đối chiếu nối/tổng kết21mục](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/continuity_audit.json), [payload](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload).

32đối chiếu chuẩn và21đối chiếu bổ sung đều đạt. Chỉ đọc metadata/CSV/tensorCPU và preview,
không khởi tạo model, chạy cell, forward/backward, training hoặc benchmark.

- Resume chain gồm47.445→515.000→935.000, mốc cuối khớp SHA last phiên03
  `5b56b3850015fe0c0c8a213be6b6ece8cc7be43345895c96585e9000c452fe47`.
- Phiên04 chấm pending935k trước, học thêm65.000update, commit14validation từ935k tới1M.
- History201mốc0,5k,...1M, mỗiCSV đúng50ID và mean tính lại khớpJSON.
 187record cũ cùng749artifact metric/preview/audit được giữ nguyên. Có603preview,42preview mới.
- Model74tensor/1.517.571tham số FP32 hữu hạn, không bufferBN;74state Adam cùng1M,
  moment hữu hạn/đúng shape. Scheduler1M, LR1e-7, đủ Python/NumPy/Torch/CUDA RNG và cursor16.000.000.
- Loss counters reset0 sau validation cuối. STATE/bundle_manifest/status/history khớp, không còn pending.
- CONFIG/split750/50/catalog, source reader/execution/model/scheduler và execution policy khớp bản bàn giao.
  Vẫn B16F64 noBN×4, FP32, batch16 LR32/HR128, L1 mean, Adam/cosine4×250k đã chốt.
- Storage nguồn225CPU/148cuda:0; runtime Tesla T4/Torch2.11.0+cu130 và package như phiên trước.
- `G_cycle_1000000.pt` là inference checkpoint, model khớp last1M. Milestone các chu kỳ trước
  tiếp tục nằm trong các gói phiên đã giữ, không bị xóa.

## Checkpoint được giữ

| Vai trò | Mốc | Trạng thái |
| --- | --- | --- |
| Mốc baseline theo maxPSNR |best995.000 |inference, không có Adam để nối |
| Trạng thái kết thúc recipe |last1.000.000 |đủ model/Adam/scheduler/RNG/history, pending=False |
| Inference ở cuối chu kỳ4 |G_cycle_1000000.pt |cùng model với last1M |

[Best995k](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/best.pt), SHA256 `be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664`.
[Last1M](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/last.pt), SHA256 `4288499f6cbaf19b538588e215de26863b52092e472d6ab1c12459fe6fc932ea`.

Lựa chọn995k tuân theo tiêu chí meanPSNR đã chốt, không đổi sang tiêu chí khác sau khi xem kết quả.
Last được giữ để truy vết đầy đủ trạng thái kết thúc; recipe này không còn bước cần train hoặc validation.

## Chất lượng trên50ảnh nội bộ

| Mốc | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Bicubic cùng lượt |26,309612 |0,750021 |0,391135 |
| Best45k |28,132393 |0,811489 |0,270936 |
| Best490k |28,355361 |0,818888 |0,258010 |
| Best750k |28,362180 |0,819188 |0,256974 |
| Best995k |28,364258 |0,819229 |0,256957 |
| Last1M, đã chấm |28,363080 |0,819245 |0,256672 |

Best995k cao hơn Bicubic2,054646dB PSNR, SSIM tăng0,069209 vàLPIPS giảm0,134178.
So750k chỉ tăng0,002078dB PSNR. So last1M, chênhPSNR0,001179dB;
last1M cóSSIM/LPIPS nhỉnh hơn nhưng tiêu chí chọn vẫn làPSNR.
LowestLPIPS toàn history là835k,0,253363, không thay best theoPSNR.

So750k trên từng ảnh,40/50ảnh tăngPSNR,10/50ảnh giảm; median tăng0,005977dB,
range thay đổi từ-0,129351 tới+0,210383dB. Mean tăng rất nhỏ không có nghĩa mọi ảnh cùng được cải thiện.

MaxPSNR bốn chu kỳ là28,323642/28,355361/28,362180/28,364258 tại240k/490k/750k/995k.
Lợi ích chu kỳ sau nhỏ dần trong lượt seed0 này. Đây là căn cứ giữ điểm dừng1M đã chốt;
chưa chứng minh tối ưu toàn cục của kiến trúc/cấu hình, chưa có nhiều seed hoặc đánh giá100ảnh official.

![Đường học hoàn chỉnh](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/learning_curves.png)

Trục metric phóng vùng cuối để thấy thay đổi nhỏ; nét đứt là restart250k/500k/750k.
Đã xem trực tiếp ba preview995k [0007](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/previews/update_0995000_2ee988c9/0007.png),
[0518](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/previews/update_0995000_2ee988c9/0518.png), [0575](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/previews/update_0995000_2ee988c9/0575.png).
Biên cửa xe/lông rõ hơn Bicubic, texture vỏ cây/lông vẫn mịn hơnHR.
Ba crop không xác nhận chất lượng toàn ứng dụng hoặc mức khác biệt rõ rệt so750k.

## Chi phí chạy đã ghi nhận

| Phiên | Update mới | Wall tới last | Update/giây | Chờ batch/wall |
| --- | ---: | ---: | ---: | ---: |
|01 |47.445 |37.621,67s |1,2611 |89,02% |
|02 |467.555 |36.992,15s |12,6393 |0,473% |
|03 |420.000 |37.283,13s |11,2651 |0,643% |
|04 |65.000 |5.541,74s |11,7292 |2,386% |

Phiên04 mất khoảng1giờ32phút22giây. Tổng wall bốn phiên117.438,68s, khoảng32giờ37phút19giây.
Tổng khối học71.277,51s, chờ batch34.036,92s, validation11.551,64s.
Đây là tổng counter từ setup tới last mỗi phiên; khối học gồm host overhead và truyền tensor,
không là GPUactive thuần. Không tính thời gian tải lên/tải xuống hoặc phiên bị bỏ ngoài các gói này.

Reader phiên04 ghi1.504giải mã/ghi cache cho2.080.000lượt đọc ảnh từ batch đã học,
không có cache_errors/cache_write_skips. Chờ132,22s trong phiên ngắn nên tỷ lệ cao hơn phiên02/03;
cache tạm được tạo lại khi đổi phiên. Không có profiler để phân rã chính xác các tác động.
Các phiên khác vùng update và điều kiện; không coi so sánh này là benchmarkA/B lặp lại.

## Kết luận và bước sau

Baseline train/validation theo recipe1M đã đóng, không cần phiên05 cho lượt này.
Giữ best995k làm đối chứng và last1M làm trạng thái kết thúc. Không thay notebook hoặc kéo scheduler vượt1M.
Bằng chứng hiện có là một seed và50ảnh dùng để theo dõi/chọn checkpoint, không là test độc lập.
Chất lượng vẫn còn hạn chế về texture; hoàn tất training baseline chưa đồng nghĩa hoàn tất K1–K7.

Bước tiếp là thống nhất cải tiến SRResNet hoặc hướng SRGAN tiếp theo, với giả thuyết, mốc baseline,
protocol, ngân sách và điều kiện chọn/dừng rõ. Chưa soạn notebook/thí nghiệm mới trong lượt nhận kết quả này.

Công cụ audit từng báo mốc1.005.000 sau khi recipe đã xong. Đã đưa tổngupdate vào hàm lịch,
báo next_validation=None/recipe_complete=True và kiểm7caseCPU, gồm cả1M còn pending và1M đã chấm.
[Đối chiếu lỗi báo trạng thái](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/terminal_audit_fix.json). Notebook và checkpoint không thay đổi.
