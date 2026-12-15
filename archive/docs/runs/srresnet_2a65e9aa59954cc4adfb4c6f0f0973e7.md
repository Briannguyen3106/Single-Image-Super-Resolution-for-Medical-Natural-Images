# Baseline Modified SRResNet2a65e9aa đã hoàn tất

Cập nhật22/11/2026. Lượt `2a65e9aa59954cc4adfb4c6f0f0973e7` đã hoàn tất đúng recipe
B16F64 noBN×4, T4 FP32,750/50, batch16 LR32/HR128, L1 mean, Adam/cosine4×250k, tổng1Mupdate.
[Recipe](../decisions/2026-11-16-srresnet-baseline-rebuild.md), [tổng kết](srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session04.md).

## Kết quả cuối

Last1.000.000update, pending_validation=False, validation cuối đã commit. Không còn bước train/validation cần nối.
Best theo meanPSNR là995.000, trên50ảnh nội bộ đạtPSNR28,364258dB/SSIM0,819229/LPIPS0,256957.
Last1M đạt28,363080/0,819245/0,256672. Giữ tiêu chíPSNR và dùng best995k làm mốc so sánh baseline.

| Phiên | Mốc đã lưu | Best tới phiên | Xác minh |
| --- | --- | --- | --- |
| [01](srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session01.md) |47.445, pending=False |45.000 |32đối chiếu |
| [02](srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session02.md) |515.000, pending=True |490.000 |32+20đối chiếu |
| [03](srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session03.md) |935.000, pending=True |750.000 |32+20đối chiếu |
| [04](srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session04.md) |1.000.000, pending=False |995.000 |32+21đối chiếu |

Chuỗi resume đúng hash47.445→515.000→935.000. History201mốc0..1M, mỗiCSV đúng50ID và mean khớp.
Phiên04 có14validation mới,749artifact cũ giữ nguyên. Source reader/execution khớp notebook bàn giao.
Assistant chỉ kiểm outputCPU/ảnh, không chạy model/cell/training hoặc benchmark.

## Gói và checkpoint cuối

- [ZIP Output phiên04](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/archives/33c34efe853181eac85ff55038baf097c72456f20b7d467ce1d4a264b9cb9b54.zip), SHA `33c34efe853181eac85ff55038baf097c72456f20b7d467ce1d4a264b9cb9b54`.
- [Best995k inference](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/best.pt), SHA `be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664`.
- [Last1M đủ state](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/last.pt), SHA `4288499f6cbaf19b538588e215de26863b52092e472d6ab1c12459fe6fc932ea`.
- [Receipt](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/intake.json), [audit](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/audit.json), [continuity/tổng kết](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/continuity_audit.json).
- [Đường học đầy đủ](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/learning_curves.png). Gói gốc bốn phiên đều được giữ riêng.

## Nhận định

Best995k hơn Bicubic2,054646dB PSNR; so best750k chỉ tăng0,002078dB.
MaxPSNR bốn chu kỳ tăng nhỏ dần, phù hợp dừng ở1M đã chốt; chưa là bằng chứng tối ưu toàn cục.
Một seed/50ảnh theo dõi chưa thay cho test độc lập hoặc chất lượng toàn ứng dụng.
Preview995k sắc hơn Bicubic nhưng texture vẫn mịn hơnHR.

Tổng wall bốn phiên khoảng32giờ37phút; phiên04 khoảng1giờ32phút.
Tốc độ wall01/02/03/04 là1,26/12,64/11,27/11,73update/s. Sau sửa reader, chờ batch các phiên02–04
là0,473%/0,643%/2,386%; không có lỗi/bỏ ghi cache. Đây là các phiên thực tế, không là benchmarkA/B lặp.

## Tiếp tục

Dừng training lượt baseline này. Dùng best995k làm đối chứng, giữ last1M để truy vết đầy đủ.
Chọn cải tiến SRResNet hoặc hướng SRGAN tiếp theo cần giả thuyết, protocol/ngân sách và điều kiện kết thúc rõ.
Chưa soạn notebook hoặc mở thí nghiệm mới. [Quy ước output](../OUTPUTS.md).
