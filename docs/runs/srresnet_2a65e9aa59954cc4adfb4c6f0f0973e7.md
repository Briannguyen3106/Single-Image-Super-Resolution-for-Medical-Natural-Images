# Lượt baseline Modified SRResNet2a65e9aa

Cập nhật21/11/2026. Lượt `2a65e9aa59954cc4adfb4c6f0f0973e7` đang train theo recipe đã chốt,
B16F64 noBN×4, T4 FP32,750/50, batch16 LR32/HR128, L1 mean, Adam và cosine4×250k, tổng1Mupdate.
[Recipe](../decisions/2026-11-16-srresnet-baseline-rebuild.md).

## Trạng thái mới nhất

Last935.000update, pending_validation=True; đã hoàn tất93,5%recipe. BestPSNR ở750.000.
Mean50ảnh tại best làPSNR28,362180dB/SSIM0,819188/LPIPS0,256974.
Chấm pending935.000 trước rồi học935.001. Còn65.000update để đủ1M và validation cuối.

| Phiên | Mốc đã lưu | Best tới phiên | Xác minh |
| --- | --- | --- | --- |
| [01](srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session01.md) |47.445, pending=False |45.000 |32đối chiếu state/CSV |
| [02](srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session02.md) |515.000, pending=True |490.000 |32đối chiếu chuẩn+20đối chiếu nối/nguồn/counter |
| [03](srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session03.md) |935.000, pending=True |750.000 |32đối chiếu chuẩn+20đối chiếu nối/nguồn/counter |

Phiên03 nối đúng hash last phiên02, đã hoàn tất pending515k trước khi học tiếp.
History187mốc0..930k gồm84validation mới.413artifact metric/preview/audit cũ giữ nguyên hash.
Reader/execution snapshot khớp notebook bàn giao. Assistant chỉ kiểm outputCPU, không chạy model/cell/training.

## Checkpoint và gói hiện tại

- [ZIP Output phiên03](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/archives/36a8c4b8fc6bbde8940225be28294797e6af972e8d81c33f571822e50cab3b07.zip), SHA `36a8c4b8fc6bbde8940225be28294797e6af972e8d81c33f571822e50cab3b07`.
- [Last resume](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/payload/last.pt), SHA `5b56b3850015fe0c0c8a213be6b6ece8cc7be43345895c96585e9000c452fe47`.
- [Best inference](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/payload/best.pt), SHA `f95d29937b3eb2d7821a5166f1bd341fe955a78aad2a514c1e6fc6bcc6effbfd`.
- [Receipt](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/intake.json), [audit](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/audit.json), [continuity](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/continuity_audit.json).
- [Đường học](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T042550Z_u0935000/learning_curves.png). Chi tiết chất lượng/preview nằm trong báo cáo phiên03.

## Hiệu năng đã quan sát

Phiên01 ghi1,26update/s và89,02%wall chờ batch. Phiên02 ghi12,64update/s và0,473%wall chờ batch.
Phiên03 ghi11,27update/s và0,643%wall chờ batch; không có lỗi/bỏ ghi cache.
Đây là các phiên thực tế khác vùng update và điều kiện, chưa là benchmarkA/B lặp lại.
BestPSNR750k tăng0,006819dB so best490k; chưa đủ1M hoặc nhiều seed để kết luận điểm tối ưu.

## Tiếp tục

Gắn Output phiên03 cùng bộ ảnh vào [Notebook24 chuẩn](../../lesson_24_msrresnet_baseline_kaggle.ipynb).
RESUME_FROM='auto' chọn khi chỉ có một nguồn; có nhiều bản thì chỉ định last.pt/ZIP phiên03.
Giữ EXPECTED_RUN_ID. Mục4 phải hiện935.000/pending=True. Mục6 chấm935k; mục7 học935.001.
Giữ RUN_LONG_TRAINING=True; notebook tự dừng khi đủ1M và hoàn tất validation cuối, rồi xuất gói ở mục8.
Còn65kupdate, ước1,5–2giờ dựa phiên03; ngân sách tối đa phiên10,5giờ giữ nguyên.
Không dùng bản session01_fresh để nối. Đủ1M rồi tổng kết baseline trước khi quyết định bước sau.
[Cách vận hành](../experiments/lesson24-msrresnet-baseline.md), [quy ước tiếp nhận](../OUTPUTS.md).
