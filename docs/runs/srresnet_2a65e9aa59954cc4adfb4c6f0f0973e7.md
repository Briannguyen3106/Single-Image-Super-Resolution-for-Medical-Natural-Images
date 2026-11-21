# Lượt baseline Modified SRResNet2a65e9aa

Cập nhật21/11/2026. Lượt `2a65e9aa59954cc4adfb4c6f0f0973e7` đang train theo recipe đã chốt,
B16F64 noBN×4, T4 FP32,750/50, batch16 LR32/HR128, L1 mean, Adam và cosine4×250k, tổng1Mupdate.
[Recipe](../decisions/2026-11-16-srresnet-baseline-rebuild.md).

## Trạng thái mới nhất

Last515.000update, pending_validation=True; đã hoàn tất51,5%recipe. BestPSNR ở490.000.
Mean50ảnh tại best làPSNR28,355361dB/SSIM0,818888/LPIPS0,258010.
Chấm pending515.000 trước, rồi học515.001. Còn485.000update tới mục tiêu1M.

| Phiên | Mốc đã lưu | Best tới phiên | Xác minh |
| --- | --- | --- | --- |
| [01](srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session01.md) |47.445, pending=False |45.000 |32đối chiếu state/CSV |
| [02](srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session02.md) |515.000, pending=True |490.000 |32đối chiếu chuẩn+20đối chiếu nối/nguồn/counter |

Phiên02 nối đúng hash last phiên01. History giữ103mốc0..510k, gồm93validation mới; không đếm trùng10mốc cũ.
Reader/execution snapshot khớp notebook bàn giao. Không có model/cell/training mới do assistant thực thi.

## Checkpoint và gói hiện tại

- [ZIP Output phiên02](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/archives/c863d50e1a2da805c59e39d94919cc9968aa53c664d3ee200a20be7a1b42ef8a.zip), SHA `c863d50e1a2da805c59e39d94919cc9968aa53c664d3ee200a20be7a1b42ef8a`.
- [Last resume](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/payload/last.pt), SHA `01e3f3c46d6ad72caa29829f5ca8c6b47097685f4de98da5fdd823818ce1b63a`.
- [Best inference](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/payload/best.pt), SHA `3753bf35f45004d4b667d8e110df82917d3534abc6c9dcde2486c8d0962b0e7d`.
- [Receipt](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/intake.json), [audit](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/audit.json), [continuity](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/continuity_audit.json).
- [Đường học](../../outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261120T100926Z_u0515000/learning_curves.png). Chi tiết chất lượng/preview nằm trong báo cáo phiên02.

## Hiệu năng đã quan sát

Phiên01 ghi1,26update/s và89,02%wall chờ batch. Phiên02 ghi12,64update/s và0,473%wall chờ batch.
Đây là hai phiên thực tế khác vùng update và số validation, chưa là benchmarkA/B lặp lại.
Phiên02 không có lỗi/bỏ ghi cache;1.501giải mã cho14.961.760lượt đọc ảnh từ batch đã học.

## Tiếp tục

Gắn Output phiên02 cùng bộ ảnh vào [Notebook24 chuẩn](../../lesson_24_msrresnet_baseline_kaggle.ipynb).
RESUME_FROM='auto' chọn khi chỉ có một nguồn; có nhiều bản thì chỉ định last.pt/ZIP phiên02.
Giữ EXPECTED_RUN_ID hiện tại. Mục4 phải hiện515.000/pending=True. Mục6 chấm515k; mục7 học tiếp515.001.
Không dùng bản session01_fresh để nối. Ngân sách phiên10,5giờ, giữ recipe tới1M rồi mới xét bước sau.
[Cách vận hành](../experiments/lesson24-msrresnet-baseline.md), [quy ước tiếp nhận](../OUTPUTS.md).
