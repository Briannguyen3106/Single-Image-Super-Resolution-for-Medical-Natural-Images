# MSRGAN phiên 02 và best145k dùng trong web

Ngày 23/11/2026. Đã nhận gói phiên 2 do người dùng cung cấp và cập nhật web sang best145k.
Last169.957update, pending_validation=False. History đã commit đến165k. Recipe400k chưa hoàn tất.

## Tiếp nhận và chuỗi resume

- Nguồn `F:/Downloads/lesson25_d9b48f45_u0169957_27ad327a.zip`, 243.642.685byte, 163file.
- SHA256ZIP `dc1e520f005c2d91c71014678c89ef70ea653792fba6eeb7658e43f7e8f9e5d8`.
- [Bản ZIP nguyên gốc](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/archives/dc1e520f005c2d91c71014678c89ef70ea653792fba6eeb7658e43f7e8f9e5d8.zip).
- Session `20261123T030650Z_u0169957` của cùng lượt `d9b48f45ab3d4f64a938b5694b42e2f6`.
- [Receipt](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/intake.json),
  [audit29mục](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/audit.json),
  [payload](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload).

29/29mục đạt. Đã kiểm CRC, đường dẫn ZIP, hash bản sao và hash last theo manifest.
Giữ nguyên nguồn Downloads, toàn bộ gói phiên1 và checkpoint75k.

Resume chain trỏ đúng SHA last85k phiên1
`2ca7f14da60b393b7ff79e5b9728ab38b021f04d39704d13293be3477d979894`.
Phiên2 bắt đầu ở85k/pending=True, chấm85k trước rồi học thêm84.957update.
Có17validation mới từ85k đến165k. Tổng34mốc0,5k,...165k, mỗiCSV đủ50ID và mean tính lại khớp history.
17record cũ và70artifact metric/preview/audit phiên1 giữ nguyên hash. Tổng102preview.

CONFIG, split750/50, catalog, G/D/best hữu hạn, shapeG, Adam moment/step và RNG đều đạt.
HaiAdam/scheduler cùng169.957, LR2,5e-5 đúng hai lần giảm50k và100k.
Cursor2.719.312 đúng169.957×16. Loss tail4.957update sau validation165k được giữ nguyên.

Snapshot nguồn lưu trong gói vẫn khớp bản bàn giao. Source_setup lưu default RESUME_FROM=None,
trong khi resume chain ghi nguồn last85k đã nạp. Vì vậy snapshot không chứng minh mọi thao tác setup thực tế.
Gói không chứa notebook có output. Chuỗi nối được đối chiếu bằng hash/state/history, không thực thi thử resume.

## Checkpoint hiện tại

| Vai trò | Mốc | SHA256 |
| --- | ---: | --- |
| Inference trên web, best meanLPIPS |145.000 |`3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33` |
| Resume với đầy đủ G/D/Adam/scheduler/RNG |169.957 |`d5b5750268e294c88199e8b6c008d85fa2794f223634909cd28e97e22b0a5d2f` |

[Best145k](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/best.pt)
khớp weights và metric best nhúng trong last. Tiêu chí vẫn là min meanLPIPS đã chốt.
[Last169957](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/last.pt)
không còn pending. Nếu nối phiên3, dùng last này, validation kế tiếp170k sau43update.
Còn230.043update trong recipe400k. Không dùng best145k để nối.

## Kết quả trên50ảnh validation nội bộ

| Mốc | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| SRResNet995k, Gkhởi tạo |28,364258 |0,819229 |0,256957 |
| Best75k của phiên1 |26,040439 |0,744325 |0,134665 |
| Best145k sau phiên2 |26,028791 |0,743978 |0,131102 |
| Validation165k, cuối đã commit |25,860790 |0,741990 |0,133741 |
| Last169957 |Chưa chấm |Chưa chấm |Chưa chấm |

So best75k, LPIPS giảm0,003563 tương đương2,65%; PSNR giảm0,011648dB vàSSIM giảm0,000348.
40/50ảnh cải thiện LPIPS,10ảnh kém đi. Cải thiện mean không có nghĩa mọi ảnh đều tốt hơn.
145k có LPIPS tốt nhất trong các mốc đã chấm. Metric vẫn dao động, chưa chứng minh hội tụ hoặc model cuối.
Đây là tập nội bộ dùng chọn checkpoint, chưa phải100ảnh official hoặc test độc lập.

Đã xem3preview145k:
[vỏ cây0007](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/previews/update_0145000_f3b5c25b/0007.png),
[cửa xe0518](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/previews/update_0145000_f3b5c25b/0518.png),
[lông0575](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/previews/update_0145000_f3b5c25b/0575.png).
Texture và lông rõ hơn Bicubic nhưng nét, hạt và texture vẫn khácHR. Chưa chốt mức artifact chấp nhận được.

## Vận hành và kiểm web

Runtime ghiTeslaT4, Torch2.11.0+cu130, cuda:0 với2device hiển thị. Không coi là train haiGPU.
Wall phiên2 là37.620,28s, khoảng10giờ27phút. Counter training36.420,66s, chờbatch96,53s, cache_errors0.
Tổng wall hai phiên74.919,26s, khoảng20giờ48phút39giây. Đây là counter host, khôngGPUactive thuần.

Đã thay đường dẫn/hash/step trong web sang best145k, cập nhật nhãn phiên2 và lấy mốc trên thẻ kết quả từ metadata job.
Giữ checkbox, ghép HR, hàng ngang và thứ tự LR, kết quả model, HR.

Đã thực sự chạy trên RTX2050 với checkpoint mới:

- Nạp strict, FP32 và suy luận hữu hạn. Full/tile101×109LR lệch tối đa4,05311584e-6 float và1mứcuint8.
- Ảnh mẫu192×128 xuất RGBPNG768×512. Job thật ghi đúng checkpoint145k vàSHA256.
- 11test backend đạt, gồm7tổ hợp phương pháp, HR của cặp ảnh thật và jobSRGAN tile263×251LR xuất1004×1052.
- [Bằng chứng inference](../../outputs/local_web_validation/srgan145k/verification.json),
  [log test](../../outputs/local_web_validation/srgan145k/test_results.txt),
  [tổng kết test](../../outputs/local_web_validation/srgan145k/test_summary.json).

Không chạy cell notebook, training, benchmark hoặc chấm lại toàn validation.
Chưa xác nhận HTTP/trình duyệt mới trong phiên công cụ có giới hạn socket đã ghi nhận.
Người dùng cần dừng web cũ, mở lại launcher để nạp145k, rồi tải lại trang. Refresh riêng trang không thay model đã nằm trong RAM.

Git local chưa stage/commit được vì `.git/index.lock` bị từ chối quyền ghi. Không thay quyền hoặc push.
