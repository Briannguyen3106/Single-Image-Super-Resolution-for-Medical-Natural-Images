# MSRGAN phiên 03: last260k, best vẫn145k

Ngày 24/11/2026. Đã nhận và kiểm tra gói phiên3 người dùng cung cấp.
Checkpoint đã train đến260.000; validation đã commit đến255.000. Mốc260k đang pending.
Best145k được giữ đúng tiêu chí min meanLPIPS; chưa thấy lỗi resume, đứng weights hoặc lưu best.
Quan sát hiện tại phù hợp với chất lượng validation chững và dao động; chưa đủ kết luận nguyên nhân là overfit hay GAN collapse.

## Tiếp nhận và bằng chứng

- Nguồn `F:/Downloads/lesson25_d9b48f45_u0260000_22327e8a.zip`, 263.888.629byte, 236thành viên ZIP.
- SHA256ZIP `b409aa337c10de7e16fe0f6ec368453e846f147da192be7cb0ddba32ec75a32f`.
- [Bản ZIP nguyên gốc](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/archives/b409aa337c10de7e16fe0f6ec368453e846f147da192be7cb0ddba32ec75a32f.zip).
- Logical run `d9b48f45ab3d4f64a938b5694b42e2f6`; session `20261124T031821Z_u0260000` theoUTC.
- [Receipt](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261124T031821Z_u0260000/intake.json), [audit](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261124T031821Z_u0260000/audit.json), [payload](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261124T031821Z_u0260000/payload).

Đã sao chép nguyên gói, kiểm hash bản sao, CRC và đường dẫn giải nén; giữ nguyên nguồn Downloads và hai phiên cũ.
Audit29/29mục đạt bằng đọc metadata/tensor/CSV trênCPU. Không chạy cell, model, training, validation mới hoặc benchmark.

## Nối phiên và trạng thái thực tế

Phiên3 nạp đúng last169957 của [phiên2](srgan_d9b48f45ab3d4f64a938b5694b42e2f6_session02.md), SHA
`d5b5750268e294c88199e8b6c008d85fa2794f223634909cd28e97e22b0a5d2f`.
Học thêm90.043update, thêm18validation170k..255k; giữ nguyên34record history và138artifact metric/preview/audit cũ.
Tổng52validation0,5k,...255k, mỗiCSV đủ50ID và mean tính lại khớp history; có156preview.

- CONFIG, split750/50, catalog, pretrain và9snapshot cell ngữ nghĩa khớp notebook bàn giao.
- G/D/best và Adam moments hữu hạn; mọi parameter Adam và hai scheduler ở260k.
- LR cảG/D là1,25e-5, đúng các lần giảm50k/100k/200k. Lần giảm kế tiếp300k xuống6,25e-6.
- Cursor4.160.000 đúng260.000×16; loss tail5.000update sau255k được lưu để xử lý validationpending260k.
- [So tensor cuối phiên2/3](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261124T031821Z_u0260000/parameter_change_check.json): G74/74tensor và D60/60tensor thay đổi; D gồm cảbuffer.
- RelativeL2change G0,093216/D0,139027 chỉ xác nhận tensor thay đổi, không là thước đo chất lượng.

| Vai trò | Mốc | SHA256 |
| --- | ---: | --- |
| Inference, best meanLPIPS |145.000 |`3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33` |
| Resume đầy đủ G/D/Adam/scheduler/RNG, pending=True |260.000 |`a4bf54e08c48ed33bddc38d837e2bcd8a151cfdc8c9fc75b9bafa9c3ae9e14cd` |

Filebest trùng SHA phiên2, khớp weights và metric best nhúng trong last. Web vẫn dùng đúng145k, không cần thay cùng một file.
Nếu nối, dùng [last260k](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261124T031821Z_u0260000/payload/last.pt), để notebook chấm pending260k trước khi học thêm.
Không dùng best145k inference làm checkpoint resume. Chưa thực thi thử resume.

## Chất lượng và nhận định

| Mốc | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | LPIPS so145k |
| --- | ---: | ---: | ---: | ---: |
|145k, best toàn lượt |26,028791 |0,743978 |0,131102 |Mốc |
|170k, tốt nhất riêng phiên3 |25,939996 |0,742202 |0,131582 |Kém0,366% |
|200k |25,922698 |0,741664 |0,135843 |Kém3,616% |
|245k |26,017510 |0,743063 |0,131708 |Kém0,462% |
|255k, cuối đã chấm |25,878113 |0,741124 |0,132931 |Kém1,395% |
|260k |Chưa chấm |Chưa chấm |Chưa chấm |Pending |

[Số liệu chẩn đoán](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261124T031821Z_u0260000/training_diagnosis.json),
[đồ thị LPIPS](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261124T031821Z_u0260000/lpips_progress.png).
Đã có22lần validation liên tiếp150k..255k không vượt best145k, tương ứng110kupdate đã được đánh giá.
LPIPS có lúc gần mức145k rồi tăng lại, chưa thấy xu hướng cải thiện bền vững trong phiên3.
245k có25ảnh tốt hơn/25ảnh kém hơn145k;255k có19ảnh tốt hơn/31ảnh kém hơn.
Chênh lệch mean nhỏ không chứng minh hai model tương đương hoặc khác biệt có ý nghĩa thống kê.

Loss tổngG trên18khoảng mới dao động1,012764..1,023178; thấp hơn không đồng nghĩa LPIPS tốt hơn.
G vàD cùng thay đổi trong GAN nên không kỳ vọng chất lượng validation luôn tăng theo update.
Không có trace riêng từng lossG/D hay gradient trong gói; không thể xác định cân bằng G/D hoặc khẳng định nguyên nhân plateau.
Best là kỷ lục validation đã quan sát, last là trạng thái mới nhất. Best ở trước điểm kết thúc không tự là lỗi.

Đã xem [các crop145k/245k/255k/HR cạnh nhau](../../outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261124T031821Z_u0260000/preview_comparison_145k_245k_255k.png).
Ba crop0007vỏ cây,0518cửa xe,0575lông vẫn tạo ảnh có cấu trúc; chưa thấy cải thiện rõ qua các mốc này.
Hạt/biên cửa xe và texture vỏ cây/lông vẫn khácHR; không dùng ba crop để kết luận toàn dataset không có collapse.
Montage chỉ cắt đúng panel ảnh đã lưu, cùng vị trí/kích thước; không suy luận lại model hoặc dùng ảnh sinh.
Ba preview không có khuôn mặt; LPIPS trung bình50ảnh không trực tiếp nghiệm thu ngũ quan/biểu cảm0860.
Train đến400k không bảo đảm sửa được lỗi khuôn mặt đã báo. Việc đó cần tiêu chí và đối chiếu riêng trước khi chọn hướng tiếp theo.

## Ngân sách và đề xuất cho người dùng

Recipe400k đã được [đồng ý trước](../decisions/2026-11-22-lesson25-msrgan.md); phiên3 chưa hoàn tất recipe.
Khuyến nghị không reset hoặc đổi loss/LR chỉ vì best chưa đổi. Giữ145k làm mốc và giữ đầy đủ last260k.
Nếu ngân sách khoảng16giờT4 còn chấp nhận được, có thể hoàn tất recipe hiện tại một lần, gồm lần giảmLR300k và dừng400k.
Mục đích là kiểm tra giai đoạnLR cuối có vượt145k không; không hứa400k tốt hơn và không tự kéo dài sau400k nếu không đạt.
Nếu muốn tiết kiệmGPU, dừng lượt hiện tại và dùng145k cũng hợp lý vì đã có110kupdate được đánh giá không lập best mới.
Chưa thay recipe/notebook, chưa mở thí nghiệm mới, chưa có quyết định của người dùng về ngân sách còn lại.

Ước tính còn140.000update và29validation kể cảpending260k: khoảng15,96giờ theo counter training và median validation phiên3;
ước tính theo toàn wall phiên3 là16,06giờ. Đây là ngoại suy, không phải benchmark hay cam kết thời gian.
RuntimeT4, Torch2.11.0+cu130; haiCUDAdevice hiển thị nhưng source dùngcuda:0, không coi là train haiGPU.
Wall phiên3 37.194,94giây≈10giờ19phút55giây; trainingcounter35.971,96giây, chờbatch90,46giây, cache_errors0.

Nguồn lịch tham chiếu: [BasicSR MSRGAN config](https://github.com/XPixelGroup/BasicSR/blob/master/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml).
Config upstream hiện có cùng lịch50k/100k/200k/300k, total400k; không coi project là tái lập đầy đủ vì split/EMA và lựa chọn khác đã ghi riêng.

## Giới hạn xác minh

Đây là kiểm tra output đã có, không là phép đánh giá model mới. Cùng50ảnh dùng chọn checkpoint, chưa là test độc lập/100ảnh official.
Snapshot nguồn không là notebook đã thực thi; không chứng minh mọi thao tác setup ngoài snapshot hoặc mọi bước trung gian đều không lỗi.
Finite state, weights thay đổi và history nhất quán chưa chứng minh hội tụ/chất lượng mọi ảnh; K3/K4 và model cuối vẫn còn mở.
Git local chưa stage/commit được vì `.git/index.lock` bị từ chối quyền ghi; giữ nguyên quyền và các sửa đổi khác, không push.
