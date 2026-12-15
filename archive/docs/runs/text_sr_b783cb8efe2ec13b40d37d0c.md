# Fine-tune chữ từ SRGAN145k: hoàn tất 20.000 update

Tiếp nhận ngày 11/12/2026. Người dùng chạy notebook trên Kaggle, assistant kiểm gói và ảnh đã lưu trên CPU.
Không chạy lại model, training, benchmark hoặc thay model web trong lượt tiếp nhận.

## Kết luận để sử dụng

Lượt fine-tune hoàn tất đúng cấu hình; **best và last cùng mốc 20.000**, validation cuối đã commit.
**Người dùng đã loại bản fine-tune20k khỏi phương án sử dụng ngày11/12/2026.** Không đưa vào web, gói mới hoặc dùng để train tiếp. Gói gốc và audit được giữ làm lịch sử; baseline vẫn là SRGAN best145k.

Objective chữ trên validation cố định giảm **25,17%**, lỗi pixel và gradient đều giảm.
Các preview chữ đã lưu bớt vân/nét giả; một số nét ký tự vẫn chưa được khôi phục đầy đủ.
Hai crop ảnh tự nhiên đã xem mất texture rõ so với SRGAN145k, dù PSNR/L1 tốt hơn.
Vì vậy chưa dùng checkpoint mới thay toàn bộ SRGAN145k cho ảnh tự nhiên dựa vào các điểm số này.
Đây là đánh giá trên các crop đã lưu, chưa chứng minh sửa được mọi chữ hoặc bìa sách người dùng đã phản ánh.

## Định danh và gói nhận

| Mục | Giá trị |
| --- | --- |
| logical_run_id | `b783cb8efe2ec13b40d37d0c` |
| Recipe | `text_sr_fidelity_finetune_v1` |
| G khởi tạo | SRGAN145k, SHA256 `3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33` |
| ZIP nguồn | `F:\Downloads\text_sr_b783cb8efe2ec13b40d37d0c_u0020000.zip` |
| Dung lượng ZIP |34.957.556 byte |
| SHA256 ZIP | `3e11d055c140ea5ebbe147e99e717b0bf776092d6016675780f9acf8894ebc36` |
| Tổng kết nguồn | `F:\Downloads\final_summary.txt`, nội dung là JSON hợp lệ |
| Trạng thái | completed, error=null, saved_step=20.000, pending_validation=false |
| Thời gian báo cáo |39,14 phút, gồm setup/validation/lưu; không phải thời gian GPU thuần hoặc benchmark inference |
| Thiết bị |Tesla T4, Torch2.11.0+cu130, CUDA13.0, NumPy2.1.3, Pillow13.0.0 |

Đường dẫn trong project:

```text
outputs/runs/text_sr/b783cb8efe2ec13b40d37d0c/
  archives/3e11d055c140ea5ebbe147e99e717b0bf776092d6016675780f9acf8894ebc36.zip
  sessions/intake_20261211T025707Z_3e11d055/
    final_summary_source.txt
    intake.json
    payload/
    analysis/
```

Session ID ở trên lấy theo thời điểm **tiếp nhận UTC**, không phải định danh/thời điểm phiên Kaggle.
Giữ nguyên hai file nguồn trong Downloads và bản ZIP gốc trong project.

## Cấu hình thực sự được lưu

- G Modified SRResNet noBN,16block/64feature, RGB×4; giữ kiến trúc BasicSR b638e0e.
- Chỉ fine-tune G, không có cập nhật D/VGG hoặc EMA trong lượt này.
- L1RGB +0,1×trung bình L1 gradient ngang/dọc; G forward AMPFP16, weights/loss/optimizer FP32.
- Batch32:24text/8DIV2K; LR32/HR128. Text chọn Bicubic/degraded50/50, không lật gương/xoay chữ.
- Adam betas0,9/0,99, LR1e-5→1e-6cosine, clipnorm1; tổng20.000 update thành công.
- Đã lọc3sampletrain/2samplevalidation trùngHR; dữ liệu train chữ37.386 cặp; DIV2K giữ750/50.
- 640.000 sample draw; AMP overflow skip=0. Đây là lượt lấy mẫu có lặp, không phải640.000 ảnh khác nhau.
- GradScaler cuối scale1.048.576, growth_tracker0; trạng thái được lưu trong last.
- Runtime/model source trong ZIP khớp chính xác hash bản notebook đã bàn giao.

Nguồn cấu hình, mục tiêu và quyết định giữ cấu hình:
[hướng cải thiện](../decisions/2026-12-11-text-sr-direction.md),
[notebook/cách chạy](../experiments/text-sr-finetune-kaggle.md).

## Validation và cách chọn best

Chấm21 mốc0–20.000, mỗi1.000 update:
512 crop từ512 ảnh nguồn HierText validation, chạy cả haiLRvariant, cộng50 centerpatchDIV2K128×128.
Mỗi mốc1.074 dòngCSV; tổng22.554 dòng. Không dùng test để chọn checkpoint.

Protocol: RGB float, clampSR[0,1], chưa lượng tử PNG8bit, không cropborder.
Objective = L1 +0,1gradientL1; textscore là trung bình hai LRvariant.
Best cần textscore thấp hơn và objectiveDIV2Kpatch không tăng quá5% so vớiG145k mốc0.
Mốc20.000 có textscore thấp nhất trong các mốc đủ điều kiện.

**Các số PSNR dưới đây là trên crop cố định, không so trực tiếp với bảng full-image50/100 ảnh của project.**

| Nhóm validation | Số mẫu | PSNR G145k | PSNR best20k | Tăng | Giảm L1 | Giảm gradientL1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text Bicubic |512 |24,4114dB |26,6166dB |2,2052dB |23,12% |23,94% |
| Text degraded nhẹ |512 |22,4159dB |24,4663dB |2,0504dB |26,51% |28,10% |
| DIV2K centerpatch |50 |25,3806dB |27,1750dB |1,7944dB |21,27% |24,03% |

- Textscore:0,049518277816787304→0,03705510009058344, giảm25,168843%.
- Objective từng nhóm giảm23,20%/26,63%/21,53% theo thứ tự bảng trên.
- Tất cả512/512 mẫu textBicubic,512/512 textdegraded và50/50 naturalpatch có objective thấp hơn mốc0.
- Điều này xác nhận cải thiện fidelity theo loss đã chọn; không phải số đo OCR hoặc bằng chứng mọi ký tự đều đúng.

![Đường validation](../../outputs/runs/text_sr/b783cb8efe2ec13b40d37d0c/sessions/intake_20261211T025707Z_3e11d055/analysis/training_curves.png)

## Nhận xét ảnh đã lưu

Các cột lần lượt là **LR nearest×4 | SRGAN145k | fine-tune20k | HR**.
Hàng trên là chữ, hàng dưới là ảnh tự nhiên, cùng input và HR trước/sau.

![Chữ và texture trước/sau](../../outputs/runs/text_sr/b783cb8efe2ec13b40d37d0c/sessions/intake_20261211T025707Z_3e11d055/analysis/comparison_text_texture.png)

Đã xem6 cặp preview trước–sau, tương ứng2 crop chữ ởhaiLRvariant và2 crop tự nhiên.
Biển chữ ở bản20k giảm các nét/vân giả dày của bản145k, đường biên mượt hơn;
chữ vẫn có chỗ gộp/thiếu nét và bảndegraded khó hơn bảnBicubic.
Hai crop tự nhiên bị mịn rõ: vỏ cây và các vân nấm/rêu mất nhiều chi tiết so vớiSRGAN145k/HR.
Guard L1/gradient trên ảnh tự nhiên không phát hiện được đầy đủ mất mát texture này.

[Toàn bộ6 so sánh đã lưu](../../outputs/runs/text_sr/b783cb8efe2ec13b40d37d0c/sessions/intake_20261211T025707Z_3e11d055/analysis/comparison_labeled.png).
Chưa chạy lại bìa sách Doraemon hoặc ảnh bất kỳ trên model mới trong lượt kiểm này.

## Checkpoint để tra cứu

Trong `payload/` của session đã nêu:

| File | Loại | SHA256 |
| --- | --- | --- |
| `best.pt` |G-only inference, step20.000 | `f8b3ca3bf00382801a3cf2e7dbf04089d278639e22f9b89628fad9b1d145d5c7` |
| `last.pt` |G/Adam/GradScaler/cursor/RNG/history/pending, step20.000 | `747aeb7da6adafbdd32d6d82e843a7bb018740d6356e42c852cefb7eb8cacdd9` |

Toàn bộ74 tensorG củabest có keys/shape giống G145k, float32/hữu hạn;74 tensor đều đã thay đổi saufine-tune.
Best20k vàlast20k có cùng giá trị weightsG; file không có cùnghash vì chứa metadata/state khác nhau.
74 Adam state có step20.000 và moment hữu hạn. Đã đọc checkpoint bằng `weights_only=True` trênCPU,
không dựng model/strict-load/forward nên chưa tuyên bố đã kiểm inference hay resume thực thi trên máy này.

## Phạm vi audit và giới hạn

- CRC toàn bộ182file, hash/kích thước181file khai báo trongmanifest đều đúng; path/thành viên an toàn.
- Summary.txt, bundle, last/best, config, history, trạng thái phiên và các sourcehash khớp nhau.
- Fingerprint G145k/HierText/DIV2Ksplit/inventory/exclusions khớp bàn giao.
- Tính lại512ID validation theo seed, mỗiảnhnguồn tốiđa1crop; CSV mọi mốc có đúng cácID và nhóm đã định.
- Tính lại mean từng metric, công thức objective, eligibility vàbest từ22.554 dòngCSV đều khớp.
- LR/HR trong6preview trước–sau khớp pixel; ảnh so sánh dựng từPNG đã có, không chạymodel mới.
- Traininglog có cảnh báo PyTorch về chuyển tensor còn gradient thành số để ghi log;
  summary không cóerror, checkpoint/optimizer ghi đủ20k. Đây không phải bằng chứng training bị dừng lỗi.
- Không có CER/wordaccuracy/OCR hoặc SSIM/LPIPS của model mới; chưa có full-image/held-outtest/ảnh người dùng.
- Chưa đo latency/memory mới và chưa sửa web hoặc bộ nộp chính.

Công cụ audit: [intake_text_sr_output.py](../../tools/intake_text_sr_output.py).
Không kéo dài training cùng cấu hình. Bản20k đã bị loại khỏi phương án sử dụng; xem [rà soát và sửa phương pháp](../reviews/2026-12-11-srgan-text-methodology-correction.md).
