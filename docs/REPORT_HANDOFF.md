# Bàn giao report và slide

Cập nhật15/12/2026. Report tiếng Anh bằng LaTeX trong [submission/report](../submission/report/README.md). Slide tiếng Anh ở [submission/slides](../submission/slides/README.md).

## 1. Đọc trước khi sửa

1. [AGENTS](../AGENTS.md), [PROGRESS](../PROGRESS.md), [phạm vi](../plainning.md), [cách cộng tác](../TEACHING_GUIDE.md).
2. [Yêu cầu chính thức](PROJECT_REQUIREMENTS.md): Topic28, Application Track, IT3320E; không tự thêm rubric.
3. [Dàn ý hiện tại](REPORT_SLIDES_PLAN.md), source LaTeX mới nhất và [hồ sơ50k](runs/face_sr_45341c03c2e84c50ca440e91.md).

## 2. Tên và trạng thái hiện tại

| Tên trong report | Trạng thái |
| --- | --- |
| SRResNet | Modified SRResNet noBN16block/64feature, L1; train1Mupdate, chọn995k theo PSNR |
| SRGAN | Cùng G, khởi tạo từ SRResNet995k; G/D train400k; chọn145k theo LPIPS |
| SRGAN-Face | G fine-tune mặt50k tích lũy; best50k của run45341c03c2e84c50ca440e91; web mặc định |
| Bicubic | Đối chiếu không học |

Không dùng mốc iteration trong tên hiển thị chính. Người dùng yêu cầu trình bày theo bản50k, không giữ20k làm mốc so sánh. Thông tin các pha học có thể giữ trong cấu hình để mô tả đúng lịch huấn luyện.

SRGAN-Face là tên checkpoint thích nghi, không phải kiến trúc mới. Web dùng method key `srgan_face50k`; không đổi định danh checkpoint/API khi chỉ sửa report. GFPGAN/RestoreFormer không thuộc pipeline mặc định hoặc report.

## 3. Phương pháp và dữ liệu

DIV2K:750train/50internal-validation;100official-validation để đánh giá cuối, không phải official test chưa công bố. FFHQ128:60.000train/5.000validation/5.000test; chia ảnh trước khi sinh LR. Mỗi tập validation/test có1.250ảnh cho mỗi LR side12/16/24/32. Không khẳng định tách danh tính.

Face objective: L1 +0,01VGG đa tầng +0,05heatmap relative energy. FAN68 đóng băng hướng dẫn; FAN98 độc lập chấm NME. Trộn6microbatch mặt+2microbatch tự nhiên, mỗi batch2; natural retention so với SRGAN cố định. Chỉ cập nhật G, không cập nhật D trong pha mặt.

50k gồm pha đầu20k (cosine1e-5→1e-6) và học nối30k (cosine1e-6→5e-7); giữ G/Adam/AMP/RNG/cursor, losses/data. Chọn best bằng0,70NME mặt+0,20LPIPS mặt+0,10LPIPS tự nhiên, từng chỉ số chuẩn hóa theo SRGAN trên validation; kèm guards cấu trúc/coverage/failure. Hệ số chọn checkpoint khác hệ số loss. Best50k có score0,836499; test không dùng chọn best.

## 4. Kết quả mới nhất được phép dùng

Các số sau là kết quả đã lưu, không phải suy ra từ validation. CSV đã được kiểm với JSON trong gói Output50k.

| 100ảnh DIV2K | PSNR(dB)↑ | SSIM↑ | LPIPS↓ |
| --- | ---: | ---: | ---: |
| Bicubic |26.695191 |0.752680 |0.408925 |
| SRResNet |29.014404 |0.820646 |0.270546 |
| SRGAN |26.737006 |0.749171 |0.125364 |
| SRGAN-Face |27.263415 |0.766595 |0.136403 |

| 5.000mặt test | SRGAN | SRGAN-Face |
| --- | ---: | ---: |
| Face NME↓ |0.03062231 |0.01833519 |
| Nose NME↓ |0.03008949 |0.01898702 |
| PSNR(dB)↑ |23.670230 |25.365235 |
| SSIM↑ |0.718978 |0.790931 |
| LPIPS↓ |0.06970739 |0.10811075 |

NME mặt giảm40,1%, NME mũi giảm36,9%; LPIPS mặt tăng55,1%, LPIPS DIV2K tăng8,8%. NME tốt hơn trên4.239/5.000mặt, kém hơn756, bằng5. Đây là automatic landmark consistency so với HR, không phải bảo đảm danh tính, biểu cảm hoặc không biến dạng mọi mặt.

SRGAN-Face có định hướng dùng cho ảnh có người khi ưu tiên cấu trúc mặt. Bằng chứng cấu trúc là trên mặt FFHQ đã căn chỉnh; chưa chứng minh đồng thời giữ nền sắc nét và sửa đúng mọi mặt trong ảnh toàn cảnh. Không gọi LPIPS tăng là cải thiện perceptual quality.

## 5. Nguồn kiểm chứng

| Nội dung | Nguồn |
| --- | --- |
| Baseline/data/config | [Dataset](../submission/docs/DATASET.md), [training](../submission/docs/TRAINING.md), [evaluation](../submission/docs/EVALUATION.md) |
| Cấu hình50k/policy | [config](../training/face_sr/continue_50k/config.json), [policy](../training/face_sr/continue_50k/policy.py) |
| Source face/data/metric | [face_sr](../training/face_sr/), [continuation](../training/face_sr/continue_50k/continuation.py) |
| Run và audit CSV/checkpoint | [hồ sơ50k](runs/face_sr_45341c03c2e84c50ca440e91.md) |
| Final report | [JSON](../outputs/runs/face_sr/45341c03c2e84c50ca440e91/sessions/intake_20261213T165547Z_a4d50d1e/payload/final_report.json) |
| Mặc định web50k | [quyết định](decisions/2026-12-14-face50k-default-web.md) |
| HTTP/CUDA và PNG | [summary](../outputs/local_web_checks/face50k_20261213T170406Z/summary.json) |
| Chrome15tổ hợp | [browser](../outputs/local_web_validation/face50k_default_20261214/browser.json) |
| Hash/source hình | [evidence manifest](../submission/report/evidence_manifest.json) |

## 6. Hình và phạm vi đo

Hình kiến trúc dùng panel gốc SRGAN Figure4 có citation, kèm bảng phân biệt implementation. Biểu đồ baseline dùng201/81mốc trên50ảnh internal. Đường fine-tune dùng validation đến50k; không gộp test vào đường học.

Ảnh mặt hiện hành: FFHQ test65000_LR12 và65003_LR32, output best50k. Application illustration dùng HTTP/CUDA50k trên crop192×128 của DIV2K training0518, không có HR trong job. Đây là minh họa chức năng, không phải held-out quality/benchmark. Ảnh fixture UI không làm bằng chứng chất lượng.

Benchmark RTX2050 ngày15/12 đo chung bốn phương pháp, warm-up2/lặp5 với runner đã nạp. SRGAN-Face LR256: median194,30ms, peak CUDA allocated598,5MiB. Số đo cả bốn phương pháp ở [bảng benchmark](../submission/results/evaluation/face50k_benchmark/benchmark_summary.csv). Kiểm chức năng HTTP qua ASGI được ghi riêng ở [kết quả demo](../submission/results/web/packaged_demo.json).

## 7. Việc còn lại và nguyên tắc sửa

- Test50k, benchmark chung và đồng bộ snapshot 50k đã hoàn tất. Builder đóng gói ghi hash bản PDF, slide, source và checkpoint đã chọn.
- Giữ bìa người dùng đang chỉnh, đủ4thành viên; không tự gán phân công cá nhân. Ngôn ngữ/thời lượng slide chưa chốt.
- Không đưa hướng chữ/công trình đang research thành kết quả đã hoàn thành. Không mở training/inference/benchmark mới khi chỉ soạn report.
- Build agent trong working directory riêng, TEXINPUTS trỏ source thật; chỉ sao chép PDF/SyncTeX hoàn tất. Tránh build đồng thời vào output VSCode. Các file con đã có magic root trỏ main.tex.
- Giữ flow Introduction→Related Work→Problem Formulation→Data Preparation→Methods and Implementation→Results and Discussion→Conclusion. Không dùng câu hỏi dẫn dắt; chứng minh lựa chọn bằng dữ liệu và giới hạn đúng phạm vi.
