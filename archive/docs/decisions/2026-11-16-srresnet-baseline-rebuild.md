# Xét lại hai mô hình, bắt đầu bằng baseline Modified SRResNet

Ngày: 16/11/2026. Trạng thái: **người dùng đã đồng ý cấu hình và cho phép soạn notebook**.
Nguồn đồng ý là hội thoại sau khi đối chiếu đề chính thức và khảo sát recipe.

## Phạm vi đã chốt

Đang xét lại cách xây dựng **cả SRResNet và SRGAN** để có luồng quyết định rõ.
Bước hiện tại là xây baseline SRResNet từ đầu, trước khi quyết định recipe SRGAN mới.
Tạm không dùng kết quả cũ để coi như đã hoàn thành baseline; giữ nguyên dữ liệu/output/checkpoint cũ.
Mục tiêu ứng dụng và K1–K7 không đổi. Nguồn đề ở [PROJECT_REQUIREMENTS](../PROJECT_REQUIREMENTS.md).

| Thành phần | Đã thống nhất |
| --- | --- |
| Kiến trúc | BasicSR **MSRResNet** ×4,16 residual block,64 feature, không BN |
| Khởi tạo | From scratch; không nạp best792 hoặc GAN cũ |
| Thiết bị | Một GPU Tesla T4 trên Kaggle, FP32 |
| Data | DIV2K Bicubic×4, RGB[0,1], manifest750/50 seed42 của project |
| Crop/batch | LR32/HR128, batch16; OOM thì báo lại, không tự đổi batch/crop |
| Loss | L1 mean, hệ số1; không VGG/GAN trong baseline reconstruction |
| Adam | LR2e-4, betas(0.9,0.99), eps1e-8, weight_decay0 |
| Lịch | Cosine restart4×250.000update, restart_weights1, eta_min1e-7 |
| Ngân sách nền | 1.000.000update xuyên nhiều phiên; chưa có kết quả hoặc throughput mới |
| Validation | Mỗi5.000update và bước0; best theo mean PSNR trên50ảnh nội bộ |
| Theo dõi | SSIM/LPIPS và crop cố định; raw G, không EMA/FFT hoặc cải tiến khác |
| Resume | Last đầy đủ model/Adam/scheduler/update/RNG/vị trí lấy mẫu; best tách để inference |

## Căn cứ và điều chỉnh cần công bố

[Khảo sát](../research/2026-11-16-srresnet-div2k-x4-survey.md) đối chiếu thí nghiệm001 BasicSR.
Nguồn mã: commit `b638e0e09efa150293423adab6f47a335fb8cd1a`.
Loss **mean** theo log thực thi, khác YAML lịch sử ghi sum; không ghép với EMA của recipe mới.
Kiến trúc/helper/scheduler sẽ được trích đúng nguồn và giữ license Apache-2.0.

Nguồn train800ảnh qua subimages, còn project giữ750/50 và lấy crop từ ảnh gốc.
Đây là **baseline thích nghi từ recipe nguồn**, không tái lập toàn bộ điểm model zoo.
Notebook dùng lấy mẫu có hoàn lại, xác định bởi seed và chỉ số mẫu toàn cục;
khác sampler subimages nguồn, đổi lại có thể nối đúng vị trí giữa phiên ngay cả khi worker prefetch.
Seed training0 theo nguồn; seed42 là seed chia tập, không trộn hai vai trò.

Protocol chính giữ RGB float[0,1], clamp khi chấm, toàn ảnh; PSNR/SSIM/LPIPS trung bình đều50ID.
SSIM giữ cách tính mean full map của project; LPIPS AlexNet0.1, range[-1,1], không chấm từng tile.
Thêm PSNR RGB uint8 crop4 để đối chiếu quy ước nguồn, không dùng lẫn hai bảng hoặc hứa đạt28,9967dB.
Official100 không đi vào tuning của lượt này.

## Kiểm tra ngắn, chạy dài và nối phiên

Đã soạn [Lesson24](../../lesson_24_msrresnet_baseline_kaggle.ipynb) với phần kiểm tra ngắn tách khỏi training dài.
[Bàn giao và trạng thái kiểm chứng](../experiments/lesson24-msrresnet-baseline.md).
Người dùng tự chạy; assistant chỉ kiểm cấu trúc/cú pháp/mã khi giao.
Preflight dùng model riêng; kiểm forward/backward và resume trên cập nhật thử, không thay lượt chính.
Phải xác nhận epoch/update0 của lượt chính không đổi sau preflight.
Validation bước0 hoàn tất trước update1; kiểm full/tiled và CPU/GPU LPIPS trước khi chấm dài.

Chi tiết vận hành notebook: lưu last mỗi1.000update và tại ranh giới validation/dừng phiên;
chủ động dừng sau10,5giờ tính từ setup notebook, chừa thời gian xuất output trước giới hạn phiên.
Mốc này quản lý phiên, không giảm ngân sách1M hoặc tự động dự đoán mọi phiên đủ10,5giờ.
Sau gián đoạn giữa một update, nạp lại last đã commit; không tiếp tục từ RAM không rõ trạng thái.
Gói ZIP chỉ chứa trạng thái/log/ảnh và nguồn, không chứa dataset; người dùng lưu output hoặc tải về.
Không coi file nằm trong phiên đang chạy là đã có bản lưu bền vững.

## Điều chưa được quyết định

- Ngưỡng0,02dB chỉ là đề xuất để thảo luận, không dùng làm early-stop đã duyệt.
- Hoàn tất1M rồi đọc cuối chu kỳ trước khi đề xuất refinement hữu hạn; không tự kéo dài.
- Chưa chọn cải tiến sau baseline hoặc recipe/G/D/loss cho SRGAN mới.
- Chưa chạy model/training/T4 để xác nhận tính khả thi, tốc độ hoặc chất lượng của baseline mới.
