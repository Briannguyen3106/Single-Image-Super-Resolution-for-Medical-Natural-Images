# Notebook25 MSRGAN từ best995k

Ngày22/11/2026. Người dùng đã đồng ý ngân sách tham chiếu400k và yêu cầu soạn Notebook25 tối ưu.
Nguồn đồng ý là hội thoại sau [khảo sát repo và recipe](../research/2026-11-22-srgan-github-survey.md).
Đây là lượt GAN mới. Không nối training reconstruction1M đã hoàn tất.

## Cấu hình đã thống nhất

| Thành phần | Cấu hình |
| --- | --- |
| G | MSRResNet noBN B16F64×4 của Lesson24, nạp best995k strict |
| D | VGG-style128,64feature đầu, khởi tạo mới |
| Perceptual | VGG19 ImageNet cố định, conv5_4 trước ReLU, ImageNet mean/std, featureL1mean |
| LossG |0,01pixelL1mean +1perceptualL1mean +0,005vanillaGAN |
| LossD | BCEWithLogits real và fake, hệ số1 cho mỗi phần |
| Update | MộtG rồi mộtD trên fake.detach của cùng forward |
| AdamG/D | LR1e-4, betas0,9/0,99, eps1e-8, weight_decay0 |
| Lịch |400.000update, giảmLR×0,5 tại50k/100k/200k/300k |
| Data | DIV2K Bicubic×4, RGB[0,1], manifest750/50, batch16, LR32/HR128 |
| Thiết bị | MộtKaggleT4, FP32; khôngEMA/AMP/compile hoặc loss bổ sung |
| Validation | Mỗi5k và mốc0/cuối,50ảnh cùng protocol Lesson24 |
| Checkpoint | Best theo meanLPIPS để xếp ứng viên; quyết định cuối cần ảnh và kiểm artifact |

T4/batch16 là cấu hình dự kiến, chưa có bằng chứng thực thi toànG+D+VGG.
Không tự giảm batch/crop khiOOM, không tự đổi objective hoặc kéo dài ngân sách.
400k kế thừa ngân sách nguồn, chưa chứng minh cần thiết hoặc tối ưu trên project.
Thời gianGAN chưa đo. Không suy từ tốc độG-only sang sốgiờ củaG+D+VGG.

## Căn cứ và khác biệt với nguồn

Nguồn chính là log004 BasicSR1.0.0+b638e0e và mã đã pin trong [manifest nguồn](../references/basicsr_msrgan_400k.json).
Giữ recipe lịch sử khôngEMA. Không gánEMA0,999 của code mới cho lượt nguồn này.
G khởi tạo từ best995k của project thay pretrain1M của upstream.
Giữ split750/50, sampling crop ảnh gốc và metricRGBfull của project thay subimages và tập/protocol của upstream.
Vì vậy đây là recipe thích nghi. Không hứa tái lập điểm checkpoint công khai.
NguồnD và mọi thay đổi adapter phải được ghi trong metadata notebook và snapshot xuất theo phiên.

## Vận hành tối ưu kế thừa Lesson24

- Giữ readeruint8 .npy/mmap lossless theo nhu cầu. Không giải mã lạiPNG khi cache còn dùng được.
- Giữ2worker/prefetch2, pinned memory và RNG riêng cho DataLoader.
- Không quét lại800ảnh, cache toàn dataset hoặc chạy model thử trướctraining.
- CPUmetric chồngGPU, tối đa sốảnh chờ hữu hạn. LPIPS dùngSRtensor đã có, không chuyển quaCPU rồi lênGPU thừa.
- Bicubic chỉ tính một lần hoặc dùng bằng chứng đã xác minh. Không chạy thêmGbaseline ở mọivalidation.
- Khởi tạoGAN và nốiGAN dùng đường vào riêng. Không nhận last.pt củaLesson24 làm trạng tháiresumeGAN.
- Last gồmG/D, haiAdam/scheduler, RNG/cursor và pendingvalidation. Mộtiteration chỉ commit sau cảG/D.
- RAM dở không được ghi đèlast tốt. Export dùngcheckpoint đãcommit trênđĩa.
- Mỗi phiên tối đa10,5giờ tính từsetup, chừa thời gian lưu/xuất. GóiOutput không chứa dataset/cache/weightsVGG/LPIPS.

## Điểm dừng và giới hạn xác minh

Dừng recipe tại400k. Bảo toàn checkpoint khi hết phiên hoặc pendingvalidation.
Loss không hữu hạn, lỗiresume hoặcOOMtraining cần dừng và gửi thông tin. Không tự thay cấu hình.
Người dùng chạy các cell. Assistant chỉ soạn mã, kiểm tra tĩnh và helperfixture độc lập khi bàn giao.
Không dùng kiểm tra tĩnh để xác nhận tốc độ, chất lượng, bộ nhớ hoặc khả năng chạyGAN trênT4.
K3/K4 và modelSRGAN cuối vẫn chưa đạt/chưachốt chỉ vì đã cóNotebook25.
