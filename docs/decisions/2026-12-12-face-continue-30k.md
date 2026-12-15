# Nối fine-tune mặt thêm30k

Ngày12/12/2026. Người dùng quan sát G20k trên ảnh DIV2K0193 gần HR hơn, giảm biến dạng ngũ quan, và yêu cầu thử học thêm30.000update. 0193 thuộc train, chỉ là ảnh minh họa; chưa có kết quả cho phần học thêm.

## 1. Phạm vi đã chuẩn bị

Giai đoạn mới20k→50k, nối từ run `fb0a02ab3aa6650fac5fd67c`, last20k SHA256 `dbff79d8613381ecc0db0f667f8c0581594ebc044203893366a91638d2c61657`. Giữ nguyên run20k, model web và bộ nộp. Notebook mới: `training/face_sr/continue_50k/srgan_face_continue_20k_to50k_kaggle.ipynb`.

Giữ G/Adam/GradScaler/Torch CPU+CUDA RNG/cursor20.002; tiếp tục đúng sampler, không học lại từ attempt0. Kiến trúc, loss L1/VGG/heatmap, train split, kích thước mặt, natural retention từ G145k và batch không đổi. Giai đoạn mới có run ID/config/hash riêng, không sửa CONFIG của run cũ.

## 2. Learning rate và tài nguyên

LR cosine1e-6→5e-7 trong30kupdate mới, xuất phát gần LR cuối của20k để tránh bật lại1e-5. Đây là lựa chọn thận trọng của project, chưa có bằng chứng đạt cải thiện. Adam giữ nguyên moments/step; chỉ lịch LR có giai đoạn mới.

Kaggle một GPU T4 cuda:0, AMP cho G, FAN/VGG/loss FP32, microbatch2,6face+2natural microbatch/update. Ngân sách9giờ/phiên gồm input/validation/xuất; dừng theo ngân sách và resume từ Output mới nhất. Chưa xác minh thời gian50k; thêm30k có thể cần nhiều phiên.

## 3. Chọn best và dừng

Tối đa50k tổng, không tự nâng mục tiêu nếu chưa tốt hơn. Validation5.000mặt+50ảnh đầy đủ ở20k/25k/30k/35k/40k/45k/50k. Điểm0,70NME+0,20LPIPS mặt+0,10LPIPS tự nhiên, chuẩn hóa mỗi thành phần theo G145k. [Research và mức đánh đổi](2026-12-12-face-checkpoint-selection.md).

Giữ điều kiện cấu trúc mắt/mũi/miệng/từng size và tỷ lệ thất bại không xấu hơn G145k; bỏ quyền phủ quyết LPIPS không được tăng. Tính lại baseline G145k và starting G20k trong môi trường Kaggle. G20k là ứng viên ban đầu; nếu không có mốc sau tốt hơn thì giữ20k. Lưu inference từng mốc, không chỉ best/last. Best lịch sử0 của run cũ không đổi.

Sau50k mới chấm5.000mặt test+100DIV2K cho G145k/G20k/best mới; không dùng test để chọn hệ số hoặc thời điểm dừng. Best có thể là20k dù last đã50k. Không hứa tăng số update sẽ giúp ảnh tốt hơn; quyết định mở lượt này dựa trên yêu cầu người dùng sau khi xem ảnh.

## 4. Bàn giao và kiểm tra

Giữ baInput cũ (FFHQ128/DIV2K/face_sr_inputs.zip) và thêm Output20k. Không cần gói asset mới. Phiên đầu RESUME_FROM=None, PARENT_FROM='auto'; phiên sau thêm Output continuation mới nhất và đặt RESUME_FROM='auto'. Gói mới chứa đủ trạng thái nên lúc đó không cần giữ Output20k riêng.

Audit tại `training/face_sr/continue_50k/audit.json`: notebook nbformat/cú pháp và embeddedsource khớp,8test hợp đồng đạt; parent strict-load trên CPU,74Adam state cùng step20k,cursor20.002 và hash asset cũ đã kiểm. Chưa thực thi cell, pretrained forward, optimizer step hoặc training mới. Source kiểm tra và build kèm cùng thư mục.
