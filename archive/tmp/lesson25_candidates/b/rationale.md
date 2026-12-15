# Candidate B. Notebook25 MSRGAN400k từ best995k

Mục tiêu là bàn giao notebook Kaggle tự chứa mã, giữ recipe đã chốt và dùng lại đường đọc ảnh đã tối ưu.

## Lựa chọn cấu trúc

`build_lesson25.py` đọc Notebook24 và nguồn BasicSR đã pin, rồi sinh các cell mới cho khởi tạo, checkpoint và train GAN.
Model the Domain dẫn tới một STATE cho cả cặp update G/D. Dirty RAM không được ghi đè last đã commit.
Fresh pretrain và GAN resume có đường vào riêng. Bộ kiểm tra resume đối chiếu recipe, catalog, cursor, history và hai optimizer/scheduler trước tạo model.
Build the Lever dẫn tới generator xác định và verifier đọc trực tiếp notebook đã sinh.

Đã cân nhắc notebook import helper từ repo. Không chọn vì người dùng cần nhập một file lên Kaggle và chạy qua nhiều phiên.
Đã cân nhắc viết lại loader. Không chọn vì reader lossless hiện tại đã giải quyết nghẽn IO và có bằng chứng đối chiếu pixel.
Giữ nguyên AST của G, reader, sampler, DataLoader và metric/tile từ Notebook24. G/D/VGG và checkpoint là phần thay đổi của lượt GAN.

## Tối ưu cụ thể

- Cache uint8 mmap theo nhu cầu, hai worker và prefetch2.
- Không quét800header, không giải mã sẵn toàn dataset hoặc chạy preflight.
- Dùng local VGG features80MB có hash đã pin. Không cần dựng classifier hoặc tải toàn bộ VGG khi gói Input hiện diện.
- SR được forward một lần cho cả G và fake D. HR VGG không giữ graph. Các loss được lấy về CPU cùng một lần mỗi iteration.
- Validation giữ metricCPU chồng GPU. VGG chuyển CPU trong validation để chừa VRAM.
- Bicubic cache có hash và protocol guard. Không chạy thêm G baseline ở mỗi validation.
- G/D có hai Adam và scheduler đầy đủ. Pending validation nối trước training, last lưu atomic.
- Export dùng last trên đĩa, ZIP_STORED. Dataset, decoded cache và VGGweights nằm ngoài RUN.
- Bootstrap chỉ cài gói thiếu bằng find_spec, không cài lại Torch/torchvision.

## Xác minh đã thực hiện

Prove It Works được áp dụng bằng verifier đọc notebook thực tế, không dựa vào file tồn tại.

`python -X utf8 tmp/lesson25_candidates/b/verify_candidate.py` đạt13test.
Các test kiểm schema/compile, tái sinh xác định, AST G/reader/metric không đổi, snapshot đúng các cell, chọn source và ZIP an toàn, VGG chọn từ pack và hash, resume milestone/pending/complete, cursor/LR/scheduler/history và runID.
Các test chỉ chạy helper độc lập bằng thư viện chuẩn. Không thực thi cell, Torch model, forward/backward, training hoặc benchmark.

Snapshot gồm đầy đủ semantic body của các cell. Cell state bỏ hai assignment mang chuỗi source để tránh tự nhúng vô hạn.
Source dependencies cũng được lưu. Code snapshot được tạo sau tất cả phép đổi recipe, không còn trainingL1 cũ.

## Giới hạn

Chưa xác nhận GPU T4, bộ nhớ, tốc độ hoặc chất lượng GAN. Người dùng chạy các cell.
Batch16/HR128 vẫn theo recipe. TrainingOOM dừng, không tự đổi batch hoặc precision.
Không gọi bộ kiểm tra tĩnh là xác nhận runtime của model.
Không sửa Notebook24, checkpoint nguồn hoặc file ngoài candidateB.
