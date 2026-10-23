# Tiến độ và bàn giao — Project #28: Super-Resolution ×4

Cập nhật: 23/10/2026. Đọc cùng `plainning.md` và `TEACHING_GUIDE.md`.

## Project và người học
- Môn IT3320E — Introduction to Deep Learning; Application Track.
- Xây hệ thống ×4 với Bicubic, SRResNet, SRGAN; đánh giá PSNR/SSIM/LPIPS và tốc độ; có ứng dụng demo.
- Sinh viên năm 3, Python khá, quen hàm số/vector/ma trận/đạo hàm, mới học Deep Learning.
- Project nhóm nhưng người dùng trực tiếp phụ trách môn/project này. Mục tiêu ban đầu 2 tuần, có thể nới để hiểu và làm chắc.
- Primary: `F:\Downloads\khu lap trinh\DeepLearning\project`. Đừng dùng thư mục OneDrive cũ làm nơi lưu sản phẩm.

## Môi trường đã được người dùng kiểm chứng
- Python 3.11, PyTorch 2.9.1+cu128; CUDA True; NVIDIA RTX 2050, 4 GB VRAM.
- Phép tính tensor GPU thành công.
- Linear regression y=3x+2 học thành công: w≈2.999998, b≈1.9999998.

## Kiến thức đã trao đổi
- Pixel/RGB, LR/HR/SR, ×4 mỗi chiều → 16 lần số pixel; mất thông tin và tính không duy nhất của phục hồi ảnh.
- Supervised learning, loss/MSE, gradient descent, learning rate, backprop và vòng training.
- Training/validation/final evaluation; generalization, underfitting/overfitting; batch/step/epoch.
- Tensor BCHW, float32 và [0,1], CPU/GPU.
- Linear, activation/ReLU, convolution là lớp học được trong mạng, không mặc định là tiền xử lý.
- Filter/kernel: mỗi filter kết hợp tất cả kênh đầu vào; dùng chung trọng số giữa vị trí; nhiều filter → nhiều output channels.
- Tính số tham số, ngẫu nhiên để phá đối xứng, padding/stride/receptive field.
- PixelShuffle: sắp xếp kênh thành không gian, không có tham số; Conv trước đó dự đoán giá trị.
- Residual connection y=x+F(x), nguyên lý và ví dụ. Chưa triển khai SRResNet đầy đủ.
- Bicubic là nội suy không học; cột Bicubic tạo từ LR, HR chỉ làm chuẩn.
- Dataset/DataLoader; crop LR–HR đồng bộ; overlap training được phép; chia theo ảnh trước crop.
- Mỗi epoch hiện lấy một patch/ảnh training; crop mới khi __getitem__ được gọi, không crop sẵn toàn bộ.
- Validation dùng center patch cố định; đã giải thích hạn chế so với toàn ảnh.
- Batch size là hyperparameter; hiện 4. Người dùng chỉ hỏi lý thuyết, KHÔNG yêu cầu tuning batch.

## File và thí nghiệm đã làm
### Lesson 1
- `lesson_01_single_image.py`: bài cũ dùng ảnh tổng hợp; các bài tiếp theo phải dùng ipynb.
- Một cặp LR32/HR128, CNN nhỏ, 600 bước. MSE trước≈0.286428, sau≈0.001988; Bicubic≈0.012371.
- Outputs: `outputs/lesson_01/`.
- Không lưu checkpoint model ảnh tổng hợp; đừng giả định có thể tải lại model này.

### Lesson 2
- `lesson_02_div2k.ipynb`: CNN nhỏ học một center patch ảnh training 0001; sau đó thử 0002 không training thêm.
- Model: Conv 3→32 + ReLU → Conv32→32 + ReLU → Conv32→48 → PixelShuffle4; 24,016 tham số.
- Patch LR32/HR128, Adam lr=0.001, 600 bước.
- Patch đã học: Bicubic MSE≈0.00268140; CNN≈0.00212618.
- 0002 chưa học: Bicubic≈0.00936139; CNN≈0.04197209, lệch màu hồng và vệt lưới.
- Người dùng hiểu mẫu train chủ yếu hồng nên model học từ dữ liệu quá hẹp; không khẳng định nguyên nhân từng artifact chỉ từ hình.
- Checkpoint và ảnh: `outputs/lesson_02_div2k/`.

### Lesson 3 — hiện tại
- `lesson_03_multi_image_training.ipynb`: notebook riêng, tiếp tục thêm các bước trong notebook này khi được yêu cầu.
- Chia 800 ảnh chính thức thành 750 training/50 internal validation, seed42.
- Manifest: `data/splits/div2k_750_50_seed42.json`.
- Dataset: LR24/HR96, training random crop và lật đồng bộ; val center crop không augmentation.
- DataLoader batch4, num_workers0, shuffle training; giữ batch cuối. 188 training batches/epoch.
- Người dùng đã chạy kiểm tra, gửi hình patch khớp; validation shape (4,3,24,24)/(4,3,96,96), fixed crop OK ID0007.
- Đã thêm mục7–10: model mới cùng kiến trúc lesson2, baseline validation, training, checkpoint, đồ thị và hình.
- Người dùng ĐÃ chạy 5 epoch:

| Epoch | Train MSE | Validation center-patch MSE | Bicubic | Seconds |
|---|---|---|---|---|
|1|0.025228|0.009268|0.004828|121.6|
|2|0.005385|0.006779|0.004828|81.5|
|3|0.004577|0.006040|0.004828|80.4|
|4|0.004092|0.005711|0.004828|82.5|
|5|0.004081|0.005735|0.004828|82.5|

- Best epoch4 (`best.pt`), last epoch5 (`last.pt`), trong `outputs/lesson_03_multi_image/`.
- CNN cải thiện validation nhưng MSE vẫn cao hơn Bicubic≈18%; hình còn mờ và vệt lưới. Một epoch tăng nhẹ không đủ kết luận overfitting.
- Training MSE đo trong quá trình cập nhật; validation sau epoch trên tập/crop khác. Không diễn giải khoảng cách hai đường như bằng chứng chắc chắn.
- MSE CNN dùng dự đoán thô; Bicubic clamp [0,1]; hình CNN clamp khi hiển thị. Ghi rõ quy ước nếu so sánh.
- Notebook có cell lưu checkpoint nhưng CHƯA có cell hoàn chỉnh resume training từ last.pt; đừng nói đã có.

## Dataset tải xuống
- Nguồn: https://data.vision.ee.ethz.ch/cvl/DIV2K/
- `data/DIV2K/`: 800 HR training và 800 LR Bicubic×4 đã giải nén, được sử dụng thành công.
- Lần kiểm tra gần nhất: 100 LR official validation đã giải nén, HR official validation còn đang tải. CHƯA xác nhận hoàn tất 4 gói hay kiểm tra cuối toàn bộ cặp.
- Tiến trình tải cũ session25249 có thể đã kết thúc; kiểm tra trạng thái/file thực tế, không khẳng định còn chạy.
- 100 official validation dành final evaluation, không dùng tuning.

## Phase và việc còn lại
- Phase0 đạt tiêu chí tối thiểu: môi trường/GPU và training nhỏ. Git đã tạo. Còn đọc và thảo luận Introduction SRGAN paper.
- Đã làm trước nhiều nội dung phase1–3, nhưng KHÔNG đánh dấu hoàn thành các phase theo số notebook.
- Phase1 còn chuẩn hóa evaluation/metrics PSNR SSIM LPIPS, kiểm tra implementations, hoàn tất kiểm tra dataset.
- Phase2 chưa có SRResNet đầy đủ; phase3 chưa training SRResNet chính thức.
- Chưa GAN, perceptual/VGG loss, so sánh chính thức, app, báo cáo/slides.
- Bước phù hợp cho chat mới: tóm tắt ngắn trạng thái, xác nhận tiếp tục Introduction SRGAN để khép Phase0 hoặc nội dung Phase1 còn thiếu; tránh tự nhảy sang GAN/SRResNet hay training dài.

## Git
- Đã init local repo nhánh main; commit đầu `8319ee6` Initialize super-resolution learning project.
- `.gitignore` bỏ qua data lớn (giữ JSON manifests trong data/splits), outputs, checkpoints, môi trường/cache và credentials.
- Chưa có GitHub remote/push được thiết lập trong cuộc trò chuyện.
- Kiểm tra status trước chỉnh sửa; không ghi đè thay đổi/notebook output của người dùng.

## Sự cố đã gặp
- VS Code notebook webview lỗi ServiceWorker InvalidStateError; schema notebook đã kiểm tra hợp lệ.
- Reload window không giải quyết; chưa xác nhận đã sửa cache. Sau đó người dùng chạy notebook thành công; không tự đóng VS Code hay xóa cache khi không cần.
- Nguồn syllabus: `IT3320E-IT-E15-2026-06-21-23-22.docx`; plan `plainning.md`.
