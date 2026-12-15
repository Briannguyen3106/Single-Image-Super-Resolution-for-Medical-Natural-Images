# Chạy Notebook25 trên Kaggle

Notebook25 train MSRGAN400k từ best995k của baseline đã hoàn tất.
Bạn chạy các cell. Bản bàn giao chưa có kết quả training hoặc số đoT4 mới.
[Cấu hình và điểm dừng](../decisions/2026-11-22-lesson25-msrgan.md).

## Chuẩn bị Input

1. Import [Notebook25](../../lesson_25_msrgan_kaggle.ipynb) vào Kaggle.
2. Chọn một GPU T4.
3. Gắn bộ DIV2K Input đã dùng cho Notebook24. Không upload lại nếu bộ đó vẫn có trên Kaggle.
4. Upload [gói khởi tạo best995k và VGG](../../deliverables/kaggle/lesson25_best995k_pretrain_input.zip) thành dataset/Input mới và gắn vào notebook.
5. Bật Internet khi cần cài dependency hoặc tải AlexNet cho LPIPS.

Gói khởi tạo khoảng86MB. Gói giữ best.pt gốc, VGG19 đếnconv5_4, metricbaseline và Bicubic đã đo.
[Manifest/hash](../../deliverables/kaggle/lesson25_pretrain_manifest.json) ghi nguồn và tensor đã trích.
Gói không chứa ảnh DIV2K hoặc trạng thái resumeGAN.
Không dùng last.pt củaNotebook24 làm nguồn resumeNotebook25.

## Phiên GAN đầu tiên

1. Giữ `RESUME_FROM = None` để tạo lượt GAN mới.
2. Giữ `G_PRETRAIN_FROM = 'auto'` nếu chỉ có một gói khởi tạo.
3. Chạy tuần tự các cell thiết lập, dữ liệu và model.
4. Kiểm dòng trạng thái xác nhận G từ best995k và GANupdate0.
5. Chạy cell validation. Mốc0 chỉ chấm một lần trong lượt GAN mới.
6. Đặt `RUN_LONG_TRAINING = True` trong cell training và chạy cell đó.
7. Khi notebook dừng theo ngân sách phiên, chạy cell xuất gói.
8. Tải ZIP mới từ Output và gửi gói hoặc đường dẫn để assistant tiếp nhận.

G được nạp từ best995k. D, haiAdam và lịch học bắt đầu mới.
Notebook không train reconstruction lại và không chạy modelpreflight.
Không chạy lại cell khởi tạo model trong kernel đang học.
Nếu cần khởi tạo lại, dùng kernel mới và lastGAN đã lưu.

## Các phiên tiếp theo

1. Giữ bộ DIV2K và gói best995k/VGG trong Input.
2. Gắn đúng một ZIPOutput mới nhất của lượtNotebook25 cần nối.
3. Đặt `RESUME_FROM = 'auto'`. Nếu có nhiều nguồn, đặt đường dẫn ZIP hoặc last.pt cụ thể.
4. Nếu đã biết logical_run_id, đặt `EXPECTED_RUN_ID` để khóa đúng lượt.
5. Chạy các cell theo thứ tự. Kiểm step và pendingvalidation của nguồn được nạp.
6. Hoàn tất validationpending trước khi tiếp tục training.
7. Chạy cell training với `RUN_LONG_TRAINING = True`, rồi xuất gói mới khi dừng.

Gói khởi tạo vẫn cần cho weightsVGG. Chỉ weightsG/D và trạng tháiGAN được phục hồi từOutput.
Một lượt train có thể nối nhiều phiên. Không đổi logicalrun chỉ vì đổi phiênKaggle.
Không dùng `best.pt` làm checkpointresume. Best là fileG phục vụ inference.

## Khi dừng hoặc có lỗi

- Notebook dừng chủ động theo ngân sách10,5giờ tính từsetup, chừa thời gian lưu và xuấtOutput.
- Nếu ngắt giữa một cặp updateG/D, xuất last đãcommit trênđĩa. Không lưuRAM dở đèlast.
- Nếu checkpoint pendingvalidation, giữ nguyên trạng thái đó. Phiên sau chấm xong trước khi train tiếp.
- Khi trainingOOM hoặc loss không hữu hạn, giữ nguyên cấu hình và gửi thông tin lỗi.
- Khi đủ400k và validation cuối đãcommit, dừng lượt này và xem history/crop trước khi chọn modelcuối.

Cache giải mã có thể mất khi đổi phiên. Notebook tạo lại từng ảnh khi cần dùng.
GóiOutput giữ checkpoint, metric, preview, config và mãnguồn. Gói không chứa dataset, cacheảnh hoặc weightsVGG/LPIPS.

## Đọc Output

`last.pt` giữG/D, haiAdam/scheduler, RNG, cursor và trạng tháivalidation.
`best.pt` là ứng viênG có meanLPIPS thấp nhất trong các mốc đãchấm.
Xem LPIPS cùng PSNR/SSIM và crop cố định. BestLPIPS chưa tự xác nhận modelcuối hoặc đạtK4.
LossG/D chỉ giúp theo dõi quá trình học. Không dùng loss thấp làm bằng chứng ảnh tốt.
Log chờbatch/cache là số liệu vận hành. Thời gianhost không phảiGPUactive thuần.
