# Bàn giao baseline Modified SRResNet trên Kaggle

Cập nhật20/11/2026 sau yêu cầu tối ưu toàn Notebook24 và bỏ preflight.
[Recipe](../decisions/2026-11-16-srresnet-baseline-rebuild.md),
[quyết định vận hành](../decisions/2026-11-20-lesson24-runtime-streamlining.md).

## File dùng hiện tại

- [Lesson24 chuẩn](../../lesson_24_msrresnet_baseline_kaggle.ipynb): dùng fresh hoặc resume.
- [Bản phiên01](../../deliverables/kaggle/lesson24_session01_fresh.ipynb): cùng code, chặn RESUME_FROM khácNone.
- [ZIP Input](../../deliverables/kaggle/lesson24_div2k_bicubic_x4_fresh_input.zip): dữ liệu3,78GB, giữ nguyên gói đã giao.
- [Manifest gói](../../deliverables/kaggle/lesson24_input_manifest.json):800cặp HR/LR×4, split750/50.

## Luồng chạy mới

Notebook có19cell,9cell code. Đã bỏ hoàn toàn các bài preflight trước training.
Số mục thay đổi: mục5 là inference/metric,6validation,7training,8xuất ZIP.

1. Import toàn notebook mới, chọn T4 và gắn một bộ DIV2K Input.
2. Mục1: fresh để RESUME_FROM=None; nối phiên dùng last.pt/ZIP của chính lượt Lesson24.
3. Mục2: xác định HR/LR, giải nén nếu còn ZIP; tạo Dataset và sampler. Không mở/kiểm toàn800cặp.
4. Mục3–4: tạo model hoặc nạp đủ model/Adam/scheduler/RNG/cursor. Kiểm mốc update được nạp.
5. Mục5: chỉ định nghĩa inference/metric. LPIPS nạp khi thực sự cần chấm điểm, không so backend/tile.
6. Mục6: fresh chấm validation0 một lần; resume đã hoàn tất chấm điểm thì bỏ qua.
   Nếu checkpoint còn pending_validation thì chấm xong phần đang dở trước khi học tiếp.
7. Mục7: đặt RUN_LONG_TRAINING=True và chạy. Không có cờ hay yêu cầu đạt preflight.
8. Mục8: xuất checkpoint đã commit và tải ZIP trong Output trước khi hết phiên.

Không chạy lại mục4 khi đang học. Nếu đã có training mới cần giữ, dùng checkpoint mới để nối;
RESUME_FROM=None tạo lượt mới. Bản tối ưu thay nhiều cell, không chỉ thay cell mục2 như bản sửa trước.
ZIP Input không đổi và không cần tải lại. File thay riêng mục2 vẫn có để tham khảo,
nhưng không đủ để bỏ preflight và tối ưu các mục sau.

## Chuẩn bị dữ liệu

Tin gói Input đã kiểm trước khi bàn giao: không lặp header/RGB/kích thước/CRC hoặc hash toàn bộ ảnh.
CATALOG_SHA là danh tính khai báo của gói đã xác minh. data_source.json ghi rõ không rà nội dung trong phiên hiện tại.
Dữ liệu PNG được dùng trực tiếp. ZIP chỉ chép ảnh cần thiết, dùng lại file đã hoàn tất theo kích thước,
ghi .part rồi đổi tên; có thể tiếp tục sau ngắt. Cache tạm có thể mất khi sang phiên Kaggle mới.

Dataset chỉ đọc ảnh khi training cần mẫu. Cache uint8 có giới hạn512MiB mỗi worker, validation1024MiB.
Không nạp trước toàn bộ dataset. Chọn ID/crop/flip/transpose theo seed+sample_index giữ như bản trước.
Không dùng Input model cũ thay gói ảnh mới; nếu thay bộ ảnh thì lập lại danh tính nguồn trước khi nối.

## Training và validation

- Giữ B16F64 noBN×4, FP32/L1 mean, batch16 LR32/HR128, Adam2e-4 betas0,9/0,99, cosine4×250k.
- Lấy loss vềCPU một lần/update; bỏ kiểm gradient toàn mạng từng update. Log mỗi100update có thời gian chờ dữ liệu.
- Last mỗi1.000update; pending trước validation5.000update; đủ50ID mới commit history/best.
- Fresh có validation0. Bicubic metric tính một lần mỗi logical run; sau đó chỉ dựng Bicubic cho preview.
- PSNR/SSIM CPU chồng với inference/LPIPS GPU, tối đa hai ảnh chờ chấm; không chấm thiếu50ảnh.
- Ghép tile trên GPU rồi chuyển SR vềCPU một lần; OOM fallback core64/CPU. Halo vẫn48LR.
- Primary RGBfloat clamp toàn ảnh; PSNR, Gaussian SSIM mean full map, LPIPS AlexNet0.1 toàn ảnh.
- Secondary PSNR RGBuint8 crop4; best vẫn chọn theo primary mean PSNR.
- Preview0007/0518/0575 giữ như trước. Không có LPIPS từng tile hoặc thay ảnh bằng crop để chấm.

## Nối phiên và xuất gói

Mỗi phiên có thư mục vật lý mới, logical_run_id giữ nguyên. Last chứa model/Adam/scheduler,
RNG/history/best/sample_index/pending. Tên/giá trị CONFIG và ID catalog gói giữ tương thích bản trước.
Ngắt/lỗi giữa update: restart và nạp last đã lưu; không ghi RAM dở đè checkpoint.
Mốc dừng chủ động10,5giờ tính từ setup; đây là mốc vận hành phiên, tổng recipe vẫn1Mupdate.

Metadata và best chỉ ghi lại khi cần. Xuất ZIP_STORED để tránh nén lại PNG/tensor,
không đọc/kiểm lại toàn ZIP trên Kaggle. bundle_manifest vẫn có hash last/step/pending/cursor.
Chỉ checkpoint/log/preview/nguồn vào ZIP, không có DIV2K hoặc weights LPIPS.
Sau khi tải, assistant tiếp nhận và kiểm gói theo [quy ước output](../OUTPUTS.md).

## Xác minh bản sửa

[Audit hiện tại](../../outputs/code_audit/lesson24_streamlined_audit.json) ghi hash và kiểm tĩnh.
[Mã regression offline](../../tests/test_lesson24_data_setup.py) dùng PNG nhỏ, NumPy/PIL và metric CPU.
Các kiểm tra code này thực hiện riêng lúc bảo trì; không nằm trong đường chạy Kaggle.
Không chạy bất kỳ cell, ML model, forward/backward, training hoặc benchmark T4 trong lượt tối ưu.
Trong lượt kiểm code không chạyGPU. Kết quả người dùng chạy sau đó được ghi ở mục tiếp theo.
CONFIG và cell model/scheduler so bản trước giữ nguyên.

## Gói phiên01 đã nhận

[Hồ sơ phiên01](../runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md) xác nhận last47.445,
best45.000, pending=False, cursor759.120 và state resume đầy đủ. Đây là kết quả người dùng chạy,
không phải assistant thực thi model trong lượt kiểm code. Bộ đếm cho thấy89,02% phiên chờ batch.
Nếu nối bằng code hiện tại, dùng Notebook24 chuẩn và last.pt của chính gói này;
không dùng bản phiên01 chặn RESUME_FROM. Mốc kế47.446, validation kế50.000.
Đề xuất ưu tiên reader trước phiên dài tiếp theo; chưa tự sửa code hoặc mở thí nghiệm mới từ audit.

## Lịch sử sửa dữ liệu

16/11 sửa dò HR lồng lớp và LR alias *_X4; [audit](../../outputs/code_audit/lesson24_data_path_fix_audit.json).
20/11 từng thêm cache/journal/header/CRC; [audit lịch sử](../../outputs/code_audit/lesson24_data_cache_fix_audit.json).
Theo yêu cầu mới của người dùng, bản hiện hành loại bỏ các vòng rà đó và các bài preflight.
Các audit bàn giao ban đầu không mô tả đường chạy hiện tại.
