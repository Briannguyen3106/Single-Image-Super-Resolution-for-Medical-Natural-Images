# Bàn giao baseline Modified SRResNet trên Kaggle

Cập nhật22/11/2026 sau khi nhận Output phiên04; baseline1M đã hoàn tất. Notebook tối ưu vẫn giữ nguyên.
[Recipe](../decisions/2026-11-16-srresnet-baseline-rebuild.md),
[quyết định vận hành](../decisions/2026-11-20-lesson24-runtime-streamlining.md).

## Trạng thái sau bốn phiên

Đã đủ1Mupdate và validation cuối, pending=False. Giữ best995k theo maxPSNR làm mốc baseline;
last1M lưu đầy đủ trạng thái kết thúc. Không cần phiên05 hoặc tăng tổngupdate.
[Tổng kết/nguồn/checkpoint](../runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session04.md).
Các bước chạy/nối bên dưới mô tả quy trình đã dùng; chưa mở notebook/thí nghiệm mới.

## File dùng hiện tại

- [Lesson24 chuẩn](../../lesson_24_msrresnet_baseline_kaggle.ipynb): dùng fresh hoặc resume.
- [Bản phiên01](../../deliverables/kaggle/lesson24_session01_fresh.ipynb): cùng code, chặn RESUME_FROM khácNone.
- [ZIP Input](../../deliverables/kaggle/lesson24_div2k_bicubic_x4_fresh_input.zip): dữ liệu3,78GB, giữ nguyên gói đã giao.
- [Manifest gói](../../deliverables/kaggle/lesson24_input_manifest.json):800cặp HR/LR×4, split750/50.

## Luồng chạy mới

Notebook có19cell,9cell code. Đã bỏ hoàn toàn các bài preflight trước training.
Số mục thay đổi: mục5 là inference/metric,6validation,7training,8xuất ZIP.

1. Import toàn notebook mới, chọn T4 và gắn một bộ DIV2K Input.
2. Mục1: bản chuẩn mặc định RESUME_FROM='auto', gắn đúng một Output mới nhất.
   Thiếu/nhiều bản thì báo rõ trước chuẩn bị ảnh; chỉ định file cụ thể nếu cần.
   EXPECTED_RUN_ID khóa logical run đã có phiên01. Bản fresh riêng vẫn RESUME_FROM=None.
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

Dataset chỉ đọc ảnh khi training cần mẫu. Lần gặp đầu giải mãPNG thànhuint8 và ghi `.npy` lossless vàoTEMP.
Các lượt sau lấy crop qua memory map, không giải mã lạiPNG. LRU giữ64mapping mỗi worker;
validation giữ cacheRAM1024MiB. Chừa1GiB đĩa; thiếu dung lượng hoặc ghi lỗi thì RAM fallback tối đa512MiB mỗi worker.
Không chuyển trước cả dataset ở mục2. Cache theo nhu cầu nằm ngoàiRUN nên không đi vào ZIP checkpoint.
Chọn ID/crop/flip/transpose theo seed+sample_index giữ như bản trước.
Không dùng Input model cũ thay gói ảnh mới; nếu thay bộ ảnh thì lập lại danh tính nguồn trước khi nối.

## Training và validation

- Giữ B16F64 noBN×4, FP32/L1 mean, batch16 LR32/HR128, Adam2e-4 betas0,9/0,99, cosine4×250k.
- Lấy loss vềCPU một lần/update; bỏ kiểm gradient toàn mạng từng update. Log ngay update đầu, rồi mỗi100update.
- Log chờ batch trung bình, tỷ lệ tránh giải mãPNG, số giải mã/bỏ ghi/lỗi cache. mmap vẫn có thể đọc trang từ đĩa.
- Sample mang số liệuCPU về đọcPNG/giải mã/mởcache/ghicache/crop; các worker-seconds có thể chồng nhau.
  Chúng không là phân rã wall time và không được cộng với thời gianGPU để kết luận tốc độ.
- Last mỗi1.000update; pending trước validation5.000update; đủ50ID mới commit history/best.
- Fresh có validation0. Bicubic metric tính một lần mỗi logical run; sau đó chỉ dựng Bicubic cho preview.
- PSNR/SSIM CPU chồng với inference/LPIPS GPU, tối đa hai ảnh chờ chấm; không chấm thiếu50ảnh.
- Đưa LR lênGPU một lần mỗi ảnh rồi lấy tile, halo vẫn48LR.
- Giữ SR/clamp trênGPU cho LPIPS; lấy một bảnCPU để chấm PSNR/SSIM/preview.
  Clamp tại chỗ trong inference_mode; OOM giữ fallback core64/CPU và LPIPS CPU.
- Primary RGBfloat clamp toàn ảnh; PSNR, Gaussian SSIM mean full map, LPIPS AlexNet0.1 toàn ảnh.
- Secondary PSNR RGBuint8 crop4; best vẫn chọn theo primary mean PSNR.
- Preview0007/0518/0575 giữ như trước. Không có LPIPS từng tile hoặc thay ảnh bằng crop để chấm.

## Nối phiên và xuất gói

Mỗi phiên có thư mục vật lý mới, logical_run_id giữ nguyên. Last chứa model/Adam/scheduler,
RNG/history/best/sample_index/pending. Tên/giá trị CONFIG và ID catalog gói giữ tương thích bản trước.
Checkpoint thêm `session_counters` là chênh lệch từ đầu phiên; không lấy tổng thời gian tích lũy của phiên01
chia cho wall time riêng phiên02. Source reader và hash được lưu kèm để tra cách đọc ảnh đã triển khai.
Ngắt/lỗi giữa update: restart và nạp last đã lưu; không ghi RAM dở đè checkpoint.
Mốc dừng chủ động10,5giờ tính từ setup; đây là mốc vận hành phiên, tổng recipe vẫn1Mupdate.

Metadata và best chỉ ghi lại khi cần. Xuất ZIP_STORED để tránh nén lại PNG/tensor,
không đọc/kiểm lại toàn ZIP trên Kaggle. bundle_manifest vẫn có hash last/step/pending/cursor.
Chỉ checkpoint/log/preview/nguồn vào ZIP, không có DIV2K hoặc weights LPIPS.
Sau khi tải, assistant tiếp nhận và kiểm gói theo [quy ước output](../OUTPUTS.md).

## Xác minh bản sửa

[Audit reader](../../outputs/code_audit/lesson24_reader_audit.json) ghi hash và kiểm tĩnh trước rà soát nối phiên.
[Audit bỏ preflight](../../outputs/code_audit/lesson24_streamlined_audit.json) là bản trước reader mới.
[Mã regression offline](../../tests/test_lesson24_data_setup.py) dùng PNG nhỏ, NumPy/PIL và metric CPU.
44kiểm tra chức năng đạt, gồm pixel/crop chuẩn PIL, CPU collate/cursor nối, cache cũ/ngắt/cạnh tranh/thiếu đĩa,
view mmap sau loạiLRU, counter từng phiên, chọn checkpoint, DataLoader RNG riêng,
ghép tile bằng phép lặp pixel, chuẩn hóa metric, clamp inference tensor và OOM giả lập.
Không chạy thêm mô hình hay benchmark để tạo kết quả này.
Các kiểm tra code này thực hiện riêng lúc bảo trì; không nằm trong đường chạy Kaggle.
Không chạy bất kỳ cell, ML model, forward/backward, training hoặc benchmark T4 trong lượt tối ưu.
Trong lượt kiểm code không chạyGPU. Kết quả người dùng chạy sau đó được ghi ở mục tiếp theo.
CONFIG và cell model/scheduler so bản trước giữ nguyên.

## Gói phiên01 đã nhận

[Hồ sơ phiên01](../runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session01.md) xác nhận last47.445,
best45.000, pending=False, cursor759.120 và state resume đầy đủ. Đây là kết quả người dùng chạy,
không phải assistant thực thi model trong lượt kiểm code. Bộ đếm cho thấy89,02% phiên chờ batch.
Nếu nối bằng code hiện tại, dùng Notebook24 chuẩn và Output của chính gói này;
không dùng bản phiên01 chặn RESUME_FROM. Mốc kế47.446, validation kế50.000.
Sau audit, người dùng đã yêu cầu sửa reader. [Bản sửa lossless](../decisions/2026-11-20-lesson24-lossless-reader.md)
đã được triển khai vào cả hai notebook; khi bàn giao20/11 chưa có số đoT4 sau sửa. Bộ ảnh và checkpoint47.445 giữ nguyên.
[Rà soát tiếp cho các phiên Kaggle](../decisions/2026-11-20-lesson24-kaggle-sessions.md)
đặt resume làm mặc định của bản chuẩn và bỏ truyền ảnh thừa khi validation.
DataLoader giữ2worker/prefetch2, RNG riêng. Backend/precision/recipe giữ nguyên; số liệuT4 có ở phiên02–03 dưới đây.
[Audit hiện hành](../../outputs/code_audit/lesson24_session_runtime_audit.json).

## Gói phiên02 đã nhận

[Hồ sơ phiên02](../runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session02.md) xác nhận đã nối từ47.445 lên515.000,
pending_validation=True, best490.000. Metric best28,355361/0,818888/0,258010, giữ primary meanPSNR.
Đã kiểm32mục chuẩn+20mục nối/nguồn/counter; source reader/execution khớp notebook bàn giao.
Tốc độ wall hai phiên1,26→12,64update/s, chờ batch89,02%→0,473%; không là benchmarkA/B lặp.
Không có lỗi/bỏ ghi cache. Snapshot515k chờ chấm; không gán metric510k/490k cho last này.

Phiên03 dùng cùng notebook và bộ ảnh, gắn Output phiên02 mới nhất.
Auto chọn khi Input chỉ có một nguồn; nhiều bản thì chỉ định last.pt/ZIP phiên02.
Mục4 phải hiện515.000/pending=True; mục6 chấm515k trước, mục7 học tiếp515.001.
Giữ recipe tới1M, còn485.000update; ngân sách phiên10,5giờ và dừng/xuất gói theo notebook.
Assistant chưa chạy cell/model/training hoặc benchmark khi kiểm Output này.

## Gói phiên03 đã nhận và hoàn tất phiên04

[Hồ sơ phiên03](../runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session03.md) xác nhận nối515k/pending lên935k/pending,
best750k vớiPSNR28,362180/SSIM0,819188/LPIPS0,256974.32đối chiếu chuẩn+20mục bổ sung đạt.
Pending515k đã hoàn tất; history187mốc0..930k,84validation mới. Reader/execution khớp mã bàn giao.
Phiên03 ghi11,27update/s,0,643%wall chờ batch, không có lỗi/bỏ ghi cache; chưa là benchmarkA/B lặp.

Phiên04 dùng cùng notebook và bộ ảnh, gắn Output phiên03 mới nhất.
Mục4 phải hiện935.000/pending=True; mục6 chấm935k, mục7 học935.001.
Giữ RUN_LONG_TRAINING=True, notebook tự dừng ở1M và chấm xong validation cuối, rồi xuất gói ở mục8.
Còn65.000update, dự kiến1,5–2giờ theo tốc độ phiên03; đây là ước tính, ngân sách phiên tối đa10,5giờ giữ nguyên.
Đủ1M rồi tổng kết best/đường học/preview trước quyết định cải tiến hoặc SRGAN. Assistant không tự train lượt này.

## Gói phiên04 đã nhận, recipe đã hoàn tất

[Tổng kết phiên04 và baseline](../runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session04.md) xác nhận last1M,
pending=False, best995k đạt28,364258/0,819229/0,256957. Last1M đạt28,363080/0,819245/0,256672.
32đối chiếu chuẩn+21mục bổ sung đạt. Pending935k đã xử lý,14validation mới đưa history lên201mốc0..1M.
749artifact trước đó giữ nguyên hash; source reader/execution/model/scheduler/config khớp.

Phiên04 mất5.541,74s, khoảng1giờ32phút; tổng wall bốn phiên117.438,68s, khoảng32giờ37phút.
Đây là counter các phiên thực tế, không phải benchmarkA/B hoặc GPUactive thuần.
Dừng training baseline, giữ best995k/last1M và các gói gốc; chưa chốt cải tiến hoặc recipe SRGAN tiếp theo.
Công cụ audit báo recipe_complete=True/next_validation=None sau khi chấm xong1M;
7caseCPU của công cụ kiểm đạt, không thay notebook hoặc chạy lại model.

## Lịch sử sửa dữ liệu

16/11 sửa dò HR lồng lớp và LR alias *_X4; [audit](../../outputs/code_audit/lesson24_data_path_fix_audit.json).
20/11 từng thêm cache/journal/header/CRC; [audit lịch sử](../../outputs/code_audit/lesson24_data_cache_fix_audit.json).
Theo yêu cầu mới của người dùng, bản hiện hành loại bỏ các vòng rà đó và các bài preflight.
Các audit bàn giao ban đầu không mô tả đường chạy hiện tại.
