# Bàn giao baseline Modified SRResNet mới

Ngày soạn: 16/11/2026. Phê duyệt cấu hình ở
[quyết định baseline](../decisions/2026-11-16-srresnet-baseline-rebuild.md).

## Vị trí trong project

Ta đang xét lại việc xây dựng **SRResNet và SRGAN**. Hiện làm baseline MSRResNet noBN
từ đầu; chưa thiết kế/chạy lại SRGAN mới. Kết quả cũ được giữ làm lịch sử.
Notebook mới: [Lesson24](../../lesson_24_msrresnet_baseline_kaggle.ipynb).

Đây là baseline reconstruction theo recipe nguồn có điều chỉnh data/sampler;
không phải reproduction hoàn toàn hoặc lời hứa đạt model zoo.
Không thêm EMA/FFT/VGG/GAN vào lượt baseline đã chốt.

## Trình tự người dùng chạy

1. Import notebook vào Kaggle; gắn DIV2K training HR/LR Bicubic×4. Chọn T4, bật Internet cho LPIPS lần đầu.
2. Mục1: fresh để RESUME_FROM=None. Có đường dẫn ghi đè nếu nhiều bản dữ liệu; không nạp checkpoint cũ.
3. Mục2–4: kiểm800cặp, xem crop, xác nhận model/split/recipe và update0 hoặc update resume.
4. Mục5: chạy preflight trên model riêng; kiểm forward/backward và save/load so với chạy liền.
5. Mục6: chạy kiểm direct/tiled, core256/64, LPIPS CPU/backend. Nếu không đạt, gửi output, không nới ngưỡng.
6. Mục7: hoàn tất validation0 (hoặc validation pending của checkpoint resume).
7. Đọc kết quả kiểm tra rồi đổi RUN_LONG_TRAINING=True ở mục8 để chạy lượt chính.
8. Sau khi dừng chủ động hoặc có lỗi/ngắt, dùng mục9 xuất gói từ last đã commit.
   Tải ZIP và kiểm file đã tải, hoặc lưu version Kaggle có output và xác nhận file hiện diện.

Không đổi batch/crop/precision để chữa OOM trong cùng lượt. Báo lỗi và thống nhất phương án trước.
Mặc định chạy cả notebook với cờ dài=False chỉ làm setup/preflight/validation và xuất gói, không train1M.
Preflight vẫn có các update thử trên model riêng khi **người dùng** thực thi; lượt chính không tiến.

## Nối phiên

- Mỗi phiên ghi thư mục vật lý mới; logical_run_id giữ nguyên khi resume.
- Last định kỳ1.000update; validation5.000update có cờ pending và commit sau đủ50ID.
- Chọn RESUME_FROM là last.pt hoặc ZIP Lesson24 mới nhất đã lưu, không là best.pt inference.
- Checkpoint chứa model, Adam, scheduler, update, history/best, RNG và next_sample_index.
- Lấy mẫu theo chỉ số toàn cục không phụ thuộc trạng thái worker prefetch; đây là adaptation của project.
- Khi có lỗi/ngắt bất ngờ trong training, không tiếp tục RAM; restart kernel và nạp last đã commit.
- Last chứa bản best để phục hồi best.pt/file metadata khi thao tác ghi file phụ bị ngắt.
- Các folder preview dở có thể tồn tại; chỉ dùng validation được dẫn trong history đã commit để kết luận.
- Khác phần cứng/phiên bản không được hứa bitwise. Code kiểm recipe/catalog/update trước khi nối.
- Mốc10,5giờ tính từ setup notebook; nếu GPU đã chạy lâu trước setup, cần chừa thêm thời gian.
  Đây là mốc vận hành phiên; không dừng baseline vì đã dùng hết một phiên.

## Protocol và nguồn

- Primary:50ảnh nội bộ, RGBfloat clamp[0,1], PSNR, Gaussian SSIM mean full map và LPIPS AlexNet0.1 toàn ảnh.
- Secondary:PSNR RGBuint8 crop4; không dùng nó thay primary để chọn best hoặc so lẫn bảng.
- Preview0007/0518/0575 có thể chỉnh trong cell setup; không gọi là mẫu ngẫu nhiên đại diện toàn tập.
- Model/helper/scheduler trích BasicSR b638e0e; AST đối chiếu nguồn, bỏ namespace helper duy nhất.
- Loss mean theo log001. Nguồn/codehash/license được lưu trong notebook và gói kết quả.
- Full-image crop sampling750/50 khác subimages800 của nguồn. Catalog kiểm tên/kích thước/số byte,
  không phải hash nội dung toàn800ảnh; resume phải gắn đúng dataset, không chỉ một bộ ảnh cùng tên.

## Trạng thái bàn giao

**Đã làm:** soạn notebook và tài liệu; kiểm schema/cú pháp, AST model/helper/scheduler so nguồn;
rà tĩnh vị trí sampler, ranh giới update/validation và gói resume.
[Audit tĩnh](../../outputs/code_audit/lesson24_static_delivery_audit.json) ghi hash notebook và phạm vi kiểm tra.

**Chưa làm:** chạy bất kỳ cell, tạo/nạp model, forward/backward, thử resume thực thi,
đo trên T4, validation hoặc training của baseline mới. Những kiểm tra trong mục5–7 chờ người dùng chạy.

Hoàn tất1M rồi cùng đọc đường học/ảnh trước khi quyết định refinement, cải tiến hoặc SRGAN mới.
Không tự dùng0,02dB làm early stopping vì ngưỡng này chưa được chốt.

## Sửa nhận diện thư mục dữ liệu ngày16/11

Người dùng báo AssertionError tại prepare_data, countsHR/LR bằng0 dù đã gắn dữ liệu.
Ảnh Input xác nhận HR nằm ở DIV2K_train_HR/DIV2K_train_HR và thư mục LR ngoài có tên
DIV2K_train_LR_bicubic_X4. Code cũ chỉ tìm hai thư mục con chuẩn cùng cấp rồi fallback ZIP;
counts0là số ảnh lấy từZIP, không chứng minh bộ ảnh đã giải nén bị thiếu.

Đã sửa riêng cell code mục2: tìm thư mục thực sự chứa tênPNG đúng mẫu, hỗ trợ lồng nhiều lớp,
LR chuẩn/X4 hoặc tên *_X4, loại bản trùng và không tự chọn nếu có nhiều bộ ảnh.
Nếu cần chỉ rõ từng thư mục, đặt cả HR_DIR_OVERRIDE và LR_DIR_OVERRIDE trước code mục2.
Cell mới dùng globals().get cho hai biến tùy chọn nên vẫn chạy được với setup cũ.

Người dùng thay cell code mục2 từ notebook mới vào Kaggle, chạy lại mục2 rồi tiếp tục.
Lỗi đang ở bước tìm dữ liệu; không cần chạy lại cell khởi tạo model chỉ để sửa đường dẫn.
Giữ toàn bộ cell/output còn lại; cấu hình, sampler, model và training không đổi.

8kiểm tra helper trên thư mục giả đạt; schema/cú pháp đạt. Không thực thi cell notebook,
decode ảnh, model hoặc training trong lượt sửa. [Audit sửa đường dẫn](../../outputs/code_audit/lesson24_data_path_fix_audit.json).
Chưa có xác nhận người dùng chạy thành công lại trên Kaggle.

## Sửa cache và tiến độ mục2 ngày20/11

Người dùng báo mục2 chạy lâu và đồng ý sửa. Code cũ dò cây Input nhiều lần, tạo thư mục
giải nén mới mỗi lần chạy cell và không hiện tiến độ trong lúc đọc/ghi dữ liệu.
Chưa có log thời gian từng bước của Kaggle để kết luận bước nào chậm nhất trong phiên người dùng.

- Dò Input một lượt; báo bước, đường dẫn, số ảnh và thời gian với flush, hạn chế in quá dày.
- ZIP dùng cache theo định danh nguồn và danh sách member/size/CRC; không hash lại toàn ZIP mỗi lần.
- Ghi ảnh qua file .part rồi mới đổi tên sau khi đọc đủ và CRC ZIP đạt. Journal giữ các ảnh đã xong.
- Chạy lại tiếp tục phần thiếu; thư mục data_* của cell cũ có thể dùng lại sau kiểm CRC từng ảnh.
- Header nhớ theo path/size/mtime; metadata thay đổi sẽ mở kiểm lại RGB/kích thước×4.
  Cách tính catalog, sampler/Dataset, split và recipe không đổi. Đây không phải kiểm hash nội dung toàn ảnh.
- Cache nằm trong /kaggle/temp/lesson24; có thể mất khi sang phiên mới. Lần đầu vẫn cần đọc/ghi dữ liệu.

**Áp dụng trong phiên đang mở:** Interrupt riêng cell mục2 nếu đang chạy; không restart phiên.
Thay toàn bộ code cell mục2 bằng [cell thay thế](../../deliverables/kaggle/lesson24_section02_replacement.txt)
hoặc cell tương ứng trong notebook mới rồi chạy lại mục2. Không cần tải lại ZIP Input hoặc chạy lại mục4
để áp dụng sửa dữ liệu. Chờ dòng “Mục2 hoàn tất” rồi tiếp tục các mục chưa chạy.

Đã đồng bộ Lesson24 chuẩn và bản phiên01, giữ outputs và cell khác.
19kiểm tra helper riêng trên PNG/ZIP nhỏ đạt: cache đầy đủ, ngắt/tiếp tục, cache cũ, ảnh hỏng,
CRC ZIP lỗi, ảnh trùng/thiếu, header thay đổi và layout lồng lớp. Kiểm schema/cú pháp và AST sampler đạt.
Không chạy cell notebook, model, forward/backward, training hoặc benchmark Kaggle.
[Audit hiện tại](../../outputs/code_audit/lesson24_data_cache_fix_audit.json);
[mã kiểm tra](../../tests/test_lesson24_data_setup.py). Chờ người dùng chạy lại để xác nhận thời gian thực tế.
