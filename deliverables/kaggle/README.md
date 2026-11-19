# Gói Input cho Notebook24

Người dùng làm rõ cần gói dữ liệu để gắn vào Notebook24 hiện có.
File chính: [lesson24_div2k_bicubic_x4_fresh_input.zip](lesson24_div2k_bicubic_x4_fresh_input.zip).
Định danh và kết quả kiểm tra: [manifest gói Input](lesson24_input_manifest.json).
Dung lượng ZIP:3.781.149.442byte, khoảng3,78GB (3,52GiB).

## Cách dùng gói dữ liệu

1. Tải ZIP lên Kaggle làm dataset/input và gắn vào Notebook24.
   Chỉ gắn một bộ DIV2K training HR/LR; không gắn thêm bộ ảnh trùng.
2. ZIP có800ảnh HR và800ảnh LR Bicubic×4; chia750/50 theo manifest seed42 đã chốt.
   Không chứa checkpoint hoặc kết quả của lượt cũ. Không có100ảnh official validation.
3. Notebook24 nhận được cả thư mục đã giải nén và ZIP giữ nguyên trong Input.
   Giữ DATA_ROOT_OVERRIDE=None để dò tự động khi chỉ có một bộ ảnh.
4. Phiên đầu giữ RESUME_FROM=None. Mục4 phải báo đã hoàn tất0update.
   Gói dữ liệu không quyết định resume; biến RESUME_FROM quyết định có nạp checkpoint hay không.
5. Chạy kiểm tra mục5–7 rồi bật training dài theo hướng dẫn Notebook24.
   Khi xuất kết quả, tải ZIP trong **Output**, không lấy lại ZIP dữ liệu trong **Input**.

Gói giữ nguyên file PNG từ data/DIV2K. Đã kiểm tên/số cặp, header PNG/RGB, kích thước×4,
manifest750/50, SHA256 từng ảnh và CRC toàn ZIP; không decode toàn bộ ảnh hoặc chạy model.

## Khi mục2 chạy lâu hoặc cần chạy lại

Đã sửa ngày20/11 để báo tiến độ và dùng lại/tiếp tục phần giải nén đã xong.
Trong phiên Kaggle đang mở, Interrupt riêng cell mục2 nếu cần; không restart phiên.
Chép toàn bộ [code thay thế mục2](lesson24_section02_replacement.txt) vào cell code mục2 rồi chạy lại.
Không cần tải lại ZIP Input hoặc chạy lại cell khởi tạo model. Lần chuẩn bị đầu vẫn cần đọc dữ liệu;
cache tạm có thể mất khi sang phiên mới. Xem [phạm vi kiểm tra bản sửa](../../outputs/code_audit/lesson24_data_cache_fix_audit.json).

## Bản notebook phiên01 bổ sung

Ngày chuẩn bị:20/11/2026. Người dùng yêu cầu bản chạy baseline từ đầu.
[File nhập](lesson24_session01_fresh.ipynb) là bản bàn giao riêng từ
[Lesson24 chuẩn](../../lesson_24_msrresnet_baseline_kaggle.ipynb), giữ nguyên recipe đã chốt.
Chỉ thêm lời hướng dẫn và assert RESUME_FROM=None trước khởi tạo lượt.

## Làm rõ gói gửi nhầm

Người dùng xác nhận results.zip vừa gửi lấy từ Input đã tải lên cho SRResNet cũ.
Gói đó có metadata resume từ234, history1–484; không phải bằng chứng của phiên baseline mới.
Đã bỏ bản sao và bản giải nén vừa nhập khỏi project theo yêu cầu; giữ nguyên file nguồn Downloads.
Không cần chạy lại phiên mới chỉ vì gói gửi nhầm. Kiểm tra đúng Output của phiên mới trước.

## Nếu bắt đầu baseline từ đầu

1. Tạo notebook Kaggle và dùng **Import Notebook** để nhập file .ipynb ở trên.
   Đây là notebook để thực thi, không phải ZIP checkpoint để gắn trong Add Input.
2. Trong **Add Input**, gắn bộ ảnh DIV2K training HR và LR Bicubic×4.
   Không cần gói kết quả/resume cũ. Giữ RESUME_FROM=None.
3. Chọn T4, bật Internet khi cần tải phụ thuộc/LPIPS; chạy setup và mục2–4.
   Mục4 phải báo **đã hoàn tất:0update**; đường output thuộc lesson_24_msrresnet.
4. Chạy preflight, kiểm metric và validation0 ở mục5–7. Đây là đo trước lượt học chính.
5. Sau khi các kiểm tra đạt, đặt RUN_LONG_TRAINING=True ở mục8 và chạy cell đó.
   Update1 là bước học chính đầu tiên; không dùng số epoch của notebook cũ để đọc tiến độ.
6. Mục9 xuất ZIP từ checkpoint đã lưu. Tải ZIP trong **Output** của phiên hiện tại,
   không tải gói checkpoint cũ trong Input. Tên ZIP Lesson24 bắt đầu bằng lesson24_.
7. Phiên tiếp theo dùng Lesson24 chuẩn, nạp last.pt hoặc ZIP mới xuất từ chính lượt này.
   Bản phiên01 cố ý chặn nạp checkpoint để tránh nhầm; không dùng nó để nối phiên.

## Kiểm tra bàn giao

- 21cell,10cell code; schema và cú pháp đạt; outputs trống, execution_count=None.
- Bản phiên01 thêm hướng dẫn cell0 và chốt ở cell9 so với nguồn; mục2 được sửa đồng bộ cả hai bản ngày20/11.
- Model, data/split, loss, optimizer, scheduler và code training/export không đổi.
- Cờ training dài mặc địnhFalse. Chưa thực thi cell, model, training hoặc benchmark.
- [Audit bàn giao ban đầu](../../outputs/code_audit/lesson24_session01_fresh_static_audit.json);
  [audit và SHA256 hiện tại sau sửa mục2](../../outputs/code_audit/lesson24_data_cache_fix_audit.json).

Hướng dẫn đầy đủ tại [bàn giao Lesson24](../../docs/experiments/lesson24-msrresnet-baseline.md).
