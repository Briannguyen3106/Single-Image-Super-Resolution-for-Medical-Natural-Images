# Gói Input và notebook Kaggle hiện tại

## File để dùng

- [ZIP Input3,78GB](lesson24_div2k_bicubic_x4_fresh_input.zip):800cặp DIV2K HR/LR Bicubic×4.
- [Manifest gói Input](lesson24_input_manifest.json): nguồn/hash/split750/50; không có checkpoint cũ.
- [Notebook24 chuẩn](../../lesson_24_msrresnet_baseline_kaggle.ipynb): fresh hoặc resume nhiều phiên.
- [Notebook phiên01](lesson24_session01_fresh.ipynb): cùng bản tối ưu, chỉ cho RESUME_FROM=None.

Gắn ZIP làm dataset/input trên Kaggle; chỉ giữ một bản ảnh HR/LR.
Notebook hỗ trợ cả PNG đã giải nén và ZIP còn nguyên. Gói dữ liệu đã kiểm trước khi giao;
không có vòng kiểm800ảnh/CRC/header hay bài preflight trong notebook hiện tại.
Bản Input không đổi sau tối ưu, không cần tải lại ZIP.

## Trình tự

1. Dùng toàn bộ notebook mới. Số mục đã đổi; thay riêng mục2 không đủ cho bản tối ưu toàn notebook.
2. Mục1: bản chuẩn mặc định RESUME_FROM='auto'; gắn đúng một Output mới nhất của lượt Lesson24.
   Nếu nhiều bản thì đặt đường dẫn cụ thể. Bản phiên01 riêng vẫn RESUME_FROM=None.
3. Chạy mục2–5 để chuẩn bị đường dẫn, model/resume và định nghĩa metric; không có train thử hoặc so backend.
4. Mục6 chỉ chấm khi pending: fresh validation0, resume hoàn tất thì bỏ qua.
5. Mục7: RUN_LONG_TRAINING=True để train/tiếp tục. Recipe và protocol giữ nguyên.
6. Mục8 xuất ZIP. Tải kết quả từ **Output**, không tải lại dữ liệu/model cũ trong **Input**.

Không chạy lại mục4 trong một lượt đang học. Nếu đã có training mới cần giữ thì nối checkpoint,
không để RESUME_FROM=None. Cache giải nén/RAM chỉ phục vụ phiên; có thể mất khi sang phiên mới.

## Baseline đã hoàn tất qua phiên04

Ngày22/11 đã nhận Output cuối1M/pending=False; toàn bộ validation cuối đã commit.
Best995k đạtPSNR28,364258/SSIM0,819229/LPIPS0,256957 trên50ảnh nội bộ.
Giữ best995k làm mốc baseline và last1M để truy vết. Không cần gắn Output để nối phiên05 hoặc sửa tổngupdate.
Notebook và bộ ảnh Input giữ nguyên. [Tổng kết/nguồn/checkpoint](../../docs/runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session04.md).
Các bước chạy/nối ở trên là hướng dẫn quy trình đã dùng; chưa chốt lượt thử mới hoặc recipe SRGAN.

[Code mục2 riêng](lesson24_section02_replacement.txt) chỉ để tra/copy cùng bản setup mới.
Không thay riêng cell này vào notebook cũ vì bản reader mới còn thay tham sốsetup, counter ở mục4 và training ở mục7.
Dùng toàn bộ notebook hiện tại để nối phiên.

## Hồ sơ

[Hướng dẫn đầy đủ](../../docs/experiments/lesson24-msrresnet-baseline.md).
[Quyết định tối ưu](../../docs/decisions/2026-11-20-lesson24-runtime-streamlining.md).
[Reader lossless](../../docs/decisions/2026-11-20-lesson24-lossless-reader.md).
[Rà soát nối phiên/T4](../../docs/decisions/2026-11-20-lesson24-kaggle-sessions.md).
[Audit hiện tại](../../outputs/code_audit/lesson24_session_runtime_audit.json): kiểm tĩnh/helper offline,
không chạy cell/model/training trong lần kiểm code. Kết quả T4 do người dùng chạy được dẫn ở trên.
