# Trạng thái hiện tại

Cập nhật ngày16/11/2026. Đây là bản bàn giao để tiếp tục công việc.
Mục tiêu và tiêu chí chuẩn ở [plainning.md](plainning.md).
Vai trò và cách cộng tác ở [TEACHING_GUIDE.md](TEACHING_GUIDE.md).

## Nguồn yêu cầu đã xác minh

Đã nhận và đọc PDF đề chính thức: Application Track trang1, Topic28 trang7, bài nộp trang15.
Đối chiếu ở [PROJECT_REQUIREMENTS.md](docs/PROJECT_REQUIREMENTS.md).
K1–K7 là tiêu chí của nhóm; giao diện/Bicubic/split là lựa chọn triển khai, cải tiến sau baseline là tự chọn.
Không đổi trạng thái model hay xác nhận kết quả mới từ việc cập nhật tài liệu.

## Việc cần tiếp tục

**Ưu tiên hiện tại: quay lại SRResNet, khảo sát cấu hình DIV2K Bicubic×4 trước khi train mới.**
Người dùng muốn chọn bản nền có căn cứ và khảo sát cải tiến để thử sau baseline.
[Khảo sát ngày16/11](docs/research/2026-11-16-srresnet-div2k-x4-survey.md) đã đối chiếu nguồn/config/log và kỹ thuật bổ sung.
Ứng viên khuyến nghị là BasicSR Modified SRResNet; chưa được chọn thay cho bản cóBN.
Chưa chốt kiến trúc, ngân sách hoặc recipe chạy; chưa soạn notebook/training SRResNet mới.
Người dùng trước đó đã yêu cầu báo cáo rà soát toàn quy trình SRResNet/SRGAN và vấn đề cốt lõi.
[Báo cáo ngày16/11](docs/reviews/2026-11-16-process-and-configuration-review.md) đã soạn từ code/log/audit hiện có.
Nhận định chính: thiếu liên kết từ căn cứ cấu hình, câu hỏi, ngân sách đến tiêu chí chọn/dừng.
Đề xuất trong báo cáo chưa là kế hoạch đã chốt; chưa quyết định train lại/train thêm hoặc đổi nguồn.
Trước khi soạn notebook/thí nghiệm mới, assistant phải trình bày hướng và chờ người dùng đồng ý.

**Phần SRGAN còn mở, giữ làm bằng chứng khi quay lại sau lựa chọn nền SRResNet.**
B260/B833 còn sọc trong ảnh đã xem và chưa được người dùng chốt làm bản cuối.
Đây là nhận định thị giác trên các trường hợp đã xem, mức lỗi chấp nhận được còn cần thống nhất.

- Kiểm tra một nguồn triển khai và checkpoint tương ứng có provenance rõ, đúng preprocessing.
- Đã tải G/log MSRGAN400k từ kho BasicSR, lưu SHA256 và kiểm tra tĩnh. Chưa chạy pipeline mới.
- Đã resolve b638e0e và đối chiếu tĩnh preprocessing/model/loss/đường inference lịch sử; không EMA.
- K3 còn thiếu bằng chứng thực thi, chất lượng và quyết định chọn; chưa chốt model cuối.
- [Lesson23](lesson_23_basicsr_msrgan_checkpoint_preview.ipynb) đã soạn trước khi thống nhất hướng; chưa được chọn làm bước tiếp.
- Chọn bộ ảnh đại diện và tiêu chí chất lượng để đóng K3/K4 với phạm vi hữu hạn.
- Đề xuất giải pháp cùng bằng chứng, chi phí và điều kiện hoàn thành.
- Tiếp theo là tích hợp inference và giao diện cho pipeline end-to-end.

## Tiến độ theo tiêu chí

| Mã | Trạng thái | Bằng chứng và khoảng trống |
| --- | --- | --- |
| K1 | Chưa đạt | Có notebook xem ảnh, chưa thấy ứng dụng end-to-end |
| K2 | Chưa đạt | Có baseline và hai model tự train, chưa tích hợp ba phương pháp qua giao diện |
| K3 | Chưa đạt | Có checkpoint và đối chiếu nguồn, chưa chọn SRGAN cuối |
| K4 | Chưa đạt | Có metrics nội bộ và ảnh, còn sọc/vân giả, mức chấp nhận chưa chốt |
| K5 | Chưa đạt | Có tiled inference và timing, chưa kiểm tra luồng ứng dụng/phạm vi hỗ trợ |
| K6 | Chưa đạt | Có notebook, checkpoint và provenance, chưa có gói hướng dẫn ứng dụng đã kiểm tra |
| K7 | Chưa đạt | Có ảnh/audit rời, chưa thấy báo cáo tổng hợp, slide và demo cuối |

Trạng thái này dựa trên workspace và kết quả đã báo. Các thành phần đã có vẫn được dùng để hoàn thành K1–K7.

## Thành phần đã có bằng chứng

- Môi trường local GPU và Kaggle đã chạy thực nghiệm.
- Đủ800 cặp train và100 cặp official, manifest750/50 và pipeline paired crop/augmentation.
- Bicubic và bộ metric trên50 ảnh validation nội bộ.
- SRResNet đã train800 epoch, best792, checkpoint và ảnh kiểm tra.
- SRGAN B đã đến833 epoch,19.992 update/mạng, có state resume.
- Đối chứng A/B cùng trace dữ liệu đến30 epoch.
- Một crop đối chiếu checkpoint TensorLayer và kiểm tra forward parity trên input nhỏ.
- Tài liệu đã phân vai, có bản lưu nguyên gốc và đường dẫn đọc tiếp.

Checkpoint, điểm số, báo cáo và giới hạn từng phép so tra tại [MODELS.md](docs/MODELS.md).

## Những điều cần tránh diễn giải nhầm

- B833 là best LPIPS của lesson21, lựa chọn model cuối còn mở.
- Đề xuất chốt B260 ngay từ một crop TensorLayer đã được rút lại.
- TensorLayer so trên LR Bicubic của project, khác quy trình tạo LR của mã nguồn hiện công bố.
- Forward parity xác nhận phép tính inference trên mẫu kiểm tra.
- Lesson22 mới là đề xuất đã soạn, chưa có kết quả xác nhận hoặc quyết định chọn làm bước kế tiếp.
- Lesson23 mới kiểm tra cú pháp/cấu trúc, chưa nạp model hay có ảnh SR/metric mới.
- Kết quả trên100 ảnh official, benchmark chung ba phương pháp và ứng dụng chưa được xác nhận.

## Quyết định còn mở

- Model/checkpoint SRGAN cuối, bộ ảnh/crop đại diện và mức lỗi thị giác chấp nhận được.
- Nền SRResNet cóBN hay Modified noBN, recipe/lịch/budget và cải tiến đầu tiên sau baseline.
- Thiết bị, định dạng/kích thước ảnh hỗ trợ và thời gian xử lý chấp nhận được.
- Framework giao diện và cách chạy ứng dụng.

## Đọc thêm theo nhu cầu

- [Quyết định engineering ngày16/11](docs/decisions/2026-11-16-engineering.md).
- [Làm rõ nguồn yêu cầu sau khi nhận đề](docs/decisions/2026-11-16-official-project-requirements.md).
- [Checkpoint BasicSR400k và giới hạn xác minh](docs/references/basicsr_msrgan_400k_audit.md).
- [Rà soát pipeline](outputs/code_audit/srgan_pipeline_review_20261111.md).
- [Rà soát mục tiêu và tiến độ](outputs/code_audit/project_scope_review_20261116.md).
- [Nhật ký cũ và bản lưu trước tổ chức lại](docs/history/README.md).

Khi cập nhật, sửa trạng thái tương ứng và dẫn tới bằng chứng.
Chi tiết dài lưu trong báo cáo hoặc lịch sử để giữ bản bàn giao ngắn.
