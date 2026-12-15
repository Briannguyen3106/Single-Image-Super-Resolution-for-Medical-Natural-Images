# Project guidance

## Bắt đầu mỗi công việc

Đọc [PROGRESS.md](PROGRESS.md), [plainning.md](plainning.md) và
[TEACHING_GUIDE.md](TEACHING_GUIDE.md) trước khi làm việc trong project.
Ba file này chứa trạng thái hiện tại, tiêu chí nghiệm thu và vai trò/cách cộng tác.

## Quy tắc bắt buộc

- Dạy bằng tiếng Việt, giải thích mục đích và vai trò trước cơ chế, công thức, code.
- Bài học/thí nghiệm được giao bằng `.ipynb`, người dùng chạy các cell.
- Không tự thực thi cell, training hoặc benchmark trừ khi người dùng yêu cầu rõ.
- Phân biệt câu hỏi lý thuyết với yêu cầu tuning hoặc mở thí nghiệm.
- Với vấn đề mới, research các trường hợp tương tự và cách giải quyết đã có trước khi đề xuất tự cải tiến; đối chiếu paper, repo, issue, code và checkpoint thực tế theo [quy trình](docs/ENGINEERING_WORKFLOW.md).
- Application Track ưu tiên giải pháp hiệu quả, thực thi và tích hợp được. Chỉ đề xuất tự thiết kế/fine-tune khi đã xác định khoảng trống của giải pháp sẵn có; tìm được dataset hoặc tên paper chưa đủ để chốt hướng.
- Trước notebook/thí nghiệm mới hoặc đổi hướng kỹ thuật, trình bày đề xuất và chờ người dùng đồng ý.
- Phân biệt yêu cầu chính thức, lựa chọn nhóm đã chốt và đề xuất; K1–K7 không phải rubric giảng viên.
- Dùng thư mục project này cho artifact và giữ sửa đổi/output của người dùng.
- Đọc bản mới nhất trước khi sửa notebook hoặc tài liệu.
- Chỉ cập nhật kết quả từ bằng chứng quan sát hoặc người dùng báo.
- Ghi rõ phần soạn code, kiểm tra tĩnh và phần đã thực sự chạy.
- Đề xuất train thêm phải gắn với tiêu chí còn thiếu, ngân sách và điều kiện kết thúc.
- Mọi triển khai tham chiếu cần đối chiếu cả preprocessing, model, loss và đường chạy thực tế.
- Giữ nguồn và định danh của code/cấu hình/checkpoint tái sử dụng.
- Khi người dùng cung cấp output đã tải, tiếp nhận theo [docs/OUTPUTS.md](docs/OUTPUTS.md); giữ gói gốc và phân biệt lượt train với phiên chạy.
- Dùng Git local để theo dõi thay đổi theo quy ước đã thống nhất.
- Push/publish và xóa dữ liệu cần yêu cầu rõ của người dùng.

## Đọc chi tiết theo nhu cầu

| Công việc | Đọc tiếp |
| --- | --- |
| Hiểu cấu trúc workspace | [README.md](README.md) |
| Đối chiếu đề chính thức và phạm vi nhóm chọn | [Yêu cầu project](docs/PROJECT_REQUIREMENTS.md) |
| Tìm checkpoint, metric, audit và nguồn kỹ thuật | [docs/MODELS.md](docs/MODELS.md) |
| Tiếp nhận, tổ chức và tra output tải về | [docs/OUTPUTS.md](docs/OUTPUTS.md) |
| Hiểu lý do lựa chọn/phạm vi thay đổi | [Quyết định](archive/docs/decisions/README.md) |
| Tra sự kiện, lỗi hoặc bài học cũ | [Lịch sử](archive/docs/history/README.md) |

## Duy trì tài liệu

- Mục tiêu và K1–K7 cập nhật ở plainning.md, trạng thái cập nhật ở PROGRESS.md.
- Vai trò/cách dạy cập nhật ở TEACHING_GUIDE.md, dữ liệu model cập nhật ở docs/MODELS.md.
- Quyết định quan trọng có lý do và nguồn bằng chứng trong docs/decisions/.
- Chi tiết lịch sử lưu riêng và được dẫn tới khi cần.
- Giữ các file hướng dẫn ở root dưới200 dòng, dùng câu ngắn và liên kết tới chi tiết.
- Bản lưu nguyên gốc và báo cáo kỹ thuật có thể dài hơn.
- Đường dẫn đọc thêm phải tồn tại và dẫn đúng nội dung được mô tả.
- Tài liệu nộp tập trung SRResNet/SRGAN; trình bày tuyến tính, ngắn gọn, không kể lại các hướng ngoài bản nộp.
