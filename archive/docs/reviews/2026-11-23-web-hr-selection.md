# HR tham chiếu và chọn nhiều mô hình trên web

Ngày 23/11/2026. Người dùng yêu cầu hiện HR khi chọn ảnh từ data và tick nhiều mô hình tùy ý.
Code đã thêm hai tính năng này. Không đổi checkpoint, preprocessing của model hoặc notebook.

## Hành vi

- Ba checkbox SRResNet, SRGAN và Bicubic. Mặc định chọn SRResNet cùng SRGAN.
- Chạy đúng các phương pháp đã tick. Bỏ hết checkbox thì nút xử lý bị vô hiệu hóa.
- Với ảnh LR có tên chuẩn như `0001x4.png`, web kiểm tên, kích thước và toàn bộ pixel RGB với ảnh LR trong data.
- Khi khớp duy nhất một cặp, web hiện HR ngay sau bước chọn ảnh và tiếp tục giữ HR bên cạnh kết quả.
- Thứ tự so sánh là LR, kết quả các phương pháp đã chọn, rồi HR ở ngoài cùng bên phải.
- HR và kết quả dùng cùng mức phóng và vùng cuộn. Theo yêu cầu tiếp theo, tất cả ảnh nằm trên một hàng. Khung cuộn ngang khi không đủ chỗ.
- Ảnh ngoài data, ảnh trùng tên nhưng khác nội dung hoặc ảnh HR được chọn làm đầu vào không bị ghép HR sai.
- Ảnh không có HR vẫn được xử lý. HR phục vụ so sánh hình ảnh, chưa tính thêm metric.

Trình duyệt không cung cấp đường dẫn thật của file upload. Backend dùng tên file làm gợi ý và xác minh pixel.
Ảnh được sao chép ra ngoài data vẫn tìm được HR nếu tên và pixel giữ nguyên.
Đổi tên hoặc chỉnh sửa ảnh khiến tính năng tự tìm HR không nhận diện được.

## Dữ liệu và API

`DatasetReferences` chỉ đọc cặp train và valid bên trong `data/DIV2K`.
`ReferenceMatch` giữ ảnh HR đã căn theo output, ID, tập dữ liệu, nguồn LR/HR và crop nếu có.
HR phải đúng kích thước LR×4 hoặc dư dưới4pixel ở cạnh phải/dưới. Phần dư được cắt để giữ vùng so sánh.
Symlink trỏ ra ngoài data và tên file chứa đường dẫn không được dùng để đọc ảnh.
Web lưu bản HR trong thư mục job. Không sửa ảnh nguồn hoặc mở một route đọc đường dẫn tùy ý.

| API | Hành vi |
| --- | --- |
| `POST /api/reference?filename=0001x4.png` |Nhận bytes ảnh, trả reference hoặc null, không suy luận model |
| `GET /api/references/{preview_id}/hr.png` |Trả HR preview đã được ghi nhận trong phiên ứng dụng |
| `POST /api/jobs?methods=srresnet&methods=srgan&filename=0001x4.png` |Chạy đúng cặp SRResNet và SRGAN |
| `GET /api/jobs/{job_id}/hr.png` |Trả HR của job nếu đã ghép đúng |

API cũ với `mode` vẫn được giữ làm bộ chuyển đổi. Nội bộ job dùng tuple phương pháp cố định.
Health công bố tính năng mới để giao diện phát hiện backend cũ thay vì âm thầm chạy lựa chọn mặc định cũ.
Các request preview và job dùng chung kiểm tra upload, origin, định dạng và giới hạn kích thước.

## Kiểm chứng đã thực thi

- `python -m unittest discover -s tests -p test_local_sr_selection_reference.py -v`:8test đạt.
  Kiểm đủ7tổ hợp không rỗng, đúng pixel output của từng runner, HR preview trước inference,
  lưu HR và metadata, whitelist asset, ảnh cùng tên nhưng khác pixel, HR sai kích thước và ranh giới upload.
- Test đối chiếu ảnh thật train0001 và valid0801 với HR trong project đạt. Không chạy model để làm phép đối chiếu này.
- `python -m unittest discover -s tests -p test_local_sr_store.py -v`:2test hồi quy đạt,1test model thật được skip.
- Python compile, `node --check local_sr/static/app.js` và `git diff --check` đạt.
- Review comment độc lập không đề nghị thay đổi nào.

Các test endpoint gọi handler thật với Request và coroutine hoàn tất ngay, không mở socket.
Đây là kiểm hành vi backend, không thay cho HTTP hoặc kiểm bố cục trên trình duyệt.
Probe loopback bị chặn với WinError10013. Trình duyệt trả ERR_CONNECTION_REFUSED tại localhost8765.
Chưa xác nhận giao diện mới trong trình duyệt hoặc chạy lại model ở lượt sửa này.
Không chạy cell notebook, training hay benchmark.

## Lựa chọn triển khai

Model the Domain dẫn đến tuple phương pháp đã chọn và ReferenceMatch, tránh rải điều kiện tổ hợp trên các file.
Boundary Discipline dẫn đến kiểm tên và pixel ngay tại bước nhận ảnh để tránh ghép nhầm HR.
Laziness Protocol giữ luồng chọn file hiện có, không thêm bước chọn dataset hoặc đăng ký thư mục.
Prove It Works và Test Behavior, Not Implementation dẫn đến kiểm đủ tổ hợp output và cặp ảnh data thật.

Mở lại `start_local_web.cmd` để backend nạp code mới, rồi tải lại trang.

Git local chưa stage/commit được vì `.git/index.lock` bị từ chối quyền ghi. Không đổi quyền hoặc push.
