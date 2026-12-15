# Bản đồ workspace và bộ nộp

Cập nhật 10/12/2026. Mục đích: tách bộ bàn giao để giảng viên đọc/chạy được, giữ lịch sử nghiên cứu.
Không xóa hoặc di chuyển bản gốc vì notebook, tài liệu và web còn tham chiếu nhiều đường dẫn hiện tại.

## Điểm bắt đầu

- **Giảng viên:** [submission/README.md](../submission/README.md).
- **Tiếp tục phát triển:** source tại root hiện tại, sau đó tạo lại bộ bằng `python tools/build_submission.py`.
- **Trước khi nộp:** [submission/CHECKLIST.md](../submission/CHECKLIST.md).

`submission/` là bản sao được chọn lọc, không tự đồng bộ khi sửa file gốc.
Script tạo bộ dừng khi phát hiện bản nộp đã có chỉnh tay/file mới để tránh ghi đè.
Không dùng một bản ZIP/snapshot cũ để kết luận rằng source mới đã được kiểm tra.

## Phân loại toàn bộ phần công việc

| Vị trí gốc | Vai trò | Cách xử lý khi nộp |
| --- | --- | --- |
| `local_sr/` và `start_local_web.cmd` | Ứng dụng chính | Chọn source web chính vào `submission/source/`; không kèm module/UI mặt |
| `lesson_24_*.ipynb`, `lesson_25_*.ipynb` | Hai notebook huấn luyện chính | Kèm nguyên notebook và snapshot code từ Output đã chạy |
| `lesson_01_*.py`, notebook02–23, `test.ipynb` | Bài học, thử nghiệm, chẩn đoán trước baseline hiện tại | Giữ ở workspace nghiên cứu, không kèm bộ nộp chính |
| `data/DIV2K/` | Dataset đầy đủ khoảng8,1GiB | Chỉ kèm ba cặp mẫu; cung cấp nguồn/cách tải toàn bộ |
| `data/splits/` | Manifest750/50 | Kèm và đối chiếu với split trong Output đã chạy |
| `outputs/runs/` | Các phiên huấn luyện hiện hành và ZIP gốc | Chọn hai bestG, history/config/runtime, metric/preview tốt nhất và source snapshot |
| `outputs/lesson_*`, `phase_01_bicubic/` | Kết quả bài học/thử nghiệm cũ | Giữ để truy vết, không gom vào kết luận chính |
| `outputs/local_web/` | Các ảnh/job người dùng đã chạy | Không kèm toàn bộ lịch sử upload hoặc PNG sinh ra |
| `outputs/local_web_validation/` | Bằng chứng kiểm web, gồm cả thử nghiệm cũ | Chọn ảnh giao diện và JSON kiểm thanh kéo; ghi rõ fixture/thực tế |
| `outputs/pretrained/` | Trọng số bên ngoài, có cả phần thử nghiệm mặt | Không kèm toàn bộ; VGG cần cho GAN nằm trong gói khởi tạo riêng |
| `outputs/code_audit/`, `research/`, `srgan_reference_*`, `visualizations/` | Rà soát, nguồn tham chiếu và hình nghiên cứu | Chọn thông tin provenance trong tài liệu, không chép tất cả output |
| `outputs/kaggle_transfer/`, `notebook_backups/` | Gói chuyển Kaggle, bản sao notebook | Giữ ngoài bộ nộp |
| `deliverables/kaggle/` | Input train và gói hỗ trợ | Kèm gói best995k/VGG khoảng86MB; không kèm ZIPdataset3,78GB hoặc bản nháp thaycell |
| `docs/` | Quyết định, review, hồ sơ phiên và lịch sử | Tóm thành sáu tài liệu dễ đọc trong `submission/docs/`, giữ tài liệu gốc làm lịch sử |
| `tools/` | Công cụ audit/build/setup/kiểm UI | Công cụ nội bộ giữ tại workspace; bộ source kèm mã thực thi huấn luyện và test phù hợp |
| `tests/` | Kiểm web, reader, notebook và thử nghiệm mặt | Kèm ba file test web chính; không kéo phụ thuộc thử nghiệm mặt vào bộ nộp |
| `tmp/` | Script/nháp hỗ trợ theo từng việc | Không nộp; chưa xóa vì chưa kiểm từng file có thể tái tạo được |
| `setup_gfpgan.cmd`, `setup_codeformer.cmd`, `requirements-gfpgan.txt`, môi trường mặt | Module tạm dừng | Giữ tại workspace, không kèm bộ nộp |
| `IT3320E-IT-E15-2026-06-21-23-22.docx` | Tài liệu học phần gốc | Giữ tham khảo; không tự coi là báo cáo cuối của nhóm |
| `AGENTS.md`, `PROGRESS.md`, `plainning.md`, `TEACHING_GUIDE.md` | Điều phối nghiên cứu và làm việc | Không cần giảng viên đọc các nhật ký này để chạy bộ nộp |

Không có giấy phép xóa dữ liệu trong yêu cầu sắp xếp này. Dọn dung lượng vật lý là bước riêng,
cần phân biệt ZIPgốc, checkpointresume và cache trước khi xóa.

## Tài liệu trong bộ nộp

`README.md` dẫn đường; `docs/SETUP.md` để chạy; `ARCHITECTURE.md` để đọc code;
`DATASET.md` để hiểu dữ liệu; `TRAINING.md` để train lại; `EVALUATION.md` để xem bằng chứng;
`SOURCES.md` để truy nguồn và giấy phép. `CHECKLIST.md` ghi phần chưa hoàn tất.
Không thêm CONTRIBUTING/CHANGELOG hoặc nhật ký dài khi chưa phục vụ nhu cầu đọc/nộp hiện tại.
