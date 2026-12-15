# Image Super-Resolution ×4

Project #28 thuộc học phần IT3320E, theo hướng Application Track.
Đích đến là ứng dụng nhận ảnh RGB, upscale ×4 và cho phép xem, tải kết quả.
Ứng dụng hiện tập trung vào Bicubic, SRResNet và SRGAN. Thử nghiệm phục hồi mặt đã tạm dừng.
Đề chính thức đã được đối chiếu; luồng giao diện và Bicubic là cách nhóm cụ thể hóa đề.

## Bộ bàn giao cho giảng viên

Bắt đầu từ [submission/README.md](submission/README.md): source web, notebook24/25,
checkpoint, mẫu LR/HR, kết quả đã có và tài liệu chạy/đọc code nằm trong một thư mục riêng.
Đã [chốt SRGAN145k và phạm vi sản phẩm](docs/decisions/2026-12-11-final-model-freeze.md); [dàn ý báo cáo/slide](docs/REPORT_SLIDES_PLAN.md). Báo cáo, slide và kiểm bộnộp còn theo
[checklist](submission/CHECKLIST.md). Các bản nghiên cứu gốc không bị di chuyển hoặc xóa.
[Bản đồ workspace](docs/WORKSPACE_MAP.md) phân biệt phần nộp, nghiên cứu và dữ liệu lớn.
Tạo lại bản sao sau khi sửa source gốc bằng `python tools/build_submission.py`.
Đã có [đánh giá100ảnh và latency/memory](docs/reviews/2026-12-10-final-evaluation.md); [cách chạy tự động](docs/AUTOMATED_EVALUATION.md).

## Bắt đầu đọc

| Cần tìm | Tài liệu chuẩn |
| --- | --- |
| Mục tiêu, phạm vi và tiêu chí hoàn thành | [plainning.md](plainning.md) |
| Đề chính thức, số trang và phần nhóm tự chọn | [Yêu cầu project](docs/PROJECT_REQUIREMENTS.md) |
| Trạng thái hiện tại và việc tiếp theo | [PROGRESS.md](PROGRESS.md) |
| Quy tắc cho agent và đường dẫn đọc tiếp | [AGENTS.md](AGENTS.md) |
| Vai trò assistant và cách hướng dẫn | [TEACHING_GUIDE.md](TEACHING_GUIDE.md) |
| Checkpoint, kết quả và nguồn kỹ thuật | [Danh mục mô hình](docs/MODELS.md) |
| Chuẩn bị dữ liệu chữ Latin trênKaggle để fine-tune sau | [HierText ×4](training/text_sr/README.md) |
| Quy trình nhận output và danh mục lượt chạy mới | [Quản lý output](docs/OUTPUTS.md) |
| Mở web local, chọn ảnh và tải kết quả | [Hướng dẫn web local](docs/LOCAL_WEB.md) |
| Lý do các quyết định đã thay đổi | [Quyết định](docs/decisions/README.md) |
| Nhật ký cũ và lộ trình học ban đầu | [Lịch sử](docs/history/README.md) |

## Cấu trúc workspace

- `lesson_*.ipynb` chứa bài học, kiểm tra và thực nghiệm theo từng giai đoạn.
- `data/DIV2K/` chứa cặp ảnh HR/LR.
- `data/splits/` chứa manifest chia tập.
- `outputs/` chứa checkpoint, log, ảnh và báo cáo kiểm tra.
- `docs/` chứa danh mục kỹ thuật, quyết định và lịch sử.
- `local_sr/` chứa web local và suy luận SRResNet/SRGAN/Bicubic.
- `tmp/` chứa công cụ hỗ trợ nội bộ theo từng công việc.

## Cách sử dụng hiện tại

Workspace đang có notebook và checkpoint đã chạy thực tế.
Trạng thái lựa chọn model và mức hoàn thiện ứng dụng được ghi ở PROGRESS.md.
Đã hoàn tất baseline Modified SRResNet noBN1Mupdate trên Kaggle T4 qua bốn phiên.
[Lesson24](lesson_24_msrresnet_baseline_kaggle.ipynb) và [hồ sơ/tổng kết](docs/runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md)
ghi last1M/pending=False, best995k đạtPSNR28,364258/SSIM0,819229/LPIPS0,256957 trên50ảnh nội bộ.
Giữ best995k làm mốc so sánh. Kết quả cũ giữ làm lịch sử.
[Notebook25](lesson_25_msrgan_kaggle.ipynb) đã [hoàn tất400k](docs/runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_completion400k.md): last400k/pending=False, best vẫn145k; không cần nối thêm lượt này.
[Hướng dẫn Kaggle](docs/experiments/lesson25-msrgan-kaggle.md) dùng lại DIV2K Input24 và gói khởi tạo riêng.
Chọn notebook theo công việc đã thống nhất và dùng môi trường Python của project.
Đọc phần setup, đường dẫn và hành vi khởi tạo/resume trước khi chạy cell.
Mở [start_local_web.cmd](start_local_web.cmd) để chạy web tại `http://127.0.0.1:8765`.
Web mặc định dùngSRGAN145k, xemtrước–sau bằngthanhkéo và tảiPNG. Không cần chọn tên mô hình.
Mục **So sánh phương pháp · nâng cao** giữcheckbox SRResNet995k/SRGAN145k/Bicubic để đốichiếu.
Không cần setupGFPGAN/CodeFormer. Launcher dùng Python chính, không tự chọn môi trường thử nghiệm mặt.
Theo yêu cầu10/12, đã bỏ phục hồi mặt khỏi luồng chính; mã/trọng số/bằng chứng cũ vẫn được giữ.
Ảnh LR khớp tên/pixel trong data tự hiện thêm HR để so sánh.
SRGAN đã có bằng chứng suy luận/jobPNG/HTTP thật trênCUDA; kết quả thử nghiệm mặt lưu riêng như lịch sử.
[Hướng dẫn và giới hạn đã kiểm tra](docs/LOCAL_WEB.md).

## Nguyên tắc tài liệu

File ở thư mục gốc giữ ngắn và dẫn tới chi tiết theo nhu cầu.
Mỗi loại thông tin có một tài liệu chuẩn để cập nhật.
Kết quả và lập luận kỹ thuật chi tiết được dẫn tới artifact tương ứng.
Nhật ký lịch sử được đọc theo câu hỏi đang cần giải quyết.
