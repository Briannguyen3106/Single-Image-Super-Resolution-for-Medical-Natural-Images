# Đánh giá và cập nhật tài liệu tự động

Phạm vi script/bảng dưới đây là baseline SRResNet995k và SRGAN145k đã đánh giá10/12. Web hiện mặc định G fine-tune mặt20k; cần rà/bổ sung model đó trước khi dùng pipeline cũ cho báo cáo cuối. [Bàn giao hiện tại](REPORT_HANDOFF.md).

Tác vụ này đánh giá hai checkpoint hiện có, không train, không đổi model web, không mở lại module mặt.
Theo yêu cầu10/12, script lưu log/kết quả vào file và chỉ in tổng kết cuối để tránh đọc output liên tục.

## Chạy một lệnh từ workspace

```powershell
python tools/run_final_evaluation.py
```

Đầu vào mặc định là `data/DIV2K/` với đủ100cặp0801–0900, checkpoint web hiện hành và
bằng chứng50ảnh nội bộ trong bộ bàn giao. Dependencies ở `requirements-evaluation.txt`.
Không tự cài/sửa môi trường. Nếu dùng môi trường khác, kiểm bảnTorch/CUDA tương thích.

Luồng tự động:

1. Tính lại trung bình từCSV50ảnh và đối chiếu history; lấy thêm Bicubic cùngprotocol từ gói khởi tạo.
2. Processbenchmark riêng đo đường suy luận web ở64/128/256LR, batch1, warm-up2, lặp5.
3. Processquality riêng tínhPSNR/SSIM/LPIPS cho đủ100ảnh, ba phương pháp cố định.
4. Sinh tài liệu đánh giá từJSON/CSV; kiểm ID/signature và trung bình trước khi render.
5. Tạo lại `submission/`, đưa code đánh giá, bảngCSV/JSON và crop minh họa vào bộ nộp.

Đường dẫn output khác có thể đặt bằng `--output outputs/evaluation/another_run`;
dataset khác vị trí dùng `--data-root "D:\datasets\DIV2K"`.

## Khi chỉ cần tạo lại tài liệu từ kết quả đã xong

```powershell
python tools/run_final_evaluation.py --reuse-completed
```

Lệnh này không suy luận lại; kiểm phiên bản evaluator khớp kết quả trước khi cập nhật.
Script build bộ nộp giữ cơ chế bảo vệ chỉnh tay. Nếu `submission/` có file được sửa/thêm thủ công,
script dừng, giữ kết quả và ghi lý do vào `pipeline.log`; không ghi đè báo cáo/slide của người dùng.

## Output và resume

Mặc định lưu tại `outputs/evaluation/final_20261210/`:

| File / thư mục | Nội dung |
| --- | --- |
| `recorded_validation.json/csv` | Đối chiếu50ảnh chọn checkpoint, gồm ba phương pháp |
| `quality_config.json` | ID/hash100cặp, code/checkpoint, environment, protocol và signature |
| `quality_per_image.csv` | 300dòngPSNR/SSIM/LPIPS |
| `quality_summary.json/csv` | Mean theo ảnh cho từng phương pháp |
| `benchmark_samples.csv` | Số đo riêng từng lần |
| `benchmark_summary.json/csv` | Latency, RSS, CUDAallocated/reserved và phạm vi đo |
| `rows/` | Checkpointmetric theoảnh/phươngpháp, dùng resume |
| `previews/` | Center crop cố định của0801/0860/0900 |
| `figures/` | ĐườngPSNR/SSIM/LPIPS, loss/LR và so sánh100ảnh, cóPNG/SVG/CSV/provenance |
| `status.json` | Trạng thái gần nhất, không cần đọc để pipeline tiếp tục |
| `*.log`, `*_error.json` | Chi tiết nếu lỗi; không in log dài ra terminal |
| `summary.json`, `pipeline_summary.json` | Tổng kết cuối của đánh giá và đóng gói |

Nếu bị ngắt, chạy lại cùng lệnh. Quality dùng lại row đã lưu nếu signature khớp;
benchmark đo lại. Nếu code/config/input đổi, dùngoutput mới; không trộn số từ hai cấu hình.
Filelock ghiPID tránh hai process cùngtask; nếu process chết bất thường, xác minhPID không còn
chạy trước khi xử lý lock. Không xóa checkpointmodel hoặc ZIPgốc để chạy lại đánh giá.

Các hạn chế cần người xác nhận (nghiệm thu trực quan, máy sạch, slide/report) không tự đánh dấu đạt.
Officialvalidation giữ ngoài train/chọn checkpoint nhưng0801/0860 từng xem trên web, không gọi là test mù.

## Vẽ lại biểu đồ train mà không chạy model

```powershell
python tools/evaluate_project.py --task collect
python tools/plot_training_curves.py
python tools/build_submission.py
```

Biểu đồ dùng201mốcSRResNet và81mốcGAN từ history, không làm mượt hoặc nội suy thêm điểm.
Best995k/145k được đánh dấu theo tiêu chí chọn từng giai đoạn, Bicubic là đường ngang tham chiếu.
Trụcupdate tách hai giai đoạn; dữ liệu là50ảnh chọncheckpoint, không phải100ảnh đánhgiá sau train.
History cóL1baseline vàGtotalGAN, không cóDloss ở từngmốc nên không tự tạo đườngDloss.
Pipeline một lệnh phía trên cũng tự tạo/cập nhật các hình này khi bộ100ảnh đã hoàn tất.
