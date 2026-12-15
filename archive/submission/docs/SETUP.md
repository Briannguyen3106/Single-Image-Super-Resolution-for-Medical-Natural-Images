# Cài đặt và chạy demo

## Môi trường

Python 3.11 trở lên. Môi trường web đã dùng trên máy phát triển: Python 3.11,
PyTorch 2.9.1+cu128, RTX 2050 4GB; xem [requirements](../source/requirements-local-web.txt).
Chưa kiểm trên một máy sạch khác. Không cần GFPGAN, CodeFormer, Node.js hoặc CDN.

Từ thư mục `submission/source`, PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local-web.txt
python -m local_sr
```

Nếu PowerShell chặn activate, gọi trực tiếp `.\.venv\Scripts\python.exe` thay cho `python`.
PyTorch/CUDA phải phù hợp driver và GPU; requirements không bảo đảm chọn đúng CUDA build.
CPU là đường dự phòng trong code, chưa có phép đo suy luận CPU thật đại diện.
Khi môi trường đã cài và activate, có thể dùng `start_local_web.cmd`.

## Kịch bản demo

1. Mở http://127.0.0.1:8765 và giữ terminal chạy.
2. Chọn `data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png`.
3. Xác nhận web nhận HR tham chiếu; bấm **Phóng lớn ảnh ×4**.
4. Kéo trước–sau, thử Vừa khung / 100% / 200%, tải PNG.
5. Mở so sánh nâng cao, chọn thêm SRResNet/Bicubic và dùng **Nhiều ảnh**.
6. Thử ảnh PNG/JPEG của người dùng; ảnh không có HR vẫn chạy được.

Sau khi có kết quả, đặt con trỏ trên ảnh rồi mở/chụm hai ngón trên touchpad để zoom.
Có thể giữCtrl và lăn chuột. Vùng dưới con trỏ được giữ cố định, các ảnh/HR phóng cùng mức;
cuộn hai ngón di chuyển ảnh. Dùng Vừa khung để trở về toàn ảnh; nhãn cạnh nút cho biết phần trăm.

Dừng bằng Ctrl+C. Kết quả mới ở `source/outputs/local_web/`.
Mỗi chiều tăng 4 lần; ảnh 400×300 thành 1600×1200.

## Kiểm tra source không chạy model

```powershell
python -m pip install httpx==0.28.1
python -m unittest discover -s tests -p "test_local_sr*.py" -v
```

Không đặt `LOCAL_SR_REAL=1` nếu chỉ cần kiểm chức năng bằng fixture.
Các test suy luận thật được opt-in riêng, không phải benchmark.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
| --- | --- |
| Thiếu thư viện | Kiểm tra interpreter đang dùng và cài requirements vào đúng môi trường |
| Không tìm thấy checkpoint / SHA sai | Đối chiếu MANIFEST; giữ nguyên cấu trúc `source/outputs/runs/` |
| Port 8765 đang được dùng | Dừng bản web cũ bằng Ctrl+C rồi chạy lại |
| Giao diện cũ sau cập nhật | Khởi động lại backend và Ctrl+F5 |
| Không hiện HR | Chọn đúng LR nguyên bản; gói chỉ kèm 0001, 0801, 0860 |
| GPU thiếu bộ nhớ | Đóng ứng dụng GPU khác hoặc thử ảnh nhỏ hơn |

Giới hạn tiếp nhận: PNG/JPEG ≤25MiB, ≤4 triệu pixel. Đây không phải cam kết tốc độ
hay bộ nhớ ở ảnh sát giới hạn; chưa kiểm đầy đủ phạm vi đó.

## Đánh giá tự động bổ sung

Source chạy metric/benchmark nằm trong `tools/evaluate_project.py`, dependency ở `requirements-evaluation.txt`. Cần đủ100cặp officialvalidation ngoài ba cặp demo. [Protocol, lệnh chạy và kết quả](EVALUATION.md).
