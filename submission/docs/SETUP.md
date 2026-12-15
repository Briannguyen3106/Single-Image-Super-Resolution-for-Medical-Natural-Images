# Cài đặt và demo

## 1. Cài môi trường

Dùng Python3.11 và PyTorch phù hợp CPU/CUDA. Từ thư mục `source`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local-web.txt
python -m local_sr
```

Có thể mở [start_local_web.cmd](../source/start_local_web.cmd) sau khi cài môi trường.
Ứng dụng chạy tại `http://127.0.0.1:8765`. Dừng bằng **Ctrl+C**.

## 2. Sử dụng

1. Chọn ảnh PNG/JPEG, tối đa25MiB và4 triệu pixel.
2. Bấm **Phóng lớn ảnh ×4**. Mặc định dùng SRGAN-Face 50k.
3. Kéo thanh trước–sau, zoom bằng touchpad hoặc Ctrl+wheel.
4. Tải PNG. Ảnh400×300 trở thành1600×1200.
5. Mở mục so sánh để chọn thêm SRResNet, SRGAN hoặc Bicubic.

Các kết quả đứng cạnh nhau, cuộn và zoom đồng bộ. HR xuất hiện bên phải khi ảnh khớp cặp trongdata.
Ảnh demo: [0860x4.png](../source/data/DIV2K/DIV2K_valid_LR_bicubic/X4/0860x4.png).
Kết quả và metadata lưu tại `source/outputs/local_web/`.

## 3. Kiểm tra

```powershell
python -m pip install httpx==0.28.1
python -m unittest discover -s tests -p "test_local_sr*.py" -v
```

| Hiện tượng | Cách xử lý |
| --- | --- |
|Thiếu thư viện |Cài requirements vào đúng môi trường Python |
|Checkpoint không khớp |Đối chiếu [MANIFEST](../MANIFEST.json), giữ cấu trúc thư mục |
|Port8765 đang được dùng |Dừng cửa sổ web cũ rồi mở lại |
|Giao diện chưa cập nhật |Mở lại backend và nhấn Ctrl+F5 |
|Thiếu bộ nhớ GPU |Đóng ứng dụng GPU khác hoặc chọn ảnh nhỏ hơn |
