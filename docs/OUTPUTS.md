# Kết quả và cách lưu

## 1. Hai lượt huấn luyện chính

| Mô hình | Run ID | Đường dẫn |
| --- | --- | --- |
|SRResNet |2a65e9aa59954cc4adfb4c6f0f0973e7 |`outputs/runs/srresnet/` |
|SRGAN |d9b48f45ab3d4f64a938b5694b42e2f6 |`outputs/runs/srgan/` |

Mỗi run có ZIP gốc trong `archives/`, payload và hồ sơ tiếp nhận trong `sessions/`.
Giữ riêng checkpoint inference/best và checkpoint last để nối phiên.

## 2. Đánh giá và bàn giao

`outputs/evaluation/final_20261210/` chứa metric, benchmark, ảnh và biểu đồ đã chạy.
Các kết quả phục vụ báo cáo được sao chép vào [submission/results](../submission/results/).
`submission/MANIFEST.json` ghi nguồn, kích thước và SHA256 từng file nộp.

## 3. Lưu trữ cũ

[archive/organization_manifest.json](../archive/organization_manifest.json) ghi đường dẫn trước và sau khi chuyển.
Log/manifest lịch sử giữ nguyên thông tin tại thời điểm chạy.
