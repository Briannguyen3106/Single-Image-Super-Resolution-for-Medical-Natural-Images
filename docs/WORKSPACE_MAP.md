# Cấu trúc workspace

| Thư mục | Mục đích |
| --- | --- |
|[submission](../submission/README.md) |Bản nộp dành cho giảng viên |
|`local_sr/` |Source web |
|`data/` |DIV2K và split |
|`outputs/runs/` |Hai lượt train SRResNet/SRGAN |
|`outputs/evaluation/` |Metric, benchmark và biểu đồ |
|`deliverables/kaggle/` |Input và notebook Kaggle |
|`tools/` |Build, audit và đánh giá |
|`tests/` |Kiểm tra source hiện hành |
|[archive](../archive/README.md) |Toàn bộ hướng cũ đã gom lại |

Chỉnh source trong workspace rồi chạy `python tools/build_submission.py` để cập nhật bộ nộp.
Nội dung Markdown của bộ nộp nằm trong `tools/submission_templates/`.
