# Ưu tiên Application Track và engineering

Ngày ghi 16/11/2026.
Nguồn là hướng dẫn giảng viên do người dùng báo lại cùng các trao đổi đã được yêu cầu lưu.

Bổ sung cùng ngày sau khi nhận PDF: [đối chiếu yêu cầu chính thức](2026-11-16-official-project-requirements.md).
Nội dung bên dưới giữ vai trò ghi nhận quyết định đã có; K1–K7 là tiêu chí nhóm, không phải rubric giảng viên.

## Bối cảnh

Project đã có dữ liệu, baseline, checkpoint tự train và nhiều vòng thí nghiệm.
Người dùng muốn giải pháp có thể sử dụng và tránh kéo dài việc thử cấu hình.
Giảng viên ưu tiên pipeline end-to-end có input/output dùng được.

## Quyết định đã xác nhận

- Ứng dụng dùng được là đích chính của Application Track.
- Có thể tái sử dụng cấu hình/giải pháp công khai có cơ sở và nguồn gốc rõ.
- Thực nghiệm phục vụ lựa chọn kỹ thuật và minh họa chất lượng.
- Benchmark100, ablation và tái lập recipe đầy đủ là phần mở rộng theo ngân sách.
- Vai trò assistant được ghi tại [TEACHING_GUIDE.md](../../TEACHING_GUIDE.md).
- Bộ kết quả K1–K7 được ghi tại [plainning.md](../../plainning.md).

## Những nhận định đã được điều chỉnh

Trước đó assistant đề xuất chốt B260 dựa trên mốc20k và một crop so TensorLayer.
Đối chiếu pipeline cho thấy phép so dùng LR khác quy trình tạo LR của mã TensorLayer đang công bố.
Nhận định đã được giới hạn lại theo bằng chứng một ảnh và provenance chưa đầy đủ của checkpoint.
Đề xuất chốt B260 ngay đã được rút lại.

## Phần còn mở

- Model/checkpoint SRGAN cuối.
- Bộ ảnh đại diện và mức lỗi thị giác chấp nhận được.
- Phần cứng, định dạng/kích thước ảnh hỗ trợ và thời gian xử lý chấp nhận được.
- Framework giao diện và cách triển khai ứng dụng.

Phần mở được theo dõi ở [PROGRESS.md](../../PROGRESS.md).
Đối chiếu mô hình và nguồn xem [MODELS.md](../MODELS.md).

## Bằng chứng

- [Rà soát toàn pipeline ngày11/11](../../outputs/code_audit/srgan_pipeline_review_20261111.md).
- [Rà soát mục tiêu ngày16/11](../../outputs/code_audit/project_scope_review_20261116.md).
- [Bản tài liệu trước khi tổ chức lại](../history/README.md).
