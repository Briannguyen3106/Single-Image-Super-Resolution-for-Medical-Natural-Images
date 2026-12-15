# Dùng thử SRGANbest75k trong web local

Ngày 23/11/2026. Người dùng yêu cầu kiểm ZIP phiênSRGAN đầu tiên và tích hợp bestmodel nếu phù hợp.
Phạm vi là đánh giá output và mở bản dùng thử; recipe và quyết định model cuối giữ nguyên trạng thái.

## Căn cứ và lựa chọn

[Audit phiên01](../runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6.md) đạt 24/24mục.
Last85k còn pendingvalidation; best75k có meanLPIPS thấp nhất trong 17mốc đã commit.
Ba preview cho thêm texture nhưng cũng có sai khácHR, nên chọn làm ứng viên dùng thử.
Giữ SRResNetbest995k và Bicubic để người dùng so trên cùng ảnh, cùng vùng nhìn.

## Triển khai

- Thêm SRGAN và So sánh cả ba; giữ APIboth cũ cho SRResNet+Bicubic.
- MỗiG có runner/nạp weights riêng, lazyload; kiểm SHA256/kind/config/step và strictstate.
- Dùng nguyên best.pt75k; không nạp D/VGG, không trộn weights và không sửa Output.
- AST các định nghĩaG trong web khớp source_models.py của gói.
- Giữ RGBuint8→FP32/255, noBNB16F64×4; G không dùng ImageNetnorm. Clamp/roundPNG như pipeline cũ.
- Giữ tilehalo48LR, retryOOM và giới hạn4MP/25MiB của bản thử.
- Metadata PNG ghi checkpoint/hash/run/update của từng phương pháp được chọn.
- Launcher ưu tiên Python trong PATH, dự phòng py-3.11; không cài lại thư viện.

## Xác minh và phần còn mở

Đã chạy suy luận nhỏ trên RTX2050 và pipelineJobStore không socket.
[Báo cáo](../reviews/2026-11-23-srgan75k-web.md) phân biệt phần đã chạy và HTTP bị chặn.
K2 toàn luồngHTTP, K3 modelcuối/K4 artifact, ảnh sát4MP và bàn giao máy khác vẫn còn mở.
Recipe400k và điều kiện dừng không đổi. Không tự train thêm để phục vụ web.
