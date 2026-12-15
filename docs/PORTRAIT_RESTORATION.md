# Phục hồi mặt với SRGAN hiện có

**Cập nhật13/12/2026:** RestoreFormer đã bỏ khỏi lựa chọn web và không tự bật khi khởi động. Web dùng SRGAN fine-tune mặt20k mặc định. Nội dung dưới đây lưu lịch sử triển khai11/12, không phải hướng dẫn dùng giao diện hiện tại.

Quyết định 11/12/2026: thêm **SRGAN + phục hồi mặt**, dùng RestoreFormer++ pretrained của tác giả. SRGAN145k tiếp tục phóng lớn toàn ảnh ×4; RestoreFormer++ chỉ phục hồi các mặt được phát hiện rồi ghép vào kết quả ấy. Không train lại G/D.

## 1. Vì sao chọn hướng này

| Hướng | Khả năng dùng ngay | Quyết định |
|---|---|---|
| Đổi G sang Transformer/diffusion | Không thể nạp trực tiếp checkpoint G hiện tại vào kiến trúc khác | Không chọn trong đợt này |
| Fine-tune G/D | Cần dữ liệu, thời gian train và đánh giá lại chất lượng | Không chọn trong đợt này |
| Ghép model mặt đã train | Có source, trọng số và đường inference hoàn chỉnh | Chọn RestoreFormer++ |

RestoreFormer++ dùng attention và prior mặt chất lượng cao, pretrained trên FFHQ. Đây là bổ sung kiến thức về cấu trúc mặt cho pipeline; checkpoint SRGAN145k giữ nguyên. Lựa chọn dựa trên khả năng triển khai với GPU RTX2050 4GB, không phải tuyên bố model đứng đầu mọi benchmark.

## 2. Cách dùng

Máy hiện tại đã chuẩn bị đủ model. Dừng web bằng Ctrl+C, mở lại `start_local_web.cmd`, tải lại trang bằng Ctrl+F5. Trong **So sánh phương pháp · nâng cao**, tick **SRGAN + phục hồi mặt**. Có thể tick thêm SRGAN để đối chiếu cạnh nhau. HR vẫn ở cuối bên phải; chế độ kéo hoạt động khi chỉ chọn kết quả mới.

Máy mới: cài môi trường web trước, chạy `setup_portrait.cmd`, rồi mở web. Script tải trọng số từ tác giả, kiểm SHA256 và tạo môi trường phụ nếu cần; không cài lại Torch trong môi trường web. Trọng số lưu tại `outputs/pretrained/restoreformerpp/`.

## 3. Triển khai

1. SRGAN145k tạo nền ×4; chọn hai kết quả cũng chỉ chạy SRGAN một lần.
2. RetinaFace tìm nhiều mặt trên ảnh SRGAN. Mỗi mặt được căn chỉnh thành crop512×512.
3. RestoreFormer++ phục hồi từng crop, dùng FP32 và inference mode.
4. Face parser tạo vùng ghép. Ngoài các khung crop đã chiếu ngược, pixel được giữ đúng như SRGAN. Không tìm thấy mặt thì trả nguyên ảnh SRGAN và thông báo rõ.
5. Tiến trình phụ kết thúc để giải phóng GPU. PNG và metadata lưu cùng job.

Kiến trúc ghim commit `59d250f45d6b11a3e620d62e6e067ca1288f93a9`. Generator có73.472.579 tham số; exporter chỉ bỏ tiền tố `vqvae.`, kiểm toàn bộ tensor bằng nhau và strict-load. Worker kiểm hash trước khi inference. License kiến trúc đi kèm tại `local_sr/vendor/LICENSE.RestoreFormerPlusPlus.txt`.

## 4. Kết quả kiểm tra tích hợp

| Ảnh | Kết quả | Thời gian toàn job | Peak tensor CUDA của worker |
|---|---|---:|---:|
| DIV2K0860, LR510×384 | Hai mặt, PNG2040×1536, HR tải được | 18,26s | 1069MiB |
| Crop DIV2K0518, LR192×128 | Không có mặt; PNG768×512 trùng pixel SRGAN | 9,99s | Không ghi |

Đây là hai kiểm tra chức năng, không phải benchmark chất lượng trên một dataset. Thời gian gồm khởi động tiến trình và nạp model. Peak chỉ là tensor allocation của worker, không phải tổng VRAM toàn hệ thống.

Quan sát crop0860 cho thấy nét mặt rõ hơn so với SRGAN. Model có thể bỏ sót mặt quá nhỏ/che khuất và suy đoán khác chi tiết hay biểu cảm gốc. Chưa có đánh giá nhận dạng để khẳng định bảo toàn danh tính. Kết quả không có mặt vẫn dùng nguyên SRGAN.

Bằng chứng: `outputs/research/current_gan_improvement/http_check/summary.json`; các job trong cùng thư mục chứa PNG, crop căn chỉnh và metadata. Chạy lại bằng `python tools/check_portrait_integration.py`; script chỉ in tổng kết cuối. Có24test pipeline đạt (3test suy luận opt-in bỏ qua). Chrome kiểm15tổ hợp lựa chọn, HR ngoài cùng, PNG, zoom, cuộn đồng bộ và thanh kéo của lựa chọn mới đều đạt.

## 5. Phạm vi bàn giao

Bộ `submission/` đã chốt trước đó vẫn là bản SRResNet/SRGAN. Tính năng phụ này ở workspace để dùng trực tiếp, chưa đưa trọng số và kết quả của nó vào báo cáo đánh giá chính. App vẫn hoạt động với ba lựa chọn cũ khi không có tài nguyên phục hồi mặt.

Nguồn: [source và hướng dẫn chính thức](https://github.com/wzhouxiff/RestoreFormerPlusPlus), [paper RestoreFormer++](https://arxiv.org/abs/2308.07228), [FaceXLib](https://github.com/xinntao/facexlib).
