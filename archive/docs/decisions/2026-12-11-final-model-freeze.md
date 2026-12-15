# Chốt phiên bản sản phẩm để viết báo cáo và slide

Ngày11/12/2026. Người dùng trực tiếp so sánh SRGAN145k và bảnGAN+OCR20k trên ảnh bìa sách,
nhận xét bản20k tệ hơn, yêu cầu bỏ lựa chọn đó và chốt project để chuyển sang báo cáo/slide.
Đây là quyết định chốt phạm vi và model, không phải tuyên bố mọi ảnh đều đạt chất lượng mong muốn.

## Phiên bản được chọn

| Vai trò | Phương pháp | Checkpoint | Tiêu chí chọn |
| --- | --- | ---: | --- |
| Luồng mặc định của web |SRGAN |best145.000 |LPIPS trên50ảnh validation nội bộ |
| Đối chiếu học bằng pixel loss |SRResNet |best995.000 |PSNR trên cùng50ảnh nội bộ |
| Đối chiếu nội suy |Bicubic |Không checkpoint |PillowBICUBIC ×4 |

SRResNet đã train đủ1Mupdate; SRGAN đã train đủ400kupdate. Mốc cuối training khác mốc checkpoint chọn dùng.
Giữ nguyên hai fileG, kiến trúc ModifiedSRResNet noBN16block/64feature và quy trìnhRGB×4/FP32.
SHA256G145k: `3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33`.
SHA256G995k: `be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664`.

## Phạm vi sản phẩm

Web local nhậnPNG/JPEG, upscale×4, hiển thị LR/SR bằng thanh kéo; có zoom/cuộn và tảiPNG.
Mục nâng cao chọn một hoặc nhiều trongba phương pháp; ảnh đứng cạnh nhau, HR đúng cặp nằm ngoài cùng bên phải.
HR dùng đối chiếu nếu ảnh nguồn có trongdataset, không phải điều kiện cần để người dùng xử lý ảnh bất kỳ.
Giới hạn đầu vào4MP/25MiB là giới hạn nhận file, không phải cam kết đã benchmark mọi ảnh đến4MP.
Inference theo tile có đường thử lại khi thiếuVRAM; không nạpD, VGG, OCR hoặc model mặt khi chạy web.

Gỡ `srgan_text` khỏiUI, API, registry và schema model. Chặn cả yêu cầu cũ chứa phương pháp này.
GFPGAN/CodeFormer tiếp tục tạm dừng. Không mở thêm tuning/training trong giai đoạn viết tài liệu.
Không xóa ZIP, checkpoint, source hoặc kết quả thử nghiệm khỏi workspace.

## Kết quả dùng trong nội dung chính

Sử dụng [đánh giá đã chạy](../reviews/2026-12-10-final-evaluation.md):

| Phương pháp | Official validation | PSNRdB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| Bicubic |100 |26,695191 |0,752680 |0,408925 |
| SRResNet995k |100 |29,014404 |0,820646 |0,270546 |
| SRGAN145k |100 |26,737006 |0,749171 |0,125364 |

Giữ50ảnh chọncheckpoint tách khỏi100ảnh officialvalidation0801–0900; không gọi tập sau là test mù.
Không tuning lại checkpoint theo bảng100ảnh. Latency/memory dùng kết quả RTX2050 tạiLR64/128/256 đã có.
Báo cáo phải giữ đúng protocolRGBfloatfull, SSIM/LPIPS, phạm vi timing và thiết bị được ghi trong tài liệu đánh giá.
Không gộp thời gian web gồm lazyload thành inference latency chuẩn hóa.

## Thử nghiệm chữ bị loại và giới hạn cần công bố

Lượt L1/gradient20k trước đã bị loại vì mấttexture. LượtGAN+OCRv2 mới hoàn tất20k,
CER tổng83,23%→82,31% nhưng LPIPS50ảnh tự nhiên0,131102→0,159439; cả50ảnh kém hơn theoLPIPS.
Không mốc mới đủ điều kiện; best0 thực chất vẫnG145k. Sau khi dùng thử, người dùng xác nhận bỏ bản20k.
[Toàn bộ bằng chứng v2](../runs/text_sr_v2_cd769562ded56654083a6c1b.md).
Chỉ dùng các thử nghiệm này như kết quả không thành công/phụ lục nếu cần, không trình bày là cải tiến đã đạt.

SRGAN có thể thêm chi tiết không đúng, làm méo chữ và khuôn mặt nhỏ; ảnh chụp thật khác giả thiếtLRbicubic.
PSNR/SSIM/LPIPS không tự chứng minh chữ đọc đúng, giữ danh tính hoặc khôi phục chi tiết thật.
Không mở rộng kết luận sang phục hồi tài liệu/OCR, ảnh y tế hoặc ảnh chân dung chuyên dụng.

## Giai đoạn tiếp theo

Giữ source/checkpoint đã chốt, cập nhật bộbàn giao và manifest. Không tự chạy lại training/benchmark.
Chuẩn bị báo cáo, slide và kịch bản demo theo [dàn ý và nguồn bằng chứng](../REPORT_SLIDES_PLAN.md).
ReportPDF, slidePPTX/PDF và việc kiểm trên máy sạch vẫn là việc chưa hoàn tất.

## Kiểm tra phiên bản chốt

20test backend workspace và21test trong `submission/source` đạt; mỗi lượt3test inference opt-in được bỏ qua.
Chrome kiểm7tổ hợp chọn phương pháp, HR/PNG/zoom/cuộn và không còn lựa chọn20k, không lỗiJS.
[Kết quảUI](../../outputs/local_web_validation/final_scope_20261211/browser.json).
135file của bộnộp khớpmanifest/hash; linkMarkdown nội bộ,28filePython và2notebook đạt kiểm tra cú pháp.
[Bằng chứng đóng gói](../../outputs/submission_validation/final_scope_20261211/verification.json).
Không chạy lại model, training hoặc benchmark trong bước chốt này. Cài máy sạch vẫn chưa kiểm.
