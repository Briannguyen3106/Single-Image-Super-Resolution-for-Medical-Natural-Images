# Phiên bản sản phẩm đã chốt ngày11/12/2026

Người dùng đã dùng thử bảnGAN+OCR20k, nhận xét kém hơn và yêu cầu bỏ để chuyển sang báo cáo/slide.
Luồng chính dùng **SRGAN best145k**. Mục nâng cao chỉ cóSRResNet995k/SRGAN145k/Bicubic.
[Nguồn/hash hai checkpoint](SOURCES.md), [kết quả và protocol](EVALUATION.md).

Web nhậnPNG/JPEG → xử lýRGB×4 bằngG/tile → xemtrước–sau/zoom/tảiPNG.
Chọn nhiều phương pháp có ảnh cạnh nhau, HR đúng cặp ở ngoài cùng phải nếu có trongdata.
Không nạpD/VGG/OCR khi suy luận, không có lựa chọnSRGAN20k hoặc các module mặt.

SRResNet đã train1Mupdate, chọn995k theoPSNR; GAN đã train400kupdate, chọn145k theoLPIPS
trên50ảnh nội bộ. Giữ nguyên các tiêu chí đó; không chọn lại theo100ảnh officialvalidation.
Kết quả100ảnh và benchmarkRTX2050 tạiLR64/128/256 đã có, không chạy lại trong bước đóng gói.

## Giới hạn phải nêu trong báo cáo

Chữ và khuôn mặt nhỏ có thể bị méo; chi tiết sinh ra không bảo đảm là chi tiết thật.
Ảnh chụp thực tế có thể khác giả thiếtLRbicubic; không suy rộng sang OCR/ảnh y tế/phục hồi chân dung chuyên dụng.
Giới hạn nhận file4MP không có nghĩa đã benchmark đủ mọi ảnh đến4MP.
PSNR/SSIM vàLPIPS có đánh đổi; không tuyên bốSRGAN tốt hơn mọi ảnh hoặc mọi tiêu chí.

## Thử nghiệm đã loại

Hai lượt fine-tune chữ20k không được chọn. VớiGAN+OCRv2, CER tổng83,23%→82,31%,
nhưng meanLPIPS50ảnh tự nhiên0,131102→0,159439; cả50ảnh đều kém hơn theoLPIPS.
Best vẫn là mốc0=G145k. Người dùng đã trực tiếp dùng thử rồi yêu cầu gỡ.
Đây là kết quả không thành công nếu đưa vào phần thảo luận, không phải cải tiến đã đạt.
ZIP/checkpoint thử nghiệm giữ trong workspace nghiên cứu, không đưa vào bộ sản phẩm này.

## Giai đoạn tiếp theo

Dừng tuning/training. Viết báo cáo, làm slide và chuẩn bị demo theo [dàn ý](REPORT_SLIDES_PLAN.md).
Chưa có báo cáo/slide cuối; kiểm máy sạch và đóngZIP cuối còn trong[checklist](../CHECKLIST.md).
