# Chuẩn bị báo cáo và slide

Phạm vi đã chốt11/12/2026: SRGAN145k làm luồng chính, SRResNet995k vàBicubic đối chiếu.
[Quyết định chốt](decisions/2026-12-11-final-model-freeze.md).
Đây là dàn ý chuẩn bị; chưa phải báo cáo cuối hoặc slide đã hoàn thành.

Tên đề xuất: **Xây dựng ứng dụng web phóng lớn ảnh tự nhiên ×4 bằng SRResNet và SRGAN**.
Luận điểm chính: hệ thống biến ảnh đầu vào thành ảnh lớn×4, cho xem/tải kết quả qua giao diện đơn giản;
có đánh giá chất lượng và chi phí thực tế, cùng giới hạn được công bố. Không hứa khôi phục mọi chi tiết đã mất.

## Dàn ý báo cáo

| Phần | Nội dung phải trả lời | Bằng chứng cần dùng |
| --- | --- | --- |
|1. Bài toán và nhu cầu |Người dùng muốn phóng lớn ảnh, thao tác ít, so sánh và tải được; phạm vi natural×4 |Đề chính thức, luồngUI đã chốt |
|2. Cơ sở phương pháp |Bicubic, residual/pixelshuffleG, D, pixel/perceptual/adversarialloss; khác biệt giữa fidelity và perceptualquality |Source thực tế, BasicSR/SRGAN, các phương trình đúng cấu hình |
|3. Dữ liệu và preprocessing |DIV2K, tạoLRbicubic×4, split750/50 và100officialvalidation, crop/augmentation/range |SplitJSON, manifest vàdocsDATASET |
|4. Huấn luyện |SRResNet từ đầu1M, chọn995k theoPSNR; khởi tạoG và trainG/D400k, chọn145k theoLPIPS; VGGpretrained đóng băng |Hai notebook24/25, config, history và snapshot đã chạy |
|5. Hệ thống end-to-end |Upload/kiểm ảnh → normalize →G/tile →clamp/PNG →thanh kéo/zoom/tải; VRAM/OOM và lỗi đầu vào |Source web, hìnhUI, sơ đồ hệ thống, phạm vi kiểm thử |
|6. Đánh giá và thảo luận |BảngPSNR/SSIM/LPIPS cùngprotocol, đườngtrain, ví dụ tốt/xấu; latency/memoryRTX2050 |Kết quả100ảnh, bảngbenchmark và figure đã sinh |
|7. Kết luận và giới hạn |Giá trị ứng dụng, đánh đổi metric, chữ/mặt nhỏ, lệchmiền; công việc chưa đạt |Ảnh thất bại thật và kết quả đã đo; không biến hướng tương lai thành kết quả |

Phải phân biệt: G/D nhóm huấn luyện theo kiến trúc tham chiếu, VGG là trọng số pretrained bên ngoài.
Không tuyên bố sáng tạo kiến trúc, tái lập nguyên bảnSRGAN hoặc đạtSOTA.
Mốc995k/145k là checkpoint được chọn, không phải tổngupdate đã train.
Không so trị số lossL1 củaSRResNet với Gtotal củaGAN như cùng một objective.

## Khung slide dự kiến12trang

| Slide | Thông điệp | Hình hoặc bảng |
| --- | --- | --- |
|1 |Tên đề tài và thành viên |Tên nhóm/MSSV theo thông tin xác nhận |
|2 |Nhu cầu và đầu ra×4 |Một ví dụ LR→SR và tính năng người dùng |
|3 |Luồng hệ thống |Sơ đồ upload→G/tile→kết quả/tảiPNG |
|4 |Dataset và cách chia |Số lượng/split, cặpLR/HR đúng nguồn |
|5 |Kiến trúc và loss |G/D/VGG, vai trò từngloss |
|6 |Hai giai đoạn train |SRResNet1M→G995k→GAN400k→G145k |
|7 |Diễn biến học và chọncheckpoint |FigurePSNR/SSIM/LPIPS, đánh dấu995k/145k |
|8 |Đánh giá định lượng |Bảng3phương pháp/100ảnh, cùngprotocol |
|9 |Hiệu năng thực tế |Latency/memory, RTX2050 vàLR64/128/256 |
|10 |Demo và chất lượng trực quan |Ảnh đại diện, thanh kéo, nhiềuảnh/HR/tảiPNG |
|11 |Giới hạn và thử nghiệm không thành công |Chữ/mặt nhỏ, v2OCR bị loại; không hứa sửa được |
|12 |Kết luận |Giá trị đã làm được, phạm vi và khả năng phát triển |

Điều chỉnh sốslide theo thời lượng/yêu cầu giảng viên khi có thông tin;12trang không phải rubric.

## Nguồn sử dụng khi viết

- [Yêu cầu chính thức](PROJECT_REQUIREMENTS.md), [quyết định model cuối](decisions/2026-12-11-final-model-freeze.md).
- [Bộ source/tài liệu đã chọn lọc](../submission/README.md), [checklist còn thiếu](../submission/CHECKLIST.md).
- [Đánh giá và biểu đồ đã chạy](reviews/2026-12-10-final-evaluation.md), [protocol tự động](AUTOMATED_EVALUATION.md).
- [SRResNet: toàn bộ lượt1M](runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md), [GAN: hoàn tất400k](runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_completion400k.md).
- [Model và nguồn](MODELS.md), [cách demo](LOCAL_WEB.md), [kết quả v2 bị loại](runs/text_sr_v2_cd769562ded56654083a6c1b.md).

Khi viết trong bộnộp, dùng `docs/FINAL_SCOPE.md`, sáu tài liệu kỹ thuật và `results/evaluation/` đi kèm.
Giữ bảngsố/figure từJSON/CSV đã xác minh, không tự điền số còn thiếu hoặc so với paper khácprotocol.

## Kịch bản demo ngắn

1. Mởweb và chọnảnh; mặc địnhSRGAN, người dùng không cần hiểu tên model.
2. Phóng lớn×4, kéo xemtrước–sau, zoom một vùng và tảiPNG.
3. Mởmục nângcao để đối chiếuSRResNet/Bicubic vàHR nếu có cặp hợp lệ.
4. Nêu một trường hợp được cải thiện và một trường hợp chữ/mặt còn hạn chế.

Còn cần thông tin trước bản report/slide cuối: danh sách thành viên/phân công chính xác,
ngôn ngữ/template/độ dài và thời lượng thuyết trình theo yêu cầu thực tế.
