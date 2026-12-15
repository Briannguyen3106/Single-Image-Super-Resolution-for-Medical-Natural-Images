# Chuẩn bị báo cáo và slide

Tên report: **Single-Image Super-Resolution for Medical/Natural Images**.

Cập nhật14/12/2026: web mặc định SRGAN-Face, checkpoint fine-tune50k. Đọc [bàn giao phiên viết báo cáo](REPORT_HANDOFF.md) trước khi dùng các tài liệu snapshot trong submission/.

## 1. Báo cáo

Người dùng đã chốt viết tiếng Anh bằng LaTeX trong `submission/report/`.
Source chính: [main.tex](../submission/report/main.tex); mỗi chương có một file riêng.
Flow vận dụng từ Intro Data Science, đặt Problem Formulation trước Data Preparation.
Trọng tâm: hiểu bài toán học, kiến trúc/loss, training và lập luận từ thực nghiệm.
Văn phong học thuật trực tiếp; không dùng câu hỏi dẫn dắt ở đầu chương hoặc tiêu đề.
Tên đề tài giữ nguyên bản chính thức; thực nghiệm hiện tại chỉ có ảnh tự nhiên.

| Phần | Nội dung chính |
| --- | --- |
|1 |Introduction: động cơ, mục tiêu, phạm vi và đóng góp |
|2 |Related Work: nội suy → reconstruction → perceptual/adversarial → giám sát cấu trúc |
|3 |Problem Formulation: LR/HR, ×4, degradation, learning và tiêu chí thành công |
|4 |Data Preparation: DIV2K/FFHQ, chia tập, preprocessing và ranh giới đánh giá |
|5 |Methods and Implementation: G/D/VGG, loss/gradient, training/chọn checkpoint, fine-tune, ứng dụng |
|6 |Experimental Results and Discussion: protocol, đường học, so sánh100DIV2K, test mặt50k, latency/memory baseline, giới hạn |
|7 |Conclusion: kết quả chính, hạn chế và hướng phát triển |

Bìa theo mẫu căn giữa người dùng gửi; dùng logo từ website chính thức HUST.
Môn Introduction to Deep Learning, IT3320E; giảng viên Trần Văn Đặng.
Thành viên: Nguyễn Danh Bảo202400094, Nguyễn Gia Minh202400111,
Lưu Hiếu An202400093, Trần Phong Quân202416739.
Không tự phân công vai trò cá nhân khi người dùng chưa cung cấp.

Output50k đã được kiểm. Report dùng test5.000mặt và100DIV2K của SRGAN-Face; benchmark latency/memory hiện có chỉ áp dụng baseline. Tên hiển thị: SRGAN và SRGAN-Face. Không dùng bản20k làm mốc so sánh trong report/slide.

## 2. Slide

Giữ mỗi slide một thông điệp; dùng sơ đồ, bảng metric và ảnh demo.
Trình tự đề xuất, điều chỉnh theo thời lượng người dùng cung cấp:

1. Đề tài và thành viên.
2. Nhu cầu người dùng và đầu ra×4.
3. Dữ liệu và cách chia tập.
4. Generator, Discriminator và VGG.
5. Pipeline huấn luyện hai giai đoạn và chọn checkpoint.
6. Đường PSNR/SSIM/LPIPS theo train.
7. Fine-tune cấu trúc mặt: mục tiêu, FAN hướng dẫn và SRGAN-Face50k.
8. Bảng định lượng, tách kết quả100DIV2K, test5.000mặt và validation chọn checkpoint.
9. Ảnh test LR/SRGAN/SRGAN-Face/HR, dùng output50k đúng nguồn.
10. Hệ thống end-to-end và inference latency/memory đã đo.
11. Demo trực tiếp hoặc video dự phòng.
12. Tổng kết.

## 3. Nguồn nội dung

- [Dữ liệu](../submission/docs/DATASET.md), [kiến trúc](../submission/docs/ARCHITECTURE.md), [huấn luyện](../submission/docs/TRAINING.md).
- [Bảng đánh giá và hiệu năng](../submission/docs/EVALUATION.md).
- [Biểu đồ và ảnh](../submission/results/), [nguồn tham chiếu](../submission/docs/SOURCES.md).
- [Kết quả fine-tune50k](runs/face_sr_45341c03c2e84c50ca440e91.md), [research ngũ quan](decisions/2026-12-11-face-structure-research.md).
- [Web mặc định hiện tại](decisions/2026-12-14-face50k-default-web.md), [hướng dẫn chạy](LOCAL_WEB.md).

Thông tin bìa/ngôn ngữ report đã được người dùng cung cấp13/12.
Phân công cá nhân, ngôn ngữ slide và thời lượng thuyết trình chưa chốt.

Cập nhật kết quả: [continuation50k và testG145k/G20k/G50k](runs/face_sr_45341c03c2e84c50ca440e91.md) đã kiểm. Dùng bảng test50k cho phần mặt; web đã mặc định50k. Slide chưa soạn.

Từ14/12, web dùng best50k làm mặc định theo yêu cầu. [Tích hợp50k](decisions/2026-12-14-face50k-default-web.md). Report được cập nhật đồng bộ theo50k; ảnh20k cũ không được đổi nhãn thành50k. Dữ liệu20k chỉ còn trong hồ sơ lịch sử.
