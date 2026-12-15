# Yêu cầu chính thức và phạm vi triển khai Project #28

Cập nhật: 16/11/2026, sau khi người dùng cung cấp tài liệu hướng dẫn project.
Đây là nơi chuẩn để phân biệt nguồn yêu cầu, lựa chọn của nhóm và phần mở rộng.
Mục tiêu/K1–K7 ở [plainning.md](../plainning.md); trạng thái ở [PROGRESS.md](../PROGRESS.md).

## 1. Nguồn chính thức đã đọc

- Tài liệu: **Introduction to Deep Learning — Final Project Guidelines & Topic Catalog**.
- [PDF người dùng cung cấp](<F:/Downloads/Deep_Learning_Final_Project_Topics_Guide (1).pdf>).
- File gốc nằm ngoài repository; chưa sao chép hoặc sửa PDF.
- 15 trang; số trang bên dưới là thứ tự trang PDF, tính từ 1.
- SHA256: `17860a39bb9031bdcc14002930e87764fb976c564b198a38f23dd3311d2f4f39`.
- Đã đọc text và kiểm tra hình trang 1, 7, 15. Không chỉ dựa vào tên đề tài.

Tài liệu là hướng dẫn và danh mục đề tài, chưa phải rubric chấm điểm chi tiết.
Chưa tìm thấy trọng số chấm riêng Project #28, ngưỡng điểm số, deadline hoặc số epoch bắt buộc.

## 2. Những gì đề chính thức ghi

| Vị trí | Nội dung | Ý nghĩa đối với project |
| --- | --- | --- |
| Trang 1, mục 1 | Topics 1–30 thuộc Application Track, tập trung hệ thống end-to-end | Project #28 thuộc hướng ứng dụng |
| Trang 1, Application Track | Xác định bài toán thực tế, lấy/preprocess dataset, thích nghi/fine-tune kiến trúc | Phải giải thích pipeline và công việc kỹ thuật, không chỉ trình diễn file trọng số |
| Trang 1, Application Track | Đánh giá thực tế, gồm inference latency, memory footprint và độ chính xác theo lĩnh vực; chứng minh giá trị bằng dữ liệu đại diện/metric chuẩn | Có đánh giá chất lượng, thời gian và bộ nhớ trong phạm vi công bố |
| Trang 7, hàng 28 | Single-Image Super-Resolution for Medical/Natural Images; Generative Adversarial Super-Resolution (SRGAN) | Cả ảnh tự nhiên và ảnh y tế xuất hiện trong mô tả đề tài |
| Trang 7, hàng 28, Technical Requirements | Xây SRResNet và SRGAN, dùng perceptual VGG loss và adversarial loss, upscale ×4 | Giữ đủ hai mô hình và giải thích vai trò objective của chúng |
| Trang 7, hàng 28, Dataset | DIV2K & IXI Brain MRI Dataset, liên kết DIV2K | Hai dataset được liệt kê; cần đọc cùng quyền chọn dataset phù hợp ở trang 1 |
| Trang 7, hàng 28, Metrics | PSNR(dB), SSIM, LPIPS Perceptual Score | Ba metric chất lượng được nêu đích danh |
| Trang 15, mục 4 | Nộp reports, slides và source code; link nộp thông báo sau | Ba loại artifact bàn giao được yêu cầu rõ |

Trang 1 cho phép cân nhắc dataset/metric gợi ý và tìm dataset phù hợp khác.
Vì vậy, từ file này chưa đủ căn cứ khẳng định bắt buộc chạy cả DIV2K lẫn IXI.
Nhóm hiện chọn ảnh tự nhiên DIV2K; không tự mở phạm vi y tế từ một ô dataset.
Nếu giảng viên có chỉ dẫn bổ sung cụ thể thì ghi nguồn và đối chiếu lại.

Mô tả kỹ thuật của hàng 28 không tách riêng công thức loss từng mô hình.
Cách dùng reconstruction loss cho baseline SRResNet, VGG/perceptual+adversarial cho SRGAN
là thiết kế kỹ thuật cần giải thích và có nguồn; không gán nguyên công thức project cho PDF.

## 3. Những gì nhóm đã chọn để cụ thể hóa yêu cầu

| Lựa chọn hiện hành | Phân loại/căn cứ |
| --- | --- |
| Ảnh RGB tự nhiên, DIV2K Bicubic ×4 | Phạm vi nhóm đã thống nhất; PDF không chỉ định kernel Bicubic hoặc quy ước RGB |
| Manifest750/50 từ800ảnh train; official100 để đánh giá cuối khi thực hiện | Protocol nội bộ, không phải cách chia được PDF yêu cầu |
| Bicubic làm baseline, cùng SRResNet/SRGAN trong ứng dụng | Lựa chọn đối chiếu; đề chính thức nêu hai model DL, không nêu Bicubic |
| Upload → chọn phương pháp → upscale → xem so sánh/thời gian → download | Cách nhóm cụ thể hóa end-to-end; PDF không yêu cầu framework/giao diện chính xác này |
| K1–K7 và bộ ảnh/crop cố định, kiểm sọc/màu/biên | Tiêu chí nghiệm thu của nhóm, không phải rubric nguyên văn của giảng viên |
| Quản lý checkpoint, nguồn/hash, resume, tài liệu chạy lại | Thực hành engineering và cách nhóm bảo đảm bàn giao |

K1–K7 vẫn là tiêu chí làm việc hiện hành; xác minh PDF không tự đánh dấu tiêu chí nào đạt.
Đối chiếu mức bao phủ:

- K1/K2 cụ thể hóa end-to-end và các phương pháp; Bicubic/giao diện là phần nhóm chọn.
- K3 cụ thể hóa lựa chọn kỹ thuật có căn cứ; hiện cần thống nhất nền SRResNet trước SRGAN.
- K4 cụ thể hóa giá trị ảnh; các ngưỡng/crop chấp nhận là phần nhóm phải thống nhất.
- K5 gắn với latency/memory của Application Track và phạm vi hỗ trợ do nhóm xác định.
- K6 cụ thể hóa source code và khả năng chạy lại, thêm môi trường/hướng dẫn.
- K7 bao gồm báo cáo/slide được yêu cầu; cách demo và cấu trúc báo cáo do nhóm thiết kế.

## 4. Phần bổ sung tự chọn và điều đề chưa quy định

- Ablation, cải tiến loss/kiến trúc, tìm hyperparameter tốt nhất, SOTA và tái lập toàn paper
  không được nêu là yêu cầu riêng của Application Track/Topic28.
- Trang 1 đặt yêu cầu reproduction và ablation hoặc architectural/loss modification trong
  **Models & Research Track, Topics31–60**. Không áp tự động sang đề tài28.
- Người dùng muốn thử kỹ thuật nâng chất lượng sau baseline; đây là mong muốn bổ sung hợp lệ,
  cần câu hỏi, đối chứng, ngân sách và sự đồng ý trước triển khai.
- Đề không chốt BN/noBN, block/kênh, framework, batch/crop, optimizer/schedule,
  số epoch/update, train từ đầu toàn bộ hoặc ngưỡng PSNR/SSIM/LPIPS phải đạt.
- Đề cũng không tự xác nhận mọi biến thể noBN đều được chấp nhận. Nếu chọn Modified SRResNet,
  phải công bố tên, khác biệt, lý do và giữ đúng vai trò hai mô hình của đề.
- Benchmark đủ100ảnh là quy mô đánh giá nhóm đang để mở theo ngân sách; đánh giá chất lượng,
  latency và memory trong phạm vi đại diện vẫn cần có. Không biến toàn bộ đánh giá thành tùy chọn.
- Tái sử dụng model/code có nguồn là lựa chọn engineering đã thống nhất. Cần chỉ rõ phần
  xây dựng/thích nghi/huấn luyện của nhóm; chỉ tải checkpoint không tự chứng minh hoàn tất đề.

## 5. Cách tiếp tục sau khi xác minh đề

Mục này ghi quyết định tại thời điểm16/11/2026. Trạng thái triển khai mới nhất ở [PROGRESS](../PROGRESS.md) và [bàn giao report](REPORT_HANDOFF.md): đã train xong SRResNet/SRGAN và tích hợp G fine-tune mặt20k.

Người dùng muốn quay lại SRResNet để chọn nền có căn cứ, rồi cân nhắc cải tiến sau baseline.
Khảo sát đã có ở [báo cáo cấu hình](../archive/docs/research/2026-11-16-srresnet-div2k-x4-survey.md).
Người dùng đã chốt baseline BasicSR Modified SRResNet noBN1Mupdate trên Kaggle T4 và đồng ý soạn notebook.
[Quyết định triển khai](../archive/docs/decisions/2026-11-16-srresnet-baseline-rebuild.md) ghi recipe/adaptation và ranh giới thực thi.
Đang xét lại cả hai mô hình; hiện chỉ triển khai baseline SRResNet mới, chưa chốt recipe SRGAN mới.
Không bỏ kết quả best792/B260/B833, không tự mở training hoặc đổi sang bài toán khác.

Khi cập nhật kế hoạch, ghi rõ nhãn **đề chính thức**, **nhóm đã thống nhất** hoặc **đề xuất**.
Thay đổi một đề xuất thành quyết định cần bằng chứng người dùng đồng ý, không chỉ vì nó có trong báo cáo.
