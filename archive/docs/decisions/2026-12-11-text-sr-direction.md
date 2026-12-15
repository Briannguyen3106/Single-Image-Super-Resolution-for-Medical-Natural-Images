# Hướng cải thiện chữ được lựa chọn

> **Đã rút lại cho mục tiêu nâng cấp SRGAN tổng thể.** Người dùng loại bản fine-tune20k khỏi phương án sử dụng ngày11/12/2026. Giữ G145k làm baseline; xem [phân tích lỗi objective và sửa validation](../reviews/2026-12-11-srgan-text-methodology-correction.md). Nội dung dưới đây lưu quyết định cũ để đối chiếu, không phải hướng dẫn hiện hành.

Ngày11/12/2026. Người dùng yêu cầu dừng các vòng thử nghiệm và chọn một hướng có thể thực thi.
Đây là lựa chọn kỹ thuật của assistant theo yêu cầu đó; chưa phải recipe đã chạy hay bằng chứng chất lượng mới.

## Lựa chọn

**Fine-tune trực tiếp G từ checkpoint SRGAN145k, dùng dữ liệu chữ HierText đã chuẩn bị trộn với DIV2K,
tối ưu độ trung thành bằng L1 ảnh và loss gradient đối chiếu SR/HR.**
Giữ kiến trúcRGB×4 và đường inference hiện có. Trong lượt thích nghi này chỉ cập nhật G,
không dùng adversarial loss/D hoặc VGG perceptual loss. Đây là fine-tune tái tạo trên G đã học GAN,
không phải một lượt adversarial training mới.

Mục tiêu ưu tiên: bám màu/hình dạng HR, giảm lệch biên và nét giả; chấp nhận khả năng texture bớt gắt.
Gradient loss khuyến khích biên khớp HR, không tự cung cấp hiểu biết nội dung hoặc bảo đảm ký tự luôn đúng.

## Căn cứ chọn trong điều kiện thiếu thời gian

- Tận dụng G145k và bộ dữ liệu đã có; không cần train lại SRResNet rồi xây lại SRGAN.
- L1 ràng buộc giá trị ảnh, gradient loss ràng buộc thay đổi không gian/biên.
  TSRN đã dùng loss gradient SR–HR trong bài toán chữ; chuyển nguyên lý sang G×4 là lựa chọn engineering,
  không phải kết quả paper đã chứng minh cho checkpoint của project.
- Bỏ D ở lượt thích nghi giúp không cần ghép D khác mốc vào G-only145k, giảm chi phí và độ phức tạp.
  Việc ưu tiên fidelity hơn texture cũng là lý do không tiếp tục objective VGG/GAN cũ.
  Không quy toàn bộ lỗi chữ cho GAN vì SRResNet cũng đã có lỗi tương tự.
- Trộn DIV2K nhằm giảm nguy cơ mất khả năng xử lý ảnh tự nhiên khi chuyển miền; chưa có kết quả đo xác nhận.
- Dùng cả LR bicubic và LR degraded nhẹ đã chuẩn bị nhằm bao phủ đầu vào lý tưởng và blur/nén nhẹ.
  Không áp dụng degradation nặng làm mất gần hết tín hiệu chữ.
- Loss chỉ chạy khi fine-tune; inference vẫn một G nên không thêm module OCR hoặc bước phục hồi phụ vào web.

Không chọn Text Gestalt/OCR guidance ở thời điểm này: phụ thuộc recognizer, checkpoint/bảng phân rã chưa xác minh,
code/môi trường cũ và crop chuẩn hóa khác pipeline×4. Không chọn đổi backbone/model ngoài project.
Đây là quyết định về thời gian, rủi ro tích hợp và mục tiêu fidelity, không khẳng định các hướng đó kém hơn về chất lượng tối đa.

## Ranh giới thực hiện

Không mở ma trận ablation hoặc vòng tìm model/hyperparameter.
Một lượt fine-tune theo cấu hình cố định sẽ vẫn cần giới hạn thời gian/update và lưu checkpoint.
Chưa tự đặt thời gian train thực tế hoặc bảo đảm tốc độ khi chưa đo trên cấu hình tương ứng.
Không triển khai notebook hoặc chạy model trong công việc lựa chọn hướng này.

Kiểm tra chất lượng đầu ra sau lượt train vẫn cần thiết trước khi thay model web;
đây không phải đề xuất mở lại nhiều nhánh thử nghiệm.
Giữ G145k gốc và kết quả SRGAN baseline để báo cáo, có thể quay lại nếu bản thích nghi không phù hợp.
Không thay web, weights hoặc kết quả báo cáo chỉ từ lập luận.

## Nguồn

- [Khảo sát và audit code trước đó](../research/2026-12-10-text-restoration-options.md).
- [TSRN, ECCV2020, mục4.4 Gradient Profile Loss](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123550647.pdf).
- [Text Gestalt: code loss và phụ thuộc recognizer](https://github.com/FudanVI/FudanOCR/blob/dce719068c7a7378c1b112438dd656b57d9fc777/text-gestalt/loss/stroke_focus_loss.py).
- [Recipe GAN của project](2026-11-22-lesson25-msrgan.md).

## Bàn giao tiếp theo11/12

Theo yêu cầu bước tiếp theo và tối ưuGPU T4, đã[soạn notebook/gói G145k](../experiments/text-sr-finetune-kaggle.md) theo hướng này.
Cấu hình cốđịnh AMPFP16/lossFP32, batch32,20kupdate, session3giờ; chưa chạytraining hoặc xác nhận chấtlượng.
