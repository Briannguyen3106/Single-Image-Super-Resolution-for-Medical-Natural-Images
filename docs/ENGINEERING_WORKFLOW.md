# Research và chọn giải pháp cho Application Track

Nguyên tắc do người dùng yêu cầu: gặp vấn đề phải nghiên cứu ai đã gặp, cách họ xử lý và
bằng chứng hiệu quả, rồi học và vận dụng. Ưu tiên giải quyết được nhu cầu trong hệ thống thực tế.
Đây là cách làm việc của project, không phải một rubric mới của giảng viên.

## Thứ tự thực hiện

1. **Xác định vấn đề cụ thể.** Ghi triệu chứng, đầu vào, điều kiện xảy ra và tiêu chí giải quyết.
   Phân biệt lỗi hiển thị/preprocessing/inference với giới hạn chất lượng của model.
2. **Research kinh nghiệm đã có.** Tìm paper, repo chính thức, issue, model card và ví dụ có cùng vấn đề.
   Xem người khác xác nhận nguyên nhân bằng gì, giải pháp nào có hiệu quả và trường hợp nào thất bại.
3. **Đối chiếu khả năng sử dụng.** Kiểm code/checkpoint còn lấy được, input/output, hệ số upscale,
   preprocessing, phụ thuộc, giấy phép, thiết bị và chi phí tích hợp. Đọc đường chạy thực tế.
4. **Chọn và kiểm chứng phương án có triển vọng.** Ưu tiên tái sử dụng/tích hợp giải pháp có sẵn.
   Thử trên cùng ảnh đại diện và cùng tỷ lệ hiển thị trong phạm vi thực thi đã được cho phép.
   Đọc tài liệu hoặc kiểm tĩnh không tự chứng minh ảnh của người dùng đã được cải thiện.
5. **Chỉ tự cải tiến khi có khoảng trống cụ thể.** Nêu giải pháp đã xem/thử, vì sao chưa đáp ứng,
   phần cần thích nghi hoặc fine-tune, ngân sách và tiêu chí dừng. Xin quyết định đúng phạm vi trước thí nghiệm mới.

Không cần khảo sát vô hạn. Mức research phải đủ để ra quyết định có căn cứ, tránh tự dựng lại
giải pháp đã có hoặc kéo dài một hướng chỉ vì đã bỏ công chuẩn bị dữ liệu/code.

## Kết quả research cần giúp trả lời

- Ai đã gặp đúng hoặc gần đúng lỗi này, trên loại ảnh/degradation nào?
- Họ đã xử lý bằng pipeline/model/training như thế nào, và bằng chứng hiệu quả là gì?
- Có code và weights để áp dụng ngay không; khác project của ta ở điểm nào?
- Phương án nào phù hợp nhất với nhu cầu, tài nguyên, thời gian và phạm vi đề tài?
- Phần nào là điều nguồn đã xác nhận, phần nào là suy luận, phần nào còn phải thử trên project?

Liệt kê tên paper, thêm một model theo mức phổ biến hoặc tìm được dataset mới chưa hoàn thành bước này.
Model/preprocessing phải được đối chiếu với checkpoint thực sự dùng; không chỉ dựa trên tên nhãn.

## Áp dụng cho lỗi nét chữ hiện tại

Người dùng đã chỉ ra chữ bị biến dạng ở cả SRGAN và SRResNet. Chưa đủ bằng chứng quy nguyên nhân
chỉ cho GAN loss hoặc kết luận fine-tune là cách tối ưu. Research cần xem các giải pháp giữ cấu trúc chữ,
restoration trên ảnh có resize/JPEG/blur và phương án tích hợp có sẵn trước khi chốt cách cải tiến.
Ảnh sắc hơn, LPIPS tốt hơn hoặc OCR đọc đúng hơn không tự đồng nghĩa mọi nét chữ đều đúng.

Giữ bộ HierText đã chuẩn bị như một tài nguyên có thể dùng. Việc đã tạo dữ liệu không bắt buộc
project phải fine-tune. Chưa có notebook fine-tune chữ, chưa đổi G145k hoặc cấu hình training.
Chỉ tạo recipe mới sau khi giải thích được vì sao giải pháp đang có chưa đáp ứng.
