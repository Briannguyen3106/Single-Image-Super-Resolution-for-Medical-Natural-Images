# Chọn best và quyết định học tiếp cho G mặt

Ngày12/12/2026. Phạm vi: đọc nghiên cứu, rà code và tính lại từ validation đã lưu. Không chạy suy luận/training mới, không đổi notebook, best lịch sử hoặc lựa chọn web.

## 1. Kết luận

Đề xuất điểm chọn checkpoint:0,70×NME mặt chuẩn hóa +0,20×LPIPS mặt chuẩn hóa +0,10×LPIPS ảnh tự nhiên chuẩn hóa. Chuẩn hóa bằng cách chia mỗi chỉ số cho giá trị G145k trên cùng validation; điểm thấp hơn tốt hơn. Đây là trọng số ưu tiên của ứng dụng, không phải hệ số tối ưu do paper chứng minh hoặc hệ số loss training.

Ưu tiên70% cho cấu trúc vì người dùng cần mắt–mũi–miệng hợp lý và chấp nhận mặt mềm; giữ30% cho chất lượng cảm nhận, trong đó mặt có ưu tiên cao hơn ảnh tự nhiên. Với chuẩn hóa này, giảm1%NME có thể bù tăng3,5%LPIPS mặt nếu thành phần tự nhiên không đổi; hệ số diễn tả mức đánh đổi phần trăm so baseline, không có nghĩa70%chất lượng ảnh được giải thích bởi landmark.

Giữ20k trên web và dừng lượt hiện tại. Chưa có đủ bằng chứng rằng thêm update cùng cấu hình đáng chi phí. Chấm last20k trên test tách biệt là bước đánh giá tiếp theo hợp lý hơn tăng số update.

## 2. Cơ sở nghiên cứu và giới hạn

| Nguồn gốc | Nội dung đối chiếu | Áp dụng |
| --- | --- | --- |
| [Super-FAN, §5](https://www.adrianbulat.com/downloads/SuperFAN/face_super_resolution_and_landmarks.pdf) | Chấm PSNR/SSIM, độ chính xác landmark và quan sát ảnh; PSNR/SSIM cao không bảo đảm ảnh đẹp. | Giữ cấu trúc thành mục tiêu đánh giá độc lập; không bỏ chất lượng ảnh. |
| [OSDFace, §4.1](https://arxiv.org/html/2411.17163v2) | Báo LPIPS/DISTS, landmark distance và độ lệch embedding danh tính như các mặt khác nhau của kết quả. | Một điểm LPIPS không đại diện toàn bộ ngũ quan hay danh tính. Không tự nhận ta đã đo ArcFace. |
| [Marler & Arora, 2010](https://link.springer.com/article/10.1007/s00158-009-0460-7) | Abstract thảo luận ý nghĩa của trọng số, ưu tiên và hạn chế khi dùng weighted sum. Chỉ truy cập được abstract. | Không gọi một bộ hệ số tùy chọn là chuẩn chung; kiểm độ nhạy với ưu tiên. |

Trong các nguồn đã đọc không tìm thấy bộ70/20/10chuẩn để chọn checkpoint cho recipe G145k của project. Không sao chép trọng số loss hoặc fidelity knob của model khác sang hệ số đánh giá. Đề xuất hiện tại là lựa chọn engineering theo mục tiêu người dùng, cần ghi rõ như vậy trong báo cáo.

## 3. Đối chiếu code và kết quả

`training/face_sr/face_models.py::acceptance` hiện tối thiểu hóa NME trong các ứng viên thỏa mọi kiểm tra, bao gồm yêu cầu LPIPS mặt/tự nhiên không tăng quá1e-6. Vì vậy không phải chỉ dùng LPIPS, nhưng hai ràng buộc này phủ quyết mọi checkpoint mới. Quy tắc cũ quá chặt nếu chấp nhận đánh đổi texture để sửa ngũ quan.

Điểm theo đề xuất70/20/10, tính từ5.000mặt và50ảnh validation đã đo:

| Update fine-tune | NME mặt | LPIPS mặt | LPIPS tự nhiên | Điểm |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0,030325 | 0,069437 | 0,131102 | 1,000000 |
| 5.000 | 0,020304 | 0,104387 | 0,142126 | 0,877773 |
| 10.000 | 0,018996 | 0,108188 | 0,139908 | 0,856838 |
| 15.000 | 0,018730 | 0,106177 | 0,138678 | 0,843958 |
| 20.000 | 0,018571 | 0,107579 | 0,138918 | 0,844505 |

15k có điểm tổng hợp nhỏ nhất;20k có NME mặt/mũi nhỏ nhất. Chênh điểm15k–20k chỉ0,000547; không suy thành phần trăm chất lượng ảnh hoặc khẳng định khác biệt thống kê. ZIP cuối chỉ có best0 và last20k, không chứa trọng số mốc15k. Không cần bỏ20k đang được người dùng chấp nhận chỉ vì chênh điểm này.

Kiểm độ nhạy trên số liệu có sẵn:50/40/10chọn baseline;60/30/10và70/20/10chọn15k;80/10/10chọn20k. Lựa chọn phụ thuộc mức đánh đổi chấp nhận, không có model thắng mọi ưu tiên. Không sửa trọng số để ép20k thắng.

## 4. Có nên học tiếp?

Từ10k→20k, NME chỉ giảm thêm khoảng2,24%. Từ15k→20k, NME giảm0,85%, NME mũi giảm0,68%, trong khi LPIPS mặt tăng1,32% và LPIPS tự nhiên tăng0,17%. Điểm tổng hợp đề xuất không tốt thêm ở mốc cuối.

Log cuối ghi step20.000 và LR≈1e-6, đúng đáy lịch cosine1e-5→1e-6 đã chốt. Recipe đã kết thúc; không phải phiên bị tạm ngắt để chỉ đặt RESUME_FROM=auto. Mở rộng total_updates còn làm thay lịch/config của run. Các số liệu này cho thấy lợi ích biên giảm; chưa chứng minh đã đạt tối ưu toàn cục hay chắc chắn overfit.

Đổi hệ số chọn best không thay trọng số G và không tự làm ảnh tốt lên. Nếu về sau còn ca lỗi cụ thể, cần xác định lỗi/dữ liệu/loss và ngân sách trước khi đề xuất lượt mới; hiện không mở lượt mới chỉ để tăng số update.

## 5. Quy tắc dùng đề xuất

Điểm tổng hợp dùng xếp hạng; vẫn kiểm tỷ lệ mất landmark, mắt/mũi/miệng và từng kích thước LR để không che nhóm bị hỏng. Báo riêng PSNR/SSIM/LPIPS và quan sát ảnh cố định. NME hiện dùng điểm HR tự động, chưa chứng minh giữ danh tính hoặc biểu cảm.

Đây là phân tích hậu nghiệm trên validation. Cần cố định tiêu chí trước lượt đánh giá tiếp theo; không dùng test chọn hệ số. `best.pt`/báo cáo cũ giữ nguyên; test trong ZIP đánh giá best0, chưa đánh giá last20k.

Bằng chứng máy tính: `outputs/runs/face_sr/fb0a02ab3aa6650fac5fd67c/sessions/intake_20261212T013541Z_4cde5256/selection_review.json`. Tái tính bằng `python training/face_sr/review_selection.py`; chỉ đọc kết quả đã lưu.
