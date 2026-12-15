# Thảo luận giữ cấu trúc chữ và công trình

Ngày13/12/2026. Người dùng hỏi khả năng fine-tune chữLatin/công trình sau lượt mặt và nhận xét ảnh các vật thể do con người tạo ra bị méo. Đây là thảo luận hướng tiếp theo; chưa đồng ý một recipe, chưa soạn notebook/train hoặc đổi model.

Nhận xét phù hợp nhóm lỗi **mất nhất quán hình học**: nét ký tự, cạnh thẳng, góc và chi tiết lặp dễ lộ sai lệch. Không đủ bằng chứng kết luận mọi vật thể nhân tạo đều kém hoặc model có một cơ chế riêng làm hỏng nhóm đó. Mặt cũng có ràng buộc cấu trúc dù không phải đồ vật nhân tạo.

Nguồn chính đã đọc:

- [SPSR,CVPR2020](https://arxiv.org/html/2003.13081v1), đặc biệt Figure1/§1/§3: SRGAN/ESRGAN có thể tạo cạnh sắc nhưng cong/méo trên tường gạch; đề xuất gradient branch và gradient-space loss. Bản đầy đủ có thay kiến trúc, không phải chỉ thêm một Sobel loss vào G là tái lập được kết quả.
- [TSRN/TextZoom,ECCV2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123550647.pdf), §4–5: cấu trúc chuỗi, gradient profile loss, căn chỉnh cặpLR/HR và chấm recognition. Thí nghiệm128×32/64×16 là×2, khác×4 toàn ảnh của project; không sao chép nguyên recipe/hệ số hoặc gọi TextZoom là bộ×4 sẵn dùng.
- [SelfExSR/Urban100 chính thức](https://github.com/jbhuang0604/SelfExSR): có benchmarkUrban100 cho cấu trúc đô thị. Nếu dùng làm benchmark thì giữ tách train, không train rồi báo điểm trên cùng100ảnh như dữ liệu chưa thấy.

Kinh nghiệm project: cả [L1/gradient20k](../../archive/docs/runs/text_sr_b783cb8efe2ec13b40d37d0c.md) và [GAN+OCR20kv2](../../archive/docs/runs/text_sr_v2_cd769562ded56654083a6c1b.md) đã bị người dùng loại sau quan sát. V2 giảmCER nhẹ nhưng giảm chất lượng ảnh tự nhiên; recognizer cũng sai nhiều trênHR và logD có dấu hiệu phân biệt quá dễ. Không suy nguyên nhân duy nhất hoặc lặp lại cùng recipe rồi hứa sẽ tốt.

Hướng có thể nghiên cứu triển khai: tạo nhánh từ checkpoint mặt được chốt; dữ liệu đa nhóm và retention/replay để giữ ngũ quan/tự nhiên trong lúc học chữ/cạnh công trình. Gradient/edge là tín hiệu hình học; chữ còn cần kiểm nội dung ký tự và alignment. Không dùng chỉLPIPS hoặc độ sắc để kết luận chữ đúng/cạnh đúng.

Cần đánh giá riêng: NME mặt, OCR/CER trên crop phù hợp, PSNR/SSIM/LPIPS và kiểm cạnh/góc/hoa văn cùngHR. Chưa chọn datasettrain cho công trình, chưa pin triển khai hoặc chốt hệ số mới. Không đưa ý tưởng này thành kết quả đã làm trong report hiện tại.

Cập nhật sau khi người dùng yêu cầu chuẩn bị trong lúc chờ và đọc cả GitHub: [bản đối chiếu code/dữ liệu](../research/2026-12-13-structure-preparation.md). Đã chạy audit từ metadata/output cũ, xem6cropHR và đọc native LDL/TATT. Chưa mở lượt train.
