# Thử CodeFormer trước khi mở fine-tuning

Người dùng cần mặt nhỏ sauSRGAN có cấu trúc ngũ quan hợp lý, giữ đặc điểm/biểu cảm;
GFPGAN hiện chưa được chấp nhận trên0860. Người dùng đồng ý thử và yêu cầu tiếp tục sau lỗi kết nối.

Thêm CodeFormer pretrained thành checkbox riêng, mặc định lấy mặt từSRGAN145k.
Dùng cùng bộ vùngLR/căn chỉnh/ghép nhưGFPGAN để so sánh trên cùng đầu vào.
Cho chọnw0/0,5/1, mặc định0,5; số lớn ưu tiên fidelity với nguồn, có thể giữ cả artifactSRGAN.
Ngoài vùng khoanh giữ nguyênSRGAN, HR luôn nằm sau các kết quả.

Tái sử dụng code/checkpoint tác giả, có nguồn/ref/SHA và license; không tựtrain model mặt ở bước này.
Dùng lại môi trườngGFPGAN, không thay Torch/CUDA/BasicSR. Thiếuasset báo chạysetup, không tải trongjob.
Không thayG/D, checkpointSRGAN, recipe, tiêu chí chọnbest hay notebook.

Điểm dừng: cài/nạp đúng model, API/UI/PNG và vùng ghép đạt, giao cho người dùng so ảnh.
Chất lượng mặt, biểu cảm và quyết định dùng model nào vẫn mở; không coi chạy được là tốt hơnGFPGAN.
Sau thử trên một nhóm mặt đại diện mới quyết định có cần dataset/fine-tune.

[Bằng chứng và nguồn](../reviews/2026-12-03-codeformer-web.md).
