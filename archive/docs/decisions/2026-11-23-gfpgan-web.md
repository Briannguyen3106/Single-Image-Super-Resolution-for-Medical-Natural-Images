# Thêm lựa chọn GFPGAN trong web

Ngày23/11/2026, người dùng đồng ý tích hợp GFPGAN sau khi báo ảnh mặt người bị biến dạng ở cả SRResNet/SRGAN.
Phạm vi đã được đồng ý: thêm checkbox để tạo ảnh riêng, so sánh với các model hiện có.
Đây là tính năng thử của nhóm, không phải yêu cầu mới của giảng viên hoặc thí nghiệm train mới.

Dùng GFPGANv1.4 pretrained của TencentARC; giữ nền từ SRGANbest145k hiện tại.
Không tải Real-ESRGAN hoặc ghép trọng số hai generator.
Phát hiện/căn chỉnh mặt từ LR gốc, phục hồi từng crop512 rồi inverse-warp và mask mềm lên nềnx4.
Giữ ảnh đầu vào bên trái, mọi kết quả ở giữa và HR tham chiếu ngoài cùng bên phải, trên một hàng.
Tick đồng thời SRGAN/GFPGAN sẽ dùng chung một lần suy luận SRGAN.

Chọn kiến trúc clean của gfpgan1.3.8, facexlib0.3.0 và BasicSR1.4.2.
Theo upstream, bản clean chạy Windows/CPU mà không cần CUDA extension tự biên dịch.
V1.4 được tác giả giới thiệu thêm chi tiết và cải thiện identity so vớiV1.3; chưa có bằng chứng riêng trên ảnh người dùng.
Không gắn kết quảGFPGAN với metricSRGAN hiện có hoặc hứa giữ đúng danh tính.

Thư viện cài vào `.venv-gfpgan` kế thừa Torch/CUDA hiện tại; không tự đổi Torch/torchvision/numpy.
Ba checkpoint chỉ tải khi chạy setup; ghi nguồn, kích thước, SHA256 lúc tải đầu.
Web kiểm hash trước nạp và không tự truy cập mạng trong đường xử lý ảnh.
Không phát hiện mặt thì trả nềnSRGAN với nhãn rõ ràng; lỗi inference phải báo lỗi thay vì giả vờ phục hồi thành công.

[Bằng chứng và phần chưa chạy](../reviews/2026-11-23-gfpgan-web.md).
[Hướng dẫn sử dụng](../LOCAL_WEB.md).

## Bổ sung khoanh tay ngày23/11

Sau phản hồi mặt nhỏ0860 bị bỏ sót, người dùng đồng ý thử thao tác khoanh một vùng đểGFPGAN xử lý.
Detector nhìn crop từLR phóngBicubic tối đa4lần; chỉ trong chế độ chọn tay dùng ngưỡng0.5 thay cho0.97.
Không áp bộ lọc khoảng cách hai mắt5pixelLR lên vùng đã được người dùng chỉ định.
Landmark được đưa về tọa độLRgốc rồi căn chỉnhFFHQ512, chạy cùngGFPGANv1.4.
Kết quả được mask như cũ và chặn mọi thay đổi ngoài hộp chọn khi ghép nềnSRGAN.
Không ép resize một hình chữ nhật bất kỳ thành mặt nếu không có landmark.
Chế độ tự động giữ nguyên đường chạy cũ; chọn vùng sai/không phát hiện được phải báo rõ.

Đây là thử khả thi giao diện/đường xử lý; model/khuôn mặt tạo ra vẫn chưa được người dùng chấp nhận.
Không thêm mức trộn hoặc model mới trong thay đổi này.
[Kết quả, giới hạn và tình trạng kiểm HTTP](../reviews/2026-11-23-gfpgan-manual-region.md).

## Nhiều vùng và đổi nguồn mặt

Người dùng yêu cầu kéo nhiều vùng trong một lượt, sau đó đề nghị dùng ảnhSRGAN làm nguồn vìLR quá nhòe.
Đã chọnSRGAN làm mặc định, giữdropdownLR để so sánh; không đổiGFPGANweights hoặc recipeSRGAN.
NguồnSRGAN có kích thước×4 nênhelperghépởscale1; nguồnLRghépởscale4. Kết quả cuối luôn×4 so với đầu vào.
Tọa độ vùng/API/metadata luôn theoLR; khi dùng nguồnSRGAN nhân4 cho bước crop/căn chỉnh rồi quy vềLR khi ghi metadata.
Chế độ tự động áp ngưỡng mắt5pixel theoảnhnguồn; nguồnSRGAN vì thế cũng đổi điều kiện phát hiện so vớiLR.

Tối đa10vùng không chồng nhau, được đánh số và xóa riêng. Mỗi vùng nhìn cùng nguồnSRGAN/LR ban đầu.
Không có landmark ở một vùng thì giữSRGANvùngđó và ghi thông báo, các vùng tốt vẫn xuất kết quả; tất cả lỗi thì jobbáolỗi.
Lỗi model/NaN/OOM không được coi là thiếuface; giữ đường xử lý lỗi vàCPUfallback riêng.

Lý do ban đầu chọnLR là tránh đưa chi tiếtSGdựngsai vàoGFPGAN. Lựa chọnSRGAN mới có thể giúp tìm/căn chỉnh mặt rõ hơn,
nhưng chưa có bằng chứng nó luôn giữ đúngbiểu cảm/danh tính hơnLR; giữ cả hai lựa chọn để đối chiếu.
[Kiểm bằng model thật, giao diện và giới hạn](../reviews/2026-11-23-gfpgan-multi-source.md).

Nguồn chính thức:

- [TencentARC/GFPGAN README, modelv1.4 và Apache2.0](https://github.com/TencentARC/GFPGAN).
- [Đường xử lý GFPGANer](https://github.com/TencentARC/GFPGAN/blob/master/gfpgan/utils.py).
- [Kiến trúc GFPGANv1Clean](https://github.com/TencentARC/GFPGAN/blob/master/gfpgan/archs/gfpganv1_clean_arch.py).
- [facexlib căn chỉnh, phân vùng và ghép mặt](https://github.com/xinntao/facexlib/blob/master/facexlib/utils/face_restoration_helper.py).
