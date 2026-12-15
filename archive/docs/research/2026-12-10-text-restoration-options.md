# Research cải thiện chữ của SRGAN hiện có

Ngày10/12/2026. Đây là khảo sát nguồn và tính tương thích, chưa phải kết quả thử nghiệm.

## Mục tiêu đã được người dùng làm rõ

Cải thiện **SRGAN đã train của project**: phóng lớn×4, làm rõ chữ và giảm biến dạng nét/ký tự.
Ưu tiên tận dụng checkpoint hiện có và kinh nghiệm đã được công bố.
Các model ngoài project dùng làm nguồn học hỏi hoặc đối chứng; thay model không phải mục tiêu mặc định.
Chưa chốt fine-tune, hệ số loss, lịch train hoặc yêu cầu train lại SRResNet.

SRGAN hiện dùng G Modified SRResNet noBN B16F64×4, khởi tạo từ SRResNet995k,
đã trainGAN400k, chọn best145k theo LPIPS.
LossG của lượt cũ là0,01L1 +1VGGconv5_4 pre-ReLU +0,005BCEGAN.
[Recipe đã chốt](../decisions/2026-11-22-lesson25-msrgan.md).

Người dùng quan sát chữ bị méo ở cả SRResNet và SRGAN. Vì vậy chưa có cơ sở quy toàn bộ lỗi cho D/GAN.
Khác biệt ảnh thực với LR bicubic của tập train, thiếu giám sát cấu trúc chữ và giới hạn thông tin LR
là các giả thuyết cần phân biệt. Chưa xác nhận nguyên nhân từ ảnh chụp giao diện.

## Những công trình sát vấn đề và phần có thể học

| Nguồn | Cách tác giả xử lý | Khả năng áp dụng cho G hiện có | Khoảng trống còn lại |
| --- | --- | --- | --- |
| TSRN / TextZoom, ECCV2020 | Dữ liệu LR/HR chụp thật; gradient profile loss đối chiếu biên SR với HR; xử lý lệch cặp ảnh | Loss trên ảnh đầu ra có thể chuyển sang G×4, không bắt buộc thay G | Paper thử word crop LR64×16→HR128×32; không chứng minh trực tiếp hiệu quả trên MSRGAN×4 của ta. Hai đường dẫn loss đoán trong repo trả404, chưa xác minh code loss gốc |
| Text Gestalt, AAAI2022 | Recognizer đã học phân rã nét tạo attention map; ràng buộc map SR gần HR khi train | Có code loss nhận `sr_img, hr_img, label`; có thể giữ G và thêm giám sát khi fine-tune. Bộ hướng dẫn nét không cần chạy khi suy luận | Cần checkpoint recognizer và bảng phân rã; repo dùng Python3.6, CUDA hard-code, word crop chuẩn hóa×2; phải chuyển đổi cẩn thận |
| Task-driven real-world SR of document scans, arXiv2506.06953v1 | Fine-tune SRResNet với tín hiệu từ bộ phát hiện/nhận dạng chữ, keypoint và màu; phân tích dữ liệu scan thật so với bicubic | Bằng chứng gần kiến trúc của ta cho hướng thêm supervision chuyên biệt vào mạng có sẵn | Là preprint và bài toán scan; chưa xác minh một bộ code/checkpoint SR hoàn chỉnh dùng ngay. Không suy kết quả paper thành kết quả project |
| Real-ESRGAN / BSRGAN | Mô phỏng blur/resize/noise/JPEG để giảm chênh lệch LR tổng hợp với ảnh thực | Học cách tạo degradation và paired fine-tune; không cần chuyển weights sang kiến trúc khác | RRDBNet pretrained không tương thích trực tiếp G B16F64. Cải thiện ảnh thực không đồng nghĩa giữ đúng chữ |

Nguồn chính:

- [TSRN/TextZoom paper, mục4.4 và5.1](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123550647.pdf).
- [Text Gestalt paper](https://arxiv.org/abs/2112.08171), [code tác giả](https://github.com/FudanVI/FudanOCR/tree/dce719068c7a7378c1b112438dd656b57d9fc777/text-gestalt).
- [Task-driven SR, phương pháp và chiến lược fine-tune](https://arxiv.org/html/2506.06953v1).
- [Real-ESRGAN hướng dẫn fine-tune](https://github.com/xinntao/Real-ESRGAN/blob/a4abfb2979a7bbff3f69f58f58ae324608821e27/docs/Training.md), [BSRGAN](https://github.com/cszn/BSRGAN/tree/5ce1a9c6ae292f30ccfce4b597ecb73c70401733).

## Đã kiểm code gì, giới hạn đến đâu

Đã lưu source của7repo, pin commit và SHA256 từng file; không import/thực thi code tải về.
Manifest ở `outputs/research/text_sr_20261210/sources.json` và `source_manifest.json` từng repo.
TATT, Real-CUGAN và các repo diffusion được khảo sát rộng trước khi người dùng làm rõ mục tiêu;
chưa chọn làm hướng triển khai. Không cần khảo sát tiếp chúng để thay SRGAN.

Text Gestalt, commit `dce719068c7a7378c1b112438dd656b57d9fc777`:

- `loss/stroke_focus_loss.py`: MSE ảnh + L1 attention map nhân `stroke_lambda`.
  Đây là hướng dẫn cấu trúc nét, không phải OCR rồi vẽ đè chữ mới.
- File yêu cầu `english_decomposition.txt` và `pretrain_transformer_stroke_decomposition.pth`.
  README có link Baidu cho weights/resources; **chưa tải hoặc xác minh truy cập các asset đó**.
- Config mặc định HR128×32, scale2; G của ta nhận ảnhRGB×4. Cần lấy crop từ SR/HR cùng tọa độ,
  chuẩn hóa riêng cho mạng hướng dẫn; không ép toàn ảnh/bìa sách thành một word crop.
- Hàm dựng recognizer gọi `.eval()`; điều này tự nó không khóa gradient tham số.
  Nếu chuyển sang project phải khóa weights recognizer, giữ gradient từ nhánh SR về G;
  nhánh HR có thể không lưu graph. Chưa triển khai thay đổi đó.
- Training loop còn nhân loss100 và clip gradient0,25. Không sao chép hệ số loss sang recipe của ta
  mà bỏ qua reduction, normalization và các hệ số bên ngoài.
- Chưa kiểm đủ license của các thành phần/weights, chưa đo VRAM hoặc khả năng chạy trên Kaggle.

Real-ESRGAN commit `a4abfb2979a7bbff3f69f58f58ae324608821e27`:
config paired fine-tune dùng RRDBNet23block và `params_ema`, khác G/checkpoint của ta.
File config còn chỉ `pretrain_network_g` sang RealESRNet trong khi hướng dẫn liệt kê tải RealESRGAN.
Đây là lý do phải đối chiếu đường chạy thực tế; không dùng nguyên recipe của repo cho checkpoint project.

## Hướng nên xem xét tiếp trong phạm vi đã chốt

Ưu tiên khảo sát chuyển **giám sát biên/nét chữ vào việc fine-tune G hiện tại**.
Gradient loss là đối chứng gọn, không cần model phụ/nhãn nội dung; stroke/OCR guidance là nhánh mạnh hơn
nhưng phụ thuộc chất lượng và khả năng lấy asset của recognizer. Chưa kết luận nhánh nào thắng.

Không cần mặc định fine-tune SRResNet trước rồi train lại SRGAN từ đầu.
Có thể khởi tạo G từ SRGAN145k để thử thích nghi; đây sẽ là lượt fine-tune mới, không phải resume nguyên lượt cũ.
Nếu dùng GAN loss thì phải chọn cách khởi tạo/thích nghi D phù hợp; checkpoint G-only145k không chứa D cùng mốc.
Hệ số perceptual/adversarial và cách giữ chất lượng ảnh tự nhiên cần kiểm chứng thay vì tăng tùy ý.

HierText47.946cặp người dùng đã chuẩn bị là tài nguyên có thể tận dụng, chưa phải bằng chứng training sẽ sửa lỗi.
Cần kiểm crop/nhãn, chữ còn đủ thông tin, cách tạo LR và tách split theo ảnh gốc trước.
Giữ một phần ảnh tự nhiên khi thích nghi là lựa chọn cần cân nhắc để giảm suy giảm ngoài vùng chữ;
chưa chốt tỷ lệ hoặc recipe.

Tiêu chí đánh giá nên bao gồm hình dạng/kết nối nét và nội dung chữ trên crop có HR/nhãn,
CER/word accuracy từ recognizer cố định, cùng PSNR/SSIM/LPIPS và chất lượng ảnh tự nhiên.
OCR chỉ là tín hiệu hỗ trợ: điểm OCR cao không tự chứng minh font/nét trung thành.
Không chọn checkpoint chữ chỉ theo LPIPS toàn ảnh như lượt GAN cũ.

Cập nhật11/12: người dùng yêu cầu dừng các vòng thử nghiệm và chọn một hướng.
Đã [chọn fine-tune G145k bằng L1/gradient trên HierText trộn DIV2K](../decisions/2026-12-11-text-sr-direction.md).
Không còn đề xuất mở một vòng so nhiều nhánh; chưa soạn notebook, chạy inference hoặc training mới.
