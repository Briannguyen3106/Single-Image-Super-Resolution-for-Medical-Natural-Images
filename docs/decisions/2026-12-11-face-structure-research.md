# Cải thiện ngũ quan từ SRGAN145k

Ngày11/12/2026. Phạm vi: nghiên cứu phương pháp và đọc code; chưa train, chưa tạo checkpoint mới. Mục tiêu là mặt nhỏ có mắt–mũi–miệng đúng cấu trúc, chấp nhận HR còn mềm. Giữ kiến trúc và trọng số G145k làm điểm xuất phát.

## 1. Kết luận

Chọn **fine-tune G với giám sát cấu trúc mặt**, học theo heatmap supervision của Super-FAN. FAN là mạng xác định vị trí ngũ quan dùng khi học; khi phục vụ trên web vẫn chỉ chạy G. Đây là phương án thích nghi vào G của project, chưa có bằng chứng thực nghiệm trên checkpoint này.

## 2. Người khác làm thế nào

| Tham chiếu | Kết quả đọc paper/code | Phần phù hợp với ta |
|---|---|---|
| [Super-FAN](https://www.adrianbulat.com/downloads/SuperFAN/face_super_resolution_and_landmarks.pdf), §4.3–4.5 | Mặt16×16→64×64; so heatmap của SR với HR bằng FAN pretrained. Bản đầy đủ còn học chung G/D/FAN. | Giám sát vị trí ngũ quan trong lúc học; không cần landmark vẽ tay. Không gọi bản thích nghi là tái lập đầy đủ Super-FAN. |
| [DIC/DICGAN](https://arxiv.org/html/2003.13063v1), §3–4 | Code tạo Gaussian heatmap68điểm từ annotation, học pixel+alignment; GAN stage nạp G đã học. Model có4bước phản hồi. | Học dữ liệu/đánh giá cấu trúc; không sao chép thẳng model hoặc hệ số loss ×8 vào G ×4. |
| [FSRNet](https://github.com/tyshiwo/FSRNet) | Snapshot chính thức đọc được là demo Lua/Torch, có script CelebA/Helen ×8. | Tham khảo facial prior; không chọn làm nền triển khai mới trên Kaggle/PyTorch. |

Đặc biệt, paper Super-FAN có thay cả kiến trúc G và cách train. Kết quả công bố của họ không chứng minh rằng chỉ thêm một loss vào G145k sẽ đạt cùng chất lượng.

## 3. Đường code đã đối chiếu

Source được lưu cùng SHA256 tại `outputs/research/face_structure_20261211/sources.json`:

| Repo | Commit | Vị trí đã đọc |
|---|---|---|
| Maclory/Deep-Iterative-Collaboration | `3ff19f1e4232e11b33fcd4c035aadaadf9d445f0` | `HRLandmarkDataset.py`, `SRLandmarkSolver.py`, `SRLandmarkGANSolver.py`, `dic_arch.py`, train JSON, `eval_landmark.py` |
| 1adrianb/face-alignment | `608505febb47082eb83c2e54254294b3044d976f` | `api.py`, native `models/fan.py`, `utils.py` |
| tyshiwo/FSRNet | `b5da5e28012d8de0857b444f322213ea1e3a07c6` | README, hai script demo |
| NVlabs/ffhq-dataset | `4826aa6ea77aa7f1a7802b938ed7c40afb985cda` | README, downloader, license |

DIC lấy crop từ bbox HR, resize HR128 rồi Bicubic xuống LR16; heatmap có kích thước HR/4. Solver truyền gradient từ pixel và heatmap về model, không chỉ tính landmark để in báo cáo. DICGAN còn dùng LightCNN perceptual. Những chi tiết này khác VGG và G một bước của ta.

FAN native là PyTorch, trả list heatmap; lấy phần tử cuối. Wrapper `get_landmarks_from_image` có `@torch.no_grad()`, crop bằng NumPy và `.detach()`: **không dùng wrapper này để tính training loss**. Cần gọi trực tiếp mạng trên tensor ảnh SR và giữ đường gradient về G. Native weights2DFAN4 có URL chính thức; HEAD trả200,95.641.761byte. Chưa tải hoặc strict-load checkpoint FAN trong lượt research này.

## 4. Phương án thích nghi đề xuất

1. Nạp và strict-check G145k; lưu G0 cố định làm đối chiếu. Không sửa kiến trúc16block/64feature/×4.
2. Mỗi cặp mặt: tạo LR từ HR; G tạo SR, target vẫn là HR tương ứng. Các crop và augmentation phải giữ cùng tọa độ.
3. Đóng băng FAN ở eval mode. Nhánh HR tính target không gradient; nhánh SR giữ gradient qua FAN về G. Không dùng argmax landmark làm loss.
4. Loss gồm tái tạo pixel, perceptual và sai số heatmap. Với mắt/mũi/miệng, có thể báo riêng từng nhóm68landmark. Việc chia trọng số nhóm là lựa chọn của project, chưa phải cấu hình đã được paper xác nhận cho G này.
5. Xen kẽ DIV2K **train** và ràng buộc đầu ra G mới gần G0 để hạn chế mất texture tự nhiên. Đây là phần giữ chất lượng đề xuất sau thất bại fine-tune chữ, không phải recipe gốc của Super-FAN.
6. Lượt thích nghi đầu ưu tiên cấu trúc, chỉ cập nhật G; không mở thêm lượt GAN trước khi có kết quả. Việc bắt đầu bằng trọng số GAN không bắt buộc mọi lượt fine-tune đều cập nhật D. Chưa chốt hệ số loss bằng việc sao chép số từ paper.

Phần3–6là thiết kế thích nghi. Paper bản đầy đủ học chung các mạng; không tuyên bố đóng băng FAN đạt cùng kết quả. Không bảo đảm khôi phục đúng mọi ngũ quan nếu LR đã mất tín hiệu hoặc bị che khuất.

## 5. Dữ liệu có thể gắn Kaggle

Chọn [FFHQ Face Data Set](https://www.kaggle.com/datasets/greatgamedota/ffhq-face-data-set), version2. API metadata xác nhận70.000thumbnail128×128,2.101.890.846byte. Bản này đủ làm nguồn HR48/64/96/128cho mục tiêu mặt nhỏ; không cần gói1024×1024nặng89GB. Đây là bản chuyển lên Kaggle của bên thứ ba; chưa đọc từng file ảnh trong môi trường Kaggle.

Nguồn gốc và split tham khảo [FFHQ chính thức](https://github.com/NVlabs/ffhq-dataset). Giữ ID gốc, chia theo ID trước khi tạo LR và kiểm trùng ảnh/ảnh nguồn. Dự kiến60.000train,5.000validation,5.000test từ10.000ảnh validation gốc. Đây là split ảnh, chưa khẳng định tách danh tính.

Cặp kích thước dự kiến: LR12/16/24/32→HR48/64/96/128, luôn ×4; đây là nhiều kích thước trong một recipe, không phải nhiều lượt thử hyperparameter. Tránh chỉ train32→128 rồi mặc định sẽ xử lý tốt mặt10–15pixel. Khởi đầu bằng Bicubic phù hợp ví dụ DIV2K; không tự gộp blur/JPEG nặng vào cùng kết luận.

Dataset FFHQ có metadata68điểm tự động cho ảnh aligned1024, nhưng bản Kaggle chỉ có thumbnail; không mặc định tọa độ tương ứng nếu chưa xác minh phép resize/crop. Có thể dùng FAN trên HR để tạo supervision thay vì chờ nhãn vẽ tay. Chất lượng target phải được kiểm tra trên cả mặt trẻ em, nghiêng và đeo kính; không coi pseudo-label là nhãn hoàn hảo.

Giữ attribution và license nguồn FFHQ kèm dữ liệu dẫn xuất. API mirror ghi license khác cách ghi của bộ gốc; dùng điều khoản bộ gốc làm tham chiếu, không dựa riêng vào nhãn mirror.

## 6. Tiêu chí để nhận checkpoint

- Validation5.000ID tách train; tính riêng từng kích thước LR. Test5.000ID dùng ở cuối, không chọn checkpoint trên test.
- Đo PSNR/SSIM/LPIPS và sai số landmark theo nhóm mắt–mũi–miệng, kèm tỷ lệ không xác định được mặt/landmark. Không bỏ các ca SR thất bại khỏi mẫu số.
- Landmark dùng chấm điểm cần độc lập với nhánh được tối ưu; đối chiếu thêm nhãn HR/đánh giá hình ảnh. Cùng một FAN làm loss và metric có thể tạo đánh giá thiên lệch.
- Crop so sánh lấy từ cùng bbox HR và chiếu xuống LR; không tự căn chỉnh SR riêng để che sai lệch hình học.
- So sánh G145k và G mới trên **toàn100ảnh DIV2K official validation** bằng cấu hình đánh giá đang có. Chưa đặt ngưỡng nhận bằng số khi chưa đo baseline mặt.
- Ảnh0033/0173thuộc DIV2K train, chỉ dùng minh họa và chẩn đoán; không báo chúng như test chưa từng thấy.
- Gốc G145k là ứng viên bước0. Nếu checkpoint sau không đạt đồng thời cấu trúc mặt và chất lượng chung thì giữ bước0; không mặc định last là tốt hơn.

## 7. Ngân sách và trạng thái

Đề xuất một lượt fine-tune cố định trên một T4, `cuda:0`, batch nhỏ và gradient accumulation. Ngân sách một phiên tối đa9giờ gồm lưu/xuất; số update hoàn thành phải theo tốc độ đo được, chưa hứa số iteration hoặc mức tăng chất lượng. Có checkpoint resume đầy đủ và tổng kết cuối để người dùng gửi lại.

Đã làm: đọc paper, cache30file source, kiểm endpoint dữ liệu và URL weight bằng metadata/HEAD. Chưa làm: tải dataset/FAN, kiểm ảnh trên Kaggle, soạn/chạy notebook training, benchmark hay đổi model web. Bản `submission/` giữ nguyên.

Bằng chứng metadata: `outputs/research/face_structure_20261211/endpoint_check.json`, `Kaggle-FFHQ.json`. Script thu thập: `tools/research_face_structure.py` (`--extend`, `--check-downloads`); chỉ thu thập source/metadata, không thực thi code của repo tham chiếu.

Cập nhật sau khi người dùng đồng ý triển khai: [notebook và hướng dẫn](../../training/face_sr/README.md) đã soạn. ZIP offline, source và strict-load đã audit; chưa chạy notebook/train trên T4. Bản triển khai dùng5000mặt+50DIV2Kinternal để chọn model;5000mặt khác+100DIV2Kofficial dành cho báo cáo cuối, tránh chọn checkpoint trên test. Trạng thái kiểm tra mới nhất tại `training/face_sr/audit.json`.
