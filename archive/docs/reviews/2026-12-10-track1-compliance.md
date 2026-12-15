# Đối chiếu Track 1 và việc pretrain/fine-tune

Ngày10/12/2026. Chuẩn đối chiếu là đoạn hướng dẫnTrack1 và đềSRResNet/SRGAN người dùng vừa gửi,
cùng [hồ sơ đề chính thức đã đọc](../PROJECT_REQUIREMENTS.md).
Chỉ kiểm code, config, history, runtime và hồ sơ có sẵn. Không chạy training/inference/benchmark mới.

## Kết luận

Hướng SRResNet→SRGAN, DIV2K ảnh tự nhiên và upscale×4 phù hợp nội dung kỹ thuật đã cung cấp.
Chưa đủ bằng chứng để gọi toàn bộTrack1 đã hoàn tất: còn đánh giá cuối, latency/memory suy luận,
chứng minh giá trị sử dụng và gói bàn giao. Không có căn cứ phải train lại chỉ vìSRResNet được train từ đầu.
Đây là đánh giá mức bao phủ yêu cầu, không thay cho quyết định chấm điểm của giảng viên.

## Pretrained không đồng nghĩa chỉ tải trọng số bên ngoài

Đoạn hướng dẫn ghi “adapt and fine-tune deep neural network architectures”,
không nêu bắt buộc dùng checkpointSR pretrained do bên khác phát hành.

| Thành phần | Cách khởi tạo và học thực tế | Cách trình bày đúng |
| --- | --- | --- |
| Modified SRResNet noBN | Train từ đầu trênDIV2K; L1; đã xong1Mupdate, best995k | Baseline và giai đoạn pretraining do nhóm thực hiện |
| G củaMSRGAN | Nạp best995k đã train; học tiếp bằng pixel/VGG/adversarial, cùngD; đã xong400k | Fine-tune generator từSRResNet pretrained của chính nhóm |
| D | VGGStyleDiscriminator128 khởi tạo mới, cập nhật trong GANtraining | Discriminator train từ đầu, không phảiVGG19ImageNet |
| VGG19 | ImageNet pretrained; chuẩn hóaImageNet; frozen/eval | Feature extractor pretrained để tínhperceptualloss; không fine-tuneVGG |

Source thực tế trong gói cuốiSRGAN:

- `source_execution.py`: xác minh SHA/step995k, tạoG/D, nạpG bằng`G.load_state_dict(SAVED_PAYLOAD['model'], strict=True)`.
- `source_models.py`: VGG19 dùngweightsImageNet hoặc featureweights đã trích và kiểmSHA; `requires_grad_(False).eval()`.
- `source_training.py`: `OPT_G.step()` và`OPT_D.step()`; objectiveG là0,01L1pixel+1VGG19conv5_4L1+0,005vanillaGAN.
- `config.json` và`runtime.json` ghi pretrainSHA trùngbest995k, pretrainstep995000.
- HistorySRGANstep0 trùngPSNR/SSIM/LPIPS củaSRResNet995k.

Thư mụcgói: `outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261125T171208Z_u0400000/payload/`.
Đã kiểm fileCPU/text; không nạp lạicheckpoint trong lượt đối chiếu này.

PaperSRGAN cũng dùngSRResNet đã train làm khởi tạoG cho giai đoạnGAN (mục3.2).
Điều này hỗ trợ căn cứ kỹ thuật cho quy trình hai giai đoạn, không chứng minh nhóm tái lập nguyên paper.
[Nguồn paper chính thức](https://openaccess.thecvf.com/content_cvpr_2017/papers/Ledig_Photo-Realistic_Single_Image_CVPR_2017_paper.pdf).
Project khác paper ởnoBN/L1/dữliệu/lịchtrain và các adaptation đã công bố; phải ghiModifiedSRResNet/MSRGAN.

Câu mô tả phương pháp có thể dùng:

“Nhóm huấn luyện ModifiedSRResNet từ đầu trênDIV2K, sau đó dùng checkpoint hội tụ để
khởi tạo và fine-tune generator củaSRGAN với perceptualVGG19loss và adversarialloss.
VGG19 sử dụng trọng sốImageNet pretrained và được giữ cố định.”

## Ma trận yêu cầu và bằng chứng

| Nội dung chính thức | Tình trạng kiểm được | Khoảng trống hoặc giới hạn |
| --- | --- | --- |
| Bài toán thực tế, giá trị sử dụng | Có luồng phóng ảnhRGB×4, so sánh và tảiPNG | Cần mô tả người dùng/tình huống cụ thể, bộảnh đại diện và chứng minh khi nào có lợi/không có lợi |
| Dataset mở và preprocessing | DIV2KBicubic×4; train750/val50; pairedcrop LR32/HR128, augmentation đồng bộ, RGB[0,1] | Chỉ kết luận cho ảnh tự nhiên và degradation đã công bố |
| XâySRResNet vàSRGAN | Có kiến trúcModifiednoBN, checkpoint tựtrain, chuỗi pretrain→GAN | Làadaptation, không phải tái lập100% kiến trúc/recipepaper gốc |
| PerceptualVGG vàadversarialloss | Có trong objectiveG, D được cập nhật; VGGfrozen | ReconstructionL1 ởSRResNet là lựa chọnbaseline; không cần thêmGANloss vàoSRResNet |
| Upscale×4 | CảhaiG vàBicubic, tile và PNG đã có bằng chứng | Giới hạnnhận4MP không thay cho việc đã đo/kiểm toàn bộ phạm vi |
| PSNR/SSIM/LPIPS | Có CSVperimage/history trên50validation; protocol chung đã ghi | 50ảnh được dùng chọncheckpoint, không trình bày thànhtestđộc lập; cần đánh giá cuối và bảng so cùngprotocol |
| Inference latency | Web cówalltime từngphươngpháp | Có lazyload và chi phí khác, chưa cóbenchmark thống nhất theo kích thước/thiết bị/cold-warm |
| Memory footprint | RuntimeGAN cópeakCUDA của phiên training/validation | Không thay chopeakRAM/VRAM khi inference trong ứng dụng; chưa có bảng đo tương ứng |
| End-to-end system | Upload/validate→preprocess→G/tile→PNG→xem/tải; cótest vàHTTP lịch sử | Luồng hiện còn mang tínhdemo so sánh; cần hoàn thiện cách dùng cho người không hiểu tên mô hình và bàn giao |

NguồnDIV2K vàIXI được đề liệt kê kèm quyền chọndataset phù hợp ở phần chung.
Chọn nhánhảnh tự nhiênDIV2K là cách hiểu có căn cứ từ nội dung đã cung cấp;
không tự tuyên bố ứng dụng y tế hoặc phải làm thêmMRI khi chưa có yêu cầu bổ sung.

## Những số liệu đã có, không đồng nhất với đánh giá cuối

| Checkpoint | PSNR(dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| SRResNet995k | 28,364258 | 0,819229 | 0,256957 |
| SRGAN145k | 26,028791 | 0,743978 | 0,131102 |

Đọc trực tiếp`history.json` của hai gói cuối, cùng50ảnhvalidation nội bộ.
Protocol chính: RGBfloatclamp[0,1], full-imagePSNR/fullmapSSIM, LPIPSAlexv0.1;
PSNRRGBuint8crop4 làprotocol phụ, không tráo lẫn số liệu giữa hai protocol.
SRGAN cóLPIPS thấp hơn nhưngPSNR/SSIM thấp hơn; không mô tả là cải thiện mọi metric.
Nguồn: [SRResNet hoàn tất](../runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md),
[SRGAN hoàn tất400k](../runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_completion400k.md).

RuntimeSRGAN ghipeakallocated1.613.148.672byte vàpeakreserved1.824.522.240byte cho phiên,
không phải benchmarkinferenceG củaweb. Thời gianvalidation còn bao gồmmetric, không dùng làm latencythuần.
Không tìm thấy gói báo cáo/slide cuối trongroot hoặcdeliverables; tài liệu kỹ thuật hiện có chưa thay cho bài nộp cuối.

## Thứ tự hoàn thiện đề xuất

1. Chốt phạmviảnhRGBtự nhiên×4, checkpoint hiện có và luồng người dùng từtảiảnh tới tảiPNG.
2. Thống nhấtprotocol và bộảnhđánh giá cuối, soBicubic/SRResNet/SRGAN cùngđầu vào, ghi cả trườnghợphỏng.
3. Đo latency vàmemory inference có kiểm soát trên thiếtbị/kíchthước đại diện; táchcold/warm và kíchthướcmodel.
4. Tổng hợp báo cáo/slide/demo, môi trường và cách chạy lại.

Đây là đề xuất hoàn thiện phần đánh giá/bàn giao, không phải mở thêm nghiên cứu hoặc khởi độngbenchmark ngay.
GFPGAN/CodeFormer vàfine-tune mặt tiếp tục tạm dừng; không có yêu cầu mới buộc phải train lạiG.
