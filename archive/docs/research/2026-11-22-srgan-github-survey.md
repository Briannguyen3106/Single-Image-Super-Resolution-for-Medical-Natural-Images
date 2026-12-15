# Chuyển best995k sang SRGAN: đối chiếu các repo GitHub

Ngày 22/11/2026. Trạng thái: **khảo sát và đề xuất, chưa chốt recipe hoặc ngân sách**.
Người dùng yêu cầu xem cả paper và repo GitHub để chọn cách triển khai SRGAN từ SRResNet hiện có.
Không soạn notebook, tải thêm checkpoint, chạy cell/model/training hoặc benchmark trong lượt này.

## Kết luận dành cho project

Ưu tiên **MSRGAN theo BasicSR**, khởi tạo G bằng best995k của Lesson24.
Căn cứ là tính tương thích với MSRResNet noBN đã train, code loss/update đọc được và log thí nghiệm004 có sẵn để đối chiếu.
Đây là lựa chọn nguồn tham chiếu phù hợp nhất trong phạm vi khảo sát, **chưa chứng minh chất lượng tốt nhất**.
MMagic dùng thiết kế gần tương tự, giúp đối chiếu nhưng không phải bằng chứng hai lượt chạy kiểm soát độc lập.
Giữ mục tiêu DIV2K Bicubic×4; không chuyển sang RRDB/Real-ESRGAN hoặc blind degradation.

## Phạm vi và định danh nguồn

Đã đọc code/config qua GitHub và source trong tài liệu chính thức MMagic; đọc lại mã/log BasicSR đã lưu local.
Các nhánh `main/master` dưới đây được quan sát ngày trên, chưa resolve được SHA mới qua kênh truy cập hiện có.
Không coi các URL nhánh là bản bất biến hoặc là đúng code tạo mọi checkpoint trong README.
Trước tái sử dụng mã mới cần chốt commit, lưu file/hash và license. Lượt này chỉ đưa ra nhận xét tĩnh.
Nguồn BasicSR lịch sử đã pin: `b638e0e09efa150293423adab6f47a335fb8cd1a`.

| Repo | Đường chạy đã xem | Nhận xét và giới hạn |
| --- | --- | --- |
| [BasicSR](https://github.com/XPixelGroup/BasicSR) | PairedImageDataset → MSRResNet → SRGANModel → pixel/perceptual/GAN loss; log004, mã lịch sử; config/update/D hiện tại | Khớp backbone project. Phải phân biệt recipe lịch sử không EMA với config mới có EMA |
| [MMagic](https://github.com/open-mmlab/mmagic) | Config SRGAN, MSRResNet, ModifiedVGG, SRGAN.g_step/train_step, PerceptualLoss | Cùng họ noBN; dòng load_from đang comment. Adam beta2 và tên key khác BasicSR; không nạp checkpoint chéo trực tiếp |
| [krasserm/super-resolution](https://github.com/krasserm/super-resolution) | DIV2K loader, model/srgan.py, SrganGeneratorTrainer/SrganTrainer, hướng dẫn khởi tạo | BN/PReLU, HR96; feature MSE chia12,75 và GAN0,001. GAN trainer còn TODO checkpoint model/optimizer; không phù hợp sao chép nguyên cho Kaggle nhiều phiên |
| [tensorlayer/SRGAN](https://github.com/tensorlayer/SRGAN) | TrainData → G/D/VGG → WithLoss_G/D → TrainOneStep; định nghĩa G | Nhánh TensorLayerX dùng HR384/LR96 tạo LR bằng Resize, range[-1,1], G có BN/tanh; khác dữ liệu và model project |
| [Lornatang/SRGAN-PyTorch](https://github.com/Lornatang/SRGAN-PyTorch) | BaseImageDataset, SRResNet/ContentLoss/D, train_gan.py | Có pretrain, AMP và checkpoint. G có BN, D VGG yêu cầu96×96; thấy vấn đề gradient bên dưới. Chưa đọc được YAML nên không xác nhận bộ hệ số/ngân sách mặc định |

### Các phát hiện từ code, không chỉ README

- MMagic config đặt tên1000k nhưng train_cfg hiện ghi400.000 GAN iteration; không dùng tên file suy ra ngân sách. VGG19 layer34, L1 mặc định; pixel/perceptual/GAN có trọng số0,01/1/0,005. Pretrain cần được bật/chỉ định thực sự. [M1–M4]
- krasserm dùng tensor ảnh theo thang0..255 ở API; chuẩn hóa nằm trong G/D và Keras VGG preprocessing. Có pretrain reconstruction rồi nạp weights vào G trước GAN. Không ghép hệ số VGG MSE của repo này với feature L1 của BasicSR. [K1–K4]
- TensorLayerX train.py hiện dùng Momentum với StepDecay được tạo trực tiếp trong hàm train; không suy recipe Adam chỉ từ config hay mô tả cũ. G loss có pixel MSE, VGG hệ số2e-6 và adversarial1e-3; VGG dừng tại pool4. Chưa audit thư viện backend/Resize mặc định hoặc gắn code nhánh hiện tại với NPZ project đã tải. [T1–T2]
- Lornatang ContentLoss thu các MSE tensor vào list rồi dựng `torch.Tensor([losses])`. Suy luận tĩnh: đường này tạo tensor mới từ giá trị, không giữ graph perceptual về G; cần ghép tensor bằng phép toán có gradient khi triển khai. Chưa chạy xác nhận hoặc kết luận checkpoint công bố chịu lỗi này. [L2, P2]
- Code Lornatang còn clamp đầu ra ngay trong G; BasicSR lịch sử đưa raw G output vào loss. Cùng tên SRResNet không bảo đảm cùng hàm tính hoặc khả năng nạp weights. [L2, B2]

## Recipe có bằng chứng thực thi phù hợp nhất: BasicSR004

Đọc lại log `outputs/srgan_reference_basicsr/train_004_MSRGAN_20200711_154512.log`.
Header ghi BasicSR1.0.0+b638e0e; cấu hình in ra khớp audit đã có. [B0]

| Thành phần | Recipe nguồn được log ghi nhận |
| --- | --- |
| G | MSRResNet noBN,16block/64feature,×4; pretrain thí nghiệm001 tại1M |
| D | VGGStyleDiscriminator128,64feature đầu; khởi tạo mới nếu không chỉ định pretrainD |
| Input/data | Paired DIV2K Bicubic×4, RGB float[0,1]; HR128/LR32, batch16, flip/rotation đồng bộ |
| Pixel loss | L1 mean ×0,01 |
| Perceptual loss | VGG19 ImageNet, conv5_4 trước ReLU, feature L1 mean ×1; style0 |
| Chuẩn hóa VGG | ImageNet mean/std; không đổi[-1,1]→[0,1] vì data đã ở[0,1] |
| Adversarial | Vanilla BCEWithLogits; hệ số0,005 cho G; D không nhân hệ số đó |
| Update | Một G và một D mỗi iteration; G trước, D dùng fake.detach từ forward đã có |
| Adam | G/D đều LR1e-4, betas(0,9;0,99), weight_decay0 |
| Lịch/ngân sách |400.000iteration; giảm LR×0,5 ở50k/100k/200k/300k |
| EMA | Không thấy trong log và SRGANModel lịch sử; config mới có0,999 là recipe khác |

Log/code là bằng chứng nguồn, chưa là kết quả SRGAN mới trên project.
Nguồn dùng32.592subimages, project giữ750/50 và lấy crop từ ảnh gốc; best995k cũng khác pretrain1M nguồn.
Vì vậy nếu triển khai phải gọi là **recipe thích nghi**, không nhận tái lập đầy đủ checkpoint004 hoặc hứa đạt điểm upstream.
Paper SRGAN gốc dùng kiến trúc/range/loss khác và GAN200k; không gán lịch400k này cho paper gốc. [P1]

## Đề xuất triển khai, cần người dùng đồng ý trước notebook

### Vai trò và luồng học

G đã biết tái tạo cấu trúc từ baseline. D học phân biệt ảnh HR và ảnh G tạo; VGG là bộ đo đặc trưng cố định.
Trong giai đoạn GAN, tiếp tục cập nhật toàn bộ G; không đóng băng G hoặc train reconstruction1M lại.
Chỉ nạp weights best995k; tạo Adam/scheduler G mới, D mới, tính GAN update từ0.
Đây là khởi tạo lượt GAN mới, khác resume cùng lượt baseline hoặc resume phiên GAN sau.
Giữ best995k nguyên vẹn làm đối chứng và giữ định danh/hash trong cấu hình lượt mới.

Đề xuất loss G theo đúng định nghĩa BasicSR:

`L_G = 0.01 × L1_pixel + 1.0 × L1_VGG19_conv5_4 + 0.005 × BCE_logits(D(G(LR)), 1)`.

L1_pixel giữ sự gần HR ở mức pixel; VGG hướng đến tương đồng đặc trưng; GAN khuyến khích texture phù hợp ảnh thật.
Không hiểu các hệ số là tỷ lệ đóng góp thực tế: độ lớn loss/gradient còn phụ thuộc feature, range và reduction.
Sọc/vân giả của B260/B833 không tự chứng minh nguyên nhân là BN hay một hệ số loss; chưa có đối chứng nhân quả.

### Giữ nhất quán khi triển khai

- Giữ G, RGB[0,1], paired data750/50, reader lossless và FP32; batch16/HR128 là đề xuất theo nguồn, chưa xác nhận bộ nhớ T4 cho toàn G+D+VGG.
- D VGG128 có BN dù G không BN; tên VGG-style chỉ kiến trúc D, không phải VGG19 perceptual pretrained. D128 cần crop đúng128.
- Đóng băng weights VGG nhưng vẫn giữ gradient qua nhánh SR về G. HR feature có thể no_grad; không bọc cả hai nhánh bằng no_grad.
- G update: khóa gradients weightsD, vẫn truyền gradient qua D; D update: detach fake. requires_grad=False không tự tắt cập nhật BN buffer; train/evalD phải giữ đúng nguồn.
- Loss dùng raw G output. Clamp khi validation/xuấtPNG, không tự thêm tanh, sigmoidD trước BCEWithLogits hoặc hậu kỳ tăng nét.
- Đề xuất không EMA cho lượt tham chiếu đầu để bám log lịch sử; nếu chọn EMA phải công bố riêng từ đầu, không ghép metadata hai recipe.
- Lưu last đầy đủ G/D, hai Adam/scheduler, RNG, sampler cursor, config/hash và trạng thái validation; best inference lưu riêng.

### Chọn kết quả, ngân sách và điều kiện kết thúc

Đích cần cải thiện là texture hữu ích so best995k, kiểm soát sọc, màu và biên: gắn K3/K4.
Đề xuất validation mỗi5k trên50ảnh hiện có, giữ protocol RGB full-image và PSNR/SSIM/LPIPS của project.
LPIPS thấp là tiêu chí xếp ứng viên, cần đọc cùng crop cố định và PSNR/SSIM; không tự chốt GAN theo bestPSNR như reconstruction.
Nên giữ bestLPIPS, last và một số mốc để xem tiến triển; quyết định model cuối dựa cả chất lượng thị giác đã thống nhất.
Các quy tắc này là đề xuất, chưa đổi tiêu chí nghiệm thu hoặc đánh dấu K3/K4 đạt.

400k là ngân sách nguồn, **chưa được người dùng duyệt cho lượt mới**. Chưa có throughput/time/VRAM GAN trênT4.
Không lấy tốc độ train G-only dự đoán giờ G+D+VGG. Khi được phép triển khai/chạy, đọc số đo trong phiên thực tế để dự tính chi phí.
Trước notebook phải chọn full400k hoặc một budget ngắn hơn có lịch LR và điều kiện dừng hoàn chỉnh; không train đầu lịch400k rồi gọi là hoàn tất recipe.
Không thêm warmupD, R1, FFT, nhiều layerVGG hoặc sweep đồng thời khi chưa có vấn đề và ngân sách cụ thể.
Dừng tại budget đã thống nhất; lỗi finite/resume hoặc artifact nặng thì tạm dừng để xem xét, không tự kéo dài hay đổi lambda.
Nếu không đạt lợi ích thị giác đủ rõ trong budget, giữ baseline và ghi hạn chế; không thay mục tiêu bằng tối thiểu hóa GANloss.

## Bằng chứng, nguồn và giới hạn

- Đã làm: đọc nguồn web, code/log local, đối chiếu tĩnh preprocessing/model/loss/đường update; kiểm lại SHA256 ba file BasicSR.
- Chưa làm: chạy autograd fixture, strict-load G/D mới, model forward/backward, train, đánh giá ảnh mới, benchmark hoặc xếp hạng thực nghiệm các repo.
- MMagic inherited loader/config chưa audit toàn bộ trong lượt này; không khẳng định chỉ dùng fileGAN là đủ chuẩn bị pipeline.
- Các repo phụ chưa pin commit mới và chưa đọc đủ YAML/log/checkpoint; dùng để đối chiếu thiết kế và phát hiện điểm cần kiểm, không là recipe đã xác minh toàn phần.

### Danh mục nguồn

- B0: [Audit BasicSR004, nguồn/hash/log/code lịch sử](../references/basicsr_msrgan_400k_audit.md), [manifest](../references/basicsr_msrgan_400k.json).
- B1: [BasicSR config hiện tại](https://github.com/XPixelGroup/BasicSR/blob/master/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml).
- B2: [SRGANModel hiện tại](https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/models/srgan_model.py); bản lịch sử đã lưu theoB0.
- B3: [D VGG-style hiện tại](https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/discriminator_arch.py).
- M1: [MMagic configGAN](https://github.com/open-mmlab/mmagic/blob/main/configs/srgan_resnet/srgan_x4c64b16_1xb16-1000k_div2k.py).
- M2: [MMagic sourceSRGAN](https://mmagic.readthedocs.io/en/latest/_modules/mmagic/models/editors/srgan/srgan.html).
- M3: [MMagic source perceptual](https://mmagic.readthedocs.io/en/latest/_modules/mmagic/models/losses/perceptual_loss.html).
- M4: [MMagic sourceG](https://mmagic.readthedocs.io/en/latest/_modules/mmagic/models/editors/srgan/sr_resnet.html), [sourceD](https://mmagic.readthedocs.io/en/latest/_modules/mmagic/models/editors/srgan/modified_vgg.html).
- K1: [krasserm trainer](https://github.com/krasserm/super-resolution/blob/master/train.py).
- K2: [krasserm G/D/VGG](https://github.com/krasserm/super-resolution/blob/master/model/srgan.py).
- K3: [krasserm paired data](https://github.com/krasserm/super-resolution/blob/master/data.py).
- K4: [krasserm hướng dẫn](https://github.com/krasserm/super-resolution#srgan).
- T1: [TensorLayerX train](https://github.com/tensorlayer/SRGAN/blob/master/train.py).
- T2: [TensorLayerX G/D](https://github.com/tensorlayer/SRGAN/blob/master/srgan.py).
- L1: [Lornatang trainGAN](https://github.com/Lornatang/SRGAN-PyTorch/blob/main/train_gan.py).
- L2: [Lornatang G/D/ContentLoss](https://github.com/Lornatang/SRGAN-PyTorch/blob/main/model.py).
- L3: [Lornatang data](https://github.com/Lornatang/SRGAN-PyTorch/blob/main/dataset.py).
- P1: [SRGAN paper,v5,mục3.2](https://arxiv.org/html/1609.04802v5).
- P2: [PyTorch2.9 tensor construction](https://docs.pytorch.org/docs/2.9/generated/torch.tensor.html), [stack](https://docs.pytorch.org/docs/2.9/generated/torch.stack.html).

SHA256 kiểm lại: log004 `e0aa6afdc6e2dd1d899b6c11d0752704f5a69fbbedc8e660a343fcf190a826d2`;
SRGANModel lịch sử `3b8c8049e05c86fd33afafbbded631cfb70daeb3f5dead471b0d7e82ff755170`;
losses lịch sử `5a6a766d074330de37898b3c9d37568a2091744278be1e090fbdee69d8ef4b10`.
