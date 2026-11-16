# Khảo sát cấu hình SRResNet trên DIV2K Bicubic ×4 và hướng cải tiến

Ngày khảo sát: 16/11/2026. Trạng thái lúc khảo sát: nghiên cứu/đề xuất; quyết định sau khảo sát được dẫn bên dưới.
Theo yêu cầu mới, quay lại lựa chọn nền SRResNet trước; giữ checkpoint và kết quả cũ làm đối chiếu.
Chỉ đọc nguồn, config, log và mã. Không tải trọng số SRResNet mới, không chạy model, benchmark hoặc training; không soạn notebook mới.

Bổ sung sau khi nhận đề chính thức cùng ngày: [yêu cầu và phạm vi nhóm chọn](../PROJECT_REQUIREMENTS.md).
Quay lại SRResNet/cải tiến sau baseline là hướng người dùng mong muốn; đề không bắt tìm cấu hình tốt nhất hoặc làm cải tiến.
Thời điểm viết khảo sát các khuyến nghị chưa được chốt. Sau đó người dùng đã đồng ý baseline noBN1M;
[quyết định triển khai mới](../decisions/2026-11-16-srresnet-baseline-rebuild.md) thay trạng thái đề xuất cho riêng baseline này.
Các cải tiến/budget bổ sung trong khảo sát vẫn chưa được duyệt.

## 1. Kết luận để ra quyết định

**Trong các nguồn đã kiểm tra, BasicSR MSRResNet ×4,16block/64feature là ứng viên có hồ sơ nguồn–log–mã rõ nhất để xây bản nền mới.** Đây là khuyến nghị theo độ phù hợp và khả năng kiểm chứng, chưa phải chứng minh có chất lượng tốt nhất trong mọi cấu hình SRResNet. Điểm công bố cao nhất tìm thấy cũng chưa đủ để chọn nếu protocol/recipe chưa xác nhận.

Phải chốt cách hiểu “bản SRResNet bình thường” trước triển khai:

- **Bản gần kiến trúc gốc:** có BN/PReLU/Conv9 như project đã học. Giữ đường học rõ và so với best792 thuận tiện, nhưng cần recipe DIV2K riêng có căn cứ; paper gốc không train DIV2K.
- **Bản Modified SRResNet:** noBN, Conv3, ReLU/LeakyReLU và nền bilinear theo BasicSR. Có thí nghiệm DIV2K và đường mã/log rõ; không gọi là giữ nguyên kiến trúc cũ hoặc tái lập SRResNet nguyên bản.

Đề xuất chọn hướng thứ hai nếu người dùng chấp nhận biến thể. Nếu mục tiêu yêu cầu đúng bản có BN, sẽ giữ hướng thứ nhất và công bố adaptation; không tự thay sang noBN. Đổi kiến trúc đồng nghĩa không nạp ép best792 vào model mới.

Sau baseline, ưu tiên **một cải tiến về training giữ backbone**, với nhánh tiếp tục baseline cùng ngân sách để đối chứng. Gợi ý chính là fine-tune tăng crop; hướng thú vị tiếp theo là frequency loss. EMA là lựa chọn thực dụng cần thiết kế từ lúc bắt đầu theo dõi trọng số. Chưa mở đồng thời nhiều thí nghiệm.

## 2. “Tốt nhất” được hiểu thế nào trong khảo sát này?

Vai trò SRResNet ở đây là baseline tái tạo trung thực và nguồn khởi tạo GAN tương thích về sau. Ưu tiên PSNR/SSIM trên cùng protocol, kiểm tra màu/biên/sọc, ghi LPIPS bổ trợ và chi phí. Chưa thêm perceptual/GAN vào baseline reconstruction chỉ để làm ảnh trông sắc hơn.

Một điểm số chỉ so trực tiếp khi khớp scale/degradation, tập train/test, kênh RGB/Y, crop biên, quantization, self-ensemble và dữ liệu bổ sung. Project hiện chấm50ảnh nội bộ, RGB toàn ảnh; các nguồn dưới thường chấm100ảnh official, RGB crop4. Không lấy chênh lệch số công bố trừ trực tiếp27,5963 của best792 để kết luận mức cải thiện kỳ vọng. [P1, B1, M1; tài liệu project]

Khảo sát bao phủ các nguồn chính có code/model zoo và nghiên cứu cải tiến liên quan; không phải tìm kiếm vét cạn mọi tổ hợp hyperparameter hoặc mọi bài báo.

## 3. Các cấu hình và kết quả thực sự tìm được

| Nguồn | Kiến trúc/dữ liệu | Bằng chứng định lượng | Kết luận sử dụng |
| --- | --- | --- | --- |
| SRResNet paper gốc2017 | B16F64 có BN; train350kảnh ImageNet, bicubic×4 | Paper có Set5/Set14/BSD100; không phải lượt DIV2K | Nền lý thuyết, không nhận là recipe đã xác minh trên DIV2K |
| Project best792 | Có BN/PReLU/Conv9;750ảnh train/50nội bộ | 27,5963/0,79334/0,28607 PSNR/SSIM/LPIPS | Mốc cũ giữ lại; chưa so ngang điểm official100 |
| BasicSR thí nghiệm001 | MSRResNet noBN B16F64; DIV2K subimages | DIV2K100 RGB crop4:28,9967dB/0,8195; model/log công bố | Ưu tiên về độ truy xuất nguồn, chưa tuyên bố tối ưu |
| MMagic/MMEditing | MSRResNet B16F64; config DIV2K, model/log công bố | DIV2K RGB crop4:28,9748/0,8178 theo README | Đối chiếu độc lập ở cấp framework; còn giới hạn mapping mã hiện tại với model lịch sử |
| traiNNer | Modified SRResNet noBN; DIV2K0801–0900 | RGB29,051; dòng Y30,486 tách riêng | Điểm RGB nhỉnh hơn hai nguồn trên, nhưng chưa khớp đủ config/biên để xếp hạng chất lượng |
| EDSR | Phát triển từ SRResNet nhưng là model riêng | Có DIV2K và phân tích noBN/L1/scale-pretrain | Dùng để hiểu thiết kế, không gọi là một cấu hình SRResNet nguyên bản |

Nguồn điểm/cấu trúc: [P1](https://arxiv.org/html/1609.04802v5), [B1](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/docs/ModelZoo.md), [M1](https://raw.githubusercontent.com/open-mmlab/mmagic/0a560bba9b79ebe78574e1d4cbbdd0e798e63568/configs/srgan_resnet/README.md), [T1](https://raw.githubusercontent.com/victorca25/traiNNer/1d25dcdb4c6a3a1f63589bb4f724fa4857009f31/docs/pretrained.md), [P2](https://arxiv.org/html/1707.02921v1).

Không coi hai framework có điểm gần nhau là hai thử nghiệm kiểm soát chứng minh cùng một yếu tố; cũng không suy ra noBN là nguyên nhân duy nhất của mọi khác biệt.

## 4. Recipe BasicSR được khuyến nghị làm nguồn nền

Nguồn kết quả là `001_MSRResNet_x4_f64b16_DIV2K_1000k_B16G1_wandb`.
Đã theo kho reproduced experiments của Model Zoo tới [thư mục001](https://drive.google.com/drive/folders/11kj-ENvL_FcH7mLwf4BxmKTBiWtcue0X), đọc log và thấy file `net_g_1000000.pth` trong models (Drive ID `14nQ-Xah5wRQ9xVPcB6OdYX4ZixkaSv6R`). Chưa tải hay kiểm tensor file này.

Log `train_001_MSRResNet_x4_f64b16_DIV2K_1000k_B16G1_wandb_20200705_123702.log`
ghi BasicSR1.0.0+b638e0e, tương ứng SHA đã resolve `b638e0e09efa150293423adab6f47a335fb8cd1a`.

| Thành phần | Giá trị của lượt đã chạy theo log |
| --- | --- |
| Data | Cặp DIV2K HR_sub và LR_bicubic/X4_sub;32.592subimages, disk |
| Tensor | RGB float32[0,1], CHW; dataset đọc cặp có sẵn |
| Crop/augmentation | HR128/LR32, batch16; flip và transpose/rotation đồng bộ |
| G | MSRResNet,3→3,64feature,16block,×4;1.517.571tham số |
| Khởi tạo | From scratch, không pretrain |
| Loss | L1 mean, hệ số1; raw prediction trước clamp |
| Adam | LR2e-4, betas(0,9;0,99), weight_decay0 |
| Scheduler | CosineAnnealingRestartLR;4chu kỳ250kupdate, restart_weight1, eta_min1e-7 |
| Ngân sách nguồn | 1.000.000update; không quy đổi máy móc thành epoch project |
| EMA | Không có EMA trong log và SRModel lịch sử đã đọc |
| Validation nguồn | Set5 mỗi5.000update, RGB crop4; cuối log PSNR30,2468 |

Đã đối chiếu đường thực tế: PairedImageDataset→totensor RGB; network factory→MSRResNet;
SRModel.optimize_parameters→G(lq)→L1 với GT→Adam; test→eval/no_grad→G(lq).
G dùng residual Conv–ReLU–Conv khôngBN, hai PixelShuffle×2 có LeakyReLU0,1, Conv đầu/cuối3×3 và cộng nền bilinear align_corners=False.
Postprocess nguồn clamp/range rồi đổi màu để ghi MMCV; adapter PIL phải giữ RGB tương ứng.
Đây là kiểm tra tĩnh, chưa xác nhận runtime/parity trên máy project.

Mã lịch sử đã lưu ở `outputs/srgan_reference_basicsr/source_b638e0e/`; log khảo sát mới ở `outputs/research/srresnet_survey_20261116/`. URL/hash ở manifest kèm báo cáo.

### Hai sai khác phải giải quyết trước khi triển khai

1. [YAML ở chính commit lịch sử](https://github.com/XPixelGroup/BasicSR/blob/b638e0e09efa150293423adab6f47a335fb8cd1a/options/train/SRResNet_SRGAN/train_MSRResNetx4.yml) có `L1 reduction: sum`, trong khi log lượt001 ghi **mean**; tên/path ở file cũng không phải toàn bộ metadata của lượt001. Vì vậy lấy recipe thực thi từ log kèm SRModel/loss, không tuyên bố cứ checkout commit rồi chạy YAML là tái lập đúng lượt.
2. [Config ở commit8d56e3a](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/options/train/SRResNet_SRGAN/train_MSRResNet_x4.yml) đã thêm **EMA0,999**, enlargement100 và các cập nhật data/validation. Không gán điểm của checkpoint2020 cho recipe mới có EMA. Đường dẫn có chữDF2K trong config mới không đủ kết luận train Flickr2K; config chỉ tới DIV2K và meta_info_DIV2K800sub.

“Có commit” chưa bảo đảm YAML còn trùng lệnh/config runtime. Đây chính là lý do cần khảo sát trước khi train lại.

## 5. MMagic và traiNNer: vì sao chưa chọn theo điểm cao nhất?

### MMagic/MMEditing

Config hiện tại đã pin `0a560bba9b79ebe78574e1d4cbbdd0e798e63568`: RGB/255, HR128,batch16,L1mean, Adam2e-4 betas0,9/0,999, cosine restart4×250k,1Mupdate, không thấy EMAhook trong file này. Đã đọc data pipeline, MSRResNet, BaseEditModel, DataPreprocessor và pixel loss ở mức tĩnh; một số phụ thuộc/inherited test config chưa được audit đầy đủ.

README/model/log có chuỗi **300k**, nhưng JSON log thực tế đến **iter1.000.000**. Header ghi MMEditing0.1+08f4a06, khác code MMagic hiện tại. Đã resolve SHA ngắn thành `08f4a06d696a97ecad247a89b834947ae93d4958`, chưa thiết lập đủ mapping toàn bộ mã/config lịch sử tới checkpoint. Full text log thử truy cập trả404; JSON log đọc được. Không giả định config mới chính là config đã tạo model. [M1; log tải từ link model zoo]

### traiNNer

Tài liệu tác giả repository có model RGB/Y và điểm DIV2K100; nêu noBN/Conv–ReLU–Conv. Chưa xác minh đầy đủ config training cụ thể gắn với từng checkpoint, cách crop biên và mã evaluation của đúng lượt. Vì vậy29,051dB là **số nguồn báo**, chưa là bằng chứng cấu hình đó tốt hơn BasicSR0,0543dB theo phép đo chung. Không tải model để thử trong lượt khảo sát này. [T1]

## 6. Các kỹ thuật có thể thử sau baseline

Phân biệt bằng chứng trực tiếp trên SRResNet với ý tưởng chuyển từ SR khác; không gắn nhãn “mới” cho kỹ thuật cũ.

| Hướng | Mục đích và bằng chứng | Khả năng áp dụng/giới hạn | Ưu tiên đề xuất |
| --- | --- | --- | --- |
| EMA trọng số | Làm mượt biến động trọng số; có đường code rõ trong BasicSR mới | Giữ kiến trúc/inference cost một model; cần theo dõi qua update, không tái tạo được từ duy nhất checkpoint cuối | Thực dụng, có thể định trước để đo raw/EMA, không gọi là sáng kiến mới |
| Fine-tune crop lớn hơn, LR thấp | Cho model thêm ngữ cảnh; progressive patch/training được dùng trong SR hiệu quả2026 | Giữ backbone; thử HR128→192 khi đủ bộ nhớ. Lợi ích trên MSRResNet project là giả thuyết, không bảo đảm | Ứng viên đầu sau baseline nếu VRAM cho phép |
| L1 + frequency/FFT loss | Thêm giám sát miền tần số cho cấu trúc/chi tiết; xuất hiện trong recipe SR2025–2026 | Giữ backbone; định nghĩa FFT/normalization/weight cần audit riêng. Có thể tăng ringing hoặc làm tradeoff PSNR | Ứng viên thú vị tiếp theo, chọn một định nghĩa có code rõ |
| ICNR2017 | Khởi tạo conv trước PixelShuffle để các pha subpixel nhất quán ban đầu | Giữ shape kiến trúc; tác dụng ban đầu không bảo đảm hết sọc sau train. Phải so từ khởi tạo, không áp lên checkpoint đã học | Hữu ích nếu quyết định nghiên cứu sọc từ đầu; không phải phần cắm thêm sau baseline |
| Self-ensemble x8 | Lật/transpose input, đảo phép biến đổi output rồi trung bình; EDSR mô tả | Không train thêm, giữ weights;8forward và chi phí tăng. Lợi ích chưa đo trên model ta | Đối chứng inference tùy chọn, tách khỏi điểm/timing bản thường |
| CutBlur/MoA2020 | Augmentation chuyên SR, có DIV2K và code tác giả | Code resize LR lên cùng HR trước augmentation/model; backbone/input convention khác SRResNet nhận LR. Không chép trực tiếp vào paired loader | Chưa ưu tiên vì adapter phức tạp |
| Adaptive Dropout2025 | Có thí nghiệm SRResNet và code tác giả; hướng đến tổng quát hóa | Chủ yếu blind/multi-degradation, không chứng minh tăng chất lượng clean Bicubic×4 của ta | Theo dõi; chỉ nâng ưu tiên khi thống nhất mở bài toán |
| Distillation/reparameterization | SR hiệu quả2026 dùng teacher và nhánh train rồi hợp nhất | Distill cần teacher/provenance và chi phí thêm; reparameterization đổi block/kiến trúc | Dự phòng, không đưa vào baseline ban đầu |

Nguồn: [BasicSR SRModel/EMA](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/basicsr/models/sr_model.py), [NTIRE2026 efficientSR](https://arxiv.org/html/2604.03198v1), [NTIRE2025 efficientSR](https://arxiv.org/abs/2504.10686), [ICNR](https://arxiv.org/abs/1707.02937), [EDSR](https://arxiv.org/html/1707.02921v1), [CutBlur tác giả](https://github.com/clovaai/cutblur), [solver đã pin](https://github.com/clovaai/cutblur/blob/2448f8bb42e2705d54f0c273e0952664f4f98754/solver.py), [AdaptiveDropout paper](https://arxiv.org/html/2506.12738v1), [code tác giả](https://github.com/xuhang07/Adpative-Dropout).

Các challenge2026 có data/budget/backbone khác, thường dùng thêm dữ liệu; đây là nguồn ý tưởng, không phải bằng chứng trực tiếp kỹ thuật nào sẽ thắng trên750ảnh và MSRResNet. Không lấy điểm DIV2K_LSDIR của challenge để làm target cho DIV2K100.

EMA/ICNR cần được cân nhắc đúng thời điểm: EMA có thể theo dõi song song raw weights từ đầu mà không thay loss/optimizer; nếu chọn baseline lịch sử thì raw là kết quả chính, EMA là nhánh phụ đã đăng ký trước. ICNR thay khởi tạo nên cần lượt đối chứng từ đầu; không “sửa” trọng số model đã train bằng reinitialize.

## 7. Cách chuyển khảo sát thành một lượt chạy có logic — đề xuất

**Chưa ra lệnh training ở mục này.** Trước notebook cần người dùng đồng ý kiến trúc, mức tái lập và ngân sách.

1. Chọn bản gốc cóBN hoặc Modified. Khuyến nghị Modified theo thí nghiệm001; công bố tên và các sai khác.
2. Chọn mục tiêu là tái lập toàn recipe nguồn hay baseline thích nghi ngân sách. Nếu rút ngắn/update/đổi split/sampler thì ghi là adaptation, không hứa đạt điểm nguồn.
3. Chốt input/data: giữ DIV2K Bicubic×4 và manifest750/50 để tuning; nguồn dùng800/subimages nên đây là khác biệt phải ghi. Official100 giữ ngoài quá trình chọn config; không tải checkpoint train800 rồi coi50nội bộ là holdout của nó.
4. Chốt protocol nội bộ và protocol đối chiếu nguồn. Có thể giữ RGB full-image cho liên tục lịch sử, thêm RGB crop4 để tham chiếu; không trộn hai bảng. Không dùng điểm nguồn làm bảo đảm đầu ra.
5. Kiểm tra thực thi ngắn do người dùng chạy sau khi duyệt: batch16/HR128 là giá trị nguồn, chưa hứa vừa RTX2050. Đo thực tế time/memory để lập ngân sách; đây là kiểm tra tính khả thi, không sweep chọn model.
6. Nếu ngân sách đủ tái lập1M, giữ nguyên schedule nguồn. Nếu không, phải chốt một schedule hữu hạn phù hợp trước lượt; không chạy19kupdate đầu của chu kỳ250k rồi mô tả là đã thử xong cosine schedule.
7. Sau baseline, chọn tối đa một cải tiến. Nếu so fine-tune, tách từ cùng checkpoint sang A tiếp tục baseline và B thêm kỹ thuật; cùng thêm update, sampler/trace, seed và lịch hợp lý. So B với A chứ không chỉ so B với checkpoint trước fine-tune.

### Ngân sách và điều kiện kết thúc cần thống nhất

Recipe1M của nguồn dài gấp52,1lần19.200update SRResNet cũ; batch/crop/kiến trúc cũng khác nên **không** nhân thời gian cũ để dự đoán thời gian mới. Chưa có throughput/VRAM mới được đo, chưa chốt giờ và capupdate cho máy người dùng. Không tự mặc định1M là ngân sách được đồng ý.

Đề xuất phân bổ bổ sung sau baseline: chỉ một cặp fine-tune, cap tổng không quá20% ngân sách update của baseline được duyệt (10% mỗi nhánh); đây là đề xuất quản lý chi phí, không phải con số tối ưu từ paper. Nếu câu hỏi đòi hỏi nhiều hơn thì xin thay đổi ngân sách trước. ICNR từ đầu không vừa ngân sách fine-tune này; không chọn nó mặc định nếu chỉ đủ chạy một baseline.

Đề xuất điều kiện chọn cải tiến: cuối ngân sách đã chốt, PSNR nội bộ tốt hơn nhánh A theo quy tắc best/last đã định trước, không làm màu/biên/sọc tệ hơn trên vùng cố định, đồng thời chi phí tăng phù hợp ứng dụng. Chưa đặt một ngưỡngdB tùy ý từ khảo sát; một cặp/seed chỉ hỗ trợ kết luận trong phạm vi thử đó. Nếu không có lợi ích đủ rõ, giữ baseline và dừng, không tự thử lambda tiếp.

## 8. Trạng thái kiểm chứng và đầu ra

- Đã làm: tra nguồn chính; đọc config/log; resolve commit; xác nhận mục checkpoint trong danh mục; đối chiếu preprocessing/model/loss/đường chạy BasicSR; đọc một phần đường chạy MMagic; phân loại cải tiến và đề xuất.
- Chưa làm: tải checkpoint SRResNet mới, strict-load, kiểm parity/model output, đo time/VRAM, train, tuning hay xác nhận điểm nguồn trên project.
- Không sửa notebook cũ, không bỏ best792/GAN cũ, không chốt MSRResNet thay người dùng.
- File nguồn được lưu trong outputs/research bị Gitignore; báo cáo và [manifest nguồn](srresnet-survey-sources-20261116.json) được theo dõi Git.

## 9. Nguồn chính và định danh

| Mã | Nguồn |
| --- | --- |
| P1 | [SRGAN/SRResNet paper,v5](https://arxiv.org/html/1609.04802v5), mục3.2: training ImageNet; không giả định là DIV2K |
| P2 | [EDSR paper,v1](https://arxiv.org/html/1707.02921v1), nền noBN/L1/scale-pretrain và self-ensemble; model khác |
| B1 | [BasicSR ModelZoo,8d56e3a](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/docs/ModelZoo.md) |
| B2 | [Log001](https://drive.google.com/file/d/1avwAbyTNmgbDdMIdmr1tbXT7I__wOk2Y/view); [SRModel lịch sử](https://github.com/XPixelGroup/BasicSR/blob/b638e0e09efa150293423adab6f47a335fb8cd1a/basicsr/models/sr_model.py); [MSRResNet lịch sử](https://github.com/XPixelGroup/BasicSR/blob/b638e0e09efa150293423adab6f47a335fb8cd1a/basicsr/models/archs/srresnet_arch.py) |
| B3 | [Config mới đã pin](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/options/train/SRResNet_SRGAN/train_MSRResNet_x4.yml), cóEMA; không đồng nhất với log001 |
| M1 | [MMagic README](https://raw.githubusercontent.com/open-mmlab/mmagic/0a560bba9b79ebe78574e1d4cbbdd0e798e63568/configs/srgan_resnet/README.md); [config](https://github.com/open-mmlab/mmagic/blob/0a560bba9b79ebe78574e1d4cbbdd0e798e63568/configs/srgan_resnet/msrresnet_x4c64b16_1xb16-1000k_div2k.py) |
| M2 | [JSON log công bố](https://download.openmmlab.com/mmediting/restorers/srresnet_srgan/msrresnet_x4c64b16_1x16_300k_div2k_20200521_110246.log.json), không kết luận budget300k từ tên |
| T1 | [traiNNer model notes](https://raw.githubusercontent.com/victorca25/traiNNer/1d25dcdb4c6a3a1f63589bb4f724fa4857009f31/docs/pretrained.md), phân biệt RGB/Y |
| N1 | [AdaptiveDropout2025](https://arxiv.org/html/2506.12738v1); code đã resolve e0461bbba2500211c984f0631463335c2fa8f888, chưa audit hết implementation |
| N2 | [NTIRE2026 efficientSR,v1](https://arxiv.org/html/2604.03198v1), nguồn xu hướng mới; không phải recipe trực tiếp của SRResNet |

Mốc nghiên cứu local: [báo cáo quy trình](../reviews/2026-11-16-process-and-configuration-review.md), [MODELScũ](../MODELS.md).
Baseline đã được chọn theo quyết định mới dẫn ở đầu; các khuyến nghị cải tiến còn lại vẫn chờ người dùng chốt.
