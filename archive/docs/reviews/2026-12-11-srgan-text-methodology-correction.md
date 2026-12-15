# Sửa phương pháp cải thiện chữ và validation của SRGAN

> Cập nhật sau lượt chạy: [v2 đã hoàn tất20k](../runs/text_sr_v2_cd769562ded56654083a6c1b.md), chưa đạt điều kiện nâng cấp; người dùng yêu cầu thêm last20k thành lựa chọn web riêng để tự dùng thử, giữG145k mặc định. Các câu “chưa chạy” bên dưới mô tả thời điểm chuẩn bị notebook.

Ngày11/12/2026. Mục tiêu vẫn là **cải thiện SRGAN hiện có về chữ và giữ chất lượng ảnh tự nhiên**.
Không tự thay mục tiêu thành một sản phẩm/chế độ chuyên chữ để hợp thức hóa kết quả của lượt trước.
Web và các checkpoint gốc được giữ nguyên.

## Sai ở lượt vừa rồi

Assistant đã thay objective MSRGAN thành1L1+0,1gradient, bỏD/VGG và chọn best bằng objective này.
Đó là bước thích nghi theo fidelity, không đủ căn cứ gọi là nâng cấp SRGAN theo mục tiêu giữ texture.
Guard naturalL1+5% vẫn chấp nhận được ảnh mịn hơn; kết quả20k đã thể hiện đúng điểm yếu đó.
Rút lại khuyến nghị coi fidelity20k là giải pháp hoàn chỉnh cho nhu cầu ban đầu.
Giữ kết quả này làm đối chứng đã chạy, không xóa hoặc đổi số liệu.

## Validation cũ đã thực sự làm gì?

| Thành phần | Thực tế mỗi mốc | Giới hạn |
| --- | ---: | --- |
| Chữ |512crop từ512ảnhnguồn, haiLRvariant=1.024trườnghợp |Chỉ là subset của5.429crop validation |
| DIV2K |50centerpatch128×128 |Không phải50ảnh nguyên kích thước |
| Preview |6ảnh ghép |2cropchữ×2variant +2crop tự nhiên; không phải toàn bộ dữ liệu chấm |
| TổngCSV |1.074dòng/mốc,21mốc=22.554dòng |Các mốc lặp lại cùng các trường hợp, không phải22.554ảnh độc lập |

Vì vậy, nhận xét “chỉ vài ảnh validation” không đúng về số dòng đã chấm, nhưng phê bình về bằng chứng
thị giác và khả năng phát hiện mất texture là có cơ sở. Lỗi không được sửa chỉ bằng cách lưu thêm vài ảnh đẹp.

## Đọc nguồn và đối chiếu triển khai

| Nguồn thực sự đọc | Kỹ thuật lấy được | Cách áp dụng / giới hạn |
| --- | --- | --- |
| [BasicSR recipeMSRGAN](https://github.com/XPixelGroup/BasicSR/blob/master/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml) và [SRGANModel](https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/models/srgan_model.py) |L1/VGG/GAN, haioptimizer; khóaD khi tínhG; fake.detach khi tínhD |Giữ0,01L1+1VGG+0,005GAN và kiến trúc đã có |
| [TextSR, §3.2–3.3](https://arxiv.org/pdf/1909.07113) |G+D và recognizer cung cấp TextPerceptualLoss; tác giả báo cách dùng recognizerpretrained đóngbăng |Thêm hướng dẫn nội dung bằng frozenCTC trên đúngwordROI; không bỏ các loss giữ texture |
| [RepoTextSR](https://github.com/xieenze/TextSR) |Hiện chỉ có README/crop, chuyển sangTextZoom |Không nhận đã sao chép được code trainTextSR nguyên bản; không bê LR1.0 hoặc hệ số từ paper sangmạngkhác một cách máy móc |
| [EasyOCR config](https://github.com/JaidedAI/EasyOCR/blob/2f77e2e8125d666af859a57d49014731ecbf40c6/easyocr/config.py), [recognition.py](https://github.com/JaidedAI/EasyOCR/blob/2f77e2e8125d666af859a57d49014731ecbf40c6/easyocr/recognition.py), modelVGG/BiLSTM |Weights g2 chính thức, alphabet, gray/normalize/pad; chiều cao công khai64 |Copy class bodies có license; kiểmMD5/SHA256, strict-load; không lấy nhầm default32 củaAlignCollate |
| [DPMN, ghi chú về recognizer/chọnbest](https://github.com/jdfxzzy/DPMN) |Kết quả phụ thuộc recognizer dùng chọnmodel, không được so các mô hình ở khác điều kiện |Tách weightsOCR cung cấp loss và weightsOCR dùng đánh giá; báo coverage và giới hạn phụ thuộc recognizer |

Source đã lưu tại `outputs/research/text_sr_20261211/`; BasicSRmodels/losses/vgg được pin
`b638e0e09efa150293423adab6f47a335fb8cd1a`, EasyOCR pin
`2f77e2e8125d666af859a57d49014731ecbf40c6`.
G/D/VGG của project được đối chiếu với source snapshot đã train, không đổi backbone để dùng một bộ weights khác.

## Code đã sửa

Mãv2 ở [training/text_sr_v2](../../training/text_sr_v2/README.md).

- Khởi tạoG từ145k; D dùng weights400k đúng kiến trúc, haiAdam mới. Đây là **một phase mới**, không phải resume145k đầy đủ.
  Không có D145k được lưu cùngbest; không gắn sai nhãn mốccheckpoint.
- Giữ VGG19conv5_4 trướcReLU, normalizeRGB[0,1] bằng ImageNetmean/std đúng nguồn.
  NhánhSR còn graph, nhánhHR không cần graph, weightsVGG đóngbăng.
- Bổ sungCTC trên crop từ `focus_bbox_hr_xyxy` với `focus_text`, không gán một từ cho cảcropngữcảnh128×128.
- OCRteacherEnglish-g2 đóngbăng; chiều cao64 theo nguồn, giữtỷlệ, rightpad, gray[−1,1].
  Không dùngReader/readtext vì wrapperPIL/no_grad làm mất gradient.
- NativeLSTM chỉ khi cần gradient quaOCR ởeval; inferenceOCR dùngcuDNN. Đây là xử lý lỗi kỹ thuật
  “cuDNN RNN backward only in training mode” mà chỉ gọi`.eval()` không giải quyết được.
- Đánhgiá dùngLatin-g2 khác weights vớiteacher và alphabet rộng hơn; không khẳng định độc lập hoàn toàn về dữ liệu pretrain.
- Giữ ba hệ sốMSRGAN; hệ sốCTC0,01, LR1e-5 và tỷlệ12text/4natural là adaptationcủaproject,
  **không phải một recipeTextSRđã được tác giả kiểm chứng cho G145k/HierText**.
- AMP choG/D; loss/VGG/OCRFP32. Cả hai bộ gradient phải hữu hạn trước khi stepG/D;
  overflow bỏ cảcặp, phục hồiBN củaD và lưuGradScaler/cursor đểresume.

Những thay đổi trên là sửa cơ chế, nguồn và phép đánh giá. Chưa có kết quảv2, không tuyên bố model đã tốt hơn.

## Validationv2: toàn bộ, có giới hạn được khai báo

| Phần | Số trường hợp/checkpoint | Phạm vi |
| --- | ---: | --- |
| HierTextBicubic |5.429 |Tất cả crop sau lọc2samplevalidationtrùng |
| HierTextdegraded |5.429 |Cùng toàn bộcrop, variant khác |
| DIV2Kinternal |50 |Ảnh nguyên kích thước, không lấycenterpatch |
| Tổng |10.908 |Từng trường hợp cóCSV vàpreview; không xếp hạng nếu thiếuID/case |

5.429crop chữ đến từ1.503ảnhnguồn; haiLRvariant không được gọi là hai tập ảnhnguồn độc lập.
Giữ split750/50DIV2K.100ảnhofficial và5.126cropHierTexttest dành đánhgiá cuối, không dùng chọncheckpoint.

- PSNR/SSIM toàn vùngRGBfloat và LPIPS-Alex0.1, cùng protocol baseline đã có.
- BaselineG145k phải tái hiện PSNR26,028791/SSIM0,743978/LPIPS0,131102 trên50ảnhfull,
  trong sai số số học công bố. Không tái hiện được thì dừng trước khi training.
- OCRteacher có alphabet96ký tự, hỗ trợ36.443/37.386 từtrain. Các mẫu còn lại vẫn học các lossSR.
- OCREvaluatorLatin có alphabet351ký tự, hỗ trợ5.395/5.429 từvalidation.34từ còn lại được báo rõ,
  không xóa dấu/ký tự để giả tăngcoverage; chúng vẫn có đầy đủPSNR/SSIM/LPIPS.
- CERcase-sensitive/casefoldCER/wordaccuracy vàHR-recognizerCER; không chỉ nhìn độ sắc hoặcPSNR.
- Lưu đủgalleryHTML phân trang, không chỉ2vídụ đầu. Với50ảnh tự nhiên cóoverview và3crop512cốđịnh
  lưuPNG không mất dữ liệu để xemtexture1:1. Metric không tính trênJPEGpreview/thumbnail.
- Lưuchunk choresume, sốđãchấm/tổngsố và `complete.json`; đủ mọiID mới được chọnbest.
- Điều kiệnbest: CER thấp hơn, meanLPIPS50ảnh tự nhiên không tăng, LPIPScảhai nhóm chữ không tăng,
  coverage không đổi. Báo cảP95LPIPS; điều kiện trung bình không đồng nghĩa mọiảnh đều tốt hơn.
- Nếu không có bản đạt, best vẫnG145k mốc0; không tự thayweb hoặc gọi train xong là cải thiện thànhcông.

## Bàn giao và phần đã kiểm

- [Notebookv2](../../training/text_sr_v2/srgan_text_v2_kaggle.ipynb) mặc định `ACTION='validate_existing'`:
  chỉ đánh giá đầy đủ baseline G145k, không khởi động một lượt train khác. Người dùng đã loại bản fidelity20k khỏi phương án sử dụng; gói mới không chứa hoặc đánh giá bản20k.
- Nhánh `ACTION='finetune'` cóG/D/VGG/frozenOCR vàvalidation đầy đủ; chưa chạy.
- [GóiInputv2](../../deliverables/kaggle/text_sr_v2_inputs.zip) đóng kèm weights, sourceLPIPS vàlicense,
  dùng cùngHierText/DIV2K hiện tại; không tải lại ảnh nguồn.
- Đã kiểmCPU: OCRstrict-load/gradientvềảnh nhưngkhôngcậpnhậtweights, LPIPSoffline khớpbảnchínhthức,
  VGG trướcReLU, Dstate400k đúngschema, full-framecoverage/gallery/resume và từchối giảimprovementPSNRkhiLPIPSkém.
- Chưa thực thi pretrainedSR, fullvalidationKaggle hoặc trainingv2. Kiểm kỹ thuật không thay thế bằng chứng chất lượng.

Đây là pipeline có nguồn và điều kiện nghiệmthu cụ thể. Không nhận định “copy kỹ thuật từ paper” là bảo đảm một lầnfine-tune sẽ nâng cấp mọi ảnh.
