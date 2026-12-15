# Chuẩn bị chữ và cấu trúc công trình trong lúc chờ50k

Ngày13/12/2026. Đã đọc paper/repo chính thức, rà source và kết quả cũ, chạy script phân tích metadata/prediction đã lưu. Không chạy OCR/SR mới, train, tải weights hoặc thay model web.

## 1. Việc đã làm trước được

| Việc | Kết quả đã có |
| --- | --- |
|Rà dữ liệu chữ cũ |Manifest train/validation/test, loại trùng, kiểm tọa độLR–HR×4 và nguồn ảnh |
|Rà phép chấm OCR |Tính lại CER/word accuracy của OCR trênHR từ output cũ, phân nhóm theo bbox |
|Quan sát HR |6mẫu cố định gồm caOCRđúng/sai, kiểmhashPNG trong ZIP và xem crop |
|Đối chiếu giải pháp bên ngoài |SPSR, LDL, TSRN/TextZoom, TATT/TPGSR; phân biệt sửa objective với đổi backbone |
|Đọc GitHub |Cache9file source/config/license của LDL/TATT, có SHA256 và URL nguồn |
|Chuẩn bị cách quyết định |Giữ tập đánh giá theo nhóm, kiểm giữ mặt, không chỉ chọn theoLPIPS |

Script tái tính: `python tools/audit_structure_readiness.py`. Chỉ in tổng kết cuối. [JSON kết quả](../../outputs/research/structure_20261213/readiness_audit.json), [nguồn code và hash](../../outputs/research/structure_20261213/sources.json).

## 2. Dữ liệu HierText có thể dùng lại đến đâu?

Sau danh sách loại trùng cũ, còn37.386train/5.429validation/5.126test. Kiểm lại toàn bộ manifest: không giao sourceID/sourcehash hoặc exactHRhash xuyên split; bbox nằm trongHR128, tọa độLR bằngHR/4, LR32/HR128. Test ở đây chỉ kiểm manifest/nguồn, không đọc kết quả model để chọn policy.

Đây là tính toàn vẹn và chia tập, chưa chứng minh mọiHR rõ hoặc nhãn hoàn hảo. Ảnh nguồn đầy đủ không có trong ZIP; chỉ có crop và metadata. Không xóa/lọc lại validation/test theo OCR để làm điểm đẹp hơn.

OCR cũ có5.395từ được hỗ trợ trên5.429crop validation,27.249ký tự tham chiếu. CER trênHR44,4016%; tỷ lệ từ nhận chính xác40,7044%. Đây là hai thước đo khác nhau, không được gọi44,4% là tỷ lệ ảnhHR không đọc được.

| Chiều cao bbox HR | Số từ OCR hỗ trợ | CER trênHR | Word accuracy trênHR |
| --- | ---: | ---: | ---: |
|16–23px |1.841 |30,23% |50,79% |
|24–31px |1.690 |39,88% |43,31% |
|32–63px |1.596 |58,15% |31,39% |
|≥64px |268 |90,99% |10,45% |

Chiều cao bbox không phải chiều cao font sau căn chỉnh, nên không dùng nó làm điều kiện “HR tốt”. Dữ liệu cho thấy không thể giải thích toàn bộ lỗi chỉ bằng chữ nhỏ. Các nhóm không phải thí nghiệm có kiểm soát, chưa chứng minh nguyên nhân.

![HR và prediction cũ](../../outputs/research/structure_20261213/HR_OCR_examples.png)

Đã xem6mẫu này: Test:/FREQUENCY/Guilt. được OCR nhận đúng; Papadopoulos còn mờ; MORE! bị nhòe; U301 đặt dọc trong ảnh nhưng OCR cho “s;”. Mẫu U301 cho thấy cần xem hướng/cách đưaROI vào recognizer, không chỉ thayG hoặc tăngupdate. Không suy từ6mẫu rằng cảdataset bẩn hoặc nhãn sai.

Trước khi dùng lạiOCRloss: rà orientation/crop/alphabet/preprocessing và độ tin cậy của teacher trênHR; giữ target theo đúng từfocus, không gán một từ cho cảcrop128×128. Có thể cần metadata polygon/góc từ annotation gốc để xử lýROI cho nhánhOCR, không xoay toàn ảnhđầu ra. Giữ các ca ngoài khả năngOCR để chấm SR bằng metric ảnh, báo coverage rõ.

## 3. Người khác làm gì và có áp vào G của ta được không?

| Hướng và nguồn chính | Đã đối chiếu | Phù hợp và phần cần sửa |
| --- | --- | --- |
|[SPSR,CVPR2020](https://arxiv.org/html/2003.13081v1), [repo](https://github.com/Maclory/SPSR) |Paper §1–3 mô tả cạnh gạch bị cong, gradient branch và gradient-space loss |Bản đầy đủ thay kiến trúc; chỉ thêm gradientloss vàoG là adaptation, không phải tái lậpSPSR. Lượt chữv1của ta đã cógradient nhưng chưa đạt. |
|[LDL,CVPR2022](https://liangjie.xyz/LjHomepageFiles/paper_files/LDL_CVPR2022_paper.pdf), [repo](https://github.com/csjliang/LDL) |Paper §3–4, code `LDL_loss.py`, `srganArtifactsDis_model.py`, `esrganArtifactsDis_model.py` vàYAMLsynthetic×4 |Ưu tiên nghiên cứu tiếp: regularizer training có thể giữ backboneG; paper đã thửSRResNet/RRDB/SwinIR. Chưa chứng minh áp vào G face của ta sẽ cải thiện. |
|[TSRN/TextZoom,ECCV2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123550647.pdf) |Gradient profile, alignment và recognitionaccuracy trêncropchữ |Có giá trị cho hướng giữ nét và căn chỉnh; thí nghiệm×2, khác×4toànảnh. Không gọi TextZoom là bộ×4sẵn dùng. |
|[TATT,CVPR2022](https://github.com/mjq11302010044/TATT), [TPGSR,TIP2023](https://github.com/mjq11302010044/TPGSR) |README, TATTYAML,train.sh và `model/srresnet.py` |CóSTN/mask/textprior; YAMLwidth128/height32/down_sample_scale2. NhánhSRResNet_TL nhậntextembedding và khácGnoBN16block/RGB×4của ta. Không nạp thẳngweights vàoG hiện tại. |

### LDL: các chi tiết không được bỏ qua

Code tính residual giữaHR vớiG vàG_EMA; localvariance vớiwindow7, globalvariance mũ1/5; bỏ penalty tại pixel màG đang gầnHR hơnEMA. Artifactmap tham gia loss và code gốc không tách nó bằngdetach. G/D được cập nhật, EMAdecay0,999; paper dùngEMA khi đánh giá. Khi port phải đối chiếu đườnggradient thay vì chỉ chép công thức rồi đổireduction/detach.

YAMLpublic đang đọc dùngRRDBNet,×4,GTpatch128,DF2K,batch16/GPU và4GPU; không phải cấu hình choT4của ta. Repo có source SRGAN/ESRGAN và chỉ dẫn weights, nhưng chưa tải/strict-load/đo runtimeweights ngoài. Cần giữG của project và lập kế hoạchD/EMA phù hợp; không tự nạpD400k vì lượt chữv2trước đã có dấu hiệuD phân biệt quá dễ.

Điểm đáng theo tiếp là regularizer phân biệt chi tiết đúng với artifact; không phải tự động thay model bằngweightsLDL. Nếu bỏD hoặc thayobjective gốc thì phải gọi đúng là adaptation, không hứa kết quả nhưpaper. LDL cũng báo còn lỗi ởcửa sổ dày/aliasingnặng.

Nguồn cache chỉ là snapshot nội dung cóSHA256; chưa pin cảrepo về mộtcommit. License LDLApache2.0 và TATTMIT đã lưu cùng source. Không thực thi code ngoài hoặc cài dependencies.

## 4. Danh mục dữ liệu và tiêu chí cho bước tiếp theo

| Nhóm | Có thể chuẩn bị trước | Dùng đánh giá |
| --- | --- | --- |
|ChữLatin |HierText đã có, ràROI/orientation/teacher; giữsplit/exclusions |CER/wordaccuracy với HRreference, coverage, metricảnh và xemnét |
|Công trình |Rà ảnh/patch giàu cạnh trongDIV2Ktrain750; nếu cầnnguồn mới thì đối chiếunguyêngốc/license/split trước khi tải |Có thể dùngUrban100 nhưbenchmark táchtrain; cạnh/góc/hoavăn vàPSNR/SSIM/LPIPS |
|Khuôn mặt |GiữFFHQsplit hiện tại vàcheckpoint20k |NME chung/mắt/mũi/miệng, từngsize vàtỷlệthấtbại |
|Ảnh tự nhiên |GiữDIV2K750/50/100 vàG0đốichiếu |Texture,PSNR/SSIM/LPIPS,latency/memorytheoprotocol |

Chưa chốt bộtrain công trình hoặc bộhệsố mới. Cạnhthẳng chỉ là một tínhiệu, không tự chứng minhđúnghình học; OCRgiảm cũng không tự chứng minhảnhđẹp. Không lấy mộtđiểmLPIPS chung thay đánhgiátừngnhóm.

## 5. Kết quả bàn giao lúc đang chờ

### Làm rõ yêu cầu GitHub và SRGAN sau phản hồi người dùng

Người dùng yêu cầu repo có triển khai ý tưởng trên SRGAN hiện có, không chỉ paper hoặc chuyển sang một backbone khác. LDL đã có trainer **SRGANArtifactsDisModel** trong `basicsr/models/srganArtifactsDis_model.py`: hai Adam cho G/D; pixel, perceptual, adversarial và artifact loss; G_EMA; nạp pretrained và lưu trạng thái. Đây là luồng GAN thực sự. “SRResNet” ở đây là kiến trúc G, không có nghĩa chỉ train baseline bằng pixel loss.

Đã lấy thêm `basicsr/archs/srresnet_arch.py` và `arch_util.py` từ repo chính thức, so AST của MSRResNet/ResidualBlockNoBN với `local_sr/model_arch.py`, không thực thi code ngoài. Bằng chứng: [so sánh tĩnh](../../outputs/research/structure_20261213/srgan_architecture_check.json). Cache các source bổ sung tại `outputs/research/structure_20261213/sources/ldl_srresnet_arch.py` và `ldl_arch_util.py`, hash nằm trong file kiểm tra riêng, ngoài manifest9file trước đó.

Đây là ứng viên ưu tiên để port loss và trainer vào G/D của project, giữ trọng số G được chọn. YAML phát hành mặc định dùng RRDB; vẫn phải đổi lựa chọn network sang MSRResNet và chuyển đúng wrapper checkpoint model→params/params_ema, kiểm D/EMA và giữ kiến thức mặt. Chưa chạy thử hoặc tuyên bố tương thích toàn bộ runtime chỉ từ AST.

Đã kiểm thêm repo TextSR gốc hiện chỉ có README/crop script, không có trainer hoàn chỉnh để dùng như một giải pháp sẵn có. DeSRA công bố detection/metrics và weights; README chưa cung cấp đường fine-tune hoàn chỉnh như một trainer SRGAN của project. Không xếp hai repo này ngang mức sẵn sàng với trainer LDL đã đọc. TATT/TPGSR giữ ở nhóm tham khảo vì thay luồng G/textprior và dùng crop chữ×2.

Nguồn trực tiếp: [LDL trainer SRGAN](https://github.com/csjliang/LDL/blob/master/basicsr/models/srganArtifactsDis_model.py), [artifact loss](https://github.com/csjliang/LDL/blob/master/basicsr/losses/LDL_loss.py), [MSRResNet](https://github.com/csjliang/LDL/blob/master/basicsr/archs/srresnet_arch.py), [TextSR](https://github.com/xieenze/TextSR), [DeSRA](https://github.com/TencentARC/DeSRA).

Đã có audit dữliệu, bảngresearch vàsourceđểlậpđềxuất cụthể, không cần chờweights50k. Bước kế tiếp là chốt cách xửlýROI/OCR và bảnthiếtkếportLDL/giữcấutrúc, kèm kếhoạch giữ mặt và ngân sáchT4; đây vẫn là phầnthiếtkế, chưa lànotebooktrainđãsẵn sàng.

Khi nhậnZIP50k, kiểmbest/lastvà chọncheckpointxuấtphát bằngsốliệu/ảnh rồi mớikhóaGinput của lượt mới. Report/slidehiệntại khôngtrìnhbày các phương án này như kếtquảđãtriểnkhai.
