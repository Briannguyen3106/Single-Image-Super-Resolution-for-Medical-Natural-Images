# SRGAN với frozen OCR và validation đầy đủ

> **Đã đóng nhánh:** người dùng dùng thử và loại bản20k, yêu cầu dừng thử nghiệm để hoàn thiện báo cáo/slide. Notebook/code dưới đây giữ để tái hiện, không phải hướng dẫn train tiếp. Web chỉ giữSRGAN145k/SRResNet995k/Bicubic.

Mục tiêu: cải thiện modelSRGAN đang có về chữ **và** giữ chất lượng cảm nhận của ảnh tự nhiên.
[Nguồn, sửa sai và đối chiếu triển khai](../../docs/reviews/2026-12-11-srgan-text-methodology-correction.md).

## Chạy trênKaggle

1. Import [srgan_text_v2_kaggle.ipynb](srgan_text_v2_kaggle.ipynb).
2. Gắn OutputHierText và datasetDIV2K đang có.
3. Upload/gắn [text_sr_v2_inputs.zip](../../deliverables/kaggle/text_sr_v2_inputs.zip) thay InputG145k nhỏ của notebookcũ.
   Gói mới có G145k/D/VGG/OCR/LPIPS, không chứa bản fine-tune20k đã loại bỏ hoặc dữ liệu ảnh.
4. Chọn T4, giữ `ACTION='validate_existing'` rồi Run All. Mặc định chỉ đánh giá baseline G145k, **không train lại**.
5. TảiZIP mới được in ở tổngkết. MởgalleryHTML saugiảinén để xem mọi trường hợp và cácdetailPNG1:1.

Nếu sau khi xem đánhgiá quyết định fine-tune theo cơ chế sửa, đặt `ACTION='finetune'`, `RESUME=False` cho lượt đầu.
Lượt này khởi tạo lại từG145k, không học tiếp từ bảnfidelity20k đã bị mịntexture.
Không sửa/đổi các checkpoint cũ hoặc web tựđộng.

## Những file chính

| File | Vai trò |
| --- | --- |
| [components.py](components.py) |VGG/frozenCTC, ROI64px theo nguồnEasyOCR, LPIPSoffline, điều kiện giữtexture |
| [full_validation.py](full_validation.py) |Toàn bộ5.429cặp×2LR +50ảnhDIV2Kfull, CSV/gallery/chunkresume |
| [workflow.py](workflow.py) |Assessment vàG/Dfine-tune, lưu statehaiAdam/scaler/cursor |
| [asset_manifest.json](asset_manifest.json) |Nguồn, MD5/SHA256, D400kphasenew và G145kvalidationreference |
| [ocr_label_coverage.json](ocr_label_coverage.json) |Coverage alphabet; không sửa chữ ngoàialphabetâmthầm |
| [delivery.json](delivery.json) |Hashnotebook/source, codecells chưa thực thi |

## Protocol

5.429crop chữ từ1.503ảnhnguồn, mỗiLRvariant được tính riêng. Hai biến thể không phải hai bộ ảnhnguồn độc lập.
50ảnh tự nhiên chấm đầyđủkíchthước, tileG192/halo48; không dùngcenterpatch/thumbnailđểtínhmetric.
PSNR/SSIMRGBfloat theo protocolproject, LPIPS-Alex0.1 chuẩn, CER/wordaccuracy vàOCRcoverage.
Latin-g2đánhgiá hỗtrợ5.395/5.429từ;34từ ngoàialphabetvẫnchấm đầyđủ cácmetricảnh.
English-g2 cungcấploss chỉ cho36.443/37.386 từtrainhợplệ; cácmẫu còn lại vẫn họcSRL1/VGG/GAN.
Không dùng5.126cặptexttest hoặc100ảnhofficialDIV2Kđểchọnbest.

Mọicase cóCSV/preview/gallery. OverviewJPEG chỉđểxem; detailảnhtựnhiên lưuPNG1:1; metric dùngfloattrướcencoding.
Giữ `progress.json`, `validation_identity.json`, `complete.json` để kiểm coverage vàkhôngtrộn model/data khác.

## Nối phiên

Chỉ nốiOutputv2 cùngcode/config/input. GiữbaInput trên, gắnOutputv2đãlưu, đặt `RESUME=True`.
Nếu có nhiềuOutput, chỉđịnh`RESUME_SOURCE`đúngZIP/thưmục cần nối.
Assessmentlưuchunk theo hashmodel/protocol nên khôi phục phầnđãchấm; fine-tunelưuG/D/AdamG/AdamD/scaler/RNG/cursor/pending.
NếuKaggle dừngcứng trước khi xuấtmanifest, giữthưmụcOutput vàgửiđểkiểmphụchồi; không khởi tạo một lượt khác đểghiđè.

## Trạng thái

Người dùng đã chạy20k trênT4, đủ5mốc fullvalidation. [Kết quả](../../docs/runs/text_sr_v2_cd769562ded56654083a6c1b.md): best0 giữG145k, chưa đạt điều kiện nâng cấp. Theo yêu cầu người dùng, last20k được thêm làm lựa chọn web riêng để tự đánh giá, không thay mặc định.
Không khuyến nghị kéo dài cùng cấu hình. Notebook và source bàn giao được giữ nguyên để đối chiếu lượt đã chạy.
