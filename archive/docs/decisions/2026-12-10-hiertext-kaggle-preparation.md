# Chuẩn bị dữ liệu chữLatin trênKaggle

Người dùng đã yêu cầu tạo thư mục, code tải và chuẩn bị dữ liệu chữ để cải thiệnSRGAN.
Sau đó xác nhận chạy trênKaggle, ưu tiên tránh tải vềmáy rồi uploadlại.
Phạm vi được phép là chuẩn bịdata vànotebook tươngứng; chưa chạytraining hoặc chốtloss/optimizer/ngân sáchfine-tune.

## Quyết định triển khai

- DùngHierText nguồnchínhthức, annotation pincommit `70b6620b2b112597d8219e11eee9773a1403827c`.
- Chưa tìm đượcmirrorKaggle đủ và được xácminh nên không chọn tùytiện mộtdataset cùngtên.
- NotebookCPU đọcInput nếu córawarchive/ảnhgiảinén+annotation; nếu không, tảiHTTPSchínhthức trongKaggle.
- Archiveởscratch`/tmp`, không xuất toànbộrawimages trongnotebookOutput.
- Đọcstreamannotation, duyệttar khôngextracttoànbộ; cropnativeHR128 vàLR32×4.
- LọcLatin/in/legible/khôngdọc, kíchthước, contrast/sharpnessheuristic; giữsplit theoảnhnguồn.
- TạoLRBicubic vàLRdegradedmild cóseed/provenance, đểrecipetrain sauchọnmixture.
- Lưuhash/manifest/focusword/cropbox/state; chỉ insummarycuối, khôngtrànlograchat.
- SaveVersionOutput, sauđóAddInputNotebookOutput đểdùngởfine-tune; khôngđòihỏi tải xuốngmáy.

## Bằng chứng và giới hạn

HEADnguồnS3:train2.798.458.845byte,validation577.088.394byte,test537.066.598byte đều200.
Downloaderlocal banđầu đãnhậnannotation vàkhoảng4MiBảnh.part, sauđó dừngtheoyêucầumới;
giữnguyênfile, khôngxóa vàkhôngtiếptụcbulkdownloadlocal.
8testfixtuređạt; kiểmnbformat/cúpháp/hash3cellcode đạt, chưathựcthicellhoặctraining.
Notebookở[training/text_sr](../../training/text_sr/README.md); sốpairthực vàchấtlượngHRcầnbằngchứngtừOutputKaggle.
Lọcheuristic khôngtựchứngminh làHRsạchhoặccải thiệnđượcnétchữ; chưađổiweb/bestG145k/bộnộp.

Nguồn:
- https://github.com/google-research-datasets/hiertext
- https://www.kaggle.com/docs/notebooks
