# Dữ liệu chữ Latin để chuẩn bị fine-tune SRGAN

> Bản fine-tune20k dùng notebook cũ dưới đây đã bị loại khỏi phương án sử dụng. Không dùng checkpoint20k để train tiếp. [Quy trình đang chuẩn bị](../text_sr_v2/README.md) dùng baseline SRGAN best145k, validation đầy đủ; chưa chạy lượt train mới. Phần dưới giữ lịch sử dữ liệu/code của lượt cũ.

Đây là nhánh fine-tune chữ, tách với web và bộ nộp hiện tại. Người dùng đã chạy20kupdate trênT4; [best20k và audit](../../docs/runs/text_sr_b783cb8efe2ec13b40d37d0c.md). Chưa đổiG145k trênweb.
Người dùng chạy trênKaggle; không cần tải ảnh về máy rồi uploadlại.

## File dùng ngay

- **[finetune_srgan_text_kaggle.ipynb](finetune_srgan_text_kaggle.ipynb)**: notebookfine-tune tựchứa; [cách gắn3Input/chạy/nối](../../docs/experiments/text-sr-finetune-kaggle.md).
- [Gói G145k6,1MB](../../deliverables/kaggle/text_sr_srgan145k_input.zip): uploadthànhInput mới, dùng cùngOutputHierText vàDIV2KInput24 đãcó.
- [Cấu hìnhfine-tune](finetune_config.json): AMPFP16/lossFP32, batch32(24text/8natural), tốiđa20kupdate; đã cóOutputKaggle20k; assistant chỉ auditCPU, không chạytraininglocal.
- [prepare_hiertext_kaggle.ipynb](prepare_hiertext_kaggle.ipynb): notebook tự chứa downloader/processor, chạyCPU.
- [dataset_config.json](dataset_config.json): recipe crop/lọc/degradation.
- [notebook_manifest.json](notebook_manifest.json): hash mã nguồn và bằng chứng chỉ soạn/kiểm notebook.
- [accepted_input.json](accepted_input.json): góiKaggle đã nhận và sốcặp dùngsau lọc; [hồ sơ](../../docs/runs/hiertext_latin_x4_a9921498.md).
- [training_exclusions.json](training_exclusions.json): reader phải bỏ3sampletrain/2samplevalidation trùngHR với tậpgiữlại, áp dụng cả haiLRvariant; ZIPgốc giữnguyên.
- [Downloader](../../tools/download_hiertext.py), [processor](../../tools/prepare_hiertext.py), [builder](../../tools/build_hiertext_notebook.py).

## Chạy trênKaggle

1. Import notebook, chọnAcceleratorNone/CPU và bậtInternet.
2. Nếu cóInput chứa đủ `train.tgz`, `validation.tgz`, `test.tgz` vàbaannotation `.jsonl.gz`, notebook sẽ dùng chúng.
   Cũng hỗ trợ ảnh đã giải nén trong ba thư mục `train/validation/test` và annotation `.jsonl` hoặc `.jsonl.gz`.
   Nếu chưa có, notebook tải nguồnchínhthức vào `/tmp/hiertext_sr_sources/` củaKaggle.
3. **Save Version → Save & Run All**. Không cần càiOCRrepo hoặc tảiweightsmodel.
4. Khi xong chỉ in tổngkết; log/CSV-likeJSONL/preview nằm trongOutput.
5. GắnOutput của notebook này bằng **Add Input → Notebook Output** vào notebookfine-tune sau này.

Chưa xác minh được bảnmirrorKaggle đủ và đúngofficial để mặc định dùng; code không tin chỉ dựa vào tênDataset.
Nếu đã gắn nhiều bộarchive, đặtINPUT_SOURCE cụthể. Input chỉ đọc; nguồn gốc/sốảnh/hash được kiểm.

## Đầu ra dự kiến

`/kaggle/working/hiertext_sr_x4/` chứa:

| Vị trí | Nội dung |
| --- | --- |
| `pairs/<split>/HR/` | Crop128×128 từ rasterảnhnguồn, không upsample làmHR |
| `pairs/<split>/LR_bicubic/` | LR32×32 từ cùngHR bằngPillowBicubic |
| `pairs/<split>/LR_degraded/` | LR32×32 thêmblur/noise/JPEG nhẹ vớiseedđãlưu |
| `manifests/<split>.jsonl` | Đườngdẫn/hash, ảnhnguồn, cropbox, focusword/bbox, degradation |
| `state/<split>/` | Trạngtháitheoảnh đểresume trongcùngphiên |
| `metadata/` | Nguồn/config/signature/status/summary/license |
| `preview/contact_sheet.png` | Một sốHR/LR để kiểm trựcquan |

Giữsplitofficial8281/1724/1634 theoảnhnguồn. Không phảimọiảnh/word đều thànhsample;
lọcchữLatin/đọcđược/chữin/khôngdọc, bbox đủlớn vàvừa crop, contrast/sharpness heuristic.
Cap6patch/image ởtrain,4 ởvalidation/test, giảm lặpvùng bằngIoU; số cuối chỉ biết khi chạyKaggle.
HR128/LR32 tươngthích kíchthướcpatch hiệncó; notebookfine-tune đãchọntextBicubic/degraded50/50, batch24text/8DIV2K.
`focus_text` chỉ gán cho focusword cóbbox, không gán sai toàncropngữcảnh thànhmộttranscript.

## Tình trạng kiểm chứng

Hiện nguồnHTTPS đãHEAD thànhcông; annotation pincommit `70b6620b2b112597d8219e11eee9773a1403827c`.
Lượt tảiảnhlocal được dừng khi người dùng chuyển sangKaggle; annotation vàfile.part giữ nguyên,
không tiếp tục tải bulk. LocalCLI yêu cầu cờ rõràng nếu muốn chủđộngtải vềmáy.
Đã nhậnOutputKaggle11/12:47.946cặp (37.389/5.431/5.126); CRC155.492file vàhash/header143.838PNG đạt.
Sau áp dụng danh sách loại trùng:37.386train/5.429validation/5.126test. Đã có lượt fine-tune20k; kết quả và giới hạn theo hồ sơ riêng, không suy từdataaudit.
Đã đạt8testfixture: pixelHRkhớpcropnguồn, LRđúng×4, degradationcóseed, resume/tamperguard,
lọcLatin, đọcInputđãgiảinén vàchặnarchivepathkhôngantoàn. Schema/cúpháp/hashnotebook đạt; chưa thực thi cell.

Nguồn: https://github.com/google-research-datasets/hiertext ,CC-BY-SA-4.0 theoREADMEchínhthức.
Đãxem18cặpmẫu, một sốHR cònmờ; chưaduyệt toànbộchấtlượng. Chuẩnbịdữliệu không tự chứngminh model tốt hơn.
