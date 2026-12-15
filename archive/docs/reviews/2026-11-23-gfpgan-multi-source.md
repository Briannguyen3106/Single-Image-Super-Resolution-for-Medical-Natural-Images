# Nhiều vùng mặt và chọn nguồn GFPGAN

Ngày23/11/2026, người dùng yêu cầu khoanh nhiều vùng; sau đó đề nghị dùngSRGAN làm nguồn thayLR.
Đã triển khai cả hai trong cùng thay đổi. Model/checkpoint/training giữ như bảnGFPGAN trước.

## Hành vi hiện tại

- Kéo nhiều hình chữ nhật; giữ các vùng trước, đánh số1..10; nút xóa riêng hoặc xóa tất cả.
- Hủy không sửa lựa chọn đã chốt. Đổi ảnh xóa mọi vùng. Vùng quá nhỏ/chồng nhau không được thêm.
- Chọn **Nguồn mặt choGFPGAN**: SRGAN mặc định, LR là lựa chọn đối chiếu.
- Mọi vùng/API/metadata theo hệ tọa độLR sauEXIF. Backend kiểm từng vùng, số lượng, overlap và loại nguồn.
- SRGANsource lấyRGBPNG×4 đã sinh để tìm/căn chỉnh/phục hồi mặt; không chạy lại generator cho từng vùng.
- LRsource lấyảnhgốc, giữ đườngwarpFFHQ512 và normalizationRGB[-1,1].
- Helperupscale1 khi nguồnSRGAN,4 khi nguồnLR, nên đầu ra vẫn×4 mỗi chiều.
- Ngoài hợp các vùng khoanh giữ nguyênSRGAN. Các vùng không dùng kết quả của nhau làm đầu vào.
- Một vùng không cólandmark được ghi `no_face`, giữSRGANvùngđó; vùng tốt tiếp tục.
- Tất cả vùng không tìm được mặt sẽ báo lỗi; lỗi generator vẫn làm jobbáolỗi, không bị nuốt thànhthànhcông.
- Metadata lưu source, vùng, số xử lý, kết quả từngvùng, confidence/landmark và nguồn/hashmodel.

API mới: `face_regions` là queryint lặp, mỗi nhóm4sốXYXY là một vùng; `face_source=srgan|lr`.
API mộtvùng `face_region` cũ vẫn nhận; không nhận đồng thời cả hai dạng.
Capability `gfpgan_regions`/`gfpgan_source` ngăn frontend mới gửi tham số tới backend cũ rồi bị bỏ qua.

## Kiểm chức năng đã chạy

`python -m unittest discover -s tests -p test_local_sr_*.py -v`:28test, **27đạt/1bỏqua**.
TestmodelSRGANtile opt-in đã có bằng chứng cũ; lần này modelthật kiểm riêng bên dưới.
Nămtest bổ sung kiểm nhiềuvùng, overlap/giớihạn, API/metadata/source, clipngoài vùng,
thiếumặt một phần/toànbộ và đổi nguồn không sai hệ tọa độ hoặc scaleghép.
Các testHR/checkbox/GFPGAN/legacyregion cũ tiếp tục đạt.

`node tests/test_face_selection.cjs` đạt: vẽ nhiều vùng/đảo chiều/zoom, xóa riêng, cancel,
overlap, giới hạn10vùng, clearall và resetnguồn.
`node --check` cho hai fileJS, `python -m compileall -q local_sr` đạt.

Trình duyệt thật trênlocalhost: mởảnhmẫu, tickGFPGAN, mởeditor, kéo2vùng,
xóa riêng vùng1 (còn1), khoanh thêm, áp dụng (còn2); dropdownhiệnSRGAN mặcđịnh và lựa chọnLR.
Đã kiểm số vùng, các nút xóa và thông báo sauApply bằngAX/screenshot.
Đây là kiểm thao tácUI trênảnhmẫu; không dùng ảnhmẫukhôngcómặt làm bằngchứng chấtlượngGFPGAN.
BackendHTTP đangchạy vẫn làbảncũ; cần dừng/mởlạilauncher đểnhận source/multiregion.
Chưa chạy các tính năng mới quaHTTP saurestart; không mô tả testendpoint/JobStore trực tiếp làtestHTTP.

## Hai nguồn với model thật

Input0860LR510×384, SRGANbest145k, hai vùngXYXYLR:
`[232,151,273,203)` (người phía sau), `[281,184,330,242)` (người phía trước).
JobStore/queue/modelthật, `.venv-gfpgan`, CUDA; mỗiPNG2040×1536.

| Nguồn mặt | Job | Mặt xử lý | Pixel thay đổi soSRGAN | Ngoài vùng |
| --- | --- | ---: | ---: | --- |
| SRGAN | `c1d0b11f6e1d47dba901f306f31a22f0` |2/2|14867|Giống từngpixelSRGAN|
| LR | `1da191589ec1433caa3b5dabc12a3064` |2/2|15853|Giống từngpixelSRGAN|

Số pixelthayđổi chỉ để xác minhphạmvi, không phải metricchấtlượng.
Đã mở ảnh đối chiếu4cột ở cùngcrop: SRGAN/GFPGANnguồnSRGAN/GFPGANnguồnLR/HR.
Hai nguồn cho kết quả khácnhau; nguồnSRGAN giữ hướngmặt nhỏ khác với mặttrước mànhánhLRdựng ra,
nhưng mặt nhỏ vẫn có chi tiết khácHR. Không kếtluận nguồnSRGAN tốt hơn tổngquát hoặc giữ đúngdanh tính.

Bằngchứng dưới `outputs/local_web_validation/gfpgan-multi-source/`:

- `verification.json`:hai job/source/count/pixelcheck đầyđủ.
- `jobs/<id>/metadata.json`, input/SRGAN/GFPGAN/HRPNG.
- `source_comparison_0860.png`: hai hàngcropmặt tương ứng, bốn cột cùngkíchthước hiểnthị.

0860 đãdùngdebug/tuning bướcchọnmặt, không làholdoutchưaquansát của tínhnăngnày.
Không chạytraining/notebookcell/benchmark; chưa đoqualitymetric hoặc nghiệmthu biểu cảm.
Chưa kiểmCPUOOMfallback thật, ảnh4MP hoặcảnhEXIF cho nhiềuvùng.
`git diff --check` đạt; chưa tạo commit vì ghi `.git/index.lock` bịPermissiondenied.
