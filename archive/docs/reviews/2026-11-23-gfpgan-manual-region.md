# Thử khả thi khoanh tay mặt cho GFPGAN

Báo cáo này ghi bản đầu chỉmộtvùng/nguồnLR; [bản mới nhiều vùng và nguồnSRGAN/LR](2026-11-23-gfpgan-multi-source.md).

Người dùng đồng ý thử sau khi hỏi rõ thao tác khoanh vùng ngày23/11/2026.
Mục tiêu là giúp xử lý đúng mặt bị bỏ sót, giữ nguyên phần còn lại của ảnh và xem có cải thiện được mặt nhỏ0860 không.
Không mở training, không thay checkpoint và không kết luận chất lượng từ việc chạy thành công.

## Thay đổi

- `local_sr/face_region.py`: kiểm hộpXYXY theo pixelLR sauEXIF, số nguyên, trong ảnh, tối thiểu8pixel mỗi chiều.
- `local_sr/static/face_selection.js`: hộp thoại ảnh lớn, kéo cả hai chiều, phóng/thu, xác nhận/hủy/bỏ vùng; đổi ảnh xóa lựa chọn.
- `app.py`: nhận querylặp `face_region=x0&face_region=y0&face_region=x1&face_region=y1`; chỉ chấp nhận cùngGFPGAN.
- Job/snapshot/metadata ghi vùng chọn. Capability `features.gfpgan_region` ngăn web mới gửi vùng tới backend cũ rồi bị bỏ qua.
- Detector nhìn cropLR phóngPillowBicubic theo hệ số nguyên1–4; vùng lớn không được phóng vượt4lần.
- Riêng chọn tay dùng confidence0.5 và không lọc mắt<5pixelLR; chế độ tự động giữ0.97/mắt≥5LR như cũ.
- Có nhiều ứng viên thì lấy tâm gần giữa vùng nhất. Landmark đưa vềLRgốc rồi dùng helpercăn chỉnhFFHQ512 như cũ.
- Mặt phục hồi ghép bằngParseNet lên nềnSRGAN, sau đó clip vào vùng đã chọn. Ngoài vùng phải giống từngpixelSRGAN.
- Không cólandmark thì báo lỗi chọn lại, không giả báo đã sửa mặt.

Ngưỡng0.5 là điều chỉnh cục bộ của project cho trường hợp người dùng đã chỉ rõ vùng mặt, không phải recipeGFPGANupstream.
Nó tăng khả năng nhận mặt nhỏ nhưng có thể chọn sai/căn chỉnh sai; không đảm bảo giữ biểu cảm/danh tính.
Nguồn kiến trúc/weights/helper giữ như [tích hợpGFPGAN](2026-11-23-gfpgan-web.md).

## Đã thực sự chạy

`python -m unittest discover -s tests -p test_local_sr_*.py -v` trong `.venv-gfpgan`:
23test được phát hiện, **22đạt và1bỏ qua** (testSRGANthật dạngopt-in, đã có bằng chứng trước).
Nămtestmới kiểm vùng sai/biên/kiểu dữ liệu, dispatchAPI/metadata, ánh xạlandmark và clipngoài vùng, lỗi không có mặt.
Các testselection/HR/GFPGANtự động/store cũ tiếp tục đạt.

`node tests/test_face_selection.cjs` đạt: kéo ngược, quy đổi tọa độ khi phóng, hủy, kích thước tối thiểu, bỏ vùng, đổi nguồn.
`node --check` cho cả hai fileJS và `python -m compileall -q local_sr` đạt.

### Trường hợp0860 thật

DùngLR `0860x4.png` và nềnSRGAN từ jobngười dùng `afbd0adce1d04b189ebbfe439f8af0c2`.
Không sửa PNG/job gốc.

- Vùng hẹp `[239,160,268,202)` không tìm đượclandmark với ngưỡng0.97.
- Kiểm detector trên hai crop ởngưỡng0.1 chỉ để xem ứng viên: scorecao nhất lần lượt0.34705 và0.60410.
- Vùng rộng `[232,151,273,203)` với ngưỡng chọn tay0.5 tìm được mộtmặt, chạyGFPGAN thật trênCUDA.
- Tọa độ mặt detector khoảng `[253.04,168.10,258.47,175.34)` trênLR: rộng5.44/cao7.24pixel, hai mắt cách khoảng2.74pixel.
- Scriptdùng nềnđãlưu đổi1634pixel; kiểm clip xác nhận ngoài vùng không đổi.
- Đã mởPNGSRGAN/GFPGAN/HR cùngcrop để xem: mặtGFPGAN trông rõ hìnhngườihơn nhưng khác nét/biểu cảmHR; chưa chấp nhận chất lượng.

Sau đó đã gọi endpointsubmit mới trực tiếp, tạo jobvới hai modelthật vàHRghép tự động:
`outputs/local_web_validation/gfpgan-manual/jobs/df1787429e6f46eaa5ffc2c79242c5ed/`.
Jobdone, mỗiPNG2040×1536, `selection_mode=manual`,1mặt, CUDA, score0.60448; đổi1633pixel.
Chênh1pixel so với lượt scriptkhông được coi là benchmark/chất lượng; jobtoànluồng dùng chính sáchFP32/TF32 củaSRRunner.
Mọi pixel ngoài vùng giữ nguyênSRGAN, bao gồm người đứng trước.

Bằng chứng trong `outputs/local_web_validation/gfpgan-manual/`:

- `verification.json`: lượtphục hồi với nềnđãlưu.
- `job_verification.json`, `jobs/<id>/metadata.json`: jobqua endpointmới, vùng/landmark/sourcehash.
- `gfpgan_manual_0860.png`: ảnhđầyđủ từ lượt nềnđãlưu.
- `comparison_0860.png`: cropcùngtọađộ từ jobthật, thứtựSRGAN/GFPGANchọn tay/HR.
- `test_summary.json`: tổnghợp phépkiểm, phân biệtmodelthật/fixture/HTTP.

0860 là trườnghợp người dùng chọn đểdebug tính năng; đã dùng nó xem/điều chỉnh bước chọn mặt.
Không mô tả nó là holdoutchưaquan sát cho tính năngGFPGANchọn tay hoặc dùng kếtquảnày chứng minhkhả năngtổngquát.

### Trình duyệt

Đã tải0860 qua filechooser, tickSRGAN/GFPGAN, mởChọnvùngmặt, kéo chuột trêncanvasthật, bấmDùngvùngnày.
NútApply chỉ bật khi vùngđủrộng; thôngbáo xácnhận vùngxuất hiện,HRvẫn nằm bênphải.
Backendđangchạy giữbảncũ; bấm xửlý được guardchặn với hướngdẫn dừng/mở lạilauncher.
Chưa chạy jobkhoanh vùng quaHTTPthật saurestart; kiểm endpointmới là gọi trực tiếp, không gọiđó làtestHTTP.

## Kết luận và giới hạn

Thao tác khoanhvùng vàđường xửlý khảthi; đã đưa được mặtbịbỏsót vàoGFPGAN.
Chưa đápứng việc phục hồi đúngngũquan/biểucảm soHR trên0860. Khoanh vùng không táitạo thôngtingốc đã mất.
Vùngchọn hẹp vẫn cóthể thấtbại; thayđổi vùng/crop ảnhhưởng kếtquả detector.
Chưa kiểmCPUfallback/GPUOOM, ảnh4MP, EXIFtrong thao tác chọn tay hoặc benchmark.
Không chạy notebookcell/training; chỉ chạy suy luận nhỏ đã được người dùng đồng ý đểthửkhảthi.
`git diff --check` đạt; chưa tạo commit vì ghi `.git/index.lock` bịPermissiondenied.
