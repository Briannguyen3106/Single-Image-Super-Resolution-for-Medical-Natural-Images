# Thử ảnh với web local

Web dùng SRResNetbest995k và SRGANbest145k, phóng ảnh×4 trên máy local.
Mặc định dùngSRGAN145k và xem kết quả bằng thanh kéo trước–sau.
Đã chốt11/12: SRGAN145k là model chính. BảnGAN+OCR20k đã bị loại sau khi người dùng thử, không còn trongweb. [Phạm vi cuối](decisions/2026-12-11-final-model-freeze.md).
Mục **So sánh phương pháp · nâng cao** cho tick thêmSRResNet/Bicubic để đốichiếu.
Không cần train lại để xử lý ảnh mới.
SRGANbest145k từ phiên02 đã được người dùng chốt11/12. [Kết quả và kiểm chứng](runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_session02.md).

Từ10/12, GFPGAN/CodeFormer và chọn vùng mặt đã tạm dừng để tập trung hoàn thiện project.
Không cần chạy setupmặt; launcher không tự chọn `.venv-gfpgan` và web chính không nạp các phụ thuộc này.
Mã/trọng số vẫn giữ; [hướng dẫn thử nghiệm cũ](history/2026-12-10-face-module-guide.md) chỉ dùng khi tiếp tục nghiên cứu.

## Mở web

1. Mở [start_local_web.cmd](../start_local_web.cmd) trong thư mục project.
2. Giữ cửa sổ chạy web mở và dùng địa chỉ `http://127.0.0.1:8765` trên trình duyệt.
3. Chọn ảnhPNG/JPG hoặc dùng nút thửảnhmẫu.
4. Bấm **Phóng lớn ảnh×4**; đợiSRGAN xửlý, kéo thanh để so ảnhgốc và kếtquả rồi bấm **Tải ảnh kết quả**.

Đóng cửa sổ chạy web hoặc nhấn Ctrl+C trong cửa sổ đó để tắt.
Ảnh đầu ra và metadata được giữ dưới `outputs/local_web/`, mỗi lần xử lý một thư mục riêng.
Web không gửi ảnh lên dịch vụ bên ngoài.

## Kéo so sánh trước và sau

Sau khi có ảnhSRGAN, chế độ **Kéo trước / sau** hiện mặcđịnh: bêntrái làảnhgốc, bênphải làảnhSRGAN.
Haiảnh chồng cùng vùngnhìn/kíchthước hiểnthị; ảnhgốc chỉ được phóng để đốichiếu, không bị thay bằngBicubic/SRResNet/HR.
Kéo nút tròn trên thanh ngang quaảnh; kéo hếttrái/phải để xem toànảnhkếtquả/gốc.
Hỗtrợ chuột, cảmứng, phímtrái/phải vàHome/End. **Đặt giữa** trở về50%.
Các mức **Vừa khung / 100% / 200%** áp dụng đồngthời cho hai lớp; khi zoom cóthể cuộn khung xem.
Sau khi có kết quả, đặt con trỏ trên ảnh rồi **mở/chụm hai ngón trên touchpad** để phóng/thu liên tục.
GiữCtrl và lăn chuột cũng dùng cùng thao tác. Phần trăm hiện cạnh các nút zoom;
giữ vùng dưới con trỏ, áp dụng cho cả thanh kéo và các cột ảnh/HR. Cuộn hai ngón vẫn dùng để di chuyển ảnh.
Mức phóng tối đa800%; thu nhỏ đến5% hoặc mức vừa khung thấp hơn nếu ảnh rất lớn.
Đổiảnh/chạy lại/xóa kếtquả cũ sẽ bỏ cặp cũ; không đểảnhSRGAN trước đó chồng lênảnhmới.

Nút **Nhiều ảnh** giữ bố cục hàngngang vàHR ởngoàicùngphải; cácảnh có núttảiPNG riêng.
Tick từhai phương pháp sẽ tự hiện nhiều ảnh cạnh nhau; thanh kéo trước–sau dùngSRGAN nếu có trong kết quả.
Nếu chỉ chọnSRResNet hoặcBicubic ởmục nângcao thì xem bằng **Nhiều ảnh**; không gán nhầm kếtquả đó thànhSRGAN.
[Thiết kế, phạmvi vàkiểmchứng](decisions/2026-12-10-user-srgan-wipe-view.md).

## Chọn phương pháp và xem chi tiết

Mở **So sánh phương pháp · nâng cao** để thayđổi cáccheckbox. Phần này phục vụ so sánh kỹthuật.

| Checkbox đã tick | Kết quả được tạo |
| --- | --- |
| SRResNet |Ảnh từ model best995k |
| Bicubic |Ảnh resizeBicubic, không cần nạp model |
| SRGAN |Ảnh từ best145k, chọn theo LPIPS sau phiên02 |
| SRResNet + SRGAN |Hai ảnh từ hai model, không chạy Bicubic |
| Cả ba checkbox |Ba ảnh SRResNet/SRGAN/Bicubic từ cùng nguồn, tải riêng từng PNG |

API `both` cũ vẫn trả SRResNet+Bicubic. Nếu web đã mở trước khi cập nhật, dừng và mở lại launcher để nạp backend mới.
API `all` trảSRResNet/SRGAN/Bicubic; yêu cầu `srgan_text` hoặc phương pháp mặt bị từ chối trong bản hiện tại.

### HR tương ứng từ data

Chọn ảnh LR nguyên bản như `0001x4.png` từ `data/DIV2K/DIV2K_train_LR_bicubic/X4/`
hoặc `data/DIV2K/DIV2K_valid_LR_bicubic/X4/`. Web đối chiếu tên và pixel rồi tự hiện HR tương ứng.
HR xuất hiện ngay khi chọn ảnh và giữ cùng mức phóng, vùng cuộn với kết quả.
Ảnh ngoài data vẫn xử lý bình thường. Ảnh bị đổi tên hoặc chỉnh pixel không được tự ghép HR.
Chọn chính ảnh HR làm đầu vào cũng không tạo HR tham chiếu cho kết quả phóng×4 đó.
Crop ảnh mẫu hiện có không phải toàn ảnh LR nên không tự ghép HR toàn ảnh.
[Hành vi, API và kiểm chứng](reviews/2026-11-23-web-hr-selection.md).

Ảnh đầu vào được hiển thị cùng không gian×4 để đối chiếu vị trí với kết quả.
Dùng chế độ vừa khung để xem tổng thể, phóng100% hoặc200% để kiểm tra biên và texture.
100% hiển thị1pixelHR/kết quả trên1pixel màn hình;200% hiển thị2pixel màn hình cho1pixel ảnh.
Đã tính cảscalingWindows/zoomtrình duyệt. Ở100%, ảnh đầu vào vẫn phóng4lần tương đối để so cùng vùng.
HR có nút tảiPNG để đối chiếu file tham chiếu. [Kiểm pixel/tỷ lệ vàfavicon25/11](reviews/2026-11-25-web-image-display.md).
Các ảnh dùng cùng cách hiển thị ở mỗi mức phóng. Nhãn đầu vào không mặc định ảnh làLR.
Các ảnh nằm cạnh nhau trên một hàng; cuộn ngang khung so sánh khi không đủ chỗ.
Thứ tự từ trái sang phải là ảnh đầu vào, kết quả các phương pháp đã tick, rồi HR nếu có.
Các khung xem giữ cùng mức phóng và vùng đang xem. Thời gian xử lý được hiển thị cho từng phương pháp.
Thời gian này gồm nạp model nếu là lần đầu, không gồm lưuPNG và không là benchmark.
Web chưa tính PSNR/SSIM/LPIPS cho job, kể cả khi có HR để đối chiếu hình ảnh.

## Phạm vi bản thử

- PNG/JPG tối đa4triệu pixel và25MiB. Không tự thu nhỏ ảnh để vượt giới hạn.
- Phóng×4 mỗi chiều. Ví dụ400×300 thành1600×1200, sốpixel tăng16lần.
- EXIForientation được áp dụng trước xử lý. PNG có alpha được đặt trên nền trắng.
- Một yêu cầu chạy tại một thời điểm. MỗiG được nạp riêng khi lần đầu chọnSRResNet hoặcSRGAN.
- Ưu tiênGPU local nếu cóCUDA, dùngCPU khi không cóGPU phù hợp.
- Ảnh lớn chia tile có halo48LR, ghép lõi trênCPU; thiếuVRAM sẽ thử tile nhỏ hơn.
- Kết quả làRGBPNG. Model học DIV2KBicubic×4 nên ảnh mờ/chụp/nén ngoài phạm vi đó có thể cho kết quả khác.

## Nguồn model và môi trường

Checkpoint mặc định nằm trong Output phiên04 của lượt2a65e9aa,
`outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/best.pt`.
SHA256 `be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664`.
[Tổng kết baseline](runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7_session04.md).
SRGAN dùng `outputs/runs/srgan/d9b48f45ab3d4f64a938b5694b42e2f6/sessions/20261123T030650Z_u0169957/payload/best.pt`.
SHA256 `3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33`, mốc145k.
[Hồ sơ/hash/metric phiên02](runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_session02.md).
Sau khi đổi checkpoint, dừng web cũ và mở lại launcher. Chỉ refresh trang không thay model đã nạp trongRAM.
Không sửa hoặc di chuyển checkpoint khi ứng dụng đang dùng.

Python3.11 với Torch2.9.1+cu128, Pillow12.0.0, NumPy2.3.5,
FastAPI0.115.0 và uvicorn0.30.6 đã có trên máy khi triển khai.
Không cần cài frontend hoặc tải thư viện từCDN. Các phiên bản cần cho web nằm ở
[requirements-local-web.txt](../requirements-local-web.txt).

Nếu thiếu thư viện trên máy khác, cài dependency vào môi trường đã chọn trước khi mở web.
Torch/CUDA cần bản phù hợpGPU; launcher không tự cài lại hoặc thay Torch trên máy.

## Xác minh và giới hạn

Bổsung thanh kéo10/12: Chrome thật kiểm chuột25/75% vàvượt mép0/100%, cảmứng/mobile420px,
phímmũitên/Home/End, reset, pixeltrái/phải đúngảnh, khớphailớp tại100/200%, tọađộ saucuộn vàxóacặpcũ.
`tools/check_before_after.py` dùngCDP nativeinput vàAPIfixture, không chạySRmodel/training/benchmark.
`tools/check_main_web_scope.py` tiếp tục đạt7tổhợpcheckbox/HR/PNG/zoom/cuộn trongchế độnhiềuảnh.
`tools/check_touchpad_zoom.py` đã kiểmChrome/CDP Ctrl+wheel tương ứng gesturetouchpad ởDPR1/1,25/2:
anchor lệch<1CSSpixel, không đổi pagezoom, cuộn thường/preset vẫn hoạt động, đồngbộ5cột cảHR.
API dùngfixture; không chạySRmodel và chưa thao tác touchpad vật lý trong phép kiểm này.

Ngày10/12: **44test đạt,3testmodel opt-in bỏ qua**; không chạycheckpoint/training/benchmark mới.
Đã kiểm processmới không import module/phụ thuộc mặt, health chỉ công bố3phương pháp và chặn yêu cầumặt cũ.
ChromeUI thật vớiAPIfixture: đủ7tổhợpcheckbox, upload/HR/PNG, zoom100/200%, cuộnđồngbộ,
ảnhcùnghàng vàHRngoàicùngphải; không lỗiJS. Phân biệt testUIfixture vớiHTTP/modelthật.
Artifact: `outputs/local_web_validation/main_scope_20261210/`; công cụ `tools/check_main_web_scope.py`.
[Quyết định và phạm vi](decisions/2026-12-10-pause-face-experiments.md).

Bản145k:11testbackend đạt, gồm jobmodel thật và ghépHR. Full/tile101×109LR lệch tối đa4,05311584e-6 float/1mứcPNG.
[Bằng chứng phiên02](runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_session02.md).
Đã xác minh lạiHTTP/bố cục vớiSRGAN/GFPGAN thật: [báo cáoGFPGAN](reviews/2026-11-23-gfpgan-web.md).

Bổ sung23/11: SRGANstrictload và full/tile101×109 đạt, sai khác tối đa2,92062759e-6 float/1mứcPNG.
Ba testJobStorekhôngsocket đạt, gồm PNGthật qua tile263×251LR.
TestClient vẫn bị giới hạn socket trong shell; HTTP thật đã kiểm qua trình duyệt, phân biệt với các testendpoint gọi trực tiếp.
Người dùng mở lại launcher, chọn SRGAN hoặc So sánh cả ba để thử. [Chi tiết](reviews/2026-11-23-srgan75k-web.md).

Ngày22/11/2026 đã kiểm trên Windows/Python3.11, RTX2050 4GB:

- 8kiểm tra chức năng đạt, gồm7case fixture và1case checkpoint thật trênCUDA.
- Full/tiled trên101×109LR, core48/halo48: sai khác float tối đa1,13248825e-6, PNG tối đa1mứcuint8.
- HTTP thật đủ ba chế độ trên147×109LR, PNG588×436 và Bicubic khớp từng pixel vớiPillow.
- Đường tile thật chạy263×251LR, PNG1052×1004. Checkpoint SHA/config và nạp strict đều đạt.
- Trình duyệt đã thử ảnh mẫu, upload ảnh riêng, ba chế độ, phóng100/200%, cuộn đồng bộ và tảiPNG.
- Đã thử chuyển ảnh hợp lệ sang ảnh quá lớn rồi chọn ảnh hợp lệ lại. Nút xử lý và lỗi hiển thị đúng.
- Đã xem bố cục rộng và hẹp. Không thấy lỗi console trong lượt kiểm.
- EXIF/alpha, hàng chờ, lỗi suy luận và retry khi thiếuVRAM được kiểm bằng fixture.

Giới hạn4MP/25MiB là giới hạn tiếp nhận, chưa phải năng lực tối đa đã xác nhận bằng thực thi.
Ngày10/12 đã benchmarklatency/memoryCUDA/RSS tạiLR64/128/256; [protocol và kết quả](reviews/2026-12-10-final-evaluation.md). Chưa chạy modelCPU thật hoặc ảnh sát4MP.
RetryOOM đã được mô phỏng, chưa gặpOOM thật trong các ảnh nhỏ.
Các phép suy luận kiểm chức năng không là benchmark tốc độ hoặc train mới.

Chạy lại các kiểm tra không nạp model bằng `python -m unittest discover -s tests -p test_local_sr.py -v`.
Case checkpoint thật chỉ chạy khi đặt biến môi trường `LOCAL_SR_REAL=1` và đã được cho phép suy luận nhỏ.
[Log8kiểm tra](../outputs/local_web_validation/test_results.txt),
[HTTP thật](../outputs/local_web_validation/live_http_checks.json),
[ảnh giao diện](../outputs/local_web_validation/web_comparison.jpg).
Các bằng chứng local nằm dưới `outputs/` và không được đưa vàoGit.
[Quyết định triển khai](decisions/2026-11-22-local-sr-web.md).

Đã kiểm ảnh mèo do người dùng báo ít lông trắng sau upscale.
Cách xem cũ làm ảnh đầu vào nổi chấm trắng khi thu nhỏ do khác chính sách hiển thị.
Đã sửa và kiểm cùng PNG trước/sau, kiểm lại luồng web chính bằng ảnh mẫu.
[Báo cáo, phép đo và giới hạn kết luận](reviews/2026-11-22-local-web-cat-display.md).
