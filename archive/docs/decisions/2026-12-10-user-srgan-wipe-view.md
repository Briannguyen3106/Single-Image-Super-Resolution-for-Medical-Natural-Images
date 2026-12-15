# Xem trước–sau bằng thanh kéo

Ngày10/12/2026, sau khi thốngnhất hướng ứng dụngSRGAN cho người dùng,
người dùng yêu cầu chồngLR/SR và kéo thanh theo chiều ngang: tráiLR, phảiSR.

## Hành vi

- Web mặcđịnh chỉ chọnSRGAN. Cáccheckbox ba phươngpháp vẫn giữ trong mục nângcao đóngsẵn.
- Khi có kếtquảSRGAN, mặcđịnh mở **Kéo trước / sau**; nút **Nhiều ảnh** giữ hàngngang/HRcuối.
- Lớptrái dùng`job.input.url` (PNGđầu vào đã chuẩn hóaEXIF/alpha), lớp phải dùngPNGSRGAN từjob.
- Xem chồng ảnhgốc cùngkhung×4 vớiSRGAN. Cliptrái theo vịtríthanh; không hòa trộn hoặc sinhảnh thaythế.
- Chỉ ghép khi metadata vàkíchthướcPNG thực tế đúngtỷlệ×4. Không lấyHR/Bicubic/SRResNet làmảnhSRGAN.
- Có kéo chuột/cảmứng, bànphímtrái/phải/Home/End, reset50%, tảiPNGkếtquả, zoom/cuộn.
- Taycầm44px giữ bêntrong khung ởhai đầu. Di chuyển cócapture vàtracking trênwindow để kéovượt mép không bịkẹt.
- Chạm ngoài taycầm cho phép cuộnảnh khi zoom. Hủy/chuyểncửa sổ hoặc thảchuột kếtthúc kéo.
- Cặpảnh cũ vàdownloadlink bị xóa khi đổiảnh/chạy lại; tokenngăndecodecũ hiện lại sau khi đãxóa.

Không thay backend, checkpoint, loss, training hoặc nối lại thửnghiệm mặt.
APIlegacy`both`/`all` vẫn giữ; frontend gửi rõ`methods=srgan` theo mặcđịnhmới.
Không tuyênbố hoànthành đo latency/memory hoặc nghiệmthu chấtlượng từ thayđổiUI này.

## Kiểm chứng

`node --check` choapp.js/before_after.js đạt.
`python -X utf8 tools/check_main_web_scope.py`:7tổhợp3checkbox, upload/HR/PNG,
zoom100/200%, cuộnđồngbộ vàHRcuối đạt; không lỗiJS.

`python -X utf8 tools/check_before_after.py`: Chrome thật, nativeinput quaCDP:

- Chuột25→75→0→100→50%, kéovượt cảhai mép và trở lại được.
- Screenshotpixel chứngminh0%=toànSR,100%=toànLR,50%=LRtrái/SRphải; dùngảnhđỏ/xanh phânbiệt.
- PhímHome/ArrowRight/End vànútreset đạt.
- Hai lớp có cùngx/y/width/height; tạiDPR1,25 ảnh768px hiểnthị768/1536pixelmànhình ở100/200%.
- Saucuộn viewport vẫn map tọađộthanh đúng; chuyểngrid giữHRcuối.
- Mobile420px/DPR2: kéo cảmứng tới75%, touchcancel đạt.
- Xóa kếtquả cũ và chỉchọnSRResNet/Bicubic không hiện sai cặpSRGAN; không lỗiJS.

Bằngchứng `outputs/local_web_validation/before_after_20261210/verification.json`,
`split_0.png`, `split_50.png`, `split_100.png`, `mobile.png`.
Đây là testUI vớiAPIfixture, không phảiHTTPbackend hoặc chạycheckpoint mới.
Nếu cóPNG0860 đã kiểmtrước, côngcụ hiểnthị lại để chụpgiao diện; không sinhkếtquả model mới.

Người dùng mở lại web vàtải lại trang để dùngJSmới; assetcóversionquery chốngcache cũ.
