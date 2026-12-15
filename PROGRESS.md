# Trạng thái project

Cập nhật14/12/2026. Giai đoạn hiện tại: chuẩn bị báo cáo và slide.

## 1. Phiên bản đã chốt

- SRGAN fine-tune mặt50k là model mặc định của web theo yêu cầu14/12; SRGAN best145k để đối chiếu.
- SRResNet best995k và Bicubic dùng để đối chiếu.
- SRResNet đã train1M update; SRGAN đã train400k update.
- Đã có PSNR/SSIM/LPIPS trên100ảnh và latency/memory trên RTX2050.
- Web có upload, upscale×4, thanh kéo, zoom, so nhiều ảnh, HR và tải PNG.

## 2. Tổ chức file

[Bộ nộp](submission/README.md) chứa source, ba checkpoint, kết quả và tài liệu.
Các hướng cũ đã chuyển vào [archive](archive/README.md); giữ nguyên dữ liệu và danh mục di chuyển.
Các tài liệu nộp được tạo từ `tools/submission_templates/` và kết quả đã lưu.
Bộ nộp đã kiểm hash/liên kết/cú pháp127file;24test đạt,3test suy luận opt-in bỏ qua. Chrome kiểm7tổ hợp, HR/PNG/zoom/cuộn đạt.

## 3. Các mốc trước khi chốt mặc định13/12

Tính năng phụ trước đây: [SRGAN + phục hồi mặt](docs/PORTRAIT_RESTORATION.md) đã chạy CUDA trên RTX2050; đã bỏ khỏi lựa chọn web13/12.

Phục hồi mặt vẫn sai ngũ quan trên ảnh0033/0173người dùng cung cấp. Đã [đối chiếu Super-FAN/DIC và code](docs/decisions/2026-12-11-face-structure-research.md) cho hướng fine-tune G145k với giám sát cấu trúc. Gói fine-tune đã được người dùng chạy trên Kaggle; checkpoint web giữ nguyên.

Đã giao [gói fine-tune mặt trên Kaggle T4](training/face_sr/README.md): notebook tự chứa source, ZIP offline796MB kèm100cặp DIV2K validation. Audit trước khi giao đạt214member khớp SHA256, FAN/VGG/LPIPS nạp strict,10test tensor đạt. Người dùng đã chạy xong20k trên T4. Bằng chứng: `training/face_sr/audit.json`, `delivery.json` và hồ sơ run bên dưới.

Kết quả Kaggle fine-tune mặt đã hoàn tất20k trên T4, [đã kiểm tra ZIP và CSV](docs/runs/face_sr_fb0a02ab3aa6650fac5fd67c.md). Validation5.000mặt: NME giảm38,8%, NME mũi giảm34,2%; LPIPS mặt tăng54,9%, LPIPS50ảnh tự nhiên tăng6,0%. Best vẫn step0 và trùng G145k; last20k chứa trọng số mới. Final test trong ZIP đánh giá best0, chưa đánh giá last20k.

Ngày12/12 đã thêm **SRGAN mặt20k** vào web theo yêu cầu người dùng. Kiểm tensor/hash,2job CUDA/HTTP thật và PNG đạt;19test backend đạt,1opt-in bỏ qua;Chrome31tổ hợp/HR/zoom/cuộn/thanh kéo đạt với API fixture. Thời điểm đó G145k còn là mặc định; lựa chọn mới13/12 ở mục5.

[Rà tiêu chí và quyết định học tiếp](docs/decisions/2026-12-12-face-checkpoint-selection.md): đề xuất70/20/10cho NME mặt/LPIPS mặt/LPIPS tự nhiên sau chuẩn hóa theo G145k, chưa đổi training code. 15k có điểm0,843958,20k có0,844505;20k có NME thấp nhất. Từ15k→20k,NME chỉ giảm0,85%,LPIPS mặt tăng1,32%;LR đã về1e-6. Giữ20k để dùng, không đề xuất nối cùng cấu hình. Phân tích này chỉ đọc kết quả đã lưu, không suy luận/training mới.

1. Viết báo cáo theo [dàn ý](docs/REPORT_SLIDES_PLAN.md).
2. Chuyển nội dung thành slide.
3. Chuẩn bị demo, kiểm bản bàn giao và xuất ZIP cuối.

[Yêu cầu](plainning.md), [cách cộng tác](TEACHING_GUIDE.md), [checklist](docs/SUBMISSION_CHECKLIST.md).

## 4. Học tiếp theo yêu cầu người dùng

Người dùng thấy mặt trên ảnh0193 cải thiện rõ và yêu cầu thêm30k. Đã chuẩn bị [continuation20k→50k](training/face_sr/continue_50k/README.md), từ đúng last20k, giữ G/Adam/AMP/RNG/cursor. LR riêng1e-6→5e-7; loss/data/batch giữ nguyên. Điểm best70/20/10; validation5.000mặt+50ảnh mỗi5k; lưu inference từng mốc và giữ20k. Sau50k so G145k/G20k/best trên test.

Audit đạt:4cell parse/nbformat,8test hợp đồng, strict-load parent,74trạng thái Adam ở step20.000,cursor20.002, SHA256 asset cũ giữ nguyên. Chưa chạy cell, pretrained forward, optimizer step hoặc training continuation trên T4. Người dùng dùng baInput cũ +Output20k; notebook mới không thay web hoặc bộ nộp. [Kế hoạch](docs/decisions/2026-12-12-face-continue-30k.md).

## 5. Mặc định web13/12

Người dùng chốt SRGAN mặt20k làm mặc định end-to-end và yêu cầu bỏ lựa chọn RestoreFormer. Đã đổi checkbox mặc định, API khi không truyền model, nhãn thanh kéo và bỏ tự bật RestoreFormer trong launcher. Các model gốc vẫn ở mục nâng cao. [Chi tiết và kiểm tra](docs/decisions/2026-12-13-face20k-default-web.md). Output50k đã kiểm ở mục8; web đã dùng50k từ mục9. Bộ `submission/` vẫn là snapshot cũ, chưa tái tạo theo lựa chọn mặc định mới.

## 6. Bàn giao viết report và slide

Đọc [REPORT_HANDOFF](docs/REPORT_HANDOFF.md) và [dàn ý cập nhật](docs/REPORT_SLIDES_PLAN.md). Đã gom nguồn yêu cầu, recipe/source, bảng baseline100ảnh, validation mặt20k, biểu đồ, ảnh và prompt cho phiên mới. Đủ bắt đầu bản thảo. Để chốt bản cuối còn thông tin trình bày/bìa, test/benchmark riêng G20k và đồng bộ snapshot nộp. Không chạy suy luận/training mới trong phiên rà tài liệu.

Thảo luận mới: [giữ cấu trúc chữLatin/công trình](docs/decisions/2026-12-13-structure-text-discussion.md). Đã đọc SPSR/TSRN và tra lại hai lượt chữ đã bị loại; chưa chốt recipe/dataset hoặc triển khai lượt mới. Không tính phần này là kết quả report.

Chuẩn bị trong lúc chờ50k: [audit dữ liệu và đối chiếu GitHub](docs/research/2026-12-13-structure-preparation.md). Đã kiểm manifest sau loại trùng37.386/5.429/5.126, tính lại OCR trênHR và xem6mẫu thật. Có chữ dọc U301 mà recognizer ngang đọc sai; không thể quy mọi lỗi chỉ cho chữ nhỏ. Đã đọc/cached9file code/config/license LDL/TATT; LDL là ứng viên cần thiết kế tiếp, chưa phải recipe đã chốt. Script chỉ đọc metadata/prediction cũ và6PNG, không chạy OCR/SR/training mới.

Người dùng làm rõ phải tìm repo triển khai trực tiếp ý tưởng trên SRGAN. Đã xác minh LDL có SRGANArtifactsDisModel (G/D, VGG/GAN/artifact/EMA), lấy thêm source G và residual block để so AST với project. Không đề xuất quay lại train baseline SRResNet hoặc nạp model khác thay G. Bản cấu hình RRDB mặc định cần chuyển đúng sang MSRResNet; chưa port/train mới.

## 7. Report tiếng Anh13/12

Đã viết [source LaTeX](submission/report/main.tex) và [PDF](submission/report/report.pdf) trong `submission/report/`, bìa theo mẫu và thông tin người dùng cung cấp. Flow7phần: Introduction, Related Work, Problem Formulation, Data Preparation, Methods and Implementation, Results and Discussion, Conclusion. SRResNet/SRGAN và giải thích kết quả là trọng tâm; fine-tune mặt là phần mở rộng, web là triển khai.

Đã dùng logo HUST chính thức, sơ đồ từ implementation, biểu đồ/kết quả đã lưu và ảnh ứng dụng thật0193 với nhãn training image. [Manifest nguồn](submission/report/evidence_manifest.json) lưu hash; [kiểm tra](submission/report/validation.json) đạt12source,37label,11reference,10hình, PDF. Đã biên dịch pdfLaTeX, không tràn dòng/glyph thiếu/tham chiếu chưa giải quyết; đã rà ảnh render. Không chạy notebook, training, inference hoặc benchmark mới. Test50k đã hoàn tất; benchmark riêng SRGAN-Face và đồng bộ source/checkpoint bộ nộp còn thiếu. Slide chưa soạn.

Đã cập nhật tên chính thức **Single-Image Super-Resolution for Medical/Natural Images**; bỏ câu hỏi dẫn dắt, chuẩn hóa văn phong report và bố trí lại sơ đồ để nhãn không đè lên khối/mũi tên. [Cơ sở biên tập](docs/research/2026-12-13-report-style.md).

Bản report sau chỉnh trình bày:28trang,12source/37label/11reference/10hình được dùng; đã render/rà toàn bộ trang. Hình5.1/5.2 dùng hai panel gốc của SRGAN Figure4, có nguồn và bảng5.1 phân biệt kiến trúc tham chiếu với bản triển khai. Ảnh ứng dụng/baseline/mặt có khoảng trắng20pixel giữa các cột;6vùng hàng ảnh đã kiểm pixel. Biểu đồ training dạng vector từ history gốc. Không thay số liệu hoặc chạy model.

Đã sửa build/preview VSCode: recipe latexmk, jobname report, SyncTeX cùng thư mục PDF; log trước đó trỏ nhầm main.pdf không tồn tại. Build latexmk đã qua,28trang và nội dung từng trang giữ nguyên. Xem hướng dẫn phím tắt trong submission/report/README.md.

Đã căn lại bìa theo góp ý: bảng tên/MSSV rộng hơn, giãn hàng và dùng chung hai mép với thông tin môn học. PDF28trang đã build/rà bìa; nội dung các trang sau giữ nguyên.

Đã viết lại Project Contributions theo trọng tâm Introduction to Deep Learning: huấn luyện SRResNet/SRGAN, so sánh thực nghiệm, adaptation mặt và triển khai/hiệu năng. Bìa dùng Project team, MSSV trái/tên phải; Course, Course code và Instructor ở dưới danh sách thành viên theo yêu cầu mới. PDF28trang đã build riêng và rà trang1/5; nội dung26trang còn lại giữ nguyên. [Chi tiết](docs/decisions/2026-12-13-report-contributions.md). Lượt build kiểm tra dùng thư mục output riêng để tránh ghi chồng file phụ với VSCode.

## 8. Kết quả continuation50k

Đã tiếp nhận [run45341c03c2e84c50ca440e91](docs/runs/face_sr_45341c03c2e84c50ca440e91.md), hoàn tất50k; best50k theo policy70/20/10. Đã kiểm2.185file/hash, source, CSV toàn bộ5.000mặt/50ảnh validation và5.000mặt/100ảnh test, checkpoint strict/finite và tensor parent20k/best/last. Test50k so20k: NME mặt giảm1,53%, LPIPS mặt giảm0,13%, LPIPS DIV2K giảm0,30%. SoG145k: NME giảm40,12%, LPIPS mặt tăng55,09%. Đề xuất chốt50k, không nối học cùng recipe. Web đã dùng50k ở mục9; report được đồng bộ ở mục10. TestG20k/G50k đã có; benchmark riêng và đồng bộ bộ nộp còn thiếu. Chỉ đọc kết quả/tensor CPU, không forward/training mới.

Đã bổ sung điểm mạnh/hạn chế của kiến trúc và từng cách huấn luyện; phân tích time/space complexity, training/inference và tiling; Discussion về độ phù hợp và bảng lựa chọn ở Conclusion. PDF30trang đã build/rà, số liệu/hình thực nghiệm giữ nguyên. Phân biệt chi phí lý thuyết với benchmark cũ; không chạy model/thí nghiệm mới. [Chi tiết](docs/decisions/2026-12-13-report-complexity-suitability.md).

## 9. Mặc định web50k ngày14/12

Người dùng yêu cầu dùng bản50k. Đã thay lựa chọn20k bằng **SRGAN mặt50k** (`srgan_face50k`) trong API/UI, mặc định upload và thanh kéo; giữ checkpoint20k gốc. Đã sao chép nguyên byte best50k đã kiểm vào thư mục inference, xác minh hash/run/step/phase/parent trước khi nạp. Hai job HTTP/CUDA thật (mặc định50k và cùngSRGAN) xuấtPNG768×512 đạt; Chrome kiểm15tổ hợp, HR cuối, zoom/cuộn/thanh kéo/tảiảnh đạt bằng API fixture. [Quyết định và bằng chứng](docs/decisions/2026-12-14-face50k-default-web.md). PDF và snapshot submission chưa đổi; không chạy training hoặc benchmark.

Đã sửa lỗi14/12 khi VSCode build riêng references.tex: thêm magic root trỏ main.tex vào references và10file chương. Build toàn báo cáo30trang đạt,12citation không thiếu, toàn bộ text/content stream PDF giữ nguyên. [Chi tiết](docs/decisions/2026-12-14-report-root-file.md).

## 10. Report đồng bộ SRGAN-Face50k ngày14/12

Đã rà toàn bộ12source LaTeX và cập nhật Abstract, dữ liệu, lịch học/chọn checkpoint, bảng100DIV2K, test5.000mặt, biểu đồ đến50k, ảnh test50k, minh họa HTTP50k và Conclusion. Tên chính: SRGAN và SRGAN-Face; không dùng20k làm mốc so sánh theo yêu cầu mới. Các thông tin pha học giữ trong cấu hình. Bằng chứng test NME giảm40,1%, LPIPS mặt tăng55,1%, LPIPS DIV2K tăng8,8%; không bảo đảm danh tính hoặc giữ nguyên nền. Còn benchmark chuẩn50k và đồng bộ snapshot submission. [Quyết định](docs/decisions/2026-12-14-report-face50k.md); [bàn giao](docs/REPORT_HANDOFF.md). Việc soạn report chỉ đọc kết quả đã lưu, không chạy model/notebook/training/benchmark mới.

Ngày14/12: đã đổi tên hiển thị bản50k thành **SRGAN-Face** theo report, thống nhất ở lựa chọn/ảnh kết quả/thanh kéo/health. Thay thông tin update dưới từng lựa chọn bằng mô tả ngắn theo nhu cầu người dùng: giữ gần bản gốc, chi tiết bề mặt, đường nét mặt hoặc phóng nhanh. Không đổi trọng số, method key hay mặc định50k. Kiểm giao diện dùng script hiện có, không chạy model mới.

Kiểm tra cuối bản50k: PDF32trang,12source/43label/12citation/10hình dùng; hash checkpoint và64nguồn đã kiểm, CSV5.000mặt/100DIV2K khớp,6vùng gutter trắng đạt. Đã render/rà32trang; build không tràn khung, thiếu glyph hoặc thiếu tham chiếu. Source/PDF đã cập nhật, không chạy model mới.

## 11. Kế hoạch SRResNet MRI ngày15/12

Theo yêu cầu người dùng, đã viết [MRI_SRRESNET_HANDOFF](docs/MRI_SRRESNET_HANDOFF.md): mục tiêu IXI T1,2D in-plane×4, huấn luyện từ đầu cùng GnoBN16/64/3kênh,L1/Adam/FP32,batch16,crop32/128,lịch1M update; nêu rõ các thay đổi adapter MRI. Có9milestone M0–M8, split theo subject trước slice, chuẩn hóa từLR, float cache, KaggleT4/resume, so sánh cùng MRItest với Bicubic và SRResNetDIV2K, PSNR/SSIM/LPIPS/latency/memory, đầu ra/source/metadata và prompt bàn giao. Đã đối chiếu nguồn IXI/TorchIO/NiBabel/LPIPS, kiểm hash4source và link nội bộ. Đây là kế hoạch; chưa tải dữ liệu, tạo notebook MRI, train, benchmark hoặc đổi web/report.

## 12. Đánh giá và bộ nộp ngày15/12

- Đã đo lại Bicubic, SRResNet, SRGAN và SRGAN-Face trên cùng giao thức RTX2050. SRGAN-Face tại LR256 có median194,30ms và peak CUDA allocated598,5MiB. [Số đo](submission/results/evaluation/face50k_benchmark/benchmark_summary.csv).
- Đã chạy CUDA để bổ sung crop SRGAN-Face cho DIV2K 0801/0860/0900. [Nguồn crop](submission/results/evaluation/face50k_previews/summary.json).
- Đã đồng bộ snapshot với checkpoint 50k. Kiểm API của source nộp qua ASGI TestClient đạt upload 0860, checkpoint/hash và PNG2040×1536. Phép thử kết nối localhost từ sandbox không hoàn tất. [Kết quả](submission/results/web/packaged_demo.json).
- Đã cập nhật nội dung report và soạn slide tiếng Anh. Chỉ chạy inference/benchmark cho các phép kiểm nêu trên. Tập test chất lượng dùng lại số liệu đã lưu.

## 12. Bản phân phối GitHub

Đã chuẩn bị bản clone chạy từ root: thêm3checkpoint inference nhỏ trong `models/` với hash/run/step đã kiểm; loader ưu tiên trọng số đi kèm rồi mới fallback đường dẫn output cũ. README có lệnh clone/cài/chạy, phân biệt source hiện tại và snapshot submission cũ. Dataset, ZIP phiên train, môi trường/cache/output lặp không đưa vào Git; dữ liệu local giữ nguyên. Checkout xuất bản độc lập đã qua22test backend,4test opt-in bỏ qua và2job HTTP/CUDA thật với PNG768×512. Mẫu token/privatekey không được phát hiện trong716file dự kiến đăng hoặc162blob lịch sử đã quét. Git gốc chỉ đọc; commit/push qua checkout tạm giữ21commit lịch sử. Commit mới dùng Brian Nguyen với email noreply GitHub, không thêm đồng tác giả Codex. [Phân phối](docs/GITHUB_DISTRIBUTION.md).

Theo lựa chọn người dùng, đã chuẩn bị `publish_github.cmd` và `tools/publish_github.py` để tự commit/push bằng Git CLI từ project gốc. Đặt author/committer Brian Nguyen với noreplyGitHub; không có đồng tác giả Codex, APIcommit hoặc forcepush. Có chế độ `--check` chỉ đọc. Commit checkouttạm `ccaa067` đã tạo bằng lệnh và xác minh danh tính, chưa push vì GitCLI thiếu đăng nhập/không đọc được credentialstore trong môi trường agent. Dataset/output giữ nguyên; script người dùng tạo commit mới gồm toàn bộ source chuẩn bị mới nhất.
