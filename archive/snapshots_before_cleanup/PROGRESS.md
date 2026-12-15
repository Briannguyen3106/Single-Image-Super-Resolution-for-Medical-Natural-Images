# Trạng thái hiện tại

Cập nhật ngày11/12/2026. Đây là bản bàn giao để tiếp tục công việc.
Mục tiêu và tiêu chí chuẩn ở [plainning.md](plainning.md).
Vai trò và cách cộng tác ở [TEACHING_GUIDE.md](TEACHING_GUIDE.md).

## Nguồn yêu cầu đã xác minh

Đã nhận và đọc PDF đề chính thức: Application Track trang1, Topic28 trang7, bài nộp trang15.
Đối chiếu ở [PROJECT_REQUIREMENTS.md](docs/PROJECT_REQUIREMENTS.md).
K1–K7 là tiêu chí của nhóm; giao diện/Bicubic/split là lựa chọn triển khai, cải tiến sau baseline là tự chọn.
Không đổi trạng thái model hay xác nhận kết quả mới từ việc cập nhật tài liệu.

## Việc cần tiếp tục

**Đã chốt11/12: dừng thử nghiệm, chuyển sang viết báo cáo và làm slide.** [Quyết định](docs/decisions/2026-12-11-final-model-freeze.md), [dàn ý và nguồn bằng chứng](docs/REPORT_SLIDES_PLAN.md).
Web chốt SRGANbest145k làm mặc định, SRResNet995k/Bicubic để đối chiếu; đã gỡSRGAN20k khỏiUI/API. GFPGAN/CodeFormer vẫn tạm dừng.
Giữ mã/trọng số cũ, giao diện thử nghiệm lưu riêng; hoãn cropdataset/fine-tune. [Quyết định](docs/decisions/2026-12-10-pause-face-experiments.md).
Đã tự động đánh giá100ảnh/3phươngpháp và benchmarkRTX2050 tạiLR64/128/256; [kết quả](docs/reviews/2026-12-10-final-evaluation.md) đã vào[bộ nộp](submission/README.md); còn report/slide/nghiệmthu theo[checklist](submission/CHECKLIST.md).
Sau khi chốt:20testbackendworkspace và21test trongbộnộp đạt, mỗi lượt3opt-in bỏqua; Chrome7tổhợp/HR/PNG/zoom/cuộn đạt, không còn20k. Đã kiểmhash/link/cúpháp135filebộnộp, không chạy lại model/training/benchmark.
Đã thêm thanh kéoảnhgốc(trái)/SRGAN(phải), mặcđịnhSRGAN; cózoomtouchpad/Ctrl+wheel giữanchor và đồngbộHR; ChromeDPR1/1,25/2 đạt (APIfixture).
[Kiểmchuột/cảmứng/phím/pixel/zoom](docs/decisions/2026-12-10-user-srgan-wipe-view.md); không đổi checkpoint hoặc chạy model mới.
Cảhai bản fine-tune chữ20k đã loại. [V2GAN+OCR](docs/runs/text_sr_v2_cd769562ded56654083a6c1b.md) có LPIPS tự nhiên kém21,6%; người dùng dùng thử và xác nhận tệ hơn, yêu cầu gỡ. Giữ nguyên gói gốc để lưu kết quả không thành công, không train tiếp.

## Bằng chứng trước khi tạm dừng thử nghiệm

Đã thêm checkbox **CodeFormer pretrained** cạnh GFPGAN, dùng cùng nguồnSRGAN/LR và tối đa10vùng mặt.
Mức bám nguồn0/0,5/1; mặc định0,5. Đã tải asset, strict-load và suy luậnCUDA thật trên0860 với cả hai nguồn.
Hai vùng đều xử lý; ngoài vùng giữ nguyên từngpixelSRGAN ở cả ba mức. Chưa nghiệm thu chất lượng/biểu cảm.
41test đạt/3opt-in bỏ qua, ChromeUI vàHTTP thật upload/inference/tải3PNG đạt; [bằng chứng](docs/reviews/2026-12-03-codeformer-web.md).
Đây là trạng thái thử nghiệm03/12; module hiện tạm dừng. Không có training/benchmark mới.

Đã sửafavicon404 và100%/200% về pixel màn hình, thêm tảiPNGHR;3HR thật khớp pixel, ChromeDPR1/1,25/1,5 đạt.
[Bằng chứng hiển thị25/11](docs/reviews/2026-11-25-web-image-display.md):8testHR/selection vàtestJS đạt; chưa xác nhậnHTTPwebđang mở, cần restart/Ctrl+F5.

Web đã thêm checkbox **GFPGAN v1.4 + nền SRGAN145k** theo yêu cầu ngày23/11.
Người dùng đã chạy setup; ba trọng số đã đủ và xác minhSHA, strictload/inferenceGFPGAN thật trênCUDA đạt.
Ảnh mẫuNASA128×128→512×512 phục hồi1mặt; đã chạy cả backend và giao diệnHTTP, xem/tảiPNG riêng được.
17test đạt,1test model tùy chọn bỏ qua; [phạm vi/bằng chứng/hash](docs/reviews/2026-11-23-gfpgan-web.md).
Web đã báoGFPGAN sẵn sàng. Không có train/benchmark mới; chưa đo metric hoặc đánh giá tập ảnh mặt.
Phản hồi0860: người dùng thấy mặt lớn đổi biểu cảm và mặt nhỏ vẫn biến dạng; chất lượngGFPGAN chưa được chấp nhận.
Đối chiếuPNG xác nhận chỉ vùng mặt trước thay đổi, mặt nhỏ giữ nguyênSRGAN; [chi tiết](docs/reviews/2026-11-23-gfpgan-web.md).
Đã thêm **Chọn vùng mặt** theo yêu cầu thử khả thi: kéo khoanh, phóng ảnh để chọn, hủy/bỏ vùng.
Đã xử lý được mặt nhỏ0860 bằng model thật; ngoài vùng chọn giữ nguyênSRGAN, nhưng mặt vẫn khácHR.
22test đạt/1bỏ qua và testJS đạt; kéo/apply trên trình duyệt đạt, jobHTTP mới cần mở lại launcher.
[Bằng chứng và giới hạn khoanh mặt](docs/reviews/2026-11-23-gfpgan-manual-region.md). Chưa nghiệm thu chất lượng mặt.
Đã mở rộng khoanh tối đa10vùng, xóa riêng/xóa tất cả; vùng không tìm được mặt báo rõ, vẫn giữ kết quả các vùng tốt.
Theo yêu cầu mới, GFPGAN mặc định lấy mặt từ **ảnhSRGAN**, có dropdownLR để đối chiếu; đầu ra vẫn×4.
27test đạt/1bỏ qua và testJS đạt; modelthật xử lý2vùng0860 với cả hai nguồn, ngoài vùng không đổi.
[Bằng chứng nhiều vùng/nguồn](docs/reviews/2026-11-23-gfpgan-multi-source.md). Giao diện đã kiểm; backendđang chạy cần mở lạilauncher.

**Baseline SRResNet1M và recipeMSRGAN400k đã hoàn tất. Last400k/pending=False; best145k giữ nguyên trên web.**
[Tổng kết400k và hai gói mới](docs/runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_completion400k.md): mỗi gói29/29mụcCPU đạt, nối đúng260k→336667→400k.
History81mốc0–400k,243preview; không còn update/validation cần nối. Best145k: PSNR26,028791/SSIM0,743978/LPIPS0,131102.
Last400k: PSNR26,054639/SSIM0,746313/LPIPS0,132399; LPIPS kém145k0,989%, không thay tiêu chí sau khi thấy kết quả.
Dừng lượt này, giữ145k vàlast400k;51validation sau145k không lậpbest mới. Bước đề xuất là đánh giá crop đại diện có mặt để chọnK3/K4.
[Kiểm web145k phiên02](docs/runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6_session02.md): strictload/full-tile/jobPNG thật và11testbackend đạt.
Web đã đổi sang checkbox chọn tùy ý SRResNet/SRGAN/Bicubic và tự ghép HR cho LR đúng tên/pixel trong data.
Bố cục so sánh giữ tất cả ảnh trên một hàng, cuộn ngang khi thiếu chỗ theo yêu cầu mới nhất.
[Kiểm chứng HR và checkbox](docs/reviews/2026-11-23-web-hr-selection.md):8test mới và2test hồi quy đạt; cặp train/valid thật khớp.
Đã xác minh lạiHTTP/bố cục ngày23/11 vớiSRGAN vàGFPGAN thật; giới hạn socket là tình trạng phiên kiểm tra trước.
[Notebook25](lesson_25_msrgan_kaggle.ipynb) nạp best995k, thêm D/VGG và giữ reader lossless đã tối ưu.
[Cách chạy/nối phiên](docs/experiments/lesson25-msrgan-kaggle.md), [recipe đã đồng ý](docs/decisions/2026-11-22-lesson25-msrgan.md).
Dùng lại bộ DIV2K Input24 và [gói khởi tạo86MB](deliverables/kaggle/lesson25_best995k_pretrain_input.zip).
Đã kiểm tĩnh9cellcode,17định nghĩa kế thừa và nguồn snapshot;15fixture trạng thái/file và8fixture reader đạt.
Khi bàn giao22/11 không chạy model/training; nay đã có runtime/metricT4 từ Output phiên01, chưa benchmark độc lập.
[Báo cáo bàn giao và giới hạn](docs/reviews/2026-11-22-lesson25-delivery.md).
Ngày22/11 người dùng đồng ý triển khai web local với SRResNet, Bicubic và cả hai.
Mở [start_local_web.cmd](start_local_web.cmd), dùng `http://127.0.0.1:8765`.
[Hướng dẫn và bằng chứng](docs/LOCAL_WEB.md), [quyết định](docs/decisions/2026-11-22-local-sr-web.md).
Đã thực thi8kiểm tra chức năng, HTTP thật và giao diện với checkpoint best995k trên RTX2050.
Có tải ảnh, PNG×4, phóng/cuộn đồng bộ, tải kết quả và lỗi đầu vào. Code đã bổ sung SRGAN75k ngày23/11.
Đã thử full/tile trên101×109LR và đường tile thật263×251LR. Chưa chạy ảnh sát4MP hoặc benchmark.
Người dùng cần mở lại launcher để nạp SRGAN145k. Model75k và gói phiên1 vẫn giữ nguyên.
Đã kiểm phản ánh ảnh mèoHR có cảm giác ít lông trắng sau upscale.
Phát hiện cách hiển thị nguồn khác kết quả, đã đồng nhất Vừa khung/100%/200% và bỏ nhãnLR mặc định.
Đối chiếu PNG không thấy tối toàn ảnh rõ, chi tiết cục bộ vẫn thay đổi.
[Báo cáo ảnh mèo và xác minh trình duyệt](docs/reviews/2026-11-22-local-web-cat-display.md).
Người dùng đã chốt Modified SRResNet noBN,16block/64feature, train từ đầu trên Kaggle T4 FP32.
Recipe: batch16, LR32/HR128, L1 mean, Adam2e-4 betas0,9/0,99, cosine4×250k, tổng1Mupdate.
Giữ750/50; validation mỗi5kupdate, best PSNR; không EMA/FFT/VGG/GAN trong baseline.
[Quyết định và khác biệt với nguồn](docs/decisions/2026-11-16-srresnet-baseline-rebuild.md).
[Lesson24](lesson_24_msrresnet_baseline_kaggle.ipynb) để người dùng chạy/nối nhiều phiên; đã bỏ preflight theo yêu cầu20/11.
Đã nhận đủ phiên01–04; last1.000.000update, pending_validation=False; validation cuối đã commit.
Best theo primary meanPSNR là995.000:PSNR28,364258/SSIM0,819229/LPIPS0,256957 trên50ảnh nội bộ.
Last1M đã chấm28,363080/0,819245/0,256672; giữ best995k làm mốc theo tiêu chíPSNR đã chốt.
[Hồ sơ lượt train và tổng kết bốn phiên](docs/runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md).
Phiên04 nối đúng SHA last935k, xử lý pending935k, học65.000update và commit14validation mới.
32đối chiếu chuẩn+21mục bổ sung đạt; đủ74Adam state/scheduler/RNG, cursor16.000.000, LR1e-7.
History201mốc0..1M,603preview;749artifact cũ giữ nguyên. Không còn update/validation cần nối.
Dừng training lượt baseline này; giữ best995k, last1M và các gói gốc. Notebook25 là lượt GAN riêng.
So best750k, PSNR995k chỉ tăng0,002078dB. Một seed/50ảnh nội bộ chưa chứng minh cấu hình tối ưu toàn cục.
Phiên04 mất khoảng1giờ32phút, tổng wall bốn phiên khoảng32giờ37phút; không là GPUactive thuần.
Nguồn reader/execution của gói khớp notebook bàn giao. Đã xem3preview995k; texture vẫn mịn hơnHR.
[Audit cuối](outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/audit.json),
[đối chiếu/tổng kết](outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/continuity_audit.json).
Giữ CONFIG/FP32/batch16/2worker/prefetch2 và backend; không thay notebook hoặc checkpoint khi kiểm output.
Công cụ audit đã sửa để next_validation=None khi hoàn tất1M;7caseCPU và gói thật đạt.
[Quyết định reader](docs/decisions/2026-11-20-lesson24-lossless-reader.md),
[vận hành nhiều phiên](docs/decisions/2026-11-20-lesson24-kaggle-sessions.md).
Assistant chỉ kiểm outputCPU/ảnh, không chạy cell/model/training/benchmark trong lượt nhận phiên04.
[Cách chạy và nối phiên Lesson24](docs/experiments/lesson24-msrresnet-baseline.md).
Đã thống nhất: người dùng tải output sau mỗi phiên, assistant đưa vào project và quản lý hồ sơ.
[Quy ước và danh mục output mới](docs/OUTPUTS.md): theo model/lượt train/phiên, giữ ZIP gốc và SHA256.
Ngày20/11 nhận results.zip nhưng người dùng xác nhận lấy nhầm Input của SRResNet cũ.
Đã bỏ bản sao/giải nén vừa nhập khỏi project theo yêu cầu; không tính thành kết quả mới.
Sau đó đã nhận Output đúng `lesson24_2a65e9aa_u0047445_21b9f158.zip`; không cần train lại.
Đã chuẩn bị [bản nhập Kaggle phiên01 từ đầu](deliverables/kaggle/lesson24_session01_fresh.ipynb)
theo yêu cầu; thêm chốt RESUME_FROM=None, giữ recipe, chỉ kiểm schema/cú pháp, chưa thực thi.
[Cách nhập và phân biệt Input/Output](deliverables/kaggle/README.md); kiểm đúng Output trước khi quyết định chạy lại.
Đã tạo [ZIP Input Notebook24](deliverables/kaggle/lesson24_div2k_bicubic_x4_fresh_input.zip),3,78GB:
800cặp DIV2K HR/LR×4 local, không checkpoint cũ, giữ split750/50.
[Manifest/hash](deliverables/kaggle/lesson24_input_manifest.json): header RGB/kích thước×4 và CRC toàn ZIP đạt;
không decode toàn ảnh, không chạy cell/model/training. Chưa có kết quả training mới từ việc đóng gói.
Sau bản sửa cache ban đầu, người dùng yêu cầu tối ưu toàn Notebook24 và bỏ các bài kiểm tra trước training.
Đã bỏ preflight model phụ/save-load/tile/backend, quét800header/CRC/catalog và kiểm gradient toàn mạng từng update.
Data dùng gói đã xác minh; catalog là ID khai báo của gói, không còn đo lại nội dung trong phiên Kaggle.
Cache uint8 khi cần, chấm CPU chồng GPU, giảm chuyển tile và dựng Bicubic thừa, xuất ZIP không đọc kiểm lại.
Giữ CONFIG/model/scheduler, sampling/crop/pixel, protocol metric và checkpoint nối phiên; validation0 chỉ lần fresh.
[Quyết định tối ưu](docs/decisions/2026-11-20-lesson24-runtime-streamlining.md).
[Audit bỏ preflight](outputs/code_audit/lesson24_streamlined_audit.json) là bản trước reader mới.
28kiểm tra chức năng độc lập đạt, gồm pixel/crop, batch/cursor, cache/cạnh tranh/ngắt và counter phiên; không chạy model/training.
Đồng bộ cả hai notebook; khi chuyển bản này dùng toàn notebook vì số mục đã đổi. Không cần tải lại ZIP Input.
Người dùng trước đó đã yêu cầu báo cáo rà soát toàn quy trình SRResNet/SRGAN và vấn đề cốt lõi.
[Báo cáo ngày16/11](docs/reviews/2026-11-16-process-and-configuration-review.md) đã soạn từ code/log/audit hiện có.
Nhận định chính: thiếu liên kết từ căn cứ cấu hình, câu hỏi, ngân sách đến tiêu chí chọn/dừng.
Các đề xuất khác trong báo cáo vẫn chưa được chốt; baseline mới theo quyết định riêng ở trên.
Trước khi soạn notebook/thí nghiệm mới, assistant phải trình bày hướng và chờ người dùng đồng ý.

**Lịch sử rà soát trước khi chốtSRGAN: giữ để đối chiếu, không phải trạng thái hiện hành.**
B260/B833 còn sọc trong ảnh đã xem và chưa được người dùng chốt làm bản cuối.
Đây là nhận định thị giác trên các trường hợp đã xem, mức lỗi chấp nhận được còn cần thống nhất.
Ngày22/11 đã [khảo sát code/config của5repo và log BasicSR004](docs/research/2026-11-22-srgan-github-survey.md).
Người dùng đã đồng ý MSRGAN400k khởi tạo best995k; đã nhận đủ năm gói, hoàn tất400k/pending=False; best vẫn145k.

- Kiểm tra một nguồn triển khai và checkpoint tương ứng có provenance rõ, đúng preprocessing.
- Đã tải G/log MSRGAN400k từ kho BasicSR, lưu SHA256 và kiểm tra tĩnh. Chưa chạy pipeline mới.
- Đã resolve b638e0e và đối chiếu tĩnh preprocessing/model/loss/đường inference lịch sử; không EMA.
- K3 còn thiếu bằng chứng thực thi, chất lượng và quyết định chọn; chưa chốt model cuối.
- [Lesson23](lesson_23_basicsr_msrgan_checkpoint_preview.ipynb) đã soạn trước khi thống nhất hướng; chưa được chọn làm bước tiếp.
- Chọn bộ ảnh đại diện và tiêu chí chất lượng để đóng K3/K4 với phạm vi hữu hạn.
- Đề xuất giải pháp cùng bằng chứng, chi phí và điều kiện hoàn thành.
- Web chốtSRGANbest145k, giữSRResNet995k/Bicubic; chuyển sang báo cáo/slide, không mở thêm tuning.

## Tiến độ theo tiêu chí

| Mã | Trạng thái | Bằng chứng và khoảng trống |
| --- | --- | --- |
| K1 | Đã đạt cho bản thử local | Đã kiểm tải ảnh, chọn chế độ, suy luận, xem/thời gian và tải PNG qua web |
| K2 | Chưa đạt toàn luồng | Đã cập nhật SRGAN145k và kiểm jobPNG/GPU; HTTP backend mới chưa xác nhận trong phiên giới hạn socket |
| K3 | Đã chốt | SRGAN145k theoLPIPS, nguồn/hash/config và100ảnh đối chiếu đã có; người dùng chốt11/12 |
| K4 | Chốt trong phạm vi giới hạn | DùngG145k, loại fine-tune chữ sau khi dùng thử; báo cáo nêu rõ chữ/mặt nhỏ và chi tiết giả |
| K5 | Chưa đạt toàn phạm vi | Đã đo latency/CUDA/RSS tạiLR64/128/256; chưa xác minh sát4MP hoặc modelCPU thật |
| K6 | Chưa đạt | Có launcher/hướng dẫn/dependency đã kiểm trên máy hiện tại, chưa bàn giao đủ ba phương pháp |
| K7 | Chưa đạt | Có ảnh/audit rời, chưa thấy báo cáo tổng hợp, slide và demo cuối |

Trạng thái này dựa trên workspace và kết quả đã báo. Các thành phần đã có vẫn được dùng để hoàn thành K1–K7.

## Thành phần cũ đã có bằng chứng, giữ làm lịch sử

Theo yêu cầu người dùng, lập luận cho lượt xây dựng mới như bắt đầu lại; không xóa thành phần cũ.

- Môi trường local GPU và Kaggle đã chạy thực nghiệm.
- Đủ800 cặp train và100 cặp official, manifest750/50 và pipeline paired crop/augmentation.
- Bicubic và bộ metric trên50 ảnh validation nội bộ.
- SRResNet đã train800 epoch, best792, checkpoint và ảnh kiểm tra.
- SRGAN B đã đến833 epoch,19.992 update/mạng, có state resume.
- Đối chứng A/B cùng trace dữ liệu đến30 epoch.
- Một crop đối chiếu checkpoint TensorLayer và kiểm tra forward parity trên input nhỏ.
- Tài liệu đã phân vai, có bản lưu nguyên gốc và đường dẫn đọc tiếp.

Checkpoint, điểm số, báo cáo và giới hạn từng phép so tra tại [MODELS.md](docs/MODELS.md).

## Những điều cần tránh diễn giải nhầm

- B833 là bestLPIPS của lesson21 cũ; model sản phẩm đã chốtG145k củaNotebook25, không dùng nhầmB833.
- Đề xuất chốt B260 ngay từ một crop TensorLayer đã được rút lại.
- TensorLayer so trên LR Bicubic của project, khác quy trình tạo LR của mã nguồn hiện công bố.
- Forward parity xác nhận phép tính inference trên mẫu kiểm tra.
- Lesson22 mới là đề xuất đã soạn, chưa có kết quả xác nhận hoặc quyết định chọn làm bước kế tiếp.
- Lesson23 mới kiểm tra cú pháp/cấu trúc, chưa nạp model hay có ảnh SR/metric mới.
- Đã xác nhận metric100ảnh official và benchmarkba phươngpháp, không dùng fixture làm số đo; xem báo cáo10/12.
- Các lựa chọn mặt đã có bằng chứng jobPNG/HTTP trước khi tạm dừng10/12; chưa đánh giá định lượngGFPGAN.

## Việc còn lại sau khi chốt model

- Model cuối đã chốtG145k; báo cáo công bố rõ chữ/mặt nhỏ còn lỗi, chuẩn bị ảnh tốt/xấu để minh họa.
- RecipeMSRGAN400k đã xong; đã chốtbest145k theoLPIPS với giới hạn công bố, không đề xuất kéo dài cùngrecipe.
- Ngưỡng thời gian chấp nhận và phạm vi ảnh lớn đã đo. Bản thử nhận PNG/JPG≤4MP/25MiB.
- Xác nhận HTTP SRGAN sau khi mở lại launcher; cách đóng gói sang máy khác. Bản thử dùng FastAPI/HTML/CSS/JS.

## Đọc thêm theo nhu cầu

- [Quyết định engineering ngày16/11](docs/decisions/2026-11-16-engineering.md).
- [Làm rõ nguồn yêu cầu sau khi nhận đề](docs/decisions/2026-11-16-official-project-requirements.md).
- [Checkpoint BasicSR400k và giới hạn xác minh](docs/references/basicsr_msrgan_400k_audit.md).
- [Rà soát pipeline](outputs/code_audit/srgan_pipeline_review_20261111.md).
- [Rà soát mục tiêu và tiến độ](outputs/code_audit/project_scope_review_20261116.md).
- [Nhật ký cũ và bản lưu trước tổ chức lại](docs/history/README.md).
