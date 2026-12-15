# Trạng thái hiện tại

Cập nhật ngày22/11/2026. Đây là bản bàn giao để tiếp tục công việc.
Mục tiêu và tiêu chí chuẩn ở [plainning.md](plainning.md).
Vai trò và cách cộng tác ở [TEACHING_GUIDE.md](TEACHING_GUIDE.md).

## Nguồn yêu cầu đã xác minh

Đã nhận và đọc PDF đề chính thức: Application Track trang1, Topic28 trang7, bài nộp trang15.
Đối chiếu ở [PROJECT_REQUIREMENTS.md](docs/PROJECT_REQUIREMENTS.md).
K1–K7 là tiêu chí của nhóm; giao diện/Bicubic/split là lựa chọn triển khai, cải tiến sau baseline là tự chọn.
Không đổi trạng thái model hay xác nhận kết quả mới từ việc cập nhật tài liệu.

## Việc cần tiếp tục

**Baseline SRResNet1M đã hoàn tất. Notebook25 MSRGAN400k đã soạn theo yêu cầu, chưa chạy training mới.**
[Notebook25](lesson_25_msrgan_kaggle.ipynb) nạp best995k, thêm D/VGG và giữ reader lossless đã tối ưu.
[Cách chạy/nối phiên](docs/experiments/lesson25-msrgan-kaggle.md), [recipe đã đồng ý](docs/decisions/2026-11-22-lesson25-msrgan.md).
Dùng lại bộ DIV2K Input24 và [gói khởi tạo86MB](deliverables/kaggle/lesson25_best995k_pretrain_input.zip).
Đã kiểm tĩnh9cellcode,17định nghĩa kế thừa và nguồn snapshot;15fixture trạng thái/file và8fixture reader đạt.
Không chạy cell/model/training/benchmark. Chưa xác minh VRAM/tốc độ/chất lượng GAN trênT4.
[Báo cáo bàn giao và giới hạn](docs/reviews/2026-11-22-lesson25-delivery.md).
Ngày22/11 người dùng đồng ý triển khai web local với SRResNet, Bicubic và cả hai.
Mở [start_local_web.cmd](start_local_web.cmd), dùng `http://127.0.0.1:8765`.
[Hướng dẫn và bằng chứng](docs/LOCAL_WEB.md), [quyết định](docs/decisions/2026-11-22-local-sr-web.md).
Đã thực thi8kiểm tra chức năng, HTTP thật và giao diện với checkpoint best995k trên RTX2050.
Có tải ảnh, PNG×4, phóng/cuộn đồng bộ, tải kết quả và lỗi đầu vào. Chưa có SRGAN.
Đã thử full/tile trên101×109LR và đường tile thật263×251LR. Chưa chạy ảnh sát4MP hoặc benchmark.
Người dùng có thể tiếp tục thử ảnh qua web; công việc mới là tự chạy Notebook25 trênKaggle.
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

**Phần SRGAN còn mở, giữ làm bằng chứng khi quay lại sau lựa chọn nền SRResNet.**
B260/B833 còn sọc trong ảnh đã xem và chưa được người dùng chốt làm bản cuối.
Đây là nhận định thị giác trên các trường hợp đã xem, mức lỗi chấp nhận được còn cần thống nhất.
Ngày22/11 đã [khảo sát code/config của5repo và log BasicSR004](docs/research/2026-11-22-srgan-github-survey.md).
Người dùng đã đồng ý MSRGAN400k khởi tạo best995k và yêu cầu soạn Notebook25 tối ưu. Chưa có kết quả chạy mới.

- Kiểm tra một nguồn triển khai và checkpoint tương ứng có provenance rõ, đúng preprocessing.
- Đã tải G/log MSRGAN400k từ kho BasicSR, lưu SHA256 và kiểm tra tĩnh. Chưa chạy pipeline mới.
- Đã resolve b638e0e và đối chiếu tĩnh preprocessing/model/loss/đường inference lịch sử; không EMA.
- K3 còn thiếu bằng chứng thực thi, chất lượng và quyết định chọn; chưa chốt model cuối.
- [Lesson23](lesson_23_basicsr_msrgan_checkpoint_preview.ipynb) đã soạn trước khi thống nhất hướng; chưa được chọn làm bước tiếp.
- Chọn bộ ảnh đại diện và tiêu chí chất lượng để đóng K3/K4 với phạm vi hữu hạn.
- Đề xuất giải pháp cùng bằng chứng, chi phí và điều kiện hoàn thành.
- Web local hiện đã có SRResNet/Bicubic; tích hợp SRGAN chờ quyết định model và phạm vi tiếp theo.

## Tiến độ theo tiêu chí

| Mã | Trạng thái | Bằng chứng và khoảng trống |
| --- | --- | --- |
| K1 | Đã đạt cho bản thử local | Đã kiểm tải ảnh, chọn chế độ, suy luận, xem/thời gian và tải PNG qua web |
| K2 | Chưa đạt | SRResNet/Bicubic đã chạy qua web, chưa tích hợp SRGAN |
| K3 | Chưa đạt | Có checkpoint và đối chiếu nguồn, chưa chọn SRGAN cuối |
| K4 | Chưa đạt | Có metrics nội bộ và ảnh, còn sọc/vân giả, mức chấp nhận chưa chốt |
| K5 | Chưa đạt | Luồng web/ảnh nhỏ/tile/lỗi đã kiểm, chưa xác minh sát4MP hoặc đo latency/memory đại diện |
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

- B833 là best LPIPS của lesson21, lựa chọn model cuối còn mở.
- Đề xuất chốt B260 ngay từ một crop TensorLayer đã được rút lại.
- TensorLayer so trên LR Bicubic của project, khác quy trình tạo LR của mã nguồn hiện công bố.
- Forward parity xác nhận phép tính inference trên mẫu kiểm tra.
- Lesson22 mới là đề xuất đã soạn, chưa có kết quả xác nhận hoặc quyết định chọn làm bước kế tiếp.
- Lesson23 mới kiểm tra cú pháp/cấu trúc, chưa nạp model hay có ảnh SR/metric mới.
- Kết quả trên100 ảnh official và benchmark chung ba phương pháp chưa được xác nhận.
- Web local mới xác nhận luồng SRResNet/Bicubic trên ảnh nhỏ, chưa là ứng dụng đủ ba phương pháp.

## Quyết định còn mở

- Model/checkpoint SRGAN cuối, bộ ảnh/crop đại diện và mức lỗi thị giác chấp nhận được.
- Kết quả MSRGAN400k sau khi người dùng chạyNotebook25, chất lượng ứng viên và quyết định modelcuối.
- Ngưỡng thời gian chấp nhận và phạm vi ảnh lớn đã đo. Bản thử nhận PNG/JPG≤4MP/25MiB.
- SRGAN trong web và cách đóng gói bàn giao sang máy khác. Framework bản thử là FastAPI/HTML/CSS/JS.

## Đọc thêm theo nhu cầu

- [Quyết định engineering ngày16/11](docs/decisions/2026-11-16-engineering.md).
- [Làm rõ nguồn yêu cầu sau khi nhận đề](docs/decisions/2026-11-16-official-project-requirements.md).
- [Checkpoint BasicSR400k và giới hạn xác minh](docs/references/basicsr_msrgan_400k_audit.md).
- [Rà soát pipeline](outputs/code_audit/srgan_pipeline_review_20261111.md).
- [Rà soát mục tiêu và tiến độ](outputs/code_audit/project_scope_review_20261116.md).
- [Nhật ký cũ và bản lưu trước tổ chức lại](docs/history/README.md).

Khi cập nhật, sửa trạng thái tương ứng và dẫn tới bằng chứng.
Chi tiết dài lưu trong báo cáo hoặc lịch sử để giữ bản bàn giao ngắn.
