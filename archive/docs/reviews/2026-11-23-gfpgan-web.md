# Kiểm tra tích hợp GFPGAN ngày23/11/2026

Bản này ghi tích hợp ban đầu. [Thay đổi mới nhất: nhiều vùng, nguồnSRGAN mặc định và lựa chọnLR](2026-11-23-gfpgan-multi-source.md).

## Phần đã soạn

- CheckboxGFPGAN, kiểm trạng thái cài đặt, tạo/lưu/tảiPNG riêng và số mặt đã phục hồi.
- Backend nhận `methods=gfpgan` độc lập hoặc trong bất kỳ tổ hợp bốn lựa chọn.
- Nền là SRGAN145k, mặt lấy từ LR gốc, căn chỉnhFFHQ512, chuẩn hóaRGB về[-1,1], chạy GFPGANv1Clean và ghépParseNet.
- Giữ noise đã lưu trong checkpoint để so sánh ổn định (`randomize_noise=False`); khác mặc địnhrandomize của wrapperupstream.
- Không dùng tham sốweight làm điều khiển chất lượng: kiến trúc clean không dùngweight trongforward.
- Đường lặp inference dựa theo GFPGANer nhưng đưa lỗi ra ngoài, không âm thầm thay mặt lỗi bằng cropgốc.
- BasicSR1.4.2 dùng đường importtorchvision cũ: bridge cục bộ tới hàm `rgb_to_grayscale` công khai, không sửa package toàn cục.
- Setup riêng, nguồn checkpoint cố định ở GitHubrelease chính thức, manifestSHA256, strictloadCPU trước ghi markerhoàn tất.
- Launcher chỉ chọn môi trườngGFPGAN sau khi setup hoàn tất; ba lựa chọn cũ vẫn dùng được.

## Đã thực sự chạy

`python -m unittest discover -s tests -p test_local_sr_*.py -v`:
18test được phát hiện, **17đạt và1bỏ qua** (model thật là opt-in).
Trong đó7testGFPGAN dùng fixture; kiểm đủ15tổ hợp, dùng chung nền chỉ một lần,
không có mặt, chuyểnRGB/BGR/[-1,1]/uint8, lỗi mặt, thiếu setup, thay đổiSHA và health.
Các testHR/selection/store cũ tiếp tục đạt, gồm ghép cặpDIV2Ktrain0001/valid0801 thật.
Fixture không kiểm chất lượng model hoặc mặt ghép thực tế.

`python -m compileall -q local_sr tools/setup_gfpgan.py` và `node --check local_sr/static/app.js` đạt.
Sau khi người dùng cài xong, `.venv-gfpgan/Scripts/python.exe -m tools.setup_gfpgan --check` báo `ready=true`.
Đã chạy lại toàn bộ18test trên môi trường này:17đạt,1bỏ qua.

Đã mở HTTP thật bằng `python -X utf8 -m local_sr --no-browser` và kiểm qua trình duyệt:

- Bốn checkboxhiện đủ; GFPGAN có nhãnv1.4pretrained và hướng dẫnsetup.
- TickGFPGAN + ảnhmẫu, bấm xử lý: báo thiếu setup, không chạy jobrồi giả báo thành công.
- BỏGFPGAN, chỉ tickSRGAN: chạy ảnhmẫu192×128→768×512 trênCUDA, hiệnPNG, best145k và linktải.
- Job kiểm chứng: `outputs/local_web/7a8d86d44c7b4df9b4d3570bb9360195/`.
- Các ảnh so sánh hiện trên cùng hàng; thứ tựLR–kết quả–HR được giữ trong mã.

### Model GFPGAN thật sau khi cài đặt

Người dùng báo chạy `setup_gfpgan.cmd` thành công; đã đối chiếu marker, packageversion và hash toàn bộ ba checkpoint.
Một lượt tạo venv kiểm tra trùng với môi trường đang có gâyPermissionError và tạm đổi cờ kế thừa thư viện.
Đã khôi phục `include-system-site-packages = true` đúng thiết kế để thấy Torch/Pillow/FastAPI sẵn có; không cài lại Torch.

| Checkpoint chính thức | Bytes | SHA256 quan sát |
| --- | ---: | --- |
| GFPGANv1.4.pth |348632874|`e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad`|
| detection_Resnet50_Final.pth |109497761|`6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d`|
| parsing_parsenet.pth |85331193|`3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2`|

Nguồn là ba URLrelease trong `local_sr/face_assets.py` và `outputs/pretrained/gfpgan-v1.4/manifest.json`.
Đây là hash đối chiếu file đã tải, không tuyên bố là hash do tác giả công bố.

Mẫu thử: `skimage.data.astronaut()` (ảnhNASA), RGB512×512 resizePillowBicubic thànhLR128×128.
Đây là kiểm tra chức năng có mặt, không phải protocol đánh giáDIV2K hoặc phép đo metric.

- Backend `JobStore` với model thật: job `f9796c78f93f4637938244677940bd91`, SRGAN và GFPGAN cùng tạo512×512PNG, CUDA.
- GFPGAN phát hiện/phục hồi1mặt, `background_reused=true`, metadatađủcheckpoint và nguồn.
- Bằng chứng: `outputs/local_web_validation/gfpgan-v1.4/verification.json` cùng thư mục `jobs/<id>/`.
- Đã mở cả haiPNG để kiểm ảnh: có thay đổi vùngmặt, giữ kích thước/RGB; không suy diễn thành kết luận giữ identity hoặc tốt trên mọi mặt.
- Giao diệnHTTP hiện `GFPGAN v1.4 đã sẵn sàng`.
- Đã tải mẫuLR qua filechooser, tickSRGAN+GFPGAN, bấm xử lý: hiển thịLR/SRGAN/GFPGAN cạnh nhau, báo1mặt, có hai linkPNG.
- JobHTTP thật `outputs/local_web/5f09372076414dbcb6d015e32e429639/`, CUDA, mỗiPNG512×512.
- Thời gian hiển thị của lượtHTTP làSRGAN0,34s/GFPGAN0,88s khi model đã nạp; đây không phải benchmark.

## Phần chưa chạy và giới hạn

### Phản hồi người dùng trên DIV2K0860

Người dùng cung cấp hai ảnh chụp cùng0860: mặt trước sauGFPGAN thay đổi biểu cảm/chi tiết,
trong khiSRGAN mềm hơn nhưng theo đánh giá của người dùng giữ nét gầnHR hơn.
Mặt nhỏ phía sau vẫn có ngũ quan biến dạng và chưa đượcGFPGAN cải thiện.
Đây là phản hồi chất lượng chưa đạt; việc tạoPNG thành công không thay cho nghiệm thu hình ảnh.

Đã kiểm các job `afbd0adce1d04b189ebbfe439f8af0c2` và `b17814a14e7d470182b51ea077c21075`:
metadatađều ghi0860, `faces_restored=1`.
SoPNGSRGAN/GFPGAN của jobafbd:17205pixel thay đổi, toàn bộ nằm trong hộpXYXY
`[1141,755,1300,921)` trên ảnh2040×1536, tương ứng vùng người phía trước.
Ngoài hộp này pixelgiống hệt, bao gồm mặt nhỏ mà người dùng chỉ trong ảnh chụp thứ hai.
Kết luận: mặt nhỏ chưa được tác động trong job này; không thể từ outputnày đánh giá chất lượngGFPGAN trên mặt đó.
Chưa lưu boundingbox/landmark ở job gốc nên chưa phân biệt được detector bỏ sót hay bước lọc đã loại mặt đó.
Mã đang dùng detectorconfidence0.97 và lọc khoảng cách hai mắt<5pixelLR, theo wrapperupstream.

Ở lượt phản hồi này các đề xuất còn mở: hiển thị vùng mặt, chọn vùng bị bỏ sót và mức trộnSRGAN.
Sau đó người dùng đồng ý thử chọn vùng; [đã triển khai và kiểm riêng tại đây](2026-11-23-gfpgan-manual-region.md).
Trộn có thể giảm thay đổi hình ảnh nhưng không bảo đảm giữ nguyên biểu cảm hoặc sửa ngũ quan sai.
Không chạy thêm detector/generator, không tuning/training/benchmark và chưa đổi pipeline trong lượt kiểm này.

Không chạy training, notebookcell hoặc benchmark.
Đã nạp/chạyGFPGAN/RetinaFace/ParseNet thật trên mẫu có mặt; chưa đo metric hoặc đánh giá tập ảnh thực của người dùng.
Chưa xác minhCPUfallback khiGPUOOM hoặc ảnh4MP với modelGFPGAN thật.

Tải bằngurllib trong shell lỗiDNS `getaddrinfo failed`.
Đã tải góiGFPGAN1.3.8 và BasicSR1.4.2 từPyPI bằng trình duyệt, nhưng tạo venv trong phiên bịPermissionError ởpython.exe.
Người dùng sau đó đã hoàn tất setup; trọng số hiện có đủ như bảng trên.
Máy khác cần chạy `setup_gfpgan.cmd`; thiếu setup sẽ được báo rõ và vẫn dùngSRResNet/SRGAN/Bicubic được.

Đã xác nhận GFPGAN chạy end-to-end với model thật và giao diệnHTTP trên một ảnh mẫu có mặt.
Chưa coi đây là đánh giá chất lượng tổng quát hoặc nghiệm thuK3/K4 của project.
Git local không ghi được index do `.git/index.lock: Permission denied`; chưa tạo commit cho thay đổi này.
