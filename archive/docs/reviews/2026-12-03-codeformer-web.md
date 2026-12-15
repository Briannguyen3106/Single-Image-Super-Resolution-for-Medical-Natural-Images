# CodeFormer trong web local

Ngày03/12/2026. Mục tiêu: soSRGAN/GFPGAN/CodeFormer trên cùng vùng mặt, trước khi mởtraining.

## Thành phần và nguồn

- Repo tác giả: https://github.com/sczhou/CodeFormer , source ref `b33cc7d`.
- Hai filegốc `basicsr/archs/codeformer_arch.py`, `basicsr/archs/vqgan_arch.py` vàLICENSE tải từrawGitHub tại ref trên.
- Checkpoint: https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth
- Kích thước376.637.898byte; SHA256 `1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7`.
- Manifest lưu URL/bytes/SHA của tất cảasset. Hash ghi nhận lần tải chính thức đầu, không phải hash tác giả công bố.
- LicenseS-Lab được giữ nguyên tại thư mụcasset. Đây là pretrained tái sử dụng, không tựtrain.

`setup_codeformer.cmd` dùng `.venv-gfpgan`; khôngpipinstall hoặc thay Torch/CUDA/BasicSR.
`tools/setup_codeformer.py` tải asset, xác minh hash, strict-loadCPU và ghi markerthànhcông; không chạyforward trongsetup.
Máy hiện tại đã cài thành công. Webkhôngtự tải asset khi xử lý ảnh.

## Đường inference và adaptation

Model tác giả: dim_embd512/codebook1024/n_head8/n_layers9/connect32,64,128,256;
strict-load `params_ema`, eval/FP32, forward `w=fidelity_weight, adain=True`.
Căn mặt512×512, BGRuint8→RGBFP32[-1,1]; clamp[-1,1], rounduint8, đổiBGR để ghép.
Code gốc lưu nguyên; adapter chỉ đổi mộtimportVQGAN sangrelative trong bộ nhớ, nạp moduleprivate.
Không cài forkBasicSR củaCodeFormer đè lênBasicSR1.4.2 đang dùngGFPGAN.

Detector/landmark/warp/inverseaffine/ParseNet dùng cùng pipelineGFPGAN hiện có, từfacexlib0.3.0.
Đây là adaptation cho phép so cùng nguồn/vùng; không tuyên bố tái lập toàn bộ ứng dụng/đánh giá paper.
NguồnSRGAN mặc định: tìm/phục hồi trên ảnh×4, ghép scale1. NguồnLR: ghép scale4.
Chọn tay theoXYXYLR, tối đa10vùng không chồng. Ngoài hợp các vùng phải bằngSRGAN từngpixel.
Mỗi model nhận nềnSRGAN gốc; CodeFormer không lấy kết quảGFPGAN làm nguồn.
Mộtjob chỉ tínhSRGAN một lần, kể cả tick cảGFPGAN/CodeFormer mà không tick cộtSRGAN.
Metadata lưuw, source, vùng, kết quả từngvùng, source/checkpoint/hash và thời gian thànhphần.
Mỗi thời gianmodelmặt bao gồmchi phínềnSRGAN dù dùng chung; không làbenchmark.

## Kiểm chức năng đã chạy

`.venv-gfpgan/Scripts/python.exe -X utf8 -m unittest discover -s tests -p "test_local_sr*.py" -v`
đạt **41test,3opt-in bỏ qua**. Bao gồm16tổhợp cóCodeFormer, chia sẻnền gốc,
source/regions/w quaAPI, tảiPNG, rejectwNaN/Inf/ngoàikhoảng, thiếuasset,
normalization/forwardargs và clipngoài vùngcho cảhai nguồn. Không chấmchất lượng bằngfixture.
`node tests/test_face_selection.cjs`, JSsyntax, compilePython vàgitdiffcheck đạt.

Chromeheadless thật dùngHTML/JS/CSSproduction, APIfixture:
chọnSRGAN/GFPGAN/CodeFormer, gửi2vùng vàw0/0,5/1; HRởcuối, các ảnh một hàng/cùng mép trên;
100/200% đạt128/256pixelmànhình cho ảnh128px ởDPR1,25; đổiw xóa kết quảcũ.
Nhãn dài được dành cùng chiều caoheader để ảnhcác cột không lệch dọc.
Đây là kiểmUI cóstubAPI, phân biệt với suy luận thật bên dưới.

## Suy luận checkpoint thật

`.venv-gfpgan`, CUDA, input0860LR510×384; SRGAN145k/GFPGAN1.4/CodeFormer chính thức.
JobStore `53a55e16ed3a49d9a8b4077268e75eca`, PNG2040×1536RGB.
Hai vùngXYXYLR: `[232,151,273,203)`, `[281,184,330,242)`.

| Phương pháp | Nguồn | w | Mặt xử lý | Pixel thay đổi trong vùng | Pixel đổi ngoài vùng |
| --- | --- | ---: | ---: | ---: | ---: |
| GFPGAN | SRGAN | — | 2 | 14867 | 0 |
| CodeFormer | SRGAN | 0,5 | 2 | 16798 | 0 |
| CodeFormer | SRGAN | 0 | 2 | 16409 | 0 |
| CodeFormer | SRGAN | 1 | 2 | 16627 | 0 |
| CodeFormer | LR | 0,5 | 2 | 15957 | 0 |

Sốpixelđổi chỉ xác minhphạmvi, không phải qualitymetric.
Đã mởcontactsheetLR/SRGAN/GFPGAN/CodeFormer/HR ở cùngcrop và kích thước pixel.
Mặt tạo ra vẫn có khác biệt vớiHR, không kết luậnCodeFormer tốt hơnGFPGAN hay giữ đúng biểu cảm.
0860 đã được xem/debug trước, không làholdout; chưa đoPSNR/SSIM/LPIPS hay nghiệm thu tậpảnh.

Bằng chứng dưới `outputs/local_web_validation/codeformer_20261203/`:
`real.json`, `jobs/<id>/metadata.json`/PNG, baPNGnguồn/wbổsung, `faces_0860.png`,
`browser.json`, `browser.png`, `browser.dom.html`.
Công cụ tái kiểm: `tools/check_codeformer_integration.py --real` hoặc `--browser`.

Đã kiểm **HTTP thật** riêng trên validation server127.0.0.1:8766:
upload0860, POST202, queue/poll, chạySRGAN/GFPGAN/CodeFormerw0,5, cóHR thamchiếu,
tải đủ3PNG2040×1536RGB vớiContent-Dispositionattachment; ngoài vùngCodeFormer bằngSRGAN.
Job `aa6a9327250d4e47ac8e846c77cb6894`, báo cáo `http.json`, PNGtải về ở `http/`.
Công cụ `tools/check_codeformer_integration.py --http http://127.0.0.1:8766` cầnserverđãmở.
Serverkiểm thử dùng cùngfactoryproduction; không xác nhận web8765 người dùngđang mở đã đượcrestart.

Không chạy notebook/training/benchmark. Chưa kiểm sát4MP, thiếuVRAMthật hoặcCPUforward.
Mứcw cao bám ảnhnguồnSRGAN, không phải đảm bảo đúng mặtHR; có thể giữ cảbiến dạngSRGAN.
Người dùng cần đóng/mở lạilauncher vàCtrl+F5 để dùngbackend mới.
