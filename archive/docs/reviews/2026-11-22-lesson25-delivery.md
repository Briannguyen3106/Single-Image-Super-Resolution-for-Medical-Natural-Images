# Bàn giao Notebook25

Mục tiêu là train MSRGAN400k từ best995k trên Kaggle, giữ cách đọc dữ liệu đã tối ưu và nối đúng lượt train qua nhiều phiên.
Người dùng đã yêu cầu soạn notebook. Bản bàn giao chưa chạy cell hoặc model.

## File bàn giao

- [Notebook25](../../lesson_25_msrgan_kaggle.ipynb).
- [Gói Input best995k và VGG](../../deliverables/kaggle/lesson25_best995k_pretrain_input.zip).
- [Manifest Input](../../deliverables/kaggle/lesson25_pretrain_manifest.json).
- [Hướng dẫn chạy và nối phiên](../experiments/lesson25-msrgan-kaggle.md).
- [Quyết định recipe](../decisions/2026-11-22-lesson25-msrgan.md).
- [Script sinh notebook](../../tools/build_lesson25.py), [script kiểm tĩnh](../../tools/audit_lesson25_notebook.py).
- [Fixture trạng thái và file](../../tests/test_lesson25_notebook.py).

Input ảnh DIV2K giữ nguyên bộ Notebook24. Gói khởi tạo mới có86.228.454byte.
Gói giữ best.pt gốc có SHA256 `be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664`.
Weights VGG được trích từ checkpoint ImageNet chính thức có SHA256 `dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44`.
Chỉ giữ32tensor của các convolution đến conv5_4, bỏ classifier và đổi prefix key. Kiểm roundtrip xác nhận giá trị tensor không đổi.
File VGG features có80.106.755byte. Thao tác này không khởi tạo hoặc chạy model.

## Những thay đổi phục vụ tốc độ và độ tin cậy

| Thành phần | Cách triển khai |
| --- | --- |
| Đọc ảnh | Giữ nguyên TrainingImageStore của Notebook24. Giải mã từng ảnh khi cần, dùng lại uint8 `.npy` qua memory map |
| DataLoader | Giữ2worker, prefetch2, pinned memory và bộ sinh seed riêng |
| Chuẩn bị | Không quét lại800header, không decode trước toàn dataset, không chạy model preflight |
| VGG | Dùng weights feature đóng gói sẵn. Đường này không tạo classifier VGG19 |
| Training | Một forwardG cho cả hai bước. D nhận fake.detach sau bướcG. Các loss được đưa vềCPU trong một lần chuyển gộp |
| Validation | Giữ tile/halo và metric cũ. CPU PSNR/SSIM chồng với GPU, số ảnh chờ hữu hạn. Dùng SRtensor đang có cho LPIPS |
| Bộ nhớ validation | Xóa gradient đã dùng, chuyển VGG cố định vềCPU khi chấm toàn ảnh, trả lạiGPU sau validation |
| Baseline | Dùng cache Bicubic có hash/protocol/ID phù hợp. Không chạy thêm Gbaseline ở mỗi validation |
| Nối phiên | Phân biệt nguồn best995k và lastGAN. Kiểm recipe, history, cursor, scheduler, LR và runID trước khi nạp trạng thái |
| Commit | Chỉ tăng step sau cặp G/D hoàn chỉnh. RAM dở không ghi đè last đã commit |
| Xuất gói | Đọc last trênđĩa, dùng ZIP_STORED, không nén lại tensor/PNG và không đóng dataset/cache/VGG/LPIPS |

Các mục này mô tả đường code. Chưa có số đo tăng tốc hoặc bộ nhớ thực tế trên T4 cho lượt GAN mới.

## Lựa chọn thiết kế và đối chiếu độc lập

Đã soạn hai ứng viên trong thư mục riêng để tránh ghi chung notebook.
Chọn ứng viênB. Nó ghi đủ source của các cell, kiểm hash Bicubic, kiểm trạng thái resume sớm và giải phóng VGG khỏiGPU khi validation.
Ứng viênA có cách đặt tên record rõ hơn cho tổng lossG và LR riêng G/D. Các tên này được đưa vào bản chọn.
Đã sửa record baseline tại mốc0 để cùng dùng một giá trị local trong history và trạng thái đề nghị. Không sửa STATE trước khi lưu thành công.
Đã bỏ2chú thích thuật lại trong builder và17chú thích trong codecell. Giữ nguồn, license, API docstring và chú thích về hành vi `.npz` của NumPy.
Không có flag thiết kế cần sửa từ lượt rà comment. Dòng nhắc môi trường Kaggle ở bootstrap đã được thay bằng kiểm tra dependency thực tế.
[Nhật ký quyết định](lesson25_decisions.tsv) dẫn tới bằng chứng của từng lựa chọn. Các dòng được ghi khi tổng hợp bàn giao.

| Tiêu chí | A | B được chọn |
| --- | --- | --- |
| Recipe và nguồn | Đủ đối chiếu tĩnh | Đủ đối chiếu tĩnh |
| IO và validation | Giữ reader và metric | Giữ reader và metric, thêm VGG offload và xóa gradient trước validation |
| Nối phiên | Đủ cặp G/D và cursor | Thêm kiểm history, LR, scheduler và metadata trước model init |
| Chọn ứng viên | MeanLPIPS và50ID | MeanLPIPS và50ID, baseline record đã sửa |
| Cách chạy | Phải bật cài dependency thủ công | Tự cài những gói thiếu, giữ Torch/torchvision của Kaggle |
| Tái tạo và truy vết | Snapshot các hàm | Snapshot đủ semantic cell, có hash và script sinh xác định |

Reviewer độc lập đã đọc bản chọn và xác nhận không còn lỗi correctness cần sửa trong phạm vi đã xem.
Đây là review bằng cùng họ model. Review từ vendor khác không có trong môi trường này.
Không dùng kết quả review thay cho bằng chứng chạy T4.

## Các nguyên tắc đã áp dụng từ poteto-mode

| Nguyên tắc | Quyết định cụ thể |
| --- | --- |
| Model the Domain | Một STATE giữ iterationGAN đã commit. Fresh và resume dùng đường vào riêng |
| Build the Lever | Tạo script sinh notebook, script audit và script đóng gói Input chạy lại được |
| Separate Before Serializing Shared State | Hai ứng viên ghi hai thư mục riêng. Parent nhận một bản rồi mới sửa artifact cuối |
| Sequence Work into Verifiable Units | Kiểm gói Input trước, sinh notebook, đối chiếu nguồn rồi kiểm fixture trạng thái |
| Prove It Works | Kiểm notebook cuối và các hàm trích trực tiếp từ notebook, không chỉ tin báo cáo của người soạn |

## Xác minh đã thực hiện

- 9cellcode biên dịch được. Output rỗng và execution_count=None.
- 17định nghĩa G/helper/reader/sampler/tile/metric giữ AST của Notebook24 đã tối ưu.
- Hằng số recipe, source snapshot và hashG/VGG khớp Input manifest.
- 15fixture độc lập đạt. Có chọn nguồn thiếu/nhiều, ZIP không an toàn, checkpoint đủ hai optimizer/scheduler, pending validation, ngắt giữa G/D và xuất diskstate khi RAM mới hơn nhưng dở.
- 8fixture reader đạt. Có pixel/cache không đọc lạiPNG, ghi bị ngắt/cạnh tranh, thiếuđĩa và tuổi thọ view mmap.
- Script sinh `--check` xác nhận notebook khớp generator.
- Gói Input đã kiểm CRC và từng member tại local. Không đưa kiểm CRC lặp vào notebookKaggle.
- Đã đọc best.pt trênCPU bằng weights_only để kiểm metadata, không nạp weights vào model.

[Audit máy đọc được](../../outputs/code_audit/lesson25_static_audit.json) ghi hash artifact và phạm vi kiểm.
Các fixture dùng file và đối tượng số giả. Chúng không chạy Torch model, tensor training hoặc notebook cell.
Chưa xác minh autograd trong runtime thật, CUDA, VRAM vừa batch16, thời gian400k hoặc chất lượng ảnhGAN.

## Chạy lại kiểm tra bảo trì

```powershell
python -X utf8 tools/build_lesson25.py --root . --output lesson_25_msrgan_kaggle.ipynb --check
python -X utf8 tools/audit_lesson25_notebook.py --output outputs/code_audit/lesson25_static_audit.json
python -X utf8 -m unittest discover -s tests -p test_lesson25_notebook.py -v
python -X utf8 -m unittest discover -s tests -p test_lesson24_reader.py -v
```

Git không ghi được index trong phiên này vì `.git` chỉ có quyền đọc. Không commit hoặc push.
Notebook24, checkpoint gốc và các thay đổi/output có sẵn của người dùng được giữ nguyên.
