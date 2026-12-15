# Notebook24 cho các phiên Kaggle sau phiên01

Người dùng yêu cầu rà kỹ và tối ưu code cho Kaggle T4 khi phiên01 đã hoàn tất.
Đây là thay đổi vận hành notebook hiện có, không mở thí nghiệm hoặc đổi recipe.

## Bằng chứng và giới hạn

[Phiên01](../runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md) có last47.445update,
pending=False, cursor759.120, đủ model/Adam/scheduler/RNG. Tiếp47.446, validation kế50.000.
Logical run là `2a65e9aa59954cc4adfb4c6f0f0973e7`.
Counter ghi89,02% wall time chờ batch, chưa phân rã riêng đọc đĩa/giải mã/IPC.
[Reader lossless](2026-11-20-lesson24-lossless-reader.md) đã bỏ giải mã PNG lặp khi cache sẵn.
Chưa có kết quả chạy T4 bằng reader mới. Không coi89,02% là tốc độ đã cải thiện hoặc tỷ lệ giải mã.

Rà code phát hiện các lượt truyền thừa trong validation. LR có halo được gửi lênGPU theo từng tile.
SR ghép trênGPU lại chuyển vềCPU rồi lênGPU để tính LPIPS. Đây là suy luận từ đường gọi thực tế,
không phải số đo hiệu năng sau sửa. Validation chỉ chiếm phần nhỏ phiên01 nên không hứa thay đổi này
giải quyết phần lớn thời gian chờ batch.

## Thay đổi đã thực hiện

- Notebook chuẩn mặc định `RESUME_FROM='auto'`. Chỉ chọn khi Input có đúng một `last.pt`
  hoặc ZIP Output theo tên Lesson24. Thiếu hoặc nhiều ứng viên thì báo rõ trước chuẩn bị ảnh.
  Có thể chỉ định file cụ thể. Không tự chọn update lớn nhất hoặc tự chuyển sang fresh.
- `EXPECTED_RUN_ID` khóa vào lượt trên, kiểm trước nạp weights/Adam. Bản phiên01 riêng vẫn
  fresh với `RESUME_FROM=None`, expected ID=None. Notebook chuẩn vẫn cho fresh khi người dùng chủ đích đặt None.
- Đưa toàn LR lênGPU một lần/ảnh rồi cắt tile tại đó. Core/halo48/cách ghép và giá trị đầu vào giữ nguyên.
- SR ghép trênGPU được clamp tại chỗ trong `torch.inference_mode()`, dùng trực tiếp cho LPIPS.
  Một bảnCPU phục vụ PSNR/SSIM/preview. Trường hợp ghépCPU hoặc LPIPS CPU dùng bảnCPU đã có.
- Giữ OOM fallback core64/ghépCPU và LPIPS CPU. Không tăng tile, không giảm số ảnh hoặc tần suất validation.
- DataLoader giữ2worker/prefetch2, pinned memory và thứ tự batch. GeneratorCPU riêng tạo seed worker,
  không tiêu thụ RNG chính vừa phục hồi. Cách tạo tiến trình vẫn theo môi trường.
- Cộng profileCPU trong lúc GPU hoàn tất update, rồi mới lấy loss vềCPU. Chỉ commit counter khi loss hữu hạn.
- Runtime ghi backend/precision/loader policy cùng `source_execution.py` và SHA256 để đối chiếu code bàn giao.

Không thay CONFIG, split, reader/pixel/crop, model/scheduler, Adam, loss, FP32, backend cuDNN,
lịch chấm/lưu, cách chọn best hoặc mốc dừng10,5giờ. Không dùng GPU thứ hai, AMP, channels-last,
torch.compile hoặc tăng worker khi chưa có số liệu chọn chúng.

## Vận hành nhiều phiên

Dùng toàn bộ [notebook chuẩn](../../lesson_24_msrresnet_baseline_kaggle.ipynb).
Gắn bộ ảnh hiện có và Output mới nhất của logical run vào Input. Không cần upload lại ZIP dữ liệu.
Giữ auto khi chỉ có một Output. Có nhiều bản thì chỉ định last.pt/ZIP đúng phiên mới nhất ở mục1.
Không dùng bản session01_fresh để nối. Chạy tới mục7 và đặt RUN_LONG_TRAINING=True.

Cache `.npy` nằm trongTEMP, không có trong ZIP Output và có thể mất khi đổi phiên.
Do đó đầu mỗi phiên vẫn có chi phí giải mã/ghi lần đầu. Không thêm bước đọc trước toàn dataset.
Sau mỗi phiên, tải Output để assistant tiếp nhận. Giữ last để nối; best chỉ dùng inference.

## Xác minh

44 kiểm tra chức năng độc lập đạt. Có pixel/crop chuẩn cũ, cursor759.120, cache/ngắt/cạnh tranh/thiếu đĩa,
auto thiếu/một/nhiều ứng viên, DataLoader CPU giữ RNG/thứ tự, ghép tile bằng phép lặp pixel,
chuẩn hóa đầu vào metric, clamp inference tensor và OOM giả lập. Không khởi tạo model học máy.
CPU fixture không xác nhận CUDA parity, chất lượng hoặc tốc độ T4.

`python -B -m unittest discover -s tests -p 'test_lesson24*.py' -v`
và `python -B tools/sync_lesson24_reader.py --check` là các kiểm tra bảo trì ngoài notebook.
Schema/cú pháp, recipe/model/metric không đổi và output cell được kiểm tĩnh.
[Audit](../../outputs/code_audit/lesson24_session_runtime_audit.json) ghi hash và phạm vi xác minh.
Chưa chạy cell, training, model forward/backward hoặc benchmark.

Tốc độ sau sửa chưa đo. Phiên02 là lần chạy tiếp recipe hiện có; đọc chờ batch/cache và counter riêng phiên
để quyết định bước tối ưu sau, không thêm lượt train thử trước mỗi phiên.

## Nguồn

- [PyTorch DataLoader](https://docs.pytorch.org/docs/main/utils/data.html) mô tả generator cho seed worker,
  prefetch và giữ thứ tự batch mặc định. Đối chiếu với API đang dùng, không áp tính năng mới vào Torch2.11.
- [PyTorch reproducibility](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/randomness.md)
  giải thích đánh đổi khi đổi cuDNN benchmark. Bản này giữ các cờ cũ.
