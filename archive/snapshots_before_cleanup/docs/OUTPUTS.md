# Tiếp nhận và quản lý output

Thống nhất ngày20/11/2026: sau mỗi phiên chạy, người dùng tải output về và cung cấp file
hoặc đường dẫn. Assistant chịu trách nhiệm đưa vào project, kiểm tra và cập nhật hồ sơ.
Quy ước này áp dụng cho output tiếp nhận từ nay; giữ nguyên vị trí các artifact cũ.

## Cấu trúc lưu trữ

Một **lượt train** có cấu hình và mã định danh riêng. Một lượt có thể nối qua nhiều
**phiên Kaggle**; kết thúc phiên12giờ không đồng nghĩa kết thúc lượt train.

```text
outputs/runs/
  srresnet/                         # hoặc srgan
    <logical_run_id>/
      archives/<sha256>.zip         # bản sao nguyên gốc của gói tải về
      sessions/<session_id>/
        payload/                   # giữ cấu trúc bên trong gói
        intake.json                # nguồn, thời điểm nhận, hash và kết quả kiểm tra
docs/runs/
  <model>_<logical_run_id>.md        # hồ sơ nhỏ, được theo dõi bằng Git
```

Các đường dẫn trên là mẫu, chỉ tạo thư mục dữ liệu khi thực sự nhận output.
Với Lesson24, lấy logical_run_id từ metadata; không tạo lượt mới chỉ vì đổi phiên.
Session ID lấy từ định danh phiên trong gói; nếu không có, dùng thời điểm tiếp nhận UTC
kèm tiền tố hash và ghi rõ đây là ID tiếp nhận, không phải thời điểm chạy.
Chỉ dùng thành phần đường dẫn an toàn; lưu nguyên định danh nguồn trong hồ sơ.
Nếu chưa xác định được model/lượt hoặc có metadata mâu thuẫn, giữ tại
`outputs/runs/_unclassified/<sha256>/` và ghi điều còn thiếu trước khi phân loại.

## Trình tự tiếp nhận

1. Xác định đúng gói người dùng cung cấp; ghi đường dẫn nguồn, tên gốc, dung lượng,
   thời điểm nhận và SHA256. Sao chép vào project và kiểm hash bản sao; giữ file nguồn.
2. Kiểm gói đọc được, CRC và danh sách thành viên. Chặn đường dẫn thoát thư mục đích,
   đường dẫn tuyệt đối và liên kết có thể ghi ra ngoài. Giải nén vào vị trí riêng.
3. Gói trùng SHA256 được nhận diện là bản trùng, không tạo thêm một phiên chạy.
   Gói khác nội dung luôn được lưu riêng; không ghi đè checkpoint hay gói đã nhận.
   Nếu cùng session ID có nhiều lần xuất, thêm hậu tố hash để giữ từng bản xuất.
4. Đọc config/manifest/history/log để đối chiếu model, code/version, split/dataset,
   recipe, logical_run_id, update và chuỗi resume. Giữ notebook có output nếu được cung cấp.
   Với Lesson24, đối chiếu last_sha256 trong bundle_manifest với file thực tế.
5. Phân loại checkpoint resume đầy đủ, checkpoint inference/best, log/metric,
   ảnh preview và kiểm tra. Ghi thiếu file hoặc mâu thuẫn; không tự suy ra training thành công.
6. Ghi intake.json và hồ sơ lượt train; cập nhật danh mục bên dưới,
   [MODELS.md](MODELS.md) và [PROGRESS.md](../PROGRESS.md) khi có bằng chứng mới.
   Theo dõi thay đổi tài liệu bằng Git local, giữ các sửa đổi không liên quan của người dùng.

Nếu người dùng chỉ có thư mục đã giải nén, giữ bản sao cấu trúc đó và lập danh sách
file kèm SHA256; ghi rõ không nhận ZIP gốc. Không tự tải lại, di chuyển hoặc xóa nguồn.

## Hồ sơ mỗi lượt train

- Mã lượt, model/biến thể, notebook/code/version, cấu hình, split và nguồn dữ liệu.
- Bảng các gói/phiên: nguồn, SHA256, vị trí lưu, update đã lưu, trạng thái validation,
  quan hệ resume và phạm vi kiểm tra đã thực hiện.
- Đường dẫn checkpoint đề nghị để nối và checkpoint best để inference, kèm hash/mốc.
- Kết quả đã commit theo protocol: tập ảnh, PSNR/SSIM/LPIPS nếu có, ảnh và log đối chiếu.
- File còn thiếu, kiểm tra chưa làm và bước tiếp theo. Phân biệt người dùng báo,
  metadata ghi nhận và điều assistant đã trực tiếp kiểm chứng.

Chọn checkpoint nối theo update, chuỗi resume và tính đầy đủ của state;
không chọn chỉ theo tên ZIP hay thời gian tải file. Có nhánh chạy hoặc metadata mâu thuẫn
thì giữ riêng và làm rõ trước khi khuyến nghị nối. Không dùng best inference thay last resume.
Với Lesson24, last có pending_validation vẫn có thể là mốc nối; phải ghi rõ cần hoàn tất
validation pending trước khi đi tiếp. Không dùng ảnh/metric dở làm kết quả validation hoàn chỉnh.
History của các gói nối phiên có thể lặp lại; không đếm mỗi bản sao là một lần đánh giá mới.

Kiểm hash, cấu trúc và metadata không chứng minh resume thực thi thành công.
Việc tiếp nhận không bao gồm chạy cell, model, training hoặc benchmark.

## Git và phạm vi lưu

Checkpoint, ZIP, log và ảnh nằm trong thư mục project dưới outputs, đang được .gitignore loại trừ.
Git theo dõi hồ sơ nhỏ trong docs/runs, danh mục và tài liệu trạng thái để tra được file/hash.
Không tự thêm binary lớn vào Git, push/publish hoặc xóa dữ liệu.
Git không sao lưu các file bị ignore; giữ gói tải gốc cùng bản sao trong project.

## Danh mục tiếp nhận theo quy ước mới

| Model | logical_run_id | Hồ sơ | Mốc | Xác minh |
| --- | --- | --- | --- | --- |
| MSRResNet noBN |2a65e9aa59954cc4adfb4c6f0f0973e7 |[Phiên01–04](runs/srresnet_2a65e9aa59954cc4adfb4c6f0f0973e7.md) |last1M/pending=False, best995.000 |Phiên04:32đối chiếu gói/state/CSV+21mục bổ sung đạt; recipe đã hoàn tất |
| MSRGAN noBN |d9b48f45ab3d4f64a938b5694b42e2f6 |[Hoàn tất400k, năm gói](runs/srgan_d9b48f45ab3d4f64a938b5694b42e2f6.md) |last400k/pending=False, best145k |Hai gói mới29/29mụcCPU mỗi gói đạt; nối đúng260k→336667→400k,81validation; recipe hoàn tất |
| G145k fine-tune chữ |b783cb8efe2ec13b40d37d0c |[Kết quả20k](runs/text_sr_b783cb8efe2ec13b40d37d0c.md) |best=last20k/pending=False |182fileCRC/hash,74tensorG/Adam và22.554dòngCSV đạt; textobjective giảm25,17%; naturaltexture mịn đi |
| SRGAN + OCR v2 |cd769562ded56654083a6c1b |[Kết quả và bản web thử](runs/text_sr_v2_cd769562ded56654083a6c1b.md) |last20k/pending=False, best0=G145k |60.083fileCRC,54.540dòng validation đạt; không mốc mới đủ điều kiện; thêm last20k làm lựa chọn riêng theo yêu cầu |

Ngày20/11, results.zip lấy nhầm từ Input SRResNet cũ đã được bỏ bản sao/giải nén khỏi project
theo yêu cầu, giữ nguồn Downloads. Gói đó không thuộc kết quả lượt mới trong bảng.
Artifact lịch sử tiếp tục tra ở [MODELS.md](MODELS.md).

## Output chuẩn bị dữ liệu

Output chưa có training được lưu riêng ở `outputs/datasets/<dataset>/<signature>/`,
không tạo nhầm lượt train trong `outputs/runs`. Giữ ZIP gốc đã kiểmhash trong `archives/` và `intake.json`.
Với gói chứa rất nhiều ảnh, có thể kiểmCRC/hash/header trực tiếp trongZIP và chỉ tríchmetadata/manifest/preview;
ghi rõ ảnh chưa giải nén, phạm vi decode mẫu và kiểmtra cònthiếu. Không cần tạo thêm một bản sao ảnh đã giải nén.

Đã nhận[HierTextLatin×4](runs/hiertext_latin_x4_a9921498.md) ngày11/12/2026:
47.946cặp trongZIP,47.941cặp sau loại5sample trùngHR giữa cácsplit. Reader mới phải áp dụng danh sách bỏqua.
Chưa train/fine-tune và chưa thay đổi checkpoint web.
