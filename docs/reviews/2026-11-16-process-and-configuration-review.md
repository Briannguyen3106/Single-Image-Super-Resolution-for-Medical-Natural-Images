# Rà soát quy trình chọn cấu hình và phát triển hệ thống SR ×4

Ngày: 16/11/2026. Người rà soát: assistant trong vai trò phụ trách kỹ thuật và hướng dẫn.
Trạng thái: báo cáo chẩn đoán để cùng người dùng xem xét; các đề xuất chưa được phê duyệt thành kế hoạch mới.

Bổ sung sau khi nhận PDF chính thức cùng ngày: [PROJECT_REQUIREMENTS.md](../PROJECT_REQUIREMENTS.md).
Báo cáo gốc dưới đây dựa trên bằng chứng lúc rà soát; K1–K7 là tiêu chí nhóm.
Nguồn PDF hiện xác nhận Application Track/Topic28, nhưng không bắt ablation, cải tiến hoặc ngưỡng epoch/update.

## 1. Kết luận chính

**Vấn đề cốt lõi là thiếu một quy trình ra quyết định xuyên suốt từ mục tiêu → cấu hình có căn cứ → kiểm chứng → ngân sách → đánh giá → quyết định chuyển bước.**
Project có nền tảng triển khai, nhiều kết quả thật và nhiều kiểm tra kỹ. Tuy nhiên, chất lượng quản lý từng lượt chạy tốt hơn chất lượng lựa chọn hướng đi giữa các lượt. Ta thường biết checkpoint có đúng không, loss có gradient không và resume có an toàn không, nhưng chưa có câu trả lời ổn định cho: vì sao cấu hình này đáng chạy tiếp, cần kết quả nào để chấp nhận, và khi nào dừng để làm ứng dụng.

Không đủ bằng chứng để nói mọi cấu hình đều chọn ngẫu nhiên. Kiến trúc SRResNet có nền từ paper; hệ số GAN cũ có tiền lệ; việc sửa mode có chẩn đoán thực thi; calibration pixel và đối chứng A/B có thiết kế rõ. Vấn đề là các căn cứ cục bộ chưa tạo thành một cấu hình nền và quy trình lựa chọn thống nhất. Những lời cảnh báo đúng đã xuất hiện trong audit cũ nhưng chưa trở thành điều kiện bắt buộc trước khi chạy dài. [S02, S04–S11]

**Nguyên nhân kỹ thuật duy nhất của sọc hiện tại chưa được xác định.** Lỗi mode ở lesson14 đã có bằng chứng và đã được sửa ở lesson16; sửa đó chưa giải quyết toàn bộ chất lượng. Không được quy sọc hiện tại chắc chắn cho BN, PixelShuffle, thiếu epoch, batch32 hoặc một hệ số loss. [S05–S07, S13]

**Cần rà lại kế hoạch ở cấp lựa chọn giải pháp và điều kiện chuyển bước.** Chưa có cơ sở yêu cầu bỏ checkpoint, train lại từ đầu, kéo dài training hoặc chuyển ngay sang BasicSR. Chọn ngay một hướng như vậy sẽ lặp lại chính vấn đề đang được rà soát.

## 2. Phạm vi và mức độ bằng chứng

Đã đọc AGENTS.md, PROGRESS.md, plainning.md, TEACHING_GUIDE.md; các tài liệu lịch sử, model, quyết định; notebook các giai đoạn dữ liệu, SRResNet và SRGAN; config/history SRResNet; thiết kế/calibration A/B; audit kết quả các run; báo cáo pipeline và nguồn checkpoint tham chiếu. Danh mục nguồn ở mục 12.

Trong lượt rà soát này chỉ đọc file, phân tích mã tĩnh và tổng hợp số từ log đã lưu. Không thực thi cell notebook, khởi tạo/nạp model, forward/backward, training hoặc benchmark. Những phép đo gradient/parity được nhắc tới là kết quả của các audit cũ, không phải phép đo mới.

Phân biệt ba mức:

- **Quan sát:** có trong code, config, history hoặc audit đã lưu; ghi rõ nguồn.
- **Nhận định:** diễn giải từ nhiều bằng chứng, có giới hạn.
- **Đề xuất:** việc nên thống nhất tiếp; chưa phải hành động đã được cho phép.

Không có toàn bộ hội thoại gốc để phục dựng mọi lý do/đồng thuận trong quá khứ. Bản lưu tài liệu ngày16/11 đã chứa các cập nhật hồi cứu; không dùng nó để khẳng định tất cả quy tắc hiện nay đã có từ đầu. “Chưa tìm thấy căn cứ được ghi” không đồng nghĩa “chưa từng có lý do”. Báo cáo không chứng nhận toàn bộ code không có lỗi, cũng không kiểm lại tensor checkpoint trong lượt này.

## 3. Mục tiêu sản phẩm và phần đã có

Mục tiêu hiện hành là ứng dụng nhận ảnh RGB, chọn Bicubic/SRResNet/SRGAN, upscale ×4, xem so sánh/thời gian và tải ảnh. Thực nghiệm hỗ trợ lựa chọn giải pháp và giải thích chất lượng. Benchmark100 và tái lập đầy đủ recipe là phần mở rộng theo kế hoạch hiện hành, không tự động là điều kiện để làm ứng dụng. [S01]

| Thành phần | Bằng chứng đã có | Khoảng trống còn lại |
| --- | --- | --- |
| Dữ liệu/đánh giá | Cặp DIV2K, manifest750/50; Bicubic, PSNR/SSIM/LPIPS; kiểm tra màu, kích thước, backend và inference | Đóng protocol và bộ ví dụ cho quyết định chất lượng cuối |
| SRResNet | Lịch sử800 epoch, best792; cải thiện trung bình ba metric so Bicubic | Chưa có lập luận đầy đủ để gọi cấu hình này tối ưu hoặc đã hội tụ |
| SRGAN | Các lượt có checkpoint/log; sửa mode; calibration; A/B; B833 | Sọc/vân giả ở ảnh đã xem, chưa chốt model và mức chấp nhận |
| Vận hành thí nghiệm | Hash, resume, best/last, RNG, validation pending, audit trace | Chi phí vận hành lớn; quyết định giữa các lượt còn thiếu tiêu chuẩn ổn định |
| Sản phẩm | Có thành phần inference và notebook preview | K1/K2/K5/K6/K7 chưa có bằng chứng ứng dụng hoàn chỉnh |

Các kết quả trên vẫn có giá trị. “K1–K7 chưa đạt” không có nghĩa project chưa làm được gì. [S01, S03, S12, S14]

## 4. SRResNet: đã chọn cái gì, dựa trên đâu?

### 4.1. Phần có nền tảng

Lesson04 ghi rõ kiến trúc theo paper SRGAN: 64 kênh,16 residual block, Conv9 đầu/cuối, BN/PReLU; đồng thời công bố các lựa chọn riêng như PReLU theo kênh, khởi tạo PyTorch, đầu ra tuyến tính và HR[0,1]. Đây là triển khai theo kiến trúc paper có điều chỉnh, không phải sao chép nguyên toàn bộ recipe. [S02]

Các bước overfit một patch, mở sang nhiều ảnh, kiểm tra crop ghép cặp, full-image validation và chuyển môi trường đều có vai trò hợp lý. Adam1e-4 được giới thiệu ban đầu là điểm xuất phát debug, chưa phải kết quả tuning. LR24/HR96 và batch nhỏ đi vào pipeline học trước khi lượt dài được hình thành. [S02]

### 4.2. Điểm đứt khi chuyển sang lượt dài

Lịch sử ghi batch4 được tiếp tục theo nhiều mốc đến100 epoch. Sau đó có lựa chọn train mới batch16/400; bản người dùng sửa thành batch32/800 được giữ lại. Lesson09 hiện ghi rõ 24update/epoch ×800=19.200update, gần batch4×100=18.800update nhưng xử lý số crop lớn hơn, không tương đương ngân sách dữ liệu/tính toán. [S03, S04]

Việc người dùng chọn con số không thay cho trách nhiệm kỹ thuật của assistant: cần giải thích batch ảnh hưởng gì, tại sao chọn mốc dài này, mục đích là baseline hay tuning, và kiểm tra kết quả ở đâu trước khi tiêu thêm ngân sách.

| Lựa chọn | Căn cứ quan sát được | Điều chưa được thiết lập đầy đủ |
| --- | --- | --- |
| Kiến trúc64/16 có BN | Paper và notebook giải thích cấu trúc | Mức điều chỉnh so với recipe train hoàn chỉnh |
| LR24/HR96 | Pipeline bài học và paired crop đã kiểm tra | Lý do giữ crop này cho baseline dài, đánh đổi với tài nguyên/chất lượng |
| Adam1e-4, MSE | Điểm bắt đầu có tiền lệ, objective reconstruction rõ | Quy tắc chọn/điều chỉnh LR và lịch học cho ngân sách cụ thể |
| Batch32,800 epoch | Có lựa chọn người dùng và quy đổi update trong notebook | Chưa thấy bảng lựa chọn ngân sách và tiêu chí chuyển từ thử ngắn sang chạy dài |
| Best theo PSNR nội bộ | Được ghi rõ trong config | Tiêu chí dừng baseline để chuyển sang GAN/ứng dụng, khác tiêu chí chọn best |

Lesson09 hiện không có scheduler trong code. Điều này mô tả lượt chạy, không tự chứng minh đây là lỗi hoặc thêm scheduler chắc chắn tốt hơn. [S03]

### 4.3. Kết quả thật và giới hạn diễn giải

Đọc lại history xác nhận đủ epoch1–800 và best mean PSNR ở792. Các mốc dưới đây là **best PSNR tích lũy tới mốc**, không phải PSNR riêng epoch cuối mốc:

| Đến epoch | Update tích lũy | Best PSNR dB |
| --- | ---: | ---: |
| 100 | 2.400 | 26,2843 |
| 200 | 4.800 | 26,7225 |
| 400 | 9.600 | 27,2343 |
| 600 | 14.400 | 27,4591 |
| 800 | 19.200 | 27,5963 ở792 |

Đây là lượt batch32; không ghép với bảng batch4/100epoch trong lịch sử như cùng một đường học. Best vẫn cải thiện về cuối, nên không đủ bằng chứng khẳng định đã bão hòa/hội tụ. Ngược lại, kết quả tốt hơn Bicubic cũng không chứng minh800 là ngân sách tối ưu. [S03]

Tổng các trường train_seconds và validation_seconds của800 dòng lần lượt khoảng **17,11 giờ và22,07 giờ**, tổng39,18giờ. Đây là thời gian thành phần được log, không phải thời gian lịch toàn dự án hoặc phép đo benchmark mới; không bao gồm đầy đủ setup, gián đoạn, xuất/nhập file. Validation chiếm khoảng56,3% tổng hai trường. Điều này cho thấy thiết kế tần suất đánh giá cần thuộc kế hoạch ngân sách ngay từ đầu. Không suy ra cứ giảm validation là quyết định đúng; vẫn cần bảo toàn độ tin cậy của việc chọn model.

**Kết luận SRResNet:** có baseline hữu ích, có nền kiến trúc và kết quả thật; thiếu hồ sơ quyết định biến cấu hình học ban đầu thành cấu hình chạy dài và điều kiện chấp nhận baseline. Chưa cần tự động làm lại lượt800.

## 5. SRGAN: chuỗi quyết định và những gì mỗi bước trả lời

| Giai đoạn | Câu hỏi/thay đổi thực tế | Kết quả được hỗ trợ | Điều chưa được trả lời |
| --- | --- | --- | --- |
| Lesson14/run63 | Từ last800, VGG sau ReLU MSE+0,001GAN; dùng mode G/D khác nhau giữa hai pha | Có suy giảm fidelity; chẩn đoán đo được D.train/eval chấm khác mạnh trên cùng input | Không thể quy toàn bộ sọc hoặc suy giảm cho một lỗi duy nhất |
| Lesson16/run178 | Sửa mode/loop theo nguồn, giữ nhiều thành phần cũ để hạn chế đổi đồng thời | Best148 tốt LPIPS hơn nguồn nhưng vẫn mất fidelity; sửa mode chưa đủ | Chưa có objective đáp ứng cả chi tiết và bảo toàn ảnh |
| Pilot17 | Thêm pixel anchor, lambda≈10 theo gradient khởi đầu | Hạn chế sụt fidelity sớm so đối chứng lịch sử; chưa vượt nguồn | Khác môi trường đối chứng,5epoch; không chứng minh lambda tối ưu |
| Lesson18/run101 | Bộ loss BasicSR0,01/1/0,005, đổi VGG/pretrain/Adam/schedule trên G có BN/D96 | Best71 giảm LPIPS nhưng mất PSNR/SSIM; pixel gradient rất yếu trong probe được đo | Không tái lập trọn pipeline BasicSR, không có bảo đảm hệ số chuyển nguyên sẽ phù hợp |
| Lesson19 | Pixel lambda54,1989 từ3batch training; A pixel+VGG, B thêm GAN; cùng trace | Thiết kế rõ; cùng240update, GAN chưa có lợi ích bổ sung rõ ở mốc10 | Một seed/pilot ngắn không quyết định dài hạn |
| Lesson20 | Giữ cấu hình và kéo A/B đến30,720update | B30 có LPIPS tốt hơn A30 trong cặp chạy; cả hai vẫn có hạn chế ảnh | Không chứng minh toàn bộ cải thiện đến B833 là nhờ GAN |
| Lesson21 | Chỉ B tiếp tục đến833/19.992update; mốc20k được tham khảo từ paper | B833 best LPIPS trong các mốc đã đo của lượt; B260 là điểm đánh đổi khác | Không có A dài hạn; chưa tái lập recipe;20k không phải ngưỡng chất lượng được xác lập |
| Lesson22/23 | Đề xuất probe/nội suy và checkpoint công khai | Có notebook soạn; BasicSR400k có nguồn/log và đối chiếu tĩnh | Chưa có kết quả mới; chưa được chọn làm bước tiếp sau yêu cầu rà lại quy trình |

Nguồn: notebook tương ứng, [S05–S15]. Không coi mọi bảng loss/ảnh cũ là đã được thực thi lại trong audit này.

### 5.1. Ba chi tiết giải thích vì sao có cảm giác rối

**Đổi câu hỏi nhưng chưa đóng câu hỏi cũ.** Ta lần lượt làm sửa lỗi mode, cân bằng loss, áp dụng loss tham chiếu, kiểm tra GAN qua A/B, rồi tăng ngân sách. Mỗi việc có thể hợp lý, nhưng “đã sửa lỗi”, “đối chứng có lợi”, “đủ chất lượng để dùng” là ba kết luận khác nhau. Chưa có hồ sơ quyết định nối chúng trước mỗi bước dài.

**Mượn một phần recipe rồi kỳ vọng chất lượng của toàn recipe.** Lesson18 ghi rõ chỉ áp dụng loss/optimizer/loop lên G hiện có, không phải reproduction đầy đủ. Đây không tự nó là sai; tận dụng G đã train là lựa chọn có thể hợp lý. Nhưng cần giữ giả thuyết chuyển giao đó ở trạng thái cần kiểm chứng, thay vì xem sự có mặt của nguồn BasicSR là bảo đảm chất lượng. Đổi G, pretrain, crop, augmentation, EMA và budget sẽ thay điều kiện áp dụng. [S07, S08, S13]

**Thước đo và mốc chạy bị dùng gần như tiêu chí hoàn thành.** Best LPIPS giúp chọn theo một chỉ số; mốc20k giúp kiểm tra tiến độ. Chúng chưa thay thế được quyết định ảnh nào được chấp nhận, lỗi nào buộc loại, và ngân sách nào đủ cho sản phẩm. B833 có PSNR26,5576 và LPIPS0,21645; B260 có PSNR27,1055 và LPIPS0,22055. Sự đánh đổi này không tự chọn được model cuối. [S12, S14]

### 5.2. Lambda54,1989 có phải chọn ngẫu nhiên?

Không. File calibration ghi3batch training32, seed4242, median tỷ lệ norm gradient VGG/pixel trên toàn G tại best792; không dùng validation, không optimizer update và đã phục hồi state. Đó là heuristic có phép đo, có thể truy xuất. [S09]

Tuy nhiên, cân bằng norm ban đầu không chứng minh cân bằng tác dụng qua Adam, qua toàn lịch học hoặc chất lượng tối ưu. Từ0,01 lên54,1989 là thay đổi lớn và kết quả chạy thuộc cấu hình riêng của project. Cần gọi đúng là **heuristic khởi đầu đã kiểm thử**, không phải “hệ số chuẩn BasicSR” hoặc lời giải tổng quát cho sọc.

### 5.3. Ngân sách epoch và lịch học đang lệch cấp mô tả

SRResNet800 có19.200update; SRGAN833 có19.992update/mạng. Bởi mỗi epoch chỉ lấy một crop/ảnh, con số epoch cao không tự nói được lượng tối ưu hóa đủ hay thiếu. Batch/crop/sampling khác thì cùng update cũng chưa là cùng ngân sách.

Lịch GAN hiện có milestone đầu50.000update; ở833 vẫn1e-4 vì mới19.992update. Scheduler không hỏng; phần giảm LR chưa có tác dụng trong ngân sách đã chạy. Phải thiết kế lịch và ngân sách cùng nhau hoặc chủ động giải thích vì sao chấp nhận dùng đoạn LR cố định. Không lấy chênh lệch với400k của nguồn làm lý do mặc định để train thêm. [S08, S12, S13]

## 6. Những gì đã xác nhận và những gì chưa được phép kết luận

| Nhận định | Mức bằng chứng hiện tại |
| --- | --- |
| Lesson14 có vấn đề tín hiệu giữa D.train/D.eval | Đã đo trên cùng input ở audit cũ; là vấn đề triển khai cụ thể |
| Các run sau vẫn bị đúng lỗi mode cũ | Không được hỗ trợ; lesson16 trở đi đổi policy |
| Pixel anchor mạnh hơn giữ fidelity sớm tốt hơn trong các phép so đã có | Có hỗ trợ, với giới hạn đối chứng và giai đoạn |
| GAN có lợi ích LPIPS bổ sung ở30epoch | Có hỗ trợ từ một cặp A/B cùng trace, không phải kết luận nhiều seed |
| Toàn bộ lợi ích B260/B833 do adversarial | Chưa có A dài hạn để kết luận |
| Sọc hiện tại chắc chắn do BN/PixelShuffle/lambda/batch | Chưa xác định bằng phép tách nguyên nhân phù hợp |
| Checkpoint/CSV/tensor/tiling đã PASS nên recipe cho ảnh tốt | Suy luận không hợp lệ; các kiểm tra chỉ chứng minh phạm vi tương ứng |
| SRResNet800 hoặc SRGAN833 chứng minh đã đủ/thiếu training | Không suy ra chỉ từ epoch hoặc so mốc nguồn |
| Chạy checkpoint công khai chắc chắn hết sọc | Chưa có bằng chứng chất lượng trong project |

Không cần một nghiên cứu tìm nguyên nhân duy nhất của mọi artifact mới có thể làm ứng dụng. Nhưng phải biết rõ điều chưa hiểu, kiểm tra hành vi trong phạm vi hỗ trợ và đưa ra quyết định chấp nhận có căn cứ. [S01, S05–S15]

## 7. Chẩn đoán nguyên nhân ở cấp quy trình

| Tầng vấn đề | Biểu hiện trong bằng chứng | Hệ quả |
| --- | --- | --- |
| Cấu hình nền chưa đóng đầy đủ | Kiến trúc có nguồn nhưng recipe dài hạn được bổ sung qua nhiều bài; nhiều adaptation tham chiếu | Khó phân biệt thiếu tối ưu hóa, objective không phù hợp và sai khác pipeline |
| Thiếu điều kiện chuyển bước | Audit cũ đã cảnh báo cần đối chiếu recipe/ảnh; chưa có cơ chế buộc đóng trước lượt dài | Dễ tiếp tục bằng thử nghiệm kế tiếp thay vì quyết định rõ |
| Tiêu chí chất lượng chưa vận hành được | Có PSNR/LPIPS và crop lỗi, nhưng mức chấp nhận chưa chốt | Best metric không khép được việc chọn model |
| Ngân sách chưa gắn lịch/câu hỏi | Epoch cao, lịch giảm LR ngoài phạm vi; validation tốn nhiều giờ | Khó biết thêm chi phí sẽ giải quyết khoảng trống nào |
| Vai trò của bài học và cấu hình sản phẩm bị nối mặc định | Cấu hình debug đi vào baseline; notebook kế tiếp trở thành đơn vị tiến độ | Nhiều artifact nhưng chưa có đường inference/giao diện đã nghiệm thu |
| Quyền quyết định bước mới chưa được giữ đúng | Assistant tự tạo Lesson23 từ việc “tiếp tục” trước khi thống nhất | Người dùng mất quyền chọn hướng, tăng cảm giác bị kéo theo thí nghiệm |

Nhận định tổng hợp: **ta đang làm tốt việc bảo vệ tính đúng và khả năng tiếp tục của từng run, nhưng chưa quản lý tốt giá trị quyết định của run đó đối với bước tiếp và sản phẩm.** Đây là nguyên nhân cốt lõi của việc rối luồng. Sọc là vấn đề chất lượng có thật ở một số ảnh; sửa được quy trình sẽ giúp chọn cách xử lý sọc có lý do, nhưng bản báo cáo này chưa tự giải quyết nguyên nhân số học của sọc.

## 8. Trách nhiệm giám sát kỹ thuật của assistant

Assistant phải chịu trách nhiệm giải thích và giữ liên kết giữa các lựa chọn, kể cả khi người dùng trực tiếp sửa batch hoặc số epoch. Không được viện lựa chọn của người học để coi việc biện minh kỹ thuật đã hoàn tất.

Các thiếu sót cần nhận rõ:

- Chưa biến cấu hình bài học thành cấu hình baseline có hồ sơ lựa chọn trước khi mở ngân sách lớn.
- Có lúc dùng nguồn tham chiếu, PASS kỹ thuật hoặc LPIPS cải thiện để tiến quá gần kết luận về chất lượng; các audit sau đã phải giới hạn lại.
- Chưa duy trì nhất quán bộ tiêu chí ảnh, điều kiện dừng và quyết định chọn giải pháp giữa các vòng.
- Từng đề xuất chốt B260 quá sớm từ mốc20k/một crop TensorLayer; đề xuất đã rút lại. [S13]
- Tự soạn Lesson23 trước khi xin ý kiến về hướng mới. Trong hội thoại hiện tại người dùng đã yêu cầu hỏi trước; Lesson22/23 không được xem là bước tiếp đã duyệt.

Đề xuất quy tắc cộng tác từ đây: assistant trình bày câu hỏi, bằng chứng, lựa chọn, chi phí và điểm dừng; người dùng đồng ý hướng rồi mới soạn notebook hoặc mở thử nghiệm. Người dùng tự chạy theo quy tắc hiện hành, trừ khi yêu cầu thực thi rõ. Báo cáo này được người dùng yêu cầu; không phải giấy phép để thực hiện các đề xuất bên dưới.

## 9. Những gì giữ lại và những gì cần xem xét lại

**Giữ lại:** dataset/manifest, pipeline đã kiểm tra, Bicubic, best792, các checkpoint GAN, lịch sử và A/B; sử dụng chúng như bằng chứng đúng phạm vi. Không xóa hay sửa output gốc.

**Xem xét lại:** căn cứ cấu hình baseline; điều kiện giữ/đổi model; lịch–budget; quy tắc chọn checkpoint có thêm chất lượng ảnh; phân định tự train để học/phân tích với model phù hợp tích hợp.

**Chưa quyết định:** giữ B260/B833 làm bản cuối, chạy Lesson22/23, train lại SRResNet, train thêm GAN, chọn BasicSR làm pipeline cuối, sửa phạm vi sản phẩm hoặc tiêu chí K1–K7.

## 10. Đề xuất luồng quyết định mới để thảo luận

Đây là cấu trúc đề xuất, chưa sửa plainning.md thành kế hoạch đã chốt.

| Bước | Đầu ra phải có | Điều kiện chuyển bước |
| --- | --- | --- |
| 1. Chốt mục đích hiện tại | Mục tiêu ×4 Bicubic, yêu cầu sản phẩm, vai trò của tự train/tái sử dụng, ngân sách còn lại | Người dùng đồng ý phạm vi và ưu tiên |
| 2. Hoàn thiện hồ sơ baseline | Một trang cấu hình SRResNet và SRGAN: nguồn/version, data, model, loss, pretrain, lịch, budget, khác biệt có lý do | Mỗi lựa chọn được gắn căn cứ hoặc ghi là giả định cần kiểm |
| 3. Định nghĩa quyết định chất lượng | Bộ ảnh/vùng, quy ước so, lỗi cần tránh, lợi ích cần thấy; metric hỗ trợ | Có cách chọn hoặc loại ứng viên, người dùng đồng ý mức chấp nhận |
| 4. Chọn hành động nhỏ nhất | Một trong: dùng bằng chứng sẵn có; xem ứng viên công khai; probe giả thuyết; lượt train hữu hạn nếu cần | Câu hỏi cụ thể, chi phí, đầu ra và cách kết quả sẽ thay đổi quyết định |
| 5. Đọc kết quả rồi đóng lựa chọn | Kết quả, giới hạn, quyết định giữ/loại/điều chỉnh có lý do | Không tự nối một lượt khác chỉ vì chưa hài lòng |
| 6. Tích hợp và nghiệm thu | Inference/giao diện, phạm vi input/thiết bị, thời gian, xử lý lỗi, hướng dẫn và demo | Bằng chứng K1–K7 theo kế hoạch đã thống nhất |

Không nhất thiết chạy hết một lượt mới ở bước4. Nếu bằng chứng hiện tại đã đủ cho một quyết định, dùng nó. Một bản thử giao diện cũng có thể hỗ trợ xem ảnh sau khi được đồng ý; không cần đợi tối ưu SRGAN vô hạn mới được thiết kế sản phẩm. Tuy nhiên không đánh dấu model cuối/K4 đạt chỉ vì giao diện chạy được.

### Hồ sơ bắt buộc trước một lượt train mới — đề xuất

1. **Quyết định cần đưa ra:** kết quả sẽ khiến ta chọn/loại/giữ điều gì?
2. **Cấu hình nền và nguồn:** đủ data→model→loss→optimizer/lịch→đánh giá, định danh pretrain.
3. **Thay đổi:** đổi yếu tố nào, vì sao; phần nào không kiểm soát được?
4. **Ngân sách:** update, batch, crop, thời gian và validation; phân biệt cap phiên với kết thúc thí nghiệm.
5. **Tiêu chí đọc và dừng:** ảnh/metric nào, cải thiện có ích là gì, khi nào dừng dù còn quota?
6. **Phê duyệt hướng:** người dùng đồng ý trước soạn/chạy; không tự mở sweep để “tìm cấu hình tốt”.

Không bắt buộc tối ưu hyperparameter toàn diện hoặc nhiều seed cho mọi quyết định sản phẩm. Mức kiểm chứng cần tương xứng với tuyên bố: chọn cấu hình xuất phát có nguồn khác với khẳng định cấu hình tốt nhất; dùng được khác với tái lập paper.

## 11. Những câu hỏi thực sự còn mở

1. Trong ngân sách còn lại, mục đích nào cần ưu tiên: giải thích/chứng minh cấu hình tự train hay chọn giải pháp SRGAN đáp ứng sản phẩm? Hai mục đích có thể cùng tồn tại nhưng cần phân bổ rõ.
2. Best792 đã đủ vai trò baseline fidelity của project chưa, xét chất lượng và phạm vi ứng dụng đã đồng ý? Không cần chứng minh tối ưu toàn cục mới có thể chấp nhận.
3. SRGAN phải cải thiện điều gì và chấp nhận mất bao nhiêu fidelity/artifact trên các ảnh cụ thể? Chưa có ngưỡng đã thống nhất.
4. Một phép kiểm mới có khả năng thay đổi lựa chọn nào? Nếu không trả lời được, chưa nên mở phép kiểm đó.
5. Phần cứng, kích thước ảnh, thời gian và ngân sách thời gian còn lại là bao nhiêu? Chưa ghi đủ để chọn mức thực nghiệm hợp lý.

Ưu tiên đề xuất là cùng người dùng thống nhất câu trả lời và hồ sơ quyết định, rồi mới chỉnh kế hoạch hoặc soạn notebook tiếp theo. Báo cáo không kết luận cần train thêm.

## 12. Danh mục bằng chứng

Các mã S được dùng xuyên báo cáo; liên kết tính từ thư mục báo cáo này.

| Mã | Nguồn và vai trò |
| --- | --- |
| S01 | [AGENTS](../../AGENTS.md), [PROGRESS](../../PROGRESS.md), [kế hoạch hiện hành](../../plainning.md), [vai trò/cách cộng tác](../../TEACHING_GUIDE.md), [MODELS](../MODELS.md), [quyết định engineering](../decisions/2026-11-16-engineering.md) |
| S02 | [Lesson03 dữ liệu](../../lesson_03_multi_image_training.ipynb), [Lesson04 kiến trúc](../../lesson_04_srresnet_architecture.ipynb), [Lesson05 nhiều ảnh](../../lesson_05_srresnet_multi_image.ipynb) |
| S03 | [Lesson09](../../lesson_09_srresnet_kaggle_batch32.ipynb), [config SRResNet](../../outputs/kaggle_transfer/batch32_recovery/config.json), [history800](../../outputs/kaggle_transfer/batch32_recovery/history.json) |
| S04 | [Nhật ký trước tổ chức lại](../history/2026-11-16-before-reorganization/PROGRESS.before.md), các mục batch4/100, lựa chọn batch16/400 và cập nhật batch32/800 |
| S05 | [Lesson14](../../lesson_14_srgan_kaggle_batch32.ipynb), [audit run63](../../outputs/code_audit/srgan_run63_findings.md), [chẩn đoán thực thi](../../outputs/code_audit/srgan_run63_diagnosis_confirmed.md) |
| S06 | [Lesson16](../../lesson_16_srgan_kaggle_batch32_bnfix.ipynb), [chẩn đoán run178](../../outputs/code_audit/srgan_run178_diagnosis.md) |
| S07 | [Kết quả pilot17](../../outputs/code_audit/lesson17_local_results.md), [nguồn loss đã rà](../../outputs/code_audit/srgan_published_loss_recipes_20261031.md) |
| S08 | [Lesson18](../../lesson_18_srgan_basicsr_loss_best_b32.ipynb), [chẩn đoán run101](../../outputs/code_audit/srgan_run101_diagnosis.md), [manifest nguồn BasicSR](../../outputs/code_audit/lesson18_reference/reference.json) |
| S09 | [Thiết kế A/B19](../../outputs/code_audit/lesson19_experiment_design.md), [calibration](../../outputs/code_audit/lesson19_pixel_calibration.json) |
| S10 | [Kết quả A/B19](../../outputs/code_audit/lesson19_result_diagnosis.md) |
| S11 | [Kết quả A/B20](../../outputs/code_audit/lesson20_result_diagnosis.md) |
| S12 | [Lesson21](../../lesson_21_srgan_B_continue_20k_kaggle_b32.ipynb), [audit833](../../outputs/code_audit/lesson21_e0833_result_audit.json) |
| S13 | [Đối chiếu pipeline11/11](../../outputs/code_audit/srgan_pipeline_review_20261111.md), [đối chiếu30/10](../../outputs/code_audit/srgan_reference_comparison_20261030.md) |
| S14 | [Rà phạm vi16/11](../../outputs/code_audit/project_scope_review_20261116.md) — đọc cùng kế hoạch hiện hành vì phần final100 đã chuyển thành mở rộng |
| S15 | [Lesson22](../../lesson_22_srgan_artifact_probe_local.ipynb), [Lesson23](../../lesson_23_basicsr_msrgan_checkpoint_preview.ipynb), [audit checkpoint BasicSR400k](../references/basicsr_msrgan_400k_audit.md) |

Metadata tái kiểm: [review_evidence_20261116.json](review_evidence_20261116.json) chứa SHA256 các nguồn chính và số tổng hợp từ history đã đọc. Hash định danh trạng thái file tại thời điểm rà, không chứng minh mọi nội dung trong nguồn đều đúng.
