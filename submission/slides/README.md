# Slide thuyết trình

Mở [project28_slides.pptx](project28_slides.pptx) (11 slide tiếng Anh widescreen 16:9 kèm speaker notes, đồng bộ với bản báo cáo 43 trang [report.pdf](../report/report.pdf)).

- Slide 1–4: Bài toán $\times4$ đa miền, split không rò rỉ dữ liệu (DIV2K, FFHQ128, IXI T1), kiến trúc `MSRResNet` / `MSRResNet25D` / `UNetDiscriminatorSN`, sửa lỗi `1.5 px` FFT alignment và `BF16` SSIM.
- Slide 5–6: Kết quả Natural RGB (DIV2K 100) và Controlled Face Ablation ($n=5{,}000$: `SRGAN` vs `SRResNet` vs `Control λ_hm=0` vs `SRGAN-Face`).
- Slide 7–9: Kết quả IXI T1 Brain MRI 7-comparator (gồm baseline 2D 1-slice vs 2.5D 3-slice, `60/60` bệnh nhân), đối chiếu đa bệnh viện (`Guy's 1.5T`, `HH 3T`, `IOP 1.5T`), và đường cong hội tụ / ablation Stage II.
- Slide 10–11: Benchmark RTX 2050 & RTX 4090 (30× repeats, kiểm chứng float32 tiled-vs-full) và hướng dẫn demo Web 2-tab (`Natural RGB` | `Brain MRI 2.5D`).

Để tái tạo lại file `.pptx` từ số liệu JSON/hình ảnh:
```bash
node submission/slides/make_slides.mjs /tmp/pptx_tool/node_modules/pptxgenjs/dist/pptxgen.cjs.js submission/slides
```
