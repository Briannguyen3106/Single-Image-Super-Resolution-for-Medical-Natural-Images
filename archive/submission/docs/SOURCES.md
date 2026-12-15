# Nguồn tham chiếu, đóng góp và giấy phép

## Phần nhóm triển khai / thích nghi

Pipeline Kaggle chia750/50, reader/cache lossless, sampler/crop/augmentation,
điều phối phiên/resume/checkpoint, lựa chọn checkpoint và lưu provenance;
huấn luyện SRResNet từ đầu rồi fine-tune G cùng D; web FastAPI, upload/job,
tiled inference/OOM, so sánh/HR/zoom/thanh kéo và xuất PNG.
Không tuyên bố nhóm sáng tạo kiến trúc MSRResNet, VGG19 hoặc metricLPIPS.

## Thành phần tái sử dụng

| Thành phần | Nguồn / định danh |
| --- | --- |
| SRGAN, ý tưởng perceptual/adversarial SR | [Ledig et al., CVPR2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Ledig_Photo-Realistic_Single_Image_CVPR_2017_paper.html) |
| Modified SRResNet noBN / recipe tham chiếu | [BasicSR commit b638e0e](https://github.com/XPixelGroup/BasicSR/tree/b638e0e09efa150293423adab6f47a335fb8cd1a) |
| D VGGStyleDiscriminator128 | BasicSR, discriminator_commit trong [referenceGAN](../results/srgan/reference.json) |
| VGG19 pretrained ImageNet | [PyTorch weights](https://download.pytorch.org/models/vgg19-dcbb9e9d.pth), frozen features conv5_4 |
| DIV2K | [Trang dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/) |
| LPIPS Alex v0.1 | [Tác giả / implementation](https://github.com/richzhang/PerceptualSimilarity) |
| Web / tính toán | FastAPI, Uvicorn, PyTorch, Pillow, NumPy theo requirements |

Source BasicSR giữ copyright và [Apache-2.0](../source/local_sr/LICENSE.BasicSR.txt).
Nguồn/hash chi tiết: [referenceSRResNet](../results/srresnet/reference.json),
[referenceGAN](../results/srgan/reference.json),
[manifest khởi tạo](../source/training_inputs/lesson25_pretrain_manifest.json).
Không tự gán một giấy phép mới cho toàn project hoặc dataset/trọng số bên thứ ba.

## Checkpoint trong web

| G | Update | SHA256 |
| --- | ---: | --- |
| SRResNet | 995000 | `be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664` |
| SRGAN | 145000 | `3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33` |

Hai file giữ nguyên byte, không đổi weights hoặc serialize lại. Nguồn bản sao ở MANIFEST.
Trọng số G do nhóm train theo adaptation đã công bố; VGG là pretrained bên ngoài.
GFPGAN/CodeFormer đã tạm dừng và không thuộc bộ sản phẩm bàn giao này.

## Đối chiếu đề

Đề yêu cầu source code, report, slides; Track1 cần pipeline end-to-end và đánh giá thực tế.
TopicSR yêu cầu SRResNet/SRGAN ×4, perceptualVGG/adversarial, PSNR/SSIM/LPIPS.
Nhóm chọn nhánh ảnh tự nhiên DIV2K. Bộ này cung cấp source chứ không chỉ checkpoint;
report/slide và phần nghiệm thu còn thiếu được theo dõi ở [CHECKLIST](../CHECKLIST.md).
