# Nguồn và đóng góp

## 1. Thành phần tham chiếu

| Thành phần | Nguồn |
| --- | --- |
|SRGAN, perceptual và adversarial SR |[Ledig et al., CVPR2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Ledig_Photo-Realistic_Single_Image_CVPR_2017_paper.html) |
|Modified SRResNet noBN, D và recipe |[BasicSR b638e0e](https://github.com/XPixelGroup/BasicSR/tree/b638e0e09efa150293423adab6f47a335fb8cd1a) |
|VGG19 pretrained ImageNet |[PyTorch weights](https://download.pytorch.org/models/vgg19-dcbb9e9d.pth) |
|DIV2K |[Trang dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/) |
|LPIPS Alex v0.1 |[PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) |

Source BasicSR giữ [giấy phép Apache-2.0](../source/local_sr/LICENSE.BasicSR.txt).
[Reference SRResNet](../results/srresnet/reference.json), [reference SRGAN](../results/srgan/reference.json)
và [manifest khởi tạo](../source/training_inputs/lesson25_pretrain_manifest.json) ghi phiên bản và hash.

## 2. Phần nhóm thực hiện

- Pipeline dữ liệu, chia750/50, paired crop, augmentation và cache lossless.
- Huấn luyện SRResNet từ đầu, tiếp tục G cùng D bằng perceptual/adversarial loss.
- Quản lý phiên Kaggle, resume, checkpoint và chọn model theo metric.
- Web FastAPI, upload/job, tiled inference, so sánh, zoom và tải PNG.
- Đánh giá PSNR/SSIM/LPIPS, latency và memory cùng mã chạy tự động.

## 3. Trọng số sử dụng

| Mô hình | Update | SHA256 |
| --- | ---: | --- |
|SRResNet |995000 |`be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664` |
|SRGAN |145000 |`3f3902404cb7a3667b046097901f7de8de1d371f877a7cc67f5151e971229d33` |

G do nhóm huấn luyện; VGG sử dụng trọng số pretrained. [MANIFEST](../MANIFEST.json) ghi nguồn của từng file.
