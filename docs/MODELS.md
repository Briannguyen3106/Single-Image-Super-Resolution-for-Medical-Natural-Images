# Models & Provenance

| Method | Checkpoint | Architecture | Primary Role |
| --- | --- | --- | --- |
| **SRResNet** | `models/srresnet_best995k.pt` | Modified SRResNet noBN (16/64, 3→3ch, 1.52M) | Natural-image L1 reconstruction baseline & SRGAN init |
| **SRGAN** | `models/srgan_best145k.pt` | Same G + `VGGStyleDiscriminator128` | Natural-image perceptual/adversarial baseline |
| **SRGAN-Face** | `models/srgan_face50k.pt` | Same G (50k face-adapted fine-tune) | Default local web checkpoint prioritizing facial geometry |
| **SRResNet-MRI** | `models/srresnet_mri_2d.pt` | `MSRResNetMRI` (16/64, 1→1ch, 1.52M) | IXI T1 Brain MRI single-slice model; default MRI web model (`Charbonnier + FFT + SSIM`, step 60k) |
| **SRGAN-MRI** | `models/srgan_mri_2d.pt` | `MSRResNetMRI` + `UNetDiscriminatorSN` (training only) | IXI T1 Brain MRI single-slice perceptual/adversarial model (`ShallowVGG19 + UNetSN`, Stage II from SRResNet-MRI 2D) |
| **Bicubic** | Analytical | Pillow `BICUBIC` ×4 | Classical interpolation reference |

Packaged checkpoint metadata is recorded in [models/manifest.json](../models/manifest.json).
For evaluation protocols and benchmark results, see [EVALUATION.md](EVALUATION.md) and [submission/report/report.pdf](../submission/report/report.pdf).
