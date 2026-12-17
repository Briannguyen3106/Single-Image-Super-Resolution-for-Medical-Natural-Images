# Models & Provenance

| Method | Checkpoint | Architecture | Primary Role |
| --- | --- | --- | --- |
| **SRResNet** | `models/srresnet_best995k.pt` | Modified SRResNet noBN (16/64, 3→3ch, 1.52M) | Natural-image L1 reconstruction baseline & SRGAN init |
| **SRGAN** | `models/srgan_best145k.pt` | Same G + `VGGStyleDiscriminator128` | Natural-image perceptual/adversarial baseline |
| **SRGAN-Face** | `models/srgan_face50k.pt` | Same G (50k face-adapted fine-tune) | Default local web checkpoint prioritizing facial geometry |
| **SRResNet-MRI (2D)** | `models/srresnet_mri_2d.pt` | `MSRResNet25D` (16/64, 1→1ch, 1.52M) | IXI T1 Brain MRI single-slice model; deployed default for single-slice web uploads (`Charbonnier + FFT + SSIM`, step 60k) |
| **SRResNet-MRI (2.5D)** | `models/srresnet_mri_25d.pt` | `MSRResNet25D` (16/64, 3→1ch, 1.52M) | IXI T1 Brain MRI reconstruction baseline for three adjacent LR slices (`Charbonnier + FFT + SSIM`, step 60k) |
| **SRGAN-MRI (2.5D)** | `models/srgan_mri_25d.pt` | `MSRResNet25D` + `UNetDiscriminatorSN(1ch)` | IXI T1 Brain MRI perceptual/adversarial model (`ShallowVGG19 + UNetSN`, step 20k) |
| **Bicubic** | Analytical | Pillow `BICUBIC` ×4 | Classical interpolation reference |

Packaged checkpoint metadata is recorded in [models/manifest.json](../models/manifest.json).
For evaluation protocols and benchmark results, see [EVALUATION.md](EVALUATION.md) and [submission/report/report.pdf](../submission/report/report.pdf).
