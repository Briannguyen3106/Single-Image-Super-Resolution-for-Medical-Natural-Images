# Inference checkpoints

These are the packaged inference checkpoints used by the web application and the MRI evaluation. The MRI weights match the 60k EMA checkpoint tensor for tensor. The packaged file uses the single-image architecture name and retains the original training configuration digest. The loader validates the architecture and step. The report audit verifies SHA256 hashes against `manifest.json`. Datasets and training archives are separate.

| File | Role |
| --- | --- |
| `srresnet_best995k.pt` | SRResNet baseline trained on DIV2K |
| `srgan_best145k.pt` | SRGAN baseline trained on DIV2K |
| `srgan_face50k.pt` | SRGAN-Face; default natural web model, 50k face adaptation |
| `srresnet_mri_2d.pt` | SRResNet-MRI 2D; default MRI web model for single-slice uploads, 60k |
| `srgan_mri_2d.pt` | SRGAN-MRI 2D; optional MRI feature-similarity model, Stage II from SRResNet-MRI 2D |

The generator implementation is adapted from BasicSR at the commit documented in the source; see [BasicSR license](../LICENSES/BasicSR.txt). Dataset, pretrained feature-network and other third-party terms remain with their respective sources. This repository does not assert ownership of third-party datasets.
