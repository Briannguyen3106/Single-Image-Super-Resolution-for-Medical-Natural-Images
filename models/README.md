# Inference checkpoints

These are the packaged inference checkpoints used by the web application and the MRI evaluation. Each is a byte-identical copy of the locally audited inference checkpoint; full training/resume archives and datasets are not included. `manifest.json` records the source training run and selected step; the report tooling records content hashes. The loader checks these identities before inference.

| File | Role |
| --- | --- |
| `srresnet_best995k.pt` | SRResNet baseline trained on DIV2K |
| `srgan_best145k.pt` | SRGAN baseline trained on DIV2K |
| `srgan_face50k.pt` | SRGAN-Face; default natural web model, 50k face adaptation |
| `srresnet_mri_2d.pt` | SRResNet-MRI 2D; default MRI web model for single-slice uploads, 60k |
| `srresnet_mri_25d.pt` | SRResNet-MRI 2.5D; three adjacent LR slices, 60k |
| `srgan_mri_25d.pt` | SRGAN-MRI 2.5D; perceptual MRI model, 20k |

The generator implementation is adapted from BasicSR at the commit documented in the source; see [BasicSR license](../LICENSES/BasicSR.txt). Dataset, pretrained feature-network and other third-party terms remain with their respective sources. This repository does not assert ownership of third-party datasets. Historical `source_local` paths in the manifest describe provenance, not additional files needed to run these inference weights.
