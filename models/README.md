# Inference checkpoints

These are the three selected generators used by the current web application. Each is a byte-identical copy of the locally audited inference checkpoint; full training/resume archives and datasets are not included. `manifest.json` records the SHA256, source training run and selected step. The loader checks these identities before inference.

| File | Role |
| --- | --- |
| `srresnet_best995k.pt` | SRResNet baseline trained on DIV2K |
| `srgan_best145k.pt` | SRGAN baseline trained on DIV2K |
| `srgan_face50k.pt` | SRGAN-Face; default web model, 50k face adaptation |

The generator implementation is adapted from BasicSR at the commit documented in the source; see [BasicSR license](../LICENSES/BasicSR.txt). Dataset, pretrained feature-network and other third-party terms remain with their respective sources. This repository does not assert ownership of third-party datasets. Historical `source_local` paths in the manifest describe provenance, not additional files needed to run these inference weights.
