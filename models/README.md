# Inference checkpoints

All five selected generators used in the web application are included. Each is a byte-identical copy of the selected checkpoint; full training/resume archives and datasets are not included. [manifest.json](manifest.json) records the SHA-256, source training run and selected step.

| File | Role |
|---|---|
| srresnet_best995k.pt | SRResNet, DIV2K, 995k |
| srgan_best145k.pt | SRGAN, DIV2K, 145k |
| srgan_face50k.pt | SRGAN-Face, FFHQ128 adaptation, 50k; Natural default |
| srresnet_mri_25d.pt | SRResNet-MRI, IXI T1, 60k; MRI default |
| srgan_mri_25d.pt | SRGAN-MRI, IXI T1, 20k |

The generator implementation is adapted from BasicSR at the commit documented in the source; see [BasicSR license](../LICENSES/BasicSR.txt). Dataset, pretrained feature-network and other third-party terms remain with their respective sources. Historical source_local paths in the manifest describe provenance, not additional files required for inference.
