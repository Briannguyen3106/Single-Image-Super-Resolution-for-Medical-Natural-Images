# Project #28 Requirements & Scope Alignment

- **Course**: IT3320E — Introduction to Deep Learning (Application Track, Topic #28)
- **Official Title**: *Single-Image Super-Resolution for Medical/Natural Images*
- **Technical Scope**: SRResNet and SRGAN with perceptual VGG loss and adversarial loss at $\times4$ upscaling.
- **Datasets Covered**:
  - **DIV2K** (natural RGB photography, 750 train / 50 internal val / 100 official val)
  - **FFHQ128** (aligned face adaptation & controlled $\lambda_{\mathrm{hm}}=0$ ablation, 60k / 5k / 5k)
  - **IXI T1 Brain MRI** (581 multi-site clinical volumes, strictly patient-disjoint 464 / 57 / 60 split across Guys, HH, and IOP scanners)
- **Metrics Reported**:
  - Natural & Face: PSNR (dB), SSIM, LPIPS, plus 98-point facial landmark NME (WFLW).
  - Brain MRI: Brain-ROI & Full-FOV PSNR/SSIM, DISTS (radiological perceptual metric), HFEN, FSIM, LPIPS, and multi-site breakdown with 95% subject-bootstrap CIs.
  - Systems: Multi-repeat GPU/CPU inference latency, peak CUDA & RSS memory, exact tiled-vs-full equivalence, and exact Params/MACs/GFLOPs.
- **Deliverables**:
  - Source code & packaged SHA256-verified checkpoints ([models/manifest.json](../models/manifest.json))
  - End-to-end two-tab local web workbench ([LOCAL_WEB.md](LOCAL_WEB.md))
  - Full LaTeX & PDF report ([report.pdf](../submission/report/report.pdf)) and presentation slides ([project28_slides.pptx](../submission/slides/project28_slides.pptx))
