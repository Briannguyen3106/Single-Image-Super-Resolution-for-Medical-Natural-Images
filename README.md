# Single-Image Super-Resolution for Medical & Natural Images (×4)

Introduction to Deep Learning (IT3320E), Application Track — Topic 28.
This repository provides a clean, end-to-end **×4 Super-Resolution** codebase covering two tracks:

1. **Natural Images & Face Adaptation (`DIV2K` + `FFHQ128`)**: `SRResNet`, `SRGAN`, and `SRGAN-Face` served through a local FastAPI web workbench ([local_sr/](local_sr/)).
2. **Medical Brain MRI (`IXI T1`)**: Standalone 2.5D ×4 Brain MRI pipeline ([training/mri_sr/](training/mri_sr/)) using `MSRResNet25D`, `UNetDiscriminatorSN`, `Charbonnier + 2D FFT + ShallowVGG19`, BF16 AMP, EMA, and subject-macro MRI evaluation (`PSNR`, `SSIM`, `DISTS`, `HFEN`, `FSIM`, `LPIPS`).

---

## Repository Layout

| Path | Purpose |
| --- | --- |
| `local_sr/` | Local FastAPI web application (`python -m local_sr`, served at `http://127.0.0.1:8765`) |
| `models/` | Audited inference checkpoints (`srresnet_best995k.pt`, `srgan_best145k.pt`, `srgan_face50k.pt`) and SHA256 [manifest.json](models/manifest.json) |
| `training/mri_sr/` | Standalone 2.5D IXI T1 ×4 Brain MRI preparation, training, evaluation, and `tmux` launcher ([README](training/mri_sr/README.md)) |
| `training/face_sr/` | Core `SRGAN-Face` geometry-guided fine-tuning and WFLW 98-point evaluation modules |
| `lesson_24_msrresnet_baseline_kaggle.ipynb` | Original DIV2K `SRResNet` training notebook (L1, 1M updates) |
| `lesson_25_msrgan_kaggle.ipynb` | Original DIV2K `SRGAN` training notebook (VGG19 + GAN, 400k updates) |
| `tools/` | Active evaluation, rigorous latency/tiling/FLOPs benchmarking ([benchmark_rigorous.py](tools/benchmark_rigorous.py)), and face ablation ([run_face_ablation.py](tools/run_face_ablation.py)) |
| `tests/` | Automated test suite covering `local_sr`, `training/mri_sr`, evaluation, and notebook contracts |
| `docs/` | Consolidated documentation ([PROJECT_REQUIREMENTS.md](docs/PROJECT_REQUIREMENTS.md), [MODELS.md](docs/MODELS.md), [EVALUATION.md](docs/EVALUATION.md), [LOCAL_WEB.md](docs/LOCAL_WEB.md)) |
| `submission/` | English LaTeX report & [report.pdf](submission/report/report.pdf), curated [results/](submission/results/), and [slides/](submission/slides/) |

---

## Quick Start

### 1. Run the Local Web Application
```bash
python -m pip install -r requirements-local-web.txt
python -m local_sr
```
Open **http://127.0.0.1:8765** (on Windows, `start_local_web.cmd` launches directly). PyTorch uses CUDA when available and CPU otherwise.

### 2. Run the Standalone 2.5D IXI T1 MRI Pipeline
```bash
# Download official IXI T1 (581 subjects), run QC, patient-disjoint split & uint16 HDF5 prep
python -m training.mri_sr.prepare_ixi --data-root data/IXI

# Run sequential zero-shot eval -> Stage 1 SRResNet-MRI (60k) -> Stage 2 SRGAN-MRI (25k) -> Final test eval
bash training/mri_sr/launch_tmux.sh train_all
```

### 3. Run Benchmarks & Tests
```bash
# Full automated test suite
python -m pytest tests/ -q

# Rigorous 30-repeat latency, tiled-vs-full equivalence, and MACs/GFLOPs audit
python tools/benchmark_rigorous.py
```

---

## Included Models

| Model | Role | Architecture |
| --- | --- | --- |
| **SRGAN-Face** *(Natural tab default)* | Facial structure-preserving natural SR | Modified SRResNet noBN (16 blocks / 64 feat, 3→3ch, ×4, 1.52M params) |
| **SRGAN** (`best145k`) | Natural-image perceptual detail | Same generator; VGG19 + VGGStyleDiscriminator128 |
| **SRResNet** (`best995k`) | Natural-image pixel fidelity baseline | Same generator; L1 objective |
| **SRResNet-MRI (2.5D)** *(MRI tab default)* | Brain MRI reconstruction fidelity | `MSRResNet25D` (3 adjacent slices → 1 center slice, 1.52M params) |
| **SRGAN-MRI (2.5D)** | Brain MRI perceptual/adversarial SR | `MSRResNet25D` + `UNetDiscriminatorSN(1ch)` + `ShallowVGG19` |
| **Bicubic** | Classical interpolation baseline | No learned weights |

---

## Attribution
The generator derives from BasicSR (commit `b638e0e09efa150293423adab6f47a335fb8cd1a`, Apache-2.0, retained in [LICENSES/BasicSR.txt](LICENSES/BasicSR.txt)). Datasets (`DIV2K`, `FFHQ`, `IXI` CC BY-SA 3.0) and pretrained feature backbones remain under their original provider licenses.
