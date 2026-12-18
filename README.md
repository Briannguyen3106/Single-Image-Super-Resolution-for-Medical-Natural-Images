# Single-Image Super-Resolution for Medical & Natural Images (×4)

Application-track project for **IT3320E — Introduction to Deep Learning (HUST)**, Topic 28.
This repo contains code and curated results for the report: **×4 SR** for natural images (DIV2K/FFHQ) and brain MRI (IXI T1), plus a local web demo. The packaged checkpoints can be used for inference. Full retraining and reproduction of every reported result remain unverified. The face trainer uses the recovered two-phase workflow described below.

## What is included

- **Natural RGB (`DIV2K`)**: SRResNet (L1 baseline) and SRGAN (perceptual/adversarial) with the same Modified SRResNet generator (no BN, 64 feat, 16 residual blocks, ×4, ~1.52M params).
- **Face adaptation (`FFHQ128`)**: SRGAN-Face fine-tuned from SRGAN with frozen FAN68 landmark heatmap guidance + L1 + VGG perceptual loss + frozen-SRGAN natural-image retention; evaluated with an independent WFLW 98-point landmark model.
- **Brain MRI (`IXI T1`)**: single-slice 2D MSRResNetMRI (×4) with SRResNet-MRI (Charbonnier + FFT + SSIM) and SRGAN-MRI (ShallowVGG19 + UNetDiscriminatorSN Stage II).
- **Local demo**: FastAPI workbench (`local_sr/`) with Natural and MRI tabs.
- **Curated experiment outputs**: `submission/results/`.

## Repository layout

| Path | Purpose |
| --- | --- |
| `local_sr/` | Local web demo (`python -m local_sr`, http://127.0.0.1:8765) |
| `training/natural_sr/` | DIV2K SRResNet/SRGAN training scripts (pure Python) |
| `training/face_sr/` | Face adaptation modules (FAN68/FAN98, data, losses, workflow) |
| `training/mri_sr/` | IXI preparation, MRI training/evaluation scripts |
| `tools/` | Evaluation/benchmark scripts (`evaluate_project.py`, `benchmark_rigorous.py`, `run_face_ablation.py`) |
| `models/` | Packaged inference checkpoints + manifest |
| `data/splits/` | Fixed DIV2K split manifest (`div2k_750_50_seed42.json`) |
| `submission/results/` | Curated metrics/benchmark outputs used in the report |
| `tests/` | Tests for kept code paths |

## 1) Setup

Use Python 3.11 for the pinned requirements. Use a virtual environment.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements-local-web.txt
```

For training or evaluation, also run `python -m pip install -r requirements-evaluation.txt`. The demo only needs the local web requirements and the packaged models.

- PyTorch CUDA/CPU build depends on your machine; install the appropriate PyTorch build first if needed.
- All commands below assume the current directory is the repo root (`Super/`).

## 2) Packaged checkpoints (demo / evaluation)

Packaged inference checkpoints are in `models/` (see `models/manifest.json`): `srresnet_best995k.pt`, `srgan_best145k.pt`, `srgan_face50k.pt`, `srresnet_mri_2d.pt`, `srgan_mri_2d.pt`.

The [report](submission/report/report.pdf) and [presentation](submission/slides/project28_beamer.pdf) use recorded runs. Run `python submission/report/check_report.py` to verify the available evidence and `python tools/check_mri_demo.py` to exercise the MRI upload and download in process. Run `python -m pytest -q` for the test suite.

The offline IXI table can be checked against site means. Reproducing its bootstrap intervals requires inference on the prepared dataset. The deployment simulation includes per-slice and per-subject CSVs. Original face validation records and the 20k per-image archive are absent, so their reported selection score and paired intervals cannot be independently rebuilt from this checkout. GPU timings are historical measurements and depend on the hardware.

## 3) Run the local demo (inference)

```bash
python -m local_sr
```

Open http://127.0.0.1:8765 (Windows: `start_local_web.cmd`).

- **Natural tab**: SRGAN-Face default; can compare SRResNet/SRGAN/Bicubic. Accepts PNG/JPEG, exports ×4 PNG.
- **MRI tab**: SRResNet-MRI 2D (default) and SRGAN-MRI 2D, single-slice input (see `docs/EVALUATION.md` §3). The uploaded slice is converted to luminance and passed as one channel, then exported as ×4 RGB PNG.
- No HR reference is required; if a matching DIV2K/IXI sample reference is known, the UI can show it.

## 4) Data preparation

Skip this section for the demo. Run preparation once before training. The trainers read local images or HDF5. Pretrained feature networks may download weights on first use.

| Goal | Preparation |
| --- | --- |
| Natural-image training and evaluation | 4.1 |
| Face training and ablation | 4.1 and 4.2 |
| MRI training and evaluation | 4.3 |

The RGB commands reuse existing images and download only archives with missing files. To work offline, place the original ZIPs listed below in `data/downloads/` and run the same commands. If a local image fails validation, replace it or remove that specific file before retrying.

### 4.1 DIV2K (natural RGB)

```bash
python -m training.prepare_data div2k
```

The command verifies 800 training pairs and 100 validation pairs from [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/). The offline archives are `DIV2K_train_HR.zip`, `DIV2K_train_LR_bicubic_X4.zip`, `DIV2K_valid_HR.zip` and `DIV2K_valid_LR_bicubic_X4.zip`. The resulting layout is

```text
data/DIV2K/
  DIV2K_train_HR/0001.png ... 0800.png
  DIV2K_train_LR_bicubic/X4/0001x4.png ... 0800x4.png
  DIV2K_valid_HR/0801.png ... 0900.png          (for official-val evaluation)
  DIV2K_valid_LR_bicubic/X4/0801x4.png ...      (for official-val evaluation)
```

The fixed training/internal-validation split (750/50 from DIV2K train 0001-0800, seed 42) is:

- `data/splits/div2k_750_50_seed42.json`

### 4.2 FFHQ128 (face adaptation)

```bash
python -m training.prepare_data ffhq
python -m training.face_sr.prepare_assets
```

The first command checks all 70,000 original IDs, dimensions and cross-split duplicates. If Kaggle requires sign-in, download the [FFHQ Face Data Set](https://www.kaggle.com/datasets/greatgamedota/ffhq-face-data-set) and save it as `data/downloads/ffhq-face-data-set.zip`. Existing nested PNG folders under `data/FFHQ128/` are also accepted. The second command prepares FAN68, WFLW98, VGG19 and LPIPS weights under `outputs/pretrained/face_sr/`. It requires internet access for uncached weights.

```text
data/FFHQ128/00000.png ... 69999.png
```

Report split (fixed by ID, before LR generation):
- train: 00000-59999 (60k)
- val:   60000-64999 (5k)
- test:  65000-69999 (5k)

The code generates paired LR/HR sizes from each source face at sides 12/16/24/32 (HR target = 4×LR, bicubic downsampling for LR), with deterministic per-partition assignment as implemented in `training/face_sr/face_data.py`.

### 4.3 IXI T1 MRI

Prepare IXI T1 into a compact uint16 HDF5 (downloads official archive if missing, runs QC, makes patient-disjoint site-stratified split, stores HR + bicubic/k-space LR):

```bash
python -m training.mri_sr.prepare_ixi --data-root data/IXI
```

The [reference subject list](data/splits/ixi_t1_subject_split_seed42.json) was verified against the prepared HDF5 and original split. Compare its `subjects` field with `data/IXI/prepared/split.json` after preparation.

Main outputs:
- `data/IXI/prepared/ixi_t1_x4.h5`
- `data/IXI/prepared/prepare_audit.json`

The preparation uses canonical RAS+ orientation, slice-axis detection, 0.5/99.5 percentile normalization, foreground filtering, and a fixed seed=42 patient-disjoint 80/10/10 split (see `training/mri_sr/prepare_ixi.py`).

## 5) Training (pure Python scripts)

### 5.1 Natural SRResNet (DIV2K, x4)

```bash
python -m training.natural_sr.train_srresnet \
  --data-root data/DIV2K \
  --split-json data/splits/div2k_750_50_seed42.json \
  --run-dir outputs/runs/srresnet/div2k_x4 \
  --total-updates 1000000 --val-every 5000 --batch-size 16 --lr-patch 32 --seed 0
```

Report recipe: random init, L1, Adam (2e-4, betas 0.9/0.99), 4 cosine-restart periods, FP32, select best by internal-val PSNR (reported checkpoint: 995k).
The split uses seed 42; training uses seed 0. The training sampler retains the original SHA-based sample-index mapping so that the same index selects the same crop and augmentations; it is not a checkpoint verification step.

### 5.2 Natural SRGAN (DIV2K, x4)

```bash
python -m training.natural_sr.train_srgan \
  --data-root data/DIV2K \
  --split-json data/splits/div2k_750_50_seed42.json \
  --pretrain-g outputs/runs/srresnet/div2k_x4/best.pt \
  --run-dir outputs/runs/srgan/div2k_x4 \
  --total-updates 400000 --val-every 5000 --batch-size 16 --lr-patch 32 --seed 0
```

Report recipe: init from SRResNet, VGG19 conv5_4 perceptual + BCE adversarial + 0.01 L1, Adam (1e-4, betas 0.9/0.99), LR halved at 50k/100k/200k/300k, FP32, select best by internal-val LPIPS (reported checkpoint: 145k).

### 5.3 Face adaptation (FFHQ128 + DIV2K natural retention)

After sections 4.1 and 4.2, start from packaged SRGAN 145k on a CUDA GPU. The reported face checkpoint is `models/srgan_face50k.pt`.

```bash
python -m training.face_sr.train_face
```

Use `python -m training.face_sr.train_face --resume` to continue from the same run directory. See the [face training notes](training/face_sr/README.md) for the recovered source, selection protocol and expected outputs.

Controlled ablation/evaluation (report protocol):

```bash
python tools/run_face_ablation.py --data-root data
```

### 5.4 MRI SR (IXI T1, 2D single slice)

The packaged/report MRI checkpoint was produced with bicubic degradation (`mri_srresnet_bicubic_2d_v1`). Use the same degradation for report-matching runs:

```bash
# Run preparation in §4.3 first. Training reads the prepared HDF5.
python -m training.mri_sr.train_srresnet \
  --h5-path data/IXI/prepared/ixi_t1_x4.h5 \
  --run-dir outputs/runs/srresnet_mri/single_image_v1 \
  --degradation bicubic --no-step0-val --total-updates 60000 --val-every 10000 --batch-size 32
```

MRI training uses BF16 AMP, EMA 0.999, deterministic/cuDNN settings as configured in code.

Stage II SRGAN-MRI starts from the 2D SRResNet-MRI checkpoint and uses ShallowVGG19 + UNetDiscriminatorSN:

```bash
python -m training.mri_sr.train_srgan \
  --h5-path data/IXI/prepared/ixi_t1_x4.h5 \
  --pretrain-g models/srresnet_mri_2d.pt \
  --run-dir outputs/runs/srgan_mri/bicubic_2d_v1 \
  --degradation bicubic --total-updates 25000 --val-every 2500 --batch-size 32
```

## 6) Evaluation / experiments

### Natural-image quality (DIV2K validation)

```bash
python tools/evaluate_project.py --task collect --output outputs/evaluation/recorded
python tools/evaluate_project.py --task quality --data-root data/DIV2K --output outputs/evaluation/div2k
```

Use a fresh output directory for each quality run. The collect task checks saved validation records without running inference. Curated report results are in `submission/results/evaluation/` (e.g. `quality_summary.json`, `rigorous_benchmark_rtx4090.json`).

### MRI evaluation (IXI test, single-slice 2D)

```bash
python -m training.mri_sr.evaluate_mri --srresnet-mri models/srresnet_mri_2d.pt --srgan-mri models/srgan_mri_2d.pt
python -m training.mri_sr.evaluate_deployed \
  --h5-path data/IXI/prepared/ixi_t1_x4.h5 \
  --srresnet-2d models/srresnet_mri_2d.pt \
  --out-dir outputs/evaluation/mri/deployed --batch-size 8
```

The first command writes `outputs/evaluation/mri/summary.json` and per-subject tables. Compare its `methods.srresnet_mri_2d` entry with `submission/results/mri/srresnet_2d/summary.json` and its `methods.srgan_mri_2d` entry with `submission/results/mri/srgan_2d/summary.json`. The second writes `outputs/evaluation/mri/deployed/deployed_summary.json`. Compare with the corresponding file under `submission/results/mri/deployed/`. To evaluate your own training runs, pass the selected checkpoints with `--srresnet-mri` and `--srgan-mri`.

Run `python tools/render_mri_figures.py` after preparation to regenerate the report figures, slide crops and `submission/results/mri/crop_metrics.json` with the packaged models. The figure script uses CPU FP32. The main offline evaluator uses BF16 on CUDA for MRI and FP32 on CPU. See [evaluation details](docs/EVALUATION.md), [report build](submission/report/README.md) and [slide build](submission/slides/README_BEAMER.md).

### Rigorous latency / tiling / MACs-FLOPs

```bash
python tools/benchmark_rigorous.py
python tools/benchmark_mri_cpu.py
python tools/benchmark_service.py --output outputs/evaluation/service_latency.json
```

## 7) Curated results

`submission/results/` contains the experiment outputs referenced by the report (natural evaluation, face adaptation/ablation, MRI summaries, web demo captures, benchmark records). Use these as the reference when full retraining is not practical.

## Attribution

The generator architecture derives from BasicSR (Apache-2.0; see `LICENSES/BasicSR.txt` and source headers). Datasets/backbones (DIV2K, FFHQ, IXI, VGG/FAN assets) keep their original licenses/terms.
