# Project 28 | Final submission

**Single-Image Super-Resolution for Medical/Natural Images (x4)**  
Introduction to Deep Learning (IT3320E), Application Track

## Run the application

Extract the ZIP, open a terminal in the extracted Project28_Source directory, and use Python 3.11 (recommended):

```sh
python -m pip install -r requirements-local-web.txt
python -m local_sr
```

Open http://127.0.0.1:8765 in a browser. CUDA is used when available; CPU is also supported. On Windows, after installing the dependencies, start_local_web.cmd can also launch the application. No training or dataset download is needed for the demo. The Natural Image and Brain MRI tabs contain sample images. Choose an input, select one or more methods, run super-resolution, and inspect/download the x4 outputs.

The five bundled inference checkpoints are verified against [models/manifest.json](models/manifest.json):

| Model | Selected step | Primary role |
|---|---:|---|
| SRResNet (DIV2K) | 995,000 | Pixel fidelity |
| SRGAN (DIV2K) | 145,000 | Perceptual detail |
| SRGAN-Face (FFHQ128; Natural default) | 50,000 | Face geometry |
| SRResNet-MRI (IXI T1; MRI default) | 60,000 | MRI reconstruction fidelity |
| SRGAN-MRI (IXI T1) | 20,000 | MRI perceptual detail |

Bicubic is also implemented as a nonlearned baseline. The MRI demo supports single uploaded slices by replicating the input channels; offline 2.5D evaluation uses true adjacent-slice context. MRI results are for research visualization, not clinical diagnosis.

## Datasets

| Domain | Dataset and download | Recorded split |
|---|---|---|
| Natural images | [DIV2K official](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | 750 / 50 / 100 images |
| Face adaptation | [FFHQ128 exact Kaggle mirror](https://www.kaggle.com/datasets/greatgamedota/ffhq-face-data-set) | 60,000 / 5,000 / 5,000 images |
| Brain MRI | [IXI T1 official](https://brain-development.org/ixi-dataset/) | 464 / 57 / 60 subjects |

See [data/README.md](data/README.md) for downloads, expected folder layout, fixed splits, verified asset preparation and evaluation commands. Datasets are unnecessary for the interactive demo.

## Training

- DIV2K: [SRResNet](lesson_24_msrresnet_baseline_kaggle.ipynb), then [SRGAN](lesson_25_msrgan_kaggle.ipynb).
- FFHQ128: [Single SRGAN-Face 0-to-50k notebook](lesson_26_srgan_face_0_to_50k_kaggle.ipynb). It starts from the DIV2K SRGAN, uses both historical training schedules, and resumes interrupted sessions. See [face training guide](training/face_sr/README.md).
- IXI T1: [MRI preparation, training and evaluation guide](training/mri_sr/README.md).
- Evaluation: [protocols and results](docs/EVALUATION.md).

## Source map

- local_sr/: web app, inference, image comparison, built-in samples.
- models/: selected generator weights and SHA-256 manifest.
- lesson_24_msrresnet_baseline_kaggle.ipynb and lesson_25_msrgan_kaggle.ipynb: DIV2K training.
- training/face_sr/: face-domain fine-tuning and evaluation.
- training/mri_sr/: IXI T1 preparation, 2.5D MRI training and evaluation. See its README. The original tmux launcher is configured for the training server and must be adapted to another machine.
- tools/, tests/: evaluation, benchmarking, ablation, and tests.
- data/: dataset acquisition instructions, exact DIV2K and FFHQ manifests, and the IXI split protocol.
- submission/results/: curated recorded evaluation results.
- submission/report/: final report PDF, LaTeX source, figures and audit records.
- submission/slides/: final Beamer PDF, LaTeX source, assets, and build instructions.
- [docs/LOCAL_WEB.md](docs/LOCAL_WEB.md): detailed interface usage.
- [docs/EVALUATION.md](docs/EVALUATION.md): result protocols and evidence links.
- [models/README.md](models/README.md): checkpoint provenance and third-party licenses.
- LICENSES/: original third-party attribution.

## Reproduction notes

The ZIP includes the selected inference weights, source code, compact face-training assets, the original face parent resume checkpoint at 20k, and reproducibility metadata. Raw datasets, the large downloadable FAN weights, full historical training archives, and Python environments are excluded. For retraining or full-dataset evaluation, obtain the respective datasets and dependencies from their original providers and follow the training documentation and notebooks. requirements-evaluation.txt specifies the additional evaluation dependencies. Some training workflows need extra dataset-specific libraries and a GPU.

The original report audit records refer to the development workspace and historical run files. Markdown documentation has been consolidated for submission; the results and selected inference weights remain unchanged. These files are retained as provenance; the compact submission contains the curated result evidence, not every historical artifact needed to rerun the entire workspace audit.

To rebuild the final report or Beamer presentation, use the instructions in submission/report/README.md and submission/slides/README_BEAMER.md. The figures used in both final PDFs are already included.

## Attribution

The generator derives from BasicSR (commit b638e0e09efa150293423adab6f47a335fb8cd1a; [Apache-2.0 license](LICENSES/BasicSR.txt)). Datasets and pretrained feature networks remain under their original provider licenses.
