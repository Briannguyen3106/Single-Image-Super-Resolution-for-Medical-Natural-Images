# Single-Image Super-Resolution for Medical/Natural Images

Introduction to Deep Learning (IT3320E), Application Track, Topic28. This repository contains the source, training notebooks, selected inference weights, evaluation records and report for a local ×4 image super-resolution application.

The completed implementation covers **natural images** and a face-adapted generator. The **MRI extension is planned, not trained**; see the [MRI handoff](docs/MRI_SRRESNET_HANDOFF.md).

## Run the web application

Use Python3.11. From the repository root on Windows:

```powershell
git clone https://github.com/Briannguyen3106/Single-Image-Super-Resolution-for-Medical-Natural-Images.git
cd Single-Image-Super-Resolution-for-Medical-Natural-Images
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local-web.txt
python -m local_sr
```

Open **http://127.0.0.1:8765**. On an already configured machine, run `start_local_web.cmd`. PyTorch uses CUDA when available and CPU otherwise. Keep a working PyTorch/CUDA installation; do not reinstall it just to enable a removed face-restoration experiment.

Upload PNG/JPEG, select **Phóng lớn ảnh ×4**, compare with the slider or synchronized zoom, and download PNG. The built-in sample works without a dataset download. HR references appear only when matching DIV2K files have been installed locally. Outputs are written to `outputs/local_web/` and stay outside Git.

## Included models

| Choice | Selected checkpoint | Purpose |
| --- | --- | --- |
| **SRGAN-Face — default** | Face-adapted50k | Prioritizes facial structure in images containing people |
| SRGAN | Best145k | Natural-image perceptual detail |
| SRResNet | Best995k | Pixel reconstruction baseline |
| Bicubic | No learned weights | Conventional interpolation reference |

The three audited generator files are included in [models/](models/README.md), with hashes and source-run IDs in [models/manifest.json](models/manifest.json). The application checks checkpoint SHA256/configuration before loading. It needs no separate GFPGAN, RestoreFormer, FAN or VGG network for inference.

All learned choices use the same Modified SRResNet noBN generator,16blocks/64features and ×4 output. Their training objectives differ. Model selection and the limitations of the evidence are explained in the report; these are not clinical models.

## Training and evaluation

- [SRResNet training notebook](lesson_24_msrresnet_baseline_kaggle.ipynb): paired DIV2K, L1,1M updates.
- [SRGAN training notebook](lesson_25_msrgan_kaggle.ipynb): generator initialized from SRResNet; adversarial/perceptual training,400k updates.
- [Face adaptation](training/face_sr/README.md) and [20k-to50k continuation](training/face_sr/continue_50k/README.md).
- [Final50k evaluation](docs/runs/face_sr_45341c03c2e84c50ca440e91.md):5,000held-out faces and100DIV2K images.
- [Natural-image quality and measured baseline latency/memory](submission/docs/EVALUATION.md). Baseline hardware timings must not be presented as measurements of the adapted checkpoint.
- [Full MRI milestone plan](docs/MRI_SRRESNET_HANDOFF.md): IXI T1 subject-level splits and a matched SRResNet recipe.

Training is performed on Kaggle by running the notebooks; cloning this repository does not start training. Large training Inputs are not bundled. Follow each notebook's README for required datasets/assets and resume settings. DIV2K: https://data.vision.ee.ethz.ch/cvl/DIV2K/ ; IXI: https://brain-development.org/ixi-dataset/ . MRI data have not been prepared for this project yet.

## Report and project layout

| Location | Contents |
| --- | --- |
| `local_sr/` | Current application source; run this version from the repository root |
| `models/` | Three selected inference generators and provenance |
| `training/`, root notebooks | Training/adaptation workflows |
| `tools/`, `tests/` | Preparation, evaluation and verification code |
| `docs/` | Requirements, model records, research and handoffs |
| `submission/report/` | [English PDF](submission/report/report.pdf), LaTeX source and figure assets |
| `submission/results/` | Selected evaluation records and figures |
| `submission/slides/` | Presentation workspace; consult its README for current status |
| `archive/` | Historical source and documents; outside the active application |

`submission/source/` is a preserved earlier source snapshot, not the current GitHub quick-start application. Its historical manifest describes the original local package, including files intentionally excluded from Git. Use root `local_sr/` and `models/` for the current web. Do not run the old submission builder over a newly edited report without reviewing its overwrite behavior.

Full datasets, session ZIPs, optimizer checkpoints, caches, virtual environments, repeated generated web outputs and LaTeX intermediates remain local. Some audit documents reference these local-only paths; the published report figures and selected result tables are included separately. See [GitHub distribution notes](docs/GITHUB_DISTRIBUTION.md).

## Publish from the author's computer

The publication files are prepared. Run `publish_github.cmd` in the project root to use the **Git CLI** for local checks, commit and push. The script sets the repository-local author/committer to `Brian Nguyen` with the account's GitHub noreply email; it does not add a Codex co-author. GitHub may request interactive sign-in. No API commit, force push, skipped hook or history rewrite is used.

A read-only check is available with `python tools/publish_github.py --check`. The author-run publish operation requires normal write access to the local `.git` directory and GitHub credentials; it is intentionally not run automatically inside the restricted agent environment.

## Development checks

```powershell
python -m pip install pytest httpx==0.28.1
python -m pytest tests/test_local_sr.py tests/test_local_sr_face50k.py tests/test_local_sr_main_scope.py tests/test_local_sr_selection_reference.py tests/test_local_sr_store.py -q
```

Real model/benchmark checks are opt-in or separate tools; they are not automatically run by the application. [Current progress](PROGRESS.md) and [report handoff](docs/REPORT_HANDOFF.md) distinguish executed results from plans.

## Attribution

The generator derives from BasicSR; its pinned source attribution is in `local_sr/model_arch.py` and the [Apache2.0 license](LICENSES/BasicSR.txt) is retained. Other vendored components retain their own notices. Dataset and pretrained feature-network rights remain with their original providers; see [sources](submission/docs/SOURCES.md). No blanket license is asserted over all third-party material.
