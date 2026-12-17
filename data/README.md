# Dataset acquisition and reproducibility

The complete original datasets are not redistributed in this source-code ZIP. The inference web app works without downloading them. For training or reproducing the recorded experiments, obtain the sources below.

| Dataset | Download source | Experimental split |
|---|---|---|
| DIV2K | [Official dataset and downloads](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | 750 training, 50 internal validation, 100 official validation images for final evaluation |
| FFHQ128 | [Exact Kaggle mirror used](https://www.kaggle.com/datasets/greatgamedota/ffhq-face-data-set), [original NVIDIA dataset](https://github.com/NVlabs/ffhq-dataset) | 60,000 train, 5,000 validation, 5,000 test |
| IXI T1 | [Official dataset](https://brain-development.org/ixi-dataset/), [T1 archive](https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar) | 464 train, 57 validation, 60 test subjects, site-stratified and patient-disjoint |

The independent WFLW 98-point FAN is a pretrained landmark detector used to measure the FFHQ outputs. The WFLW image dataset itself is not used as SR training or test data. Its weight file and source are documented in the original face asset manifest; the preparer downloads and verifies it, as well as the frozen FAN68 guidance weights.

## 1. DIV2K

From the official DIV2K download page obtain the training HR, training bicubic x4 LR, validation HR and validation bicubic x4 LR archives. Preserve the supplied PNGs without re-encoding. Extract as follows:

```text
data/DIV2K/
  DIV2K_train_HR/0001.png ... 0800.png
  DIV2K_train_LR_bicubic/X4/0001x4.png ... 0800x4.png
  DIV2K_valid_HR/0801.png ... 0900.png
  DIV2K_valid_LR_bicubic/X4/0801x4.png ... 0900x4.png
```

The exact training and internal-validation IDs are in [div2k_750_50_seed42.json](splits/div2k_750_50_seed42.json). The official validation IDs 0801-0900 form the final evaluation set; the challenge's hidden test set is not used. Use the two root-level DIV2K training notebooks on Kaggle. For local evaluation:

```sh
python -m pip install -r requirements-evaluation.txt
python tools/evaluate_project.py --task quality --data-root data/DIV2K
```

## 2. FFHQ128 and face adaptation

Download the exact 128x128 Kaggle mirror; retain all 70,000 original PNG IDs 00000-69999. Place the thumbnail tree under data/FFHQ128/. The split is fixed by ID: 00000-59999 train, 60000-64999 validation, 65000-69999 test. These are image-ID splits, not a claim of identity disjointness.

- [ffhq128_split.json](splits/ffhq128_split.json): exact split rules, LR sizes and recorded catalog signature.
- [ffhq128_index.json](splits/ffhq128_index.json): recovered original index with all 70,000 image IDs, decoded RGB SHA-256 values, and source-relative paths.
- [Original face asset manifest](../training/face_sr/repro/assets_template/face_sr_manifest.json): all inputs and hashes.

Prepare the original face input bundle on a machine with the official DIV2K files. The following script copies the verified compact assets, selected SRGAN weights and official validation images, downloads the two original frozen FAN weights, and verifies every required file against the historical manifest:

```sh
python training/face_sr/prepare_repro_assets.py --div2k-root data/DIV2K --output data/face_sr_assets
```

If the original FAN weights have already been obtained, pass --fan-cache PATH. The output folder is suitable for attachment to Kaggle as a private input. Attach it along with the DIV2K and FFHQ128 datasets, then run [lesson_26_srgan_face_0_to_50k_kaggle.ipynb](../lesson_26_srgan_face_0_to_50k_kaggle.ipynb). The notebook handles both training phases and resumes in the same notebook. For the no-landmark-loss ablation, use tools/run_face_ablation.py --data-root data --fan98 data/face_sr_assets/fan98.pth (requires evaluation dependencies).

## 3. IXI T1

Use the official IXI-T1.tar; the preparation script can download it automatically. Install the evaluation dependencies and MRI-specific libraries:

```sh
python -m pip install -r requirements-evaluation.txt
python -m pip install h5py nibabel piq
python -m training.mri_sr.prepare_ixi --data-root data/IXI
```

The script reorients and normalizes NIfTI volumes, performs quality control, makes deterministic site-stratified patient splits and exports the uint16 HDF5 paired data to data/IXI/prepared/ixi_t1_x4.h5. It also writes split.json, prepare_audit.json and quarantine.json in the prepared directory. See [MRI training guide](../training/mri_sr/README.md) for training commands; select bicubic degradation to reproduce the main reported comparison.

[ixi_t1_split_protocol.json](splits/ixi_t1_split_protocol.json) records the original protocol and site counts. [ixi_t1_subject_catalog.json](splits/ixi_t1_subject_catalog.json) contains the 581 actual T1 filename IDs from a pinned public mirror; [ixi_t1_subject_split_seed42.json](splits/ixi_t1_subject_split_seed42.json) reconstructs the split using the original preparation function and seed 42. Its 464/57/60 subject counts and site counts agree with the recorded experiment. The original server manifest has not been recovered locally, so exact membership is reconstructed rather than independently confirmed against that original file. The preparation script writes its own split.json from the official archive; compare it to the reconstruction and to the original server manifest if available. Recorded validation/test slice totals were 6,756/7,059.

## Licenses

Respect the original dataset and model provider terms. DIV2K is released for academic research; FFHQ and IXI follow the terms on their official pages. No full raw dataset is bundled. The original BasicSR, FAN, FaceXLib and LPIPS notices are retained with the relevant code.
