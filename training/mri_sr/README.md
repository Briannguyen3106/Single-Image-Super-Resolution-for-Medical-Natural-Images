# IXI T1 ×4 Brain MRI Super-Resolution (Standalone MRI-Optimal Track)

Standalone 2.5D ×4 Brain MRI Super-Resolution pipeline on the official **IXI T1** dataset, built for `tmux` execution on GPU servers using `/mnt/disk4/pquan/envs/super`.

## Key Design Choices
- **2.5D Context (`3 → 1`)**: Takes 3 consecutive slices `[z-1, z, z+1]` and reconstructs the center HR slice `z`, preventing RGB channel drift and improving through-plane consistency.
- **Data Integrity**: Reorients every NIfTI volume to canonical `RAS+` (`as_closest_canonical`), detects the through-plane slice axis dynamically via `argmax(zooms)`, freezes a site-stratified (`Guys`, `HH`, `IOP`) **patient-disjoint 80/10/10 split** (`seed=42`), normalizes per volume (`0.5%–99.5%` positive voxels), filters slices (`FG >= 15%`), and stores compact lossless-for-MRI `uint16` `[0, 65535]` chunked HDF5 (`lzf`).
- **Degradation**: Supports **2D k-space central truncation (`256×256 → 64×64`)** (default, MRI physics-faithful) and **2D Bicubic ×4**, with **Bicubic** and **k-Space Zero-Fill** baselines.
- **Two-Stage Training (BF16 AMP + EMA `0.999`)**:
  1. `train_srresnet.py`: `MSRResNet25D` (`1.52M` params), `Charbonnier + 0.1 * 2D_FFT + 0.1 * (1 - SSIM)`, `60,000` updates.
  2. `train_srgan.py`: Initialized from Stage 1 `best.pt`, `UNetDiscriminatorSN(1ch)`, `Charbonnier + 0.1 * 2D_FFT + 0.15 * ShallowVGG19(conv2_2+conv3_4) + 0.005 * GAN_BCE`, `25,000` updates.
- **Evaluation**: Subject-macro Full-FOV and Brain-ROI **PSNR**, **SSIM**, **DISTS** (primary perceptual), **HFEN** (high-frequency edge norm), **FSIM**, and **LPIPS-Alex** (secondary comparability column), plus 95% subject-bootstrap CIs.

## Reproduce on another machine

Install the evaluation dependencies and MRI-specific packages (h5py, nibabel, piq). Run from the extracted project root. The reported primary experiment uses the bicubic degradation setting. Retraining requires the external IXI T1 dataset.

```sh
python -m pip install -r requirements-evaluation.txt
python -m pip install h5py nibabel piq
python -m training.mri_sr.prepare_ixi --data-root data/IXI
python -m training.mri_sr.train_srresnet --h5-path data/IXI/prepared/ixi_t1_x4.h5 --run-dir outputs/runs/srresnet_mri/bicubic_v1 --degradation bicubic --total-updates 60000 --val-every 5000 --batch-size 32 --resume auto
python -m training.mri_sr.train_srgan --h5-path data/IXI/prepared/ixi_t1_x4.h5 --pretrain-g outputs/runs/srresnet_mri/bicubic_v1/best.pt --run-dir outputs/runs/srgan_mri/bicubic_v1 --degradation bicubic --perceptual shallow_vgg19 --total-updates 25000 --val-every 2500 --batch-size 32 --resume auto
python -m training.mri_sr.evaluate_mri --h5-path data/IXI/prepared/ixi_t1_x4.h5 --out-dir outputs/evaluation/mri --split test --degradation bicubic --batch-size 64 --srresnet-mri outputs/runs/srresnet_mri/bicubic_v1/best.pt --srgan-mri outputs/runs/srgan_mri/bicubic_v1/best.pt
```

The selected released SRGAN-MRI inference checkpoint is at 20k, from a run budget of 25k. Adjust batch size and environment to available GPU memory. The original launch_tmux.sh is retained as the historical training-server launcher; its hard-coded paths must be adapted before use on another machine.
