# IXI T1 ×4 Brain MRI Super-Resolution (2.5D)

Standalone 2.5D ×4 Brain MRI Super-Resolution pipeline on the official **IXI T1** dataset.

## Design
- **2.5D context (`3 -> 1`)**: input slices `[z-1, z, z+1]`, predict center HR slice `z` with `MSRResNet25D` (64 feat, 16 residual blocks, ×4, ~1.52M params).
- **Data prep**: canonical RAS+ orientation, slice-axis detection, site-stratified patient-disjoint 80/10/10 split (seed 42), 0.5-99.5 percentile normalization, foreground filtering, uint16 HDF5.
- **Degradation**: k-space central truncation and bicubic ×4 are both supported (`--degradation`). The packaged/report checkpoints in this repo were trained with `bicubic`.
- **Stage 1**: `train_srresnet.py` (Charbonnier + FFT + SSIM, BF16 AMP, EMA 0.999).
- **Stage 2**: `train_srgan.py` (UNetDiscriminatorSN + shallow VGG19 perceptual + GAN), initialized from Stage 1 best.

## Commands

```bash
# 1) Prepare data
python -m training.mri_sr.prepare_ixi --data-root data/IXI

# 2) Train Stage 1 (report-matching bicubic setting)
python -m training.mri_sr.train_srresnet \
  --h5-path data/IXI/prepared/ixi_t1_x4.h5 \
  --run-dir outputs/runs/srresnet_mri/bicubic_v1 \
  --degradation bicubic --total-updates 60000 --val-every 5000 --batch-size 32

# 3) Train Stage 2
python -m training.mri_sr.train_srgan \
  --h5-path data/IXI/prepared/ixi_t1_x4.h5 \
  --pretrain-g outputs/runs/srresnet_mri/bicubic_v1/best.pt \
  --run-dir outputs/runs/srgan_mri/bicubic_v1 \
  --degradation bicubic --perceptual shallow_vgg19 --total-updates 25000 --val-every 2500 --batch-size 32

# 4) Evaluate
python -m training.mri_sr.evaluate_mri \
  --h5-path data/IXI/prepared/ixi_t1_x4.h5 \
  --out-dir outputs/evaluation/mri \
  --split test --degradation bicubic --batch-size 64 \
  --srresnet-mri outputs/runs/srresnet_mri/bicubic_v1/best.pt \
  --srgan-mri outputs/runs/srgan_mri/bicubic_v1/best.pt
```
