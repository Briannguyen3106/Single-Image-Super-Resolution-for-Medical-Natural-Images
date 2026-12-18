# IXI T1 single-image super-resolution

Run these commands from the repository root after installing the evaluation dependencies.

~~~sh
python -m training.mri_sr.prepare_ixi --data-root data/IXI
python -m training.mri_sr.train_srresnet --no-step0-val
python -m training.mri_sr.train_srgan --pretrain-g models/srresnet_mri_2d.pt --run-dir outputs/runs/srgan_mri/bicubic_2d_v1
python -m training.mri_sr.evaluate_mri --srresnet-mri models/srresnet_mri_2d.pt --srgan-mri models/srgan_mri_2d.pt
python -m training.mri_sr.evaluate_deployed --h5-path data/IXI/prepared/ixi_t1_x4.h5 --srresnet-2d models/srresnet_mri_2d.pt --out-dir outputs/evaluation/mri/deployed
~~~

Preparation downloads the archive if absent, splits by subject and writes HDF5. Training reads that file and automatically resumes from the selected run directory. Each pair contains one grayscale LR plane and its matching HR plane. The generator uses one input and one output channel. Training uses 60,000 updates, validation every 10,000 and checkpoint saves every 5,000. Stage II `train_srgan.py` starts from the Stage I EMA generator, uses `UNetDiscriminatorSN(1ch)` and `ShallowVGG19` with `Charbonnier + 0.1*FFT + 0.15*VGG + 0.005*GAN`, 25,000 updates, BF16, EMA 0.999, and selects minimum validation DISTS with an SSIM guardrail. To score a new run, substitute the run's `best.pt` for the packaged checkpoint.

The packaged weights are the original 60k EMA tensors. The training configuration digest identifies the original run and the configuration digest identifies the renamed packaged architecture. The sampler retains the original random seed namespace for identical crops. See [evaluation protocols](../../docs/EVALUATION.md) for offline and 8-bit results. The frozen DIV2K baselines sum the first layer’s RGB kernels to accept one grayscale plane. RGB perceptual metrics convert grayscale outputs and targets for feature extraction only.
