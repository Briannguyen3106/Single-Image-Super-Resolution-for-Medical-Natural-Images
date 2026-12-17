# IXI T1 single-image super-resolution

Run these commands from the repository root after installing the evaluation dependencies.

~~~sh
python -m training.mri_sr.prepare_ixi --data-root data/IXI
python -m training.mri_sr.train_srresnet --no-step0-val
python -m training.mri_sr.evaluate_mri --srresnet-mri models/srresnet_mri_2d.pt
python -m training.mri_sr.evaluate_deployed --h5-path data/IXI/prepared/ixi_t1_x4.h5 --srresnet-2d models/srresnet_mri_2d.pt --out-dir outputs/evaluation/mri/deployed
~~~

Preparation downloads the archive if absent, splits by subject and writes HDF5. Training reads that file and automatically resumes from the selected run directory. Each pair contains one grayscale LR plane and its matching HR plane. The generator uses one input and one output channel. Training uses 60,000 updates, validation every 10,000 and checkpoint saves every 5,000. To score a new run, substitute `outputs/runs/srresnet_mri/single_image_v1/best.pt` for the packaged checkpoint.

The packaged weights are the original 60k EMA tensors. The training configuration digest identifies the original run and the configuration digest identifies the renamed packaged architecture. The sampler retains the original random seed namespace for identical crops. See [evaluation protocols](../../docs/EVALUATION.md) for offline and 8-bit results. The frozen DIV2K baselines sum the first layer’s RGB kernels to accept one grayscale plane. RGB perceptual metrics convert grayscale outputs and targets for feature extraction only.
