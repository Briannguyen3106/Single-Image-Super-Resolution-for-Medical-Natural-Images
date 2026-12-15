# MRI SRResNet: handoff and milestone plan

**Prepared:** 15 December 2026. **Status:** planning only; no MRI data downloaded, notebook delivered, model trained, inference run, or MRI score measured in this task.

This is the starting document for a new session implementing **SRResNet-MRI on IXI T1**. Read it before changing code. It records the existing recipe, the necessary medical-data adaptations, fair comparisons, milestones, and delivery requirements. Defaults below are project decisions proposed for implementation, not requirements quoted from the instructor or an established IXI SR benchmark.

## 1. Goal and authorized scope

Build a reproducible **single-image, two-dimensional, in-plane ×4 MRI super-resolution** pipeline. Train a new instance of the project's existing Modified SRResNet from scratch on IXI T1 slices. Compare it with Bicubic and the frozen natural-image SRResNet on identical held-out MRI pairs. Deliver the notebook, source, checkpoints, evaluation, latency/memory measurements, and a documented MRI demonstration.

The new work must preserve the current natural-image system. The web currently defaults to **SRGAN-Face**, the selected face-adapted 50k checkpoint. Do not replace its weights, repurpose its method key, or overwrite existing DIV2K/FFHQ results.

The present request authorizes this handoff and plan. It does not itself execute training, download a large dataset, publish a Kaggle dataset, or add MRI claims to the completed report. The next implementation session should build the planned artifacts; the user runs training cells on Kaggle, following the repository's execution rules. Do not request the same scope approval again for routine implementation of this plan. Material changes to the agreed recipe must be explained and recorded before a long run.

### Course requirements and project choices

| Item | Source and interpretation |
| --- | --- |
| End-to-end system; open data and preprocessing; adaptation; practical evaluation | Application Track requirements supplied by the user. Include inference latency, memory footprint, and task-relevant quality. |
| SRResNet and SRGAN; VGG/perceptual and adversarial training; ×4 | Topic requirements for the overall project, already addressed by the natural-image branch. This MRI milestone adds a reconstruction baseline, not an MRI SRGAN result. |
| DIV2K and IXI; PSNR, SSIM, LPIPS | Dataset/metric suggestions in the topic. The guidelines permit other appropriate datasets. Use IXI here to extend the medical-image scope explicitly. |
| T1 only, subject split, 2D slices, synthetic degradation | This plan's bounded first implementation; not an instructor-mandated preprocessing protocol. |
| Reports, slides, source code | Required deliverables for the overall project. Add MRI material only after corresponding evidence exists. |

The final claim must remain **synthetic in-plane SR of research T1 brain images**. It does not establish faster MRI acquisition, recovery of missing through-plane slices, k-space reconstruction, lesion detection, diagnostic safety, or clinical usefulness. IXI's source population is healthy subjects [R1].

## 2. Read these existing files first

Paths are relative to the repository root, `F:\Downloads\khu lap trinh\DeepLearning\project`.

| Purpose | Existing source |
| --- | --- |
| Collaboration and execution boundaries | [AGENTS.md](../AGENTS.md), [TEACHING_GUIDE.md](../TEACHING_GUIDE.md), [PROGRESS.md](../PROGRESS.md), [plainning.md](../plainning.md) |
| Official requirements versus group decisions | [PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md) |
| Research and implementation checks | [ENGINEERING_WORKFLOW.md](ENGINEERING_WORKFLOW.md) |
| Original complete training notebook | [lesson_24_msrresnet_baseline_kaggle.ipynb](../lesson_24_msrresnet_baseline_kaggle.ipynb) |
| Machine-readable original recipe | [SRResNet config](../submission/results/srresnet/config.json) |
| Generator to reuse without architectural changes | [local_sr/model_arch.py](../local_sr/model_arch.py) |
| Training history and baseline interpretation | [TRAINING.md](../submission/docs/TRAINING.md), [DATASET.md](../submission/docs/DATASET.md) |
| Evaluation definitions and implementation | [EVALUATION.md](../submission/docs/EVALUATION.md), [tools/evaluate_project.py](../tools/evaluate_project.py) |
| Metric assets, frozen checkpoint identities and old runtime | [quality_config.json](../submission/results/evaluation/quality_config.json), [quality_summary.json](../submission/results/evaluation/quality_summary.json) |
| Reader and session helpers to adapt, not execute against MRI unchanged | [tools/lesson24_reader.py](../tools/lesson24_reader.py), [tools/lesson24_session.py](../tools/lesson24_session.py) |
| Existing application and runner | [local_sr/app.py](../local_sr/app.py), [local_sr/inference.py](../local_sr/inference.py) |
| Output intake and report synchronization | [OUTPUTS.md](OUTPUTS.md), [REPORT_HANDOFF.md](REPORT_HANDOFF.md) |

Some submission documentation is an older snapshot. Use the machine-readable recipe and current source to resolve training details; use the current progress/handoff for product status. Never run the old notebook as-is on MRI: its DIV2K identity checks, uint8 reader, `/255` conversion, paths, and resume discovery are domain-specific.

### Source identity at handoff time

| File | SHA256 |
| --- | --- |
| `local_sr/model_arch.py` | `81d8adb669377b43ac133c0e056acae07c719d64292d7bd5cf989a4410358669` |
| `submission/results/srresnet/config.json` | `6d3767d25854a49f2b1e1f347003045306a07d871f416ffe7a78e9e92f96665d` |
| `lesson_24_msrresnet_baseline_kaggle.ipynb` | `38968ee330a8a38395692b10dd0ad6d3d06a6bd3ab643c62f214f10069239ec5` |
| `tools/evaluate_project.py` | `8e441d5511366d917a997cf17059759c2516b3046b6765d3f80ab442a82439d0` |

Recompute these before implementation; a changed file is not automatically invalid, but requires a deliberate diff. The architecture derives from BasicSR commit `b638e0e09efa150293423adab6f47a335fb8cd1a`; retain the existing Apache-2.0 attribution. Do not confuse a source-file SHA with the `implementation_sha256` in the training config, which fingerprints a different serialized source bundle.

## 3. What SAME setup means

Keep the **network, initialization policy, loss, optimizer, schedule, effective batch, patch sizes, training precision, and update budget** matched to the completed natural-image SRResNet. MRI necessarily changes the data adapter, normalization, and split. Record those changes explicitly; do not describe the whole pipeline as byte-identical.

| Setting | Natural baseline | Required MRI baseline |
| --- | --- | --- |
| Architecture | BasicSR Modified SRResNet, no BN | Same class and forward pass; not a ResNet classifier |
| Residual blocks / features | 16 / 64 | 16 / 64 |
| Input/output channels | 3 / 3 | 3 / 3, replicate the same MRI slice into three channels |
| Parameters | 1,517,571 | Exactly 1,517,571 |
| Upscale | ×4 with two PixelShuffle ×2 stages and bilinear base skip | Identical |
| Initialization | From scratch, seed 0 | From scratch, seed 0; save initialization hash and environment |
| Loss | Mean L1 on unnormalized-in-ImageNet-space float image values in [0,1] | Same mean L1 on normalized MRI values in [0,1], target replicated in three channels |
| Optimizer | Adam | Adam |
| LR / betas / eps / weight decay | `2e-4` / `(0.9,0.99)` / `1e-8` / `0` | Identical |
| Schedule | Four cosine-restart periods of 250,000; restart weights all 1; minimum LR `1e-7` | Reuse the same scheduler class and update ordering |
| Successful optimizer updates | 1,000,000 | 1,000,000 for the full matched-recipe result |
| Effective batch | 16 LR–HR pairs | 16 LR–HR pairs |
| Patch LR / HR | 32×32 / 128×128 | Identical, aligned coordinates |
| Augmentation | Paired horizontal flip, vertical flip, transpose, each p=0.5 | Identical paired transforms; training only |
| Precision | IEEE FP32; TF32 off; no EMA | Identical; no AMP or EMA silently introduced |
| Validation / resumable save | Every 5,000 / every 1,000 updates in current notebook | Same update intervals; also save before an orderly session pause |
| Model selection | Maximum mean validation PSNR | Maximum validation PSNR with subject-level aggregation defined below |
| Data | RGB DIV2K; 750/50 plus official 100 | Full-resolution IXI T1; subject-disjoint train/validation/test |
| Cache | Lossless uint8 DIV2K pixels | Lossless float32 MRI arrays; no uint8 conversion for training/metrics |
| Sampling | Uniform source image with replacement and stateless sample index | Uniform training subject, then uniform eligible slice, then uniform valid paired crop; deterministic sample index |

The patient-balanced sampler and subject-macro selection are explicit MRI adaptations. They prevent subjects with more retained slices from dominating the study. Keep them identical for every future MRI-trained comparator. The original DIV2K model is a frozen cross-domain reference, not evidence of a controlled comparison with identical datasets.

Do not add VGG, discriminator, geometry loss, perceptual loss, pretrained natural weights, face supervision, gradient clipping, or a changed backbone to this first MRI training recipe. A one-channel network, 2.5D stack, or 3D network would be a separately named experiment with different parameter counts and training costs.

FP32 and seed 0 do not guarantee bitwise reproduction across different PyTorch/CUDA versions. Record the actual Kaggle environment and initialization digest. Use the same initialization artifact for any future matched MRI runs. The completed natural-image run remains historical evidence, not a new repeated-seed experiment.

## 4. Comparison design

Evaluate the following methods on **the same MRI test subjects, slices, normalized LR tensors, HR targets, and metric implementation**:

| Method | Weights/data | Role |
| --- | --- | --- |
| Bicubic-float ×4 | Fixed interpolation, no training | Conventional reference |
| SRResNet-DIV2K | Existing frozen best995k | Tests transfer of the natural-image model to MRI |
| SRResNet-MRI | New from-scratch IXI model, selected only on MRI validation | Main new result |

The existing frozen SRGAN and SRGAN-Face may be added as clearly labeled out-of-domain references if useful. They are not required, must not select the MRI checkpoint, and must not be presented as MRI-trained GANs. Training a new MRI SRGAN is a later decision.

Natural-model scores on DIV2K and MRI-model scores on IXI must appear in separate dataset blocks. Their absolute PSNR/SSIM/LPIPS values cannot rank the datasets or isolate the effect of architecture. The meaningful primary contrast is **new MRI SRResNet versus Bicubic and frozen DIV2K SRResNet on identical MRI test cases**.

Use the existing natural checkpoint:

`outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/best.pt`

SHA256: `be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664`; expected selected step 995,000. A failed hash or architecture check stops evaluation. Do not accidentally use the SRGAN G145k or face50k weights as the natural SRResNet comparator.

## 5. Dataset acquisition and identity

**Default:** the original IXI **T1** NIfTI archive, from [the IXI project](https://brain-development.org/ixi-dataset/) [R1]. The project describes approximately 600 healthy-subject scans across three hospitals and supplies several modalities under CC BY-SA 3.0. The exact usable T1 subject count must come from the downloaded inventory, not an assumed count of 600.

Use only T1 for the first run. Do not silently combine T1/T2/PD, use labeled JPEG exports, replace the source with IXITiny, or treat several modalities of one subject as independent patients.

Prefer preparing data on Kaggle and attaching a prepared dataset to the training notebook; there is no need to download all raw volumes to this Windows computer. Before choosing a Kaggle mirror, verify its source archive, modality, resolution, subject IDs, license, completeness, and whether preprocessing has already occurred. If provenance is incomplete, use the official archive. Keep any prepared dataset private unless the user requests publication.

TorchIO has an existing IXI downloader/loader implementation [R2]. Its source exposes a T1 archive MD5 (`34901a0593b41dd19c1a1f746eac2d58`) and modality-specific download logic. Treat this as a cross-check from that inspected source, not as a checksum personally verified against downloaded bytes. Pin the dependency/source revision before reuse; compute SHA256 of the actual archive and every extracted volume. Do not copy its generic extraction logic without checking archive path safety. A small resized IXITiny derivative is not a substitute for the native-resolution source.

Required acquisition record: official landing URL, resolved archive URL, retrieval date, archive bytes/MD5/SHA256, extraction member list, per-volume SHA256, modality, raw subject identifier, scanner/site when available, original license/acknowledgment, and a provenance record for any mirror. Preserve source files read-only. Honor attribution and applicable share-alike terms for redistributed derived data; do not relabel source data as solely project-owned.

## 6. Subject split and leakage prevention

Create and freeze the subject split **before slice extraction, patch generation, augmentation, or fitted preprocessing**.

1. Parse the stable IXI patient identifier from the `IXI` numeric ID, not the complete scan filename. Group repeated scans, all modalities, and all derived arrays from that ID together.
2. Inventory and apply documented file-level QC. Quarantine corrupt/nonfinite/unsupported files with a reason; do not silently drop them. If more than one T1 scan exists for a subject, apply a predetermined selection rule or retain all within that subject's assigned split.
3. Default split: site-stratified **70% train / 15% validation / remaining 15% test**, split seed **42**. Within each site sort patient IDs, shuffle deterministically, take `floor(.70*N)` train and `floor(.15*N)` validation, with the remainder test. Explicitly handle tiny/unknown-site strata before freezing; do not discard them silently.
4. Save the exact IDs and site counts in `split.json`. No file, subject, or decoded duplicate volume may span partitions. If duplicates link distinct patient IDs, resolve the duplicate group before freezing the split.
5. Every slice and crop record inherits its subject's split. Reject any preparation job that tries to split a flat list of slices randomly.

This estimates performance on new subjects from represented sites. It is not a held-out-hospital test or a guarantee of population representativeness. Record demographics if supplied, without collecting additional identifying data. Never tune on the test set or select thresholds by looking for better test scores.

## 7. MRI preparation contract

The following is a **proposed deterministic adapter**, not an already validated implementation. Freeze its version/hash after M3 QC, before training or final test. Changing it creates a new prepared-data identity and invalidates direct continuation of the old run.

### 7.1 Read volume and preserve coordinates

- Load NIfTI with NiBabel. Read scaled values through `get_fdata(dtype=np.float32)`; do not apply header slope/intercept a second time [R3].
- Inspect shape, units, voxel spacing, affine, qform/sform, dimensionality, and finite values. Reject an unsupported 4D/time-series input rather than silently selecting a frame.
- Use `as_closest_canonical` to reorder/flip axes toward RAS+; save the original and canonical affine and axis transform [R4]. This does not perform registration, deobliquing, or isotropic interpolation.
- Use planes along canonical array axis 2. Call them canonical axial-like slices when obliquity remains; record it. Do not claim a physical axial reconstruction from uncorrected oblique data.
- No registration, N4 correction, skull stripping, isotropic resampling, or learned preprocessing in the first baseline. These introduce additional methods and can alter the target.
- For each slice, remove only right/bottom array pixels needed to make the two in-plane dimensions divisible by 4. Record the removed rows/columns and resulting coordinates. Do not enlarge every HR slice to an arbitrary common size.

×4 means four times the sampled resolution along each of two in-plane axes; the slice count and through-plane spacing stay unchanged. It is not ×4 along all three axes. Retain metadata needed to map outputs back to their prepared slice coordinates.

### 7.2 Generate the pair before cropping

For every eligible-size, modcropped raw float HR slice, create a raw float LR image with a **pinned Pillow mode-F `Image.Resampling.BICUBIC` resize to `(W/4,H/4)`**. Preserve the float output. Record Pillow version and exact resize behavior; add a constant/ramp/impulse fixture to check alignment and antialias behavior. Generate full LR slices before drawing training crops.

This is a precisely defined synthetic MRI degradation, not a simulation of an MRI acquisition. The project's official DIV2K LR files were supplied externally; do not assert that their kernel implementation is byte-identical to this newly generated MRI pipeline. All MRI comparators must consume these exact saved LR arrays. A Fourier/k-space truncation degradation would be a separate future protocol, not an interchangeable source of pairs for this run.

### 7.3 Normalize from LR only

Use one intensity mapping per subject/selected volume, with bounds calculated from its **LR input volume**, never from its HR target or from an SR output:

1. Gather finite positive raw-LR voxels across all dimension-valid slices of that volume. Use exact NumPy percentiles with `method='linear'` at 0.5 and 99.5 percent to obtain `a,b`.
2. If there are no such voxels or `b <= a`, quarantine the volume and log the reason. Do not invent a default normalization that hides invalid data.
3. Apply the same `clip((x-a)/(b-a),0,1)` transformation to raw LR and raw HR. Store `a,b`, clipped fractions, source hash, and transform version. Negative interpolation overshoot is handled by this same clipping, not an extra unrecorded operation.
4. Cache the normalized single-channel arrays as lossless **float32**, for example `.npy` shards/memmaps. Expand to three equal channels only when preparing tensors. Do not divide these arrays by 255 again.

Degradation precedes clipping/normalization in this protocol; clipping is nonlinear, so resizing an already clipped HR image is not assumed to reproduce the saved LR. Verify pair construction against its raw source, not against that incorrect commutation assumption.

At evaluation and later inference, normalization must use exactly the information available from the LR volume. Do not normalize each result separately to make its contrast match HR. A future single-slice upload mode needs its own declared input-only normalization contract; it cannot silently replace the volume-based benchmark pipeline.

### 7.4 Slice eligibility and foreground

Default: keep all dimension-valid slices whose normalized LR has at least **10% of pixels above 0.05**, and whose paired HR supports a 128×128 crop. Derive eligibility solely from the LR input. Retain a manifest row for excluded slices and its reason. These thresholds are provisional preprocessing choices; inspect representative training subjects at M3, freeze them once, then apply the same rule to all partitions without inspecting model scores.

Do not select only attractive central slices or manually remove difficult test slices. Do not label this intensity foreground rule as a brain segmentation. Save foreground fractions for audit. Train with uniform valid paired crops; any later foreground-biased crop sampler is a recorded recipe change, not an invisible optimization.

For a useful secondary evaluation, derive a foreground bounding rectangle from the LR `>0.05` mask, map it to HR coordinates by ×4, expand by 8 HR pixels on each side, and clip to the valid image bounds. Store this rectangle once per case. Use it identically for every method. It measures an intensity-selected region, not verified brain tissue. Report full-FOV metrics as primary; the region metrics expose whether empty background is dominating scores.

### 7.5 Sampling and tensor interface

Use a stateless SHA256 mapping of `(sampling_version, seed, global_sample_index)` to subject, slice, crop coordinates, and augmentation decisions. The namespace must be MRI-specific. For update `t`, the next sample cursor is `t*16`, unaffected by DataLoader prefetch. Preserve the dedicated loader RNG used in the existing session helper.

Training tensors: LR `[16,3,32,32]`, HR `[16,3,128,128]`; channels are identical copies of one slice, **not neighboring slices or three modalities**. Use the same spatial augmentation for LR and HR. Transposes/flips are permitted for the paired image-reconstruction baseline; do not interpret them as anatomically labeled left/right findings. Evaluation uses unaugmented full slices.

## 8. Kaggle implementation and resource policy

Fork/adapt the existing training workflow into `training/mri_sr/`; do not edit the completed natural notebook to point at MRI. Expected notebook: `srresnet_ixi_t1_x4_kaggle.ipynb`, self-contained with embedded local source/version hashes, following the face notebook's packaging pattern without inheriting its losses.

- Use one T4 at `cuda:0`. A T4×2 allocation is acceptable but does not automatically combine VRAM or activate distributed training.
- Keep installed Kaggle PyTorch if compatible; inspect and record Python, Torch, torchvision, CUDA, cuDNN, NumPy, Pillow, NiBabel, and LPIPS versions. Pin preparation dependencies; do not upgrade the whole environment during a resume.
- Use FP32 G/gradients/Adam, TF32 disabled, deterministic cuDNN policy matching the old notebook, and no EMA. Reuse the original model initialization and scheduler source.
- Start with batch16, patch32/128, two CPU workers, pinned memory, and prefetch2. Decode/cache on CPU; never load all subjects on the GPU. Shard/memmap single-channel arrays to avoid duplicating float data three times on disk.
- If batch16 does not fit, use FP32 microbatch accumulation with effective batch16. Scale mean losses correctly and take exactly one optimizer/scheduler step per effective batch. Record this execution change. No BN makes this more compatible, but numerical equality still needs a tolerance check.
- Cache read-only Kaggle Inputs to Working only when needed, verify fingerprints before reuse, and validate array dtype/shape/range on load. Do not reuse the DIV2K uint8 cache directory for MRI.
- Default session budget **9 hours**, with at least 120 seconds reserved for atomic saving/export; increase the reserve if measured export time requires it. This differs from the old notebook's 10.5-hour session cap but not its training recipe.
- Include validation and export in the wall-time estimate. If validation cannot finish before the deadline, save a pending-validation state and resume that exact evaluation before further updates.

The full matched run is **1,000,000 successful updates**, or 16,000,000 training pairs sampled with replacement. This is a crop-exposure budget, not a statement that the two datasets contain equally many independent examples. Do not promise completion within one Kaggle session. At M5 measure throughput and full-validation cost, then estimate total hours and session count. If the user chooses a shorter budget, name/report it as a shorter run; do not compress the four-period schedule and call it the same setup.

Prepare LPIPS assets offline using the already recorded versions: calibrated `weights/v0.1/alex.pth` SHA256 `df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0`, and AlexNet backbone `alexnet-owt-7be5be79.pth` SHA256 `7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02`. Locate them through the installed LPIPS package and Torch hub cache, verify the actual files, and include an assets manifest in the Kaggle Input. Do not require an Internet download halfway through validation or copy face-guidance FAN/VGG weights into this L1-only training recipe. LPIPS remains evaluation-only.

## 9. Configuration and run identity

The implementation must materialize a versioned config rather than rely on notebook globals. Required core fields:

```yaml
# Planned configuration contract; not an existing runnable config.
kind: mri_msrresnet_ixi_t1_v1
dataset: IXI_T1
task: synthetic_2d_inplane_x4
model: MSRResNet_noBN
channels: 3
channel_adapter: repeat_same_slice_3ch
features: 64
blocks: 16
scale: 4
initialization: scratch
seed: 0
split_seed: 42
effective_batch_size: 16
lr_patch: 32
hr_patch: 128
train_loss: L1_mean_float_0_1
optimizer: Adam
lr: 0.0002
betas: [0.9, 0.99]
eps: 0.00000001
weight_decay: 0
total_updates: 1000000
scheduler_periods: [250000, 250000, 250000, 250000]
scheduler_restart_weights: [1, 1, 1, 1]
minimum_lr: 0.0000001
precision: IEEE_FP32
ema: false
validate_every: 5000
save_every: 1000
selection: max_subject_macro_full_FOV_PSNR
```

Also include source/initialization hashes, archive identity, subject-split hash, slice-manifest hash, normalization version/hash, degradation version, actual preprocessing settings, augmentation/sampling version, evaluator version, and environment. Derive run identity from the effective scientific configuration; session number/time budget belongs in a session record, not a new scientific run each time Kaggle restarts.

## 10. Fresh run, resume, and user instructions

These are controls the **new notebook must implement**. They are not instructions to execute an MRI notebook that already exists today.

| Situation | User action after the notebook is delivered |
| --- | --- |
| Prepare data | Run the preparation notebook with Internet if fetching official data, or attach the verified raw IXI Input. Inspect its final audit summary. Save prepared output. |
| First training session | Attach prepared IXI dataset and offline evaluation assets; select T4; set `ACTION='train'`, `RESUME_FROM=None`, `SESSION_HOURS=9.0`; run the delivered notebook. |
| Time-budget pause | Save the Kaggle version/output. Attach the latest output plus the same prepared dataset/assets to the next session; set `RESUME_FROM='auto'`; leave scientific config unchanged. |
| More than one eligible continuation output | Stop with candidate run IDs/hashes; require an explicit path. Deduplicate a raw folder and ZIP only if their `last.pt` bytes match. Never choose by unrelated filename or latest timestamp alone. |
| Training finished but final evaluation pending | Resume `last.pt` and finish the pending evaluation; do not initialize a new model or take extra training updates. |
| Downloaded results | Give the assistant the ZIP path. Intake verifies hashes, run/config/data identity, update counters, CSV coverage, best/last, and completion flags. |

Never use `best.pt` to continue training. `last.pt` must contain model, Adam, scheduler, Python/NumPy/Torch CPU/CUDA RNG states, successful update count, next sample index, selected-best metadata, config/data/source hashes, and pending evaluation state. Serialize RNG in a format compatible with safe `weights_only=True` loading. Save atomically at optimizer boundaries; keep the previous complete checkpoint until replacement succeeds.

Resume discovery must accept only the new MRI run kind and matching identities. Never pick natural SRResNet, SRGAN, face, or text ZIPs from `/kaggle/input`. Missing/ambiguous/incompatible resume input must fail visibly; it must not silently switch to a fresh run. Keep the same scientific environment for exact continuation or record and validate an intentional migration.

Define `paused`, `complete`, and `error` separately. Complete means the update target and final held-out report both finished. `paused` exports resumable state; an exception is not a normal pause. Use attempt counters separately if needed, but FP32 training should stop on a nonfinite loss/gradient instead of silently skipping updates or applying a damaged Adam step.

## 11. Validation and checkpoint selection

Run a step0 sanity evaluation, then validate every5k and at the final update. Evaluate **all eligible slices from every validation subject** at full prepared resolution. A fixed gallery of a few images is only for viewing; it is not the validation dataset.

The selection score is the arithmetic mean of subject PSNRs, where each subject PSNR is the arithmetic mean of its per-slice full-FOV PSNRs. Each subject has equal weight. Lower MSE across pooled voxels and PSNR of that pooled MSE are different statistics; do not substitute them silently. Record slice-macro means as secondary for readers comparing with older image-macro tables.

Save PSNR, SSIM, LPIPS, per-case rows, per-subject rows, site summaries, coverage, and fixed same-coordinate previews. Select maximum subject-macro PSNR; ties retain the earlier checkpoint. LPIPS is not the selection criterion for this L1 baseline. Do not tune against test metrics or use the face branch's70/20/10 score.

Validation jobs need a signature containing checkpoint digest, evaluator/data identities, split, and region protocol. Reuse completed chunks only when the signature matches. Never mix rows from different checkpoints or declare complete when some subjects failed. Report explicit failures and coverage; they must be resolved or accounted for before acceptance.

## 12. Final quality evaluation

Freeze best selection on validation, then run the three required methods on **all eligible slices of all test subjects**, with no augmentation. Report exact subject and slice counts per site. The MRI test is newly constructed; it is not an official IXI SR test split.

### Primary metrics, matched across methods

| Metric | Required definition |
| --- | --- |
| PSNR ↑ | Float32 prediction clamped to[0,1], reference in[0,1], MSE accumulation in float64, `data_range=1`; full prepared FOV without border shaving. |
| SSIM ↑ | Reuse project full-map Gaussian SSIM: window11, sigma1.5, K1=.01, K2=.03, data range1; identical channel and boundary handling for all methods. |
| LPIPS ↓ | LPIPS-Alex v0.1, exact existing calibrated/backbone weight hashes, RGB-shaped tensors mapped to[-1,1] [R5]; report as a natural-feature perceptual proxy on MRI. |

Keep targets as repeated grayscale and score raw three-channel outputs consistently for all neural comparators. Do not average RGB channels only for the new model while leaving natural-model output unchanged. Record channel disagreement because the repeated-gray target does not force output channels to agree perfectly. A grayscale display or a grayscale secondary metric may use the channel mean **for every method**, under a separately named protocol; it cannot replace the scored raw tensors silently.

Compute Bicubic directly on normalized float LR with the pinned resize operator, then replicate its single-channel output. Do not route MRI metrics through the web's uint8 Pillow RGB Bicubic or downloaded8-bit PNGs. Neural evaluation likewise must accept normalized float input directly: the existing `SRRunner.run` assumes uint8 and `/255`, so adapt/reuse the tensor forward and tiling math, not its uint8 boundary.

LPIPS requires an RGB interface but is not validated here as anatomical or diagnostic accuracy. Do not claim that low LPIPS proves correct anatomy. PSNR/SSIM also measure reference agreement, not clinical utility. The source HR is the available native IXI image, not an unobserved ideal scan.

For the three metrics, report subject-macro mean and subject-level spread; keep per-slice/site summaries. Compute paired differences against Bicubic and frozen SRResNet-DIV2K. If confidence intervals are included, bootstrap **subjects** with a fixed seed, not thousands of correlated slices as independent patients. Keep the foreground-rectangle results separate from full-FOV results. Do not combine MRI and DIV2K scores into one average.

Use full-slice FP32 inference where memory permits. For tiling, begin from the existing LR core192/halo48 and verify tiled-versus-full agreement on bounded cases for the MRI weights and natural comparator. Freeze a common inference policy; preserve raw float predictions through metric computation and clamp once. No JPEG/PNG round trip, output-specific contrast matching, registration, or SR-dependent ROI is allowed.

If a mathematically exact reconstruction produces infinite PSNR, define/report it explicitly rather than turning it into a fabricated finite score. Handle unsupported SSIM/LPIPS dimensions consistently; the eligibility dimensions should already avoid these cases.

## 13. Latency and memory

Measure the new model rather than copying baseline timings because the parameter count matches. Benchmark all compared methods on the **same device, tensor shapes, precision, and tiling policy**. Do not compare a T4 timing to an RTX2050 timing as model speed evidence.

Reuse the old benchmark's two warmups and five timed repetitions as the minimum matched measurement; report median/P95 with the small repetition count disclosed. Include representative actual prepared MRI sizes and optional shared LR64²/128²/256² shapes. Synchronize CUDA around timing and reset peak memory counters. Log allocated/reserved CUDA peaks, process RSS, parameters, checkpoint/tensor bytes, and GPU/runtime versions. Measure cold load separately.

Separate model inference from NIfTI decode, orientation/normalization, cache reads, PNG creation, and HTTP. If a web/volume end-to-end timing is reported, label it separately. Store raw timing rows and measurement boundaries. Benchmark numbers are not yet available at handoff time.

## 14. Milestones and acceptance gates

All stages start **not implemented**. A milestone is complete only with saved evidence; writing source is not the same as running it. No PSNR target or training duration below is an instructor-mandated threshold.

| Milestone | Work | Required artifact/evidence | Gate before proceeding |
| --- | --- | --- | --- |
| M0 — Freeze scope and recipe | Read this file and actual old code; record the unchanged architecture/optimizer/schedule and explicit MRI adaptations. | `training/mri_sr/README.md`, effective config, source/provenance hashes, fair-comparison matrix. | Defaults are internally consistent; any material deviation is resolved before training. |
| M1 — Acquire IXI T1 | Code the downloader or verify a Kaggle mirror; hash archive/volumes; preserve license. | Source manifest, license/attribution, inventory and exclusion log, actual disk/cache estimates. | Correct modality, original resolution, identifiable subjects and sites; no undocumented derivative. |
| M2 — Freeze patient split | Group scans by stable patient ID, resolve duplicates, stratify sites with seed42. | Subject lists, site counts, split hash, duplicate/leakage audit. | No subject or duplicate group crosses train/validation/test. |
| M3 — Prepare LR/HR | Implement scaled NIfTI loading, orientation, modcrop, raw float degradation, LR-only normalization, eligibility, cache, and manifests. | Preparation notebook/source, prepared arrays, slice manifest, QC previews, normalization records, final audit JSON. | Shape/float/range/alignment/foreground checks pass; actual subjects/slices/bytes disclosed; protocol frozen before model scores. |
| M4 — Deliver training package | Adapt notebook/session handling, deterministic sampler, safe checkpoints, evaluator, source embedding and offline assets. | Self-contained Kaggle notebook, input manifest, static audit and meaningful contract tests. | Architecture/count/L1/Adam/scheduler identity verified; no uint8 path; no accidental natural/face checkpoint resume; interrupted evaluation and resume handled. |
| M5 — Prove execution and estimate budget | User runs bounded functional checks and representative throughput/validation/export measurements on T4. | Environment record, bounded forward/backward and save/resume evidence, memory and hours/session estimate. | No nonfinite values/OOM; resumed next samples/LR/Adam match uninterrupted control within declared tolerance. Test remains unopened. |
| M6 — Train the matched baseline | Run1M successful updates across resumable sessions; full validation every5k; select by validationPSNR. | Atomic last/best, training/validation histories, per-case rows, session exports and hashes. | No recipe drift/leakage; all required validation complete; best may be earlier than1M and is not forced to last. |
| M7 — Evaluate and compare | Freeze best; evaluate required methods on all test cases; benchmark on common hardware. | Test per-slice/per-subject/site CSV, summary JSON, paired comparison, previews, latency/memory raw rows. | Coverage exact; aggregate means recompute from CSV; full-FOV and ROI protocols separated; unsuccessful comparisons reported honestly. |
| M8 — Deliver MRI application and report | Add a separate MRI input/processing mode, source/checkpoint package, instructions and concise report results. | Working demonstration, setup/data/model/evaluation docs, result tables/figures, updated handoff and submission manifest. | Current natural mode unchanged; MRI preprocessing/metadata preserved; claims match synthetic research task and measured evidence. |

M5 is an engineering integrity gate, not a search through many tuning recipes. Run it in a separate clearly marked check or preserve its state only if it exactly matches the frozen full-run recipe. Never include a changed-recipe pilot in the main1M history. After the throughput estimate, the user can judge whether the matched full budget fits their deadline. Do not report an unmeasured runtime estimate as a measured result.

If the MRI model fails to beat Bicubic or frozen natural SRResNet on the prespecified MRI evaluation, report that outcome and inspect preparation/training correctness. Do not pick a different test subset, keep rerunning test to select a model, or invent a numeric success threshold after observing results. A valid evaluation is required even when it does not show superiority.

## 15. Planned file organization

These paths are **future artifacts**, not files claimed to exist today. Keep new work isolated and give them stable names:

| Planned location | Contents |
| --- | --- |
| `training/mri_sr/` | README, config, model-source attribution, data preparation/reader, workflow, evaluation, notebook builder, contract tests and audit tools. |
| `training/mri_sr/prepare_ixi_t1_kaggle.ipynb` | Official-source/mirror intake, split and deterministic pair preparation; prints final summary, writes detailed logs. |
| `training/mri_sr/srresnet_ixi_t1_x4_kaggle.ipynb` | Self-contained training/resume/validation/export workflow. |
| `data/IXI/` or verified Kaggle Input | Raw/prepared source and metadata; actual layout and licenses recorded in manifests, not committed large data. |
| `deliverables/kaggle/mri_sr/` | Prepared input/offline assets metadata and delivery/audit JSON; avoid unnecessary duplication of large archives. |
| `outputs/runs/srresnet_mri/<run_id>/archives/` | Original immutable session ZIPs. |
| `outputs/runs/srresnet_mri/<run_id>/sessions/` | Intake manifests, extracted session payload, checked summaries. |
| `outputs/runs/srresnet_mri/<run_id>/inference/` | Selected inference checkpoint plus source/step/config/hash manifest. |
| `outputs/evaluation/mri/<evaluation_id>/` | Frozen evaluation config, per-case and subject CSV, summary, figures and benchmark. |
| `docs/runs/` | Factual MRI run record after training results are received. |

Keep pipeline logs in these folders and print only progress needed by the human and one final machine-readable summary. The assistant should inspect saved summaries/audit failures, not consume every training batch log. Never overwrite the current report/slide sources with an old submission builder.

The completed export must contain source hashes/config, split and prepared-data identities, initialization identity, model weights, resume state, best selection record, histories, validation/test coverage, environment, licenses, checksummed export manifest, and a `final_summary.json` stating status, runID, step, target, best step, pending evaluation, resume requirement, and whether the web changed. Do not put huge raw volumes into each training-session ZIP.

## 16. Application handoff requirements

MRI serving is a separate optional domain mode, for example `srresnet_mri`; do not send it through the natural-image uint8 endpoint without a deliberate adapter. Initially support a prepared LR NIfTI volume or a manifest-backed float slice, so inference can reproduce volume-level normalization. Preserve affines, crop offsets, slice order, and intensity-transform provenance; display grayscale with an explicit shared window. A PNG screenshot upload cannot recover lost scanner intensities or orientation.

For a volume export, reconstruct the prepared stack without inventing excluded slices. Define handling of ineligible slices before release, such as deterministic Bicubic passthrough with a processing mask; preserve native-sized coordinate coverage and update the output in-plane affine spacing correctly. Round-trip coordinate checks are required. If only slice outputs are delivered, state this and do not pretend to support a metadata-correct full-volume export.

Use all three predicted channels for the primary scored outputs; a clinical-looking grayscale preview may use a documented channel mean. The MRI branch must not introduce false color in the viewer or hide normalization behind an independently auto-windowed result. Do not advertise diagnosis. Add the MRI checkpoint to the submission only after its source/config/hash and reproduction instructions are verified.

## 17. Final completion checklist

- [ ] New instance of the same noBN16/64/3-channel ×4 generator, trained from scratch; initialization provenance saved.
- [ ] Effective batch16, FP32, L1, Adam and four-period1M schedule match; every adaptation is disclosed.
- [ ] Official/mirror IXI T1 provenance, native resolution, license, subject/site counts and hashes verified.
- [ ] Patient-disjoint split fixed before slicing; duplicate scans/slices cannot cross it.
- [ ] Float-valued, input-derived normalization and pair generation reproduce exactly; no `/255` mistake or hidden resampling.
- [ ] Resume restores Adam/scheduler/RNG/sample cursor and pending validation; no fresh fallback on an error.
- [ ] Full validation and final patient-disjoint test complete; checkpoint chosen without test feedback.
- [ ] Bicubic, frozen DIV2K SRResNet and trained MRI SRResNet evaluated on identical MRI inputs/targets.
- [ ] PSNR/SSIM/LPIPS, per-subject/site counts, paired differences and fixed-coordinate previews saved; LPIPS interpretation bounded.
- [ ] Common-device latency/memory measured for MRI; no copied or cross-device speed claim.
- [ ] New MRI mode has a reproducible input contract; natural web mode and its default remain intact.
- [ ] Source/checkpoint/result manifests, report/slide updates, setup instructions and handoff agree with actual results.

There is **no MRI result to quote yet**. Do not reuse DIV2K or FFHQ numbers as MRI scores.

## 18. Prompt for the next working session

> Work in `F:\Downloads\khu lap trinh\DeepLearning\project`. Read AGENTS.md, PROGRESS.md, plainning.md, TEACHING_GUIDE.md, and docs/MRI_SRRESNET_HANDOFF.md. Implement the IXI T1 2D in-plane ×4 SRResNet plan, beginning with M0–M4. Preserve the natural-image application and completed runs. Reuse the existing noBN16/64 three-channel generator, L1/Adam/FP32, effective batch16,32/128 crops, four250k cosine periods and1M total updates. Train the new model from scratch; do not initialize it from SRGAN or SRGAN-Face. Build subject-disjoint, site-stratified data splits before slices; retain float MRI data and the input-only normalization contract. Prepare code and self-contained Kaggle notebooks; do not execute training or publish datasets automatically. Distinguish completed audits from future checks. Report blockers from actual source/runtime/data evidence. Deliver the T4-ready audited package and user steps; the user runs the training notebook. Do not reopen the already-decided scope for routine implementation choices.

## 19. Research references and what they support

Sources checked15December2026. These establish source data, software behavior, and interfaces; the normalization thresholds, sampling, splits, budget, and milestones above are project defaults, not protocols endorsed by these sources.

- **[R1] IXI official dataset:** https://brain-development.org/ixi-dataset/ — modality choice, NIfTI source, approximate cohort/site description and CC BY-SA3.0 attribution. Fetch actual archive counts instead of assuming the approximate cohort size.
- **[R2] TorchIO IXI implementation:** https://github.com/TorchIO-project/torchio/blob/main/src/torchio/datasets/ixi.py — inspected existing acquisition/loader code, modality URLs/checksums, and distinction between IXI and IXITiny. Pin a concrete revision before reuse. No external downloader code was executed for this handoff.
- **[R3] NiBabel NIfTI documentation:** https://nipy.org/nibabel/nifti_images.html — scaled image loading and header slope/intercept behavior.
- **[R4] NiBabel orientation documentation:** https://nipy.org/nibabel/image_orientation.html — affines, axis conventions, and canonical reordering/flipping; not a registration procedure.
- **[R5] Official LPIPS repository:** https://github.com/richzhang/PerceptualSimilarity — Alex v0.1, three-channel interface and[-1,1] normalization. It does not establish clinical validity for MRI.
- **[R6] BasicSR architecture source:** https://github.com/XPixelGroup/BasicSR/tree/b638e0e09efa150293423adab6f47a335fb8cd1a — attribution/provenance already pinned in the existing local architecture. The executed project recipe is the local config/notebook, not a guessed current upstream YAML.

Do not substitute a3D MRI SR tutorial or a modern pretrained restoration network and call it the same SRResNet experiment. Reusing the audited project architecture/training code plus a medical-data adapter is the chosen path for a fair, executable extension.
