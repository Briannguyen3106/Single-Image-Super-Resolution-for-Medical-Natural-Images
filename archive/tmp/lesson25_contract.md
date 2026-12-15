# Goal

Create a self-contained Vietnamese Lesson25 notebook for Kaggle T4 training MSRGAN400k from the project's MSRResNet best995k. Preserve all user files and Lesson24. User approved this notebook and recipe, asks optimized runtime and no repeated Lesson24 initial IO mistake. Do not execute notebook cells, ML models, forward/backward, training or benchmarks. Static checking and independent pure-data/CPU helper fixtures are allowed. No external writes/PR/push. `.git` is read-only here.

Read C:\Users\LENOVO\.agents\skills\poteto-mode\SKILL.md in full. Use available inherited model because skill model families are unavailable. You are forbidden from spawning subagents. Own your scoped artifact directly with review separation supplied by parent.

## Grounding

- AGENTS.md, PROGRESS.md, plainning.md, TEACHING_GUIDE.md.
- docs/research/2026-11-22-srgan-github-survey.md and docs/references/basicsr_msrgan_400k_audit.md.
- lesson_24_msrresnet_baseline_kaggle.ipynb is current optimized 19-cell source. Static extracted code in tmp/lesson25_grounding/cell_*.py. Do not print long repr constants SOURCE_IMPLEMENTATION_TEXT or EXECUTION_SOURCE.
- tools/lesson24_reader.py, tools/lesson24_session.py, tools/lesson24_counters.py; tools/sync_lesson24_reader.py. Reuse tested reader verbatim, avoid changing shared modules.
- outputs/srgan_reference_basicsr/source_b638e0e/ has historical G/helpers/VGG/losses/SRGANModel. Log train_004_MSRGAN_20200711_154512.log is runtime recipe authority, pinned commit b638e0e09efa150293423adab6f47a335fb8cd1a.
- outputs/code_audit/lesson18_reference/basicsr/archs/discriminator_arch.py has VGGStyleDiscriminator input128 at newer pinned commit8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a. Keep provenance accurate, adapted128 class corresponds log architecture. No silent EMA from newer recipe.
- Baseline best.pt: outputs/runs/srresnet/2a65e9aa59954cc4adfb4c6f0f0973e7/sessions/20261121T200233Z_u1000000/payload/best.pt. SHA256 be330ce803477c746a6e7a56a8880bc31bc3bbdf0aff236f1fcab9ce5b1b1664. Step995000. Parent prepares a small Input ZIP separately. Existing 3.78GB dataset ZIP reused.

## Artifact scope

Your candidate directory is supplied by parent. Write only inside it. Produce a deterministic build_lesson25.py generator and generated lesson_25_msrgan_kaggle.ipynb there, plus short rationale.md. Generator accepts --root PROJECT --output NOTEBOOK (optional --check welcome), reads root grounding files and embeds code, no model execution. Must not depend on candidate absolute paths after adoption. Python standard library for notebook generation, no nbformat required at generation. Output code self-contained without importing project helpers on Kaggle. Empty execution_count/outputs. Vietnamese explanatory Markdown, purpose before mechanisms and instructions. Keep generated code readable and minimal. Build source provenance metadata and exact source snapshots in run outputs. No need to modify docs, tests, old notebook, deliverables or root guidance.

## Named data shape and owners

LR batch float32 RGB[B,3,32,32]; HR/SR[B,3,128,128]; D logits[B,1]; VGG19 truncated conv5_4[B,512,8,8]. One STATE owns logical GAN run, step, validation pending, history, bestLPIPS, sampler cursor derived step*16. One G/D optimizer step pair forms one committed GAN iteration. Incomplete pair marks RAM dirty and may not save over committed last. Distinguish fresh/pretrain vs resumeGAN at entry. Resume must not accidentally select Lesson24 last.pt. Immutable source best995k SHA provenance. Each physical session gets own directory; same logical run across resumes. Pending validation resumes before any next training step.

## Fixed recipe

G exactly Lesson24 MSRResNet noBN B16F64x4, load model keys strict from best995k; do not mutate source. Fresh GAN gets new AdamG/D and schedulers and counter0. D VGGStyleDiscriminator128 random init. VGG19 ImageNet pretrained fixed weights, conv5_4 before ReLU, ImageNet mean/std, inputRGB0..1, featureL1mean. LossG = .01*pixelL1mean + 1*VGGfeatureL1mean + .005*BCEWithLogits(D(SR),ones). D loss realBCE+fakeBCE, no .005 multiplier. G first then D on old fake.detach; D stays train mode as source including BN updates, weights frozen only for G step. Both Adam1e-4 betas(.9,.99),eps1e-8,wd0. Both MultiStepLR milestones[50000,100000,200000,300000],gamma.5,total400000. FP32, same backend policy as24, no AMP/EMA/compile/extra losses/warmup. Check loss finite on single batched CPU transfer per iteration before commit. No whole-network gradient scanning each iteration. No clamp G for losses. HR VGG feature no_grad, SR VGG keeps graph. Release references to G graph before D backward and validation; don't retain graph. Avoid duplicate fakeG forward just for D.

## IO/performance and workflow contract

- Embed exact lossless on-demand uint8 npy/mmap reader24, reserve disk/RAM fallback, sample determinism and profiled counters. Keep seed/sample_index/crop policy inherited; documented namespace can remain lesson24 for comparable batches. 2workers,prefetch2,pinned memory,dedicated DataLoader RNG.
- No800-image header/content/hash/CRC scans, no eager full dataset decode/cache. No dummy/preflight model, no train smoke steps, no benchmark cell. Boundary guards for checkpoint metadata/schema/source hash are fine.
- Reuse same prepare_data logic and declared catalog/split identity. PNG data stays read-only. Never include dataset or decoded cache/VGG/LPIPSweights in export.
- RESUME_FROM=None for first session; 'auto'/explicit for later, EXPECTED_RUN_ID supported. G_PRETRAIN_FROM='auto'/'explicit' separate from resume. Fail ambiguity/missing sources early before dataset extraction; never fall back resume failure to fresh. Resolve Lesson25 zip or last.pt based on notebook-specific path/kind. Explicit wrong baseline resume must fail.
- Pretrain pack parent will place in deliverables/kaggle, small best.pt plus manifest and optionally already measured baseline/bicubic metadata. Auto best.pt scanning may select small pack only; checksum best995k once. ZIP source select only best needed, avoid whole baselineOutput extraction.
- Validation50 same protocol24 each5k, steps0 and400k. Fresh step0 at most once, resume committed skip. Bicubic metrics at most once per logical run. No repeat baseline G forward every validation, preserve baseline preview crops at step0 if useful. Reuse cached baseline metrics if safely provided, otherwise once fresh validation0 acceptable.
- Keep tiled inference implementation/halo48 and metrics24, GPU LR once/image, SR GPU→CPU once and pass existing SRtensor to LPIPS. CPU PSNR/SSIM overlap with GPU, bounded pending images. Lazy LPIPS, CPU fallback. VGGfeatures/gradients needn't occupy GPU during validation if releasing/reloading, ensure return eval/frozen VGG and training states; no accidental optimizer reset. Avoid unnecessary costly transfer if fitsT4.
- Best uses min meanLPIPS, not PSNR; preserve source baseline995k comparison and meanPSNR/SSIM. Save inferencebest separate, last always fullG/D/optimG/D/schedG/D/RNG/cursor/STATE/config/runtime/provenance. Optionally milestoneG for visual checks at50k/100k/200k/300k/400k only, no large every5k candidates unless justified. Keep history/provenance/sources across resumes, no repeat completed validation.
- Session budget10.5h from setup, reserve time for validation/save/export; same dirty/pending semantics24. RUN_LONG_TRAINING=False until user explicitly flips. Export function callable after interruption uses committed disk checkpoint, never serializes dirty RAM. ZIP_STORED and no testzip/readback/hash entireZIP on Kaggle; hash last stream once. Show download link.
- Output reports profile per session (waitbatch/cache counters/train wall), loss components, LR G/D and log firstupdate/every100. Do not label asynchronous host wall as GPUactive or claim unmeasured speedup. Record maxCUDA allocated/reserved when runtime is actually run.
- Rerun-safe critical setup: warn/guard against recreating learned weights in live dirty/advanced kernel; explicit resume path needed, not silent reset. Don't overengineer controllers.

## What to verify without running ML

Compile/AST all generated codecells, exact reader/model source compatibility, sources snapshots match executed code, constants/protocol, finite checks, G/D gradients boundaries, scheduler milestone counting, resume boundary state and pending validations; safe ZIP selection/extraction; static checks and independent helperfixture tests. No executing whole notebookcode in tests. Include simple pure helper functions extractable by AST where useful. Keep explanation of what is not runtime verified honest.

## Throughput checkpoint

1. Blocking first steps are grounding and this contract before candidate code.
2. Independent workstreams are isolated candidate directories, parent docs/tests; shared notebook writes serialize on adoption.
3. Shared mutable state is eliminated across candidates; final notebook owns a single committed iteration state.
4. Smallest safe decomposition is one code owner per complete candidate because setup/train/resume/validation share invariants. Parent independently reviews both and synthesizes one.
