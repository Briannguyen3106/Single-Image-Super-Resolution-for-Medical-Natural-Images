# Goal

Deliver self-contained Notebook25 for400k MSRGAN updates from best995k. The user executes the notebook.

## Shape selected

LR is float32 RGB[B,3,32,32]. G returns[B,3,128,128], D returns[B,1], VGG conv5_4 returns[B,512,8,8].
The generator extracts the optimized Lesson24 reader, G, metric and bounded validation code by AST.
It replaces setup, dual-network lifecycle, training and export. No project imports are required on Kaggle.
One STATE owns committed GAN progress. TRAINING_DIRTY blocks saving an incomplete G/D pair.
Fresh best995k initialization and GANresume are separate input paths. Entry checks source ambiguity before extracting images.

Build the Lever produced a deterministic generator with --check. Model the Domain keeps one committed iteration and one checkpoint schema.
Architect compared a new runtime module imported into Kaggle against a self-contained notebook. The notebook wins because the user only uploads one .ipynb and the supplied Inputs.

## Decisions

- Reuse exact TrainingImageStore class and exact MSRResNet class from currentLesson24.
- Keep source sampler namespace lesson24 to preserve identical stateless crops for the same seed/index.
- Extract VGG features from the supplied80MB weights and build only torchvision feature layers. No classifier is constructed on the local-feature path.
- Keep LPIPS lazy and resident after first validation. Reconstructing it every5k would repeat weight loading and initialization.
- Reuse the suppliedBicubic cache only after sourcebestSHA, manifest/catalog/protocol checks. Freshvalidation0 runs once to create currentpreview. No separate baselineG forward later.
- Pin historicalrecipe to b638e0e and log004. Discriminator code provenance separately records8d56e3a, with128 used atconstruction.
- G loss differentiates throughVGG(SR). HRfeatures use no_grad. D uses oldfake.detach, has separate real/fakebackward, and stays train mode as reference.
- Keep rawG output forlosses, noEMA/AMP/extraobjective. OnebatchedCPU loss transfer beforecommit.
- Export reads full committedlast fromdisk even after interruptedRAM. It does not callcheckpoint_payload.

## Verification performed

Both generator render and --check succeeded. Notebook contains19cells and9codecells with emptyoutputs/execution_count.
All codecells compile without executing them.
Ten checks pass in verify_candidate.py. They cover unchangedreader/G AST, missing/ambiguous input, allowlistedZIP extraction, absolute/traversal/symlink rejection, staticG/D gradient boundaries and diskbasedexport.
A fixture exposed Windows rootedZIP paths that Path.is_absolute alone misses. The extractor now rejects anyanchor and the fixture passes.

## Limits

No notebookcell or MLmodel was executed. No forward/backward, training, benchmark, CUDAmemory or quality measurement was performed.
Source snapshots contain the implemented lifecycle/train/metric/validation/export functions, architecture and reader separately. Snapshot literals themselves are outside their own capturedtext.
The runtime still needs user execution onT4 to establish memory/speed and output quality.
The candidate does not modify oldnotebooks, sharedmodules, docs or finaldeliverables.
