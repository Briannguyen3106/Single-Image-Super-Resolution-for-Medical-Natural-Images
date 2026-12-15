# Report aligned with the completed SRGAN-Face checkpoint

The user requested a complete report review against the current face-adapted
model, then specified that the narrative should use the completed 50k model
without retaining the 20k checkpoint as a comparison baseline.

## Naming and scope

The main display names are SRResNet, SRGAN, SRGAN-Face, and Bicubic. SRGAN-Face
denotes the existing generator adapted for 50k cumulative face-training updates;
it does not claim a new architecture. Iteration counts identify configuration or
selection, rather than acting as primary model names. API/checkpoint identifiers
are preserved. The report retains the user's current cover formatting.

## Updated evidence

- Abstract, problem definition, splits, training schedules, selection policy,
  results, suitability, conclusion, appendix, figures, and reproducibility notes
  now use the completed run `45341c03c2e84c50ca440e91`.
- The final natural-image table contains all four methods on DIV2K official100.
- The face table compares SRGAN with SRGAN-Face on FFHQ test5000. It does not
  substitute validation results or infer missing SRResNet face-test scores.
- Selection is based on the prespecified normalized 70/20/10 validation score
  with structural guards. Best is50k, score0.836499; test is not used to select it.
- The validation trajectory is extended to50k. Historical phases are represented
  only as parts of the learning process, not a separate 20k-model comparison.
- Face previews use saved best50k test outputs65000_LR12 and65003_LR32. The
  application illustration uses saved real50k HTTP/CUDA outputs from a DIV2K0518
  training crop; no matched HR was supplied in that job.
- Source hashes, checkpoint SHA256, final CSV means/partitions, selected score,
  figure provenance, and white gutters are checked by the report audit.

## Interpretation

Test-face NME decreases40.1% relative to SRGAN while face LPIPS increases55.1%.
Natural-image LPIPS increases8.8%. The intended use prioritizes facial structural
consistency in images containing people; evidence comes from aligned FFHQ faces.
The report does not guarantee identity/expression preservation, correct recovery
of every face, or unchanged sharpness of backgrounds. Higher LPIPS is a cost,
not a perceptual-quality improvement.

## Remaining work

Held-out50k testing is complete. A standardized SRGAN-Face latency/memory
benchmark and synchronization of the packaged source/checkpoint snapshot remain
outstanding. Existing RTX2050 baseline measurements and functional HTTP job
times are not reassigned as a50k benchmark. No notebook, model forward, training,
or benchmark is executed while editing the report; preparation reads existing
JSON/CSV/PNG outputs only.

Report helper documents are updated to prevent later sessions from restoring
obsolete20k claims. Original output archives and the previous report revision
are preserved. Compilation and visual-review results are in
`submission/report/validation.json`.
