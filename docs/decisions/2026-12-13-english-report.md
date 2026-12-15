# English course report in LaTeX

## Authorization and audience

On 13 December 2026 the user approved adapting the Intro Data Science report flow,
then requested the complete English report in `submission/report/`. The user
provided the cover example, four student names/IDs, course IT3320E, and instructor
Trần Văn Đặng, and explicitly allowed obtaining the official HUST logo online.

The report is written for an Introduction to Deep Learning instructor: explain
the learning task, architecture/objectives, training, and evidence-based result
interpretation. The application establishes end-to-end implementation. These are
editorial priorities, not invented grading weights or an official rubric.

## Implemented structure

Introduction → Related Work → Problem Formulation → Data Preparation → Methods
and Implementation → Experimental Results and Discussion → Conclusion.

- Main file plus one LaTeX file per chapter; separate cover, abstract, references.
- Ten included figures: emblem, two original reference architecture panels, one application diagram, learning
  curves, aligned baseline crops, face trajectory/examples, real application example.
- The app example uses recorded DIV2K0193 outputs and is labeled training data.
- All dependencies needed to compile figures are local to the report directory.
- `prepare_figures.py` reads stored metrics/images; no models are executed.
- A supporting fixture UI screenshot is retained but is not used as a quality figure.

The 20k adaptation is reported as validation evidence with a landmark/perceptual
trade-off. The original run selected best0; the product uses last20k. The 100-image
comparison and RTX 2050 benchmark remain attributed to original baselines. No 50k
result, held-out G20k test, or G20k benchmark is invented.

## Validation

The 28-page PDF was compiled with pdfLaTeX, including T5 font encoding for names.
Static and PDF checks cover 12 TeX sources, 37 labels, 11 references, 10 included figures,
asset hashes, selected numerical values, all four student IDs, and unresolved refs.
The final compiler log has no overfull boxes or missing glyphs. All 28 pages were
rendered and visually inspected, including cover, tables, image comparisons and
appendix. `submission/report/validation.json` pins the final PDF and source hashes.

No notebook cells, training, model inference or benchmark were run for writing.
Source/checkpoint synchronization elsewhere in `submission/` remains pending.

## Editorial revision

The official title is Single-Image Super-Resolution for Medical/Natural Images.
Question-led chapter openings and the introductory question list were removed.
Following further user review, Figures 5.1/5.2 reuse the two original SRGAN Figure 4
panels, extracted directly from the paper PDF. Captions and Table 5.1 distinguish
the reference architectures from the actual Modified SRResNet/VGG-style variants.
The original PDF, extracted JPEGs, and provenance are retained under
`docs/research/sources/report_figures/`.

Application, baseline, and face comparisons have 20-pixel white gutters between
256-pixel image cells. Six image-row gutter regions pass the pixel checks. The
latest 28-page PDF was rendered in full; architecture/table/comparison pages were
also inspected at full page size. Numerical evidence is unchanged.
See [style review](../research/2026-12-13-report-style.md) for sources and rationale.
