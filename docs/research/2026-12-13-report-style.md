# Academic report style review

The user requested removal of question-led introductions and headings throughout
the English report on 13 December 2026. The official title supplied in the user's
image is **Single-Image Super-Resolution for Medical/Natural Images**. The reported
implementation remains natural-image super-resolution; medical experiments have
not been conducted.

## Examples consulted

- [Stanford CS231n project guidance](https://cs231n.stanford.edu/project.html):
  final reports use a paper-style presentation with methods and experimental analysis.
- [Stanford CS230 project guidance](https://cs230.stanford.edu/project/):
  report coverage includes data, methods, results, analysis, and references.
- [Experimenting with Image Priors in Super-resolution CNNs, CS231n 2022](https://cs231n.stanford.edu/reports/2022/pdfs/6.pdf):
  an actual student super-resolution report, reviewed for organization and direct
  technical prose rather than as a source of experimental evidence.

These examples inform editorial choices only. Their page limits, grading rules,
and course policies are not requirements for IT3320E.

## Applied changes

- Removed italic questions at the start of chapters and the introductory question list.
- Expressed motivation, objectives, scope, and contributions as declarative prose.
- Renamed question-form headings using direct subject names.
- Rewrote the conclusion as findings, limitations, and future work.
- Updated the cover and PDF metadata to the official project title.
- Preserved the seven-part logical sequence and all recorded experimental evidence.

The final PDF is rebuilt and checked locally. No training, inference, benchmark,
or notebook execution is needed for these editorial changes.

## Figure revision following user review

The SRResNet figure now shows the complete generator and a separate residual-block
panel. The SRGAN figure identifies the reused generator, VGG conv5_4 supervision,
loss weights, discriminator channel/spatial progression, and classifier. These are
drawn from `local_sr/model_arch.py` and the executed
`submission/source/training_executed/srgan/source_models.py`, including the actual
Modified SRResNet variant rather than the original paper architecture.

The application diagram uses non-overlapping nodes and connectors. Face examples
are rebuilt from the original saved preview image regions with separate margins
for method names and image IDs. The adaptation-chart legend is placed above the
plot to avoid obscuring the LPIPS trajectory. Original output files are preserved.

The baseline quality chart is redrawn directly from the original 201/81 JSON
history records as three metric rows and two model columns, with shared metric
scales and checkpoint markers. Loss/learning-rate plots are also redrawn as
vector figures with larger type. No values are recomputed or interpolated and no
model is executed; the original history and source figures remain unchanged.

## Source-figure revision after further user review

The user explicitly preferred existing scientific illustrations when available.
The original SRGAN Figure 4 was downloaded and its embedded generator and
discriminator JPEGs extracted without redrawing. These now replace the two custom
model illustrations in the report. Captions identify them as reference
architectures; a comparison table and the method text give the actual project
variant (3x3 outer kernels, no generator BN, bilinear image shortcut, and the
five-pair discriminator with FC 100 and logit output). This supersedes the earlier
custom architecture-diagram choice described above.

Primary sources inspected:
- https://arxiv.org/pdf/1609.04802v5 (Figure 4 and Sections 2.1/3.2)
- https://basicsr.readthedocs.io/en/latest/_modules/basicsr/archs/srresnet_arch.html
- https://basicsr.readthedocs.io/en/latest/_modules/basicsr/archs/discriminator_arch.html

The official BasicSR documentation was checked against the project source at its
pinned revision. Reference-source bytes and extraction details are preserved in
[sources/report_figures](sources/report_figures/README.md).

Application, baseline, and face comparison panels now use 20-pixel white gutters
between 256-pixel cells and dedicated label margins. The script and report audit
check that all sampled image-row gutters are entirely white. Crops, model output
pixels, dataset IDs, and metrics are unchanged. No model execution is involved.
