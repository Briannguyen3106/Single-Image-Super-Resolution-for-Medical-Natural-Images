# Report: computational cost and method suitability

The user approved adding strengths, limitations, image suitability, and time/space
complexity to the English LaTeX report. This is a report revision, not a new
training or benchmarking task.

## Editorial changes

- Methods distinguishes shared generator architecture from training objectives
  and data. It explains expected architectural/reconstruction/adversarial/face
  strengths and limits without claiming component-wise causal evidence.
- Computational Cost derives dense-convolution operation scaling, distinguishes
  parameters from live activations/workspace, and separates training from
  inference. The fixed-scale generator is linear in input pixel area. Tiling
  bounds the processed GPU region but retains an image-sized host output.
- The analysis explicitly preserves equal theoretical inference cost for the
  shared generator; D/VGG/FAN belong to training or evaluation. Frozen networks
  still incur forward and, where needed, input-gradient computation.
- Discussion interprets existing measurements and avoids unsupported rankings
  by landscape/building/text/portrait category.
- Conclusion adds a compact method-selection table grounded in the existing
  DIV2K baseline results and FFHQ face validation evidence.

## Evidence and sources

Existing source/configuration descriptions in report Methods and measured data
in Results remain authoritative. No metric or checkpoint selection is changed.
No MAC/FLOP profiler, inference, benchmark, notebook cell, or training is run.

The convolution/space expressions are analytical derivations, not measured cost.
The model count, RTX 2050 measurements, and validation scope remain unchanged.

Primary context read for the discussion:

- [Ledig et al., SRGAN](https://arxiv.org/abs/1609.04802): objective-driven texture
  reconstruction and natural-image perceptual quality.
- [Blau and Michaeli, CVPR 2018](https://arxiv.org/abs/1711.06077): perception versus
  distortion. Added to the bibliography; its theoretical result is not treated
  as proof about LPIPS or every individual output.

Compilation uses an isolated output directory to avoid the earlier collision
with the user's VS Code build. Final checks and visual-review results are recorded
in `submission/report/validation.json` after the updated document is compiled.
