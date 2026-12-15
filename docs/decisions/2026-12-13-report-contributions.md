# Course-focused contributions and team layout

The user requested that the report's Contributions section reflect the work
relevant to Introduction to Deep Learning rather than a list of application
features or reproducibility files.

The revised section identifies four completed contributions:

1. SRResNet reconstruction training followed by SRGAN generator/discriminator
   training with pixel, VGG-feature, and adversarial objectives.
2. A DIV2K comparison using PSNR, SSIM, LPIPS, and aligned examples to analyze
   the reconstruction/perceptual trade-off.
3. Generator-only face adaptation with frozen landmark-heatmap supervision,
   assessed through structural and perceptual measures.
4. End-to-end deployment and measured baseline inference latency/memory.

The first, second, and fourth items align with the documented Application Track
and Topic 28 requirements in [PROJECT_REQUIREMENTS](../PROJECT_REQUIREMENTS.md).
Face adaptation is a completed project extension. These are editorial priorities,
not a new grading rubric or a claim of novel network architecture. Attribution
of reused architectures remains in Related Work and Methods.

The objectives paragraph is shortened to avoid repeating the contributions.
The cover follows the supplied layout: Project team heading, Student ID on the
left, Student name on the right, and a borderless table containing the four
previously supplied team members. No individual roles are assigned.
Course, course code, and instructor follow the team table, as requested in the
subsequent cover-layout instruction.

During the layout revision an assistant compilation overlapped with a VS Code
build and corrupted the generated root auxiliary file. The corrupted cache was
preserved under `build/aux_collision_backup/`, and clean auxiliary data restored.
Assistant verification builds now use an isolated output directory; only the
completed PDF and SyncTeX files are copied to the user-facing location. The audit
accepts an explicit compiler-log path and rejects incomplete/fatal builds.
