# Notebook25 delivery plan

Goal is a self-contained Kaggle MSRGAN notebook,400k GAN updates from best995k, with optimized data IO and exact continuation. User runs all cells and models.

## Throughput checkpoint

- Blocking first steps completed. Read project guidance, optimized Lesson24 and fixed recipe. Pack verified source checkpoint and existing references.
- Independent workstreams use candidate directories a/b. Parent owns pretrain pack, docs and final verification. No shared candidate writes.
- Shared mutable state is serialized only in final selection and a complete G/D iteration. No worker edits Lesson24.
- Smallest safe decomposition is one owner per full candidate. Setup, validation, training and resume share invariants.

## Arena phases

1. Frame completed. Contract is tmp/lesson25_contract.md.
2. Fan out running. Candidates a/b build independent artifacts. Model families required by skill unavailable, both inherit available model.
3. Cross-judge pending. A different model vendor is not available in this environment. Use independent same-model correctness review and label that limit.
4. Pick pending. Read both candidates and grade each criterion below.
5. Graft pending. Port only accepted improvements into adopted candidate.
6. Verify pending. Read notebook, AST/schema check, pure fixture checks; no cell/model/training/benchmark execution.

## Selection rubric

| Criterion | Passing evidence |
| --- | --- |
| Recipe and provenance | Compatible G keys, D128, differentiable VGG conv5_4, exact losses/FP32/Adam/schedule, source metadata |
| IO and runtime | Reader24 kept lossless/on-demand, no scans/preflight, bounded validation, no duplicate baseline inference |
| Continuation correctness | Fresh vs GANresume, full paired state, dirty guard, pending validation, sampler/scheduler/RNG |
| Metrics and checkpoint choice |50IDs/protocol kept, minLPIPS best, rawG losses, atomic commits and export of committed state |
| User workflow | Vietnamese notebook, small pretrainInput, reuse dataInput, source ambiguity fails clearly, T4 path |
| Reproducibility | Deterministic builder, emptyoutputs, rerunnable static/fixture checks, sources match executed code |

Git writes currently fail because .git is read-only. Do not request repeated approval or modify Git by another route.

## Completion

Selected B after independent same-model comparison. Grafted clear loss/LR records and transactional baseline state. Full notebook/static-schema/source checks and 15 new pure fixtures plus 8 inherited-reader fixtures pass. No ML execution. Separate-vendor review unavailable. Source comments cleaned with legal/API notes retained. Git index remains read-only. Final evidence is docs/reviews/2026-11-22-lesson25-delivery.md.
