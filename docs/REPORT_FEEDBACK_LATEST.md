# Checklist feedback mới nhất — review 7,8/10 (28 mục)

Nguồn: `Pasted text(6).txt`, bản phản biện PDF 41 trang; mã F01–F28 dưới đây **thuộc riêng đợt phản biện này**, khác mã của đợt 7,5/10 trong `REPORT_FEEDBACK_CHECKLIST.md`. Reviewer chưa kiểm tra code, checkpoint, rubric hay các ràng buộc nộp chính thức. Mục tiêu của nhóm là Application Track, dịch vụ local ×4 cho Natural RGB và từng lát T1 MRI, người dùng tự chọn mô hình, xem trước và tải PNG. Không suy rộng feature similarity thành chất lượng chẩn đoán.

Trạng thái: `VERIFIED` = đã đối chiếu nội dung với claim/nguồn và có bằng chứng tương ứng; `NEEDS FURTHER WORK` = còn thiếu bằng chứng, không thể giải quyết trọn vẹn bằng diễn đạt; `REVISION IN PROGRESS` = đã sửa nhưng còn bước kiểm tra cuối; `AGREED ON APPROACH` = phương án chốt, chưa thực hiện; `NOT REVIEWED` = chưa xác minh. Các vị trí tra cứu theo tên section để tránh lỗi số trang sau khi build lại.

## Inventory và tiêu chí hoàn thành

| ID | Feedback nguyên nghĩa / vấn đề | Vị trí và hành động | Ưu tiên | Trạng thái |
|---|---|---|---|---|
| F01 | Phạm vi MRI chưa nhất quán: benchmark ba lát nhưng web lặp một lát ba lần | Offline adjacent-slice benchmark and single-upload replication are distinguished throughout; the service demo verifies function only, not quality. F14 is separately excluded by the user. | MAJOR | VERIFIED |
| F02 | Objectives chưa nói từng thực nghiệm trả lời câu hỏi gì | Objectives connect paired reconstruction, perceptual trade-off, portrait adaptation, cross-slice MRI context and service measurements. | MODERATE | VERIFIED |
| F03 | Related Work thiếu tổng hợp theo hạn chế được giải quyết/giới hạn còn lại | Related Work synthesizes the limitations addressed by interpolation, residual learning, learned features, adversarial learning, landmark guidance and MRI context. | MODERATE | VERIFIED |
| F04 | LPIPS đo paired perceptual similarity, không chứng minh human preference; PSNR–LPIPS chỉ là proxy của perception–distortion | Ch.3 Reconstruction Criteria phân biệt rõ ba ý; không tuyên bố MOS hoặc perceived quality tuyệt đối. | MODERATE | VERIFIED |
| F05 | Mô hình toán ban đầu chỉ đúng với RGB (3→3), trong khi MRI khác ý nghĩa kênh và là 3→1 | Chapter 3 defines general input/output channels and specifies natural RGB, 2D MRI and adjacent-slice 2.5D MRI. | MODERATE | VERIFIED |
| F06 | Ill-posed chưa nối đủ rõ với prior, lựa chọn loss và khả năng sinh sai chi tiết | Ch.3 trình bày hai HR khác nhau có cùng LR, dẫn sang học prior, texture hợp lý chưa chắc đúng ảnh gốc. | MODERATE | VERIFIED |
| F07 | Residual learning cần cơ chế identity path và Jacobian; phân biệt residual block với bilinear global skip | §4.3.1 có Jacobian `I + ∂F/∂z`, không hứa loại bỏ vanishing gradient; pixel-space skip cho base image khác block skip. | MODERATE | VERIFIED |
| F08 | Giải thích 16 blocks, 64 channels, update budget, Adam beta, loss weights; không xem hệ số như độ quan trọng hoặc đã tối ưu | Chapter 4 documents the BasicSR architecture, 16 blocks/64 features, update counts, Adam betas, schedules, loss weights and lack of an optimality sweep. | MODERATE | VERIFIED |
| F09 | Thiếu qualitative comparison trên test natural images; reviewer muốn 3–4 ảnh gồm kiến trúc, texture, chữ/hoa văn, artifact, cùng vùng/cỡ | Figures use identical crops/scale and LR, Bicubic, SRResNet, SRGAN and HR; the extension adds Face on the same regions. Crop provenance is recorded. | MAJOR | VERIFIED |
| F10 | Vì sao SRGAN SSIM thấp hơn Bicubic dù LPIPS tốt hơn? Không được quy riêng cho adversarial | §4.5.3 giải thích sai lệch texture/structure so với HR và khác biệt objective lẫn checkpoint criterion. | MODERATE | VERIFIED |
| F11 | Face ablation confounded bởi dữ liệu, objective, bỏ adversarial, retention, schedule/precision và budget; cần test 20k matched budget nếu còn, hoặc hai run chỉ khác heatmap | Matched 20k heatmap versus no-heatmap control is reported, with 3.1% lower NME and 4.6% higher LPIPS for heatmap. Paired bootstrap for baseline/20k/50k uses 5000 identical test cases. FP16 versus BF16 and missing control per-case records prevent a causal claim. Optional archived-control re-evaluation requires FFHQ test data and checkpoint; strict causal isolation requires a matched rerun. | MAJOR | NEEDS FURTHER WORK |
| F12 | Cần ngưỡng guards, HR coverage, SR failure statistics, sample inclusion và quy tắc khi HR không có điểm hợp lệ | All 225000 HR landmarks covered. SRGAN 2 failed points on 1 case; Face20k/50k/control 0. SRResNet 8 failed points from aggregate (1--8 affected images); report does not invent an exact affected count. Successful-point SRGAN NME remains 0.03062. Guards and inclusion rules documented. | MODERATE | VERIFIED |
| F13 | Default SRGAN-Face không suy từ việc thắng mọi metric | §4.6 và Ch.6 giải thích default là product choice ưu tiên landmark cho người xử lý portrait; người dùng tự chọn SRResNet (fidelity), SRGAN (feature similarity/texture), SRGAN-Face (landmarks). Không chọn tự động, không claim tối ưu chung. | MAJOR | VERIFIED |
| F14 | Quan trọng nhất: so 2D one-slice, 2.5D replicated và 2.5D adjacent trên chính cùng test set để quyết định phù hợp với web | §5.4 mô tả đúng rằng 25.673→25.054 dB trên 60 lát lựa chọn không thể so thẳng với 26.16 dB 2D trên 7059 lát. `training/mri_sr/evaluate_deployed.py` chuẩn bị phép đánh giá chung (FP32, uint8 như PNG, subject-macro CI) và ảnh lỗi. **Thiếu HDF5 và checkpoint 2D 60k ở máy này; chưa có kết quả, không đổi model mặc định MRI.** | MAJOR | NEEDS FURTHER WORK |
| F15 | FFT loss cần normalization, smoothing, reduction, weighting, phase; lý do Stage II bỏ SSIM/thêm VGG+GAN | Exact orthonormal rfft2, smoothed complex residual, reduction, phase sensitivity, and Stage II objective/SSIM guard documented; no claim that dropping SSIM alone improves quality. | MAJOR | VERIFIED |
| F16 | VGG nhận grayscale chuyển RGB thế nào, normalization và tổng hợp layer; tại sao shallow MRI thay deep natural | Actual implementation uses replicated grayscale, ImageNet normalization, equal L1 weights on conv2_2 POST-ReLU (in-place ReLU in next block) and conv3_4 PRE-ReLU. Rationale is local feature support, not anatomy validation. | MODERATE | VERIFIED |
| F17 | MRI loss ablation thiếu reconstruction-only 25k và full-loss 25k để đủ 2×2 factorial | Two recorded 25k arms are valid; the 20k deployed row remains separate. The full-loss 25k validation endpoint is not a test score. Original HDF5, exact full-loss 25k EMA state and reconstruction-only 25k run/export are required. evaluate_feedback.py validates checkpoint step, loss weights, initialization and matched config; the report presents measured test endpoints only; missing factorial arms remain explicitly tracked here. | MAJOR | NEEDS FURTHER WORK |
| F18 | Làm rõ protocol từng MRI metric, tránh suy DISTS thấp thành anatomical truth; full-FOV SSIM không được liệt kê nếu không báo cáo | Full/FG-ROI protocol, SSIM Gaussian window/constants, DISTS grayscale replication, LoG HFEN kernel and normalization, grayscale FSIM, AlexNet LPIPS v0.1 and subject macro/bootstrap documented against implementation. | MODERATE | VERIFIED |
| F19 | Thiếu bảng MRI training recipe: Adam betas, batch/patch, schedule, EMA, validation, precision, D updates | Recipe table from checkpoint metadata (seed, crop, batch, Adam, warmup/cosine, EMA, BF16 forward/FP32 loss, validation, G/D ratio). | MODERATE | VERIFIED |
| F20 | Phải có bằng chứng chạy app Natural và MRI thực tế: input, model, output, comparison, size | Ch.6 có hai screenshot thật, JSON `report_demo.json`, `mri_report_demo.json`, PNG download xác minh. Natural 192×128→768×512; IXI019 64×64→256×256. Đây là functional demo, không phải benchmark quality. | MAJOR | VERIFIED |
| F21 | Benchmark runner/architecture cũ không đại diện full service; cần actual runner và end-to-end API | Actual five learned service models timed with 2 warmups + 10 repeats per model (50 timed total), same respective input, RTX 2050, FP32; actual runner and HTTP-upload-to-PNG samples stored in service_latency_all_models.json. Scope excludes cold start/browser paint. | MODERATE | VERIFIED |
| F22 | Lý do halo 48; kết nối convolution receptive field và chỉ giữ core; audit hai kích thước không đảm bảo mọi ảnh | Receptive-field radius bound 1+32+1+1/2+1/4+1/4=35 LR pixels; halo 48, core-only writeback, two-size numerical audit, no universal equivalence claim. | MODERATE | VERIFIED |
| F23 | Conclusion cần tổng hợp điều hiểu được, không nhắc lại toàn bộ abstract | Ch.7 nêu shared architecture/training objective, khác domain confounded bởi nhiều yếu tố, lựa chọn theo nhu cầu. | MODERATE | VERIFIED |
| F24 | Cố định commit/tag thay vì chỉ branch main; xác minh file và checkpoint | Base Git revision, model/evidence SHA256 and content-addressed working-tree source snapshot are verified. Final commit/tag still must be created by the team; .git is read-only in the execution environment. Exact source manifest does not pretend to be a Git commit. | MODERATE | NEEDS FURTHER WORK |
| F25 | Failure cases phải có cả face adaptation tăng NME, natural text/geometric artifacts và MRI vùng khó | Natural text/edge artifacts and face preview ID65040 shown. Full 5000-case extreme ID68808 (NME 0.07137 to 0.13356, LPIPS 0.06817 to 0.15776) quantified; original image not in archive. MRI adverse crop IXI363 already shown; all-test adjacent-slice worst-3 ranking ready with --roi-psnr-only, pending original HDF5. This does not require F14 or PIQ. | MODERATE | NEEDS FURTHER WORK |
| F26 | Khoảng trắng ở một số trang, table 6.4 tách trang, table 4.7/5.1/5.2/Appendix chữ nhỏ; kiểm lại layout | Tables split into readable panels or shortened labels, floats adjusted and chapter spacing reduced. Final 44 pages rendered and visually inspected; no overflow, missing glyphs or unresolved references in final compilation. Chapter boundary whitespace remains intentional. | MINOR | VERIFIED |
| F27 | Linear Thinking ở §4.3, 4.6 và 5.3: problem → rationale → mechanism → implementation → evaluation → interpretation | Natural and MRI sections follow problem, rationale, mechanism, recipe, evaluation, interpretation. Domain-based outline maintained. | MODERATE | VERIFIED |
| F28 | Thuật ngữ natural RGB/face adaptation, viết tắt FOV/HFEN/DISTS/EMA/BF16, ngưỡng 0.7703; capitalization | Natural RGB and face adaptation terminology, FOV/HFEN/DISTS/EMA/BF16/FAN, guard 0.7703, heading capitalization checked. | MINOR | VERIFIED |

## Current revision status and continuation (2026-12-17)

F14 is explicitly outside this revision. No 2D/replicated/adjacent web-quality comparison is being performed. F01 is addressed by a scope distinction; F25 ranks adverse cases in the original adjacent-slice protocol independently.

### Run when the original IXI HDF5 is available

Original prepared `ixi_t1_x4.h5` must contain the original held-out 60 subjects and 7059 slices. The script refuses unmatched checkpoint endpoints. These jobs write a final atomic `completed.json` receipt and print only a completion event; inspect the final receipt/result, not live logs.

```powershell
python -m training.mri_sr.evaluate_feedback --h5-path data/IXI/prepared/ixi_t1_x4.h5 --out-dir outputs/evaluation/mri_feedback_preflight --preflight-only
python tools/run_completion_job.py --name mri-f25 -- python -m training.mri_sr.evaluate_feedback --h5-path data/IXI/prepared/ixi_t1_x4.h5 --out-dir outputs/evaluation/mri_feedback_f25 --batch-size 8 --roi-psnr-only
```

F25 produces per-slice, per-subject CSV, JSON and three worst distinct-patient cases by GAN-minus-SRResNet FG-ROI PSNR. It uses the actual Stage I/II EMA checkpoints and the original BF16 float inference, not the web replication protocol. PIQ and LPIPS are not required for this ranking. Synthetic shape/ROI tests and actual checkpoint BF16 inference passed; the original IXI test set has not yet been run.

For F17, use the original training environment (PIQ, LPIPS, h5py, CUDA BF16 and pretrained feature weights). The local machine currently lacks PIQ and nibabel. If the 25k full-loss checkpoint and reconstruction-only endpoint are available, run:

```powershell
python tools/run_completion_job.py --name mri-f17 -- python -m training.mri_sr.evaluate_feedback --h5-path data/IXI/prepared/ixi_t1_x4.h5 --out-dir outputs/evaluation/mri_feedback_f17 --batch-size 8 --rec-only-25k PATH_TO_RECONSTRUCTION_ONLY_25K --full-25k PATH_TO_FULL_LOSS_25K
```

Optional `--vgg-only-25k` and `--gan-only-25k` rerun the two available matched endpoints if the exact checkpoint files are supplied. If no reconstruction-only checkpoint exists, train Stage II with the original Stage I checkpoint and original recipe, changing only the two factorial weights to zero. Run this on the training server (not a different precision or reduced budget):

```bash
python -m training.mri_sr.train_srgan --h5-path data/IXI/prepared/ixi_t1_x4.h5 --pretrain-g models/srresnet_mri_25d.pt --run-dir outputs/runs/mri_stage2_rec_only_25k --degradation bicubic --perceptual shallow_vgg19 --perceptual-weight 0 --gan-weight 0 --total-updates 25000 --batch-size 32 --resume auto
```

Use the exact 25k EMA `last.pt`, not the validation-selected `best.pt` unless its recorded update is exactly 25000. The evaluator refuses wrong budgets/loss/config/init hashes. Do not place validation values into test cells or substitute the 20k model for 25k.

### Independent evidence completed

- `submission/results/web/service_latency_all_models.json`: 50 actual timed HTTP samples with 50 corresponding runner measurements, plus warmups; five learned models.
- `submission/results/face50k/feedback_paired_analysis.json`: 10000 stratified paired bootstrap draws on 5000 faces; detector counts and numerical full-test worst cases.
- `submission/results/evaluation/div2k_qualitative.json`: qualitative crop provenance and checkpoint hashes.
- `submission/report/source_snapshot.json`: frozen source/evidence content hashes; regenerate after changes.
- Full test suite collection blocked by missing nibabel. Remaining tests: 88 passed, 3 skipped (17.21s). Two additional focused MRI feedback tests passed (18.29s). Original MRI checkpoint metadata and BF16 synthetic forward + exact ROI PSNR checked.

When all evidence is final, run `python submission/report/freeze_source_snapshot.py` and `python submission/report/check_report.py`. The report audit checks source, model and evidence hashes and the compiled PDF. The user must commit and tag the verified final revision using Git locally; do not represent a dirty working tree as a committed revision.

## Editorial policy (2026-12-17)

The report emphasizes the delivered application, results and architecture-level trade-offs. Operational blockers (missing archived artifacts, unfinished factorial arms and required follow-up runs) stay in this internal checklist. The report identifies measured protocols, checkpoint steps and comparisons accurately; it does not imply a complete factorial or an isolated causal effect.

## Domain-specific web selection (2026-12-17)

Natural: SRResNet, SRGAN, SRGAN-Face (default), Bicubic; MRI: SRResNet-MRI (default) and SRGAN-MRI only. Actual browser checks verified hidden options do not render, selection can be multi-model, default resets on domain change, and SRResNet-MRI ran the IXI019 sample successfully. Report explains the MRI reconstruction-fidelity priority using the existing adjacent-slice benchmark, without claiming web-quality rankings or performing F14. MRI demo figure uses a crop of the new selector and the actual downloaded PNG plus LR/HR from the same job.
