import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const pkgArg = process.argv[2] || "/tmp/pptx_tool/node_modules/pptxgenjs/dist/pptxgen.cjs.js";
const outArg = process.argv[3] || path.dirname(fileURLToPath(import.meta.url));
const { default: PptxGenJS } = await import(pathToFileURL(path.resolve(pkgArg)));

const here = path.dirname(fileURLToPath(import.meta.url));
const results = path.resolve(here, "../results");
const figures = path.resolve(here, "../report/figures");
const tmpImgs = "/tmp/slide_imgs";

const readJson = async (f) => JSON.parse(await fs.readFile(f, "utf8"));
const nat = await readJson(path.join(results, "evaluation/quality_summary.json"));
const face = await readJson(path.join(results, "face50k/final_report.json"));
const faceAbl = await readJson(path.join(results, "face_ablation/summary.json"));
const mri = await readJson(path.join(results, "mri/summary.json"));
const mri2d = await readJson(path.join(results, "mri/ablation_2d_vs_25d.json"));
const bench2050 = await readJson(path.join(results, "evaluation/face50k_benchmark/benchmark_summary.json"));
const bench4090 = await readJson(path.join(results, "evaluation/rigorous_benchmark_rtx4090.json"));

let mriStage2Abl = null;
try {
  mriStage2Abl = await readJson(path.join(results, "mri/ablation_vgg_vs_gan.json"));
} catch {
  // Optional ablation added after training completes
}

const pptx = new PptxGenJS();
pptx.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pptx.author = "Project 28 — HUST IT3320E";
pptx.title = "Single-Image Super-Resolution for Medical & Natural Images";

const C = {
  ink: "14283A",
  slate: "476071",
  teal: "176A71",
  ruby: "A71930",
  paper: "FAFCFD",
  pale: "ECF3F6",
  tealSoft: "DDF0EF",
  border: "D5E1E6",
  white: "FFFFFF",
};

let slideCount = 0;
function addBodySlide(title, subtitle, notes) {
  slideCount += 1;
  const s = pptx.addSlide();
  s.background = { color: C.paper };
  s.addShape(pptx.ShapeType.rect, { x: 0.65, y: 0.42, w: 0.55, h: 0.06, fill: { color: C.ruby }, line: { color: C.ruby, width: 0 } });
  s.addText(title, { x: 0.65, y: 0.56, w: 12.0, h: 0.52, fontFace: "Arial", fontSize: 25, bold: true, color: C.ink, margin: 0 });
  s.addText(subtitle, { x: 0.65, y: 1.12, w: 12.0, h: 0.36, fontFace: "Arial", fontSize: 14, color: C.slate, margin: 0 });
  s.addText("IT3320E  /  HANOI UNIVERSITY OF SCIENCE AND TECHNOLOGY  /  PROJECT 28", {
    x: 0.65, y: 7.06, w: 10.5, h: 0.25, fontFace: "Arial", fontSize: 9.5, color: C.slate, margin: 0,
  });
  s.addText(String(slideCount).padStart(2, "0"), {
    x: 12.0, y: 7.06, w: 0.68, h: 0.25, fontFace: "Arial", fontSize: 9.5, color: C.slate, align: "right", margin: 0,
  });
  if (notes) s.addNotes(notes);
  return s;
}

function addPoint(s, title, detail, x, y, w, accent = C.teal) {
  s.addShape(pptx.ShapeType.rect, { x, y: y + 0.04, w: 0.07, h: 0.32, fill: { color: accent }, line: { color: accent, width: 0 } });
  s.addText(title, { x: x + 0.18, y, w: w - 0.18, h: 0.36, fontFace: "Arial", fontSize: 17, bold: true, color: C.ink, margin: 0 });
  s.addText(detail, { x: x + 0.18, y: y + 0.38, w: w - 0.18, h: 0.62, fontFace: "Arial", fontSize: 13, color: C.slate, margin: 0 });
}

function styleTable(rows, highlightRow = -1, fontSize = 12.5) {
  return rows.map((r, ri) =>
    r.map((cell, ci) => ({
      text: String(cell),
      options: {
        fontFace: "Arial",
        fontSize,
        bold: ri === 0 || ri === highlightRow,
        color: ri === 0 ? C.white : C.ink,
        fill: { color: ri === 0 ? C.ink : ri === highlightRow ? C.tealSoft : C.white },
        align: ci === 0 ? "left" : "right",
        valign: "middle",
        border: { pt: 0.6, color: C.border },
        margin: [4, 7, 4, 7],
      },
    }))
  );
}

// =========================================================================
// Slide 1: Cover
// =========================================================================
{
  const s = pptx.addSlide();
  s.background = { color: C.ink };
  s.addImage({ path: path.join(results, "evaluation/previews/0860/hr.png"), x: 8.15, y: 0, w: 5.18, h: 7.5, sizing: { type: "cover", w: 5.18, h: 7.5 } });
  s.addShape(pptx.ShapeType.rect, { x: 0.68, y: 0.72, w: 0.65, h: 0.07, fill: { color: "EB6575" }, line: { color: "EB6575", width: 0 } });
  s.addImage({ path: path.join(figures, "hust_logo.png"), x: 6.95, y: 0.65, w: 0.65, h: 0.88 });
  s.addText("IT3320E  /  APPLICATION TRACK  /  PROJECT 28", { x: 0.68, y: 1.02, w: 6.2, h: 0.32, fontFace: "Arial", fontSize: 13, bold: true, color: "C3D9E3", margin: 0 });
  s.addText("Single-Image Super-Resolution\nfor Medical & Natural Images", { x: 0.68, y: 1.78, w: 7.1, h: 1.85, fontFace: "Arial", fontSize: 34, bold: true, color: C.white, margin: 0 });
  s.addText("×4 Natural RGB (DIV2K), Face-Structure Adaptation (FFHQ128),\nand 2.5D Structural Brain MRI (IXI T1) with Local Web Deployment", {
    x: 0.68, y: 3.78, w: 7.0, h: 0.85, fontFace: "Arial", fontSize: 16.5, color: "D4E3EA", margin: 0,
  });
  s.addText("Nguyễn Danh Bảo  /  Nguyễn Gia Minh\nLưu Hiếu An  /  Trần Phong Quân", { x: 0.68, y: 5.42, w: 6.8, h: 0.72, fontFace: "Arial", fontSize: 15, color: C.white, margin: 0 });
  s.addText("Instructor: Trần Văn Đặng", { x: 0.68, y: 6.42, w: 6.5, h: 0.35, fontFace: "Arial", fontSize: 13, color: "C3D9E3", margin: 0 });
  s.addNotes("Three-track ×4 SISR system: Natural RGB (DIV2K), Face-structure adaptation (FFHQ128 + ablation), and standalone 2.5D Brain MRI (IXI T1 + 2D ablation).");
}

// =========================================================================
// Slide 2: Problem & Three-Track Design
// =========================================================================
{
  const s = addBodySlide(
    "One ill-posed ×4 problem across three distinct visual domains",
    "Pixel fidelity, perceptual texture, facial geometry, and radiological structure require domain-adapted objectives.",
    "Introduce the perception-distortion tradeoff and why a single natural RGB GAN fails on faces and Brain MRI."
  );
  addPoint(s, "Track A — Natural RGB (DIV2K)", "Modified SRResNet (L1, 995k) vs. SRGAN (VGG5_4 + VGG-D, 145k) on 100 official validation photos.", 0.65, 1.85, 5.8, C.teal);
  addPoint(s, "Track B — Face Adaptation (FFHQ128)", "50k fine-tune with frozen FAN68 landmark heatmaps, multi-VGG, and natural retention; ablated against SRResNet & λ_hm=0.", 0.65, 3.30, 5.8, C.ruby);
  addPoint(s, "Track C — 2.5D Brain MRI (IXI T1)", "Standalone 2.5D MSRResNet (3→1 ch) + UNetDiscriminatorSN + Charbonnier/FFT/SSIM across 581 multi-site volumes.", 0.65, 4.75, 5.8, C.teal);
  s.addImage({ path: path.join(figures, "application_example.png"), x: 6.75, y: 1.88, w: 5.9, h: 3.65, sizing: { type: "contain", w: 5.9, h: 3.65 } });
  s.addText("Two-tab local web workbench serves all 5 verified generators (SHA256-pinned).", { x: 6.75, y: 5.72, w: 5.9, h: 0.4, fontFace: "Arial", fontSize: 12.5, color: C.slate, align: "center" });
}

// =========================================================================
// Slide 3: Datasets & Leakage-Free Splits
// =========================================================================
{
  const s = addBodySlide(
    "Strict split hygiene and spatial alignment across all three datasets",
    "Subject-disjoint MRI partitioning and center-aligned ×4 downsampling prevent leakage and coordinate bias.",
    "Explain DIV2K, FFHQ128, and IXI T1 splits; highlight the 1.5-px FFT-vs-Bicubic alignment finding."
  );
  s.addTable(styleTable([
    ["Dataset", "Domain", "Train", "Val / Sel", "Test (Held-Out)", "Split Unit"],
    ["DIV2K", "Natural RGB", "750", "50", "100 (official val)", "Image"],
    ["FFHQ128", "Aligned Faces", "60,000", "5,000", "5,000 (12–32 px LR)", "Image ID (SHA-checked)"],
    ["IXI T1 MRI", "3-Site Brain 3D", "464 subj (54,672 sl)", "57 subj (6,747 sl)", "60 subj (7,059 sl)", "Patient ID × Scanner"],
  ], 3, 12.5), { x: 0.65, y: 1.78, w: 12.0, colW: [1.7, 1.9, 2.2, 2.0, 2.3, 1.9], rowH: 0.56 });
  addPoint(s, "1.5-pixel FFT vs. Bicubic Alignment", "Unshifted 2D FFT center-cropping shifts LR grids by 1.5 px relative to Bicubic (4m+1.5); we use center-aligned Bicubic for common learning comparisons and k-space zero-fill as a separate reference.", 0.65, 4.48, 5.75, C.ruby);
  addPoint(s, "Foreground Head-ROI (FG-ROI)", "Computed from I > 0.05 (+8 px margin) on un-skull-stripped T1 volumes so exterior black air does not inflate PSNR/SSIM.", 6.75, 4.48, 5.9, C.teal);
}

// =========================================================================
// Slide 4: Architectures & Objectives (Visual + Math)
// =========================================================================
{
  const s = addBodySlide(
    "Shared 16-block residual backbone and domain-matched objectives",
    "G(x) = R(x) + Bilinear×4(x_center); strict FP32 loss prevents BF16 SSIM variance truncation.",
    "Visual comparison of MSRResNet / MSRResNet25D and UNetDiscriminatorSN + exact loss equations."
  );
  s.addImage({ path: path.join(tmpImgs, "implemented_generator.png"), x: 0.65, y: 1.65, w: 6.1, h: 2.35, sizing: { type: "contain", w: 6.1, h: 2.35 } });
  s.addImage({ path: path.join(tmpImgs, "implemented_discriminator.png"), x: 6.95, y: 1.65, w: 5.7, h: 2.35, sizing: { type: "contain", w: 5.7, h: 2.35 } });
  s.addShape(pptx.ShapeType.rect, { x: 0.65, y: 4.22, w: 5.9, h: 2.45, fill: { color: C.pale }, line: { color: C.border, width: 0.8 } });
  s.addText("Natural / Face Objectives (DIV2K · FFHQ128)", { x: 0.82, y: 4.34, w: 5.5, h: 0.32, fontFace: "Arial", fontSize: 13.5, bold: true, color: C.teal, margin: 0 });
  s.addText(
    "• SRResNet (995k):  L_1(ŷ, y)\n• SRGAN (145k):  0.01 L_1 + 1.0 L_VGG5_4 + 0.005 L_adv\n• SRGAN-Face (50k):  L_pix + L_ret + 0.01 L_VGG + 0.05 L_hm",
    { x: 0.82, y: 4.74, w: 5.55, h: 1.75, fontFace: "Arial", fontSize: 12, color: C.ink, margin: 0 }
  );
  s.addShape(pptx.ShapeType.rect, { x: 6.78, y: 4.22, w: 5.9, h: 2.45, fill: { color: C.pale }, line: { color: C.border, width: 0.8 } });
  s.addText("2.5D Brain MRI Objectives (IXI T1, FP32 Loss)", { x: 6.95, y: 4.34, w: 5.5, h: 0.32, fontFace: "Arial", fontSize: 13.5, bold: true, color: C.ruby, margin: 0 });
  s.addText(
    "• Stage I (60k):  L_Charb + 0.10 L_FFT + 0.10 (1 - SSIM)\n• Stage II (20k):  L_Charb+FFT + 0.15 L_VGG(c2_2,c3_4) + 0.005 L_adv(UNet-SN)\n• Safeguard:  autocast(False) on all spatial-variance / FFT losses",
    { x: 6.95, y: 4.74, w: 5.55, h: 1.75, fontFace: "Arial", fontSize: 12, color: C.ink, margin: 0 }
  );
}

// =========================================================================
// Slide 5: Natural DIV2K Results + Crops
// =========================================================================
{
  const s = addBodySlide(
    "Natural RGB (DIV2K 100): SRResNet leads PSNR; SRGAN leads LPIPS",
    "Paired validation comparison across all four natural/face methods.",
    "DIV2K validation results and visual crops from 0801, 0860, 0900."
  );
  const natMap = Object.fromEntries(nat.models.map((m) => [m.method, m]));
  const faceNat = face.selected.natural;
  s.addTable(styleTable([
    ["Method", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓"],
    ["Bicubic ×4", natMap.bicubic.PSNR_dB.toFixed(4), natMap.bicubic.SSIM.toFixed(4), natMap.bicubic.LPIPS.toFixed(4)],
    ["SRResNet (995k, L1)", natMap.srresnet.PSNR_dB.toFixed(4), natMap.srresnet.SSIM.toFixed(4), natMap.srresnet.LPIPS.toFixed(4)],
    ["SRGAN (145k)", natMap.srgan.PSNR_dB.toFixed(4), natMap.srgan.SSIM.toFixed(4), natMap.srgan.LPIPS.toFixed(4)],
    ["SRGAN-Face (50k)", faceNat.PSNR_dB.toFixed(4), faceNat.SSIM.toFixed(4), faceNat.LPIPS.toFixed(4)],
  ], 2, 12), { x: 0.65, y: 1.78, w: 5.5, colW: [2.2, 1.15, 1.05, 1.1], rowH: 0.5 });
  s.addText("• SRGAN cuts LPIPS by 53.7% vs. SRResNet (99/100 images)\n• SRGAN-Face preserves DIV2K LPIPS (0.1364) via retention", {
    x: 0.65, y: 4.55, w: 5.5, h: 1.1, fontFace: "Arial", fontSize: 13, color: C.slate,
  });
  s.addImage({ path: path.join(figures, "baseline_crops.png"), x: 6.35, y: 1.78, w: 6.33, h: 4.55, sizing: { type: "contain", w: 6.33, h: 4.55 } });
}

// =========================================================================
// Slide 6: Controlled Face Ablation (FFHQ128 5,000)
// =========================================================================
{
  const s = addBodySlide(
    "Face Adaptation & Control Comparison on FFHQ128 (n = 5,000)",
    "Comparing SRGAN (145k), DIV2K SRResNet (995k), a 20k λ_hm=0 control, and SRGAN-Face (50k).",
    "Report observed test NME without causal over-attribution: SRGAN 0.03062, SRResNet 0.02288, Control (20k, λ_hm=0) 0.01921, SRGAN-Face (50k) 0.01833; LR 12 improves further from 0.03060 to 0.02767."
  );
  const fRow = (label, obj) => [
    label,
    obj.overall.face_nme.toFixed(5),
    obj.by_lr_size["12"].face_nme.toFixed(5),
    obj.by_lr_size["32"].face_nme.toFixed(5),
    obj.overall.PSNR_dB.toFixed(2),
    obj.overall.LPIPS.toFixed(4),
  ];
  s.addTable(styleTable([
    ["Method", "NME ↓", "LR 12", "LR 32", "PSNR ↑", "F-LPIPS ↓"],
    fRow("SRGAN (145k, base)", faceAbl.srgan_best145k_check),
    fRow("SRResNet (995k, L1)", faceAbl.srresnet_best995k),
    fRow("Control (λ_hm=0, 20k)", faceAbl.control_no_hm_20k_faces),
    fRow("SRGAN-Face (λ_hm=0.05)", faceAbl.srgan_face50k_check),
  ], 4, 11.5), { x: 0.65, y: 1.75, w: 6.7, colW: [2.1, 0.92, 0.92, 0.92, 0.88, 0.96], rowH: 0.48 });
  s.addImage({ path: path.join(tmpImgs, "face_ablation_chart.png"), x: 7.52, y: 1.72, w: 5.15, h: 2.75, sizing: { type: "contain", w: 5.15, h: 2.75 } });
  s.addImage({ path: path.join(figures, "face_landmark_overlay.png"), x: 0.65, y: 4.52, w: 12.0, h: 2.35, sizing: { type: "contain", w: 12.0, h: 2.35 } });
}

// =========================================================================
// Slide 7: IXI T1 Brain MRI 7-Comparator Results
// =========================================================================
{
  const s = addBodySlide(
    "Brain MRI (IXI T1): 7-Comparator Test Benchmark (60 Patients, 7,059 Slices)",
    "Domain-trained 2.5D MRI models outperform zero-shot DIV2K and matched single-slice 2D baselines.",
    "Report main MRI table with 2D 1-slice baseline included."
  );
  const mm = mri.methods;
  const m2d = mri2d.srresnet_mri_2d.subject_macro;
  s.addTable(styleTable([
    ["Method", "PSNR_FG ↑", "PSNR_full ↑", "SSIM_FG ↑", "DISTS ↓", "HFEN ↓", "FSIM ↑", "LPIPS ↓"],
    ["Bicubic ×4", mm.bicubic.subject_macro.PSNR_roi.toFixed(2), mm.bicubic.subject_macro.PSNR_full.toFixed(2), mm.bicubic.subject_macro.SSIM_roi.toFixed(4), mm.bicubic.subject_macro.DISTS.toFixed(4), mm.bicubic.subject_macro.HFEN_full.toFixed(4), mm.bicubic.subject_macro.FSIM.toFixed(4), mm.bicubic.subject_macro.LPIPS.toFixed(4)],
    ["k-Space Zero-Fill", mm.kspace_zf.subject_macro.PSNR_roi.toFixed(2), mm.kspace_zf.subject_macro.PSNR_full.toFixed(2), mm.kspace_zf.subject_macro.SSIM_roi.toFixed(4), mm.kspace_zf.subject_macro.DISTS.toFixed(4), mm.kspace_zf.subject_macro.HFEN_full.toFixed(4), mm.kspace_zf.subject_macro.FSIM.toFixed(4), mm.kspace_zf.subject_macro.LPIPS.toFixed(4)],
    ["SRResNet-DIV2K (0-sh)", mm.srresnet_div2k.subject_macro.PSNR_roi.toFixed(2), mm.srresnet_div2k.subject_macro.PSNR_full.toFixed(2), mm.srresnet_div2k.subject_macro.SSIM_roi.toFixed(4), mm.srresnet_div2k.subject_macro.DISTS.toFixed(4), mm.srresnet_div2k.subject_macro.HFEN_full.toFixed(4), mm.srresnet_div2k.subject_macro.FSIM.toFixed(4), mm.srresnet_div2k.subject_macro.LPIPS.toFixed(4)],
    ["SRGAN-DIV2K (0-sh)", mm.srgan_div2k.subject_macro.PSNR_roi.toFixed(2), mm.srgan_div2k.subject_macro.PSNR_full.toFixed(2), mm.srgan_div2k.subject_macro.SSIM_roi.toFixed(4), mm.srgan_div2k.subject_macro.DISTS.toFixed(4), mm.srgan_div2k.subject_macro.HFEN_full.toFixed(4), mm.srgan_div2k.subject_macro.FSIM.toFixed(4), mm.srgan_div2k.subject_macro.LPIPS.toFixed(4)],
    ["SRResNet-MRI (2D, 1-sl)", m2d.PSNR_roi.toFixed(2), m2d.PSNR_full.toFixed(2), m2d.SSIM_roi.toFixed(4), m2d.DISTS.toFixed(4), m2d.HFEN_full.toFixed(4), m2d.FSIM.toFixed(4), m2d.LPIPS.toFixed(4)],
    ["SRResNet-MRI (2.5D)", mm.srresnet_mri.subject_macro.PSNR_roi.toFixed(2), mm.srresnet_mri.subject_macro.PSNR_full.toFixed(2), mm.srresnet_mri.subject_macro.SSIM_roi.toFixed(4), mm.srresnet_mri.subject_macro.DISTS.toFixed(4), mm.srresnet_mri.subject_macro.HFEN_full.toFixed(4), mm.srresnet_mri.subject_macro.FSIM.toFixed(4), mm.srresnet_mri.subject_macro.LPIPS.toFixed(4)],
    ["SRGAN-MRI (2.5D)", mm.srgan_mri.subject_macro.PSNR_roi.toFixed(2), mm.srgan_mri.subject_macro.PSNR_full.toFixed(2), mm.srgan_mri.subject_macro.SSIM_roi.toFixed(4), mm.srgan_mri.subject_macro.DISTS.toFixed(4), mm.srgan_mri.subject_macro.HFEN_full.toFixed(4), mm.srgan_mri.subject_macro.FSIM.toFixed(4), mm.srgan_mri.subject_macro.LPIPS.toFixed(4)],
  ], 6, 11.5), { x: 0.65, y: 1.72, w: 12.0, colW: [2.7, 1.32, 1.32, 1.32, 1.32, 1.32, 1.32, 1.38], rowH: 0.45 });
  addPoint(s, "Zero-Shot SRGAN-DIV2K on MRI", "Matches Bicubic FG-ROI PSNR (23.18 vs. 23.10 dB) with lower DISTS (0.1589).", 0.65, 5.62, 5.8, C.ruby);
  addPoint(s, "2.5D Beats Matched 2D on 60/60 Patients", "+0.403 dB FG-ROI PSNR [0.388, 0.418], +0.0132 SSIM, -7.2% HFEN across all 3 sites.", 6.75, 5.62, 5.9, C.teal);
}

// =========================================================================
// Slide 8: MRI Visuals + Cross-Scanner Generalization (3 Sites)
// =========================================================================
{
  const s = addBodySlide(
    "Cross-Scanner Brain MRI Quality: Guy's 1.5T, HH 3T, and IOP 1.5T",
    "Consistent anatomical recovery and quantitative crop-MAE reduction across all three clinical hospitals.",
    "Show upright multi-site cortical crops and 5x error maps."
  );
  s.addImage({ path: path.join(figures, "mri_ixi_comparison.png"), x: 0.65, y: 1.65, w: 12.0, h: 2.65, sizing: { type: "contain", w: 12.0, h: 2.65 } });
  s.addImage({ path: path.join(figures, "mri_ixi_sites_zoom.png"), x: 0.65, y: 4.35, w: 12.0, h: 2.62, sizing: { type: "contain", w: 12.0, h: 2.62 } });
}

// =========================================================================
// Slide 9: MRI Stage II Ablation (VGG-only vs GAN-only) or Convergence Curves
// =========================================================================
if (mriStage2Abl) {
  const s = addBodySlide(
    "MRI Stage II Ablation: Shallow VGG19 vs. UNetDiscriminatorSN",
    "25k fine-tuning from SRResNet-MRI (60k) isolates perceptual vs. adversarial contributions on 60 test patients.",
    "Compare Stage I, VGG-only, GAN-only, and full SRGAN-MRI."
  );
  const r1 = mri.methods.srresnet_mri.subject_macro;
  const rv = mriStage2Abl.vgg_only.subject_macro;
  const rg = mriStage2Abl.gan_only.subject_macro;
  const r2 = mri.methods.srgan_mri.subject_macro;
  s.addTable(styleTable([
    ["Stage II Variant (25k)", "PSNR_FG ↑", "SSIM_FG ↑", "DISTS ↓", "HFEN ↓", "FSIM ↑", "LPIPS ↓"],
    ["Stage I (SRResNet-MRI, 60k)", r1.PSNR_roi.toFixed(2), r1.SSIM_roi.toFixed(4), r1.DISTS.toFixed(4), r1.HFEN_full.toFixed(4), r1.FSIM.toFixed(4), r1.LPIPS.toFixed(4)],
    ["VGG-only (λ_vgg=0.15, λ_adv=0)", rv.PSNR_roi.toFixed(2), rv.SSIM_roi.toFixed(4), rv.DISTS.toFixed(4), rv.HFEN_full.toFixed(4), rv.FSIM.toFixed(4), rv.LPIPS.toFixed(4)],
    ["GAN-only (λ_vgg=0, λ_adv=0.005)", rg.PSNR_roi.toFixed(2), rg.SSIM_roi.toFixed(4), rg.DISTS.toFixed(4), rg.HFEN_full.toFixed(4), rg.FSIM.toFixed(4), rg.LPIPS.toFixed(4)],
    ["Full SRGAN-MRI (VGG + GAN)", r2.PSNR_roi.toFixed(2), r2.SSIM_roi.toFixed(4), r2.DISTS.toFixed(4), r2.HFEN_full.toFixed(4), r2.FSIM.toFixed(4), r2.LPIPS.toFixed(4)],
  ], 4, 12), { x: 0.65, y: 1.75, w: 12.0, colW: [3.6, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4], rowH: 0.52 });
  s.addImage({ path: path.join(tmpImgs, "mri_training_curves.png"), x: 0.65, y: 4.55, w: 12.0, h: 2.38, sizing: { type: "contain", w: 12.0, h: 2.38 } });
} else {
  const s = addBodySlide(
    "MRI Training Dynamics and Stage II Convergence",
    "Stage I saturates cleanly at 60k updates (26.59 dB val); Stage II reaches minimum DISTS at 20k with stable UNet-D.",
    "Show mri_training_curves across both stages."
  );
  s.addImage({ path: path.join(tmpImgs, "mri_training_curves.png"), x: 0.65, y: 1.72, w: 12.0, h: 5.1, sizing: { type: "contain", w: 12.0, h: 5.1 } });
}

// =========================================================================
// Slide 10: Rigorous Inference Benchmarks & Tiling Parity
// =========================================================================
{
  const s = addBodySlide(
    "Latency, Peak Memory, and Exact Tiled-vs-Full Parity",
    "Multi-repeat benchmarks on laptop RTX 2050 and desktop RTX 4090 (30 repeats) with halo=48 tiling.",
    "Report RTX 2050 + RTX 4090 timings, GFLOPs, and float32 tiled-vs-full equivalence."
  );
  const b4 = Object.fromEntries(bench4090.latency_benchmarks.map((r) => [`${r.method}_${r.mode}_${r.lr_hw.join("x")}`, r]));
  s.addTable(styleTable([
    ["Method & Mode (RTX 4090, 30×)", "LR Size", "Mean ± Std (ms)", "P95 (ms)", "Peak CUDA (MiB)"],
    ["Bicubic (PIL CPU)", "256×256", `${b4.bicubic_cpu_pil_256x256.mean_ms.toFixed(2)} ± ${b4.bicubic_cpu_pil_256x256.std_ms.toFixed(2)}`, b4.bicubic_cpu_pil_256x256.p95_ms.toFixed(2), "—"],
    ["SRResNet / SRGAN / Face (Full FP32)", "256×256", `${b4.srgan_face50k_full_image_256x256.mean_ms.toFixed(2)}–${b4.srresnet_full_image_256x256.mean_ms.toFixed(2)}`, b4.srresnet_full_image_256x256.p95_ms.toFixed(2), "598.6"],
    ["SRResNet / SRGAN / Face (Tiled 192/48)", "384×512", `${b4.srresnet_tiled_192_h48_384x512.mean_ms.toFixed(2)}–${b4.srgan_face50k_tiled_192_h48_384x512.mean_ms.toFixed(2)}`, b4.srgan_face50k_tiled_192_h48_384x512.p95_ms.toFixed(2), "631.0"],
    ["SRResNet-MRI 2.5D (Full BF16)", "64×64", `${b4.srresnet_mri_25d_full_bf16_64x64.mean_ms.toFixed(2)} ± ${b4.srresnet_mri_25d_full_bf16_64x64.std_ms.toFixed(2)}`, b4.srresnet_mri_25d_full_bf16_64x64.p95_ms.toFixed(2), "41.3"],
  ], 3, 12), { x: 0.65, y: 1.75, w: 12.0, colW: [4.2, 1.5, 2.5, 1.6, 2.2], rowH: 0.52 });
  addPoint(s, "Tiled vs. Full Float32 Parity", "max|Δ| = 0.0 on 256×256 & 384×512 (halo 48 > 35-px RF radius; deterministic cuDNN) and ≤ 2.15e-6 on odd shapes (100% uint8 identity).", 0.65, 4.78, 5.85, C.teal);
  addPoint(s, "RTX 2050 Laptop Baseline", "194.30–208.59 ms median at 256×256 LR (598.5 MiB peak CUDA); identical graph across all 3 natural checkpoints.", 6.75, 4.78, 5.9, C.ruby);
}

// =========================================================================
// Slide 11: Two-Tab Web Application & Model Selection Guide
// =========================================================================
{
  const s = addBodySlide(
    "Two-Tab Local Web Workbench & Evidence-Based Model Guide",
    "FastAPI + single-worker CUDA/CPU serving with Natural RGB and Brain MRI 2.5D tabs.",
    "Walk through live demo: Natural RGB tab vs Brain MRI 2.5D tab, synchronized zoom, and HR comparison."
  );
  addPoint(s, "SRResNet / SRResNet-MRI", "Highest paired PSNR & SSIM for faithful structural upscaling.", 0.65, 1.85, 5.1, C.teal);
  addPoint(s, "SRGAN / SRGAN-MRI", "Lowest LPIPS / DISTS for perceptually sharp textures.", 0.65, 3.15, 5.1, C.teal);
  addPoint(s, "SRGAN-Face (Web Default)", "40.1% lower FFHQ NME for natural portraits (SHA256-verified).", 0.65, 4.45, 5.1, C.ruby);
  addPoint(s, "Honest Boundaries", "Synthetic ×4 downsampling; clinical MRI requires radiologist validation.", 0.65, 5.75, 5.1, C.slate);
  s.addImage({ path: path.join(figures, "web_interface.png"), x: 6.05, y: 1.85, w: 6.6, h: 4.35, sizing: { type: "contain", w: 6.6, h: 4.35 } });
}

await fs.mkdir(outArg, { recursive: true });
const outPptx = path.join(outArg, "project28_slides.pptx");
await pptx.writeFile({ fileName: outPptx });
console.log(`Generated ${slideCount} slides -> ${outPptx}`);
