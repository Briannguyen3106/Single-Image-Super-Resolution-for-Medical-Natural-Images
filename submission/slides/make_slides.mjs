import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const [packageEntry, outputDir] = process.argv.slice(2);
const { Presentation, PresentationFile } = await import(pathToFileURL(path.resolve(packageEntry)));
const here = path.dirname(fileURLToPath(import.meta.url));
const results = path.resolve(here, "../results");
const figures = path.resolve(here, "../report/figures");
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const ink = "#14283A";
const slate = "#476071";
const teal = "#176A71";
const ruby = "#A71930";
const paper = "#FAFCFD";
const pale = "#ECF3F6";
const invisible = { fill: "none", width: 0 };

function txt(s, text, x, y, w, h, size = 20, opts = {}) {
  const shape = s.shapes.add({ geometry: "textbox",
    position: { left: x, top: y, width: w, height: h }, fill: "none", line: invisible });
  shape.text = text;
  shape.text.style = { typeface: "Arial", fontSize: size + "pt", color: ink,
    insets: { left: 0, top: 0, right: 0, bottom: 0 }, wrap: "wrap", ...opts };
}

function rect(s, x, y, width, height, fill) {
  s.shapes.add({ geometry: "rect", position: { left: x, top: y, width, height }, fill, line: invisible });
}

function body(title, subtitle, note) {
  const s = deck.slides.add();
  s.background.fill = paper;
  rect(s, 64, 52, 48, 5, ruby);
  txt(s, title, 64, 76, 1152, 55, 32, { bold: true });
  txt(s, subtitle, 64, 141, 1152, 50, 19, { color: slate });
  txt(s, "IT3320E   /   HANOI UNIVERSITY OF SCIENCE AND TECHNOLOGY", 64, 675, 1000, 26, 10, { color: slate });
  txt(s, String(deck.slides.items.length).padStart(2, "0"), 1171, 675, 45, 26, 10, { color: slate, alignment: "right" });
  s.speakerNotes.text = note;
  return s;
}

async function image(s, file, description, x, y, w, h, fit = "contain") {
  const bytes = await fs.readFile(file);
  s.images.add({ blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    contentType: "image/png", alt: description, fit,
    position: { left: x, top: y, width: w, height: h } });
}

function table(s, values, x, y, widths, rowHeight, highlight = -1) {
  const width = widths.reduce((sum, amount) => sum + amount, 0);
  const t = s.tables.add({ rows: values.length, columns: widths.length, values,
    left: x, top: y, width, height: rowHeight * values.length, columnWidths: widths });
  t.styleOptions = { headerRow: false, bandedRows: false };
  t.borders.assign({ fill: "#D5E1E6", style: "solid", width: 0.65 });
  for (let row = 0; row < values.length; row++) {
    t.rows[row].height = rowHeight;
    for (let col = 0; col < widths.length; col++) {
      const cell = t.getCell(row, col);
      cell.fill = row === 0 ? ink : row === highlight ? "#DDF0EF" : "#FFFFFF";
      cell.text.style = { typeface: "Arial", fontSize: "17pt",
        color: row === 0 ? "#FFFFFF" : ink, bold: row === 0 || row === highlight,
        alignment: col === 0 ? "left" : "right" };
    }
  }
}

function point(s, title, detail, x, y, width, color = teal) {
  rect(s, x, y + 3, 6, 32, color);
  txt(s, title, x + 20, y, width - 20, 41, 23, { bold: true });
  txt(s, detail, x + 20, y + 51, width - 20, 72, 18, { color: slate });
}

function outputOf(methods, name) {
  const row = methods.find(r => r.method === name);
  if (!row) throw new Error("Missing method " + name);
  return row;
}

const readJson = async file => JSON.parse(await fs.readFile(file, "utf8"));
const nat = await readJson(path.join(results, "evaluation/quality_summary.json"));
const face = await readJson(path.join(results, "face50k/final_report.json"));
const bench = await readJson(path.join(results, "evaluation/face50k_benchmark/benchmark_summary.json"));
const keys = ["bicubic", "srresnet", "srgan", "srgan_face50k"];
const labels = ["Bicubic", "SRResNet", "SRGAN", "SRGAN-Face"];
const rel = (value, base) => (100 * (value / base - 1)).toFixed(1);
const median = (name, side) => bench.cases.find(row => row.method === name && row.lr_size === side);

{
  const s = deck.slides.add();
  s.background.fill = ink;
  await image(s, path.join(results, "evaluation/previews/0860/hr.png"),
    "DIV2K validation image 0860, center crop", 780, 0, 500, 720, "cover");
  rect(s, 65, 70, 60, 6, "#EB6575");
  await image(s, path.join(figures, "hust_logo.png"), "HUST emblem", 668, 64, 62, 83);
  txt(s, "IT3320E  /  APPLICATION TRACK  /  PROJECT 28", 65, 98, 595, 30, 15, { color: "#C3D9E3", bold: true });
  txt(s, "Single-Image Super-Resolution\nfor Medical/Natural Images", 65, 188, 682, 205, 39, { color: "#FFFFFF", bold: true });
  txt(s, "×4 natural-image evaluation and local web deployment", 65, 404, 642, 68, 21, { color: "#D4E3EA" });
  txt(s, "Nguyễn Danh Bảo  /  Nguyễn Gia Minh\nLưu Hiếu An  /  Trần Phong Quân", 65, 552, 650, 71, 17, { color: "#FFFFFF" });
  txt(s, "Instructor  Trần Văn Đặng", 65, 645, 650, 35, 14, { color: "#C3D9E3" });
  s.speakerNotes.text = "Notes\n• Introduce the fixed ×4 natural-image task. The face branch is evaluated on aligned FFHQ faces.\n\nSources\n• Report Ch. 1. Cover photo is the DIV2K validation image 0860 HR crop.";
}

{
  const s = body("One low-resolution image, several valid reconstructions",
    "The application enlarges one photo by four in each spatial dimension.",
    "Notes\n• Explain that the LR observation can correspond to multiple HR images. Use the zoom view to distinguish plausible detail from detail visible in HR.\n\nSources\n• Report §3.1, Fig. 6.2.");
  point(s, "Pixel fidelity", "Measure how closely the output matches the aligned HR pixels and structure.", 65, 222, 503);
  point(s, "Perceptual distance", "Measure proximity to the HR image in learned feature space.", 65, 371, 503, ruby);
  point(s, "Facial structure", "Measure agreement between landmarks predicted on SR and HR.", 65, 510, 503);
  await image(s, path.join(figures, "application_example.png"),
    "Application output from example image 0518", 595, 229, 621, 350);
}

{
  const s = body("Checkpoint selection uses separate images",
    "Paired DIV2K data define the common natural-image comparison.",
    "Notes\n• The 100 final DIV2K images are the official validation split. The separate 50 images from the official training split are used to choose checkpoints.\n• FFHQ splits are image-level and the test images are held out.\n\nSources\n• Report Ch. 4.");
  table(s, [["Data", "Training", "Selection", "Final evaluation"], ["DIV2K", "750", "50", "100"],
    ["FFHQ", "60,000", "5,000", "5,000"]], 64, 219, [303, 236, 236, 377], 74);
  point(s, "Training crops", "Aligned 32×32 LR and 128×128 HR patches for the DIV2K stages.", 65, 480, 532);
  point(s, "Face evaluation", "1,250 test faces at each LR side of 12, 16, 24 and 32 px.", 645, 480, 571);
}

{
  const s = body("One generator serves all learned checkpoints",
    "Modified SRResNet uses 16 residual blocks without batch normalization.",
    "Notes\n• The trunk runs at LR resolution. Two PixelShuffle stages expand spatial dimensions. The final output adds the bilinear skip to the RGB residual.\n\nSources\n• Report §5.1 and local_sr/model_arch.py.");
  const blocks = [["LR RGB", "3 × H × W"], ["Residual trunk", "64 features, 16 blocks"],
    ["Upsampling", "Two ×2 PixelShuffle stages"], ["SR RGB", "3 × 4H × 4W"]];
  for (const [index, [title, text]] of blocks.entries()) {
    const x = 64 + 294 * index;
    rect(s, x, 272, 270, 105, pale);
    txt(s, title, x + 15, 294, 246, 33, 22, { color: teal, bold: true });
    txt(s, text, x + 15, 337, 246, 28, 15, { color: slate });
    if (index < 3) rect(s, x + 271, 323, 22, 2, teal);
  }
  point(s, "Bilinear shortcut", "The convolutional path learns an RGB correction to a bilinear ×4 reconstruction.", 64, 469, 1116);
}

{
  const s = body("Training changes the objective",
    "The reconstruction checkpoint initializes the perceptual and adversarial stage.",
    "Notes\n• SRResNet uses mean L1. The discriminator and pretrained VGG features supply gradients during SRGAN training. Only G runs in the deployed application.\n\nSources\n• Report §5.2–5.4.");
  table(s, [["Stage", "Selected update", "Selection metric"],
    ["SRResNet", "995k", "Max. PSNR"], ["SRGAN", "145k", "Min. LPIPS"],
    ["SRGAN-Face", "50k fine-tune", "Weighted validation score"]], 64, 221, [333, 320, 499], 64, 3);
  point(s, "Face adaptation", "The full recipe combines reconstruction, VGG features, landmark heatmaps and natural-image retention.", 64, 515, 1126, ruby);
}

{
  const s = body("SRResNet leads PSNR and SRGAN leads LPIPS",
    "Same 100 official DIV2K validation images for all four methods.",
    "Notes\n• Compare SRGAN with Bicubic as well as SRResNet. The LPIPS improvement accompanies lower paired SSIM than Bicubic.\n\nSources\n• Report Table 6.1 and the packaged quality summaries.");
  const rowMetrics = nat.models.concat({ ...face.selected.natural, method: "srgan_face50k" });
  const rows = keys.map((key, i) => {
    const r = outputOf(rowMetrics, key);
    return [labels[i], r.PSNR_dB.toFixed(4), r.SSIM.toFixed(4), r.LPIPS.toFixed(4)];
  });
  table(s, [["Method", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓"], ...rows], 64, 229, [364, 270, 260, 262], 60);
  txt(s, "SRGAN has lower LPIPS than SRResNet on 99 of the 100 paired images.", 65, 576, 1145, 42, 19, { color: slate });
}

{
  const s = body("Face adaptation improves landmark agreement",
    "5,000 aligned FFHQ test faces, paired by image and LR size.",
    "Notes\n• NME is a reference-based landmark proxy. Treat the changes as outcomes of the full fine-tuning recipe. Eyes, nose and mouth points are evaluated by the frozen WFLW-98 network.\n\nSources\n• Report §6.4 and final_report.json.");
  const a = face.baseline.face;
  const b = face.selected.face;
  table(s, [["Metric", "SRGAN", "SRGAN-Face", "Change"],
    ["Face NME ↓", a.face_nme.toFixed(5), b.face_nme.toFixed(5), rel(b.face_nme, a.face_nme) + "%"],
    ["Face LPIPS ↓", a.LPIPS.toFixed(5), b.LPIPS.toFixed(5), "+" + rel(b.LPIPS, a.LPIPS) + "%"]],
  64, 218, [326, 258, 308, 264], 76);
  point(s, "4,239 of 5,000 improved on NME", "The largest relative reduction occurs in the 12 px LR group.", 64, 507, 560);
  point(s, "Face LPIPS increased", "The checkpoint trades closer landmark agreement for higher perceptual distance.", 645, 507, 571, ruby);
}

{
  const s = body("Matched crops show the differences",
    "The same region is used across methods and the HR reference.",
    "Notes\n• Point out a region in the 0860 row and compare the apparent texture to HR. These three fixed crops illustrate behavior observed on the validation set.\n\nSources\n• Report Fig. 6.2. DIV2K validation IDs 0801, 0860 and 0900.");
  await image(s, path.join(figures, "baseline_crops.png"), "Six aligned columns including SRGAN-Face and HR", 64, 207, 1152, 444);
}

{
  const s = body("RTX 2050 inference benchmark",
    "Warm runner latency in milliseconds. Square LR input. Batch size one.",
    "Notes\n• Each case has two warm-ups and five timed calls. CUDA runs use full-image forward at all three measured sizes. Pillow Bicubic uses CPU.\n\nSources\n• Packaged benchmark_summary.json and report §6.5.");
  const rows = keys.map((name, i) => [labels[i], ...[64, 128, 256].map(side => median(name, side).median_ms.toFixed(2))]);
  table(s, [["Method", "64 px", "128 px", "256 px"], ...rows], 64, 216, [364, 262, 263, 267], 56, 4);
  point(s, "598.5 MiB peak CUDA allocation at 256 px",
    "All three learned checkpoints have the same measured peak allocation at this size.", 64, 525, 1152);
}

{
  const s = body("Demo and model choice",
    "Upload a photo, compare models at the same zoom, then download the ×4 PNG.",
    "Notes\n• Start the launcher in submission/source and upload the supplied DIV2K 0860 LR image. Show the default SRGAN-Face result, switch to an advanced comparison, and download the PNG.\n• The face conclusion is limited to aligned faces under synthetic degradation.\n\nSources\n• Report §6.7 and submission/docs/SETUP.md.");
  point(s, "SRResNet", "Prioritize paired pixel fidelity.", 64, 229, 480);
  point(s, "SRGAN", "Prioritize lower LPIPS on DIV2K.", 64, 353, 480);
  point(s, "SRGAN-Face", "Prioritize landmark consistency on aligned faces.", 64, 477, 480, ruby);
  await image(s, path.join(figures, "web_interface.png"), "Application interface and comparison viewer",
    564, 237, 652, 352);
}

await fs.mkdir(outputDir, { recursive: true });
const pptx = await PresentationFile.exportPptx(deck);
await pptx.save(path.join(outputDir, "project28_slides.pptx"));
for (const [index, slide] of deck.slides.items.entries()) {
  const png = await deck.export({ slide, format: "png", scale: 0.75 });
  await fs.writeFile(path.join(outputDir, "slide-" + String(index + 1).padStart(2, "0") + ".png"),
    new Uint8Array(await png.arrayBuffer()));
}
console.log("Rendered " + deck.slides.items.length + " slides.");
