// Export the audience PDF as a layout-preserving PowerPoint with speaker notes.
import { execFileSync } from "node:child_process";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const source = process.argv[2] ? pathToFileURL(path.resolve(process.argv[2])).href : "pptxgenjs";
const { default: PptxGenJS } = await import(source);
const deck = new PptxGenJS();
deck.layout = "LAYOUT_WIDE";
deck.author = "Project 28";
deck.title = "Single-Image Super-Resolution for Medical/Natural Images";
const script = await fs.readFile(path.join(here, "PRESENTATION_SCRIPT.md"), "utf8");
const notes = new Map();
for (const part of script.split(/^### Slide /m).slice(1)) {
  const number = parseInt(part, 10);
  const text = part.split(/^## /m)[0].trim();
  notes.set(number, text.replace(/^> ?/gm, "").replaceAll("**", ""));
}
for (const line of script.split("\n")) {
  const backup = line.match(/^\| B(\d+) \| (.*) \| (.*) \|/);
  if (backup) notes.set(18 + Number(backup[1]), backup[2] + "\n" + backup[3]);
}
const tmp = await fs.mkdtemp(path.join(os.tmpdir(), "project28-"));
try {
  execFileSync("pdftoppm", ["-png", "-scale-to", "1920", path.join(here, "project28_beamer.pdf"), path.join(tmp, "slide")], { stdio: "inherit" });
  const pages = (await fs.readdir(tmp)).filter(p => p.endsWith(".png")).sort();
  if (pages.length !== notes.size) throw new Error("Slide count differs from presentation script");
  for (const [i, file] of pages.entries()) {
    const slide = deck.addSlide();
    slide.addImage({ path: path.join(tmp, file), x: 0, y: 0, w: 40 / 3, h: 7.5 });
    slide.addNotes(notes.get(i + 1));
  }
  await deck.writeFile({ fileName: path.join(here, "project28_slides.pptx"), compression: true });
} finally {
  await fs.rm(tmp, { recursive: true, force: true });
}
