"use strict";
const $ = (id) => document.getElementById(id);
const LIMIT_BYTES = 25 * 1024 * 1024;
const LIMIT_PIXELS = 4000000;
let selected = null;
let sourceURL = null;
let generation = 0;
let busy = false;
let zoom = "fit";
let displayed = [];
let sourceSize = null;
let syncing = false;

function setStatus(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}
function setBusy(value) {
  busy = value;
  $("process").disabled = value || !selected;
  $("process").firstChild.textContent = value ? "Đang xử lý… " : "Phóng lớn ảnh ×4 ";
}
function clearResults() {
  displayed = [];
  $("comparison").replaceChildren();
  $("comparison").hidden = true;
  $("empty").hidden = false;
  $("progress").hidden = true;
  for (const id of ["fit", "zoom100", "zoom200"]) $(id).disabled = true;
}
async function chooseFile(file) {
  const ticket = ++generation;
  selected = null;
  sourceSize = null;
  setBusy(false);
  clearResults();
  if (sourceURL) URL.revokeObjectURL(sourceURL);
  sourceURL = null;
  $("file-info").textContent = "Chưa chọn ảnh";
  $("view-hint").textContent = "Chọn ảnh để xem trước";
  if (!file) return;
  if (file.size > LIMIT_BYTES) {
    setStatus("File vượt giới hạn 25 MiB. Hãy chọn ảnh nhỏ hơn.", true);
    return;
  }
  setStatus("Đang đọc ảnh…");
  const url = URL.createObjectURL(file);
  const image = new Image();
  try {
    image.src = url;
    await image.decode();
    if (ticket !== generation) { URL.revokeObjectURL(url); return; }
    if (image.naturalWidth * image.naturalHeight > LIMIT_PIXELS) {
      throw new Error("Ảnh vượt giới hạn 4 triệu pixel. Hãy chọn ảnh nhỏ hơn.");
    }
    sourceURL = url;
    selected = file;
    sourceSize = {width: image.naturalWidth, height: image.naturalHeight};
    $("file-info").textContent = `${file.name} · ${sourceSize.width} × ${sourceSize.height} px · ${(file.size / 1024).toFixed(0)} KiB`;
    render([{method: "input", url, ...sourceSize}]);
    setStatus("Ảnh đã sẵn sàng. Chọn phương pháp và phóng lớn.");
    setBusy(false);
  } catch (error) {
    URL.revokeObjectURL(url);
    if (ticket === generation) setStatus(error.message || "Không đọc được ảnh PNG/JPEG.", true);
  }
}
function render(items) {
  displayed = items;
  zoom = "fit";
  const comparison = $("comparison");
  comparison.replaceChildren();
  comparison.style.setProperty("--count", items.length);
  for (const item of items) {
    const card = document.createElement("article");
    card.className = "image-card";
    const header = document.createElement("header");
    const title = document.createElement("strong");
    title.textContent = item.method === "input" ? "Ảnh đầu vào" : item.method === "srresnet" ? "SRResNet" : "Bicubic";
    const tag = document.createElement("span");
    tag.textContent = item.method === "input" ? "Đầu vào · cùng vùng nhìn ×4" : "KẾT QUẢ ×4";
    header.append(title, tag);
    const viewport = document.createElement("div");
    viewport.className = "viewport";
    viewport.tabIndex = 0;
    viewport.setAttribute("aria-label", `Cuộn ảnh ${title.textContent}`);
    const stage = document.createElement("div");
    stage.className = "image-stage";
    const image = document.createElement("img");
    image.src = item.url;
    image.alt = `${title.textContent} ${item.width} × ${item.height} pixel`;
    image.onload = applyZoom;
    stage.append(image);
    viewport.append(stage);
    viewport.addEventListener("scroll", () => syncScroll(viewport));
    const info = document.createElement("div");
    info.className = "image-info";
    const details = document.createElement("span");
    details.textContent = `${item.width} × ${item.height} px` + (item.elapsed_seconds !== undefined ? ` · ${item.elapsed_seconds.toFixed(2)} s · ${item.device.toUpperCase()}` : " · đầu vào");
    info.append(details);
    if (item.download_url) {
      const download = document.createElement("a");
      download.href = item.download_url;
      download.textContent = "Tải PNG";
      info.append(download);
    }
    card.append(header, viewport, info);
    comparison.append(card);
  }
  comparison.hidden = false;
  $("empty").hidden = true;
  for (const id of ["fit", "zoom100", "zoom200"]) $(id).disabled = false;
  requestAnimationFrame(applyZoom);
}
function applyZoom() {
  if (!sourceSize || !displayed.length) return;
  const viewports = [...document.querySelectorAll(".viewport")];
  const targetWidth = sourceSize.width * 4;
  const targetHeight = sourceSize.height * 4;
  const ratio = zoom === "fit"
    ? Math.min(1, ...viewports.map(v => Math.min((v.clientWidth - 24) / targetWidth, (v.clientHeight - 24) / targetHeight)))
    : Number(zoom);
  for (const viewport of viewports) {
    const image = viewport.querySelector("img");
    image.style.width = `${Math.max(1, targetWidth * ratio)}px`;
    image.style.height = `${Math.max(1, targetHeight * ratio)}px`;
    image.style.imageRendering = zoom === "fit" ? "auto" : "pixelated";
  }
  $("view-hint").textContent = zoom === "fit"
    ? "Xem toàn ảnh có thể làm chi tiết nhỏ khó thấy. Chọn 100% hoặc 200% để xem gần."
    : "Cuộn một ảnh để xem cùng vùng ở các ảnh còn lại";
  $("fit").classList.toggle("active", zoom === "fit");
  $("zoom100").classList.toggle("active", zoom === "1");
  $("zoom200").classList.toggle("active", zoom === "2");
}
function syncScroll(source) {
  if (syncing) return;
  syncing = true;
  for (const viewport of document.querySelectorAll(".viewport")) {
    if (viewport !== source) {
      viewport.scrollLeft = source.scrollLeft;
      viewport.scrollTop = source.scrollTop;
    }
  }
  requestAnimationFrame(() => { syncing = false; });
}
async function apiJSON(response) {
  let data;
  try { data = await response.json(); } catch { throw new Error("Ứng dụng local chưa phản hồi. Kiểm tra cửa sổ đang chạy."); }
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Yêu cầu xử lý không hợp lệ.");
  return data;
}
async function processImage() {
  if (!selected || busy) return;
  const ticket = ++generation;
  const file = selected;
  const mode = document.querySelector('input[name="mode"]:checked').value;
  render([{method: "input", url: sourceURL, ...sourceSize}]);
  setBusy(true);
  $("progress").hidden = false;
  $("progress").value = 0;
  setStatus("Đang gửi ảnh tới ứng dụng local…");
  try {
    let job = await apiJSON(await fetch(`/api/jobs?mode=${mode}`, {method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: file}));
    while (ticket === generation) {
      setStatus(job.message);
      $("progress").value = job.progress;
      if (job.status === "done") {
        sourceSize = {width: job.input.width, height: job.input.height};
        render([{method: "input", ...job.input}, ...job.results]);
        setStatus("Đã hoàn tất. Phóng to để xem chi tiết và tải PNG.");
        $("progress").hidden = true;
        break;
      }
      if (job.status === "error") throw new Error(job.message);
      await new Promise(resolve => setTimeout(resolve, 450));
      if (ticket !== generation) break;
      job = await apiJSON(await fetch(`/api/jobs/${job.id}`));
    }
  } catch (error) {
    if (ticket === generation) { setStatus(error.message, true); $("progress").hidden = true; }
  } finally {
    if (ticket === generation) setBusy(false);
  }
}
$("file").addEventListener("change", (event) => chooseFile(event.target.files[0]));
$("dropzone").addEventListener("dragover", (event) => { event.preventDefault(); $("dropzone").classList.add("dragover"); });
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("dragover"));
$("dropzone").addEventListener("drop", (event) => { event.preventDefault(); $("dropzone").classList.remove("dragover"); chooseFile(event.dataTransfer.files[0]); });
$("sample").addEventListener("click", async () => {
  try {
    const response = await fetch("/static/assets/div2k_0518_crop.png");
    if (!response.ok) throw new Error("Không tải được ảnh mẫu.");
    await chooseFile(new File([await response.blob()], "DIV2K_0518_crop.png", {type: "image/png"}));
  } catch (error) { setStatus(error.message, true); }
});
document.querySelectorAll('input[name="mode"]').forEach(input => input.addEventListener("change", () => {
  ++generation;
  setBusy(false);
  if (selected && sourceSize) {
    render([{method: "input", url: sourceURL, ...sourceSize}]);
    $("progress").hidden = true;
    setStatus("Đã đổi phương pháp. Nhấn phóng lớn để xử lý ảnh.");
  }
}));
$("process").addEventListener("click", processImage);
for (const [id, value] of [["fit", "fit"], ["zoom100", "1"], ["zoom200", "2"]]) $(id).addEventListener("click", () => { zoom = value; applyZoom(); });
window.addEventListener("resize", applyZoom);
