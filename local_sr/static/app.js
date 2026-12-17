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
let reference = null;
let compareView = "wipe";
let activeDomain = "natural";
const beforeAfter = new BeforeAfterViewer($("before-after"), () => {
  updateCompareView();
  applyZoom();
}, message => {
  updateCompareView();
  applyZoom();
  setStatus(message, true);
});

function updateCompareView() {
  const wipe = compareView === "wipe" && beforeAfter.ready;
  $("before-after").hidden = !wipe;
  $("comparison").hidden = wipe || !displayed.length;
  $("view-wipe").disabled = !beforeAfter.ready;
  $("view-grid").disabled = !displayed.length;
  for (const [id, active] of [["view-wipe", wipe], ["view-grid", !wipe]]) {
    $(id).classList.toggle("active", active);
    $(id).setAttribute("aria-pressed", String(active));
  }
}

function setCompareView(view) {
  if (view === "wipe" && !beforeAfter.ready) return;
  compareView = view;
  updateCompareView();
  applyZoom();
}

function chosenMethods() {
  return [...document.querySelectorAll('.mode-options label:not([hidden]) input[name="methods"]:checked:not(:disabled)')].map(input => input.value);
}

function setDomain(domain) {
  if (domain !== "natural" && domain !== "mri") return;
  activeDomain = domain;
  if (busy) ++generation;
  document.querySelectorAll(".domain-tab").forEach(btn => {
    const isActive = btn.dataset.domain === domain;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  });
  document.querySelectorAll("[data-domain-only]").forEach(el => {
    el.hidden = el.dataset.domainOnly !== domain;
  });
  document.querySelectorAll(".mode-options label[data-domains]").forEach(label => {
    const allowed = label.dataset.domains.split(",");
    const visible = allowed.includes(domain);
    label.hidden = !visible;
    const input = label.querySelector("input");
    if (!visible) input.checked = false;
  });
  if (domain === "mri") {
    $("domain-note").textContent = "MRI T1 não · mặc định: SRResNet-MRI 2D (1 lát cắt). SRGAN-MRI 2.5D lặp lát đơn thành [I,I,I] và phóng lớn ×4.";
    $("sample-note").textContent = "IXI019 lát cắt giữa não (tập test) · 64 × 64 → 256 × 256 px kèm HR gốc";
    const mriRes = document.querySelector('input[name="methods"][value="srresnet_mri_2d"]:not(:disabled)');
    document.querySelectorAll('input[name="methods"]').forEach(input => { input.checked = false; });
    if (mriRes) mriRes.checked = true;
    const panel = $("methods-panel");
    if (panel) panel.open = true;
  } else {
    $("domain-note").textContent = "Chế độ ảnh màu RGB tự nhiên và chân dung (mặc định: SRGAN-Face).";
    $("sample-note").textContent = "Crop thật từ DIV2K 0518 · 192 × 128 px";
    document.querySelectorAll('input[name="methods"]').forEach(input => { input.checked = false; });
    const face = document.querySelector('input[name="methods"][value="srgan_face50k"]:not(:disabled)');
    if (face) face.checked = true;
  }
  setBusy(false);
  if (selected && sourceSize) {
    render(sourceCards());
    $("progress").hidden = true;
    setStatus(chosenMethods().length ? "Đã chuyển chế độ miền ảnh. Nhấn phóng lớn để xử lý." : "Hãy tick ít nhất một phương pháp.", !chosenMethods().length);
  }
}
function sourceCards() {
  const items = [{method: "input", url: sourceURL, ...sourceSize}];
  if (reference) items.push({method: "hr", ...reference});
  return items;
}

function setStatus(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}
function setBusy(value) {
  busy = value;
  $("process").disabled = value || !selected || !chosenMethods().length;
  $("process").firstChild.textContent = value ? "Đang xử lý… " : "Phóng lớn ảnh ×4 ";
}
function clearResults() {
  displayed = [];
  beforeAfter.clear();
  updateCompareView();
  $("comparison").replaceChildren();
  $("comparison").hidden = true;
  $("empty").hidden = false;
  $("progress").hidden = true;
  for (const id of ["fit", "zoom100", "zoom200"]) $(id).disabled = true;
  $("zoom-level").textContent = "";
}
async function chooseFile(file) {
  const ticket = ++generation;
  selected = null;
  sourceSize = null;
  reference = null;
  setBusy(false);
  clearResults();
  if (sourceURL) URL.revokeObjectURL(sourceURL);
  sourceURL = null;
  $("file-info").textContent = "Chưa chọn ảnh";
  $("reference-info").textContent = "Ảnh LR từ data sẽ được tìm HR tương ứng tự động.";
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
    setStatus("Ảnh đã sẵn sàng. Nhấn phóng lớn để làm nét ảnh.");
    setBusy(false);
    $("reference-info").textContent = "Đang tìm HR tương ứng trong data…";
    try {
      const query = new URLSearchParams({filename: file.name});
      const matched = await apiJSON(await fetch(`/api/reference?${query}`, {
        method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: file
      }));
      if (selected !== file) return;
      reference = matched.reference;
      $("reference-info").textContent = matched.message;
      if (!busy && displayed.every(item => item.method === "input" || item.method === "hr")) render(sourceCards());
    } catch (error) {
      if (selected === file) $("reference-info").textContent = "Chưa tìm được HR. Bạn vẫn có thể phóng lớn ảnh này.";
    }
  } catch (error) {
    URL.revokeObjectURL(url);
    if (ticket === generation) setStatus(error.message || "Không đọc được ảnh PNG/JPEG.", true);
  }
}
function render(items) {
  displayed = items;
  zoom = "fit";
  const generated = items.filter(item => item.method !== "input" && item.method !== "hr");
  if (generated.length > 1) compareView = "grid";
  const wipeTarget = generated.length === 1 ? generated[0]
    : (items.find(item => item.method === "srgan_face50k")
       || items.find(item => item.method === "srresnet_mri_2d")
       || items.find(item => item.method === "srresnet_mri")
       || items.find(item => item.method === "srgan_mri")
       || items.find(item => item.method === "srgan")
       || generated[0]);
  beforeAfter.setPair(items.find(item => item.method === "input"), wipeTarget);
  const comparison = $("comparison");
  comparison.replaceChildren();
  const LABELS = {
    input: "Ảnh đầu vào", hr: "HR tham chiếu", srresnet: "SRResNet",
    srgan: "SRGAN", srgan_face50k: "SRGAN-Face",
    srresnet_mri: "SRResNet-MRI 2.5D", srresnet_mri_2d: "SRResNet-MRI 2D", srgan_mri: "SRGAN-MRI", bicubic: "Bicubic"
  };
  for (const item of items) {
    const card = document.createElement("article");
    card.className = "image-card";
    const header = document.createElement("header");
    const title = document.createElement("strong");
    title.textContent = LABELS[item.method] || item.method;
    const tag = document.createElement("span");
    tag.textContent = item.method === "input" ? "Đầu vào · cùng vùng nhìn ×4"
      : item.method === "hr" ? `${item.dataset === "train" || item.dataset === "valid" ? "DIV2K " + item.dataset : item.dataset} · ${item.image_id}`
      : item.method === "srgan" && item.checkpoint_step ? `BEST ${item.checkpoint_step / 1000}K · ×4`
      : item.method === "srresnet_mri_2d" ? "IXI T1 MRI · 2D · ×4"
      : item.method === "srresnet_mri" ? "IXI T1 MRI · 2.5D · ×4"
      : item.method === "srgan_mri" ? "IXI T1 MRI GAN · 2.5D · ×4"
      : "KẾT QUẢ ×4";
    if (item.method === "srgan_face50k") tag.textContent = "FINE-TUNE MẶT · BEST 50K · ×4";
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
    details.textContent = `${item.width} × ${item.height} px` + (item.elapsed_seconds !== undefined ? ` · ${item.elapsed_seconds.toFixed(2)} s · ${item.device.toUpperCase()}` : item.method === "hr" ? " · HR gốc tương ứng" : " · đầu vào");
    if (item.notice) details.title = item.notice;
    info.append(details);
    if (item.download_url || item.method === "hr") {
      const download = document.createElement("a");
      download.href = item.download_url || item.url;
      if (item.method === "hr") download.download = `HR_${item.image_id}.png`;
      download.textContent = "Tải PNG";
      info.append(download);
    }
    card.append(header, viewport, info);
    comparison.append(card);
  }
  updateCompareView();
  $("empty").hidden = true;
  for (const id of ["fit", "zoom100", "zoom200"]) $(id).disabled = false;
  requestAnimationFrame(applyZoom);
}
function applyZoom() {
  if (!sourceSize || !displayed.length) return;
  const wipe = compareView === "wipe" && beforeAfter.ready;
  const viewports = [...document.querySelectorAll(".viewport")];
  const visibleViewports = wipe ? [beforeAfter.viewport] : viewports;
  const targetWidth = sourceSize.width * 4;
  const targetHeight = sourceSize.height * 4;
  const ratio = zoom === "fit"
    ? Math.max(0.001, Math.min(1, ...visibleViewports.map(v => Math.min((v.clientWidth - 24) / targetWidth, (v.clientHeight - 24) / targetHeight))))
    : Number(zoom) / window.devicePixelRatio;
  const physicalZoom = ratio * window.devicePixelRatio;
  const pixelated = zoom !== "fit" && physicalZoom >= 1;
  if (wipe) beforeAfter.resize(targetWidth * ratio, targetHeight * ratio, pixelated);
  for (const viewport of wipe ? [] : viewports) {
    const image = viewport.querySelector("img");
    image.style.width = `${Math.max(1, targetWidth * ratio)}px`;
    image.style.height = `${Math.max(1, targetHeight * ratio)}px`;
    image.style.imageRendering = pixelated ? "pixelated" : "auto";
  }
  $("zoom-level").textContent = `${Math.round(physicalZoom * 100)}%`;
  $("view-hint").textContent = wipe ? "Chụm/mở hai ngón trên touchpad để thu phóng; kéo thanh để so sánh."
    : zoom === "fit"
    ? "Xem toàn ảnh có thể làm chi tiết nhỏ khó thấy. Chọn 100% hoặc 200% để xem gần."
    : "Chụm/mở hai ngón để thu phóng; cuộn một ảnh để xem cùng vùng ở các ảnh còn lại";
  $("fit").classList.toggle("active", zoom === "fit");
  $("zoom100").classList.toggle("active", zoom === "1");
  $("zoom200").classList.toggle("active", zoom === "2");
}
function syncScroll(source, force = false) {
  if (syncing && !force) return;
  syncing = true;
  for (const viewport of document.querySelectorAll(".viewport")) {
    if (viewport !== source) {
      viewport.scrollLeft = source.scrollLeft;
      viewport.scrollTop = source.scrollTop;
    }
  }
  requestAnimationFrame(() => { syncing = false; });
}

function pinchZoom(event) {
  // Windows Precision Touchpad pinch is delivered as Ctrl+wheel by Chrome/Edge.
  // Plain two-finger scrolling keeps the native pan behavior.
  if (!event.ctrlKey || !Number.isFinite(event.deltaY) || !event.deltaY ||
      !displayed.some(item => item.method !== "input" && item.method !== "hr")) return;
  const viewport = event.target.closest(".viewport, .wipe-viewport");
  if (!viewport || !sourceSize) return;
  const wipe = viewport === beforeAfter.viewport;
  const image = wipe ? beforeAfter.stage : viewport.querySelector("img");
  if (!image || (wipe && !beforeAfter.ready)) return;
  const previous = image.getBoundingClientRect();
  if (!previous.width || !previous.height) return;
  event.preventDefault();
  const anchorX = Math.max(0, Math.min(1, (event.clientX - previous.left) / previous.width));
  const anchorY = Math.max(0, Math.min(1, (event.clientY - previous.top) / previous.height));
  const current = previous.width / (sourceSize.width * 4) * window.devicePixelRatio;
  const units = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewport.clientHeight : 1;
  const delta = Math.max(-100, Math.min(100, event.deltaY * units));
  const views = wipe ? [viewport] : [...document.querySelectorAll(".viewport")];
  const fitRatio = Math.max(0.001, Math.min(1, ...views.map(v => Math.min(
    (v.clientWidth - 24) / (sourceSize.width * 4), (v.clientHeight - 24) / (sourceSize.height * 4)))));
  const minimum = Math.min(0.05, fitRatio * window.devicePixelRatio);
  zoom = String(Math.max(minimum, Math.min(8, current * Math.exp(-delta * 0.005))));
  applyZoom();
  // Keep the same image coordinate under the fingers, including canvas centering/padding.
  const next = image.getBoundingClientRect();
  viewport.scrollLeft += next.left + anchorX * next.width - event.clientX;
  viewport.scrollTop += next.top + anchorY * next.height - event.clientY;
  if (!wipe) syncScroll(viewport, true);
}
async function apiJSON(response) {
  let data;
  try { data = await response.json(); } catch { throw new Error("Ứng dụng local chưa phản hồi. Kiểm tra cửa sổ đang chạy."); }
  if (response.status === 422 && Array.isArray(data.detail) && data.detail.some(item => item.loc?.includes("mode"))) {
    throw new Error("Máy chủ đang chạy bản cũ. Dừng web local rồi mở lại start_local_web.cmd và tải lại trang.");
  }
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Yêu cầu xử lý không hợp lệ.");
  return data;
}
async function processImage() {
  if (!selected || busy) return;
  const methods = chosenMethods();
  if (!methods.length) {
    setStatus("Hãy tick ít nhất một phương pháp.", true);
    setBusy(false);
    return;
  }
  const ticket = ++generation;
  const file = selected;
  render(sourceCards());
  setBusy(true);
  $("progress").hidden = false;
  $("progress").value = 0;
  setStatus("Đang gửi ảnh tới ứng dụng local…");
  try {
    const health = await apiJSON(await fetch("/api/health"));
    if (ticket !== generation) return;
    if (!health.features?.multiple_methods) throw new Error("Máy chủ đang chạy bản cũ. Dừng web local rồi mở lại start_local_web.cmd và tải lại trang.");
    const query = new URLSearchParams({filename: file.name});
    methods.forEach(method => query.append("methods", method));
    let job = await apiJSON(await fetch(`/api/jobs?${query}`, {method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: file}));
    while (ticket === generation) {
      setStatus(job.message);
      $("progress").value = job.progress;
      if (job.status === "done") {
        sourceSize = {width: job.input.width, height: job.input.height};
        reference = job.reference;
        const items = [{method: "input", ...job.input}, ...job.results];
        if (reference) items.push({method: "hr", ...reference});
        render(items);
        setStatus(job.message + " Phóng to để xem chi tiết và tải PNG.");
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
const sampleMriButton = $("sample-mri");
if (sampleMriButton) {
  sampleMriButton.addEventListener("click", async () => {
    try {
      if (activeDomain !== "mri") setDomain("mri");
      const response = await fetch("/static/assets/ixi_t1_sample_lr.png");
      if (!response.ok) throw new Error("Không tải được ảnh mẫu MRI.");
      await chooseFile(new File([await response.blob()], "IXI019_T1_slice64_lr.png", {type: "image/png"}));
    } catch (error) { setStatus(error.message, true); }
  });
}
document.querySelectorAll(".domain-tab").forEach(btn => {
  btn.addEventListener("click", () => setDomain(btn.dataset.domain));
});
document.querySelectorAll('input[name="methods"]').forEach(input => input.addEventListener("change", () => {
  if (busy) ++generation;
  setBusy(false);
  if (selected && sourceSize) {
    render(sourceCards());
    $("progress").hidden = true;
    setStatus(chosenMethods().length ? "Đã đổi phương pháp. Nhấn phóng lớn để xử lý ảnh." : "Hãy tick ít nhất một phương pháp.", !chosenMethods().length);
  }
}));
$("process").addEventListener("click", processImage);
$("view-wipe").addEventListener("click", () => setCompareView("wipe"));
$("view-grid").addEventListener("click", () => setCompareView("grid"));
for (const [id, value] of [["fit", "fit"], ["zoom100", "1"], ["zoom200", "2"]]) $(id).addEventListener("click", () => { zoom = value; applyZoom(); });
window.addEventListener("resize", applyZoom);
document.querySelector(".results").addEventListener("wheel", pinchZoom, {passive: false});
fetch("/api/health").then(apiJSON).then(health => {
  for (const [elementId, method] of [
    ["face50k-option", "srgan_face50k"],
    ["mri-resnet-option", "srresnet_mri_2d"],
    ["mri-gan-option", "srgan_mri"],
  ]) {
    const option = $(elementId);
    if (!option) continue;
    const ready = Boolean(health.methods?.includes(method) && health.models?.[method]?.checkpoint_exists);
    const input = option.querySelector("input");
    input.disabled = !ready;
    if (!ready) input.checked = false;
  }
  setBusy(busy);
}).catch(() => {});
