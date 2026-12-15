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
const facePicker = new FaceRegionPicker(() => {
  ++generation;
  if (selected && sourceSize) render(sourceCards());
  $("progress").hidden = true;
  setStatus(facePicker.regions.length ? `Đã chọn ${facePicker.regions.length} vùng mặt. Nhấn phóng lớn để phục hồi mặt.` : "Đã bỏ các vùng chọn. Model phục hồi sẽ tự tìm mặt trên toàn ảnh.");
});

function chosenMethods() {
  return [...document.querySelectorAll('input[name="methods"]:checked')].map(input => input.value);
}
function hasFaceMethod(methods = chosenMethods()) {
  return methods.some(method => method === "gfpgan" || method === "codeformer");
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
  facePicker.setEnabled(!value && !!selected && hasFaceMethod());
  $("face-source").disabled = value || !hasFaceMethod();
  $("codeformer-weight").disabled = value || !chosenMethods().includes("codeformer");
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
  reference = null;
  facePicker.setSource(null, null);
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
    facePicker.setSource(url, sourceSize);
    $("file-info").textContent = `${file.name} · ${sourceSize.width} × ${sourceSize.height} px · ${(file.size / 1024).toFixed(0)} KiB`;
    render([{method: "input", url, ...sourceSize}]);
    setStatus("Ảnh đã sẵn sàng. Chọn phương pháp và phóng lớn.");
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
  const comparison = $("comparison");
  comparison.replaceChildren();
  for (const item of items) {
    const card = document.createElement("article");
    card.className = "image-card";
    const header = document.createElement("header");
    const title = document.createElement("strong");
    title.textContent = {input: "Ảnh đầu vào", hr: "HR tham chiếu", srresnet: "SRResNet", srgan: "SRGAN", gfpgan: "GFPGAN", codeformer: "CodeFormer", bicubic: "Bicubic"}[item.method];
    const tag = document.createElement("span");
    tag.textContent = item.method === "input" ? "Đầu vào · cùng vùng nhìn ×4" : item.method === "hr" ? `DIV2K ${item.dataset} · ${item.image_id}` : item.method === "srgan" && item.checkpoint_step ? `BEST ${item.checkpoint_step / 1000}K · ×4` : "KẾT QUẢ ×4";
    if (hasFaceMethod([item.method])) tag.textContent = `${item.face_source === "lr" ? "LR" : "SRGAN"} → ${title.textContent} · ${item.faces_restored || 0} MẶT` + (item.method === "codeformer" ? ` · w=${item.fidelity_weight}` : "");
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
    : Number(zoom) / window.devicePixelRatio;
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
    if (methods.includes("gfpgan")) {
      if (!health.features?.gfpgan) throw new Error("Máy chủ chưa có GFPGAN. Dừng và mở lại start_local_web.cmd.");
      if (!health.gfpgan?.ready) throw new Error(health.gfpgan?.message || "Chạy setup_gfpgan.cmd rồi mở lại web để dùng GFPGAN.");
    }
    if (methods.includes("codeformer")) {
      if (!health.features?.codeformer) throw new Error("Máy chủ chưa có CodeFormer. Dừng và mở lại start_local_web.cmd.");
      if (!health.codeformer?.ready) throw new Error(health.codeformer?.message || "Chạy setup_codeformer.cmd rồi mở lại web để dùng CodeFormer.");
    }
    if (hasFaceMethod(methods)) {
      if (!health.features?.gfpgan_source) throw new Error("Máy chủ chưa hỗ trợ chọn nguồn mặt. Dừng và mở lại start_local_web.cmd rồi tải lại trang.");
      if (facePicker.regions.length && !health.features?.gfpgan_regions) throw new Error("Máy chủ chưa hỗ trợ nhiều vùng mặt. Dừng và mở lại start_local_web.cmd rồi tải lại trang.");
    }
    const query = new URLSearchParams({filename: file.name});
    methods.forEach(method => query.append("methods", method));
    if (hasFaceMethod(methods)) {
      facePicker.regions.flat().forEach(value => query.append("face_regions", value));
      query.set("face_source", $("face-source").value);
    }
    if (methods.includes("codeformer")) query.set("codeformer_weight", $("codeformer-weight").value);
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
$("face-source").addEventListener("change", () => {
  ++generation;
  if (selected && sourceSize) render(sourceCards());
  $("progress").hidden = true;
  setStatus("Đã đổi nguồn mặt. Nhấn phóng lớn để tạo kết quả mới.");
});
$("codeformer-weight").addEventListener("change", () => {
  ++generation;
  if (selected && sourceSize) render(sourceCards());
  $("progress").hidden = true;
  setStatus("Đã đổi mức bám sát ảnh nguồn CodeFormer. Nhấn phóng lớn để tạo kết quả mới.");
});
for (const [id, value] of [["fit", "fit"], ["zoom100", "1"], ["zoom200", "2"]]) $(id).addEventListener("click", () => { zoom = value; applyZoom(); });
window.addEventListener("resize", applyZoom);

fetch("/api/health").then(apiJSON).then(health => {
  $("gfpgan-info").textContent = health.gfpgan?.ready
    ? "GFPGAN v1.4 đã sẵn sàng · phục hồi mặt trên nền SRGAN. Có thể thay đổi nét mặt."
    : health.gfpgan?.message || "Dừng và mở lại start_local_web.cmd để nạp GFPGAN.";
  $("codeformer-info").textContent = health.codeformer?.ready
    ? "CodeFormer đã sẵn sàng · so sánh trên cùng nguồn và vùng mặt với GFPGAN."
    : health.codeformer?.message || "Chạy setup_codeformer.cmd rồi mở lại web để dùng CodeFormer.";
}).catch(() => {
  $("gfpgan-info").textContent = "Chưa kết nối được máy chủ. Mở start_local_web.cmd để dùng web.";
  $("codeformer-info").textContent = "Chưa kết nối được máy chủ để kiểm tra CodeFormer.";
});
