"use strict";

class FaceRegionPicker {
  constructor(onChange) {
    this.onChange = onChange;
    this.dialog = document.getElementById("face-editor");
    this.canvas = document.getElementById("face-canvas");
    this.viewport = document.getElementById("face-editor-viewport");
    this.message = document.getElementById("face-editor-message");
    this.apply = document.getElementById("face-apply");
    this.select = document.getElementById("face-select");
    this.clear = document.getElementById("face-clear");
    this.list = document.getElementById("face-region-list");
    this.clearDraft = document.getElementById("face-clear-draft");
    this.info = document.getElementById("face-region-info");
    this.source = null;
    this.selectedRegions = [];
    this.draftRegions = [];
    this.dragBox = null;
    this.start = null;
    this.enabled = false;
    this.maxRegions = 10;
    this.select.addEventListener("click", () => this.open());
    this.clear.addEventListener("click", () => {
      this.selectedRegions = [];
      this.updateControls();
      this.onChange();
    });
    document.getElementById("face-cancel").addEventListener("click", () => this.dialog.close());
    this.apply.addEventListener("click", () => {
      if (this.apply.disabled) return;
      this.selectedRegions = this.draftRegions.map(box => [...box]);
      this.dialog.close();
      this.updateControls();
      this.onChange();
    });
    this.clearDraft.addEventListener("click", () => {
      this.draftRegions = [];
      this.dragBox = null;
      this.start = null;
      this.updateEditor();
      this.draw();
    });
    this.dialog.addEventListener("close", () => { this.start = null; });
    document.getElementById("face-fit").addEventListener("click", () => { this.zoom = 1; this.resize(); });
    document.getElementById("face-zoom-in").addEventListener("click", () => { this.zoom = Math.min(8, this.zoom * 2); this.resize(); });
    document.getElementById("face-zoom-out").addEventListener("click", () => { this.zoom = Math.max(1, this.zoom / 2); this.resize(); });
    this.canvas.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      event.preventDefault();
      if (this.draftRegions.length >= this.maxRegions) {
        this.message.textContent = "Đã đủ 10 vùng. Xóa bớt vùng trước khi khoanh thêm.";
        return;
      }
      this.start = this.point(event);
      this.dragBox = null;
      this.canvas.setPointerCapture(event.pointerId);
      this.draw();
    });
    this.canvas.addEventListener("pointermove", event => {
      if (!this.start) return;
      const end = this.point(event);
      this.dragBox = [Math.floor(Math.min(this.start[0], end[0])), Math.floor(Math.min(this.start[1], end[1])),
                      Math.ceil(Math.max(this.start[0], end[0])), Math.ceil(Math.max(this.start[1], end[1]))];
      this.draw();
    });
    this.canvas.addEventListener("pointerup", () => {
      if (!this.start) return;
      const error = this.boxError(this.dragBox);
      if (!error) this.draftRegions.push([...this.dragBox]);
      this.start = null;
      this.dragBox = null;
      this.updateEditor(error);
      this.draw();
    });
    this.canvas.addEventListener("pointercancel", () => {
      this.start = null;
      this.dragBox = null;
      this.draw();
    });
    window.addEventListener("resize", () => { if (this.dialog.open) this.resize(); });
    this.updateControls();
  }

  get regions() { return this.selectedRegions.map(box => [...box]); }
  get region() { return this.selectedRegions.length === 1 ? [...this.selectedRegions[0]] : null; }

  setSource(url, size) {
    if (this.dialog.open) this.dialog.close();
    this.source = url && size ? {url, ...size} : null;
    this.selectedRegions = [];
    this.draftRegions = [];
    this.dragBox = null;
    this.updateControls();
  }

  setEnabled(enabled) { this.enabled = enabled; this.updateControls(); }

  updateControls() {
    this.select.disabled = !this.enabled || !this.source;
    this.clear.disabled = !this.enabled || !this.selectedRegions.length;
    this.info.textContent = this.selectedRegions.length
      ? `Đã khoanh ${this.selectedRegions.length} vùng mặt. Model phục hồi chỉ sửa các vùng này; phần còn lại giữ nguyên SRGAN.`
      : "Chưa khoanh vùng: model phục hồi tự tìm mặt trên toàn ảnh.";
  }

  boxError(box) {
    if (!box || box[2] - box[0] < 8 || box[3] - box[1] < 8) return "Vùng quá nhỏ. Hãy khoanh cả đầu và chừa một ít viền.";
    if (this.draftRegions.some(old => box[0] < old[2] && old[0] < box[2] && box[1] < old[3] && old[1] < box[3])) return "Vùng mới chồng lên vùng đã có. Hãy khoanh lại hoặc xóa vùng trùng.";
    return null;
  }

  updateEditor(error = null) {
    this.apply.disabled = !this.draftRegions.length && !this.selectedRegions.length;
    this.clearDraft.disabled = !this.draftRegions.length;
    this.message.textContent = error || `Đã khoanh ${this.draftRegions.length}/10 vùng. Kéo tiếp để thêm mặt, hoặc bấm Dùng các vùng này.`;
    this.list.replaceChildren();
    this.draftRegions.forEach((box, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `Vùng ${index + 1} ×`;
      button.setAttribute("aria-label", `Xóa vùng ${index + 1}`);
      button.addEventListener("click", () => {
        this.draftRegions.splice(index, 1);
        this.updateEditor();
        this.draw();
      });
      this.list.append(button);
    });
  }

  async open() {
    if (!this.source || !this.enabled) return;
    const source = this.source;
    const image = new Image();
    image.src = source.url;
    try { await image.decode(); } catch { this.info.textContent = "Không mở được ảnh để khoanh vùng. Hãy chọn lại ảnh."; return; }
    if (this.source !== source || !this.enabled || this.dialog.open) return;
    this.image = image;
    this.canvas.width = source.width;
    this.canvas.height = source.height;
    this.draftRegions = this.regions;
    this.dragBox = null;
    this.start = null;
    this.zoom = 1;
    this.updateEditor();
    this.dialog.showModal();
    this.viewport.scrollTop = this.viewport.scrollLeft = 0;
    this.resize();
  }

  point(event) {
    const rect = this.canvas.getBoundingClientRect();
    return [Math.max(0, Math.min(this.source.width, (event.clientX - rect.left) / rect.width * this.source.width)),
            Math.max(0, Math.min(this.source.height, (event.clientY - rect.top) / rect.height * this.source.height))];
  }

  resize() {
    if (!this.image) return;
    const fit = Math.min((this.viewport.clientWidth - 24) / this.source.width, (this.viewport.clientHeight - 24) / this.source.height);
    this.canvas.style.width = `${Math.max(1, this.source.width * fit * this.zoom)}px`;
    this.canvas.style.height = `${Math.max(1, this.source.height * fit * this.zoom)}px`;
    this.draw();
  }

  draw() {
    if (!this.image) return;
    const ctx = this.canvas.getContext("2d");
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.drawImage(this.image, 0, 0, this.canvas.width, this.canvas.height);
    const ratio = this.source.width / Math.max(1, this.canvas.getBoundingClientRect().width);
    const drawBox = (box, number, color) => {
      const [x0, y0, x1, y1] = box;
      ctx.fillStyle = "rgba(37,99,235,0.12)";
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2 * ratio;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      if (number) {
        ctx.fillStyle = "#2563eb";
        ctx.fillRect(x0, y0, 21 * ratio, 21 * ratio);
        ctx.fillStyle = "white";
        ctx.font = `bold ${14 * ratio}px sans-serif`;
        ctx.fillText(String(number), x0 + 5 * ratio, y0 + 16 * ratio);
      }
    };
    this.draftRegions.forEach((box, index) => drawBox(box, index + 1, "#2563eb"));
    if (this.dragBox) drawBox(this.dragBox, null, this.boxError(this.dragBox) ? "#dc2626" : "#2563eb");
  }
}
