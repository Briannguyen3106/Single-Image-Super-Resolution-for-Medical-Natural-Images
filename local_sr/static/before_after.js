"use strict";

class BeforeAfterViewer {
  constructor(root, onReady, onError) {
    this.root = root;
    this.viewport = root.querySelector(".wipe-viewport");
    this.stage = root.querySelector(".wipe-stage");
    this.before = root.querySelector(".wipe-before img");
    this.after = root.querySelector(".wipe-after img");
    this.range = root.querySelector('input[type="range"]');
    this.download = root.querySelector(".wipe-download");
    this.info = root.querySelector(".wipe-info");
    this.onReady = onReady;
    this.onError = onError;
    this.version = 0;
    this.ready = false;
    this.pointer = null;
    this.setSplit(50);
    this.range.addEventListener("input", () => this.setSplit(this.range.value));
    this.stage.addEventListener("pointerdown", event => {
      if (!this.ready || event.isPrimary === false || (event.pointerType === "mouse" && event.button !== 0)) return;
      // A touch away from the divider can pan a zoomed image normally.
      if (event.pointerType === "touch" && event.target !== this.range) return;
      event.preventDefault();
      this.range.focus({preventScroll: true});
      this.pointer = event.pointerId;
      this.stage.setPointerCapture(event.pointerId);
      this.movePointer(event);
    });
    window.addEventListener("pointermove", event => {
      if (event.pointerId !== this.pointer) return;
      if (event.pointerType === "mouse" && !(event.buttons & 1)) {
        this.cancelDrag();
        return;
      }
      this.movePointer(event);
    });
    window.addEventListener("pointerup", event => {
      if (event.pointerId !== this.pointer) return;
      this.movePointer(event);
      this.cancelDrag();
    });
    window.addEventListener("pointercancel", event => {
      if (event.pointerId === this.pointer) this.cancelDrag();
    });
    window.addEventListener("blur", () => this.cancelDrag());
    root.querySelector(".wipe-reset").addEventListener("click", () => this.setSplit(50));
  }

  cancelDrag() {
    if (this.pointer !== null && this.stage.hasPointerCapture(this.pointer)) {
      this.stage.releasePointerCapture(this.pointer);
    }
    this.pointer = null;
  }

  movePointer(event) {
    const bounds = this.stage.getBoundingClientRect();
    if (bounds.width > 0) this.setSplit((event.clientX - bounds.left) * 100 / bounds.width);
  }

  setSplit(value) {
    const number = Number(value);
    this.split = Number.isFinite(number) ? Math.max(0, Math.min(100, number)) : 50;
    this.range.value = this.split;
    this.stage.style.setProperty("--split", `${this.split}%`);
    this.range.setAttribute("aria-valuetext", `Ảnh gốc ${Math.round(this.split)}%, ảnh sau làm nét ${Math.round(100 - this.split)}%`);
  }

  clear() {
    ++this.version;
    this.cancelDrag();
    this.ready = false;
    this.root.hidden = true;
    this.before.removeAttribute("src");
    this.after.removeAttribute("src");
    this.download.removeAttribute("href");
    this.info.textContent = "";
    this.viewport.scrollLeft = this.viewport.scrollTop = 0;
    this.setSplit(50);
  }

  async setPair(before, after) {
    this.clear();
    const version = this.version;
    if (!before || !after) return;
    if (after.width !== before.width * 4 || after.height !== before.height * 4) {
      this.onError("Không thể ghép hai ảnh khác vùng nhìn. Bạn vẫn có thể xem từng ảnh ở chế độ nhiều ảnh.");
      return;
    }
    this.before.src = before.url;
    this.after.src = after.url;
    const labelMap = {
      srgan_face50k: "SRGAN-Face", srgan: "SRGAN", srresnet: "SRResNet",
      srresnet_mri: "SRResNet-MRI 2.5D", srresnet_mri_2d: "SRResNet-MRI 2D", srgan_mri: "SRGAN-MRI", bicubic: "Bicubic",
    };
    const label = labelMap[after.method] || after.method;
    this.root.querySelector(".wipe-label-after").textContent = `Sau · ${label}`;
    this.after.alt = `Ảnh sau làm nét bằng ${label}`;
    this.download.href = after.download_url || after.url;
    this.info.textContent = `${after.width} × ${after.height} px · Phóng lớn ×4` +
      (after.elapsed_seconds === undefined ? "" : ` · ${after.elapsed_seconds.toFixed(2)} giây`);
    try {
      await Promise.all([this.before.decode(), this.after.decode()]);
      if (version !== this.version) return;
      if (this.after.naturalWidth !== this.before.naturalWidth * 4 ||
          this.after.naturalHeight !== this.before.naturalHeight * 4) {
        throw new Error("Mismatched image dimensions");
      }
      this.ready = true;
      this.onReady();
    } catch {
      if (version !== this.version) return;
      this.onError("Chưa tải được ảnh để kéo so sánh. Bạn có thể xem từng ảnh hoặc thử tải lại trang.");
    }
  }

  resize(width, height, pixelated) {
    this.stage.style.width = `${Math.max(1, width)}px`;
    this.stage.style.height = `${Math.max(1, height)}px`;
    for (const image of [this.before, this.after]) image.style.imageRendering = pixelated ? "pixelated" : "auto";
  }
}
