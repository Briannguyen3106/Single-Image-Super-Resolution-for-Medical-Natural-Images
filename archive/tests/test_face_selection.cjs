"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

class Element {
  constructor() { this.events = {}; this.style = {}; this.children = []; this.open = false; this.clientWidth = 400; this.clientHeight = 280; }
  addEventListener(name, action) { (this.events[name] ||= []).push(action); }
  fire(name, event = {}) { return Promise.all((this.events[name] || []).map(action => action(event))); }
  showModal() { this.open = true; }
  close() { this.open = false; this.fire("close"); }
  setPointerCapture() {}
  replaceChildren() {this.children = [];}
  append(child) {this.children.push(child);}
  setAttribute(name, value) {this[name] = value;}
  getContext() { return {clearRect() {}, drawImage() {}, fillRect() {}, strokeRect() {}, fillText() {}}; }
  getBoundingClientRect() { return {left: 100, top: 50, width: parseFloat(this.style.width), height: parseFloat(this.style.height)}; }
}

(async () => {
  const elements = new Map();
  let changes = 0;
  const document = {createElement() {return new Element();}, getElementById(id) { if (!elements.has(id)) elements.set(id, new Element()); return elements.get(id); }};
  const context = vm.createContext({document, window: new Element(), Image: class {decode() {return Promise.resolve();}}, changed() {changes++;}});
  vm.runInContext(fs.readFileSync("local_sr/static/face_selection.js", "utf8") + "\nglobalThis.picker = new FaceRegionPicker(changed);", context);
  const picker = context.picker;
  const element = id => document.getElementById(id);
  assert.equal(element("face-select").disabled, true);
  picker.setSource("blob:fixture", {width: 100, height: 80});
  picker.setEnabled(true);
  await picker.open();
  assert.equal(element("face-editor").open, true);

  async function draw(from, to) {
    const rect = element("face-canvas").getBoundingClientRect();
    const event = ([x, y]) => ({button: 0, pointerId: 1, preventDefault() {}, clientX: rect.left + x / 100 * rect.width, clientY: rect.top + y / 80 * rect.height});
    await element("face-canvas").fire("pointerdown", event(from));
    await element("face-canvas").fire("pointermove", event(to));
    await element("face-canvas").fire("pointerup", event(to));
  }
  await draw([40, 60], [10, 20]);
  await element("face-apply").fire("click");
  assert.deepEqual(Array.from(picker.region), [10, 20, 40, 60]);
  assert.equal(changes, 1);

  await picker.open();
  await element("face-zoom-in").fire("click");
  await draw([50, 10], [90, 70]);
  await element("face-cancel").fire("click");
  assert.deepEqual(Array.from(picker.region), [10, 20, 40, 60]);
  assert.equal(changes, 1);
  await picker.open();
  await element("face-zoom-in").fire("click");
  await draw([50, 10], [90, 70]);
  await element("face-apply").fire("click");
  assert.deepEqual(Array.from(picker.regions, box => Array.from(box)), [[10, 20, 40, 60], [50, 10, 90, 70]]);
  assert.equal(picker.region, null);
  await picker.open();
  await element("face-region-list").children[0].fire("click");
  await element("face-cancel").fire("click");
  assert.equal(picker.regions.length, 2);
  await picker.open();
  await element("face-region-list").children[0].fire("click");
  await element("face-apply").fire("click");
  assert.deepEqual(Array.from(picker.region), [50, 10, 90, 70]);

  await picker.open();
  await draw([60, 20], [80, 40]);
  assert.equal(picker.draftRegions.length, 1);
  assert.match(element("face-editor-message").textContent, /chồng/);
  await draw([2, 2], [5, 5]);
  assert.equal(picker.draftRegions.length, 1);
  await element("face-cancel").fire("click");
  await element("face-clear").fire("click");
  assert.equal(picker.region, null);
  assert.equal(element("face-clear").disabled, true);
  await picker.open();
  for (let i = 0; i < 10; i++) await draw([i * 10, 0], [i * 10 + 8, 8]);
  assert.equal(picker.draftRegions.length, 10);
  await draw([0, 20], [8, 28]);
  assert.equal(picker.draftRegions.length, 10);
  await element("face-apply").fire("click");
  assert.equal(picker.regions.length, 10);
  await picker.open();
  await element("face-clear-draft").fire("click");
  await element("face-apply").fire("click");
  assert.equal(picker.regions.length, 0);
  picker.setSource(null, null);
  assert.equal(element("face-select").disabled, true);
  console.log("Face picker: multiple/reverse/zoom draws, per-region delete, cancel, overlap, limit, clear and reset passed.");
})().catch(error => {console.error(error); process.exitCode = 1;});
