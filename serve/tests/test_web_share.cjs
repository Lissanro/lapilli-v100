"use strict";
/* The Share card: the GPUs it names and the build line it signs (topbar.js). */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const web = f => path.join(__dirname, "../web", f);

// the GPUs on the card are the model's own; the whole list when the state does not say which they are
const bar = { BTI18N: { onChange() {}, t: k => k } };
vm.runInNewContext(fs.readFileSync(web("topbar.js"), "utf8") + "\nglobalThis.names = gpuNames;", bar);
const A = { index: 0, name: "NVIDIA GeForce RTX 5090", bus: "0000:01:00.0" }, B = { index: 1, name: "NVIDIA GeForce RTX 5060 Ti", bus: "0000:0A:00.0" };
const both = "RTX 5090 + RTX 5060 Ti", noBus = [A, B].map(g => ({ ...g, bus: null }));
const names = (ids, engine = {}, more = {}) => bar.names({ hardware_static: { gpus: [A, B] }, engine, models: [{ id: "other", basalt: { gpu_ids: [0] } }, { id: "m", basalt: { gpu_ids: ids } }], ...more }, "m");
for (const [ids, want] of [[[0], "RTX 5090"], [[1], "RTX 5060 Ti"], [[0, 1], both], [[1, 0], both], [undefined, both], [[], both], [[0, 7], both]]) {
  assert.equal(names(ids), want, `gpu_ids ${ids}`);
  assert.equal(names(ids, { model: "other", gpus: "0000:01:00.0" }), want, "another model's engine says nothing of this one");
}
assert.equal(names([0], { model: "m", gpus: "00000000:0a:00.0" }), "RTX 5060 Ti", "the engine's own PCI address decides");
assert.equal(names([0], { model: "m", gpus: "0000:0a:00.0,0000:01:00.0" }), both);
assert.equal(names([0], { model: "m", gpus: "0000:05:00.0" }), both, "a GPU that is not on the list");
assert.equal(names([1], { model: "m", gpus: "0000:01:00.0" }, { hardware_static: { gpus: noBus } }), "RTX 5060 Ti", "no addresses to compare");
assert.equal(names([0], { model: "m", gpus: "0000:01:00.0" }, { replicas: [{ gpu: 0 }, { gpu: 1 }] }), both, "a pool runs on every replica's GPU");

// (Lapilli) the card signs this fork: its own number first, then Basalt's and the commit
const line = /const buildOf = .*;/.exec(fs.readFileSync(web("topbar.js"), "utf8"))[0];
const buildOf = vm.runInNewContext(`${line} buildOf`);
assert.equal(buildOf({ version: "0.11.0", commit: "2b6848c5cb" }, "0.18.0"), "v0.18.0 \u00b7 Basalt 0.11.0 \u00b7 2b6848c5cb");
assert.equal(buildOf({ version: "0.11.0" }, "0.18.0"), "v0.18.0 \u00b7 Basalt 0.11.0");
assert.equal(buildOf({ version: "0.11.0", commit: "2b6848c5cb" }), "v0.11.0 \u00b7 2b6848c5cb");
assert.equal(buildOf(null, "0.18.0"), "");
