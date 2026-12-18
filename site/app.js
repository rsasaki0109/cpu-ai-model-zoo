// CPU Model Zoo demo page: runs the exported ONNX models with onnxruntime-web (WASM, CPU).
"use strict";

const $ = (s) => document.querySelector(s);
const fmt = (x, d = 3) => (x === undefined || x === null || x === "" || isNaN(x)) ? "–" : Number(x).toFixed(d);
const human = (n) => n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : n >= 1e3 ? (n / 1e3).toFixed(0) + "K" : String(n);

ort.env.wasm.numThreads = 1;          // works without cross-origin isolation (GitHub Pages)

// ------------------------------------------------------------------------------------- tabs
const loaded = {};
function show(tab) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === tab));
  document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== tab; });
  if (tab !== "photos" && typeof stopCamera === "function") stopCamera();
  if (tab !== "pole") stopPole();
  if (tab !== "robot") stopRobot();
  if (tab !== "arm") stopArm();
  if (tab !== "drone") stopQuad();
  if (tab !== "lines") stopLines();
  if (!loaded[tab]) { loaded[tab] = true; ({ story: initStory, digits: initDigits, photos: initPhotos, world: initWorld, adder: initAdder,
    pole: initPole, arm: initArm, drone: initQuad, robot: initRobot, lines: initLines, board: initBoard })[tab](); }
  history.replaceState(null, "", "#" + tab);
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));

function metaList(el, rows) {
  el.innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}
const dur = (s) => s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`;
function trainedOn(hw) {
  if (!hw || !hw.cpu) return "a CPU";
  return `${hw.logical_cores}-thread ${hw.cpu.replace(/\(R\)|\(TM\)|CPU|Processor/g, "").replace(/\s+/g, " ").trim()}`;
}

// ------------------------------------------------------------------------------------- story
const LMS = {
  gpt: { file: "story", label: "Transformer", color: "#2f6f5e" },
  rnn: { file: "story_rnn", label: "Mamba", color: "#d0743c" },
};
let tok = null, storyMode = "race";
async function initStory() {
  const btn = $("#gen");
  const rows = [];
  await Promise.all(Object.entries(LMS).map(async ([k, L]) => {
    try {
      L.meta = await (await fetch(`models/${L.file}.json`)).json();
      L.sess = await ort.InferenceSession.create(`models/${L.file}.onnx`, { executionProviders: ["wasm"] });
      if (!tok) tok = new BPETokenizer(L.meta.merges);
    } catch (e) { L.error = String(e); }
  }));
  const card = (L) => L.meta ? `<p><b style="color:${L.color}">${L.label}</b> · <code>${L.meta.model}</code>, ${human(L.meta.params)} params<br>
      ${dur(L.meta.budget_s)} on ${trainedOn(L.meta.hardware)}${L.meta.steps ? `, ${L.meta.steps.toLocaleString()} steps` : ""}<br>
      validation <b>${fmt(L.meta.val_bpc)}</b> bits/byte${L.meta.state_floats ? `<br>state: ${(L.meta.state_floats * 4 / 1024).toFixed(0)} KB, whatever the length` : "<br>context: the last 128 tokens"}</p>`
    : `<p><b>${L.label}</b>: failed to load (${L.error})</p>`;
  $("#storyMeta").innerHTML = card(LMS.gpt) + card(LMS.rnn);
  if (!LMS.rnn.sess) setMode("gpt");
  if (LMS.gpt.sess || LMS.rnn.sess) { btn.disabled = false; btn.textContent = "Generate"; }
  else btn.textContent = "Models failed to load";
}
function setMode(m) {
  storyMode = m;
  document.querySelectorAll(".seg button").forEach((b) => b.setAttribute("aria-checked", b.dataset.mode === m));
}
document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));

function sample(logits, temperature, topK = 40) {
  const V = logits.length, idx = Array.from({ length: V }, (_, i) => i);
  idx.sort((a, b) => logits[b] - logits[a]);
  const top = idx.slice(0, topK), m = logits[top[0]];
  const w = top.map((i) => Math.exp((logits[i] - m) / temperature));
  let r = Math.random() * w.reduce((a, b) => a + b, 0);
  for (let k = 0; k < top.length; k++) { r -= w[k]; if (r <= 0) return top[k]; }
  return top[top.length - 1];
}

// one generator per model, same interface: start(promptIds) -> logits, push(token) -> logits
class GptGen {
  constructor(L) { this.L = L; this.T = L.meta.seq_len; }
  async run() {
    const c = this.ids.slice(-this.T);
    const { y } = await this.L.sess.run({ x: new ort.Tensor("int64", BigInt64Array.from(c, BigInt), [1, c.length]) });
    return y.data;
  }
  async start(ids) { this.ids = ids.slice(); return this.run(); }
  async push(t) { this.ids.push(t); return this.run(); }
}
class RnnGen {
  constructor(L) { this.L = L; }
  async push(t) {
    const feeds = { tok: new ort.Tensor("int64", BigInt64Array.of(BigInt(t)), [1]) };
    this.state.forEach((s, i) => { feeds[this.L.meta.state[i].name] = s; });
    const out = await this.L.sess.run(feeds);
    this.state = this.L.meta.state.map((s) => out[s.name + "_out"]);
    return out.logits.data;
  }
  async start(ids) {
    this.state = this.L.meta.state.map((s) => new ort.Tensor("float32", new Float32Array(s.shape.reduce((a, b) => a * b, 1)), s.shape));
    let z = null;
    for (const t of ids) z = await this.push(t);
    return z;
  }
}

let running = false;
async function generate() {
  if (running) { running = false; return; }
  running = true;
  const btn = $("#gen"); btn.textContent = "Stop";
  const prompt = $("#prompt").value, temperature = +$("#temp").value, n = +$("#len").value;
  let ids = tok.encode(prompt);
  if (!ids.length) ids = tok.encode(" ");
  const keys = (storyMode === "race" ? ["gpt", "rnn"] : [storyMode]).filter((k) => LMS[k].sess);
  const cols = $("#storyCols"); cols.innerHTML = ""; cols.classList.toggle("two", keys.length === 2);
  const runs = keys.map((k) => {
    const L = LMS[k], col = document.createElement("div"); col.className = "story-col";
    col.innerHTML = `<div class="col-head"><b style="color:${L.color}">${L.label}</b><span class="speed"></span></div>
      <div class="story"><span class="prompt"></span><span class="gen"></span></div>`;
    col.querySelector(".prompt").textContent = prompt;
    cols.append(col);
    return { k, L, col, gen: k === "gpt" ? new GptGen(L) : new RnnGen(L), dec: new TextDecoder("utf-8"), text: "", ms: [], total: 0 };
  });
  $("#speedFig").hidden = false;
  for (const r of runs) r.logits = await r.gen.start(ids);
  for (let i = 0; i < n && running; i++) {
    for (const r of runs) {   // interleave so both models share the CPU fairly
      const next = sample(r.logits, temperature);
      r.text += r.dec.decode(tok.bytes(next), { stream: true });
      r.col.querySelector(".gen").textContent = r.text.replace(/<\|endoftext\|>\n?/g, "\n\n⁂\n\n");
      const t0 = performance.now();
      r.logits = await r.gen.push(next);
      const dt = performance.now() - t0;
      r.ms.push(dt); r.total += dt;
      r.col.querySelector(".speed").textContent = `${(1000 * r.ms.length / r.total).toFixed(0)} tokens/s · now ${dt.toFixed(1)} ms/token`;
    }
    if (i % 3 === 2) { drawSpeed(runs, ids.length); await new Promise((r) => setTimeout(r, 0)); }
  }
  drawSpeed(runs, ids.length);
  running = false; btn.textContent = "Generate";
}
function drawSpeed(runs, p0) {
  const W = 600, H = 150, n = Math.max(...runs.map((r) => r.ms.length));
  const smooth = (a) => a.map((_, i) => { const w = a.slice(Math.max(0, i - 4), i + 1); return w.reduce((x, y) => x + y, 0) / w.length; });
  const all = runs.flatMap((r) => smooth(r.ms)), top = Math.max(1, ...all) * 1.15;
  let svg = "";
  for (let g = 0; g <= 3; g++) { const y = H - (g / 3) * (H - 10); svg += `<line x1="0" x2="${W}" y1="${y}" y2="${y}" class="grid-l"/><text x="4" y="${y - 3}" class="ax">${(top * g / 3).toFixed(1)} ms</text>`; }
  runs.forEach((r) => {
    const pts = smooth(r.ms).map((v, i) => `${(i / Math.max(1, n - 1)) * W},${H - (v / top) * (H - 10)}`).join(" ");
    svg += `<polyline points="${pts}" fill="none" stroke="${r.L.color}" stroke-width="2.5" vector-effect="non-scaling-stroke"/>`;
  });
  $("#speedSvg").innerHTML = svg;
  $("#speedLegend").innerHTML = runs.map((r) => `<span><i style="background:${r.L.color}"></i>${r.L.label}</span>`).join("")
    + `<span class="note">x: generated tokens 1–${n} (after a ${p0}-token prompt)</span>`;
}
$("#gen").addEventListener("click", generate);
$("#temp").addEventListener("input", (e) => { $("#tempOut").textContent = e.target.value; });
$("#len").addEventListener("input", (e) => { $("#lenOut").textContent = e.target.value; });

// ------------------------------------------------------------------------------------- digits
let cnn = null;
async function initDigits() {
  try {
    const meta = await (await fetch("models/digits.json")).json();
    const sess = await ort.InferenceSession.create("models/digits.onnx", { executionProviders: ["wasm"] });
    cnn = { meta, sess };
    metaList($("#digitMeta"), [
      ["Model", `<code>${meta.model}</code> (CNN, ${human(meta.params)} params)`],
      ["Data", "MNIST, 60,000 handwritten digits"],
      ["Training", `${dur(meta.budget_s)} on ${trainedOn(meta.hardware)}`],
      ["Test accuracy", `${(meta.accuracy * 100).toFixed(2)}%`],
    ]);
  } catch (e) { metaList($("#digitMeta"), [["Error", String(e)]]); }
  const bars = $("#bars");
  bars.innerHTML = Array.from({ length: 10 }, (_, d) =>
    `<div class="bar"><span>${d}</span><div class="track"><div class="fill" id="b${d}"></div></div><em id="p${d}"></em></div>`).join("");
  setupPad();
}

function setupPad() {
  const pad = $("#pad"), ctx = pad.getContext("2d");
  const clear = () => { ctx.fillStyle = "#000"; ctx.fillRect(0, 0, pad.width, pad.height); };
  clear();
  ctx.lineCap = ctx.lineJoin = "round"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 20;
  let down = false, last = null, pending = false;
  const pos = (e) => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height]; };
  pad.addEventListener("pointerdown", (e) => { down = true; last = pos(e); pad.setPointerCapture(e.pointerId); stroke(e); });
  pad.addEventListener("pointermove", (e) => { if (down) stroke(e); });
  window.addEventListener("pointerup", () => { down = false; last = null; });
  function stroke(e) {
    const p = pos(e);
    ctx.beginPath(); ctx.moveTo(...last); ctx.lineTo(...p); ctx.stroke(); last = p;
    if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; classify(); }); }
  }
  $("#clear").addEventListener("click", () => { clear(); resetBars(); });
}

function resetBars() {
  for (let d = 0; d < 10; d++) { $("#b" + d).style.width = "0"; $("#p" + d).textContent = ""; }
  $("#guess").textContent = "–";
  $("#seen").getContext("2d").clearRect(0, 0, 84, 84);
}

// MNIST-style preprocessing: crop to the ink, fit in 20x20, centre by mass in 28x28
function toMnist(pad) {
  const W = pad.width, src = pad.getContext("2d").getImageData(0, 0, W, W).data;
  let x0 = W, y0 = W, x1 = -1, y1 = -1;
  for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) if (src[(y * W + x) * 4] > 20) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = 20 / Math.max(bw, bh);
  const tmp = document.createElement("canvas"); tmp.width = tmp.height = 28;
  const t = tmp.getContext("2d");
  t.fillStyle = "#000"; t.fillRect(0, 0, 28, 28); t.imageSmoothingQuality = "high";
  const dw = bw * s, dh = bh * s;
  t.drawImage(pad, x0, y0, bw, bh, (28 - dw) / 2, (28 - dh) / 2, dw, dh);
  let img = t.getImageData(0, 0, 28, 28).data, m = 0, cx = 0, cy = 0;
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) { const v = img[(y * 28 + x) * 4]; m += v; cx += v * x; cy += v * y; }
  const sx = Math.round(14 - cx / m), sy = Math.round(14 - cy / m);
  const out = document.createElement("canvas"); out.width = out.height = 28;
  const o = out.getContext("2d"); o.fillStyle = "#000"; o.fillRect(0, 0, 28, 28); o.drawImage(tmp, sx, sy);
  img = o.getImageData(0, 0, 28, 28).data;
  const px = new Float32Array(784);
  for (let i = 0; i < 784; i++) px[i] = img[i * 4] / 255;
  return { px, canvas: out };
}

async function classify() {
  if (!cnn) return;
  const r = toMnist($("#pad"));
  if (!r) return;
  const seen = $("#seen").getContext("2d");
  seen.imageSmoothingEnabled = false; seen.drawImage(r.canvas, 0, 0, 84, 84);
  const { mean, std } = cnn.meta;
  const x = new ort.Tensor("float32", r.px.map((v) => (v - mean) / std), [1, 1, 28, 28]);
  const { y } = await cnn.sess.run({ x });
  const z = Array.from(y.data), m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b);
  const p = e.map((v) => v / s), best = p.indexOf(Math.max(...p));
  p.forEach((v, d) => {
    $("#b" + d).style.width = (v * 100).toFixed(1) + "%";
    $("#b" + d).classList.toggle("top", d === best);
    $("#p" + d).textContent = v >= 0.005 ? (v * 100).toFixed(0) + "%" : "";
  });
  $("#guess").textContent = best;
}

// ------------------------------------------------------------------------------------- leaderboard
const TASKS = {
  mnist: ["MNIST", "image classification, 28×28 gray", "acc"],
  fashion_mnist: ["Fashion-MNIST", "image classification, 28×28 gray", "acc"],
  cifar10: ["CIFAR-10", "image classification, 32×32 RGB", "acc"],
  tiny_imagenet: ["Tiny ImageNet", "200 classes, 32×32 RGB", "acc"],
  tinyshakespeare: ["TinyShakespeare", "character language model, bits/char", "lm"],
  tinystories: ["TinyStories (bytes)", "byte-level language model, bits/byte", "lm"],
  tinystories_bpe: ["TinyStories (BPE-1K)", "1,024-token BPE, bits/byte", "lm"],
  tinystories_bpe4k: ["TinyStories (BPE-4K)", "4,096-token BPE, bits/byte", "lm"],
  tinystories_bpe8k: ["TinyStories (BPE-8K)", "8,192-token BPE, bits/byte", "lm"],
  addition: ["Addition", "train ≤ 8 digits, test 9–16 (OOD accuracy)", "acc"],
  parity: ["Parity", "train ≤ 8 bits, test 9–16 (OOD accuracy)", "acc"],
  ballroom: ["BallRoom", "action-conditioned world model", "acc"],
  cartpole: ["Cart-pole (60K)", "learned dynamics + MPC swing-up, success rate", "acc"],
  cartpole_few: ["Cart-pole (400)", "the same from 400 transitions, success rate", "acc"],
  arm_reach: ["Robot arm (60K)", "learned dynamics + MPC reaching, success rate", "acc"],
  arm_reach_few: ["Robot arm (400)", "the same from 400 transitions, success rate", "acc"],
  quad_hover: ["Drone in wind (60K)", "learned dynamics + MPC hover in unmodelled wind, success rate", "acc"],
  quad_hover_few: ["Drone in wind (120)", "the same from 120 transitions, success rate", "acc"],
  lidar_nav: ["LiDAR navigation", "200 unseen rooms, success rate (policy alone; see the README for the safety filter)", "acc"],
  lidar_nav_traps: ["LiDAR navigation, traps", "rooms with U-shaped pockets, success rate (policy alone)", "acc"],
  line_follow: ["Line following (camera)", "synthetic 80x60 frames, rows judged right (present? where within 4 px)", "acc"],
  line_drive: ["Line following, learned steering", "camera frame to steering by imitation, laps on 50 hard tracks", "acc"],
  line_drive_rand: ["Line following, learned steering (randomized looks)", "the same with each training sequence's appearance randomized", "acc"],
};

let rows = [];
async function initBoard() {
  const csv = await (await fetch("data/leaderboard.csv")).text();
  const [head, ...lines] = csv.trim().split("\n");
  const keys = head.split(",");
  rows = lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [keys[i], v])));
  const tasks = Object.keys(TASKS).filter((t) => rows.some((r) => r.task === t));
  $("#taskSel").innerHTML = tasks.map((t) => `<option value="${t}">${TASKS[t][0]}</option>`).join("");
  $("#taskSel").addEventListener("change", () => { fillBudgets(); renderBoard(); });
  $("#budgetSel").addEventListener("change", renderBoard);
  fillBudgets(); renderBoard();
}
function fillBudgets() {
  const t = $("#taskSel").value;
  const bs = [...new Set(rows.filter((r) => r.task === t).map((r) => +r.budget_s))].sort((a, b) => a - b);
  $("#budgetSel").innerHTML = bs.map((b) => `<option value="${b}">${b >= 60 ? b / 60 + " min" : b + " s"}</option>`).join("");
}
function renderBoard() {
  const t = $("#taskSel").value, b = +$("#budgetSel").value;
  const higher = TASKS[t][2] === "acc";
  const rs = rows.filter((r) => r.task === t && +r.budget_s === b)
    .sort((x, y) => higher ? y.score_mean - x.score_mean : x.score_mean - y.score_mean);
  $("#taskDesc").textContent = `${TASKS[t][1]} · ${higher ? "higher" : "lower"} is better · same wall-clock training budget for every model`;
  const best = rs.length ? +rs[0].score_mean : 0;
  const head = `<thead><tr><th>#</th><th>model</th><th>family</th><th class="num">${rs[0] ? rs[0].metric : ""}</th>
    <th class="num">seeds</th><th class="num">params</th><th class="num">train steps</th><th class="num">latency (ms, bs 1, 1 thread)</th></tr></thead>`;
  const body = rs.map((r, i) => `<tr class="${+r.score_mean === best ? "best" : ""}"><td>${i + 1}</td><td><code>${r.model}</code></td><td>${r.family}</td>
    <td class="num">${fmt(r.score_mean, 4)}${+r.n_seeds > 1 ? ` <small>± ${fmt(r.score_std, 3)}</small>` : ""}</td>
    <td class="num">${r.n_seeds}</td><td class="num">${human(+r.params)}</td><td class="num">${r.steps ? (+r.steps).toLocaleString(undefined, { maximumFractionDigits: 0 }) : "–"}</td>
    <td class="num">${fmt(r.latency_bs1_1t_ms, 2)}</td></tr>`).join("");
  $("#boardTable").innerHTML = head + "<tbody>" + body + "</tbody>";
  const img = $("#plot");
  img.parentElement.hidden = false;
  img.onerror = () => { img.parentElement.hidden = true; };
  img.src = `data/plots/${t}_b${Math.round(b)}.svg`;
}

// ------------------------------------------------------------------------------------- photos
let photoNet = null;
function barsHtml(labels, prefix) {
  return labels.map((l, i) => `<div class="bar"><span>${l}</span><div class="track"><div class="fill" id="${prefix}b${i}"></div></div><em id="${prefix}p${i}"></em></div>`).join("");
}
function showProbs(z, prefix) {
  const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b);
  const p = e.map((v) => v / s), best = p.indexOf(Math.max(...p));
  p.forEach((v, i) => {
    $(`#${prefix}b${i}`).style.width = (v * 100).toFixed(1) + "%";
    $(`#${prefix}b${i}`).classList.toggle("top", i === best);
    $(`#${prefix}p${i}`).textContent = v >= 0.005 ? (v * 100).toFixed(0) + "%" : "";
  });
  return best;
}
async function initPhotos() {
  try {
    const meta = await (await fetch("models/photos.json")).json();
    const sess = await ort.InferenceSession.create("models/photos.onnx", { executionProviders: ["wasm"] });
    photoNet = { meta, sess };
    metaList($("#photoMeta"), [
      ["Model", `<code>${meta.model}</code> (CNN, ${human(meta.params)} params)`],
      ["Data", "CIFAR-10, 50,000 tiny photos, 10 classes"],
      ["Training", `${dur(meta.budget_s)} on ${trainedOn(meta.hardware)}`],
      ["Test accuracy", `${(meta.accuracy * 100).toFixed(1)}%`],
    ]);
    $("#photoBars").innerHTML = barsHtml(meta.classes, "c");
    const ex = $("#examples");
    meta.examples.forEach((e, k) => {
      const c = document.createElement("canvas"); c.width = c.height = 32; c.title = meta.classes[e.label];
      const raw = Uint8Array.from(atob(e.rgb), (ch) => ch.charCodeAt(0));
      const img = c.getContext("2d").createImageData(32, 32);
      for (let i = 0; i < 1024; i++) { img.data.set(raw.subarray(i * 3, i * 3 + 3), i * 4); img.data[i * 4 + 3] = 255; }
      c.getContext("2d").putImageData(img, 0, 0);
      c.addEventListener("click", () => { stopCamera(); classifyPhoto(c); });
      ex.append(c);
      if (k === 0) classifyPhoto(c);
    });
  } catch (e) { metaList($("#photoMeta"), [["Error", String(e)]]); }
  $("#camBtn").addEventListener("click", toggleCamera);
  $("#upload").addEventListener("change", (ev) => {
    stopCamera();
    const f = ev.target.files[0]; if (!f) return;
    const im = new Image();
    im.onload = () => { classifyPhoto(im); URL.revokeObjectURL(im.src); };
    im.src = URL.createObjectURL(f);
  });
}
let camStream = null, camBusy = false;
async function toggleCamera() {
  if (camStream) { stopCamera(); return; }
  const v = $("#cam");
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: 640, height: 480 }, audio: false });
  } catch (e) { $("#camBtn").textContent = "Camera not available"; return; }
  v.srcObject = camStream; await v.play();
  $("#camBtn").textContent = "Stop camera";
  const tick = async () => {
    if (!camStream) return;
    if (!camBusy && !$("#photos").hidden) { camBusy = true; await classifyPhoto(v); camBusy = false; }
    setTimeout(tick, 200);
  };
  tick();
}
function stopCamera() {
  if (!camStream) return;
  camStream.getTracks().forEach((t) => t.stop()); camStream = null;
  $("#cam").srcObject = null; $("#camBtn").textContent = "Use camera";
}

async function classifyPhoto(src) {
  if (!photoNet) return;
  const w = src.videoWidth || src.naturalWidth || src.width, h = src.videoHeight || src.naturalHeight || src.height;
  const side = Math.min(w, h);
  if (!side) return;
  const c = document.createElement("canvas"); c.width = c.height = 32;
  const ctx = c.getContext("2d"); ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, (w - side) / 2, (h - side) / 2, side, side, 0, 0, 32, 32);   // centre crop
  const view = $("#photoView").getContext("2d");
  view.imageSmoothingEnabled = false; view.drawImage(c, 0, 0, 224, 224);
  const d = ctx.getImageData(0, 0, 32, 32).data, { mean, std } = photoNet.meta;
  const x = new Float32Array(3 * 1024);
  for (let ch = 0; ch < 3; ch++) for (let i = 0; i < 1024; i++) x[ch * 1024 + i] = (d[i * 4 + ch] / 255 - mean[ch]) / std[ch];
  const { y } = await photoNet.sess.run({ x: new ort.Tensor("float32", x, [1, 3, 32, 32]) });
  $("#photoGuess").textContent = photoNet.meta.classes[showProbs(Array.from(y.data), "c")];
}

// ------------------------------------------------------------------------------------- world model
const MOVES = [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]];
let wm = null;
class BallRoom {   // port of cpuzoo/data/worldenv.py
  constructor(S, obj, flicker) { this.S = S; this.obj = obj; this.flicker = flicker; this.reset(); }
  reset() {
    const lim = this.S - this.obj, r = () => Math.floor(Math.random() * (lim + 1)), s = () => (Math.random() < .5 ? -1 : 1);
    this.agent = [r(), r()]; this.ball = [r(), r()]; this.vel = [s(), s()]; this.t = 0;
  }
  frame() {
    const { S, obj } = this, f = new Float32Array(2 * S * S);
    const vis = this.t === 0 || Math.random() >= this.flicker;
    for (let dy = 0; dy < obj; dy++) for (let dx = 0; dx < obj; dx++) {
      f[(this.agent[0] + dy) * S + this.agent[1] + dx] = 1;
      if (vis) f[S * S + (this.ball[0] + dy) * S + this.ball[1] + dx] = 1;
    }
    return f;
  }
  step(a) {
    const lim = this.S - this.obj, cl = (v) => Math.max(0, Math.min(lim, v));
    this.agent = [cl(this.agent[0] + MOVES[a][0]), cl(this.agent[1] + MOVES[a][1])];
    for (let k = 0; k < 2; k++) {
      const nx = this.ball[k] + this.vel[k];
      if (nx < 0 || nx > lim) this.vel[k] = -this.vel[k];
      this.ball[k] = cl(this.ball[k] + this.vel[k]);
    }
    this.t++;
  }
}
function objPos(f, ch, S, obj) {   // argmax of a 2x2 box filter, like object_positions()
  let best = -1, at = [0, 0];
  for (let y = 0; y <= S - obj; y++) for (let x = 0; x <= S - obj; x++) {
    let s = 0;
    for (let dy = 0; dy < obj; dy++) for (let dx = 0; dx < obj; dx++) s += f[ch * S * S + (y + dy) * S + x + dx];
    if (s > best) { best = s; at = [y, x]; }
  }
  return at;
}
function drawFrame(cv, f, S, truth) {
  const ctx = cv.getContext("2d"), c = cv.width / S;
  ctx.fillStyle = "#101114"; ctx.fillRect(0, 0, cv.width, cv.width);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const a = f[y * S + x], b = f[S * S + y * S + x];
    if (a < 0.03 && b < 0.03) continue;
    const r = Math.round(40 + 215 * b + 70 * a * (1 - b)), g = Math.round(40 + 180 * a + 110 * b * (1 - a)), bl = Math.round(40 + 90 * a);
    ctx.fillStyle = `rgba(${r},${g},${bl},${Math.min(1, a + b)})`;
    ctx.fillRect(x * c + 1, y * c + 1, c - 2, c - 2);
  }
  if (truth) {   // dashed outline where the hidden ball really is
    ctx.strokeStyle = "rgba(255,150,70,.55)"; ctx.setLineDash([4, 3]); ctx.lineWidth = 2;
    ctx.strokeRect(truth[1] * c + 2, truth[0] * c + 2, 2 * c - 4, 2 * c - 4); ctx.setLineDash([]);
  }
}
async function initWorld() {
  const btn = $("#play");
  try {
    const meta = await (await fetch("models/world.json")).json();
    const sess = await ort.InferenceSession.create("models/world.onnx", { executionProviders: ["wasm"] });
    wm = { meta, sess, env: new BallRoom(meta.size, meta.obj, meta.flicker), real: [], acts: [], dream: [], dacts: [],
           held: 0, playing: false, catches: 0, sinceSync: 0, busy: false };
    metaList($("#worldMeta"), [
      ["Model", `<code>${meta.model}</code> (${human(meta.params)} params)`],
      ["Data", "BallRoom: 4,000 random 16×16 episodes"],
      ["Training", `${dur(meta.budget_s)} on ${trainedOn(meta.hardware)}`],
      ["12-step dream accuracy", `${(meta.pos_acc * 100).toFixed(1)}% of object positions`],
    ]);
    worldReset();
    btn.disabled = false; btn.textContent = "Play";
  } catch (e) { btn.textContent = "Model failed to load"; metaList($("#worldMeta"), [["Error", String(e)]]); }
  btn.addEventListener("click", () => { wm.playing = !wm.playing; btn.textContent = wm.playing ? "Pause" : "Play"; if (wm.playing) loop(); });
  $("#sync").addEventListener("click", worldSync);
  $("#challenge").addEventListener("click", () => {
    worldReset(); wm.catches = 0; wm.touching = false;
    wm.challenge = { end: performance.now() + 30000, who: $("#pilot").checked ? "AI pilot" : "You" };
    if (!wm.playing) { wm.playing = true; btn.textContent = "Pause"; loop(); }
  });
  $("#pilot").addEventListener("change", (e) => { if (e.target.checked && !wm.playing) { wm.playing = true; btn.textContent = "Pause"; loop(); } });
  showBest();
  $("#flicker").addEventListener("change", (e) => { wm.env.flicker = e.target.checked ? wm.meta.flicker : 0; });
  const keys = { ArrowUp: 1, ArrowDown: 2, ArrowLeft: 3, ArrowRight: 4 };
  window.addEventListener("keydown", (e) => {
    if ($("#world").hidden || !(e.key in keys)) return;
    e.preventDefault(); wm.held = keys[e.key];
    if (!wm.playing) { wm.playing = true; btn.textContent = "Pause"; loop(); }
  });
  window.addEventListener("keyup", (e) => { if (e.key in keys && wm.held === keys[e.key]) wm.held = 0; });
  document.querySelectorAll(".dpad button").forEach((b) => {
    const a = +b.dataset.a;
    b.addEventListener("pointerdown", () => { wm.held = a; if (!wm.playing) { wm.playing = true; btn.textContent = "Pause"; loop(); } });
    b.addEventListener("pointerup", () => { wm.held = 0; }); b.addEventListener("pointerleave", () => { wm.held = 0; });
  });
  async function loop() {
    while (wm.playing && !$("#world").hidden) {
      const t0 = performance.now();
      await worldTick(wm.held);
      await new Promise((r) => setTimeout(r, Math.max(0, 220 - (performance.now() - t0))));
    }
    if ($("#world").hidden) { wm.playing = false; btn.textContent = "Play"; }
  }
}
function worldReset() {
  wm.env.reset(); wm.real = []; wm.acts = [];
  for (let i = 0; i < wm.meta.ctx; i++) {   // a few real frames for the model to start from
    wm.real.push(wm.env.frame()); const a = 0; wm.acts.push(a); wm.env.step(a);
  }
  wm.real.push(wm.env.frame());
  worldSync();
}
function worldSync() {
  const W = wm.meta.train_len;
  wm.dream = wm.real.slice(-W).map((f) => f.slice()); wm.dacts = wm.acts.slice(-(wm.dream.length - 1));
  wm.sinceSync = 0; render();
}
async function predict(frames, acts) {
  const { size: S } = wm.meta, t = frames.length, x = new Float32Array(t * 2 * S * S);
  frames.forEach((f, i) => x.set(f, i * 2 * S * S));
  const out = await wm.sess.run({
    frames: new ort.Tensor("float32", x, [1, t, 2, S, S]),
    actions: new ort.Tensor("int64", BigInt64Array.from(acts, BigInt), [1, t]),
  });
  return Float32Array.from(out.y.data);
}
async function pilotAction() {
  // 1-step belief from the real history: where does the model think the ball is next?
  // (it can "see" the ball through the flicker because it remembers where it was going)
  const W = wm.meta.train_len, frames = wm.real.slice(-W), acts = wm.acts.slice(-(frames.length - 1)).concat([0]);
  const pred = await predict(frames, acts), { size: S, obj } = wm.meta;
  const b = objPos(pred, 1, S, obj), g = wm.env.agent;
  wm.belief = b;
  const dy = b[0] - g[0], dx = b[1] - g[1];
  if (dy === 0 && dx === 0) return 0;
  if (Math.abs(dy) >= Math.abs(dx)) return dy < 0 ? 1 : 2;
  return dx < 0 ? 3 : 4;
}
function showBest() {
  const best = JSON.parse(localStorage.getItem("cpuzoo-ballroom-best") || "{}");
  $("#best").textContent = Object.keys(best).length ? Object.entries(best).map(([k, v]) => `${k} ${v}`).join(" · ") : "–";
}
async function worldTick(a) {
  if (wm.busy) return; wm.busy = true;
  const W = wm.meta.train_len;
  wm.belief = null;
  if ($("#pilot").checked) a = await pilotAction();
  if (wm.challenge) {
    const left = (wm.challenge.end - performance.now()) / 1000;
    if (left <= 0) {
      const best = JSON.parse(localStorage.getItem("cpuzoo-ballroom-best") || "{}"), who = wm.challenge.who;
      best[who] = Math.max(best[who] || 0, wm.catches);
      localStorage.setItem("cpuzoo-ballroom-best", JSON.stringify(best));
      $("#timer").textContent = `time! ${who}: ${wm.catches} catches`;
      wm.challenge = null; wm.playing = false; $("#play").textContent = "Play"; showBest(); wm.busy = false; return;
    }
    $("#timer").textContent = `${left.toFixed(0)} s left`;
  }
  // real world
  wm.acts.push(a); wm.env.step(a); wm.real.push(wm.env.frame());
  if (wm.real.length > 64) { wm.real.shift(); wm.acts.shift(); }
  // dream: the model only ever sees its own previous predictions
  wm.dacts.push(a);
  const frames = wm.dream.slice(-W), acts = wm.dacts.slice(-frames.length);
  wm.dream.push(await predict(frames, acts));
  if (wm.dream.length > W + 1) { wm.dream.shift(); wm.dacts.shift(); }
  wm.sinceSync++;
  const ag = wm.env.agent, bl = wm.env.ball;
  const touching = Math.abs(ag[0] - bl[0]) <= 1 && Math.abs(ag[1] - bl[1]) <= 1;
  if (touching && !wm.touching) wm.catches++;
  wm.touching = touching;
  wm.busy = false; render();
}
function render() {
  const { size: S, obj } = wm.meta, real = wm.real[wm.real.length - 1], dream = wm.dream[wm.dream.length - 1];
  drawFrame($("#realCv"), real, S, wm.env.ball);
  if (wm.belief) {
    const ctx = $("#realCv").getContext("2d"), c = $("#realCv").width / S;
    ctx.strokeStyle = "rgba(255,255,255,.85)"; ctx.setLineDash([2, 3]); ctx.lineWidth = 1.5;
    ctx.strokeRect(wm.belief[1] * c + 5, wm.belief[0] * c + 5, 2 * c - 10, 2 * c - 10); ctx.setLineDash([]);
  }
  drawFrame($("#dreamCv"), dream, S, null);
  const da = objPos(dream, 0, S, obj), db = objPos(dream, 1, S, obj);
  const err = (p, q) => Math.max(Math.abs(p[0] - q[0]), Math.abs(p[1] - q[1]));
  $("#drift").textContent = wm.sinceSync ? `block ${err(da, wm.env.agent)} cells, ball ${err(db, wm.env.ball)} cells off` : "in sync";
  $("#dreamAge").textContent = wm.sinceSync ? `(dreaming for ${wm.sinceSync} steps)` : "(just woke up)";
  $("#catches").textContent = wm.catches;
}

// ------------------------------------------------------------------------------------- looped adder
let adder = null;
async function initAdder() {
  const btn = $("#think");
  try {
    const meta = await (await fetch("models/adder.json")).json();
    const sess = await ort.InferenceSession.create("models/adder.onnx", { executionProviders: ["wasm"] });
    adder = { meta, sess };
    metaList($("#adderMeta"), [
      ["Model", `<code>${meta.model}</code> (1 shared block, ${human(meta.params)} params)`],
      ["Data", `random sums of 1–${meta.train_max}-digit numbers`],
      ["Training", `${dur(meta.budget_s)} on ${trainedOn(meta.hardware)}`],
      ["Exact answers", `${(meta.acc_id * 100).toFixed(1)}% (≤ ${meta.train_max} digits), ${(meta.acc_ood * 100).toFixed(1)}% (${meta.train_max + 1}–${meta.ood_max}, never seen)`],
    ]);
    const pl = meta.per_length || {};
    $("#lenChart").innerHTML = Object.keys(pl).map((L) => `<div class="lc ${+L > meta.train_max ? "ood" : ""}" title="${L} digits: ${(pl[L] * 100).toFixed(1)}%">
      <div style="height:${(pl[L] * 100).toFixed(1)}%"></div><span>${L}</span></div>`).join("");
    btn.disabled = false; btn.textContent = "Think";
  } catch (e) { btn.textContent = "Model failed to load"; metaList($("#adderMeta"), [["Error", String(e)]]); }
  btn.addEventListener("click", think);
  $("#extra").addEventListener("input", (e) => { $("#extraOut").textContent = (e.target.value > 0 ? "+" : "") + e.target.value; });
  $("#randomize").addEventListener("click", () => {
    const r = (n) => Array.from({ length: n }, (_, i) => (i === 0 ? 1 + Math.floor(Math.random() * 9) : Math.floor(Math.random() * 10))).join("");
    $("#numA").value = r(12); $("#numB").value = r(12); think();
  });
  ["#numA", "#numB"].forEach((s) => $(s).addEventListener("input", (e) => { e.target.value = e.target.value.replace(/\D/g, "").slice(0, 16); }));
}
async function think() {
  if (!adder) return;
  const A = $("#numA").value || "0", B = $("#numB").value || "0";
  const n = Math.max(A.length, B.length), L = n + 1;
  const a = A.padStart(n, "0").split("").reverse().map(Number).concat([0]);
  const b = B.padStart(n, "0").split("").reverse().map(Number).concat([0]);
  const x = new ort.Tensor("int64", BigInt64Array.from(a.map((d, i) => BigInt(10 * d + b[i]))), [1, L]);
  const truth = (BigInt(A) + BigInt(B)).toString().padStart(L, "0");
  const loops = Math.max(1, n + adder.meta.offset + +$("#extra").value), D = adder.meta.dim;
  $("#loopNote").textContent = `${n} digits → ${loops} loops${n > adder.meta.train_max ? " · longer than anything in training" : ""}`;
  const box = $("#thoughts"); box.innerHTML = `<div class="trow head"><span>loop</span><span class="digits">${truth.split("").map((d) => `<i>${d}</i>`).join("")}</span><span>correct answer</span></div>`;
  let h = new ort.Tensor("float32", new Float32Array(L * D), [1, L, D]);
  for (let k = 1; k <= loops; k++) {
    const out = await adder.sess.run({ x, h });
    h = out.h_out;
    const z = out.logits.data, digits = [];
    for (let i = 0; i < L; i++) { let best = 0; for (let d = 1; d < 10; d++) if (z[i * 10 + d] > z[i * 10 + best]) best = d; digits.push(best); }
    const msd = digits.reverse().join(""), ok = msd === truth;
    const row = document.createElement("div"); row.className = "trow" + (k === loops ? " final" : "");
    row.innerHTML = `<span>${k}</span><span class="digits">${msd.split("").map((d, i) => `<i class="${d === truth[i] ? "ok" : "bad"}">${d}</i>`).join("")}</span>
      <span>${ok ? "✓ exact" : `${[...msd].filter((d, i) => d === truth[i]).length}/${L} digits`}</span>`;
    box.append(row);
    await new Promise((r) => setTimeout(r, 60));
  }
}

const TABS = ["story", "digits", "photos", "world", "adder", "pole", "arm", "drone", "robot", "lines", "board"];
const fromHash = () => (TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "story");
window.addEventListener("hashchange", () => show(fromHash()));
show(fromHash());
