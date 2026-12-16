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
  if (!loaded[tab]) { loaded[tab] = true; ({ story: initStory, digits: initDigits, board: initBoard })[tab](); }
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
let lm = null;
async function initStory() {
  const btn = $("#gen");
  try {
    const meta = await (await fetch("models/story.json")).json();
    const sess = await ort.InferenceSession.create("models/story.onnx", { executionProviders: ["wasm"] });
    lm = { meta, sess, tok: new BPETokenizer(meta.merges) };
    metaList($("#storyMeta"), [
      ["Model", `<code>${meta.model}</code> (GPT, ${human(meta.params)} params)`],
      ["Data", "TinyStories, 64 MB slice, 4,096-token BPE"],
      ["Training", `${dur(meta.budget_s)} on ${trainedOn(meta.hardware)}${meta.steps ? `, ${meta.steps.toLocaleString()} steps` : ""}`],
      ["Validation", `${fmt(meta.val_bpc)} bits / byte`],
    ]);
    btn.disabled = false; btn.textContent = "Generate";
  } catch (e) {
    btn.textContent = "Model failed to load";
    metaList($("#storyMeta"), [["Error", String(e)]]);
  }
}

function sample(logits, temperature, topK = 40) {
  const V = logits.length, idx = Array.from({ length: V }, (_, i) => i);
  idx.sort((a, b) => logits[b] - logits[a]);
  const top = idx.slice(0, topK), m = logits[top[0]];
  const w = top.map((i) => Math.exp((logits[i] - m) / temperature));
  let r = Math.random() * w.reduce((a, b) => a + b, 0);
  for (let k = 0; k < top.length; k++) { r -= w[k]; if (r <= 0) return top[k]; }
  return top[top.length - 1];
}

let running = false;
async function generate() {
  if (!lm) return;
  if (running) { running = false; return; }
  running = true;
  const btn = $("#gen"); btn.textContent = "Stop";
  const out = $("#storyOut"), prompt = $("#prompt").value;
  const temperature = +$("#temp").value, n = +$("#len").value, T = lm.meta.seq_len;
  let ids = lm.tok.encode(prompt);
  if (!ids.length) ids = lm.tok.encode(" ");
  const dec = new TextDecoder("utf-8");
  out.innerHTML = "";
  const p = document.createElement("span"); p.className = "prompt"; p.textContent = prompt;
  const g = document.createElement("span"); g.className = "gen";
  out.append(p, g);
  let text = "", t0 = performance.now();
  for (let i = 0; i < n && running; i++) {
    const ctx = ids.slice(-T);
    const x = new ort.Tensor("int64", BigInt64Array.from(ctx, BigInt), [1, ctx.length]);
    const { y } = await lm.sess.run({ x });
    const next = sample(y.data, temperature);
    ids.push(next);
    text += dec.decode(lm.tok.bytes(next), { stream: true });
    g.textContent = text;
    const dt = (performance.now() - t0) / 1000;
    $("#tps").textContent = `${((i + 1) / dt).toFixed(1)} tokens/s (${(dt * 1000 / (i + 1)).toFixed(1)} ms/token)`;
    if (i % 4 === 3) await new Promise((r) => setTimeout(r, 0));   // keep the page responsive
  }
  running = false; btn.textContent = "Generate";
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

show(["story", "digits", "board"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "story");
