// "Follow a line": a robot's camera view, live. Every frame from the phone's rear camera is
// shrunk to 80x60 grayscale and fed to a small CNN trained on synthetic, domain-randomized
// frames (cpuzoo/data/lines.py). It answers, for a near, a middle and a far row: is the line
// there, and where? From that, a line-following robot steers.
"use strict";

let lines = null;
async function initLines() {
  const L = lines = { sess: null, meta: null, stream: null, busy: false, loopId: 0, ema: null, fps: 0, ms: 0, last: 0, ex: 0 };
  const cv = $("#lineCv"), ctx = cv.getContext("2d"), small = document.createElement("canvas");
  const status = (t) => ($("#lineStatus").textContent = t);
  small.width = 80; small.height = 60;
  const sctx = small.getContext("2d", { willReadFrequently: true });
  try {
    L.meta = await (await fetch("models/lines.json")).json();
    L.sess = await ort.InferenceSession.create("models/lines.onnx", { executionProviders: ["wasm"] });
    metaList($("#lineMeta"), [["Model", `${L.meta.model}, ${human(L.meta.params)} params`],
      ["Trained", `${dur(L.meta.budget_s)} on ${trainedOn(L.meta.hardware)}`],
      ["Training images", "synthetic only (no photos)"],
      ["Rows right (synthetic test)", `${Math.round(100 * L.meta.line_hit)}%`]]);
    status("Press “Use camera” and point the phone at a line on the floor or on paper (or try a sample frame).");
    $("#lineCam").disabled = false; $("#lineSample").disabled = false;
    initTrack(L.sess, L.meta);
    fetch("models/steer.json").then((r) => r.json()).then(async (m) => {
      L.steerMeta = m; L.steerSess = await ort.InferenceSession.create("models/steer.onnx", { executionProviders: ["wasm"] });
    }).catch(() => {});
  } catch (e) { status("Could not load the model: " + e); return; }

  // ---- one frame: crop to 4:3, shrink to 80x60 gray, run, draw
  async function run(src) {
    const w = src.videoWidth || src.naturalWidth || src.width, h = src.videoHeight || src.naturalHeight || src.height;
    if (!w || !h) return;
    let cw = w, ch = h;                               // centre crop to 4:3
    if (w / h > 4 / 3) cw = h * 4 / 3; else ch = w * 3 / 4;
    const sx = (w - cw) / 2, sy = (h - ch) / 2;
    ctx.drawImage(src, sx, sy, cw, ch, 0, 0, cv.width, cv.height);
    sctx.imageSmoothingQuality = "medium";
    sctx.drawImage(src, sx, sy, cw, ch, 0, 0, 80, 60);
    const d = sctx.getImageData(0, 0, 80, 60).data, x = new Float32Array(4800);
    for (let i = 0; i < 4800; i++) x[i] = (0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]) / 255;
    const t0 = performance.now();
    const { y } = await L.sess.run({ x: new ort.Tensor("float32", x, [1, 1, 60, 80]) });
    L.ms = L.ms ? 0.9 * L.ms + 0.1 * (performance.now() - t0) : performance.now() - t0;
    if (L.steerSess) {                                  // learned steering, straight from the frame
      const feeds = { x: new ort.Tensor("float32", x, [1, 1, 60, 80]) };
      if (L.steerMeta.recurrent) feeds.h = (L.stream && L.h) || new ort.Tensor("float32", new Float32Array(L.steerMeta.hidden), [1, 1, L.steerMeta.hidden]);
      const r = await L.steerSess.run(feeds), l = r.y.data[0];
      L.h = r.h1;                                       // memory across camera frames (reset for single images)
      L.learned = L.learned === undefined || !$("#lineSmooth").checked ? l : 0.5 * L.learned + 0.5 * l;
    }
    const o = Array.from(y.data), p = o.slice(0, 3).map((z) => 1 / (1 + Math.exp(-z))), xs = o.slice(3);
    // light smoothing over frames (a camera shakes); reset when the line disappears
    if (!L.ema || !$("#lineSmooth").checked) L.ema = { p: p.slice(), x: xs.slice() };
    else for (let k = 0; k < 3; k++) {
      L.ema.p[k] = 0.5 * L.ema.p[k] + 0.5 * p[k];
      L.ema.x[k] = p[k] > 0.5 && L.ema.p[k] > 0.5 ? 0.5 * L.ema.x[k] + 0.5 * xs[k] : xs[k];
    }
    drawOverlay(L.ema.p, L.ema.x);
    const view = $("#lineInput").getContext("2d");      // what the model sees: 80x60 gray, magnified
    view.imageSmoothingEnabled = false;
    for (let i = 0; i < 4800; i++) { const g = Math.round(x[i] * 255); d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = g; }
    const gray = new ImageData(d, 80, 60); sctx.putImageData(gray, 0, 0);
    view.drawImage(small, 0, 0, 160, 120);
    stats(L.ema.p, L.ema.x);
  }

  function steering(p, xs) {
    const seen = p.map((v) => v > 0.5);
    if (!seen[0] && !seen[1]) return null;               // nothing close enough to steer by
    const near = seen[0] ? xs[0] : xs[1];
    const far = seen[2] ? xs[2] : seen[1] ? xs[1] : near;
    return Math.max(-1, Math.min(1, 0.8 * near + 0.6 * (far - near)));   // where it is + where it goes
  }

  function drawOverlay(p, xs) {
    const css = getComputedStyle(document.body), acc = css.getPropertyValue("--accent"), warn = css.getPropertyValue("--warn");
    const W = cv.width, H = cv.height, rows = L.meta.rows;
    ctx.lineWidth = 1; ctx.strokeStyle = "rgba(255,255,255,0.55)"; ctx.setLineDash([6, 6]);
    rows.forEach((r) => { ctx.beginPath(); ctx.moveTo(0, r * H); ctx.lineTo(W, r * H); ctx.stroke(); });
    ctx.setLineDash([]);
    const pts = rows.map((r, k) => (p[k] > 0.5 ? [(xs[k] + 1) / 2 * W, r * H] : null));
    ctx.strokeStyle = acc; ctx.lineWidth = 5; ctx.lineCap = "round"; ctx.beginPath();
    let started = false;
    pts.forEach((q) => { if (!q) return; started ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); started = true; });
    ctx.stroke();
    pts.forEach((q, k) => {
      if (!q) return;
      ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(q[0], q[1], 10, 0, 7); ctx.fill();
      ctx.fillStyle = acc; ctx.beginPath(); ctx.arc(q[0], q[1], 7, 0, 7); ctx.fill();
    });
    // steering gauge at the bottom: where a line-following robot would turn
    const s = steering(p, xs), cx = W / 2, cy = H - 26;
    ctx.fillStyle = "rgba(0,0,0,0.45)"; ctx.fillRect(cx - 150, cy - 16, 300, 32);
    ctx.fillStyle = "#fff"; ctx.fillRect(cx - 1, cy - 12, 2, 24);
    if (s === null) {
      ctx.fillStyle = warn; ctx.font = "600 16px system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText("no line: stop and search", cx, cy + 6);
    } else {
      ctx.fillStyle = acc; ctx.fillRect(Math.min(cx, cx + s * 140), cy - 9, Math.abs(s * 140), 18);
      ctx.beginPath(); ctx.arc(cx + s * 140, cy, 9, 0, 7); ctx.fill();
    }
    ctx.font = "600 12px system-ui, sans-serif"; ctx.textAlign = "left"; ctx.fillStyle = "#fff";
    ctx.fillText("rule", cx - 146, cy - 4);
    if (L.learned !== undefined) {                      // second gauge: the learned steering
      const ly = 22, l = L.learned;                     // at the top, clear of the row dots
      ctx.fillStyle = "rgba(0,0,0,0.45)"; ctx.fillRect(cx - 150, ly - 12, 300, 24);
      ctx.fillStyle = "#fff"; ctx.fillRect(cx - 1, ly - 9, 2, 18); ctx.fillText("learned", cx - 146, ly - 1);
      ctx.fillStyle = "rgba(255,255,255,0.85)"; ctx.fillRect(Math.min(cx, cx + l * 140), ly - 5, Math.abs(l * 140), 10);
      ctx.beginPath(); ctx.arc(cx + l * 140, ly, 7, 0, 7); ctx.fill();
    }
  }

  const word = (s) => (s === null ? "no line" : Math.abs(s) < 0.15 ? "straight" : s < 0 ? `left ${Math.round(-100 * s)}%` : `right ${Math.round(100 * s)}%`);
  function stats(p, xs) {
    const s = steering(p, xs);
    const pc = (v) => `${Math.round(100 * v)}%`;
    metaList($("#lineStats"), [
      ["Steer (rule)", word(s)],
      ["Steer (learned)", L.learned === undefined ? "loading…" : word(L.learned)],
      ["Line seen (near / mid / far)", `${pc(p[0])} / ${pc(p[1])} / ${pc(p[2])}`],
      ["Model time", `${L.ms.toFixed(1)} ms per frame`],
      ["Frames per second", L.stream ? L.fps.toFixed(0) : "–"]]);
  }

  async function loop(id) {
    const v = $("#lineVideo");
    while (id === L.loopId && L.stream) {
      const t = performance.now();
      if (v.readyState >= 2) await run(v);
      L.fps = L.last ? 0.9 * L.fps + 0.1 * (1000 / Math.max(1, t - L.last)) : 0;
      L.last = t;
      await new Promise((r) => requestAnimationFrame(r));
    }
  }

  async function startCamera() {
    if (L.stream) { stopLines(); return; }
    const v = $("#lineVideo");
    try {
      L.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    } catch (e) { status("Camera not available here (it needs https and permission). Try a sample frame or a photo instead."); return; }
    v.srcObject = L.stream; await v.play();
    $("#lineCam").textContent = "Stop camera"; L.ema = null; L.last = 0;
    status("Live. Point the camera down at a line, about as a small robot would see it.");
    loop(++L.loopId);
  }
  L.stop = () => {
    L.loopId++;
    if (L.stream) { L.stream.getTracks().forEach((t) => t.stop()); L.stream = null; }
    $("#lineVideo").srcObject = null; $("#lineCam").textContent = "Use camera";
  };

  function sample() {
    stopLines();
    const ex = L.meta.examples[L.ex++ % L.meta.examples.length], bytes = Uint8Array.from(atob(ex), (c) => c.charCodeAt(0));
    const img = new ImageData(80, 60);
    for (let i = 0; i < 4800; i++) { img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = bytes[i]; img.data[4 * i + 3] = 255; }
    const c = document.createElement("canvas"); c.width = 80; c.height = 60; c.getContext("2d").putImageData(img, 0, 0);
    L.ema = null; ctx.imageSmoothingEnabled = false; run(c).then(() => (ctx.imageSmoothingEnabled = true));
    status("A synthetic test frame (the kind it was trained on). Press again for another.");
  }

  $("#lineCam").addEventListener("click", startCamera);
  $("#lineSample").addEventListener("click", sample);
  $("#lineFile").addEventListener("change", (e) => {
    const f = e.target.files[0]; if (!f) return;
    stopLines();
    const im = new Image();
    im.onload = () => { L.ema = null; run(im); status("Your photo."); };
    im.src = URL.createObjectURL(f);
  });
  ctx.fillStyle = getComputedStyle(document.body).getPropertyValue("--line"); ctx.fillRect(0, 0, cv.width, cv.height);
}
function stopLines() { if (lines && lines.stop) lines.stop(); stopTrack(); }
