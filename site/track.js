// "Virtual robot" (Follow a line tab): a robot on a taped track that sees only through its own
// camera. Every 50 ms the camera image is rendered from the floor with perspective (80x60 gray),
// the same CNN as the live camera finds the line, and the same steering rule turns the wheels.
// Mirrors cpuzoo/data/linetrack.py (screen coordinates: x right, y down, turning right = +heading).
"use strict";

let track = null;
function initTrack(sess, meta) {
  const P = meta.track, H = meta.H, W = meta.W, ROWS = meta.rows, M = 600, RES = P.ARENA / M;
  const T = track = { sess, run: false, pts: null, closed: true, G: null, laps: 0, pos: [0, 0], hd: 0,
    progress: 0, idx: 0, last: 1, trail: [], loopId: 0, drawing: null, out: null, img: null, brain: "cnn" };
  const cv = $("#trackCv"), ctx = cv.getContext("2d"), cam = $("#trackCam"), cctx = cam.getContext("2d");
  const floorCv = document.createElement("canvas"); floorCv.width = floorCv.height = M;
  const fctx = floorCv.getContext("2d", { willReadFrequently: true });
  const status = (t) => ($("#trackStatus").textContent = t);
  const css = (v) => getComputedStyle(document.body).getPropertyValue(v);
  const rnd = (a = 0, b = 1) => a + Math.random() * (b - a);

  // camera table: depth and lateral offset of every pixel (same as camera_grid in Python)
  const camZ = new Float32Array(H * W), camL = new Float32Array(H * W);
  for (let v = 0; v < H; v++) {
    const f = 1 - (v + 0.5) / H, z = 1 / ((1 - f) / P.NEAR + f / P.FAR);
    for (let u = 0; u < W; u++) { camZ[v * W + u] = z; camL[v * W + u] = ((u + 0.5) / W * 2 - 1) * z * P.TAN; }
  }

  // ---- tracks
  function randomTrack() {
    const r0 = 0.62 + 0.25 * Math.random(), amp = [0.25, 0.15, 0.08].map((a) => rnd(-a, a)), ph = [0, 0, 0].map(() => rnd(0, 2 * Math.PI));
    const pts = [];
    for (let i = 0; i < 720; i++) {
      const phi = i / 720 * 2 * Math.PI;
      const r = r0 * (1 + amp.reduce((s, a, k) => s + a * Math.cos((k + 2) * phi + ph[k]), 0));
      pts.push([P.ARENA / 2 + r * Math.cos(phi), P.ARENA / 2 + r * Math.sin(phi)]);
    }
    return pts;
  }
  function minRadius(pts) {
    let m = 1e9; const n = pts.length;
    for (let i = 0; i < n; i++) {
      const a = pts[(i + n - 1) % n], b = pts[i], c = pts[(i + 1) % n];
      const ab = Math.hypot(b[0] - a[0], b[1] - a[1]), bc = Math.hypot(c[0] - b[0], c[1] - b[1]), ca = Math.hypot(a[0] - c[0], a[1] - c[1]);
      const cr = Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
      m = Math.min(m, ab * bc * ca / (2 * cr + 1e-12));
    }
    return m;
  }
  function hardTrack() {                              // tight S-bends (>= 10 cm radius) and 3 gaps
    const r0 = 0.7 + 0.2 * Math.random(), ph = [0, 0, 0, 0, 0, 0].map(() => rnd(0, 2 * Math.PI));
    let amp = [0.25, 0.18, 0.12, 0.09, 0.07, 0.06].map((a) => rnd(-a, a)), pts;
    const make = () => Array.from({ length: 720 }, (_, i) => {
      const phi = i / 720 * 2 * Math.PI, r = r0 * (1 + amp.reduce((s, a, k) => s + a * Math.cos((k + 2) * phi + ph[k]), 0));
      return [P.ARENA / 2 + r * Math.cos(phi), P.ARENA / 2 + r * Math.sin(phi)];
    });
    for (let t = 0; t < 30; t++) { pts = make(); if (minRadius(pts) >= 0.1) break; amp = amp.map((a) => a * 0.9); }
    const gaps = [0, 1, 2].map(() => [rnd(0.5, 2 * Math.PI - 0.5), rnd(0.02, 0.05) / r0]);
    const gap = pts.map((_, i) => gaps.some(([c, h]) => Math.abs(((i / 720 * 2 * Math.PI - c + 3 * Math.PI) % (2 * Math.PI)) - Math.PI) < h));
    return { pts, gap };
  }
  function resample(raw, step = 0.0055) {            // drawn paths: even spacing, like the random tracks
    const out = [raw[0]]; let carry = 0;
    for (let i = 1; i < raw.length; i++) {
      const a = raw[i - 1], b = raw[i], d = Math.hypot(b[0] - a[0], b[1] - a[1]);
      let t = step - carry;
      while (t <= d) { out.push([a[0] + (b[0] - a[0]) * t / d, a[1] + (b[1] - a[1]) * t / d]); t += step; }
      carry = d - (t - step);
    }
    return out;
  }

  // ---- the floor: randomized like the training images, the tape drawn on top
  function paintFloor() {
    const base = rnd(0.3, 0.8), g = (x) => `rgb(${x * 255 | 0},${x * 255 | 0},${x * 255 | 0})`;
    fctx.fillStyle = g(base); fctx.fillRect(0, 0, M, M);
    const blot = document.createElement("canvas"); blot.width = blot.height = 10;
    const bctx = blot.getContext("2d"), bi = bctx.createImageData(10, 10);
    for (let i = 0; i < 100; i++) { const v = (base + rnd(-0.12, 0.12)) * 255; bi.data.set([v, v, v, 255], 4 * i); }
    bctx.putImageData(bi, 0, 0);
    fctx.imageSmoothingEnabled = true; fctx.globalAlpha = 0.8; fctx.drawImage(blot, 0, 0, M, M); fctx.globalAlpha = 1;
    const grad = fctx.createLinearGradient(rnd(0, M), rnd(0, M), rnd(0, M), rnd(0, M));
    grad.addColorStop(0, `rgba(0,0,0,${rnd(0, 0.2)})`); grad.addColorStop(1, `rgba(255,255,255,${rnd(0, 0.15)})`);
    fctx.fillStyle = grad; fctx.fillRect(0, 0, M, M);
    if (Math.random() < 0.4) {                           // tiles
      const per = rnd(0.15, 0.45) / RES; fctx.strokeStyle = `rgba(0,0,0,${rnd(0.1, 0.25)})`; fctx.lineWidth = 1;
      for (let s = per; s < M; s += per) { fctx.beginPath(); fctx.moveTo(s, 0); fctx.lineTo(s, M); fctx.moveTo(0, s); fctx.lineTo(M, s); fctx.stroke(); }
    }
    const dark = Math.random() < 0.75, c = Math.max(0.02, Math.min(1, base + (dark ? -1 : 1) * rnd(0.25, 0.65)));
    const tape = g(c);
    fctx.strokeStyle = tape; fctx.lineCap = fctx.lineJoin = "round";
    fctx.lineWidth = rnd(0.018, 0.034) / RES;
    if (T.gap) {                                         // tape with pieces missing
      fctx.lineCap = "butt"; fctx.beginPath(); let pen = false;
      for (let i = 0; i <= T.pts.length; i++) {
        const j = i % T.pts.length, p = T.pts[j];
        if (T.gap[j]) { pen = false; continue; }
        pen ? fctx.lineTo(p[0] / RES, p[1] / RES) : fctx.moveTo(p[0] / RES, p[1] / RES); pen = true;
      }
      fctx.stroke(); fctx.lineCap = "round";
    } else {
      fctx.beginPath(); T.pts.forEach((p, i) => (i ? fctx.lineTo(p[0] / RES, p[1] / RES) : fctx.moveTo(p[0] / RES, p[1] / RES)));
      if (T.closed) fctx.closePath();
      fctx.stroke();
    }
    for (let k = 0; k < 8; k++) {                        // clutter: short pieces of tape and marks
      const x = rnd(0, M), y = rnd(0, M), a = rnd(0, Math.PI), L = rnd(0.03, 0.15) / RES;
      fctx.globalAlpha = rnd(0.3, 0.9); fctx.lineWidth = rnd(0.004, 0.024) / RES;
      fctx.beginPath(); fctx.moveTo(x, y); fctx.lineTo(x + L * Math.cos(a), y + L * Math.sin(a)); fctx.stroke();
    }
    fctx.globalAlpha = 1;
    if (Math.random() < 0.5) {                           // a soft shadow edge
      const a = rnd(0, 2 * Math.PI), o = rnd(-0.3, 0.3) * M, w = rnd(4, 40);
      const cx = M / 2 + o * Math.cos(a), cy = M / 2 + o * Math.sin(a);
      const sg = fctx.createLinearGradient(cx - w * Math.cos(a), cy - w * Math.sin(a), cx + w * Math.cos(a), cy + w * Math.sin(a));
      const s = rnd(0.2, 0.6); sg.addColorStop(0, "rgba(0,0,0,0)"); sg.addColorStop(1, `rgba(0,0,0,${s})`);
      fctx.fillStyle = sg; fctx.fillRect(0, 0, M, M);
    }
    const d = fctx.getImageData(0, 0, M, M).data;
    T.G = new Float32Array(M * M);
    for (let i = 0; i < M * M; i++) T.G[i] = d[4 * i] / 255;
  }

  // ---- the robot
  function reset() {
    const p = T.pts, d = [p[1][0] - p[0][0], p[1][1] - p[0][1]];
    T.pos = p[0].slice(); T.hd = Math.atan2(d[1], d[0]); T.progress = 0; T.idx = 0; T.laps = 0; T.last = 1; T.trail = [];
    T.lastSteer = 0; T.unseen = 0; T.coasting = false; T.best = 0; T.stall = 0; T.h = null;
    let len = 0; T.cum = [0];
    for (let i = 1; i <= p.length; i++) { if (i === p.length && !T.closed) break; const a = p[i - 1], b = p[i % p.length]; len += Math.hypot(b[0] - a[0], b[1] - a[1]); T.cum.push(len); }
    T.length = len; T.lost = false; T.done = false;
  }
  function sample(x, y) {                               // bilinear lookup on the floor (border clamp)
    const fx = Math.min(M - 1.001, Math.max(0, x / RES - 0.5)), fy = Math.min(M - 1.001, Math.max(0, y / RES - 0.5));
    const i = fx | 0, j = fy | 0, a = fx - i, b = fy - j, G = T.G, k = j * M + i;
    return (G[k] * (1 - a) + G[k + 1] * a) * (1 - b) + (G[k + M] * (1 - a) + G[k + M + 1] * a) * b;
  }
  function renderCam() {
    const x = new Float32Array(H * W), c = Math.cos(T.hd), s = Math.sin(T.hd);
    for (let i = 0; i < H * W; i++) {
      const z = camZ[i], l = camL[i];
      x[i] = Math.min(1, Math.max(0, sample(T.pos[0] + z * c - l * s, T.pos[1] + z * s + l * c) + 0.02 * (Math.random() + Math.random() + Math.random() - 1.5) * 2));
    }
    return x;
  }
  function rowScan(img) {                               // line_classic, ported
    const out = [];
    const xs = ROWS.map((r) => {
      const y = Math.floor(r * H), band = new Float32Array(W);
      for (let u = 0; u < W; u++) { let s = 0, n = 0; for (let v = Math.max(0, y - 2); v < Math.min(H, y + 3); v++) { s += img[v * W + u]; n++; } band[u] = s / n; }
      const sm = band.map((_, u) => ((band[u - 1] || 0) + band[u] + (band[u + 1] || 0)) / 3);
      const med = (a) => { const b = Float32Array.from(a).sort(); return (b[39] + b[40]) / 2; };
      const m = med(sm), dev = sm.map((v) => Math.abs(v - m)), noise = med(dev) + 1e-3;
      let best = 0; dev.forEach((v, u) => { if (v > dev[best]) best = u; });
      out.push(dev[best] / noise - meta.classic_k);
      return (best + 0.5) / W * 2 - 1;
    });
    return out.concat(xs);
  }
  function steer(o) {
    const p = o.slice(0, 3).map((z) => z > 0), x = o.slice(3);
    if (!p[0] && !p[1]) return T.bridge && p[2] ? Math.max(-1, Math.min(1, 0.9 * x[2])) : null;
    const near = p[0] ? x[0] : x[1], far = p[2] ? x[2] : p[1] ? x[1] : near;
    return Math.max(-1, Math.min(1, 0.8 * near + 0.6 * (far - near)));
  }
  async function control() {
    const img = renderCam();
    let o;
    let s;
    if (T.brain === "e2e") {                            // learned steering: frame -> wheel, no rules
      const feeds = { x: new ort.Tensor("float32", img, [1, 1, H, W]) };
      if (T.steerMeta && T.steerMeta.recurrent) feeds.h = T.h || new ort.Tensor("float32", new Float32Array(T.steerMeta.hidden), [1, 1, T.steerMeta.hidden]);
      const r = await T.steerSess.run(feeds);
      s = r.y.data[0]; if (r.h1) T.h = r.h1;            // the GRU's memory, carried to the next frame
      T.img = img; T.out = null; T.e2e = s;
    } else {
      const o = T.brain === "cnn" ? Array.from((await T.sess.run({ x: new ort.Tensor("float32", img, [1, 1, H, W]) })).y.data) : rowScan(img);
      T.img = img; T.out = o;
      s = steer(o);
    }
    if (s !== null) { T.last = s >= 0 ? 1 : -1; T.lastSteer = s; T.unseen = 0; } else T.unseen += P.DT;
    T.coasting = s === null && T.bridge && T.unseen <= 0.5;
    if (T.coasting) s = T.lastSteer;                    // drive on across a gap
    const om = s === null ? P.SEARCH * T.last : P.GAIN * s, v = s === null ? 0 : P.SPEED;
    T.hd += om * P.DT;
    T.pos[0] += v * P.DT * Math.cos(T.hd); T.pos[1] += v * P.DT * Math.sin(T.hd);
    T.trail.push(T.pos.slice()); if (T.trail.length > 2000) T.trail.shift();
    // progress along the tape (nearest point in a window ahead), lost if too far from it
    const n = T.pts.length; let bj = T.idx, bd = 1e9;
    for (let k = -5; k < 40; k++) {
      let j = T.idx + k; if (T.closed) j = (j + n) % n; else if (j < 0 || j >= n) continue;
      const d = Math.hypot(T.pts[j][0] - T.pos[0], T.pts[j][1] - T.pos[1]); if (d < bd) { bd = d; bj = j; }
    }
    let step = T.cum[bj] - T.cum[T.idx];
    if (T.closed) { step = ((step % T.length) + T.length) % T.length; if (step > T.length / 2) step -= T.length; }
    T.progress += step; T.idx = bj;
    if (T.progress > T.best + 0.05) { T.best = T.progress; T.stall = 0; } else T.stall += P.DT;
    if (T.stall > 20) { T.lost = true; T.run = false; status("No progress for 20 s: it keeps turning back and forth between gaps. Press Go to start again."); }
    if (T.progress < -0.3) { T.lost = true; T.run = false; status("Turned around: after searching, it found the tape again facing the wrong way and drove back. Press Go to start again."); }
    if (T.unseen > 6) { T.lost = true; T.run = false; status("Gave up: no line in view for 6 s (it spun on the spot looking for it). Press Go to start again."); }
    if (bd > P.LOST) { T.lost = true; T.run = false; status("Lost the line. Press Go to start again from the beginning."); }
    if (!T.closed && bj >= n - 2) { T.done = true; T.run = false; status("Reached the end of the tape."); }
    T.laps = T.closed ? Math.floor(T.progress / T.length + 1e-6) : 0;
    T.miss = s === null && !T.coasting;
  }

  // ---- drawing
  function draw() {
    const S = cv.width / P.ARENA;
    ctx.imageSmoothingEnabled = true; ctx.drawImage(floorCv, 0, 0, cv.width, cv.height);
    if (T.drawing && T.drawing.length > 1) {
      ctx.strokeStyle = css("--accent"); ctx.lineWidth = 4; ctx.beginPath();
      T.drawing.forEach((p, i) => (i ? ctx.lineTo(p[0] * S, p[1] * S) : ctx.moveTo(p[0] * S, p[1] * S))); ctx.stroke();
      return;
    }
    ctx.strokeStyle = css("--accent"); ctx.globalAlpha = 0.7; ctx.lineWidth = 2; ctx.beginPath();
    T.trail.forEach((p, i) => (i ? ctx.lineTo(p[0] * S, p[1] * S) : ctx.moveTo(p[0] * S, p[1] * S))); ctx.stroke(); ctx.globalAlpha = 1;
    const c = Math.cos(T.hd), s = Math.sin(T.hd), [x, y] = T.pos;
    const corner = (z, l) => [(x + z * c - l * s) * S, (y + z * s + l * c) * S];
    const fp = [corner(P.NEAR, -P.NEAR * P.TAN), corner(P.NEAR, P.NEAR * P.TAN), corner(P.FAR, P.FAR * P.TAN), corner(P.FAR, -P.FAR * P.TAN)];
    ctx.fillStyle = "rgba(255,255,255,0.18)"; ctx.strokeStyle = "rgba(255,255,255,0.8)"; ctx.lineWidth = 1;
    ctx.beginPath(); fp.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.save(); ctx.translate(x * S, y * S); ctx.rotate(T.hd);
    const r = 0.05 * S;
    ctx.fillStyle = T.lost ? css("--warn") : css("--accent"); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(0, 0, r, 0, 7); ctx.fill(); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(r * 0.2, -r * 0.5); ctx.lineTo(r * 0.9, 0); ctx.lineTo(r * 0.2, r * 0.5); ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.restore();
    // what it sees
    if (T.img) {
      const id = cctx.createImageData(W, H);
      for (let i = 0; i < H * W; i++) { const g = T.img[i] * 255; id.data[4 * i] = id.data[4 * i + 1] = id.data[4 * i + 2] = g; id.data[4 * i + 3] = 255; }
      const tmp = document.createElement("canvas"); tmp.width = W; tmp.height = H; tmp.getContext("2d").putImageData(id, 0, 0);
      cctx.imageSmoothingEnabled = false; cctx.drawImage(tmp, 0, 0, cam.width, cam.height);
      const o = T.out;
      if (!o) {                                         // end-to-end: just show the steering it chose
        const cx = cam.width / 2, y = cam.height - 10;
        cctx.fillStyle = "rgba(0,0,0,0.5)"; cctx.fillRect(cx - 60, y - 6, 120, 12);
        cctx.fillStyle = css("--accent"); cctx.fillRect(Math.min(cx, cx + T.e2e * 58), y - 4, Math.abs(T.e2e * 58), 8);
      }
      if (o) ROWS.forEach((rr, k) => {
        if (o[k] <= 0) return;
        cctx.fillStyle = "#fff"; cctx.beginPath(); cctx.arc((o[3 + k] + 1) / 2 * cam.width, rr * cam.height, 6, 0, 7); cctx.fill();
        cctx.fillStyle = css("--accent"); cctx.beginPath(); cctx.arc((o[3 + k] + 1) / 2 * cam.width, rr * cam.height, 4, 0, 7); cctx.fill();
      });
    }
    metaList($("#trackStats"), [["Laps", T.closed ? String(T.laps) : "–"],
      ["Driven", `${(Math.max(0, T.progress)).toFixed(1)} m (lap ${T.length.toFixed(1)} m)`],
      ["Steering by", { cnn: "CNN + rule", classic: "row scan + rule", e2e: "learned steering" }[T.brain]],
      ["Line in view", T.out ? (T.coasting ? "no: driving on" : T.miss ? "no: searching" : "yes") : "–"]]);
  }

  async function loop(id) {
    while (id === T.loopId) {
      const t = performance.now();
      if ($("#lines").hidden) { await new Promise((r) => setTimeout(r, 300)); continue; }
      for (let k = 0; k < T.speedSet && T.run; k++) await control();
      draw();
      const wait = Math.max(0, P.DT * 1000 - (performance.now() - t));
      await new Promise((r) => setTimeout(r, wait));
    }
  }

  function newTrack(pts, closed, gap = null) {
    T.pts = pts; T.closed = closed; T.gap = gap; paintFloor(); reset(); T.img = null; T.out = null;
    status(closed ? "A new taped track on a new floor. Press Go." : "Your track. Press Go.");
  }
  $("#trackNew").addEventListener("click", () => { T.run = false; $("#trackGo").textContent = "Go"; newTrack(randomTrack(), true); });
  $("#trackHard").addEventListener("click", () => {
    T.run = false; $("#trackGo").textContent = "Go"; const h = hardTrack(); newTrack(h.pts, true, h.gap);
    status("A hard track: tight bends and three gaps in the tape. Press Go.");
  });
  T.bridge = $("#trackBridge").checked;
  $("#trackBridge").addEventListener("change", (e) => (T.bridge = e.target.checked));
  $("#trackGo").addEventListener("click", () => {
    if (T.run) { T.run = false; $("#trackGo").textContent = "Go"; return; }
    if (T.lost || T.done) reset();
    T.run = true; $("#trackGo").textContent = "Stop";
    status("Driving on its camera only.");
  });
  $("#trackBrain").addEventListener("change", async (e) => {
    if (e.target.value === "e2e" && !T.steerSess) {
      status("Loading the learned steering model…");
      try { T.steerSess = await ort.InferenceSession.create("models/steer.onnx", { executionProviders: ["wasm"] }); status("Learned steering loaded."); }
      catch (err) { status("Could not load the steering model: " + err); e.target.value = T.brain; return; }
    }
    T.brain = e.target.value;
  });
  fetch("models/steer.json").then((r) => r.json()).then((m) => { T.steerMeta = m; $("#trackE2eLaps").textContent = `${Math.round(100 * m.lap_hard)}%`; }).catch(() => {});
  T.speedSet = 1;
  $("#trackFast").addEventListener("change", (e) => (T.speedSet = e.target.checked ? 3 : 1));
  // draw your own tape: drag on the floor
  const toM = (e) => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * P.ARENA, (e.clientY - r.top) / r.height * P.ARENA]; };
  cv.addEventListener("pointerdown", (e) => { T.run = false; $("#trackGo").textContent = "Go"; T.drawing = [toM(e)]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointermove", (e) => { if (T.drawing) { const p = toM(e), q = T.drawing[T.drawing.length - 1]; if (Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.01) T.drawing.push(p); } });
  cv.addEventListener("pointerup", () => {
    const d = T.drawing; T.drawing = null;
    if (!d || d.length < 8) return;
    const pts = resample(d);
    if (pts.length < 40) { status("Draw a longer track."); return; }
    const closed = Math.hypot(d[0][0] - d[d.length - 1][0], d[0][1] - d[d.length - 1][1]) < 0.12;
    newTrack(closed ? resample(d.concat([d[0]])) : pts, closed);
  });
  const pc = (v) => (v === undefined ? "–" : `${Math.round(100 * v)}%`);
  $("#trackCnnLaps").textContent = pc(meta.metrics.lap_success); $("#trackClassicLaps").textContent = pc(meta.classic_laps); $("#trackHardBasic").textContent = pc(meta.metrics.lap_hard_basic); $("#trackHardBridge").textContent = pc(meta.metrics.lap_hard);
  $("#trackGo").disabled = false; $("#trackNew").disabled = false; $("#trackHard").disabled = false;
  newTrack(randomTrack(), true);
  T.loopId++; loop(T.loopId);
  T.stop = () => { T.run = false; $("#trackGo").textContent = "Go"; };
}
function stopTrack() { if (track && track.stop) track.stop(); }
