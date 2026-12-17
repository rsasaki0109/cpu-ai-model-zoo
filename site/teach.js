// "Teach it here": behaviour cloning and DAgger *in the browser*. A small MLP (35 -> 64 -> 64 -> 5,
// plain JS with hand-written backprop and Adam) learns to drive the LiDAR robot from an expert
// that knows the map; DAgger rounds let the student drive in fresh rooms while the expert labels
// every state it visits. Same world, sensor and expert as robot.js (a port of cpuzoo/data/lidar.py).
"use strict";

function mulberry32(seed) {
  return () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// a random room as in robot.js / cpuzoo.data.lidar: walls, 5-10 boxes, a goal, a start >= 4 m away
function rbRoom(rng) {
  const G = RB.G, occ = new Uint8Array(G * G);
  for (let i = 0; i < G; i++) { occ[i * G] = occ[i * G + G - 1] = occ[i] = occ[(G - 1) * G + i] = 1; }
  const k = 5 + Math.floor(rng() * 6);
  for (let b = 0; b < k; b++) {
    const w = 1 + Math.floor(rng() * 4), h = 1 + Math.floor(rng() * 4);
    const x0 = 1 + Math.floor(rng() * (G - 2)), y0 = 1 + Math.floor(rng() * (G - 2));
    for (let i = x0; i < Math.min(G, x0 + w); i++) for (let j = y0; j < Math.min(G, y0 + h); j++) occ[i * G + j] = 1;
  }
  const free = []; for (let i = 0; i < G * G; i++) if (!occ[i]) free.push(i);
  const cen = (c) => [(Math.floor(c / G) + 0.5) * RB.CELL, (c % G + 0.5) * RB.CELL];
  const g = free[Math.floor(rng() * free.length)], goal = cen(g);
  const D = rbDistanceField(occ, Math.floor(g / G), g % G);
  let mx = 0; D.forEach((v) => { if (isFinite(v)) mx = Math.max(mx, v); });
  const Dfin = D.map((v) => (isFinite(v) ? v : mx + 3));
  let far = free.filter((c) => isFinite(D[c]) && D[c] >= 4);
  if (!far.length) far = free.filter((c) => isFinite(D[c]) && D[c] > 0);
  if (!far.length) far = free;
  const st = far[Math.floor(rng() * far.length)];
  return { occ, goal, start: cen(st), startH: (rng() * 2 - 1) * Math.PI, Dfin };
}

class TinyMLP {
  constructor(sizes = [RB.BEAMS + 3, 64, 64, 5], rng = Math.random) {
    this.sizes = sizes; this.W = []; this.b = []; this.m = []; this.v = []; this.t = 0;
    for (let l = 0; l + 1 < sizes.length; l++) {
      const n = sizes[l], o = sizes[l + 1], s = Math.sqrt(2 / n), W = new Float32Array(n * o);
      for (let i = 0; i < W.length; i++) { let u = 0; while (!u) u = rng(); W[i] = s * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); }
      this.W.push(W); this.b.push(new Float32Array(o));
      this.m.push([new Float32Array(n * o), new Float32Array(o)]); this.v.push([new Float32Array(n * o), new Float32Array(o)]);
    }
  }
  forward(x) {                           // one observation -> logits (and activations for backprop)
    const acts = [x];
    for (let l = 0; l < this.W.length; l++) {
      const n = this.sizes[l], o = this.sizes[l + 1], W = this.W[l], a = acts[l], z = new Float32Array(o);
      for (let j = 0; j < o; j++) { let s = this.b[l][j]; for (let i = 0; i < n; i++) s += a[i] * W[i * o + j]; z[j] = s; }
      if (l + 1 < this.W.length) for (let j = 0; j < o; j++) z[j] = z[j] > 0 ? z[j] : 0;      // ReLU
      acts.push(z);
    }
    return acts;
  }
  logits(x) { const a = this.forward(x); return a[a.length - 1]; }
  // one Adam step of softmax cross-entropy on a minibatch; returns the mean loss
  step(X, Y, idx, lr = 2e-3) {
    const L = this.W.length, gW = this.W.map((W) => new Float32Array(W.length)), gb = this.b.map((b) => new Float32Array(b.length));
    let loss = 0;
    for (const k of idx) {
      const acts = this.forward(X[k]), z = acts[L], mx = Math.max(...z);
      const e = Array.from(z, (v) => Math.exp(v - mx)), S = e.reduce((a, c) => a + c);
      loss += -Math.log(e[Y[k]] / S + 1e-12);
      let d = Float32Array.from(e, (v, j) => v / S - (j === Y[k] ? 1 : 0));
      for (let l = L - 1; l >= 0; l--) {
        const n = this.sizes[l], o = this.sizes[l + 1], a = acts[l], W = this.W[l], G = gW[l];
        for (let j = 0; j < o; j++) gb[l][j] += d[j];
        for (let i = 0; i < n; i++) { const ai = a[i]; if (ai) for (let j = 0; j < o; j++) G[i * o + j] += ai * d[j]; }
        if (l) {
          const dn = new Float32Array(n);
          for (let i = 0; i < n; i++) { if (a[i] <= 0) continue; let s = 0; for (let j = 0; j < o; j++) s += W[i * o + j] * d[j]; dn[i] = s; }
          d = dn;
        }
      }
    }
    this.t++;
    const B = idx.length, b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** this.t, c2 = 1 - b2 ** this.t;
    const upd = (P, Gr, M, V) => { for (let i = 0; i < P.length; i++) { const g = Gr[i] / B;
      M[i] = b1 * M[i] + (1 - b1) * g; V[i] = b2 * V[i] + (1 - b2) * g * g; P[i] -= lr * (M[i] / c1) / (Math.sqrt(V[i] / c2) + 1e-8); } };
    for (let l = 0; l < L; l++) { upd(this.W[l], gW[l], this.m[l][0], this.v[l][0]); upd(this.b[l], gb[l], this.m[l][1], this.v[l][1]); }
    return loss / B;
  }
  act(o) { const z = this.logits(o); let a = 0; for (let j = 1; j < z.length; j++) if (z[j] > z[a]) a = j; return a; }
}

// Drive `steps` steps in each room and record (observation, expert action). The expert drives
// (with DART noise: a random primitive with prob. `noise`, still labelled with the expert's
// choice) unless `policy` is given, in which case the *student* drives (DAgger). A blocked move
// just does not happen. Returns { X, Y, paths } (paths: per room, the poses and disagreements).
function rbCollect(rooms, steps, rng, { policy = null, noise = 0.25 } = {}) {
  const X = [], Y = [], paths = [];
  for (const R of rooms) {
    let pos = R.start.slice(), h = R.startH; const path = [];
    for (let t = 0; t < steps; t++) {
      const { o } = rbObserve(R.occ, pos, h, R.goal), label = rbExpert(R.occ, R.Dfin, pos, h, R.goal);
      X.push(o); Y.push(label);
      let a = policy ? policy.act(o) : label;
      path.push([pos[0], pos[1], policy ? +(a !== label) : 0]);
      if (rng() < noise) a = Math.floor(rng() * 5);
      const [p, h2] = rbMove(pos, h, a);
      if (!rbCollides(R.occ, p[0], p[1])) { pos = p; h = h2; }
      if (Math.hypot(pos[0] - R.goal[0], pos[1] - R.goal[1]) < RB.GOAL_TOL) break;
    }
    paths.push(path);
  }
  return { X, Y, paths };
}

// closed loop on held-out rooms: success = reach the goal within 200 steps without touching a wall
function rbEvaluate(policy, rooms, { shield = false } = {}) {
  let ok = 0, crash = 0;
  for (const R of rooms) {
    let pos = R.start.slice(), h = R.startH;
    for (let t = 0; t < 200; t++) {
      const { o } = rbObserve(R.occ, pos, h, R.goal);
      const a = shield ? rbShield(o, policy.logits(o)).a : policy.act(o);
      const [p, h2] = rbMove(pos, h, a);
      if (rbCollides(R.occ, p[0], p[1])) { crash++; break; }
      pos = p; h = h2;
      if (Math.hypot(pos[0] - R.goal[0], pos[1] - R.goal[1]) < RB.GOAL_TOL) { ok++; break; }
    }
  }
  return { success: ok / rooms.length, crash: crash / rooms.length };
}

// train for `ms` milliseconds in slices, yielding to the page between slices
async function rbTrain(net, X, Y, ms, rng, onTick) {
  const t0 = performance.now(); let steps = 0, loss = 0;
  while (performance.now() - t0 < ms) {
    const s0 = performance.now();
    while (performance.now() - s0 < 40) {
      const idx = Array.from({ length: 32 }, () => Math.floor(rng() * X.length));
      loss = 0.98 * loss + 0.02 * net.step(X, Y, idx); steps++;
    }
    if (onTick) onTick(steps, loss / (1 - 0.98 ** steps));
    await new Promise((r) => setTimeout(r, 0));
  }
  return steps;
}

// -------------------------------------------------------------------------------------- UI
let robotLocal = null;                     // read by robot.js when "Learned here" drives
function initTeach() {
  const cv = $("#teachCv"), ctx = cv.getContext("2d");
  const T = { net: null, X: [], Y: [], rng: mulberry32(Date.now() & 0xffff), test: null, busy: false, rounds: 0 };
  const status = (t) => ($("#teachStatus").textContent = t);
  const buttons = () => {
    $("#teachStart").disabled = T.busy;
    ["#teachDagger", "#teachMore", "#teachReset"].forEach((s) => ($(s).disabled = T.busy || !T.net));
  };
  function draw(R, path, dagger) {
    const css = getComputedStyle(document.body), ink = css.getPropertyValue("--ink"), acc = css.getPropertyValue("--accent"),
      warn = css.getPropertyValue("--warn"), W = cv.width, G = RB.G, s = W / RB.ROOM;
    ctx.clearRect(0, 0, W, W);
    if (!R) return;
    ctx.fillStyle = ink;
    for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) if (R.occ[i * G + j]) ctx.fillRect(i * W / G, W - (j + 1) * W / G, W / G + 0.5, W / G + 0.5);
    const X = (p) => p[0] * s, Y = (p) => W - p[1] * s;
    ctx.fillStyle = warn; ctx.font = `${Math.round(s * 0.8)}px sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("⚑", X(R.goal), Y(R.goal));
    ctx.strokeStyle = acc; ctx.lineWidth = 2; ctx.beginPath();
    path.forEach((p, k) => (k ? ctx.lineTo(X(p), Y(p)) : ctx.moveTo(X(p), Y(p)))); ctx.stroke();
    if (dagger) { ctx.fillStyle = warn; path.forEach((p) => { if (p[2]) { ctx.beginPath(); ctx.arc(X(p), Y(p), 3, 0, 7); ctx.fill(); } }); }
    ctx.fillStyle = acc; ctx.beginPath(); ctx.arc(X(path[0]), Y(path[0]), RB.RADIUS * s, 0, 7); ctx.fill();
  }
  function row(label) {
    const e = rbEvaluate(T.net, T.test), es = rbEvaluate(T.net, T.test, { shield: true }), pc = (v) => `${Math.round(100 * v)}%`;
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${label}</td><td>${human(T.X.length)}</td><td><b>${pc(e.success)}</b></td><td>${pc(es.success)}</td>`;
    $("#teachHist tbody").appendChild(tr);
    return e;
  }
  async function round(kind) {
    T.busy = true; buttons();
    if (!T.test) { const r = mulberry32(999); T.test = Array.from({ length: 60 }, () => rbRoom(r)); }
    if (kind === "start") { T.net = new TinyMLP(undefined, T.rng); T.X = []; T.Y = []; T.rounds = 0; $("#teachHist tbody").innerHTML = ""; }
    const rooms = Array.from({ length: 15 }, () => rbRoom(T.rng));
    const dagger = kind === "dagger";
    status(dagger ? "The student drives 15 new rooms; the expert labels every state it visits…" : "The expert drives 15 random rooms…");
    await new Promise((r) => setTimeout(r, 30));
    const d = rbCollect(rooms, 90, T.rng, dagger ? { policy: T.net, noise: 0.1 } : { noise: 0.25 });
    T.X.push(...d.X); T.Y.push(...d.Y);
    let best = 0;
    d.paths.forEach((p, k) => { const n = p.reduce((a, q) => a + q[2], 0); if (n > d.paths[best].reduce((a, q) => a + q[2], 0)) best = k; });
    draw(rooms[best], d.paths[best], dagger);
    const wrong = dagger ? d.paths.reduce((a, p) => a + p.reduce((b, q) => b + q[2], 0), 0) : 0;
    await rbTrain(T.net, T.X, T.Y, 2000, T.rng, (steps, loss) =>
      status(`${dagger ? `The expert disagreed with ${wrong} of the student's ${d.X.length} moves. ` : ""}Training on ${human(T.X.length)} states… ${steps} steps, loss ${loss.toFixed(3)}`));
    status("Testing on 60 rooms it has never seen…");
    await new Promise((r) => setTimeout(r, 30));
    T.rounds++;
    const e = row(kind === "start" ? "clone" : dagger ? "+ DAgger" : "+ demos");
    robotLocal = T.net;
    const opt = $("#robotBrain").querySelector('[value="local"]');
    opt.disabled = false; opt.textContent = `Learned here (${Math.round(100 * e.success)}% of test rooms)`;
    status(`Reached the flag in ${Math.round(100 * e.success)}% of 60 unseen rooms (crashed in ${Math.round(100 * e.crash)}%). ` +
      (dagger ? "Red dots: where the expert said the student should have done something else." : "Try a DAgger round next, or more demos to compare."));
    T.busy = false; buttons();
  }
  $("#teachStart").addEventListener("click", () => round("start"));
  $("#teachDagger").addEventListener("click", () => round("dagger"));
  $("#teachMore").addEventListener("click", () => round("more"));
  $("#teachReset").addEventListener("click", () => { T.net = null; robotLocal = null; $("#teachHist tbody").innerHTML = "";
    const opt = $("#robotBrain").querySelector('[value="local"]'); opt.disabled = true; opt.textContent = "Learned here (train it below)";
    if ($("#robotBrain").value === "local") $("#robotBrain").value = "bc_gru_dagger";
    draw(null); status("A fresh 7K-parameter network, trained right here."); buttons(); });
  buttons();
}
