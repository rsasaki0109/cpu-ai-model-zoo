// "Drive a robot": a LiDAR robot steered by a behaviour-cloned policy (ONNX) in a room you
// draw. A JS port of cpuzoo/data/lidar.py; the policy sees only its 32-beam scan + the goal.
"use strict";

const RB = { G: 20, CELL: 0.5, RADIUS: 0.2, BEAMS: 32, MAX_RANGE: 4.0, RAY_STEP: 0.05, GOAL_TOL: 0.4,
  ACTIONS: [[0.25, 0], [0.2, 0.35], [0.2, -0.35], [0.05, 0.7], [0.05, -0.7]],
  ACT_NAMES: ["forward", "veer left", "veer right", "turn left", "turn right"] };
RB.ROOM = RB.G * RB.CELL;

function rbOccupied(occ, x, y) {
  const i = Math.floor(x / RB.CELL), j = Math.floor(y / RB.CELL);
  if (i < 0 || j < 0 || i >= RB.G || j >= RB.G) return true;
  return occ[i * RB.G + j] === 1;
}
function rbCollides(occ, x, y) {
  if (rbOccupied(occ, x, y)) return true;
  for (let k = 0; k < 8; k++) {
    const a = k * Math.PI / 4;
    if (rbOccupied(occ, x + RB.RADIUS * Math.cos(a), y + RB.RADIUS * Math.sin(a))) return true;
  }
  return false;
}
function rbLidar(occ, x, y, h) {
  const out = new Float32Array(RB.BEAMS), R = Math.round(RB.MAX_RANGE / RB.RAY_STEP);
  for (let b = 0; b < RB.BEAMS; b++) {
    const a = h + b * 2 * Math.PI / RB.BEAMS, dx = Math.cos(a), dy = Math.sin(a);
    let r = RB.MAX_RANGE;
    for (let k = 1; k <= R; k++) { const t = k * RB.RAY_STEP; if (rbOccupied(occ, x + dx * t, y + dy * t)) { r = t; break; } }
    out[b] = r;
  }
  return out;
}
function rbObserve(occ, pos, h, goal) {
  const rng = rbLidar(occ, pos[0], pos[1], h), o = new Float32Array(RB.BEAMS + 3);
  for (let b = 0; b < RB.BEAMS; b++) o[b] = rng[b] / RB.MAX_RANGE;
  const gx = goal[0] - pos[0], gy = goal[1] - pos[1], bearing = Math.atan2(gy, gx) - h;
  o[RB.BEAMS] = Math.hypot(gx, gy) / RB.ROOM; o[RB.BEAMS + 1] = Math.sin(bearing); o[RB.BEAMS + 2] = Math.cos(bearing);
  return { o, rng };
}
function rbMove(pos, h, a) {
  const [v, w] = RB.ACTIONS[a], h2 = Math.atan2(Math.sin(h + w), Math.cos(h + w));
  return [[pos[0] + v * Math.cos(h + w), pos[1] + v * Math.sin(h + w)], h2];
}
// obstacle points from the scan alone, for the safety filter below (neighbouring hits closer than
// 0.6 m joined into a surface)
function rbScanPoints(o) {
  const B = RB.BEAMS, pts = [], q = [];
  for (let b = 0; b < B; b++) {
    const r = o[b] * RB.MAX_RANGE, a = b * 2 * Math.PI / B;
    q.push(r < RB.MAX_RANGE - 1e-4 ? [r * Math.cos(a), r * Math.sin(a)] : null);
  }
  for (let b = 0; b < B; b++) {
    const p = q[b], n = q[(b + 1) % B]; if (!p) continue;
    pts.push(p);
    if (n && Math.hypot(p[0] - n[0], p[1] - n[1]) < 0.6)
      for (let k = 1; k <= 4; k++) pts.push([p[0] + (n[0] - p[0]) * k / 5, p[1] + (n[1] - p[1]) * k / 5]);
  }
  return pts;
}
// LiDAR safety filter (port of cpuzoo.data.lidar.shield): a move is allowed if some `depth`-step
// sequence starting with it keeps the robot more than `margin` from every scan point (the robot
// cannot reverse or turn on the spot, so depth > 1 also avoids dead ends). Among allowed moves the
// brain's preference stands; if none is allowed, take the first move of the path with the most
// worst-case clearance.
function rbShield(o, scores, margin = 0.05, depth = 3) {
  const pts = rbScanPoints(o), A = RB.ACTIONS.length;
  const clear = (x, y) => { let m = Infinity; for (const p of pts) m = Math.min(m, Math.hypot(x - p[0], y - p[1])); return m - RB.RADIUS; };
  const best = (p, h, d, worst) => {          // largest worst-case clearance over the remaining d steps
    if (d === 0) return worst;
    let b = -Infinity;
    for (let a = 0; a < A; a++) { const [p2, h2] = rbMove(p, h, a); b = Math.max(b, best(p2, h2, d - 1, Math.min(worst, clear(p2[0], p2[1])))); }
    return b;
  };
  const escape = [];
  for (let a = 0; a < A; a++) { const [p, h] = rbMove([0, 0], 0, a); escape.push(best(p, h, depth - 1, clear(p[0], p[1]))); }
  const allowed = escape.map((e) => e > margin);
  let pick = -1;
  for (let a = 0; a < A; a++) if (allowed[a] && (pick < 0 || scores[a] > scores[pick])) pick = a;
  if (pick < 0) pick = escape.indexOf(Math.max(...escape));
  return { a: pick, allowed };
}

// expert's map: geodesic cost-to-goal (Dijkstra on the grid; cells next to walls cost extra)
function rbDistanceField(occ, gi, gj) {
  const G = RB.G, D = new Float64Array(G * G).fill(Infinity), near = new Uint8Array(G * G);
  const N8 = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
  for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) for (const [dx, dy] of N8) {
    const a = i + dx, b = j + dy; if (a < 0 || b < 0 || a >= G || b >= G || occ[a * G + b]) near[i * G + j] = 1;
  }
  if (occ[gi * G + gj]) return D;
  D[gi * G + gj] = 0; const done = new Uint8Array(G * G);
  for (;;) {
    let best = -1; for (let k = 0; k < G * G; k++) if (!done[k] && D[k] < Infinity && (best < 0 || D[k] < D[best])) best = k;
    if (best < 0) break; done[best] = 1;
    const i = Math.floor(best / G), j = best % G;
    for (const [dx, dy] of N8) {
      const a = i + dx, b = j + dy; if (a < 0 || b < 0 || a >= G || b >= G || occ[a * G + b]) continue;
      if (dx && dy && (occ[(i + dx) * G + j] || occ[i * G + j + dy])) continue;
      const c = D[best] + Math.hypot(dx, dy) * (1 + 2 * near[a * G + b]);
      if (c < D[a * G + b]) D[a * G + b] = c;
    }
  }
  for (let k = 0; k < G * G; k++) D[k] *= RB.CELL;
  return D;
}
function rbInterp(Dfin, x, y) {
  const G = RB.G, u = Math.min(Math.max(x / RB.CELL - 0.5, 0), G - 1 - 1e-4), v = Math.min(Math.max(y / RB.CELL - 0.5, 0), G - 1 - 1e-4);
  const i0 = Math.floor(u), j0 = Math.floor(v), fu = u - i0, fv = v - j0, i1 = Math.min(i0 + 1, G - 1), j1 = Math.min(j0 + 1, G - 1);
  const at = (i, j) => Dfin[i * G + j];
  const a = at(i0, j0) * (1 - fu) + at(i1, j0) * fu, b = at(i0, j1) * (1 - fu) + at(i1, j1) * fu;
  return a * (1 - fv) + b * fv;
}
function rbExpert(occ, Dfin, pos, h, goal) {
  let best = 0, bestC = Infinity;
  for (let a1 = 0; a1 < 5; a1++) for (let a2 = 0; a2 < 5; a2++) {
    let p = pos, hh = h, hits = 0;
    [a1, a2, 0, 0].forEach((a, k) => { [p, hh] = rbMove(p, hh, a); if (rbCollides(occ, p[0], p[1])) hits += 0.5 ** k; });
    const near = Math.hypot(p[0] - goal[0], p[1] - goal[1]) < RB.GOAL_TOL;
    const c = 100 * hits + rbInterp(Dfin, p[0], p[1]) - 5 * near;
    if (c < bestC) { bestC = c; best = a1; }
  }
  return best;
}

// -------------------------------------------------------------------------------------- UI
let robot = null;
function defaultRoom() {
  const G = RB.G, occ = new Uint8Array(G * G);
  for (let i = 0; i < G; i++) { occ[i * G] = occ[i * G + G - 1] = occ[i] = occ[(G - 1) * G + i] = 1; }
  const box = (i0, j0, w, h) => { for (let i = i0; i < i0 + w; i++) for (let j = j0; j < j0 + h; j++) occ[i * G + j] = 1; };
  box(7, 4, 2, 9); box(12, 12, 5, 2); box(13, 4, 2, 2); box(3, 15, 3, 2);
  return occ;
}
async function initRobot() {
  const cv = $("#robotCv"), ctx = cv.getContext("2d"), G = RB.G;
  const R = robot = { occ: defaultRoom(), pos: [1.25, 1.25], h: 0, goal: [8.75, 8.75], trail: [], running: false,
    probs: null, state: null, policies: {}, D: null, Dfin: null, steps: 0, result: "", vetoes: 0, vetoFlash: 0, allowed: null };
  const status = (t) => ($("#robotStatus").textContent = t);
  const brain = () => $("#robotBrain").value;
  const toCell = (p) => [Math.floor(p[0] / RB.CELL), Math.floor(p[1] / RB.CELL)];

  try {
    const meta = await (await fetch("models/robot.json")).json();
    for (const p of meta.policies) {
      p.sess = await ort.InferenceSession.create(`models/${p.file}.onnx`, { executionProviders: ["wasm"] });
      R.policies[p.name] = p;
      const opt = $("#robotBrain").querySelector(`[value="${p.name}"]`);
      const pc = (v) => `${Math.round(100 * v)}%`, sh = p.metrics.nav_success_shielded;
      if (opt) { opt.disabled = false; opt.textContent = `${p.label} (${human(p.params)} params; ${pc(p.metrics.nav_success)} of unseen rooms${sh != null ? `, ${pc(sh)} with filter` : ""})`; }
    }
    metaList($("#robotMeta"), [["Task", "reach the flag, never touch a wall"],
      ["Sees", "32-beam LiDAR + goal direction"], ["Trained", `behaviour cloning, ${dur(meta.train_seconds)} each on ${trainedOn(meta.hardware)}`],
      ["Data", `${human(meta.demos)} expert steps in ${human(meta.rooms)} random rooms`],
      ["Expert", `${Math.round(100 * meta.expert_success)}% on unseen rooms (it knows the map)`],
      ...(meta.greedy ? [["No learning", `head for the flag: ${Math.round(100 * meta.greedy.success)}% alone, ${Math.round(100 * meta.greedy.success_shielded)}% with the filter`]] : [])]);
    $("#robotGo").disabled = false; status("Draw walls, drag the robot or the flag, then press Go.");
  } catch (e) { status("Could not load the policies: " + e); return; }

  function field() {
    const [gi, gj] = toCell(R.goal);
    R.D = rbDistanceField(R.occ, gi, gj);
    let mx = 0; R.D.forEach((v) => { if (isFinite(v)) mx = Math.max(mx, v); });
    R.Dfin = R.D.map((v) => (isFinite(v) ? v : mx + 3));
  }
  function route() {     // expert's geodesic route from the robot's cell (for display)
    const out = []; let [i, j] = toCell(R.pos);
    if (!isFinite(R.D[i * G + j])) return out;
    for (let k = 0; k < 200; k++) {
      out.push([(i + 0.5) * RB.CELL, (j + 0.5) * RB.CELL]);
      let bi = i, bj = j;
      for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
        const ni = i + a, nj = j + b; if (ni < 0 || nj < 0 || ni >= G || nj >= G) continue;
        if (R.D[ni * G + nj] < R.D[bi * G + bj]) { bi = ni; bj = nj; }
      }
      if (bi === i && bj === j) break; i = bi; j = bj;
    }
    return out;
  }

  function draw() {
    const W = cv.width, s = W / RB.ROOM, css = getComputedStyle(document.body);
    const ink = css.getPropertyValue("--ink"), mut = css.getPropertyValue("--muted"), acc = css.getPropertyValue("--accent"),
      line = css.getPropertyValue("--line"), warn = css.getPropertyValue("--warn");
    ctx.clearRect(0, 0, W, W);
    ctx.strokeStyle = line; ctx.lineWidth = 1;
    for (let k = 0; k <= G; k++) { ctx.beginPath(); ctx.moveTo(k * W / G, 0); ctx.lineTo(k * W / G, W); ctx.moveTo(0, k * W / G); ctx.lineTo(W, k * W / G); ctx.stroke(); }
    ctx.fillStyle = ink;
    for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) if (R.occ[i * G + j]) ctx.fillRect(i * W / G, W - (j + 1) * W / G, W / G + 0.5, W / G + 0.5);
    const X = (p) => p[0] * s, Y = (p) => W - p[1] * s;
    if ($("#robotRoute").checked && R.D) {
      const r = route(); ctx.strokeStyle = mut; ctx.setLineDash([4, 5]); ctx.lineWidth = 2; ctx.beginPath();
      r.forEach((p, k) => (k ? ctx.lineTo(X(p), Y(p)) : ctx.moveTo(X(p), Y(p)))); ctx.stroke(); ctx.setLineDash([]);
    }
    // trail
    ctx.strokeStyle = acc; ctx.globalAlpha = 0.5; ctx.lineWidth = 2; ctx.beginPath();
    R.trail.forEach((p, k) => (k ? ctx.lineTo(X(p), Y(p)) : ctx.moveTo(X(p), Y(p)))); ctx.stroke(); ctx.globalAlpha = 1;
    // lidar
    if ($("#robotLidar").checked) {
      const rng = rbLidar(R.occ, R.pos[0], R.pos[1], R.h);
      ctx.strokeStyle = "rgba(220,60,60,.35)"; ctx.lineWidth = 1;
      for (let b = 0; b < RB.BEAMS; b++) {
        const a = R.h + b * 2 * Math.PI / RB.BEAMS, e = [R.pos[0] + rng[b] * Math.cos(a), R.pos[1] + rng[b] * Math.sin(a)];
        ctx.beginPath(); ctx.moveTo(X(R.pos), Y(R.pos)); ctx.lineTo(X(e), Y(e)); ctx.stroke();
        if (rng[b] < RB.MAX_RANGE) { ctx.fillStyle = "rgba(220,60,60,.9)"; ctx.fillRect(X(e) - 2, Y(e) - 2, 4, 4); }
      }
    }
    // goal flag
    ctx.fillStyle = warn; ctx.beginPath(); ctx.arc(X(R.goal), Y(R.goal), RB.GOAL_TOL * s, 0, 7); ctx.globalAlpha = 0.2; ctx.fill(); ctx.globalAlpha = 1;
    ctx.font = `${Math.round(s * 0.8)}px sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("⚑", X(R.goal), Y(R.goal));
    // robot
    ctx.fillStyle = R.result === "crash" ? warn : acc; ctx.beginPath(); ctx.arc(X(R.pos), Y(R.pos), RB.RADIUS * s, 0, 7); ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(R.pos), Y(R.pos));
    ctx.lineTo(X(R.pos) + RB.RADIUS * s * Math.cos(R.h), Y(R.pos) - RB.RADIUS * s * Math.sin(R.h)); ctx.stroke();
    if (R.vetoFlash > 0) {     // the safety filter just overruled the policy
      ctx.strokeStyle = warn; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(X(R.pos), Y(R.pos), (RB.RADIUS + 0.12) * s, 0, 7); ctx.stroke(); R.vetoFlash--;
    }
    // action probabilities
    const bars = $("#robotProbs");
    bars.innerHTML = RB.ACT_NAMES.map((n, a) => `<div class="pbar${R.allowed && !R.allowed[a] ? " vetoed" : ""}"><span>${n}</span><i style="width:${R.probs ? Math.round(100 * R.probs[a]) : 0}%"></i></div>`).join("");
  }

  async function decide() {
    const { o } = rbObserve(R.occ, R.pos, R.h, R.goal);
    R.allowed = null;
    if (brain() === "expert") { const a = rbExpert(R.occ, R.Dfin, R.pos, R.h, R.goal); R.probs = RB.ACT_NAMES.map((_, k) => +(k === a)); return a; }
    const want = await policyProbs(o);
    const top = want.indexOf(Math.max(...want));
    if (!$("#robotShield").checked) return top;
    const { a, allowed } = rbShield(o, want);
    R.allowed = allowed;
    if (a !== top) { R.vetoes++; R.vetoFlash = 3; }
    return a;
  }
  async function policyProbs(o) {
    if (brain() === "greedy") {      // no learning: turn toward the flag, ignore the scan
      const bearing = Math.atan2(o[RB.BEAMS + 1], o[RB.BEAMS + 2]);
      const z = RB.ACTIONS.map(([, w]) => -4 * Math.abs(bearing - w)), m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), S = e.reduce((x, y) => x + y);
      return (R.probs = e.map((v) => v / S));
    }
    if (brain() === "local") {        // the network trained in this page (teach.js)
      const z = robotLocal.logits(o), m = Math.max(...z), e = Array.from(z, (v) => Math.exp(v - m)), S = e.reduce((x, y) => x + y);
      return (R.probs = e.map((v) => v / S));
    }
    const p = R.policies[brain()];
    const feeds = { obs: new ort.Tensor("float32", o, [1, o.length]) };
    if (p.state) { if (!R.state) R.state = new ort.Tensor("float32", new Float32Array(p.state), [1, 1, p.state]); feeds.h = R.state; }
    const out = await p.sess.run(feeds);
    if (p.state) R.state = out.h_out;
    const z = out.logits.data, m = Math.max(...z), e = Array.from(z, (v) => Math.exp(v - m)), S = e.reduce((a, b) => a + b);
    return (R.probs = e.map((v) => v / S));
  }
  async function go() {
    if (R.running) { R.running = false; return; }
    if (R.result) reset();
    R.running = true; $("#robotGo").textContent = "Stop"; field();
    while (R.running) {
      const a = await decide();
      const [p, h] = rbMove(R.pos, R.h, a);
      R.steps++;
      if (rbCollides(R.occ, p[0], p[1])) { R.result = "crash"; status(`Bump! It touched a wall after ${R.steps} steps.${vetoNote()}`); break; }
      R.pos = p; R.h = h; R.trail.push(p);
      if (Math.hypot(p[0] - R.goal[0], p[1] - R.goal[1]) < RB.GOAL_TOL) { R.result = "goal"; status(`Reached the flag in ${R.steps} steps.${vetoNote()}`); break; }
      if (R.steps >= 400) { R.result = "timeout"; status("Gave up after 400 steps (it is probably stuck in a dead end)."); break; }
      status(`Driving… step ${R.steps}${vetoNote()}`);
      draw(); await new Promise((r) => setTimeout(r, +$("#robotSpeed").value));
    }
    R.running = false; $("#robotGo").textContent = "Go"; draw();
  }
  function vetoNote() {
    if (!$("#robotShield").checked || brain() === "expert") return "";
    return ` The safety filter overruled the policy ${R.vetoes} time${R.vetoes === 1 ? "" : "s"}.`;
  }
  function reset() { R.trail = []; R.steps = 0; R.result = ""; R.state = null; R.probs = null; R.allowed = null; R.vetoes = 0; R.vetoFlash = 0;
    if (R.start) { R.pos = R.start.slice(); R.h = R.startH; } }
  function randomRoom() {
    const occ = new Uint8Array(G * G);
    for (let i = 0; i < G; i++) { occ[i * G] = occ[i * G + G - 1] = occ[i] = occ[(G - 1) * G + i] = 1; }
    const k = 5 + Math.floor(Math.random() * 6);
    for (let b = 0; b < k; b++) {
      const w = 1 + Math.floor(Math.random() * 4), h = 1 + Math.floor(Math.random() * 4);
      const x0 = 1 + Math.floor(Math.random() * (G - 2)), y0 = 1 + Math.floor(Math.random() * (G - 2));
      for (let i = x0; i < Math.min(G, x0 + w); i++) for (let j = y0; j < Math.min(G, y0 + h); j++) occ[i * G + j] = 1;
    }
    const free = []; for (let i = 0; i < G * G; i++) if (!occ[i]) free.push(i);
    const pick = () => free[Math.floor(Math.random() * free.length)], cen = (c) => [(Math.floor(c / G) + 0.5) * RB.CELL, (c % G + 0.5) * RB.CELL];
    R.occ = occ; const g = pick(); R.goal = cen(g); field();
    const far = free.filter((c) => isFinite(R.D[c]) && R.D[c] >= 4);
    const st = far.length ? far[Math.floor(Math.random() * far.length)] : pick();
    R.start = cen(st); R.startH = (Math.random() * 2 - 1) * Math.PI; R.running = false; reset(); field(); draw();
  }

  // editing: drag the robot or the flag; click/drag elsewhere to draw or erase walls
  let drag = null, paint = 0;
  const evPos = (e) => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * RB.ROOM, (1 - (e.clientY - r.top) / r.height) * RB.ROOM]; };
  cv.addEventListener("pointerdown", (e) => {
    if (R.running) return;
    const p = evPos(e); cv.setPointerCapture(e.pointerId);
    if (Math.hypot(p[0] - R.pos[0], p[1] - R.pos[1]) < 0.45) drag = "robot";
    else if (Math.hypot(p[0] - R.goal[0], p[1] - R.goal[1]) < 0.45) drag = "goal";
    else { const [i, j] = toCell(p); if (i > 0 && j > 0 && i < G - 1 && j < G - 1) { paint = R.occ[i * G + j] ? 0 : 1; drag = "paint"; R.occ[i * G + j] = paint; } }
    reset(); R.result = ""; field(); draw();
  });
  cv.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const p = evPos(e), [i, j] = toCell(p);
    if (i <= 0 || j <= 0 || i >= G - 1 || j >= G - 1) return;
    if (drag === "paint") { R.occ[i * G + j] = paint; field(); }
    else if (!R.occ[i * G + j]) {
      const c = [(i + 0.5) * RB.CELL, (j + 0.5) * RB.CELL];
      if (drag === "robot") { R.pos = c; R.start = c; R.startH = R.h; } else { R.goal = c; field(); }
    }
    draw();
  });
  cv.addEventListener("pointerup", () => { drag = null; if (!R.start) { R.start = R.pos.slice(); R.startH = R.h; } });
  $("#robotGo").addEventListener("click", go);
  $("#robotRandom").addEventListener("click", randomRoom);
  $("#robotClear").addEventListener("click", () => { const o = defaultRoom().map(() => 0);
    for (let i = 0; i < G; i++) { o[i * G] = o[i * G + G - 1] = o[i] = o[(G - 1) * G + i] = 1; } R.occ = o; R.running = false; reset(); field(); draw(); });
  ["#robotLidar", "#robotRoute", "#robotShield"].forEach((s) => $(s).addEventListener("change", draw));
  $("#robotBrain").addEventListener("change", () => { R.state = null; });
  R.start = R.pos.slice(); R.startH = R.h;
  field(); draw();
  initTeach();
}
function stopRobot() { if (robot) robot.running = false; }
