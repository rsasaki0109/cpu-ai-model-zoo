// "Reach": a two-link robot arm learns its own dynamics in the browser from random flailing,
// then reaches for a target you drag around, planning with CEM on the learned model.
// A JS port of cpuzoo/data/arm.py; reuses PolyModel / lstsq from pole.js.
"use strict";

const AR = { L1: 0.5, L2: 0.5, M1: 1, M2: 1, TAU: 1, DAMP: 0.1, DT: 0.05, SUB: 4 };
AR.LC = AR.L2 / 2; AR.I = AR.M2 * AR.L2 * AR.L2 / 12;

// pull: optional constant force [fx, fy] (N) on the hand, entering as the joint torques J(q)^T F
function armStep(s, u, pull = null) {
  let [q1, q2, w1, w2] = s;
  const m1 = AR.TAU * clampV(u[0], 1), m2 = AR.TAU * clampV(u[1], 1), h = AR.DT / AR.SUB, { L1, L2, LC, M1, M2, I } = AR;
  for (let k = 0; k < AR.SUB; k++) {
    let t1 = m1, t2 = m2;
    if (pull) {
      const e2 = L2 * (-Math.sin(q1 + q2) * pull[0] + Math.cos(q1 + q2) * pull[1]);
      t1 += L1 * (-Math.sin(q1) * pull[0] + Math.cos(q1) * pull[1]) + e2; t2 += e2;
    }
    const c2 = Math.cos(q2);
    const m11 = M1 * LC * LC + I + M2 * (L1 * L1 + LC * LC + 2 * L1 * LC * c2) + I;
    const m12 = M2 * (LC * LC + L1 * LC * c2) + I, m22 = M2 * LC * LC + I;
    const hh = M2 * L1 * LC * Math.sin(q2);
    const b1 = t1 + hh * (2 * w1 * w2 + w2 * w2) - AR.DAMP * w1, b2 = t2 - hh * w1 * w1 - AR.DAMP * w2;
    const det = m11 * m22 - m12 * m12;
    w1 += h * (m22 * b1 - m12 * b2) / det; w2 += h * (m11 * b2 - m12 * b1) / det;
    q1 += h * w1; q2 += h * w2;
  }
  return [wrap(q1), wrap(q2), w1, w2];
}
// the hand force that explains a joint acceleration a: F = J^-T M(q2) a (inverse of the above)
function armForceFrom(s, a) {
  const { L1, L2, LC, M1, M2, I } = AR, [q1, q2] = s, c2 = Math.cos(q2);
  const m11 = M1 * LC * LC + I + M2 * (L1 * L1 + LC * LC + 2 * L1 * LC * c2) + I, m12 = M2 * (LC * LC + L1 * LC * c2) + I, m22 = M2 * LC * LC + I;
  const t1 = m11 * a[0] + m12 * a[1], t2 = m12 * a[0] + m22 * a[1];
  const j11 = -L1 * Math.sin(q1) - L2 * Math.sin(q1 + q2), j12 = -L2 * Math.sin(q1 + q2);   // J = [[j11, j12], [j21, j22]]
  const j21 = L1 * Math.cos(q1) + L2 * Math.cos(q1 + q2), j22 = L2 * Math.cos(q1 + q2);
  const det = j11 * j22 - j12 * j21;                                                       // = L1 L2 sin q2
  if (Math.abs(det) < 0.03) return null;                                                   // arm (nearly) straight
  return [(j22 * t1 - j21 * t2) / det, (-j12 * t1 + j11 * t2) / det];                      // solve J^T F = tau
}
const armHand = (s) => [AR.L1 * Math.cos(s[0]) + AR.L2 * Math.cos(s[0] + s[1]), AR.L1 * Math.sin(s[0]) + AR.L2 * Math.sin(s[0] + s[1])];
function armCost(s, u0, u1, tx, ty) {
  const [hx, hy] = armHand(s), dx = hx - tx, dy = hy - ty;
  return 10 * (dx * dx + dy * dy) + 0.01 * (s[2] * s[2] + s[3] * s[3]) + 0.01 * (u0 * u0 + u1 * u1);
}
const ARM_SYS = { nIn: 8, nOut: 4, skip: [0, 1], implicit: [[2, 3], 3],   // M(cos q2)·Δq̇ = poly
  feat: (s, u) => [Math.sin(s[0]), Math.cos(s[0]), Math.sin(s[1]), Math.cos(s[1]), s[2], s[3], u[0], u[1]],
  delta: (s, s1) => [wrap(s1[0] - s[0]), wrap(s1[1] - s[1]), s1[2] - s[2], s1[3] - s[3]],
  apply: (s, d) => [wrap(s[0] + d[0]), wrap(s[1] + d[1]), clampV(s[2] + d[2], 50), clampV(s[3] + d[3], 50)],
  featNames: ["sinq₁", "cosq₁", "sinq₂", "cosq₂", "q̇₁", "q̇₂", "τ₁", "τ₂"], outNames: ["Δq₁", "Δq₂", "Δq̇₁", "Δq̇₂"] };

class ArmCEM {                       // CEM over (H x 2) torque sequences, warm-started
  constructor(H = 15, N = 128, iters = 3, E = 16) { Object.assign(this, { H, N, iters, E }); this.mean = new Float64Array(H * 2); }
  async plan(s, rollout) {
    const { H, N, E } = this, D = H * 2;
    let mean = this.mean, std = new Float64Array(D).fill(0.6);
    for (let it = 0; it < this.iters; it++) {
      const U = new Float32Array(N * D);
      for (let n = 0; n < N; n++) for (let k = 0; k < D; k++) U[n * D + k] = n === 0 ? mean[k] : clampV(mean[k] + std[k] * randn(), 1);
      const cost = await rollout(s, U, N, H);
      const order = [...cost.keys()].sort((a, b) => cost[a] - cost[b]).slice(0, E);
      const m2 = new Float64Array(D), s2 = new Float64Array(D);
      for (const n of order) for (let k = 0; k < D; k++) m2[k] += U[n * D + k] / E;
      for (const n of order) for (let k = 0; k < D; k++) s2[k] += (U[n * D + k] - m2[k]) ** 2 / (E - 1);
      for (let k = 0; k < D; k++) { m2[k] = 0.9 * m2[k] + 0.1 * mean[k]; std[k] = Math.max(0.05, Math.sqrt(s2[k])); }
      mean = m2;
    }
    this.mean = Float64Array.from([...mean.slice(2), mean[D - 2], mean[D - 1]]);
    return { u: [mean[0], mean[1]], plan: mean };
  }
}

let arm = null;
async function initArm() {
  const cv = $("#armCv"), ctx = cv.getContext("2d");
  const A = arm = { s: [0.3, 1.2, 0, 0], target: [0.55, 0.35], mode: "idle", data: { S: [], U: [], S1: [] }, models: {},
    cem: new ArmCEM(), trail: [], imagined: [], planMs: 0, reached: 0, holdT: 0, net: null, ou: [0, 0], lastU: [0, 0], auto: false,
    pull: null, dist: [0, 0], fShow: null };
  const sel = $("#armBrain");
  const status = (t) => ($("#armStatus").textContent = t);

  (async () => {
    try {
      const meta = await (await fetch("models/arm.json")).json();
      const sess = await ort.InferenceSession.create("models/arm.onnx", { executionProviders: ["wasm"] });
      A.net = { sess, meta };
      const o = sel.querySelector('[value="net"]'); o.disabled = false;
      o.textContent = `Neural net pre-trained in Python (${human(meta.params)} params, ONNX)`;
      metaList($("#armMeta"), [["Neural net", `${meta.model}, ${human(meta.params)} params`],
        ["Trained", `${dur(meta.train_seconds)} on ${trainedOn(meta.hardware)}`],
        ["Data", `${human(meta.transitions)} random transitions`],
        ["Reach success (bench)", `${Math.round(100 * meta.metrics.reach_success)}%`]]);
      refresh();
    } catch (e) { console.warn("arm net", e); }
  })();

  function rolloutFor(brain) {
    const tx = A.target[0], ty = A.target[1];
    if (brain === "net") {
      if (!A.net) return null;
      return async (s, U, N, H) => (await A.net.sess.run({
        s0: new ort.Tensor("float32", Float32Array.from(s), [1, 4]), target: new ort.Tensor("float32", Float32Array.from(A.target), [1, 2]),
        U: new ort.Tensor("float32", U, [N, H, 2]) })).cost.data;
    }
    const f = withPush(oneStep(brain));
    if (!f) return null;
    return (s, U, N, H) => {
      const cost = new Float64Array(N);
      for (let n = 0; n < N; n++) {
        let x = s;
        for (let t = 0; t < H; t++) { const u0 = U[n * H * 2 + 2 * t], u1 = U[n * H * 2 + 2 * t + 1]; x = f(x, [u0, u1]); cost[n] += armCost(x, u0, u1, tx, ty); }
      }
      return cost;
    };
  }
  // the planning model for a brain (one step), and the same with the estimated unexplained push
  // added to every predicted joint-speed change (disturbance observer; port of cpuzoo.data.robotics)
  function oneStep(brain) {
    return brain === "true" ? (s, u) => armStep(s, u) : A.models[brain] ? (s, u) => A.models[brain].predict(s, u) : null;
  }
  const observing = () => $("#armObs").checked && sel.value !== "net";
  function withPush(f) {
    if (!f || !observing()) return f;
    const d = A.dist.slice();
    return (s, u) => { const o = f(s, u); return [o[0], o[1], o[2] + d[0], o[3] + d[1]]; };
  }
  // for display only: the inferred force at the hand, smoothed, and updated only while the arm moves
  // slowly (when it swings fast, speed-dependent model error mixes into the residual)
  const inferred = () => (observing() && A.mode === "control" ? A.fShow : null);
  function updateInferred() {
    if (Math.abs(A.s[2]) + Math.abs(A.s[3]) > 1.5) return;
    const f = armForceFrom(A.s, [A.dist[0] / AR.DT, A.dist[1] / AR.DT]);
    if (f) A.fShow = A.fShow ? [0.85 * A.fShow[0] + 0.15 * f[0], 0.85 * A.fShow[1] + 0.15 * f[1]] : f;
  }
  function imagine(brain, plan) {
    const f = withPush(oneStep(brain)) || armStep;
    const out = []; let x = A.s;
    for (let t = 0; t < plan.length / 2; t++) { x = f(x, [plan[2 * t], plan[2 * t + 1]]); out.push(armHand(x)); }
    return out;
  }

  const W = () => cv.width, sc = () => cv.width / 2.4;
  const P = (p) => [W() / 2 + p[0] * sc(), W() / 2 - p[1] * sc()];
  function draw() {
    const css = getComputedStyle(document.body), ink = css.getPropertyValue("--ink"), mut = css.getPropertyValue("--muted"),
      acc = css.getPropertyValue("--accent"), line = css.getPropertyValue("--line"), warn = css.getPropertyValue("--warn");
    ctx.clearRect(0, 0, W(), W());
    ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.setLineDash([3, 5]);
    ctx.beginPath(); ctx.arc(W() / 2, W() / 2, (AR.L1 + AR.L2) * sc(), 0, 7); ctx.stroke(); ctx.setLineDash([]);
    // trail and imagined path
    ctx.strokeStyle = acc; ctx.globalAlpha = 0.35; ctx.lineWidth = 2; ctx.beginPath();
    A.trail.forEach((p, k) => { const [x, y] = P(p); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
    ctx.globalAlpha = 0.8; ctx.setLineDash([2, 4]); ctx.beginPath();
    A.imagined.forEach((p, k) => { const [x, y] = P(p); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    // target
    const [tx, ty] = P(A.target);
    ctx.strokeStyle = warn; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(tx, ty, 0.05 * sc(), 0, 7); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(tx - 14, ty); ctx.lineTo(tx + 14, ty); ctx.moveTo(tx, ty - 14); ctx.lineTo(tx, ty + 14); ctx.stroke();
    // arm
    const s = A.s, e = [AR.L1 * Math.cos(s[0]), AR.L1 * Math.sin(s[0])], hnd = armHand(s);
    const [bx, by] = P([0, 0]), [ex, ey] = P(e), [hx, hy] = P(hnd);
    ctx.strokeStyle = ink; ctx.lineCap = "round"; ctx.lineWidth = 14;
    ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(ex, ey); ctx.lineTo(hx, hy); ctx.stroke();
    ctx.fillStyle = mut; [[bx, by], [ex, ey]].forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.fill(); });
    ctx.fillStyle = acc; ctx.beginPath(); ctx.arc(hx, hy, 10, 0, 7); ctx.fill();
    const arrow = (f, k, col, width, dash) => {        // a force at the hand, k px per newton
      const ex = hx + f[0] * k, ey = hy - f[1] * k, an = Math.atan2(ey - hy, ex - hx);
      ctx.strokeStyle = col; ctx.lineWidth = width; ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(ex, ey); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(ex - 9 * Math.cos(an - 0.45), ey - 9 * Math.sin(an - 0.45));
      ctx.moveTo(ex, ey); ctx.lineTo(ex - 9 * Math.cos(an + 0.45), ey - 9 * Math.sin(an + 0.45)); ctx.stroke();
    };
    if (A.pull) arrow(A.pull, 120, warn, 3, [6, 5]);             // the string: the true pull, dashed
    const fi = inferred();
    if (fi && Math.hypot(fi[0], fi[1]) > 0.08) arrow(fi, 120, mut, 5, []);   // what the arm inferred, solid
    // torque indicators
    ctx.strokeStyle = acc; ctx.lineWidth = 3;
    [[bx, by, A.lastU[0]], [ex, ey, A.lastU[1]]].forEach(([x, y, u]) => {
      if (Math.abs(u) < 0.05) return; ctx.beginPath(); ctx.arc(x, y, 18, -Math.PI / 2, -Math.PI / 2 - u * 2.5, u > 0); ctx.stroke(); });
  }
  function stats() {
    const d = Math.hypot(armHand(A.s)[0] - A.target[0], armHand(A.s)[1] - A.target[1]);
    metaList($("#armStats"), [["Data", `${A.data.S.length} transitions`], ["Hand → target", `${(d * 100).toFixed(1)} cm`],
      ["Targets reached", `${A.reached}`],
      ["Pull", A.pull ? `${Math.hypot(...A.pull).toFixed(1)} N (dashed)` : "none"],
      ["Pull it inferred", (() => { const f = inferred(); return f ? `${Math.hypot(f[0], f[1]).toFixed(2)} N (solid)` : "–"; })()],
      ["Plan time", A.mode === "control" ? `${A.planMs.toFixed(0)} ms per step (real time: 50 ms)` : "–"]]);
  }
  function refresh() {
    $("#armExplore").disabled = A.mode === "explore";
    $("#armGo").textContent = A.mode === "control" ? "Stop" : "Reach";
    $("#armGo").disabled = A.mode === "explore" || !rolloutFor(sel.value);
  }

  let loopId = 0;
  async function run(mode) {
    const id = ++loopId; A.mode = mode; refresh();
    const brain = sel.value;
    if (mode === "control") { A.cem = brain === "net" ? new ArmCEM(15, 64, 3, 8) : new ArmCEM(); A.dist = [0, 0]; A.fShow = null; }
    let t = 0;
    while (id === loopId) {
      const t0 = performance.now();
      let u = [0, 0];
      if (mode === "explore") {
        A.ou = A.ou.map((v) => clampV(0.8 * v + 0.6 * randn(), 1)); u = A.ou;
      } else {
        const r = await A.cem.plan(A.s, rolloutFor(brain)); u = r.u;
        A.planMs = A.planMs ? 0.9 * A.planMs + 0.1 * (performance.now() - t0) : performance.now() - t0;
        A.imagined = imagine(brain, r.plan);
      }
      if (id !== loopId) break;
      const s1 = armStep(A.s, u, mode === "explore" ? null : A.pull);   // it learns without the string
      if (mode === "control" && observing()) {   // what the model expected vs what happened
        const p = oneStep(brain)(A.s, u);
        for (let k = 0; k < 2; k++) A.dist[k] = 0.8 * A.dist[k] + 0.2 * clampV(s1[2 + k] - p[2 + k], 0.3);
      }
      if (mode === "control" && observing()) updateInferred();
      if (mode === "explore") { A.data.S.push(A.s); A.data.U.push(u.slice()); A.data.S1.push(s1); }
      A.s = s1; A.lastU = u; t += AR.DT;
      A.trail.push(armHand(A.s)); if (A.trail.length > 80) A.trail.shift();
      if (mode === "control") {
        const h = armHand(A.s), d = Math.hypot(h[0] - A.target[0], h[1] - A.target[1]);
        A.holdT = d < 0.05 ? A.holdT + AR.DT : 0;
        if (A.holdT >= 0.5 && !A.done) { A.reached++; A.done = true; if ($("#armAuto").checked) setTimeout(newTarget, 300); }
      }
      draw(); stats();
      if (mode === "explore" && t >= +$("#armSec").value) { stop(); learn(); break; }
      await new Promise((r) => setTimeout(r, Math.max(0, AR.DT * 1000 - (performance.now() - t0))));
    }
  }
  function stop() { loopId++; A.mode = "idle"; A.imagined = []; draw(); refresh(); }
  function learn() {
    const { S, U, S1 } = A.data;
    const m = (A.models.sindy_mass = new PolyModel(3, ARM_SYS, true).fit(S, U, S1, 0.01));
    A.models.sindy = new PolyModel(3, ARM_SYS).fit(S, U, S1, 0.05);   // sparser than the pole: see results/sindy_threshold
    A.models.linear = new PolyModel(1, ARM_SYS).fit(S, U, S1);
    ["sindy_mass", "sindy", "linear"].forEach((k) => (sel.querySelector(`[value="${k}"]`).disabled = false));
    if (sel.value === "true") sel.value = "sindy_mass";
    $("#armEq").textContent = m.equation(3);
    status(`Learned from ${S.length} transitions in ${m.fitMs.toFixed(0)} ms (${m.kept} of ` +
      `${m.nTerms} terms kept). Press “Reach”, then drag the target around.`);
    refresh(); stats();
  }
  function newTarget() {
    const r = 0.25 + 0.7 * Math.random(), a = (Math.random() * 2 - 1) * Math.PI;
    A.target = [r * Math.cos(a), r * Math.sin(a)]; A.done = false; A.holdT = 0; draw();
  }
  function setTarget(e) {
    const rc = cv.getBoundingClientRect();
    let x = ((e.clientX - rc.left) / rc.width - 0.5) * 2.4, y = -((e.clientY - rc.top) / rc.height - 0.5) * 2.4;
    const r = Math.hypot(x, y), R = AR.L1 + AR.L2 - 0.02;
    if (r > R) { x *= R / r; y *= R / r; }
    A.target = [x, y]; A.done = false; A.holdT = 0; draw(); stats();
  }
  let dragging = false;
  cv.addEventListener("pointerdown", (e) => { dragging = true; cv.setPointerCapture(e.pointerId); setTarget(e); });
  cv.addEventListener("pointermove", (e) => { if (dragging) setTarget(e); });
  cv.addEventListener("pointerup", () => (dragging = false));
  $("#armExplore").addEventListener("click", () => { stop(); A.data = { S: [], U: [], S1: [] }; A.ou = [0, 0];
    status("Flailing: random torques on both joints, recording what happens…"); run("explore"); });
  $("#armGo").addEventListener("click", () => (A.mode === "control" ? stop() : run("control")));
  $("#armShove").addEventListener("click", () => { A.s = [A.s[0], A.s[1], A.s[2] + 6 * randn(), A.s[3] + 6 * randn()]; A.done = false; });
  $("#armNew").addEventListener("click", newTarget);
  $("#armPull").addEventListener("click", () => {      // tie a string to the hand and pull with 1 N, or cut it
    if (A.pull) A.pull = null;
    else { const a = Math.random() * 2 * Math.PI; A.pull = [Math.cos(a), Math.sin(a)]; }
    $("#armPull").textContent = A.pull ? "Cut the string" : "Pull the hand";
    A.done = false; A.holdT = 0; draw(); stats();
  });
  $("#armObs").addEventListener("change", () => { A.dist = [0, 0]; A.fShow = null; draw(); stats(); });
  $("#armSec").addEventListener("input", (e) => ($("#armSecOut").textContent = e.target.value + " s"));
  sel.addEventListener("change", () => { const was = A.mode === "control"; stop(); refresh(); if (was) run("control"); });
  A.stop = stop;
  draw(); stats(); refresh();
  status("Step 1: let the arm flail for a few seconds to collect data (or press Reach with the true physics).");
}
function stopArm() { if (arm && arm.mode !== "idle") arm.stop(); }
