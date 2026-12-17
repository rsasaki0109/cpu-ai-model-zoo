// "Balance a pole": learn a cart-pole's dynamics in the browser (SINDy / least squares, closed
// form, milliseconds), then swing it up with CEM model-predictive control planning on the
// learned model. A JS port of cpuzoo/data/robotics.py + cpuzoo/models/control.py.
"use strict";

const PL = { FORCE: 15, DT: 0.05, SUB: 4, TRACK: 2.4, G: 9.8, MC: 1.0, MP: 0.1, HL: 0.5, FC: 0.1, FP: 0.002 };

function poleStep(s, u) {
  let [x, xd, th, thd] = s;
  const f = PL.FORCE * Math.max(-1, Math.min(1, u)), h = PL.DT / PL.SUB;
  const mt = PL.MC + PL.MP, ml = PL.MP * PL.HL;
  for (let k = 0; k < PL.SUB; k++) {
    const sn = Math.sin(th), cs = Math.cos(th);
    const tmp = (f + ml * thd * thd * sn - PL.FC * xd) / mt;
    const tha = (PL.G * sn - cs * tmp - PL.FP * thd / ml) / (PL.HL * (4 / 3 - PL.MP * cs * cs / mt));
    const xa = tmp - ml * tha * cs / mt;
    xd += h * xa; x += h * xd; thd += h * tha; th += h * thd;
  }
  return [x, xd, Math.atan2(Math.sin(th), Math.cos(th)), thd];
}
function poleCost(x, xd, th, thd, u) {
  const off = Math.max(0, Math.abs(x) - PL.TRACK);
  return (1 - Math.cos(th)) * 2 + 0.05 * x * x + 0.01 * thd * thd + 0.005 * xd * xd + 0.01 * u * u + 20 * off;
}
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
function randn() { let u = 0; while (!u) u = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random()); }

// ---------------------------------------------------------------- learned models (closed form)
const FEAT_NAMES = ["x", "ẋ", "sinθ", "cosθ", "θ̇", "u"];
const OUT_NAMES = ["Δx", "Δẋ", "Δθ", "Δθ̇"];
function poleFeatures(s, u) { return [s[0], s[1], Math.sin(s[2]), Math.cos(s[2]), s[3], u]; }
function poleDelta(s, s1) { return [s1[0] - s[0], s1[1] - s[1], wrap(s1[2] - s[2]), s1[3] - s[3]]; }
const clampV = (v, L) => Math.max(-L, Math.min(L, v));   // a diverging model must stay finite
// how a learned model sees a robot: inputs, targets, applying a predicted change (cf. ArmSystem in Python)
const POLE_SYS = { nIn: 6, nOut: 4, skip: [0], implicit: [[1, 3], 3],   // M(cos θ)·(Δẋ, Δθ̇) = poly
  feat: poleFeatures, delta: poleDelta, featNames: FEAT_NAMES, outNames: OUT_NAMES,
  apply: (s, d) => [clampV(s[0] + d[0], 1000), clampV(s[1] + d[1], 100), wrap(s[2] + d[2]), clampV(s[3] + d[3], 100)] };

function monomials(nIn, degree, skip) {
  const keep = [...Array(nIn).keys()].filter((i) => !skip.includes(i));
  const terms = [[]];
  const rec = (start, cur, d) => {
    if (cur.length === d) { terms.push(cur.slice()); return; }
    for (let i = start; i < keep.length; i++) { cur.push(keep[i]); rec(i, cur, d); cur.pop(); }
  };
  for (let d = 1; d <= degree; d++) rec(0, [], d);
  return terms;
}
function solveSPD(A, b) {           // Gaussian elimination with partial pivoting (n <= 56)
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
  return x;
}
function lstsq(Phi, y, cols, ridge) {
  const n = Phi.length, k = cols.length;
  const A = Array.from({ length: k }, () => new Array(k).fill(0)), b = new Array(k).fill(0);
  for (let i = 0; i < n; i++) {
    const r = Phi[i];
    for (let a = 0; a < k; a++) { const va = r[cols[a]]; b[a] += va * y[i]; for (let c = a; c < k; c++) A[a][c] += va * r[cols[c]]; }
  }
  for (let a = 0; a < k; a++) { for (let c = 0; c < a; c++) A[a][c] = A[c][a]; A[a][a] += ridge * n; }
  return solveSPD(A, b);
}

class PolyModel {                   // degree 1 = linear least squares, degree 3 = SINDy (STLSQ)
  // implicit = true: SINDy with the mass matrix on the input side (port of DynSINDyImplicit):
  // each output is also regressed on dv_j and c·dv_j (the two velocity changes, c = sys.implicit
  // multiplier feature), and prediction solves the resulting 2x2 system M(c) dv = rhs.
  constructor(degree, sys = POLE_SYS, implicit = false) {
    this.degree = degree; this.sys = sys; this.imp = implicit && sys.implicit;
    this.terms = monomials(sys.nIn, degree, degree > 1 ? sys.skip : []);
  }
  fit(S, U, S1, threshold = 0.01, rounds = 8) {
    const t0 = performance.now(), sys = this.sys, nL = this.terms.length;
    const F = S.map((s, i) => sys.feat(s, U[i])), D = S.map((s, i) => sys.delta(s, S1[i]));
    const stat = (rows, j) => { let m = 0; rows.forEach((r) => (m += r[j])); m /= rows.length;
      let v = 0; rows.forEach((r) => (v += (r[j] - m) ** 2)); return [m, Math.sqrt(v / Math.max(1, rows.length - 1)) + 1e-6]; };
    this.inS = [...Array(sys.nIn).keys()].map((j) => stat(F, j)); this.outS = [...Array(sys.nOut).keys()].map((j) => stat(D, j));
    const Yn = D.map((d) => d.map((v, j) => (v - this.outS[j][0]) / this.outS[j][1]));
    let Phi = F.map((f) => this.lib(f));
    if (this.imp) {
      const [[v1, v2], m] = this.imp;
      Phi = Phi.map((row, n) => { const c = this.z(F[n])[m], a = Yn[n][v1], b = Yn[n][v2]; return row.concat([a, b, c * a, c * b]); });
    }
    this.coef = [];
    for (let j = 0; j < sys.nOut; j++) {
      const y = Yn.map((d) => d[j]);
      let all = Phi[0].map((_, i) => i);
      if (this.imp) { const self = this.imp[0].indexOf(j); if (self >= 0) all = all.filter((i) => i !== nL + self); }   // not dv_j itself
      let c = new Array(Phi[0].length).fill(0), sol = lstsq(Phi, y, all, 1e-6);
      all.forEach((i, a) => (c[i] = sol[a]));
      if (this.degree > 1) for (let r = 0; r < rounds; r++) {
        const cols = all.filter((i) => Math.abs(c[i]) >= threshold);
        sol = cols.length ? lstsq(Phi, y, cols, 1e-6) : [];
        c = new Array(Phi[0].length).fill(0); cols.forEach((i, a) => (c[i] = sol[a]));
      }
      this.coef.push(Float64Array.from(c));
    }
    if (this.imp && !this.massOk()) { this.imp = false; return this.fit(S, U, S1, threshold, rounds); }   // fall back to plain SINDy
    this.fitMs = performance.now() - t0;
    this.kept = this.coef.reduce((a, c) => a + c.filter((v) => v !== 0).length, 0);
    this.nTerms = this.coef.reduce((a, c) => a + c.length, 0) - (this.imp ? 2 : 0);
    return this;
  }
  massOk() {     // a mass matrix is invertible at every configuration (multiplier over [-1, 1]), not only in the data
    const [[v1, v2], m] = this.imp, nL = this.terms.length, dets = [];
    for (let k = 0; k <= 40; k++) {
      const c = (-1 + k / 20 - this.inS[m][0]) / this.inS[m][1];
      const h = (mm, j) => this.coef[j][nL + mm] + c * this.coef[j][nL + 2 + mm];
      dets.push((1 - h(0, v1)) * (1 - h(1, v2)) - h(1, v1) * h(0, v2));
    }
    const lo = Math.min(...dets), hi = Math.max(...dets);
    return lo > 0 && lo >= 0.05 * hi;
  }
  z(f) { return f.map((v, j) => (v - this.inS[j][0]) / this.inS[j][1]); }
  lib(f) { const z = this.z(f); return this.terms.map((t) => t.reduce((p, i) => p * z[i], 1)); }
  predict(s, u) {
    const f = this.sys.feat(s, u), phi = this.lib(f), n = this.sys.nOut, nL = this.terms.length, r = new Array(n);
    for (let j = 0; j < n; j++) { let v = 0; const c = this.coef[j]; for (let i = 0; i < nL; i++) if (c[i]) v += c[i] * phi[i]; r[j] = v; }
    if (this.imp) {
      const [[v1, v2], m] = this.imp, c = this.z(f)[m];
      const h = (mm, k) => this.coef[k][nL + mm] + c * this.coef[k][nL + 2 + mm];     // dv_mm's weight in output k
      const a11 = 1 - h(0, v1), a12 = -h(1, v1), a21 = -h(0, v2), a22 = 1 - h(1, v2);
      let det = a11 * a22 - a12 * a21; if (Math.abs(det) < 1e-3) det = det < 0 ? -1e-3 : 1e-3;
      const d1 = (a22 * r[v1] - a12 * r[v2]) / det, d2 = (a11 * r[v2] - a21 * r[v1]) / det;
      for (let k = 0; k < n; k++) r[k] += h(0, k) * d1 + h(1, k) * d2;
      r[v1] = d1; r[v2] = d2;
    }
    const d = r.map((v, j) => Math.max(-20, Math.min(20, v)) * this.outS[j][1] + this.outS[j][0]);
    return this.sys.apply(s, d);
  }
  equation(j = 3, top = 5) {
    const c = this.coef[j], nL = this.terms.length, idx = [...c.keys()].filter((i) => c[i] && i < nL).sort((a, b) => Math.abs(c[b]) - Math.abs(c[a]));
    const term = (t) => t.length ? t.map((i) => this.sys.featNames[i]).join("·") : "1";
    const parts = idx.slice(0, top).map((i) => `${c[i] < 0 ? "−" : "+"} ${Math.abs(c[i]).toFixed(2)}·${term(this.terms[i])}`);
    let lhs = this.sys.outNames[j];
    if (this.imp && this.imp[0].includes(j)) {      // move the implicit terms back to the left: M(c)·dv = rhs
      const [vs, m] = this.imp, cn = this.sys.featNames[m], bits = [];
      vs.forEach((v, mm) => {
        const a = v === j ? 1 : -c[nL + mm], b = -c[nL + 2 + mm];
        if (Math.abs(a) < 1e-9 && Math.abs(b) < 1e-9) return;
        const coef = Math.abs(b) < 1e-9 ? `${a.toFixed(2)}` : `(${a.toFixed(2)} ${b < 0 ? "−" : "+"} ${Math.abs(b).toFixed(2)}·${cn})`;
        bits.push(`${coef}·${this.sys.outNames[v]}`);
      });
      lhs = bits.join(" + ").replace(/\+ -/g, "− ");
    }
    return `${lhs} ∝ ${parts.join(" ").replace(/^\+ /, "")}${idx.length > top ? ` … (${idx.length} terms)` : ""}`;
  }
}

// ----------------------------------------------------------------------------- CEM planner
class PoleCEM {
  constructor(H = 25, N = 128, iters = 3, E = 16) { Object.assign(this, { H, N, iters, E }); this.mean = new Float64Array(H); }
  // rollout(s, U (N x H)) -> {cost: Float64Array(N)} ; sync (JS models) or async (ONNX)
  async plan(s, rollout) {
    const { H, N, E } = this;
    let mean = this.mean, std = new Float64Array(H).fill(0.6), lastU = null, order = null;
    for (let it = 0; it < this.iters; it++) {
      const U = new Float32Array(N * H);
      for (let n = 0; n < N; n++) for (let t = 0; t < H; t++) {
        U[n * H + t] = n === 0 ? mean[t] : Math.max(-1, Math.min(1, mean[t] + std[t] * randn()));
      }
      const cost = await rollout(s, U, N, H);
      order = [...cost.keys()].sort((a, b) => cost[a] - cost[b]).slice(0, E);
      const m2 = new Float64Array(H), s2 = new Float64Array(H);
      for (const n of order) for (let t = 0; t < H; t++) m2[t] += U[n * H + t] / E;
      for (const n of order) for (let t = 0; t < H; t++) s2[t] += (U[n * H + t] - m2[t]) ** 2 / (E - 1);
      for (let t = 0; t < H; t++) { m2[t] = 0.9 * m2[t] + 0.1 * mean[t]; std[t] = Math.max(0.05, Math.sqrt(s2[t])); }
      mean = m2; lastU = U;
    }
    this.mean = Float64Array.from([...mean.slice(1), mean[H - 1]]);
    return { u: mean[0], plan: mean };
  }
}
function jsRollout(model) {
  return (s, U, N, H) => {
    const cost = new Float64Array(N);
    for (let n = 0; n < N; n++) {
      let x = s;
      for (let t = 0; t < H; t++) { const u = U[n * H + t]; x = model(x, u); cost[n] += poleCost(x[0], x[1], x[2], x[3], u); }
    }
    return cost;
  };
}

// -------------------------------------------------------------------------------------- UI
let pole = null;
async function initPole() {
  const cv = $("#poleCv"), ctx = cv.getContext("2d");
  const P = pole = { s: [0, 0, Math.PI, 0], mode: "idle", data: { S: [], U: [], S1: [] }, models: {}, cem: new PoleCEM(),
    imagined: [], upT: 0, bestUp: 0, ou: 0, planMs: 0, net: null, poke: 0 };
  const brainSel = $("#poleBrain");
  const status = (t) => ($("#poleStatus").textContent = t);
  const upright = (s) => Math.cos(s[2]) > Math.cos(15 * Math.PI / 180) && Math.abs(s[0]) < PL.TRACK;

  // pre-trained neural net (ONNX): the whole 25-step rollout + cost is one graph call
  (async () => {
    try {
      const meta = await (await fetch("models/pole.json")).json();
      const sess = await ort.InferenceSession.create("models/pole.onnx", { executionProviders: ["wasm"] });
      P.net = { sess, meta };
      brainSel.querySelector('[value="net"]').disabled = false;
      brainSel.querySelector('[value="net"]').textContent = `Neural net pre-trained in Python (${human(meta.params)} params, ONNX)`;
      metaList($("#poleMeta"), [["Neural net", `${meta.model}, ${human(meta.params)} params`],
        ["Trained", `${dur(meta.train_seconds)} on ${trainedOn(meta.hardware)}`],
        ["Data", `${human(meta.transitions)} random transitions`],
        ["Swing-up (bench)", `${Math.round(100 * meta.metrics.swingup_success)}%`]]);
    } catch (e) { console.warn("pole net", e); }
  })();

  function rolloutFor(brain) {
    if (brain === "true") return jsRollout(poleStep);
    if (brain === "net") return async (s, U, N, H) => {
      const out = await P.net.sess.run({ s0: new ort.Tensor("float32", Float32Array.from(s), [1, 4]),
                                        U: new ort.Tensor("float32", U, [N, H]) });
      return out.cost.data;
    };
    const m = P.models[brain]; return m ? jsRollout((s, u) => m.predict(s, u)) : null;
  }
  function imagine(brain, plan) {        // the model's own picture of where its plan goes
    const f = brain === "true" ? poleStep : brain === "net" ? poleStep : P.models[brain] ? (s, u) => P.models[brain].predict(s, u) : null;
    const out = []; if (!f || !plan) return out;
    let x = P.s; for (let t = 0; t < plan.length; t++) { x = f(x, plan[t]); if (t % 3 === 2) out.push(x); }
    return out;
  }

  function draw() {
    const W = cv.width, H = cv.height, sc = W / 6.4, cx = W / 2, cy = H * 0.62;
    const css = getComputedStyle(document.body), ink = css.getPropertyValue("--ink"), mut = css.getPropertyValue("--muted"),
      acc = css.getPropertyValue("--accent"), line = css.getPropertyValue("--line");
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = line; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(cx - PL.TRACK * sc, cy); ctx.lineTo(cx + PL.TRACK * sc, cy); ctx.stroke();
    ctx.fillStyle = mut; [-PL.TRACK, PL.TRACK].forEach((x) => ctx.fillRect(cx + x * sc - 2, cy - 10, 4, 20));
    const L = 2 * PL.HL * sc;
    const drawPole = (s, alpha, color) => {
      const x = cx + s[0] * sc, tx = x + L * Math.sin(s[2]), ty = cy - 14 - L * Math.cos(s[2]);
      ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = 6; ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(x, cy - 14); ctx.lineTo(tx, ty); ctx.stroke();
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(tx, ty, 7, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
      return x;
    };
    P.imagined.forEach((s, i) => drawPole(s, 0.08 + 0.25 * (1 - i / P.imagined.length), acc));
    const x = cx + P.s[0] * sc;
    ctx.fillStyle = ink; ctx.fillRect(x - 30, cy - 24, 60, 22);
    drawPole(P.s, 1, upright(P.s) ? acc : css.getPropertyValue("--warn"));
    if (P.lastU !== undefined && P.mode !== "idle") {   // force arrow
      ctx.strokeStyle = mut; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(x, cy + 14); ctx.lineTo(x + P.lastU * 50, cy + 14); ctx.stroke();
    }
  }

  function poke(dir) { P.s = [P.s[0], P.s[1], P.s[2], P.s[3] + dir * 4]; P.poke = 6; }
  cv.addEventListener("pointerdown", (e) => { const r = cv.getBoundingClientRect(); poke((e.clientX - r.left) / r.width < 0.5 ? -1 : 1); });
  document.addEventListener("keydown", (e) => {
    if ($("#pole").hidden) return;
    if (e.key === "ArrowLeft") { poke(-1); e.preventDefault(); } if (e.key === "ArrowRight") { poke(1); e.preventDefault(); }
  });

  let loopId = 0;
  async function run(mode) {
    const id = ++loopId; P.mode = mode; P.upT = 0; refreshButtons();
    const brain = brainSel.value;
    const rollout = mode === "control" ? rolloutFor(brain) : null;
    if (mode === "control") P.cem = new PoleCEM(25, brain === "net" ? 64 : 128, 3, brain === "net" ? 8 : 16);
    let t = 0;
    while (id === loopId) {
      const t0 = performance.now();
      let u = 0;
      if (mode === "explore") {
        P.ou = 0.8 * P.ou + 0.6 * randn();
        u = Math.max(-1, Math.min(1, P.ou - 0.25 * P.s[0]));
      } else if (mode === "control") {
        const r = await P.cem.plan(P.s, rollout); u = r.u;
        P.planMs = 0.9 * P.planMs + 0.1 * (performance.now() - t0) || performance.now() - t0;
        P.imagined = imagine(brain, r.plan);
      }
      if (id !== loopId) break;
      const s1 = poleStep(P.s, u);
      if (mode === "explore") { P.data.S.push(P.s); P.data.U.push(u); P.data.S1.push(s1); }
      P.s = s1; P.lastU = u; t += PL.DT;
      if (upright(P.s)) { P.upT += PL.DT; P.bestUp = Math.max(P.bestUp, P.upT); } else P.upT = 0;
      if (mode === "explore" && Math.abs(P.s[0]) > 3.5) P.s = [0, 0, P.s[2], P.s[3]];   // keep it on screen
      draw(); stats();
      if (mode === "explore" && t >= +$("#exploreSec").value) { stop(); learn(); break; }
      const wait = PL.DT * 1000 - (performance.now() - t0);
      await new Promise((r) => setTimeout(r, Math.max(0, wait)));
    }
  }
  function stop() { loopId++; P.mode = "idle"; P.imagined = []; draw(); refreshButtons(); }
  function learn() {
    const { S, U, S1 } = P.data;
    if (S.length < 20) { status("Explore first: the robot needs some data to learn from."); return; }
    P.models.sindy_mass = new PolyModel(3, POLE_SYS, true).fit(S, U, S1);
    P.models.sindy = new PolyModel(3).fit(S, U, S1);
    P.models.linear = new PolyModel(1).fit(S, U, S1);
    ["sindy_mass", "sindy", "linear"].forEach((k) => (brainSel.querySelector(`[value="${k}"]`).disabled = false));
    if (brainSel.value === "true" || brainSel.value === "") brainSel.value = "sindy_mass";
    showEq();
    const m = P.models.sindy_mass;
    status(`Learned from ${S.length} transitions (${(S.length * PL.DT).toFixed(1)} s of flailing) in ${m.fitMs.toFixed(0)} ms: ` +
      `${m.kept} of ${m.nTerms} terms kept${m.imp ? "" : " (mass matrix not invertible everywhere: plain SINDy used)"}. Now press “Swing up”.`);
    refreshButtons(); stats();
  }
  function showEq() {           // the learned law for the pole's angular speed, for whichever equation model plans
    const m = P.models[brainSel.value === "sindy" ? "sindy" : "sindy_mass"];
    $("#poleEq").textContent = m ? m.equation(3) : "";
  }
  function stats() {
    metaList($("#poleStats"), [["Data", `${P.data.S.length} transitions`],
      ["Upright", `${P.upT.toFixed(1)} s (best ${P.bestUp.toFixed(1)} s)`],
      ["Plan time", P.mode === "control" ? `${P.planMs.toFixed(0)} ms per step (real time: ${PL.DT * 1000} ms)` : "–"]]);
  }
  function refreshButtons() {
    $("#poleExplore").disabled = P.mode !== "idle";
    $("#poleGo").textContent = P.mode === "control" ? "Stop" : "Swing up";
    $("#poleGo").disabled = P.mode === "explore" || !rolloutFor(brainSel.value);
  }
  $("#poleExplore").addEventListener("click", () => { P.data = { S: [], U: [], S1: [] }; P.s = [0, 0, Math.PI + 0.1 * randn(), 0]; P.ou = 0;
    status("Flailing: random pushes, recording what happens…"); run("explore"); });
  $("#poleGo").addEventListener("click", () => (P.mode === "control" ? stop() : run("control")));
  $("#poleReset").addEventListener("click", () => { stop(); P.s = [0, 0, Math.PI, 0]; P.upT = 0; draw(); stats(); });
  brainSel.addEventListener("change", () => { showEq(); const was = P.mode === "control"; stop(); refreshButtons(); if (was) run("control"); });
  $("#exploreSec").addEventListener("input", (e) => ($("#exploreOut").textContent = e.target.value + " s"));
  P.stop = stop;
  draw(); stats(); refreshButtons();
  status("Step 1: let the robot flail for a few seconds to collect data.");
}
function stopPole() { if (pole && pole.mode !== "idle") pole.stop(); }
