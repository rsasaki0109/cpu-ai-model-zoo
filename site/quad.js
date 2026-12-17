// "Fly a drone": a 2D quadrotor learns its own dynamics in the browser from a few seconds of
// random thrusts, then holds a target you click while you blow wind at it and kick it, planning
// with CEM on the learned model. A JS port of cpuzoo/data/quad.py; reuses PolyModel / lstsq
// (pole.js) and ArmCEM (arm.js, a CEM over two-dimensional actions).
"use strict";

const QD = { MASS: 0.5, G: 9.81, L: 0.2, I: 0.02, DRAG: 0.1, ROT_DRAG: 0.01, DT: 0.05, SUB: 4, X: [-2, 2], Z: [0, 3] };
QD.TMAX = QD.MASS * QD.G;

function quadStep(s, u, wind = 0) {
  let [x, z, th, vx, vz, w] = s;
  const t1 = (1 + clampV(u[0], 1)) * 0.5 * QD.TMAX, t2 = (1 + clampV(u[1], 1)) * 0.5 * QD.TMAX, h = QD.DT / QD.SUB;
  for (let k = 0; k < QD.SUB; k++) {
    const f = t1 + t2;
    const ax = (-f * Math.sin(th) - QD.DRAG * (vx - wind)) / QD.MASS;
    const az = (f * Math.cos(th) - QD.DRAG * vz) / QD.MASS - QD.G;
    const al = (QD.L * (t2 - t1) - QD.ROT_DRAG * w) / QD.I;
    vx += h * ax; vz += h * az; w += h * al;
    x += h * vx; z += h * vz; th += h * w;
  }
  return [x, z, wrap(th), vx, vz, w];
}
function quadCost(s, u0, u1, tx, tz) {
  const dx = s[0] - tx, dz = s[1] - tz, below = Math.max(0, -s[1]);
  return 10 * (dx * dx + dz * dz) + (1 - Math.cos(s[2])) + 0.05 * (s[3] * s[3] + s[4] * s[4]) + 0.01 * s[5] * s[5] +
    0.01 * (u0 * u0 + u1 * u1) + 1000 * below * below;
}
const QUAD_SYS = { nIn: 9, nOut: 6, skip: [0, 1],
  feat: (s, u) => [s[0], s[1], Math.sin(s[2]), Math.cos(s[2]), s[3], s[4], s[5], u[0], u[1]],
  delta: (s, s1) => [s1[0] - s[0], s1[1] - s[1], wrap(s1[2] - s[2]), s1[3] - s[3], s1[4] - s[4], s1[5] - s[5]],
  apply: (s, d) => [clampV(s[0] + d[0], 1000), clampV(s[1] + d[1], 1000), wrap(s[2] + d[2]), clampV(s[3] + d[3], 50), clampV(s[4] + d[4], 50), clampV(s[5] + d[5], 50)],
  featNames: ["x", "z", "sinθ", "cosθ", "vₓ", "v_z", "ω", "u_L", "u_R"], outNames: ["Δx", "Δz", "Δθ", "Δvₓ", "Δv_z", "Δω"] };

let quad = null;
async function initQuad() {
  const cv = $("#quadCv"), ctx = cv.getContext("2d");
  const Q = quad = { s: [0, 1.5, 0, 0, 0, 0], target: [0.8, 1.8], mode: "idle", data: { S: [], U: [], S1: [] }, models: {},
    cem: new ArmCEM(20), trail: [], imagined: [], planMs: 0, holds: 0, holdT: 0, done: false, net: null, ou: [0, 0],
    lastU: [0, 0], wind: 0, streaks: [], crashes: 0, dist: [0, 0, 0] };
  for (let k = 0; k < 40; k++) Q.streaks.push([Math.random() * 4.4 - 2.2, Math.random() * 3.2]);
  const sel = $("#quadBrain");
  const status = (t) => ($("#quadStatus").textContent = t);

  (async () => {
    try {
      const meta = await (await fetch("models/drone.json")).json();
      const sess = await ort.InferenceSession.create("models/drone.onnx", { executionProviders: ["wasm"] });
      Q.net = { sess, meta };
      const o = sel.querySelector('[value="net"]'); o.disabled = false;
      o.textContent = `Neural net pre-trained in Python (${human(meta.params)} params, ONNX)`;
      metaList($("#quadMeta"), [["Neural net", `${meta.model}, ${human(meta.params)} params`],
        ["Trained", `${dur(meta.train_seconds)} on ${trainedOn(meta.hardware)}`],
        ["Data", `${human(meta.transitions)} random transitions, still air`],
        ["Hover success (bench)", `${Math.round(100 * meta.metrics.hover_success)}% in wind + gust`]]);
      refresh();
    } catch (e) { console.warn("drone net", e); }
  })();

  function rolloutFor(brain) {
    const tx = Q.target[0], tz = Q.target[1];
    if (brain === "net") {
      if (!Q.net) return null;
      return async (s, U, N, H) => (await Q.net.sess.run({
        s0: new ort.Tensor("float32", Float32Array.from(s), [1, 6]), target: new ort.Tensor("float32", Float32Array.from(Q.target), [1, 2]),
        U: new ort.Tensor("float32", U, [N, H, 2]) })).cost.data;
    }
    const f = withPush(oneStep(brain));
    if (!f) return null;
    return (s, U, N, H) => {
      const cost = new Float64Array(N);
      for (let n = 0; n < N; n++) {
        let x = s;
        for (let t = 0; t < H; t++) { const u0 = U[n * H * 2 + 2 * t], u1 = U[n * H * 2 + 2 * t + 1]; x = f(x, [u0, u1]); cost[n] += quadCost(x, u0, u1, tx, tz); }
      }
      return cost;
    };
  }
  // the planning model for a brain (one step), and the same with the estimated unexplained push
  // added to every predicted velocity change (disturbance observer; port of cpuzoo.data.quad)
  function oneStep(brain) {
    return brain === "true" ? (s, u) => quadStep(s, u, 0) : Q.models[brain] ? (s, u) => Q.models[brain].predict(s, u) : null;
  }
  const observing = () => $("#quadObs").checked && sel.value !== "net";
  function withPush(f) {
    if (!f || !observing()) return f;
    const d = Q.dist.slice();
    return (s, u) => { const o = f(s, u); return [o[0], o[1], o[2], o[3] + d[0], o[4] + d[1], o[5] + d[2]]; };
  }
  function imagine(brain, plan) {
    const f = withPush(oneStep(brain)) || ((s, u) => quadStep(s, u, 0));
    const out = []; let x = Q.s;
    for (let t = 0; t < plan.length / 2; t++) { x = f(x, [plan[2 * t], plan[2 * t + 1]]); out.push([x[0], x[1]]); }
    return out;
  }

  const W = () => cv.width, H = () => cv.height, sc = () => cv.width / 4.4;
  const P = (p) => [W() / 2 + p[0] * sc(), H() - 18 - p[1] * sc()];
  function draw() {
    const css = getComputedStyle(document.body), ink = css.getPropertyValue("--ink"), mut = css.getPropertyValue("--muted"),
      acc = css.getPropertyValue("--accent"), line = css.getPropertyValue("--line"), warn = css.getPropertyValue("--warn");
    ctx.clearRect(0, 0, W(), H());
    // wind streaks
    ctx.strokeStyle = line; ctx.lineWidth = 2;
    if (Math.abs(Q.wind) > 0.05) for (const p of Q.streaks) {
      const [x, y] = P(p); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x - Q.wind * 9, y); ctx.stroke();
    }
    // ground
    ctx.fillStyle = mut; ctx.globalAlpha = 0.25; ctx.fillRect(0, H() - 18, W(), 18); ctx.globalAlpha = 1;
    // trail and imagined path
    ctx.strokeStyle = acc; ctx.globalAlpha = 0.35; ctx.lineWidth = 2; ctx.beginPath();
    Q.trail.forEach((p, k) => { const [x, y] = P(p); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
    ctx.globalAlpha = 0.8; ctx.setLineDash([2, 4]); ctx.beginPath();
    Q.imagined.forEach((p, k) => { const [x, y] = P(p); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    // target
    const [tx, ty] = P(Q.target);
    ctx.strokeStyle = warn; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(tx, ty, 0.15 * sc(), 0, 7); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(tx - 10, ty); ctx.lineTo(tx + 10, ty); ctx.moveTo(tx, ty - 10); ctx.lineTo(tx, ty + 10); ctx.stroke();
    // drone: body, rotors, thrust plumes
    const [cx, cy] = P(Q.s), th = Q.s[2], ux = Math.cos(th), uy = -Math.sin(th), nx = -Math.sin(th), ny = -Math.cos(th);
    const L = QD.L * sc() * 1.6;
    ctx.strokeStyle = ink; ctx.lineCap = "round"; ctx.lineWidth = 6;
    ctx.beginPath(); ctx.moveTo(cx - ux * L, cy - uy * L); ctx.lineTo(cx + ux * L, cy + uy * L); ctx.stroke();
    [[-1, Q.lastU[0]], [1, Q.lastU[1]]].forEach(([side, u]) => {
      const rx = cx + side * ux * L, ry = cy + side * uy * L, f = (1 + u) / 2;
      ctx.strokeStyle = warn; ctx.globalAlpha = 0.7; ctx.lineWidth = 4;
      ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(rx - nx * 22 * f, ry - ny * 22 * f); ctx.stroke(); ctx.globalAlpha = 1;
      ctx.strokeStyle = ink; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(rx - ux * 12 + nx * 6, ry - uy * 12 + ny * 6); ctx.lineTo(rx + ux * 12 + nx * 6, ry + uy * 12 + ny * 6); ctx.stroke();
    });
    ctx.fillStyle = acc; ctx.beginPath(); ctx.arc(cx, cy, 6, 0, 7); ctx.fill();
    if (observing() && Q.mode === "control") {       // the push it has inferred (wind it cannot see)
      const ax = Q.dist[0] / QD.DT, az = Q.dist[1] / QD.DT, k = 45;
      if (Math.hypot(ax, az) > 0.05) {
        ctx.strokeStyle = mut; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(cx, cy - 26);
        const ex = cx + ax * k, ey = cy - 26 - az * k; ctx.lineTo(ex, ey); ctx.stroke();
        const an = Math.atan2(ey - (cy - 26), ex - cx);
        ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(ex - 7 * Math.cos(an - 0.5), ey - 7 * Math.sin(an - 0.5));
        ctx.moveTo(ex, ey); ctx.lineTo(ex - 7 * Math.cos(an + 0.5), ey - 7 * Math.sin(an + 0.5)); ctx.stroke();
      }
    }
  }
  function stats() {
    const d = Math.hypot(Q.s[0] - Q.target[0], Q.s[1] - Q.target[1]);
    metaList($("#quadStats"), [["Data", `${Q.data.S.length} transitions`], ["Drone → target", `${(d * 100).toFixed(0)} cm`],
      ["Wind", `${Q.wind.toFixed(1)} m/s (the model never saw wind)`],
      ["Push it inferred", observing() ? `${(Q.dist[0] / QD.DT).toFixed(2)} m/s² sideways` : "–"], ["Targets held 1 s", `${Q.holds}`],
      ["Plan time", Q.mode === "control" ? `${Q.planMs.toFixed(0)} ms per step (real time: 50 ms)` : "–"]]);
  }
  function refresh() {
    $("#quadExplore").disabled = Q.mode === "explore";
    $("#quadGo").textContent = Q.mode === "control" ? "Stop" : "Fly";
    $("#quadGo").disabled = Q.mode === "explore" || !rolloutFor(sel.value);
  }
  const release = () => [(Math.random() - 0.5), 1.4 + Math.random() * 0.6, (Math.random() - 0.5) * 1.5,
    randn() * 0.8, randn() * 0.8, randn() * 2];

  let loopId = 0;
  async function run(mode) {
    const id = ++loopId; Q.mode = mode; refresh();
    const brain = sel.value;
    if (mode === "control") { Q.cem = brain === "net" ? new ArmCEM(20, 64, 3, 8) : new ArmCEM(20); Q.dist = [0, 0, 0]; }
    if (mode === "explore") { Q.s = release(); Q.trail = []; }
    let t = 0;
    while (id === loopId) {
      const t0 = performance.now();
      let u = [0, 0];
      if (mode === "explore") {
        Q.ou = Q.ou.map((v) => clampV(0.8 * v + 0.6 * randn(), 1)); u = Q.ou;
      } else {
        const r = await Q.cem.plan(Q.s, rolloutFor(brain)); u = r.u;
        Q.planMs = Q.planMs ? 0.9 * Q.planMs + 0.1 * (performance.now() - t0) : performance.now() - t0;
        Q.imagined = imagine(brain, r.plan);
      }
      if (id !== loopId) break;
      let s1 = quadStep(Q.s, u, mode === "explore" ? 0 : Q.wind);
      if (mode === "control" && observing()) {   // what the model expected vs what happened
        const p = oneStep(brain)(Q.s, u);
        for (let k = 0; k < 3; k++) Q.dist[k] = 0.8 * Q.dist[k] + 0.2 * clampV(s1[3 + k] - p[3 + k], 0.3);
      }
      if (mode === "explore") {        // record in still air; catch it when it leaves the room
        Q.data.S.push(Q.s); Q.data.U.push(u.slice()); Q.data.S1.push(s1);
        if (s1[1] < 0.1 || s1[1] > 3.1 || Math.abs(s1[0]) > 2.1) { s1 = release(); Q.trail = []; }
      } else if (s1[1] < 0) {          // touched the ground: sit on it
        s1 = [s1[0], 0, 0, 0, 0, 0]; if (!Q.crashed) { Q.crashes++; Q.crashed = true; status("Crashed into the ground. Click the sky to set a new target and fly again."); }
      } else if (Math.abs(s1[0]) > 2.2 || s1[1] > 3.3) {     // left the room: bring it back and stop
        Q.s = [0, 1.5, 0, 0, 0, 0]; Q.trail = []; stop();
        status("It flew out of the room: this model cannot predict where the thrust pushes it. Try another model.");
        break;
      }
      Q.s = s1; Q.lastU = u; t += QD.DT;
      Q.streaks.forEach((p) => { p[0] += Q.wind * QD.DT * 1.5; if (p[0] > 2.2) p[0] -= 4.4; if (p[0] < -2.2) p[0] += 4.4; });
      Q.trail.push([Q.s[0], Q.s[1]]); if (Q.trail.length > 80) Q.trail.shift();
      if (mode === "control") {
        const d = Math.hypot(Q.s[0] - Q.target[0], Q.s[1] - Q.target[1]);
        Q.holdT = d < 0.15 ? Q.holdT + QD.DT : 0;
        if (Q.holdT >= 1 && !Q.done) { Q.holds++; Q.done = true; if ($("#quadAuto").checked) setTimeout(newTarget, 300); }
      }
      draw(); stats();
      if (mode === "explore" && t >= +$("#quadSec").value) { stop(); learn(); break; }
      await new Promise((r) => setTimeout(r, Math.max(0, QD.DT * 1000 - (performance.now() - t0))));
    }
  }
  function stop() { loopId++; Q.mode = "idle"; Q.imagined = []; draw(); refresh(); }
  function learn() {
    const { S, U, S1 } = Q.data;
    const m = (Q.models.sindy = new PolyModel(3, QUAD_SYS).fit(S, U, S1, 0.01));
    Q.models.linear = new PolyModel(1, QUAD_SYS).fit(S, U, S1);
    ["sindy", "linear"].forEach((k) => (sel.querySelector(`[value="${k}"]`).disabled = false));
    if (sel.value === "true") sel.value = "sindy";
    $("#quadEq").textContent = m.equation(3);
    Q.s = [0, 1.5, 0, 0, 0, 0]; Q.trail = []; Q.crashed = false;
    status(`Learned from ${S.length} transitions in ${m.fitMs.toFixed(0)} ms (${m.kept} of ${m.nTerms} terms kept). ` +
      "Press “Fly”, click to move the target, then add wind or a gust.");
    refresh(); stats(); draw();
  }
  function newTarget() {
    Q.target = [-1.5 + 3 * Math.random(), 0.5 + 2 * Math.random()]; Q.done = false; Q.holdT = 0; draw();
  }
  function setTarget(e) {
    const rc = cv.getBoundingClientRect();
    const x = ((e.clientX - rc.left) / rc.width * W() - W() / 2) / sc(), z = (H() - 18 - (e.clientY - rc.top) / rc.height * H()) / sc();
    Q.target = [clampV(x, 1.9), Math.max(0.3, Math.min(2.9, z))]; Q.done = false; Q.holdT = 0; Q.crashed = false;
    if (Q.s[1] <= 0) Q.s = [Q.s[0], 0.01, 0, 0, 0, 0];
    draw(); stats();
  }
  let dragging = false;
  cv.addEventListener("pointerdown", (e) => { dragging = true; cv.setPointerCapture(e.pointerId); setTarget(e); });
  cv.addEventListener("pointermove", (e) => { if (dragging) setTarget(e); });
  cv.addEventListener("pointerup", () => (dragging = false));
  $("#quadExplore").addEventListener("click", () => { stop(); Q.data = { S: [], U: [], S1: [] }; Q.ou = [0, 0];
    status("Tumbling: random thrusts on both rotors in still air, recording what happens (caught whenever it leaves the room)…"); run("explore"); });
  $("#quadGo").addEventListener("click", () => (Q.mode === "control" ? stop() : (Q.crashed = false, run("control"))));
  $("#quadGust").addEventListener("click", () => { Q.s = [Q.s[0], Q.s[1], Q.s[2], Q.s[3] + (Math.random() < 0.5 ? -2 : 2), Q.s[4], Q.s[5] + randn() * 3]; Q.done = false; Q.holdT = 0; });
  $("#quadNew").addEventListener("click", newTarget);
  $("#quadWind").addEventListener("input", (e) => { Q.wind = +e.target.value; $("#quadWindOut").textContent = `${Q.wind.toFixed(1)} m/s`; stats(); draw(); });
  $("#quadSec").addEventListener("input", (e) => ($("#quadSecOut").textContent = e.target.value + " s"));
  sel.addEventListener("change", () => { const was = Q.mode === "control"; stop(); refresh(); if (was) run("control"); });
  Q.stop = stop;
  draw(); stats(); refresh();
  status("Step 1: let the drone tumble for a few seconds to collect data (or press Fly with the true physics).");
}
function stopQuad() { if (quad && quad.stop) quad.stop(); }
