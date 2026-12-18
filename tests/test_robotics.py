import math

import torch

from cpuzoo.data.lidar import World, collides, distance_field, lidar, random_maps, run_policy
from cpuzoo.data.robotics import cartpole_step
from cpuzoo.registry import build_model, get_task


def test_cartpole_hanging_is_an_equilibrium():
    s = torch.tensor([[0.0, 0.0, math.pi, 0.0]])
    for _ in range(40):
        s = cartpole_step(s, torch.zeros(1))
    assert abs(s[0, 0]) < 1e-4 and abs(abs(s[0, 2]) - math.pi) < 1e-4


def test_sindy_recovers_dynamics_and_stays_finite():
    t = get_task("cartpole", n_train=40, n_val=20, n_episodes=2).setup()
    m = build_model("dyn_sindy", t)
    m.fit(t, {}, 1.0)
    s, u, s1 = t.transitions()
    err = (m(s, u) - s1).abs().mean()
    assert err < 0.02
    x = torch.full((4, 4), 50.0)                  # far outside the data: must not blow up
    for _ in range(30):
        x = m(x, torch.ones(4))
    assert torch.isfinite(x).all()


def test_lidar_ranges_and_expert():
    g = torch.Generator().manual_seed(0)
    occ = random_maps(4, g)
    assert occ[:, 0].all() and occ[:, :, -1].all()                # closed room
    D = distance_field(occ, torch.tensor([[5, 5]] * 4))
    assert (D[occ] == float("inf")).all()
    w = World(32, g)
    r = lidar(w.occ, w.pos, w.heading)
    assert r.shape == (32, 32) and (r > 0).all() and (r <= 4.0).all()
    assert not collides(w.occ, w.pos).any()                      # starts are free
    res = run_policy(lambda o, s: (w.expert(), None), w, max_steps=200)
    assert res["success"] > 0.8


def test_nav_policies_step_and_sequence_agree():
    t = get_task("lidar_nav", n_train=8, steps=20, n_eval=4).setup()
    obs = t.Ov[:2, :5]
    for name in ("bc_mlp", "bc_cnn", "bc_gru"):
        m = build_model(name, t).eval()
        seq, _ = m.seq(obs)
        state, outs = None, []
        for k in range(obs.shape[1]):
            lg, state = m.step(obs[:, k], state)
            outs.append(lg)
        assert torch.allclose(seq, torch.stack(outs, 1), atol=1e-5)


def test_arm_true_physics_reaches_and_models_run():
    from cpuzoo.data.arm import arm_step, run_reach

    assert run_reach(arm_step, n_episodes=4, seed=0)["reach_success"] > 0.7
    t = get_task("arm_reach", n_train=20, n_val=8, n_episodes=2).setup()
    for name in ("dyn_sindy", "dyn_mlp"):
        m = build_model(name, t)
        if hasattr(m, "fit"):
            m.fit(t, {}, 1.0)
        s, u, _ = t.transitions()
        assert m(s[:5], u[:5]).shape == (5, 4)


def test_safety_filter_uses_only_the_scan_and_prevents_crashes():
    from cpuzoo.data.lidar import shield
    from cpuzoo.models.navigation import GoalGreedy

    g = GoalGreedy({})
    rates = {}
    for filt in (False, True):
        w = World(64, torch.Generator().manual_seed(5))
        act = (lambda o, s: (shield(o, g.step(o)[0])[0], s)) if filt else (lambda o, s: (g.step(o)[0].argmax(-1), s))
        rates[filt] = run_policy(act, w, max_steps=120)
    assert rates[True]["crash"] < 0.5 * rates[False]["crash"]
    assert rates[True]["success"] > rates[False]["success"]


def test_implicit_sindy_captures_the_arms_mass_matrix():
    """Mass matrix on the input side: much better one-step fit than plain SINDy on the arm,
    and the explicit solve matches the implicit equations it was fitted to."""
    t = get_task("arm_reach", n_train=10, n_val=20, n_episodes=2).setup()
    s, u, s1 = t.transitions()
    sv, uv, s1v = t.Sv[:, :-1].reshape(-1, 4), t.Uv.reshape(-1, 2), t.Sv[:, 1:].reshape(-1, 4)
    err = {}
    for name in ("dyn_sindy", "dyn_sindy_implicit"):
        m = build_model(name, t)
        m.fit(t, {}, 1.0)
        err[name] = float((((m.sys.delta(sv, m(sv, uv)) - m.sys.delta(sv, s1v)) / t.stats["out_std"]) ** 2).mean())
    assert not m.fallback
    assert err["dyn_sindy_implicit"] < 0.5 * err["dyn_sindy"]
    # the solved velocity change satisfies (I - A - c B) dv = Theta xi
    f_n = (m.sys.features(s[:50], u[:50]) - m.in_mean) / m.in_std
    d = m.predict_delta_n(f_n)
    rhs = m.lib(f_n) @ m.coef
    dv, c = d[:, m.vel], f_n[:, m.mult]
    implied = rhs[:, m.vel] + dv @ m.A[:, m.vel] + (c[:, None] * dv) @ m.B[:, m.vel]
    assert torch.allclose(implied, dv, atol=1e-4)


def test_quad_hover_true_physics_and_sindy_beats_linear():
    from cpuzoo.data.quad import quad_step, run_hover

    assert run_hover(quad_step, n_episodes=4, steps=60, seed=0)["crash_rate"] == 0.0
    t = get_task("quad_hover", n_train=10, n_val=20, n_episodes=2).setup()
    s, u, s1 = t.Sv[:, :-1].reshape(-1, 6), t.Uv.reshape(-1, 2), t.Sv[:, 1:].reshape(-1, 6)
    err = {}
    for name in ("dyn_linear", "dyn_sindy", "dyn_sindy_implicit"):
        m = build_model(name, t)
        m.fit(t, {}, 1.0)
        err[name] = float((((m.sys.delta(s, m(s, u)) - m.sys.delta(s, s1)) / t.stats["out_std"]) ** 2).mean())
    assert err["dyn_sindy"] < 0.05 * err["dyn_linear"]
    assert abs(err["dyn_sindy_implicit"] - err["dyn_sindy"]) < 1e-6      # no mass-matrix coupling: same model


def test_robotics_summary_charts_render(tmp_path):
    from cpuzoo.robotics_summary import write_robotics_summary

    a, b = write_robotics_summary("results/raw", tmp_path)
    for p in (a, b):
        svg = p.read_text()
        assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>") and "%" in svg


def test_arm_pull_hurts_and_disturbance_observer_recovers():
    from cpuzoo.data.arm import arm_step, run_reach

    s, u = torch.tensor([[0.3, 1.2, 0.0, 0.0]]), torch.tensor([[0.2, -0.1]])
    assert torch.allclose(arm_step(s, u), arm_step(s, u, torch.zeros(1, 2)))
    assert not torch.allclose(arm_step(s, u), arm_step(s, u, torch.tensor([[1.0, 0.0]])))
    kw = dict(n_episodes=16, seed=1234, pull=1.0)
    plain, obs = run_reach(arm_step, **kw)["reach_success"], run_reach(arm_step, observer=True, **kw)["reach_success"]
    assert obs > plain and obs >= 0.9


def test_shield_lookahead_avoids_dead_ends():
    from cpuzoo.data.lidar import shield
    from cpuzoo.models.navigation import GoalGreedy

    g = GoalGreedy(None)
    res = {}
    for depth in (1, 3):
        w = World(60, torch.Generator().manual_seed(77_000))
        res[depth] = run_policy(lambda o, s: (shield(o, g.seq(o)[0], depth=depth)[0], s), w, max_steps=200)
    assert res[3]["crash"] < res[1]["crash"] and res[3]["success"] > res[1]["success"]


def test_trap_maps_are_walled_harder_rooms():
    from cpuzoo.data.lidar import random_maps, trap_maps

    t = trap_maps(50, torch.Generator().manual_seed(0))
    assert t[:, 0].all() and t[:, -1].all() and t[:, :, 0].all() and t[:, :, -1].all()
    assert t.float().mean() > random_maps(50, torch.Generator().manual_seed(0)).float().mean()
    w = World(20, torch.Generator().manual_seed(1), style="traps")
    assert torch.isfinite(w.D[torch.arange(20), w.start_cell[:, 0], w.start_cell[:, 1]]).all()   # goal reachable


def test_map_planner_maps_from_scans_and_reaches_goals():
    from cpuzoo.data.lidar import mark_hits

    w = World(30, torch.Generator().manual_seed(5), style="traps")
    b = torch.zeros_like(w.occ)
    mark_hits(b, w.obs(), w.pos, w.heading)
    assert b.any() and not (b & ~w.occ).any()          # it only ever marks real walls
    t = get_task("lidar_nav_traps", seed=0, n_train=20, n_eval=30).setup()
    m = build_model("map_planner", t)
    m.fit(t, {}, 1)
    r = t.evaluate(m, {})
    assert r["nav_success"] >= 0.8 and r["ms_per_decision"] < 50


def test_line_frames_labels_and_models():
    from cpuzoo.data.lines import H, W, ROWS, generate
    from cpuzoo.tasks.line_follow import line_metrics

    img, x, vis = generate(64, torch.Generator().manual_seed(3))
    assert img.shape == (64, 1, H, W) and 0 <= img.min() and img.max() <= 1
    assert x.shape == vis.shape == (64, len(ROWS))
    assert (x.abs() <= 1).all() and 0.5 < vis[:, 0].mean() <= 1        # the near row usually has the line
    assert (x[vis == 0] == 0).all()
    perfect = torch.cat([vis * 20 - 10, x], 1)
    assert line_metrics(perfect, x, vis)["line_hit"] == 1.0
    t = get_task("line_follow", seed=0, n_train=256, n_test=64)
    t.X, t.x, t.v = ((img * 255).round().to(torch.uint8), x, vis)
    t.Xt, t.xt, t.vt = t.X, t.x, t.v
    for name in ("line_classic", "line_mlp", "line_cnn_s"):
        m = build_model(name, t)
        out = m(img)
        assert out.shape == (64, 6) and (out[:, 3:].abs() <= 1.06).all()


def test_line_track_closed_loop():
    from cpuzoo.data import linetrack as T
    from cpuzoo.models.line import LineClassic

    g = torch.Generator().manual_seed(0)
    curves, polar = T.track_curves(2, g)
    maps = T.floors(2, g, polar)
    assert maps.shape == (2, T.M, T.M)
    pos = curves[:, 0]
    d = curves[:, 1] - curves[:, 0]
    img = T.render(maps, pos, torch.atan2(d[:, 1], d[:, 0]), g)
    assert img.shape == (2, 1, 60, 80)
    # at the start the tape runs up the middle of the bottom row
    assert ((img[:, 0, -3:, 35:50].mean((1, 2)) - img[:, 0, -3:, :10].mean((1, 2))).abs() > 0.1).all()
    m = LineClassic()
    m.k.fill_(1.25)
    r = T.drive(m, n_tracks=3, seed=1, seconds=3.0)
    assert 0 < r["lap_progress"] <= 1


def test_hard_tracks_have_tight_bends_and_gaps():
    from cpuzoo.data import linetrack as T

    g = torch.Generator().manual_seed(2)
    curves, polar = T.track_curves(8, g, hard=True)
    r = T.min_radius(curves)
    assert (r >= 0.095).all() and (r < 0.3).any()
    gaps = polar[4]
    assert gaps.shape == (8, 3, 2)
    out = torch.tensor([[-5.0, -5.0, 5.0, 0.0, 0.0, 0.4]])        # only the far row sees the line
    assert not T.steering(out)[1].any()
    st, seen = T.steering(out, use_far=True)
    assert seen.all() and st.item() > 0


def test_photometric_randomization_and_transfer_scores():
    from cpuzoo.tasks.line_drive import photometric, transfer_scores

    g = torch.Generator().manual_seed(0)
    x = torch.rand(4, 3, 1, 60, 80)
    y = photometric(x, g)
    assert y.shape == x.shape and 0 <= y.min() and y.max() <= 1 and not torch.allclose(x, y)
    pos = torch.tensor([[0.5, 0.6, 0.7], [-0.4, -0.5, -0.6]])
    vis = torch.ones(2, 3)
    r = transfer_scores(torch.tensor([0.3, -0.2]), pos, vis)
    assert r["transfer_turn"] == 1.0
    assert transfer_scores(torch.tensor([-0.3, 0.2]), pos, vis)["transfer_turn"] == 0.0
