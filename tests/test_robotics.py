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
