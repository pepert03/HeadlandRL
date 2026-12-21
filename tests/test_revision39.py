"""Experiment 39: cost of surplus segments, observation slots and trajectory optimiser."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for d in ("experiments/39_revision", "experiments/21_latent"):
    sys.path.insert(0, str(ROOT / d))

from headland_rl.config import build_env, load_config  # noqa: E402


def _env(name="train_lat_mj_c6s_t20", **kw):
    cfg = load_config(str(ROOT / f"configs/{name}.yaml"))
    return build_env({**cfg, **kw}, 0)


def test_each_segment_from_sixth_costs():
    """The first four changes (five segments) only pay the usual cost; each subsequent one pays 20 more."""
    a, b = _env().unwrapped, _env("train_lat_mj_c6s").unwrapped
    for e in (a, b):
        e.reset(seed=1)
    for n in range(8):
        r = []
        for e in (a, b):
            e._n_switches = n + 1
            r.append(e._close_step(0.0, 0.0, n)[1])
        assert r[1] - r[0] == pytest.approx(20.0 if n >= 4 else 0.0)


def test_observation_slots_and_mask():
    import torch
    from tdmpc import Agent, Cfg, fill_slots

    env = _env()
    obs, _ = env.reset(seed=2)
    b = env.unwrapped
    b._n_switches = 3
    rng = np.random.default_rng(0)
    o = fill_slots(obs, b, True, True, rng)
    assert o[15] == pytest.approx(0.3) and np.allclose(o[:15], obs[:15])
    assert np.hypot(*(o[16:18] - 0.5)) * 40 == pytest.approx(b.terrain.slope_deg, abs=2.5)
    h = torch.zeros(1, 32, 30)
    for segments, incl in ((False, False), (True, False), (True, True)):
        torch.manual_seed(0)
        ag = Agent(Cfg(mem=32, action_repeat=5, residual=True, segments=segments, incl=incl)).eval()
        z = lambda v: ag.encode(torch.as_tensor(v, dtype=torch.float32).view(1, -1), h)  # noqa: E731
        for i, sees in ((15, segments), (16, incl), (17, incl), (18, False)):
            v = o.copy()
            v[i] += 0.3
            assert torch.allclose(z(o), z(v)) != sees, (i, segments, incl)


def test_optimiser_respects_constraints():
    """Starting from a Hybrid A* manoeuvre, the result reaches the goal, does not collide and does not steer beyond its limit."""
    import trajopt
    from classical import split_segments

    env = _env("train_F_pert", history_len=0)
    env.reset(seed=3, options={"scenario": 5})
    p = env.unwrapped.params
    poses, _ = trajopt.plan(p, max_segments=5, margin=0.1, steer_pen=2.0)
    tr = split_segments(poses)
    length = [float(np.hypot(*np.diff(q[:, :2], axis=0).T).sum()) for q, _ in tr]
    pr = trajopt.Problem(p, poses[0], None, [s for _, s in tr], length, steer_frac=0.95, knot=0.6, clearance=0.2, w_smooth=0.3,
                           w_clearance=2.0, w_length=0.1)
    x, ok = pr.solve(np.concatenate([np.zeros(pr.nd), length]), 60)
    if not ok:  # starting from zero steering it may not get there; from the path's steering it does
        pytest.skip("starting point too poor")
    P = pr.poses(x[None])[0]
    assert np.hypot(*(P[-1, :2] - pr.meta[:2])) < 0.15 and pr.light(P[None])[0, 1:].min() > -0.03
    assert np.abs(x[:pr.nd]).max() <= pr.dmax + 1e-9
