"""Experiment 32: training the world model without the Hybrid A* guide path (reward and starts)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/21_latent"))

from headland_rl.config import build_env, load_config
from headland_rl.envs.geometry import check_footprint_collision, pose_errors

LIB = ROOT / "data/libraries/joint_v1.npz"
needs_lib = pytest.mark.skipif(not LIB.exists(), reason="scenario library missing")


def _env(config="train_lat_mj_c6e", **extra):
    cfg = load_config(str(ROOT / f"configs/{config}.yaml"))
    cfg["scenario_library"] = str(LIB)
    return build_env(cfg, physics="bicycle", seed=0, **extra)


@needs_lib
def test_reward_ignores_guide_path():
    a, b = _env(), _env(w_progress=0.0)
    assert a.unwrapped.w_ref_progress == 0.0 and a.unwrapped.w_progress == 3.0
    a.reset(seed=3)
    b.reset(seed=3)
    assert a.unwrapped._scenario_idx == b.unwrapped._scenario_idx
    d = a.unwrapped._prev_dpos
    for _ in range(30):
        command = np.array([1.0, 0.3], dtype=np.float32)
        _, ra, ta, _, ia = a.step(command)
        _, rb, tb, _, ib = b.step(command)
        # the only thing the new reward adds is 3 x how much closer it got to the goal in a straight line
        assert np.isclose(ra - rb, 3.0 * (d - ia["dpos"]), atol=1e-9)
        assert ia["ref_idx"] == 0  # the guide path is not even looked at
        d = ia["dpos"]
        if ta or tb:
            break
    # the usual config still rewards the guide path
    c = _env("train_lat_mj_c6").unwrapped
    assert c.w_ref_progress == 3.0 and c.w_progress == 0.0


@needs_lib
def test_starts_by_random_driving_from_goal():
    from train_latent import RepeatAction, start_from_goal

    env = RepeatAction(_env(), 5)
    b = env.unwrapped
    b.set_curriculum(1.0, 1.0)
    b._frontier_p = 1.0  # as in the driver with --starts meta: the guide path does not choose the start
    rng = np.random.default_rng(0)
    dist, n_none = [], 0
    for _ in range(80):
        found = start_from_goal(env, rng)
        if found is None:
            n_none += 1
            continue
        i, pose = found
        env.reset(options={"scenario": i, "start": pose})
        assert b._scenario_idx == i and np.allclose(b._state[:3], pose) and b._state[3] == 0.0
        assert not check_footprint_collision(*pose, b.params)[0]  # it does not start already in collision
        d = pose_errors(pose, b._goal)[0]
        assert d >= 0.5
        dist.append(d)
        # the episode can be driven normally
        _, r, term, trunc, info = env.step(np.array([0.5, 0.0], dtype=np.float32))
        assert np.isfinite(r)
    assert len(dist) >= 30 and max(dist) > 2.0 and len({round(x, 3) for x in dist}) > 20
    # the other half of the episodes still start from the library start pose
    env.reset()
    assert np.allclose(b._state[:3], b._library.get(b._scenario_idx)[1]) and b._at_frontier
