"""Experiment 14, part B: the classical tracker as a pure function and the planner without learned policies."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for d in ("experiments/07_benchmark", "experiments/10_rollout", "experiments/14_foundations"):
    sys.path.insert(0, str(ROOT / d))

from headland_rl.config import build_env, load_config  # noqa: E402


@pytest.fixture(scope="module")
def env():
    cfg = load_config(str(ROOT / "configs/train_F_pert.yaml"))
    cfg = {k: v for k, v in cfg.items() if k not in ("history_len", "adaptation")}
    cfg["unmodeled_level"] = 0.0
    return build_env(cfg, 0)


def test_tracker_command_matches_classical(env):
    """PathTrackerPolicy and the pure function give the same command at every step of an episode."""
    import classical

    pol = classical.make_policy(env, vehicle="real")
    obs, _ = env.reset(seed=11, options={"scenario": 5})
    base = env.unwrapped
    for _ in range(400):
        segs, k, idx = pol.segs, pol.k, pol.idx
        meas = base.measured_state()
        a = pol(obs)
        if segs is pol.segs and segs and k < len(segs) and pol.n_replans == 0:
            v, d, k2, i2, ev = classical.tracker_command(meas, segs, k, idx, pol._model(), **classical.TRACKER_PARAMS)
            assert (k2, i2) == (pol.k, pol.idx)
            if ev != "deviation":
                assert np.allclose(pol._normalize(v, d), a)
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break


def test_policy_free_planner_completes_simple_scenario(env):
    import no_policies

    pol = no_policies.make_policy(env, "hypotheses=2:particles=128")
    obs, _ = env.reset(seed=3, options={"scenario": 5})
    info = {}
    for _ in range(env.unwrapped.max_steps):
        obs, _, term, trunc, info = env.step(pol(obs))
        if term or trunc:
            break
    assert pol.extra["candidatas"] >= 1 and pol.extra["plans"] >= 1
    assert not info["collided"]
    assert info["success"]
