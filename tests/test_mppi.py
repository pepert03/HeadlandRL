"""Experiment 38: Hybrid A* + MPPI baseline."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/38_mppi"))

from headland_rl.config import build_env, load_config  # noqa: E402


def test_path_advances_through_segments():
    """A copy that follows the path point by point moves on to the next segment and ends with no path left ahead."""
    from mppi import PathArrays

    x = np.arange(0, 3.01, 0.1)
    outward = np.stack([x, 0 * x, 0 * x], 1)
    paths = PathArrays([(outward, 1), (outward[::-1], -1)])
    assert paths.rest[0, 0] == pytest.approx(6.0) and paths.rest[1, 0] == pytest.approx(3.0)
    k, i, leftovers = np.array([0]), np.array([0]), []
    for q in np.concatenate([outward, outward[::-1]]):
        k, i, d, dth, r = paths.track(k, i, *(np.array([v]) for v in q))
        leftovers.append(r[0])
    assert k[0] == 1 and leftovers[-1] < 0.15
    assert all(b <= a + 1e-9 for a, b in zip(leftovers, leftovers[1:]))


def test_mppi_completes_simple_scenario():
    import mppi

    cfg = load_config(str(ROOT / "configs/train_F_pert.yaml"))
    cfg = {k: v for k, v in cfg.items() if k not in ("history_len", "adaptation")}
    cfg["unmodeled_level"] = 0.0
    env = build_env(cfg, 0)
    pol = mppi.make_policy(env, "samples=64:hypotheses=2:particles=128")
    obs, _ = env.reset(seed=3, options={"scenario": 5})
    info = {}
    for _ in range(env.unwrapped.max_steps):
        obs, _, term, trunc, info = env.step(pol(obs))
        if term or trunc:
            break
    assert info["success"] and not info["collided"]


@pytest.mark.parametrize("margin_m", [0.0, 0.2])
def test_batched_astar_gives_same_path(margin_m):
    import json

    import astar_batched

    from headland_rl.classical import hybrid_astar
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams

    S = json.loads((ROOT / "data/eval/dev_set_v2.json").read_text(encoding="utf-8"))["scenarios"]
    for s in S[::40]:
        p = EpisodeParams(vehicle=VehicleParams(**s["params"]["vehicle"]), crop=CropParams(**s["params"]["crop"]))
        kw = dict(start=np.array(s["start"], float), max_exp=400, max_segments=5, margin=margin_m, steer_pen=2.0)
        (a, na), (b, nb) = hybrid_astar.plan(p, **kw), astar_batched.plan(p, **kw)
        assert na == nb and (a is None) == (b is None) and (a is None or np.array_equal(a, b))
