"""Oblique row end (17 Nov 2026): the rows end staggered along a straight line that is not perpendicular to
them, as in a triangular or trapezoidal plot."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

from simulator import COLLISION, SUCCESS, ALIVE, BatchSim  # noqa: E402

from headland_rl.classical.hybrid_astar import plan  # noqa: E402
from headland_rl.envs.geometry import check_footprint_collision, footprint_min_row_distance, goal_pose  # noqa: E402
from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402
from headland_rl.envs.wrappers import NormalizedActions  # noqa: E402


def _p(angle: float, **kw) -> EpisodeParams:
    return EpisodeParams(vehicle=VehicleParams(), crop=CropParams(end_angle_deg=angle, **kw))


def _collides(p: EpisodeParams, x: float, y: float) -> str:
    return check_footprint_collision(0.0, 0.0, 0.0, p, np.array([[x, y]]))[1]


def test_oblique_row_end_geometry():
    p = _p(20.0)  # 2.5 m lanes, 0.5 m rows, 6 m headland (+1 m margin)
    t = math.tan(math.radians(20.0))
    assert goal_pose(p) == pytest.approx([2.5, 2.5 * t, -math.pi / 2])  # the target lane starts further forward
    # the row between the start and target lanes (centre at x = 1.25) ends at y = 1.25 t = 0.455
    assert _collides(p, 1.25, 0.40) == "vine_row" and _collides(p, 1.25, 0.50) == ""
    # the one on the other side (centre at x = -1.25) ends further back, at y = -0.455
    assert _collides(p, -1.25, -0.40) == "" and _collides(p, -1.25, -0.50) == "vine_row"
    # inside a lane there is no row, at any height
    assert _collides(p, 0.0, -2.0) == "" and _collides(p, 2.5, -2.0) == ""
    # the headland edge is parallel to the row end, 7 m away perpendicularly
    above = 7.0 / math.cos(math.radians(20.0))
    assert _collides(p, 0.0, above - 0.01) == "" and _collides(p, 0.0, above + 0.01) == "out_of_bounds_top"
    assert _collides(p, 2.5, 2.5 * t + above - 0.01) == "" and _collides(p, 2.5, 2.5 * t + above + 0.01) == "out_of_bounds_top"
    # clearance to the rows only counts where there is a row alongside
    assert footprint_min_row_distance(0.0, 0.0, 0.0, p, np.array([[0.9, -1.0]])) == pytest.approx(0.1)
    assert footprint_min_row_distance(0.0, 0.0, 0.0, p, np.array([[0.9, 0.44]])) == pytest.approx(0.1)
    assert footprint_min_row_distance(0.0, 0.0, 0.0, p, np.array([[0.9, 0.47]])) == math.inf


def test_zero_angle_is_legacy_simulator():
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-3, 6, 4000), rng.uniform(-6, 8, 4000)])
    a, b = _p(0.0), EpisodeParams(vehicle=VehicleParams(), crop=CropParams())
    for q in pts:
        assert _collides(a, *q) == _collides(b, *q)
    assert np.array_equal(goal_pose(a), goal_pose(b))


def _actions(rng, n):
    a = np.repeat(rng.uniform(-1, 1, (n // 15 + 1, 2)), 15, axis=0)[:n]
    return np.clip(a + rng.normal(0, 0.1, a.shape), -1, 1)


@pytest.mark.parametrize("angle", [-25.0, -10.0, 15.0, 30.0])
@pytest.mark.parametrize("seed", range(3))
def test_batch_sim_reproduces_env_with_oblique_end(angle, seed):
    """The planner's internal simulator matches the environment also with the oblique row end."""
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500,
                                            fixed_crop=CropParams(end_angle_deg=angle)))
    base = env.unwrapped
    env.reset(seed=seed)
    assert base.params.crop.end_angle_deg == angle
    rng = np.random.default_rng(seed)
    for a in _actions(rng, 7):
        env.step(a)
    sim = BatchSim(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                  (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.load(3, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches)
    base._min_row_dist = math.inf
    reasons = {"": 0, "out_of_bounds_top": 1, "out_of_bounds_bottom": 2, "out_of_bounds_side": 3, "vine_row": 4}
    for a in _actions(rng, 400):
        assert np.allclose(sim.obs()[0], base._get_obs()[:12], atol=1e-5)
        _, _, term, trunc, info = env.step(a)
        sim.step(np.tile(a, (3, 1)))
        st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
        assert np.allclose(st, base._state, atol=1e-9)
        if np.isfinite(info["min_row_dist"]):
            assert math.isclose(sim.row[0], info["min_row_dist"], abs_tol=1e-9)
        ended = sim.status[0]
        assert (ended == SUCCESS) == bool(info["success"]) and (ended == COLLISION) == bool(info["collided"])
        if info["collided"]:
            assert sim.reason[0] == reasons[info["collision_reason"]]
        if term or trunc:
            assert ended != ALIVE
            break


@pytest.mark.parametrize("angle", [-15.0, 15.0])
def test_classical_planner_and_lane_following_with_oblique_end(angle):
    p = _p(angle, headland_width=9.0)
    poses, _ = plan(p, max_exp=80_000, max_segments=5)
    assert poses is not None
    g = goal_pose(p)
    assert math.hypot(poses[-1][0] - g[0], poses[-1][1] - g[1]) < 0.25  # reaches the shifted entrance
    assert all(not check_footprint_collision(*q, p)[0] for q in poses[::5])
    env = HeadlandTurnEnv(dt=0.1)
    env.reset(seed=0, options={"params": p, "start": [g[0], g[1] + 0.2, g[2]]})
    r = env.continue_into_lane(3.0)
    assert r["ok"] and r["advance"] >= 3.0
