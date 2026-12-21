"""Experiment 13: training with the oblique row end (angle drawn for each scenario)."""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from headland_rl.envs.geometry import goal_pose  # noqa: E402
from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.params import CropParams, DomainRanges, EpisodeParams, VehicleParams  # noqa: E402
from headland_rl.envs.randomization import sample_episode_params  # noqa: E402


def test_without_angle_range_sampling_is_unchanged():
    """With the default range (0, 0) exactly the same draws are made as before experiment 13."""
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    r = DomainRanges()
    for _ in range(50):
        p = sample_episode_params("joint", a, VehicleParams(), CropParams(), r)
        q = sample_episode_params("joint", b, VehicleParams(), CropParams(), r)
        assert p == q and p.crop.end_angle_deg == 0.0


def test_with_angle_range_angle_is_drawn_and_rest_unchanged():
    r0, r1 = DomainRanges(), replace(DomainRanges(), end_angle_deg=(-35.0, 35.0))
    a, b = np.random.default_rng(7), np.random.default_rng(7)
    angles = []
    for _ in range(300):
        p = sample_episode_params("joint", a, VehicleParams(), CropParams(), r0)
        q = sample_episode_params("joint", b, VehicleParams(), CropParams(), r1)
        angles.append(q.crop.end_angle_deg)
        # the angle is drawn last among the crop parameters: the vineyard is the same, only the angle changes
        assert q.crop.row_spacing == p.crop.row_spacing and q.crop.n_lanes == p.crop.n_lanes
        assert q.crop.headland_width == p.crop.headland_width
        a.uniform()  # keeps the two generators aligned (b used one extra number for the angle)
    angles = np.array(angles)
    assert angles.min() >= -35 and angles.max() <= 35 and angles.min() < -25 and angles.max() > 25
    assert abs(angles.mean()) < 5


def test_observation_encodes_angle_in_goal_and_keeps_size():
    """The policy infers the angle from the target position; the privileged vector still has 7 entries."""
    env = HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1)
    for angle in (0.0, 20.0, -30.0):
        p = EpisodeParams(vehicle=VehicleParams(), crop=CropParams(n_lanes=2, end_angle_deg=angle))
        obs, _ = env.reset(seed=0, options={"params": p, "start": [0.0, 0.0, math.pi / 2]})
        assert obs.shape == (12 + 7,)
        g = goal_pose(p)
        assert math.isclose(obs[0] + obs[6], g[0], abs_tol=1e-5) and math.isclose(obs[1] + obs[7], g[1], abs_tol=1e-5)
        assert math.isclose(obs[7], 5.0 * math.tan(math.radians(angle)), abs_tol=1e-5)
