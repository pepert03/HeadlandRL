"""Experiment 20 tests: the vehicle in MuJoCo and how it fits into the environment."""
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from headland_rl.envs.mujoco_physics import MuJoCoPhysics, Terrain, sample_terrain  # noqa: E402
from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.params import VehicleParams  # noqa: E402


def test_straight_turn_and_slope():
    """On a straight it reaches the requested speed without drifting; in a steady turn the radius is close to the
    bicycle one (slightly larger: the wheels slip); stopped on a slope it does not move."""
    v = VehicleParams()
    f = MuJoCoPhysics(v, Terrain(), 0.1)
    f.reset(np.array([1.0, 2.0, 0.0, 0.0, 0.0]))
    for _ in range(60):
        s = f.move(0.83, 0.0, v.tau_v, v.tau_delta)
    assert abs(s[3] - 0.83) < 0.02 and abs(s[1] - 2.0) < 0.01 and 4.0 < s[0] - 1.0 < 5.0
    assert abs(f.true_speed() - s[3]) < 0.02
    d = math.radians(25.0)
    traj = np.array([f.move(0.83, d, v.tau_v, v.tau_delta) for _ in range(200)])[100:]
    w = (np.unwrap(traj[:, 2])[-1] - np.unwrap(traj[:, 2])[0]) / (0.1 * (len(traj) - 1))
    radius = np.hypot(np.diff(traj[:, 0]), np.diff(traj[:, 1])).mean() / 0.1 / w
    assert v.L / math.tan(d) * 0.97 < radius < v.L / math.tan(d) * 1.12
    assert abs(math.degrees(traj[-1, 4]) - 25.0) < 2.0

    f = MuJoCoPhysics(v, Terrain(mu=0.5, slope_deg=8.0, dir_deg=90.0), 0.1)
    f.reset(np.array([0.0, 0.0, 0.3, 0.0, 0.0]))
    for _ in range(50):
        s = f.move(0.0, 0.0, v.tau_v, v.tau_delta)
    assert np.hypot(s[0], s[1]) < 0.01 and abs(s[2] - 0.3) < 0.01


def test_initial_state_respected_and_steering_is_ackermann():
    v = VehicleParams()
    f = MuJoCoPhysics(v, Terrain(), 0.1)
    s0 = np.array([3.0, -1.0, 2.0, 0.0, 0.3])
    f.reset(s0)
    assert np.allclose(f.state(), s0, atol=1e-6)
    dl, dr = f._ackermann(0.3)
    assert dl > 0.3 > dr > 0  # turning left, the left (inner) wheel steers more


def test_terrain_by_level():
    rng = np.random.default_rng(0)
    assert sample_terrain(rng, 0.0) == Terrain()
    t1 = [sample_terrain(rng, 1.0) for _ in range(200)]
    t2 = [sample_terrain(rng, 2.0) for _ in range(200)]
    assert all(0.5 <= t.mu <= 0.9 and 0.0 <= t.slope_deg <= 6.0 for t in t1)
    assert all(0.3 <= t.mu <= 0.6 and 4.0 <= t.slope_deg <= 10.0 for t in t2)


def test_mujoco_env_close_to_bicycle_on_firm_ground():
    """The same episode with the same commands: on firm ground the alternative physics ends up close to the bicycle
    model (decimetres, not metres), the terrain comes from the seed and the gear change works the same."""
    a = HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500)
    b = HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500, physics="mujoco")
    c = HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500, physics="mujoco", terrain_level=1.0)
    for e in (a, b, c):
        _, info = e.reset(seed=11)
    assert "terrain" not in a.reset(seed=11)[1] and b.terrain == Terrain() and c.terrain.mu < 1.0
    t1 = c.terrain
    c.reset(seed=11)
    assert c.terrain == t1  # same episode, same terrain
    b.reset(seed=11)
    assert np.allclose(a._state, b._state, atol=1e-6)
    commands = [(0.6, 0.2)] * 25 + [(-0.4, -0.3)] * 40
    for o in commands:
        for e in (a, b):
            e.step(np.array(o))
    assert a._gear == b._gear == -1 and a._n_switches == b._n_switches == 1
    assert np.hypot(*(a._state[:2] - b._state[:2])) < 0.35 and abs(a._state[2] - b._state[2]) < 0.25
    assert np.hypot(*(a._state[:2] - b._state[:2])) > 1e-4  # but it is not the same physics
