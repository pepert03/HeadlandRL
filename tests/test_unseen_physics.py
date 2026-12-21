"""Experiment 34: unseen terrains, held-out actuator dynamics in MuJoCo and fine-tuning from logs.

The torch tests (`test_reajuste_*`) are only run on CESGA: the laptop runs out of memory.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/21_latent"))
sys.path.insert(0, str(ROOT / "experiments/34_latent_new_physics"))

from headland_rl.envs.mujoco_physics import Terrain, sample_terrain  # noqa: E402
from headland_rl.envs.params import VehicleParams  # noqa: E402
from headland_rl.envs.held_out import ReservedDynamics  # noqa: E402


def _usual_field(rng, level):
    """The `sample_terrain` computation before experiment 34, copied verbatim."""
    n = max(float(level), 0.0)
    if n == 0.0:
        return Terrain()
    f = min(n, 2.0) - 1.0
    if f <= 0:
        mu, slope = rng.uniform(1.0 - 0.5 * n, 1.0 - 0.1 * n), rng.uniform(0.0, 6.0 * n)
    else:
        mu, slope = rng.uniform(0.5 - 0.2 * f, 0.9 - 0.3 * f), rng.uniform(4.0 * f, 6.0 + 4.0 * f)
    return Terrain(mu=float(mu), slope_deg=float(slope), dir_deg=float(rng.uniform(0.0, 360.0)),
                   rolling_resistance=float(rng.uniform(0.0, 8.0 * min(n, 2.0))))


def test_legacy_field_terrain_unchanged():
    for level in (0.0, 0.4, 1.0, 1.5, 2.0, 3.0):
        for s in range(20):
            a = sample_terrain(np.random.default_rng(s), level)
            assert a == _usual_field(np.random.default_rng(s), level)
            assert a == sample_terrain(np.random.default_rng(s), level, "field")


def test_mud_and_hillside_are_out_of_training_and_drivable():
    rng = np.random.default_rng(0)
    seen = [sample_terrain(rng, rng.uniform(0.0, 2.0)) for _ in range(4000)]  # what training draws
    mu_min, pen_max = min(t.mu for t in seen), max(t.slope_deg for t in seen)
    assert mu_min >= 0.3 and pen_max <= 10.0
    for fam in ("mud", "hillside"):
        ts = [sample_terrain(rng, 1.0, fam) for _ in range(2000)]
        if fam == "mud":
            assert all(0.18 <= t.mu <= 0.28 < mu_min and t.slope_deg <= 2.0 for t in ts)
        else:
            assert all(pen_max < 11.0 <= t.slope_deg <= 15.0 and t.mu >= 0.75 for t in ts)
        # rear-wheel drive with half the weight at the back: it climbs if 0.5 * grip exceeds slope plus rolling
        # resistance (4 wheels, 0.28 m radius, about 560 kg)
        for t in ts:
            brake = math.sin(math.radians(t.slope_deg)) + 4 * t.rolling_resistance / 0.28 / (560 * 9.81)
            assert 0.5 * t.mu * math.cos(math.radians(t.slope_deg)) > brake, (fam, t)
    with pytest.raises(AssertionError):
        sample_terrain(rng, 1.0, "hielo")


def _physics(held_out=None, tau_delta=0.5):
    from headland_rl.envs.mujoco_physics import MuJoCoPhysics

    v = VehicleParams(L=1.69, delta_max_deg=26.0, tau_v=0.3, tau_delta=tau_delta, v_max=0.83)
    f = MuJoCoPhysics(v, Terrain(), 0.1, "", held_out)
    f.reset(np.zeros(5))
    return f, v


def _drive(f, v, vel, delta, steps):
    states = [f.state()]
    for _ in range(steps):
        states.append(f.move(vel, delta, v.tau_v, v.tau_delta))
    return np.array(states)


def test_held_out_in_mujoco_without_effects_changes_nothing():
    pytest.importorskip("mujoco")
    a = _drive(*_physics(None), 0.8, 0.2, 30)
    b = _drive(*_physics(ReservedDynamics()), 0.8, 0.2, 30)
    c = _drive(*_physics(ReservedDynamics(drift_mps=0.05, yaw_noise_dps=2.0)), 0.8, 0.2, 30)  # not applied here
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_held_out_in_mujoco_speed_gain_wheel_offset_and_slow_steering():
    pytest.importorskip("mujoco")
    # advances 15 % more than the wheels indicate
    e0 = _drive(*_physics(None), 0.8, 0.0, 60)
    e1 = _drive(*_physics(ReservedDynamics(speed_gain=0.15)), 0.8, 0.0, 60)
    marked = lambda e: float(np.sum(e[1:, 3]) * 0.1)  # noqa: E731
    assert abs(e0[-1, 0] / marked(e0) - 1.0) < 0.03
    assert abs(e1[-1, 0] / marked(e1) - 1.15) < 0.03
    assert abs(e1[-1, 3] - e0[-1, 3]) < 0.02  # what the wheels indicate is the same
    # wheels misaligned by 2 degrees: the steering reads almost straight and the vehicle turns (the steering servo
    # yields slightly to the ground forces: the wheels end up at 1.4 degrees rather than 2)
    e2 = _drive(*_physics(ReservedDynamics(steer_offset_deg=2.0)), 0.8, 0.0, 50)
    assert abs(e2[-1, 4]) < math.radians(1.0) and abs(e0[-1, 2]) < 0.01
    expected = 0.8 / 1.69 * math.tan(math.radians(2.0)) * 5.0
    assert 0.4 * expected < e2[-1, 2] < 1.2 * expected
    # the steering actuator turns no faster than 25 degrees per second
    unlimited = _drive(*_physics(None, tau_delta=0.1), 0.0, math.radians(20.0), 2)
    slow = _drive(*_physics(ReservedDynamics(steer_rate_deg_s=25.0), tau_delta=0.1), 0.0, math.radians(20.0), 2)
    assert unlimited[-1, 4] > math.radians(12.0) and slow[-1, 4] < math.radians(5.0 + 1.0)


def test_env_applies_reduced_steering_limit_and_terrain_family():
    pytest.importorskip("mujoco")
    from headland_rl.envs.headland_env import HeadlandTurnEnv

    held_out = ReservedDynamics(steer_asym=0.5)  # left steering, halved
    env = HeadlandTurnEnv(physics="mujoco", terrain_level=1.0, terrain_family="mud", held_out=held_out)
    env.reset(seed=3)
    assert 0.18 <= env.terrain.mu <= 0.28
    d_lim = env.params.vehicle.delta_max
    for _ in range(40):
        env._move(0.3, d_lim)
    left = float(env._state[4])
    env.reset(seed=3)
    for _ in range(40):
        env._move(0.3, -d_lim)
    right = float(env._state[4])
    assert abs(left - 0.5 * d_lim) < math.radians(1.5) and abs(right + d_lim) < math.radians(1.5)


def test_episodes_trim_and_split(tmp_path):
    import finetune as ft

    rng = np.random.default_rng(0)
    for k, long_manoeuvres in enumerate([(10, 20, 30), (5, 5)]):
        n = sum(long_manoeuvres)
        cut = np.zeros(n, np.float32)
        cut[np.cumsum(long_manoeuvres) - 1] = 1.0
        np.savez(tmp_path / f"reg_{k:02d}.npz", o=rng.normal(size=(n, 19)).astype(np.float32),
                 o2=np.zeros((n, 19), np.float32), a=np.zeros((n, 2), np.float32), r=np.full(n, k, np.float32),
                 done=cut, cut=cut, m=np.zeros((n, 30), np.float32),
                 step=np.concatenate([np.arange(x) for x in long_manoeuvres]).astype(np.float32))
    eps = ft.episodes(tmp_path)
    # the first from each process, then the second from each...
    assert [(len(e["r"]), int(e["r"][0])) for e in eps] == [(10, 0), (5, 1), (20, 0), (5, 1), (30, 0)]
    assert all(e["cut"][-1] == 1 and e["cut"][:-1].sum() == 0 and e["step"][0] == 0 for e in eps)
    # 15 decisions are 7.5 s: with 0.2 minutes (12 s = 24 decisions) the first three episodes fit
    assert [len(e["r"]) for e in ft.truncate(eps, 0.2)] == [10, 5, 20]
    train, held = ft.split(eps)
    assert len(train) == 4 and len(held) == 1 and held[0] is eps[-1]


def test_finetune_world_only_leaves_rest_untouched():
    torch = pytest.importorskip("torch")
    import finetune as ft
    from tdmpc import TRACE_DIM, Agent, Cfg

    torch.manual_seed(0)
    ag = Agent(Cfg(action_repeat=5, gamma=0.995 ** 5, residual=True, w_end=5.0, mem=8))
    ag.prepare()
    c = ag.cfg
    H, B = c.horizon, 32
    batch = (torch.rand(H, B, c.obs_dim), torch.rand(H, B, 2) * 2 - 1, torch.randn(H, B), torch.rand(H, B, c.obs_dim),
            (torch.rand(H, B) < 0.1).float(), torch.ones(H, B), torch.randn(B, c.mem + H, TRACE_DIM))
    before = {k: v.clone() for k, v in ag.state_dict().items()}
    m0 = ag.update(*batch, evaluate=True)
    assert all(torch.equal(v, before[k]) for k, v in ag.state_dict().items()), "evaluate (measure only) must not learn anything"
    for name in ft.FROZEN_M:
        if hasattr(ag, name):
            for p in getattr(ag, name).parameters():
                p.requires_grad_(False)
    for _ in range(20):
        ag.update(*batch, world=True)
    shift = ag.state_dict()
    switch_margin = {k.split(".")[0] for k in before if not torch.equal(before[k], shift[k])}
    assert switch_margin == {"dyn", "rew", "term"}, switch_margin
    assert ag.update(*batch, evaluate=True)["world"] < m0["world"]
    # merge two batches
    double = ft.merge(batch, batch)
    assert double[0].shape == (H, 2 * B, c.obs_dim) and double[6].shape == (2 * B, c.mem + H, TRACE_DIM)


def test_full_finetune_updates_value_and_policy():
    torch = pytest.importorskip("torch")
    from tdmpc import TRACE_DIM, Agent, Cfg

    torch.manual_seed(0)
    ag = Agent(Cfg(action_repeat=5, gamma=0.995 ** 5, residual=True, w_end=5.0, mem=8))
    ag.prepare()
    c = ag.cfg
    H, B = c.horizon, 32
    batch = (torch.rand(H, B, c.obs_dim), torch.rand(H, B, 2) * 2 - 1, torch.randn(H, B), torch.rand(H, B, c.obs_dim),
            (torch.rand(H, B) < 0.1).float(), torch.ones(H, B), torch.randn(B, c.mem + H, TRACE_DIM))
    before = {k: v.clone() for k, v in ag.state_dict().items()}
    r = ag.update(*batch)
    switch_margin = {k.split(".")[0] for k in before if not torch.equal(before[k], ag.state_dict()[k])}
    assert {"enc", "mem_gru", "dyn", "rew", "term", "Q", "pi", "Q_slow"} <= switch_margin
    assert {"total", "world", "cons", "rew", "val", "term", "pi", "q"} <= set(r)
