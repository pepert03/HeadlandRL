"""Third batch of 17 November: self-supervised kinematic residual and distilled network with memory."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))
sys.path.insert(0, str(ROOT / "experiments/12_distillation"))

from identifier import VehicleFilter  # noqa: E402
from simulator import BatchSim  # noqa: E402

from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402
from headland_rl.envs.held_out import ReservedDynamics  # noqa: E402
from headland_rl.envs.wrappers import NormalizedActions  # noqa: E402

OPEN_FIELD = CropParams(headland_width=1e3, crop_depth=1e3, x_margin=1e3, row_spacing=1e2, row_width=0.0)


def _drive(held_out: ReservedDynamics, seed: int = 0):
    """Drives for 26 s in an open field with dynamics unknown to the filter. Returns the residual learned at
    20 s and the error (m) of the open-loop prediction of the next 6 s, without and with it."""
    env = NormalizedActions(HeadlandTurnEnv(dt=0.1, max_steps=10**6))
    b = env.unwrapped
    p = EpisodeParams(vehicle=VehicleParams(), crop=OPEN_FIELD)
    env.reset(seed=seed, options={"params": p, "start": [0.0, 50.0, 1.0], "held_out": held_out})
    pf = VehicleFilter(0.1, 0.83, 0.5, n=128, seed=seed)
    rng = np.random.default_rng(seed)
    a, states, actions = np.zeros(2), [b._state.copy()], []
    for k in range(260):
        if k % 20 == 0:
            a = np.array([rng.uniform(0.3, 1.0), rng.uniform(-0.8, 0.8)])
        s0, g0 = b.measured_state(), int(b._gear)
        env.step(a)
        pf.observe(s0, g0, a, b.measured_state())
        states.append(b._state.copy())
        actions.append(a.copy())
        if k % 5 == 4:
            pf.rejuvenate()
        if k == 199:
            w, hip, e199, g199 = pf.residual(), pf.hypotheses(1)[0], b._state.copy(), int(b._gear)
    err = []
    for r in (None, w):
        sim = BatchSim(p, 0.1, 10**6, 0.3, 0.17)
        un = {c: np.array([float(hip[c])]) for c in hip if c not in ("L", "delta_max", "tau_v", "tau_delta", "clearance")}
        veh = {c: np.array([float(hip[c])]) for c in ("L", "delta_max", "tau_v", "tau_delta")}
        sim.load(1, e199, g199, 0.0, 10.0, 0, un=un, commands=np.array(actions[197:200]),
                   clearance=np.array([hip["clearance"]]), veh=veh)
        sim.correction = r
        for k in range(200, 260):
            sim.step(np.array([actions[k]]))
        err.append(math.hypot(sim.x[0] - states[260][0], sim.y[0] - states[260][1]))
    return w, err


def test_residual_adds_nothing_when_model_explains_motion():
    w, (without, with_) = _drive(ReservedDynamics())
    assert np.abs(w).max() < 0.01 and with_ < 0.05 and without < 0.05


def test_residual_learns_what_filter_does_not_know():
    # the vehicle advances 12 % more than the wheels indicate: the filter has no way to explain it
    w, (without, with_) = _drive(ReservedDynamics(speed_gain=0.12))
    assert 0.08 < w[0] < 0.14
    assert without > 0.2 and with_ < without / 5  # the 6 s prediction improves more than fivefold
    # misaligned wheels: the vehicle turns even with the steering straight
    w, (without, with_) = _drive(ReservedDynamics(steer_offset_deg=1.5))
    assert w[4] + w[6] > 0.008 and with_ < without / 3


def test_residual_with_short_history_is_zero():
    pf = VehicleFilter(0.1, 0.83, 0.5, n=16)
    assert np.array_equal(pf.residual(), np.zeros(7))


def test_memory_network_windows_match_env():
    """The history reconstructed from the data is the one the environment gives the network while driving (HistoryObs)."""
    import memory

    from headland_rl.adaptation import BASE_DIM, HistoryObs

    env = HistoryObs(NormalizedActions(HeadlandTurnEnv(dt=0.1, privileged=True)), 32)
    rng = np.random.default_rng(0)
    rows, t, views = [], [], []
    for ep in range(2):
        obs, _ = env.reset(seed=ep)
        for k in range(45):
            a = rng.uniform(-1, 1, 2).astype(np.float32)
            views.append(memory.history_from_obs(obs, 32).copy())
            rows.append(np.concatenate([obs[:BASE_DIM], a]))
            t.append(k)
            obs, *_ = env.step(a)
    rows, t = np.array(rows, np.float32), np.array(t)
    rec = memory.windows(rows, t, np.arange(len(t)), 32)
    assert np.allclose(rec, np.array(views), atol=1e-6)
    net = memory.MemoryNetwork(32, 16, (32,))
    a = net.act(np.zeros(19, np.float32), rec[10])
    assert a.shape == (2,) and np.all(np.abs(a) <= 1.0)
