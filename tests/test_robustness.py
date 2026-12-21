"""Robustness evaluation (17 Nov 2026): seed, library, left turn, held-out dynamics, sensors,
continuing along the lane and clipping of the privileged vector."""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from headland_rl.config import build_env, load_config
from headland_rl.envs.headland_env import HeadlandTurnEnv
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams
from headland_rl.envs.held_out import NOMINAL_SENSOR, ReservedDynamics, SensorNoise, sample_reserved
from headland_rl.envs.unmodeled import UnmodeledDynamics

LIB = ROOT / "data/libraries/joint_v1.npz"
needs_lib = pytest.mark.skipif(not LIB.exists(), reason="scenario library missing")


def _mirror(s: np.ndarray) -> np.ndarray:
    """State (x, y, th, v, delta) seen in the mirror x -> -x."""
    x, y, th, v, d = s
    return np.array([-x, y, math.atan2(math.sin(math.pi - th), math.cos(math.pi - th)), v, -d])


@needs_lib
def test_build_env_uses_seed():
    cfg = load_config(str(ROOT / "configs/train_D.yaml"))

    def scenarios(seed):
        env = build_env(cfg, seed)
        out = []
        for _ in range(5):
            env.reset()
            out.append(env.unwrapped._scenario_idx)
        return out

    assert scenarios(7) == scenarios(7)
    assert scenarios(7) != scenarios(8)


@needs_lib
def test_fixed_scenario_and_held_out_scenarios():
    cfg = load_config(str(ROOT / "configs/train_D.yaml"))
    outside = list(range(0, 1936, 2))
    env = build_env(cfg, 0, library_exclude=outside)
    seen_items = set()
    for _ in range(40):
        env.reset()
        seen_items.add(env.unwrapped._scenario_idx)
    assert seen_items and all(i % 2 == 1 for i in seen_items)  # never draws a held-out scenario
    env.reset(options={"scenario": 10})  # but a specific one can be requested (validation)
    assert env.unwrapped._scenario_idx == 10
    a, _ = env.reset(seed=3, options={"scenario": 10})
    b, _ = env.reset(seed=3, options={"scenario": 10})
    assert np.array_equal(a, b)


def _mirrored_pair(un: UnmodeledDynamics, held_a: ReservedDynamics, held_b: ReservedDynamics):
    """Two open-field environments: A in the simulated frame and B in its mirror image, with the internal state mirrored."""
    field = CropParams(headland_width=1e3, crop_depth=1e3, x_margin=1e3, row_spacing=1e2, row_width=0.0)
    envs = []
    for held_out in (held_a, held_b):
        e = HeadlandTurnEnv(dt=0.1, max_steps=10**6)
        e.reset(seed=1, options={"params": EpisodeParams(vehicle=VehicleParams(), crop=field),
                                 "start": [0.0, 5.0, 1.0], "unmodeled": un, "held_out": held_out})
        envs.append(e)
    return envs


def _mirror_error(un, held_a, held_b, steps=120) -> float:
    """Largest difference between the mirrored trajectory of A and the trajectory of B with mirrored commands."""
    a, b = _mirrored_pair(un, held_a, held_b)
    b._state = _mirror(a._state)
    rng = np.random.default_rng(0)
    worst = 0.0
    for k in range(steps):
        v = float(rng.uniform(-0.5, 0.83)) if k % 25 == 0 else v  # noqa: F821 (defined at k = 0)
        d = float(rng.uniform(-0.45, 0.45))
        a._move(v, d)
        b._move(v, -d)
        diff = _mirror(a._state) - b._state
        diff[2] = math.atan2(math.sin(diff[2]), math.cos(diff[2]))
        worst = max(worst, float(np.abs(diff).max()))
    return worst


def test_dynamics_are_mirror_symmetric():
    """Basis of the left turn: mirroring the state and the steering gives the mirrored trajectory. This holds for
    the simulator dynamics and for the unmodelled dynamics; for signed held-out effects, only if they switch
    sides (ReservedDynamics.mirrored)."""
    un = UnmodeledDynamics(slip_long=0.2, understeer=0.2, backlash_deg=2.0, lag_speed_gain=0.5, deadband_mps=0.05,
                           delay_steps=2)
    assert _mirror_error(un, ReservedDynamics(), ReservedDynamics()) < 1e-9
    held_out = ReservedDynamics(steer_offset_deg=1.5, steer_rate_deg_s=30.0, steer_asym=0.15, speed_gain=0.1,
                           drift_mps=0.04, drift_dir_deg=20.0)
    assert _mirror_error(un, held_out, held_out.mirrored()) < 1e-9
    assert _mirror_error(un, held_out, held_out) > 1e-2  # without switching sides, it does not


def test_mirror_flips_held_out_dynamics():
    held_out = ReservedDynamics(steer_offset_deg=1.5, steer_asym=-0.1, drift_mps=0.03, drift_dir_deg=30.0)
    env = HeadlandTurnEnv(dt=0.1)
    _, info = env.reset(seed=0, options={"held_out": held_out, "mirror": True})
    r = env.unwrapped.held_out
    assert (r.steer_offset_deg, r.steer_asym, r.drift_dir_deg) == (-1.5, 0.1, 150.0)
    assert info["mirror"] and info["held_out"]["steer_offset_deg"] == -1.5
    x, y, th, v, d = env.world_state()
    assert (x, th) == (-env._state[0], pytest.approx(math.pi - env._state[2]))
    _, info = env.reset(seed=0, options={"held_out": held_out})
    assert env.unwrapped.held_out == held_out and "mirror" not in info


def test_held_out_dynamics_off_changes_nothing_on_changes():
    def driven_path(held_out):
        env = HeadlandTurnEnv(dt=0.1)
        env.reset(seed=0, options={"held_out": held_out})
        for k in range(60):
            env.step(np.array([0.6, 0.45 if k < 30 else -0.45]))  # steering almost at full lock (26 degrees)
        return env._state.copy()

    base = driven_path(None)
    assert np.array_equal(base, driven_path(ReservedDynamics()))
    for field, value in [("steer_offset_deg", 2.0), ("steer_rate_deg_s", 25.0), ("steer_asym", 0.2),
                         ("speed_gain", 0.15), ("drift_mps", 0.05), ("yaw_noise_dps", 2.0)]:
        assert np.abs(driven_path(ReservedDynamics(**{field: value})) - base).max() > 1e-3, field


def test_held_out_sampling_by_level_leaves_rest_unchanged():
    rng = np.random.default_rng(0)
    assert not sample_reserved(rng, 0.0).active()
    for _ in range(50):
        r = sample_reserved(rng, 0.5)
        assert r.active()
        assert abs(r.steer_offset_deg) <= 1.0 and 0 <= r.speed_gain <= 0.075
        assert r.steer_rate_deg_s == 0 or 42.5 <= r.steer_rate_deg_s <= 60.0
    # enabling held-out dynamics or sensor noise does not change the unmodelled dynamics drawn from the seed
    a = HeadlandTurnEnv(dt=0.1, unmodeled_level=1.0)
    b = HeadlandTurnEnv(dt=0.1, unmodeled_level=1.0, held_out_level=1.0, sensor_level=1.0)
    a.reset(seed=11)
    b.reset(seed=11)
    assert a.unmodeled == b.unmodeled and b.held_out.active() and b.sensor == NOMINAL_SENSOR


def test_sensor_noise_level_drawn_each_episode():
    # experiment 31: with `sensor_range` the level changes at each reset, within the range; the scenario and the
    # unmodelled dynamics drawn from the seed do not change
    a = HeadlandTurnEnv(dt=0.1, unmodeled_level=1.0)
    b = HeadlandTurnEnv(dt=0.1, unmodeled_level=1.0, sensor_range=(0.0, 2.0))
    levels = []
    for s in range(30):
        a.reset(seed=s)
        b.reset(seed=s)
        assert a.unmodeled == b.unmodeled and np.array_equal(a._state, b._state)
        k = b.sensor.pos_std / NOMINAL_SENSOR.pos_std
        assert 0.0 <= k <= 2.0 and math.isclose(b.sensor.theta_std_deg, k * NOMINAL_SENSOR.theta_std_deg)
        assert math.isclose(b.sensor.v_std, k * NOMINAL_SENSOR.v_std)
        levels.append(k)
    assert min(levels) < 0.5 and max(levels) > 1.5 and len(set(levels)) == 30
    assert not a.sensor.active()  # without `sensor_range`, as usual
    # what is requested for a specific episode overrides the draw
    b.reset(seed=3, options={"sensor": None})
    assert not b.sensor.active()
    # the experiment 31 config enables it and the evaluation overrides it
    cfg = load_config(str(ROOT / "configs/train_lat_mj_c6s.yaml"))
    assert cfg["sensor_range"] == [0.0, 2.0]
    cfg["scenario_library"] = None  # the library is not needed for this
    e = build_env(cfg, physics="bicycle").unwrapped
    assert e.sensor_range == (0.0, 2.0)
    e = build_env(cfg, physics="bicycle", sensor_range=None, sensor_level=1.0).unwrapped
    e.reset(seed=0)
    assert e.sensor == NOMINAL_SENSOR


def test_sensor_noise_affects_measurement_not_motion():
    def run(sensor):
        env = HeadlandTurnEnv(dt=0.1)
        obs, _ = env.reset(seed=5, options={"sensor": sensor})
        meas = [env.measured_state()]
        for _ in range(40):
            obs, *_ = env.step(np.array([0.7, 0.2]))
            meas.append(env.measured_state())
        return env._state.copy(), np.array(meas), obs

    real0, meas0, obs0 = run(None)
    real1, meas1, obs1 = run(NOMINAL_SENSOR)
    assert np.array_equal(real0, real1)  # same commands, same motion
    assert np.array_equal(meas0[-1], real0)  # without noise, the measurement is the state
    err = meas1 - meas0
    assert 0.005 < err[:, 0].std() < 0.05 and 0.005 < err[:, 3].std() < 0.05
    assert not np.allclose(obs0[:2], obs1[:2])  # the policy sees the measurement
    assert np.array_equal(run(NOMINAL_SENSOR)[1], meas1)  # and the noise is reproducible with the seed
    assert SensorNoise().active() is False and NOMINAL_SENSOR.scaled(2.0).pos_std == pytest.approx(0.04)


def test_continue_into_lane():
    def arrival(spacing, dx, dth_deg):
        env = HeadlandTurnEnv(dt=0.1)
        p = EpisodeParams(vehicle=VehicleParams(), crop=CropParams(row_spacing=spacing))
        g = np.array([spacing, 0.0, -math.pi / 2])
        env.reset(seed=0, options={"params": p, "start": [g[0] + dx, 0.2, g[2] + math.radians(dth_deg)]})
        return env.continue_into_lane(3.0)

    good = arrival(3.0, 0.0, 0.0)
    assert good["ok"] and good["advance"] >= 3.0 and good["clearance"] > 0.5
    assert arrival(3.0, 0.2, 8.0)["ok"]  # wide lane: arriving slightly askew is corrected
    bad = arrival(1.9, 0.0, 10.0)  # 1.9 m lane (8.5 cm each side): 10 degrees askew means a collision
    assert not bad["ok"] and bad["reason"] == "vine_row"


def test_privileged_vector_with_and_without_clipping():
    p = EpisodeParams(vehicle=replace(VehicleParams(), L=2.3), crop=CropParams())  # wheelbase outside [1.4, 2.0]
    with_ = HeadlandTurnEnv(privileged=True)
    sin = HeadlandTurnEnv(privileged=True, clip_privileged=False)
    a, _ = with_.reset(seed=0, options={"params": p})
    b, _ = sin.reset(seed=0, options={"params": p})
    assert a[12 + 3] == pytest.approx(1.0) and b[12 + 3] == pytest.approx(1.5)


def test_evaluation_summary_with_segment_limit_and_lane():
    import evaluate_regimes as ev

    base = dict(regime="id", collided=0, timeout=0, dpos=0.1, dtheta_deg=1.0, time_s=20.0, path_len=10.0,
                min_row_dist=0.3, smooth_v=0.0, smooth_delta_deg=0.0, steer_usage=0.5)
    rows = [dict(base, feasible=1, success=1, segments=3, success_row=1),
            dict(base, feasible=1, success=1, segments=7, success_row=0),
            dict(base, feasible=1, success=0, segments=3, success_row=0, collided=1),
            dict(base, feasible=0, success=1, segments=9, success_row=1)]
    s = ev.summarize(rows)["id"]
    assert s["success_rate_feasible"] == pytest.approx(2 / 3)
    assert s["success_rate_feasible_seg5"] == pytest.approx(1 / 3)
    assert s["success_in_infeasible"] == 1
    assert s["success_alley_rate_feasible"] == pytest.approx(1 / 3)
    assert "continuing into the alley" in ev.to_markdown({"id": s}, "m", "e")
