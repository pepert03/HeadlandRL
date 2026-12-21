"""Experiment 16, part B: the correction with a learned basis and the family of training perturbations."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))
sys.path.insert(0, str(ROOT / "experiments/16_hybrid_model"))

from basis import Base, filter_residuals  # noqa: E402
from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.wrappers import NormalizedActions  # noqa: E402
from simulator import BatchSim  # noqa: E402


def _actions(rng, n):
    a = np.repeat(rng.uniform(-1, 1, (n // 15 + 1, 2)), 15, axis=0)[:n]
    return np.clip(a + rng.normal(0, 0.1, a.shape), -1, 1)


def _env_and_filter(seed, held_out, n=150, noise=None):
    from identifier import VehicleFilter

    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    b = env.unwrapped
    env.reset(seed=seed, options={"held_out": held_out})
    pf = VehicleFilter(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges, n=64, noise=noise)
    rng = np.random.default_rng(seed)
    for a in _actions(rng, n):
        s0, g0 = b._state.copy(), b._gear
        _, _, term, trunc, _ = env.step(a)
        pf.observe(s0, g0, a, b._state.copy())
        if term or trunc:
            break
    return env, b, pf


def test_without_network_matches_current_correction():
    """Without a network, the position and heading regressions give the same 7 coefficients as VehicleFilter."""
    from headland_rl.envs.held_out import ReservedDynamics

    rs = ReservedDynamics(steer_offset_deg=1.5, speed_gain=0.12, drift_mps=0.04, drift_dir_deg=40.0)
    _, b, pf = _env_and_filter(3, rs)
    base = Base.hand_only(b.dt, b.fixed_vehicle.v_max)
    post = base.posterior(*filter_residuals(pf))
    w, Ap, Ar = pf._residual_post()
    assert np.allclose(post["pos"][0], w[:4], rtol=1e-6, atol=1e-9) and np.allclose(post["pos"][1], Ap, rtol=1e-6)
    assert np.allclose(post["heading"][0], w[4:], rtol=1e-6, atol=1e-9) and np.allclose(post["heading"][1], Ar, rtol=1e-6)
    assert len(post["v"][0]) == 0 and len(post["d"][0]) == 0
    W = base.samples(post, 3, np.random.default_rng(0))
    assert np.allclose(W["pos"][0], w[:4]) and not np.allclose(W["pos"][1], W["pos"][2])
    # with no observed steps: the prior distribution
    assert not base.posterior(None, None, None)["pos"][0].any()
    # with declared sensor noise, the filter widens its tolerance and the new regression must do the same
    from basis import noise_variance
    from headland_rl.envs.held_out import NOMINAL_SENSOR

    _, b, pf = _env_and_filter(3, rs, noise=NOMINAL_SENSOR.as_tuple_si())
    post = base.posterior(*filter_residuals(pf), var_extra=noise_variance(pf))
    w, Ap, Ar = pf._residual_post()
    assert np.allclose(post["pos"][0], w[:4], rtol=1e-6, atol=1e-9) and np.allclose(post["pos"][1], Ap, rtol=1e-6)
    assert np.allclose(post["heading"][0], w[4:], rtol=1e-6, atol=1e-9) and np.allclose(post["heading"][1], Ar, rtol=1e-6)
    without = base.posterior(*filter_residuals(pf))
    assert not np.allclose(without["pos"][1], Ap, rtol=1e-3)  # without the noise variance it does NOT match: that was the bug


def test_hook_without_network_moves_like_current_correction():
    """Inside BatchSim, the correction applied by the hook (no network) gives the same motion as `sim.correction`."""
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    b = env.unwrapped
    env.reset(seed=6)
    rng = np.random.default_rng(6)
    w = rng.normal(0, 0.05, 7)
    acc = _actions(rng, 80)
    un = {k: np.zeros(1) for k in ("slope_bias_mps", "slip_long", "understeer", "backlash_deg", "lag_speed_gain",
                                   "deadband_mps", "delay_steps")}
    base = Base.hand_only(b.dt, b.fixed_vehicle.v_max)

    def run(with_hook):
        sim = BatchSim(b.params, b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time,
                      (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        if with_hook:
            sim.hook = base.hook({"pos": w[None, :4], "heading": w[None, 4:], "v": np.zeros((1, 0)),
                                      "d": np.zeros((1, 0))})
        else:
            sim.correction = w
        sim.load(1, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches, un=un)
        for a in acc:
            sim.step(a[None])
        return np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])

    assert np.allclose(run(True), run(False), atol=1e-10)


def test_family_recorded_residuals_match_reality():
    """The training family records as residual exactly the difference between what happens and the physics: a
    correction that knew those residuals would leave the physics intact. Checks their size and that they are non-zero."""
    from family import EffectFamily, generate

    class _Pol:  # minimal policy with the shape of SB3 ones
        class policy:  # noqa: N801
            @staticmethod
            def state_dict():
                import torch

                g = torch.Generator().manual_seed(0)
                return {"mlp_extractor.policy_net.0.weight": torch.randn(64, 19, generator=g) * 0.3,
                        "mlp_extractor.policy_net.0.bias": torch.zeros(64),
                        "mlp_extractor.policy_net.2.weight": torch.randn(64, 64, generator=g) * 0.3,
                        "mlp_extractor.policy_net.2.bias": torch.zeros(64),
                        "action_net.weight": torch.randn(2, 64, generator=g) * 0.3,
                        "action_net.bias": torch.tensor([0.6, 0.0])}

    d = generate(2, 16, 120, 1, [_Pol])
    n = len(d["M"])
    assert n > 0 and d["za"].shape == (n, 120, 7) and d["zk"].shape == (n, 120, 4) and d["Y"].shape == (n, 120, 5)
    Y = d["Y"][d["M"]]
    assert np.isfinite(Y).all() and (Y.std(0) > 0).all()
    # reasonable sizes: centimetres and tenths of a degree per step, not metres
    assert np.abs(Y[:, 2:4]).max() < 0.05 and np.abs(Y[:, 4]).max() < 0.05 and np.abs(Y[:, 0]).max() < 0.5
    fam = EffectFamily(8, np.random.default_rng(0), 0.83)
    assert fam.kd_out.min() >= 0.5 and np.abs(fam.g_d).max() <= 0.2


STUDENT = ROOT / "runs/F_pert/seed_0/student_best.pt"


def test_planner_with_learned_basis(monkeypatch):
    """The planner imagines with the learned-basis correction (here, a random network): each imagined vehicle
    carries its own coefficients, the usual correction is replaced and the episode runs without errors."""
    import pytest

    if not STUDENT.exists():
        pytest.skip("trained F_pert student not available")
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)
    rng, k = np.random.default_rng(0), 3
    weights = {"K1": rng.normal(0, 0.5, (4, 8)), "k1": np.zeros(8), "K2": rng.normal(0, 0.5, (8, k)), "k2": np.zeros(k),
             "A1": rng.normal(0, 0.5, (7, 8)), "a1": np.zeros(8), "A2": rng.normal(0, 0.5, (8, k)), "a2": np.zeros(k),
             "prior_pos": np.full(2 * k, 400.0), "prior_rumbo": np.full(k, 3000.0),
             "prior_v": np.full(7 + k, 1e4), "prior_d": np.full(7 + k, 1e4)}
    rel = Path("runs/modelo16/_prueba_base.npz")
    (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / rel, **weights)
    try:
        env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.5)
        pol = rollout.make_policy(env, f"{STUDENT.relative_to(ROOT).as_posix()}:pool=own:model=filt:"
                                       f"mu_pol=filt:hypotheses=2:residual=1:base={rel.as_posix()}")
        obs, _ = env.reset(seed=7)
        for t in range(45):
            obs, _, term, trunc, _ = env.step(pol(obs))
            if t == 4:  # nothing is corrected before 20 steps
                assert not any(w.any() for h in pol.hip for w in h["wb"].values())
            if term or trunc:
                break
        assert pol.correction is None and all("wb" in h and "res" not in h for h in pol.hip)
        assert pol.hip[0]["wb"]["pos"].shape == (4 + 2 * k,) and pol.hip[0]["wb"]["v"].shape == (7 + k,)
        moved = np.abs(np.asarray(pol.pf.h["v1"])).max() > 0.05
        assert len(pol.pf.acc) < 20 or not moved or any(w.any() for w in pol.hip[0]["wb"].values())
        assert moved  # if it stays still, the test checks nothing
    finally:
        (ROOT / rel).unlink()


def test_held_out_hook_matches_simulator():
    """The held-out dynamics written as a hook (the one predict.py uses for measurement) moves the vehicle the
    same as the internal simulator with `rv`, which in turn reproduces the environment (tests/test_rollout.py)."""
    from family import ReservedEffects
    from headland_rl.envs.held_out import ReservedDynamics

    rs = ReservedDynamics(steer_offset_deg=-2.0, steer_rate_deg_s=25.0, steer_asym=-0.2, speed_gain=0.15,
                          drift_mps=0.05, drift_dir_deg=200.0)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    b = env.unwrapped
    env.reset(seed=9)
    rng = np.random.default_rng(9)
    acc = _actions(rng, 120)
    un = {k: np.zeros(1) for k in ("slope_bias_mps", "understeer", "lag_speed_gain", "deadband_mps", "delay_steps")}
    un["slip_long"], un["backlash_deg"] = np.full(1, 0.1), np.full(1, 1.0)

    def run(with_hook):
        sim = BatchSim(b.params, b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time,
                      (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        if with_hook:
            sim.hook = ReservedEffects(1, np.random.default_rng(0), b.fixed_vehicle.v_max, fixed_items=[rs])
        sim.load(1, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches, un=un,
                   rv=None if with_hook else rs.as_dict())
        for a in acc:
            sim.step(a[None])
        return np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]]), sim

    (a, sim_a), (c, _) = run(True), run(False)
    assert np.allclose(a, c, atol=1e-10), (a, c)
    d = sim_a.hook.data()
    assert d["Y"].shape[2] == 5 and np.isfinite(d["Y"]).all() and np.abs(d["Y"][0, :, 1]).max() > 0
    assert not d["Y"][0, :, 0].any()  # the held-out dynamics do not affect the speed response


def test_batch_sim_assumed_position_error():
    """Part D: with an assumed position error per copy, each copy is at (measured - error), the policies see the
    measured position and, with the same commands, the motion is the same but shifted."""
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    b = env.unwrapped
    bias = np.array([[0.0, 0.0], [0.01, -0.006], [-0.01, 0.006]])
    best = 0
    for seed in range(6):  # some scenarios start so tight that one centimetre already means a collision: several are tried
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        sim = BatchSim(b.params, b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time,
                      (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        sim.load(3, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches, bias=bias)
        assert np.allclose(sim.x, b._state[0] - bias[:, 0]) and np.allclose(sim.y, b._state[1] - bias[:, 1])
        o = sim.obs()
        assert np.allclose(o[:, 0], b._state[0]) and np.allclose(o[:, 1], b._state[1])  # they all measure the same
        assert np.allclose(o[:, 6], sim.goal[0] - b._state[0])
        n = 0
        for a in _actions(rng, 30):
            sim.step(np.tile(a, (3, 1)))
            if (sim.status != 0).any():  # a shifted copy may collide where another does not: that is the point
                break
            n += 1
            assert np.allclose(sim.x[1:] + bias[1:, 0], sim.x[0]) and np.allclose(sim.y[1:] + bias[1:, 1], sim.y[0])
            assert np.allclose(sim.th, sim.th[0])
        best = max(best, n)
    assert best >= 10


def test_planner_with_declared_gps_error(monkeypatch):
    """Part D: with gps_pos and gps_ret declared, the imagined vehicles carry position errors in opposite pairs
    (the first one, none) and the imagination starts from the forward-predicted pose."""
    import pytest

    if not STUDENT.exists():
        pytest.skip("trained F_pert student not available")
    import rollout
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.held_out import NOMINAL_GPS

    monkeypatch.chdir(ROOT)
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.5, gps_level=1.0, sensor_level=1.0)
    pol = rollout.make_policy(env, f"{STUDENT.relative_to(ROOT).as_posix()}:pool=own:model=filt:"
                                   f"mu_pol=filt:hypotheses=4:residual=1:sens=1:gps_pos=1:gps_ret=1")
    assert pol.gps_sigma == NOMINAL_GPS.bias_std and pol.gps_ret == NOMINAL_GPS.delay_steps
    b = env.unwrapped
    obs, _ = env.reset(seed=8)
    for _ in range(12):
        obs, _, term, trunc, _ = env.step(pol(obs))
        if term or trunc:
            break
    sg = np.array([h["bias"] for h in pol.hip])
    assert sg.shape == (5, 2) and not sg[0].any() and np.allclose(sg[1], -sg[3]) and np.allclose(sg[2], -sg[4])
    assert 0.0 < np.abs(sg[1:]).max() < 6 * NOMINAL_GPS.bias_std
    meas, init = b.measured_state(), pol._initial_state(pol.hip[0])
    advance = np.hypot(init[0] - meas[0], init[1] - meas[1])
    assert np.isclose(advance, abs(meas[3]) * b.dt * NOMINAL_GPS.delay_steps, atol=1e-9) and np.allclose(init[3:], meas[3:])
