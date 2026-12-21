"""The rollout's internal simulator (experiments/10_rollout) reproduces the environment step by step."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.wrappers import NormalizedActions  # noqa: E402
from simulator import COLLISION, SUCCESS, ALIVE, Actors, BatchSim  # noqa: E402


def _actions(rng, n):
    """Smooth piecewise commands, with reversing, to cover the headland and collide sometimes."""
    a = np.repeat(rng.uniform(-1, 1, (n // 15 + 1, 2)), 15, axis=0)[:n]
    return np.clip(a + rng.normal(0, 0.1, a.shape), -1, 1)


@pytest.mark.parametrize("seed", range(8))
def test_batch_sim_reproduces_env(seed):
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    # a few steps before copying the state, so as not to always start from rest
    for a in _actions(rng, 7):
        env.step(a)
    sim = BatchSim(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                  (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.load(3, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches)
    base._min_row_dist = math.inf  # the simulator's clearance counts from when the state is copied
    for a in _actions(rng, 400):
        assert np.allclose(sim.obs()[0], base._get_obs()[:12], atol=1e-5)
        _, _, term, trunc, info = env.step(a)
        sim.step(np.tile(a, (3, 1)))
        st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
        assert np.allclose(st, base._state, atol=1e-9), (st, base._state)
        assert sim.gear[0] == base._gear and sim.nsw[0] == base._n_switches
        if np.isfinite(info["min_row_dist"]):
            assert math.isclose(sim.row[0], info["min_row_dist"], abs_tol=1e-9)
        ended = sim.status[0]
        assert (ended == SUCCESS) == bool(info["success"])
        assert (ended == COLLISION) == bool(info["collided"])
        if term or trunc:
            assert ended != ALIVE
            break
        assert ended == ALIVE


@pytest.mark.parametrize("seed", range(8))
def test_batch_sim_with_unmodelled_dynamics(seed):
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled

    rng = np.random.default_rng(100 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8)
    if seed == 0:  # all at once
        un = UnmodeledDynamics(slope_bias_mps=0.2, slip_long=0.3, understeer=0.3, backlash_deg=3.0,
                               lag_speed_gain=1.0, deadband_mps=0.1, delay_steps=3)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un})
    sent_actions = []
    for a in _actions(rng, 9):
        env.step(a)
        sent_actions.append(a)
    sim = BatchSim(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                  (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.load(2, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches,
               un={k: np.full(2, float(v)) for k, v in un.as_dict().items()}, commands=np.array(sent_actions[-3:]),
               clearance=base._bl_delta)
    for a in _actions(rng, 400):
        _, _, term, trunc, info = env.step(a)
        sim.step(np.tile(a, (2, 1)))
        st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
        assert np.allclose(st, base._state, atol=1e-9), (un, st, base._state)
        assert (sim.status[0] == COLLISION) == bool(info["collided"])
        if term or trunc:
            break


@pytest.mark.parametrize("seed", range(8))
def test_batch_sim_with_held_out_dynamics(seed):
    """With the exact held-out dynamics (experiment 16, ceiling), BatchSim still reproduces the environment step by
    step. Without heading jolts, which are random."""
    from headland_rl.envs.held_out import MAX_RESERVED, ReservedDynamics, sample_reserved
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled

    rng = np.random.default_rng(200 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8) if seed % 2 else UnmodeledDynamics()
    rs = sample_reserved(rng, 2.0, p_active=0.8)
    rs.yaw_noise_dps = 0.0
    if seed == 0:  # all at once, with the steering limit reduced on the right
        rs = ReservedDynamics(steer_offset_deg=-2.0, steer_rate_deg_s=25.0, steer_asym=-0.2, speed_gain=0.15,
                              drift_mps=MAX_RESERVED.drift_mps, drift_dir_deg=200.0)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un, "held_out": rs})
    assert base._res_on or not rs.active()
    sent_actions = []
    for a in _actions(rng, 9):
        env.step(a)
        sent_actions.append(a)
    sim = BatchSim(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                  (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.load(2, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches,
               un={k: np.full(2, float(v)) for k, v in un.as_dict().items()}, commands=np.array(sent_actions[-3:]),
               clearance=base._bl_delta, rv=base.held_out.as_dict())
    for a in _actions(rng, 400):
        _, _, term, trunc, info = env.step(a)
        sim.step(np.tile(a, (2, 1)))
        st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
        assert np.allclose(st, base._state, atol=1e-9), (rs, st, base._state)
        assert (sim.status[0] == COLLISION) == bool(info["collided"])
        if term or trunc:
            break


def test_actors_match_ppo_predict():
    from stable_baselines3 import PPO

    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1))
    ms = [PPO("MlpPolicy", env, policy_kwargs={"net_arch": [64, 64], "log_std_init": -1.0}, use_sde=True,
              seed=s, device="cpu") for s in range(3)]
    act = Actors(ms)
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1, 1, (5, 19)).astype(np.float32) * 3
    for j, m in enumerate(ms):
        ref = m.predict(obs, deterministic=True)[0]
        got = act(obs.astype(np.float64), np.full(5, j))
        assert np.allclose(got, ref, atol=1e-5)


@pytest.mark.parametrize("seed", range(4))
def test_batch_sim_vehicle_per_row(seed):
    """With one vehicle per row, the row holding the real vehicle reproduces the environment even if the one in `params` differs."""
    from headland_rl.envs.params import EpisodeParams
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled

    rng = np.random.default_rng(200 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8) if seed % 2 else UnmodeledDynamics()
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un})
    sent_actions = []
    for a in _actions(rng, 9):
        env.step(a)
        sent_actions.append(a)
    v = base.params.vehicle
    veh = {"L": np.array([1.2, v.L, 2.3]), "delta_max": np.array([0.3, v.delta_max, 0.6]),
           "tau_v": np.array([0.8, v.tau_v, 0.1]), "tau_delta": np.array([0.2, v.tau_delta, 1.1])}
    sim = BatchSim(EpisodeParams(crop=base.params.crop), base.dt, base.max_steps, base._cur_pos, base._cur_ang,
                  base.min_gear_time, (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.load(3, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches,
               un={k: np.full(3, float(x)) for k, x in un.as_dict().items()}, commands=np.array(sent_actions[-3:]),
               clearance=base._bl_delta, veh=veh)
    base._min_row_dist = math.inf
    different = False
    for a in _actions(rng, 400):
        _, _, term, trunc, info = env.step(a)
        sim.step(np.tile(a, (3, 1)))
        st = np.array([sim.x[1], sim.y[1], sim.th[1], sim.v[1], sim.d[1]])
        assert np.allclose(st, base._state, atol=1e-9), (st, base._state)
        assert (sim.status[1] == COLLISION) == bool(info["collided"])
        if np.isfinite(info["min_row_dist"]):
            assert math.isclose(sim.row[1], info["min_row_dist"], abs_tol=1e-9)
        different |= not np.isclose(sim.x[0], sim.x[1])
        if term or trunc:
            break
    assert different


@pytest.mark.parametrize("seed", range(4))
def test_filter_exact_likelihood(seed):
    """The filter predicts the environment exactly with the real vehicle (effective wheelbase, including understeer)."""
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled
    from identifier import NV, UNM, VEH, VehicleFilter

    rng = np.random.default_rng(300 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8) if seed % 2 else UnmodeledDynamics()
    if seed == 1:  # all at once
        un = UnmodeledDynamics(slope_bias_mps=0.2, slip_long=0.3, understeer=0.3, backlash_deg=3.0,
                               lag_speed_gain=1.0, deadband_mps=0.1, delay_steps=3)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un})
    pf = VehicleFilter(base.dt, base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max, base.ranges, n=64)
    v = base.params.vehicle
    real = np.array([v.L / (1.0 - un.understeer), v.delta_max_deg, v.tau_v, v.tau_delta])
    pf.U[0, :NV] = (real - pf.lo) / pf.w
    pf.U[0, NV:] = np.array([getattr(un, k) for k in UNM]) / pf.umax
    pf.ret[0] = un.delay_steps
    assert len(VEH) == NV
    steps = 0
    for a in _actions(rng, 300):
        s0, g0 = base._state.copy(), base._gear
        _, _, term, trunc, _ = env.step(a)
        pf.observe(s0, g0, a, base._state.copy())
        steps += 1
        if term or trunc:
            break
    assert pf.LL[0] > -1e-9 and np.max(pf.LL[1:]) < pf.LL[0]
    LL, bl = pf._loglik(pf.U, pf.ret, np.zeros(pf.n), 0)  # the whole history at once = step by step
    assert np.allclose(LL, pf.LL, rtol=1e-9, atol=1e-6)
    if un.backlash_deg > 0:
        assert math.isclose(bl[0], base._bl_delta, abs_tol=1e-12)


def test_residual_samples():
    """Samples of the learned correction (experiment 16): without data they come from the prior and row 0 is the
    usual one (zeros); with data from a vehicle that over-advances, they concentrate around it."""
    from headland_rl.envs.held_out import ReservedDynamics
    from identifier import NV, PRIOR_POS, PRIOR_HEADING, VehicleFilter

    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=4, options={"held_out": ReservedDynamics(speed_gain=0.2)})
    pf = VehicleFilter(base.dt, base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max, base.ranges, n=64)
    R = pf.residual_samples(4001)
    assert R.shape == (4001, 7) and not R[0].any()
    assert np.allclose(R[1:].std(0), np.concatenate([PRIOR_POS, PRIOR_HEADING]), rtol=0.1)
    assert np.abs(R[1:].mean(0)).max() < 0.01
    v = base.params.vehicle  # the real vehicle in particle 0, without unmodelled dynamics: only the over-advance remains
    pf.U[0, :NV] = (np.array([v.L, v.delta_max_deg, v.tau_v, v.tau_delta]) - pf.lo) / pf.w
    pf.U[0, NV:], pf.ret[0] = 0.0, 0
    rng = np.random.default_rng(4)
    for a in _actions(rng, 150):
        s0, g0 = base._state.copy(), base._gear
        _, _, term, trunc, _ = env.step(a)
        pf.observe(s0, g0, a, base._state.copy())
        if term or trunc:
            break
    assert len(pf.acc) >= 60
    R = pf.residual_samples(4001)
    assert np.array_equal(R[0], pf.residual())
    assert abs(R[0, 0] - 0.2) < 0.03  # advances 20 % more than the wheels indicate
    # the over-advance is partly confounded with drift (same direction while the heading does not change): the
    # uncertainty on the coefficient drops below half, and that of the total over-advance per metre, much more
    assert abs(R[1:, 0].mean() - R[0, 0]) < 0.01 and R[1:, 0].std() < 0.5 * PRIOR_POS[0]
    th = base._state[2]
    total = R[1:, 0] + R[1:, 2] * np.cos(th) + R[1:, 3] * np.sin(th)  # over-advance per metre, driving forward
    assert total.std() < 0.2 * PRIOR_POS[0]


def test_batch_sim_correction_per_copy():
    """With a different learned correction in each copy, each copy moves as if it were the only one."""
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=2)
    rng = np.random.default_rng(2)
    W = rng.normal(0, 0.05, (3, 7))
    acc = _actions(rng, 60)

    def run(correction, k):
        sim = BatchSim(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                      (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
        sim.correction = correction
        sim.load(k, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches)
        for a in acc:
            sim.step(np.tile(a, (k, 1)))
        return np.stack([sim.x, sim.y, sim.th, sim.v, sim.d], 1)

    together = run(W, 3)
    for i in range(3):
        assert np.allclose(together[i], run(W[i], 1)[0], atol=1e-12)
    assert not np.allclose(together[0], together[1])


STUDENT = ROOT / "runs/F_pert/seed_0/student_best.pt"


@pytest.mark.skipif(not STUDENT.exists(), reason="trained F_pert student not available")
@pytest.mark.parametrize("m", [1, 7, 14])
def test_imagined_recovery_matches_executed(m, monkeypatch):
    """With the real vehicle and no unmodelled dynamics, what is imagined for a recovery manoeuvre followed by a
    policy is what happens when it is executed (without replanning)."""
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)  # relative paths, as in the scripts (the spec is ':'-separated)
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.0)
    pol = rollout.make_policy(env, f"{STUDENT.relative_to(ROOT).as_posix()}:pool=own:oracle=1:recup=1")
    b = env.unwrapped
    v, d, T = rollout.MANOEUVRES[m]
    obs, _ = env.reset(seed=11)
    pol._reset()
    H = b.max_steps
    _, _, sim = pol._simulate(pol._mu(obs), [("rec", (m, 0))], np.array([0]), np.zeros((1, H, 2)), None, H,
                             np.array([[v, d]]), np.array([T]), return_sim=True)
    reset = pol._reset

    def reset_and_fix():  # manoeuvre m and then the own policy, without replanning
        reset()
        pol.choice, pol.rec_sel, pol.t_rec = ("recc", 0), (v, d, T, 0), 0

    pol._reset, pol._plan = reset_and_fix, (lambda obs: None)
    obs, _ = env.reset(seed=11)
    ended = None
    for _ in range(H):
        obs, _, term, trunc, info = env.step(pol(obs))
        if term or trunc:
            ended = 1 if info["success"] else (2 if info["collided"] else 3)
            break
    assert pol.recovery_steps == min(T, b._steps)
    assert sim.status[0] == ended and sim.n[0] == b._steps
    st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
    assert np.allclose(st, b._state, atol=1e-3), (st, b._state)


def test_quorum():
    """quorum=q (experiment 17): the successes of a plan that ends well with fewer than q imagined vehicles are
    worth 0.5; the other plans do not change. With quorum_stopped=1, only if the vehicle is stopped."""
    import types

    sys.path.insert(0, str(ROOT / "experiments/10_rollout"))
    import rollout

    S = np.array([[2.2, 2.1, 2.3, 2.2, 0.3],   # ends well with 4 of 5
                  [2.2, 2.1, 0.4, 0.9, 0.3],   # with 2 of 5
                  [0.7, 0.7, 0.7, 0.7, 0.7],   # stop: with none
                  [2.2, 2.2, 2.2, 2.2, 2.2]])  # with all
    ex = S >= 2.0

    def pol(q, stopped, v):
        base = types.SimpleNamespace(measured_state=lambda: np.array([0.0, 0.0, 0.0, v, 0.0]))
        return types.SimpleNamespace(quorum=q, quorum_stopped=stopped, base=base, feasibility=None)

    f = rollout.RolloutPolicy._with_quorum
    assert np.array_equal(f(pol(0, False, 0.0), S, ex), S)
    R = f(pol(4, False, 0.5), S, ex)
    assert np.array_equal(R[[0, 2, 3]], S[[0, 2, 3]]) and np.allclose(R[1], [0.5, 0.5, 0.4, 0.9, 0.3])
    R = f(pol(5, False, 0.5), S, ex)
    assert np.allclose(R[0], [0.5, 0.5, 0.5, 0.5, 0.3]) and np.array_equal(R[3], S[3])
    assert R[2].mean() > R[0].mean() and R[2].mean() > R[1].mean()  # without quorum, stopping comes out ahead
    assert np.array_equal(f(pol(5, True, 0.5), S, ex), S)  # not required while moving
    assert np.allclose(f(pol(5, True, 0.0), S, ex)[0], [0.5, 0.5, 0.5, 0.5, 0.3])


@pytest.mark.skipif(not STUDENT.exists(), reason="trained F_pert student not available")
def test_ceiling_imagines_what_happens(monkeypatch):
    """With ceiling=1 (experiment 16) the planner imagines with the real vehicle and all its dynamics, including the
    held-out ones: what it predicts for the own policy is what happens when executing it without replanning."""
    import rollout
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.held_out import ReservedDynamics
    from headland_rl.envs.unmodeled import UnmodeledDynamics

    monkeypatch.chdir(ROOT)
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.0)
    pol = rollout.make_policy(env, f"{STUDENT.relative_to(ROOT).as_posix()}:pool=own:model=filt:"
                                   f"mu_pol=filt:hypotheses=4:residual=1:ceiling=1")
    b = env.unwrapped
    opts = {"unmodeled": UnmodeledDynamics(slip_long=0.1, backlash_deg=1.0, delay_steps=2),
            "held_out": ReservedDynamics(steer_offset_deg=1.5, steer_rate_deg_s=30.0, steer_asym=0.1, speed_gain=0.1,
                                          drift_mps=0.04, drift_dir_deg=70.0)}
    obs, _ = env.reset(seed=5, options=opts)
    for _ in range(5):  # a few steps with the own policy, so that there are queued commands and backlash
        obs, *_ = env.step(pol(obs))
    pol._plan(obs)
    assert len(pol.hip) == 1 and pol.correction is None  # without heading jolts one vehicle suffices: the real one
    H = b.max_steps - b._steps
    mu = pol._mu(obs)
    _, _, sim = pol._simulate(mu, [("pol", 0)], np.array([0]), np.zeros((1, H, 2)), pol.hip, H, return_sim=True)
    pol.choice = ("pol", 0)
    pol._plan = lambda obs: None  # the own policy until the end, without replanning
    pol._mu = lambda obs: mu  # and with the same vehicle for the policy as when imagining
    ended, n0 = None, b._steps
    while ended is None:
        obs, _, term, trunc, info = env.step(pol(obs))
        if term or trunc:
            ended = 1 if info["success"] else (2 if info["collided"] else 3)
    assert sim.status[0] == ended and sim.n[0] == b._steps - n0
    st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
    assert np.allclose(st, b._state, atol=1e-3), (st, b._state)


@pytest.mark.skipif(not STUDENT.exists(), reason="trained F_pert student not available")
def test_shadow_expert_records_executed_action(monkeypatch):
    """When distilling (experiment 12) someone else drives and the planner only gives its opinion: `executed` must
    record the action the vehicle received, which is the one used by the imagined delay and the filter."""
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.0)
    pol = rollout.make_policy(env, f"{STUDENT.relative_to(ROOT).as_posix()}:pool=own:model=filt")
    b = env.unwrapped
    obs, _ = env.reset(seed=3)
    other = np.array([0.5, -0.25])
    for k in range(7):
        a_exp = pol(obs)
        assert np.allclose(pol.sent_actions[-1], np.clip(a_exp, -1, 1)) and len(pol.sent_actions) == min(k + 1, 3)
        pol.executed(other)  # someone else drives
        assert np.allclose(pol.sent_actions[-1], other) and len(pol.sent_actions) == min(k + 1, 3)
        assert np.allclose(pol.prev_step[2], other) and np.array_equal(pol.prev_step[0], b.measured_state())
        obs, *_ = env.step(other.astype(np.float32))
    # the filter has seen the transitions with the executed action
    assert len(pol.pf.acc) == 6 and all(np.allclose(a, other) for a in pol.pf.acc)
