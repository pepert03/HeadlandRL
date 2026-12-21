"""Tests for experiments 18 (actuator-only base, family with limits) and 19 (feasibility model)."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for d in ("experiments/10_rollout", "experiments/16_hybrid_model", "experiments/19_feasibility"):
    sys.path.insert(0, str(ROOT / d))

STUDENT = ROOT / "runs/F_pert/seed_0/student_best.pt"


def _feasible_weights(bias: float) -> dict:
    """A network that looks at nothing: the probability is sigmoid(bias)."""
    from feasibility import N_FEATURES

    return {"mu": np.zeros(N_FEATURES), "sd": np.ones(N_FEATURES), "W1": np.zeros((N_FEATURES, 4)), "b1": np.zeros(4),
            "W2": np.zeros((4, 4)), "b2": np.zeros(4), "W3": np.zeros((4, 1)), "b3": np.array([bias])}


def test_feasibility_model_learns_rule_and_averages_over_filter():
    """The feasibility model learns a simple rule (it fits if the headland is wider than 1.3 turning radii) and,
    with a filter, gives the weighted mean of each particle's probability."""
    pytest.importorskip("torch")
    from feasibility import FeasibilityModel, train_latent, features

    rng = np.random.default_rng(0)
    n = 3000
    hw, rs, nl = rng.uniform(4, 9, n), rng.uniform(2, 3, n), rng.integers(1, 4, n)
    L, dm = rng.uniform(1.4, 2.2, n), np.radians(rng.uniform(22, 38, n))
    y = (hw / (L / np.tan(dm)) > 1.3).astype(float)
    m = FeasibilityModel(train_latent(features(hw, rs, nl, L, dm), y, epochs=40))
    p = m.prob(hw, rs, nl, L, dm)
    assert ((p > 0.5) == (y > 0.5)).mean() > 0.95
    assert m.prob(9.0, 2.5, 1, 1.5, np.radians(38)) > 0.9 > 0.1 > m.prob(4.0, 2.5, 1, 2.2, np.radians(22))

    # two-particle filter: an agile one with weight 0.25 and a clumsy one with weight 0.75
    lo, w = np.array([1.4, 22.0, 0.1, 0.1]), np.array([0.8, 16.0, 1.0, 1.0])
    pf = types.SimpleNamespace(lo=lo, w=w, U=np.array([[0.1, 1.0, 0.5, 0.5], [1.0, 0.0, 0.5, 0.5]]),
                               weights=lambda: np.array([0.25, 0.75]))
    crop = types.SimpleNamespace(headland_width=6.0, row_spacing=2.5, n_lanes=1, end_angle_deg=0.0)
    p1 = m.prob(6.0, 2.5, 1, 1.48, np.radians(38.0))
    p2 = m.prob(6.0, 2.5, 1, 2.2, np.radians(22.0))
    assert np.isclose(m.prob_filter(crop, pf), 0.25 * p1 + 0.75 * p2)


def test_quorum_only_where_infeasible():
    """With the feasibility model (experiment 19), the pos_q quorum is only required if the probability is
    below pos_uq; above it, the scores do not change."""
    import rollout

    S = np.array([[2.2, 2.1, 2.3, 0.4, 0.3],   # ends well with 3 of 5
                  [0.7, 0.7, 0.7, 0.7, 0.7]])  # stop
    ex = S >= 2.0

    def pol(p):
        base = types.SimpleNamespace(measured_state=lambda: np.array([0.0, 0.0, 0.0, 0.5, 0.0]))
        return types.SimpleNamespace(quorum=0, quorum_stopped=False, base=base, feasibility=object(), p_pos=p,
                                     pos_uq=0.5, pos_q=4)

    f = rollout.RolloutPolicy._with_quorum
    assert np.array_equal(f(pol(0.8), S, ex), S)
    R = f(pol(0.2), S, ex)
    assert np.allclose(R[0], [0.5, 0.5, 0.5, 0.4, 0.3]) and np.array_equal(R[1], S[1])
    assert R[1].mean() > R[0].mean()  # with the manoeuvre in doubt, stopping comes out ahead


@pytest.mark.skipif(not STUDENT.exists(), reason="trained F_pert student not available")
@pytest.mark.parametrize("bias, veto", [(-9.0, True), (9.0, False)])
def test_planner_with_feasibility_model(monkeypatch, bias, veto):
    """pos_uv: if the model says the manoeuvre is impossible, the planner does not start; if it says it is
    possible, it drives as usual. In both cases it records the probability in episodes.csv."""
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)
    rel = Path(f"runs/posible19/_prueba_{int(veto)}.npz")
    (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / rel, **_feasible_weights(bias))
    try:
        env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.5)
        pol = rollout.make_policy(env, f"{STUDENT.relative_to(ROOT).as_posix()}:pool=own:model=filt:"
                                       f"mu_pol=filt:hypotheses=4:feasibility={rel.as_posix()}:pos_uq=0.5:pos_uv=0.3")
        obs, _ = env.reset(seed=7)
        x0 = env.unwrapped._state[:2].copy()
        for _ in range(30):
            obs, _, term, trunc, _ = env.step(pol(obs))
            if term or trunc:
                break
        moved = float(np.hypot(*(env.unwrapped._state[:2] - x0)))
        if veto:
            assert moved < 0.02 and pol.choice == ("stop", 0) and pol.extra["frac_veto"] == 1.0
            assert pol.extra["p_feasible"] < 0.01
        else:
            assert moved > 0.3 and pol.extra["frac_veto"] == 0.0 and pol.extra["frac_cautious"] == 0.0
            assert pol.extra["p_feasible"] > 0.99
    finally:
        (ROOT / rel).unlink()


def test_actuator_only_basis_keeps_current_motion(tmp_path):
    """Base.load(cin=False) (experiment 18): position and heading are corrected exactly as today (hand-written
    functions); the speed and steering response, with the network."""
    from basis import Base

    rng, k = np.random.default_rng(1), 3
    weights = {"K1": rng.normal(0, 0.5, (4, 8)), "k1": np.zeros(8), "K2": rng.normal(0, 0.5, (8, k)), "k2": np.zeros(k),
             "A1": rng.normal(0, 0.5, (7, 8)), "a1": np.zeros(8), "A2": rng.normal(0, 0.5, (8, k)), "a2": np.zeros(k),
             "prior_pos": np.full(2 * k, 400.0), "prior_rumbo": np.full(k, 3000.0),
             "prior_v": np.full(7 + k, 1e4), "prior_d": np.full(7 + k, 1e4), "sigma_pos": 0.02, "sigma_rumbo": 0.01,
             "sigma_d": 0.03}
    f = tmp_path / "base.npz"
    np.savez(f, **weights)
    b, hand, whole = Base.load(f, 0.1, 0.83, cin=False), Base.hand_only(0.1, 0.83), Base.load(f, 0.1, 0.83)
    T = 60
    za, zk, Y = rng.normal(0, 0.5, (T, 7)), rng.normal(0, 0.5, (T, 4)), rng.normal(0, 0.01, (T, 5))
    p_base, p_hand, p_whole = b.posterior(za, zk, Y), hand.posterior(za, zk, Y), whole.posterior(za, zk, Y)
    for r in ("pos", "heading"):
        assert np.allclose(p_base[r][0], p_hand[r][0]) and np.allclose(p_base[r][1], p_hand[r][1])
    for r in ("v", "d"):
        assert np.allclose(p_base[r][0], p_whole[r][0]) and len(p_base[r][0]) == 7 + k and len(p_hand[r][0]) == 0
    assert b.kk == 0 and b.ka == k and b.sigma["d"] == 0.03 and b.sigma["pos"] == hand.sigma["pos"]


def test_family_with_limits():
    """LimitEffectFamily (experiment 18): the steering turns no faster than its rate limit and does not exceed its end
    stop on either side, speed does not exceed its own limit, and with no limit active it is exactly the usual
    family."""
    from family import EffectFamily, LimitEffectFamily

    k = 200
    sim = types.SimpleNamespace(v=np.zeros(k), d=np.zeros(k), d_lim=np.full(k, 0.5), v_rev=0.5, v_max=0.83,
                                a_v=np.full(k, 0.3), dt=0.1, gear=np.ones(k))
    fam = LimitEffectFamily(k, np.random.default_rng(3), 0.83, record=False)
    assert np.isfinite(fam.rate).sum() > 20 and (fam.lim_i > 0).sum() > 20 and (fam.top_f > 0).sum() > 20
    assert fam.lim_i.max() <= 0.3 and np.degrees(fam.rate[np.isfinite(fam.rate)]).min() >= 12.0
    v_t, d_cmd, a_d = np.full(k, 0.83), np.full(k, 0.5), np.full(k, 0.9)
    for _ in range(80):
        v_a, d_a = fam.actuators(sim, sim.v, sim.d, v_t, d_cmd, a_d)
        assert (np.abs(d_a - sim.d) <= fam.rate * sim.dt + 1e-12).all()
        sim.v, sim.d = v_a, d_a
    assert (sim.d <= 0.5 * (1.0 - fam.lim_i) + 1e-12).all() and (sim.v <= 0.83 * (1.0 - fam.top_f) + 1e-12).all()
    from simulator import D_ABS

    command = 0.5 * (1.0 + fam.g_d) * (1.0 + fam.c_d * 0.5 / D_ABS)  # what each copy actually requests
    with_stop = (fam.lim_i > 0.05) & (command > 0.5 * (1.0 - fam.lim_i) + 0.02) & (fam.q_d == 0)
    assert with_stop.sum() > 5
    assert np.allclose(sim.d[with_stop], 0.5 * (1.0 - fam.lim_i[with_stop]), atol=1e-3)

    # same copies without limits: the usual family, number for number
    a, b = EffectFamily(k, np.random.default_rng(3), 0.83, record=False), LimitEffectFamily(k, np.random.default_rng(3), 0.83,
                                                                                    record=False)
    b.lim_i[:], b.lim_d[:], b.rate[:], b.top_f[:], b.top_r[:] = 0.0, 0.0, np.inf, 0.0, 0.0
    sim.v, sim.d = np.full(k, 0.2), np.full(k, 0.1)
    ra, rb = a.actuators(sim, sim.v, sim.d, v_t, -d_cmd, a_d), b.actuators(sim, sim.v, sim.d, v_t, -d_cmd, a_d)
    assert np.array_equal(ra[0], rb[0]) and np.array_equal(ra[1], rb[1])
