"""Experiment 33: the stop rule of the world-model ensemble (experiments/21_latent/stop_rule.py) and its
selection from traces (experiments/33_latent_stop/choose.py). The first two parts do not use torch."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/21_latent"))
sys.path.insert(0, str(ROOT / "experiments/33_latent_stop"))

import choose as el  # noqa: E402
from stop_rule import ABANDON, NO_START, CONTINUE, StopRule, first_trigger  # noqa: E402


def _episodes(n=300, run_seed=0):
    """Toy traces: impossible scenarios have a lower score and more imagined collisions."""
    rng = np.random.default_rng(run_seed)
    eps = []
    for i in range(n):
        feasibility = bool(rng.random() < 0.7)
        T = int(rng.integers(3, 40))
        score = rng.normal(15.0 if feasibility else -8.0, 12.0, T).round(2)
        collision = rng.binomial(3, 0.05 if feasibility else 0.4, T)
        completes = feasibility and rng.random() < 0.9
        eps.append(dict(exam="dev_set_v2" if i % 2 else "dev_edge_v1", cond=("mj1", "mj2", "mj1s")[i % 3], id=i,
                        feasibility=feasibility, regimen="x", completes=bool(completes), collides=bool(not completes and rng.random() < 0.6),
                        score=score, collision=collision))
    return eps


def test_default_options_leave_rule_unchanged():
    """veto and abort alone do what latent.py did in experiments 27 to 31."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        score = rng.normal(0, 10, int(rng.integers(1, 30)))
        veto, abort = float(rng.normal(0, 5)), float(rng.normal(-8, 5))
        before = (-1, CONTINUE)
        for i, v in enumerate(score):  # the previous code: u = veto if t0 else abort; stop if score < u
            if v < (veto if i == 0 else abort):
                before = (i, NO_START if i == 0 else ABANDON)
                break
        assert first_trigger(StopRule(veto=veto, abort=abort), score, np.zeros(len(score), int)) == before
    assert not StopRule().active_ and StopRule(collision=2).active_
    assert first_trigger(StopRule(), [-100.0, -100.0], [3, 3]) == (-1, CONTINUE)


def test_persistence_and_imagined_collision():
    score = [5, -9, 5, -9, -9, -9, 5]
    assert first_trigger(StopRule(abort=-5), score, [0] * 7) == (1, ABANDON)
    assert first_trigger(StopRule(abort=-5, persists=2), score, [0] * 7) == (4, ABANDON)
    assert first_trigger(StopRule(abort=-5, persists=3), score, [0] * 7) == (5, ABANDON)
    assert first_trigger(StopRule(abort=-5, persists=4), score, [0] * 7) == (-1, CONTINUE)
    # the streak counts from the first decision, but abandoning is only possible from the second one
    assert first_trigger(StopRule(abort=-5, persists=2), [-9, -9, 5], [0] * 3) == (1, ABANDON)
    assert first_trigger(StopRule(abort=-5), [-9, 5, 5], [0] * 3) == (-1, CONTINUE)
    ch = [0, 1, 2, 2, 3, 0, 0]
    assert first_trigger(StopRule(collision=2), [5] * 7, ch) == (2, ABANDON)
    assert first_trigger(StopRule(collision=2, crash_k=3), [5] * 7, ch) == (4, ABANDON)
    assert first_trigger(StopRule(collision=3, crash_k=2), [5] * 7, ch) == (-1, CONTINUE)
    assert first_trigger(StopRule(collision=1), [5, 5], [1, 0]) == (0, NO_START)  # at the first decision it means not starting


def test_table_count_matches_evaluation_rule():
    eps = _episodes()
    fv, combos_a, fa, fc = el.tables(eps)
    rng = np.random.default_rng(2)
    for _ in range(60):
        iv, ia, ic = int(rng.integers(len(el.VETOES))), int(rng.integers(len(combos_a))), int(rng.integers(len(el.COLLISIONS)))
        (u, k), (m, kc) = combos_a[ia], el.COLLISIONS[ic]
        r = dict(veto=el.VETOES[iv], abort=u, persists=k, collision=m, crash_k=kc)
        triggered = np.array([d[0] >= 0 for d in el.apply_rule(eps, r)])
        assert np.array_equal(triggered, fv[iv] | fa[ia] | fc[ic]), r


def test_select_respects_budget_and_sorts_by_infeasible_collisions():
    eps = _episodes(400, run_seed=3)
    budget = {"no_noise": 4, "with_noise": 2}
    rules = el.choose(eps, budget)
    assert rules and all(r["lost_no_noise"] <= 4 and r["lost_noise"] <= 2 for r in rules)
    assert all(a["n_crashes_infeas"] <= b["n_crashes_infeas"] for a, b in zip(rules, rules[1:]))
    best = rules[0]
    d = el.apply_rule(eps, best)
    dev = lambda e: e["exam"] == "dev_set_v2" and e["feasibility"] and e["completes"]
    assert sum(dev(e) and e["cond"] in el.NO_NOISE and x[0] >= 0 for e, x in zip(eps, d)) == best["lost_no_noise"]
    assert sum(e["collides"] and not e["feasibility"] and x[0] < 0 for e, x in zip(eps, d)) == best["n_crashes_infeas"]
    bare = sum(e["collides"] and not e["feasibility"] for e in eps)
    assert best["n_crashes_infeas"] < bare
    # with a larger budget it cannot get worse, and the options are written as the evaluation reads them
    assert el.choose(eps, {"no_noise": 40, "with_noise": 20})[0]["n_crashes_infeas"] <= best["n_crashes_infeas"]
    assert el.text(dict(veto=-3.0, abort=-20.0, persists=2, collision=2, crash_k=1)) == "veto=-3:abort=-20:persists=2:collision=2"
    assert set(el.summary(eps, best)) == {"dev_edge_v1/no_noise", "dev_edge_v1/with_noise", "dev_set_v2/no_noise", "dev_set_v2/with_noise"}


# ------------------------------------------------------------------ with torch (run on CESGA)
def test_imagined_termination_reports_when_and_how():
    torch = pytest.importorskip("torch")
    from tdmpc import Agent, Cfg

    torch.manual_seed(0)
    ag = Agent(Cfg(hidden=32, latent=32, action_repeat=5, residual=True, w_end=5.0))
    z = ag.encode(torch.randn(4, ag.cfg.obs_dim))
    a = torch.zeros(4, 2)
    with torch.no_grad():
        ag.term[-1].bias.fill_(-50.0)  # never predicts termination
        step, r = ag.imagined_termination(z, a, 6)
        assert step.tolist() == [-1] * 4 and r.abs().sum() == 0
        ag.term[-1].bias.fill_(50.0)  # always: it ends at the first decision, with that decision's reward
        step, r = ag.imagined_termination(z, a, 6)
        assert step.tolist() == [0] * 4
        assert torch.allclose(r, ag.reward(z, a))
    assert ag.imagined_termination(z, a, 0)[0].tolist() == [-1] * 4


def test_trace_does_not_change_driving_and_new_rule_stops(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    import os

    sys.path.insert(0, str(ROOT / "src"))
    from headland_rl.config import build_env, load_config
    from latent import make_policy
    from tdmpc import Agent, Cfg

    monkeypatch.chdir(ROOT)
    torch.manual_seed(0)
    for s in range(2):
        torch.save(Agent(Cfg(hidden=32, latent=32, action_repeat=5, residual=True, w_end=5.0, mem=8)).weights(), tmp_path / f"m{s}.pt")
    env = build_env(load_config("configs/train_lat_mj.yaml"))
    rel = os.path.relpath(tmp_path, ROOT).replace("\\", "/")
    base = f"{rel}/m0.pt+{rel}/m1.pt:plan=0:im=4:pick=min"

    def drive(spec, steps=40):
        pol = make_policy(env, spec)
        obs, _ = env.reset(seed=3)
        acc = []
        for _ in range(steps):
            a = pol(obs)
            acc.append(np.array(a, dtype=np.float64))
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        return pol, np.array(acc)

    p0, a0 = drive(base)
    p1, a1 = drive(base + ":trace=1")
    assert np.array_equal(a0, a1) and "tr_score" not in p0.extra
    n = int(p1.extra["n_dec"])
    assert n == -(-len(a1) // 5) and n >= 2  # one decision every 5 simulator steps
    assert len(p1.extra["tr_score"].split(";")) == n == len(p1.extra["tr_crash"]) == len(p1.extra["tr_min"].split(";"))
    assert abs(float(p1.extra["tr_score"].split(";")[0]) - p1.extra["v0"]) < 0.006
    assert set(p1.extra["tr_crash"]) <= set("012")
    # a rule that always fires: at the third decision with persists=2 (the streak counts from the first)
    p2, a2 = drive(base + ":abort=1e9:persists=2:trace=1")
    assert p2.extra["aborted"] == 1 and int(p2.extra["n_dec"]) == 2 and np.array_equal(a2[:5], a0[:5])
    assert np.all(a2[5:, 0] == 0.0)
    # the same rule, evaluated on the trace without the rule, stops at the same decision
    from stop_rule import StopRule, first_trigger

    score = [float(x) for x in p1.extra["tr_score"].split(";")]
    ch = [int(x) for x in p1.extra["tr_crash"]]
    assert first_trigger(StopRule(abort=1e9, persists=2), score, ch) == (1, 2)
