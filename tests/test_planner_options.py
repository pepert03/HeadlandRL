"""Planner options from 17 November (experiment 10, round six) and building blocks of the breakdown curve."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

from headland_rl.envs.held_out import sample_reserved  # noqa: E402

STUDENT = ROOT / "runs/F_pert/seed_0/student_best.pt"
needs_models = pytest.mark.skipif(not STUDENT.exists(), reason="trained F_pert student not available")
BASE_SPEC = "pool=0,1:model=filt:hypotheses=2:filt=2:mu_pol=filt:recup=1:manoeuvres=reverse23:particles=64"


def _episode(monkeypatch, spec: str, seed: int = 4, steps: int = 60):
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.5)
    pol = rollout.make_policy(env, f"{STUDENT.relative_to(ROOT).as_posix()}:{spec}")
    obs, _ = env.reset(seed=seed)
    acc = []
    for _ in range(steps):
        a = pol(obs)
        acc.append(np.array(a, dtype=float))
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    return np.array(acc), pol


@needs_models
def test_disabled_or_unreachable_options_change_nothing(monkeypatch):
    ref, _ = _episode(monkeypatch, BASE_SPEC)
    # an impossible clearance threshold is never met: it always replans, as without the option
    a, pol = _episode(monkeypatch, BASE_SPEC + ":lazy=10")
    assert np.array_equal(ref, a) and pol.extra["frac_lazy"] == 0.0
    # an unreachable segment limit with no gear-change cost does not alter any score
    b, _ = _episode(monkeypatch, BASE_SPEC + ":segments=99")
    assert np.array_equal(ref, b)


@needs_models
def test_lazy_cautious_and_opening_options_work(monkeypatch):
    a, pol = _episode(monkeypatch, BASE_SPEC + ":lazy=0.05")
    assert 0.0 <= pol.extra["frac_lazy"] <= 1.0 and pol.n_planes == len(a) // 5 + (len(a) % 5 > 0)
    _, pol = _episode(monkeypatch, BASE_SPEC + ":cautious=1:segments=5:w_switch=0.03:begin=1")
    assert pol.extra["swing_out"] in (0, 1) and pol.cautious and pol.segments == 5


@needs_models
def test_teacher_subset_and_extra(monkeypatch):
    import rollout

    monkeypatch.chdir(ROOT)
    al = STUDENT.relative_to(ROOT).as_posix()
    teachers = rollout.pool(al, "all+E")
    subset = rollout.pool(al, "all+E", subset="s3n7")
    assert len(teachers) == 20 and len(subset) == 7 and subset[0] == teachers[0] and set(subset) <= set(teachers)
    assert subset == rollout.pool(al, "all+E", subset="s3n7") != rollout.pool(al, "all+E", subset="s4n7")
    assert rollout.pool(al, "own", extra="a.zip+b.zip")[1:] == ["a.zip", "b.zip"]


def test_held_out_dynamics_above_level_1():
    rng = np.random.default_rng(0)
    v = [sample_reserved(rng, 2.0) for _ in range(200)]
    assert max(abs(r.steer_offset_deg) for r in v) > 2.0  # extrapolates beyond the level-1 maximum
    assert max(abs(r.steer_offset_deg) for r in v) <= 4.0
    assert min(r.steer_rate_deg_s for r in v if r.steer_rate_deg_s > 0) >= 15.0  # with a reasonable floor


def test_filter_with_other_max_speed():
    from identifier import VehicleFilter

    pf = VehicleFilter(0.1, 0.83, 0.5, n=32)
    assert (pf.v_lim, pf.vr_lim) == (0.83, 0.5)
    # vehicle at half speed: with the command at full it accelerates to 0.415, not 0.83
    pf.v_lim, pf.vr_lim = 0.415, 0.25
    s0 = np.array([0.0, 0.0, 1.57, 0.40, 0.0])
    s1 = np.array([0.0, 0.0405, 1.57, 0.41, 0.0])
    pf.observe(s0, 1, np.array([1.0, 0.0]), s1)
    slow = pf.LL.copy()
    pf2 = VehicleFilter(0.1, 0.83, 0.5, n=32)
    pf2.observe(s0, 1, np.array([1.0, 0.0]), s1)
    assert slow.max() > pf2.LL.max()  # the transition is better explained when the real limit is known
