"""Hybrid solution: classical tracker (Hybrid A* + rear-wheel feedback) + learned policy.

The learned and the classical policies fail on different scenarios (9 November): if the one that
succeeds were used in each scenario, 80 % would be completed, against 57 % and 66 %.

HybridPolicy drives with the classical method and hands control over to the learned policy (with no
way back) when any of these triggers occurs, fixed BEFORE looking at the exam:
  - no_plan:  (no plan) Hybrid A* finds no path (the classical method would stay stopped until time-out);
  - stuck:  (stuck) in the last 6 s the vehicle has not moved more than 0.15 m;
  - off_path:  (off path) it has used up the replans and is still more than replan_dev from the path;
  - alarm:    (alarm, optional) the real-motion alarm (experiment 02) exceeds its threshold for
               `patience` steps: the vehicle does not behave like the model the classical method uses.
Optionally, a selector decides at the start who drives (see selector.py).

  uv run python scripts/evaluate_regimes.py --model hybrid:real:runs/E_pert/seed_0/best_model.zip \
      --config configs/train_E_pert.yaml --workers 8
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "07_benchmark"))
sys.path.insert(0, str(HERE.parent / "02_safety_monitor"))

import classical  # noqa: E402

STALL_S, STALL_M = 6.0, 0.15


def load_rl(path: str):
    """Policy obs -> action: an SB3 .zip (oracle) or an F student .pt (map geometry)."""
    if path.endswith(".pt"):
        from headland_rl.adaptation import load_student

        return load_student(path, True)
    from stable_baselines3 import PPO

    m = PPO.load(path, device="cpu")
    return lambda obs: m.predict(obs, deterministic=True)[0]


class HybridPolicy:
    def __init__(self, env, vehicle: str, rl_path: str, phys_path: str | None = None,
                 alarm_thr: float = 0.2, patience: int = 3, selector=None):
        self.env = env
        self.tracker = classical.make_policy(env, vehicle=vehicle)
        self.rl = load_rl(rl_path)
        self.selector = selector
        self.monitor = None
        if phys_path:  # real-motion alarm: needs the estimate of an F student
            from monitor import PhysicalMonitor

            assert rl_path.endswith(".pt"), "the alarm uses the student's estimate: --model with a .pt"
            self.monitor = PhysicalMonitor(self.rl, phys_path)
        self.alarm_thr, self.patience = alarm_thr, patience
        self.stats: dict[str, int] = {}
        self._reset()

    def _reset(self) -> None:
        self.mode = "classical"
        self.trigger = None
        self.positions: deque = deque(maxlen=int(round(STALL_S / self.env.unwrapped.dt)) + 1)
        self.over = 0
        if self.monitor is not None:
            self.monitor.reset()

    def _switch(self, why: str) -> None:
        self.mode, self.trigger = "rl", why
        self.stats[why] = self.stats.get(why, 0) + 1

    def _off_path(self) -> bool:
        t = self.tracker
        if not t.segs or t.k >= len(t.segs) or t.n_replans < t.max_replans:
            return False
        x, y = self.env.unwrapped._state[:2]
        pts = t.segs[t.k][0]
        return float(np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y))) > t.replan_dev

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        base = self.env.unwrapped
        if base._steps == 0:
            self._reset()
            a = self.tracker(obs)  # first planning: the selector decides with that plan
            if self.selector is not None and self.selector(self.env, self.tracker) == "rl":
                self._switch("selector")
        elif self.mode == "classical":
            a = self.tracker(obs)
        if self.mode == "classical":
            self.positions.append(base._state[:2].copy())
            if self.tracker.segs == []:
                self._switch("no_plan")
            elif len(self.positions) == self.positions.maxlen and np.hypot(*(self.positions[-1] - self.positions[0])) < STALL_M:
                self._switch("stuck")
            elif self._off_path():
                self._switch("off_path")
            elif self.monitor is not None:
                s = self.monitor.update(obs, a)
                self.over = self.over + 1 if (np.isfinite(s) and s > self.alarm_thr) else 0
                if self.over >= self.patience:
                    self._switch("alarm")
            if self.mode == "classical":
                return a
        return self.rl(obs)


def make_policy(env, spec: str) -> HybridPolicy:
    """spec = '<real|nominal>:<policy .zip|.pt>[:physical=<predictor.pt>][:threshold=<x>][:selector=<json>]'."""
    parts = spec.split(":")
    vehicle, rl_path = parts[0], parts[1]
    kw = dict(p.split("=", 1) for p in parts[2:])
    selector = None
    if kw.get("selector"):
        from selector import Selector

        selector = Selector.load(kw["selector"])
    return HybridPolicy(env, vehicle, rl_path, phys_path=kw.get("physical"),
                        alarm_thr=float(kw.get("threshold", 0.2)), selector=selector)
