"""Residual RL on top of the classical tracker (experiment 09, step 3).

At each step the classical tracker (rear-wheel feedback, classical.py) computes its command a_c and the
policy sees the environment observation plus a_c and the tracking errors. Its action r is a
CORRECTION: the vehicle receives clip(a_c + scale * r, -1, 1). With r = 0 it drives exactly like the
classical method, so learning starts from its 66 % and only has to learn to correct.

Path followed by the tracker:
  - training: the library's guide path (the same one used for backplay and the reward), without
    planning; "replanning" means re-projecting onto it. Backplay starts mid-path: the tracker
    looks for the closest point in position and orientation.
  - exam (no guide path): it plans with Hybrid A* with a margin, like the classical solution.

With `plans:` (plan_margins.py) training follows the precomputed plan WITH MARGIN of each
library scenario, as in the exam; the guide path without margin is only used if there is no plan.

With `replan: true` only the initial plan comes from the file; when it deviates, the tracker replans
with Hybrid A* from where it is, as in the exam. Without it, it only re-projects onto the plan, and the base
command is much worse than in the exam (40 % against 57 % with unmodelled dynamics 0.5; zero_baseline.py).

Enabled with `residual: {scale: 0.5, vehicle: real, plans: data/libraries/joint_v1_plans.npz}`
in the config (build_env wraps it).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "07_benchmark"))

import classical  # noqa: E402

N_FEAT = 8  # classical command (2), lateral error, heading error, curvature, distance to the end, direction, has plan


class GuideTracker(classical.PathTrackerPolicy):
    """Classical tracker that, if there is a guide path, follows it instead of planning."""

    def __init__(self, env, vehicle: str = "real", replan_astar: bool = False, **kw):
        super().__init__(env, vehicle=vehicle, **kw)
        self.path: np.ndarray | None = None
        self.replan_astar = replan_astar  # replans with Hybrid A*, as in the exam

    def _replan(self) -> None:
        if self.path is None or len(self.path) < 2 or (self.replan_astar and self.n_replans > 0):
            return super()._replan()
        self.segs = [(pts, d, classical._curvature(pts)) for pts, d in classical.split_segments(self.path)]
        self.margin_used = None
        # closest point in position and orientation (in 3-segment manoeuvres the path crosses itself)
        x, y, th = self.env.unwrapped._state[:3]
        best = (math.inf, 0, 0)
        for k, (pts, _, _) in enumerate(self.segs):
            dth = np.abs(np.arctan2(np.sin(pts[:, 2] - th), np.cos(pts[:, 2] - th)))
            c = np.hypot(pts[:, 0] - x, pts[:, 1] - y) + 0.5 * dth
            j = int(np.argmin(c))
            if c[j] < best[0]:
                best = (float(c[j]), k, j)
        _, self.k, self.idx = best

    def features(self) -> np.ndarray:
        """Tracking errors with respect to the current path point (0 if there is no plan)."""
        if not self.segs or self.k >= len(self.segs):
            return np.zeros(N_FEAT - 2, np.float32)
        x, y, th = self.env.unwrapped._state[:3]
        pts, d, kap = self.segs[self.k]
        j = min(self.idx, len(pts) - 1)
        px, py, pth = pts[j]
        e = -(x - px) * math.sin(pth) + (y - py) * math.cos(pth)
        e_th = math.atan2(math.sin(th - pth), math.cos(th - pth))
        dist_end = math.hypot(pts[-1, 0] - x, pts[-1, 1] - y)
        return np.array([np.clip(e, -2, 2), e_th, np.clip(kap[j], -2, 2), min(dist_end, 10.0), d, 1.0],
                        np.float32)


class ResidualTracker(gym.Wrapper):
    """Action = classical tracker command + scale * policy correction (actions in [-1, 1])."""

    def __init__(self, env: gym.Env, scale: float = 0.5, vehicle_params: str = "real", train_replans: int = 3,
                 plans: str | None = None, replan: bool = False):
        super().__init__(env)
        self.plans = None
        if plans:
            d = np.load(Path(__file__).resolve().parents[2] / plans)
            self.plans = (d["poses"].astype(np.float64), d["offsets"])
        self.scale = float(scale)
        self.tracker = GuideTracker(env, vehicle=vehicle_params, replan_astar=replan)
        self.train_replans = train_replans
        lo = np.concatenate([env.observation_space.low, np.full(N_FEAT, -10.0, np.float32)])
        hi = np.concatenate([env.observation_space.high, np.full(N_FEAT, 10.0, np.float32)])
        self.observation_space = spaces.Box(lo, hi, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._a_c = np.zeros(2, np.float32)

    def _obs(self, obs: np.ndarray) -> np.ndarray:
        self._a_c = np.asarray(self.tracker(obs), np.float32)
        return np.concatenate([obs, self._a_c, self.tracker.features()]).astype(np.float32)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        base = self.env.unwrapped
        ref = base._ref_override
        # with a guide path (training) that path is followed; without it (exam), Hybrid A* with a margin
        path = ref if ref is not None and len(ref) > 1 else None
        if path is not None and self.plans is not None and base._scenario_idx >= 0:
            poses, offsets = self.plans
            i = base._scenario_idx
            if i + 1 < len(offsets) and offsets[i + 1] - offsets[i] > 1:
                path = poses[offsets[i]:offsets[i + 1]]
        self.tracker.path = path
        self.tracker.max_replans = self.train_replans if self.tracker.path is not None else 3
        self.tracker.segs = None
        return self._obs(obs), info

    def step(self, action):
        a = np.clip(self._a_c + self.scale * np.clip(np.asarray(action, np.float32), -1, 1), -1, 1)
        obs, r, term, trunc, info = self.env.step(a)
        return self._obs(obs), r, term, trunc, info
