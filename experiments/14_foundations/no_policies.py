"""Imagining without learned policies (experiment 14, part B).

The planner of experiment 10 with a CLASSICAL pool instead of networks: the candidates are the tracker of
`experiments/07_benchmark/classical.py` on several Hybrid A* plans, plus the option to stop. Everything else is as
in the best model: the particle filter identifies the vehicle while driving, each candidate is imagined to the end
with the most likely vehicle and with M filter samples, and the one with the best mean score is followed.
It measures how much of the result of experiment 10 is due to the learned policies and how much to imagining
with the identified vehicle.

Every `every` steps:
  1. the filter is updated; the tracker and Hybrid A* use the most likely vehicle;
  2. the current plans (each from the point of the plan the vehicle has reached) and stopping are imagined;
  3. if stopping is best, the vehicle is stopped and budget remains, it REPLANS from where it is with the
     identified vehicle (the classical "back up and retry": Hybrid A* decides whether to reverse).
Plans at each replan: with minimum clearance 0, 0.10 and 0.20 m (up to 5 segments; if there is no path with
one clearance the next is not tried) and one forward-only (bulb turn).

Nothing is tuned on the exam: the tracker gains are those of 5 November (training library) and the rest copies
experiment 10 (decision every 0.5 s, 4 filter samples, hysteresis 0.05, lazy mode 0.05). `max_replan` and
`wait` were fixed in advance (README).

  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 --workers 16 \
      --eval-set data/eval/eval_set_v2.json --model "no_policies:hypotheses=4:residual=1" --outdir runs/robustness/no_policies/base
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _d in ("experiments/07_benchmark", "experiments/10_rollout", "src"):
    sys.path.insert(0, str(ROOT / _d))

from classical import TRACKER_PARAMS, _curvature, tracker_command, split_segments  # noqa: E402
from identifier import VehicleFilter  # noqa: E402
from simulator import COLLISION, D_ABS, SUCCESS, ALIVE, BatchSim  # noqa: E402

from headland_rl.classical.hybrid_astar import plan  # noqa: E402
from headland_rl.envs.params import EpisodeParams, VehicleParams  # noqa: E402

VEH_ROWS = ("L", "delta_max", "tau_v", "tau_delta")


@dataclass
class Plan:
    """A Hybrid A* plan split into segments, and where the tracker is on it (segment k, point idx)."""
    segs: list
    name: str
    k: int = 0
    idx: int = 0


class ClassicalPlanner:
    def __init__(self, env, every: int = 5, hypotheses: int = 4, particles: int = 512, sens: float = 0.0,
                 horizon: int = 300, hysteresis: float = 0.05, lazy: float = 0.05, residual: int = 0,
                 max_replan: int = 6, wait: int = 20, margins: tuple[float, ...] = (0.0, 0.10, 0.20),
                 bulb: int = 1, max_exp: int = 200_000, steer_pen: float = 2.0):
        """max_replan: replans per episode on top of the initial plan; wait: minimum steps between two.
        sens: sensor noise the filter assumes known (as in experiment 10). residual=1: the internal simulator
        adds the correction learned while driving (as in the seventh round)."""
        from headland_rl.envs.held_out import NOMINAL_SENSOR

        self.env, self.base = env, env.unwrapped
        b = self.base
        self.every, self.hypotheses, self.horizon = int(every), int(hypotheses), int(horizon)
        self.hysteresis, self.lazy, self.residual = float(hysteresis), float(lazy), bool(int(residual))
        self.max_replan, self.wait = int(max_replan), int(wait)
        self.margins, self.bulb = tuple(margins), bool(int(bulb))
        self.max_exp, self.steer_pen = int(max_exp), float(steer_pen)
        self.pf = VehicleFilter(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges, n=int(particles),
                                 noise=NOMINAL_SENSOR.scaled(float(sens)).as_tuple_si() if sens else None)
        self.extra: dict = {}

    # ------------------------------------------------------------------ episode
    def _reset(self) -> None:
        b = self.base
        seed = abs(hash(tuple(round(float(v), 6) for v in b.params.as_privileged_vector()))) % (2 ** 32)
        self.pf.rng = np.random.default_rng(seed + 1)
        self.pf.reset()
        self.pf.v_lim, self.pf.vr_lim = b.params.vehicle.v_max, b.params.vehicle.v_rev_max
        self.plans: list[Plan] = []
        self.choice: Plan | None = None
        self.hip, self.correction, self.veh = None, None, None
        self.n_planes = self.n_replans = self.n_lazy = self.n_changes = self.steps_stopped = 0
        self.t_replan = -10 ** 9
        self.no_guide_path = None  # (pose, turning radius) of the last attempt without a path: not repeated identically
        self.t_plan_s = self.t_astar_s = 0.0
        self.sent_actions: list = []
        self.prev_step = None

    def _model(self, h: dict) -> VehicleParams:
        """Vehicle the tracker and Hybrid A* believe they drive: the vehicle sheet (size, speeds) with the
        most likely effective wheelbase, maximum steering and delays according to the filter."""
        return replace(self.base.params.vehicle, L=float(h["L"]), delta_max_deg=math.degrees(float(h["delta_max"])),
                       tau_v=float(h["tau_v"]), tau_delta=float(h["tau_delta"]))

    def _replan(self) -> None:
        """New plans from the current pose with the identified vehicle; they replace the previous ones."""
        b = self.base
        t0 = time.perf_counter()
        start = np.array(b.measured_state()[:3], dtype=float)
        p = EpisodeParams(vehicle=self.veh, crop=b.params.crop)
        new_items: list[Plan] = []
        for m in self.margins:
            poses, _ = plan(p, start=start, max_exp=self.max_exp, max_segments=5, margin=m, steer_pen=self.steer_pen)
            if poses is None or len(poses) < 2:
                break  # with more clearance there will be no path either
            new_items.append(self._plan(poses, f"m{m:g}"))
        if self.bulb and new_items:
            poses, _ = plan(p, start=start, max_exp=self.max_exp // 4, max_segments=1, margin=0.10,
                            steer_pen=self.steer_pen)
            if poses is not None and len(poses) > 1:
                new_items.append(self._plan(poses, "bulb"))
        self.no_guide_path = None if new_items else (start, self.veh.r_min)
        self.plans, self.choice = new_items, None
        self.t_replan = b._steps
        self.t_astar_s += time.perf_counter() - t0

    @staticmethod
    def _plan(poses: np.ndarray, name: str) -> Plan:
        return Plan([(pts, d, _curvature(pts)) for pts, d in split_segments(poses)], name)

    def _can_replan(self) -> bool:
        b = self.base
        if self.n_replans >= self.max_replan or b._steps - self.t_replan < self.wait:
            return False
        if abs(b.measured_state()[3]) > 0.05:  # replanning happens while stopped, as in the classical one
            return False
        if self.no_guide_path is not None:
            # the last attempt found no path: only retry if the vehicle has moved or the filter has
            # changed its mind about how sharply it turns
            pose, r = self.no_guide_path
            moved = math.hypot(*(b.measured_state()[:2] - pose[:2])) > 0.3
            if not moved and abs(self.veh.r_min - r) < 0.03 * r:
                return False
        return True

    # ------------------------------------------------------------------ imagine
    def _norm(self, v: float, delta: float) -> tuple[float, float]:
        veh = self.base.params.vehicle
        return (v / veh.v_max if v >= 0 else v / veh.v_rev_max), delta / D_ABS

    def _simulate(self, candidates: list, H: int) -> tuple[np.ndarray, np.ndarray]:
        """Score (K, nh) and success (K, nh) of each candidate (a Plan, or None = stop) with each imagined vehicle.
        Same score as experiment 10: success (2 + clearance) > unfinished (0.5-1) > collision (0-0.5)."""
        b, hypotheses = self.base, self.hip
        K, nh = len(candidates), len(hypotheses)
        sim = BatchSim(EpisodeParams(vehicle=b.params.vehicle, crop=b.params.crop), b.dt, b.max_steps, b._cur_pos,
                      b._cur_ang, b.min_gear_time, (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        sim.correction = self.correction

        def row(c):
            return np.tile([float(h[c]) for h in hypotheses], K)

        un = {c: row(c) for c in hypotheses[0] if c not in VEH_ROWS + ("clearance",)}
        sim.load(K * nh, b.measured_state(), b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches,
                   un=un, commands=np.array(self.sent_actions[-3:]) if self.sent_actions else None, clearance=row("clearance"),
                   veh={c: row(c) for c in VEH_ROWS})
        kk = np.repeat([c.k if c is not None else 0 for c in candidates], nh)
        ii = np.repeat([c.idx if c is not None else 0 for c in candidates], nh)
        a = np.zeros((K * nh, 2))
        for _ in range(H):
            alive_items = np.flatnonzero(sim.status == ALIVE)
            if len(alive_items) == 0:
                break
            still_items = True  # all live ones have finished their plan (or are stop) and are stopped: nothing changes any more
            a[:] = 0.0
            for r in alive_items:
                c = candidates[r // nh]
                if c is None:
                    a[r, 1] = min(max(sim.d[r] / D_ABS, -1.0), 1.0)
                elif kk[r] < len(c.segs):
                    v, d, kk[r], ii[r], _ = tracker_command((sim.x[r], sim.y[r], sim.th[r], sim.v[r], sim.d[r]),
                                                           c.segs, int(kk[r]), int(ii[r]), self.veh, **TRACKER_PARAMS)
                    a[r] = self._norm(v, d)
                    still_items = False
                if abs(sim.v[r]) > 1e-3:
                    still_items = False
            if still_items:
                break
            sim.step(a)
        ex, ch = sim.status == SUCCESS, sim.status == COLLISION
        s = 1.0 - 0.5 * np.minimum(sim.dpos(), 20.0) / 20.0
        s = np.where(ex, 2.0 + np.minimum(sim.margin, 0.3), s)
        s = np.where(ch, 0.5 * sim.n / H, s)
        return s.reshape(K, nh), ex.reshape(K, nh)

    def _choose(self, candidates: list, s: np.ndarray) -> int:
        best = int(np.argmax(s))
        cur = next((i for i, c in enumerate(candidates) if c is self.choice), None)
        return cur if (cur is not None and s[cur] >= s[best] - self.hysteresis) else best

    def _plan_turn(self) -> None:
        t0 = time.perf_counter()
        b = self.base
        self.pf.rejuvenate()
        self.hip = self.pf.hypotheses(1 + self.hypotheses)
        if self.residual:
            self.correction = self.pf.residual()
        self.veh = self._model(self.hip[0])
        if self.n_planes == 0:
            self._replan()
        H = max(min(self.horizon, b.max_steps - b._steps), 1)
        if self.lazy > 0 and self.choice is not None:
            S1, _ = self._simulate([self.choice], H)
            if S1.min() >= 2.0 + self.lazy:  # what it is doing still ends well with every vehicle
                self.n_lazy += 1
                self.n_planes += 1
                self.t_plan_s += time.perf_counter() - t0
                return
        candidates = self.plans + [None]
        S, _ = self._simulate(candidates, H)
        sel = self._choose(candidates, S.mean(axis=1))
        if candidates[sel] is None and self._can_replan():
            self.n_replans += 1
            self._replan()
            candidates = self.plans + [None]
            S, _ = self._simulate(candidates, H)
            sel = self._choose(candidates, S.mean(axis=1))
        if candidates[sel] is not self.choice:
            self.n_changes += 1
        self.choice = candidates[sel]
        self.n_planes += 1
        self.t_plan_s += time.perf_counter() - t0

    # ------------------------------------------------------------------ drive
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        if b._steps == 0:
            self._reset()
        if self.prev_step is not None:
            t0 = time.perf_counter()
            self.pf.observe(*self.prev_step, b.measured_state())
            self.t_plan_s += time.perf_counter() - t0
        if b._steps % self.every == 0:
            self._plan_turn()
        state = b.measured_state()
        a = np.array([0.0, min(max(state[4] / D_ABS, -1.0), 1.0)])
        for p in self.plans:  # every plan tracks the vehicle; only the chosen one commands
            if p.k < len(p.segs):
                v, d, p.k, p.idx, _ = tracker_command(state, p.segs, p.k, p.idx, self.veh, **TRACKER_PARAMS)
                if p is self.choice:
                    a = np.array(self._norm(v, d))
            elif p is self.choice:
                a = np.zeros(2)
        if self.choice is None:
            self.steps_stopped += 1
        a = np.clip(a, -1.0, 1.0).astype(np.float32)
        self.sent_actions = (self.sent_actions + [a.astype(np.float64)])[-3:]
        self.prev_step = (state, int(b._gear), self.sent_actions[-1])
        n = b._steps + 1
        v, un = b.params.vehicle, b.unmodeled
        real = (np.array([v.L / (1.0 - un.understeer), v.delta_max_deg, v.tau_v, v.tau_delta]) - self.pf.lo) / self.pf.w
        self.extra = {"plans": self.n_planes, "changes": self.n_changes, "replans": self.n_replans,
                      "candidatas": len(self.plans), "frac_stopped": self.steps_stopped / n,
                      "frac_lazy": self.n_lazy / max(self.n_planes, 1),
                      "ms_plan": 1000 * self.t_plan_s / max(self.n_planes, 1), "s_astar": self.t_astar_s,
                      "chosen": self.choice.name if self.choice is not None else "stop",
                      "filter_err": float(np.abs(self.pf.vehicle_mean() - real).mean())}
        return a


def make_policy(env, spec: str = "") -> ClassicalPlanner:
    """spec = '[hypotheses=M][:particles=n][:sens=x][:residual=0|1][:lazy=x][:max_replan=n][:wait=n]
    [:bulb=0|1][:every=n]'."""
    kw = dict(p.split("=", 1) for p in spec.split(":") if "=" in p)
    conv = {"every": int, "hypotheses": int, "particles": int, "sens": float, "horizon": int, "hysteresis": float,
            "lazy": float, "residual": int, "max_replan": int, "wait": int, "bulb": int, "max_exp": int}
    return ClassicalPlanner(env, **{k: conv[k](v) for k, v in kw.items()})
