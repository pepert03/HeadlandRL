"""MPPI baseline (experiment 38): Hybrid A* + model predictive path integral control with the identified vehicle.

Nothing learned. It shares the particle filter and the internal simulator with the planner of experiment 10, and
the way of replanning when stuck with that of experiment 14. At each step:
  1. the filter is updated (and every `filter_every` steps it is rejuvenated and gives new vehicles);
  2. `samples` command sequences are simulated for `H` steps with the most likely vehicle: half around the
     previous solution and the other half around what the classical tracker would do;
  3. the command is the mean of the samples weighted by exp(-cost / lam);
  4. the mean is driven, unless with 1 + `hypotheses` vehicles from the filter it crashes or comes out clearly worse
     (by more than `switch_margin` m) than the best sample, the tracker or braking.
It replans, at most `max_replan` times: if it has gone `stuck_steps` steps without advancing along the path (once
stopped), or while moving if the identified turning radius is a fraction `radio` larger than the one planned with.
Cost of a sequence (in metres of path): path remaining at the end, distance and heading relative to the path,
lack of clearance, command changes and a fixed cost for crashing.

  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 --workers 16 \
      --eval-set data/eval/dev_set_v2.json --model "mppi_ha:H=30" --outdir runs/mppi38/mppi_a/base
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _d in ("experiments/14_foundations", "experiments/07_benchmark", "experiments/10_rollout", "src"):
    sys.path.insert(0, str(ROOT / _d))

from astar_batched import plan  # noqa: E402
from classical import TRACKER_PARAMS, tracker_command  # noqa: E402
from simulator import COLLISION, D_ABS, SUCCESS, ALIVE, BatchSim  # noqa: E402
from no_policies import VEH_ROWS, ClassicalPlanner  # noqa: E402

from headland_rl.envs.params import EpisodeParams  # noqa: E402

WINDOW = 12  # path points (every 0.1 m) looked at ahead when searching for the nearest one
SEGMENT_END = TRACKER_PARAMS["end_tol"]
W_DIST, W_HEADING, W_CLEARANCE, W_COMMAND, C_CRASH = 4.0, 1.0, 1.0, 0.02, 20.0
CLEARANCE = 0.15  # clearance [m] below which a penalty applies


class PathArrays:
    """The segments of a plan as arrays, to track many copies at once."""

    def __init__(self, segs: list):
        self.n = len(segs)
        self.m = np.array([len(s[0]) for s in segs])
        self.P = np.stack([np.vstack([s[0], np.repeat(s[0][-1:], self.m.max() - len(s[0]), axis=0)]) for s in segs])
        self.directions = np.array([s[1] for s in segs], float)
        step = np.hypot(*np.moveaxis(np.diff(self.P[..., :2], axis=1), -1, 0))
        s = np.concatenate([np.zeros((self.n, 1)), np.cumsum(step, axis=1)], axis=1)
        seg_end = np.cumsum(s[:, -1])
        self.rest = seg_end[-1] - (np.concatenate([[0.0], seg_end[:-1]])[:, None] + s)  # path remaining from each point

    def track(self, k: np.ndarray, i: np.ndarray, x: np.ndarray, y: np.ndarray, th: np.ndarray):
        """New (k, i), distance and heading error to the nearest point, and path remaining."""
        kk = np.minimum(k, self.n - 1)
        J = np.minimum(i[:, None] + np.arange(WINDOW), self.m[kk][:, None] - 1)
        Q = self.P[kk[:, None], J]
        D = np.hypot(Q[..., 0] - x[:, None], Q[..., 1] - y[:, None])
        j = D.argmin(1)
        f = np.arange(len(x))
        i, d = J[f, j], D[f, j]
        dth = np.abs((th - Q[f, j, 2] + math.pi) % (2 * math.pi) - math.pi)
        last = self.P[kk, self.m[kk] - 1]
        past = self.directions[kk] * ((x - last[:, 0]) * np.cos(last[:, 2]) + (y - last[:, 1]) * np.sin(last[:, 2])) > 0
        ends = (np.hypot(x - last[:, 0], y - last[:, 1]) < SEGMENT_END) | ((i >= self.m[kk] - 6) & past)
        rest = self.rest[kk, i]
        advance = ends & (k < self.n - 1)
        return np.where(advance, k + 1, k), np.where(advance, 0, i), d, dth, np.where(advance, self.rest[np.minimum(kk + 1, self.n - 1), 0], rest)


class MPPI(ClassicalPlanner):
    def __init__(self, env, samples: int = 256, H: int = 30, lam: float = 0.1, sigma: float = 0.3, knot: int = 5,
                 filter_every: int = 5, stuck_steps: int = 30, switch_margin: float = 0.2, radius_tol: float = 0.05, **kw):
        """sigma: noise on the normalised commands, drawn every `knot` steps and interpolated. The rest (hypotheses, particles, sens, max_replan, wait), as in ClassicalPlanner."""
        kw = {"margins": (0.20, 0.10, 0.0), "bulb": 0, **kw}
        super().__init__(env, **kw)
        self.samples, self.H, self.lam, self.sigma = int(samples), int(H), float(lam), float(sigma)
        self.knot, self.filter_every, self.stuck_steps = int(knot), int(filter_every), int(stuck_steps)
        self.switch_margin, self.radius_tol = float(switch_margin), float(radius_tol)

    # ------------------------------------------------------------------ episode
    def _reset(self) -> None:
        super()._reset()
        self.rng = np.random.default_rng(self.pf.rng.integers(2 ** 32))
        self.U, self.cam, self.still, self.best_rest, self.r_plan = None, None, 0, np.inf, 0.0
        self.n_seg = self.n_brake = self.n_mean = 0

    def _replan(self) -> None:
        """A single plan: the one with the largest clearance that exists (like the classical baseline)."""
        b = self.base
        t0 = time.perf_counter()
        begin = np.array(b.measured_state()[:3], dtype=float)
        p = EpisodeParams(vehicle=self.veh, crop=b.params.crop)
        self.plans, self.cam, self.U = [], None, None
        for m in self.margins:
            poses, _ = plan(p, start=begin, max_exp=self.max_exp, max_segments=5, margin=m, steer_pen=self.steer_pen)
            if poses is not None and len(poses) > 1:
                self.plans = [self._plan(poses, f"m{m:g}")]
                self.cam = PathArrays(self.plans[0].segs)
                break
        self.no_guide_path = None if self.plans else (begin, self.veh.r_min)
        self.t_replan, self.still, self.best_rest, self.r_plan = b._steps, 0, np.inf, self.veh.r_min
        self.t_astar_s += time.perf_counter() - t0

    # ------------------------------------------------------------------ simulate
    def _sim(self, k: int, hypotheses: list, reps: int) -> BatchSim:
        """k copies of each vehicle in `hips` from the current state (order: copy, vehicle)."""
        b = self.base
        sim = BatchSim(EpisodeParams(vehicle=b.params.vehicle, crop=b.params.crop), b.dt, b.max_steps, b._cur_pos,
                      b._cur_ang, b.min_gear_time, (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        sim.correction = self.correction
        row = lambda c: np.tile([float(h[c]) for h in hypotheses], reps)  # noqa: E731
        sim.load(k, b.measured_state(), b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches,
                   un={c: row(c) for c in hypotheses[0] if c not in VEH_ROWS + ("clearance",)},
                   commands=np.array(self.sent_actions[-3:]) if self.sent_actions else None, clearance=row("clearance"),
                   veh={c: row(c) for c in VEH_ROWS})
        return sim

    def _follower(self) -> np.ndarray:
        """Commands (H, 2) the classical tracker would give driving the most likely vehicle."""
        p = self.plans[0]
        sim = self._sim(1, self.hip[:1], 1)
        k, idx, A = p.k, p.idx, np.zeros((self.H, 2))
        for t in range(self.H):
            if sim.status[0] == SUCCESS or k >= len(p.segs):
                break
            v, d, k, idx, _ = tracker_command((sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]), p.segs, k, idx,
                                             self.veh, **TRACKER_PARAMS)
            A[t] = np.clip(self._norm(v, d), -1.0, 1.0)
            sim.step(A[t:t + 1])  # after a crash it no longer moves, but the commands are still valid as a centre
        return A

    def _cost(self, A: np.ndarray, hypotheses: list) -> tuple[np.ndarray, np.ndarray]:
        """Cost (K,) of the sequences A (K, H, 2), averaged over the vehicles, and whether any crashes (K,)."""
        K, nh, p = len(A), len(hypotheses), self.plans[0]
        B = np.repeat(A, nh, axis=0) if nh > 1 else A
        n = len(B)
        sim = self._sim(n, hypotheses, K)
        k, i = np.full(n, p.k), np.full(n, p.idx)
        c, rest = np.zeros(n), np.full(n, self.cam.rest[min(p.k, self.cam.n - 1), min(p.idx, self.cam.P.shape[1] - 1)])
        for t in range(self.H):
            alive = sim.status == ALIVE
            if not alive.any():
                break
            sim.step(B[:, t])
            k2, i2, d, dth, r2 = self.cam.track(k, i, sim.x, sim.y, sim.th)
            k, i, rest = np.where(alive, k2, k), np.where(alive, i2, i), np.where(alive, r2, rest)
            c += alive * (W_DIST * d * d + W_HEADING * dth * dth) / self.H
        ex, ch = sim.status == SUCCESS, sim.status == COLLISION
        # on arrival no path remains; arriving earlier is better (0.05 m per step)
        c += np.where(ex, -0.05 * (self.H - sim.n), rest) + C_CRASH * ch * (2.0 - sim.n / self.H)
        c += W_CLEARANCE * np.clip((CLEARANCE - sim.margin) / CLEARANCE, 0.0, 1.0) * ~ch
        ant = self.sent_actions[-1] if self.sent_actions else np.zeros(2)
        dA = np.diff(np.concatenate([np.broadcast_to(ant, (K, 1, 2)), A], axis=1), axis=1)
        return c.reshape(K, nh).mean(1) + W_COMMAND * (dA ** 2).sum((1, 2)), ch.reshape(K, nh).any(1)

    # ------------------------------------------------------------------ decide
    def _noise(self, k: int) -> np.ndarray:
        nn = (self.H - 1) // self.knot + 2
        z = self.rng.normal(0.0, self.sigma, (k, nn, 2))
        t = np.arange(self.H) / self.knot
        j = t.astype(int)
        f = (t - j)[None, :, None]
        return z[:, j] * (1 - f) + z[:, j + 1] * f

    def _brake(self) -> np.ndarray:
        d = min(max(self.base.measured_state()[4] / D_ABS, -1.0), 1.0)
        return np.tile([0.0, d], (self.H, 1))

    def _command(self) -> np.ndarray:
        seg = self._follower()
        ant = seg if self.U is None else np.concatenate([self.U[1:], self.U[-1:]])
        R = self._noise(self.samples - 2)
        m = len(R) // 2
        A = np.clip(np.concatenate([ant[None], seg[None], ant + R[:m], seg + R[m:]]), -1.0, 1.0)
        c, _ = self._cost(A, self.hip[:1])
        w = np.exp(-(c - c.min()) / self.lam)
        weighted = np.tensordot(w / w.sum(), A, 1)
        F = np.stack([weighted, A[c.argmin()], seg, self._brake()])
        cf, collides = self._cost(F, self.hip)
        s = int(cf.argmin())
        if not collides[0] and cf[0] <= cf[s] + self.switch_margin:
            s = 0
        self.n_mean += s == 0
        self.n_seg += s == 2
        self.n_brake += s == 3
        self.U = F[s]
        return F[s, 0]

    def _replan_due(self) -> bool:
        if not self.plans or self.still >= self.stuck_steps:
            return self._can_replan()
        b = self.base
        return (self.n_replans < self.max_replan and b._steps - self.t_replan >= self.wait
                and self.veh.r_min > (1.0 + self.radius_tol) * self.r_plan)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        if b._steps == 0:
            self._reset()
        t0 = time.perf_counter()
        state = b.measured_state()
        if self.prev_step is not None:
            self.pf.observe(*self.prev_step, state)
        if b._steps % self.filter_every == 0:
            self.pf.rejuvenate()
            self.hip = self.pf.hypotheses(1 + self.hypotheses)
            self.correction = self.pf.residual() if self.residual else None
            self.veh = self._model(self.hip[0])
        astar = self.t_astar_s
        if b._steps == 0:
            self._replan()
        elif self._replan_due():
            self.n_replans += 1
            self._replan()
        if self.plans:
            p = self.plans[0]
            k, i, _, _, r = self.cam.track(np.array([p.k]), np.array([p.idx]), *(np.array([v]) for v in state[:3]))
            p.k, p.idx = int(k[0]), int(i[0])
            if r[0] < self.best_rest - 0.1:
                self.best_rest, self.still = r[0], 0
            else:
                self.still += 1
            # stuck with replans left: brake, and replan once stopped
            wait = self.still >= self.stuck_steps and self.n_replans < self.max_replan
            a = self._brake()[0] if wait else self._command()
        else:
            a = self._brake()[0]
        self.steps_stopped += abs(state[3]) < 0.05
        self.t_plan_s += time.perf_counter() - t0 - (self.t_astar_s - astar)
        a = np.clip(a, -1.0, 1.0).astype(np.float32)
        self.sent_actions = (self.sent_actions + [a.astype(np.float64)])[-3:]
        self.prev_step = (state, int(b._gear), self.sent_actions[-1])
        n = b._steps + 1
        self.extra = {"replans": self.n_replans, "frac_stopped": self.steps_stopped / n, "frac_mean": self.n_mean / n,
                      "frac_tracker": self.n_seg / n, "frac_brake": self.n_brake / n,
                      "ms_plan": 1000 * self.t_plan_s / n, "s_astar": self.t_astar_s,
                      "plan": self.plans[0].name if self.plans else "none"}
        return a


def make_policy(env, spec: str = "") -> MPPI:
    """spec = '[samples=K][:H=steps][:lam=x][:sigma=x][:sens=x][:residual=0|1]...' (MPPI arguments)."""
    kw = dict(p.split("=", 1) for p in spec.split(":") if "=" in p)
    flot = ("lam", "sigma", "sens")
    return MPPI(env, **{k: float(v) if k in flot else int(v) for k, v in kw.items()})
