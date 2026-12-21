"""Trajectory-optimisation baseline (experiment 39, part D). Nothing learned.

Hybrid A* gives an initial manoeuvre (how many segments, in which direction each) and a nonlinear program improves
it: with the directions fixed, it searches for the wheel steering at each point and the length of each segment that
make the manoeuvre short, smooth and with clearance, subject to not colliding, to how far and how fast the wheels
steer, and to ending at the goal. Direct shooting: the poses come from integrating the bicycle model with the
variables, so the vehicle can always drive the path. It is solved by nonlinear least squares with a trust region
(Gauss-Newton, scipy `trf`), with the constraints as a quadratic penalty that grows over two rounds, the TEB
formulation (Rosmann et al. 2013). With SLSQP, the first version, the result drifted far from an almost valid start.

It is reoptimised from where the vehicle is, with the vehicle identified by the filter and starting from the previous
solution, every `every` steps (full horizon). The rest is the classical planner of experiment 14: particle filter,
path tracker, simulating each candidate with 1 + `hypotheses` vehicles before following it, stopping if none ends
well and replanning with Hybrid A* (up to 6 times) when stopped.
Candidates: the current plan, the same one reoptimised, the unoptimised Hybrid A* one, and stopping.

  --model "opt_ha:ng=0.95"        (options: arguments of TrajectoryOptimiser)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
for _d in ("experiments/38_mppi", "experiments/14_foundations", "experiments/07_benchmark", "experiments/10_rollout", "src"):
    sys.path.insert(0, str(ROOT / _d))

from astar_batched import plan  # noqa: E402
from classical import split_segments  # noqa: E402
from no_policies import ClassicalPlanner  # noqa: E402

from headland_rl.envs.geometry import _footprint_local  # noqa: E402
from headland_rl.envs.params import EpisodeParams  # noqa: E402

V_CURVE = 0.6  # speed [m/s] used to translate how slowly the wheels steer into steering per metre


class Problem:
    """Manoeuvre with directions `directions` from `begin`. Variables: steering at the knots of each segment, lengths."""

    def __init__(self, p: EpisodeParams, begin: np.ndarray, d0: float | None, directions: list, lengths: list, *, steer_frac: float,
                 knot: float, clearance: float, w_smooth: float, w_clearance: float, w_length: float):
        c, v = p.crop, p.vehicle
        self.start_pose, self.directions, self.clearance = np.asarray(begin[:3], float), np.asarray(directions, float), clearance
        self.L, self.dmax, self.d0 = v.L, steer_frac * v.delta_max, d0
        self.w_smooth, self.w_clearance, self.w_length = w_smooth, w_clearance, w_length
        self.nn = [max(3, min(12, int(math.ceil(l / knot)) + 1)) for l in lengths]  # steering knots per segment
        self.substeps = 3  # integration steps between knots
        self.rate = v.delta_max / (2.0 * max(v.tau_delta, 0.1) * V_CURVE)  # rad per metre
        self.cor = np.cumsum([0] + self.nn)
        self.nd, self.m = self.cor[-1], len(directions)
        self.n = self.nd + self.m
        loc = _footprint_local(v.L, v.front_overhang, v.rear_overhang, v.width, 0.10)
        self.lx, self.ly = loc[:, 0], loc[:, 1]
        self.rs, self.half_gap = c.row_spacing, (c.row_spacing - c.row_width) / 2.0
        self.top, self.bot = c.headland_width + c.y_margin_top, -c.crop_depth
        self.left, self.right = -c.x_margin, c.n_lanes * c.row_spacing + c.x_margin
        self.meta = np.array([c.n_lanes * c.row_spacing, 0.0, -math.pi / 2])
        # interpolation matrix knots -> integration midpoints, per segment
        self.W, self.segment, self.hs = [], [], []
        for j, k in enumerate(self.nn):
            N = (k - 1) * self.substeps
            t = (np.arange(N) + 0.5) / self.substeps
            i = t.astype(int)
            M = np.zeros((N, self.nd))
            M[np.arange(N), self.cor[j] + i] = 1 - (t - i)
            M[np.arange(N), self.cor[j] + i + 1] = t - i
            self.W.append(M)
            self.segment += [j] * N
            self.hs += [1.0 / N] * N
        self.W, self.segment, self.hs = np.vstack(self.W), np.array(self.segment), np.array(self.hs)
        self.dmat = np.zeros((self.nd - self.m, self.nd))  # steering differences between consecutive knots of the same segment
        self.dt = np.zeros(self.nd - self.m, int)
        f = 0
        for j, k in enumerate(self.nn):
            for q in range(k - 1):
                self.dmat[f, self.cor[j] + q], self.dmat[f, self.cor[j] + q + 1], self.dt[f] = -1, 1, j
                f += 1

    def poses(self, X: np.ndarray):
        """Poses (K, N + 1, 3) from integrating each row of X (midpoint rule, exact heading at each step)."""
        d, lengths = X[:, :self.nd], X[:, self.nd:self.nd + self.m]
        ds = lengths[:, self.segment] * self.hs * self.directions[self.segment]
        dth = ds * np.tan(d @ self.W.T) / self.L
        th = self.start_pose[2] + np.concatenate([np.zeros((len(X), 1)), np.cumsum(dth, 1)], 1)
        tm = th[:, :-1] + dth / 2
        x = self.start_pose[0] + np.concatenate([np.zeros((len(X), 1)), np.cumsum(ds * np.cos(tm), 1)], 1)
        y = self.start_pose[1] + np.concatenate([np.zeros((len(X), 1)), np.cumsum(ds * np.sin(tm), 1)], 1)
        return np.stack([x, y, th], -1)

    def light(self, P: np.ndarray) -> np.ndarray:
        """Signed clearance (K, N + 1) of the footprint to the rows and the limits: distance from the worst point to the row
        (outside, to its corner or its end; inside, negative by how much is missing to get out)."""
        c, s = np.cos(P[..., 2])[..., None], np.sin(P[..., 2])[..., None]
        px, py = P[..., 0, None] + c * self.lx - s * self.ly, P[..., 1, None] + s * self.lx + c * self.ly
        dx = self.half_gap - np.abs(px - np.round(px / self.rs) * self.rs)  # > 0: in the lane; < 0: in the row strip
        row = np.where(dx > 0, np.hypot(dx, np.maximum(py, 0.0)), np.where(py > 0, py, np.maximum(dx, py)))
        # far from the row it is enough to know it is far
        m = np.minimum(row.min(-1), np.minimum(self.top - py.max(-1), py.min(-1) - self.bot))
        return np.minimum(m, np.minimum(px.min(-1) - self.left, self.right - px.max(-1)))

    def _eval(self, X: np.ndarray):
        """Cost residuals (K, a) and constraints (K, b), which are satisfied if >= 0."""
        d, lengths = X[:, :self.nd], X[:, self.nd:]
        P = self.poses(X)
        dd = d @ self.dmat.T
        step = lengths[:, self.dt] / (np.array(self.nn)[self.dt] - 1)
        g = self.light(P)[:, 1:]
        F = [self.w_length * lengths, self.w_smooth * dd / np.sqrt(np.maximum(step, 0.05)),
             self.w_clearance * np.maximum(self.free_lim - g, 0.0)]
        e = P[:, -1] - self.meta
        e = np.stack([e[:, 0], e[:, 1], (e[:, 2] + math.pi) % (2 * math.pi) - math.pi], 1)
        tol = np.array([0.05, 0.05, 0.03])
        C = [tol - np.abs(e), self.rate * step - np.abs(dd), g - np.minimum(self.free_lim, 0.02)]
        if self.d0 is not None:  # the first steering starts from the wheels' current one
            C.append(self.rate * 0.3 - np.abs(d[:, :1] - self.d0))
        return np.concatenate(F, 1), np.concatenate(C, 1)

    def solve(self, x0: np.ndarray, iterations: int):
        """(x, holds): the solution and whether it satisfies the constraints (with a 3 cm or 0.03 rad margin)."""
        lo = np.array([-self.dmax] * self.nd + [0.05] * self.m)
        hi = np.array([self.dmax] * self.nd + [15.0] * self.m)
        x = np.clip(x0, lo + 1e-6, hi - 1e-6)
        # in the lane there is no more clearance than there is: near the start and the goal, the available clearance is required
        ext = self.light(np.stack([self.start_pose, self.meta])[None])[0]
        N = len(self.segment)
        a = np.arange(1, N + 1) / N
        free = np.minimum(np.maximum(ext[0], 0.0) + 3 * a * self.clearance, np.maximum(ext[1] - 0.05, 0.0) + 3 * (1 - a) * self.clearance)
        self.free_lim = np.minimum(free, self.clearance)[None]

        def residuals(x, rho):
            F, C = self._eval(x[None])
            return np.concatenate([F[0], rho * np.minimum(C[0], 0.0)])

        def jac(x, rho):
            h = 1e-5
            F, C = self._eval(np.vstack([x[None], x[None] + h * np.eye(self.n)]))
            R = np.concatenate([F, rho * np.minimum(C, 0.0)], 1)
            return ((R[1:] - R[0]) / h).T

        for rho in (10.0, 60.0):
            x = least_squares(residuals, x, jac=jac, bounds=(lo, hi), args=(rho,), x_scale=np.array([0.1] * self.nd + [0.5] * self.m),
                              max_nfev=iterations, ftol=1e-3, xtol=1e-4).x
            x = np.clip(x, lo + 1e-6, hi - 1e-6)
        return x, bool(self._eval(x[None])[1].min() > -0.03)

    def path_(self, x: np.ndarray, ds: float = 0.1) -> np.ndarray:
        """Poses every ~ds metres, with the changes of direction in place (like those of Hybrid A*)."""
        P = self.poses(x[None])[0]
        out = [P[:1]]
        for j in range(self.m):
            i = np.flatnonzero(self.segment == j)
            Q = P[i[0]:i[-1] + 2]
            n = max(2, int(round(x[self.nd + j] / ds)) + 1)
            t, u = np.linspace(0, len(Q) - 1, n), np.arange(len(Q))
            out.append(np.stack([np.interp(t, u, Q[:, k]) for k in range(3)], 1)[1:])
        return np.vstack(out)


class TrajectoryOptimiser(ClassicalPlanner):
    def __init__(self, env, steer_frac: float = 0.95, knot: float = 0.6, clearance: float = 0.20, w_smooth: float = 0.3,
                 w_clearance: float = 2.0, w_length: float = 0.1, safe_steps: int = 50, iter0: int = 30, iter1: int = 8, **kw):
        """steer_frac (`ng` in the specification): fraction of the identified maximum steering the optimiser may use;
        knot: distance between knots [m];
        clearance: the largest clearance sought [m]; safe_steps: steps within which an imagined crash
        forces a stop (5 s, like the horizon of MPPI and of the world model). A more distant one does not: before
        getting there it is reoptimised many times, and at the start the filter does not yet know which vehicle it is; iter0 / iter1: evaluations per round when planning / when reoptimising."""
        super().__init__(env, **{"margins": (0.20, 0.10, 0.0), "bulb": 0, **kw})
        self.par = dict(steer_frac=float(steer_frac), knot=float(knot), clearance=float(clearance), w_smooth=float(w_smooth),
                        w_clearance=float(w_clearance), w_length=float(w_length))
        self.iter0, self.iter1, self.safe_steps = int(iter0), int(iter1), int(safe_steps)

    def _reset(self) -> None:
        super()._reset()
        self.t_opt_s, self.n_opt, self.n_opt_ok = 0.0, 0, 0

    def _simulate(self, candidates: list, H: int):
        s, ex = super()._simulate(candidates, H)
        steps = 2.0 * s * H  # the score of a crash is 0.5 * steps / H
        far = (s < 0.5) & (steps > self.safe_steps)
        x, y = self.base.measured_state()[:2]
        c = self.base.params.crop
        here = 1.0 - 0.5 * min(math.hypot(x - c.n_lanes * c.row_spacing, y), 20.0) / 20.0  # the score of stopping
        return np.where(far, here + 0.02 + 0.02 * steps / H, s), ex

    # ------------------------------------------------------------------ optimise
    def _optimise(self, segments: list, begin: np.ndarray, d0: float | None, iterations: int, name: str):
        """Optimised plan from `segments` [(points, direction)], or None if it does not satisfy the constraints."""
        t0 = time.perf_counter()
        p = EpisodeParams(vehicle=self.veh, crop=self.base.params.crop)
        lengths = [float(np.hypot(*np.diff(q[:, :2], axis=0).T).sum()) for q, _ in segments]
        pr = Problem(p, begin, d0, [s for _, s in segments], lengths, **self.par)
        x0 = np.empty(pr.n)
        for j, (q, s) in enumerate(segments):  # initial steering: that of the starting path, averaged
            step = np.maximum(np.hypot(*np.diff(q[:, :2], axis=0).T), 1e-6)
            heading = np.unwrap(q[:, 2])
            kap = np.diff(heading) / step * s
            u = (np.cumsum(step) - step / 2) / step.sum()
            kap = np.convolve(np.pad(kap, 2, mode="edge"), np.ones(5) / 5, "valid") if len(kap) > 5 else kap
            x0[pr.cor[j]:pr.cor[j + 1]] = np.arctan(self.veh.L * np.interp(np.linspace(0, 1, pr.nn[j]), u, kap))
        x0[pr.nd:] = lengths
        x, ok = pr.solve(x0, iterations)
        self.n_opt += 1
        self.n_opt_ok += ok
        plan_ = self._plan(pr.path_(x), name) if ok else None
        self.t_opt_s += time.perf_counter() - t0
        return plan_

    def _replan(self) -> None:
        b = self.base
        t0 = time.perf_counter()
        state = b.measured_state()
        begin = np.array(state[:3], float)
        p = EpisodeParams(vehicle=self.veh, crop=b.params.crop)
        new_items, opt = [], self.t_opt_s
        for m in self.margins:
            poses, _ = plan(p, start=begin, max_exp=self.max_exp, max_segments=5, margin=m, steer_pen=self.steer_pen)
            if poses is not None and len(poses) > 1:
                o = self._optimise(split_segments(poses), begin, None, self.iter0, "opt")
                new_items = ([o] if o else []) + [self._plan(poses, f"m{m:g}")]
                break
        self.no_guide_path = None if new_items else (begin, self.veh.r_min)
        self.plans, self.choice = new_items, None
        self.t_replan = b._steps
        self.t_astar_s += time.perf_counter() - t0 - (self.t_opt_s - opt)

    def _reoptimizar(self) -> None:
        """Adds the current plan reoptimised from the current state; keeps the current one and the new one."""
        c = self.choice
        if c is None or c.k >= len(c.segs):
            return
        state = self.base.measured_state()
        q, s, _ = c.segs[c.k]
        rest = q[min(c.idx, len(q) - 2):]
        length = float(np.hypot(*np.diff(rest[:, :2], axis=0).T).sum())
        segments = [(rest, s)] + [(a, d) for a, d, _ in c.segs[c.k + 1:]]
        if length < 0.3:  # when finishing a segment there is nothing to correct in it; if it was the last, it is done
            return
        o = self._optimise(segments, np.array(state[:3], float), float(state[4]), self.iter1, "reopt")
        self.plans = [c] + ([o] if o else [])

    def _plan(self) -> None:
        if self.n_planes > 0 and self.plans:
            self.veh = self._model(self.hip[0])
            self._reoptimizar()
            self.lazy_, self.lazy = self.lazy, 0.0  # with a new candidate the lazy mode does not apply
            super()._plan()
            self.lazy = self.lazy_
        else:
            super()._plan()

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        a = super().__call__(obs)
        self.extra.update(ms_opt=1000 * self.t_opt_s / max(self.n_opt, 1), n_opt=self.n_opt,
                          frac_opt_ok=self.n_opt_ok / max(self.n_opt, 1))
        return a


# short option names used in the model specifications (e.g. "opt_ha:ng=0.95") -> argument of TrajectoryOptimiser
SPEC_ALIASES = {"ng": "steer_frac", "nudo": "knot", "w_lon": "w_length"}


def make_policy(env, spec: str = "") -> TrajectoryOptimiser:
    kw = dict(p.split("=", 1) for p in spec.split(":") if "=" in p)
    kw = {SPEC_ALIASES.get(k, k): v for k, v in kw.items()}
    flot = ("steer_frac", "knot", "clearance", "w_smooth", "w_clearance", "w_length", "sens", "hysteresis", "lazy")
    return TrajectoryOptimiser(env, **{k: float(v) if k in flot else int(v) for k, v in kw.items()})
