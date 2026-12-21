"""Classical baseline: Hybrid A* + path tracker with gear logic.

At the start of each episode it plans with Hybrid A* (at most 5 segments) from the
true pose. With `vehicle="real"` it uses the true vehicle parameters (privileged
upper bound, like E); with `vehicle="nominal"`, the Twizy's (what a classical
system would do without identifying the vehicle). If there is no plan, it stays
stopped (recognises the case as infeasible).

Planning with a safety margin: Hybrid A* without margin gives paths 4-8 cm from
the rows, and any tracking error ends in a collision. It tries with a minimum
clearance of 0.20 m, then 0.10 m and finally with no margin.

Tracking: the plan is split into segments by driving direction. In each segment,
"rear-wheel feedback" control (Samson; the one in PythonRobotics), valid forwards and
backwards: path curvature as feed-forward, read slightly ahead (|v| * tau_delta)
to compensate for the steering delay, plus correction of the lateral and heading
errors. If the wheels have not yet reached the requested angle, it brakes (as a
driver would). At the end of a segment it moves on to the next one (the environment
stops the vehicle and changes gear). Actions normalised to [-1, 1].

Tuning (5 Nov 2026) on 40 scenarios of the TRAINING library, not the exam:
  no replanning 24/40; previous default 26/40; tau_speed 0.6 + lag_gain 1.0 28/40
  (chosen); steer_pen 5 19/40.
"""
from __future__ import annotations

import math

import numpy as np

from headland_rl.classical.hybrid_astar import plan
from headland_rl.envs.headland_env import DEFAULT_DELTA_ABS_DEG
from headland_rl.envs.params import EpisodeParams, VehicleParams


def split_segments(poses: np.ndarray) -> list[tuple[np.ndarray, int]]:
    step = np.diff(poses[:, :2], axis=0)
    d = np.sign(step[:, 0] * np.cos(poses[:-1, 2]) + step[:, 1] * np.sin(poses[:-1, 2]))
    d[d == 0] = 1
    segs, start = [], 0
    for i in range(1, len(d)):
        if d[i] != d[i - 1]:
            segs.append((poses[start:i + 1], int(d[i - 1])))
            start = i
    segs.append((poses[start:], int(d[-1])))
    return segs


# Tracker gains (PathTrackerPolicy's defaults, tuned on 5 November on the training library).
# The policy-free planner of experiment 14 uses these same ones.
TRACKER_PARAMS = dict(v_fwd=0.8, v_rev=0.5, v_min=0.08, k_e=1.5, k_th=1.5, end_tol=0.12, tau_speed=0.6, lag_gain=1.0,
                    replan_dev=0.35)


def tracker_command(state, segs: list, k: int, idx: int, model: VehicleParams, *, v_fwd: float, v_rev: float,
                   v_min: float, k_e: float, k_th: float, end_tol: float, tau_speed: float, lag_gain: float,
                   replan_dev: float) -> tuple[float, float, int, int, str]:
    """One tracker step, stateless: (v, delta, k, idx, event) in physical units.

    `state` = measured (x, y, th, v, delta); `segs` = segments (points, direction, curvature); (k, idx) = current
    segment and point (requires k < len(segs)); `model` = vehicle the controller believes it is driving. Event:
    'segment' (a segment has just ended: the command is to stop, and k already points to the next one), 'end' (it was
    the last one), 'deviation' (deviation: more than `replan_dev` from the path; the command is the tracking one and the
    caller decides whether to replan) or ''.
    """
    x, y, th, v_now, delta_now = state
    L, dmax = model.L, model.delta_max
    pts, d, kap = segs[k]
    # closest point, advancing monotonically along the segment
    lo, hi = idx, min(idx + 30, len(pts))
    j = lo + int(np.argmin(np.hypot(pts[lo:hi, 0] - x, pts[lo:hi, 1] - y)))
    # end of segment: close to the last point, or among its last points and already past it in the driving direction
    ex, ey, eth = pts[-1]
    along = d * ((x - ex) * math.cos(eth) + (y - ey) * math.sin(eth))
    near_end = j >= len(pts) - 6
    if math.hypot(ex - x, ey - y) < end_tol or (near_end and along > 0) or j >= len(pts) - 1:
        if k + 1 >= len(segs):
            return 0.0, 0.0, k + 1, 0, "end"
        return 0.0, float(delta_now), k + 1, 0, "segment"  # stop; the next call tracks the new segment
    px, py, pth = pts[j]
    deviation = math.hypot(px - x, py - y) > replan_dev
    # errors with respect to the vehicle orientation on the path (valid in both directions)
    e = -(x - px) * math.sin(pth) + (y - py) * math.cos(pth)
    e_th = math.atan2(math.sin(th - pth), math.cos(th - pth))
    # feed-forward read ahead to compensate for the steering delay
    # with slow steering it must drive more slowly so that the wheels follow the path
    v_ref = min(v_fwd if d > 0 else v_rev, tau_speed / max(model.tau_delta, 1e-3))
    ahead = int(round(max(abs(v_now), 0.2) * model.tau_delta / 0.1)) + 1
    kappa = float(kap[min(j + ahead, len(kap) - 1)])  # dtheta/ds along the orientation
    vs = d * max(abs(v_now), 0.2)  # signed speed for the control law
    sinc = math.sin(e_th) / e_th if abs(e_th) > 1e-4 else 1.0
    omega = (vs * kappa * math.cos(e_th) / max(1.0 - kappa * e, 0.2)
             - k_th * abs(vs) * e_th - k_e * vs * sinc * e)
    delta = float(np.clip(math.atan2(L * omega, abs(vs)) * d, -dmax, dmax))
    # speed: brakes at the end of the segment and while the wheels have not turned as requested
    dist_end = math.hypot(ex - x, ey - y)
    lag = abs(delta - delta_now) / max(dmax, 1e-3)
    v = v_ref * min(1.0, 1.2 * dist_end) * max(0.0, 1.0 - lag_gain * lag)
    v = d * max(v, v_min)
    return v, delta, k, j, ("deviation" if deviation else "")


class PathTrackerPolicy:
    def __init__(self, env, vehicle: str = "real", v_fwd: float = 0.8, v_rev: float = 0.5,
                 v_min: float = 0.08, k_e: float = 1.5, k_th: float = 1.5, end_tol: float = 0.12,
                 tau_speed: float = 0.6, lag_gain: float = 1.0, steer_pen: float = 2.0,
                 replan_dev: float = 0.35, max_replans: int = 3,
                 margins: tuple[float, ...] = (0.20, 0.10, 0.0), max_exp: int = 200_000,
                 max_segments: int = 5):
        self.env, self.vehicle = env, vehicle
        self.v_fwd, self.v_rev, self.v_min = v_fwd, v_rev, v_min
        self.k_e, self.k_th, self.end_tol = k_e, k_th, end_tol
        self.tau_speed, self.lag_gain, self.steer_pen = tau_speed, lag_gain, steer_pen
        self.replan_dev, self.max_replans = replan_dev, max_replans
        self.n_replans = 0
        self.margins, self.max_exp = margins, max_exp
        self.max_segments = max_segments  # 1 = forwards only (bulb turn if a simple arc does not fit)
        self.segs: list | None = None
        self.k = 0
        self.idx = 0
        self.margin_used: float | None = None

    def _model(self) -> VehicleParams:
        """Vehicle the controller believes it is driving (the true one, or the Twizy's nominal one)."""
        veh = self.env.unwrapped.params.vehicle
        return veh if self.vehicle == "real" else VehicleParams()

    def _replan(self) -> None:
        base = self.env.unwrapped
        p = EpisodeParams(vehicle=self._model(), crop=base.params.crop)
        self.segs, self.margin_used = [], None
        for m in self.margins:
            poses, _ = plan(p, start=base.measured_state()[:3], max_exp=self.max_exp,
                            max_segments=self.max_segments, margin=m, steer_pen=self.steer_pen)
            if poses is not None and len(poses) > 1:
                self.segs = [(pts, d, _curvature(pts)) for pts, d in split_segments(poses)]
                self.margin_used = m
                break
        self.k, self.idx = 0, 0

    def _normalize(self, v: float, delta: float) -> np.ndarray:
        veh = self.env.unwrapped.params.vehicle
        a0 = v / veh.v_max if v >= 0 else v / veh.v_rev_max
        return np.array([a0, delta / math.radians(DEFAULT_DELTA_ABS_DEG)], dtype=np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        base = self.env.unwrapped
        if base._steps == 0 or self.segs is None:
            self.n_replans = 0
            self._replan()
            # initial plan (the hybrid's selector decides with it, before any replanning)
            segs = self.segs or []
            self.first_plan = {
                "margin": self.margin_used, "segments": len(segs),
                "length": float(sum(np.sum(np.hypot(*np.diff(s[0][:, :2], axis=0).T)) for s in segs))}
        if not self.segs or self.k >= len(self.segs):
            return self._normalize(0.0, 0.0)
        measured = base.measured_state()  # what the sensors measure
        v_now, delta_now = measured[3], measured[4]
        v, delta, self.k, self.idx, event = tracker_command(
            measured, self.segs, self.k, self.idx, self._model(), v_fwd=self.v_fwd, v_rev=self.v_rev, v_min=self.v_min,
            k_e=self.k_e, k_th=self.k_th, end_tol=self.end_tol, tau_speed=self.tau_speed, lag_gain=self.lag_gain,
            replan_dev=self.replan_dev)
        # replan if it has drifted away from the path (and is almost stopped, so that the
        # plan starts from a state the kinematic planner can handle)
        if event == "deviation" and self.n_replans < self.max_replans:
            if abs(v_now) > 0.05:
                return self._normalize(0.0, delta_now)
            self.n_replans += 1
            self._replan()
            return self._normalize(0.0, delta_now)
        return self._normalize(v, delta)


def _curvature(pts: np.ndarray) -> np.ndarray:
    """Curvature dtheta/ds with s along the vehicle's orientation."""
    if len(pts) < 2:
        return np.zeros(len(pts))
    dxy = np.diff(pts[:, :2], axis=0)
    ds = np.hypot(dxy[:, 0], dxy[:, 1])
    fwd = np.sign(dxy[:, 0] * np.cos(pts[:-1, 2]) + dxy[:, 1] * np.sin(pts[:-1, 2]))
    fwd[fwd == 0] = 1
    dth = np.arctan2(np.sin(np.diff(pts[:, 2])), np.cos(np.diff(pts[:, 2])))
    k = dth / np.maximum(ds, 1e-6) * fwd
    return np.append(k, k[-1])


def make_policy(env, vehicle: str = "real", **kw) -> PathTrackerPolicy:
    return PathTrackerPolicy(env, vehicle=vehicle, **kw)
