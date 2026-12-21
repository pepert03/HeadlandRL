"""Kinematic Hybrid A* with the full vehicle footprint.

Searches over arc primitives (forward/reverse, 5 steering angles), checking
collision with the whole footprint, and penalises reversing and direction
changes. It is kinematic: it does not model tau_v / tau_delta or the gear-change
time. Uses: backplay reference (scripts/plan_reference.py) and feasibility label
of the evaluation scenarios (scripts/build_eval_set.py).

If the search is exhausted without reaching the goal, the scenario is deemed
infeasible "at the planner's resolution": a manoeuvre might exist with finer
primitives, so the label is a conservative approximation.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from ..envs.geometry import (
    check_footprint_collision,
    footprint_min_row_distance,
    footprint_points,
    goal_pose,
    start_pose,
    wrap_angle,
)
from ..envs.params import EpisodeParams

STEP = 0.4  # length of each primitive [m]
SUB = 0.1  # collision-check step (and reference spacing) [m]
XY_RES = 0.15
TH_RES = math.radians(7.5)
REV_PEN = 1.5  # relative cost of one metre in reverse
SWITCH_PEN = 3.0  # cost of a direction change [equivalent m]
GOAL_POS, GOAL_ANG = 0.2, math.radians(8.0)  # stricter than the env's success criterion
FOOTPRINT_DS = 0.1  # perimeter sampling; < row_width so that no row is skipped


def plan(
    p: EpisodeParams,
    start: np.ndarray | None = None,
    max_exp: int = 200_000,
    max_segments: int | None = None,
    margin: float = 0.0,
    steer_pen: float = 0.0,
):
    """Returns (poses (N,3) every SUB metres, n_expansions) or (None, n).

    `start` defaults to the scenario's nominal start pose.
    `max_segments` limits the number of segments (direction changes + 1). Without
    a limit, with reversing almost any headland admits a manoeuvre with many
    segments (e.g. 10 with H=1.5 m), which is not acceptable in practice.
    `margin` > 0 requires that minimum lateral clearance to the rows (safety
    margin for tracking the path with a real controller); 0 = no margin, as in
    the feasibility label.
    `steer_pen` > 0 penalises changing the steering angle between primitives
    [equivalent m per full sweep from -delta_max to +delta_max], as in the
    usual Hybrid A*: it gives paths with fewer curvature jumps, which a vehicle
    with slow steering can follow.
    """
    max_switches = None if max_segments is None else max_segments - 1
    s0 = start_pose(p) if start is None else np.asarray(start, dtype=float)
    g = goal_pose(p)
    L, dmax = p.vehicle.L, p.vehicle.delta_max
    deltas = [-dmax, -dmax / 2, 0.0, dmax / 2, dmax]

    def key(x, y, th, sw):
        # with a segment limit, the number of changes is part of the state:
        # reaching the same place with fewer changes leaves more room afterwards
        k = (round(x / XY_RES), round(y / XY_RES), round(wrap_angle(th) / TH_RES))
        return k if max_switches is None else (*k, sw)

    def h(x, y, th):
        return math.hypot(g[0] - x, g[1] - y) + abs(wrap_angle(g[2] - th))

    if margin > 0:
        # in narrow rows the start or goal already has less clearance: the
        # margin cannot demand more than they allow
        clr = [footprint_min_row_distance(*q, p, footprint_points(*q, p, ds=FOOTPRINT_DS)) for q in (s0, g)]
        margin = min(margin, *(0.9 * c for c in clr))

    def collides(x, y, th):
        pts = footprint_points(x, y, th, p, ds=FOOTPRINT_DS)
        if check_footprint_collision(x, y, th, p, pts)[0]:
            return True
        return margin > 0 and footprint_min_row_distance(x, y, th, p, pts) < margin

    start = (float(s0[0]), float(s0[1]), float(s0[2]))
    if collides(*start):
        return None, 0
    # the vehicle starts in forward gear (gear=1, 0 changes)
    openq = [(h(*start), 0.0, start, 1, 0, None, [start], 0.0)]
    closed: dict = {}
    n = 0
    while openq and n < max_exp:
        _, cost, st, gear, sw, par, trace, de_prev = heapq.heappop(openq)
        k = key(*st, sw)
        if k in closed:
            continue
        closed[k] = (par, trace)
        n += 1
        x, y, th = st
        if math.hypot(g[0] - x, g[1] - y) < GOAL_POS and abs(wrap_angle(g[2] - th)) < GOAL_ANG:
            segs = []
            while k is not None:
                par, trace = closed[k]
                segs.append(trace)
                k = par
            return np.array([q for seg in segs[::-1] for q in seg]), n
        for d in (1, -1):
            nsw = sw + (d != gear)
            if max_switches is not None and nsw > max_switches:
                continue
            for de in deltas:
                xx, yy, tt = x, y, th
                trace = []
                for _ in range(int(round(STEP / SUB))):
                    xx += d * SUB * math.cos(tt)
                    yy += d * SUB * math.sin(tt)
                    tt = wrap_angle(tt + d * SUB / L * math.tan(de))
                    if collides(xx, yy, tt):
                        break
                    trace.append((xx, yy, tt))
                else:
                    if key(xx, yy, tt, nsw) in closed:
                        continue
                    c = cost + STEP * (REV_PEN if d < 0 else 1.0)
                    c += SWITCH_PEN if d != gear else 0.0
                    c += steer_pen * abs(de - de_prev) / (2 * dmax)
                    heapq.heappush(openq, (c + h(xx, yy, tt), c, (xx, yy, tt), d, nsw, k, trace, de))
    return None, n


def count_segments(poses: np.ndarray) -> int:
    """Number of segments (direction changes + 1) of a pose trajectory."""
    step = np.diff(poses[:, :2], axis=0)
    fwd = np.sign(step[:, 0] * np.cos(poses[:-1, 2]) + step[:, 1] * np.sin(poses[:-1, 2]))
    return 1 + int(np.sum(fwd[1:] != fwd[:-1]))
