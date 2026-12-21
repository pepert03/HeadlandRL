"""Hybrid A* with batched collision checks: the same path as classical/hybrid_astar.plan, faster.

Each expansion checks the 10 primitives (40 poses) at once instead of pose by pose. The operations and their order
are those of the original, so the result is identical (tests/test_mppi.py). Straight row ends only.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from headland_rl.classical.hybrid_astar import (FOOTPRINT_DS, GOAL_ANG, GOAL_POS, REV_PEN, STEP, SUB, SWITCH_PEN,
                                                TH_RES, XY_RES)
from headland_rl.envs.geometry import (_footprint_local, footprint_min_row_distance, footprint_points, goal_pose,
                                       start_pose, row_end_tan, wrap_angle)


def plan(p, start=None, max_exp: int = 200_000, max_segments: int | None = None, margin: float = 0.0,
         steer_pen: float = 0.0):
    crop, veh = p.crop, p.vehicle
    assert row_end_tan(crop) == 0 and getattr(crop, "edge_angle_deg", None) is None
    max_sw = None if max_segments is None else max_segments - 1
    s0 = start_pose(p) if start is None else np.asarray(start, dtype=float)
    g = goal_pose(p)
    gx, gy, gth = float(g[0]), float(g[1]), float(g[2])
    L, dmax = veh.L, veh.delta_max
    deltas = [-dmax, -dmax / 2, 0.0, dmax / 2, dmax]
    local = _footprint_local(veh.L, veh.front_overhang, veh.rear_overhang, veh.width, FOOTPRINT_DS)
    lx, ly = local[:, 0][None], local[:, 1][None]
    above, below = crop.headland_width + crop.y_margin_top, -crop.crop_depth
    left, right = -crop.x_margin, crop.n_lanes * crop.row_spacing + crop.x_margin
    rs, clearance = crop.row_spacing, (crop.row_spacing - crop.row_width) / 2.0

    def key(x, y, th, sw):
        k = (round(x / XY_RES), round(y / XY_RES), round(wrap_angle(th) / TH_RES))
        return k if max_sw is None else (*k, sw)

    def h(x, y, th):
        return math.hypot(gx - x, gy - y) + abs(wrap_angle(gth - th))

    if margin > 0:
        clr = [footprint_min_row_distance(*q, p, footprint_points(*q, p, ds=FOOTPRINT_DS)) for q in (s0, g)]
        margin = min(margin, *(0.9 * c for c in clr))

    def collide(poses: list) -> np.ndarray:
        x, y = np.array([q[0] for q in poses])[:, None], np.array([q[1] for q in poses])[:, None]
        c, s = np.array([math.cos(q[2]) for q in poses])[:, None], np.array([math.sin(q[2]) for q in poses])[:, None]
        px, py = x + c * lx - s * ly, y + s * lx + c * ly
        dc = np.abs(px - np.round(px / rs) * rs)
        hit = (py > above) | (py < below) | (px < left) | (px > right)
        inside = py < 0.0
        hit |= inside & (dc > clearance)
        if margin > 0:
            hit |= inside & (np.maximum(0.0, clearance - dc) < margin)
        return hit.any(1)

    s_start = (float(s0[0]), float(s0[1]), float(s0[2]))
    if collide([s_start])[0]:
        return None, 0
    n_sub = int(round(STEP / SUB))
    openq = [(h(*s_start), 0.0, s_start, 1, 0, None, [s_start], 0.0)]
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
        if math.hypot(gx - x, gy - y) < GOAL_POS and abs(wrap_angle(gth - th)) < GOAL_ANG:
            segs = []
            while k is not None:
                par, trace = closed[k]
                segs.append(trace)
                k = par
            return np.array([q for seg in segs[::-1] for q in seg]), n
        children, poses = [], []
        for d in (1, -1):
            nsw = sw + (d != gear)
            if max_sw is not None and nsw > max_sw:
                continue
            for de in deltas:
                xx, yy, tt = x, y, th
                tr = []
                turn = d * SUB / L * math.tan(de)
                for _ in range(n_sub):
                    xx += d * SUB * math.cos(tt)
                    yy += d * SUB * math.sin(tt)
                    tt = wrap_angle(tt + turn)
                    tr.append((xx, yy, tt))
                if key(xx, yy, tt, nsw) in closed:
                    continue
                children.append((d, de, nsw, tr))
                poses += tr
        if not children:
            continue
        blocked = collide(poses).reshape(-1, n_sub).any(1)
        for (d, de, nsw, tr), m in zip(children, blocked):
            if m:
                continue
            c = cost + STEP * (REV_PEN if d < 0 else 1.0)
            c += SWITCH_PEN if d != gear else 0.0
            c += steer_pen * abs(de - de_prev) / (2 * dmax)
            heapq.heappush(openq, (c + h(*tr[-1]), c, tr[-1], d, nsw, k, tr, de))
    return None, n
