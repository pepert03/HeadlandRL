"""Dubins curves: minimum length and trajectory reconstruction.

Used for:
  - RL reward shaping: progress is measured on the Dubins length to the
    goal (which accounts for the detour required by the headland) rather
    than on the Euclidean distance (which penalises it).
  - (phase 6) classical Dubins + Pure Pursuit baseline: `dubins_solution`
    also returns the parameters (t, p, q) to reconstruct the path.

Standard normalised formulation (Shkel-Lumelsky): the problem is moved to
the start frame and scaled by the minimum radius.
"""
from __future__ import annotations

import math

TWO_PI = 2.0 * math.pi


def _mod(a: float) -> float:
    return a % TWO_PI


def _transform(x0, y0, th0, x1, y1, th1, r_min):
    """Translates/rotates the goal into the start frame and scales by r_min."""
    dx = x1 - x0
    dy = y1 - y0
    d = math.hypot(dx, dy) / r_min
    theta = math.atan2(dy, dx) % TWO_PI
    alpha = (th0 - theta) % TWO_PI
    beta = (th1 - theta) % TWO_PI
    return alpha, beta, d


def _lsl(alpha, beta, d):
    sa, sb, ca, cb = math.sin(alpha), math.sin(beta), math.cos(alpha), math.cos(beta)
    cos_ab = math.cos(alpha - beta)
    tmp0 = d + sa - sb
    p_sq = 2.0 + d * d - 2.0 * cos_ab + 2.0 * d * (sa - sb)
    if p_sq < 0:
        return None
    tmp1 = math.atan2(cb - ca, tmp0)
    t = _mod(-alpha + tmp1)
    p = math.sqrt(p_sq)
    q = _mod(beta - tmp1)
    return t, p, q


def _rsr(alpha, beta, d):
    sa, sb, ca, cb = math.sin(alpha), math.sin(beta), math.cos(alpha), math.cos(beta)
    cos_ab = math.cos(alpha - beta)
    tmp0 = d - sa + sb
    p_sq = 2.0 + d * d - 2.0 * cos_ab + 2.0 * d * (sb - sa)
    if p_sq < 0:
        return None
    tmp1 = math.atan2(ca - cb, tmp0)
    t = _mod(alpha - tmp1)
    p = math.sqrt(p_sq)
    q = _mod(-beta + tmp1)
    return t, p, q


def _lsr(alpha, beta, d):
    sa, sb, ca, cb = math.sin(alpha), math.sin(beta), math.cos(alpha), math.cos(beta)
    cos_ab = math.cos(alpha - beta)
    p_sq = -2.0 + d * d + 2.0 * cos_ab + 2.0 * d * (sa + sb)
    if p_sq < 0:
        return None
    p = math.sqrt(p_sq)
    tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
    t = _mod(-alpha + tmp)
    q = _mod(-beta + tmp)
    return t, p, q


def _rsl(alpha, beta, d):
    sa, sb, ca, cb = math.sin(alpha), math.sin(beta), math.cos(alpha), math.cos(beta)
    cos_ab = math.cos(alpha - beta)
    p_sq = -2.0 + d * d + 2.0 * cos_ab - 2.0 * d * (sa + sb)
    if p_sq < 0:
        return None
    p = math.sqrt(p_sq)
    tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
    t = _mod(alpha - tmp)
    q = _mod(beta - tmp)
    return t, p, q


def _rlr(alpha, beta, d):
    sa, sb, ca, cb = math.sin(alpha), math.sin(beta), math.cos(alpha), math.cos(beta)
    cos_ab = math.cos(alpha - beta)
    tmp = (6.0 - d * d + 2.0 * cos_ab + 2.0 * d * (sa - sb)) / 8.0
    if abs(tmp) > 1.0:
        return None
    p = _mod(TWO_PI - math.acos(tmp))
    t = _mod(alpha - math.atan2(ca - cb, d - sa + sb) + p / 2.0)
    q = _mod(alpha - beta - t + p)
    return t, p, q


def _lrl(alpha, beta, d):
    sa, sb, ca, cb = math.sin(alpha), math.sin(beta), math.cos(alpha), math.cos(beta)
    cos_ab = math.cos(alpha - beta)
    tmp = (6.0 - d * d + 2.0 * cos_ab + 2.0 * d * (sb - sa)) / 8.0
    if abs(tmp) > 1.0:
        return None
    p = _mod(TWO_PI - math.acos(tmp))
    t = _mod(-alpha - math.atan2(ca - cb, d + sa - sb) + p / 2.0)
    q = _mod(beta - alpha - t + p)
    return t, p, q


_SOLVERS = {"LSL": _lsl, "RSR": _rsr, "LSR": _lsr, "RSL": _rsl, "RLR": _rlr, "LRL": _lrl}


def dubins_solution(x0, y0, th0, x1, y1, th1, r_min):
    """Best Dubins solution: (type, t, p, q, length [m]).

    t, q: turns (rad, in units normalised by r_min); p: middle segment
    (straight in CSC, turn in CCC). Length = (t+p+q)*r_min.
    """
    alpha, beta, d = _transform(x0, y0, th0, x1, y1, th1, r_min)
    best = None
    for name, fn in _SOLVERS.items():
        sun = fn(alpha, beta, d)
        if sun is None:
            continue
        t, p, q = sun
        length = (t + p + q) * r_min
        if best is None or length < best[4]:
            best = (name, t, p, q, length)
    if best is None:
        raise RuntimeError("no Dubins solution (should not happen for CSC)")
    return best


def dubins_path_length(x0, y0, th0, x1, y1, th1, r_min) -> float:
    """Length of the shortest Dubins path [m]."""
    return dubins_solution(x0, y0, th0, x1, y1, th1, r_min)[4]


def dubins_reference_poses(x0, y0, th0, x1, y1, th1, r_min, ds=0.1):
    """Poses (x, y, th) spaced ~ds apart along the best Dubins path.

    The last pose is exactly the goal with its heading. Used for backplay
    (spawning along the reference) and for phase 6.
    """
    pts = sample_dubins_path(x0, y0, th0, x1, y1, th1, r_min, ds=ds)
    poses = []
    for i in range(len(pts)):
        j = min(i + 1, len(pts) - 1)
        k = max(i - 1, 0)
        th = math.atan2(pts[j][1] - pts[k][1], pts[j][0] - pts[k][0])
        poses.append((pts[i][0], pts[i][1], th))
    poses[-1] = (x1, y1, th1)
    return poses


def sample_dubins_path(x0, y0, th0, x1, y1, th1, r_min, ds=0.1):
    """Reconstructs (x, y) points of the best Dubins path every `ds` metres."""
    name, t, p, q, _ = dubins_solution(x0, y0, th0, x1, y1, th1, r_min)
    if name in ("LSL", "RSR", "LSR", "RSL"):
        segs = [(name[0], t), ("S", p), (name[2], q)]
    else:  # RLR / LRL: curved middle segment in the opposite direction
        mid = "L" if name == "RLR" else "R"
        segs = [(name[0], t), (mid, p), (name[2], q)]
    pts = [(x0, y0)]
    x, y, th = x0, y0, th0
    for kind, plen in segs:
        s = 0.0
        while s < plen * r_min - 1e-9:
            step = min(ds, plen * r_min - s)
            if kind == "S":
                x += step * math.cos(th)
                y += step * math.sin(th)
            else:
                turn = 1.0 if kind == "L" else -1.0
                dth = turn * step / r_min
                # exact arc integration
                x += r_min * (math.sin(th + dth) - math.sin(th)) * turn
                y += r_min * (-math.cos(th + dth) + math.cos(th)) * turn
                th += dth
            s += step
            pts.append((x, y))
    return pts
