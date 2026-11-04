"""Linea base clasica: Hybrid A* + pure pursuit con logica de marcha.

Al empezar cada episodio planifica con Hybrid A* (como mucho 5 tramos) desde la
pose real. Con `vehicle="real"` usa los parametros reales del vehiculo (cota
superior privilegiada, como E); con `vehicle="nominal"`, los del Twizy (lo que
haria un sistema clasico sin identificar el vehiculo). Si no hay plan, se queda
parado (reconoce el caso como imposible).

Seguimiento: el plan se parte en tramos por sentido de marcha; pure pursuit
sobre el tramo actual (en marcha atras con la curvatura cambiada de signo);
al llegar al final de un tramo se pasa al siguiente (el entorno detiene el
vehiculo y cambia la marcha). Acciones normalizadas a [-1, 1].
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


class PurePursuitPolicy:
    def __init__(self, env, vehicle: str = "real", lookahead: float = 0.8, v_fwd: float = 0.6,
                 v_rev: float = 0.4, end_tol: float = 0.15, max_exp: int = 150_000):
        self.env, self.vehicle = env, vehicle
        self.Ld, self.v_fwd, self.v_rev, self.end_tol, self.max_exp = lookahead, v_fwd, v_rev, end_tol, max_exp
        self.segs: list | None = None
        self.k = 0
        self.idx = 0

    def _replan(self) -> None:
        base = self.env.unwrapped
        p = base.params
        if self.vehicle == "nominal":
            p = EpisodeParams(vehicle=VehicleParams(), crop=p.crop)
        poses, _ = plan(p, start=base._state[:3].copy(), max_exp=self.max_exp, max_segments=5)
        self.segs = split_segments(poses) if poses is not None and len(poses) > 1 else []
        self.k, self.idx = 0, 0

    def _normalize(self, v: float, delta: float) -> np.ndarray:
        veh = self.env.unwrapped.params.vehicle
        a0 = v / veh.v_max if v >= 0 else v / veh.v_rev_max
        return np.array([a0, delta / math.radians(DEFAULT_DELTA_ABS_DEG)], dtype=np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        base = self.env.unwrapped
        if base._steps == 0 or self.segs is None:
            self._replan()
        if not self.segs or self.k >= len(self.segs):
            return self._normalize(0.0, 0.0)
        x, y, th = base._state[:3]
        L = base.params.vehicle.L
        pts, d = self.segs[self.k]
        # punto mas cercano, solo hacia delante en el tramo
        lo, hi = self.idx, min(self.idx + 40, len(pts))
        j = lo + int(np.argmin(np.hypot(pts[lo:hi, 0] - x, pts[lo:hi, 1] - y)))
        self.idx = j
        dist_end = math.hypot(pts[-1, 0] - x, pts[-1, 1] - y)
        if dist_end < self.end_tol or j >= len(pts) - 1:
            self.k += 1
            self.idx = 0
            if self.k >= len(self.segs):
                return self._normalize(0.0, 0.0)
            pts, d = self.segs[self.k]
            dist_end = math.hypot(pts[-1, 0] - x, pts[-1, 1] - y)
        # punto objetivo a distancia de anticipacion
        dd = np.hypot(pts[self.idx:, 0] - x, pts[self.idx:, 1] - y)
        far = np.flatnonzero(dd >= self.Ld)
        tx, ty = pts[self.idx + far[0], :2] if len(far) else pts[-1, :2]
        heading = th if d > 0 else th + math.pi
        alpha = math.atan2(ty - y, tx - x) - heading
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))
        kappa = 2 * math.sin(alpha) / max(self.Ld, 1e-3)
        delta = math.atan(L * kappa) if d > 0 else math.atan(-L * kappa)
        dmax = base.params.vehicle.delta_max
        delta = float(np.clip(delta, -dmax, dmax))
        v_ref = self.v_fwd if d > 0 else self.v_rev
        v = d * min(v_ref, max(0.15, 0.8 * dist_end))  # frena al acercarse al final del tramo
        return self._normalize(v, delta)


def make_policy(env, vehicle: str = "real", **kw) -> PurePursuitPolicy:
    return PurePursuitPolicy(env, vehicle=vehicle, **kw)
