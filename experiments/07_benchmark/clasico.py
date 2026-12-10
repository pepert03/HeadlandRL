"""Linea base clasica: Hybrid A* + seguidor de trayectoria con logica de marcha.

Al empezar cada episodio planifica con Hybrid A* (como mucho 5 tramos) desde la
pose real. Con `vehicle="real"` usa los parametros reales del vehiculo (cota
superior privilegiada, como E); con `vehicle="nominal"`, los del Twizy (lo que
haria un sistema clasico sin identificar el vehiculo). Si no hay plan, se queda
parado (reconoce el caso como imposible).

Planificacion con margen de seguridad: Hybrid A* sin margen da caminos a 4-8 cm
de las filas, y cualquier error de seguimiento acaba en choque. Se intenta con
holgura minima de 0,20 m, luego 0,10 m y por ultimo sin margen.

Seguimiento: el plan se parte en tramos por sentido de marcha. En cada tramo,
control "rear-wheel feedback" (Samson; el de PythonRobotics), valido adelante y
atras: curvatura del camino como prealimentacion, leida un poco por delante
(|v| * tau_delta) para compensar el retardo de la direccion, mas correccion del
error lateral y de orientacion. Si las ruedas aun no han llegado al angulo
pedido, frena (como haria un conductor). Al final de un tramo se pasa al
siguiente (el entorno detiene el vehiculo y cambia la marcha). Acciones
normalizadas a [-1, 1].

Ajuste (5 nov 2026) en 40 escenarios de la biblioteca de ENTRENAMIENTO, no del examen:
  sin replanificar 24/40; por defecto anterior 26/40; tau_speed 0.6 + lag_gain 1.0 28/40
  (elegido); steer_pen 5 19/40.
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


# Ganancias del seguidor (las de PathTrackerPolicy por defecto, ajustadas el 5 de noviembre en la biblioteca de
# entrenamiento). El planificador sin politicas del experimento 14 usa estas mismas.
PAR_SEGUIDOR = dict(v_fwd=0.8, v_rev=0.5, v_min=0.08, k_e=1.5, k_th=1.5, end_tol=0.12, tau_speed=0.6, lag_gain=1.0,
                    replan_dev=0.35)


def orden_seguidor(estado, segs: list, k: int, idx: int, model: VehicleParams, *, v_fwd: float, v_rev: float,
                   v_min: float, k_e: float, k_th: float, end_tol: float, tau_speed: float, lag_gain: float,
                   replan_dev: float) -> tuple[float, float, int, int, str]:
    """Un paso del seguidor, sin estado propio: (v, delta, k, idx, evento) en unidades fisicas.

    `estado` = (x, y, th, v, delta) medido; `segs` = tramos (puntos, sentido, curvatura); (k, idx) = tramo y punto
    por los que va (requiere k < len(segs)); `model` = vehiculo que el controlador cree conducir. Evento: 'tramo'
    (acaba de terminar un tramo: la orden es parar, y k ya apunta al siguiente), 'fin' (era el ultimo), 'desvio'
    (esta a mas de `replan_dev` del camino; la orden es la de seguimiento y quien llama decide si replanifica) o ''.
    """
    x, y, th, v_now, delta_now = estado
    L, dmax = model.L, model.delta_max
    pts, d, kap = segs[k]
    # punto mas cercano, avanzando de forma monotona por el tramo
    lo, hi = idx, min(idx + 30, len(pts))
    j = lo + int(np.argmin(np.hypot(pts[lo:hi, 0] - x, pts[lo:hi, 1] - y)))
    # fin de tramo: cerca del ultimo punto, o en sus ultimos puntos y ya rebasado en el sentido de marcha
    ex, ey, eth = pts[-1]
    along = d * ((x - ex) * math.cos(eth) + (y - ey) * math.sin(eth))
    near_end = j >= len(pts) - 6
    if math.hypot(ex - x, ey - y) < end_tol or (near_end and along > 0) or j >= len(pts) - 1:
        if k + 1 >= len(segs):
            return 0.0, 0.0, k + 1, 0, "fin"
        return 0.0, float(delta_now), k + 1, 0, "tramo"  # parar; la siguiente llamada sigue el nuevo tramo
    px, py, pth = pts[j]
    desvio = math.hypot(px - x, py - y) > replan_dev
    # errores respecto a la orientacion del vehiculo en el camino (validos en ambos sentidos)
    e = -(x - px) * math.sin(pth) + (y - py) * math.cos(pth)
    e_th = math.atan2(math.sin(th - pth), math.cos(th - pth))
    # prealimentacion leida por delante para compensar el retardo de la direccion
    # con direccion lenta hay que ir mas despacio para que las ruedas sigan al camino
    v_ref = min(v_fwd if d > 0 else v_rev, tau_speed / max(model.tau_delta, 1e-3))
    ahead = int(round(max(abs(v_now), 0.2) * model.tau_delta / 0.1)) + 1
    kappa = float(kap[min(j + ahead, len(kap) - 1)])  # dtheta/ds segun la orientacion
    vs = d * max(abs(v_now), 0.2)  # velocidad con signo para la ley de control
    sinc = math.sin(e_th) / e_th if abs(e_th) > 1e-4 else 1.0
    omega = (vs * kappa * math.cos(e_th) / max(1.0 - kappa * e, 0.2)
             - k_th * abs(vs) * e_th - k_e * vs * sinc * e)
    delta = float(np.clip(math.atan2(L * omega, abs(vs)) * d, -dmax, dmax))
    # velocidad: frena al final del tramo y mientras las ruedas no han girado lo pedido
    dist_end = math.hypot(ex - x, ey - y)
    lag = abs(delta - delta_now) / max(dmax, 1e-3)
    v = v_ref * min(1.0, 1.2 * dist_end) * max(0.0, 1.0 - lag_gain * lag)
    v = d * max(v, v_min)
    return v, delta, k, j, ("desvio" if desvio else "")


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
        self.max_segments = max_segments  # 1 = solo hacia delante (bulb turn si no cabe un arco simple)
        self.segs: list | None = None
        self.k = 0
        self.idx = 0
        self.margin_used: float | None = None

    def _model(self) -> VehicleParams:
        """Vehiculo que el controlador cree conducir (el real, o el nominal del Twizy)."""
        veh = self.env.unwrapped.params.vehicle
        return veh if self.vehicle == "real" else VehicleParams()

    def _replan(self) -> None:
        base = self.env.unwrapped
        p = EpisodeParams(vehicle=self._model(), crop=base.params.crop)
        self.segs, self.margin_used = [], None
        for m in self.margins:
            poses, _ = plan(p, start=base.estado_medido()[:3], max_exp=self.max_exp,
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
            # plan inicial (el selector del hibrido decide con el, antes de cualquier replanificacion)
            segs = self.segs or []
            self.first_plan = {
                "margin": self.margin_used, "segments": len(segs),
                "length": float(sum(np.sum(np.hypot(*np.diff(s[0][:, :2], axis=0).T)) for s in segs))}
        if not self.segs or self.k >= len(self.segs):
            return self._normalize(0.0, 0.0)
        est = base.estado_medido()  # lo que miden los sensores
        v_now, delta_now = est[3], est[4]
        v, delta, self.k, self.idx, evento = orden_seguidor(
            est, self.segs, self.k, self.idx, self._model(), v_fwd=self.v_fwd, v_rev=self.v_rev, v_min=self.v_min,
            k_e=self.k_e, k_th=self.k_th, end_tol=self.end_tol, tau_speed=self.tau_speed, lag_gain=self.lag_gain,
            replan_dev=self.replan_dev)
        # replanificar si se ha alejado del camino (y esta casi parado, para que el
        # plan parta de un estado que el planificador cinematico sabe tratar)
        if evento == "desvio" and self.n_replans < self.max_replans:
            if abs(v_now) > 0.05:
                return self._normalize(0.0, delta_now)
            self.n_replans += 1
            self._replan()
            return self._normalize(0.0, delta_now)
        return self._normalize(v, delta)


def _curvature(pts: np.ndarray) -> np.ndarray:
    """Curvatura dtheta/ds con s en el sentido de la orientacion del vehiculo."""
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
