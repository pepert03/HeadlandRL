"""Hybrid A* cinematico con la huella completa del vehiculo.

Busca sobre primitivas de arco (adelante/atras, 5 angulos de direccion)
comprobando colision con toda la huella, y penaliza marcha atras y cambios de
sentido. Es cinematico: no modela tau_v / tau_delta ni el tiempo de cambio de
marcha. Usos: referencia de backplay (scripts/plan_reference.py) y etiqueta
de factibilidad de los escenarios de evaluacion (scripts/build_eval_set.py).

Si agota la busqueda sin llegar, el escenario se considera inviable "a la
resolucion del planificador": con primitivas mas finas podria existir una
maniobra, asi que la etiqueta es una aproximacion conservadora.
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

STEP = 0.4  # longitud de cada primitiva [m]
SUB = 0.1  # paso de comprobacion de colision (y de la referencia) [m]
XY_RES = 0.15
TH_RES = math.radians(7.5)
REV_PEN = 1.5  # coste relativo de un metro marcha atras
SWITCH_PEN = 3.0  # coste de un cambio de sentido [m equivalentes]
GOAL_POS, GOAL_ANG = 0.2, math.radians(8.0)  # mas estricto que el exito del env
FOOTPRINT_DS = 0.1  # muestreo del perimetro; < row_width para no saltarse filas


def plan(
    p: EpisodeParams,
    start: np.ndarray | None = None,
    max_exp: int = 200_000,
    max_segments: int | None = None,
    margin: float = 0.0,
    steer_pen: float = 0.0,
):
    """Retorna (poses (N,3) cada SUB metros, n_expansiones) o (None, n).

    `start` por defecto es la pose de salida nominal del escenario.
    `max_segments` limita los tramos (cambios de sentido + 1). Sin limite,
    con marcha atras casi cualquier cabecera admite una maniobra de muchos
    tramos (p.ej. 10 con H=1.5 m), que no es aceptable en la practica.
    `margin` > 0 exige esa holgura lateral minima a las filas (margen de
    seguridad para seguir el camino con un controlador real); 0 = sin margen,
    como en la etiqueta de factibilidad.
    `steer_pen` > 0 penaliza cambiar de angulo de direccion entre primitivas
    [m equivalentes por recorrido completo de -delta_max a +delta_max], como en
    el Hybrid A* habitual: da caminos con menos saltos de curvatura, que un
    vehiculo con direccion lenta puede seguir.
    """
    max_switches = None if max_segments is None else max_segments - 1
    s0 = start_pose(p) if start is None else np.asarray(start, dtype=float)
    g = goal_pose(p)
    L, dmax = p.vehicle.L, p.vehicle.delta_max
    deltas = [-dmax, -dmax / 2, 0.0, dmax / 2, dmax]

    def key(x, y, th, sw):
        # con limite de tramos, el numero de cambios forma parte del estado:
        # llegar al mismo sitio con menos cambios deja mas margen despues
        k = (round(x / XY_RES), round(y / XY_RES), round(wrap_angle(th) / TH_RES))
        return k if max_switches is None else (*k, sw)

    def h(x, y, th):
        return math.hypot(g[0] - x, g[1] - y) + abs(wrap_angle(g[2] - th))

    if margin > 0:
        # en calles estrechas la salida o la llegada ya tienen menos holgura: el
        # margen no puede exigir mas de lo que permiten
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
    # el vehiculo arranca con la marcha adelante engranada (gear=1, 0 cambios)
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
    """Numero de tramos (cambios de sentido + 1) de una trayectoria de poses."""
    step = np.diff(poses[:, :2], axis=0)
    fwd = np.sign(step[:, 0] * np.cos(poses[:-1, 2]) + step[:, 1] * np.sin(poses[:-1, 2]))
    return 1 + int(np.sum(fwd[1:] != fwd[:-1]))
