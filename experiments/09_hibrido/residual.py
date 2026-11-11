"""RL residual sobre el seguidor clasico (experimento 09, paso 3).

En cada paso el seguidor clasico (rear-wheel feedback, clasico.py) calcula su orden a_c y la
politica ve la observacion del entorno mas a_c y los errores de seguimiento. Su accion r es una
CORRECCION: el vehiculo recibe clip(a_c + escala * r, -1, 1). Con r = 0 conduce exactamente el
clasico, asi que el aprendizaje parte de su 66 % y solo tiene que aprender a corregir.

Camino que sigue el seguidor:
  - entrenamiento: el camino guia de la biblioteca (el mismo del backplay y de la recompensa), sin
    planificar; "replanificar" es volver a proyectarse sobre el. El backplay arranca a mitad de
    camino: el seguidor busca el punto mas cercano en posicion y orientacion.
  - examen (sin camino guia): planifica con Hybrid A* con margen, como la solucion clasica.

Con `planes:` (planes_margen.py) el entrenamiento sigue el plan CON MARGEN precalculado de cada
escenario de la biblioteca, como en el examen; el camino guia sin margen solo se usa si no hay plan.

Con `replanificar: true` solo el plan inicial sale del fichero; al desviarse, el seguidor replanifica
con Hybrid A* desde donde esta, como en el examen. Sin ello solo se reproyecta sobre el plan, y la orden
base es mucho peor que la del examen (40 % frente a 57 % con dinamica no modelada 0,5; base_cero.py).

Se activa con `residual: {escala: 0.5, vehiculo: real, planes: data/libraries/joint_v1_planes.npz}`
en la config (build_env lo envuelve).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "07_benchmark"))

import clasico  # noqa: E402

N_FEAT = 8  # orden del clasico (2), error lateral, de orientacion, curvatura, distancia al final, sentido, hay plan


class GuideTracker(clasico.PathTrackerPolicy):
    """Seguidor clasico que, si hay camino guia, lo sigue en vez de planificar."""

    def __init__(self, env, vehicle: str = "real", replan_astar: bool = False, **kw):
        super().__init__(env, vehicle=vehicle, **kw)
        self.path: np.ndarray | None = None
        self.replan_astar = replan_astar  # replanificaciones con Hybrid A*, como en el examen

    def _replan(self) -> None:
        if self.path is None or len(self.path) < 2 or (self.replan_astar and self.n_replans > 0):
            return super()._replan()
        self.segs = [(pts, d, clasico._curvature(pts)) for pts, d in clasico.split_segments(self.path)]
        self.margin_used = None
        # punto mas cercano en posicion y orientacion (en las maniobras en 3 tramos el camino se cruza)
        x, y, th = self.env.unwrapped._state[:3]
        best = (math.inf, 0, 0)
        for k, (pts, _, _) in enumerate(self.segs):
            dth = np.abs(np.arctan2(np.sin(pts[:, 2] - th), np.cos(pts[:, 2] - th)))
            c = np.hypot(pts[:, 0] - x, pts[:, 1] - y) + 0.5 * dth
            j = int(np.argmin(c))
            if c[j] < best[0]:
                best = (float(c[j]), k, j)
        _, self.k, self.idx = best

    def features(self) -> np.ndarray:
        """Errores de seguimiento respecto al punto actual del camino (0 si no hay plan)."""
        if not self.segs or self.k >= len(self.segs):
            return np.zeros(N_FEAT - 2, np.float32)
        x, y, th = self.env.unwrapped._state[:3]
        pts, d, kap = self.segs[self.k]
        j = min(self.idx, len(pts) - 1)
        px, py, pth = pts[j]
        e = -(x - px) * math.sin(pth) + (y - py) * math.cos(pth)
        e_th = math.atan2(math.sin(th - pth), math.cos(th - pth))
        dist_end = math.hypot(pts[-1, 0] - x, pts[-1, 1] - y)
        return np.array([np.clip(e, -2, 2), e_th, np.clip(kap[j], -2, 2), min(dist_end, 10.0), d, 1.0],
                        np.float32)


class ResidualTracker(gym.Wrapper):
    """Accion = orden del seguidor clasico + escala * correccion de la politica (acciones en [-1, 1])."""

    def __init__(self, env: gym.Env, escala: float = 0.5, vehiculo: str = "real", train_replans: int = 3,
                 planes: str | None = None, replanificar: bool = False):
        super().__init__(env)
        self.planes = None
        if planes:
            d = np.load(Path(__file__).resolve().parents[2] / planes)
            self.planes = (d["poses"].astype(np.float64), d["offsets"])
        self.escala = float(escala)
        self.tracker = GuideTracker(env, vehicle=vehiculo, replan_astar=replanificar)
        self.train_replans = train_replans
        lo = np.concatenate([env.observation_space.low, np.full(N_FEAT, -10.0, np.float32)])
        hi = np.concatenate([env.observation_space.high, np.full(N_FEAT, 10.0, np.float32)])
        self.observation_space = spaces.Box(lo, hi, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._a_c = np.zeros(2, np.float32)

    def _obs(self, obs: np.ndarray) -> np.ndarray:
        self._a_c = np.asarray(self.tracker(obs), np.float32)
        return np.concatenate([obs, self._a_c, self.tracker.features()]).astype(np.float32)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        base = self.env.unwrapped
        ref = base._ref_override
        # con camino guia (entrenamiento) se sigue ese camino; sin el (examen), Hybrid A* con margen
        path = ref if ref is not None and len(ref) > 1 else None
        if path is not None and self.planes is not None and base._scenario_idx >= 0:
            poses, off = self.planes
            i = base._scenario_idx
            if i + 1 < len(off) and off[i + 1] - off[i] > 1:
                path = poses[off[i]:off[i + 1]]
        self.tracker.path = path
        self.tracker.max_replans = self.train_replans if self.tracker.path is not None else 3
        self.tracker.segs = None
        return self._obs(obs), info

    def step(self, action):
        a = np.clip(self._a_c + self.escala * np.clip(np.asarray(action, np.float32), -1, 1), -1, 1)
        obs, r, term, trunc, info = self.env.step(a)
        return self._obs(obs), r, term, trunc, info
