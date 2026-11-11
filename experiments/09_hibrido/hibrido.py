"""Solucion hibrida: seguidor clasico (Hybrid A* + rear-wheel feedback) + politica aprendida.

La politica aprendida y la clasica fallan en escenarios distintos (dia 9 de noviembre): si en
cada escenario se usara la que acierta, se completaria el 80 %, frente al 57 % y el 66 %.

HybridPolicy conduce con el clasico y pasa el control a la politica aprendida (sin vuelta atras)
cuando se da alguno de estos disparadores, fijados ANTES de mirar el examen:
  - sin_plan:  Hybrid A* no encuentra camino (el clasico se quedaria parado hasta agotar el tiempo);
  - atascado:  en los ultimos 6 s el vehiculo no se ha movido mas de 0,15 m;
  - desviado:  agoto las replanificaciones y sigue a mas de replan_dev del camino;
  - alarma:    (opcional) la alarma de movimiento real (experimento 02) supera su umbral durante
               `patience` pasos: el vehiculo no se comporta como el modelo que usa el clasico.
Opcionalmente, un selector decide al empezar quien conduce (ver selector.py).

  uv run python scripts/evaluate_regimes.py --model hibrido:real:runs/E_pert/seed_0/best_model.zip \
      --config configs/train_E_pert.yaml --workers 8
"""
from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "07_benchmark"))
sys.path.insert(0, str(HERE.parent / "02_monitor_seguridad"))

import clasico  # noqa: E402

STALL_S, STALL_M = 6.0, 0.15


def load_rl(path: str):
    """Politica obs -> accion: .zip de SB3 (oraculo) o .pt de un alumno F (geometria del mapa)."""
    if path.endswith(".pt"):
        from headland_rl.adaptation import load_student

        return load_student(path, True)
    from stable_baselines3 import PPO

    m = PPO.load(path, device="cpu")
    return lambda obs: m.predict(obs, deterministic=True)[0]


class HybridPolicy:
    def __init__(self, env, vehicle: str, rl_path: str, phys_path: str | None = None,
                 alarm_thr: float = 0.2, patience: int = 3, selector=None):
        self.env = env
        self.tracker = clasico.make_policy(env, vehicle=vehicle)
        self.rl = load_rl(rl_path)
        self.selector = selector
        self.monitor = None
        if phys_path:  # alarma de movimiento real: necesita la estimacion de un alumno F
            from monitor import PhysicalMonitor

            assert rl_path.endswith(".pt"), "la alarma usa la estimacion del alumno: --model con un .pt"
            self.monitor = PhysicalMonitor(self.rl, phys_path)
        self.alarm_thr, self.patience = alarm_thr, patience
        self.stats: dict[str, int] = {}
        self._reset()

    def _reset(self) -> None:
        self.mode = "clasico"
        self.trigger = None
        self.pos: deque = deque(maxlen=int(round(STALL_S / self.env.unwrapped.dt)) + 1)
        self.over = 0
        if self.monitor is not None:
            self.monitor.reset()

    def _switch(self, why: str) -> None:
        self.mode, self.trigger = "rl", why
        self.stats[why] = self.stats.get(why, 0) + 1

    def _off_path(self) -> bool:
        t = self.tracker
        if not t.segs or t.k >= len(t.segs) or t.n_replans < t.max_replans:
            return False
        x, y = self.env.unwrapped._state[:2]
        pts = t.segs[t.k][0]
        return float(np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y))) > t.replan_dev

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        base = self.env.unwrapped
        if base._steps == 0:
            self._reset()
            a = self.tracker(obs)  # primera planificacion: el selector decide con ese plan
            if self.selector is not None and self.selector(self.env, self.tracker) == "rl":
                self._switch("selector")
        elif self.mode == "clasico":
            a = self.tracker(obs)
        if self.mode == "clasico":
            self.pos.append(base._state[:2].copy())
            if self.tracker.segs == []:
                self._switch("sin_plan")
            elif len(self.pos) == self.pos.maxlen and np.hypot(*(self.pos[-1] - self.pos[0])) < STALL_M:
                self._switch("atascado")
            elif self._off_path():
                self._switch("desviado")
            elif self.monitor is not None:
                s = self.monitor.update(obs, a)
                self.over = self.over + 1 if (np.isfinite(s) and s > self.alarm_thr) else 0
                if self.over >= self.patience:
                    self._switch("alarma")
            if self.mode == "clasico":
                return a
        return self.rl(obs)


def make_policy(env, spec: str) -> HybridPolicy:
    """spec = '<real|nominal>:<politica .zip|.pt>[:fisico=<predictor.pt>][:umbral=<x>][:selector=<json>]'."""
    parts = spec.split(":")
    vehicle, rl_path = parts[0], parts[1]
    kw = dict(p.split("=", 1) for p in parts[2:])
    selector = None
    if kw.get("selector"):
        from selector import Selector

        selector = Selector.load(kw["selector"])
    return HybridPolicy(env, vehicle, rl_path, phys_path=kw.get("fisico"),
                        alarm_thr=float(kw.get("umbral", 0.2)), selector=selector)
