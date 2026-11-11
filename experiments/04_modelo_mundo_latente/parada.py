"""Alarma de parada con el modelo del mundo latente (experimentos 02 y 04).

F_pert conduce. En cada paso el modelo imagina `h` pasos manteniendo la orden propuesta; si el riesgo de
choque supera `riesgo` durante `paciencia` pasos seguidos, el vehiculo para (velocidad 0, volante quieto)
y se queda parado hasta el final del episodio: se avisa al operador. A diferencia del escudo, no hace
falta una orden alternativa buena.

El riesgo del modelo esta sesgado hacia arriba: al entrenar, los choques (0,16 % de los pasos) pesan
~630 veces mas. Un riesgo r corresponde aproximadamente a una probabilidad real
sigmoid(logit(r) - 6,45): 0,99 -> ~14 %, 0,999 -> ~61 %, 0,9999 -> ~94 %. Para no saturar en float32, la
senal es el logit maximo imaginado (logit(r)), y el umbral se compara en logits.

  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
      --model "parada:runs/F_pert/seed_0/student_best.pt:runs/mundo/modelo.pt:riesgo=0.999:h=5:paciencia=1"
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from modelo import load  # noqa: E402

DELTA_ABS = math.radians(35.0)  # DEFAULT_DELTA_ABS_DEG: escala del volante en NormalizedActions


class WorldModelMonitor:
    """Senal de alarma: logit maximo de choque imaginando `h` pasos con la orden mantenida.

    Misma interfaz que los monitores del experimento 02 (reset, update(obs, accion))."""

    def __init__(self, model, h: int = 10):
        self.model = load(model) if isinstance(model, (str, Path)) else model
        self.h = int(h)

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def update(self, obs: np.ndarray, action: np.ndarray) -> float:
        s = self.model.enc(torch.as_tensor(np.asarray(obs, np.float32)[None]))
        a = torch.as_tensor(np.asarray(action, np.float32)[None])
        best = -math.inf
        for _ in range(self.h):
            s = self.model.step(s, a)
            best = max(best, float(self.model.collision(s)))
        return best


class StopAlarm:
    def __init__(self, env, policy, model, riesgo: float = 0.999, h: int = 5, paciencia: int = 1):
        self.env, self.policy = env, policy
        self.monitor = WorldModelMonitor(model, h)
        self.thr = math.log(riesgo / (1.0 - riesgo))  # umbral en logits
        self.paciencia = int(paciencia)
        self.trigger = ""
        self._reset()

    def _reset(self) -> None:
        self.over, self.stopped, self.trigger = 0, False, ""
        self.monitor.reset()

    def _stop(self) -> np.ndarray:
        delta = float(self.env.unwrapped._state[4])
        return np.array([0.0, np.clip(delta / DELTA_ABS, -1, 1)], np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        base = self.env.unwrapped
        if base._steps == 0:
            self._reset()
        if self.stopped:
            return self._stop()
        a = np.asarray(self.policy(obs), np.float32)
        self.over = self.over + 1 if self.monitor.update(obs, a) > self.thr else 0
        if self.over >= self.paciencia:
            self.stopped = True
            self.trigger = str(base._steps)  # paso en que se para (en episodes.csv)
            return self._stop()
        return a


def make_policy(env, spec: str) -> StopAlarm:
    """spec = '<alumno .pt>:<modelo .pt>[:riesgo=x][:h=n][:paciencia=k]'."""
    from headland_rl.adaptation import load_student

    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[2:])
    return StopAlarm(env, load_student(parts[0], True), parts[1], riesgo=float(kw.get("riesgo", 0.999)),
                     h=int(kw.get("h", 5)), paciencia=int(kw.get("paciencia", 1)))
