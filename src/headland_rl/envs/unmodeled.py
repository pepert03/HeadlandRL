"""Dinamica NO modelada: perturbaciones que el oraculo E nunca ve.

Sirven para medir que pasa cuando el vehiculo real se aparta del modelo de
bicicleta con retardos de primer orden (experimentos 01, 02 y 06). Ningun
parametro entra en el vector privilegiado ni en los rangos de aleatorizacion:
una politica solo puede adaptarse a ellos a partir de como responde el vehiculo.

Con todos los campos a cero el simulador es exactamente el de siempre.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


@dataclass
class UnmodeledDynamics:
    slope_bias_mps: float = 0.0  # pendiente hacia +y: resta hasta esto a la velocidad cuesta arriba
    slip_long: float = 0.0  # deslizamiento: el vehiculo avanza (1 - slip) veces lo que marcan las ruedas
    understeer: float = 0.0  # subviraje: gira (1 - understeer) veces lo que dice la bicicleta
    backlash_deg: float = 0.0  # holgura de la direccion: banda muerta de +-backlash en las ruedas
    lag_speed_gain: float = 0.0  # la direccion responde mas lenta a velocidad: tau_delta * (1 + g * |v|/v_max)
    deadband_mps: float = 0.0  # zona muerta del acelerador: |v_cmd| menor no mueve el vehiculo
    delay_steps: int = 0  # retardo de las ordenes, en pasos de simulacion

    def active(self) -> bool:
        return any(getattr(self, f.name) != 0 for f in fields(self))

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# valores con nivel 1.0 (nivel 0.5 = la mitad, etc.)
MAX_UNMODELED = UnmodeledDynamics(
    slope_bias_mps=0.2, slip_long=0.3, understeer=0.3, backlash_deg=3.0,
    lag_speed_gain=1.0, deadband_mps=0.1, delay_steps=3,
)
NAMES = [f.name for f in fields(UnmodeledDynamics)]


def sample_unmodeled(rng: np.random.Generator, level: float, p_active: float = 0.5) -> UnmodeledDynamics:
    """Cada perturbacion se activa con probabilidad p_active (al menos una) con
    magnitud uniforme en [0, level * maximo]."""
    level = float(np.clip(level, 0.0, 1.0))
    if level == 0.0:
        return UnmodeledDynamics()
    on = rng.random(len(NAMES)) < p_active
    if not on.any():
        on[rng.integers(len(NAMES))] = True
    out = {}
    for name, a in zip(NAMES, on):
        top = getattr(MAX_UNMODELED, name) * level
        if not a:
            out[name] = 0
        elif name == "delay_steps":
            out[name] = int(rng.integers(1, int(round(top)) + 1)) if top >= 1 else 0
        else:
            out[name] = float(rng.uniform(0.0, top))
    return UnmodeledDynamics(**out)
