"""Dinamica RESERVADA y ruido de sensores: lo que solo aparece en el examen de robustez.

`unmodeled.py` describe efectos que el entrenamiento (nivel 0,5) y el filtro de particulas del
experimento 10 conocen: el filtro usa sus mismas ecuaciones. Lo de este modulo no lo conoce nadie:
ni las politicas se entrenaron con ello ni el simulador interno ni el filtro lo modelan. Sirve para
medir que pasa cuando el vehiculo real se aparta del modelo por un lado que no estaba previsto.

Los efectos con signo (descentrado del volante, tope de giro distinto a cada lado, direccion de la
deriva) se dan en el marco del MUNDO. En un escenario con giro a izquierdas (`mirror`), el entorno
simula el reflejo del mundo, asi que esos signos se invierten (`ReservedDynamics.mirrored`).

Las magnitudes maximas son una decision provisional (no hay medidas del Twizy): estan pensadas para
ser plausibles en un vehiculo agricola lento, no para representar uno concreto.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np


@dataclass
class ReservedDynamics:
    steer_offset_deg: float = 0.0  # ruedas descentradas: angulo efectivo = volante + esto (>0, a izquierdas)
    steer_rate_deg_s: float = 0.0  # velocidad maxima de giro del actuador de direccion (0 = sin limite)
    steer_asym: float = 0.0  # tope de giro recortado en un sentido, en fraccion (>0 recorta a izquierdas)
    speed_gain: float = 0.0  # el vehiculo avanza (1 + esto) veces lo que marcan las ruedas
    drift_mps: float = 0.0  # deriva lateral cuesta abajo a velocidad maxima [m/s]
    drift_dir_deg: float = 0.0  # hacia donde deriva, en el plano (0 = +x, 90 = +y)
    yaw_noise_dps: float = 0.0  # terreno irregular: sacudidas aleatorias del rumbo [grados/s, desv. tipica]

    def active(self) -> bool:
        return any(getattr(self, f.name) != 0 for f in fields(self) if f.name != "drift_dir_deg")

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def mirrored(self) -> "ReservedDynamics":
        """El mismo vehiculo visto en el reflejo x -> -x (giro a izquierdas)."""
        return replace(self, steer_offset_deg=-self.steer_offset_deg, steer_asym=-self.steer_asym,
                       drift_dir_deg=(180.0 - self.drift_dir_deg) % 360.0)


# valores con nivel 1.0 (nivel 0.5 = la mitad). El limite de giro del volante va al reves: 60 grados/s
# apenas se nota y 25 grados/s es lento (el tope de 30 del experimento del 9 de noviembre ya costaba
# maniobras en los casos limite).
MAX_RESERVED = ReservedDynamics(steer_offset_deg=2.0, steer_rate_deg_s=25.0, steer_asym=0.2, speed_gain=0.15,
                                drift_mps=0.05, yaw_noise_dps=2.0)
STEER_RATE_FREE = 60.0
RESERVED_NAMES = ["steer_offset_deg", "steer_rate_deg_s", "steer_asym", "speed_gain", "drift_mps",
                  "yaw_noise_dps"]


def sample_reserved(rng: np.random.Generator, level: float, p_active: float = 0.5) -> ReservedDynamics:
    """Como `sample_unmodeled`: cada efecto se activa con probabilidad p_active (al menos uno), con
    magnitud uniforme hasta level * maximo. Los efectos con signo salen a un lado u otro al azar."""
    level = max(float(level), 0.0)  # por encima de 1 se extrapola (curva de rotura)
    if level == 0.0:
        return ReservedDynamics()
    on = rng.random(len(RESERVED_NAMES)) < p_active
    if not on.any():
        on[rng.integers(len(RESERVED_NAMES))] = True
    out: dict = {}
    for name, a in zip(RESERVED_NAMES, on):
        if not a:
            continue
        top = getattr(MAX_RESERVED, name) * level
        if name == "steer_rate_deg_s":
            lo = max(STEER_RATE_FREE - (STEER_RATE_FREE - MAX_RESERVED.steer_rate_deg_s) * level, 15.0)
            out[name] = float(rng.uniform(lo, STEER_RATE_FREE))
        elif name in ("steer_offset_deg", "steer_asym"):
            out[name] = float(rng.uniform(-top, top))
        else:
            out[name] = float(rng.uniform(0.0, top))
    if "drift_mps" in out:
        out["drift_dir_deg"] = float(rng.uniform(0.0, 360.0))
    return ReservedDynamics(**out)


@dataclass
class SensorNoise:
    """Ruido blanco gaussiano de lo que mide el vehiculo (desviaciones tipicas por muestra)."""

    pos_std: float = 0.0  # posicion [m]
    theta_std_deg: float = 0.0  # rumbo [grados]
    v_std: float = 0.0  # velocidad [m/s]
    delta_std_deg: float = 0.0  # angulo del volante [grados]

    def active(self) -> bool:
        return any(getattr(self, f.name) != 0 for f in fields(self))

    def scaled(self, k: float) -> "SensorNoise":
        return SensorNoise(**{f.name: getattr(self, f.name) * k for f in fields(self)})

    def as_tuple_si(self) -> tuple[float, float, float, float]:
        """(posicion [m], rumbo [rad], velocidad [m/s], volante [rad])."""
        return (self.pos_std, float(np.radians(self.theta_std_deg)), self.v_std,
                float(np.radians(self.delta_std_deg)))


# nivel 1.0 (decision provisional): GNSS-RTK de doble antena en campo con algo de margen sobre la hoja de
# datos (el Twizy lleva un Septentrio mosaic-H), odometria de ruedas y sensor de direccion corrientes
NOMINAL_SENSOR = SensorNoise(pos_std=0.02, theta_std_deg=0.3, v_std=0.02, delta_std_deg=0.3)


@dataclass
class GpsError:
    """Errores de localizacion que NO son ruido blanco (experimento 14, parte C1).

    El ruido de `SensorNoise` es independiente en cada muestra. El error de un GNSS real dura segundos (deriva y
    multitrayecto), da saltos cuando se pierde la solucion fija y llega con retraso tras pasar por el filtro de
    localizacion. Aqui: un sesgo de posicion de Gauss-Markov por eje, saltos de duracion fija y un retardo de la
    pose (posicion y rumbo; la velocidad y el volante vienen de otros sensores y no se retrasan)."""

    bias_std: float = 0.0  # sesgo de posicion: desviacion tipica estacionaria por eje [m]
    bias_tau: float = 20.0  # tiempo de correlacion del sesgo [s]
    jump_rate: float = 0.0  # saltos por segundo
    jump_std: float = 0.0  # tamano de cada salto por eje [m]
    jump_dur: float = 3.0  # lo que dura un salto [s]
    delay_steps: int = 0  # retardo de la pose medida [pasos]

    def active(self) -> bool:
        return self.bias_std > 0 or (self.jump_rate > 0 and self.jump_std > 0) or self.delay_steps > 0

    def scaled(self, k: float) -> "GpsError":
        """Nivel k: sesgo y saltos k veces mayores y retardo k veces mas largo; los tiempos no cambian."""
        return replace(self, bias_std=self.bias_std * k, jump_std=self.jump_std * k,
                       delay_steps=int(round(self.delay_steps * k)))


# nivel 1.0 (decision provisional, sin medidas del Twizy): 3 cm de sesgo que dura unos 20 s, un salto de unos
# 10 cm durante 3 s cada minuto de media y 0,1 s de retardo de la pose
NOMINAL_GPS = GpsError(bias_std=0.03, bias_tau=20.0, jump_rate=1.0 / 60.0, jump_std=0.10, jump_dur=3.0, delay_steps=1)
