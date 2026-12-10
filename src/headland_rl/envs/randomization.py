"""Muestreo de parametros por episodio segun la condicion experimental.

Condiciones del report (entrenamiento):
  A (fixed):    geometria y vehiculo fijos.
  B (geometry): varia cultivo; vehiculo fijo.
  C (dynamics): varia vehiculo (L, delta_max, tau_v, tau_delta); cultivo fijo.
  D (joint):    varia todo a la vez.
  E (privileged): como D, pero la politica recibe mu (se gestiona en el env
      con el flag `privileged=True`, no aqui).

Evaluacion (5 regimenes del protocolo), ver `sample_eval_params`:
  id:               todo dentro de los rangos de entrenamiento (los de D).
  ood_geometry:     vehiculo dentro; al menos un parametro del cultivo fuera.
  ood_dynamics:     cultivo dentro; al menos un parametro del vehiculo fuera.
  ood_joint:        al menos uno fuera en cada eje.
  feasibility_edge: radio de giro grande + cabecera estrecha, cerca del
                    limite fisico (la factibilidad la etiqueta el planificador).
Los rangos fuera de distribucion son decisiones v0 (no estan en el report).
"""
from __future__ import annotations

from dataclasses import replace
from enum import Enum
import numpy as np

from .params import CropParams, DomainRanges, EpisodeParams, VehicleParams


class DRMode(str, Enum):
    FIXED = "fixed"  # condicion A
    GEOMETRY = "geometry"  # condicion B
    DYNAMICS = "dynamics"  # condicion C
    JOINT = "joint"  # condicion D (y E, que anade obs privilegiada)


class EvalRegime(str, Enum):
    ID = "id"
    OOD_GEOMETRY = "ood_geometry"
    OOD_DYNAMICS = "ood_dynamics"
    OOD_JOINT = "ood_joint"
    FEASIBILITY_EDGE = "feasibility_edge"
    # Diagnostico, no es del protocolo: el escenario fijo (el de A) solo con el
    # ruido de la pose de salida. Separa "falla por el ruido" de "falla porque
    # cambia el escenario". Va el ultimo para no alterar el muestreo de los demas.
    NOMINAL = "nominal"


def _uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def sample_crop(
    rng: np.random.Generator,
    ranges: DomainRanges,
    fixed: CropParams,
    randomize: bool,
) -> CropParams:
    if not randomize:
        return replace(fixed)
    n_lo, n_hi = ranges.n_lanes
    crop = replace(
        fixed,
        row_spacing=_uniform(rng, *ranges.row_spacing),
        headland_width=_uniform(rng, *ranges.headland_width),
        n_lanes=int(rng.integers(n_lo, n_hi + 1)),
    )
    a_lo, a_hi = ranges.end_angle_deg
    if a_hi > a_lo:  # fin de calle oblicuo; se sortea al final: con (0, 0) el sorteo de lo demas no cambia
        crop = replace(crop, end_angle_deg=_uniform(rng, a_lo, a_hi))
    return crop


def sample_vehicle(
    rng: np.random.Generator,
    ranges: DomainRanges,
    fixed: VehicleParams,
    randomize: bool,
) -> VehicleParams:
    if not randomize:
        return replace(fixed)
    return replace(
        fixed,
        L=_uniform(rng, *ranges.L),
        delta_max_deg=_uniform(rng, *ranges.delta_max_deg),
        tau_v=_uniform(rng, *ranges.tau_v),
        tau_delta=_uniform(rng, *ranges.tau_delta),
    )


def sample_episode_params(
    mode: DRMode | str,
    rng: np.random.Generator,
    fixed_vehicle: VehicleParams,
    fixed_crop: CropParams,
    ranges: DomainRanges,
) -> EpisodeParams:
    """Muestrea los parametros de un episodio segun el modo DR."""
    mode = DRMode(mode)
    rand_geom = mode in (DRMode.GEOMETRY, DRMode.JOINT)
    rand_dyn = mode in (DRMode.DYNAMICS, DRMode.JOINT)
    vehicle = sample_vehicle(rng, ranges, fixed_vehicle, rand_dyn)
    crop = sample_crop(rng, ranges, fixed_crop, rand_geom)
    return EpisodeParams(vehicle=vehicle, crop=crop)


# Rangos fuera de distribucion (decision v0): intervalos que rodean a los de
# entrenamiento. Sin calles mas estrechas que 1.8 m: con la huella del Twizy
# (1.23 m + filas de 0.5 m) el vehiculo no cabe, no seria un examen sino un
# caso imposible.
OOD_RANGES: dict[str, list[tuple[float, float]]] = {
    "row_spacing": [(3.2, 3.8)],
    "headland_width": [(10.0, 13.0)],
    "n_lanes": [(5, 6)],
    "L": [(1.2, 1.4), (2.0, 2.3)],
    "delta_max_deg": [(15.0, 20.0), (35.0, 40.0)],
    "tau_v": [(0.5, 0.8)],
    "tau_delta": [(0.8, 1.2)],
}
GEOMETRY_KEYS = ("row_spacing", "headland_width", "n_lanes")
DYNAMICS_KEYS = ("L", "delta_max_deg", "tau_v", "tau_delta")

# Frontera de factibilidad (decision v0): vehiculo de giro amplio
# (Rmin entre ~3.7 y ~5.5 m) y cabecera de 3 a 6 m, calle adyacente.
EDGE_RANGES: dict[str, tuple[float, float]] = {
    "L": (1.8, 2.0),
    "delta_max_deg": (20.0, 26.0),
    "headland_width": (3.0, 6.0),
}


def _sample_value(rng: np.random.Generator, key: str, ranges: DomainRanges, ood: bool):
    if ood:
        intervals = OOD_RANGES[key]
        lo, hi = intervals[int(rng.integers(len(intervals)))]
    else:
        lo, hi = getattr(ranges, key)
    if key == "n_lanes":
        return int(rng.integers(int(lo), int(hi) + 1))
    return _uniform(rng, lo, hi)


def _sample_axis(rng: np.random.Generator, keys, ranges: DomainRanges, ood: bool) -> dict:
    """Valores de un eje; si `ood`, cada parametro sale fuera con p=0.5 y al menos uno."""
    out_flags = [False] * len(keys)
    if ood:
        out_flags = [bool(rng.random() < 0.5) for _ in keys]
        if not any(out_flags):
            out_flags[int(rng.integers(len(keys)))] = True
    return {k: _sample_value(rng, k, ranges, o) for k, o in zip(keys, out_flags)}


def sample_eval_params(
    regime: EvalRegime | str,
    rng: np.random.Generator,
    fixed_vehicle: VehicleParams,
    fixed_crop: CropParams,
    ranges: DomainRanges,
) -> EpisodeParams:
    """Parametros de un escenario de evaluacion para el regimen dado.

    Comun a todas las condiciones (A-F y el baseline clasico): el examen es el
    mismo para todas. Las dimensiones fisicas del vehiculo (anchura, voladizos,
    velocidades, tiempo de cambio de marcha) quedan las del vehiculo fijo.
    """
    regime = EvalRegime(regime)
    if regime == EvalRegime.NOMINAL:
        return EpisodeParams(vehicle=replace(fixed_vehicle), crop=replace(fixed_crop))
    if regime == EvalRegime.FEASIBILITY_EDGE:
        geo = {
            "row_spacing": _uniform(rng, *ranges.row_spacing),
            "headland_width": _uniform(rng, *EDGE_RANGES["headland_width"]),
            "n_lanes": 1,
        }
        dyn = {
            "L": _uniform(rng, *EDGE_RANGES["L"]),
            "delta_max_deg": _uniform(rng, *EDGE_RANGES["delta_max_deg"]),
            "tau_v": _uniform(rng, *ranges.tau_v),
            "tau_delta": _uniform(rng, *ranges.tau_delta),
        }
    else:
        ood_geo = regime in (EvalRegime.OOD_GEOMETRY, EvalRegime.OOD_JOINT)
        ood_dyn = regime in (EvalRegime.OOD_DYNAMICS, EvalRegime.OOD_JOINT)
        geo = _sample_axis(rng, GEOMETRY_KEYS, ranges, ood_geo)
        dyn = _sample_axis(rng, DYNAMICS_KEYS, ranges, ood_dyn)
    return EpisodeParams(vehicle=replace(fixed_vehicle, **dyn), crop=replace(fixed_crop, **geo))
