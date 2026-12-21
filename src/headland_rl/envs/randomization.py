"""Per-episode parameter sampling according to the experimental condition.

Report conditions (training):
  A (fixed):    fixed geometry and vehicle.
  B (geometry): crop varies; vehicle fixed.
  C (dynamics): vehicle varies (L, delta_max, tau_v, tau_delta); crop fixed.
  D (joint):    everything varies at once.
  E (privileged): like D, but the policy receives mu (handled in the env
      with the `privileged=True` flag, not here).

Evaluation (the protocol's 5 regimes), see `sample_eval_params`:
  id:               everything within the training ranges (those of D).
  ood_geometry:     vehicle inside; at least one crop parameter outside.
  ood_dynamics:     crop inside; at least one vehicle parameter outside.
  ood_joint:        at least one outside on each axis.
  feasibility_edge: large turning radius + narrow headland, close to the
                    physical limit (feasibility is labelled by the planner).
The out-of-distribution ranges are v0 decisions (not in the report).
"""
from __future__ import annotations

from dataclasses import replace
from enum import Enum
import numpy as np

from .params import CropParams, DomainRanges, EpisodeParams, VehicleParams


class DRMode(str, Enum):
    FIXED = "fixed"  # condition A
    GEOMETRY = "geometry"  # condition B
    DYNAMICS = "dynamics"  # condition C
    JOINT = "joint"  # condition D (and E, which adds the privileged obs)


class EvalRegime(str, Enum):
    ID = "id"
    OOD_GEOMETRY = "ood_geometry"
    OOD_DYNAMICS = "ood_dynamics"
    OOD_JOINT = "ood_joint"
    FEASIBILITY_EDGE = "feasibility_edge"
    # Diagnostic, not part of the protocol: the fixed scenario (that of A) with only
    # the start-pose noise. Separates "fails because of the noise" from "fails because
    # the scenario changes". It goes last so as not to alter the sampling of the others.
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
    if a_hi > a_lo:  # oblique row end; drawn last: with (0, 0) the draws for everything else are unchanged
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
    """Samples the parameters of an episode according to the DR mode."""
    mode = DRMode(mode)
    rand_geom = mode in (DRMode.GEOMETRY, DRMode.JOINT)
    rand_dyn = mode in (DRMode.DYNAMICS, DRMode.JOINT)
    vehicle = sample_vehicle(rng, ranges, fixed_vehicle, rand_dyn)
    crop = sample_crop(rng, ranges, fixed_crop, rand_geom)
    return EpisodeParams(vehicle=vehicle, crop=crop)


# Out-of-distribution ranges (v0 decision): intervals surrounding the training
# ones. No rows narrower than 1.8 m: with the Twizy footprint (1.23 m + 0.5 m
# rows) the vehicle does not fit, so it would not be a test but an impossible
# case.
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

# Feasibility edge (v0 decision): vehicle with a wide turning radius
# (Rmin between ~3.7 and ~5.5 m) and 3 to 6 m headland, adjacent lane.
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
    """Values for one axis; if `ood`, each parameter falls outside with p=0.5, at least one."""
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
    """Parameters of an evaluation scenario for the given regime.

    Common to all conditions (A-F and the classical baseline): the evaluation is
    the same for all of them. The vehicle's physical dimensions (width, overhangs,
    speeds, gear-change time) remain those of the fixed vehicle.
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
