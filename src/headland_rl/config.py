"""Construccion del entorno a partir de una config YAML de entrenamiento."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import yaml

from .envs.headland_env import HeadlandTurnEnv
from .envs.params import CropParams, VehicleParams
from .envs.wrappers import NormalizedActions


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_env(cfg: dict, seed: int | None = None, **overrides) -> gym.Env:
    """Entorno identico al de entrenamiento; `overrides` pisa argumentos del env.

    Con `normalize_actions: true` en la config se envuelve en NormalizedActions
    (la politica actua en [-1, 1]); con `history_len: H`, ademas, en HistoryObs.
    El entorno base queda en `env.unwrapped`.
    """
    ec = cfg.get("env", {})
    ref = cfg.get("reference", None)
    kwargs = dict(
        dr_mode=cfg.get("dr_mode", "fixed"),
        privileged=cfg.get("privileged", False),
        dt=ec.get("dt", 0.05),
        max_steps=ec.get("max_steps", 1000),
        pos_tol=ec.get("pos_tol", 0.30),
        ang_tol_deg=ec.get("ang_tol_deg", 10.0),
        fixed_vehicle=VehicleParams(**ec["fixed_vehicle"]) if ec.get("fixed_vehicle") else None,
        fixed_crop=CropParams(**ec["fixed_crop"]) if ec.get("fixed_crop") else None,
        reference_poses=np.load(ref) if ref else None,
        scenario_library=cfg.get("scenario_library"),
        # camino guia con margen en lugar del de la biblioteca (planes de experiments/09_hibrido)
        ref_planes=cfg.get("ref_planes"),
        # dinamica no modelada muestreada en cada episodio (experimentos 01/05/06)
        unmodeled_level=float(cfg.get("unmodeled_level", 0.0)),
        privileged_unmodeled=bool(cfg.get("privileged_unmodeled", False)),
        # ruido de sensores durante el entrenamiento (1 = NOMINAL_SENSOR de envs/reservada.py)
        sensor_level=float(cfg.get("sensor_level", 0.0)),
        # (lo, hi): nivel del ruido de sensores sorteado en cada episodio (experimento 31); solo al entrenar
        sensor_rango=cfg.get("sensor_rango"),
        # errores de localizacion que duran (1 = NOMINAL_GPS de envs/reservada.py); solo en examenes
        gps_level=float(cfg.get("gps_level", 0.0)),
        # otra fisica (experimento 20); solo en examenes
        fisica=cfg.get("fisica", "bicicleta"),
        terreno_level=float(cfg.get("terreno_level", 0.0)),
        terreno_rango=cfg.get("terreno_rango"),
        # experimento 34: terrenos no vistos y dinamica reservada (solo en examenes, registros y el techo)
        terreno_familia=cfg.get("terreno_familia", "campo"),
        reservada_level=float(cfg.get("reservada_level", 0.0)),
        min_gear_time=float(ec.get("min_gear_time", 0.0)),
        steer_rate_deg_s=float(ec.get("steer_rate_deg_s", 0.0)),
        # False: el oraculo recibe los parametros sin recortar fuera de los rangos de entrenamiento
        clip_privileged=bool(cfg.get("clip_privileged", True)),
        # escenarios de la biblioteca reservados para validar (los fija scripts/train.py)
        library_exclude=cfg.get("library_exclude"),
        **ec.get("reward", {}),
    )
    kwargs.update(overrides)
    env = HeadlandTurnEnv(**kwargs)
    if seed is not None:
        # antes `seed` se ignoraba: el azar del entorno solo quedaba fijado si alguien llamaba a
        # reset(seed=...), y ni la evaluacion durante el entrenamiento ni la recogida del paso F lo hacian
        env.sembrar(int(seed))
    if cfg.get("normalize_actions", False):
        env = NormalizedActions(env)
    if cfg.get("residual"):
        # RL residual sobre el seguidor clasico (experiments/09_hibrido/residual.py)
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/09_hibrido"))
        from residual import ResidualTracker

        env = ResidualTracker(env, **cfg["residual"])
    if cfg.get("history_len"):
        # historial (obs base, accion) para el paso F y la variante de D con memoria
        from .adaptation import HistoryObs

        env = HistoryObs(env, int(cfg["history_len"]))
    if cfg.get("student_obs"):
        # A-RMA: el oraculo ve la estimacion de un alumno congelado en vez de la verdad
        from .adaptation import StudentEstimateObs

        env = StudentEstimateObs(env, str(cfg["student_obs"]))
    return env
