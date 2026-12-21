"""Building the environment from a YAML training config."""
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
    """Environment identical to the training one; `overrides` replaces env arguments.

    With `normalize_actions: true` in the config it is wrapped in NormalizedActions
    (the policy acts in [-1, 1]); with `history_len: H`, also in HistoryObs.
    The base environment is available as `env.unwrapped`.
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
        # guide path with clearance instead of the library one (plans from experiments/09_hybrid)
        ref_plans=cfg.get("ref_plans"),
        # unmodelled dynamics sampled each episode (experiments 01/05/06)
        unmodeled_level=float(cfg.get("unmodeled_level", 0.0)),
        privileged_unmodeled=bool(cfg.get("privileged_unmodeled", False)),
        # sensor noise during training (1 = NOMINAL_SENSOR from envs/held_out.py)
        sensor_level=float(cfg.get("sensor_level", 0.0)),
        # (lo, hi): sensor-noise level drawn each episode (experiment 31); training only
        sensor_range=cfg.get("sensor_range"),
        # persistent localisation errors (1 = NOMINAL_GPS from envs/held_out.py); evaluations only
        gps_level=float(cfg.get("gps_level", 0.0)),
        # alternative physics (experiment 20); evaluations only
        physics=cfg.get("physics", "bicycle"),
        terrain_level=float(cfg.get("terrain_level", 0.0)),
        terrain_range=cfg.get("terrain_range"),
        # experiment 34: unseen terrains and held-out dynamics (only in evaluations, logs and the ceiling)
        terrain_family=cfg.get("terrain_family", "field"),
        held_out_level=float(cfg.get("held_out_level", 0.0)),
        min_gear_time=float(ec.get("min_gear_time", 0.0)),
        steer_rate_deg_s=float(ec.get("steer_rate_deg_s", 0.0)),
        # False: the oracle receives the parameters unclipped outside the training ranges
        clip_privileged=bool(cfg.get("clip_privileged", True)),
        # library scenarios held out for validation (set by scripts/train.py)
        library_exclude=cfg.get("library_exclude"),
        **ec.get("reward", {}),
    )
    kwargs.update(overrides)
    env = HeadlandTurnEnv(**kwargs)
    if seed is not None:
        # `seed` used to be ignored: the environment's randomness was only fixed if someone called
        # reset(seed=...), and neither evaluation during training nor the step F data collection did
        env.seed_rng(int(seed))
    if cfg.get("normalize_actions", False):
        env = NormalizedActions(env)
    if cfg.get("residual"):
        # residual RL on top of the classical tracker (experiments/09_hybrid/residual.py)
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/09_hybrid"))
        from residual import ResidualTracker

        env = ResidualTracker(env, **cfg["residual"])
    if cfg.get("history_len"):
        # (base obs, action) history for step F and the memory variant of D
        from .adaptation import HistoryObs

        env = HistoryObs(env, int(cfg["history_len"]))
    if cfg.get("student_obs"):
        # A-RMA: the oracle sees a frozen student's estimate instead of the ground truth
        from .adaptation import StudentEstimateObs

        env = StudentEstimateObs(env, str(cfg["student_obs"]))
    return env
