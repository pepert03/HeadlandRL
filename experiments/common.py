"""Utilities shared by the experiments (experiments/NN_*/).

Each script does `from common import ...` after adding this folder to the path:

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from headland_rl.config import build_env, load_config  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402

EVAL_SET = ROOT / "data/eval/eval_set_v1.json"


def load_policy(model: str, geometry_from_map: bool | None = None):
    """Policy obs -> action: an SB3 .zip (A-E, D_hist) or a student .pt (F)."""
    if model.endswith(".pt"):
        from headland_rl.adaptation import load_student

        return load_student(model, geometry_from_map)
    from stable_baselines3 import PPO

    m = PPO.load(model, device="cpu")
    return lambda obs: m.predict(obs, deterministic=True)[0]


def scenarios(regimes: list[str] | None = None, feasible_only: bool = True) -> list[dict]:
    data = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    out = []
    for s in data["scenarios"]:
        if regimes and s["regime"] not in regimes:
            continue
        if feasible_only and not s["feasible"]:
            continue
        out.append(s)
    return out


def scenario_params(s: dict) -> EpisodeParams:
    return EpisodeParams(vehicle=VehicleParams(**s["params"]["vehicle"]),
                         crop=CropParams(**s["params"]["crop"]))


def run(env, policy, scenario: dict, extra_options: dict | None = None, record: bool = False) -> dict:
    """One episode of the evaluation set; with record=True it stores obs, actions and states."""
    base = env.unwrapped
    opts = {"params": scenario_params(scenario), "start": scenario["start"], **(extra_options or {})}
    obs, _ = env.reset(seed=scenario["id"], options=opts)
    rec = {"obs": [], "act": [], "state": [base._state.copy()]}
    done = False
    while not done:
        a = policy(obs)
        if record:
            rec["obs"].append(np.asarray(obs, dtype=np.float32))
            rec["act"].append(np.asarray(a, dtype=np.float32))
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
        if record:
            rec["state"].append(base._state.copy())
    out = {"id": scenario["id"], "regime": scenario["regime"],
           "success": int(info["success"] and not info["collided"]),
           "collided": int(info["collided"]), "steps": info["steps"]}
    if record:
        out.update({k: np.array(v) for k, v in rec.items()})
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney), dependency-free."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    positives, negatives = scores[labels], scores[~labels]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([positives, negatives]))) + 1
    return float((ranks[: len(positives)].sum() - len(positives) * (len(positives) + 1) / 2) / (len(positives) * len(negatives)))


__all__ = ["ROOT", "EVAL_SET", "build_env", "load_config", "load_policy", "scenarios",
           "scenario_params", "run", "wilson", "auc"]
