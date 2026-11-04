"""Utilidades compartidas por los experimentos (experiments/NN_*/).

Cada script hace `from comun import ...` tras anadir esta carpeta al path:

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
    """Politica obs -> accion: .zip de SB3 (A-E, D_hist) o .pt de un alumno (F)."""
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


def run(env, policy, scen: dict, extra_options: dict | None = None, record: bool = False) -> dict:
    """Un episodio del conjunto de examen; con record=True guarda obs, acciones y estados."""
    base = env.unwrapped
    opts = {"params": scenario_params(scen), "start": scen["start"], **(extra_options or {})}
    obs, _ = env.reset(seed=scen["id"], options=opts)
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
    out = {"id": scen["id"], "regime": scen["regime"],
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
    """Area bajo la curva ROC (Mann-Whitney), sin dependencias."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


__all__ = ["ROOT", "EVAL_SET", "build_env", "load_config", "load_policy", "scenarios",
           "scenario_params", "run", "wilson", "auc"]
