"""Diagnostico del RL residual: exito de la orden base (correccion cero) en el entorno de entrenamiento.

Compara, en los mismos escenarios de la biblioteca, el clasico que replanifica con Hybrid A* (como en el
examen) con el seguidor del residual, que sigue el plan precalculado y solo se reproyecta sobre el.

  uv run python experiments/09_hibrido/base_cero.py --modo guia --nivel 0.5 -n 40
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent / "07_benchmark"), str(HERE)]

import clasico  # noqa: E402
from headland_rl.config import build_env, load_config  # noqa: E402
from residual import GuideTracker  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["astar", "guia", "guia_astar"], required=True)
    ap.add_argument("--nivel", type=float, default=0.5)
    ap.add_argument("-n", type=int, default=40)
    a = ap.parse_args()
    cfg = copy.deepcopy(load_config(str(ROOT / "configs/train_E_res.yaml")))
    res = cfg.pop("residual")
    cfg["unmodeled_level"] = a.nivel
    d = np.load(ROOT / res["planes"])
    poses, off = d["poses"].astype(float), d["offsets"]
    env = build_env(cfg, 10_000)
    if a.modo == "astar":
        pol = clasico.make_policy(env, vehicle="real")
    else:
        pol = GuideTracker(env, vehicle="real", replan_astar=a.modo == "guia_astar")
    ok, why = [], {}
    for _ in range(a.n):
        obs, _ = env.reset()
        i = env.unwrapped._scenario_idx
        if a.modo.startswith("guia"):
            pol.path = poses[off[i]:off[i + 1]] if off[i + 1] - off[i] > 1 else None
            pol.max_replans = 3
        pol.segs = None
        done = False
        while not done:
            obs, _, t, tr, info = env.step(pol(obs))
            done = t or tr
        s = int(info["success"] and not info["collided"])
        ok.append(s)
        k = "exito" if s else (info["collision_reason"] or ("tiempo" if info["timeout"] else "otro"))
        why[k] = why.get(k, 0) + 1
        print(f"  {i} {k}", flush=True)
    print(f"{a.modo} nivel {a.nivel}: exito {np.mean(ok):.0%} (n={a.n}) {why}", flush=True)


if __name__ == "__main__":
    main()
