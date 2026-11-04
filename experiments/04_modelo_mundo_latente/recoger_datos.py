"""Datos para el modelo del mundo: el profesor E (con la mu real) conduce con
ruido de exploracion en la biblioteca conjunta (entorno de F: obs + historial).

Guarda por paso: obs completa, accion, choque en el paso siguiente, error al
objetivo despues del paso, y el indice de episodio.

  uv run python experiments/04_modelo_mundo_latente/recoger_datos.py \
      --teacher runs/E/seed_0/best_model.zip --steps 1000000 --noise 0.3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from comun import ROOT, build_env, load_config  # noqa: E402
from headland_rl.adaptation import BASE_DIM, PRIV_DIM  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--config", default="configs/train_F.yaml")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--noise", type=float, default=0.3, help="desviacion del ruido gaussiano en [-1,1]")
    ap.add_argument("--p-random", type=float, default=0.05, help="prob. de accion uniforme")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "datos.npz"))
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    cfg = load_config(str(ROOT / args.config))
    venv = SubprocVecEnv([lambda r=r: build_env(cfg, args.seed + 4000 + r) for r in range(args.n_envs)])
    teacher = PPO.load(args.teacher, device="cpu")
    rng = np.random.default_rng(args.seed)
    obs = venv.reset()
    ep_id = np.arange(args.n_envs)
    next_ep = args.n_envs
    buf = {k: [] for k in ("obs", "act", "collided", "goal", "done", "episode")}
    for _ in range(args.steps // args.n_envs):
        a = teacher.predict(obs[:, :BASE_DIM + PRIV_DIM], deterministic=True)[0]
        a = np.clip(a + rng.normal(0, args.noise, a.shape), -1, 1)
        rnd = rng.random(args.n_envs) < args.p_random
        a[rnd] = rng.uniform(-1, 1, (rnd.sum(), 2))
        nobs, _, dones, infos = venv.step(a)
        buf["obs"].append(obs.astype(np.float32))
        buf["act"].append(a.astype(np.float32))
        buf["collided"].append(np.array([i["collided"] for i in infos]))
        buf["goal"].append(np.array([[i["dpos"], np.radians(i["dtheta_deg"])] for i in infos], np.float32))
        buf["done"].append(dones.copy())
        buf["episode"].append(ep_id.copy())
        for i, d in enumerate(dones):
            if d:
                ep_id[i] = next_ep
                next_ep += 1
        obs = nobs
    venv.close()
    # de (T, n_envs, ...) a secuencias contiguas por entorno
    data = {k: np.stack(v, 1).reshape(-1, *np.stack(v, 1).shape[2:]) for k, v in buf.items()}
    np.savez_compressed(args.out, **data)
    print(f"-> {args.out}: {len(data['act'])} pasos, {next_ep} episodios, "
          f"{data['collided'].mean():.3%} pasos con choque")


if __name__ == "__main__":
    main()
