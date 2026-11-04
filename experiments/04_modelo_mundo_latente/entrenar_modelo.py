"""Entrena el modelo del mundo latente con desenrollado multipaso.

Para cada ventana de K+1 pasos del mismo episodio:
  s_0 = enc(obs_0); s_{k+1} = step(s_k, a_k)
  perdida = sum_k [ (1 - cos(s_{k+1}, sg(enc_ema(obs_{k+1})))       latente (JEPA)
                    + BCE(riesgo(s_{k+1}), choque_k)                 choque
                    + L1(objetivo(s_{k+1}), error_objetivo_k) ]     objetivo
            + VICReg (varianza) sobre s_0
Los choques son raros: la BCE se pondera por clase.

  uv run python experiments/04_modelo_mundo_latente/entrenar_modelo.py --data experiments/04_modelo_mundo_latente/datos.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import comun  # noqa: E402,F401  (anade src al path)
from headland_rl.adaptation import ema_update  # noqa: E402
from modelo import LatentWorldModel, ema_copy, save  # noqa: E402


def windows(episode: np.ndarray, done: np.ndarray, K: int) -> np.ndarray:
    """Indices i tales que i..i+K estan en el mismo episodio (datos por entorno contiguos)."""
    n = len(episode)
    ok = np.ones(n - K, bool)
    for k in range(1, K + 1):
        ok &= episode[k:n - K + k] == episode[: n - K]
    # el paso que termina el episodio no tiene siguiente observacion del mismo episodio
    for k in range(0, K):
        ok &= ~done[k:n - K + k]
    return np.flatnonzero(ok)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--history-len", type=int, default=32)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w-collision", type=float, default=1.0)
    ap.add_argument("--w-goal", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "modelo.pt"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    d = np.load(args.data)
    obs, act = torch.as_tensor(d["obs"]), torch.as_tensor(d["act"])
    col = torch.as_tensor(d["collided"].astype(np.float32))
    goal = torch.as_tensor(d["goal"])
    K = args.horizon
    idx = windows(d["episode"], d["done"], K)
    pos_w = float((1 - col.mean()) / max(col.mean(), 1e-4))
    print(f"{len(idx)} ventanas de {K + 1} pasos; peso de choque {pos_w:.0f}", flush=True)

    model = LatentWorldModel(args.history_len, args.latent)
    target = ema_copy(model.enc)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for it in range(args.steps):
        i = torch.as_tensor(rng.choice(idx, args.batch))
        s = model.enc(obs[i])
        std = torch.sqrt(s.var(0) + 1e-4)
        loss_var = F.relu(1 - std).mean()
        l_lat = l_col = l_goal = 0.0
        for k in range(K):
            s = model.step(s, act[i + k])
            with torch.no_grad():
                tgt = target(obs[i + k + 1])
            l_lat = l_lat + (1 - F.cosine_similarity(s, tgt, dim=1)).mean()
            logit = model.collision(s).squeeze(-1)
            l_col = l_col + F.binary_cross_entropy_with_logits(
                logit, col[i + k], pos_weight=torch.tensor(pos_w))
            l_goal = l_goal + F.l1_loss(model.goal_error(s), goal[i + k])
        loss = (l_lat + args.w_collision * l_col + args.w_goal * l_goal) / K + loss_var
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        ema_update(target, model.enc, 0.995)
        if it % 500 == 0:
            print(f"it {it}: latente {float(l_lat) / K:.4f} choque {float(l_col) / K:.4f} "
                  f"objetivo {float(l_goal) / K:.4f} var {float(loss_var):.3f}", flush=True)
    save(args.out, model, {"history_len": args.history_len, "latent": args.latent, "horizon": K,
                           "data": args.data})
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
