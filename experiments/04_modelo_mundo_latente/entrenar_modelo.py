"""Entrena el modelo del mundo latente con desenrollado multipaso, y lo valida con episodios apartados.

Para cada ventana de K pasos que empieza en i:
  s_0 = enc(obs_i); s_{k+1} = step(s_k, a_{i+k})
  perdida = media sobre pasos vivos de
              (1 - cos(s_{k+1}, sg(enc_ema(obs siguiente a i+k))))   latente (JEPA)
            + w_col  * BCE(riesgo(s_{k+1}), choque en i+k)          choque (ponderada por clase)
            + w_goal * L1(objetivo(s_{k+1}), error al objetivo tras i+k)
          + VICReg (varianza) sobre s_0
Un paso esta vivo si el episodio no termino antes dentro de la ventana; el paso terminal (choque,
exito o tiempo) SI cuenta, con la observacion terminal como objetivo latente.

Validacion (10 % de los episodios, nunca vistos): AUC de "choca en los proximos h pasos" con el riesgo
maximo imaginado siguiendo las acciones grabadas, para h = 1, 5, 10, 20; y error medio del objetivo.

  uv run python experiments/04_modelo_mundo_latente/entrenar_modelo.py --data data/mundo/datos_seed*.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from comun import ROOT, auc  # noqa: E402
from headland_rl.adaptation import ema_update  # noqa: E402
from datos import WorldData  # noqa: E402
from modelo import LatentWorldModel, ema_copy, save  # noqa: E402

HORIZONS = (1, 5, 10, 20)


def losses(model, target, D: WorldData, i: torch.Tensor, K: int, pos_w: float):
    alive = D.alive(i, K).float()
    acts, col, goal = D.take(D.act, i, K), D.take(D.collided, i, K), D.take(D.goal, i, K)
    s = model.enc(D.obs(i))
    std = torch.sqrt(s.var(0) + 1e-4)
    l_var = F.relu(1 - std).mean()
    l_lat = l_col = l_goal = 0.0
    nk = alive.sum().clamp(min=1)
    for k in range(K):
        s = model.step(s, acts[:, k])
        m = alive[:, k]
        with torch.no_grad():
            j = (i + k).clamp(max=D.n - 1)
            tgt = target(D.next_obs(j))
        l_lat = l_lat + ((1 - F.cosine_similarity(s, tgt, dim=1)) * m).sum()
        bce = F.binary_cross_entropy_with_logits(model.collision(s).squeeze(-1), col[:, k],
                                                 pos_weight=torch.tensor(pos_w), reduction="none")
        l_col = l_col + (bce * m).sum()
        l_goal = l_goal + (F.l1_loss(model.goal_error(s), goal[:, k], reduction="none").sum(1) * m).sum()
    return l_lat / nk, l_col / nk, l_goal / nk, l_var


@torch.no_grad()
def validate(model, D: WorldData, idx: np.ndarray, n: int = 20_000, seed: int = 1) -> dict:
    """AUC de choque en los proximos h pasos (riesgo maximo imaginado con las acciones grabadas)."""
    rng = np.random.default_rng(seed)
    # todos los pasos a menos de 20 de un choque, y una muestra del resto
    col = D.collided.numpy().astype(bool)
    near = np.zeros(D.n, bool)
    for k in range(max(HORIZONS)):
        near[: D.n - k] |= col[k:]
    near_idx, far_idx = idx[near[idx]], idx[~near[idx]]
    pick = np.concatenate([near_idx[rng.permutation(len(near_idx))[: n // 2]],
                           far_idx[rng.permutation(len(far_idx))[: n - min(len(near_idx), n // 2)]]])
    out, risks, labels, gerr = {}, [], [], []
    for b in range(0, len(pick), 2048):
        i = torch.as_tensor(pick[b:b + 2048])
        K = max(HORIZONS)
        alive = D.alive(i, K)
        acts = D.take(D.act, i, K)
        s = model.enc(D.obs(i))
        r = []
        for k in range(K):
            s = model.step(s, acts[:, k])
            r.append(model.risk(s))
            if k == 9:  # error del objetivo a 1 s
                g = (model.goal_error(s) - D.take(D.goal, i, K)[:, k]).abs()
                gerr.append(g[alive[:, k]])
        risks.append(torch.stack(r, 1) * alive)
        labels.append(D.take(D.collided, i, K) * alive)
    R, L = torch.cat(risks).numpy(), torch.cat(labels).numpy()
    for h in HORIZONS:
        out[f"auc_choque_{h}"] = auc(R[:, :h].max(1), L[:, :h].max(1) > 0)
    g = torch.cat(gerr).mean(0)
    out["error_dpos_1s"], out["error_dtheta_1s_deg"] = float(g[0]), float(np.degrees(g[1]))
    out["n_val"], out["frac_choque_20"] = int(len(pick)), float((L.max(1) > 0).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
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
    ap.add_argument("--out", default=str(ROOT / "runs/mundo/modelo.pt"))
    ap.add_argument("--max-hours", type=float, default=None, help="para y guarda antes del limite del trabajo")
    ap.add_argument("--val-every", type=int, default=2500)
    args = ap.parse_args()
    t0 = time.time()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    D = WorldData(args.data, args.history_len)
    tr_eps, va_eps = D.split_episodes(0.1, args.seed)
    tr, va = D.indices(tr_eps), D.indices(va_eps)
    K = args.horizon
    p = float(D.collided[torch.as_tensor(tr)].mean())
    pos_w = (1 - p) / max(p, 1e-5)
    print(f"{D.n} pasos, {len(tr_eps)} episodios de entrenamiento y {len(va_eps)} de validacion; "
          f"{p:.3%} pasos con choque (peso {pos_w:.0f})", flush=True)

    model = LatentWorldModel(args.history_len, args.latent)
    target = ema_copy(model.enc)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    log = []
    meta = {"history_len": args.history_len, "latent": args.latent, "horizon": K, "data": args.data}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for it in range(args.steps + 1):
        late = args.max_hours is not None and time.time() - t0 > args.max_hours * 3600
        if it % args.val_every == 0 or it == args.steps or late:
            model.eval()
            v = validate(model, D, va)
            v["it"] = it
            v["horas"] = (time.time() - t0) / 3600
            log.append(v)
            print("  val " + ", ".join(f"{k} {x:.3f}" if isinstance(x, float) else f"{k} {x}"
                                       for k, x in v.items()), flush=True)
            # se guarda en cada validacion: si el trabajo se corta, queda el ultimo modelo
            save(out, model, {**meta, "val": v, "it": it})
            out.with_suffix(".json").write_text(json.dumps(log, indent=1))
            model.train()
        if it == args.steps or late:
            break
        i = torch.as_tensor(rng.choice(tr, args.batch))
        l_lat, l_col, l_goal, l_var = losses(model, target, D, i, K, pos_w)
        loss = l_lat + args.w_collision * l_col + args.w_goal * l_goal + l_var
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        ema_update(target, model.enc, 0.995)
        if it % 1000 == 0:
            print(f"it {it}: latente {float(l_lat):.4f} choque {float(l_col):.4f} "
                  f"objetivo {float(l_goal):.4f} var {float(l_var):.3f} "
                  f"({(time.time() - t0) / max(it, 1):.2f} s/it)", flush=True)
    print(f"-> {out} (iteracion {log[-1]['it']})")


if __name__ == "__main__":
    main()
