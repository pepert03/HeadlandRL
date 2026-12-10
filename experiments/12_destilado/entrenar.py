"""Entrena la red destilada con los datos de recoger.py (experimento 12).

Aprendizaje supervisado: la red recibe lo mismo que una politica de la reserva (19 numeros) y aprende la accion
del planificador. Se guarda con el formato de una politica PPO de SB3, asi que sirve tal cual donde sirve un
oraculo E_pert: examen (scripts/evaluate_regimes.py con `destilado:`), o como una politica mas de la reserva.

El error no cuenta cuando el experto pide un tope (+-1) y la red se pasa en el mismo sentido: la accion se
recorta igual. Valida con el 10 % de los episodios (apartados enteros) y se queda con la mejor epoca.

  uv run python experiments/12_destilado/entrenar.py --datos runs/destilado/piloto/datos/iter_*.npz \
      --out runs/destilado/piloto/iter_1/best_model.zip
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def cargar(patrones: list[str]):
    X, Y, ep, n_ep = [], [], [], 0
    for f in sorted(p for pat in patrones for p in glob.glob(pat)):
        d = np.load(f)
        X.append(d["X"])
        Y.append(d["Y"])
        ep.append(np.repeat(np.arange(len(d["lens"])) + n_ep, d["lens"]))
        n_ep += len(d["lens"])
        print(f"  {f}: {len(d['lens'])} episodios, {len(d['X'])} pasos, exito {d['ok'].mean():.1%}", flush=True)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(ep), n_ep


def perdida(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    err = pred - y
    err = torch.where(y >= 0.999, torch.clamp(err, max=0.0), err)  # el experto pide el tope: pasarse no es error
    err = torch.where(y <= -0.999, torch.clamp(err, min=0.0), err)
    return (err ** 2).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", nargs="+", required=True)
    ap.add_argument("--config", default="configs/train_E_pert.yaml", help="define la observacion y la accion")
    ap.add_argument("--arch", default="256,256", help="capas ocultas; con 64,64 la red cabe en la reserva del experimento 10")
    ap.add_argument("--init", default=None, help="politica (.zip) de la que partir (misma arquitectura)")
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--lote", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from stable_baselines3 import PPO

    from headland_rl.config import build_env, load_config

    torch.manual_seed(args.semilla)
    torch.set_num_threads(args.hilos)
    rng = np.random.default_rng(args.semilla)
    X, Y, ep, n_ep = cargar(args.datos)
    val_ep = rng.choice(n_ep, size=max(n_ep // 10, 1), replace=False)
    val = np.isin(ep, val_ep)
    Xt, Yt = torch.as_tensor(X[~val]), torch.as_tensor(Y[~val])
    Xv, Yv = torch.as_tensor(X[val]), torch.as_tensor(Y[val])
    print(f"{n_ep} episodios, {len(X)} pasos ({int(val.sum())} de validacion)", flush=True)

    env = build_env(load_config(args.config))
    assert env.observation_space.shape[0] == X.shape[1], (env.observation_space.shape, X.shape)
    arch = [int(v) for v in args.arch.split(",")]
    if args.init:
        model = PPO.load(args.init, env=env, device="cpu")
    else:
        model = PPO("MlpPolicy", env, seed=args.semilla, device="cpu", use_sde=True, sde_sample_freq=8,
                    policy_kwargs={"net_arch": arch, "log_std_init": -1.0})
    pol = model.policy
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    args.lote = min(args.lote, len(Xt))  # con muy pocos datos (pruebas), un solo lote
    pasos = args.epocas * max(len(Xt) // args.lote, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, pasos)

    def red(x: torch.Tensor) -> torch.Tensor:
        return pol.action_net(pol.mlp_extractor.forward_actor(x))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mejor, hist, t0 = float("inf"), [], time.time()
    for e in range(args.epocas):
        pol.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(perm) - args.lote + 1, args.lote):
            b = perm[i:i + args.lote]
            loss = perdida(red(Xt[b]), Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        pol.eval()
        with torch.no_grad():
            pv = red(Xv)
            lv = perdida(pv, Yv).item()
            dif = (pv.clamp(-1, 1) - Yv).abs()
        fila = {"epoca": e, "entreno": tot / max(len(Xt) // args.lote, 1), "validacion": lv,
                "dif_velocidad": dif[:, 0].mean().item(), "dif_volante": dif[:, 1].mean().item()}
        hist.append(fila)
        if lv < mejor:
            mejor = lv
            model.save(str(out.with_suffix("")))
        if e % 5 == 0 or e == args.epocas - 1:
            print(f"  epoca {e}: entreno {fila['entreno']:.4f}, validacion {lv:.4f}, diferencia media "
                  f"velocidad {fila['dif_velocidad']:.3f} volante {fila['dif_volante']:.3f} ({time.time() - t0:.0f} s)",
                  flush=True)
    (out.parent / "entrenamiento.json").write_text(json.dumps(
        {"args": vars(args), "episodios": n_ep, "pasos": int(len(X)), "mejor_validacion": mejor, "historial": hist},
        indent=1))
    print(f"-> {out} (validacion {mejor:.4f})")


if __name__ == "__main__":
    main()
