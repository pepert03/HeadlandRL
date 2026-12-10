"""Entrena la red destilada con memoria (memoria.py) con los datos de recoger.py.

Como entrenar.py, pero la red ve ademas el historial de 32 pasos y aprende tambien el modo del planificador
(seguir una politica, parado o recuperandose) como objetivo auxiliar. Necesita datos recogidos con la version de
recoger.py que guarda la orden ejecutada y el modo (campos A y modo).

  uv run python experiments/12_destilado/entrenar_mem.py --datos runs/destilado/m256/datos/iter_*.npz \
      --out runs/destilado/m256/iter_1/best_model.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from entrenar import perdida  # noqa: E402
from memoria import RedMemoria, guardar, ventanas  # noqa: E402

from headland_rl.adaptation import BASE_DIM  # noqa: E402


def cargar_datos(patrones: list[str]):
    X, Y, A, M, ep, t, n_ep = [], [], [], [], [], [], 0
    for f in sorted(p for pat in patrones for p in glob.glob(pat)):
        d = np.load(f)
        assert "A" in d.files, f"{f}: recogido sin la orden ejecutada; hay que volver a recoger"
        X.append(d["X"])
        Y.append(d["Y"])
        A.append(d["A"])
        M.append(d["modo"])
        ep.append(np.repeat(np.arange(len(d["lens"])) + n_ep, d["lens"]))
        t.append(np.concatenate([np.arange(n) for n in d["lens"]]))
        n_ep += len(d["lens"])
        print(f"  {f}: {len(d['lens'])} episodios, {len(d['X'])} pasos, exito {d['ok'].mean():.1%}", flush=True)
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(A), np.concatenate(M), np.concatenate(ep),
            np.concatenate(t), n_ep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", nargs="+", required=True)
    ap.add_argument("--arch", default="256,256")
    ap.add_argument("--hist", type=int, default=32)
    ap.add_argument("--latente", type=int, default=32)
    ap.add_argument("--w-modo", type=float, default=0.2, help="peso del objetivo auxiliar (modo del planificador)")
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--lote", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.semilla)
    torch.set_num_threads(args.hilos)
    rng = np.random.default_rng(args.semilla)
    X, Y, A, M, ep, t, n_ep = cargar_datos(args.datos)
    filas = np.concatenate([X[:, :BASE_DIM], A], axis=1).astype(np.float32)  # (obs base, orden ejecutada)
    val_ep = rng.choice(n_ep, size=max(n_ep // 10, 1), replace=False)
    es_val = np.isin(ep, val_ep)
    i_tr, i_va = np.flatnonzero(~es_val), np.flatnonzero(es_val)
    print(f"{n_ep} episodios, {len(X)} pasos ({len(i_va)} de validacion); modos: "
          f"{np.bincount(M, minlength=3) / len(M)}", flush=True)

    red = RedMemoria(args.hist, args.latente, tuple(int(v) for v in args.arch.split(",")))
    opt = torch.optim.Adam(red.parameters(), lr=args.lr)
    lote = min(args.lote, len(i_tr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epocas * max(len(i_tr) // lote, 1))

    def tensores(idx):
        return (torch.as_tensor(X[idx]), torch.as_tensor(ventanas(filas, t, idx, args.hist)),
                torch.as_tensor(Y[idx]), torch.as_tensor(M[idx], dtype=torch.long))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mejor, hist, t0 = float("inf"), [], time.time()
    for e in range(args.epocas):
        red.train()
        perm = rng.permutation(i_tr)
        tot = 0.0
        for i in range(0, len(perm) - lote + 1, lote):
            x, h, y, m = tensores(perm[i:i + lote])
            pa, pm = red(x, h)
            loss = perdida(pa, y) + args.w_modo * F.cross_entropy(pm, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        red.eval()
        lv, dif, acierto, n = 0.0, np.zeros(2), 0.0, 0
        with torch.no_grad():
            for i in range(0, len(i_va), 8192):
                x, h, y, m = tensores(i_va[i:i + 8192])
                pa, pm = red(x, h)
                k = len(y)
                lv += perdida(pa, y).item() * k
                dif += (pa.clamp(-1, 1) - y).abs().mean(0).numpy() * k
                acierto += (pm.argmax(1) == m).float().mean().item() * k
                n += k
        lv, dif, acierto = lv / n, dif / n, acierto / n
        fila = {"epoca": e, "entreno": tot / max(len(i_tr) // lote, 1), "validacion": lv,
                "dif_velocidad": float(dif[0]), "dif_volante": float(dif[1]), "acierto_modo": acierto}
        hist.append(fila)
        if lv < mejor:
            mejor = lv
            guardar(out, red, {"args": vars(args)})
        if e % 5 == 0 or e == args.epocas - 1:
            print(f"  epoca {e}: entreno {fila['entreno']:.4f}, validacion {lv:.4f}, diferencia media velocidad "
                  f"{dif[0]:.3f} volante {dif[1]:.3f}, modo acertado {acierto:.1%} ({time.time() - t0:.0f} s)", flush=True)
    (out.parent / "entrenamiento.json").write_text(json.dumps(
        {"args": vars(args), "episodios": n_ep, "pasos": int(len(X)), "mejor_validacion": mejor, "historial": hist},
        indent=1))
    print(f"-> {out} (validacion {mejor:.4f})")


if __name__ == "__main__":
    main()
