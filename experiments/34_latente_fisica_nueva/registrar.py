"""Registros de conduccion (experimento 34): lo que quedaria grabado si el vehiculo trabajara un rato con el
modelo que lleva puesto. Conduce el modelo desplegado (los modelos juntos, con su regla de parar), sin explorar,
desde la salida real de escenarios de la biblioteca de entrenamiento, en la fisica que diga la configuracion.

De cada decision (0,5 s) se guarda lo mismo que guarda el entrenamiento (entrenar.py): lo que ve el modelo antes
y despues, la orden, el premio (se calcula con el mapa y el camino guia, como en simulacion), si el episodio
acabo y la fila de memoria (lo que midieron los sensores). No se guarda nada que no se pudiera grabar en un
vehiculo: los 4 parametros del vehiculo van tapados (0,5) y del terreno no se guarda nada. Cuando la regla de
parar para, el registro del episodio se corta ahi (en el campo, ahi se haria cargo una persona).

Experimento 35: si el modelo lleva `traza=1`, ademas se guarda la traza de cada episodio (nota y choques
imaginados en cada decision, y como acabo) en trazas_KK.jsonl, para calibrar la regla de parar sin volver a
conducir (experiments/35_regla_fisica_nueva/calibrar.py).

  uv run python experiments/34_latente_fisica_nueva/registrar.py --config configs/reg_mjb.yaml \
      --modelo "runs/latente31/seed_0/modelo.pt+...:plan=0:im=10:elige=min:..." --minutos 225 --procesos 30 \
      --out runs/latente34/registros/mjb
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "experiments/21_latente"))

DT_DEC = 0.5  # segundos por decision (5 pasos del simulador de 0,1 s)


def episodio(env, pol, K: int) -> tuple[dict, tuple]:
    """Un episodio conducido por `pol`. Devuelve las transiciones por decision y (completa, choca, parado, n)."""
    from tdmpc import traza

    b = env.unwrapped
    obs, _ = env.reset()
    filas = {c: [] for c in ("o", "a", "r", "o2", "fin", "corte", "m", "paso")}
    tapa = lambda o: np.concatenate([o[:15], np.full(4, 0.5, np.float32), o[19:]]).astype(np.float32)  # noqa: E731
    t, parado, info = 0, 0, {"success": False, "collided": False}
    o_dec = a_dec = None
    est, marcha, r_ac = [], 1, 0.0
    while True:
        decide = b._steps % K == 0
        a = np.clip(np.asarray(pol(obs), dtype=np.float32), -1, 1)
        if decide:
            parado = int(getattr(pol, "_parado", 0))
            if parado:  # la regla ha parado: el registro acaba en la decision anterior
                if filas["corte"]:
                    filas["corte"][-1] = 1.0
                break
            o_dec, a_dec, est, marcha, r_ac = tapa(obs), a.copy(), [b.estado_medido()], int(b._gear), 0.0
        obs, r, term, trunc, info = env.step(a)
        est.append(b.estado_medido())
        r_ac += float(r)
        fin_ep = bool(term or trunc)
        if fin_ep or b._steps % K == 0:
            for c, v in zip(filas, (o_dec, a_dec, r_ac, tapa(obs), float(term), float(fin_ep),
                                    traza(est, a_dec, marcha), float(t))):
                filas[c].append(v)
            t += 1
        if fin_ep:
            break
    ok = bool(info["success"] and not info["collided"]) and not parado
    tr = {c: pol.extra[c] for c in ("tr_nota", "tr_choque") if c in getattr(pol, "extra", {})}
    return filas, (int(ok), int(bool(info["collided"])), parado, t), tr


def trabajador(k: int, config: str, modelo: str, decisiones: int, seed: int, out: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    from latente import make_policy

    from headland_rl.config import build_env, load_config

    env = build_env(load_config(config), seed=int(np.random.default_rng([seed, 34, k]).integers(2 ** 31)))
    b = env.unwrapped
    b.set_curriculum(1.0, 1.0)  # tolerancias, velocidad y cambio de marcha reales
    b._frontier_p = 1.0  # siempre desde la salida real del escenario
    pol = make_policy(env, modelo)
    K = pol.agente.cfg.repetir
    datos = {c: [] for c in ("o", "a", "r", "o2", "fin", "corte", "m", "paso")}
    eps, trazas, n = [], [], 0
    while n < decisiones:
        filas, e, tr = episodio(env, pol, K)
        for c in datos:
            datos[c].extend(filas[c])
        eps.append(e)
        if tr:
            trazas.append({"ok": e[0], "choca": e[1], "parado": e[2], "n_dec": e[3], **tr})
        n += e[3]
    if trazas:
        with open(Path(out) / f"trazas_{k:02d}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x) + "\n" for x in trazas)
    np.savez_compressed(Path(out) / f"reg_{k:02d}.npz", eps=np.asarray(eps, dtype=np.float64),
                        **{c: np.asarray(v, dtype=np.float32) for c, v in datos.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="configuracion con la fisica en la que se conduce")
    ap.add_argument("--modelo", required=True, help="el modelo desplegado, como en los examenes (latente.py)")
    ap.add_argument("--minutos", type=float, required=True, help="minutos de conduccion en total")
    ap.add_argument("--procesos", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import multiprocessing as mp

    out = RAIZ / args.out
    out.mkdir(parents=True, exist_ok=True)
    for f in [*out.glob("reg_*.npz"), *out.glob("trazas_*.jsonl")]:
        f.unlink()
    por = int(math.ceil(args.minutos * 60.0 / DT_DEC / args.procesos))
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=trabajador, args=(k, args.config, args.modelo, por, args.seed, str(out)))
             for k in range(args.procesos)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit(f"han fallado procesos: {[p.exitcode for p in procs]}")
    e = np.concatenate([np.load(f)["eps"] for f in sorted(out.glob("reg_*.npz"))])
    print(f"{args.out}: {len(e)} episodios, {e[:, 3].sum() * DT_DEC / 60:.1f} minutos; completa {100 * e[:, 0].mean():.1f} %, "
          f"choca {100 * e[:, 1].mean():.1f} %, para {100 * (e[:, 2] > 0).mean():.1f} %")


if __name__ == "__main__":
    main()
