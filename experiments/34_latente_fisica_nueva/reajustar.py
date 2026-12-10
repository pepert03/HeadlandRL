"""Reajuste de un modelo del mundo con registros de conduccion (experimento 34), sin conducir mas.

Parte de un modelo ya entrenado y hace actualizaciones con los registros grabados en la fisica nueva
(registrar.py), mezclados a partes iguales con datos de simulacion de las condiciones de entrenamiento para que
no olvide lo que sabia. Dos variantes:
  m  solo el modelo del mundo: aprenden la prediccion del latente siguiente, el premio y el final. El codificador,
     la memoria, el valor y la politica no se tocan, asi que el latente sigue significando lo mismo para ellos
  t  todo: la actualizacion completa del entrenamiento, tambien el valor y la politica, con esos mismos datos

De los registros se usa lo primero que se grabo hasta sumar `--minutos`. La ultima quinta parte se aparta: no se
aprende de ella y sirve para elegir, sin ninguna etiqueta, en que actualizacion quedarse (la de menor perdida del
modelo del mundo en esos registros apartados; la actualizacion 0 es el modelo sin tocar).

  uv run python experiments/34_latente_fisica_nueva/reajustar.py --modelo runs/latente31/seed_0/modelo.pt \
      --registros runs/latente34/registros/mjb --sim runs/latente34/registros/sim --minutos 30 --variante m \
      --out runs/latente34/m30/seed_0
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "experiments/21_latente"))

CAMPOS = ("o", "a", "r", "o2", "fin", "corte", "m", "paso")
DT_DEC = 0.5
CONGELADAS_M = ("enc", "mem_gru", "mem_fin", "aux", "vis", "Q", "pi")  # variante m: lo que no se toca


def episodios(carpeta: Path) -> list[dict]:
    """Los episodios grabados, en el orden en que se habrian grabado: el primero de cada proceso, luego el
    segundo de cada uno... (los procesos conducen a la vez)."""
    por_proc = []
    for f in sorted(carpeta.glob("reg_*.npz")):
        d = np.load(f)
        if len(d["r"]) == 0:
            continue
        fin = np.flatnonzero(d["corte"] > 0.5) + 1
        ini = np.concatenate([[0], fin[:-1]])
        por_proc.append([{c: d[c][i:j] for c in CAMPOS} for i, j in zip(ini, fin)])
    if not por_proc:
        raise SystemExit(f"no hay registros en {carpeta}")
    return [p[i] for i in range(max(len(p) for p in por_proc)) for p in por_proc if i < len(p)]


def recortar(eps: list[dict], minutos: float) -> list[dict]:
    out, n = [], 0
    for e in eps:
        if n * DT_DEC >= minutos * 60.0:
            break
        out.append(e)
        n += len(e["r"])
    return out


def partir(eps: list[dict]) -> tuple[list[dict], list[dict]]:
    """(para aprender, apartados): la ultima quinta parte de los episodios, al menos uno."""
    k = max(int(round(0.2 * len(eps))), 1)
    assert len(eps) > k, "hacen falta al menos 2 episodios"
    return eps[:-k], eps[-k:]


def memoria(eps: list[dict], obs_dim: int, mem: int):
    from entrenar import Memoria

    n = sum(len(e["r"]) for e in eps)
    M = Memoria(n, obs_dim, mem)
    M.meter({c: np.concatenate([e[c] for e in eps]) for c in CAMPOS})
    return M


def juntar(a, b):
    """Dos lotes de Memoria.muestra en uno: las 6 primeras piezas son (H, B, ...); la memoria, (B, ...)."""
    import torch

    return tuple(torch.cat([x, y], 1 if i < 6 else 0) for i, (x, y) in enumerate(zip(a, b)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--registros", required=True, help="carpeta con los registros de la fisica nueva")
    ap.add_argument("--sim", required=True, help="carpeta con datos de simulacion de las condiciones de entrenamiento")
    ap.add_argument("--minutos", type=float, required=True)
    ap.add_argument("--variante", required=True, choices=["m", "t"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-act", type=int, default=3000)
    ap.add_argument("--cada", type=int, default=250, help="cada cuantas actualizaciones se mira en los apartados")
    ap.add_argument("--lr-escala", type=float, default=1.0 / 3.0, help="paso de aprendizaje respecto al de entrenar")
    ap.add_argument("--hilos", type=int, default=8)
    args = ap.parse_args()
    import torch

    from tdmpc import Agente

    torch.set_num_threads(args.hilos)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng([args.seed, 34])
    t_ini = time.time()

    ag = Agente.cargar(str(RAIZ / args.modelo))
    ag.train()
    c = ag.cfg
    assert c.mem and not c.mapa, "pensado para los modelos con memoria y sin mapa (experimento 31)"
    lr0 = c.lr
    c.lr = lr0 * args.lr_escala
    ag.preparar()  # optimizadores nuevos: el reajuste no hereda el impulso del entrenamiento
    c.lr = lr0
    if args.variante == "m":
        for nombre in CONGELADAS_M:
            if hasattr(ag, nombre):
                for p in getattr(ag, nombre).parameters():
                    p.requires_grad_(False)

    eps = recortar(episodios(RAIZ / args.registros), args.minutos)
    ent, apa = partir(eps)
    M_reg, M_apa = memoria(ent, c.obs_dim, c.mem), memoria(apa, c.obs_dim, c.mem)
    M_sim = memoria(episodios(RAIZ / args.sim), c.obs_dim, c.mem)
    minutos = lambda e: sum(len(x["r"]) for x in e) * DT_DEC / 60.0  # noqa: E731
    print(f"registros: {len(eps)} episodios, {minutos(eps):.1f} min ({minutos(ent):.1f} para aprender, "
          f"{minutos(apa):.1f} apartados); simulacion: {M_sim.n * DT_DEC / 60.0:.0f} min", flush=True)

    rng_apa = np.random.default_rng([args.seed, 3434])
    lotes_apa = [M_apa.muestra(c.batch, c.horizon, rng_apa) for _ in range(8)]  # siempre los mismos
    lotes_sim = [M_sim.muestra(c.batch, c.horizon, rng_apa) for _ in range(8)]

    def medir(lotes) -> dict:
        r = [ag.actualizar(*lote, medir=True) for lote in lotes]
        return {k: float(np.mean([x[k] for x in r])) for k in r[0]}

    curva = [{"act": 0, "apartados": medir(lotes_apa), "sim": medir(lotes_sim)}]
    mejor = (curva[0]["apartados"]["mundo"], 0, copy.deepcopy(ag.state_dict()), ag.escala.v)
    B = c.batch // 2
    for i in range(1, args.max_act + 1):
        lote = juntar(M_reg.muestra(B, c.horizon, rng), M_sim.muestra(c.batch - B, c.horizon, rng))
        ag.actualizar(*lote, mundo=(args.variante == "m"))
        if i % args.cada == 0:
            curva.append({"act": i, "apartados": medir(lotes_apa), "sim": medir(lotes_sim)})
            p = curva[-1]["apartados"]["mundo"]
            print(f"  {i}: apartados {p:.4f} (antes {curva[0]['apartados']['mundo']:.4f}), simulacion "
                  f"{curva[-1]['sim']['mundo']:.4f}", flush=True)
            if p < mejor[0]:
                mejor = (p, i, copy.deepcopy(ag.state_dict()), ag.escala.v)

    ag.load_state_dict(mejor[2])
    ag.escala.v = mejor[3]
    out = RAIZ / args.out
    out.mkdir(parents=True, exist_ok=True)
    info = {"modelo": args.modelo, "registros": args.registros, "variante": args.variante, "minutos": args.minutos,
            "episodios": len(eps), "minutos_aprender": minutos(ent), "minutos_apartados": minutos(apa),
            "elegida": mejor[1], "max_act": args.max_act, "lr_escala": args.lr_escala, "curva": curva,
            "segundos": time.time() - t_ini}
    torch.save({**ag.pesos(), "version": mejor[1], "reajuste": {k: v for k, v in info.items() if k != "curva"}},
               out / "modelo.pt")
    (out / "reajuste.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"-> {args.out}/modelo.pt: actualizacion elegida {mejor[1]} de {args.max_act}; perdida en los apartados "
          f"{curva[0]['apartados']['mundo']:.4f} -> {mejor[0]:.4f}; {time.time() - t_ini:.0f} s", flush=True)


if __name__ == "__main__":
    main()
