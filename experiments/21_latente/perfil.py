"""Cuanto tarda cada parte de una actualizacion del aprendiz (experimento 21), sin conductores.

  python experiments/21_latente/perfil.py --dispositivo cuda --ancho 512
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from entrenar import Memoria
from tdmpc import Agente, Cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dispositivo", default="cpu")
    ap.add_argument("--ancho", type=int, default=128)
    ap.add_argument("--hilos", type=int, default=2)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--capacidad", type=int, default=3_000_000)
    args = ap.parse_args()
    torch.set_num_threads(args.hilos)
    disp = args.dispositivo
    sinc = torch.cuda.synchronize if disp == "cuda" else (lambda: None)
    cfg = Cfg(latent=args.ancho, hidden=args.ancho, repetir=5, gamma=0.995 ** 5, residual=True, w_fin=5.0)
    ag = Agente(cfg).to(disp)
    ag.preparar()
    rng = np.random.default_rng(0)
    mem = Memoria(args.capacidad, cfg.obs_dim)
    m = args.capacidad // 2
    mem.meter({"o": rng.normal(size=(m, 19)).astype(np.float32), "a": rng.uniform(-1, 1, (m, 2)).astype(np.float32),
               "r": rng.normal(size=m).astype(np.float32), "o2": rng.normal(size=(m, 19)).astype(np.float32),
               "fin": (rng.random(m) < 0.01).astype(np.float32), "corte": (rng.random(m) < 0.02).astype(np.float32)})
    for _ in range(30):  # calentar
        ag.actualizar(*mem.muestra(cfg.batch, cfg.horizon, rng, disp))
    sinc()
    t_m = t_a = 0.0
    for _ in range(args.n):
        t0 = time.perf_counter()
        lote = mem.muestra(cfg.batch, cfg.horizon, rng, disp)
        sinc()
        t1 = time.perf_counter()
        ag.actualizar(*lote)
        sinc()
        t_m, t_a = t_m + t1 - t0, t_a + time.perf_counter() - t1
    print(f"{disp}, ancho {args.ancho}, {args.hilos} hilos: muestra {1000 * t_m / args.n:.2f} ms, "
          f"actualizar {1000 * t_a / args.n:.2f} ms -> {args.n / (t_m + t_a):.0f} act/s", flush=True)
    t0 = time.perf_counter()
    for _ in range(20):
        torch.save({**ag.pesos(), "version": 0}, "/tmp/_perfil_pesos.pt" if Path("/tmp").exists() else "_perfil_pesos.pt")
    print(f"publicar pesos: {1000 * (time.perf_counter() - t0) / 20:.1f} ms", flush=True)
    if disp == "cuda":
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(20):
                ag.actualizar(*mem.muestra(cfg.batch, cfg.horizon, rng, disp))
            sinc()
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=14, max_name_column_width=40))




def fechas(carpeta: str) -> None:
    """Lo que cuesta mirar la fecha de todos los ficheros de datos (lo que hacia el aprendiz cada 100 pasos)."""
    import glob
    import os

    for _ in range(2):
        t0 = time.perf_counter()
        f = sorted(glob.glob(os.path.join(carpeta, "*.npz")), key=os.path.getmtime)
        print(f"listar y fechar {len(f)} ficheros: {time.perf_counter() - t0:.2f} s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--fechas":
        fechas(sys.argv[2])
    else:
        main()
