"""Modelo de lo posible (experimento 19): probabilidad de que un cambio de calle se pueda hacer.

A partir de la geometria del vinedo (que da el mapa) y del vehiculo (batalla y giro maximo), una red pequena da la
probabilidad de que exista una maniobra de como mucho 5 tramos. Se entrena con escenarios generados al azar y la
etiqueta que les pone el planificador clasico (Hybrid A* con busqueda exhaustiva): nadie etiqueta nada a mano.
Al conducir no se conoce el vehiculo real; se promedia la probabilidad sobre los vehiculos que el filtro cree
posibles (rollout.py, opcion posible=<npz>).

  uv run python experiments/19_posible/posible.py --datos data/eval/posible_train_v1.json --out runs/posible19/posible.npz
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N_RASGOS = 9


def rasgos(hw, rs, nl, L, dmax, ang=0.0) -> np.ndarray:
    """Rasgos de (anchura de cabecera, separacion entre calles, calles hasta el destino, batalla, giro maximo [rad],
    angulo del fin de calle [grados]); cada argumento, un numero o un vector. Las longitudes van divididas por el
    radio de giro minimo, que es lo que decide si la maniobra cabe."""
    hw, rs, nl, L, dmax, ang = np.broadcast_arrays(*[np.asarray(a, float) for a in (hw, rs, nl, L, dmax, ang)])
    r = L / np.tan(dmax)
    return np.stack([hw / r, rs * nl / r, rs / r, nl, hw, rs, r, np.abs(ang) / 10.0, ang / 10.0], -1)


class Posible:
    """La red exportada: dos capas ocultas con tanh y una salida con sigmoide."""

    def __init__(self, pesos: dict):
        self.p = {k: np.asarray(v, float) for k, v in pesos.items()}

    @classmethod
    def cargar(cls, path: str | Path) -> "Posible":
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})

    def prob(self, hw, rs, nl, L, dmax, ang=0.0) -> np.ndarray:
        p = self.p
        z = (rasgos(hw, rs, nl, L, dmax, ang) - p["mu"]) / p["sd"]
        h = np.tanh(np.tanh(z @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"])
        return 1.0 / (1.0 + np.exp(-(h @ p["W3"] + p["b3"])[..., 0]))

    def prob_filtro(self, crop, pf) -> float:
        """Probabilidad de que la maniobra del episodio sea posible, promediada sobre los vehiculos del filtro
        (cada particula con su peso). `crop`: CropParams del mapa."""
        L = pf.lo[0] + pf.U[:, 0] * pf.w[0]
        dmax = np.radians(pf.lo[1] + pf.U[:, 1] * pf.w[1])
        return float(pf.pesos() @ self.prob(crop.headland_width, crop.row_spacing, crop.n_lanes, L, dmax,
                                            getattr(crop, "end_angle_deg", 0.0)))


def cargar_escenarios(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(rasgos, posible) de los escenarios con etiqueta segura (los que agotaron el presupuesto del planificador
    sin cerrar la busqueda no cuentan)."""
    X, y = [], []
    for f in paths:
        for s in json.load(open(ROOT / f, encoding="utf-8"))["scenarios"]:
            if not s.get("label_exhaustive", True):
                continue
            v, c = s["params"]["vehicle"], s["params"]["crop"]
            X.append(rasgos(c["headland_width"], c["row_spacing"], c["n_lanes"], v["L"],
                            math.radians(v["delta_max_deg"]), c.get("end_angle_deg", 0.0)))
            y.append(float(s["feasible"]))
    return np.array(X), np.array(y)


def entrenar(X: np.ndarray, y: np.ndarray, semilla: int = 0, oculta: int = 32, epocas: int = 300,
             lr: float = 3e-3, decaimiento: float = 1e-4) -> dict:
    import torch
    from torch import nn

    torch.manual_seed(semilla)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z, t = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    red = nn.Sequential(nn.Linear(N_RASGOS, oculta), nn.Tanh(), nn.Linear(oculta, oculta), nn.Tanh(),
                        nn.Linear(oculta, 1))
    opt = torch.optim.AdamW(red.parameters(), lr=lr, weight_decay=decaimiento)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epocas)
    g = torch.Generator().manual_seed(semilla)
    for _ in range(epocas):
        perm = torch.randperm(len(Z), generator=g)
        for i in range(0, len(Z), 256):
            j = perm[i:i + 256]
            loss = nn.functional.binary_cross_entropy_with_logits(red(Z[j])[:, 0], t[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    n = lambda a: a.detach().double().numpy()  # noqa: E731
    return {"mu": mu, "sd": sd, "W1": n(red[0].weight).T, "b1": n(red[0].bias), "W2": n(red[2].weight).T,
            "b2": n(red[2].bias), "W3": n(red[4].weight).T, "b3": n(red[4].bias)}


def informe(m: Posible, X: np.ndarray, y: np.ndarray, nombre: str) -> None:
    p = m.prob(X[:, 4], X[:, 5], X[:, 3], 1.0, np.arctan(1.0 / X[:, 6]), X[:, 8] * 10.0)  # deshace los rasgos
    y = y.astype(bool)
    print(f"\n**{nombre}:** {len(y)} escenarios, {int(y.sum())} posibles. Acierto con umbral 0,5: "
          f"{100 * ((p > 0.5) == y).mean():.1f} %.\n")
    print("| Umbral | Imposibles por debajo | Posibles por debajo |")
    print("|---|---|---|")
    for u in (0.1, 0.2, 0.3, 0.5, 0.7):
        print(f"| {u} | {int(((p < u) & ~y).sum())} de {int((~y).sum())} | {int(((p < u) & y).sum())} de {int(y.sum())} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="data/eval/posible_train_v1.json", help="ficheros de escenarios, separados por +")
    ap.add_argument("--out", default="runs/posible19/posible.npz")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--comprobar", default="data/eval/dev_borde_v1.json+data/eval/dev_set_v2.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    X, y = cargar_escenarios(args.datos.split("+"))
    perm = np.random.default_rng(args.semilla).permutation(len(y))
    n_val = len(y) // 10
    m = Posible(entrenar(X[perm[n_val:]], y[perm[n_val:]], args.semilla))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **m.p)
    print(f"Entrenado con {len(y) - n_val} escenarios ({100 * y.mean():.0f} % posibles) -> {out}")
    informe(m, X[perm[:n_val]], y[perm[:n_val]], "Apartados del entrenamiento")
    for f in filter(None, args.comprobar.split("+")):
        if (ROOT / f).exists():
            informe(m, *cargar_escenarios([f]), Path(f).stem)


if __name__ == "__main__":
    main()
