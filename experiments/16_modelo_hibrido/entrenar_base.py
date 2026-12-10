"""Entrena la base aprendida de la correccion (experimento 16, parte B). Sin etiquetas: predecir el paso siguiente.

  uv run python experiments/16_modelo_hibrido/entrenar_base.py --datos runs/modelo16/datos.npz --out runs/modelo16/base.npz

Cada vehiculo perturbado de los datos (familia.py) es una tarea. En cada una se toman los n primeros pasos como "lo
visto", se ajustan con ellos los coeficientes en forma cerrada (la misma regresion bayesiana que se usa al conducir)
y se pide predecir bien los 40 pasos siguientes, con su incertidumbre (verosimilitud gaussiana). Lo que se aprende
son las dos redes que dan las funciones base, la precision a priori de sus coeficientes y la tolerancia de cada
regresion (nunca menor que la del filtro). Las 7 funciones escritas a mano y sus distribuciones a priori no se tocan.

Al acabar compara, en vehiculos apartados, el error al predecir un paso: sin correccion, con la correccion de hoy
(solo las funciones a mano) y con la base aprendida.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from base import N_ZA, N_ZK, REG, SIGMA0, Base  # noqa: E402
from identificador import PRIOR_POS, PRIOR_RUMBO  # noqa: E402

DT, VN = 0.1, 0.83
OBJ = 40  # pasos que se piden predecir despues de lo visto
CONTEXTOS = (0, 5, 10, 20, 40, 80, 120)


class Modelo(nn.Module):
    def __init__(self, k: int = 12, oculta: int = 32, sigma_libre: bool = False):
        super().__init__()
        self.k, self.sigma_libre = k, sigma_libre
        self.red_k = nn.Sequential(nn.Linear(N_ZK, oculta), nn.Tanh(), nn.Linear(oculta, k), nn.Tanh())
        self.red_a = nn.Sequential(nn.Linear(N_ZA, oculta), nn.Tanh(), nn.Linear(oculta, k), nn.Tanh())
        # log de la precision a priori de los coeficientes aprendidos (empiezan pequenos: desviacion 0,03-0,1)
        self.lp = nn.ParameterDict({"pos": nn.Parameter(torch.full((2 * k,), 6.0)),
                                    "rumbo": nn.Parameter(torch.full((k,), 8.0)),
                                    "v": nn.Parameter(torch.full((N_ZA + k,), 5.0)),
                                    "d": nn.Parameter(torch.full((N_ZA + k,), 5.0))})
        # tolerancia = filtro x (1 + softplus): nunca menor que la del filtro. Con sigma_libre, filtro x exp:
        # puede bajar hasta donde digan los datos (el suelo hacia que ajustar mejor casi no se premiara)
        self.ls = nn.ParameterDict({r: nn.Parameter(torch.tensor(0.0 if sigma_libre else -3.0)) for r in REG})
        self.register_buffer("mano_pos", torch.tensor(1.0 / PRIOR_POS ** 2))
        self.register_buffer("mano_rumbo", torch.tensor(1.0 / PRIOR_RUMBO ** 2))

    def sigma(self, r: str) -> torch.Tensor:
        if self.sigma_libre:
            return SIGMA0[r] * torch.exp(self.ls[r])
        return SIGMA0[r] * (1.0 + nn.functional.softplus(self.ls[r]))

    def prior(self, r: str) -> torch.Tensor:
        p = torch.exp(self.lp[r])
        return torch.cat([self.mano_pos, p]) if r == "pos" else torch.cat([self.mano_rumbo, p]) if r == "rumbo" else p

    def disenos(self, za, zk, Y, M, mano: bool = False):
        """{regresion: (X, y, m)} para un lote (B, T, .). Con mano=True, solo las funciones a mano (posicion y rumbo)."""
        v = zk[..., 0] * VN
        av, tg, s, c, z = v.abs(), zk[..., 1], zk[..., 2], zk[..., 3], torch.zeros_like(v)
        lon = torch.stack([DT * v, z, DT * av * c, DT * av * s], -1)
        lat = torch.stack([z, DT * v, -DT * av * s, DT * av * c], -1)
        rum = torch.stack([DT * v, DT * v * tg, DT * av], -1)
        if not mano:
            f = (DT * v)[..., None] * self.red_k(zk)
            cero = torch.zeros_like(f)
            lon, lat, rum = torch.cat([lon, f, cero], -1), torch.cat([lat, cero, f], -1), torch.cat([rum, f], -1)
        out = {"pos": (torch.cat([lon, lat], 1), torch.cat([Y[..., 2], Y[..., 3]], 1), torch.cat([M, M], 1)),
               "rumbo": (rum, Y[..., 4], M)}
        if not mano:
            fa = torch.cat([za, self.red_a(za)], -1)
            out["v"], out["d"] = (fa, Y[..., 0], M), (fa, Y[..., 1], M)
        return out

    def predecir(self, r: str, X, y, m_ctx, mano: bool = False):
        """Media y varianza predictivas de cada fila, ajustando con las filas de m_ctx."""
        sig = torch.tensor(SIGMA0[r]) if mano else self.sigma(r)
        pri = (self.mano_pos if r == "pos" else self.mano_rumbo) if mano else self.prior(r)
        Xc = X * m_ctx[..., None]
        A = Xc.transpose(1, 2) @ Xc / sig ** 2 + torch.diag(pri)
        L = torch.linalg.cholesky(A)
        w = torch.cholesky_solve((Xc.transpose(1, 2) @ (y * m_ctx)[..., None]) / sig ** 2, L)
        mu = (X @ w)[..., 0]
        var = sig ** 2 + (X * torch.cholesky_solve(X.transpose(1, 2), L).transpose(1, 2)).sum(-1)
        return mu, var

    def exportar(self) -> dict:
        g = lambda t: t.detach().double().numpy()  # noqa: E731
        k, a = self.red_k, self.red_a
        out = {"K1": g(k[0].weight).T, "k1": g(k[0].bias), "K2": g(k[2].weight).T, "k2": g(k[2].bias),
               "A1": g(a[0].weight).T, "a1": g(a[0].bias), "A2": g(a[2].weight).T, "a2": g(a[2].bias)}
        out.update({f"prior_{r}": g(torch.exp(self.lp[r])) for r in REG})
        # al conducir se usa siempre la tolerancia del filtro, nunca una menor: la aprendida sin suelo solo sirve
        # para entrenar las funciones y sus distribuciones a priori
        out.update({f"sigma_{r}": np.maximum(g(self.sigma(r)), SIGMA0[r]) for r in REG})
        out.update({f"sigma_entreno_{r}": g(self.sigma(r)) for r in REG})
        return out


def mascaras(M: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Lo visto (los n primeros pasos validos... en orden) y lo que se pide predecir (los OBJ siguientes)."""
    t = torch.arange(M.shape[1])[None]
    return (M & (t < n)).double(), (M & (t >= n) & (t < n + OBJ)).double()


def perdida(mod: Modelo, lote, n: int) -> torch.Tensor:
    za, zk, Y, M = lote
    ctx, obj = mascaras(M, n)
    tot = 0.0
    for r, (X, y, _) in mod.disenos(za, zk, Y, M).items():
        mc, mo = (torch.cat([ctx, ctx], 1), torch.cat([obj, obj], 1)) if r == "pos" else (ctx, obj)
        mu, var = mod.predecir(r, X, y, mc)
        nll = 0.5 * (torch.log(var) + (y - mu) ** 2 / var)
        tot = tot + (nll * mo).sum() / mo.sum().clamp(min=1.0)
    return tot


@torch.no_grad()
def evaluar(mod: Modelo, lote, n: int) -> dict:
    """Error cuadratico medio (raiz) al predecir un paso, en las unidades de cada residuo, y fraccion de pasos
    dentro del intervalo predictivo del 90 %: sin correccion, con las funciones a mano y con la base aprendida."""
    za, zk, Y, M = lote
    ctx, obj = mascaras(M, n)
    out = {}
    for nombre, mano in (("mano", True), ("base", False)):
        for r, (X, y, _) in mod.disenos(za, zk, Y, M, mano=mano).items():
            mc, mo = (torch.cat([ctx, ctx], 1), torch.cat([obj, obj], 1)) if r == "pos" else (ctx, obj)
            mu, var = mod.predecir(r, X, y, mc, mano=mano)
            k = mo.sum().clamp(min=1.0)
            out[nombre, r] = (float(torch.sqrt(((y - mu) ** 2 * mo).sum() / k)),
                              float((((y - mu).abs() < 1.645 * var.sqrt()) * mo).sum() / k))
            out["nada", r] = (float(torch.sqrt((y ** 2 * mo).sum() / k)), float("nan"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="runs/modelo16/datos.npz")
    ap.add_argument("--out", default="runs/modelo16/base.npz")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--iter", type=int, default=4000)
    ap.add_argument("--lote", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--sigma-libre", action="store_true", help="sin suelo en la tolerancia al entrenar")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(args.semilla)
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(args.semilla)
    with np.load(ROOT / args.datos) as f:
        D = [torch.tensor(f[k], dtype=torch.float64) for k in ("za", "zk", "Y")] + [torch.tensor(f["M"])]
    N = len(D[0])
    perm = rng.permutation(N)
    n_val = max(N // 10, 1)
    val, tr = perm[:n_val], perm[n_val:]
    mod = Modelo(args.k, sigma_libre=args.sigma_libre)
    opt = torch.optim.Adam(mod.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iter)
    print(f"{N} vehiculos ({len(tr)} para entrenar, {n_val} apartados), {int(D[3].sum())} pasos", flush=True)
    for it in range(args.iter):
        idx = torch.as_tensor(rng.choice(tr, args.lote, replace=False))
        loss = perdida(mod, [d[idx] for d in D], int(rng.choice(CONTEXTOS)))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), 10.0)
        opt.step()
        sched.step()
        if it % max(args.iter // 10, 1) == 0 or it == args.iter - 1:
            with torch.no_grad():
                lv = np.mean([float(perdida(mod, [d[val[:512]] for d in D], n)) for n in CONTEXTOS])
            print(f"  iteracion {it}: perdida {float(loss):.3f}, apartados {lv:.3f}", flush=True)
    pesos = mod.exportar()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **pesos)
    # comprobacion: las funciones del modelo exportado (numpy) son las de torch
    b = Base(DT, VN, pesos)
    za, zk = D[0][val[:4]].numpy(), D[1][val[:4]].numpy()
    X = mod.disenos(D[0][val[:4]], D[1][val[:4]], D[2][val[:4]], D[3][val[:4]])
    assert np.allclose(b.f_cin(zk)[2], X["rumbo"][0].detach().numpy(), atol=1e-9)
    assert np.allclose(b.f_act(za), X["v"][0].detach().numpy(), atol=1e-9)
    print("\nTolerancias al entrenar: " + ", ".join(f"{r} {float(pesos[f'sigma_entreno_{r}']):.4g} (filtro {SIGMA0[r]})"
                                                       for r in REG))
    print("\nError al predecir un paso en vehiculos apartados (raiz del error cuadratico medio; entre parentesis, "
          "pasos dentro del intervalo del 90 %)\n")
    print("| Pasos vistos | Residuo | Sin corrección | Corrección de hoy | Base aprendida |")
    print("|---|---|---|---|---|")
    lote = [d[val] for d in D]
    for n in (0, 20, 80):
        e = evaluar(mod, lote, n)
        for r in REG:
            hoy = f"{e['mano', r][0]:.4g} ({100 * e['mano', r][1]:.0f} %)" if ("mano", r) in e else "–"
            print(f"| {n} | {r} | {e['nada', r][0]:.4g} | {hoy} | {e['base', r][0]:.4g} ({100 * e['base', r][1]:.0f} %) |")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
