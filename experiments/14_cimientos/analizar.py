"""Tabla y criterio de la parte A del experimento 14 (cimientos).

  uv run python experiments/14_cimientos/analizar.py [--raiz runs/robustez/oraculos] [--examen eval_set_v2]

Lee los examenes de `experiments/11_robustez/examen.sh` con `oraculo=<condicion>` (una carpeta por repeticion) y
compara cada variante con la referencia (E_pert_val). Por condicion del examen (base = perturbaciones medias,
nivel0, nivel1): maniobras posibles completadas (media, desviacion, minimo y maximo entre repeticiones), media
intercuartilica con intervalo por remuestreo de repeticiones, choques, tramos y brusquedad del volante. Con la
condicion `base` aplica el criterio fijado en el README: "sube el techo" (+5 puntos, Welch p < 0,05) y "es mas
fiable" (dispersion a la mitad y ninguna repeticion por debajo del 40 %).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF = "E_pert_val"
# de la mas barata a la mas cara; las `_kl` son la enmienda del 25 nov (paso de aprendizaje adaptado a la KL)
VARIANTES = ["E_pert_norm", "E_pert_norm_kl", "E_pert_norm_ln", "E_pert_norm_ln_kl", "E_pert_lote",
             "E_pert_lote_ancha", "E_pert_lote_ancha_kl", "E_pert_gan", "E_pert_gan_lote"]
CONDS = {"base": "Perturbaciones medias", "nivel0": "Sin perturbaciones", "nivel1": "Perturbaciones máximas"}
SUBE, P_MAX, MIN_REP = 5.0, 0.05, 40.0  # criterio (README)


def repeticion(path: Path) -> dict | None:
    """Medidas de un examen (episodes.csv): exito sobre los posibles, choques sobre todos, tramos y volante."""
    f = path / "episodes.csv"
    if not f.exists():
        return None
    with open(f, newline="") as fh:
        rows = list(csv.DictReader(fh))
    pos = [r for r in rows if int(r["feasible"])]
    ok = [r for r in pos if int(r["success"])]
    return {"exito": 100.0 * len(ok) / max(len(pos), 1),
            "choques": 100.0 * sum(int(r["collided"]) for r in rows) / max(len(rows), 1),
            "tramos": float(np.mean([float(r["segments"]) for r in ok])) if ok else float("nan"),
            "volante": float(np.mean([float(r["smooth_delta_deg"]) for r in ok])) if ok else float("nan")}


def iqm(x: np.ndarray) -> float:
    """Media del 50 % central (media intercuartilica)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def ic_iqm(x: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    b = [iqm(rng.choice(x, size=len(x), replace=True)) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def curriculo(cond: str, seeds: list[int]) -> str:
    """Cuantas repeticiones terminaron el curriculo (frac = 1 en el ultimo punto de guardado)."""
    fin = tot = 0
    for k in seeds:
        f = ROOT / "runs" / cond / f"seed_{k}" / "checkpoints" / "state.json"
        if f.exists():
            tot += 1
            fin += json.loads(f.read_text())["curriculum"]["frac"] >= 1.0 - 1e-9
    return f"{fin} de {tot}" if tot else "–"


def main() -> None:
    from scipy import stats

    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="runs/robustez/oraculos")
    ap.add_argument("--examen", default="eval_set_v2")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    raiz = ROOT / args.raiz
    datos: dict = {}
    for cond in [REF] + VARIANTES:
        for c in CONDS:
            reps = {}
            for d in sorted((raiz / cond).glob("seed_*")) if (raiz / cond).exists() else []:
                r = repeticion(d / c / f"exam_{args.examen}")
                if r is not None:
                    reps[int(d.name.split("_")[1])] = r
            if reps:
                datos[cond, c] = reps
    if not datos:
        print(f"no hay examenes en {raiz}")
        return
    for c, titulo in CONDS.items():
        if not any(k[1] == c for k in datos):
            continue
        print(f"\n## {titulo} (`{c}`)\n")
        print("| Condición | Rep. | Completadas (media ± desv.) | Mín.–máx. | Media intercuartílica [IC 95 %] | "
              "Frente a la referencia (p) | Choques | Tramos | Volante (°/paso) | Currículo terminado |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        ref = np.array([r["exito"] for r in datos.get((REF, c), {}).values()])
        for cond in [REF] + VARIANTES:
            reps = datos.get((cond, c))
            if not reps:
                continue
            x = np.array([r["exito"] for r in reps.values()])
            lo, hi = ic_iqm(x) if len(x) > 1 else (float("nan"), float("nan"))
            cmp = "–"
            if cond != REF and len(ref) > 1 and len(x) > 1:
                p = float(stats.ttest_ind(x, ref, equal_var=False).pvalue)
                cmp = f"{x.mean() - ref.mean():+.1f} ({p:.3f})"
            med = {k: float(np.nanmean([r[k] for r in reps.values()])) for k in ("choques", "tramos", "volante")}
            sd = f"{x.std(ddof=1):.1f}" if len(x) > 1 else "–"
            print(f"| {cond} | {len(x)} | {x.mean():.1f} ± {sd} % | {x.min():.0f}–{x.max():.0f} % | "
                  f"{iqm(x):.1f} [{lo:.1f}, {hi:.1f}] % | {cmp} | {med['choques']:.1f} % | {med['tramos']:.2f} | "
                  f"{med['volante']:.2f} | {curriculo(cond, sorted(reps))} |")
    # criterio, con la condicion principal
    ref = np.array([r["exito"] for r in datos.get((REF, "base"), {}).values()])
    if len(ref) < 2:
        print("\nFalta la referencia en `base`: no se puede aplicar el criterio.")
        return
    print("\n## Criterio (perturbaciones medias)\n")
    adoptada = None
    for cond in VARIANTES:
        reps = datos.get((cond, "base"))
        if not reps or len(reps) < 2:
            print(f"- {cond}: sin examinar.")
            continue
        x = np.array([r["exito"] for r in reps.values()])
        p = float(stats.ttest_ind(x, ref, equal_var=False).pvalue)
        sube = (x.mean() - ref.mean() >= SUBE) and p < P_MAX
        fiable = (x.std(ddof=1) <= 0.5 * ref.std(ddof=1)) and x.min() >= MIN_REP
        print(f"- {cond}: {x.mean() - ref.mean():+.1f} puntos (p = {p:.3f}); dispersión {x.std(ddof=1):.1f} frente a "
              f"{ref.std(ddof=1):.1f}; peor repetición {x.min():.0f} %. Sube el techo: **{'sí' if sube else 'no'}**. "
              f"Es más fiable: **{'sí' if fiable else 'no'}**." + ("" if len(x) == len(ref) else
                                                                 f" (Ojo: {len(x)} repeticiones, la referencia {len(ref)}.)"))
        if adoptada is None and sube:
            adoptada = cond
    print(f"\nReceta adoptada (la más barata que sube el techo): **{adoptada or 'ninguna'}**.")


if __name__ == "__main__":
    main()
