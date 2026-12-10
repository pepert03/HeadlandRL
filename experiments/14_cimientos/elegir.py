"""Elige la configuracion ganadora de la busqueda de ajustes (experimento 14, parte A) con la VALIDACION.

  uv run python experiments/14_cimientos/elegir.py

Lee runs/E_busq_<k>/seed_<s>/evaluations.npz (lo que guarda scripts/train.py en cada validacion: exito en los
200 escenarios de la biblioteca apartados del entrenamiento, siempre los mismos). Por configuracion: el mejor
exito de validacion de cada repeticion (es con lo que se elige best_model), su media, a que paso se supera el
50 % y si termino el curriculo. Regla (README, fijada antes de lanzar): gana la de mayor media del mejor exito;
si dos quedan a menos de 1 punto, la que antes supera el 50 %. Solo pasa a la confirmacion (10 repeticiones y
examen) si queda como mucho 2 puntos por debajo de la referencia en esas mismas semillas. El examen no se toca.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF, SEMILLAS = "E_pert_val", (0, 1, 2)
DESC = {1: "escaladas, KL 0,03", 2: "escaladas, suelo 0,2", 3: "escaladas, suelo 0,2 y KL 0,03",
        4: "sin escalar, KL 0,03", 5: "sin escalar, suelo 0,2", 6: "sin escalar, suelo 0,2 y KL 0,03",
        7: "sin escalar, solo recompensa normalizada"}
MARGEN_REF, EMPATE = 2.0, 1.0


def repeticion(cond: str, seed: int) -> dict | None:
    d = ROOT / "runs" / cond / f"seed_{seed}"
    f = d / "evaluations.npz"
    if not f.exists():
        return None
    e = np.load(f)
    t, s = np.asarray(e["timesteps"], float), 100.0 * np.asarray(e["successes"]).mean(axis=1)
    paso50 = float(t[np.argmax(s >= 50.0)]) / 1e6 if (s >= 50.0).any() else float("inf")
    st = d / "checkpoints" / "state.json"
    frac = json.loads(st.read_text())["curriculum"]["frac"] if st.exists() else float("nan")
    return {"mejor": float(s.max()), "final": float(s[-1]), "paso50": paso50, "pasos": float(t[-1]) / 1e6, "frac": frac}


def fila(nombre: str, reps: list[dict]) -> tuple[str, float, float]:
    mej = np.array([r["mejor"] for r in reps])
    p50 = np.array([r["paso50"] for r in reps])
    fin = sum(r["frac"] >= 1.0 - 1e-9 for r in reps if not np.isnan(r["frac"]))
    conocidas = sum(not np.isnan(r["frac"]) for r in reps)
    p50s = " / ".join("–" if np.isinf(p) else f"{p:.1f}" for p in p50)
    med50 = float(np.mean(p50)) if np.isfinite(p50).all() else float("inf")
    por_rep = " / ".join(f"{m:.1f}" for m in mej)
    curr = f"{fin} de {conocidas}" if conocidas else "–"
    pasos = " / ".join(f"{r['pasos']:.0f}" for r in reps)
    txt = f"| {nombre} | {len(reps)} | {mej.mean():.1f} % | {por_rep} | {p50s} | {curr} | {pasos} |"
    return txt, float(mej.mean()), med50


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print("| Configuración | Rep. | Mejor validación (media) | Por repetición | Supera el 50 % a los (M de pasos) | "
          "Currículo terminado | Pasos entrenados (M) |")
    print("|---|---|---|---|---|---|---|")
    ref = [r for r in (repeticion(REF, s) for s in SEMILLAS) if r]
    ref_media = float("nan")
    if ref:
        txt, ref_media, _ = fila(f"Referencia ({REF}, sin normalizar)", ref)
        print(txt)
    res = {}
    for k, d in DESC.items():
        reps = [r for r in (repeticion(f"E_busq_{k}", s) for s in SEMILLAS) if r]
        if not reps:
            print(f"| {k}: {d} | 0 | sin datos | | | | |")
            continue
        txt, media, p50 = fila(f"{k}: {d}", reps)
        print(txt)
        if len(reps) == len(SEMILLAS):
            res[k] = (media, p50)
    if len(res) < len(DESC):
        print(f"\nFaltan repeticiones ({len(res)} de {len(DESC)} configuraciones completas): todavía no se elige.")
        return
    mejor = max(m for m, _ in res.values())
    cand = sorted((k for k, (m, _) in res.items() if m >= mejor - EMPATE), key=lambda k: (res[k][1], -res[k][0]))
    g = cand[0]
    print(f"\nGanadora por la regla fijada: **configuración {g}** ({DESC[g]}), {res[g][0]:.1f} % de validación"
          + (f" (empate a menos de {EMPATE:g} punto con {', '.join(str(c) for c in cand[1:])}; es la que antes supera "
             f"el 50 %)." if len(cand) > 1 else "."))
    if not np.isnan(ref_media):
        pasa = res[g][0] >= ref_media - MARGEN_REF
        print(f"Referencia en las mismas semillas: {ref_media:.1f} %. Pasa a la confirmación (10 repeticiones y examen): "
              f"**{'sí' if pasa else 'no'}** (hace falta al menos {ref_media - MARGEN_REF:.1f} %).")


if __name__ == "__main__":
    main()
