"""Figuras del 17 nov en adelante para la memoria y el artículo (Overleaf): docs/overleaf/figuras/, en PDF y en
inglés, al tamaño al que se imprimen (ver scripts/overleaf_figuras.py).

  examen_v2.pdf   eval_set_v2: éxito y choques por condición (F_pert, clásica, rondas 5, 7 y 8)
  oblicuo.pdf     éxito frente al ángulo del fin de calle
  fin_oblicuo.pdf esquema del fin de calle oblicuo (experiments/11_robustez/figura_oblicuo.py --en)

Todo sale de los episodes.csv de runs/robustez y runs/zs.

  uv run python scripts/overleaf_figuras_v2.py
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/overleaf/figuras"
ANCHO = 6.3  # pulgadas: ancho de la página de texto
plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
# misma paleta que scripts/overleaf_figuras.py
GRIS, AZUL, MORADO, NARANJA, VERDE, ROJO, NEGRO = "#9aa5b1", "#2b6cb0", "#7b3fa0", "#dd8a00", "#2f855a", "#c53030", "#1a202c"


def filas(p: Path) -> list[dict] | None:
    if not p.exists():
        return None
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def exito(rows: list[dict]) -> tuple[float, float]:
    pos = [r for r in rows if int(r["feasible"])]
    return (100 * np.mean([int(r["success"]) for r in pos]), 100 * np.mean([int(r["collided"]) for r in rows]))


def v2(modelo: str, cond: str) -> list[dict] | None:
    return filas(ROOT / f"runs/robustez/{modelo}/{cond}/exam_eval_set_v2/episodes.csv")


def examen_v2() -> None:
    conds = ["nivel0", "base", "nivel1", "sensores", "reservada", "ambas"]
    txt = ["none", "medium", "maximum", "medium\n+ sensors", "medium\n+ reserved", "medium\n+ both"]
    modelos = [("F_pert (10 seeds)", None, GRIS), ("Classical", "clasico", NARANJA), ("Round 5", "mejor", AZUL),
               ("Round 7", "septima", MORADO), ("Round 8 (final)", "octava", VERDE)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ANCHO, 5.4), gridspec_kw={"height_ratios": [3, 2]})
    x = np.arange(len(conds))
    w = 0.16
    for k, (nombre, m, col) in enumerate(modelos):
        ok, ch, err = [], [], []
        for c in conds:
            if m is None:  # F_pert: media y d.t. de las 10 semillas
                v = [exito(r) for s in range(10) if (r := filas(ROOT / f"runs/robustez/alumnos/F_pert/seed_{s}/{c}/exam_eval_set_v2/episodes.csv"))]
                ok.append(np.mean([a for a, _ in v])); ch.append(np.mean([b for _, b in v])); err.append(np.std([a for a, _ in v], ddof=1))
            else:
                a, b = exito(v2(m, c)); ok.append(a); ch.append(b); err.append(0)
        a1.bar(x + (k - 2) * w, ok, w, color=col, label=nombre, yerr=[e if e else None for e in err] if m is None else None,
               error_kw={"elinewidth": 0.8, "capsize": 1.5})
        a2.plot(x, ch, "o-", color=col, ms=3.5, lw=1.4, label=nombre)
    a1.set_xticks(x, txt)
    a1.set_ylim(30, 100)
    a1.set_ylabel("feasible manoeuvres\ncompleted (%)")
    a1.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    a2.set_xticks(x, txt)
    a2.set_xlabel("perturbation")
    a2.set_ylabel("scenarios with\na collision (%)")
    a2.set_ylim(-2, 52)
    fig.tight_layout()
    fig.savefig(OUT / "examen_v2.pdf", bbox_inches="tight")
    plt.close(fig)


def oblicuo() -> None:
    angs = [("m30", -30), ("m20", -20), ("m10", -10), (None, 0), ("p10", 10), ("p20", 20), ("p30", 30)]
    modelos = [("F_pert", "fpert", "fpert", GRIS, "s"), ("Distilled network", "destilado", "destilado_d64_8it", "#a0aec0", "^"),
               ("Classical", "clasico", "clasico", NARANJA, "D"), ("Round 7", "septima", "septima", MORADO, "o"),
               ("Round 8 (with oblique policies)", "obl_E", "octava", VERDE, "o")]
    fig, ax = plt.subplots(figsize=(ANCHO, 3.3))
    for nombre, m_obl, m_0, col, mk in modelos:
        ys = []
        for n, _ in angs:
            p = (ROOT / f"runs/robustez/{m_0}/base/exam_eval_set_v2/episodes.csv" if n is None
                 else ROOT / f"runs/zs/oblicuo_{n}/{m_obl}/base/exam_eval_set_v2_oblicuo_{n}/episodes.csv")
            ys.append(exito(filas(p))[0])
        ax.plot([a for _, a in angs], ys, marker=mk, color=col, lw=1.8 if m_0 == "octava" else 1.3, ms=4, label=nombre)
    ax.set_xticks([a for _, a in angs], [f"{a:+d}°" if a else "0°" for _, a in angs])
    ax.set_xlabel("angle of the row ends (positive: the goal is further ahead)")
    ax.set_ylabel("feasible manoeuvres completed (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower center", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "oblicuo.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    examen_v2()
    oblicuo()
    subprocess.run([sys.executable, str(ROOT / "experiments/11_robustez/figura_oblicuo.py"), "--en",
                    "--out", str(OUT / "fin_oblicuo.pdf")], check=True)
    print("->", OUT)
