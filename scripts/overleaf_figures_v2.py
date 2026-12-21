"""Figures from 17 Nov onwards for the thesis and the article (Overleaf): docs/overleaf/figures/, as PDF and in
English, at their printed size (see scripts/overleaf_figures.py).

  exam_v2.pdf   eval_set_v2: success and collisions per condition (F_pert, classical, rounds 5, 7 and 8)
  oblique.pdf     success vs the angle of the row end
  oblique_row_end.pdf diagram of the oblique row end (experiments/11_robustness/oblique_figure.py --en)

Everything comes from the episodes.csv files in runs/robustness and runs/zs.

  uv run python scripts/overleaf_figures_v2.py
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
OUT = ROOT / "docs/overleaf/figures"
TEXT_WIDTH_IN = 6.3  # inches: width of the text block
plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
# same palette as scripts/overleaf_figures.py
GREY, BLUE, PURPLE, ORANGE, GREEN, RED, BLACK = "#9aa5b1", "#2b6cb0", "#7b3fa0", "#dd8a00", "#2f855a", "#c53030", "#1a202c"


def row_list(p: Path) -> list[dict] | None:
    if not p.exists():
        return None
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def success(rows: list[dict]) -> tuple[float, float]:
    feasible = [r for r in rows if int(r["feasible"])]
    return (100 * np.mean([int(r["success"]) for r in feasible]), 100 * np.mean([int(r["collided"]) for r in rows]))


def load_exam_v2(model: str, cond: str) -> list[dict] | None:
    return row_list(ROOT / f"runs/robustness/{model}/{cond}/exam_eval_set_v2/episodes.csv")


def exam_v2_figure() -> None:
    conds = ["level0", "base", "level1", "sensors", "held_out", "both"]
    txt = ["none", "medium", "maximum", "medium\n+ sensors", "medium\n+ reserved", "medium\n+ both"]
    models = [("F_pert (10 seeds)", None, GREY), ("Classical", "classical", ORANGE), ("Round 5", "best", BLUE),
               ("Round 7", "seventh", PURPLE), ("Round 8 (final)", "round8", GREEN)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(TEXT_WIDTH_IN, 5.4), gridspec_kw={"height_ratios": [3, 2]})
    x = np.arange(len(conds))
    w = 0.16
    for k, (name, m, col) in enumerate(models):
        ok, ch, err = [], [], []
        for c in conds:
            if m is None:  # F_pert: mean and s.d. over the 10 seeds
                v = [success(r) for s in range(10) if (r := row_list(ROOT / f"runs/robustness/students/F_pert/seed_{s}/{c}/exam_eval_set_v2/episodes.csv"))]
                ok.append(np.mean([a for a, _ in v])); ch.append(np.mean([b for _, b in v])); err.append(np.std([a for a, _ in v], ddof=1))
            else:
                a, b = success(load_exam_v2(m, c)); ok.append(a); ch.append(b); err.append(0)
        a1.bar(x + (k - 2) * w, ok, w, color=col, label=name, yerr=[e if e else None for e in err] if m is None else None,
               error_kw={"elinewidth": 0.8, "capsize": 1.5})
        a2.plot(x, ch, "o-", color=col, ms=3.5, lw=1.4, label=name)
    a1.set_xticks(x, txt)
    a1.set_ylim(30, 100)
    a1.set_ylabel("feasible manoeuvres\ncompleted (%)")
    a1.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    a2.set_xticks(x, txt)
    a2.set_xlabel("perturbation")
    a2.set_ylabel("scenarios with\na collision (%)")
    a2.set_ylim(-2, 52)
    fig.tight_layout()
    fig.savefig(OUT / "exam_v2.pdf", bbox_inches="tight")
    plt.close(fig)


def oblique_figure() -> None:
    angles = [("m30", -30), ("m20", -20), ("m10", -10), (None, 0), ("p10", 10), ("p20", 20), ("p30", 30)]
    models = [("F_pert", "fpert", "fpert", GREY, "s"), ("Distilled network", "distilled", "destilado_d64_8it", "#a0aec0", "^"),
               ("Classical", "classical", "classical", ORANGE, "D"), ("Round 7", "seventh", "seventh", PURPLE, "o"),
               ("Round 8 (with oblique policies)", "obl_E", "round8", GREEN, "o")]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.3))
    for name, m_obl, m_0, col, mk in models:
        ys = []
        for n, _ in angles:
            p = (ROOT / f"runs/robustness/{m_0}/base/exam_eval_set_v2/episodes.csv" if n is None
                 else ROOT / f"runs/zs/oblicuo_{n}/{m_obl}/base/exam_eval_set_v2_oblicuo_{n}/episodes.csv")
            ys.append(success(row_list(p))[0])
        ax.plot([a for _, a in angles], ys, marker=mk, color=col, lw=1.8 if m_0 == "round8" else 1.3, ms=4, label=name)
    ax.set_xticks([a for _, a in angles], [f"{a:+d}°" if a else "0°" for _, a in angles])
    ax.set_xlabel("angle of the row ends (positive: the goal is further ahead)")
    ax.set_ylabel("feasible manoeuvres completed (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower center", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "oblique.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    exam_v2_figure()
    oblique_figure()
    subprocess.run([sys.executable, str(ROOT / "experiments/11_robustness/oblique_figure.py"), "--en",
                    "--out", str(OUT / "oblique_row_end.pdf")], check=True)
    print("->", OUT)
