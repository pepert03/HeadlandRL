"""Figuras para la memoria y el artículo (Overleaf): docs/overleaf/figuras/*.pdf, en inglés.

Petición del director (17 nov 2026): figuras más grandes, en PDF, con leyendas y etiquetas legibles y en inglés
para el artículo. Por eso cada figura se dibuja al tamaño al que se imprime (el ancho de la página de texto,
unas 6,3 pulgadas) con letra de 9–10 puntos, y se guarda como PDF vectorial.

Datos:
  - experimento 10 (rondas del planificador): episodes.csv de las 10 semillas en runs/rollout y
    runs/comparar_estimadores;
  - pasos A-F y otros experimentos: tablas de docs/reporting.md (copiadas abajo);
  - trayectorias del experimento 10: runs/rollout/visualizacion.pkl (experiments/10_rollout/visualizar.py grabar)
    y runs/rollout/galeria.pkl (visualizar.py galeria).
Las figuras del 17 nov en adelante (examen nuevo, fin de calle oblicuo) están en scripts/overleaf_figuras_v2.py,
y las de los pasos A, B y C en scripts/gallery_gif.py (ver el final de este archivo).

  uv run python scripts/overleaf_figuras.py
"""
from __future__ import annotations

import csv
import math
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "docs/overleaf/figuras"
NIV = ("0", "0.5", "1")
NIV_TXT = ["no perturbation", "medium perturbation", "maximum perturbation"]
ANCHO = 6.3  # pulgadas: ancho de la página de texto
plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
C = ["#9aa5b1", "#2b6cb0", "#7b3fa0", "#dd8a00", "#2f855a", "#c53030", "#1a202c"]
MODOS = {"propia": "#2b6cb0", "otra": "#7b3fa0", "parado": "#c53030", "retroceso": "#dd8a00"}
MODOS_EN = ["own policy", "another policy from the pool", "stopped", "backs up to retry"]


def filas(p: Path) -> list[dict]:
    with open(p / "exam_eval_set_v1/episodes.csv", newline="") as f:
        return list(csv.DictReader(f))


def ruta(v: str, s: int, L: str) -> Path:
    if v == "F_pert":
        return ROOT / f"runs/comparar_estimadores/seed_{s}/F_pert/nivel_{L}"
    return ROOT / f"runs/rollout/{v}/seed_{s}/nivel_{L}"


def stats(v: str, L: str) -> dict:
    ex, ch = [], []
    for s in range(10):
        R = filas(ruta(v, s, L))
        f = [r for r in R if r["feasible"] == "1"]
        ex.append(100 * np.mean([r["success"] == "1" for r in f]))
        ch.append(100 * np.mean([r["collided"] == "1" for r in R]))
    return {"ex": np.mean(ex), "ex_sd": np.std(ex), "ch": np.mean(ch)}


def guardar(fig, nombre: str) -> None:
    fig.savefig(OUT / nombre, bbox_inches="tight")
    plt.close(fig)
    print("->", nombre)


def evolucion() -> dict:
    etapas = [("F_pert", "F_pert\n(RL only)"), ("todos", "imagine\n10 policies"), ("enorme", "70\npolicies"),
              ("enorme_hip", "+ several\nvehicles"), ("enorme_filtro_mu", "+ identified\nvehicle"),
              ("recup_atras", "+ back up\nand retry")]
    S = {(v, L): stats(v, L) for v, _ in etapas for L in NIV}
    fig, axs = plt.subplots(2, 1, figsize=(ANCHO, 5.0), gridspec_kw={"height_ratios": [3, 2]})
    x = np.arange(len(etapas))
    w = 0.27
    for k, L in enumerate(NIV):
        axs[0].bar(x + (k - 1) * w, [S[(v, L)]["ex"] for v, _ in etapas], w, color=C[k + 1], label=NIV_TXT[k])
        axs[1].plot(x, [S[(v, L)]["ch"] for v, _ in etapas], "o-", color=C[k + 1], ms=4, label=NIV_TXT[k])
    axs[0].set_ylabel("feasible manoeuvres completed (%)")
    axs[0].set_ylim(40, 100)
    axs[1].set_ylabel("scenarios with\na collision (%)")
    for a in axs:
        a.set_xticks(x, [t for _, t in etapas])
    axs[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    guardar(fig, "rollout_evolucion.pdf")
    return S


def regimenes() -> None:
    reg = [("id", "in\ndistribution"), ("ood_geometry", "new\nvineyard"), ("ood_dynamics", "new\nvehicle"),
           ("ood_joint", "new vineyard\nand vehicle"), ("feasibility_edge", "feasibility\nedge"),
           ("nominal", "nominal\n+ noise")]
    var = [("F_pert", "F_pert"), ("enorme_hip", "70 policies + several vehicles"),
           ("enorme_filtro_mu", "+ identified vehicle"), ("recup_atras", "+ back up and retry")]
    fig, ax = plt.subplots(figsize=(ANCHO, 2.8))
    x = np.arange(len(reg))
    w = 0.2
    for k, (v, nom) in enumerate(var):
        val = []
        for g, _ in reg:
            acc = [r["success"] == "1" for s in range(10) for r in filas(ruta(v, s, "0.5"))
                   if r["feasible"] == "1" and r["regime"] == g]
            val.append(100 * np.mean(acc))
        ax.bar(x + (k - 1.5) * w, val, w, color=[C[0], C[2], C[3], C[4]][k], label=nom)
    ax.set_xticks(x, [t for _, t in reg])
    ax.set_ylabel("completed (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    guardar(fig, "rollout_regimenes.pdf")


def pasos() -> None:
    reg = ["in\ndistribution", "OOD\ngeometry", "OOD\ndynamics", "OOD\nboth", "feasibility\nedge", "nominal\n+ noise"]
    D = {"A2": [3, 1, 1, 1, 4, 68], "B": [57, 70, 42, 52, 45, 72], "C": [11, 3, 8, 2, 27, 98],
         "D": [63, 63, 50, 58, 39, 76], "E": [63, 54, 51, 49, 32, 70], "F": [65, 54, 52, 47, 35, 80],
         "F_pert": [65, 55, 56, 51, 45, 87], "planner (round 5)": [93, 100, 88, 100, 88, 100]}
    fig, ax = plt.subplots(figsize=(ANCHO, 2.8))
    x = np.arange(len(reg))
    w = 0.105
    for k, (p, v) in enumerate(D.items()):
        col = "#c53030" if k == len(D) - 1 else plt.cm.viridis(k / (len(D) - 1))
        ax.bar(x + (k - (len(D) - 1) / 2) * w, v, w, color=col, label=p)
    ax.set_xticks(x, reg)
    ax.set_ylabel("completed (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    guardar(fig, "pasos_AF.pdf")


def robustez() -> None:
    lv = [0, 0.5, 1]
    D = {"D": [63, 59, 55], "E (oracle)": [63, 60, 54], "F": [65, 61, 54], "F_pert": [58.1, 57.9, 53.2],
         "classical (exact vehicle)": [66, 57, 43], "classical (mean vehicle)": [55, 47, 34],
         "planner (round 5)": [95.2, 92.0, 87.5]}
    fig, ax = plt.subplots(figsize=(ANCHO * 0.8, 2.9))
    for k, (n, v) in enumerate(D.items()):
        ls = "--" if "classical" in n else "-"
        ax.plot(lv, v, ls, marker="o", ms=4, color=C[k], label=n, lw=2.2 if n.startswith("planner") else 1.4)
    ax.set_xticks(lv, ["0", "0.5", "1"])
    ax.set_xlabel("level of unmodelled dynamics")
    ax.set_ylabel("completed (%)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    guardar(fig, "robustez.pdf")


def filtro() -> None:
    t = [1, 3, 6, 10, 15, 20]
    # F_pert conduce 30 escenarios de la biblioteca; media de |error| en batalla efectiva, giro maximo, tau_v y
    # tau_delta (fraccion del rango de entrenamiento). Prueba del 12 nov (tolerancia elegida).
    alumno = {"0": [0.151, 0.075, 0.138, 0.116, 0.102, 0.101], "1": [0.220, 0.123, 0.169, 0.153, 0.141, 0.153]}
    filt = {"0": [0.103, 0.048, 0.033, 0.022, 0.016, 0.013], "1": [0.152, 0.087, 0.067, 0.054, 0.033, 0.027]}
    fig, ax = plt.subplots(figsize=(ANCHO * 0.65, 2.8))
    for k, L in enumerate(("0", "1")):
        ax.plot(t, alumno[L], "o--", ms=4, color=C[1 + 2 * k], label=f"student F_pert, level {L}")
        ax.plot(t, filt[L], "o-", ms=4, color=C[1 + 2 * k], label=f"particle filter, level {L}")
    ax.set_xlabel("time driving (s)")
    ax.set_ylabel("mean estimation error\n(fraction of the range)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    guardar(fig, "filtro_error.pdf")


def _trayectoria(ax, rec, modo_key="modo"):
    """Dibuja la escena, el destino, la trayectoria coloreada por modo y el vehículo al final."""
    from headland_rl.viz import VehicleArtist, draw_scene

    p, st, goal = rec["params"], rec["state"], rec["goal"]
    draw_scene(ax, p, float(goal[0]))
    VehicleArtist(ax, p.vehicle, zorder=4, alpha=0.9, ghost=True).update(*goal, 0.0)
    modo = np.array(rec[modo_key])
    for m, col in MODOS.items():
        xy = np.where((modo == m)[:, None], st[:, :2], np.nan)
        k = np.flatnonzero(modo[1:] == m) + 1
        xy[k - 1] = st[k - 1, :2]  # une los tramos consecutivos de modos distintos
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=1.8, zorder=5, solid_capstyle="round")
    VehicleArtist(ax, p.vehicle, zorder=6).update(*st[-1, :3], st[-1, 4])
    c, v = p.crop, p.vehicle
    y_top = min(max(st[:, 1].max(), goal[1]) + v.L + v.front_overhang + 0.6, c.headland_width + c.y_margin_top + 0.15)
    ax.set_ylim(-3.0, y_top)
    ax.set_xticks([]), ax.set_yticks([])


def mejoras() -> None:
    """Cada etapa del experimento 10 arregla un escenario en el que fallaba la anterior (visualizacion.pkl)."""
    d = pickle.load(open(ROOT / "runs/rollout/visualizacion.pkl", "rb"))
    etapas, ids = d["etapas"], d["ids"]
    tit = ["F_pert", "+ imagine\n10 policies", "+ 70 policies", "+ identified\nvehicle", "+ back up\nand retry"]
    regimen = {"id": "in distribution", "ood_geometry": "new vineyard", "ood_dynamics": "new vehicle",
               "ood_joint": "new vineyard\nand vehicle", "feasibility_edge": "feasibility edge"}
    res_txt = {"exito": ("completed", "#2f855a"), "choque": ("collision", "#c53030"), "tiempo": ("time out", "#975a16")}
    nr, nc = len(ids), len(etapas)
    fig, axes = plt.subplots(nr, nc, figsize=(ANCHO, 1.45 * nr + 0.6))
    for r, sid in enumerate(ids):
        for c, et in enumerate(etapas):
            ax = axes[r, c]
            rec = d["rec"][(et, sid)]
            _trayectoria(ax, rec)
            t, col = res_txt[rec["res"]]
            ax.text(0.5, 0.03, t, transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color=col,
                    fontweight="bold", zorder=10, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
            if r == 0:
                ax.set_title(tit[c], fontsize=8)
            if c == 0:
                ax.set_ylabel(f"scenario {sid}\n{regimen.get(rec['regime'], rec['regime'])}", fontsize=7)
    fig.legend([Line2D([], [], color=c, lw=2.5) for c in MODOS.values()], MODOS_EN, loc="lower center", ncol=4,
               fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.4, w_pad=0.3)
    guardar(fig, "rollout_mejoras.pdf")


def galeria() -> None:
    """El mejor modelo (ronda 5) en nueve escenarios muy distintos (galeria.pkl)."""
    p = ROOT / "runs/rollout/galeria.pkl"
    if not p.exists():
        print("sin", p, "(uv run python experiments/10_rollout/visualizar.py galeria --ids 242,108,181,188,219,182,233,163,94"
              " --out docs/media/rollout_galeria.gif)")
        return
    recs = pickle.load(open(p, "rb"))["recs"]
    cols = 3
    rows = math.ceil(len(recs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(ANCHO, 2.45 * rows + 0.3))
    axes = np.atleast_1d(axes).ravel()
    for ax, rec in zip(axes, recs):
        _trayectoria(ax, rec)
        c, v = rec["params"].crop, rec["params"].vehicle
        seg = rec["tramos"]
        ax.set_title(f"headland {c.headland_width:.1f} m · {c.n_lanes} × {c.row_spacing:.1f} m\n"
                     f"wheelbase {v.L:.2f} m · Rmin {v.r_min:.1f} m\n"
                     f"{seg} segment{'s' if seg > 1 else ''} · {rec['t']:.0f} s", fontsize=7.5)
    for ax in axes[len(recs):]:
        ax.axis("off")
    fig.legend([Line2D([], [], color=c, lw=2.5) for c in MODOS.values()], MODOS_EN, loc="lower center", ncol=4,
               fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    guardar(fig, "rollout_galeria.pdf")


def escenarios() -> None:
    """Cuatro escenarios aleatorios de entrenamiento (viñedo y vehículo variados), antes de maniobrar."""
    from headland_rl.envs.geometry import goal_pose, start_pose
    from headland_rl.envs.params import CropParams, DomainRanges, VehicleParams
    from headland_rl.envs.randomization import sample_episode_params
    from headland_rl.viz import VehicleArtist, draw_scene

    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 4, figsize=(ANCHO, 2.6))
    for ax in axes:
        p = sample_episode_params("joint", rng, VehicleParams(), CropParams(), DomainRanges())
        g = goal_pose(p)
        draw_scene(ax, p, float(g[0]))
        VehicleArtist(ax, p.vehicle, zorder=4, alpha=0.9, ghost=True).update(*g, 0.0)
        VehicleArtist(ax, p.vehicle, zorder=6).update(*start_pose(p), 0.0)
        c, v = p.crop, p.vehicle
        ax.set_title(f"H = {c.headland_width:.1f} m · {c.n_lanes} × {c.row_spacing:.2f} m\n"
                     f"L = {v.L:.2f} m · δmax = {v.delta_max_deg:.0f}°\nRmin = {v.r_min:.1f} m", fontsize=7.5)
        ax.set_ylim(-3.0, c.headland_width + c.y_margin_top + 0.1)
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    guardar(fig, "escenarios_dr.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pasos()
    robustez()
    filtro()
    S = evolucion()
    regimenes()
    mejoras()
    galeria()
    escenarios()
    for (v, L), s in S.items():
        print(f"{v:18s} {L:4s} exito {s['ex']:.1f} ± {s['ex_sd']:.1f}  choques {s['ch']:.1f}")
    # Pasos A, B y C (figura fija, en inglés), con scripts/gallery_gif.py:
    #   --model runs/A2/seed_0/best_model.zip --config configs/train_A2.yaml --source nominal --k 1 --cols 1 --en
    #       --panel-w 2.6 --panel-h 3.4 --font 9 --out docs/overleaf/figuras/paso_A.pdf
    #   --model runs/B/seed_0/best_model.zip --config configs/train_B.yaml --source exam --en
    #       --panel-w 2.2 --panel-h 2.9 --font 8.5 --out docs/overleaf/figuras/galeria_B.pdf
    #   --model runs/C/seed_0/best_model.zip --config configs/train_C.yaml --source vehicles --tractors --en
    #       --panel-w 2.2 --panel-h 2.9 --font 8 --out docs/overleaf/figuras/galeria_C.pdf
