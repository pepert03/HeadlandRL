"""Animacion de las mejoras del experimento 10 desde F_pert: una columna por etapa y una fila por escenario.

Etapas: F_pert sola; rollout con 10 politicas; con 70; con el vehiculo identificado por el filtro; y con
maniobras de recuperacion (la mejor). Cada fila es un escenario del examen donde una etapa arregla lo que fallaba
en la anterior. El color de la trayectoria dice que hace el vehiculo: su propia politica, otra de la reserva,
parado o retrocediendo para volver a intentarlo.

  uv run python experiments/10_rollout/visualizar.py grabar --ids 0,41,133,43 --nivel 0.5
  uv run python experiments/10_rollout/visualizar.py dibujar --out docs/media/rollout_mejoras.gif
  uv run python experiments/10_rollout/visualizar.py galeria --ids 242,108,181,188,219,182,233,163,94       --out docs/media/rollout_galeria.gif   (solo el mejor modelo, escenarios muy distintos)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

R = "todos+E_pert_arma+E_pert_largo+E_pert_suave_ft+E_pert_suave2_ft+E_pert_margen+E"
FILTRO = f"maestros={R}:modelo=filtro:hipotesis=4:filtro=8:mu_pol=filtro"
ETAPAS = [("F_pert", None),
          ("+ imaginar\n10 políticas", "maestros=todos"),
          ("+ 70 políticas", f"maestros={R}"),
          ("+ vehículo\nidentificado", FILTRO),
          ("+ retroceder y\nreintentar", FILTRO + ":recup=1:maniobras=atras23")]
MODOS = {"propia": "#2b6cb0", "otra": "#7b3fa0", "parado": "#c53030", "retroceso": "#dd8a00"}
ALUMNO = "runs/F_pert/seed_0/student_best.pt"
CACHE = ROOT / "runs/rollout/visualizacion.pkl"


def grabar(ids: list[int], nivel: float) -> None:
    import torch

    torch.set_num_threads(1)
    import rollout
    from headland_rl.adaptation import load_student
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams

    esc = {s["id"]: s for s in json.load(open(ROOT / "data/eval/eval_set_v1.json"))["scenarios"]}
    env = build_env(load_config(str(ROOT / "configs/train_F_pert.yaml")), unmodeled_level=nivel)
    b = env.unwrapped
    out = {"nivel": nivel, "ids": ids, "etapas": [e for e, _ in ETAPAS], "rec": {}}
    for nombre, spec in ETAPAS:
        pol = load_student(ALUMNO, True) if spec is None else rollout.make_policy(env, f"{ALUMNO}:{spec}")
        for sid in ids:
            s = esc[sid]
            p = EpisodeParams(vehicle=VehicleParams(**s["params"]["vehicle"]), crop=CropParams(**s["params"]["crop"]))
            obs, _ = env.reset(seed=sid, options={"params": p, "start": s["start"]})
            st, modo = [b._state.copy()], ["propia"]
            done = False
            while not done:
                a = pol(obs)
                if spec is None:
                    m = "propia"
                else:
                    t, j = pol.choice
                    m = ("parado" if t == "parar" else
                         "retroceso" if t == "recc" and b._steps - pol.t_rec < pol.rec_sel[2] else
                         "propia" if (t == "pol" and j == 0) else "otra")
                obs, _, term, trunc, info = env.step(a)
                done = term or trunc
                st.append(b._state.copy())
                modo.append(m)
            res = "exito" if info["success"] and not info["collided"] else ("choque" if info["collided"] else "tiempo")
            out["rec"][(nombre, sid)] = {"state": np.array(st), "modo": modo, "res": res, "params": p,
                                         "goal": b.get_goal(), "regime": s["regime"]}
            print(f"{nombre.replace(chr(10), ' '):28s} id {sid}: {res} en {len(st) - 1} pasos", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(CACHE, "wb"))
    print(f"-> {CACHE}")


def dibujar(out_path: str, every: int, speed: float, dpi: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D

    from headland_rl.viz import VehicleArtist, draw_scene

    d = pickle.load(open(CACHE, "rb"))
    etapas, ids = d["etapas"], d["ids"]
    regimen = {"id": "dentro de distribución", "ood_geometry": "viñedo nuevo", "ood_dynamics": "vehículo nuevo",
               "ood_joint": "viñedo y vehículo nuevos", "feasibility_edge": "caso límite"}
    res_txt = {"exito": ("✔ completa", "#2f855a"), "choque": ("✖ choca", "#c53030"),
               "tiempo": ("⏸ se queda sin tiempo", "#975a16")}
    nr, nc = len(ids), len(etapas)
    fig, axes = plt.subplots(nr, nc, figsize=(2.75 * nc, 3.05 * nr + 0.9), facecolor="white")
    axes = np.atleast_2d(axes)
    paneles = []
    for r, sid in enumerate(ids):
        for c, et in enumerate(etapas):
            ax = axes[r, c]
            rec = d["rec"][(et, sid)]
            p, st, goal = rec["params"], rec["state"], rec["goal"]
            draw_scene(ax, p, float(goal[0]))
            VehicleArtist(ax, p.vehicle, zorder=4, alpha=0.9, ghost=True).update(*goal, 0.0)
            crop = p.crop
            y_top = min(max(st[:, 1].max(), goal[1]) + p.vehicle.L + p.vehicle.front_overhang + 0.6,
                        crop.headland_width + crop.y_margin_top + 0.15)
            ax.set_ylim(-3.2, y_top)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(et, fontsize=10, color="#222", fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"escenario {sid}\n{regimen.get(rec['regime'], rec['regime'])}", fontsize=8.5,
                              color="#333")
            lineas = {m: ax.plot([], [], color=col, lw=2.4, zorder=5, solid_capstyle="round")[0]
                      for m, col in MODOS.items()}
            car = VehicleArtist(ax, p.vehicle, zorder=6)
            txt = ax.text(0.5, 0.03, "", transform=ax.transAxes, ha="center", va="bottom", fontsize=9,
                          fontweight="bold", zorder=10,
                          bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
            modo = np.array(rec["modo"])
            xy = {m: np.where((modo == m)[:, None], st[:, :2], np.nan) for m in MODOS}
            for m in MODOS:  # unir los tramos consecutivos de modos distintos
                k = np.flatnonzero(modo[1:] == m) + 1
                xy[m][k - 1] = st[k - 1, :2]
            paneles.append((st, xy, lineas, car, txt, res_txt[rec["res"]]))
    fig.legend([Line2D([], [], color=c, lw=3) for c in MODOS.values()],
               ["su política", "otra política de la reserva", "parado", "retrocede para reintentar"],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"Del alumno F_pert a imaginar antes de actuar (examen, perturbaciones medias)",
                 fontsize=12, color="#222")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    n = max(len(pn[0]) for pn in paneles)
    frames = list(range(0, n, every)) + [n - 1] * 20

    def draw(i):
        arts = []
        for st, xy, lineas, car, txt, (t, col) in paneles:
            j = min(i, len(st) - 1)
            for m, ln in lineas.items():
                ln.set_data(xy[m][: j + 1, 0], xy[m][: j + 1, 1])
            arts += [*lineas.values(), *car.update(*st[j, :3], st[j, 4])]
            if j == len(st) - 1:
                txt.set_text(t)
                txt.set_color(col)
            arts.append(txt)
        return arts

    interval = 1000 * 0.1 * every / speed
    anim = FuncAnimation(fig, draw, frames=frames, interval=interval, blit=False)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer=PillowWriter(fps=max(1, round(1000 / interval))), dpi=dpi)
    draw(n - 1)
    fig.savefig(Path(out_path).with_suffix(".png"), dpi=dpi + 20)
    print(f"-> {out_path} y {Path(out_path).with_suffix('.png')}")


def galeria(ids: list[int], nivel: float, out_path: str, every: int, speed: float, dpi: int, cols: int = 3) -> None:
    """Graba y dibuja el mejor modelo en escenarios distintos (vinedo y vehiculo en el titulo de cada panel)."""
    import torch

    torch.set_num_threads(1)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D

    import rollout
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams
    from headland_rl.viz import VehicleArtist, draw_scene

    esc = {s["id"]: s for s in json.load(open(ROOT / "data/eval/eval_set_v1.json"))["scenarios"]}
    env = build_env(load_config(str(ROOT / "configs/train_F_pert.yaml")), unmodeled_level=nivel)
    b = env.unwrapped
    pol = rollout.make_policy(env, f"{ALUMNO}:{ETAPAS[-1][1]}")
    recs = []
    for sid in ids:
        s = esc[sid]
        p = EpisodeParams(vehicle=VehicleParams(**s["params"]["vehicle"]), crop=CropParams(**s["params"]["crop"]))
        obs, _ = env.reset(seed=sid, options={"params": p, "start": s["start"]})
        st, modo, done = [b._state.copy()], ["propia"], False
        while not done:
            a = pol(obs)
            t, j = pol.choice
            modo.append("parado" if t == "parar" else
                        "retroceso" if t == "recc" and b._steps - pol.t_rec < pol.rec_sel[2] else
                        "propia" if (t == "pol" and j == 0) else "otra")
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            st.append(b._state.copy())
        st = np.array(st)
        tramos = int(np.sum(np.diff(np.sign(np.where(np.abs(st[:, 3]) > 0.05, st[:, 3], 0))[np.abs(st[:, 3]) > 0.05]) != 0)) + 1
        recs.append({"state": st, "modo": modo, "params": p, "goal": b.get_goal(), "tramos": tramos,
                     "ok": bool(info["success"] and not info["collided"]), "t": len(st) * b.dt, "id": sid})
        print(f"id {sid}: {'exito' if recs[-1]['ok'] else 'fallo'} en {len(st) - 1} pasos", flush=True)
    # grabacion guardada para las figuras fijas de la memoria (scripts/overleaf_figuras.py)
    pickle.dump({"nivel": nivel, "ids": ids, "recs": recs}, open(CACHE.parent / "galeria.pkl", "wb"))
    rows = int(np.ceil(len(recs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 4.3 * rows + 0.6), facecolor="white")
    axes = np.atleast_1d(axes).ravel()
    pan = []
    for ax, rec in zip(axes, recs):
        p, st, goal = rec["params"], rec["state"], rec["goal"]
        draw_scene(ax, p, float(goal[0]))
        VehicleArtist(ax, p.vehicle, zorder=4, alpha=0.9, ghost=True).update(*goal, 0.0)
        c, v = p.crop, p.vehicle
        y_top = min(st[:, 1].max() + v.L + v.front_overhang + 0.6, c.headland_width + c.y_margin_top + 0.15)
        ax.set_ylim(-3.0, y_top)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"cabecera {c.headland_width:.1f} m · salta {c.n_lanes} × {c.row_spacing:.1f} m\n"
                     f"batalla {v.L:.2f} m · giro máx. {v.delta_max_deg:.0f}° · radio mín. {v.r_min:.1f} m\n"
                     f"{rec['tramos']} tramo{'s' if rec['tramos'] > 1 else ''} · {rec['t']:.0f} s",
                     fontsize=8.5, color="#333")
        modo = np.array(rec["modo"])
        xy = {m: np.where((modo == m)[:, None], st[:, :2], np.nan) for m in MODOS}
        for m in MODOS:
            k = np.flatnonzero(modo[1:] == m) + 1
            xy[m][k - 1] = st[k - 1, :2]
        lineas = {m: ax.plot([], [], color=col, lw=2.4, zorder=5, solid_capstyle="round")[0] for m, col in MODOS.items()}
        pan.append((st, xy, lineas, VehicleArtist(ax, v.vehicle if hasattr(v, "vehicle") else v, zorder=6)))
    for ax in axes[len(recs):]:
        ax.axis("off")
    fig.legend([Line2D([], [], color=c, lw=3) for c in MODOS.values()],
               ["su política", "otra política de la reserva", "parado", "retrocede para reintentar"],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("El mejor modelo en viñedos y vehículos distintos (examen, perturbaciones medias)", fontsize=12,
                 color="#222")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    n = max(len(x[0]) for x in pan)
    frames = list(range(0, n, every)) + [n - 1] * 20

    def draw(i):
        arts = []
        for st, xy, lineas, car in pan:
            j = min(i, len(st) - 1)
            for m, ln in lineas.items():
                ln.set_data(xy[m][: j + 1, 0], xy[m][: j + 1, 1])
            arts += [*lineas.values(), *car.update(*st[j, :3], st[j, 4])]
        return arts

    interval = 1000 * 0.1 * every / speed
    FuncAnimation(fig, draw, frames=frames, interval=interval, blit=False).save(
        out_path, writer=PillowWriter(fps=max(1, round(1000 / interval))), dpi=dpi)
    draw(n - 1)
    fig.savefig(Path(out_path).with_suffix(".png"), dpi=dpi + 20)
    print(f"-> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("accion", choices=["grabar", "dibujar", "galeria"])
    ap.add_argument("--ids", default="0,41,133,43")
    ap.add_argument("--nivel", type=float, default=0.5)
    ap.add_argument("--out", default="docs/media/rollout_mejoras.gif")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--dpi", type=int, default=70)
    a = ap.parse_args()
    if a.accion == "grabar":
        grabar([int(x) for x in a.ids.split(",")], a.nivel)
    elif a.accion == "galeria":
        galeria([int(x) for x in a.ids.split(",")], a.nivel, a.out, a.every, a.speed, a.dpi)
    else:
        dibujar(a.out, a.every, a.speed, a.dpi)
