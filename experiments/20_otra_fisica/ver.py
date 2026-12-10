"""Ver una maniobra en MuJoCo (experimento 20): ventana interactiva o GIF.

  uv run python experiments/20_otra_fisica/ver.py                       # ventana; se repite hasta cerrarla
  uv run python experiments/20_otra_fisica/ver.py --gif runs/fisica20/maniobra.gif
  uv run python experiments/20_otra_fisica/ver.py --id 12 --terreno 1 --modelo octava

Por defecto conduce una politica sola (el alumno F_pert). Con --modelo octava conduce el mejor modelo, que tarda
unas decimas en cada decision: la ventana va algo mas lenta que el tiempo real.
En la ventana: arrastrar con el raton gira la camara, la rueda acerca, espacio pausa.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

from headland_rl.config import build_env, load_config  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402

ALUMNO = "runs/F_pert/seed_0/student_best.pt"


def escena(p: EpisodeParams, goal: np.ndarray) -> str:
    """El vinedo como geometria solo visual: filas, limites de la parcela y la entrada de la calle de destino."""
    c = p.crop
    s, x_goal, tb = c.row_spacing, c.n_lanes * c.row_spacing, np.tan(np.radians(getattr(c, "end_angle_deg", 0.0)))
    g = []
    k = int(np.floor(-c.x_margin / s)) - 1
    while (k + 0.5) * s < x_goal + c.x_margin + s:
        xc = (k + 0.5) * s
        y1 = xc * tb  # donde acaba la fila
        g.append(f'<geom type="box" size="{c.row_width / 2} {c.crop_depth / 2} 0.75" pos="{xc} {y1 - c.crop_depth / 2} 0.75" '
                 f'contype="0" conaffinity="0" rgba="0.2 0.5 0.2 1"/>')
        k += 1
    top, x0, x1 = c.headland_width + c.y_margin_top, -c.x_margin, x_goal + c.x_margin
    borde = 'contype="0" conaffinity="0" rgba="0.85 0.2 0.2 0.6"'
    g.append(f'<geom type="box" size="{(x1 - x0) / 2} 0.05 0.15" pos="{(x0 + x1) / 2} {top} 0.15" {borde}/>')
    for x in (x0, x1):
        g.append(f'<geom type="box" size="0.05 {(top + c.crop_depth) / 2} 0.15" pos="{x} {(top - c.crop_depth) / 2} 0.15" {borde}/>')
    g.append(f'<geom type="cylinder" size="0.3 0.01" pos="{goal[0]} {goal[1]} 0.01" contype="0" conaffinity="0" '
             f'rgba="1 0.85 0.1 1"/>')
    g.append(f'<geom type="box" size="0.04 0.6 0.01" pos="{goal[0]} {goal[1] - 0.6} 0.012" contype="0" conaffinity="0" '
             f'rgba="1 0.85 0.1 1"/>')
    return "\n".join(g)


def politica(env, modelo: str):
    if modelo == "fpert":
        from headland_rl.adaptation import load_student

        return load_student(str(ROOT / ALUMNO), True)
    import glob

    import rollout

    assert modelo == "octava", modelo
    extra = "+".join(sorted(glob.glob("runs/E_pert_obl/seed_*/best_model.zip"))).replace("\\", "/")
    return rollout.make_policy(env, f"{ALUMNO}:maestros=todos+E_pert_arma+E_pert_largo+E_pert_suave_ft+E_pert_suave2_ft+"
                                    "E_pert_margen+E:modelo=filtro:hipotesis=4:filtro=8:mu_pol=filtro:recup=1:"
                                    "maniobras=atras23:perezoso=0.05:tramos=5:w_cambio=0.03:inicio=1:residuo=1:"
                                    f"extra={extra}")


def camara(cam, p: EpisodeParams) -> None:
    c = p.crop
    cam.lookat[:] = (c.n_lanes * c.row_spacing / 2, c.headland_width / 2 - 0.5, 0.0)
    cam.distance = 1.7 * max(c.headland_width + 5.0, c.n_lanes * c.row_spacing + 2 * c.x_margin)
    cam.azimuth, cam.elevation = 90.0, -55.0


def main() -> None:
    import os

    import mujoco

    ap = argparse.ArgumentParser()
    ap.add_argument("--examen", default="data/eval/dev_set_v2.json")
    ap.add_argument("--id", type=int, default=None, help="escenario (por defecto, el primero posible)")
    ap.add_argument("--terreno", type=float, default=1.0)
    ap.add_argument("--modelo", default="fpert", choices=["fpert", "octava"])
    ap.add_argument("--gif", help="guarda la maniobra en un GIF en lugar de abrir la ventana")
    ap.add_argument("--veces", type=int, default=0, help="repeticiones en la ventana (0 = hasta cerrarla)")
    args = ap.parse_args()
    os.chdir(ROOT)
    esc = json.load(open(args.examen, encoding="utf-8"))["scenarios"]
    scen = next(s for s in esc if (s["id"] == args.id if args.id is not None else s["feasible"]))
    p = EpisodeParams(vehicle=VehicleParams(**scen["params"]["vehicle"]), crop=CropParams(**scen["params"]["crop"]))
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.5, fisica="mujoco",
                    terreno_level=args.terreno)
    b = env.unwrapped
    pol = politica(env, args.modelo)

    def reiniciar():
        from headland_rl.envs.geometry import goal_pose

        obs, info = env.reset(seed=scen["id"], options={"params": p, "start": scen["start"],
                                                         "mirror": bool(scen.get("mirror", False)),
                                                         "escena_mujoco": escena(p, goal_pose(p))})
        return obs, info

    obs, info = reiniciar()
    t = info["terreno"]
    print(f"escenario {scen['id']} ({scen['regime']}), {p.crop.n_lanes} calle(s), cabecera de {p.crop.headland_width:.1f} m; "
          f"terreno: agarre {t['mu']:.2f}, pendiente {t['pendiente_deg']:.1f} grados", flush=True)

    if args.gif:
        from PIL import Image

        ren = mujoco.Renderer(b._fisica.m, 480, 720)
        cam = mujoco.MjvCamera()
        camara(cam, p)
        cuadros, done = [], False
        while not done:
            ren.update_scene(b._fisica.d, cam)
            if b._steps % 2 == 0:
                cuadros.append(Image.fromarray(ren.render()))
            obs, _, term, trunc, info = env.step(pol(obs))
            done = term or trunc
        ren.update_scene(b._fisica.d, cam)
        cuadros += [Image.fromarray(ren.render())] * 10
        out = Path(args.gif)
        out.parent.mkdir(parents=True, exist_ok=True)
        cuadros[0].save(out, save_all=True, append_images=cuadros[1:], duration=100, loop=0, optimize=True)
        fin = "completada" if info["success"] and not info["collided"] else ("choque" if info["collided"] else "sin terminar")
        print(f"{fin} en {info['steps'] * b.dt:.1f} s -> {out}")
        return

    import mujoco.viewer

    n = 0
    while args.veces == 0 or n < args.veces:
        with mujoco.viewer.launch_passive(b._fisica.m, b._fisica.d) as v:
            camara(v.cam, p)
            done = False
            while v.is_running() and not done:
                t0 = time.perf_counter()
                obs, _, term, trunc, info = env.step(pol(obs))
                done = term or trunc
                v.sync()
                time.sleep(max(b.dt - (time.perf_counter() - t0), 0.0))
            fin = "completada" if info["success"] and not info["collided"] else ("choque" if info["collided"] else "sin terminar")
            print(f"{fin} en {info['steps'] * b.dt:.1f} s", flush=True)
            t_fin = time.perf_counter()
            while v.is_running() and time.perf_counter() - t_fin < 3.0:
                v.sync()
                time.sleep(0.05)
            if not v.is_running():
                return
        n += 1
        obs, info = reiniciar()  # modelo nuevo: la ventana se vuelve a abrir con el


if __name__ == "__main__":
    main()
