"""Recogida de datos para destilar el planificador en una sola red (experimento 12).

El planificador del experimento 10 (70 politicas + filtro + recuperacion) hace de experto. En cada paso se
guarda lo que ve una politica de la reserva, [observacion base (12), geometria del mapa (3), vehiculo que estima
el filtro (4)], y la accion que el experto enviaria. Quien conduce puede ser:
  - el experto (iteracion 0: clonacion de comportamiento), o
  - el alumno ya entrenado, con el experto "en la sombra" (DAgger): el experto sigue planificando desde donde
    este el vehiculo y dice que haria, pero la accion que se ejecuta es la del alumno. Asi el alumno aprende a
    corregir sus propios desvios, que conduciendo solo el experto nunca apareceria.

Solo se usan escenarios de la biblioteca de ENTRENAMIENTO, y de ella se apartan los 400 del conjunto de
calibracion (data/eval/selector_lib_v1.json), que sirven para validar al alumno. La dinamica no modelada de cada
episodio se sortea entre los niveles dados.

  uv run python experiments/12_destilado/recoger.py --episodios 600 --workers 12 --out runs/destilado/piloto/datos/iter_0.npz
  uv run python experiments/12_destilado/recoger.py --episodios 600 --workers 12 --alumno runs/destilado/piloto/iter_0/best_model.zip \
      --semilla 1 --out runs/destilado/piloto/datos/iter_1.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

import numpy as np  # noqa: E402

RESERVA = "todos+E_pert_arma+E_pert_largo+E_pert_suave_ft+E_pert_suave2_ft+E_pert_margen+E"
# el mejor modelo del experimento 10 (quinta ronda, `recup_atras`)
SPEC = f"maestros={RESERVA}:modelo=filtro:hipotesis=4:filtro=8:mu_pol=filtro:recup=1:maniobras=atras23"

_W: dict = {}


def indices_de_entrenamiento(biblioteca: str, apartados: str) -> np.ndarray:
    """Escenarios de la biblioteca que no estan en el conjunto de calibracion."""
    from headland_rl.envs.library import ScenarioLibrary

    lib = ScenarioLibrary(biblioteca)

    def clave(s: dict) -> tuple:
        return tuple(round(float(v), 6) for v in s["start"]) + (round(float(s["params"]["crop"]["headland_width"]), 6),
                                                                round(float(s["params"]["vehicle"]["L"]), 6))

    fuera = {clave(s) for s in json.load(open(apartados, encoding="utf-8"))["scenarios"]}
    return np.array([i for i in range(len(lib)) if clave(lib._scen[i]) not in fuera], dtype=int)


def _init(args) -> None:
    import torch

    torch.set_num_threads(1)
    import rollout
    from headland_rl.config import build_env, load_config

    env = build_env(load_config(args.config))
    _W["env"] = env
    _W["exp"] = rollout.make_policy(env, f"{args.student}:{args.spec}")
    _W["alumno"] = None
    if args.alumno and args.alumno.endswith(".pt"):  # red con memoria (memoria.py)
        sys.path.insert(0, str(HERE))
        import memoria

        red = memoria.cargar(args.alumno)
        _W["alumno"] = lambda x, obs: red.actuar(x, memoria.historial_de_obs(obs, red.hist))
    elif args.alumno:
        from stable_baselines3 import PPO

        ppo = PPO.load(args.alumno, device="cpu")
        _W["alumno"] = lambda x, obs: ppo.predict(x[None], deterministic=True)[0][0]


def _episodio(tarea: tuple) -> dict:
    """Un episodio: (numero, escenario de la biblioteca, semilla, nivel de dinamica no modelada, conduce el alumno)."""
    from headland_rl.adaptation import BASE_DIM
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled

    ep, idx, seed, nivel, conduce = tarea
    env, exp, alumno = _W["env"], _W["exp"], _W["alumno"]
    un = sample_unmodeled(np.random.default_rng(seed), nivel) if nivel > 0 else UnmodeledDynamics()
    obs, _ = env.reset(seed=seed, options={"scenario": int(idx), "unmodeled": un})
    X, Y, A, M, done, info = [], [], [], [], False, {}
    modos = {"pol": 0, "cont": 0, "parar": 1, "recc": 2}
    while not done:
        a_exp = np.clip(np.asarray(exp(obs), np.float32).reshape(-1), -1.0, 1.0)
        x = np.concatenate([np.asarray(obs, np.float32)[:BASE_DIM], exp._mu(obs)]).astype(np.float32)
        X.append(x)
        Y.append(a_exp)
        M.append(modos[exp.choice[0]])  # lo que esta haciendo el planificador (objetivo auxiliar de la red con memoria)
        if conduce:
            a = np.clip(np.asarray(alumno(x, obs), np.float32).reshape(-1), -1.0, 1.0)
            exp.ejecutada(a)  # el retardo imaginado y el filtro deben usar la accion que se ejecuta
        else:
            a = a_exp
        A.append(a)  # la orden ejecutada: con ella y la observacion se reconstruye el historial que ve la red
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    return {"ep": ep, "idx": int(idx), "nivel": float(nivel), "alumno": bool(conduce),
            "ok": bool(info["success"] and not info["collided"]), "choque": bool(info["collided"]),
            "X": np.array(X), "Y": np.array(Y), "A": np.array(A), "modo": np.array(M, dtype=np.int8)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_F_pert.yaml")
    ap.add_argument("--student", default="runs/F_pert/seed_0/student_best.pt", help="alumno F_pert del experto")
    ap.add_argument("--spec", default=SPEC, help="planificador experto (formato de experiments/10_rollout)")
    ap.add_argument("--alumno", default=None,
                    help="red destilada que conduce (.zip sin memoria, .pt con memoria); sin ella conduce el experto")
    ap.add_argument("--frac-experto", type=float, default=0.0,
                    help="con --alumno, fraccion de episodios que aun asi conduce el experto")
    ap.add_argument("--biblioteca", default="data/libraries/joint_v1.npz")
    ap.add_argument("--apartados", default="data/eval/selector_lib_v1.json")
    ap.add_argument("--episodios", type=int, default=600)
    ap.add_argument("--niveles", default="0,0.5,1", help="niveles de dinamica no modelada que se sortean")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.semilla)
    pool = indices_de_entrenamiento(args.biblioteca, args.apartados)
    niveles = [float(x) for x in args.niveles.split(",")]
    idx = rng.choice(pool, size=args.episodios, replace=args.episodios > len(pool))
    tareas = [(k, int(i), int(1_000_000 * (args.semilla + 1) + k), float(rng.choice(niveles)),
               bool(args.alumno) and rng.random() >= args.frac_experto) for k, i in enumerate(idx)]
    print(f"{len(pool)} escenarios de entrenamiento disponibles; {len(tareas)} episodios, "
          f"conduce {'el alumno ' + args.alumno if args.alumno else 'el experto'}", flush=True)

    import multiprocessing as mp

    t0, res = time.time(), []
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args,)) as pool_:
        for k, r in enumerate(pool_.imap_unordered(_episodio, tareas), start=1):
            res.append(r)
            if k % 50 == 0 or k == len(tareas):
                ok = np.mean([x["ok"] for x in res])
                print(f"  {k}/{len(tareas)} episodios, exito {ok:.1%}, {sum(len(x['X']) for x in res)} pasos, "
                      f"{time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: r["ep"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lens = np.array([len(r["X"]) for r in res])
    np.savez_compressed(
        out, X=np.concatenate([r["X"] for r in res]), Y=np.concatenate([r["Y"] for r in res]), lens=lens,
        A=np.concatenate([r["A"] for r in res]), modo=np.concatenate([r["modo"] for r in res]),
        idx=np.array([r["idx"] for r in res]), nivel=np.array([r["nivel"] for r in res]),
        alumno=np.array([r["alumno"] for r in res]), ok=np.array([r["ok"] for r in res]),
        choque=np.array([r["choque"] for r in res]),
        meta=np.array(json.dumps({"spec": args.spec, "student": args.student, "alumno": args.alumno,
                                  "semilla": args.semilla, "niveles": niveles})))
    por = {str(n): float(np.mean([r["ok"] for r in res if r["nivel"] == n])) for n in niveles}
    print(f"-> {out}: {lens.sum()} pasos; exito por nivel {por}; choques {np.mean([r['choque'] for r in res]):.1%} "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
