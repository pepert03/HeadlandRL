"""Reajuste sin etiquetas con JEPA v2 (cuello de botella fisico).

Igual que el experimento 01, pero con el alumno JEPA v2 (jepa_mode: bottleneck):
  - el predictor solo ve la estimacion del vehiculo (no el latente del historial), la
    observacion actual y las acciones, y predice el latente de las 8 filas SIGUIENTES;
  - durante el reajuste el predictor y el codificador objetivo quedan CONGELADOS (en el
    experimento 01 se reajustaba tambien el predictor, que podia absorber el cambio sin
    tocar la estimacion); solo se reajusta el codificador del historial, con un ancla L2;
  - ademas del exito se mide el error de la estimacion del vehiculo (en simulacion se conoce
    la verdad), que es lo que el reajuste deberia corregir.

Los episodios de reajuste salen de la biblioteca de entrenamiento (no del examen) y no
guardan etiquetas: solo la geometria del mapa, que el vehiculo real tambien tendria.

  uv run python experiments/08_jepa_cuello_botella/adaptar.py \\
      --student runs/F_pert_jepa2/seed_0/student_best.pt --config configs/train_F_pert_jepa2.yaml \\
      --perturbation slip_long=0.25 understeer=0.2
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from comun import ROOT, build_env, load_config, scenario_params, scenarios  # noqa: E402
from headland_rl.adaptation import (  # noqa: E402
    BASE_DIM, GEOM, jepa_loss_bottleneck, load_student, save_student,
)
from headland_rl.envs.unmodeled import UnmodeledDynamics  # noqa: E402
from train_F import Dataset  # noqa: E402

VEH = slice(3, 7)  # L, delta_max, tau_v, tau_delta (normalizados)
UNM = slice(7, 14)  # dinamica no modelada (solo con profesor E_full)


def parse_perturbation(items: list[str]) -> UnmodeledDynamics:
    kw = {}
    for it in items:
        k, v = it.split("=")
        kw[k] = int(v) if k == "delay_steps" else float(v)
    return UnmodeledDynamics(**kw)


def drive(env, policy, n_episodes: int, un, seed: int, data: Dataset) -> float:
    """Episodios de la biblioteca conducidos por el alumno; solo se guarda la geometria."""
    ok = 0
    for e in range(n_episodes):
        obs, _ = env.reset(seed=seed + e, options={"unmodeled": un})
        rows, mus, done = [], [], False
        while not done:
            a = policy(obs)
            rows.append(np.concatenate([obs[:BASE_DIM], np.clip(a, -1, 1)]).astype(np.float32))
            m = np.zeros(policy.priv_dim, np.float32)
            m[GEOM] = obs[BASE_DIM:BASE_DIM + GEOM.stop]  # geometria del mapa; el resto, nada
            mus.append(m)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        ok += int(info["success"] and not info["collided"])
        data.add_episode(np.array(rows), np.array(mus))
    data.flush()
    return ok / max(n_episodes, 1)


def exam(env, policy, un, regimes, limit=None) -> dict:
    """Exito en el examen y error medio de la estimacion (vehiculo y no modelada)."""
    succ, e_veh, e_unm = [], [], []
    for s in scenarios(regimes)[:limit]:
        obs, _ = env.reset(seed=s["id"], options={"params": scenario_params(s), "start": s["start"],
                                                    "unmodeled": un})
        done = False
        while not done:
            est = policy.estimate(obs[None])[0]
            true = obs[BASE_DIM:BASE_DIM + policy.priv_dim]
            e_veh.append(np.abs(est[VEH] - true[VEH]).mean())
            if policy.priv_dim > UNM.start:
                e_unm.append(np.abs(est[UNM] - true[UNM]).mean())
            obs, _, term, trunc, info = env.step(policy.act_with(obs[None, :BASE_DIM], est[None])[0])
            done = term or trunc
        succ.append(int(info["success"] and not info["collided"]))
    return {"success": float(np.mean(succ)), "n": len(succ), "err_vehicle": float(np.mean(e_veh)),
            "err_unmodeled": float(np.mean(e_unm)) if e_unm else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--perturbation", nargs="+", default=["slip_long=0.25", "understeer=0.2"])
    ap.add_argument("--episodes", type=int, default=40, help="episodios sin etiquetas por ronda")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--grad-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--anchor", type=float, default=1.0, help="peso del ancla L2 a los pesos originales")
    ap.add_argument("--regimes", nargs="+", default=["id", "ood_dynamics"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="escenarios del examen como mucho (pruebas)")
    ap.add_argument("--out", default=str(HERE / "resultados"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    un = parse_perturbation(args.perturbation)
    env = build_env(load_config(str(ROOT / args.config)), seed=args.seed, unmodeled_level=0.0)
    policy = load_student(args.student, True)
    student = policy.student
    assert student.jepa_mode == "bottleneck", "este reajuste es para alumnos JEPA v2"
    H, K = policy.length, student.jepa_horizon

    before = exam(env, policy, un, args.regimes, args.limit)
    print(f"[TTA2] perturbacion {un.as_dict()}\n[TTA2] antes: {before}", flush=True)

    ref = {k: v.detach().clone() for k, v in student.encoder.state_dict().items()}
    tgt = copy.deepcopy(student.encoder).eval()  # objetivo fijo: la medida del futuro no se mueve
    for p in list(tgt.parameters()) + list(student.predictor.parameters()) + list(student.head.parameters()):
        p.requires_grad_(False)
    opt = torch.optim.Adam(student.encoder.parameters(), lr=args.lr)
    geo_mask = torch.zeros(policy.priv_dim, dtype=torch.bool)
    geo_mask[GEOM] = True
    data = Dataset(H, K, 500_000, policy.priv_dim)
    history = []
    for rnd in range(args.rounds):
        student.eval()
        drive_ok = drive(env, policy, args.episodes, un, args.seed * 10_000 + rnd * 1000, data)
        student.train()
        losses = []
        for _ in range(args.grad_steps):
            b = data.batch(rng, 256, jepa=True, jepa_mode="bottleneck")
            z, est = student(b["hist"])
            est_in = torch.where(geo_mask, b["mu"], est)  # geometria del mapa
            jl, parts = jepa_loss_bottleneck(student, tgt, z, est_in, b, mu_true=None)
            anchor = sum(((p - ref[k]) ** 2).sum() for k, p in student.encoder.named_parameters())
            loss = jl + args.anchor * anchor
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(parts["jepa_pred"])
        student.eval()
        after = exam(env, policy, un, args.regimes, args.limit)
        history.append({"round": rnd, "drive_success": drive_ok, "jepa_pred": float(np.mean(losses)), **after})
        print(f"[TTA2] ronda {rnd}: conduciendo {drive_ok:.2%} | jepa {np.mean(losses):.4f} | {after}",
              flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_".join(args.perturbation).replace("=", "")
    (out / f"tta2_{tag}.json").write_text(json.dumps({
        "student": args.student, "perturbation": un.as_dict(), "before": before,
        "rounds": history, "args": vars(args)}, indent=1))
    save_student(out / f"student_tta2_{tag}.pt", student,
                 {**torch.load(args.student, weights_only=False)["meta"], "tta": un.as_dict()})
    print(f"-> {out}")


if __name__ == "__main__":
    main()
