"""Reajuste del codificador F-JEPA sin etiquetas (test-time adaptation).

1. Con una perturbacion fija (el "vehiculo real"), el alumno conduce N episodios
   de entrenamiento y se guardan SOLO sus filas (obs base, accion): nada de mu.
2. Se reajustan las ultimas capas del codificador con la perdida JEPA
   (prediccion latente condicionada a acciones contra un objetivo EMA), con un
   ancla L2 a los pesos originales. La cabeza que estima mu no se toca.
3. Se compara el exito en el examen (misma perturbacion) antes y despues.

  uv run python experiments/01_adaptacion_sin_etiquetas/adaptar_sin_etiquetas.py \
      --student runs/F_jepa/seed_0/student_best.pt --config configs/train_F_jepa.yaml \
      --perturbation slip_long=0.25 understeer=0.2 --episodes 40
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

from comun import ROOT, build_env, load_config, run, scenarios, wilson  # noqa: E402
from headland_rl.adaptation import (  # noqa: E402
    BASE_DIM, ema_update, jepa_loss, load_student, save_student, target_encoder,
)
from headland_rl.envs.unmodeled import UnmodeledDynamics  # noqa: E402
from train_F import Dataset  # noqa: E402


def parse_perturbation(items: list[str]) -> UnmodeledDynamics:
    kw = {}
    for it in items:
        k, v = it.split("=")
        kw[k] = int(v) if k == "delay_steps" else float(v)
    return UnmodeledDynamics(**kw)


def drive(env, policy, n_episodes: int, un: UnmodeledDynamics, seed: int, data: Dataset) -> float:
    """Episodios de la biblioteca de entrenamiento conducidos por el alumno; sin etiquetas."""
    ok = 0
    for e in range(n_episodes):
        obs, _ = env.reset(seed=seed + e, options={"unmodeled": un})
        rows, done = [], False
        while not done:
            a = policy(obs)
            rows.append(np.concatenate([obs[:BASE_DIM], np.clip(a, -1, 1)]).astype(np.float32))
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        ok += int(info["success"] and not info["collided"])
        # mu no se usa: se guardan ceros para reutilizar Dataset
        data.add_episode(np.array(rows), np.zeros((len(rows), 7), np.float32))
    data.flush()
    return ok / max(n_episodes, 1)


def exam(env, policy, un, regimes, limit=None) -> tuple[float, int]:
    res = [run(env, policy, s, {"unmodeled": un}) for s in scenarios(regimes)[:limit]]
    return float(np.mean([r["success"] for r in res])), len(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", default="configs/train_F_jepa.yaml")
    ap.add_argument("--perturbation", nargs="+", default=["slip_long=0.25", "understeer=0.2"])
    ap.add_argument("--episodes", type=int, default=40, help="episodios sin etiquetas para adaptar")
    ap.add_argument("--rounds", type=int, default=3, help="rondas conducir -> reajustar")
    ap.add_argument("--grad-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--anchor", type=float, default=1.0, help="peso del ancla L2 a los pesos originales")
    ap.add_argument("--layers", choices=["fc", "all"], default="fc", help="capas del codificador que se adaptan")
    ap.add_argument("--regimes", nargs="+", default=["id"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="escenarios del examen como mucho (pruebas)")
    ap.add_argument("--out", default=str(HERE / "resultados"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    un = parse_perturbation(args.perturbation)
    cfg = load_config(str(ROOT / args.config))
    env = build_env(cfg, seed=args.seed)
    policy = load_student(args.student)
    student = policy.student
    H, K = policy.length, student.jepa_horizon

    before, n = exam(env, policy, un, args.regimes, args.limit)
    print(f"[TTA] perturbacion {un.as_dict()}\n[TTA] antes: exito {before:.2%} (n={n})", flush=True)

    ref = {k: v.detach().clone() for k, v in student.encoder.state_dict().items()}
    tgt = target_encoder(student)
    params = (student.encoder.fc.parameters() if args.layers == "fc" else student.encoder.parameters())
    params = list(params) + list(student.predictor.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    data = Dataset(H, K, 500_000)
    history = []
    for rnd in range(args.rounds):
        policy.student.eval()
        drive_ok = drive(env, policy, args.episodes, un, args.seed * 10_000 + rnd * 1000, data)
        student.train()
        losses = []
        for _ in range(args.grad_steps):
            b = data.batch(rng, 256, jepa=True)
            z = student.encoder(b["hist"])
            jl, parts = jepa_loss(student, tgt, z, b["actions"], b["future"])
            anchor = sum(((p - ref[k]) ** 2).sum() for k, p in student.encoder.named_parameters())
            loss = jl + args.anchor * anchor
            opt.zero_grad()
            loss.backward()
            opt.step()
            ema_update(tgt, student.encoder, 0.99)
            losses.append(parts["jepa_pred"])
        student.eval()
        after, _ = exam(env, policy, un, args.regimes, args.limit)
        history.append({"round": rnd, "drive_success": drive_ok, "jepa_pred": float(np.mean(losses)),
                        "exam_success": after})
        print(f"[TTA] ronda {rnd}: conduciendo {drive_ok:.2%} | jepa {np.mean(losses):.4f} | "
              f"examen {after:.2%}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_".join(args.perturbation).replace("=", "")
    lo, hi = wilson(round(before * n), n)
    (out / f"tta_{tag}.json").write_text(json.dumps({
        "student": args.student, "perturbation": un.as_dict(), "before": before, "before_ci95": [lo, hi],
        "rounds": history, "args": vars(args)}, indent=1))
    save_student(out / f"student_tta_{tag}.pt", student,
                 {**torch.load(args.student, weights_only=False)["meta"], "tta": un.as_dict()})
    print(f"-> {out}")


if __name__ == "__main__":
    main()
