"""Preentrena codificador + predictor del alumno con JEPA, sin etiquetas, con
filas reales (convertir_registros.py) mezcladas con filas simuladas.

Las filas simuladas se generan conduciendo el profesor E (si se da) o una
politica aleatoria suavizada en la biblioteca conjunta. `--real-frac` fija la
proporcion de filas reales en cada lote.

  uv run python experiments/05_preentrenamiento_real/preentrenar_jepa.py \
      --real experiments/05_preentrenamiento_real/real.npz --sim-steps 500000 \
      --teacher runs/E/seed_0/best_model.zip --out experiments/05_preentrenamiento_real/encoder.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from comun import ROOT, build_env, load_config  # noqa: E402
from headland_rl.adaptation import (  # noqa: E402
    BASE_DIM, PRIV_DIM, Student, ema_update, jepa_loss, target_encoder,
)
from train_F import Dataset  # noqa: E402


def sim_rows(cfg: dict, steps: int, teacher: str | None, seed: int, data: Dataset) -> None:
    env = build_env(cfg, seed=seed)
    model = None
    if teacher:
        from stable_baselines3 import PPO

        model = PPO.load(teacher, device="cpu")
    rng = np.random.default_rng(seed)
    n = 0
    while n < steps:
        obs, _ = env.reset()
        rows, done, a_prev = [], False, np.zeros(2)
        while not done:
            if model is not None:
                a = model.predict(obs[:BASE_DIM + PRIV_DIM], deterministic=True)[0]
                a = np.clip(a + rng.normal(0, 0.1, 2), -1, 1)
            else:  # aleatoria suavizada: cubre el espacio de ordenes
                a = np.clip(0.9 * a_prev + rng.normal(0, 0.3, 2), -1, 1)
            a_prev = a
            rows.append(np.concatenate([obs[:BASE_DIM], a]).astype(np.float32))
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
        data.add_episode(np.array(rows), np.zeros((len(rows), PRIV_DIM), np.float32))
        n += len(rows)
    data.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=None, help="npz de convertir_registros.py (opcional)")
    ap.add_argument("--config", default="configs/train_F_jepa.yaml")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--sim-steps", type=int, default=500_000)
    ap.add_argument("--real-frac", type=float, default=0.5)
    ap.add_argument("--grad-steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout", type=float, default=0.1, help="fraccion de tramos reales reservados")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "encoder.pt"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cfg = load_config(str(ROOT / args.config))
    H, K = int(cfg["history_len"]), int(cfg["adaptation"].get("jepa_horizon", 8))
    student = Student(H, int(cfg["adaptation"].get("latent", 32)), K)
    tgt = target_encoder(student)
    opt = torch.optim.Adam(list(student.encoder.parameters()) + list(student.predictor.parameters()), lr=args.lr)

    sim = Dataset(H, K, 5_000_000)
    sim_rows(cfg, args.sim_steps, args.teacher, args.seed, sim)
    real, real_val = None, None
    if args.real:
        d = np.load(args.real)
        bounds = np.r_[0, np.cumsum(d["lengths"])]
        order = rng.permutation(len(d["lengths"]))
        n_val = int(len(order) * args.holdout)
        real, real_val = Dataset(H, K, 5_000_000), Dataset(H, K, 5_000_000)
        for j, e in enumerate(order):
            rows = d["rows"][bounds[e]:bounds[e + 1]]
            (real_val if j < n_val else real).add_episode(rows, np.zeros((len(rows), PRIV_DIM), np.float32))
        real.flush()
        real_val.flush()
        print(f"real: {len(real.rows)} filas de entrenamiento, {len(real_val.rows)} reservadas", flush=True)

    def merge(a, b):
        return {k: torch.cat([a[k], b[k]]) for k in a}

    for it in range(args.grad_steps):
        if real is not None and len(real.rows):
            n_real = int(args.batch * args.real_frac)
            b = merge(sim.batch(rng, args.batch - n_real, jepa=True), real.batch(rng, n_real, jepa=True))
        else:
            b = sim.batch(rng, args.batch, jepa=True)
        z = student.encoder(b["hist"])
        loss, parts = jepa_loss(student, tgt, z, b["actions"], b["future"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema_update(tgt, student.encoder, 0.99)
        if it % 1000 == 0:
            msg = f"it {it}: jepa {parts['jepa_pred']:.4f} var {parts['jepa_var']:.3f}"
            if real_val is not None and len(real_val.rows):
                with torch.no_grad():
                    bv = real_val.batch(rng, 1024, jepa=True)
                    _, pv = jepa_loss(student, tgt, student.encoder(bv["hist"]), bv["actions"], bv["future"])
                msg += f" | real reservado {pv['jepa_pred']:.4f}"
            print(msg, flush=True)
    torch.save({"encoder": student.encoder.state_dict(), "predictor": student.predictor.state_dict(),
                "meta": {"history_len": H, "jepa_horizon": K, "real": args.real, "sim_steps": args.sim_steps}},
               args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
