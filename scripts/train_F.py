"""Paso F: entrena el alumno (codificador del historial) imitando al oraculo E.

DAgger (como la fase 2 de RMA): en cada iteracion se recogen episodios
completos con el alumno conduciendo (la primera, con el profesor y la mu real),
se anaden al conjunto de datos y se entrena el codificador para que estime la
mu real (regresion) y, si jepa_weight > 0, con el objetivo autosupervisado JEPA
(ver headland_rl/adaptation.py). La politica de E no se modifica.

Uso:
  uv run python scripts/train_F.py --config configs/train_F.yaml --seed 0
  -> runs/F/seed_0/{student.pt, student_best.pt, log.csv}
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from headland_rl.adaptation import (
    BASE_DIM, GEOM, PRIV_DIM, PRIV_NAMES, ROW_DIM, StudentPolicy,
    ema_update, jepa_loss, jepa_loss_bottleneck, make_student, save_student, target_encoder,
)
from headland_rl.config import build_env, load_config


class Dataset:
    """Episodios como filas (obs base, accion) + mu real; ventanas bajo demanda."""

    def __init__(self, length: int, horizon: int, cap: int, priv_dim: int = PRIV_DIM):
        self.length, self.horizon, self.cap = length, horizon, cap
        self.rows = np.zeros((0, ROW_DIM), np.float32)
        self.mu = np.zeros((0, priv_dim), np.float32)  # vector privilegiado real completo
        self.t = np.zeros(0, np.int64)  # paso dentro del episodio
        self.left = np.zeros(0, np.int64)  # pasos que quedan del episodio tras este
        self._pending: list[tuple[np.ndarray, np.ndarray]] = []

    def add_episode(self, rows: np.ndarray, mu: np.ndarray) -> None:
        self._pending.append((rows, mu))

    def flush(self) -> None:
        """Incorpora los episodios pendientes (una concatenacion por iteracion)."""
        if not self._pending:
            return
        lens = [len(r) for r, _ in self._pending]
        self.rows = np.concatenate([self.rows] + [r for r, _ in self._pending])
        self.mu = np.concatenate([self.mu] + [m for _, m in self._pending])
        self.t = np.concatenate([self.t] + [np.arange(n) for n in lens])
        self.left = np.concatenate([self.left] + [np.arange(n)[::-1] for n in lens])
        self._pending = []
        if len(self.rows) > self.cap:  # descarta los episodios mas antiguos
            cut = len(self.rows) - self.cap
            cut += int(self.t[cut:].argmin()) if self.t[cut] != 0 else 0
            self.rows, self.mu = self.rows[cut:], self.mu[cut:]
            self.t, self.left = self.t[cut:], self.left[cut:]

    def windows(self, idx: np.ndarray) -> np.ndarray:
        """Historial que veia la politica en el paso idx: filas idx-H..idx-1 del episodio."""
        off = np.arange(-self.length, 0)
        src = idx[:, None] + off[None]
        valid = off[None] >= -self.t[idx][:, None]
        out = self.rows[np.where(valid, src, 0)]
        out[~valid] = 0.0
        return out

    def future_only(self, idx: np.ndarray) -> np.ndarray:
        """Solo las K filas siguientes (t+1..t+K), al final de una ventana de ceros: lo nuevo,
        sin solaparse con el historial (parece el principio de un episodio, que el
        codificador ya conoce)."""
        K = self.horizon
        out = np.zeros((len(idx), self.length, ROW_DIM), np.float32)
        out[:, -K:] = self.rows[idx[:, None] + np.arange(1, K + 1)[None]]
        return out

    def batch(self, rng, n: int, jepa: bool, jepa_mode: str = "latent"):
        K = self.horizon
        need = K + 1 if jepa_mode == "bottleneck" else K
        pool = np.flatnonzero(self.left >= need) if jepa else np.arange(len(self.rows))
        idx = rng.choice(pool, size=n)
        b = {"hist": self.windows(idx), "mu": self.mu[idx]}
        if jepa and jepa_mode == "bottleneck":
            b["obs_t"] = self.rows[idx, :BASE_DIM]
            b["actions"] = self.rows[idx[:, None] + np.arange(K + 1)[None], BASE_DIM:]
            b["future"] = self.future_only(idx)
        elif jepa:
            b["actions"] = self.rows[idx[:, None] + np.arange(K)[None], BASE_DIM:]
            b["future"] = self.windows(idx + K)
        return {k: torch.as_tensor(v) for k, v in b.items()}


def collect(venv, policy: StudentPolicy, n_steps: int, use_teacher: bool, data: Dataset):
    """Recoge >= n_steps pasos en episodios completos; devuelve metricas."""
    n = venv.num_envs
    obs = venv.reset()
    rows = [[] for _ in range(n)]
    mus = [[] for _ in range(n)]
    errs, outcomes, steps = [], [], 0
    while steps < n_steps or any(rows):
        base, mu, _ = policy.split(obs)
        est = policy.estimate(obs)
        errs.append(np.abs(est - policy.target(mu).numpy()))
        if use_teacher:  # profesor con el vector privilegiado real
            act = policy.teacher.predict(np.concatenate([base, mu], 1), deterministic=True)[0]
        else:
            act = policy.act_with(base, est)
        for i in range(n):
            if steps < n_steps or rows[i]:
                rows[i].append(np.concatenate([base[i], np.clip(act[i], -1, 1)]))
                mus[i].append(mu[i])
        obs, _, dones, infos = venv.step(act)
        steps += n
        for i, d in enumerate(dones):
            if d and rows[i]:
                data.add_episode(np.array(rows[i], np.float32), np.array(mus[i], np.float32))
                outcomes.append(bool(infos[i].get("success", False)) and not infos[i].get("collided", False))
                rows[i], mus[i] = [], []
            elif d:
                rows[i], mus[i] = [], []
    data.flush()
    err = np.concatenate(errs).mean(0)
    names = (PRIV_NAMES + [f"no_modelada_{i}" for i in range(len(err) - len(PRIV_NAMES))]
             if policy.mode == "mu" else [f"z{i}" for i in range(len(err))])
    return {"success": float(np.mean(outcomes)) if outcomes else 0.0, "episodes": len(outcomes),
            "err_mean": float(err.mean()), **{f"err_{k}": float(e) for k, e in zip(names, err)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_F.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher", default=None, help="pisa adaptation.teacher")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--steps-per-iter", type=int, default=None)
    ap.add_argument("--init-encoder", default=None,
                    help="codificador preentrenado (experiments/05_preentrenamiento_real)")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="no entrenar el codificador: solo la cabeza que estima mu")
    ap.add_argument("--condition", default=None, help="pisa la condicion (carpeta de runs/)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ad = cfg["adaptation"]
    H, K = int(cfg["history_len"]), int(ad.get("jepa_horizon", 8))
    jw = float(ad.get("jepa_weight", 0.0))
    gfm = bool(ad.get("geometry_from_map", True))
    teacher_path = args.teacher or ad["teacher"].format(seed=args.seed)
    iters = args.iterations or int(ad.get("iterations", 10))
    steps_it = args.steps_per_iter or int(ad.get("steps_per_iter", 200_000))
    outdir = Path("runs") / str(args.condition or cfg["condition"]) / f"seed_{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    torch.manual_seed(args.seed)
    torch.set_num_threads(int(ad.get("torch_threads", 4)))
    rng = np.random.default_rng(args.seed)
    teacher = PPO.load(teacher_path, device="cpu")
    mode = str(ad.get("mode", "mu"))
    jmode = str(ad.get("jepa_mode", "latent"))
    student, priv_dim = make_student(H, int(ad.get("latent", 32)), K, mode, teacher, jmode)
    if args.init_encoder:
        ck = torch.load(args.init_encoder, map_location="cpu", weights_only=False)
        student.encoder.load_state_dict(ck["encoder"])
        if "predictor" in ck:
            student.predictor.load_state_dict(ck["predictor"])
        if args.freeze_encoder:
            for p in student.encoder.parameters():
                p.requires_grad_(False)
    tgt = target_encoder(student)
    policy = StudentPolicy(student, teacher, H, gfm, mode, priv_dim)
    opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=float(ad.get("lr", 1e-3)))
    data = Dataset(H, K, int(ad.get("max_dataset", 2_000_000)), priv_dim)
    meta = {"history_len": H, "latent": int(ad.get("latent", 32)), "jepa_horizon": K,
            "jepa_weight": jw, "geometry_from_map": gfm, "teacher": teacher_path, "mode": mode,
            "jepa_mode": jmode,
            "config": args.config, "seed": args.seed}
    # en la estimacion de la geometria no hay nada que aprender si viene del mapa
    # (en el modo latente la geometria entra como condicionante y se regresa z entero)
    w = torch.ones(priv_dim if mode == "mu" else teacher.policy.features_extractor.z_dim)
    if gfm and mode == "mu":
        w[GEOM] = 0.0

    n_envs = int(cfg.get("n_envs", 8))
    vec_cls = SubprocVecEnv if cfg.get("vec_env", "subproc") == "subproc" else DummyVecEnv
    venv = vec_cls([lambda r=r: build_env(cfg, args.seed + 2000 + r) for r in range(n_envs)])
    print(f"[F] profesor={teacher_path} modo={mode} H={H} jepa={jw} geometria_del_mapa={gfm} "
          f"{iters}x{steps_it} pasos, {n_envs} entornos", flush=True)

    log_f = open(outdir / "log.csv", "w", newline="")
    log = None
    best = -1.0
    t0 = time.time()
    for it in range(iters):
        student.eval()
        m = collect(venv, policy, steps_it, use_teacher=(it == 0), data=data)
        student.train()
        losses = []
        for _ in range(int(ad.get("grad_steps", 2000))):
            b = data.batch(rng, int(ad.get("batch_size", 512)), jepa=jw > 0, jepa_mode=jmode)
            c = policy.cond(b["mu"].numpy())
            z, est = student(b["hist"], None if c is None else torch.as_tensor(c))
            reg = (((est - policy.target(b["mu"])) ** 2) * w).sum(1).mean() / w.sum()
            loss, parts = reg, {"reg": reg.item()}
            if jw > 0 and jmode == "bottleneck":
                # la geometria viene del mapa: la estimacion que ve el predictor la lleva real
                est_in = torch.where(w.bool(), est, b["mu"]) if gfm else est
                jl, jp = jepa_loss_bottleneck(student, tgt, z, est_in, b, mu_true=b["mu"])
                loss = loss + jw * jl
                parts.update(jp)
            elif jw > 0:
                jl, jp = jepa_loss(student, tgt, z, b["actions"], b["future"])
                loss = loss + jw * jl
                parts.update(jp)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if jw > 0:
                ema_update(tgt, student.encoder, float(ad.get("ema", 0.99)))
            losses.append(parts)
        row = {"iter": it, "time_s": round(time.time() - t0), "data": len(data.rows),
               "teacher_rollout": it == 0, **m,
               **{k: float(np.mean([p[k] for p in losses])) for k in losses[0]}}
        if log is None:
            log = csv.DictWriter(log_f, fieldnames=list(row))
            log.writeheader()
        log.writerow(row)
        log_f.flush()
        errs = (f"err L {m['err_L']:.3f} dmax {m['err_delta_max']:.3f} tv {m['err_tau_v']:.3f} "
                f"td {m['err_tau_delta']:.3f}") if mode == "mu" else f"err z {m['err_mean']:.3f}"
        print(f"[F] it {it}: exito {m['success']:.2f} ({m['episodes']} ep) | {errs} | reg {row['reg']:.4f}"
              + (f" jepa {row['jepa_pred']:.3f}" if jw > 0 else "") + f" | {row['time_s']} s",
              flush=True)
        save_student(outdir / "student.pt", student, {**meta, "iter": it})
        # el exito de la iteracion 0 es el del profesor con la mu real, no cuenta
        if it > 0 and m["success"] >= best:
            best = m["success"]
            save_student(outdir / "student_best.pt", student, {**meta, "iter": it})
    venv.close()
    print(f"[F] OK: {outdir / 'student_best.pt'} (exito en recogida {best:.2f})")


if __name__ == "__main__":
    main()
