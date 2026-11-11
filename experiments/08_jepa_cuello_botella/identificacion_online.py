"""Identificacion del vehiculo sin etiquetas MIENTRAS conduce (analisis por sintesis).

En lugar de reajustar los pesos de la red del historial (lo que fallo: hay muchas formas de bajar
el error moviendo miles de pesos), se buscan directamente los 14 numeros del vehiculo que mejor
explican lo observado, con un predictor congelado:

  cada `every` pasos: mu <- argmin_mu  error(predictor(mu, obs_t, acciones) , futuro observado)
                                      + prior * |mu - mu_alumno|^2
  sobre los ultimos `window` pasos, con `steps` pasos de gradiente desde la estimacion anterior.

El oraculo E_full conduce con esos numeros. La geometria viene del mapa.

Predictores:
  fisico: (mu, obs, acciones) -> movimiento de los K pasos siguientes (desplazamiento y giro en
          ejes del vehiculo, velocidad y rueda). Se entrena en simulacion con la verdad (como
          cualquier modelo del vehiculo) y se guarda; al conducir no usa etiquetas.
  jepa2:  el predictor latente del alumno JEPA v2 (cuello de botella), contra su codificador.

  # entrenar el predictor fisico de una semilla
  uv run python experiments/08_jepa_cuello_botella/identificacion_online.py entrenar --seed 0
  # examen: alumno solo frente a alumno + identificacion online
  uv run python experiments/08_jepa_cuello_botella/identificacion_online.py examinar --seed 0 \\
      --predictor fisico --perturbation lag_speed_gain=1.0
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from comun import ROOT, build_env, load_config, scenario_params, scenarios  # noqa: E402
from headland_rl.adaptation import ACT_DIM, BASE_DIM, GEOM, ROW_DIM, load_student  # noqa: E402
from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled  # noqa: E402
from identificabilidad import K, PhysPred, collect, physical_windows  # noqa: E402

VEH, UNM = slice(3, 7), slice(7, 14)


def train_physical(oracle_path: str, config: str, n_eps: int, seed: int, out: Path) -> None:
    from stable_baselines3 import PPO

    torch.manual_seed(seed)
    oracle = PPO.load(oracle_path, device="cpu")
    env = build_env(load_config(str(ROOT / config)))  # dinamica no modelada de la config (0,5)
    eps = collect(env, oracle, n_eps, 300_000 + seed * 10_000)
    Xs, As, Ys, Ms = [], [], [], []
    for e in eps:
        X, A, Y = physical_windows(e["rows"])
        Xs.append(X), As.append(A), Ys.append(Y), Ms.append(np.repeat(e["mu"][None], len(X), 0))
    X, A, Y, M = map(lambda v: torch.as_tensor(np.concatenate(v)), (Xs, As, Ys, Ms))
    ystd = Y.std(0) + 1e-3
    model = PhysPred()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for it in range(20_000):
        i = torch.randint(0, len(X), (512,))
        loss = F.mse_loss(model(M[i], X[i], A[i]), Y[i] / ystd)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 5000 == 0:
            print(f"[fisico] it {it} perdida {loss.item():.4f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "ystd": ystd, "n_steps": len(X), "oracle": oracle_path}, out)
    print(f"[fisico] {len(X)} ventanas -> {out}")


class OnlineIDPolicy:
    """Alumno (estimacion inicial) + identificacion online + oraculo."""

    def __init__(self, student_path: str, predictor: str, phys_path: str | None = None,
                 every: int = 10, steps: int = 20, window: int = 100, prior: float = 1.0, lr: float = 0.05):
        self.pol = load_student(student_path, True)
        self.kind, self.every, self.steps, self.window = predictor, every, steps, window
        self.prior, self.lr = prior, lr
        if predictor == "fisico":
            ck = torch.load(phys_path, map_location="cpu", weights_only=False)
            self.model = PhysPred()
            self.model.load_state_dict(ck["state_dict"])
            self.ystd = ck["ystd"]
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
        elif predictor == "jepa2":
            st = self.pol.student
            assert st.jepa_mode == "bottleneck", "el predictor jepa2 necesita un alumno JEPA v2"
            self.tgt = copy.deepcopy(st.encoder).eval()
            for p in list(self.tgt.parameters()) + list(st.predictor.parameters()):
                p.requires_grad_(False)
        self.reset()

    @property
    def priv_dim(self) -> int:
        return self.pol.priv_dim

    def reset(self) -> None:
        self.rows: list[np.ndarray] = []
        self.mu: np.ndarray | None = None
        self._last_obs = None

    def _loss(self, m: torch.Tensor, rows: np.ndarray) -> torch.Tensor:
        if self.kind == "fisico":
            X, A, Y = physical_windows(rows)
            mm = m[None].expand(len(X), -1)
            return F.mse_loss(self.model(mm, torch.as_tensor(X), torch.as_tensor(A)), torch.as_tensor(Y) / self.ystd)
        st = self.pol.student
        idx = np.arange(0, len(rows) - K - 1)
        fut = np.zeros((len(idx), self.pol.length, ROW_DIM), np.float32)
        fut[:, -K:] = rows[idx[:, None] + np.arange(1, K + 1)[None]]
        acts = torch.as_tensor(rows[idx[:, None] + np.arange(K + 1)[None], BASE_DIM:]).flatten(1)
        with torch.no_grad():
            tz = self.tgt(torch.as_tensor(fut))
        pred = st.predictor(torch.cat([m[None].expand(len(idx), -1), torch.as_tensor(rows[idx, :BASE_DIM]), acts], 1))
        return (1 - F.cosine_similarity(pred, tz, dim=1)).mean()

    def _refine(self, est_student: np.ndarray, geom: np.ndarray) -> None:
        rows = np.array(self.rows[-self.window:])
        if len(rows) < K + 6:
            return
        eps = 1e-3
        init = np.clip(self.mu if self.mu is not None else est_student, eps, 1 - eps)
        p = torch.as_tensor(np.log(init / (1 - init)), dtype=torch.float32).requires_grad_(True)
        prior = torch.as_tensor(est_student, dtype=torch.float32)
        g = torch.as_tensor(geom, dtype=torch.float32)
        opt = torch.optim.Adam([p], lr=self.lr)
        for _ in range(self.steps):
            m = torch.cat([g, torch.sigmoid(p)[GEOM.stop:]])
            loss = self._loss(m, rows) + self.prior * ((m - prior)[GEOM.stop:] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        m = torch.sigmoid(p).detach().numpy()
        m[GEOM] = geom
        self.mu = m

    def estimate(self, obs: np.ndarray) -> np.ndarray:
        """Estimacion actual (la del alumno hasta que hay datos para refinar)."""
        est = self.pol.estimate(obs[None])[0]
        return est if self.mu is None else self.mu

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        base = obs[:BASE_DIM]
        est = self.pol.estimate(obs[None])[0]
        if self._last_obs is not None and len(self.rows) % self.every == 0:
            self._refine(est, est[GEOM])
        mu = est if self.mu is None else self.mu
        a = self.pol.act_with(base[None], mu[None])[0]
        self.rows.append(np.concatenate([base, np.clip(a, -1, 1)]).astype(np.float32))
        self._last_obs = obs
        return a


def exam(env, policy, un_fn, regimes, limit=None) -> dict:
    succ, e_veh, e_unm = [], [], []
    for s in scenarios(regimes)[:limit]:
        obs, _ = env.reset(seed=s["id"], options={"params": scenario_params(s), "start": s["start"],
                                                    "unmodeled": un_fn(s)})
        if hasattr(policy, "reset"):
            policy.reset()
        done = False
        while not done:
            a = policy(obs)
            if hasattr(policy, "estimate"):
                est = policy.estimate(obs)
                true = obs[BASE_DIM:BASE_DIM + policy.priv_dim]
                e_veh.append(np.abs(est[VEH] - true[VEH]).mean())
                e_unm.append(np.abs(est[UNM] - true[UNM]).mean())
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        succ.append(int(info["success"] and not info["collided"]))
    return {"success": float(np.mean(succ)), "n": len(succ), "err_vehicle": float(np.mean(e_veh)),
            "err_unmodeled": float(np.mean(e_unm))}


class StudentOnly:
    def __init__(self, path):
        self.pol = load_student(path, True)
        self.priv_dim = self.pol.priv_dim

    def estimate(self, obs):
        return self.pol.estimate(obs[None])[0]

    def __call__(self, obs):
        return self.pol(obs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("accion", choices=["entrenar", "examinar"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--oracle", default="runs/E_full/seed_{seed}/best_model.zip")
    ap.add_argument("--config", default="configs/train_F_full.yaml")
    ap.add_argument("--student", default="runs/F_full/seed_{seed}/student_best.pt")
    ap.add_argument("--phys", default="runs/F_full/seed_{seed}/predictor_fisico.pt")
    ap.add_argument("--train-eps", type=int, default=800)
    ap.add_argument("--predictor", choices=["fisico", "jepa2"], default="fisico")
    ap.add_argument("--perturbation", nargs="*", default=None,
                    help="perturbacion fija (p. ej. slip_long=0.25); sin ella, aleatoria de --level")
    ap.add_argument("--level", type=float, default=0.0)
    ap.add_argument("--prior", type=float, default=1.0)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--regimes", nargs="+", default=["id", "ood_dynamics"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(1)
    fmt = lambda p: p.format(seed=args.seed)  # noqa: E731

    if args.accion == "entrenar":
        train_physical(fmt(args.oracle), args.config, args.train_eps, args.seed, Path(fmt(args.phys)))
        return

    if args.perturbation:
        kw = {k: (int(v) if k == "delay_steps" else float(v)) for k, v in (it.split("=") for it in args.perturbation)}
        un_fn = lambda s: UnmodeledDynamics(**kw)  # noqa: E731
        tag = "_".join(args.perturbation).replace("=", "")
    else:
        un_fn = lambda s: sample_unmodeled(np.random.default_rng(10_007 + s["id"]), args.level)  # noqa: E731
        tag = f"nivel{args.level:g}"
    env = build_env(load_config(str(ROOT / args.config)), unmodeled_level=0.0)
    res = {"student": exam(env, StudentOnly(fmt(args.student)), un_fn, args.regimes, args.limit)}
    print(f"[ID] {tag} alumno solo: {res['student']}", flush=True)
    pol = OnlineIDPolicy(fmt(args.student), args.predictor, fmt(args.phys), args.every, args.steps,
                         args.window, args.prior)
    res["online"] = exam(env, pol, un_fn, args.regimes, args.limit)
    print(f"[ID] {tag} alumno + identificacion online ({args.predictor}, prior {args.prior:g}): {res['online']}",
          flush=True)
    out = Path(args.out or HERE / "resultados" / f"seed_{args.seed}" / "online")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"online_{args.predictor}_prior{args.prior:g}_{tag}.json").write_text(
        json.dumps({"args": vars(args), **res}, indent=1))


if __name__ == "__main__":
    main()
