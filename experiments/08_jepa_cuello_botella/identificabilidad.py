"""¿Identifica el vehiculo un predictor del futuro? Prueba barata antes de entrenar alumnos.

1. Con el oraculo E_full (que conoce los 14 numeros) se conducen episodios de la biblioteca con
   dinamica no modelada y se guardan las filas y la verdad.
2. Se entrena un predictor FISICO: (14 numeros, obs en t, acciones t..t+K-1) -> movimiento en los K
   pasos siguientes (desplazamiento y giro en ejes del vehiculo, velocidad, angulo de rueda).
3. En episodios nuevos se buscan, por descenso de gradiente con el predictor congelado, los 14
   numeros que mejor explican lo observado (la geometria viene del mapa). Si salen cerca de la
   verdad, predecir el movimiento identifica el vehiculo y el reajuste sin etiquetas tiene sentido.
4. Lo mismo con el predictor LATENTE de un alumno JEPA v2 (si se da --jepa2), para comparar.

Comparaciones: el centro del rango (no saber nada) y la estimacion del alumno F_full (con etiquetas).

  uv run python experiments/08_jepa_cuello_botella/identificabilidad.py --oracle runs/E_full/seed_0/best_model.zip \\
      --student runs/F_full/seed_0/student_best.pt --jepa2 runs/F_full_jepa2/seed_0/student_best.pt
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from comun import ROOT, build_env, load_config  # noqa: E402
from headland_rl.adaptation import ACT_DIM, BASE_DIM, GEOM, ROW_DIM, load_student  # noqa: E402

K, H = 8, 32
VEH, UNM = slice(3, 7), slice(7, 14)


def collect(env, oracle, n_eps: int, seed: int, student=None, t_est: int = 100):
    """Episodios conducidos por el oraculo (con la verdad). Devuelve listas por episodio."""
    eps = []
    for e in range(n_eps):
        obs, _ = env.reset(seed=seed + e)
        rows, mu, done, est = [], None, False, None
        while not done:
            mu = obs[BASE_DIM:BASE_DIM + 14].copy()
            if student is not None and len(rows) == t_est:
                est = student.estimate(obs[None])[0]
            a = oracle.predict(obs[None, :BASE_DIM + 14], deterministic=True)[0][0]
            rows.append(np.concatenate([obs[:BASE_DIM], np.clip(a, -1, 1)]).astype(np.float32))
            obs, _, te, tr, _ = env.step(a)
            done = te or tr
        rows.append(np.concatenate([obs[:BASE_DIM], np.zeros(ACT_DIM)]).astype(np.float32))
        eps.append({"rows": np.array(rows), "mu": mu, "est": est})
    return eps


def physical_windows(rows: np.ndarray, t0: int = 0, t1: int | None = None):
    """(obs_t, acciones t..t+K-1, movimiento t+1..t+K) para cada t del tramo."""
    t1 = len(rows) - K - 1 if t1 is None else min(t1, len(rows) - K - 1)
    X, A, Y = [], [], []
    for t in range(t0, t1):
        o = rows[t]
        x, y, c, s = o[0], o[1], o[2], o[3]
        fut = rows[t + 1:t + K + 1]
        dx, dy = fut[:, 0] - x, fut[:, 1] - y
        bx, by = c * dx + s * dy, -s * dx + c * dy  # en ejes del vehiculo en t
        th0 = np.arctan2(s, c)
        dth = np.arctan2(np.sin(np.arctan2(fut[:, 3], fut[:, 2]) - th0), np.cos(np.arctan2(fut[:, 3], fut[:, 2]) - th0))
        X.append(o[:BASE_DIM])
        A.append(rows[t:t + K, BASE_DIM:].ravel())
        Y.append(np.stack([bx, by, dth, fut[:, 4], fut[:, 5]], 1).ravel())
    if not X:  # episodio demasiado corto
        return (np.zeros((0, BASE_DIM), np.float32), np.zeros((0, K * ACT_DIM), np.float32),
                np.zeros((0, K * 5), np.float32))
    return np.array(X, np.float32), np.array(A, np.float32), np.array(Y, np.float32)


class PhysPred(nn.Module):
    def __init__(self, n_mu=14):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_mu + BASE_DIM + K * ACT_DIM, 256), nn.ELU(),
                                 nn.Linear(256, 256), nn.ELU(), nn.Linear(256, K * 5))

    def forward(self, mu, x, a):
        return self.net(torch.cat([mu, x, a], 1))


def fit_mu(loss_fn, mu_geom: np.ndarray, steps: int = 300, lr: float = 0.05) -> np.ndarray:
    """Busca los 14 numeros (en [0,1]) que minimizan el error; geometria fija del mapa."""
    p = torch.zeros(14, requires_grad=True)  # sigmoide(0) = 0,5: centro del rango
    opt = torch.optim.Adam([p], lr=lr)
    g = torch.as_tensor(mu_geom[GEOM], dtype=torch.float32)
    for _ in range(steps):
        m = torch.sigmoid(p)
        m = torch.cat([g, m[GEOM.stop:]])
        loss = loss_fn(m)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m = torch.sigmoid(p).detach().numpy()
    m[GEOM] = mu_geom[GEOM]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--student", default=None, help="alumno F_full (con etiquetas), como referencia")
    ap.add_argument("--jepa2", default=None, help="alumno JEPA v2 de E_full: identificar con su predictor latente")
    ap.add_argument("--config", default="configs/train_F_full.yaml")
    ap.add_argument("--train-eps", type=int, default=200)
    ap.add_argument("--test-eps", type=int, default=40)
    ap.add_argument("--t-window", type=int, default=100, help="pasos observados para identificar (10 s)")
    ap.add_argument("--out", default=str(HERE / "resultados"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(0)

    from stable_baselines3 import PPO

    oracle = PPO.load(args.oracle, device="cpu")
    env = build_env(load_config(str(ROOT / args.config)))  # dinamica no modelada de la config (0,5)
    student = load_student(args.student, True) if args.student else None
    train = collect(env, oracle, args.train_eps, 50_000)
    test = collect(env, oracle, args.test_eps, 90_000, student, args.t_window)
    print(f"datos: {sum(len(e['rows']) for e in train)} pasos de entrenamiento, {len(test)} episodios de prueba",
          flush=True)

    # --- predictor fisico entrenado con la verdad
    Xs, As, Ys, Ms = [], [], [], []
    for e in train:
        X, A, Y = physical_windows(e["rows"])
        Xs.append(X), As.append(A), Ys.append(Y), Ms.append(np.repeat(e["mu"][None], len(X), 0))
    X, A, Y, M = map(lambda v: torch.as_tensor(np.concatenate(v)), (Xs, As, Ys, Ms))
    ystd = Y.std(0) + 1e-3
    Yn = Y / ystd
    model = PhysPred()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n = len(X)
    for it in range(6000):
        i = torch.randint(0, n, (512,))
        loss = F.mse_loss(model(M[i], X[i], A[i]), Yn[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # sensibilidad: error con la verdad, con el centro, con numeros al azar
    def phys_err(e, m, t1=None):
        Xe, Ae, Ye = physical_windows(e["rows"], 0, t1)
        mm = torch.as_tensor(m, dtype=torch.float32)[None].expand(len(Xe), -1)
        return F.mse_loss(model(mm, torch.as_tensor(Xe), torch.as_tensor(Ae)), torch.as_tensor(Ye) / ystd)

    res = {"verdad": [], "centro": [], "azar": []}
    rng = np.random.default_rng(0)
    for e in test:
        c = e["mu"].copy()
        c[GEOM.stop:] = 0.5
        r = e["mu"].copy()
        r[GEOM.stop:] = rng.random(14 - GEOM.stop)
        for k, m in (("verdad", e["mu"]), ("centro", c), ("azar", r)):
            res[k].append(float(phys_err(e, m)))
    print("error de prediccion fisica: " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in res.items()), flush=True)

    # --- identificacion: buscar los 14 numeros con el predictor congelado (primeros t_window pasos)
    rows = []
    jp = load_student(args.jepa2, True) if args.jepa2 else None
    if jp is not None:
        jst = jp.student
        tgt = copy.deepcopy(jst.encoder).eval()
    for e in test:
        mu = e["mu"]
        fit = fit_mu(lambda m: _phys_loss(model, ystd, e, m, args.t_window), mu)
        none = np.where(np.arange(14) < GEOM.stop, mu, 0.5)
        none[UNM] = 0.0  # vehiculo medio y sin efectos no modelados
        row = {"phys": fit, "center": np.where(np.arange(14) < GEOM.stop, mu, 0.5), "none": none, "true": mu}
        if e["est"] is not None:
            row["student"] = e["est"]
        if jp is not None:
            row["jepa2"] = fit_mu(lambda m: _latent_loss(jst, tgt, e, m, args.t_window), mu)
        rows.append(row)

    def err(key, sl):
        v = [np.abs(r[key][sl] - r["true"][sl]).mean() for r in rows if key in r]
        return f"{np.mean(v):.3f}" if v else "-"

    keys = [("center", "centro del rango (no saber nada)"), ("none", "vehiculo medio, sin efectos no modelados"), ("student", "alumno F_full (con etiquetas)"),
            ("phys", "prediccion FISICA (sin etiquetas)"), ("jepa2", "prediccion LATENTE JEPA v2 (sin etiquetas)")]
    lines = [f"Identificacion con los primeros {args.t_window} pasos ({args.t_window / 10:g} s), "
             f"{len(rows)} episodios de prueba. Error medio (0 = exacto, 1 = todo el rango).", "",
             "| Metodo | Vehiculo (L, giro max, retardos) | Dinamica no modelada |", "|---|---|---|"]
    for k, name in keys:
        lines.append(f"| {name} | {err(k, VEH)} | {err(k, UNM)} |")
    lines += ["", "Error de prediccion fisica con los 14 numeros: " +
              ", ".join(f"{k} {np.mean(v):.3f}" for k, v in res.items())]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "identificabilidad.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def _phys_loss(model, ystd, e, m, t1):
    Xe, Ae, Ye = physical_windows(e["rows"], 0, t1)
    mm = m[None].expand(len(Xe), -1)
    return F.mse_loss(model(mm, torch.as_tensor(Xe), torch.as_tensor(Ae)), torch.as_tensor(Ye) / ystd)


def _latent_loss(jst, tgt, e, m, t1):
    """Error del predictor latente JEPA v2 con los numeros m, en los primeros t1 pasos."""
    rows = e["rows"]
    idx = np.arange(0, min(t1, len(rows) - K - 2))
    fut = np.zeros((len(idx), H, ROW_DIM), np.float32)
    fut[:, -K:] = rows[idx[:, None] + np.arange(1, K + 1)[None]]
    acts = torch.as_tensor(rows[idx[:, None] + np.arange(K + 1)[None], BASE_DIM:]).flatten(1)
    with torch.no_grad():
        tz = tgt(torch.as_tensor(fut))
    pred = jst.predictor(torch.cat([m[None].expand(len(idx), -1), torch.as_tensor(rows[idx, :BASE_DIM]), acts], 1))
    return (1 - F.cosine_similarity(pred, tz, dim=1)).mean()


if __name__ == "__main__":
    main()
