"""Entrenamiento PPO para una condicion experimental (paso A: dr_mode=fixed).

Uso:
  uv run python scripts/train.py --config configs/train_A.yaml --seed 0
  uv run python scripts/train.py --config configs/train_A.yaml --seed 1 --timesteps 50000
  uv run python scripts/train.py --config configs/train_B.yaml --seed 0 --resume
Guarda en runs/<condition>/seed_<seed>/: ppo_final.zip, best_model.zip, tensorboard.
Cada `checkpoint_freq` pasos (200k por defecto) guarda en checkpoints/ el modelo
y el estado del curriculum; con --resume se continua desde ahi si se corta.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import headland_rl  # noqa: F401 (registra HeadlandTurn-v0 en Gymnasium)
from headland_rl.config import build_env, load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_A.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None, help="pisa n_envs de la config")
    ap.add_argument("--vec-env", choices=["dummy", "subproc"], default=None,
                    help="pisa vec_env de la config")
    ap.add_argument("--resume", action="store_true",
                    help="continuar desde el ultimo punto de guardado de este run (si existe)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # rutas con {seed} (init_model, student_obs): se resuelven para esta semilla
    for k in ("init_model", "student_obs"):
        if cfg.get(k):
            cfg[k] = str(cfg[k]).format(seed=args.seed)
    total = args.timesteps or int(cfg.get("total_timesteps", 300_000))
    n_envs = args.n_envs or int(cfg.get("n_envs", 4))
    vec_env = args.vec_env or cfg.get("vec_env", "dummy")
    outdir = Path("runs") / str(cfg.get("condition", "A")) / f"seed_{args.seed}"
    (outdir / "tb").mkdir(parents=True, exist_ok=True)
    ckpt_dir = outdir / "checkpoints"
    ckpt_freq = int(cfg.get("checkpoint_freq", 200_000))
    # configuracion ya resuelta, para examinar con lo mismo (p. ej. el alumno de A-RMA)
    import yaml

    (outdir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                        encoding="utf-8")

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import (
        BaseCallback,
        CallbackList,
        EvalCallback,
    )
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    # Una MLP de 64x64 va mas rapida con 1 hilo: con varios, el reparto entre
    # hilos cuesta mas que el calculo y compite con los procesos de SubprocVecEnv
    torch.set_num_threads(int(cfg.get("torch_threads", 1)))

    class CurriculumCallback(BaseCallback):
        """Curriculum del entorno de rollout (tolerancias, velocidad, marcha, backplay).

        Solo toca el entorno de entrenamiento; la evaluacion (EvalCallback)
        usa siempre los valores estrictos, que son la metrica real. Se
        actualiza una vez por rollout (no por paso): con SubprocVecEnv cada
        llamada es un viaje de ida y vuelta a todos los procesos.

        mode=linear: frac = pasos / steps (avanza aprenda o no).
        mode=adaptive: frac sube `step` solo cuando el exito de los episodios
        que arrancan en la frontera del backplay supera `threshold` (con al
        menos `min_episodes`); si no, la politica sigue practicando ese tramo.
        Con `back_threshold`, si el exito se queda por debajo `patience`
        mediciones seguidas, la frontera retrocede un `step` a un tramo que ya
        domina (sin esto, una semilla del paso A se atasco y olvido la maniobra).
        `phys_frac` fija las condiciones fisicas (tolerancias, velocidad, marcha);
        en adaptive por defecto 1.0 = las reales, para que lo aprendido en cada
        tramo valga tal cual en la evaluacion. En linear siguen a frac.
        """

        def __init__(self, cc: dict, verbose: int = 0):
            super().__init__(verbose)
            self.mode = cc.get("mode", "linear")
            self.steps = max(int(cc.get("steps", 300_000)), 1)
            self.step = float(cc.get("step", 0.025))
            self.threshold = float(cc.get("threshold", 0.6))
            self.min_episodes = int(cc.get("min_episodes", 100))
            self.back_threshold = cc.get("back_threshold")  # None = solo avanza
            self.patience = int(cc.get("patience", 5))
            self.low = 0
            self.phys_frac = cc.get("phys_frac", 1.0 if self.mode == "adaptive" else None)
            # frac0: punto de partida del curriculum (1.0 al afinar una politica ya entrenada)
            self.frac, self.n, self.ok = float(cc.get("frac0", 0.0)), 0, 0

        def _on_rollout_start(self) -> None:
            if self.mode == "linear":
                self.frac = self.num_timesteps / self.steps
            elif self.n >= self.min_episodes:
                rate = self.ok / self.n
                self.logger.record("curriculum/frontier_success", rate)
                if rate >= self.threshold:
                    self.frac = min(1.0, self.frac + self.step)
                    self.low = 0
                elif self.back_threshold is not None and rate < float(self.back_threshold):
                    self.low += 1
                    if self.low >= self.patience:
                        self.frac = max(0.0, self.frac - self.step)
                        self.low = 0
                else:
                    self.low = 0
                self.n, self.ok = 0, 0
            self.logger.record("curriculum/frac", self.frac)
            self.training_env.env_method("set_curriculum", self.frac, self.phys_frac)

        def _on_step(self) -> bool:
            if self.mode == "adaptive":
                for done, info in zip(self.locals["dones"], self.locals["infos"]):
                    if done and info.get("at_frontier"):
                        self.n += 1
                        self.ok += int(info.get("success", False))
            return True

    class CheckpointCallback(BaseCallback):
        """Guarda modelo + estado del curriculum y de la evaluacion cada `freq` pasos.

        Permite reanudar con --resume si el entrenamiento se corta (p.ej. por
        falta de memoria). Escritura atomica: se guarda en un temporal y se
        renombra, para que un corte a mitad no deje un punto de guardado roto.
        """

        def __init__(self, freq: int, curr: "CurriculumCallback", ev: EvalCallback):
            super().__init__()
            self.freq, self.curr, self.ev = freq, curr, ev
            self.last = 0

        def _on_training_start(self) -> None:
            self.last = self.num_timesteps

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last >= self.freq:
                self.last = self.num_timesteps
                save_checkpoint(self.model, self.curr, self.ev)
            return True

    def save_checkpoint(model, curr, ev) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(ckpt_dir / "last_tmp"))
        state = {
            "num_timesteps": int(model.num_timesteps),
            "curriculum": {"frac": curr.frac, "low": curr.low, "n": curr.n, "ok": curr.ok},
            "best_mean_reward": float(ev.best_mean_reward),
        }
        (ckpt_dir / "state_tmp.json").write_text(json.dumps(state, indent=1))
        os.replace(ckpt_dir / "last_tmp.zip", ckpt_dir / "last.zip")
        os.replace(ckpt_dir / "state_tmp.json", ckpt_dir / "state.json")

    # subproc: un proceso por entorno (usa varios nucleos); dummy: todos en este proceso
    vec_cls = SubprocVecEnv if vec_env == "subproc" else DummyVecEnv
    train_env = vec_cls(
        [lambda r=r: Monitor(build_env(cfg, args.seed + 1000 + r)) for r in range(n_envs)]
    )
    eval_env = DummyVecEnv([lambda: Monitor(build_env(cfg, 10_000 + args.seed))])
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(outdir),
        log_path=str(outdir),
        eval_freq=int(cfg.get("eval_freq", 10_000)),
        n_eval_episodes=int(cfg.get("n_eval_episodes", 10)),
        deterministic=True,
    )
    curr_cb = CurriculumCallback(cfg.get("curriculum", {"steps": cfg.get("curriculum_steps", 300_000)}))
    callbacks = CallbackList([curr_cb, eval_cb, CheckpointCallback(ckpt_freq, curr_cb, eval_cb)])

    pc = dict(cfg.get("ppo", {}))
    policy_kwargs = {"net_arch": pc.pop("net_arch", [64, 64])}
    if "log_std_init" in pc:
        policy_kwargs["log_std_init"] = pc.pop("log_std_init")
    if "share_features_extractor" in pc:  # extractores separados para politica y critico
        policy_kwargs["share_features_extractor"] = bool(pc.pop("share_features_extractor"))
    if cfg.get("privileged_latent"):
        # oraculo E_lat (RMA original): el vector privilegiado pasa por un codificador
        # aprendido a un resumen z antes de la politica
        from headland_rl.adaptation import BASE_DIM, LatentExtractor

        policy_kwargs["features_extractor_class"] = LatentExtractor
        policy_kwargs["features_extractor_kwargs"] = {
            "priv_dim": int(train_env.observation_space.shape[0]) - BASE_DIM,
            "z_dim": int(cfg["privileged_latent"])}
    resumed = args.resume and (ckpt_dir / "last.zip").exists()
    if resumed:
        # Reanudar: modelo, curriculum, mejor recompensa e historial de evaluaciones.
        # No es bit a bit identico a no haberse cortado (el estado del azar no se guarda).
        state = json.loads((ckpt_dir / "state.json").read_text())
        model = PPO.load(str(ckpt_dir / "last.zip"), env=train_env,
                         tensorboard_log=str(outdir / "tb"))
        for k, v in state["curriculum"].items():
            setattr(curr_cb, k, v)
        eval_cb.best_mean_reward = state["best_mean_reward"]
        if (outdir / "evaluations.npz").exists():
            ev = np.load(outdir / "evaluations.npz")
            keep = ev["timesteps"] <= state["num_timesteps"]
            eval_cb.evaluations_timesteps = ev["timesteps"][keep].tolist()
            eval_cb.evaluations_results = ev["results"][keep].tolist()
            eval_cb.evaluations_length = ev["ep_lengths"][keep].tolist()
        remaining = max(total - int(state["num_timesteps"]), 0)
        print(f"[train] reanudando desde {state['num_timesteps']} pasos "
              f"(curriculum frac={curr_cb.frac}), faltan {remaining}")
    elif cfg.get("init_model"):
        # afinado: parte de una politica ya entrenada (p. ej. E_pert) con la recompensa nueva
        init = str(cfg["init_model"])
        model = PPO.load(init, env=train_env, tensorboard_log=str(outdir / "tb"), **pc)
        remaining = total
        print(f"[train] afinando desde {init}")
    else:
        if args.resume:
            print("[train] --resume sin punto de guardado: empezando de cero")
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            seed=args.seed,
            tensorboard_log=str(outdir / "tb"),
            policy_kwargs=policy_kwargs,
            **pc,
        )
        # Prior de avance (fase 4): la media inicial de v_cmd se desplaza +0.5
        # (en m/s, o en unidades normalizadas si normalize_actions).
        # Sin esto, las colisiones tempranas empujan la media a v<0 (recortada a 0
        # por el espacio de accion) y la politica queda aparcada para siempre en
        # un optimo local del que PPO no escapa (gradiente nulo en el clip).
        # (no con RL residual: ahi la accion es una correccion y debe empezar en 0)
        if not cfg.get("residual"):
            with torch.no_grad():
                model.policy.action_net.bias[0] += 0.5
        remaining = total
    print(f"[train] condicion={cfg.get('condition')} dr_mode={cfg.get('dr_mode')} "
          f"seed={args.seed} timesteps={total} n_envs={n_envs} vec_env={vec_env} -> {outdir}")
    model.learn(total_timesteps=remaining, callback=callbacks, reset_num_timesteps=not resumed)
    save_checkpoint(model, curr_cb, eval_cb)
    model.save(str(outdir / "ppo_final"))
    train_env.close()
    eval_env.close()
    print(f"[train] OK: {outdir / 'ppo_final.zip'} (mejor: {outdir / 'best_model.zip'})")


if __name__ == "__main__":
    main()
