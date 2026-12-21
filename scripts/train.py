"""PPO training for one experimental condition (step A: dr_mode=fixed).

Usage:
  uv run python scripts/train.py --config configs/train_A.yaml --seed 0
  uv run python scripts/train.py --config configs/train_A.yaml --seed 1 --timesteps 50000
  uv run python scripts/train.py --config configs/train_B.yaml --seed 0 --resume
Saves to runs/<condition>/seed_<seed>/: ppo_final.zip, best_model.zip, tensorboard.
Every `checkpoint_freq` steps (200k by default) it saves the model and the
curriculum state in checkpoints/; with --resume training continues from there if interrupted.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import headland_rl  # noqa: F401 (registers HeadlandTurn-v0 in Gymnasium)
from headland_rl.config import build_env, load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_A.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None, help="overrides n_envs from the config")
    ap.add_argument("--vec-env", choices=["dummy", "subproc"], default=None,
                    help="overrides vec_env from the config")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the last checkpoint of this run (if any)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # paths with {seed} (init_model, student_obs): resolved for this seed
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
    # Fixed validation to choose best_model (see ValidationCallback). `validation: {legacy: true}` restores
    # the old choice (mean reward over n_eval_episodes scenarios redrawn at each evaluation).
    vc = cfg.get("validation", {})
    vc = vc if isinstance(vc, dict) else ({"legacy": True} if vc is False else {})
    val_eps: list[tuple[int, dict]] = []
    if not vc.get("legacy"):
        val_seed = int(vc.get("seed", 4242))
        if cfg.get("scenario_library"):
            from headland_rl.envs.library import ScenarioLibrary

            n_lib = len(ScenarioLibrary(cfg["scenario_library"]))
            val_idx = np.random.default_rng(val_seed).choice(
                n_lib, size=min(int(vc.get("n", 200)), n_lib // 5), replace=False)
            # those scenarios are held out from training: best_model is chosen on unpractised scenarios
            cfg["library_exclude"] = sorted(int(i) for i in val_idx)
            val_eps = [(val_seed + k, {"scenario": int(i)}) for k, i in enumerate(val_idx)]
        else:
            val_eps = [(val_seed + k, {}) for k in range(int(vc.get("n", cfg.get("n_eval_episodes", 10))))]
    # resolved configuration, to examine with the same settings (e.g. the A-RMA student)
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

    # A 64x64 MLP runs faster with 1 thread: with several, splitting work across
    # threads costs more than the computation and competes with the SubprocVecEnv processes
    torch.set_num_threads(int(cfg.get("torch_threads", 1)))

    class CurriculumCallback(BaseCallback):
        """Curriculum of the rollout environment (tolerances, speed, gear, backplay).

        Only touches the training environment; evaluation (EvalCallback)
        always uses the strict values, which are the real metric. It is
        updated once per rollout (not per step): with SubprocVecEnv each
        call is a round trip to all processes.

        mode=linear: frac = steps taken / steps (advances whether it learns or not).
        mode=adaptive: frac rises by `step` only when the success of episodes
        starting at the backplay frontier exceeds `threshold` (with at least
        `min_episodes`); otherwise the policy keeps practising that stretch.
        With `back_threshold`, if success stays below it for `patience`
        consecutive measurements, the frontier moves back one `step` to a stretch
        already mastered (without this, one step A seed got stuck and forgot the manoeuvre).
        `phys_frac` sets the physical conditions (tolerances, speed, gear);
        in adaptive it defaults to 1.0 = the real ones, so that what is learned on each
        stretch carries over unchanged to evaluation. In linear they follow frac.
        """

        def __init__(self, cc: dict, verbose: int = 0):
            super().__init__(verbose)
            self.mode = cc.get("mode", "linear")
            self.steps = max(int(cc.get("steps", 300_000)), 1)
            self.step = float(cc.get("step", 0.025))
            self.threshold = float(cc.get("threshold", 0.6))
            self.min_episodes = int(cc.get("min_episodes", 100))
            self.back_threshold = cc.get("back_threshold")  # None = only moves forward
            self.patience = int(cc.get("patience", 5))
            self.low = 0
            self.phys_frac = cc.get("phys_frac", 1.0 if self.mode == "adaptive" else None)
            # frac0: starting point of the curriculum (1.0 when fine-tuning an already trained policy)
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

    class AdaptiveKLCallback(BaseCallback):
        """Learning rate adapted to the actual size of each update (`kl_adaptive: <target KL>`).

        This is the RSL-RL / legged_gym rule: if the last update moved the policy by more than twice the target
        KL, the learning rate is divided by 1.5; if it moved it by less than half, it is multiplied by 1.5
        (between lr_min and lr_max). It is needed when normalising the reward (experiment 14): without
        normalisation, the huge critic gradient indirectly shrank the policy step; once that brake is removed,
        with the usual step the policy moves too much in each update and exploration collapses.
        """

        def __init__(self, kl: float, lr_min: float = 1e-5, lr_max: float = 1e-3):
            super().__init__()
            self.kl, self.lr_min, self.lr_max = float(kl), float(lr_min), float(lr_max)
            self.lr = None

        def _on_training_start(self) -> None:
            if self.lr is None:  # when resuming, the saved model already carries the last learning rate
                self.lr = float(self.model.learning_rate)

        def _on_rollout_start(self) -> None:
            # train/approx_kl from the previous update is still in the logger: it is dumped after collection
            kl = self.logger.name_to_value.get("train/approx_kl")
            if kl is not None:
                if kl > 2.0 * self.kl:
                    self.lr = max(self.lr / 1.5, self.lr_min)
                elif kl < 0.5 * self.kl:
                    self.lr = min(self.lr * 1.5, self.lr_max)
            lr = float(self.lr)
            self.model.learning_rate = lr
            self.model.lr_schedule = lambda _: lr
            self.logger.record("train/adaptive_lr", lr)

        def _on_step(self) -> bool:
            return True

    class StdFloorCallback(BaseCallback):
        """Exploration floor (`std_min: x`): after each update, the spread of the commands does not fall below x.

        Without reward normalisation, the spread (gSDE log_std) barely moved during the whole training
        (0.33 -> 0.21). With it, Adam drives it down to 0.01 in a few hundred updates and the policy
        stops exploring (experiment 14). The floor lets it learn, but not collapse.
        """

        def __init__(self, std_min: float):
            super().__init__()
            self.log_min = float(np.log(std_min))

        def _on_rollout_start(self) -> None:
            with torch.no_grad():
                self.model.policy.log_std.clamp_(min=self.log_min)

        def _on_step(self) -> bool:
            return True

    class CheckpointCallback(BaseCallback):
        """Saves model + curriculum and evaluation state every `freq` steps.

        Allows resuming with --resume if training is interrupted (e.g. by
        running out of memory). Atomic write: saved to a temporary file and
        renamed, so that an interruption halfway does not leave a broken checkpoint.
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

    class ValidationCallback(BaseCallback):
        """Chooses best_model by SUCCESS on a FIXED set of episodes, every `every` steps and at the end.

        Previously it was chosen by the mean reward over n_eval_episodes (20) scenarios redrawn at
        each evaluation: with over a hundred evaluations per training run, the luckiest checkpoint
        partly won. Now all evaluations use the same episodes (same scenario, same start and same
        unmodelled dynamics), held out from training if they come from the library.
        Highest success wins; on equal success, highest reward.
        """

        def __init__(self, envs: list, episodes: list, every: int, outdir: Path):
            super().__init__()
            self.envs, self.episodes, self.every, self.outdir = envs, episodes, int(every), outdir
            self.best_success, self.best_mean_reward = -1.0, -np.inf
            self.evaluations_timesteps, self.evaluations_results = [], []
            self.evaluations_length, self.evaluations_success = [], []
            self.last = 0

        def _on_training_start(self) -> None:
            self.last = self.num_timesteps

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last >= self.every:
                self.last = self.num_timesteps
                self.validate()
            return True

        def validate(self) -> None:
            rew, length, ok = run_validation(self.model, self.envs, self.episodes)
            self.evaluations_timesteps.append(int(self.num_timesteps))
            self.evaluations_results.append(rew.tolist())
            self.evaluations_length.append(length.tolist())
            self.evaluations_success.append(ok.tolist())
            np.savez(self.outdir / "evaluations.npz", timesteps=self.evaluations_timesteps,
                     results=self.evaluations_results, ep_lengths=self.evaluations_length,
                     successes=self.evaluations_success)
            s, r = float(ok.mean()), float(rew.mean())
            self.logger.record("eval/success_rate", s)
            self.logger.record("eval/mean_reward", r)
            print(f"[val] {self.num_timesteps} steps: success {s:.3f}, reward {r:.1f} "
                  f"({len(self.episodes)} fixed episodes)", flush=True)
            if (s, r) > (self.best_success, self.best_mean_reward):
                self.best_success, self.best_mean_reward = s, r
                self.model.save(str(self.outdir / "best_model"))

    def run_validation(model, envs: list, episodes: list):
        """Reward, steps and success of each episode (seed, reset options) with the deterministic policy."""
        pend = list(range(len(episodes)))[::-1]
        act_ep: list = [None] * len(envs)
        obs: list = [None] * len(envs)
        rew, length = np.zeros(len(episodes)), np.zeros(len(episodes), dtype=int)
        ok = np.zeros(len(episodes), dtype=bool)

        def start(i: int) -> None:
            act_ep[i] = pend.pop() if pend else None
            if act_ep[i] is not None:
                seed, opts = episodes[act_ep[i]]
                obs[i], _ = envs[i].reset(seed=seed, options=dict(opts))

        for i in range(len(envs)):
            start(i)
        while any(e is not None for e in act_ep):
            live = [i for i, e in enumerate(act_ep) if e is not None]
            actions, _ = model.predict(np.stack([obs[i] for i in live]), deterministic=True)
            for a, i in zip(actions, live):
                o, r, term, trunc, info = envs[i].step(a)
                e = act_ep[i]
                rew[e] += r
                length[e] += 1
                if term or trunc:
                    ok[e] = bool(info["success"]) and not info["collided"]
                    start(i)
                else:
                    obs[i] = o
        return rew, length, ok

    def save_checkpoint(model, curr, ev) -> None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(ckpt_dir / "last_tmp"))
        state = {
            "num_timesteps": int(model.num_timesteps),
            "curriculum": {"frac": curr.frac, "low": curr.low, "n": curr.n, "ok": curr.ok},
            "best_mean_reward": float(ev.best_mean_reward),
            "best_success": float(getattr(ev, "best_success", -1.0)),
        }
        (ckpt_dir / "state_tmp.json").write_text(json.dumps(state, indent=1))
        if cfg.get("norm_reward"):  # normalised-reward statistics, to resume with the same ones
            train_env.save(str(ckpt_dir / "vecnormalize_tmp.pkl"))
            os.replace(ckpt_dir / "vecnormalize_tmp.pkl", vn_path)
        os.replace(ckpt_dir / "last_tmp.zip", ckpt_dir / "last.zip")
        os.replace(ckpt_dir / "state_tmp.json", ckpt_dir / "state.json")

    # subproc: one process per environment (uses several cores); dummy: all in this process
    vec_cls = SubprocVecEnv if vec_env == "subproc" else DummyVecEnv
    train_env = vec_cls(
        [lambda r=r: Monitor(build_env(cfg, args.seed + 1000 + r)) for r in range(n_envs)]
    )
    # Normalised reward (experiment 14): VecNormalize ONLY on the reward, with the same discount as
    # PPO. Observations are not touched here (they are scaled inside the network with ppo.norm_obs), so neither
    # validation nor the exam change. Monitor is inside: logs remain in unnormalised reward.
    vn_path = ckpt_dir / "vecnormalize.pkl"
    if cfg.get("norm_reward"):
        from stable_baselines3.common.vec_env import VecNormalize

        if args.resume and (ckpt_dir / "last.zip").exists() and vn_path.exists():
            train_env = VecNormalize.load(str(vn_path), train_env)
        else:
            train_env = VecNormalize(train_env, norm_obs=False, norm_reward=True, clip_reward=10.0,
                                     gamma=float((cfg.get("ppo") or {}).get("gamma", 0.99)))
    if val_eps:
        # validation environments: in the main process, without curriculum (real conditions) and with the whole
        # library available (the episodes fix their scenario)
        val_envs = [build_env(cfg, 10_000 + args.seed + r, library_exclude=None)
                    for r in range(min(int(vc.get("envs", 8)), len(val_eps)))]
        eval_env = None
        eval_cb = ValidationCallback(val_envs, val_eps, int(vc.get("every", 320_000)), outdir)
    else:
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
    callback_list = [curr_cb, eval_cb, CheckpointCallback(ckpt_freq, curr_cb, eval_cb)]
    if cfg.get("kl_adaptive"):
        callback_list.append(AdaptiveKLCallback(float(cfg["kl_adaptive"])))
    if cfg.get("std_min"):
        callback_list.append(StdFloorCallback(float(cfg["std_min"])))
    callbacks = CallbackList(callback_list)

    pc = dict(cfg.get("ppo", {}))
    policy_kwargs = {"net_arch": pc.pop("net_arch", [64, 64])}
    if "log_std_init" in pc:
        policy_kwargs["log_std_init"] = pc.pop("log_std_init")
    if "share_features_extractor" in pc:  # separate extractors for policy and critic
        policy_kwargs["share_features_extractor"] = bool(pc.pop("share_features_extractor"))
    # Experiment 14: inputs scaled to [-1, 1] inside the network and LayerNorm in the hidden layers.
    # When off (default), the policy is the usual MlpPolicy.
    policy_cls: object = "MlpPolicy"
    if pc.pop("norm_obs", False):
        from headland_rl.networks import ObsScaler

        assert not cfg.get("privileged_latent"), "norm_obs and privileged_latent use the same slot in the network"
        policy_kwargs["features_extractor_class"] = ObsScaler
    if pc.pop("layer_norm", False):
        from headland_rl.networks import ActorCriticLN

        policy_cls = ActorCriticLN
    if cfg.get("privileged_latent"):
        # oracle E_lat (original RMA): the privileged vector goes through a learned
        # encoder to a summary z before the policy
        from headland_rl.adaptation import BASE_DIM, LatentExtractor

        policy_kwargs["features_extractor_class"] = LatentExtractor
        policy_kwargs["features_extractor_kwargs"] = {
            "priv_dim": int(train_env.observation_space.shape[0]) - BASE_DIM,
            "z_dim": int(cfg["privileged_latent"])}
    resumed = args.resume and (ckpt_dir / "last.zip").exists()
    if resumed:
        # Resume: model, curriculum, best reward and evaluation history.
        # Not bit-for-bit identical to an uninterrupted run (the RNG state is not saved).
        state = json.loads((ckpt_dir / "state.json").read_text())
        model = PPO.load(str(ckpt_dir / "last.zip"), env=train_env,
                         tensorboard_log=str(outdir / "tb"))
        for k, v in state["curriculum"].items():
            setattr(curr_cb, k, v)
        eval_cb.best_mean_reward = state["best_mean_reward"]
        if val_eps:
            # a checkpoint older than the fixed validation has no recorded success: the first
            # validation replaces its best_model
            eval_cb.best_success = float(state.get("best_success", -1.0))
        if (outdir / "evaluations.npz").exists():
            ev = np.load(outdir / "evaluations.npz")
            keep = ev["timesteps"] <= state["num_timesteps"]
            if not val_eps or "successes" in ev.files:  # (the old history is not valid for the fixed validation)
                eval_cb.evaluations_timesteps = ev["timesteps"][keep].tolist()
                eval_cb.evaluations_results = ev["results"][keep].tolist()
                eval_cb.evaluations_length = ev["ep_lengths"][keep].tolist()
                if val_eps:
                    eval_cb.evaluations_success = ev["successes"][keep].tolist()
        remaining = max(total - int(state["num_timesteps"]), 0)
        print(f"[train] resuming from {state['num_timesteps']} steps "
              f"(curriculum frac={curr_cb.frac}), {remaining} remaining")
    elif cfg.get("init_model"):
        # fine-tuning: starts from an already trained policy (e.g. E_pert) with the new reward
        init = str(cfg["init_model"])
        model = PPO.load(init, env=train_env, tensorboard_log=str(outdir / "tb"), **pc)
        remaining = total
        print(f"[train] fine-tuning from {init}")
    else:
        if args.resume:
            print("[train] --resume without a checkpoint: starting from scratch")
        model = PPO(
            policy_cls,
            train_env,
            verbose=1,
            seed=args.seed,
            tensorboard_log=str(outdir / "tb"),
            policy_kwargs=policy_kwargs,
            **pc,
        )
        # Forward prior (phase 4): the initial mean of v_cmd is shifted by +0.5
        # (in m/s, or in normalised units if normalize_actions).
        # Without this, early collisions push the mean to v<0 (clipped to 0
        # by the action space) and the policy stays parked forever in
        # a local optimum PPO cannot escape (zero gradient in the clip).
        # (not with residual RL: there the action is a correction and must start at 0)
        if not cfg.get("residual"):
            with torch.no_grad():
                model.policy.action_net.bias[0] += 0.5
        remaining = total
    print(f"[train] condition={cfg.get('condition')} dr_mode={cfg.get('dr_mode')} "
          f"seed={args.seed} timesteps={total} n_envs={n_envs} vec_env={vec_env} -> {outdir}")
    model.learn(total_timesteps=remaining, callback=callbacks, reset_num_timesteps=not resumed)
    # If the adaptive curriculum has not reached the end (about 1 in 10 runs gets stuck mid-manoeuvre),
    # training continues for an extra fraction of the steps: `curriculum: {..., extend_if_stuck: 0.5}`.
    # With --resume on a finished but stuck run, it does only that extension.
    ext = float((cfg.get("curriculum") or {}).get("extend_if_stuck", 0.0))
    if ext > 0 and curr_cb.mode == "adaptive" and curr_cb.frac < 1.0 - 1e-9:
        extra_steps = int(ext * total)
        print(f"[train] the curriculum got stuck at {curr_cb.frac:.3f}: {extra_steps} more steps", flush=True)
        model.learn(total_timesteps=extra_steps, callback=callbacks, reset_num_timesteps=False)
        print(f"[train] after the extension, curriculum at {curr_cb.frac:.3f}", flush=True)
    if val_eps:
        # the final policy also competes, so there is always a best_model even if training is short
        eval_cb.validate()
    save_checkpoint(model, curr_cb, eval_cb)
    model.save(str(outdir / "ppo_final"))
    train_env.close()
    if eval_env is not None:
        eval_env.close()
    print(f"[train] OK: {outdir / 'ppo_final.zip'} (best: {outdir / 'best_model.zip'})")


if __name__ == "__main__":
    main()
