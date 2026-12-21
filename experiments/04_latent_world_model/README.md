# 04 · Latent world model: safety shield and planning

**Idea.** A learned **world model** that imagines the future in a latent space. The latent state comes from the current observation, the map geometry and the 32-step history, without the true vehicle, so it is deployable. It steps forward with the actions and has two heads: **collision risk** and **error with respect to the goal**. Two uses are tested with it:

1. **Shield** (`shield.py`): F_pert proposes an action and the model imagines 1 s holding it. If the predicted risk exceeds a threshold, the safest alternative closest to the proposal is chosen.
2. **MPPI planning** (`mppi.py`): no policy. It samples action sequences, simulates them in the latent space and executes the first action of the best one (PLDM / V-JEPA 2-AC style, at a tiny scale).

**Why now (10 Nov 2026).** The JEPA alarm of experiment 02 does not anticipate collisions (AUC 0.53), and neither does the real-motion alarm (0.50). Here the collision risk is learned directly, conditioned on the actions.

## Steps

| # | Script | What it does |
|---|---|---|
| 1 | `collect_data.py` | E_pert (with the true μ) and F_pert drive on the training library, with per-episode noise (σ ∈ {0; 0.1; 0.2; 0.4}) and unmodelled dynamics from level 0 to 1. 4 seeds × 1 M steps. Stores only base obs + μ and action: `data.py` rebuilds the history (checked: identical to the environment's). |
| 2 | `train_model.py` | 10-step unrolling: latent loss with an EMA target, collision and goal. The terminal step counts (so it sees the collisions). Validates on the 10 % of held-out episodes. |
| 3 | `choose_threshold.py` | Shield threshold chosen on the training library (400 scenarios, level 0.5, F_pert seeds 0–2; thresholds 0.3 / 0.5 / 0.7 / 0.9; 1 = no shield). |
| 4 | `evaluate_regimes.py` | Exam with `--model shield:...` (F_pert seeds 0–9, levels 0 / 0.5 / 1) and `--model mppi:...`. |

Cluster chain: `world_data.sbatch` → `world_model.sbatch` → `world_calibrate.sbatch` → `choose_threshold.py` → `world_exam.sbatch`; and `world_mppi.sbatch` after the model.

## Criteria (fixed before the exam)

- **Model:** it anticipates collisions if the AUC of "collides in the next second" (10 steps) on held-out episodes is ≥ 0.75. Comparison: JEPA alarm 0.53 and physical alarm 0.50 (experiment 02).
- **Shield:** it improves if F_pert + shield beats F_pert in success on feasible scenarios (Welch, p < 0.05) at some level without getting worse at any. A secondary result is whether it reduces collisions.
- **MPPI:** exploratory. It is compared with F_pert and with the classical method, and the time per step is measured with the Twizy's computer in mind.

## Results (10 Nov 2026)

- **Model:** meets the criterion. On held-out episodes, the collision AUC is 0.94 at 1 step, 0.94 at 0.5 s, **0.94 at 1 s** and 0.98 at 2 s. Position error at 1 s: 4.4 cm and 1.8°. Trained in 21 min (30,000 iterations, 4 threads; with 32 threads it ran about 40 times slower).
- **Shield:** does not improve. Calibration on the library, level 0.5, F_pert seeds 0–2:

  | risk | h | success | collisions | intervened steps per episode |
  |---|---|---|---|---|
  | no shield | – | **70.2 %** | 28.6 % | 0 |
  | 0.9 | 10 | 68.1 % | 25.8 % | 14.3 |
  | 0.9 | 5 | 67.2 % | 30.3 % | 7.7 |
  | 0.9 | 3 | 67.7 % | 30.5 % | 5.2 |
  | 0.7 | 10 / 5 / 3 | 60.2 / 61.9 / 62.5 % | 28.4 / 33.4 / 35.0 % | 28.8 / 16.0 / 10.8 |
  | 0.5 | 10 / 5 / 3 | 55.2 / 56.7 / 58.8 % | 29.7 / 36.8 / 37.6 % | 40.4 / 24.8 / 17.1 |
  | 0.3 | 10 | 49.5 % | 32.0 % | 55.7 |

  The rule chooses "no shield", so there is no exam. With h = 10 it trades collisions for time-outs. With a short h, the alternatives (full lock or reversing) collide by themselves.
- **MPPI** (N = 256, T = 20, full exam): 0 % success at all three levels, with 98 % time-outs. It ends 9.5 m from the goal after covering 4.2 m (F_pert covers 14 m). A long-horizon cost is needed.

## Second round (10 Nov, night)

**Risk scale.** In training, collisions (0.16 % of the steps) weigh ~630 times more (`pos_weight`). That is why the model's risk is inflated: the true probability is approximately sigmoid(logit(r) − 6.45). Approximate equivalences:

| r | 0.9 | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|---|
| True probability | ~1.5 % | ~14 % | ~61 % | ~94 % |

The thresholds of the first shield calibration (0.3–0.9) were too low: it intervened with almost no danger.

- **Shield, repeated:** thresholds 0.99 / 0.999 / 0.9999 with h = 10 and h = 3, with the same selection rule (`choose_threshold.py`, on the library). If it beats "no shield", it is examined (`world_exam.sbatch`).
- **Stop alarm** (`stop_alarm.py`): F_pert drives; if the risk imagined while holding the command exceeds the threshold for `patience` (patience) steps, the vehicle stops and stays stopped (the operator is alerted). The signal is the logit, to avoid saturating in float32.
  - Grid on the library (level 0.5, F_pert seeds 0–2): h ∈ {3, 5, 10}, r ∈ {0.99; 0.999; 0.9999}, patience ∈ {1, 3}.
  - Rule (`choose_stop.py`): among the settings with ≤ 5 % unnecessary stops (F_pert alone completed the manoeuvre and with the alarm it did not), the one that avoids the most collisions.
  - **Criterion:** useful if it reduces F_pert's collisions at all three exam levels (Welch, p < 0.05) with ≤ 5 % unnecessary stops on average (`analyse_stop.py`).
  - **AUC as in experiment 02** (`surprise.py --monitor world`, h = 10, warning 1 s ahead): to compare with the JEPA alarm (0.53) and the physical one (0.50).
- Chain: `stop_calibrate.sbatch` → `choose_stop.py` → `stop_exam.sbatch`; `monitor_world.sbatch`; `world_calibrate.sbatch` (H, RISKS) → `choose_threshold.py` → `world_exam.sbatch`.

## Second-round results (11 Nov 2026)

- **Stop alarm: meets the criterion.**
  - Calibration (library, level 0.5, seeds 0–2; `choose_stop.py`): with r = 0.9999 it never fires; with 0.999 it avoids at most 8 % of the collisions; with 0.99 and h = 10 it avoids 61 % with 3.9 % unnecessary stops. Chosen: **r = 0.99, h = 10, patience 1**.
  - Exam (`analyse_stop.py`, 10 seeds). Collisions over all scenarios; success over the feasible ones:

    | Level | Collisions F_pert → alarm | p | Success F_pert → alarm | p | Unnecessary stops | Infeasible without collision |
    |---|---|---|---|---|---|---|
    | 0 | 39.5 % → **16.2 %** | 1.3e-5 | 58.1 % → 56.1 % | 0.69 | 3.6 % | 7.2 % → 91.0 % |
    | 0.5 | 41.0 % → **17.4 %** | 7.1e-6 | 57.9 % → 56.6 % | 0.77 | 2.4 % | 4.8 % → 84.1 % |
    | 1 | 43.3 % → **18.4 %** | 4.7e-6 | 53.2 % → 51.6 % | 0.70 | 3.1 % | 6.6 % → 83.8 % |

  - It fires in 28–31 % of the episodes; in them F_pert alone was going to collide in 90–93 % and to complete in 6–9 %. Lead time before the collision: median 0.9 s (p25–p75: 0.7–1.1 s; ≥ 1 s in 40 %). Check: the episodes without an alarm are identical to F_pert's (0 differences).
  - AUC with the protocol of experiment 02 (`F_pert_world`, 10 seeds): collision with 1 s warning **0.633 ± 0.046** (JEPA 0.528, physical 0.501); infeasible scenario 0.868 ± 0.045 (0.713 and 0.497); unmodelled perturbation 0.543 ± 0.011 (physical, 0.840).
- **Recalibrated shield: does not improve.**
  - Calibration (library): r = 0.99 → 70.08 % (h = 10) and 70.17 % (h = 3); r = 0.999 and 0.9999 → 70.17 %, the same as without the shield (70.17 %). `choose_threshold.py` chose 0.999 / h = 10 on a tie, so it was examined.
  - Exam (`analyse_stop.py --cond shield`): identical to F_pert at all three levels (same success and collisions, p = 1). It intervenes in 9–11 % of the episodes, in which F_pert was going to collide in 98 %, but it avoids none.
- **Conclusion:** the model is useful for warning and stopping, not for correcting the driving. The alarm fires earlier (r = 0.99) and leaves the vehicle stopped; the shield only intervenes at very high risk and hands control back to F_pert.

## Risks

- With 20 s horizons, pure MPPI probably will not reach the goal. That is why the cost uses the distance-to-goal head and a short horizon with replanning.
- The shield imagines while holding the action for 1 s; the real policy would change it. If the risk with the held action does not discriminate well, the shield will over-intervene.
- A single world model (seed 0) for the 10 F_pert seeds.
