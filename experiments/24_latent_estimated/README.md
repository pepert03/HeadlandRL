# Experiment 24 · The latent model without the vehicle's true data

**Question:** the latent model from experiment 23 receives the vehicle's 4 true parameters (wheelbase, maximum steering angle and the two delays). If instead it receives those estimated while driving by round eight's particle filter, how much does it lose, and is it still ahead of round eight?

**Background.** Experiment 23 beat round eight in MuJoCo, but with an advantage the real vehicle will not have: knowing its exact parameters. Test requested on 2 December 2026.

## What is measured (fixed on 2 Dec 2026, before launching)

**Nothing is trained.** The same three models from experiment 23 (`runs/latent23`, its policy alone, which was the best), changing only where 4 of its 19 input numbers come from (`latent.py`, option `mu=`):

| Name | Where the vehicle's 4 parameters come from |
|---|---|
| `lat4_pi` | the true ones (already measured in experiment 23) |
| `lat4f_pi` | the mean of round eight's particle filter (`experiments/10_rollout/identifier.py`), as is: 512 particles, observes every step and is refreshed at every decision. Before moving it takes the centre of the range |
| `lat4c_pi` | always the centre of the training range: it knows nothing about the vehicle |

- The vineyard's 3 parameters are still the true ones: on the vehicle they come from the map, and round eight also has them.
- The filter runs with its round-eight settings, untouched. Nothing is tuned with the result in view and there is no second batch.
- **The estimation error is recorded** in each scenario (`episodes.csv`): `filter_err` (mean over the 4 parameters at the end), `err_filter_mean` (mean along the episode) and one per parameter (`err_L`, `err_delta_max`, `err_tau_v`, `err_tau_delta`), in units of the training range (0 = exact, 1 = the whole range). As in round eight, the wheelbase is compared with the effective one.

## What it is compared against

`dev_set_v2`, `mj1` and `mj2` pooled, exact McNemar scenario by scenario. The model is **seed 0**, the one fixed in experiment 23; seeds 1 and 2 are given as description. Usual criterion: **beats** if it completes at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05; **falls short** if it completes fewer with p < 0.05; **ties** otherwise.

- **Q1 · What does not knowing the vehicle cost?** `lat4f_pi` against `lat4_pi` (89.1 %).
- **Q2 · Is it still ahead of the hand-written model?** `lat4f_pi` against `round8` (81.2 %), which is the deciding one, and against `oct_nocorr` (87.0 %). Here neither receives the true vehicle.
- **Q3 · Does estimating help, or is it the same as knowing nothing?** `lat4f_pi` against `lat4c_pi`.
- **Estimation error:** described by parameter and by scenario type, next to the error made by the same filter inside round eight on the same scenarios. No decision rule.
- **If in Q2 it "beats" `round8`,** it is confirmed once on a new exam (`eval_set_v6`, 1 200 scenarios, generated at that point), because `eval_set_v3` was already used with MuJoCo in experiment 23.

**Caveats written before seeing anything:**

- In MuJoCo the vehicle has four wheels, finite grip and slope. The filter fits it to a simpler model, so part of what it estimates compensates for effects that model lacks, and the "error" against the nominal parameter is not clean. In experiment 20 the learned correction already cost points in this physics.
- The latent model was never trained with wrong parameters. If it loses a lot, that will not say estimating is useless, but that this model does not tolerate the error; the fix would be to train it with the estimate, which is another experiment.
- It is still not entirely a comparison between equals: the latent model was trained in MuJoCo and round eight was not.
- Before writing these rules a functional test was run with 10 scenarios from the development set (it completed 6 with the filter, 8 with the true parameters and 5 with the centre). Nothing was changed as a result.

## Result (2 Dec 2026)

**In one line:** without the vehicle's true data the latent model loses 15 points and falls below round eight again. Estimating helps (12 points better than knowing nothing), but this model tolerates the estimation error poorly.

`dev_set_v2`, `mj1` and `mj2` pooled, feasible manoeuvres completed and, in brackets, scenarios with a crash:

| Vehicle parameters | Seed 0 (the fixed one) | Seed 1 | Seed 2 |
|---|---|---|---|
| True (`lat4_pi`) | 89.1 % (6.2 %) | 86.1 % (8.2 %) | 89.1 % (10.3 %) |
| Estimated by the filter (`lat4f_pi`) | 74.3 % (18.2 %) | 70.6 % (24.8 %) | 78.0 % (21.9 %) |
| The centre of the range (`lat4c_pi`) | 62.2 % (20.9 %) | 60.0 % (28.3 %) | 61.5 % (26.8 %) |
| `round8` / `oct_nocorr` | 81.2 % (8.6 %) / 87.0 % (7.9 %) | | |

- **Q1 · What does not knowing the vehicle cost? Falls short, and crashes more.** −14.8 points (19 scenarios for, 178 against, p < 0.0001); crashes from 6.2 % to 18.2 %.
- **Q2 · Is it still ahead of the hand-written model? Falls short, and crashes more.** Against `round8`, −6.9 points (82 / 156, p < 0.0001) and crashes 18.2 % against 8.6 %. Against `oct_nocorr`, −12.7 points. With the other seeds, −10.6 and −3.2 against `round8`: it does not catch up in any. There is no confirmation and no new exam.
- **Q3 · Does estimating help? Yes: beats.** +12.1 points against the centre of the range (187 / 57, p < 0.0001) and slightly fewer crashes (p = 0.037). Knowing nothing costs 26.9 points.

**The estimation error** (median per scenario, `mj1` and `mj2`; 0 = exact, 1 = the whole training range):

| | Mean of the 4 | Wheelbase | Maximum steering | Speed delay | Steering delay |
|---|---|---|---|---|---|
| At the end of the manoeuvre | 0.099 | 0.208 | 0.027 | 0.027 | 0.061 |

- Along the manoeuvre the mean error is 0.119: at the start the filter knows nothing.
- **The error is almost entirely in the wheelbase** (a fifth of the range). Maximum steering and the delays come out well.
- The same filter inside round eight makes the same error on these scenarios (0.097): the estimate is equally good or bad; what changes is how much it affects each one.
- **The error explains the loss.** Ordering the scenarios by error: in the third with least error (below 0.07) it completes 92.5 % (93.9 % with the true parameters); in the middle third, 76.8 % (90.8 %); in the third with most error (above 0.12), 53.6 % (82.7 %).

**By scenario type** (true / filter / centre / `round8`): `id` 89.6 / 73.8 / 62.9 / 80.0 %; `ood_geometry` 97.9 / 88.7 / 84.5 / 93.7 %; `ood_dynamics` 75.9 / 65.6 / 54.0 / 70.1 %; `ood_joint` 92.4 / 89.8 / 64.4 / 89.0 %; `feasibility_edge` 84.4 / 27.1 / 5.2 / 61.5 %. Where it collapses most is in the scenarios at the limit of feasibility, which do not forgive a badly estimated vehicle.

**Something unexpected: with sensor noise it hardly loses anything** (condition `mj1s`, descriptive):

| Condition | True | Filter | `round8` |
|---|---|---|---|
| `mj0` | 90.3 % | 75.4 % | 89.9 % |
| `mj1` | 91.1 % | 75.8 % | 88.8 % |
| `mj2` | 87.2 % | 72.8 % | 73.6 % |
| `mj1s` (like `mj1`, with sensor noise) | 91.2 % | 89.8 % | 92.7 % |

- In `mj1s` it loses 1.4 points instead of 15, and in all three seeds (89.8 / 82.9 / 89.4 % against 91.2 / 86.2 / 91.6 %).
- The only difference in the filter is that there it is told the sensors are noisy (`sens=1`), and with that it allows more discrepancy between what it sees and what it predicts. The wheelbase error drops from 0.18 to 0.11.
- **Post-hoc interpretation, unverified:** without that margin, the filter is too strict for MuJoCo. It attributes to the vehicle (above all to the wheelbase) the differences between this physics and its simple model. Always giving it that margin would be a tuning change chosen with the result in view: it calls for a separate experiment with its own confirmation on a new exam.

**What this result does and does not say**

- The result of experiment 23 depended on knowing the exact vehicle. Without that, round eight is still better in this physics.
- It does not say the route is closed: the model was never trained with wrong parameters. Two untested fixes remain: training it on the estimate (or on noisy parameters), and the filter margin.

## Usage

```bash
sbatch --job-name=lat24 --array=0-5 --export=ALL,TASKS=cluster/tasks/lat24_dev.txt cluster/task_batch.sbatch
```

The exams are stored in `runs/latent21/lat4f_pi_s<n>/` and `runs/latent21/lat4c_pi_s<n>/`.
