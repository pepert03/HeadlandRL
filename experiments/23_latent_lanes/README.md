# Experiment 23 · The latent model also trained with skips of 5 and 6 rows

**Question:** is the latent model's failure in unseen vineyards closed just by practising skips of more rows?

**Background.** The breakdown done when closing experiment 22 showed that the latent model performs like the planner with wider rows or headlands (91–100 %) and collapses only when skipping 5 or 6 rows (3–18 %, against 98 %), whereas in training it skips 4 at most. Test requested on 1 December 2026.

## What is trained (fixed on 1 Dec 2026, before launching)

The small model from experiment 21, second batch (`lat2`: 128-wide layers, on CPU, deciding every 0.5 s), with **a single difference: the library of training scenarios.**

- **New library `joint_c6_v1`:** generated like `joint_v1` (2 000 candidates, same vehicle, row and headland ranges, guide paths of at most 5 segments), except that the number of rows skipped is drawn between 1 and 6 instead of between 1 and 4. Seed 23, different from those of the exams.
- **Nothing else changes:** not the model code, the input, the reward or the exam. The number of rows still reaches it clipped to 4; the distance to the goal, which is what changes with more rows, is already in the input. The demonstrations come from policies that never skipped more than 4 rows.
- **Budget:** 3 seeds, one 5.3-hour job each, final model. **No extension and no second batch.**
- **Known in advance:** a third of the episodes will be 5–6 rows, so there is a third less practice on the usual cases, and those manoeuvres are longer.

## What it is compared against

`dev_set_v2`, conditions `mj1` and `mj2` pooled, exact McNemar scenario by scenario, median seed by completed manoeuvres. New models: `lat4_plan` and `lat4_pi` (`runs/latent23`). The "new model" in the questions is the better of the two by its median seed over the whole set.

Criterion, the usual one: **beats** if it completes at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05; **falls short** if it completes fewer with p < 0.05; **ties** otherwise.

- **Q1 · Is the failure closed?** In the 5–6 row scenarios of `ood_geometry` and `ood_joint` (236 feasible cases across the two conditions), the new model against `lat2_pi` (15.7 % there; `round8`, 89.8 %). The remaining gap to `oct_nocorr` (94.5 % there) is also reported, with the same criterion.
- **Q2 · At the expense of everything else?** In the remaining scenarios (4 rows or fewer), the new model against `lat2_pi` (88.8 % there; `round8`, 78.8 %; `oct_nocorr`, 84.8 %). Here a tie or a small loss is expected.
- **Q3 · And overall?** Over the whole set, against `lat2_pi` (72.7 %), `round8` (81.2 %) and `oct_nocorr` (87.0 %).
- **If in Q3 it "beats" `round8`,** it is confirmed once on `eval_set_v3` with `mj1` and `mj2`.

**Caveats written before seeing anything:**

- The hypothesis came from looking at this same development set. The experiment tests a fix; it does not discover anything new in it.
- With this library, skipping 5–6 rows is no longer "unseen". A good result will say that the failure was one of training coverage, not that the model generalises to what it has not practised. What remains unseen are the wider rows and headlands.
- The development-set scenarios are not in the library (different seed), but they come from the same generator.

**Launched on 2 Dec 2026** (library 12251328, training 12251329, exams 12251330, chained).

## Development result (2 Dec 2026)

**In one line:** the failure is closed completely, at almost no cost elsewhere, and the latent model now beats round eight on the development set.

The `joint_c6_v1` library came out with 1 963 scenarios (out of 2 000 candidates). All three training runs and the exams finished correctly. Training curve in the last hour: 91 %, 90 % and 92 %. `dev_set_v2`, `mj1` and `mj2` pooled, feasible manoeuvres completed and, in brackets, scenarios with a crash:

| Model | All | 5–6 rows | Rest |
|---|---|---|---|
| `lat4_pi`, seed 0 (median) | 89.1 % (6.2 %) | 97.9 % (0.4 %) | 86.6 % (7.7 %) |
| `lat4_pi`, seed 1 | 86.1 % (8.2 %) | 92.4 % (4.7 %) | 84.4 % (9.1 %) |
| `lat4_pi`, seed 2 | 89.1 % (10.3 %) | 94.9 % (3.0 %) | 87.5 % (12.1 %) |
| `lat4_plan`, seed 0 (median) | 85.4 % (11.2 %) | 90.3 % (3.0 %) | 84.0 % (13.3 %) |
| `lat4_plan`, seed 1 | 83.8 % (15.6 %) | 91.5 % (4.2 %) | 81.6 % (18.4 %) |
| `lat4_plan`, seed 2 | 86.4 % (13.6 %) | 94.1 % (3.4 %) | 84.2 % (16.1 %) |
| `lat2_pi` (experiment 21) | 72.7 % (16.8 %) | 15.7 % (50.8 %) | 88.8 % (8.4 %) |
| `round8` | 81.2 % (8.6 %) | 89.8 % (4.7 %) | 78.8 % (9.5 %) |
| `oct_nocorr` | 87.0 % (7.9 %) | 94.5 % (3.0 %) | 84.8 % (9.1 %) |

The new model is `lat4_pi`. Its seeds 0 and 2 tie on completed manoeuvres (957 of 1 074 both); seed 0, the one the ordering leaves in the middle, is taken as the median. It crashes less than seed 2 (6.2 % against 10.3 %), so the crash comparisons depend on that choice; the manoeuvre comparisons do not.

- **Q1 · Is the failure closed? Yes: beats.** In 5–6 rows, 97.9 % against 15.7 % for `lat2_pi` (195 scenarios for, 1 against) and crashes from 50.8 % to 0.4 %. Against `oct_nocorr`, ties (+3.4 points, p = 0.08); against `round8`, beats (+8.1, p = 0.0002).
- **Q2 · At the expense of everything else? Falls short, narrowly.** In the rest, 86.6 % against 88.8 % (−2.1 points, 26 / 44, p = 0.041), without crashing more. This is the expected cost of sharing the practice. Even so, there it beats `round8` (+7.9, p < 0.0001) and ties with `oct_nocorr` (+1.8, p = 0.21).
- **Q3 · And overall?** Beats `lat2_pi` (+16.4 points, p < 0.0001; crashes 6.2 % against 16.8 %). **Beats `round8`** (+7.9 points, 137 / 52, p < 0.0001; crashes 6.2 % against 8.6 %, fewer, p = 0.023). Ties with `oct_nocorr` (+2.1 points, 83 / 60, p = 0.065).
- **Imagining while driving still does not help:** `lat4_plan` against `lat4_pi`, seed 0: −3.7 points (p = 0.0002) and more crashes.

By scenario type (`lat4_pi` seed 0 / `lat2_pi` / `round8` / `oct_nocorr`): `id` 89.6 / 92.9 / 80.0 / 85.8 %; `ood_geometry` 97.9 / 55.9 / 93.7 / 98.3 %; `ood_dynamics` 75.9 / 78.1 / 70.1 / 80.8 %; `ood_joint` 92.4 / 52.1 / 89.0 / 92.8 %; `feasibility_edge` 84.4 / 90.6 / 61.5 / 63.5 %.

In the 5–6 row scenarios that also have a row or headland wider than trained (172 cases), it completes 97.7 %: that combination is genuinely new to it and it solves it.

**What this result does not say** (caveats written before launching, which still hold): the hypothesis came from this same set, and skipping 5–6 rows is no longer "unseen". The comparison with `round8` is not between equals either: the latent model is trained in MuJoCo and receives the true parameters of the vehicle and the vineyard; `round8` has not seen MuJoCo and estimates the vehicle while driving.

## Confirmation on `eval_set_v3` (fixed on 2 Dec 2026, before launching it)

Since Q3 came out "beats" against `round8`, it is confirmed once, as written:

- **Model:** `lat4_pi`, seed 0 (the development median). No other seed is chosen with the exam in view.
- **Exam:** `eval_set_v3` (1 200 scenarios), `mj1` and `mj2` pooled. Not used before with MuJoCo.
- **Deciding comparison:** against `round8`, same criterion (at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05).
- **Also reported, without deciding anything:** against `oct_nocorr`, the other two seeds of `lat4_pi`, `lat2_pi` and the breakdown by rows.
- **Whatever the result, it does not change the project's "best model" by itself:** round eight was adopted with a safety criterion in our own simulator and without true parameters, and that has not been measured here.

### Confirmation result (2 Dec 2026): confirmed

`eval_set_v3`, `mj1` and `mj2` pooled (2 146 feasible cases), feasible manoeuvres completed and scenarios with a crash:

| Model | All | 5–6 rows | Rest |
|---|---|---|---|
| `lat4_pi`, seed 0 (the fixed one) | 87.1 % (5.9 %) | 93.1 % (4.4 %) | 85.2 % (6.3 %) |
| `lat4_pi`, seed 1 | 83.9 % (7.3 %) | 89.6 % (3.2 %) | 82.0 % (8.5 %) |
| `lat4_pi`, seed 2 | 88.1 % (9.9 %) | 93.3 % (5.1 %) | 86.4 % (11.3 %) |
| `lat2_pi` (experiment 21) | 70.2 % (17.5 %) | 17.3 % (49.2 %) | 87.1 % (8.5 %) |
| `round8` | 81.0 % (9.0 %) | 88.3 % (6.4 %) | 78.7 % (9.7 %) |
| `oct_nocorr` | 85.3 % (8.2 %) | 93.8 % (2.1 %) | 82.6 % (9.9 %) |

- **The deciding comparison, against `round8`: beats.** +6.1 points (243 scenarios for, 112 against, p < 0.0001) and crashes in fewer scenarios (5.9 % against 9.0 %, 99 / 173, p < 0.0001). In development it was +7.9 points.
- **Against `oct_nocorr` (not deciding):** +1.8 points (168 / 130, p = 0.032) and fewer crashes (5.9 % against 8.2 %, p = 0.0008). With the written criterion this is also "beats", narrowly; in development it was a tie.
- **The three seeds:** 87.1 %, 83.9 % and 88.1 %. Seed 1 falls below `oct_nocorr`, so against it the result depends on the seed; against `round8` it does not.
- **The failure stays closed:** in 5–6 rows, 93.1 % against 17.3 % for `lat2_pi`; on par with `oct_nocorr` (93.8 %), although crashing somewhat more (4.4 % against 2.1 %, p = 0.036).
- **The cost elsewhere repeats:** −2.0 points against `lat2_pi` (p = 0.027), crashing less.
- **By scenario type** (`lat4_pi` / `round8` / `oct_nocorr`): `id` 90.6 / 83.0 / 86.3 %; `ood_geometry` 94.6 / 88.5 / 92.5 %; `ood_dynamics` 78.2 / 74.7 / 80.9 %; `ood_joint` 86.9 / 87.6 / 92.1 %; `feasibility_edge` 80.4 / 60.3 / 62.3 %. Its smallest advantage is with unseen vehicles.

`eval_set_v3` is now used with MuJoCo for this question. The caveats above do not change: it is not a comparison between equals, and this does not by itself change the project's adopted best model.

## Usage

```bash
# CESGA: library, training (3 seeds, 32 cores) and exams, chained
sbatch --time=04:00:00 --export=ALL,MODE=joint,N=2000,SEED=23,LANES=6,NAME=joint_c6_v1 cluster/library.sbatch
sbatch --job-name=lat23 --array=0-2 --export=ALL,TASKS=cluster/tasks/lat23_train.txt cluster/task_batch.sbatch
sbatch --job-name=lat23e --array=0-5 --export=ALL,TASKS=cluster/tasks/lat23_dev.txt cluster/task_batch.sbatch
uv run python experiments/21_latent/analyse.py --round 4 --curve
# confirmation
sbatch --job-name=lat23c --array=0-7 --export=ALL,TASKS=cluster/tasks/lat23_conf.txt cluster/task_batch.sbatch
```

The models are stored in `runs/latent23/seed_<n>/` and the exams in `runs/latent21/lat4_*_s<n>/<condition>/exam_dev_set_v2/`.
