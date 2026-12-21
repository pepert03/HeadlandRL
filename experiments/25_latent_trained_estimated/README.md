# Experiment 25 · The latent model trained with the estimated vehicle

**Question:** the latent model loses 15 points when it receives the estimated vehicle instead of the true one (experiment 24), because it was never trained with wrong parameters. If it is trained from the start receiving the estimate, does it recover what was lost and catch up with round eight?

**Background.** Experiment 24: 74.3 % with the estimated vehicle, against 89.1 % with the true one and 81.2 % for round eight. Training requested on 2 December 2026.

## What is trained (fixed on 2 Dec 2026, before launching)

The same as experiment 23 (small model, second batch, library `joint_c6_v1` with skips of 1 to 6 rows), with **a single difference: where the 4 vehicle parameters the model receives come from** (`train_latent.py --mu filt`).

- **During training, each driver carries its own particle filter,** round eight's with its usual settings (512 particles, observes every simulator step and is refreshed at every decision). What the model sees and what is stored in the data is the filter mean, the same as in the exam. At the start of each episode the filter knows nothing.
- **Everything else is unchanged:** the vineyard's 3 parameters are still the true ones (on the vehicle they come from the map); the reward, the network and the exam are the same. The demonstration policies still drive with the true vehicle, because that is how they were trained; what is stored from their episodes is what the model would see.
- **Budget:** 3 seeds, one 5.3-hour job each, final model. **No extension and no second batch.**
- **Known in advance:** the filter costs time at each decision, so less data is collected in the same hours. In a 3.6-minute local test, the planning drivers collected 43 % of the data they did without the filter (472 decisions against 1 102; very short test, indicative only).
- **Not touched:** the filter margin (`sens`), which seemed to help in experiment 24. It is a different change and calls for its own experiment.

## What it is compared against

`dev_set_v2`, `mj1` and `mj2` pooled, exact McNemar scenario by scenario, median seed by completed manoeuvres. New models, always examined with the filter: `lat5f_plan` and `lat5f_pi` (`runs/latent25`). The "new model" is the better of the two by its median seed.

Usual criterion: **beats** if it completes at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05; **falls short** if it completes fewer with p < 0.05; **ties** otherwise.

- **Q1 · Is it fixed by training with the estimate?** The new model against `lat4f_pi`, seed 0 (74.3 %; crashes 18.2 %).
- **Q2 · Does it catch up with the hand-written model?** Against `round8` (81.2 %; 8.6 %), which is the deciding one, and against `oct_nocorr` (87.0 %; 7.9 %). Neither receives the true vehicle.
- **Q3 · How far is it from knowing the vehicle?** Against `lat4_pi`, seed 0 (89.1 %; 6.2 %). Descriptive.
- **Also given, as description:** `lat5f_plan` against `lat5f_pi` (whether imagining helps now), the `mj1s` condition, the breakdown by scenario type and the loss as a function of the filter error.
- **If in Q2 it "beats" `round8`,** it is confirmed once on a new exam (`eval_set_v6`, 1 200 scenarios, generated at that point), because `eval_set_v3` was already used with MuJoCo.

**Caveats written before seeing anything:**

- It is still not entirely a comparison between equals: the latent model is trained in MuJoCo and round eight has not seen it.
- With less data in the same hours, a bad result could be due to that and not to the idea. The comparison is at equal wall-clock time, as in experiment 22.
- In half of the training episodes the vehicle starts mid-manoeuvre, with the filter knowing nothing. That does not happen in the exam.

## Development result (2 Dec 2026)

**In one line:** training with the estimated vehicle recovers almost everything lost: 86.4 % without knowing the vehicle, above round eight in completed manoeuvres, though not in crashes.

All three training runs and the exams finished correctly. Data collected: 4.0 million steps per seed (experiment 23: 5.9–6.2), 66 %; the slowdown was smaller than in the local test. Training curve in the last hour: 90 %, 92 % and 91 %. `dev_set_v2`, `mj1` and `mj2` pooled, feasible manoeuvres completed and scenarios with a crash:

| Model | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| `lat5f_pi` (policy alone) | 82.5 % (18.6 %) | **86.4 % (10.8 %)**, median | 90.1 % (10.0 %) |
| `lat5f_plan` (planning) | 77.4 % (13.2 %) | 82.1 % (12.4 %), median | 82.4 % (16.6 %) |
| `lat4f_pi` (experiment 24, trained with the true one) | 74.3 % (18.2 %) | 70.6 % (24.8 %) | 78.0 % (21.9 %) |
| `lat4_pi` (receives the true vehicle) | 89.1 % (6.2 %) | 86.1 % (8.2 %) | 89.1 % (10.3 %) |
| `round8` / `oct_nocorr` | 81.2 % (8.6 %) / 87.0 % (7.9 %) | | |

The new model is `lat5f_pi`, seed 1.

- **Q1 · Is it fixed by training with the estimate? Yes: beats.** +12.1 points against `lat4f_pi` (203 scenarios for, 73 against, p < 0.0001) and fewer crashes (10.8 % against 18.2 %, p < 0.0001).
- **Q2 · Does it catch up with the hand-written model? Beats `round8`, by the written criterion and with a but.** +5.2 points (128 / 72, p < 0.0001). In crashes, 10.8 % against 8.6 % (107 / 80, p = 0.057): it does not reach "crashes more" with p < 0.05, but comes close. Against `oct_nocorr` it ties in manoeuvres (−0.6 points, p = 0.71) and crashes more (10.8 % against 7.9 %, p = 0.013).
- **Q3 · How far is it from knowing the vehicle?** 2.7 points (p = 0.021) and 4.6 points of crashes (p < 0.0001).
- **The seeds do not agree:** 82.5 %, 86.4 % and 90.1 %. Against `round8`: +1.3 (tie, crashing twice as much, 18.6 %), +5.2 and +8.9 points. The conclusion depends on the seed more than in experiment 23.
- **Imagining while driving still does not help:** `lat5f_plan` against `lat5f_pi`, seed 1: −4.3 points (p = 0.0006).

**The filter error is the same as in experiment 24** (0.100 on average; 0.224 in the wheelbase), but it no longer drags the model down: by thirds of error, from least to most, it completes 88.3 %, 89.7 % and 81.3 % (in experiment 24: 92.5 %, 76.8 % and 53.6 %).

**By scenario type** (new / `lat4f_pi` / `round8` / `oct_nocorr` / `lat4_pi` with the true one): `id` 82.5 / 73.8 / 80.0 / 85.8 / 89.6 %; `ood_geometry` 92.9 / 88.7 / 93.7 / 98.3 / 97.9 %; `ood_dynamics` 82.6 / 65.6 / 70.1 / 80.8 / 75.9 %; `ood_joint` 87.7 / 89.8 / 89.0 / 92.8 / 92.4 %; `feasibility_edge` 87.5 / 27.1 / 61.5 / 63.5 / 84.4 %. With unseen vehicles it even improves on the model that receives the true vehicle; in the edge scenarios it goes from 27 % to 88 %, but crashing in 19.5 %.

**By condition** (new / `round8` / `oct_nocorr`): `mj0` 88.1 / 89.9 / 90.9 %; `mj1` 88.3 / 88.8 / 90.9 %; `mj2` 84.5 / 73.6 / 83.1 %; `mj1s` 92.6 / 92.7 / 92.0 %. The advantage over `round8` comes from the difficult terrain (`mj2`); elsewhere they are on par, with more crashes for the latent model (9–12 % against 2–5 %).

## Confirmation on `eval_set_v6` (fixed on 2 Dec 2026, before generating and launching it)

Since Q2 came out "beats" against `round8`, it is confirmed once, as written:

- **New exam:** `eval_set_v6`, generated like the previous ones (1 200 scenarios: 240 per family, 200 at the limit and 40 nominal; half left turns) with seed 2033, which has not been used. `mj1` and `mj2` pooled.
- **Model:** `lat5f_pi`, seed 1 (the development median), with the filter. No other seed is chosen with the exam in view.
- **Deciding comparison:** against `round8`, same criterion (at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05). Given the development crash figure (p = 0.057), the result may be "completes more but crashes more"; in that case it is not confirmed and will be reported as such.
- **Also reported, without deciding anything:** against `oct_nocorr`, the other two seeds, `lat4f_pi` and `lat4_pi` (seed 0).
- **It does not by itself change the project's best model:** it is still trained and measured only in MuJoCo, and the safety criterion under which round eight was adopted is stricter than this one.

### Confirmation result (2 Dec 2026): not confirmed

`eval_set_v6` (seed 2033; 1 200 scenarios, 1 064 feasible), `mj1` and `mj2` pooled (2 128 feasible cases):

| Model | Manoeuvres completed | Scenarios with a crash |
|---|---|---|
| `lat5f_pi`, seed 1 (the fixed one) | 85.4 % | 13.2 % |
| `lat5f_pi`, seed 0 | 81.4 % | 20.4 % |
| `lat5f_pi`, seed 2 | 91.0 % | 9.9 % |
| `round8` | 83.8 % | 8.2 % |
| `oct_nocorr` | 87.8 % | 7.7 % |
| `lat4f_pi` (experiment 24) | 73.1 % | 17.6 % |
| `lat4_pi` (receives the true vehicle) | 88.4 % | 5.9 % |

- **The deciding comparison, against `round8`: ties in manoeuvres and crashes more.** +1.6 points (183 scenarios for, 150 against, p = 0.079), indistinguishable from chance, and it crashes in more scenarios (13.2 % against 8.2 %, 258 / 140, p < 0.0001). This is the case written down as possible: **not confirmed.**
- **Against `oct_nocorr`:** falls short (−2.4 points, p = 0.005) and crashes more.
- **What does repeat from development:** the improvement over experiment 24 (+12.3 points, p < 0.0001, with fewer crashes) and the gap to the model that receives the true vehicle (−3.1 points).
- **What does not repeat:** the 5.2-point advantage over `round8`. The latent model scores almost the same as in development (85.4 % against 86.4 %); it is `round8` that does better on this exam (83.8 % against 81.2 %).
- **The seeds still do not agree:** 81.4 %, 85.4 % and 91.0 %. Seed 0 falls short of `round8` (−2.4, p = 0.006) and crashes in 20.4 %; seed 2 beats it in manoeuvres (+7.1, p < 0.0001) and even so crashes somewhat more (9.9 % against 8.2 %, p = 0.037). In none of the three does it crash less than `round8`.
- **By terrain:** on field terrain (`mj1`) it loses to `round8` (87.3 % against 91.3 %, p = 0.0002; crashes 10.1 % against 3.8 %); on difficult terrain (`mj2`) it wins (83.5 % against 76.4 %, p < 0.0001), also crashing more (16.2 % against 12.7 %).
- **By scenario type** (new / `round8` / `oct_nocorr`): `id` 89.0 / 87.6 / 90.9 %; `ood_geometry` 92.1 / 91.5 / 95.6 %; `ood_dynamics` 78.3 / 79.1 / 84.8 %; `ood_joint` 83.3 / 86.7 / 90.5 %; `feasibility_edge` 84.1 / 60.2 / 61.9 %. With unseen vehicles it crashes in 20.8 % of the scenarios (`round8`, 6.2 %).

**Conclusion of the experiment.** Training with the estimate fixes most of the problem from experiment 24, and leaves the latent model level with round eight in completed manoeuvres without knowing the vehicle. It does not beat it, and it crashes more: between 20 % and 150 % more depending on the seed. The development result was optimistic in the comparison with `round8`.

`eval_set_v6` is now used with MuJoCo for this question.

## Usage

```bash
sbatch --job-name=lat25 --array=0-2 --export=ALL,TASKS=cluster/tasks/lat25_train.txt cluster/task_batch.sbatch
sbatch --job-name=lat25e --array=0-5 --export=ALL,TASKS=cluster/tasks/lat25_dev.txt cluster/task_batch.sbatch
uv run python experiments/21_latent/analyse.py --round 5 --curve
# confirmation: new exam and exams
sbatch --job-name=gen6 --array=0 --export=ALL,TASKS=cluster/tasks/lat25_v6_gen.txt cluster/task_batch.sbatch
sbatch --job-name=lat25c --array=0-8 --export=ALL,TASKS=cluster/tasks/lat25_conf.txt cluster/task_batch.sbatch
```

The models are stored in `runs/latent25/seed_<n>/` and the exams in `runs/latent21/lat5f_*_s<n>/`.
