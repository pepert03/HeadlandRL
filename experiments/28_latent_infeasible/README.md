# Experiment 28 · The world models trained while seeing infeasible manoeuvres

**Question:** the ensemble of world models from experiment 27 beats round eight, but in the infeasible manoeuvres it crashes in one of every five (20.8 % on the exam, against 11.5 %). Its models never saw an infeasible manoeuvre. If they are trained seeing them, do they learn to recognise them and crash less, without losing manoeuvres?

**Background.** Experiment 27 (`cp10_v4a`, confirmed on `eval_set_v8`). Training requested on 3 December 2026.

## What is known before starting

- **The exam's infeasible scenarios almost all come from one corner of the training ranges:** narrow headland (3–6 m), long vehicle (1.8–2.0 m wheelbase) and little steering (20–26°). This is the `feasibility_edge` family: 52 of the 63 infeasible scenarios of `dev_set_v2`.
- **In training, that corner hardly appears:** of 2 000 scenarios sampled for the `joint_c6_v1` library, 37 were infeasible (1.9 %), and they were discarded for lacking a guide path.
- **The reward already distinguishes what is wanted, without touching it:** in a scenario without a guide path, staying stopped is worth −50 and crashing about −60; completing a feasible manoeuvre, of the order of +100.

## What is trained (fixed on 4 Dec 2026, before launching)

The same as experiment 25 (small model, second batch, receives the vehicle estimated by the filter), with **a single difference: the training library** (`configs/train_lat_mj_c6b.yaml`).

- **New library, `joint_c6_edge_v1`:** the 1 963 scenarios of `joint_c6_v1` plus 1 000 sampled in the difficult corner (`build_scenario_library.py --hard-corner --keep-infeasible`, seed 28), **including those without a known manoeuvre**. About half of the new ones are expected to be infeasible: around 17 % of the training episodes.
- **In a scenario without a known manoeuvre** there is no guide path: there is no progress reward and the episode always starts at the exit (`headland_env.py`). Everything else is the same.
- **Budget:** 3 seeds, one 5.3-hour job each, final model. No extension.
- **When driving,** the three models go together as in experiment 27 (they imagine 5 s, score of the most pessimistic).

**Main caveat, written before seeing anything:** the difficult corner is sampled in the same way as the exam's `feasibility_edge` family (different seed, within the training ranges). The scenarios are not repeated, but the new model has practised precisely that kind of scenario, and neither round eight nor the model from experiment 27 did. What is measured is whether practice helps, not a comparison between equals.

**Library generated (4 Dec 2026):** 2 963 scenarios, 509 without a known manoeuvre (17.2 %, as expected). The three training runs started at 9:43.

## What it is compared against

`dev_set_v2`, `mj1` and `mj2` pooled, exact McNemar scenario by scenario. Reference: `cp10_v4a` from experiment 27 (91.8 % of feasible manoeuvres; crashes in 6.1 % of the scenarios, in 22.2 % of the infeasible ones).

| Name | What it is |
|---|---|
| `dq10` | the new ensemble, without a stopping rule |
| `dq10_v4a` | with the rule from experiment 27 as is (does not set off with a score below 4, abandons below −10) |
| `dq10_cal` | with the thresholds recalculated for the new models, by a fixed calculation: it does not set off below the score that excludes 0.7 % of the feasible episodes of `dq10`; it abandons below the minimum score that excludes 1.4 % of its completed episodes. These are the fractions `cp10_v4a` had. Launched after `dq10`, with no further choice |

- **Q1 · Do the models recognise the infeasible manoeuvres?** Crashes of `dq10` in the infeasible scenarios against `cp10` (38.9 %), and how well its initial score separates the infeasible ones (0.90 in experiment 27). Descriptive.
- **Q2 · Does it improve on the model from experiment 27?** A variant **improves** on `cp10_v4a` if it does not "fall short" in manoeuvres (does not complete fewer with p < 0.05) and crashes in fewer scenarios with p < 0.05; or if it meets the usual "beats" criterion (at least 1.5 points more with p < 0.05 and no more crashes with p < 0.05).
- **Candidate:** among the variants that improve, the one crashing in the fewest scenarios. It is confirmed once on a new exam (`eval_set_v9`, seed 2036, 1 200 scenarios) against `cp10_v4a`, with the same rule as Q2 (deciding), and against `round8` (reported).
- **Also given:** each new model separately (`lat6f_pi`), crashes in feasible and infeasible, how often it does not set off or abandons, the training curve and the breakdown by terrain and scenario type.
- **There are no further batches.**

**Other caveats:**

- With 17 % of episodes without progress reward, the models see fewer feasible manoeuvres in the same hours: they may complete fewer.
- Between repetitions of experiment 25 there was an 8-point difference; here all three go together, but the ensemble may also come out worse by training chance.
- Everything is still measured only in MuJoCo.

## Result (7 Dec 2026)

**In one line:** practising with infeasible manoeuvres teaches the world models to recognise them (they crash much less in them), but they lose some ground on the feasible ones; no variant improves on the model from experiment 27, so there is no candidate and no new exam.

All three training runs (5.3 h each) and the six exams finished correctly. `dev_set_v2`, `mj1` and `mj2` pooled (1 074 feasible manoeuvres, 1 200 scenarios):

| Model | Completes | Crashes | Crashes in feasible | Crashes in infeasible | Does not set off (feasible / infeasible) |
|---|---|---|---|---|---|
| `round8` | 81.2 % | 8.6 % | 8.8 % | 6.3 % | |
| `cp10` (exp. 27, no rule) | 93.1 % | 8.9 % | 5.4 % | 38.9 % | |
| **`cp10_v4a`** (exp. 27, reference) | **91.8 %** | **6.1 %** | 4.2 % | 22.2 % | |
| `lat6f_pi`, seeds 0 / 1 / 2 | 86.8 / 85.4 / 80.3 % | 9.8 / 6.7 / 10.8 % | 8.8 / 5.7 / 9.4 % | 18.3 / 15.1 / 22.2 % | |
| `dq10` (no rule) | 90.1 % | 9.0 % | 6.8 % | 27.8 % | |
| `dq10_v4a` (rule from exp. 27) | 83.4 % | 4.2 % | 4.1 % | 5.6 % | 8.0 / 87.3 % |
| `dq10_cal` (recalculated rule) | 88.9 % | 5.6 % | 5.4 % | 7.1 % | 0.7 / 58.7 % |

- **Thresholds of `dq10_cal`**, with the calculation fixed beforehand: it does not set off below −3.47 and abandons below −16.45 (the optimistic calculation gave 88.9 % and 5.2 %).
- **Q1 · Do they recognise the infeasible manoeuvres? Yes, better than before.** Without a rule, `dq10` crashes in 27.8 % of the infeasible ones (`cp10`, 38.9 %), and the initial score separates the infeasible ones better (area under the curve 0.95 against 0.90; median score on infeasible −6.5 against 10.5). With the recalculated rule it crashes in only 7.1 % of the infeasible ones, almost like round eight (6.3 %).
- **Q2 · Does it improve on the model from experiment 27? No.**
  - `dq10`: falls short (90.1 % against 91.8 %; 27 scenarios for and 45 against, p = 0.04) and crashes more (9.0 % against 6.1 %, p = 0.0002).
  - `dq10_v4a`: falls short (−8.4 points, p < 0.0001), although it crashes less (4.2 %, p = 0.009). The rule from 27 does not work as is: the new models' scores are on another scale and it does not set off in 8 % of the feasible ones.
  - `dq10_cal`: falls short (−2.9 points; 25 / 56, p = 0.0008) and crashes the same (5.6 % against 6.1 %, p = 0.53).
- **Candidate: none.** `eval_set_v9` is not generated (still unused).
- **What happened:** the new models each complete fewer feasible manoeuvres separately (80–87 %, against 82–90 % in experiment 25) and crash slightly more in them, which is the caveat written before launching: with the infeasible ones in the library they see fewer feasible manoeuvres in the same hours. What is gained on the infeasible ones (15 points fewer crashes with a rule) is offset by what is lost on the feasible ones.
- **Against `round8`**, as description on the development set: `dq10_cal` completes 7.7 points more (125 / 42, p < 0.0001) and crashes less (5.6 % against 8.6 %, p = 0.002). It is not confirmed on a new exam because it does not improve on the reference.
- **By scenario type** (`dq10_cal`, with crashes in brackets): in distribution 90.4 (6.2) %; new geometry 99.2 (1.7) %; new vehicle 81.7 (8.3) %; both 89.4 (5.0) %; at the limit of feasibility 83.3 (8.0) %. In `cp10_v4a` the limit gave 84.4 % but with 14.0 % crashes.
- **By terrain** (`dq10_cal`): `mj0` 89.6 (5.0) %; `mj1` 90.5 (3.7) %; `mj2` 87.3 (7.5) %; `mj1s` 91.4 (4.2) %.
- **Training curve:** at the end, success in the test episodes of 72–79 % and crashes of 14–18 % (experiment 25: 89–96 % and 4–7 %). It is not entirely comparable, because now a sixth of the episodes are infeasible and cannot be completed, but it also suggests they practise the feasible ones worse.

**Conclusion:** the adopted model does not change: in MuJoCo, the best world model is still the one from experiment 27 (`cp10_v4a`), and the one adopted overall is still round eight until it is measured in our own simulator. What does become clear is that seeing infeasible manoeuvres in training makes the world model recognise them; the cost is on the feasible ones, probably because of having less practice time on them.

## Usage

```bash
J1=$(sbatch --parsable --job-name=bib28 --array=0 --export=ALL,TASKS=cluster/tasks/lat28_lib.txt cluster/task_batch.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 --job-name=lat28 --array=0-2 --export=ALL,TASKS=cluster/tasks/lat28_train.txt cluster/task_batch.sbatch)
sbatch --dependency=afterok:$J2 --job-name=lat28e --array=0-4 --export=ALL,TASKS=cluster/tasks/lat28_dev.txt cluster/task_batch.sbatch
sbatch --job-name=lat28c --array=0 --export=ALL,TASKS=cluster/tasks/lat28_cal.txt cluster/task_batch.sbatch  # dq10_cal, with the thresholds computed from dq10
```

The models are stored in `runs/latent28/seed_<n>/` and the exams in `runs/ensemble28/`.
