# Experiment 17 · Dedicated policies for long manoeuvres (line 6)

**Question:** does the planner complete more long manoeuvres if its pool contains policies trained only on long manoeuvres?

**Where it comes from.**

- Two out of three failures of the best model are manoeuvres whose reference has 4 or 5 segments: 55 of 85 on `eval_set_v3` with medium perturbations. In them it completes 59.6 %; in the rest, more than 90 %.
- In the training library (`joint_v1`) only 8 % of the scenarios are like this (157 of 1,936). The policies hardly practise them.
- What has raised that 60 % so far is better candidates (experiment 15: 67 % with the new-recipe policies), not a better internal model (experiment 16).

**Status (27 Nov 2026):** with the development set the specialist policies raise long manoeuvres from 61 % to 88 % over today's pool, and the chosen pool (`long_batch`) beats the eighth round by 4.0 points. On the new exam (`eval_set_v4`) it completes between 3.0 and 4.7 more points than the eighth round in all six conditions, but does not meet "does not collide more" in `both` (bound +1.25, margin 1): **not adopted, as fixed.** The extra collisions are in the infeasible scenarios.

## What is trained

- **Library `long_v1`:** 9,000 scenarios drawn like those of `joint_v1` (with another seed, 5), of which only those whose reference has 4 or 5 segments are kept (`scripts/build_scenario_library.py --min-segments 4`). About 700 are expected.
- **Policies `E_pert_long`** (10): each fine-tunes the `E_pert_win_batch` of the same seed, practising only that library. 20 million steps with 32 simulators, the experiment 14 recipe unchanged and the curriculum starting at the full manoeuvre (`configs/train_E_pert_long.yaml`). The best model of each is chosen with 140–200 long scenarios held out from training.

## Pool variants

| Name | Pool | Policies | Compared with |
|---|---|---|---|
| `lar_oct` | `round8` + the 10 `E_pert_long` | 90 | `round8` |
| `long_batch` | `nov_batch` + the 10 | 100 | `nov_batch` |
| `lar_peq` | `nov_peq` + the 10 | 31 | `nov_peq` |

The planner settings are those of the eighth round. `round8`, `nov_batch` and `nov_peq` have already been evaluated on the development set (experiment 15).

## Selection with the development set (fixed on 26 Nov 2026, before launching)

- **Set:** `dev_set_v2` (537 feasible out of 600), conditions `base` and `both`.
- **Measure:** mean of the feasible manoeuvres completed in the two conditions (that of experiment 15).
- **"The long policies help"** (the experiment's question): pooling the three pairs and the two conditions, in the 4- or 5-segment scenarios the pool with `E_pert_long` completes more than the same pool without them, with p < 0.05 (exact McNemar).
- **Selection rule:** of the three variants, the one with the highest measure; within 0.5 points, the one with fewer policies.
- **Proceeds to the exam** if it beats `round8` by at least 1.5 points on the measure and does not collide in more scenarios with p < 0.05 in either condition.
- **If it does not pass:** negative result, without touching any exam.
- **Also reported:** the single policies (without the planner) in `base`: `E_pert_long` against `E_pert_win_batch`, overall and in the 4- or 5-segment manoeuvres.

## Result on the development set (26–27 Nov; `analyse.py`)

**What was trained.** The `long_v1` library has 684 scenarios (264 with 4 segments and 420 with 5), out of 9,000 drawn. All 10 policies finished their 20 million steps (39–60 minutes each with 33 cores).

**The single policies** (without the planner, `base`, 10 repetitions):

| Policies | Completed | In 4- or 5-segment manoeuvres |
|---|---|---|
| `E_pert_win_batch` (starting point) | 70.3 ± 4.7 % | 39.0 ± 10.3 % |
| `E_pert_long` | 66.4 ± 6.4 % | **65.6 ± 10.2 %** |

In the long ones, +26.6 points (p < 0.0001). Overall, −3.9 (p = 0.14): they lose something in the short ones, which they no longer practise.

**In the planner's pool** (537 feasible out of 600):

| Variant | Policies | Condition | Completed | Collisions | Against the same without long ones | 4 or 5 segments: with / without | Against `round8` |
|---|---|---|---|---|---|---|---|
| `lar_oct` | 90 | `base` | 96.8 % | 0.2 % | +3.7 | **88.1 % / 61.0 %** | +3.7 |
| `lar_oct` | 90 | `both` | 94.4 % | 1.7 % | +3.0 | 78.0 % / 62.7 % | +3.0 |
| `long_batch` | 100 | `base` | 97.2 % | 0.2 % | +2.4 | 89.8 % / 78.0 % | +4.1 |
| `long_batch` | 100 | `both` | 95.3 % | 1.8 % | +0.9 | 78.0 % / 72.9 % | +3.9 |
| `lar_peq` | 31 | `base` | 96.1 % | 0.2 % | +0.6 | 84.7 % / 79.7 % | +3.0 |
| `lar_peq` | 31 | `both` | 94.8 % | 1.5 % | +0.6 | 78.0 % / 74.6 % | +3.4 |

- **"The long policies help": yes.** In the 4- or 5-segment manoeuvres, pooling the three pairs and the two conditions, the pool with specialists alone succeeds in 48 scenarios and the same pool without them in 8 (p < 0.0001).
- **Where it shows most is over today's pool:** from 61 % to 88 % in `base`, without losing a single long scenario (16 / 0).
- **Measure** (mean of `base` and `both`): `round8` 92.3 %; `lar_oct` 95.6 %; `long_batch` **96.3 %**; `lar_peq` 95.4 %. None collides more than the eighth round.
- **Chosen: `long_batch`** (the highest measure; the others are more than 0.5 points behind). **Proceeds to the exam:** +4.0 points over the eighth round (1.5 were required).
- **With 31 policies** (`lar_peq`) it is 0.9 points behind the one with 100.

## Confirmation on a new exam (fixed on 26 Nov 2026)

- **Exam:** `eval_set_v4`, generated like `eval_set_v3` with another seed (2030), 1,200 scenarios. `eval_set_v3` was already used to compare pools in experiment 15.
- **Once only and only the chosen one,** against `round8`, in `base` and `both` (secondary: `level0`, `level1`, `sensors`, `held_out`).
- **"Completes more":** at least 1.5 more points in `base` or in `both` with p < 0.05, without losing more than 1 point in the other.
- **"Does not collide more":** in both, the 95 % upper bound of the difference in scenarios with a collision below 1 point.
- **If it meets both,** it becomes the best model (ninth round).

## Result of the confirmation (27 Nov; `analyse.py --confirm long_batch --exam eval_set_v4`)

`eval_set_v4`: 1,200 scenarios, 1,061 feasible, none shared with the previous sets. `long_batch` against the eighth round, the only use of this exam:

| Condition | `round8` | `long_batch` | Difference | Only `long_batch` succeeds / only `round8` (p) | Collisions, `round8` → `long_batch` | Only `long_batch` collides / only `round8` | 95 % bound | 4 or 5 segments |
|---|---|---|---|---|---|---|---|---|
| **`base`** | 93.0 % | **96.2 %** | **+3.2** | 36 / 2 (< 0.0001) | 0.1 → 0.2 % | 2 / 0 | +0.36 | 67.2 → 79.4 % |
| **`both`** | 89.3 % | **93.4 %** | **+4.1** | 57 / 13 (< 0.0001) | 2.2 → 2.7 % | 21 / 16 | **+1.25** | 51.1 → 71.8 % |
| `level0` | 95.3 % | 98.3 % | +3.0 | 35 / 3 (< 0.0001) | 0.4 → 0.2 % | 2 / 4 | +0.17 | 79.4 → 93.9 % |
| `level1` | 87.1 % | 90.7 % | +3.6 | 43 / 5 (< 0.0001) | 0.2 → 0.2 % | 1 / 1 | +0.19 | 44.3 → 61.1 % |
| `sensors` | 91.9 % | 95.1 % | +3.2 | 40 / 6 (< 0.0001) | 1.2 → 1.1 % | 9 / 11 | +0.45 | 62.6 → 74.8 % |
| `held_out` | 89.9 % | 94.6 % | +4.7 | 60 / 10 (< 0.0001) | 1.4 → 1.3 % | 12 / 13 | +0.60 | 52.7 → 72.5 % |

- **"Completes more": yes,** by a wide margin: between 3.0 and 4.7 points in all six conditions.
- **"Does not collide more": no.** In `both` the 95 % upper bound is +1.25 points and the margin was 1. No difference in collisions is demonstrated (21 / 16, p = 0.51), but nor is it demonstrated that there is none.
- **Verdict as fixed: not adopted as the best model.** The eighth round remains so.
- **Where the extra collisions are: in the infeasible scenarios.** Pooling the six conditions (descriptive):

  | Scenarios | Only `long_batch` collides / only `round8` |
  |---|---|
  | Feasible (1,061) | 31 / 40 (p = 0.34) |
  | Infeasible (139) | 16 / 5 (p = 0.03) |

  In `both`: in the feasible ones it collides in 22 against 25; in the infeasible ones, in 10 against 2. Where the manoeuvre cannot be done, the eighth round runs out of time and `long_batch` tries and sometimes collides.
- **It stays stopped much less:** 6.8 % of the time against 14.2 % (`both`), and leaves 146 episodes unfinished instead of 215.
- **The improvement did not shrink on the exam** (on the development set, +4.1 and +3.9), unlike in experiment 15.
- **It decides just as fast:** 278 ms against 273 (`base`) and 342 against 311 (`both`).
- **Descriptively:** pooling the development set and this exam in `both`, 27 / 22 (p = 0.57) and a bound of +0.92. It does not count for the criterion, because the development set was used for selection.

## Second part · Not attempting the impossible (fixed on 27 Nov 2026, before launching)

**Diagnosis** (`infeasible.py`, with the results already available):

- The 10 collisions of `long_batch` in infeasible scenarios (`eval_set_v4`, `both`) happen early: 5 in the first segment, 3 in the third and only 2 after the fifth. Limiting the segments would not avoid them.
- On the development set that excess **does not appear**: 2 collisions in infeasible scenarios against 3 for the eighth round. With so few cases it cannot be used to choose a fix, and the exam's excess may be chance.
- Today the mean is enough: a plan that ends well with 3 of the 5 imagined vehicles scores higher than staying stopped, and is followed.

**Selection set:** `data/eval/dev_edge_v1.json`, 800 scenarios of the "edge case" family (seed 2031), of which about half are expected to be infeasible. It shares no scenarios with any exam.

**Variants** (`long_batch` with one more option):

| Variant | Option | What it requires |
|---|---|---|
| `lar_q4p` | `quorum=4:quorum_stopped=1` | To start moving (deciding while stopped), the plan must end well with 4 of the 5 imagined vehicles |
| `lar_q5p` | `quorum=5:quorum_stopped=1` | To start moving, with all 5 |
| `lar_q4` | `quorum=4` | Always, with 4 of 5 |
| `lar_q5` | `quorum=5` | Always, with all 5 |

A plan that does not reach the quorum no longer counts as a success and scores below staying stopped.

**Rules:**

- **Is the defect reproduced?** In the infeasible scenarios of `dev_edge_v1` with `both`, `long_batch` collides in more scenarios than the eighth round with p < 0.05 (exact McNemar).
  - **If it is not reproduced:** no variant is chosen. The exam's excess would not be a stable defect, and the next step would be to repeat the safety comparison of `long_batch` as is with more scenarios.
- **If it is reproduced,** a variant is valid if:
  - **it removes the defect:** in those scenarios it collides in fewer than `long_batch` with p < 0.05 and not in more than the eighth round with p < 0.05;
  - **it does not cost manoeuvres:** on `dev_set_v2`, the mean of `base` and `both` does not drop more than 1 point relative to `long_batch`.
- **The one chosen** is the one with the most manoeuvres on `dev_set_v2`; within 0.5 points, the least restrictive (table order).
- **Confirmation:** another new exam, `eval_set_v5` (seed 2032, 1,200 scenarios), once only, the chosen one against the eighth round and with the same criterion as before ("completes more" and "does not collide more").

### Result of the second part (27 Nov; `analyse_quorum.py`): the defect is reproduced and no variant fixes it without cost

`dev_edge_v1`: 800 edge-case scenarios, 375 feasible and 425 infeasible, with no scenarios in common with any other set.

| Model | Infeasible with a collision (`both`) | Feasible completed (`both` / `base`) | `dev_set_v2` (mean) |
|---|---|---|---|
| `round8` | 4 (0.9 %) | 73.9 / 77.3 % | 92.3 % |
| `long_batch` | **22 (5.2 %)** | 84.5 / 89.9 % | 96.3 % |
| `lar_q4p` (4 of 5, to start) | 20 | 75.5 / 86.7 % | 94.4 % |
| `lar_q5p` (5 of 5, to start) | 19 | 58.9 / 80.8 % | 91.3 % |
| `lar_q4` (4 of 5, always) | **10** | 59.5 / 77.6 % | 91.4 % |
| `lar_q5` (5 of 5, always) | 11 | 32.5 / 65.6 % | 85.5 % |

- **The defect is reproduced:** in the infeasible ones with `both`, `long_batch` collides in 22 and the eighth round in 4 (20 / 2, p = 0.0001). It was not chance in the exam.
- **Only `lar_q4` removes it** (5 / 17 against `long_batch`, p = 0.017; it does not collide more than the eighth round, p = 0.15), **but it costs 4.8 points** on `dev_set_v2` (1 was allowed). Requiring the quorum only to start moving does not remove the collisions: they happen while already moving.
- **Verdict as fixed: negative result.** No variant proceeds to the exam `eval_set_v5`, which has not been generated.
- **What it means:** with noise and unknown dynamics, the specialists do not distinguish well between a difficult long manoeuvre and an impossible one. Requiring more agreement between the imagined vehicles slows them down equally in both.

## Usage

```bash
# library, training and evaluation, chained (CESGA)
J1=$(sbatch --parsable --time=04:00:00 --export=ALL,MODE=joint,N=9000,SEED=5,MIN_SEGMENTS=4,NAME=long_v1 cluster/library.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 --job-name=E_pert_long --array=0-9 --cpus-per-task=33 --mem=24G \
     --export=ALL,COND=E_pert_long,NO_EXAM=1,N_ENVS=32 cluster/train.sbatch)
sbatch --dependency=afterok:$J2 --job-name=long17 --array=0-7 --export=ALL,TASKS=cluster/tasks/long17_dev.txt cluster/task_batch.sbatch
uv run python experiments/17_long_manoeuvres/analyse.py
```

Second part (edge cases and quorum variants):

```bash
J=$(sbatch --parsable --job-name=l17_bor --array=0 --export=ALL,TASKS=cluster/tasks/long17_edge_gen.txt cluster/task_batch.sbatch)
sbatch --dependency=afterok:$J --job-name=l17_q --array=0-19 --export=ALL,TASKS=cluster/tasks/long17_quorum.txt cluster/task_batch.sbatch
uv run python experiments/17_long_manoeuvres/infeasible.py          # diagnosis, runs nothing
uv run python experiments/17_long_manoeuvres/analyse_quorum.py
```

Results are stored in `runs/pool17/`.
