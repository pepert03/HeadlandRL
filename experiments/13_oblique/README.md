# 13 · Training with an oblique row end

**Question.** Measured without retraining (experiment 11, 17 Nov), the best model copes with an oblique row end up to about ±10°, but loses 9–13 points at ±20° and 22–33 at ±30°. None of the policies in its pool has practised that manoeuvre. Can the performance be recovered by training policies with a varied angle and adding them to the pool?

## What changes

- **New library** (`data/libraries/joint_obl_v1.npz`): like the usual one (varied vehicles and vineyards, seed 3 instead of 1), but the row-end angle of each scenario is drawn between −35° and +35°. The guide path is planned with staggered rows.
  ```bash
  uv run python scripts/build_scenario_library.py --mode joint --n 3000 --seed 3 --end-angle-max 35 --out data/libraries/joint_obl_v1.npz
  ```
- **The observation does not change.** The angle is not given as an input: it is implicit in the goal position, which the policy already receives (previously it was always level with the exit). Therefore:
  - training can start from the already-trained policies;
  - the new ones join the planner's pool without changing anything else;
  - the student still receives the 3 vineyard numbers from the map.
- `DomainRanges.end_angle_deg` (default `(0, 0)`, the usual draw), and the angle is drawn last, so the rest of each scenario is unchanged (`tests/test_oblique_training.py`).

## Training runs

| Condition | What it is | Steps |
|---|---|---|
| `E_pert_obl` | E_pert **fine-tuned** on the oblique library (same seed) | 5 M |
| `E_pert_obl0` | The same, **from scratch** (secondary: does starting from E_pert help?) | 10 M |
| `F_pert_obl` | Student of `E_pert_obl` | 12 × 200 k |

All of them select `best_model` with 200 library scenarios held out from training.

## Protocol (fixed on 17 November, before training)

- **Exams:** those of experiment 11 (`eval_set_v2_oblicuo_{m30,m20,m10,p10,p20,p30}`) and the new 0° exam (`eval_set_v2`). Medium perturbations. None shares scenarios with the library.
- **Main model (`obl_E`):** the seventh round with the 10 seeds of `E_pert_obl` added to the pool (80 policies).
- **Success criterion.** It is adopted as the best model if, against the seventh round and scenario by scenario:
  - it gains **at least 5 points on average at ±20° and ±30°**;
  - it **loses no more than 1 point** at 0° or at ±10°;
  - it does not collide more (less than 1 % of the scenarios in each exam).
- **Secondary (no criterion):**
  - each `E_pert_obl` oracle against its `E_pert` (10 seeds): how much a single policy learns;
  - fine-tuned (`E_pert_obl`) against from scratch (`E_pert_obl0`);
  - the student `F_pert_obl` against `F_pert` (10 seeds), and the planner with `F_pert_obl` as its own policy (`obl_F`);
  - time per decision.
- **Nothing is tuned to the exams.** If anything is changed after seeing them, it is chosen with library scenarios and reported.

## On CESGA

```bash
sbatch --export=ALL,MODE=joint,N=3000,SEED=3,ANGLE=35,NAME=joint_obl_v1 cluster/library.sbatch
sbatch --array=0-9 --dependency=afterok:<library> --export=ALL,COND=E_pert_obl,NO_EXAM=1 cluster/train.sbatch
sbatch --array=0-4 --dependency=afterok:<library> --export=ALL,COND=E_pert_obl0,NO_EXAM=1 cluster/train.sbatch
sbatch --array=0-9 --dependency=aftercorr:<E_pert_obl> --export=ALL,COND=F_pert_obl cluster/train_F.sbatch
sbatch --array=0-6 --dependency=afterany:<E_pert_obl> --export=ALL,TASKS=cluster/tasks/obl13_exam.txt cluster/task_batch.sbatch
sbatch --array=0-6 --dependency=afterany:<F_pert_obl> --export=ALL,TASKS=cluster/tasks/obl13_students.txt cluster/task_batch.sbatch
```

Results in `runs/zs/oblicuo_*/{obl_E,obl_F,oracles,students}/` and, at 0°, in `runs/robustness/`. `exam.sh` skips what is already done: if `E_pert_obl0` has not finished when the exams are run, relaunching the line is enough.

## Result (17 Nov)

Feasible manoeuvres completed, on the same scenarios. Medium perturbations.

| Row end | Seventh round | `obl_E` | Lost / gained | Collisions | Time per decision |
|---|---|---|---|---|---|
| −30° | 57.9 % | **79.6 %** | 2 / 125 | 0 → 0 % | 432 → 371 ms |
| −20° | 82.9 % | 85.0 % | 6 / 18 | 0 → 0 % | 323 → 300 ms |
| −10° | 91.2 % | 91.0 % | 4 / 3 | 0 → 0 % | 281 → 289 ms |
| 0° | 93.5 % | 93.5 % | 2 / 2 | 0.2 → 0.2 % | 256 → 244 ms |
| +10° | 92.8 % | 92.6 % | 6 / 5 | 0 → 0 % | 304 → 298 ms |
| +20° | 80.5 % | **90.3 %** | 4 / 58 | 0 → 0 % | 373 → 311 ms |
| +30° | 71.7 % | **82.2 %** | 18 / 76 | 0.2 → 0 % | 407 → 301 ms |

- **Criterion: met.** +11.0 points on average at ±20° and ±30°; −0.2 / 0.0 / −0.2 at −10°, 0° and +10°; 1 collision in 4,168 episodes.
- **Single policies** (mean over repetitions, at ±30°): E_pert 3–10 %, E_pert_obl 20–28 %, E_pert_obl0 27–45 %; all collide in half or more. At 0°: 57.6 / 51.4 / 57.0 %. From scratch tends to be better than fine-tuning (5 repetitions, large spread).
- Two exams of `E_pert_obl0` (seed 1, ±10°) were run before its training had finished and were repeated (`cluster/tasks/obl13_redo.txt`).
- Analysis: `uv run python experiments/13_oblique/analyse.py`.
- **Students (secondary):** `F_pert_obl` performs like `E_pert_obl` (19–48 % at the oblique angles; 51.2 % at 0°, against 57.8 % for F_pert). `obl_F` (oblique student as its own policy) gives the same as `obl_E` except at −20° (88.4 % against 85.0 %, p < 0.001). Not adopted: the main model had been fixed in advance.
- **Decision (17 Nov): `obl_E` becomes the best model, under the name eighth round** (`round8` in `experiments/11_robustness/exam.sh`). With a perpendicular row end it gives the same as the seventh round in the six conditions (no perturbations, medium, maximum, sensors, unknown dynamics and both): 96.9 / 93.5 / 89.6 / 92.4 / 91.5 / 91.3 %, no significant difference (p ≥ 0.5).

## Limitations

- A single oblique plot shape: straight row end, headland parallel to it. It does not cover wedge-shaped headlands or curved row ends.
- The angle is assumed known (it comes from the map).
