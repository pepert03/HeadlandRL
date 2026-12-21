# 08 · JEPA v2: label-free re-fitting through the vehicle estimate

**Question:** can a JEPA student correct its vehicle estimate **without labels** when the vehicle behaves differently, and drive better as a result? In experiment 01 it could not.

## Why experiment 01 failed (diagnosis of 5 November)

F_pert-JEPA's prediction error was the same with and without slip (0.009 against 0.009). The re-fitting had nothing to correct. The causes:

1. **The target overlapped with what it already saw:** it predicted the summary of a window that shared 24 of its 32 rows with the input history.
2. **Nothing forced it to attend to the dynamics:** JEPA learns what is easy to predict, and slip is not.
3. **The re-fitting did not touch the estimate:** the predictor was re-fitted as well, and it could absorb the change without modifying the 7 numbers the oracle receives.
4. **The oracle did not know the unmodelled dynamics:** even if the student detected the slip, it had no way of communicating it.

## Design (JEPA v2, `jepa_mode: bottleneck`)

- **Predictor with a physical bottleneck.** It receives only:
  - the **vehicle estimate** (what the oracle receives);
  - the current observation;
  - the actions from t to t+8.

  With that it predicts the summary (EMA target encoder) of the **next 8 rows**, with no overlap with the history. To predict well it needs a good estimate.
- **In training** (simulation) the predictor also learns with the true parameters. It thus becomes a vehicle model conditioned on them.
- **In re-fitting:** the predictor, the head and the target stay **frozen**. Only the history encoder changes, with an L2 anchor. Lowering the error forces the estimate to move.
- **Oracle E_full:** it knows the 7 parameters and also the 7 values of the unmodelled dynamics, with no learned summary (E_lat turned out unstable). Its student estimates 14 numbers.

## Conditions (10 seeds)

| Model | What it is |
|---|---|
| E_full | Oracle with the 14 numbers. Does knowing the unmodelled dynamics improve on E_pert? |
| F_full | RMA student of E_full (regression only) |
| F_full_jepa2 | JEPA v2 student of E_full |
| F_pert_jepa2 | JEPA v2 student of E_pert (7 numbers), to separate the effect of the design from that of E_full |
| Classical estimator | Least squares (`src/headland_rl/classical/identification.py`) with E_pert |

## Protocol, fixed before seeing results

- **Re-fitting:** the three perturbations of experiment 01. In each one, 3 rounds of 40 training-library episodes (without labels) and 300 gradient steps. Evaluated on the feasible scenarios of "in-distribution" and "OOD dynamics".
- **Measurements:**
  - success before and after;
  - error of the vehicle estimate before and after (in simulation the truth is known).
- **Success criterion:** the re-fitting improves success significantly (Welch's t across seeds, p < 0.05) in at least one perturbation, without getting worse in the others. The estimation error must go down in the same direction; otherwise, the improvement is not due to the intended mechanism.
- **If it is not met** it is reported as a negative result. Neither the perturbations nor the exam are changed to look for a positive one.

## Usage

```bash
uv run python experiments/08_jepa_bottleneck/adapt.py \
    --student runs/F_full_jepa2/seed_0/student_best.pt --config configs/train_F_full_jepa2.yaml \
    --perturbation slip_long=0.25 understeer=0.2
# on CESGA, per seed:
sbatch --array=0-9 --export=ALL,COND=F_full_jepa2 experiments/08_jepa_bottleneck/cluster/tta2.sbatch
```
