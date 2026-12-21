# Experiment 18 · The learned model as a safeguard against stronger dynamics

**Question:** does the planner collide less when the dynamics are stronger than expected if it imagines with a learned correction of the steering and speed response, without losing manoeuvres in any condition?

**Where it comes from.** It is the second of the three lines of work requested on 28 November. In experiment 16 the correction with a learned basis (`hibc`) did not meet the criterion of that time, which required completing more manoeuvres. What it did do was bring collisions with unknown dynamics ×1.5 down from 3.7 % to 1.7 % (p = 0.0005). Two problems remained:

- It lost 2.4 points with sensor noise. Untested suspicion: the 24 functions the network adds to the position correction fit part of the noise. In displacement and yaw the network did not improve on the hand-written functions at all.
- The training family had no "limit"-type effect, and what costs the most manoeuvres with the reserved dynamics is the shorter steering stop on one side.

**Note on the criterion.** The safety goal is set after having seen the result of `hibc` on the development set. That is why the variants here are new, are chosen again with the development set and are confirmed only once on an exam not used for this question.

## Variants

Each one is the eighth round with the learned-basis correction only in the actuators (`base_cin=0`): the speed and steering response is corrected with the network; displacement and yaw, with today's hand-written functions, exactly (test `test_actuator_only_basis_keeps_current_motion`).

| Variant | Basis | What it saw during training |
|---|---|---|
| `hiba` | `runs/model16/base.npz` (that of experiment 16, not retrained) | The usual family: no limit-type effect |
| `hibt` | `runs/model18/base_t.npz` (retrained) | The family with limits (`LimitEffectFamily`): steering stop on each side up to 30 % shorter, rate-limited steering (12–60 °/s) and maximum speed up to 20 % lower |

**What changes in what can be claimed.** Two of the new effects of `hibt` are of the same type as two of the exam's reserved dynamics (shorter stop on one side and rate-limited steering), with other ranges. With `hibt`, the steering part of the reserved dynamics is no longer "something it has not seen". `hiba` does measure it as unseen.

## Selection with the development set (fixed on 28 Nov 2026, before launching)

- **Set:** `dev_set_v2` (537 feasible out of 600), conditions `base`, `held_out`, `held_out15`, `held_out2` and `both`. The eighth round is already evaluated in all five (experiment 16).
- **"Recovers safety":** pooling `held_out15` and `held_out2`, it collides in fewer scenarios than the eighth round with p < 0.05 (exact McNemar).
- **"Does not lose manoeuvres":** in none of the five conditions does it complete more than 1 point less than the eighth round.
- **"Does not spoil the normal case":** in `base`, `held_out` and `both` it does not collide in more scenarios with p < 0.05.
- **Proceeds to the exam:** the variant that meets all three. If both meet them, the one that removes more collisions; if tied, `hiba` (it has not seen the limits and needs no retraining).
- **If none meets them:** negative result, without touching the exam.
- **Also reported:** whether `hiba` recovers the 2.4 points `hibc` lost in `both`: this tests the suspicion about the position functions.

## Confirmation on the exam (fixed on 28 Nov 2026)

- **Exam:** `eval_set_v3` (1,200 scenarios). It has not been used with dynamics ×1.5 or ×2, nor for any variant of the hybrid model.
- **Once only and only the chosen one,** against the eighth round, in the five conditions.
- **Met** if, pooling `held_out15` and `held_out2`, it collides in fewer scenarios with p < 0.05; in no condition does it lose more than 1 point; and in `base`, `held_out` and `both` the 95 % upper bound of the difference in scenarios with a collision is below 1 point.
- **If met,** it becomes the best model (ninth round): it does not lose in the normal case and is safer when the dynamics depart from what is expected.

## Result on the development set (28 Nov 2026; `analyse.py`): no variant meets it

**What was trained.** The basis with limits (`base_t.npz`) was trained on 18,494 perturbed vehicles (4 million steps) in 8 minutes. On held-out vehicles it predicts the steering response with a third of the error of not correcting (0.0084 rad against 0.022 with 80 steps seen).

`dev_set_v2`, 537 feasible out of 600. Difference in manoeuvres completed against the eighth round and, in brackets, scenarios with a collision:

| Condition | `round8` | `hiba` | `hibt` | `hibc` (experiment 16) |
|---|---|---|---|---|
| `base` | 93.1 % (0.3 %) | 0.0 (0.5 %) | +0.2 (0.5 %) | 0.0 (0.5 %) |
| `held_out` (×1) | 91.4 % (1.2 %) | −0.7 (1.2 %) | −0.2 (0.8 %) | −0.6 (1.0 %) |
| `held_out15` (×1.5) | 88.1 % (3.7 %) | +0.2 (**1.7 %**) | −0.7 (2.7 %) | 0.0 (1.7 %) |
| `held_out2` (×2) | 83.1 % (4.8 %) | +0.9 (3.3 %) | +0.9 (3.5 %) | +1.1 (3.3 %) |
| `both` (×1 and noise) | 91.4 % (1.8 %) | **−2.8** (1.8 %) | **−3.5** (3.5 %) | −2.4 (1.7 %) |

With ×1.5 and ×2 together, scenarios where only the variant collides / only the eighth round: `hiba` 5 / 26 (p = 0.0002), `hibt` 7 / 21 (p = 0.013).

- **"Recovers safety": yes, both.** With stronger dynamics they collide in fewer scenarios than the eighth round.
- **"Does not lose manoeuvres": no.** With sensor noise `hiba` loses 2.8 points (p = 0.008) and `hibt` 3.5 (p = 0.0002); 1 was allowed.
- **"Does not spoil the normal case":** `hiba` yes; `hibt` no (in `both` it collides in 15 new scenarios against 5 fewer, p = 0.04).
- **Verdict as fixed: negative result. The exam is not touched** and the eighth round remains the best model.
- **The suspicion was false.** Removing the network functions from the position correction recovers nothing with sensor noise (−2.8 against −2.4). What does the damage is the actuator correction itself: it is fitted with the measured speed and steering, which carry noise, and what it predicts with them worsens what is imagined.
- **Training with limits does not help:** `hibt` does not complete more than `hiba` with strong dynamics and is worse with noise.
- **What still stands:** without sensor noise, the learned actuator correction cuts collisions with strong dynamics by more than half (22 → 10 with ×1.5) without losing manoeuvres. To use it, the regression would need to account for the noise in its own inputs, or be switched off when noise is declared.

## Usage

```bash
# CESGA: data with limits and retrained basis; then the two variants with the development set
J=$(sbatch --parsable --job-name=s18_ent --array=0 --export=ALL,TASKS=cluster/tasks/safety18_train.txt cluster/task_batch.sbatch)
sbatch --job-name=s18_a --array=0-4 --export=ALL,TASKS=cluster/tasks/safety18_hyba.txt cluster/task_batch.sbatch
sbatch --dependency=afterok:$J --job-name=s18_t --array=0-4 --export=ALL,TASKS=cluster/tasks/safety18_hybt.txt cluster/task_batch.sbatch
uv run python experiments/archive/18_safety/analyse.py
```

Results are stored in `runs/model18/<variant>/<condition>/exam_dev_set_v2/`.
