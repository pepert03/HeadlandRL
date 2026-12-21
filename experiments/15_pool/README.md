# Experiment 15 · Better policies in the planner's pool

**Question:** do better individual policies make the planner better?

**Where it comes from.** Experiment 14 (part A) produced a training recipe with which a single policy completes 70.3 ± 4.4 % of the exam, against 56.7 ± 14.2 % for the usual one. The best model (the eighth round of experiment 10) chooses among 80 policies trained with the old recipe and completes 93.5 % (`base`) and 91.3 % (`both`). The new policies have the same network and the same inputs, so they fit into the pool without touching the code.

**Status (26 Nov 2026):** done. On the development set the small pool wins (`nov_peq`, 21 policies). In the exam it completes more manoeuvres than the eighth round (+2.8 points in `base`), but with sensor noise and unknown dynamics together it collides more (3.3 % against 1.2 %): **it does not meet the criterion and is not adopted.** In the replication on a new exam of 1,200 scenarios the excess of collisions does not recur, but neither candidate meets both "completes more" and "does not collide more": **the eighth round remains the best model.** The new policies give the planner between 1 and 2 points, mostly in long manoeuvres.

## Variants

Only which policies are in the pool changes. The planner settings are those of the eighth round and are not touched.

| Name | Pool | Policies |
|---|---|---|
| `round8` | Today's (reference) | 80 |
| `nov_batch` | `round8` + the 10 of `E_pert_win_batch` (new recipe with 4 times more data; alone, 70.3 %) | 90 |
| `nov_gan` | `round8` + the 10 of `E_pert_win` (new recipe with the usual data; alone, 60.5 %) | 90 |
| `nov_both` | `round8` + the 20 | 100 |
| `nov_peq` | Its own + the 10 of `E_pert_win_batch` + the 10 of `E_pert_obl` (without the 70 old ones) | 21 |

- `nov_gan` is the control: it adds 10 policies that on their own are no better than the old ones. If it gains as much as `nov_batch`, what counts is having more policies, not better ones.
- `nov_peq` asks whether a few policies are enough when they are good.

## Selection with the development set (fixed on 26 Nov 2026, before launching)

- **Set:** `data/eval/dev_set_v2.json`, generated like the exam with another seed (600 scenarios, 537 feasible, none shared with the exam). This is its first use.
- **Conditions:** `base` (medium perturbations) and `both` (plus sensor noise and unknown dynamics).
- **Measure:** mean of the feasible manoeuvres completed in the two conditions.
- **Rule:** the variant with the highest measure wins. If two are within 0.5 points, the one with fewer policies.
- **Proceeding to the exam:** only if the winner meets all three on the development set:
  - it beats `round8` by at least **1.5 points** on the measure;
  - in neither condition does it collide in more than 0.5 points of scenarios above `round8`;
  - it decides in less than 500 ms on average in both.
- **If none passes:** negative result. The exam is not touched.
- **Question for `nov_peq`** (development set only): "21 policies are enough" if it is within 1.5 points or less of `round8` on the measure without colliding more (same 0.5-point margin).
- **What this size can distinguish:** 1.5 points are 8 scenarios out of 537. Smaller differences are not interpreted.

## Confirmation on the exam (fixed on 26 Nov 2026)

- **Once only and only the winner,** on `eval_set_v2` (600 scenarios, 541 feasible), compared scenario by scenario with the already examined eighth round.
- **Criterion conditions:** `base` and `both`. Secondary: `level0`, `level1`, `sensors` and `held_out`.
- **"Improves the planner":** in `base` or in `both` it gains at least **1.5 points** with p < 0.05 (exact McNemar), in the other it loses no more than 1 point and in neither does it collide in more than 0.5 points of scenarios above the eighth round.
- **If met:** it becomes the best model (ninth round). Before accepting it for oblique plots the ±20° and ±30° exams must be repeated.
- **If not met:** it is not adopted and reported as is.
- **Also reported:** by segments of the reference manoeuvre, time per decision and collisions.
- **Nothing is chosen with the exam.**

## Result on the development set (26 Nov; `analyse.py`)

Feasible manoeuvres completed (537 feasible out of 600):

| Variant | Policies | `base` | `both` | Measure | Against `round8` | Collisions (`base` / `both`) | ms per decision (`base` / `both`) |
|---|---|---|---|---|---|---|---|
| `round8` | 80 | 93.1 % | 91.4 % | 92.3 % | – | 0.3 / 1.8 % | 251 / 287 |
| `nov_batch` | 90 | 94.8 % | 94.4 % | 94.6 % | +2.3 | 0.2 / 1.2 % | 274 / 337 |
| `nov_gan` (control) | 90 | 93.1 % | 92.2 % | 92.6 % | +0.4 | 0.3 / 1.0 % | 283 / 295 |
| `nov_both` | 100 | 95.0 % | 94.4 % | 94.7 % | +2.4 | 0.2 / 1.8 % | 287 / 331 |
| **`nov_peq`** | **21** | 95.5 % | 94.2 % | **94.9 %** | **+2.6** | 0.2 / 1.2 % | 214 / 224 |

- **`nov_peq` wins.** The three variants with the `E_pert_win_batch` policies are within 0.5 points of each other, and the rule picks the one with fewer policies. Scenario by scenario against `round8`: 17 / 4 in `base` (p = 0.007) and 19 / 4 in `both` (p = 0.003).
- **It proceeds to the exam:** +2.6 points (1.5 were required), it does not collide more and decides in 214–224 ms.
- **What counts is that they are better, not that there are more:** the control `nov_gan` (10 more policies, but not better) stays at +0.4.
- **"Are 21 policies enough?": yes,** on the development set.
- **Where it gains: in long manoeuvres.** With 4 or 5 reference segments (59 scenarios), `base`: `round8` 61.0 %, `nov_gan` 61.0 %, `nov_batch` 78.0 %, `nov_peq` 79.7 %. In `both`: 62.7 / 64.4 / 72.9 / 74.6 %.
- **It drives more abruptly:** 2.64 °/step of steering against 1.38 (`base`).

## Result of the confirmation on the exam (26 Nov; `analyse.py --exam eval_set_v2 --winner nov_peq`)

`nov_peq` against the eighth round, on `eval_set_v2` (541 feasible out of 600). The only use of the exam in this experiment:

| Condition | `round8` (80) | `nov_peq` (21) | Difference | Only `nov_peq` succeeds / only `round8` (p) | Collisions, `round8` → `nov_peq` | ms per decision |
|---|---|---|---|---|---|---|
| **`base`** | 93.5 % | **96.3 %** | **+2.8** | 17 / 2 (0.0007) | 0.2 → 0.0 % | 244 → 183 |
| **`both`** | 91.3 % | 92.2 % | +0.9 | 18 / 13 (0.47) | **1.2 → 3.3 %** | 290 → 215 |
| `level0` | 96.9 % | 98.5 % | +1.7 | 12 / 3 (0.035) | 0.0 → 0.3 % | 211 → 179 |
| `level1` | 89.6 % | 89.8 % | +0.2 | 13 / 12 (1) | 0.0 → 0.2 % | 293 → 199 |
| `sensors` | 92.4 % | 94.8 % | +2.4 | 16 / 3 (0.004) | 1.0 → 0.8 % | 274 → 212 |
| `held_out` | 91.5 % | 94.8 % | +3.3 | 25 / 7 (0.002) | 1.5 → 1.3 % | 300 → 198 |

- **"Improves the planner": no.** It gains what is required in `base` (+2.8, p = 0.0007) and does not lose in `both`, but in `both` it collides in 2.2 points more of scenarios (20 against 7); the margin was 0.5. **Not adopted: the eighth round remains the best model.**
- **The excess of collisions is real in the exam:** 17 scenarios where only `nov_peq` collides and 4 where only the eighth round collides (p = 0.007).
- **It only appears with sensor noise and unknown dynamics together.** With each one separately it collides as often as the eighth round (5 against 6 and 8 against 9 scenarios).
- **What those 20 collisions look like:** 12 against a row and 8 from leaving the enclosure; 6 are infeasible scenarios; alleys narrower than average (2.32 m against 2.79). In those same scenarios the eighth round runs out of time in 9, succeeds in 8 and collides in 3.
- **It is less cautious:** it spends 7.9 % of the episode stopped (the eighth round, 12.1 %) and runs out of time in 73 scenarios (92). Part of what the eighth round left unfinished it finishes, and part it crashes.
- **The development set did not anticipate it:** there `nov_peq` collided less than the eighth round in `both` (7 against 11). Pooling the two sets (1,200 scenarios): 27 against 18 collisions (20 / 11, p = 0.15).
- **A flaw in the criterion, seen afterwards:** the 0.5-point margin is 3 scenarios, less than the eighth round itself varies from one set to another (11 and 7). With 600 scenarios such a small difference cannot be distinguished. The verdict stands as it was fixed.
- **What is established** (exam): with 21 policies instead of 80 it completes more manoeuvres in 4 of the 6 conditions (p < 0.05) and decides 15–35 % faster (179–215 ms). By segments, in `base`: 1 segment, 99.7 % against 98.3 %; 3 segments, 97.0 % against 92.8 %; 4 or 5 segments, 79.0 % against 72.6 %.
- **What is not done:** examining `nov_batch` or `nov_both` now would be choosing with the exam. Any new variant (or repeating this comparison) needs a new exam.

## Replication on a new exam (fixed on 26 Nov 2026, before generating it)

**Why.** On `eval_set_v2` `nov_peq` completes more but collides more in `both`; on the development set it collided less. With 600 scenarios and 7–20 collisions this cannot be distinguished. `eval_set_v2` has already been used for this question, so a new and larger exam is needed.

- **Exam:** `data/eval/eval_set_v3.json`, generated like `eval_set_v2` with another seed (2029) and twice the scenarios: 1,200 (240 per family, 200 edge cases and 40 nominal). It is checked that none coincides with those of `eval_set_v2` or of the development set.
- **Models:** `round8` (reference), `nov_peq` (the one chosen with the development set) and `nov_batch` (second candidate).
  - `nov_batch` keeps the 70 old policies, in case they are what provides the caution. On the development set it performed like `nov_both` with fewer policies. It has never been examined.
- **Criterion conditions:** `base` and `both`. Secondary: `level0`, `level1`, `sensors` and `held_out`.
- **For each candidate, against `round8` and scenario by scenario:**
  - **"Completes more":** in `base` or in `both` it gains at least 1.5 points with p < 0.025 (exact McNemar; the 0.05 is split between the two candidates), and in the other it loses no more than 1 point.
  - **"Does not collide more":** in `base` and in `both`, the upper bound of the one-sided 95 % confidence interval of the difference in scenarios with a collision (candidate minus eighth round, paired, over the 1,200) is below **1 point**.
  - **"Collides more":** in `base` or in `both` it collides in more scenarios with p < 0.05 (exact McNemar on the collisions).
- **Verdict:** the candidate that meets "completes more" and "does not collide more" is adopted as the best model (ninth round). If both meet it, `nov_peq`, for having fewer policies. If one completes more but reaches neither "does not collide more" nor "collides more", safety remains undecided and it is not adopted.
- **The interval:** with x scenarios where only the candidate collides, y where only the eighth round collides and N = 1,200, the difference is (x − y) / N and its standard error √(x + y − (x − y)² / N) / N; the bound is the difference plus 1.645 standard errors.
- **What this size can distinguish:** if both collide equally (about 15 discordant scenarios on each side), the bound is around +0.75 points and passes. An excess like that of `eval_set_v2` (2.2 points) would not pass.
- **The `eval_set_v2` result stands** as written above. This replication decides whether anything is adopted.
- **Nothing is chosen with this exam.**
- **Generated (26 Nov, CESGA job 12060057):** 1,200 scenarios, 1,073 feasible (599 with 1 segment, 16 with 2, 322 with 3, 51 with 4 and 85 with 5), 629 mirrored. None repeated or shared with `eval_set_v2` or with the development set.

## Result of the replication (26 Nov; `analyse.py --replicate`)

`eval_set_v3`, 1,073 feasible out of 1,200. Feasible manoeuvres completed and, in brackets, scenarios with a collision:

| Condition | `round8` (80) | `nov_peq` (21) | Against `round8` (p) | `nov_batch` (90) | Against `round8` (p) |
|---|---|---|---|---|---|
| **`base`** | 92.1 % (0.2 %) | 93.3 % (0.2 %) | +1.2 (0.041) | 93.7 % (0.2 %) | **+1.6 (0.008)** |
| **`both`** | 89.0 % (1.6 %) | 90.1 % (1.7 %) | +1.1 (0.14) | 90.8 % (1.9 %) | **+1.8 (0.011)** |
| `level0` | 94.6 % (0.5 %) | 96.6 % (0.1 %) | +2.0 (0.0003) | 96.6 % (0.2 %) | +2.0 (< 0.0001) |
| `level1` | 85.7 % (0.2 %) | 86.4 % (0.2 %) | +0.7 (0.40) | 87.7 % (0.2 %) | +2.0 (0.003) |
| `sensors` | 91.6 % (0.3 %) | 92.5 % (0.4 %) | +0.9 (0.11) | 93.3 % (0.4 %) | +1.7 (0.002) |
| `held_out` | 89.5 % (1.0 %) | 91.3 % (1.2 %) | +1.9 (0.006) | 91.4 % (1.2 %) | +2.0 (0.003) |

Collisions scenario by scenario in the criterion conditions (only the candidate collides / only the eighth round; 95 % upper bound of the difference):

| Candidate | `base` | `both` |
|---|---|---|
| `nov_peq` | 1 / 1; +0.19 points | 15 / 14; +0.82 points |
| `nov_batch` | 2 / 1; +0.32 points | 15 / 11; **+1.03 points** |

- **`nov_peq`: "completes more", no; "does not collide more", yes.** It gains 1.2 and 1.1 points; 1.5 with p < 0.025 were required.
- **`nov_batch`: "completes more", yes; "does not collide more", no.** It gains 1.6 and 1.8 points (p = 0.008 and 0.011), but the collision bound in `both` is +1.03 points and the margin was 1. It misses by 0.03 points. "Collides more": no either (p = 0.56).
- **Verdict: neither is adopted.** The eighth round remains the best model.
- **The excess of collisions of `nov_peq` on `eval_set_v2` does not recur:** here it collides in 20 scenarios out of 1,200 in `both`, and the eighth round in 19.
- **The gain in completion is consistent and small:** both candidates gain in all 6 conditions, between 0.7 and 2.0 points. On `eval_set_v2` and on the development set `nov_peq` had gained 2.4–2.8.
- **It is still in long manoeuvres** (4 or 5 segments, 136 scenarios): in `base`, 66.9 % (`nov_peq`) and 67.6 % (`nov_batch`) against 59.6 %; in `both`, 55.1 % and 57.4 % against 49.3 %.
- **21 policies perform like 80,** and decide in 181–229 ms instead of 249–337. `nov_batch` takes as long as the eighth round.
- **`nov_peq` steers more abruptly** (2.39 °/step against 1.33 in `base`); `nov_batch`, little more than the eighth round (1.60).
- **Everything pooled, descriptive only** (not part of the criterion):
  - `nov_peq`, 2,400 scenarios (development, `v2` and `v3`): `base` 94.6 % against 92.7 % (58 / 17); `both` 91.7 % against 90.2 % (71 / 39); collisions in `both`, 47 against 37 (35 / 25, p = 0.25).
  - `nov_batch`, 1,800 scenarios (development and `v3`): `base` 94.0 % against 92.4 %; `both` 92.0 % against 89.8 %; collisions in `both`, 30 against 30.
- **The new exam is somewhat harder for the eighth round:** 94.6 / 92.1 / 85.7 % (`level0` / `base` / `level1`) and 89.0 % in `both`, against 96.9 / 93.5 / 89.6 % and 91.3 % on `eval_set_v2`. It has more 4- or 5-segment manoeuvres (12.7 % of the feasible ones against 11.5 %) and in them the eighth round completes 59.6 % (72.6 % on `eval_set_v2`).

## Usage

```bash
# development set (CESGA): 5 variants x 2 conditions, about 10 minutes each with 32 cores
sbatch --job-name=res15_dev --array=0-9 --export=ALL,TASKS=cluster/tasks/pool15_dev.txt cluster/task_batch.sbatch
uv run python experiments/15_pool/analyse.py                      # table and selection rule

# confirmation of the winner on the exam
sbatch --job-name=res15_ex --array=0-5 --export=ALL,TASKS=cluster/tasks/pool15_exam.txt cluster/task_batch.sbatch
uv run python experiments/15_pool/analyse.py --exam eval_set_v2 --winner <name>

# replication on a new exam: generate it and evaluate round8, nov_peq and nov_batch in 6 conditions
J=$(sbatch --parsable --job-name=res15_gen --array=0 --export=ALL,TASKS=cluster/tasks/pool15_v3_gen.txt cluster/task_batch.sbatch)
sbatch --dependency=afterok:$J --job-name=res15_v3 --array=0-17 --export=ALL,TASKS=cluster/tasks/pool15_v3.txt cluster/task_batch.sbatch
uv run python experiments/15_pool/analyse.py --replicate            # replication criterion
```

Results are stored in `runs/pool15/<variant>/<condition>/exam_<set>/`.
