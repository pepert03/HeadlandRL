# Experiment 19 · A learned model of which manoeuvres are feasible

**Question:** does the planner with specialists stop colliding in the infeasible scenarios, without losing manoeuvres in the feasible ones, if it learns to recognise when a manoeuvre cannot be done and is cautious only there?

**Where it comes from.** It is the third of the three lines of work requested on 28 November. In experiment 17 the pool with specialists (`long_batch`) completed between 3 and 4.7 more points than the eighth round on a new exam, but was not adopted: in the infeasible scenarios it attempts the manoeuvre and collides (22 scenarios against 4 in `dev_edge_v1`, p = 0.0001). Requiring more agreement between the imagined vehicles (a quorum of 4 of 5) removes those collisions, but applied always it costs 4.8 points, because it slows difficult manoeuvres as much as impossible ones.

## The feasibility model (`feasibility.py`)

- **What it is:** a small network (two layers of 32) that gives the probability that a manoeuvre of 5 segments or fewer exists.
- **Inputs:** the geometry, given by the map (headland width, alley spacing, alleys to the goal, row-end angle), and the vehicle (wheelbase and maximum steering). Lengths are divided by the minimum turning radius.
- **What it is trained on:** drawn scenarios and the label given by the classical planner with exhaustive search (`data/eval/feasible_train_v1.json`, seed 2040: 5,000 edge cases and 1,600 from the four normal regimes). Nobody labels by hand, but it is supervised learning with simulator labels, not self-supervised. No scenario from the exams or the development sets is used.
- **While driving:** the real vehicle is not known. At each decision the probability is averaged over the filter's particles, each with its weight (`rollout.py`, `feasibility=<npz>`). At start-up the filter only has its prior; it sharpens in the first seconds of motion.
- **What the planner does with it:**
  - **quorum** (`pos_uq`, `pos_q`): below the threshold, a plan only counts if it ends well with `pos_q` of the 5 imagined vehicles;
  - **veto** (`pos_uv`): below the threshold it is not attempted; if already moving, it brakes and waits stopped.

## Part A · The ceiling, without running anything (`ceiling.py`, 28 Nov 2026)

With the results of experiment 17, what a planner that is cautious only in the flagged scenarios would do is composed scenario by scenario. Flagging with the oracle (truly infeasible) gives the ceiling; flagging with a prototype of the model (trained on the labels of the previous exams, only for this exploration) and the real vehicle gives an idea of what is achievable.

`dev_edge_v1`, `both` (375 feasible and 425 infeasible). `long_batch`: 84.5 % of the feasible ones and 22 collisions in infeasible ones; eighth round: 73.9 % and 4.

| Where it is cautious | Mode | Feasible completed | Collisions in infeasible |
|---|---|---|---|
| Oracle | quorum | 84.5 % | 10 |
| Oracle | veto | 84.5 % | 0 |
| Prototype, threshold 0.3 | quorum | 84.3 % | 11 |
| Prototype, threshold 0.3 | veto | 83.5 % | 8 |
| Prototype, threshold 0.5 | quorum | 82.1 % | 9 |
| Prototype, threshold 0.5 | veto | 80.5 % | 2 |

On `dev_set_v2` (`both`) the cost of the prototype is 0 to 0.7 points depending on the threshold.

- **There is room:** knowing which scenarios are infeasible, the defect disappears without losing a single manoeuvre.
- **The prototype is right in 92.8 % of the edge cases** with the real vehicle, and with that it removes between half and almost all of the collisions in exchange for 0 to 4 points in the edge cases.
- **What this ceiling does not say:** while driving the vehicle is estimated, and at start-up hardly anything is known about it. That is what the variants measure.

## Part B · Variants (fixed on 28 Nov 2026, before launching)

Each one is `long_batch` with the feasibility model:

| Variant | Options | What it does |
|---|---|---|
| `pos_q` | `pos_uq=0.5:pos_q=4` | Quorum of 4 of 5 where the probability is below 0.5 |
| `pos_qv` | `pos_uq=0.5:pos_q=4:pos_uv=0.2` | The same, and below 0.2 it is not attempted |
| `pos_v` | `pos_uv=0.5` | Below 0.5 it is not attempted |

**Rules** (those of the second part of experiment 17, unchanged):

- **Sets:** `dev_edge_v1` (375 feasible and 425 infeasible) and `dev_set_v2`, conditions `base` and `both`.
- A variant is valid if:
  - **it removes the defect:** in the infeasible ones of `dev_edge_v1` with `both` it collides in fewer scenarios than `long_batch` with p < 0.05 and not in more than the eighth round with p < 0.05 (exact McNemar);
  - **it does not cost manoeuvres:** on `dev_set_v2`, the mean of `base` and `both` does not drop more than 1 point relative to `long_batch`.
- **The one chosen** is the one with the most manoeuvres on `dev_set_v2`; within 0.5 points, the first in the table.
- **If none is valid:** negative result, without touching any exam.
- **Also reported:** feasible manoeuvres completed in `dev_edge_v1` and the mean probability the model gives to feasible and infeasible scenarios at the end of the episode.

### Result of part B (28 Nov 2026; `analyse.py`): no variant is valid, narrowly

**The trained model.** 6,600 labelled scenarios (60 % feasible), none from the exams or the development sets. With the real vehicle it is right in 92.5 % of the edge cases (`dev_edge_v1`) and 98.2 % of `dev_set_v2`.

| Model | Infeasible with a collision (`dev_edge_v1`, `both`) | Against `long_batch` (p) | Against the eighth round (p) | Feasible completed in `dev_edge_v1` (`both` / `base`) | `dev_set_v2` (mean) |
|---|---|---|---|---|---|
| `round8` | 4 | | | 73.9 / 77.3 % | 92.3 % |
| `long_batch` | 22 | | | 84.5 / 89.9 % | 96.3 % |
| `pos_q` (quorum below 0.5) | 13 | 3 / 12 (0.035) | 12 / 3 (0.035) | 82.7 / 88.8 % | 95.7 % |
| `pos_qv` (quorum below 0.5, veto below 0.2) | 13 | 3 / 12 (0.035) | 12 / 3 (0.035) | 81.9 / 85.6 % | 95.4 % |
| `pos_v` (veto below 0.5) | **8** | 0 / 14 (0.0001) | 8 / 4 (0.39) | 78.4 / 79.5 % | 94.3 % |

Against another model: infeasible scenarios where only the variant collides / only the other.

- **`pos_v` removes the defect** (8 collisions in infeasible scenarios against 22, with no new ones; indistinguishable from the eighth round), **but costs 2.0 points** on `dev_set_v2` and 1 was allowed. Even so it is 2.0 points above the eighth round.
- **`pos_q` and `pos_qv` cost little** (0.6 and 0.9 points) **but are not enough:** they bring collisions down to 13, which is still more than the eighth round (p = 0.035).
- **Verdict as fixed: negative result. No exam is touched.**
- **The model discriminates well while driving:** at the end of the episode it gives on average 0.85 to feasible manoeuvres and 0.29–0.33 to infeasible ones. With the veto below 0.5 it stops attempting 76 % of the decisions in the infeasible ones and 10 % in the feasible ones.
- **What is seen:** between the quorum (cheap, insufficient) and the veto below 0.5 (sufficient, expensive) there is a compromise that these three variants do not cover.

### Second batch (fixed on 28 Nov 2026, before launching): the veto with intermediate thresholds

| Variant | Options | What it does |
|---|---|---|
| `pos_v4` | `pos_uv=0.4` | Below 0.4 it is not attempted |
| `pos_v3` | `pos_uv=0.3` | Below 0.3 it is not attempted |
| `pos_qv3` | `pos_uq=0.5:pos_q=4:pos_uv=0.3` | Quorum of 4 of 5 below 0.5, and below 0.3 it is not attempted |

Same sets, same rules and same order of preference (table order). **Note:** this is the second time thresholds are chosen with these development sets, so what comes out here may be fitted to them. That is why the confirmation on the new exam is what decides, and if this batch also fails to give a valid variant there will be no third.

### Result of the second batch (28 Nov 2026): `pos_v3` is valid and proceeds to the exam

| Model | Infeasible with a collision (`dev_edge_v1`, `both`) | Against `long_batch` (p) | Against the eighth round (p) | Feasible completed in `dev_edge_v1` (`both` / `base`) | `dev_set_v2` (mean) |
|---|---|---|---|---|---|
| `pos_v4` (veto below 0.4) | 9 | 0 / 13 (0.0002) | 9 / 4 (0.27) | 80.3 / 82.1 % | 94.7 % |
| `pos_v3` (veto below 0.3) | **10** | 0 / 12 (0.0005) | 10 / 4 (0.18) | 82.1 / 83.7 % | **95.5 %** |
| `pos_qv3` (quorum below 0.5, veto below 0.3) | 10 | 2 / 14 (0.004) | 10 / 4 (0.18) | 81.3 / 83.7 % | 95.2 % |

- **`pos_v3` meets both rules:** it removes the defect (10 collisions in infeasible scenarios against 22, with no new ones; indistinguishable from the eighth round) and costs 0.8 points on `dev_set_v2` (1 was allowed). It is 3.2 points above the eighth round.
- **`pos_v4` and `pos_qv3` remove the defect but cost 1.6 and 1.1 points.**
- **Chosen: `pos_v3`. It proceeds to the exam `eval_set_v5`.**
- **What it really costs is in the edge cases:** in `dev_edge_v1` it completes 82.1 % of the feasible ones with `both` (84.5 % without the model) and 83.7 % with `base` (89.9 %). It gives up on 4 % of the decisions in manoeuvres that were feasible.
- **Caution:** the 0.3 threshold was chosen in the second pass over the same sets, and it meets the cost rule by 0.2 points. The new exam decides.

## Confirmation on a new exam (fixed on 28 Nov 2026)

- **Exam:** `eval_set_v5`, generated like `eval_set_v4` with seed 2032 (1,200 scenarios). It was the one planned in experiment 17 and was never generated.
- **Once only and only the chosen one,** against the eighth round, in `base` and `both` (secondary: `level0`, `level1`, `sensors`, `held_out`).
- **"Completes more":** at least 1.5 more points in `base` or in `both` with p < 0.05, without losing more than 1 point in the other.
- **"Does not collide more":** in both, the 95 % upper bound of the difference in scenarios with a collision below 1 point.
- **If it meets both,** it becomes the best model (ninth round).

## Result of the confirmation (28 Nov 2026; `analyse.py --confirm pos_v3`): it completes more, but does not meet "does not collide more"

`eval_set_v5`: 1,200 new scenarios (seed 2032), 1,080 feasible. `pos_v3` against the eighth round, the only use of this exam:

| Condition | `round8` | `pos_v3` | Difference | Only `pos_v3` succeeds / only the eighth (p) | Collisions, eighth → `pos_v3` | Only `pos_v3` collides / only the eighth | 95 % bound |
|---|---|---|---|---|---|---|---|
| **`base`** | 91.8 % | **95.2 %** | **+3.4** | 44 / 7 (< 0.0001) | 0.2 → 0.1 % | 0 / 2 | +0.06 |
| **`both`** | 89.4 % | **93.4 %** | **+4.0** | 53 / 10 (< 0.0001) | 1.7 → 2.0 % | 17 / 13 | **+1.23** |
| `level0` | 95.6 % | 98.1 % | +2.5 | 32 / 5 (< 0.0001) | 0.4 → 0.2 % | 2 / 5 | +0.18 |
| `level1` | 86.1 % | 90.1 % | +4.0 | 52 / 9 (< 0.0001) | 0.1 → 0.0 % | 0 / 1 | +0.08 |
| `sensors` | 90.3 % | 94.1 % | +3.8 | 49 / 8 (< 0.0001) | 1.0 → 1.0 % | 8 / 8 | +0.65 |
| `held_out` | 89.0 % | 94.2 % | +5.2 | 66 / 10 (< 0.0001) | 1.2 → 1.2 % | 11 / 10 | +0.83 |

- **"Completes more": yes,** between 2.5 and 5.2 points in all six conditions.
- **"Does not collide more": no.** In `both` it collides in 24 scenarios against 20 (17 new and 13 fewer, p = 0.59) and the 95 % upper bound is +1.23 points; the margin was 1.
- **Verdict as fixed: not adopted.** The eighth round remains the best model.
- **The infeasible-scenario defect no longer appears** (descriptive):

  | Scenarios | Only `pos_v3` collides / only the eighth, `both` | In the six conditions |
  |---|---|---|
  | Infeasible (120) | 4 / 4 | 11 / 7 (p = 0.48) |
  | Feasible (1,080) | 13 / 9 (p = 0.52) | 27 / 32 (p = 0.60) |
  | All | 17 / 13 (p = 0.59) | 38 / 39 |

  In experiment 17, `long_batch` collided too often in the infeasible ones (16 / 5 in the six conditions, p = 0.03). Here, in `both`, it collides in 5 of the 120 infeasible ones, the same as the eighth round. Across the six conditions it collides as often as the eighth round (38 / 39; bound +0.22).
- **Why it still does not meet it.** The criterion requires showing, in `both` alone, that it does not collide more than 1 point more. With 1,200 scenarios and about 30 where one collides and the other does not, that is only met if the variant collides in the same number or fewer; a difference of 4 scenarios, indistinguishable from chance, is enough to fail it. The same happened to `long_batch` (+1.25).
- **The veto acts where it should:** it gives up in 50 % of the decisions in the infeasible scenarios and in 0.9 % of those in the feasible ones. It stays stopped less than the eighth round (9.3 % of the time against 13.8 %) and decides somewhat faster (250 and 287 ms against 290 and 325).
- **What remains to be decided** (not a technical decision): whether the safety criterion should be required in `both` alone with this exam size, or measured with more scenarios. Changing it now, with the result in front of us, would not be clean; if it is changed, another exam would be needed.

## Usage

```bash
uv run python experiments/19_feasibility/ceiling.py --model runs/feasible19/prototype.npz   # part A, runs nothing

# CESGA: labelled scenarios and model; then the three variants on the two development sets
J=$(sbatch --parsable --job-name=p19_ent --array=0 --cpus-per-task=64 --export=ALL,TASKS=cluster/tasks/feas19_train.txt cluster/task_batch.sbatch)
sbatch --dependency=afterok:$J --job-name=p19 --array=0-11 --export=ALL,TASKS=cluster/tasks/feas19_dev.txt cluster/task_batch.sbatch
uv run python experiments/19_feasibility/analyse.py
```

Results are stored in `runs/feasible19/<variant>/<condition>/exam_<set>/`.
