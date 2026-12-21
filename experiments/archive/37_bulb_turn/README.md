# Experiment 37 · Making TurnWM do a bulb turn when it is faster

**Closed on 16 Dec 2026, without a candidate.** The model learns the bulb turn if 45 % of the guide paths are bulb turns (18 of 23 manoeuvres), but with this vehicle it takes about 5 s longer, loses 2.5 points of manoeuvres in our own simulator and crashes if the side walls are close, because it does not see them. TurnWM (`ss10_r`) does not change. `eval_set_v13` has not been built.

**Question:** TurnWM (`ss10_r`, experiments 31 and 33) never makes a bulb turn: in the 94 manoeuvres of the final exam where the bulb turn fits, it always solves them by reversing (3 to 9 segments). If it is taught with guide paths that are bulb turns whenever the bulb turn fits, and each change of direction is penalised more, does it learn to do it without taking much longer, without losing manoeuvres and without crashing more?

**Purpose**, if it does not save time: with an implement or a trailer reversing is awkward or impossible, which is why tractors make bulb turns. Visibility is also worse when reversing, and each change of direction wears the transmission.

**Background.** Requested on 14 Dec 2026. First version ("Yes, prepare it"): bulb turn only when it is faster to drive; it was not launched (see below, "Result of the preparation"). Second version, the one in this README: "Yes, prepare it with a bulb turn whenever it fits", after asking whether it could be done with other weights in the reward.

## What is known before starting

- **A bulb turn** is a forward-only turn: the vehicle swings out to the opposite side and comes back in a wide arc. It fits when the target row is less than two turning radii away (a simple arc does not reach) and the headland is deep enough (at least two radii plus 2.32 m).
- **In November** (`docs/reporting.md`, 13 and 17 Nov): a bulb turn takes about 13 s and reversing in a deep headland up to 27.6 s. Only 104 of 1 936 guide paths swung out to the opposite side, and the simulator's side walls, at 2 m, got in the way of the swing (scenario 182).
- **Why TurnWM does not do it:** its reward is to advance along the Hybrid A* guide path, and Hybrid A* chooses the cheapest path in metres, with reversing and each change of direction at a fixed cost. That path is almost never a bulb turn even when the headland allows one.

## What is built (fixed on 14 Dec 2026, before launching)

**1. Guide paths with bulb turns** (`src/headland_rl/classical/bulb_turn.py`, criterion `always`). For each scenario the path of up to 5 segments is planned as usual. If it includes reversing, a forward-only one is also planned; if it exists, that is the guide path.

**2. Each change of direction subtracts 6 from the reward instead of 2** (`w_gear_switch`). The reward counts 1 per second, and a change of direction costs about 3 s, so before each change was worth about 5 and now about 9. A 3-segment manoeuvre now costs about 18, more than the 2–5 extra seconds of the bulb turn. This is reinforcement: the main thing is the guide path, because the large reward is advancing along it.

**3. Side walls at 6 m** instead of 2 m, in training and in the exam. In a real vineyard the headland continues to the sides (a track or the headland of the neighbouring rows); at 2 m the bulb turn almost never fits.

**4. Library `joint_c6_bulb_v1`:** the same 2 000 candidates as `joint_c6_v1` (same seed, 23, and same ranges, with jumps of 1 to 6 rows), with the walls at 6 m and the guide paths of point 1 (`--x-margin 6 --bulb always`).

**5. Training `bb10_r`:** the same as TurnWM (`configs/train_lat_mj_c6s.yaml`: MuJoCo, memory of 32, sensor noise, 3 seeds of 5.3 h) with points 2 to 4 (`configs/train_lat_mj_c6bulb.yaml`). Nothing else changes: neither the network nor the stopping rule (that of experiment 33, not recalibrated). The guide path only enters the training reward; in the exam the model does not see it.

**6. Development exam `dev_set_v2_walls6`:** `dev_set_v2` with the walls at 6 m (`scripts/derive_exam.py --x-margin 6 --relabel`), annotated with `annotate.py`: which feasible manoeuvres the bulb turn fits in. `eval_set_v12` (already used) is not used, nor is `eval_set_v13` built yet.

| Name | What it is |
|---|---|
| `ss10_r` | TurnWM as is (walls at 2 m, the usual guide paths, change of direction at −2) |
| `bb10_r` | the same, trained with walls at 6 m, a bulb turn whenever it fits and change of direction at −6 |

**Conditions:** MuJoCo in the field (`mj1`) and our own simulator without perturbations (`base`). Both systems are also examined on `dev_set_v2` (walls at 2 m), for information only.

## Rules (fixed on 14 Dec 2026, before launching)

On `dev_set_v2_walls6`, comparing `bb10_r` with `ss10_r` scenario by scenario:

- **P1, learns the bulb turn:** in MuJoCo in the field, at least half of the completed manoeuvres where the bulb turn fits are done in a single segment.
- **P2, not much slower:** in those manoeuvres, among those completed by both, `bb10_r` takes on average at most 5 s more than `ss10_r`. The p of the difference being below 5 s (one-sided Wilcoxon) is also reported, but it does not decide.
- **P3, does not lose:** in MuJoCo in the field and in our own simulator, `bb10_r` does not complete more than 2 points fewer feasible manoeuvres than `ss10_r`, nor has significantly more scenarios with a crash (McNemar, p < 0.05).

**Candidate if all three hold.** It would then be confirmed once on a new exam (`eval_set_v13`, with the walls at 6 m), with the same rules.

**Prediction:** P1 holds (60–90 % bulb turns: the guide path and the penalty push in the same direction); P2 holds (2–4 s more); P3 holds in manoeuvres, but it may crash slightly more, because the swing brings the vehicle closer to the walls.

## How it is launched

`python experiments/archive/37_bulb_turn/tasks.py` writes the CESGA tasks (`cluster/tasks/lat37_*.txt`):

1. **Functional test** (`lat37_test.txt`): library of 30 candidates, 20 derived and annotated scenarios, 12 minutes of training and exam of the test model.
2. **Library and development exam, at the same time:**
   `sbatch --time=06:00:00 --export=ALL,MODE=joint,N=2000,SEED=23,LANES=6,MARGIN=6,BULB=always,NAME=joint_c6_bulb_v1 cluster/library.sbatch`
   and `lat37_exams.txt` (1 line).
3. **Training** (`lat37_train.txt`, 3 lines), when the library finishes.
4. **Exam** (`lat37_exam.txt`, 4 lines), when the training runs finish.
5. `python experiments/archive/37_bulb_turn/analyse.py` writes `result.md` with the figures and the verdicts.

## Result

**Launched on 14 Dec 2026 at 15:47** with "Yes, launch it". Functional test `12603188`: fine (18 min, TEST_OK). In the test library the bulb turn fits in 3 of the 11 paths with reversing (out of 30 candidates), and in 1 of the 20 manoeuvres of the test exam: about 200 bulb turns are expected in the library and a few dozen manoeuvres where it fits in `dev_set_v2_walls6`.

Jobs: library `12603611`, development exam `12603613`, training `12603614` (after the library) and exam `12603615` (after the two previous ones).

**Finished on 15 Dec 2026** (all without failures; the library took 28 min and each training run 5.3 h). Full figures in `result.md`.

**Verdict: not a candidate. It does not learn the bulb turn (P1 does not hold).** P2 and P3 hold.

| On `dev_set_v2_walls6`, MuJoCo in the field | `ss10_r` | `bb10_r` |
|---|---|---|
| Feasible manoeuvres completed | 88.1 % | 86.2 % |
| Scenarios with a crash | 2.3 % | 3.5 % |
| Bulb turns, in the 25 manoeuvres where it fits | 0 of 25 | 0 of 24 |
| Segments in those manoeuvres | 3 to 8 (19 of 25 with 3) | always 3 |
| Mean segments, all completed | 2.79 | 2.24 |
| Mean time, all completed | 24.6 s | 23.7 s |

- **Why it does not learn the bulb turn:** the bulb turn fits in very few scenarios. In the training library only 74 of 1 999 guide paths are bulb turns (3.7 %; the test suggested about 200), and in the exam it fits in 25 of 595 feasible manoeuvres. The model hardly sees it during training.
- **What the change-of-direction penalty does change:** it makes fewer changes. Where the bulb turn fits it always does the 3-segment manoeuvre, without TurnWM's attempts of 4 to 8 segments, and across all completed manoeuvres it goes down from 2.79 to 2.24 segments on average and from 24.6 to 23.7 s. It completes 1.8 points fewer and crashes slightly more, with neither difference significant.
- **With the walls at 2 m** (for information only) it crashes much more (24 % of the scenarios against 3 %): it was trained with the walls at 6 m and does not expect them so close.

**Note on the configuration (16 Dec):** at launch, `train_lat_mj_c6bulb.yaml` was called `train_lat_mj_c6b.yaml`, which was the name of experiment 28's configuration, and overwrote it. Experiment 28's has been recovered and this one renamed. It affects no result: 28 was trained on 7 December, before.

## Third version: many more bulb turns in training (fixed on 15 Dec 2026, before launching)

**Background.** The second version did not learn the bulb turn because it hardly saw it: 74 of 1 999 guide paths (3.7 %). Requested on 15 Dec with "Yes, prepare it", in answer to trying again with more training scenarios where the bulb turn fits.

**What changes with respect to the second version: only the library.**

- **`bulb_only_v1`:** 4 000 new vineyards (seed 3737, same ranges) drawn only where the bulb turn can fit: the target row less than two turning radii away and the headland at least two radii plus 1 m. They are planned the same way (`--bulb always`) and only those ending with a bulb-turn guide path are kept (`--bulb-only`).
- **`joint_c6_bulb_v2`:** `joint_c6_bulb_v1` (the 1 999 of the second version) plus `bulb_only_v1`. In each episode a scenario is drawn from all of them, so the share of bulb turns goes from 3.7 % to whatever comes out of `bulb_only_v1` (40–45 % expected). In the test (40 vineyards), 15 ended as a bulb turn: with 2 000 vineyards, as first written, that would give 30 %, so before launching it was raised to 4 000 (about 1 500 bulb turns out of about 3 500 scenarios).
- **Everything else as in the second version:** walls at 6 m, change of direction at −6, network, 3 seeds of 5.3 h and stopping rule (`configs/train_lat_mj_c6c.yaml`).

| Name | What it is |
|---|---|
| `bc10_r` | trained with `joint_c6_bulb_v2` (`runs/latent37c`) |

**Exam:** the same as in the second version, `dev_set_v2_walls6` (25 feasible manoeuvres where the bulb turn fits), in MuJoCo in the field and in our own simulator; also `dev_set_v2` with walls at 2 m, for information only. It was already used to judge `bb10_r`, but it is a development exam: it serves to decide whether confirming is worthwhile, not for the paper.

**Rules:** the same P1, P2 and P3 as in the second version, comparing `bc10_r` with `ss10_r` (`analyse.py --version c`, which writes `result_c.md`). Candidate if all three hold; it would then be confirmed once on `eval_set_v13`, with the walls at 6 m.

**Prediction:** P1 holds (more than half bulb turns where it fits), P2 holds (less than 5 s more), and P3 holds in manoeuvres; it may crash slightly more, because the swing brings the vehicle closer to the side wall.

**How it is launched** (`python experiments/archive/37_bulb_turn/tasks.py` writes `cluster/tasks/lat37c_*.txt`):

1. Test (`lat37c_test.txt`): bulb-turn-only library with 40 candidates; checks that everything kept is a bulb turn. Training and exam were already tested in the second version.
2. Library (`lat37c_library.txt`, 1 line): `bulb_only_v1` and the union.
3. Training (`lat37c_train.txt`, 3 lines), after the library, and exam (`lat37c_exam.txt`, 2 lines), after training.

### Result of the third version

**Launched on 15 Dec 2026 at 11:25** with "Yes, launch it". Test `12632980`: fine (everything kept is a bulb turn; 15 of 40 vineyards). Jobs: library `12633177`, training `12633178` (after the library) and exam `12633179` (after training).

**Finished on 15 Dec 2026 at 19:04, without failures.** Full figures in `result_c.md`. The library ended up with 1 525 new bulb turns: 1 599 of 3 524 guide paths (45 %).

**Verdict: it learns the bulb turn, but it is not a candidate.** P1 and P2 hold; P3 does not, by half a point in our own simulator.

| Rule | Result | |
|---|---|---|
| P1 | 18 bulb turns in the 23 completed manoeuvres where it fits, in MuJoCo (78 %; 50 % was needed). In our own simulator, 16 of 23 | holds |
| P2 | takes 4.95 s more on average (26.8 against 21.9 s, 23 manoeuvres; limit 5 s). Very tight: 95 % interval from 2.7 to 7.3 s. In our own simulator, 5.9 s more | holds |
| P3 | completes 1.8 points fewer in MuJoCo (p = 0.15) and **2.5 points fewer in our own simulator** (p = 0.06; limit 2). Crashes, the same: 11 more and 9 fewer, and 9 more and 9 fewer | does not hold |

- **The cause in the second version was the one suspected:** going from 3.7 % to 45 % bulb turns in the guide paths takes it from 0 to 18 bulb turns. Nothing else changed.
- **With the walls at 2 m it crashes in 32 % of the scenarios** (`ss10_r`, 3 %), and completes 68 % against 93 %. The observation does not include the distance to the side walls (`_get_obs` and `as_privileged_vector`: row spacing, headland, rows skipped and vehicle), so the model cannot know whether it has room to swing out. Always trained at 6 m, it assumes it does.
- **Limits of the exam:** only 25 manoeuvres where the bulb turn fits and only 5 infeasible ones; crashes in infeasible ones say nothing here.

**If it were continued:** add the distance to the side walls to the observation and randomise it in training, so that it makes the bulb turn only when there is room.


## Result of the preparation of the first version (14 Dec 2026): bulb turn only if it is faster, not launched

Before launching, we tested locally how long the bulb turn takes in 4 manoeuvres of `dev_set_v2` with a deep headland and walls at 6 m, where the bulb turn fits. In none of them is it faster to drive than reversing:

| Scenario | Bulb turn (estimated) | Guide path with reversing (estimated, 3 segments) | Actual TurnWM, MuJoCo (`ss10_r`, experiment 33) |
|---|---|---|---|
| 16 | 19.8 s | 17.4 s | 19.4 s, 3 segments |
| 59 | 22.7 s | 21.7 s | 20.4 s, 3 segments |
| 60 | 26.0 s | 21.7 s | 20.9 s, 3 segments |
| 63 | 19.8 s | 17.9 s | 20.6 s, 3 segments |

**Why:** with this vehicle (0.83 m/s and 1 s to change gear) a 3-segment manoeuvre only costs about 6 s in changes, and the bulb turn is several metres longer. TurnWM already does the 3-segment manoeuvre in these headlands in about 20 s, the same as or less than the bulb turn. The 27.6 s against 13 s from November came from policies that needed many more segments.

**Conclusion:** in this simulator the bulb turn is not faster to drive, so the library would have almost no bulb turns and the experiment would teach nothing. It would only make sense with a vehicle that takes much longer to change gear or that goes faster forwards (a tractor with a trailer, for example), or if the bulb turn is wanted for another reason (less wear or not treading on the headland), not for time. The code is left ready (`classical/bulb.py`, `--x-margin` and `--bulb` in the library, `annotate.py`, `tasks.py`, `analyse.py`).
