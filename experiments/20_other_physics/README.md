# Experiment 20 · Outside our own simulator: the same vehicle in another physics engine

**Question:** what happens to the best model when the vehicle moves with physics we did not write ourselves, and does what it learns without labels contribute anything there?

**Where it comes from.** It is the first of the three lines of work requested on 28 November. Experiment 16 showed that in our simulator a learned model has hardly any room: the planner imagines with the same bicycle physics the vehicle moves with, so its hand-written model is already almost exact by construction. To know whether a learned world model is useful, it has to be measured where that hand-written model stops matching the world.

## The other physics (`src/headland_rl/envs/mujoco_physics.py`)

- **Engine:** MuJoCo (from Google DeepMind, open source). The vehicle is a rigid body of about 560 kg with four wheels that roll and slip on the ground: Ackermann steering on the two front wheels, rear-wheel drive with limited torque, mass and inertia, finite grip, slope and rolling resistance.
- **What does not change:** the map, the collisions, the gear change, the command delay and dead band, and the time constants of the low-level loops. The planner, the filter and the policies are the usual ones: they imagine with the bicycle model and know nothing about this physics.
- **What no longer applies:** the unmodelled dynamics of the bicycle model (slip, understeer, backlash) and the reserved ones. Here the unexpected comes from the physics.
- **Terrain** (drawn in each episode from its seed):

  | Condition | Grip | Slope | Also |
  |---|---|---|---|
  | `mj0` (firm) | 1.0 | 0° | |
  | `mj1` (field) | 0.5–0.9 | 0–6° | rolling resistance |
  | `mj2` (hard field) | 0.3–0.6 | 4–10° | rolling resistance |
  | `mj1s` | as `mj1` | | with sensor noise |

- **Checked** (`tests/test_mujoco_physics.py`): on a straight it reaches the requested speed; in a steady 25° turn the radius is 3.76 m against 3.62 m for the bicycle model; stopped on a slope it does not move.
- **What this physics is not:** it does not model tyre or ground deformation, nor suspension. At 0.83 m/s on firm ground it is very similar to the bicycle model. The vehicle quantities come from the Twizy datasheet, not from measurements. It is another simulator, not the real vehicle.

## First measurement (28 Nov 2026): a single policy

`F_pert` (one student, without the planner), development set `dev_set_v2`, 537 feasible out of 600:

| Physics | Completed | Scenarios with a collision |
|---|---|---|
| Bicycle, without unmodelled dynamics (`level0`) | 69.1 % | 33.8 % |
| MuJoCo, firm (`mj0`) | 62.9 % | 38.3 % |
| MuJoCo, field (`mj1`) | 63.1 % | 37.5 % |
| MuJoCo, hard field (`mj2`) | 58.5 % | 42.2 % |

The other physics costs a single policy 6 points on firm ground and 11 in hard field.

A first version of the model let the stopped vehicle slide on a slope (2 cm/s). With the corrected speed loop, which is the one used in everything that follows, the stopped vehicle does not move; the figures of that first version (61.1 % and 52.3 %) are not valid.

## What is measured and how to read it (fixed on 28 Nov 2026, before launching the planner)

- **Set:** `dev_set_v2`. Conditions `mj0`, `mj1`, `mj2` and `mj1s`. Scenario-by-scenario comparisons (exact McNemar).
- **Models:**

  | Name | What it is |
  |---|---|
  | `classical` | Hybrid A* and tracker |
  | `fpert` | a single policy |
  | `oct_nocorr` | the eighth round without the correction learned while driving (`residual=0`) |
  | `round8` | the best model: with the linear correction learned without labels |
  | `hiba` | the eighth round with the learned basis of experiment 16 in the actuators |

- **Q1 · Does the best model withstand other physics?** What the eighth round completes and collides in each condition is reported, alongside what it does in our simulator (`base`: 93.1 % and 0.3 %). No threshold: it is a measurement.
- **Q2 · Is planning still worthwhile?** "Yes" if the eighth round completes more than `fpert` and than `classical` with p < 0.05 in `mj1`.
- **Q3 · Does what it learns without labels contribute?** Pooling `mj1` and `mj2`:
  - **the linear correction contributes** if `round8` completes at least 1.5 more points than `oct_nocorr` with p < 0.05, or collides in fewer scenarios with p < 0.05;
  - **the learned basis contributes** if `hiba` meets the same against `round8`.
- **If Q3 is positive** for any piece, it is confirmed once on `eval_set_v3` with `mj1` and `mj2` (not used with this physics) and the same criterion.
- **If it is negative,** that is reported: in another physics too, what is learned does not improve on the hand-written model, and how much room would remain is reported (what the eighth round loses relative to our simulator).
- **What is not done here:** retraining policies in MuJoCo or a public parking benchmark. The former would measure something else (adapting, not transferring) and the latter needs policies that see obstacles from the vehicle (line 5 of the review of 25 November).

## Result (28 Nov 2026; `analyse.py`)

`dev_set_v2`, 537 feasible out of 600. Feasible manoeuvres completed and, in brackets, scenarios with a collision:

| Model | `mj0` (firm) | `mj1` (field) | `mj2` (hard field) | `mj1s` (field and noise) |
|---|---|---|---|---|
| `classical` | 47.7 % (44.5 %) | 48.2 % (46.8 %) | 51.2 % (42.2 %) | 48.4 % (45.5 %) |
| `fpert` | 62.9 % (38.3 %) | 63.1 % (37.5 %) | 58.5 % (42.2 %) | 65.0 % (37.0 %) |
| `oct_nocorr` | 90.9 % (3.8 %) | **90.9 %** (4.8 %) | **83.1 %** (11.0 %) | 92.0 % (3.0 %) |
| `round8` | 89.9 % (4.2 %) | 88.8 % (5.2 %) | 73.6 % (12.0 %) | 92.7 % (2.0 %) |
| `hiba` | 89.2 % (2.5 %) | 88.3 % (4.0 %) | 70.8 % (11.2 %) | 88.6 % (2.8 %) |

In our simulator (`base`), the eighth round completes 93.1 % and collides in 0.3 %.

- **Q1 · The best model holds up in manoeuvres, not in safety.** On firm ground and in the field it loses 3–4 points, but goes from colliding in 0.3 % of the scenarios to 4–5 %. In hard field it completes 73.6 % and collides in 12 %.
- **Q2 · Planning is still worthwhile: yes.** In the field, the eighth round completes 25.7 more points than a single policy and 40.6 more than the classical solution (p < 0.0001 in both cases), and collides in 5 % of the scenarios instead of 37–47 %.
- **Q3 · What it learns without labels does not contribute here, and one piece hurts.**
  - **The linear correction learned while driving subtracts.** Pooling field and hard field, the eighth round completes 5.8 points less than the same without the correction (27 scenarios in favour and 89 against, p < 0.0001). Almost all of it is in the hard field (−9.5 points); on firm ground and in the field, −0.9 and −2.0, not significant. In collisions there is no difference. In our simulator that same correction added 3.3 points with noise and unknown dynamics.
  - **The learned basis of experiment 16 does not contribute:** −1.7 points against the eighth round (p = 0.08) and the same collisions (35 / 47, p = 0.22). With sensor noise it loses again (−4.1 points, p = 0.0003), as in experiment 18.
- **As fixed, Q3 is negative and nothing is confirmed on an exam.**
- **What it means:**
  - In another physics there is room for a learned model: up to 20 points of manoeuvres and 12 points of collisions in hard field. In our simulator there was none.
  - The two learned pieces we have do not exploit it. Both were designed and tuned with the effects we wrote ourselves (slip proportional to speed, drift in a fixed direction); it may be that in physics with slope and finite grip those terms fit something else, but this has not been checked.
  - It is not yet known why the linear correction subtracts so much in hard field. Untested hypothesis: it is fitted in the first seconds, while the vehicle accelerates uphill or downhill, and what it learns there does not hold for the rest of the manoeuvre.
  - In this physics, the best of the models tested is the eighth round without the correction. This is an observation on the development set, not a rule fixed in advance.

## Usage

```bash
# a single policy and the classical solution (light)
EVAL=data/eval/dev_set_v2.json ROOT=runs/physics20 bash experiments/11_robustness/exam.sh 10 "mj0 mj1 mj2 mj1s" "fpert classical"

# CESGA: the planner (16 tasks)
sbatch --job-name=f20 --array=0-16 --export=ALL,TASKS=cluster/tasks/phys20_dev.txt cluster/task_batch.sbatch
uv run python experiments/20_other_physics/analyse.py
```

Results are stored in `runs/physics20/<model>/<condition>/exam_dev_set_v2/`. MuJoCo is installed separately (`uv pip install mujoco`).
