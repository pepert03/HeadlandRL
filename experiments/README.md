# Research experiments (self-supervised learning, JEPA and world models)

Each folder is a line of work with its own README, its scripts and, where needed, its configurations. They all reuse the environment (`src/headland_rl`), the step F student (`src/headland_rl/adaptation.py`) and the evaluation set (`data/eval/eval_set_v1.json`). The shared utilities are in [common.py](common.py).

> **Status (21 Dec 2026):** all experiments are closed. The paper's results come from 10, 13–17 (decision-time planner), 21–33 (latent world model), 36, 38 and 39 (final comparison); 01, 02, 04, 07–09, 16, 19, 34 and 35 are summarised in its appendix. Experiments not used in the paper are in [archive/](archive/): 03, 05 and 06 were written but never run, 18 and 37 were run without a result that the paper reports. Each folder's README states its question, the rules fixed before running it and the result.

| Folder | Idea | Depends on |
|---|---|---|
| [01_label_free_adaptation](01_label_free_adaptation/) | Unmodelled dynamics (slope, slip, backlash...) and re-fitting of the JEPA encoder **without labels** | F, F-JEPA |
| [02_safety_monitor](02_safety_monitor/) | Latent prediction error as an "unknown dynamics" alarm and an abort action | F-JEPA |
| [03_active_identification](archive/03_active_identification/) | Identifiability probes and a reward for "probing" the vehicle | F |
| [04_latent_world_model](04_latent_world_model/) | Latent world model: safety shield, stop alarm and MPPI planning | E or F |
| [05_real_data_pretraining](archive/05_real_data_pretraining/) | Pre-train the encoder on real Twizy logs | CAR logs |
| [06_real_to_sim](archive/06_real_to_sim/) | Fit the simulator (and the randomisation ranges) to real logs | CAR logs |
| [07_benchmark](07_benchmark/) | Public HeadlandTurn benchmark: protocol, baselines and leaderboard | all of the above |
| [08_jepa_bottleneck](08_jepa_bottleneck/) | JEPA v2: label-free re-fitting through the vehicle estimate, with the E_full oracle | E_full, F_pert |
| [09_hybrid](09_hybrid/) | Hybrid classical + learned solution: hand-over, selector at the start and residual RL | E_pert, F_pert, classical |
| [10_rollout](10_rollout/) | Imagine before acting: every 0.5 s simulate several policies with the map and the estimated vehicle, and follow the best | E_pert, F_pert |
| [11_robustness](11_robustness/) | Robustness exam: left turns, sensor noise, dynamics nobody knows and following the alley, on a new 600-scenario exam | 10 |
| [12_distillation](12_distillation/) | Distil the planner of 10 into a single network (DAgger with the planner as expert) | 10 |
| [13_oblique](13_oblique/) | Train with an oblique alley end (non-rectangular plots) and add those policies to the planner's pool | 10, 11 |
| [14_foundations](14_foundations/) | Foundations of the next phase: train a policy with normalised inputs and reward and more data; the planner with classical candidates instead of learned policies; persistent GPS errors | 10, 11 |
| [15_pool](15_pool/) | Policies trained with the new recipe of 14 in the planner's pool, choosing the composition with a development set and confirming once on the exam | 10, 13, 14 |
| [16_hybrid_model](16_hybrid_model/) | Route 1: hybrid world model (the physics plus a network that learns without labels what the physics does not explain, with its uncertainty). First, the ceiling: the planner with a perfect internal model | 10, 11, 14 |
| [17_long_manoeuvres](17_long_manoeuvres/) | Route 6: policies trained only on manoeuvres with 4 or 5 segments (two out of three failures of the best model), added to the planner's pool | 10, 14, 15 |
| [18_safety](archive/18_safety/) | The learned model as a safeguard against stronger dynamics: the learned base of 16 on the actuators only, with and without end-stop-type effects in its training | 10, 16 |
| [19_feasibility](19_feasibility/) | A learned model of which manoeuvres are feasible, so that the planner with specialists is cautious only where the manoeuvre looks infeasible | 10, 17 |
| [20_other_physics](20_other_physics/) | Outside the in-house simulator: the same vehicle in another physics engine (MuJoCo, four wheels, grip and slope), without retraining anything | 10, 11, 16 |
| [21_latent](21_latent/) | A latent world model with a value function (TD-MPC2 style) trained in MuJoCo, compared with the planner using the hand-written model | 04, 10, 20 |
| [22_latent_large](22_latent_large/) | The latent model of 21 at full size (512-unit layers), trained on a GPU | 21 |
| [23_latent_lanes](23_latent_lanes/) | The small latent model of 21 also trained with 5- and 6-alley skips, which is where it failed | 21, 22 |
| [24_latent_estimated](24_latent_estimated/) | The latent model of 23 receiving the vehicle estimated by the eighth-round filter instead of the true one | 10, 23 |
| [25_latent_trained_estimated](25_latent_trained_estimated/) | The latent model trained directly with the estimated vehicle, so that it learns to live with that error | 23, 24 |
| [26_latent_hybrid](26_latent_hybrid/) | Fewer collisions without training: margin in the filter and the latent policies as candidates of the eighth-round planner | 10, 25 |
| [27_world_ensemble](27_world_ensemble/) | Let the world model decide: the three latent models choose among their proposals by imagining in their own latent space, without the hand-written simulator | 25, 26 |
| [28_latent_infeasible](28_latent_infeasible/) | World models trained also on infeasible manoeuvres (the hard corner of the ranges), so that they recognise them and do not collide | 25, 27 |
| [29_latent_memory](29_latent_memory/) | A world model with memory: it identifies the vehicle by seeing how it responded to its latest decisions, without the particle filter or the bicycle model | 25, 27 |
| [30_latent_map](30_latent_map/) | A world model that sees the vineyard: a local occupancy map instead of the 3 vineyard numbers, also tested on shapes the numbers do not describe (closer walls, wedge-shaped headland) | 13, 23, 29 |
| [31_latent_noise](31_latent_noise/) | The memory of experiment 29, trained with sensor noise (level drawn in each episode): does it withstand the noise without losing what it did without it? | 27, 29 |
| [32_latent_no_guide](32_latent_no_guide/) | Train the world model without the Hybrid A* guide path: reward for getting closer to the goal, starts driving randomly from the goal and no demonstrations, removing one piece at a time | 4, 23, 28 |
| [33_latent_stop](33_latent_stop/) | Let the model of experiment 31 know when to stop in infeasible manoeuvres: a better stop rule with the same models (the low score persists, or the models imagine the collision), chosen with recorded traces and without training anything | 27, 28, 31 |
| [34_latent_new_physics](34_latent_new_physics/) | Physics the world model has not seen (faulty actuators, mud, hillside) as if it were the real vehicle: how much it loses and how much it recovers by re-fitting it with a few minutes of recorded driving, without vehicle or terrain labels | 11, 20, 31, 33 |
| [35_rule_new_physics](35_rule_new_physics/) | Recalibrate the collision warning of the stop rule in new physics with a few minutes of recorded manoeuvres (with or without knowing how they ended), to recover on the hillside the manoeuvres it abandons without spoiling the field; also checked on a held-out physics (hillside with faulty actuators) | 33, 34 |
| [36_final_exam](36_final_exam/) | Final exam for the paper: the six systems of the work (classical, policy alone, eighth round and three world models) under the eleven conditions, once only, on the exam nobody has touched (`eval_set_v12`), with the paper's claims fixed beforehand. **All six hold**: the world model beats the eighth round in MuJoCo (field and new physics) and ties with it in the in-house simulator, colliding somewhat more | 11, 20, 27, 31, 33, 34, 35 |
| [37_bulb_turn](archive/37_bulb_turn/) | Teach the world model to make a bulb turn (forward only) where it fits. It learns it, but with this vehicle the bulb turn is slower and it loses manoeuvres: closed without a candidate | 31, 33, 36 |
| [38_mppi](38_mppi/) | Stronger baselines for the paper: Hybrid A* + MPPI with the identified vehicle, and the planner without its learned kinematic correction. The world model beats both | 10, 36 |
| [39_revision](39_revision/) | What an external review asked for: ten seeds of F_pert, trajectory optimisation, PPO fine-tuned in MuJoCo with the same budget, and the final world model `t20` (charged for long turns), examined as ten ensembles on `eval_set_v13` | 36, 38 |

The held-out dynamics and sensor noise of the robustness exam are in `src/headland_rl/envs/held_out.py` (`--held-out-level` and `--sensor-level` in `scripts/evaluate_regimes.py`).

The unmodelled dynamics are in `src/headland_rl/envs/unmodeled.py`. They are enabled with `unmodeled_level` in the configuration, or per episode with `reset(options={"unmodeled": UnmodeledDynamics(...)})`. At level 0 the simulator is exactly the usual one.
