# State of the art and ideas for step F

Summary of a targeted literature review (November 2026) on online adaptation, self-supervised learning (JEPA and related methods) and RL for car-like vehicle manoeuvres. Claims come from the primary sources (arXiv or proceedings). Claims from 2026 preprints were only checked against the abstract and are marked with †. "Not found" statements come from targeted searches, not from a systematic review.

## 1. Main conclusions

1. **Geometry cannot be adapted online; dynamics can.** The proprioceptive history reveals how the vehicle responds, but not the headland width or the row spacing.
   - Asking the student to estimate the geometry means giving it an unachievable target. ROA calls this the *realizability gap* [ROA]; Weihs et al. call it the *imitation gap* [Weihs21].
   - In real deployment the geometry comes from the vineyard's GNSS map. That is why F takes the geometry from the map and estimates only the dynamics, and is also evaluated blind.
2. **Measure first how much can be gained.**
   - The difference between oracle E with the true information and E with nominal values bounds what any F can contribute.
   - On a real quadruped, dynamics randomisation often turned out to be unnecessary [Xie21].
   - Our step C points the same way: blind, it handles 94 % of vehicles.
3. **The strong, cheap variant of F is RMA with E as teacher** [RMA]. Phase 2 is supervised regression (cheap on CPU). The natural next improvement is to re-fit the policy with the frozen estimator (A-RMA) [A-RMA].
4. **JEPA:**
   - No JEPA or self-predictive adaptation module has been found for car-like or agricultural vehicles. The pieces exist in other domains: CaDM, HIMLoco, SLR, SkyJEPA†.
   - In simulation, performance similar to RMA is expected.
   - Its real value is that it can be re-fitted with Twizy logs **without labels**, which RMA cannot do.
5. **The RL headland precedent transferred poorly.** Pindl et al. [Pindl24] used kinematic, forward-only PPO, and on a real tractor the agent "overfitted to the simulator". Modelling delays and gear changes (which we already do) and comparing against Hybrid A* plus a path tracker, which no RL headland work reports, are clear contributions.

## 2. Adaptation with a privileged teacher

| Method | Idea | Pros | Cons | Fit (SB3, CPU) |
|---|---|---|---|---|
| Teacher–student [Lee20], driving [LbC] | RL teacher with privileged state; the student imitates it from the history (DAgger) | Robust transfer, simple | *Imitation gap* if the teacher uses information that cannot be inferred | Good: E already exists |
| **RMA** [RMA] | Phase 1: policy with z = f(parameters). Phase 2: 1D CNN over ~50 steps regresses z on the student's own rollouts | Phase 2 very cheap | The policy assumes an exact z; A-RMA re-fits it with PPO and the frozen estimator [A-RMA] | **The best** |
| ROA [ROA] | Single phase; the teacher's latent is pulled towards what the student can predict (increasing λ) | Solves the *realizability gap* | Custom loss inside PPO | Medium |
| DreamWaQ [DreamWaQ], HIMLoco [HIM] | Privileged critic and history encoder with a self-supervised objective (β-VAE / contrastive) | No teacher phase | Hyperparameter tuning | Medium |
| SLR [SLR] | No privileged information: latent with a transition model and a *triplet* loss | No labels; on a real Go2 matches HIM | Collapse avoided only with negatives | Medium |
| Asymmetric critic [AAC], [Baisero22] | The critic sees the true state (better: history + state) | Lower variance | Bias if the critic sees only the state | **Cheap** |
| UP-OSI [UP-OSI] / classical estimation | Explicit parameter estimator plus universal policy | Interpretable | Parameters must be identifiable | **Cheap** |
| Recurrent [Peng18], [Chen22] | LSTM with randomisation = implicit identification; theory says memory matters | Can learn to "probe" | Slower and unstable | Medium |
| Transformers [Rado24], meta-RL [PEARL, VariBAD] | In-context adaptation / Bayesian belief | Informative exploration | GPU scale | Poor |

**Own observation:** in RMA the phase-1 policy always sees the true parameters, so it never learns to *probe*. Some parameters only show up in specific events, such as maximum steering, which is only visible at saturation. For those, passive estimation from the history has a limit.

## 3. Self-supervised representations

- **JEPA family:**
  - The original proposal is to predict in latent space, not in input space [LeCun22]; it was later applied to images and video [I-JEPA, V-JEPA].
  - V-JEPA 2-AC [V-JEPA2] adds an action-conditioned predictor, trained on less than 62 h of unlabelled robot video, and plans with CEM. The concept transfers to our case; the scale does not.
  - PLDM [PLDM] and TD-JEPA [TD-JEPA] learn latent dynamics with VICReg anti-collapse and multi-step objectives.
- **Self-predictive RL:**
  - SPR [SPR] predicts future latents against an EMA encoder (like BYOL).
  - Ni et al. [Ni24] give applicable guidelines:
    - start with an ℓ2 loss and an EMA target (ZP);
    - use encoders with memory under partial observability;
    - with clean, low-dimensional observations, predicting the observation (OP) works as well or better;
    - joint training matches or beats phased training.
  - Watch the effective rank of the latent to detect collapse.
- **The closest thing to "RMA without labels"** is CaDM [CaDM]: a context encoder trained by predicting states forwards and backwards, which conditions MPC and PPO.
- **Label-free adaptation at deployment:**
  - PAD [PAD] updates the encoder using only the self-supervised loss, on a real manipulator.
  - SCOUT† and TEMPO† follow the same line.
- **Wheeled vehicles:**
  - AnyCar† [AnyCar]: transformer dynamics and in-context adaptation.
  - VertiEncoder [VertiEncoder]: kinodynamic representation for off-road driving.
  - Dreamer transferred zero-shot to a real F1TENTH [Brunnbauer22].

## 4. RL for car-like and agricultural manoeuvres

- **Headlands:** Pindl et al. [Pindl24] used PPO with a Dubins expert, forward only and at constant speed.
  - In simulation, 100 % of turns finished within 0.2 m.
  - On a real tractor (6 turns): 0.53 m mean error and 12.6° final heading error.
  - **No headland RL with reversing, multi-segment manoeuvres or gear-change delay has been found.** Our case appears to be new.
- **Parking and multi-segment manoeuvres:**
  - HOPE [HOPE]: RL with Reeds-Shepp curves; over 97 % success and tests on a real vehicle.
  - REAP† [REAP] is the most relevant warning: dense distance rewards made the agent alternate gears, so they used sparse "anchor" rewards and report the number of gear changes. **This is exactly what we saw in B with the "parking adjustments".**
- **Car-like sim-to-real:**
  - TC-Driver [TC-Driver]: RL conditioned on a planner's trajectory; zero-shot transfer to an F1TENTH with about 10 times fewer collisions. Probably the most transferable architecture.
  - TSRL [TSRL]: randomise the delays and also observe them.
  - Kendall et al. [Kendall19] did on-board RL on a real Renault Twizy (lane following).
- **Smoothness:**
  - CAPS [CAPS]: temporal and spatial regularisation; over 90 % smoothness on a real drone.
  - Comparison of smoothness methods [Christmann24].
  - gSDE [gSDE], which we already use.

## 5. Ideas for the project

| # | Idea | Benefit | Cost | Risk | Status |
|---|---|---|---|---|---|
| 1 | **Map geometry in F**; F estimates only the dynamics. Also evaluated blind | High: removes the unachievable target | Low | Low | **Done** (`geometry_from_map`) |
| 2 | **Value of information:** E with true parameters versus range centre (vehicle only / everything) | High: tells whether F can matter | Very low | None | **Done** (`--mu-mode`) |
| 3 | **RMA-style F**: E as teacher, 32-step history (command and response), DAgger | High if E ≫ D | Low | Low | **Done** (`train_F.yaml`) |
| 4 | **F-JEPA**: the same plus action-conditioned latent prediction (t → t+8) against an EMA encoder + VICReg | Medium in simulation; high on the real vehicle | Medium | Collapse | **Done** (`train_F_jepa.yaml`) |
| 5 | **D with memory**: blind PPO with the same history, no teacher | Separates "memory" from "adaptation architecture" [Chen22] | Low | Low | **Done** (`train_D_hist.yaml`) |
| 6 | **A-RMA**: re-fit E's policy for 1–2 M steps with the frozen estimator and an asymmetric critic | Medium-high | Low | Low | Next |
| 7 | **Classical estimator** (recursive least squares / EKF on the first-order delays) feeding E | Interpretable; may match RMA | Low | Low | Proposed |
| 8 | **Perturbations E does not see** (slope, slip on grass, steering backlash, speed-dependent delay): a self-supervised latent can capture them and RMA cannot | Key experiment for JEPA | Medium | Medium | **Done** (exp. 01): all lose ~10 points; the student does not compensate because E only understands 7 parameters |
| 9 | **Label-free re-fitting with Twizy logs**: fit z or the encoder's last layer by minimising the `cmd_vel → odometry` prediction error, offline and validated in simulation | Potentially high | Medium | High | **Tested in simulation** (exp. 01): no effect with the current architecture; requires a latent-conditioned policy |
| 10 | **Gear changes and smoothness**: cost per change + minimum time in each gear, CAPS; metrics for number of changes, FFT smoothness and jerk | High for the real vehicle | Low | Over-smoothing | Proposed |
| 11 | **Baselines**: Hybrid A* + tracker (pure pursuit / MPC) with gear logic; residual RL on top of the plan [TC-Driver] | Credibility of the thesis | Low-medium | Low | Proposed |

**Practical pitfall for deployment:** check how the Twizy's `cmd_vel` bridge converts angular velocity into steering angle when speed is nearly zero. That is exactly where gear changes happen, and the conversion may become undefined. The simulation must use the same conversion.

**Ruled out with this budget:** in-context transformers, VariBAD/PEARL, DreamerV3/TD-MPC2 and V-JEPA 2-AC.

## 6. Second review (25 November 2026): world models, robustness and manoeuvres

Review to decide the next phase: a more robust and more general model, based on a learned world model or at least a self-supervised one. It consisted of three targeted searches in parallel. Sources marked with † were only checked against a search snippet; the rest against the abstract or text of the primary source. Not every source was re-read one by one. Figures are those each paper reports under its own conditions and are not comparable with each other.

### 6.1 World models for control

- **They all plan very short horizons and leave the long term to a learned value.**
  - TD-MPC2 [TDMPC2]: 104 tasks with a single set of hyperparameters, almost all from state. MPPI over **3 steps**, 512 samples (24 proposed by the policy) and a learned terminal value. 5 M parameters.
  - BMPC [BMPC]: the policy imitates the planner and the planner starts from the policy. Solves 7 hard tasks in 90,000 steps instead of 360,000.
  - DreamerV3 [DreamerV3]: the policy is trained by imagining 16 steps, with a critic. 150 tasks with a single set of hyperparameters; 12–400 M parameters and one A100 GPU per training run.
  - EfficientZero V2 [EZV2]: tree search with 32 simulations per decision.
  - Dreamer 4 [Dreamer4]: 2,000 M parameters and image-only. Out of reach.
- **Consequence for experiment 04:** our MPPI looked 2 s ahead with no learned value and no policy proposing actions. That it completed no manoeuvre was to be expected and says nothing about these methods.
- **Gradients through the model.** PWM [PWM] trains a policy in under 10 minutes per task by differentiating through a learned model, and a learned model gives smoother gradients than the real simulator. Our simulator (bicycle model with delays) can be written differentiably; the open difficulty is the gear change, which is discrete.

### 6.2 JEPA for planning

- **Only one work plans with JEPA from few variables:** PLDM [PLDM], in a maze with 29 input numbers. It avoids collapse with VICReg, temporal smoothness and inverse dynamics. It generalises better than the rest to new mazes, but is about 4 times slower than a model-free method.
- **The others work with images and short horizons.**
  - V-JEPA 2-AC [V-JEPA2]: 65–80 % on pick-and-place, only with hand-given subgoals; 16 s per action.
  - DINO-WM [DINO-WM]: 53 s per plan.
  - LeWorldModel [LeWM]: plans 5 steps; its authors say that "planning remains limited to short horizons" and that their regulariser (SIGReg, from LeJEPA† [LeJEPA]) suffers when the data have few real dimensions, which is our case.
  - JEPA-WMs [JEPA-WMs]: CEM with an L2 distance works best; adding proprioception always helps.
- **Hierarchy is what extends the horizon.** HWM [HWM]: 70 % versus 0 % for the flat model on a real robot. H-JEPA [H-JEPA]: from 18 % to 73 % in a visual maze with three levels.
- **Consequence:** with 12 clean input numbers, predicting in a latent space gives no advantage over predicting the motion (as [Ni24] already said). JEPA makes sense when the input is large (an obstacle grid, a LiDAR) and with two time scales.

### 6.3 Learned vehicle dynamics and adaptation

- **AnyCar** [AnyCar]: a transformer that infers the dynamics from the history, with about 100 M samples from 4 simulators and MPPI at 50 Hz. Forward tracking only, no reversing.
- **OptCar** [OptCar]: adapts the model with 5 minutes of real data per terrain.
- **Verti-WM** [Verti-WM]: physics plus a learned network; policies trained inside it reach 80 % in the real world, versus 40 %.
- **SimDist** [SimDist]: on the real vehicle it adapts only the latent dynamics. **ASAP**† [ASAP]: learns a correction to the command.
- **Context in the model:** cRSSM† [cRSSM] (given context) and DALI [DALI] (inferred context).
- **Uncertainty to stop in time:** UNISafe [UNISafe] calibrates the disagreement of several models with conformal prediction.
- **Closest to our best model:** PRMPPI [PRMPPI], particle filter + MPPI + conformal check + fallback trajectory. It does not use learned policies.
- **Sim-to-real on machinery:** Wiberg et al. [Wiberg] (forestry machine: identification, randomisation, delays and command penalty; the real machine performs as in simulation).

### 6.4 Policy populations, search and distillation

- **The principle is not new:** rollout with several base policies [Bertsekas], MPDM [MPDM] (hand-crafted policies in an analytical simulator), Biased-MPPI [BiasedMPPI] (auxiliary controllers as proposals) and generalised policy improvement [GPI].
- **Why it works:** generalising to unseen scenarios turns the problem into one with partial information, where the optimum is to adapt or to combine several policies [Ghosh21]. This explains why the union of 10 repetitions reaches 85 %.
- **Design the population instead of drawing seeds:** quality-diversity [DCG-ME] (an archive of distinct policies, later distilled into a single network that receives "which style I want"); training new policies precisely on the cases where all fail [PMCP]; leaders and followers in massively parallel PPO [SAPG].
- **Distilling a planner with several possible solutions:**
  - have the network output a chunk of several consecutive commands [ACT] or use diffusion [DiffPolicy, AMPC-dif] (better than regression with multimodal experts);
  - iterate: the network goes back to the planner as base policy [BMPC, GPC];
  - make the expert imitable and train teacher and student together [GPO, SITT];
  - RAPTOR [RAPTOR]: 1,000 teachers distilled into a 2,084-parameter recurrent network that flies 10 different drones.

### 6.5 Training PPO well

- When the network is widened 2–16 times without changing anything else, PPO "degrades severely"; lowering the learning rate with width partly fixes it [CHAIN]. This is what happened with E_pert_large.
- Repetitions that go wrong come from instability and are fixed by normalisation [Bjorck22, Moalla24]; layer normalisation reduces the variation between repetitions† [Tanaka26].
- PPO stops improving when going from 128 to 24,576 parallel simulators if nothing else is changed [SAPG]: more data alone is not enough.
- Report results with the interquartile mean and bootstrap confidence intervals [rliable].

### 6.6 Headlands and car-like manoeuvres

- **Classical headland planning, with a real vehicle:**
  - Wei et al. [Wei25]: Hybrid A* + optimisation; 15/16 and 16/16 orchards in simulation with tractor and implements (OBCA: 14/16 and 11/16); 1.3–2.1 s of computation; real robot in 2 scenarios.
  - Peng et al. [Peng24]: optimisation with implements and reversing; real robot in a vineyard.
  - Soitinaho et al. [Soitinaho26]: Hybrid A* at 118 ms on average, on real tractors during a complete operation.
  - Mier et al. [Mier]: continuous-curvature turns with reversing (co-author from CSIC-CAR).
- **RL on headlands:** Pindl [Pindl24] is still the only one with a real tractor: 6 turns, 0.53 m and 12.6° error. No follow-up has been found.
- **No paper has been found reporting a success rate over many real multi-segment turns.**
- **Commercial systems**†: John Deere, Fendt (U-, Y- and K-turns, the last two with reversing), Case IH / New Holland and Trimble automate the turn; the forward U-turn is the norm.
- **Parking with RL** (the most similar problem with a public benchmark):
  - HOPE [HOPE]: 97.5–98 % on the hardest sets of Tactics2D and DLP; Hybrid A*, 16.8 % and 85.6 %.
  - ParkBench [ParkBench]: 51 public scenarios; PPO with a curriculum and action chunks, 92.2 %; Hybrid A*, 47.1 %.
  - On a real car: 49 of 60 [RL-OGM]; 55–85 % [REAP], which identifies the dynamics error as the largest loss when moving to the real vehicle.
- **Row change with perception:** everything found uses robots that turn on the spot [Bertoglio23, deSilva23]; 55.5 % real success in the best case.
- **Baselines a reviewer would expect:** Nav2's Smac Hybrid-A* + MPPI (the group's target stack; supports reversing, does not compensate for delays), and Hybrid A* + optimisation [OBCA, Wei25] + MPC tracking with the delay as a state.

### 6.7 What appears new and what does not

| | |
|---|---|
| **Not new** | PPO for headlands; RL that doubles Hybrid A*; policies as proposals for a sampling-based MPC; online identification conditioning the policy; rollout as a principle |
| **Not found** | Learned row change with reversing and gear-change delay; choosing among dozens of learned policies by simulating them in a model identified online; learned world model for 20–50 s manoeuvres with gear changes; search over a policy pool inside a learned model; distilling a policy-switching planner into a single recurrent network |
| **Weaknesses compared with published work** | Simulation only (all comparable classical works show a real vehicle); "unknown" dynamics written by ourselves; classical baseline (43–66 %) weak next to 15–16 of 16; no bulb turn, which commercial systems do by default |

## References

† = 2026 preprint checked only at abstract level.

- [Lee20] Lee et al., Science Robotics 2020, arXiv:2010.11251 · [LbC] Chen et al., CoRL 2019, arXiv:1912.12294
- [RMA] Kumar et al., RSS 2021, arXiv:2107.04034 · [A-RMA] Kumar et al., IROS 2022, arXiv:2205.15299
- [ROA] Fu, Cheng, Pathak, CoRL 2022, arXiv:2210.10044 · [DreamWaQ] Nahrendra et al., ICRA 2023, arXiv:2301.10602
- [HIM] Long et al., ICLR 2024, arXiv:2312.11460 · [SLR] Chen et al., CoRL 2024, arXiv:2406.04835
- [AAC] Pinto et al., RSS 2018, arXiv:1710.06542 · [Baisero22] Baisero, Amato, AAMAS 2022, arXiv:2105.11674
- [Weihs21] Weihs et al., NeurIPS 2021, arXiv:2007.12173 · [UP-OSI] Yu et al., RSS 2017, arXiv:1702.02453
- [Peng18] Peng et al., ICRA 2018, arXiv:1710.06537 · [Chen22] Chen et al., ICLR 2022, arXiv:2110.03239
- [Xie21] Xie et al., ICRA 2021, arXiv:2011.02404 · [Rado24] Radosavovic et al., Science Robotics 2024, arXiv:2303.03381
- [PEARL] Rakelly et al., ICML 2019, arXiv:1903.08254 · [VariBAD] Zintgraf et al., ICLR 2020, arXiv:1910.08348
- [LeCun22] LeCun, *A Path Towards Autonomous Machine Intelligence*, 2022 · [I-JEPA] Assran et al., CVPR 2023, arXiv:2301.08243
- [V-JEPA] Bardes et al., TMLR 2024, arXiv:2404.08471 · [V-JEPA2] Assran et al., 2025, arXiv:2506.09985
- [PLDM] Sobal et al., NeurIPS 2025, arXiv:2502.14819 · [TD-JEPA] Bagatella et al., ICLR 2026, arXiv:2510.00739
- [SPR] Schwarzer et al., ICLR 2021, arXiv:2007.05929 · [Ni24] Ni et al., ICLR 2024, arXiv:2401.08898
- [VICReg] Bardes et al., ICLR 2022, arXiv:2105.04906 · [CaDM] Lee et al., ICML 2020, arXiv:2005.06800
- [PAD] Hansen et al., ICLR 2021, arXiv:2007.04309 · [Brunnbauer22] ICRA 2022, arXiv:2103.04909
- [AnyCar]† Xiao et al., arXiv:2409.15783 · [VertiEncoder] Nazeri et al., arXiv:2409.11570
- [SkyJEPA]† arXiv:2606.23444 · [SCOUT]† arXiv:2609.36107 · [TEMPO]† arXiv:2610.20318
- [Pindl24] Pindl et al., ICINCO 2024, doi:10.5220/0012944700003822 · [HOPE] Jiang et al., IEEE T-ITS, arXiv:2405.20579
- [REAP]† Li et al., arXiv:2605.08713 · [TC-Driver] Ghignone et al., Field Robotics 2023, arXiv:2205.09370
- [TSRL] Sandha et al., CoRL 2020 (PMLR 155) · [Kendall19] Kendall et al., ICRA 2019, arXiv:1807.00412
- [CAPS] Mysore et al., ICRA 2021, arXiv:2012.06644 · [Christmann24] IROS 2024, arXiv:2410.16632 · [gSDE] Raffin et al., CoRL 2021, arXiv:2005.05719

### Second review (25 November 2026)

† = checked only against a search snippet.

- [TDMPC2] Hansen et al., ICLR 2024, arXiv:2310.16828 · [BMPC] Wang et al., ICLR 2025, arXiv:2503.18871 · [GPC] Kurtz et al., arXiv:2502.13406
- [DreamerV3] Hafner et al., Nature 640 (2025), arXiv:2301.04104 · [Dreamer4] Hafner et al., arXiv:2509.24527 · [EZV2] Wang et al., ICML 2024, arXiv:2403.00564
- [PWM] Georgiev et al., ICLR 2025, arXiv:2407.02466
- [DINO-WM] Zhou et al., ICML 2025, arXiv:2411.04983 · [JEPA-WMs] Terver et al., arXiv:2512.24497 · [LeWM] Maes et al., NeurIPS 2026, arXiv:2603.19312 · [LeJEPA]† Balestriero and LeCun, arXiv:2511.08544
- [HWM] Zhang et al., CoRL 2026, arXiv:2604.03208 · [H-JEPA] Zhang et al., arXiv:2610.06805
- [OptCar] Rana et al., CoRL 2026, arXiv:2607.13319 · [Verti-WM] arXiv:2609.23118 · [SimDist] RSS 2026, arXiv:2603.15759 · [ASAP]† He et al., RSS 2025, arXiv:2502.01143
- [cRSSM]† RLC 2024, arXiv:2403.10967 · [DALI] NeurIPS 2025, arXiv:2508.20294 · [UNISafe] Seo et al., CoRL 2025, arXiv:2505.00779 · [PRMPPI] Vahs et al., arXiv:2601.02948
- [Wiberg] Wiberg et al., arXiv:2306.11171
- [Bertsekas] *Lessons from AlphaZero*, arXiv:2108.10315 · [MPDM] Cunningham et al., ICRA 2015 · [BiasedMPPI] Trevisan and Alonso-Mora, RA-L 2024, arXiv:2401.09241 · [GPI] Barreto et al., NeurIPS 2017, arXiv:1606.05312
- [Ghosh21] Ghosh et al., NeurIPS 2021, arXiv:2107.06277 · [DCG-ME] Faldor et al., arXiv:2303.03832 · [PMCP] Luo et al., ICCV 2023, arXiv:2305.06456 · [SAPG] Singla et al., ICML 2024, arXiv:2407.20230
- [ACT] Zhao et al., arXiv:2304.13705 · [DiffPolicy] Chi et al., arXiv:2303.04137 · [AMPC-dif] Marquez Julbe et al., arXiv:2504.04603
- [GPO] Li et al., ICLR 2026, arXiv:2505.15418 · [SITT] Messikommer et al., ICLR 2025, arXiv:2412.09149 · [RAPTOR] Eschmann et al., arXiv:2509.11481
- [CHAIN] Tang et al., NeurIPS 2024, arXiv:2409.04792 · [Bjorck22] ICLR 2022, arXiv:2110.11222 · [Moalla24] NeurIPS 2024, arXiv:2405.00662 · [Tanaka26]† arXiv:2606.06746 · [rliable] Agarwal et al., NeurIPS 2021, arXiv:2108.13264
- [Wei25] Wei et al., RA-L 10(3), 2025, arXiv:2501.10636 · [Peng24] Peng et al., J. Field Robotics 41(6), 2024, arXiv:2308.01117 · [Soitinaho26] Smart Agric. Technol. 14:102324, 2026 · [Mier] Mier et al., J. Field Robotics, doi:10.1002/rob.22489
- [ParkBench] arXiv:2601.22545 · [RL-OGM] arXiv:2502.18846 · [OBCA]† Zhang, Liniger and Borrelli, IEEE TCST 2021, arXiv:1711.03449
- [Bertoglio23] arXiv:2307.03080 · [deSilva23] arXiv:2309.11989
