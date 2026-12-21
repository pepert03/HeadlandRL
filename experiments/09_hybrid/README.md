# 09 · Hybrid solution: classical + learned

**Motivation (9 Nov 2026).** The learned policy (E_pert) and the classical one (Hybrid A* + tracker) fail on different scenarios. If the one that succeeds were used in each scenario, 80 % of the exam would be completed, against 57 % and 66 % for each of them. Training longer or with a larger network did not raise the oracle's ceiling.

## 1. Hand-over without training (`hybrid.py`)

The classical method drives and hands control over to the learned policy, with no way back, when:

- **no_plan** (no plan): Hybrid A* finds no path;
- **stuck** (stuck): in 6 s the vehicle has not moved more than 0.15 m;
- **off_path** (off path): it has used up the replans and is still far from the path;
- **alarm** (alarm, optional): the real-motion alarm of experiment 02 exceeds 0.2 for 3 steps. The threshold was chosen with the data of experiment 02 to have ≤ 5 % false alarms without perturbations.

The triggers were fixed before the exam. Conditions (10 seeds; unmodelled dynamics level 0, 0.5 and 1):

| Name | Classical | Learned | Alarm |
|---|---|---|---|
| `oracle` | true vehicle | E_pert | no |
| `deployable` | nominal vehicle | F_pert | no |
| `deployable_alarm` | nominal vehicle | F_pert | yes |

**Criterion:** it improves if success on feasible scenarios exceeds that of its best component on its own (Welch, p < 0.05):
- `oracle` against the real classical method and E_pert;
- `deployable` against the nominal classical method and F_pert.

```bash
sbatch --array=0-9 --export=ALL,NAME=oracle,CONFIG=configs/train_E_pert.yaml,SPEC="real:runs/E_pert/seed_SEED/best_model.zip" cluster/hybrid.sbatch
```

**Results (9 Nov; `analyse.py`).** Success on feasible scenarios, mean of 10 seeds; in brackets classical / learned:

| | level 0 | level 0.5 | level 1 |
|---|---|---|---|
| `oracle` | **70.4 %** (66.4 / 57.1) | **65.1 %** (57.2 / 57.6) | 54.1 % (42.8 / 53.8) |
| `deployable` | 63.2 % (55.0 / 58.1) | 60.0 % (47.2 / 57.9) | 52.0 % (33.6 / 53.2) |
| `deployable_alarm` | 62.7 % (55.0 / 58.1) | 60.4 % (47.2 / 57.9) | 54.8 % (33.6 / 53.2) |

`oracle` meets the criterion at levels 0 and 0.5 (against E_pert, Welch p = 0.007 and 0.043). The deployable versions beat the nominal classical method (p < 0.001) but not F_pert (p ≥ 0.2). The most frequent trigger is `stuck` (31–51 % of the episodes; it rescues 62–76 %).

## 2. Next steps

- **Selector at the start (`selector.py`):** decides who drives based on the vineyard, the vehicle (`oracle` only) and the classical method's initial plan (margin, segments, length). If it does not choose the learned policy, the hand-over drives.
  - Trained on 400 library scenarios (`data/eval/selector_lib_v1.json`, level 0), not on the exam.
  - Labels: success of the hand-over and of the learned policy, each as the mean of 10 seeds. Two logistic regressions; it chooses the learned policy if p_learned − p_handover > threshold, with the threshold chosen by cross-validation.
  - Cluster chain: `selector_handover.sbatch` → `selector_fit.sbatch` → `hybrid.sbatch` with `:selector=experiments/09_hybrid/selector_<cond>.json` (conditions `oraculo_selector` and `desplegable_selector`).
  - **Criterion (fixed before the exam):** it improves if it beats the hand-over of its own version (Welch, p < 0.05).
  - **Result (10 Nov): it does not meet it.** `oraculo_selector` 70.6 / 64.6 / 54.4 % against 70.4 / 65.1 / 54.1 % for the hand-over (p ≥ 0.7); `desplegable_selector` 61.1 / 58.8 % against 63.2 / 60.0 % (p ≥ 0.24).
- **Residual RL (`residual.py`):** the tracker gives the base command and a policy learns to correct it.
  - `E_res` (9 Nov): worse than the classical method alone; 56.6 / 47.6 / 39.7 % at level 0 / 0.5 / 1 (real classical 66.4 / 57.2 / 42.8 %).
  - Cause (`zero_baseline.py`, 40 library scenarios): in training, the tracker only re-projected onto the plan, without replanning. Its base command completes 55 / 40 % against 80 / 57 % for the classical method at level 0 / 0.5.
  - `E_res2` replans with Hybrid A* when it deviates (`replan: true`), as in the exam. With that the base command matches the classical method (80 / 65 %), but training runs at ~6 steps/s (49,000 steps in 2 h 20 min with 8 environments) and was cancelled. A cheap replanning would be needed, for example reconnecting to the plan with Reeds-Shepp.
