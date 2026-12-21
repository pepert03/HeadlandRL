# 01 · Label-free adaptation to unmodelled dynamics

**Question:** when the real vehicle departs from the model (slope, slip on grass, steering backlash, delays the simulator does not have), can the JEPA student re-fit itself **from driving data alone, without knowing the parameters**? RMA cannot, because it needs labels.

## Steps

1. **Robustness without adaptation.** `evaluate_unmodelled.py` evaluates E, F, F-JEPA, D and D with memory on feasible scenarios with unmodelled dynamics at levels 0, 0.5 and 1:
   ```bash
   uv run python experiments/01_label_free_adaptation/evaluate_unmodelled.py \
       --models E=runs/E/seed_0/best_model.zip F=runs/F/seed_0/student_best.pt \
                Fj=runs/F_jepa/seed_0/student_best.pt D=runs/D/seed_0/best_model.zip \
       --levels 0 0.5 1
   ```
2. **Label-free re-fitting** (test-time adaptation). `label_free_adaptation.py` takes an F-JEPA student and a vehicle with a fixed perturbation:
   - it drives N episodes and stores only the rows (observation and action), without parameters;
   - it re-fits the encoder by minimising the JEPA loss, with an L2 anchor to the original weights and only in the last layers;
   - it compares success before and after.
   ```bash
   uv run python experiments/01_label_free_adaptation/label_free_adaptation.py \
       --student runs/F_jepa/seed_0/student_best.pt --config configs/train_F_jepa.yaml \
       --perturbation slip_long=0.25 understeer=0.2 --episodes 40
   ```
3. **Training with perturbations** (control). [config_F_jepa_pert.yaml](config_F_jepa_pert.yaml) trains F-JEPA with `unmodeled_level: 0.5` to see whether it is enough to also randomise the unmodelled part. The teacher E still does not see it.

## Target result

| | Level 0 | Level 1 without adaptation | Level 1 + label-free re-fitting |
|---|---|---|---|
| F (RMA) | ≈ E | drops | (not applicable: it has no label-free loss) |
| F-JEPA | ≈ E | drops | **recovers part of it** |

## Risks

- **Encoder collapse or drift.** Mitigated with the L2 anchor, the variance term and adapting only the last layers.
- **The JEPA loss goes down but the parameter estimate gets worse.** That is why success is always measured, not only the loss.
