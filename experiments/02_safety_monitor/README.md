# 02 · The vehicle knows when it does not know: safety monitor

**Idea.** The student's JEPA predictor predicts how its own history will evolve. If the prediction fails badly ("surprise"), the dynamics are not the expected ones or the manoeuvre is going wrong. That signal can be used to **abort** (stop and ask for help) before colliding.

**Surprise at step t** = 1 − cosine(predictor(z_{t−K}, actions t−K..t−1), encoder(history_t)), with K = 8 steps (0.8 s).

## Scripts

- `surprise.py`: runs through the exam (with or without unmodelled dynamics) and stores the surprise step by step. It computes the AUC of the maximum surprise per episode as a detector of:
  1. collisions,
  2. episodes with an unmodelled perturbation,
  3. infeasible scenarios (feasibility boundary).
  ```bash
  uv run python experiments/02_safety_monitor/surprise.py \
      --student runs/F_jepa/seed_0/student_best.pt --levels 0 1
  ```
- `abort.py`: wraps the policy. If the surprise exceeds a threshold for `--patience` consecutive steps, it orders a stop. It measures success, collisions and the **recognition of infeasible cases** (the metric every policy currently fails) for several thresholds.
  ```bash
  uv run python experiments/02_safety_monitor/abort.py \
      --student runs/F_jepa/seed_0/student_best.pt --thresholds 0.05 0.1 0.2
  ```

## Target result

- An AUC > 0.8 for detecting collisions at least 1 s ahead.
- A success–safety curve: how many collisions are avoided in exchange for how many needlessly aborted manoeuvres.
