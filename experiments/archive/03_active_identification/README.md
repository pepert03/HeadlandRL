# 03 · Active identification: learning to "probe" the vehicle

**Problem.** In RMA, the teacher policy always knows the true parameters, so it never learns to provoke situations that reveal them. Some parameters only show up in events: the maximum steering angle, when the steering wheel saturates; the gear delay, when the gear is changed.

## 1. Identifiability probes (`probes.py`)

Collects episodes with the student policy and trains one ridge regression per dynamic parameter from the encoder latent. It compares it with a probe on the raw history. It measures the **R² as a function of time within the episode** and before or after the first gear change and the first steering saturation.

```bash
uv run python experiments/archive/03_active_identification/probes.py \
    --student runs/F/seed_0/student_best.pt --episodes 400
```

It answers: which parameters are identifiable, and when?

## 2. Probing reward and A-RMA (`train_probing.py`)

Re-fits E's policy with PPO, but seeing the **student's estimate** (frozen) instead of the true parameters. This is A-RMA. With `--bonus w > 0` it adds a reward for **reducing the estimation error** of the dynamics: `w · (error_{t−1} − error_t)`. It uses the simulator labels only during training, so the policy learns to move in a way that identifies the vehicle sooner.

```bash
# A-RMA (no bonus)
uv run python experiments/archive/03_active_identification/train_probing.py \
    --student runs/F/seed_0/student_best.pt --bonus 0 --steps 2000000 --out runs/F_arma/seed_0
# with probing reward
uv run python experiments/archive/03_active_identification/train_probing.py \
    --student runs/F/seed_0/student_best.pt --bonus 20 --steps 2000000 --out runs/F_probing/seed_0
```

The result is a `student.pt` whose teacher is the re-fitted policy. It is evaluated just like F:

```bash
uv run python scripts/evaluate_regimes.py --model runs/F_arma/seed_0/student.pt --config configs/train_F.yaml
```

## Target result

- R² curves against time: with probing, the R² of the maximum steering angle and of the delays rises sooner.
- Better success on the difficult vehicles (large turning radius) without losing manoeuvre time.
