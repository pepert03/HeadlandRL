# 05 · Pre-training the encoder on real Twizy logs

**Idea.** The CAR has hours of Twizy logs in the vineyard (RTK-GNSS, odometry and commands). Without parameter labels they are no use for RMA, but they can be used to **pre-train the history encoder with JEPA**. F is then trained on top, with the encoder frozen or not. If the encoder has already "seen" the real vehicle, the sim-to-real gap should be smaller.

## Log format

One CSV per run (at ~10 Hz or more; resampled to 0.1 s), with these columns:

| Column | Unit | Typical ROS source |
|---|---|---|
| `t` | s | timestamp |
| `x`, `y` | m (UTM or local) | RTK-GNSS / `odom` |
| `yaw` | rad | dual-antenna GNSS / IMU |
| `v` | m/s (signed) | wheel odometry |
| `delta` | rad | steering sensor (if missing, estimated as `yaw_rate·L/v`) |
| `v_cmd`, `delta_cmd` | m/s, rad | `cmd_vel` translated into speed and angle |
| `gear` | +1 / −1 | gear state (if missing, inferred from the sign of `v`) |

Each topic is exported with `rostopic echo -b file.bag -p /topic > topic.csv`; the script joins them by time if they are passed separately (`--topics`).

## Steps

```bash
# 1. convert logs -> rows (base obs + action) in the student's format
uv run python experiments/archive/05_real_data_pretraining/convert_logs.py \
    --csv logs/*.csv --out experiments/archive/05_real_data_pretraining/real.npz
# 2. pre-train encoder + predictor with JEPA (real + simulated, no labels)
uv run python experiments/archive/05_real_data_pretraining/pretrain_jepa.py \
    --real experiments/archive/05_real_data_pretraining/real.npz --sim-steps 500000 \
    --out experiments/archive/05_real_data_pretraining/encoder.pt
# 3. step F on top of the pre-trained encoder (frozen or fine-tunable)
uv run python scripts/train_F.py --config configs/train_F_jepa.yaml --seed 0 \
    --init-encoder experiments/archive/05_real_data_pretraining/encoder.pt --condition F_jepa_pre
```

**Reference frame.** The goal of each segment is set *in hindsight*: the pose at the end of the segment. Origin and orientation are normalised so that the segment starts at (0, 0) facing +y, as in the simulator.

## Measurements

- Sample efficiency of F, with and without pre-training (success against DAgger iterations).
- JEPA prediction error on held-out real logs: a direct measure of the sim-to-real gap.
