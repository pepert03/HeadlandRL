# 06 · From real to simulator: fitting the physics and the randomisation ranges

**Idea.** Instead of choosing the randomisation ranges by hand, they are **fitted to the real logs**. The logged commands are replayed in the simulator and the parameters (those of the vehicle and those of the unmodelled dynamics) that best explain the real trajectory are searched for. The spread of the best solutions gives justified randomisation ranges.

## Steps

```bash
# logs converted with experiments/archive/05_real_data_pretraining/convert_logs.py
uv run python experiments/archive/06_real_to_sim/fit_simulator.py \
    --real experiments/archive/05_real_data_pretraining/real.npz --iters 30 --pop 64
```

**Outputs** in `experiments/archive/06_real_to_sim/results/`:
- `fit.json`: the best parameters, the mean and standard deviation of the elite, and the error per iteration.
- `suggested_ranges.yaml`: the randomisation ranges (elite mean ± 2σ, clipped to physical values), to paste into `DomainRanges` or into a new configuration.
- `residuals.md`: the position and heading error with the Twizy's nominal parameters and with the fitted ones. If the fitted ones still have a large error, there is physics that not even the unmodelled dynamics explain.

**Method.** *Multiple shooting*: the log is cut into 5 s windows; each one starts from the real state (position, heading, speed, steering) and is simulated in open loop with the real commands. The loss is the mean position error plus the heading error. It is optimised with the cross-entropy method (CEM), without gradients.

## For the thesis

- A table of "measured Twizy parameters" against "assumed" ones: the gear-change delay, the maximum steering angle, τ_v and τ_δ.
- Retrain D/E/F with the fitted ranges and compare on the real vehicle.
