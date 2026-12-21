#!/bin/bash
#SBATCH --job-name=exp01rob3
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --output=runs/slurm/%x_%A_%a.out
# Experiment 01, third part: students of E_pert (F_pert, F_pert_jepa) and an oracle with
# separate extractors (E_lat_sep and its students F_lat_sep, F_lat_sep_jepa). Same
# perturbations and scenarios as robustness.sbatch, so the tables are comparable.
#   sbatch --array=0-9 --dependency=aftercorr:<F_pert>:<F_pert_jepa>:<F_lat_sep>:<F_lat_sep_jepa> .../robustness_round3.sbatch
set -euo pipefail
cd "$STORE/HeadlandRL"; source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID}
uv run --no-sync python experiments/01_label_free_adaptation/evaluate_unmodelled.py \
    --models Fpert=runs/F_pert/seed_$S/student_best.pt Fpertj=runs/F_pert_jepa/seed_$S/student_best.pt \
             Elats=runs/E_lat_sep/seed_$S/best_model.zip Flats=runs/F_lat_sep/seed_$S/student_best.pt \
             Flatsj=runs/F_lat_sep_jepa/seed_$S/student_best.pt \
    --levels 0 0.5 1 --repeats 2 --regimes id ood_dynamics \
    --out experiments/01_label_free_adaptation/results/seed_$S/round3
