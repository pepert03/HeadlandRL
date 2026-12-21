#!/bin/bash
# Launches experiment 14 (foundations) on CESGA. Run on the cluster, after syncing the code:
#   ssh ft3 'cd $STORE/HeadlandRL && bash experiments/14_foundations/launch.sh'
#   ... launch.sh A        only the original part A (4 variants: train and examine)
#   ... launch.sh E        only the part A amendment (3 variants with kl_adaptive)
#   ... launch.sh G        only the confirmation of the hyperparameter-search winner (2 variants)
#   ... launch.sh B        only part B (planner without learned policies)
#   ... launch.sh C        only part C1 (persistent localisation errors)
# Without an argument, everything. Each variant is 10 training runs (9 cores, or 33 for those with 32 simulators)
# and an exam that waits only for ITS training runs (afterany: also if one fails). The 33-core jobs mostly start
# at night (group quota). Cluster limit: 100 submitted jobs.
set -euo pipefail
cd "$STORE/HeadlandRL"
mkdir -p runs/slurm
PARTS=${1:-AEBC}

variant() {  # variant <condition> <line of cluster/tasks/foundations_exam.txt> [large]
  local C=$1 K=$2 EXTRA=() ENVS=8 J
  if [[ ${3:-} == large ]]; then EXTRA=(--cpus-per-task=33 --mem=24G); ENVS=32; fi
  J=$(sbatch --parsable --job-name="$C" --array=0-9 "${EXTRA[@]}"         --export=ALL,COND=$C,NO_EXAM=1,N_ENVS=$ENVS cluster/train.sbatch)
  sbatch --job-name=fnd_exam --dependency="afterany:$J" --array="$K-$K"          --export=ALL,TASKS=cluster/tasks/foundations_exam.txt cluster/task_batch.sbatch > /dev/null
  echo "$C: training runs $J and their exam (line $K)"
}

if [[ $PARTS == *A* ]]; then
  variant E_pert_norm 0
  variant E_pert_norm_ln 1
  variant E_pert_batch 2 large
  variant E_pert_batch_wide 3 large
fi
if [[ $PARTS == *E* ]]; then
  variant E_pert_norm_kl 4
  variant E_pert_norm_ln_kl 5
  variant E_pert_batch_wide_kl 6 large
fi
if [[ $PARTS == *G* ]]; then  # confirmation of the search winner (not part of the default "everything")
  variant E_pert_win 7
  variant E_pert_win_batch 8 large
fi
if [[ $PARTS == *B* ]]; then
  sbatch --job-name=cim_sinpol --array=0-5 --export=ALL,TASKS=cluster/tasks/foundations_nopol.txt cluster/task_batch.sbatch
fi
if [[ $PARTS == *C* ]]; then
  sbatch --job-name=cim_gps --array=0-2 --export=ALL,TASKS=cluster/tasks/foundations_gps.txt cluster/task_batch.sbatch
fi
echo "jobs in queue: $(squeue -u "$USER" -h -r | wc -l)"
