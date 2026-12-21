#!/bin/bash
# Robustness exam (experiment 11) on eval_set_v2 (or the exam given by EVAL).
#   bash experiments/11_robustness/exam.sh [processes] [conditions] [models]
#   -> $ROOT/<model>/<condition>/exam_<exam>/      (ROOT = runs/robustness by default)
# Skips what is already done, so it can be relaunched if interrupted. Each exam is retried up to 3 times (the
# cluster storage sometimes fails with "uv: Permission denied").
#
# Protocol conditions (unmodelled dynamics of level 0.5): base, sensors, held_out, both.
# Experiment 20: mj0, mj1, mj2 and mj1s (another physics, MuJoCo, with increasingly difficult terrain).
# Experiment 31: mj1s2 (like mj1s with twice the sensor noise, telling the filter).
# Experiment 34: physics no model has seen, in MuJoCo: mjr (field with the held-out actuator
# dynamics), mjb (mud) and mjl (slope); with a trailing s (mjrs, mjbs, mjls), also with sensor noise.
# Experiment 35: mjlr and mjlrs (slope plus the held-out actuator dynamics; the set-aside physics).
# Experiment 14 (C1): gps, gps_both and gps2 (persistent localisation errors, x1 and x2; with sensor noise).
# Secondary: level0 and level1 (nothing else, with unmodelled dynamics of level 0 and 1), sensors2 (twice the
# noise the filter is told), held_out05, and the breaking curve: held_out15, held_out2 (held-out
# dynamics x1.5 and x2) and sensors2b, sensors3, sensors4 (noise x2, x3 and x4, telling the filter).
#
# Models:
#   fpert, classical, best (fifth round of experiment 10), best_clip
#   no_policies              the planner without learned policies (experiment 14, part B)
#   seventh             the seventh round (best model from 17 Nov 2026 until experiment 13)
#   round8              the seventh with the 10 E_pert_obl policies in the pool: the best model since
#                       experiment 13 (oblique alley end, 17 Nov 2026)
#   round1..round4      the earlier rounds of experiment 10 (10 policies, 70, + vehicles, + filter)
#   sub=K               the best model with a random subset (seed K) of 35 of the 70 policies
#   best71             the best model with the DISTILLED network added to the pool
#   plan=NAME@SPEC    the best model with extra planner options (SPEC, experiment 10 format)
#   distilled           the DISTILLED network alone (DISTILLED_NAME names the folder)
#   student=COND         the student runs/COND/seed_$SEED/student_best.pt with its configuration
#   oracle=COND        the oracle runs/COND/seed_$SEED/best_model.zip with its configuration
#   obl=NAME@C1+C2    the seventh round with the policies of conditions C1, C2... added to the pool
#                       (the seeds that exist); experiment 13, oblique alley end
#   solo=NAME@C1+C2   small pool: its own policy and those of conditions C1, C2... (experiment 15)
#   oct=NAME@SPEC     the eighth round with extra planner options (experiment 16, e.g. ceiling=1)
#   lat=NAME@FILE  the latent world model of experiment 21 (FILE.pt[:plan=0] = its policy alone)
#   mppi=NAME@SPEC    Hybrid A* + MPPI with the identified vehicle, nothing learned (experiment 38)
#   opt=NAME@SPEC     Hybrid A* + trajectory optimisation, nothing learned (experiment 39)
#   oct0=NAME@SPEC    the eighth round WITHOUT the correction learned while driving (residual=0) and with extra options
# Other variables: EVAL (exam), MAXSTEPS (maximum steps per episode), SENS, SEED and STUDENT (student acting
# as the planner's own policy; by default runs/F_pert/seed_0/student_best.pt).
set -u
cd "$(dirname "$0")/../.."
W=${1:-12}
CONDS=${2:-"base sensors held_out both"}
MODELS=${3:-"fpert classical best"}
EVAL=${EVAL:-data/eval/eval_set_v2.json}
ROOT=${ROOT:-runs/robustness}
SENS=${SENS:-1}  # noise the filter takes as known when there is sensor noise (chosen on the library)
SEED=${SEED:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R="all+E_pert_arma+E_pert_extended+E_pert_smooth_ft+E_pert_smooth2_ft+E_pert_margin+E"
RO="rollout:${STUDENT:-runs/F_pert/seed_0/student_best.pt}"
# with another student as its own policy, 'all' are that student's oracles: those of E_pert are added
[ -n "${STUDENT:-}" ] && R="$R+E_pert"
OPC="model=filt:hypotheses=4:filt=8:mu_pol=filt:recup=1:manoeuvres=reverse23"
BEST="$RO:pool=$R:$OPC"
SEPTIMA="lazy=0.05:segments=5:w_switch=0.03:begin=1:residual=1"

for C in $CONDS; do
  U=0.5; SF=$SENS; G=0; FIS=""
  case $C in
    base) S=0; D=0 ;;
    sensors) S=1; D=0 ;;
    held_out) S=0; D=1 ;;
    both) S=1; D=1 ;;
    level0) S=0; D=0; U=0 ;;
    level1) S=0; D=0; U=1 ;;
    sensors2) S=2; D=0 ;;
    held_out05) S=0; D=0.5 ;;
    held_out15) S=0; D=1.5 ;;
    held_out2) S=0; D=2 ;;
    sensors2b) S=2; D=0; SF=2 ;;
    sensors3) S=3; D=0; SF=3 ;;
    sensors4) S=4; D=0; SF=4 ;;
    # experiment 14, part C1: persistent localisation errors (bias, jumps and delay), in addition to the noise
    gps) S=1; D=0; G=1 ;;
    gps_both) S=1; D=1; G=1 ;;
    gps2) S=1; D=0; G=2 ;;
    # experiment 20: another physics (MuJoCo) with firm (mj0), field (mj1) or difficult (mj2) terrain; mj1s, also
    # with sensor noise. The held-out dynamics is not applied: the unforeseen comes from the physics
    mj0) S=0; D=0; FIS="--physics mujoco --terrain-level 0" ;;
    mj1) S=0; D=0; FIS="--physics mujoco --terrain-level 1" ;;
    mj2) S=0; D=0; FIS="--physics mujoco --terrain-level 2" ;;
    mj1s) S=1; D=0; FIS="--physics mujoco --terrain-level 1" ;;
    mj1s2) S=2; D=0; SF=2; FIS="--physics mujoco --terrain-level 1" ;;
    # experiment 34: unseen physics. mjr = field terrain with the held-out actuator dynamics (off-centre
    # wheels, slow steering, shortened steering end stop, advance different from what the wheels dictate); mjb =
    # mud (grip 0.18-0.28); mjl = slope (11-15 degrees). With s, also with sensor noise
    mjr) S=0; D=1; FIS="--physics mujoco --terrain-level 1" ;;
    mjrs) S=1; D=1; FIS="--physics mujoco --terrain-level 1" ;;
    mjb) S=0; D=0; FIS="--physics mujoco --terrain-level 1 --terrain-family mud" ;;
    mjbs) S=1; D=0; FIS="--physics mujoco --terrain-level 1 --terrain-family mud" ;;
    mjl) S=0; D=0; FIS="--physics mujoco --terrain-level 1 --terrain-family hillside" ;;
    mjls) S=1; D=0; FIS="--physics mujoco --terrain-level 1 --terrain-family hillside" ;;
    # experiment 35: set-aside physics, slope plus the held-out actuator dynamics
    mjlr) S=0; D=1; FIS="--physics mujoco --terrain-level 1 --terrain-family hillside" ;;
    mjlrs) S=1; D=1; FIS="--physics mujoco --terrain-level 1 --terrain-family hillside" ;;
    *) echo "unknown condition: $C"; exit 1 ;;
  esac
  for M in $MODELS; do
    CFG=configs/train_F_pert.yaml
    NAME=$M; EXTRA=""; FILTER=0
    case $M in
      fpert) MODEL="runs/F_pert/seed_0/student_best.pt"; EXTRA="--geometry map" ;;
      student=*) COND=${M#student=}; MODEL="runs/$COND/seed_$SEED/student_best.pt"; EXTRA="--geometry map"
                CFG=configs/train_$COND.yaml; NAME=students/$COND/seed_$SEED
                [ -f "$MODEL" ] || { echo "[$(date +%T)] $MODEL does not exist"; continue; } ;;
      oracle=*) COND=${M#oracle=}; MODEL="runs/$COND/seed_$SEED/best_model.zip"
                 CFG=configs/train_$COND.yaml; NAME=oracles/$COND/seed_$SEED
                 [ -f "$MODEL" ] || { echo "[$(date +%T)] $MODEL does not exist"; continue; } ;;
      obl=*) P=${M#obl=}; NAME=${P%%@*}; X=""
             for COND in $(echo "${P#*@}" | tr '+' ' '); do
               for F in runs/$COND/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
             done
             [ -n "$X" ] || { echo "[$(date +%T)] $NAME: no policies of ${P#*@}"; continue; }
             MODEL="$BEST:$SEPTIMA:extra=${X#+}"; FILTER=1 ;;
      # experiment 15: small pool, only its own policy and those of conditions C1, C2... (without the usual
      # 70), with the seventh-round planner
      solo=*) P=${M#solo=}; NAME=${P%%@*}; X=""
              for COND in $(echo "${P#*@}" | tr '+' ' '); do
                for F in runs/$COND/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
              done
              [ -n "$X" ] || { echo "[$(date +%T)] $NAME: no policies of ${P#*@}"; continue; }
              MODEL="$RO:pool=own:$OPC:$SEPTIMA:extra=${X#+}"; FILTER=1 ;;
      # experiment 21: latent world model trained in MuJoCo (lat=NAME@file.pt[:options])
      lat=*) P=${M#lat=}; NAME=${P%%@*}; MODEL="latent:${P#*@}"; CFG=configs/train_lat_mj.yaml
             case "$P" in *mu=filter*) FILTER=1 ;; esac  # experiment 24: the filter receives `sens` if there is noise
             F=${P#*@}; F=${F%%:*}; F=${F%%+*}  # several models separated by + (experiment 27): the first is checked
             [ -f "$F" ] || { echo "[$(date +%T)] $F does not exist"; continue; } ;;
      classical) MODEL="classical:nominal" ;;
      # experiment 14, part B: the planner with classical candidates (Hybrid A* + tracker) instead of
      # learned policies; the filter, the samples and the learned correction, as in the seventh round
      no_policies) MODEL="no_policies:hypotheses=4:residual=1"; FILTER=1 ;;
      # experiment 38: Hybrid A* + MPPI with the identified vehicle (mppi=NAME@options)
      mppi=*) P=${M#mppi=}; NAME=${P%%@*}; MODEL="mppi_ha:${P#*@}"; FILTER=1 ;;
      # experiment 39: Hybrid A* + trajectory optimisation (opt=NAME@options)
      opt=*) P=${M#opt=}; NAME=${P%%@*}; MODEL="opt_ha:${P#*@}"; FILTER=1 ;;
      best) MODEL="$BEST"; FILTER=1 ;;
      # seventh round, the best model since 17 Nov 2026: the fifth with the lazy planner, preference
      # for short manoeuvres with swing-out and the correction learned while driving
      seventh) MODEL="$BEST:$SEPTIMA"; FILTER=1 ;;
      # eighth round: the seventh with the 10 policies trained with the oblique alley end (experiment 13)
      round8) X=""; for F in runs/E_pert_obl/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
              MODEL="$BEST:$SEPTIMA:extra=${X#+}"; FILTER=1 ;;
      # experiment 17: the seventh round with the policies of conditions C1, C2... and extra planner
      # options (res=NAME@C1+C2@SPEC)
      res=*) P=${M#res=}; NAME=${P%%@*}; Q=${P#*@}; X=""
             for COND in $(echo "${Q%%@*}" | tr '+' ' '); do
               for F in runs/$COND/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
             done
             [ -n "$X" ] || { echo "[$(date +%T)] $NAME: no policies of ${Q%%@*}"; continue; }
             MODEL="$BEST:$SEPTIMA:extra=${X#+}:${Q#*@}"; FILTER=1 ;;
      # the eighth round with extra planner options (experiment 16: ceiling=1, exact internal model)
      oct=*) P=${M#oct=}; NAME=${P%%@*}
             X=""; for F in runs/E_pert_obl/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
             MODEL="$BEST:$SEPTIMA:extra=${X#+}:${P#*@}"; FILTER=1 ;;
      # the eighth without the learned correction (experiment 20: how much each learned piece adds in another physics)
      oct0=*) P=${M#oct0=}; NAME=${P%%@*}
              X=""; for F in runs/E_pert_obl/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
              MODEL="$BEST:${SEPTIMA%:residual=1}:residual=0:extra=${X#+}:${P#*@}"; FILTER=1 ;;
      # the best model, clipping to the training ranges the vehicle that the filter passes to the policies
      best_clip) MODEL="$BEST:mu_clip=1"; FILTER=1 ;;
      round1) MODEL="$RO:pool=all" ;;
      round2) MODEL="$RO:pool=$R" ;;
      round3) MODEL="$RO:pool=$R:hypotheses=4:filt=8" ;;
      round4) MODEL="$RO:pool=$R:model=filt:hypotheses=4:filt=8:mu_pol=filt"; FILTER=1 ;;
      sub=*) K=${M#sub=}; MODEL="$BEST:sub=s${K}n35"; NAME=pool35/s$K; FILTER=1 ;;
      best71) MODEL="$BEST:extra=${DISTILLED:?missing DISTILLED=<network .zip>}"; FILTER=1 ;;
      plan=*) P=${M#plan=}; NAME=${P%%@*}; MODEL="$BEST:${P#*@}"; FILTER=1 ;;
      distilled) MODEL="distilled:${DISTILLED:?missing DISTILLED=<network .zip>}"; FILTER=1
                 NAME=${DISTILLED_NAME:-destilado} ;;
      *) echo "unknown model: $M"; exit 1 ;;
    esac
    [ "$FILTER" = 1 ] && [ "$S" != "0" ] && MODEL="$MODEL:sens=$SF"
    [ -n "${MAXSTEPS:-}" ] && EXTRA="$EXTRA --max-steps $MAXSTEPS"
    OUT=$ROOT/$NAME/$C
    DONE_FLAG="$OUT/exam_$(basename "$EVAL" .json)/summary.json"
    if [ -f "$DONE_FLAG" ]; then echo "[$(date +%T)] $NAME/$C already done"; continue; fi
    mkdir -p "$OUT"
    echo "[$(date +%T)] $NAME / $C"
    for ATTEMPT in 1 2 3; do
      # shellcheck disable=SC2086
      ${UVRUN:-uv run} python scripts/evaluate_regimes.py --config "$CFG" --unmodeled-level $U \
        --eval-set "$EVAL" --workers "$W" --sensor-level $S --held-out-level $D --gps-level $G --alley-m 3 $FIS $EXTRA \
        --model "$MODEL" --outdir "$OUT" > "$OUT/exam.log" 2>&1 && break
      echo "  attempt $ATTEMPT failed: $(tail -1 "$OUT/exam.log" | cut -c1-150)"
      sleep 20
    done
    [ -f "$DONE_FLAG" ] || echo "  FAILED: see $OUT/exam.log"
  done
done
echo "[$(date +%T)] done"
