#!/usr/bin/env bash
# Minimal end-to-end reproduction: train a small PPO frontier, run the fair crossover
# evaluation, build the QoS-power frontiers, and render a figure. Runs on CPU in minutes.
#
# This reproduces the DIRECTION of the paper's result (a well-tuned classical controller
# matches or beats the learned policy on the QoS-power frontier) at reduced scale. The
# paper's exact numbers use the FULL campaign, which you get by overriding the env vars:
#   PWS="0.0 -0.25 -0.5 -1.0 -2.0 -4.0"  SEEDS="0 1 2 3 4 5 6 7 8 9"  STEPS=1000000
# and repeating for both link margins (GT=6.5 and GT=1.1) and HARQ depths
# (train/eval with --max-harq-tx 1 and 4).
#
# Usage:   bash run_pipeline.sh            # small defaults below
#          STEPS=1000000 SEEDS="0 1 2 3 4" bash run_pipeline.sh   # larger
set -e
cd "$(dirname "$0")"

DIR=${DIR:-results/frontier}
PWS=${PWS:-"0.0 -0.5 -1.0"}      # small frontier (paper: 0.0 -0.25 -0.5 -1.0 -2.0 -4.0)
SEEDS=${SEEDS:-"0 1"}            # small (paper: 10 seeds)
STEPS=${STEPS:-200000}          # small (paper: 1000000)
GT=${GT:-6.5}

mkdir -p "$DIR"
echo "== [1/4] train PPO frontier: pw in {$PWS} x seed in {$SEEDS}, $STEPS steps, G/T=$GT =="
for pw in $PWS; do
  for s in $SEEDS; do
    python train_power_control.py --power-weight "$pw" --seed "$s" --timesteps "$STEPS" \
      --train-regime leo550 --eval-split test --save-model --sat-gt "$GT" \
      --out "$DIR/ppo_pw${pw}_s${s}.json"
  done
done

echo "== [2/4] fair crossover / operating-envelope evaluation on held-out passes =="
# The perfect-model MPC oracle is a strong but SLOW comparison (per-step Kalman filtering
# x a chance-constraint grid x 10^4 bootstrap, single-threaded -> tens of minutes on a
# laptop). It is OFF by default so the quick reproduction stays fast; set MPC=1 to add it.
MPC_FLAG=""; [ "${MPC:-0}" = "1" ] && MPC_FLAG="--mpc"
python harvest_eval.py --dir "$DIR" --gt "$GT" $MPC_FLAG

echo "== [3/4] QoS-power frontiers (DRL vs the classical family) =="
python build_c2_frontiers.py --sweep-dir "$DIR" --gt "$GT"

echo "== [4/4] figure =="
python plot_frontier.py --gt "$GT"
echo "done -> figures/frontier.png"
