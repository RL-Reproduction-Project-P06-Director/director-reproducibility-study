#!/bin/bash
# First thing on a new machine or GPU model: does the study run here, and how fast?
# Runs inside the study container, about 35 minutes on an RTX 3090. Usage: smoke.sh
# Three steps through the job scripts a real run uses, all in one run folder
# $RUNS_ROOT/smoke-<timestamp>/ (timestamp: $RUN_TIMESTAMP if set):
#   1. perfcheck.sh   the machine: CPU, environment speed, GPU benchmark, disk (perf.txt)
#   2. train.sh       Pin Pad Three, seed 1, 100k steps with 100-step episodes: long enough
#                     for a settled fps (the first minutes are off by a few percent), and it
#                     leaves a kept checkpoint and goal logs
#   3. eval_a.sh      experiment A on that checkpoint: control and hold, 2 episodes each
# and ends with summary.txt (smoke_summary.py): the status of each step, the minutes until
# the GPU was training (XLA compilation), the fps at the start and settled, the peak GPU
# memory, and the machine numbers. Reference values of the study's workstation are in
# docs/hardware.md. The fps compares machines; it is not the fps of a full run, whose
# episodes are longer.
# The training step is also the test of CUDA 11.2 on a card newer than Ampere: a crash at
# the first train step means this GPU model is unusable with this image.
# The exit status is 0 only if all three steps succeeded.
set -o pipefail
: "${RUNS_ROOT:?RUNS_ROOT is not set: the folder that holds the run folders}"
export RUN_TIMESTAMP=${RUN_TIMESTAMP:-$(date -u +%Y%m%d-%H%M%S)}
RUN=$RUNS_ROOT/smoke-$RUN_TIMESTAMP
mkdir -p "$RUN"

echo "== smoke 1/3: machine check"
bash /work/checks/perfcheck.sh "$RUN"
PERFCHECK_STATUS=$?

echo "== smoke 2/3: training, 100k steps (console in $RUN/console.log)"
bash /work/study/jobs/train.sh smoke pinpad pinpad_three \
  --seed 1 --train.steps 1e5 --keep_every 90000 --env.length 100 > /dev/null
TRAIN_STATUS=$?

echo "== smoke 3/3: experiment A on the kept checkpoint"
bash /work/study/jobs/eval_a.sh "$RUN" all --episodes 2 --batch 2 --interventions control,hold
EVAL_STATUS=$?

python3 /work/checks/smoke_summary.py "$RUN" "$PERFCHECK_STATUS" "$TRAIN_STATUS" "$EVAL_STATUS" \
  | tee "$RUN/summary.txt"
[ "$PERFCHECK_STATUS" = 0 ] && [ "$TRAIN_STATUS" = 0 ] && [ "$EVAL_STATUS" = 0 ]
