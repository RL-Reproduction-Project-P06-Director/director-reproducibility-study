#!/bin/bash
# Experiment B on one run (study/exp_b/README.md), inside the study container.
# Usage: eval_b.sh <run> [rollout steps, comma-separated | all]
#   run: a run folder, or the name of one in $RUNS_ROOT.
# Always: goal_log_metrics.py -> <run folder>/evalB/goals.csv.
# With steps (DMLab runs only): rollout_positions.py on the GPU (graph + XLA, like every
# evaluation) for those kept checkpoints -> evalB/rollouts/<step>/ep*.npz,
# then rollout_metrics.py -> evalB/rollouts.csv and rollouts-intervals.csv.
# ROLLOUT_EPISODES (default 10).
set -eo pipefail
RUN=${1%/}; STEPS=$2
[ -d "$RUN" ] || RUN=$RUNS_ROOT/$RUN
NAME=$(basename "$RUN" | sed 's/-[0-9]\{8\}-[0-9]\{6\}$//')
OUT=$RUN/evalB
mkdir -p "$OUT"
python3 /work/study/exp_b/goal_log_metrics.py "$RUN" "$OUT/goals.csv"
if [ -n "$STEPS" ]; then
  [ "$STEPS" = all ] && STEPS=$(ls "$RUN" | sed -n 's/^checkpoint-\([0-9]*\)\.pkl$/\1/p' | sort -n | paste -sd,)
  mkdir -p "$OUT/rollouts"
  python3 /work/study/exp_b/rollout_positions.py "$RUN" \
    --steps "$STEPS" --episodes "${ROLLOUT_EPISODES:-10}" --out "$OUT/rollouts"
  python3 /work/study/exp_b/rollout_metrics.py "$OUT/rollouts" "$OUT/rollouts"
fi
echo "evalB $NAME done -> $OUT"
