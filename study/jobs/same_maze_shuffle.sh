#!/bin/bash
# The same-maze shuffle job on one kept checkpoint of a DMLab Goals Small run
# (study/exp_a/README.md), inside the study container.
# Usage: same_maze_shuffle.sh <run> <step> <env seed>
#   run: a run folder, or the name of one in $RUNS_ROOT.
# The study's job: one maze, kept for 30 usual episode lengths.
# Output: <run folder>/shuffle_same_maze/<step>/.
set -e
RUN=${1%/}; STEP=$2; ENV_SEED=$3
[ -d "$RUN" ] || RUN=$RUNS_ROOT/$RUN
python3 /work/study/exp_a/same_maze_shuffle_job.py "$RUN" --checkpoint "checkpoint-$STEP.pkl" \
  --mazes 1 --lengths 30 --env_seed "$ENV_SEED" --out "$RUN/shuffle_same_maze/$STEP"
