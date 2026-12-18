#!/bin/bash
# The start-cell job on one kept checkpoint of a Pin Pad Three run (study/exp_a/README.md),
# inside the study container.
# Usage: start_cell.sh <run> <step>
#   run: a run folder, or the name of one in $RUNS_ROOT.
# Experiment A must have run on that checkpoint. Output: <run folder>/first_goal/<step>/.
set -e
RUN=${1%/}; STEP=$2
[ -d "$RUN" ] || RUN=$RUNS_ROOT/$RUN
python3 /work/study/exp_a/start_cell_job.py "$RUN" --checkpoint "checkpoint-$STEP.pkl" \
  --reference "$RUN/evalA/$STEP" --out "$RUN/first_goal/$STEP"
