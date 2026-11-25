#!/bin/bash
# Experiment A on one run (study/exp_a/README.md), inside the study container.
# Usage: eval_a.sh <run> <step|all> [eval_interventions.py flags]
#   run: a run folder, or the name of one in $RUNS_ROOT.
#   step: evaluate checkpoint-<step>.pkl; all: every checkpoint-*.pkl in the run.
# The study's evaluation: --interventions control,identity,hold,lag1,lag2,shuffle,constant,random
# --episodes 30 --batch 30 --env_seed 12345 --seed 0, on the GPU (graph + XLA); flags given
# here are appended and override. Output: <run folder>/evalA/<step>/, with console.log and
# timing.txt (start and end, UTC seconds). A rerun overwrites the tables it writes.
# PARALLEL=n (default 1) evaluates n checkpoints at once on the GPU; 3 fit a 24 GB card
# (study/exp_a/README.md, "One job").
set -o pipefail
RUN=${1%/}; STEP=$2; shift 2
[ -d "$RUN" ] || RUN=$RUNS_ROOT/$RUN
NAME=$(basename "$RUN" | sed 's/-[0-9]\{8\}-[0-9]\{6\}$//')
if [ "$STEP" = all ]; then
  STEPS=$(ls "$RUN" | sed -n 's/^checkpoint-\([0-9]*\)\.pkl$/\1/p' | sort -n)
else
  STEPS=$STEP
fi

evaluate_checkpoint() {  # evaluate_checkpoint <step> [eval_interventions.py flags]
  local CHECKPOINT_STEP=$1; shift
  local OUT=$RUN/evalA/$CHECKPOINT_STEP
  mkdir -p "$OUT"
  echo "start $(date -u +%s)" >> "$OUT/timing.txt"
  python3 /work/study/exp_a/constants.py "$RUN" "$OUT" "$CHECKPOINT_STEP" > "$OUT/console.log" 2>&1 &&
  python3 /work/study/exp_a/eval_interventions.py "$RUN" --checkpoint "checkpoint-$CHECKPOINT_STEP.pkl" \
    --interventions control,identity,hold,lag1,lag2,shuffle,constant,random \
    --episodes 30 --batch 30 --env_seed 12345 --seed 0 --out "$OUT" \
    --constant "$OUT/constant-goalvec.npy" "$@" >> "$OUT/console.log" 2>&1
  local STATUS=$?   # the status of constants.py or eval_interventions.py, not of the echo below
  echo "end $(date -u +%s) exit $STATUS" >> "$OUT/timing.txt"
  echo "evalA $NAME step $CHECKPOINT_STEP exit $STATUS"
  return $STATUS
}

FAILED_STEPS=$(mktemp)
for CHECKPOINT_STEP in $STEPS; do
  { evaluate_checkpoint "$CHECKPOINT_STEP" "$@" || echo "$CHECKPOINT_STEP" >> "$FAILED_STEPS"; } &
  while [ "$(jobs -rp | wc -l)" -ge "${PARALLEL:-1}" ]; do sleep 10; done
done
wait
EXIT_STATUS=0
if [ -s "$FAILED_STEPS" ]; then
  EXIT_STATUS=1
  echo "evalA $NAME failed steps: $(paste -sd, "$FAILED_STEPS")"
fi
rm -f "$FAILED_STEPS"
exit $EXIT_STATUS
