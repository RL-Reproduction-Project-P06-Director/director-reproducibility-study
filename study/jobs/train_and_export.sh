#!/bin/bash
# Train one run, then copy its run folder to a store: the whole job of a machine that keeps
# nothing afterwards (a renku job, docs/renku.md).
# Usage: train_and_export.sh <name> <configs> <task> [train.sh flags]
# The export runs even if training failed, so a partial run is not lost.
# EXPORT_LEVEL (default debug) and the destination are those of export.sh.
# The exit status is the trainer's.
set -o pipefail
: "${RUNS_ROOT:?RUNS_ROOT is not set: the folder that holds the run folders}"
JOBS=$(dirname "$(readlink -f "$0")")
export RUN_TIMESTAMP=${RUN_TIMESTAMP:-$(date +%Y%m%d-%H%M%S)}
RUN=$RUNS_ROOT/$1-$RUN_TIMESTAMP
"$JOBS/train.sh" "$@"
TRAIN_STATUS=$?
"$JOBS/export.sh" "$RUN" "${EXPORT_LEVEL:-debug}" || echo "train_and_export: export failed"
exit "$TRAIN_STATUS"
