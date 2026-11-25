#!/bin/sh
# GPU checks of the study wrapper on Pin Pad Three, 40k steps each, in out/:
#   gpucheck-a-check, gpucheck-b-check   through the wrapper with seed 1. XLA is on, so they
#       are not bitwise repeatable: their losses differ by the run-to-run spread.
#   gpucheck-orig-check                  the authors' train.py unchanged, same image. Losses
#       and fps of a and b must match it within that spread: the wrapper leaves training
#       untouched.
# Upstream checkpoints once after the prefill (10k) and every eval_every
# (30k) steps; kept copies land on the first checkpoint at or after each
# keep_every mark, so the first mid-run kept checkpoint is at 40k.
set -e
cd "$(dirname "$0")"
mkdir -p out

run() {  # run <name> <entry point> [flags...]
  NAME=$1; ENTRY_POINT=$2; shift 2
  RUNS_ROOT=out RUN_TIMESTAMP=check ENTRY=$ENTRY_POINT \
    ../study/run_local.sh train.sh "$NAME" pinpad pinpad_three --train.steps 4e4 "$@" > /dev/null
  echo "$NAME done $(date)"
}

run gpucheck-a    /work/study/train/train_study.py --seed 1 --keep_every 30000
run gpucheck-b    /work/study/train/train_study.py --seed 1 --keep_every 30000
run gpucheck-orig /work/embodied/agents/director/train.py
