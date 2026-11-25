#!/bin/bash
# Train one run inside the study container: the authors' trainer through the study wrapper.
# Usage: train.sh <name> <configs> <task> [--seed N] [--keep_every N] --train.steps N [flags]
# Writes the run folder $RUNS_ROOT/<name>-<timestamp>/ (timestamp: $RUN_TIMESTAMP if set):
#   args.txt        configs, task and flags, one per line; the evaluations rebuild the agent from it
#   entry.txt       the entry point that ran
#   remote.txt      where it ran: image, code commit, platform, GPU, host, start and end
#   console.log     the trainer's output
#   gpu_health.csv  one row a minute (gpu_health.sh)
#   and the trainer's own outputs: metrics.jsonl, the tfevents file, checkpoint.pkl (the latest),
#   checkpoint-<step>.pkl (the kept copies), goal_logs/, and the replay buffers episodes/ and
#   eval_episodes/.
# ENTRY selects the entry point (default: the study wrapper). checks/gpu_check.sh sets it to
# the authors' train.py to compare against the unchanged trainer.
# Prints the run folder on its first line. The exit status is the trainer's.
set -eo pipefail
: "${RUNS_ROOT:?RUNS_ROOT is not set: the folder that holds the run folders}"
NAME=$1; CONFIGS=$2; TASK=$3; shift 3
ENTRY=${ENTRY:-/work/study/train/train_study.py}
JOBS=$(dirname "$(readlink -f "$0")")
LOGDIR=$RUNS_ROOT/$NAME-${RUN_TIMESTAMP:-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$LOGDIR"
printf '%s\n' "$CONFIGS" "$TASK" "$@" > "$LOGDIR/args.txt"
echo "$ENTRY" > "$LOGDIR/entry.txt"
{
  # /work/VERSION exists in the published image; with a mounted checkout the code is the checkout's.
  cat /work/VERSION 2>/dev/null || echo "commit=mounted checkout"
  echo "image=${IMAGE:-unknown}"
  echo "platform=${REMOTE_PLATFORM:-unknown} instance=${REMOTE_INSTANCE_ID:-unknown} host=$(hostname)"
  echo "gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES-all} cpus=$(nproc) ram_gb=$(free -g | awk '/Mem/{print $2}')"
  # XLA: the image sets TF_FUNCTION_JIT_COMPILE_DEFAULT=1; 0 means a no-XLA test run, not a study run
  echo "xla=${TF_FUNCTION_JIT_COMPILE_DEFAULT:-unset}"
  echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$LOGDIR/remote.txt"
echo "Logdir: $LOGDIR"
"$JOBS/gpu_health.sh" "$LOGDIR" 60 &
HEALTH_PID=$!
trap 'kill $HEALTH_PID 2>/dev/null; echo "ended=$(date -u +%Y-%m-%dT%H:%M:%SZ) status=$STATUS" >> "$LOGDIR/remote.txt"' EXIT
STATUS=interrupted
set +e
python3 "$ENTRY" --logdir "$LOGDIR" --configs "$CONFIGS" --task "$TASK" "$@" 2>&1 | tee "$LOGDIR/console.log"
STATUS=${PIPESTATUS[0]}
exit "$STATUS"
