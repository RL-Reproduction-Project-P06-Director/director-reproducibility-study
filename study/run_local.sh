#!/bin/sh
# Run a study job in the local container, with this checkout's code mounted into it.
# Usage: study/run_local.sh <job> [arguments]     the jobs are the scripts in study/jobs/
#   study/run_local.sh train.sh <name> <configs> <task> [flags]    -> $RUNS_ROOT/<name>-<timestamp>/
#   study/run_local.sh eval_a.sh <run> <step|all>                  -> <run>/evalA/<step>/
#   study/run_local.sh eval_b.sh <run> [rollout steps | all]       -> <run>/evalB/
# <run> is the name of a run folder in RUNS_ROOT.
# Environment:
#   RUNS_ROOT   the folder that holds the run folders (required); mounted at /runs
#   IMAGE       the image (default localhost/director-tf, built by containers/build.sh)
#   PARALLEL, ROLLOUT_EPISODES, ENTRY, RUN_TIMESTAMP and CUDA_VISIBLE_DEVICES (which GPU the
#   job sees; empty for none) are passed on to the job.
set -e
: "${RUNS_ROOT:?set RUNS_ROOT to the folder that holds the run folders}"
RUNS_ROOT=$(realpath "$RUNS_ROOT")
cd "$(dirname "$0")/.."
JOB=$1; shift
IMAGE=${IMAGE:-localhost/director-tf}
exec podman run --rm --security-opt=label=disable --shm-size=16g --device=nvidia.com/gpu=all \
  -e RUNS_ROOT=/runs -e IMAGE="$IMAGE" -e PARALLEL -e ROLLOUT_EPISODES -e ENTRY -e RUN_TIMESTAMP -e CUDA_VISIBLE_DEVICES \
  -v "$(realpath original-repo/embodied):/work/embodied:ro" \
  -v "$(realpath study):/work/study:ro" -v "$(realpath checks):/work/checks:ro" \
  -v "$RUNS_ROOT:/runs" \
  "$IMAGE" bash "/work/study/jobs/$JOB" "$@"
