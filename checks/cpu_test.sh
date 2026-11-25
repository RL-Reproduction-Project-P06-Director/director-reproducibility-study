#!/bin/sh
# CPU smoke run of the study pipeline.
# Usage: cpu_test.sh <name> <seed> <steps>; runs in minutes, output in out/<name>/.
# Two runs with the same seed must give identical episodes, goal logs and
# losses; a run with another seed must differ (compare_runs.py).
set -e
cd "$(dirname "$0")"
LOGDIR=$(realpath out)/$1
mkdir -p "$LOGDIR"
# args.txt as study/jobs/train.sh writes it, so the evaluations can rebuild the agent.
printf '%s\n' pinpad,debug pinpad_three --seed "$2" --keep_every 300 --train.steps "$3" \
  --tf.platform cpu --tf.precision 32 --env.parallel process > "$LOGDIR/args.txt"
cd ..
podman run --rm --security-opt=label=disable --shm-size=2g --memory 16g --cpus 8 \
  -v "$(realpath original-repo/embodied):/work/embodied:ro" \
  -v "$LOGDIR:/logdir" -v "$(realpath study):/work/study:ro" \
  localhost/director-tf \
  python3 /work/study/train/train_study.py --logdir /logdir --configs pinpad,debug \
    --task pinpad_three --seed $2 --keep_every 300 --train.steps $3 \
    --tf.platform cpu --tf.precision 32 --env.parallel process
