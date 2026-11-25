#!/bin/sh
# Log GPU health once a minute to <logdir>/gpu_health.csv until killed.
# Usage: ./gpu_health.sh <logdir> [interval_seconds]
LOGDIR=$1; INTERVAL=${2:-60}
OUT="$LOGDIR/gpu_health.csv"
echo "timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used,pstate" > "$OUT"
while true; do
  nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used,pstate \
    --format=csv,noheader >> "$OUT" 2>&1 || echo "$(date -Iseconds),QUERY_FAILED" >> "$OUT"
  sleep "$INTERVAL"
done
