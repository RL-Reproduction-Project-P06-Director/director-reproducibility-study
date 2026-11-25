#!/bin/bash
# Copy a run folder to a store with rclone. Usage: export.sh <run folder> [level]
# The run arrives as $EXPORT_DEST/<run>/: one folder per run, the same shape as on disk.
# Levels:
#   minimal   the run's record (args.txt, entry.txt, remote.txt, metrics.jsonl, console.log,
#             stderr.log, pipeline.log, gpu_health.csv, status.json, perf.txt, telemetry.jsonl)
#             and evalA/, evalB/ where they exist. train.sh writes the first five and
#             gpu_health.csv; the others exist only where a controller's pipeline ran
#   standard  + the kept checkpoints checkpoint-<step>.pkl (200 MB each)
#   debug     (default) everything except the replay buffers episodes/ and eval_episodes/:
#             also goal_logs/ (tens of GB), the tfevents file and the rolling checkpoint.pkl
# Destination: EXPORT_DEST, an rclone path such as onedrive:folder or gcs:bucket/prefix. The
# remote is defined entirely by environment variables (rclone reads RCLONE_CONFIG_<NAME>_<KEY>),
# so no config file is needed:
#   OneDrive with a token (docs/renku.md):
#     EXPORT_DEST=onedrive:rl-proj-weights  RCLONE_CONFIG_ONEDRIVE_TYPE=onedrive
#     RCLONE_CONFIG_ONEDRIVE_DRIVE_ID=...   RCLONE_CONFIG_ONEDRIVE_DRIVE_TYPE=personal
#     RCLONE_CONFIG_ONEDRIVE_TOKEN='{...json...}'   RCLONE_CONFIG=/tmp/rclone.conf
#   GCS with a service account:
#     EXPORT_DEST=gcs:bucket/prefix
#     RCLONE_CONFIG_GCS_TYPE="google cloud storage"
#     RCLONE_CONFIG_GCS_SERVICE_ACCOUNT_CREDENTIALS='{...json...}'   (the key file's content)
#     RCLONE_CONFIG_GCS_BUCKET_POLICY_ONLY=true
# The script sets no transfer tuning: rclone's defaults apply (4 transfers, 8 checkers), and a
# destination's limits come from the environment with the remote (RCLONE_BWLIMIT,
# RCLONE_TRANSFERS, ...; for OneDrive see docs/renku.md).
# With EXPORT_DEST unset the script says so and exits 0: the run stays where it is.
set -eo pipefail
RUN=${1%/}; LEVEL=${2:-debug}
if [ -z "$EXPORT_DEST" ]; then
  echo "export: EXPORT_DEST unset; nothing pushed. The run stays in $RUN."
  exit 0
fi
DESTINATION=$EXPORT_DEST/$(basename "$RUN")
COPY="rclone copy --stats 60s --stats-one-line --stats-log-level NOTICE"
MINIMAL="--include /args.txt --include /entry.txt --include /remote.txt --include /metrics.jsonl
  --include /console.log --include /stderr.log --include /pipeline.log --include /gpu_health.csv
  --include /status.json --include /perf.txt --include /telemetry.jsonl
  --include /evalA/** --include /evalB/**"
case "$LEVEL" in
  minimal)  $COPY "$RUN" "$DESTINATION" $MINIMAL ;;
  standard) $COPY "$RUN" "$DESTINATION" $MINIMAL --include '/checkpoint-*.pkl' ;;
  debug)    $COPY "$RUN" "$DESTINATION" --exclude '/episodes/**' --exclude '/eval_episodes/**' ;;
  *) echo "export: no level '$LEVEL' (minimal, standard, debug)"; exit 2 ;;
esac
echo "export: $LEVEL of $(basename "$RUN") -> $DESTINATION done $(date -u +%FT%TZ)"
