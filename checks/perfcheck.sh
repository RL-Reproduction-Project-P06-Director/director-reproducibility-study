#!/bin/bash
# Quick check of a machine before a long run, about three minutes. Runs inside the study container.
# Usage: perfcheck.sh [out_dir]   (writes <out_dir>/perf.txt, default $RUNS_ROOT/perfcheck-<time>/; prints it)
# Measures what the training loop depends on, independently of the trainer:
#   host   a 2 s snapshot of the rest of the host before anything here loads it: busy, nice
#          and steal share, physical cores idle / half busy / fully busy (a half-busy core
#          means our thread would share it with a neighbour's), clock now and maximum, our
#          CPU quota, host uptime. Explains a low single-thread number; decides nothing.
#   cpu    model, cores visible, numpy matmul GFLOPS (all visible cores), single-thread
#          speed (perfbench.py single; XLA compilation runs on one core)
#   env    environment steps per second with random actions, one process:
#          Pin Pad Three, DMLab Goals Small (software renderer, the CPU-heavy
#          one), Walker Walk (MuJoCo, EGL). The trainer runs 4 of these.
#   gpu    fp16 matmul TFLOPS through TensorFlow, and that TF sees the GPU
#   disk   1 GB write with fsync, then an uncached read, in $RUNS_ROOT
# Gate: with PERF_MIN_PINPAD_SPS, PERF_MIN_DMLAB_SPS, PERF_MIN_WALKER_SPS,
# PERF_MIN_GPU_TFLOPS or PERF_MIN_DISK_MBS set, a value below its minimum
# makes the result FAIL and the exit status 1. Reference values from the
# study's RTX 3090 workstation are in docs/hardware.md.
set -o pipefail
: "${RUNS_ROOT:?RUNS_ROOT is not set}"; OUT=${1:-$RUNS_ROOT/perfcheck-$(date -u +%Y%m%d-%H%M%S)}; mkdir -p "$OUT"
REPORT=$OUT/perf.txt; : > "$REPORT"
log() { echo "$*" | tee -a "$REPORT"; }
log "perfcheck $(date -u +%FT%TZ) host=$(hostname) $(cat /work/VERSION 2>/dev/null | tr '\n' ' ')"
log "cpu_model=$(lscpu | sed -n 's/^Model name:\s*//p' | head -1)"
log "cpu_visible=$(nproc) ram_gb=$(free -g | awk '/Mem/{print $2}') shm_gb=$(df -BG /dev/shm | awk 'NR==2{print $2}')"
log "gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null | head -1)"
log "disk_free_gb=$(df -BG "$RUNS_ROOT" | awk 'NR==2{print $4}')"
# disk
WRITE_RATE=$( (dd if=/dev/zero of="$OUT/dd.tmp" bs=1M count=1024 conv=fdatasync 2>&1 || true) | tail -1 | grep -o '[0-9.]* [GM]B/s')
READ_RATE=$( (dd if="$OUT/dd.tmp" of=/dev/null bs=1M iflag=direct 2>&1 || true) | tail -1 | grep -o '[0-9.]* [GM]B/s'); rm -f "$OUT/dd.tmp"
to_mbs() { case "$1" in *GB/s) echo "$(echo "$1" | awk '{printf "%.0f", $1*1000}')";; *MB/s) echo "$(echo "$1" | awk '{printf "%.0f", $1}')";; *) echo 0;; esac; }
log "disk_write_mbs=$(to_mbs "$WRITE_RATE") disk_read_mbs=$(to_mbs "$READ_RATE")"
# cpu, env, gpu: one process each (perfbench.py), so a crash in one is reported, not fatal
bench() {  # bench <key> <perfbench.py args...>
  KEY=$1; shift
  LINE=$(python3 /work/checks/perfbench.py "$@" 2>>"$OUT/stderr.log"); STATUS=$?
  [ -n "$LINE" ] || LINE="$KEY=0 error=exit_$STATUS (crash below Python; see stderr.log)"
  log "$LINE"
}
bench host_busy_pct host     # first, before the benches below load the CPU: what the neighbours do
bench cpu_matmul_gflops cpu
bench cpu_single_mops single
bench env_pinpad_sps env pinpad pinpad_three 3000
bench env_dmlab_sps env dmlab dmlab_contributed/dmlab30/explore_goal_locations_small 600 4
bench env_walker_sps env walker dmc_walker_walk 600
bench gpu_fp16_tflops gpu
# gate
val() { sed -n "s/.*$1=\([0-9.]*\).*/\1/p" "$REPORT" | head -1; }
FAIL=""
chk() { [ -n "$2" ] && [ "$(echo "${3:-0} < $2" | bc -l 2>/dev/null || python3 -c "print(int(${3:-0} < $2))")" = 1 ] && FAIL="$FAIL $1=${3:-0}<$2"; }
chk pinpad "$PERF_MIN_PINPAD_SPS" "$(val env_pinpad_sps)"
chk dmlab "$PERF_MIN_DMLAB_SPS" "$(val env_dmlab_sps)"
chk walker "$PERF_MIN_WALKER_SPS" "$(val env_walker_sps)"
chk gpu "$PERF_MIN_GPU_TFLOPS" "$(val gpu_fp16_tflops)"
chk disk "$PERF_MIN_DISK_MBS" "$(val disk_write_mbs)"
if [ -n "$FAIL" ]; then log "RESULT FAIL:$FAIL"; exit 1
elif env | grep -q '^PERF_MIN_[A-Z_]*=.'; then log "RESULT PASS"
else log "RESULT RECORD_ONLY (no PERF_MIN_* thresholds set)"; fi
