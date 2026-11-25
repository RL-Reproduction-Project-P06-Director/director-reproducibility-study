# Runbook

Operating the study on one machine with rootless podman and one NVIDIA GPU. Runs are GPU-bound, so concurrent training runs on one card do not add throughput.

## Setup

- podman rootless with the overlay storage driver (`~/.config/containers/storage.conf`). Never vfs: it copies the full filesystem per layer and the image build runs out of disk.
- The GPU reaches the container through CDI: `nvidia-ctk cdi generate` once (root); `study/run_local.sh` then passes the device.
- The image: `containers/README.md`.
- Host-side scripts: `uv sync` at the repository root.

## Training runs

```sh
export RUNS_ROOT=<folder for the runs>
nohup study/run_local.sh train.sh <name> <configs> <task> --seed N --keep_every N --train.steps N [flags] > <name>.log 2>&1 &
```

`train.sh` creates the run folder `$RUNS_ROOT/<name>-<timestamp>/`; its header lists what it writes there. `IMAGE=<tag>` selects another image; on a machine with several GPUs `CUDA_VISIBLE_DEVICES=<index>` gives each run its own.

- Queue a run behind a running one: `while kill -0 <pid> 2>/dev/null; do sleep 30; done; study/run_local.sh train.sh ...`, where `<pid>` is the `podman run` of the current run.
- Runs are not resumable. An interrupted run is restarted from scratch under a new name.
- Do not edit the job scripts while a run is active: the shell reads a script as it goes, and the running copy continues at the old byte offset.
- The default `train.steps` is 1e8, so always pass `--train.steps`.

Checking on a run:

```sh
podman ps                                                     # container alive?
grep -o 'fps [0-9.]*' $RUNS_ROOT/<dir>/console.log | tail -1  # throughput
tail -2 $RUNS_ROOT/<dir>/gpu_health.csv                       # temperature, power, clocks
python3 - <<'SNIP'                                            # score trend
import json, collections
rows = [json.loads(l) for l in open('<run folder>/metrics.jsonl')]
b = collections.defaultdict(list)
for x in rows:
    if 'episode/score' in x: b[x['step'] // 100000].append(x['episode/score'])
for k in sorted(b): print(f'{k*100}k: n={len(b[k])} mean={sum(b[k])/len(b[k]):.1f} max={max(b[k])}')
SNIP
```

What to expect:

- The first log point of a fresh run takes minutes with the GPU idle: XLA compiles the report graph. Not a hang.
- Prefill: the driver fills `max(train_fill, 4 x first episode length)` steps (10k on Pin Pad) before training. A short test run must set `--train.steps` above that or it exits before training.
- The loop runs in chunks of `train.eval_every` decisions (30k by default) and checks `train.steps` only between chunks, so a run ends at the first chunk boundary past `train.steps`. Checkpoints are written once after the prefill and then every chunk; kept copies land on the first checkpoint at or after each `--keep_every` mark.
- Steps in `metrics.jsonl` are environment frames (decisions times `env.repeat`, 4 on DMLab), the paper's x-axis. Flags are in decisions.
- DMLab-30 levels are spelled with their path: `--task dmlab_contributed/dmlab30/explore_goal_locations_small`.

## Evaluation

Anything that loads the agent runs in the container on the finished run folder: `study/exp_a/README.md` and `study/exp_b/README.md` have the commands.

## TensorBoard

It is in the image and reads the runs' tfevents live:

```sh
podman run -d --rm --name tb -p 127.0.0.1:6006:6006 -v "$RUNS_ROOT:/logs:ro" \
  localhost/director-tf tensorboard --logdir /logs --bind_all
# http://localhost:6006 ; stop with: podman stop tb
```

Mount a single run to keep the first load short (tfevents reach hundreds of MB). Images: `episode/policy_image_with_goal` (worker view next to the decoded goal), `report/openl_image` (open-loop prediction).
