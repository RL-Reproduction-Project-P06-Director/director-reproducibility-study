# Checks

The checks that the study's additions leave the authors' training untouched, and the checks of a new machine. Sections 1 and 2 run from this directory on a workstation with the `director-tf` image and write to `out/` here (ignored by git), never to the study's runs.

## 1. It runs, and the same seed gives the same run (CPU, minutes)

```sh
./cpu_test.sh seed5-a 5 3000
./cpu_test.sh seed5-b 5 3000
./cpu_test.sh seed7   7 3000
```

Each writes `out/<name>/`. Compare:

```sh
uv run python compare_runs.py out/seed5-a out/seed5-b   # expect: all three identical
uv run python compare_runs.py out/seed5-a out/seed7     # expect: all three DIFFERENT
```

It hashes the contents of `episodes/*.npz` and of the merged goal logs `goal_logs/*.npz` (the replay's file names carry timestamps and random ids and are left out) and compares the `train/*` losses of `metrics.jsonl` to four decimals. Runs use the `pinpad,debug` preset: 100-step episodes, precision 32, process envs.

## 2. The wrapper does not change training (GPU, about 25 minutes per run)

```sh
./gpu_check.sh
```

Three full-size Pin Pad Three runs to 40k steps: `out/gpucheck-a-check` and `out/gpucheck-b-check` through the wrapper with seed 1, `out/gpucheck-orig-check` through the authors' `train.py` unchanged. The image runs with XLA, so two runs with the same seed are seeded in data and initialisation but not bitwise repeatable (`study/wrapper/seeding.py`). Expect: the losses of all three runs within the run-to-run spread, and frames per second (`fps` in each run's `console.log`) within 1%.

## 3. A new machine

Both run inside the container, on a workstation through `study/run_local.sh` and on any other machine from the published image, where they are on the `PATH`:

- `smoke.sh`: does the study run here, and how fast, in about 35 minutes on an RTX 3090. Three steps through the job scripts a real run uses, in one run folder `smoke-<timestamp>`: `perfcheck.sh`, a Pin Pad training run of 100k steps with short episodes, and experiment A (control and hold, 2 episodes) on its kept checkpoint. It ends with `summary.txt` (`smoke_summary.py`): the exit status of each step, the minutes until the GPU was training, the fps at the start and settled, the peak GPU memory, the machine numbers, and whether Walker rendered on the GPU. On a workstation: `RUNS_ROOT=<folder> study/run_local.sh ../../checks/smoke.sh`.
- `perfcheck.sh [out dir]`: what the training loop depends on, in about three minutes: CPU, environment steps per second for the three tasks, a GPU benchmark, disk. `docs/hardware.md` has the workstation's values to compare with.
