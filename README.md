# Director reproducibility study

Code for a reproducibility study of Hafner et al. 2022, "Deep Hierarchical Planning from Pixels" (Director, https://arxiv.org/abs/2206.04114). The authors' TensorFlow code runs unchanged inside a container; everything the study adds wraps it from the outside, so the whole of the study's code is the difference between this repository and `original-repo/`.

## The study

The study asks two research questions. Each has one experiment:

- **RQ1, experiment A.** How much of a trained agent's return depends on the manager's goals at evaluation time: the goal fed to the worker is replaced (held, lagged, shuffled, constant, random) on frozen checkpoints. `study/exp_a/`.
- **RQ2, experiment B.** Sensitivity to the goal duration K (B1, a sweep by training flags) and whether the distance between chosen goals grows over training (B2, from the goal logs and from rollouts with positions). `study/exp_b/`.

Tasks: Pin Pad Three and DMLab Goals Small as the sparse long-horizon tasks, Walker Walk as the standard task. Training runs are compared against the paper's curves for these tasks (`plotting/paper/`).

## Two Pythons

Everything that touches the agent runs in the container (`containers/`: Python 3.8, TF 2.9). `pyproject.toml` covers only the host-side scripts, run with `uv run python ...` after `uv sync` at the repository root: `compare_runs.py` in `checks/` and `plotting/paper_curves.py`. Three of the study's scripts need only numpy and run in either Python: `constants.py` in `study/exp_a/`, `goal_log_metrics.py` and `rollout_metrics.py` in `study/exp_b/`. `uv sync --group analysis` adds what `analysis/README.md` uses.

## Layout

| Path | What |
|---|---|
| `original-repo/` | The authors' code, git submodule at `a6a649e`. Read-only. |
| `containers/` | Two images: `director-tf`, the authors' pinned TF 2.9 environment with DeepMind Lab, into which a workstation mounts the code; and `director-study`, the same plus the code, for machines that have nothing but the image. |
| `study/wrapper/` | What the study adds to the authors' trainer, installed before it imports: `seeding.py` (every random source seeded from `--seed`), `checkpoint.py` (a copy of the checkpoint every `--keep_every` steps), `goal_logging.py` (skill, goal and feature at every step of every training episode). `offline.py` rebuilds a trained agent from a run folder for the evaluations. |
| `study/train/` | `train_study.py`, the entry point: installs the wrapper and runs the original trainer. |
| `study/exp_a/` | Experiment A: goal interventions on a frozen checkpoint. |
| `study/exp_b/` | Experiment B: goal distances from the training goal logs, and DMLab rollouts with positions. |
| `study/jobs/` | The jobs, as they run inside the container on any machine: `train.sh`, `eval_a.sh`, `eval_b.sh`, `export.sh` (copy a run folder to a store), `train_and_export.sh`. |
| `study/run_local.sh` | Starts a job in the local container with this checkout's code mounted. |
| `checks/` | The checks that the wrapper leaves training untouched, and the checks of a new machine. |
| `docs/` | `hardware.md` (what the jobs need), `runbook.md` (operating a machine), `renku.md` (a training job on renkulab.io). |
| `plotting/` | The paper's learning curves, read from its figures, to compare runs against. |
| `analysis/` | Which files each research question needs and how to open them. The analysis itself is not in this repository. |

Inside the container the authors' package is at `/work/embodied`, `study/` at `/work/study` and `checks/` at `/work/checks`: mounted from the checkout by `study/run_local.sh`, or copied into the published image.

## Run folder

Every training run is one folder, `<name>-<timestamp>/`, and holds everything of that run. The folders lie outside the repository, in the folder `RUNS_ROOT` names.

```
<run>/                 the run's record and checkpoints (listed in the header of study/jobs/train.sh)
<run>/goal_logs/       <step>.npz: the training episodes of one kept-checkpoint interval
<run>/evalA/<step>/    experiment A on that checkpoint
<run>/evalB/           goals.csv; for DMLab also rollouts.csv, rollouts-intervals.csv, rollouts/<step>/
```

The goal logs are written one file per training episode and merged when training ends, with nothing dropped (`study/goal_logs.py`, which is also their reader). Training writes the first two lines. The authors' replay buffers, `episodes/` and `eval_episodes/`, are in the folder too; `export.sh` leaves them out, so they stay on the training machine. Evaluation is a separate step on the finished folder and is the same for every run, wherever it was trained.

## Usage

On a workstation with one NVIDIA GPU and rootless podman (`docs/runbook.md` covers the machine setup, `docs/hardware.md` what the jobs need):

1. Get the image. Either build it, `containers/build.sh` (long: it compiles DeepMind Lab), or pull the published one and name it: `IMAGE=docker.io/<user>/director-study:<tag>`. To package the code into an image for a machine without a checkout, `containers/build_study.sh` builds `director-study` from the first one (`containers/README.md`).
2. Name the folder for the runs: `export RUNS_ROOT=<folder>`.
3. Check: `checks/` verifies that the pipeline runs and that the wrapper leaves training untouched.
4. Train: `study/run_local.sh train.sh <name> <configs> <task> [flags]` runs the authors' trainer through the wrapper and writes `$RUNS_ROOT/<name>-<timestamp>/`. `--seed` seeds every random source, `--keep_every` keeps a copy of the checkpoint at that step interval, `--train.steps` sets the run length. The K of experiment B1 is `--env_skill_duration K --train_skill_duration K`. The study's runs:

   ```sh
   study/run_local.sh train.sh pinpad-three-k8-s1 pinpad pinpad_three --seed 1 --keep_every 100000 --train.steps 6e6
   study/run_local.sh train.sh walker-walk-k8-s1 dmc_vision dmc_walker_walk --seed 1 --keep_every 250000 --train.steps 12e6
   study/run_local.sh train.sh dmlab-goals-k8-s1 dmlab dmlab_contributed/dmlab30/explore_goal_locations_small --seed 1 --keep_every 250000 --train.steps 12e6
   ```

5. Evaluate, with `<run>` the name of the run folder: `PARALLEL=3 study/run_local.sh eval_a.sh <run> all` runs experiment A on every kept checkpoint (`study/exp_a/README.md`); `study/run_local.sh eval_b.sh <run>` runs experiment B on the goal logs, and on DMLab rollouts when steps are given (`study/exp_b/README.md`). Both write into the run folder.
6. Compare: `plotting/paper/` holds the paper's curves for the three tasks; `analysis/README.md` says which files answer which question.

Without a workstation: `docs/renku.md` runs the same `train.sh` as a job on renkulab.io from the published image.
