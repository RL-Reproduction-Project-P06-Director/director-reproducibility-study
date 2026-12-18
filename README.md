# Director reproducibility study

Code for a reproducibility study of Hafner et al. 2022, "Deep Hierarchical Planning from Pixels" (Director, https://arxiv.org/abs/2206.04114). The authors' TensorFlow code runs unchanged inside a container. Everything the study adds wraps it from the outside, so the study's code is the difference between this repository and `original-repo/`.

## The study

In Director a manager chooses a goal every K steps and a worker follows it. The study asks two research questions. Each has one experiment.

- **RQ1, experiment A.** How much of a trained agent's return depends on the manager's goals. On frozen checkpoints the goal fed to the worker is replaced (held, lagged, shuffled, constant, random), and the return is compared with the return under the manager's own goals. `study/exp_a/`.
- **RQ2, experiment B.** B1: how sensitive Director is to the goal duration K. Pin Pad Three is trained with K = 4, 8 and 16. B2: whether the distance between chosen goals grows over training, from the goal logs and from rollouts with positions. The code of B2 is in `study/exp_b/`. The analysis here does not use its output.

The tasks, in the paper's categories: Pin Pad Three is a sparse reward benchmark, DMLab Goals Small and Walker Walk are standard benchmarks. The runs with the paper's K = 8 are also compared with the paper's curves for these tasks (`plotting/paper/`).

## The runs

Eleven training runs. A run is named `<task>-k<K>-s<seed>`, and the analysis reads task, K and seed from that name.

| Task | Name | Configs and task of `train.sh` | K | Seeds | `--keep_every` | `--train.steps` |
|---|---|---|---|---|---|---|
| Pin Pad Three | `pinpad-three` | `pinpad pinpad_three` | 8 | 0, 1, 2 | 100000 | 6e6 |
| Pin Pad Three | `pinpad-three` | `pinpad pinpad_three` | 4 and 16 | 0, 1 | 100000 | 6e6 |
| DMLab Goals Small | `dmlab-goals` | `dmlab dmlab_contributed/dmlab30/explore_goal_locations_small` | 8 | 0, 1 | 250000 | 12e6 |
| Walker Walk | `walker-walk` | `dmc_vision dmc_walker_walk` | 8 | 0, 1 | 250000 | 12e6 |

K = 8 is the authors' default. Another K is set with `--env_skill_duration K --train_skill_duration K`. Walker Walk seed 1 stopped early: its last kept checkpoint is at 8.5M of 12M steps.

## Two Pythons

Everything that touches the agent runs in the container (`containers/`: Python 3.8, TF 2.9). `pyproject.toml` covers the scripts that run on the host, with `uv run python ...` at the repository root: `compare_runs.py` in `checks/`, `plotting/paper_curves.py` and, with `uv run --group analysis`, the analysis. Three of the study's scripts need only numpy and run in either Python: `constants.py` in `study/exp_a/`, `goal_log_metrics.py` and `rollout_metrics.py` in `study/exp_b/`.

## Layout

| Path | What |
|---|---|
| `original-repo/` | The authors' code, git submodule at `a6a649e`. Read-only. |
| `containers/` | Two images. `director-tf` is the authors' pinned TF 2.9 environment with DeepMind Lab, into which a workstation mounts the code. `director-study` is the same plus the code, for machines that have nothing but the image. |
| `study/wrapper/` | What the study adds to the authors' trainer, installed before it imports: `seeding.py` (every random source seeded from `--seed`), `checkpoint.py` (a copy of the checkpoint every `--keep_every` steps), `goal_logging.py` (skill, goal and feature at every step of every training episode). `offline.py` rebuilds a trained agent from a run folder for the evaluations. |
| `study/train/` | `train_study.py`, the entry point: installs the wrapper and runs the original trainer. |
| `study/exp_a/` | Experiment A: goal replacements on a frozen checkpoint. Also the start-cell job on Pin Pad Three. |
| `study/exp_b/` | Experiment B: goal distances from the training goal logs, and DMLab rollouts with positions. |
| `study/jobs/` | The jobs, as they run inside the container on any machine: `train.sh`, `eval_a.sh`, `eval_b.sh`, `start_cell.sh`, `same_maze_shuffle.sh`, `export.sh` (copy a run folder to a store), `train_and_export.sh`. |
| `study/run_local.sh` | Starts a job in the local container with this checkout's code mounted. |
| `checks/` | The checks that the wrapper leaves training untouched, and the checks of a new machine. |
| `docs/` | `hardware.md` (what the jobs need), `runbook.md` (operating a machine), `renku.md` (a training job on renkulab.io). |
| `plotting/` | The paper's learning curves, read from its figures, to compare runs against. |
| `analysis/` | From the run folders to the tables and figures of the report. |
| `results/` | Where the analysis writes its tables and figures. Not tracked. |
| `runs/` | Where the analysis reads the run folders. Not tracked. |

Inside the container the authors' package is at `/work/embodied`, `study/` at `/work/study` and `checks/` at `/work/checks`: mounted from the checkout by `study/run_local.sh`, or copied into the published image.

## Run folder

Every training run is one folder, `<name>-<timestamp>/`, and holds everything of that run. Training writes it into the folder that `RUNS_ROOT` names. The analysis reads the run folders from `runs/` at the repository root. So `RUNS_ROOT` is that folder, or `runs` is a link to the folder that holds the runs.

```
<run>/                 the run's record and checkpoints (listed in the header of study/jobs/train.sh)
<run>/goal_logs/       <step>.npz: the training episodes of one kept-checkpoint interval
<run>/evalA/<step>/    experiment A on that checkpoint
<run>/evalB/           goals.csv, and for DMLab also rollouts.csv, rollouts-intervals.csv, rollouts/<step>/
<run>/first_goal/<step>/  Pin Pad Three: on that checkpoint, the first goal from every start cell of the map
<run>/shuffle_same_maze/<step>/  DMLab Goals Small: on that checkpoint, shuffle with goals from the same maze
```

Training writes the first two lines. The goal logs are written one file per training episode and merged when training ends, with nothing dropped (`study/goal_logs.py`, which is also their reader). The authors' replay buffers, `episodes/` and `eval_episodes/`, are in the folder too. `export.sh` leaves them out, so they stay on the training machine. Evaluation is a separate step on the finished folder and is the same for every run, wherever it was trained.

## Usage

On a workstation with one NVIDIA GPU and rootless podman (`docs/runbook.md` covers the machine setup, `docs/hardware.md` what the jobs need):

1. Get the image. Either build it with `containers/build.sh` (long: it compiles DeepMind Lab), or pull the published one and name it: `IMAGE=docker.io/<user>/director-study:<tag>`. To package the code into an image for a machine without a checkout, `containers/build_study.sh` builds `director-study` from the first one (`containers/README.md`).
2. Name the folder for the runs: `export RUNS_ROOT=<folder>`.
3. Check: `checks/` verifies that the pipeline runs and that the wrapper leaves training untouched.
4. Train: `study/run_local.sh train.sh <name> <configs> <task> [flags]` runs the authors' trainer through the wrapper and writes `$RUNS_ROOT/<name>-<timestamp>/`. `--seed` seeds every random source, `--keep_every` keeps a copy of the checkpoint at that step interval, `--train.steps` sets the run length. Two of the study's runs:

   ```sh
   study/run_local.sh train.sh pinpad-three-k8-s1 pinpad pinpad_three --seed 1 --keep_every 100000 --train.steps 6e6
   study/run_local.sh train.sh pinpad-three-k16-s0 pinpad pinpad_three --seed 0 --keep_every 100000 --train.steps 6e6 --env_skill_duration 16 --train_skill_duration 16
   ```

5. Evaluate, with `<run>` the name of the run folder. `PARALLEL=3 study/run_local.sh eval_a.sh <run> all` runs experiment A on every kept checkpoint (`study/exp_a/README.md`). `study/run_local.sh eval_b.sh <run>` runs experiment B on the goal logs, and on DMLab rollouts when steps are given (`study/exp_b/README.md`). Both write into the run folder. Two further jobs ran on kept checkpoints after experiment A (`study/exp_a/README.md`): `study/run_local.sh start_cell.sh <run> <step>` on six checkpoints of each Pin Pad Three run, and `study/run_local.sh same_maze_shuffle.sh <run> <step> <env seed>` on the 17 checkpoints of the last third of each DMLab Goals Small run.
6. Analyse: three commands build every table and figure of the report from the run folders (`analysis/README.md`).

   ```sh
   uv run --group analysis python analysis/tables.py
   uv run --group analysis python analysis/figures.py
   uv run --group analysis python analysis/printed.py
   ```

Without a workstation: `docs/renku.md` describes the setup for running the same `train.sh` as a job on renkulab.io from the published image. It was not run to the end there.
