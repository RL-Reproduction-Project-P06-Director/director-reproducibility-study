# Experiment A (RQ1): goal interventions

## What it looks for

How much of a trained agent's return depends on the manager's goals. A frozen checkpoint plays episodes with the goal fed to the worker replaced, and the return under each intervention is compared with control, the manager's own goals. If the worker needs its manager, replacing the goals costs return. If it does not, return holds. Across runs this shows whether the dependence differs between the sparse reward benchmark (Pin Pad Three) and the standard benchmarks (DMLab Goals Small, Walker Walk).

The replacement happens in the policy carry between calls of the compiled policy, so the agent's code is untouched.

## What is logged

Training needs nothing beyond the wrapper (`study/wrapper/`): kept checkpoints to evaluate, and the goal logs, from which `constants.py` takes a checkpoint's mean goal vector (over the last 100 training episodes up to its step).

Evaluation writes per intervention `<name>.csv`, one row per episode: return, length, first reward step, mean goal achievement (`cosine_max` between the goal and the feature at the next switch, the worker's own reward form) and number of switches. It also writes the manager's goal sequences as `<name>-goals.npy`, an array (episodes, switches, 1024) whose row `e` is episode `e`. The array is float16, which is exact because the mixed-precision agent's goals are float16 values, and float32 if a goal is not exactly representable.

## Interventions

`interventions.py` defines them:

| Name | Goal fed to the worker |
|---|---|
| `control` | the manager's goal, switched every K steps |
| `identity` | the manager's goal written back through the replacement path (harness check, must match control) |
| `hold` | the first goal of the episode, held |
| `lag1`, `lag2` | the goal the manager chose one or two switches earlier |
| `shuffle` | the goal sequence of control episode 0, in random order |
| `constant` | a fixed goal vector from `--constant` (e.g. the mean of logged goals, off the decoder's manifold) |
| `random` | a skill drawn from the uniform prior at every switch and decoded to its goal. The goal decoder reads only the skill (`goal_decoder`, `inputs: [skill]`) |

Seeds: episode e of every intervention runs its env with seed `env_seed + e`, so all interventions see the same episode set. The intervention's own draws are seeded by (intervention, e). TensorFlow's seed is set per batch from (intervention, first episode of the batch). Nothing else varies between interventions.

## How it is analysed

The jobs ran on every kept checkpoint of every run. `analysis/tables.py` reads the checkpoints in the last third of a task's steps, for the runs with K = 8.

- Per checkpoint and intervention: the mean return over the 30 episodes.
- Per run and replacement: these means averaged over the checkpoints, divided by the same average under control.
- Per hold episode: its return divided by the mean return of the control episodes of the same checkpoint. On Pin Pad Three also the cosine of the goal it held to the mean direction of the checkpoint's control goals.

On Pin Pad Three, from the start-cell job below: per start cell of the map, whether the first goal of the episodes that start there is mean-aligned, off-mean or one of each.

On DMLab Goals Small, from the same-maze shuffle job below: per run, the mean return per usual episode length under shuffle, averaged over the checkpoints, divided by the same average under control.

Of an intervention's table the analysis reads only the return. Of the goal arrays it reads those of `control` and `hold`. `identity` is not analysed.

## One job

Execution: the policy runs as a graph with XLA (the image sets `TF_FUNCTION_JIT_COMPILE_DEFAULT=1`). Each output folder records this in `execution.jsonl`. In this mode an episode is repeatable only with the same intervention list in the same order. With that, the same seeds gave the same episodes on two machines with the same GPU model and image. Other GPU models may differ.

A job evaluates one kept checkpoint of one run under a set of interventions. The checkpoint's mean goal vector comes from `constants.py` first. Both steps are in `study/jobs/eval_a.sh`:

```sh
study/run_local.sh eval_a.sh <run> <step>            # one checkpoint -> <run>/evalA/<step>/
PARALLEL=3 study/run_local.sh eval_a.sh <run> all    # every kept checkpoint, three at a time
```

The study's evaluation is what the script runs by default: `--interventions control,identity,hold,lag1,lag2,shuffle,constant,random --episodes 30 --batch 30 --env_seed 12345 --seed 0 --constant <out>/constant-goalvec.npy`. Flags given after the step are appended and override. The script is the same on every machine, so the output does not depend on where a run is evaluated.

A Pin Pad job holds about 7.4 GB of GPU memory, so three run at a time on a 24 GB card. Timings and memory for the three tasks: `docs/hardware.md`.

An intervention's two files are written when its last episode has ended. A rerun overwrites them. `shuffle` reads episode 0 of `control-goals.npy`, so control runs first. Fixed-length episodes only (Pin Pad, DMLab, Walker).

## The start-cell job

`start_cell_job.py` runs on one kept checkpoint of a Pin Pad Three run, through the evaluator's own code and in the same mode. It was added after experiment A, to see which first goal the manager gives from each start cell. With `<run>` the name of the run folder and `<step>` a kept checkpoint on which experiment A has run:

```sh
study/run_local.sh start_cell.sh <run> <step>
```

It writes two files into `<run>/first_goal/<step>/`, described in the docstring of `start_cell_job.py`.

- `control_cells.npz`: control on the 30 episodes of experiment A, with the agent's cell at every step. The job prints how many of the 30 returns are identical to those of experiment A.
- `hold_map.npz`: hold from every free cell of the map, two episodes per cell. The env seeds are chosen so that an episode starts in the intended cell, and the job prints how many do.

The study ran it on six checkpoints of each of the seven Pin Pad Three runs: the kept checkpoint nearest to each full million of steps. One job took 6 to 11 minutes on an RTX 3090.

## The same-maze shuffle job

`same_maze_shuffle_job.py` runs on one kept checkpoint of a DMLab Goals Small run, through the evaluator's own code and in the same mode. It was added after experiment A. On DMLab every episode has its own maze. `shuffle` takes its goals from control episode 0, so there the worker gets goals from another maze in 29 of 30 episodes. This job shuffles goals from the maze the agent is in.

It starts the Lab with a longer episode (the Lab's setting `episodeLengthSeconds`). One maze then stays for many of the task's usual episode lengths of 1,350 steps, and the agent gets a new spawn point after every goal it collects. The job runs control, and then shuffle with the goals of that control run in random order. With `<run>` the name of the run folder:

```sh
study/run_local.sh same_maze_shuffle.sh <run> <step> <env seed>
```

It keeps one maze for 30 usual episode lengths and writes two files into `<run>/shuffle_same_maze/<step>/`, described in the docstring of `same_maze_shuffle_job.py`: `rewards.npz` and `segments.csv`.

The study ran it on the 17 kept checkpoints of the last third of training of both DMLab Goals Small runs, with one maze per checkpoint kept for 30 episode lengths. The i-th of these checkpoints, counted from 0 in step order, ran with the env seed 12345 + i, so the checkpoints of a run cover 17 mazes. One job took about 6 minutes on an RTX 3090.
