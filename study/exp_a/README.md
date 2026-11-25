# Experiment A (RQ1): goal interventions

## What it looks for

How much of a trained agent's return depends on the manager's goals. A frozen checkpoint plays episodes with the goal fed to the worker replaced, and the return under each intervention is compared with control, the manager's own goals. If the worker needs its manager, replacing the goals costs return; if it does not, return holds. Over the kept checkpoints of a run this shows whether the dependence builds up during training; across runs, whether it differs between the sparse long-horizon tasks and the standard task.

The replacement happens in the policy carry between calls of the compiled policy, so the agent's code is untouched.

## What is logged

Training needs nothing beyond the wrapper (`study/wrapper/`): kept checkpoints to evaluate, and the goal logs, from which `constants.py` takes a checkpoint's mean goal vector (over the last 100 training episodes up to its step).

Evaluation writes per intervention `<name>.csv`, one row per episode: return, length, first reward step, mean goal achievement (`cosine_max` between the goal and the feature at the next switch, the worker's own reward form) and number of switches; and the manager's goal sequences as `<name>-goals.npy`, an array (episodes, switches, 1024) whose row `e` is episode `e` (float16: the mixed-precision agent's goals are float16 values, so this is exact; float32 if a goal is not exactly representable).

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
| `random` | a skill drawn from the uniform prior at every switch and decoded to its goal; the goal decoder reads only the skill (`goal_decoder`, `inputs: [skill]`) |

Seeds: episode e of every intervention runs its env with seed `env_seed + e`, so all interventions see the same episode set; the intervention's own draws are seeded by (intervention, e); TensorFlow's seed is set per batch from (intervention, first episode of the batch). Nothing else varies between interventions.

## How it is analysed

Per checkpoint: the relative return of each intervention, its mean return over the mean under control, with the spread over episodes. Per run: relative return against training step for each intervention. Goal achievement separates two readings of a return drop: the worker does not reach the replaced goal, or it reaches it and the goal was not useful.

## One job

Execution: the policy runs as a graph with XLA (the image sets `TF_FUNCTION_JIT_COMPILE_DEFAULT=1`); each output folder records this in `execution.jsonl`. In this mode an episode is repeatable only with the same intervention list in the same order. With that, the same seeds gave the same episodes on two machines with the same GPU model and image; other GPU models may differ.

A job evaluates one kept checkpoint of one run under a set of interventions. The checkpoint's mean goal vector comes from `constants.py` first. Both steps are in `study/jobs/eval_a.sh`:

```sh
study/run_local.sh eval_a.sh <run> <step>            # one checkpoint -> <run>/evalA/<step>/
PARALLEL=3 study/run_local.sh eval_a.sh <run> all    # every kept checkpoint, three at a time
```

The study's evaluation is what the script runs by default: `--interventions control,identity,hold,lag1,lag2,shuffle,constant,random --episodes 30 --batch 30 --env_seed 12345 --seed 0 --constant <out>/constant-goalvec.npy`. Flags given after the step are appended and override. The script is the same on every machine, so the output does not depend on where a run is evaluated.

A Pin Pad job holds about 7.4 GB of GPU memory, so three run at a time on a 24 GB card. Timings and memory for the three tasks: `docs/hardware.md`.

An intervention's two files are written when its last episode has ended; a rerun overwrites them. `shuffle` reads episode 0 of `control-goals.npy`, so control runs first. Fixed-length episodes only (Pin Pad, DMLab, Walker).
