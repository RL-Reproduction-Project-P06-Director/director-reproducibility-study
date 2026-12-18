# Experiment B (RQ2): goal duration and goal distance

## What it looks for

B1: how sensitive Director is to the goal duration K, the one hyperparameter the paper fixes at 8 and lists as a limitation. B2: whether the manager "learns to choose the most distant goals that the worker is able to achieve", i.e. whether the distance between the state at a goal switch and the chosen goal grows over training.

The analysis in `analysis/` covers B1. It does not use the output of B2's jobs.

## What is logged

B1 needs nothing beyond the training curves: the runs differ only by `--env_skill_duration K --train_skill_duration K` on `train.sh` (`imag_horizon` stays at its default unless passed), and their `metrics.jsonl` are compared. `analysis/tables.py` reads the score of every training episode from it: the mean score per bin of 100,000 steps, the mean over the last third of training, the first episode with a reward and, for each of the levels 100 to 500, the first bin whose mean score reaches it.

B2 uses two sources. The wrapper's goal logs (`study/wrapper/goal_logging.py`) record skill, decoded goal, feature and switch flag per step of every training episode, so goal distances in the agent's own feature space are available from the start of a run. Because a feature-space distance need not mean a distance in the environment, `rollout_positions.py` rolls kept checkpoints out in DMLab with the agent's position and the maze layout read from the Lab's debug observations, alongside feature, goal and skill per step. The agent sees only the image.

## How it is analysed

From the goal logs, `goal_log_metrics.py` computes per training episode, over its switches: the cosine between the goal and the feature at the switch (how far the goal is from the current state), between the goal and the feature at the next switch (how well the worker reached it, also in the worker's `cosine_max` reward form), between successive goals, the same in L2, and how often the skill code repeats. Each against training step is the trend B2 asks about, in goal space.

From the rollouts, `rollout_metrics.py` computes per switch interval the distance the agent covered (straight line and shortest path through the layout), the position of the real state of the episode that best matches the goal and its distance from the switch position, two chance baselines (a random state of the episode, a goal from another episode), and a ridge regressor from feature to position as a check on whether the feature encodes position at all. Its docstring lists the columns.

## Commands

Both steps are in `study/jobs/eval_b.sh`. The output goes to `<run>/evalB/`:

```sh
study/run_local.sh eval_b.sh <run>                         # goal logs -> evalB/goals.csv
study/run_local.sh eval_b.sh <run> <step>,<step>,...       # DMLab: also rollouts and their tables
```

It runs `goal_log_metrics.py` (one row per training episode), and with steps `rollout_positions.py` (kept checkpoints rolled out in DMLab on the GPU, 10 episodes each, 7 s per episode on an RTX 3090) and `rollout_metrics.py` (one row per checkpoint, and one per switch interval).

A rerun overwrites the episode files and tables. Env seeds are `env_seed + episode`, as in experiment A.
