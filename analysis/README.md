# Analysis

The analysis itself is not part of this repository. This page says which files of a run each research question needs, where they are, and how to open them.

## Where the runs are

Every run is one folder, `<name>-<timestamp>/` (root README, "Run folder"). Set `RUNS_ROOT` to the folder that holds them. A run folder can be copied partly: take only the files a question needs.

## Which files for which question

| Question | Files of each run | Size |
|---|---|---|
| Training curves; B1, sensitivity to K | `metrics.jsonl`, `args.txt` | MB |
| RQ1, experiment A: return under each intervention | `evalA/<step>/<intervention>.csv` | KB per checkpoint |
| RQ1, which goal an episode held or followed | `evalA/<step>/<intervention>-goals.npy` | about 60 MB per checkpoint |
| B2, goal distances over training | `evalB/goals.csv` | MB |
| B2, positions in DMLab | `evalB/rollouts.csv`, `evalB/rollouts-intervals.csv`; per step `evalB/rollouts/<step>/ep*.npz` | MB; episodes hundreds of MB |
| The manager's goals during training | `goal_logs/<step>.npz` | 13 GB per Pin Pad run, 25 GB for Walker and DMLab |
| Replaying an episode from a checkpoint | `checkpoint-<step>.pkl`, `args.txt` (needs the image and a GPU) | 200 MB each |

Experiment A runs are compared within one checkpoint by episode: episode `e` of every intervention has the same environment seed.

## Opening them

Host-side Python is declared in `pyproject.toml`; `uv sync --group analysis` adds pandas, matplotlib and JupyterLab.

```python
import json, numpy as np, pandas as pd

run = f'{RUNS_ROOT}/pinpad-three-k8-s1-20261119-120429'

# training curves: one JSON object per log point
metrics = pd.DataFrame(json.loads(line) for line in open(f'{run}/metrics.jsonl'))

# experiment A: one row per episode (episode, ret, length, first_reward, achievement, switches)
hold = pd.read_csv(f'{run}/evalA/3310000/hold.csv')
goals = np.load(f'{run}/evalA/3310000/hold-goals.npy')   # (episodes, switches, 1024)

# experiment B: one row per training episode
goal_distances = pd.read_csv(f'{run}/evalB/goals.csv')
```

The goal logs have their own reader, `study/goal_logs.py`: `index(run)` lists the logged training episodes, `load(refs, keys)` returns one dict per episode with the arrays named in its docstring.

```python
import sys; sys.path.insert(0, 'study')
import goal_logs

episodes = goal_logs.index(run)                         # one entry per training episode, with its step
last = goal_logs.load(episodes[-10:], ('goal', 'switch'))
```
