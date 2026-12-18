# Analysis

From the run folders to the tables and figures of the report.

## Run it

The run folders lie in `runs/` at the repository root, or `runs` is a link to the folder that holds them. A run folder is described in the root README ("Run folder").

```sh
uv run --group analysis python analysis/tables.py    # runs/ -> results/tables/*.csv
uv run --group analysis python analysis/figures.py   # results/tables/ -> results/figures/*.pdf
uv run --group analysis python analysis/printed.py   # results/tables/ -> results/printed/*.csv
```

Both take a few seconds and need no GPU. Their outputs are not tracked.

## What is here

| File | What it does |
|---|---|
| `tables.py` | Every reported number. One function per table, all fixed parameters at the top. |
| `figures.py` | One function per figure. It reads the tables only. |
| `printed.py` | One function per table as it is printed in the report. It selects columns, turns rows into columns and rounds. It reads the tables only. |

## Which files of a run are read

A run folder can be copied partly. The analysis needs only these files.

| Files of each run | Read for |
|---|---|
| the folder name | task, K and seed |
| `metrics.jsonl` | the training score |
| the names of `checkpoint-<step>.pkl` | the steps trained |
| `evalA/<step>/<intervention>.csv` | the return under control and under each replacement |
| `evalA/<step>/control-goals.npy`, `hold-goals.npy` | which goal a hold episode held |
| `first_goal/<step>/hold_map.npz`, Pin Pad Three only | the first goal from every start cell of the map |
| `shuffle_same_maze/<step>/segments.csv`, DMLab Goals Small only | the return under control and under shuffle with goals from the same maze |

Experiment B's output (`evalB/`) and the goal logs (`goal_logs/`) are not read. `study/goal_logs.py` is the reader of the goal logs.
