"""Goal-space metrics from a study run's goal logs.

No model needed; runs on the host with numpy. Per logged training episode of
<logdir>/goal_logs/ (study/goal_logs.py) it computes, over the switches of the episode:
  cos_feat      (a) cosine(goal, feature at the switch)         how far the goal is from the state
  cos_next      (b) cosine(goal, feature at the next switch)    how well the worker reached it
  cosmax_next   (b) in the worker's own reward form, cosine_max = dot / max(|g|,|f|)^2
  cos_prev      (c) cosine(goal_t, goal_{t-1})                  how much successive goals differ
  l2_feat, l2_next  the same as (a), (b) in L2 of the 1024-d deterministic state
  repeat_frac   fraction of switches whose 8-tuple skill code equals the previous one
  run_mean      mean length, in switches, of runs of identical skill codes (goal duration / K)
  run_max       length of the longest such run
  distinct      number of distinct skill codes in the episode
  goal_norm, feat_norm  mean norm of the goals and of the features at the switches
  switches, length, score
Writes <out.csv> with one row per episode (step, worker, metrics), sorted by step.

Usage: uv run python study/exp_b/goal_log_metrics.py <logdir> <out.csv> [--workers 6]
"""

import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # study/
import goal_logs  # noqa: E402
from metrics import cosine, cosine_max  # noqa: E402


def episode_metrics(episode):
    """The csv row of one logged training episode."""
    switch_steps = np.flatnonzero(episode['switch'])
    goal = episode['goal'].astype(np.float32)
    feature = episode['feat'].astype(np.float32)[switch_steps]
    skill = episode['skill'][switch_steps]
    switches = len(switch_steps)
    assert len(goal) == switches, (episode['step'], episode['worker'], len(goal), switches)
    same_as_previous = (skill[1:] == skill[:-1]).all(-1)
    # lengths, in switches, of the runs of identical skill codes
    run_starts = np.concatenate([[0], np.flatnonzero(~same_as_previous) + 1, [switches]])
    run_lengths = np.diff(run_starts)
    return dict(
        step=episode['step'],
        worker=episode['worker'],
        length=len(episode['reward']),
        score=float(episode['reward'].sum()),
        switches=switches,
        cos_feat=float(cosine(goal, feature).mean()),
        cos_next=float(cosine(goal[:-1], feature[1:]).mean()),
        cosmax_next=float(cosine_max(goal[:-1], feature[1:]).mean()),
        cos_prev=float(cosine(goal[1:], goal[:-1]).mean()),
        l2_feat=float(np.linalg.norm(goal - feature, axis=-1).mean()),
        l2_next=float(np.linalg.norm(goal[:-1] - feature[1:], axis=-1).mean()),
        goal_norm=float(np.linalg.norm(goal, axis=-1).mean()),
        feat_norm=float(np.linalg.norm(feature, axis=-1).mean()),
        repeat_frac=float(same_as_previous.mean()),
        run_mean=float(run_lengths.mean()),
        run_max=int(run_lengths.max()),
        distinct=int(len(np.unique(skill, axis=0))),
    )


def file_metrics(refs):
    """The rows of the episodes of one merged goal log file."""
    keys = ('switch', 'goal', 'feat', 'skill', 'reward')
    return [episode_metrics(episode) for episode in goal_logs.load(refs, keys)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('logdir')
    parser.add_argument('out')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    refs_by_file = {}
    for ref in goal_logs.index(args.logdir):
        refs_by_file.setdefault(ref.path, []).append(ref)
    with Pool(args.workers) as pool:
        rows_per_file = pool.map(file_metrics, refs_by_file.values(), chunksize=1)
    rows = [row for file_rows in rows_per_file for row in file_rows]
    rows.sort(key=lambda row: (row['step'], row['worker']))
    with open(args.out, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} episodes -> {args.out}')


if __name__ == '__main__':
    main()
