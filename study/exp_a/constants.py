"""Experiment A constant for one checkpoint: the mean goal vector over the last training
episodes logged at or before the checkpoint's step.

Input: the run's goal logs (study/goal_logs.py), per training episode `step` and `goal` (one
row per switch). The goal is averaged over every switch of every selected episode.

Writes constant-goalvec.npy (float32) into <out-dir> and prints a one-line summary.

Usage: uv run python study/exp_a/constants.py <logdir> <out-dir> [<max_step>] [--episodes N]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # study/
import goal_logs  # noqa: E402


def select_episodes(logdir, max_step, episodes):
    """The last `episodes` logged episodes with step <= max_step (all steps if None)."""
    refs = [ref for ref in goal_logs.index(logdir) if max_step is None or ref.step <= max_step]
    return refs[-episodes:]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('logdir', help='training run directory holding goal_logs/')
    parser.add_argument('out', help='directory for constant-goalvec.npy')
    parser.add_argument(
        'max_step', nargs='?', type=int, help='last training step to use (default: all)'
    )
    parser.add_argument(
        '--episodes', type=int, default=100, help='number of most recent episodes to use'
    )
    args = parser.parse_args()

    refs = select_episodes(args.logdir, args.max_step, args.episodes)
    goals = np.concatenate(
        [episode['goal'].astype(np.float32) for episode in goal_logs.load(refs, ('goal',))]
    )
    mean_goal = goals.mean(0)
    print(
        f'episodes {len(refs)} steps {refs[0].step} - {refs[-1].step} switches {len(goals)}'
        f' mean goal norm {np.linalg.norm(mean_goal):.2f}'
        f' typical {np.linalg.norm(goals, axis=1).mean():.2f}'
    )
    np.save(os.path.join(args.out, 'constant-goalvec.npy'), mean_goal.astype(np.float32))


if __name__ == '__main__':
    main()
