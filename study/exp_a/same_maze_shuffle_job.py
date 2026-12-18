"""Shuffle on DMLab with goals from the same maze.

Runs inside the study container (Python 3.8), through the evaluator's own code
(eval_interventions.py, imported, not modified), in the evaluations' mode (graph + XLA).

The Lab is started with a longer episode, so one episode stays in one maze for several of the
task's usual episode lengths, and the agent gets a new spawn point after every goal it collects.
The arms run on the same mazes, one maze per batch row:

  control  the manager's goals
  same     the goals of this maze's control run, in random order
  other    the goals of the next maze's control run, in random order (with two or more mazes)

The maze of row m is the one of env seed --env_seed + m.

It writes two files:

  rewards.npz   the reward of every step, one array (steps, mazes) per arm
  segments.csv  per arm, maze and usual episode length: the return

Usage (in the container, with <run> the run folder):
  python3 /work/study/exp_a/same_maze_shuffle_job.py <run> --checkpoint checkpoint-<step>.pkl \
      --mazes 1 --lengths 30 --env_seed <seed> --out <run>/shuffle_same_maze/<step>
"""

import argparse
import csv
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, '/work/study/exp_a')
import deepmind_lab  # noqa: E402
import eval_interventions as ev  # noqa: E402

USUAL_SECONDS = 90  # the level's own episode length
SHUFFLE = ev.seed_index('shuffle')
SALT = {'control': ev.seed_index('control'), 'same': SHUFFLE, 'other': SHUFFLE + 10}


def lengthen_lab(seconds):
    """Every Lab built from here on gets this episode length; nothing else is changed."""
    build = deepmind_lab.Lab

    def longer(*args, config, **kwargs):
        config = {**config, 'episodeLengthSeconds': str(seconds)}
        return build(*args, config=config, **kwargs)

    deepmind_lab.Lab = longer


class Rewards:
    """Wraps the evaluator's batch step to keep the reward of every step."""

    def __init__(self):
        self.batch_step = ev.batch_step
        ev.batch_step = self.wrapped
        self.reward = []

    def wrapped(self, loaded, interventions, obs, state, tally):
        obs, state = self.batch_step(loaded, interventions, obs, state, tally)
        self.reward.append(np.asarray(obs['reward'], np.float32))
        return obs, state

    def take(self):
        out = np.stack(self.reward)
        self.reward = []
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('logdir')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--mazes', type=int, default=2)
    p.add_argument('--lengths', type=int, default=10, help='usual episode lengths per maze')
    p.add_argument('--env_seed', type=int, default=12345)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    a.batch = a.mazes
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    lengthen_lab(USUAL_SECONDS * a.lengths)
    loaded = ev.load(a)
    rewards = Rewards()

    def run(arm, sources=None):
        """One long episode per maze under one arm; returns (the manager's goals, rewards)."""
        start = time.time()
        interventions = []
        for maze in range(a.mazes):
            ev.seed_inner(loaded.envs[maze], a.env_seed + maze)
            rng = np.random.RandomState(ev.episode_seed(a.seed, SALT[arm], maze))
            name = 'control' if arm == 'control' else 'shuffle'
            source = sources[maze] if sources else None
            interventions.append(
                ev.Intervention(name, loaded.hierarchy, rng, shuffle_source=source)
            )
        ev.tf.random.set_seed(ev.batch_seed(a.seed, SALT[arm], 0))
        result = ev.run_batch(loaded, interventions)
        reward = rewards.take()
        print(
            f'{arm}: {result.length} steps, returns {reward.sum(0)}, {time.time() - start:.0f} s',
            flush=True,
        )
        return result.goals, reward

    goals, control = run('control')
    _, same = run('same', goals)
    arms = {'control': control, 'same': same}
    if a.mazes > 1:
        _, arms['other'] = run('other', goals[1:] + goals[:1])
    loaded.env.close()

    np.savez_compressed(out / 'rewards.npz', **arms)
    usual = len(control) // a.lengths
    assert usual * a.lengths == len(control), (len(control), a.lengths)
    with (out / 'segments.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['arm', 'maze', 'segment', 'ret'])
        for arm, reward in arms.items():
            per_segment = reward.reshape(a.lengths, usual, a.mazes).sum(1)
            for segment in range(a.lengths):
                for maze in range(a.mazes):
                    writer.writerow([arm, maze, segment, float(per_segment[segment, maze])])
            print(f'{arm}: mean return per usual length {per_segment.mean():.1f}', flush=True)


if __name__ == '__main__':
    main()
