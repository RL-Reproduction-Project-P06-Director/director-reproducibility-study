"""A run's goal logs on disk: the merged files, their reader, and the merge.

While a run trains, wrapper/goal_logging.py writes one file per finished training episode,
<logdir>/goal_logs/<step>-<worker>.npz. When training ends, train_study.py merges them
(merge() below) into one file per kept-checkpoint interval:

  <logdir>/goal_logs/<step>.npz    every episode with  previous kept step < episode step <= <step>

where the steps are those of the run's checkpoint-<step>.pkl files (episodes after the last
kept checkpoint go into a file named by the last episode's step). Nothing is dropped. A merged
file holds, with the episodes in the order of their file names (step, then worker):

  per episode    step, worker, length (steps), switches
  per step       skill, switch, feat, reward, action, is_first, is_last, is_terminal,
                 the episodes one after another (sum of length rows)
  per switch     goal, the episodes one after another (sum of switches rows)

Every reader goes through index() and load(), which hand back one dict per episode with the
arrays of the original per-episode file. Python 3.8, numpy only (it runs in the image).

Usage: python3 study/goal_logs.py merge <logdir> [--workers N]
"""

import argparse
import collections
import pathlib
import re
from multiprocessing import Pool

import numpy as np

PER_STEP = ('skill', 'switch', 'feat', 'reward', 'action', 'is_first', 'is_last', 'is_terminal')
EPISODE_FILE = re.compile(r'^(\d{12})-\d+\.npz$')
MERGED_FILE = re.compile(r'^\d{12}\.npz$')

# One episode of a merged file: its step, worker, and where it is.
Ref = collections.namedtuple('Ref', 'step worker path position')


def merged_files(logdir):
    folder = pathlib.Path(logdir) / 'goal_logs'
    return sorted(path for path in folder.glob('*.npz') if MERGED_FILE.match(path.name))


def index(logdir):
    """Every logged episode of the run as a Ref, in step order."""
    refs = []
    for path in merged_files(logdir):
        data = np.load(path)
        for position, (step, worker) in enumerate(zip(data['step'], data['worker'])):
            refs.append(Ref(int(step), int(worker), path, position))
    return refs


def load(refs, keys=PER_STEP + ('goal',)):
    """One dict per Ref, in the order given: the arrays named in `keys` as the per-episode file
    had them, plus step and worker. Each merged file is read once."""
    loaded = [None] * len(refs)
    wanted_by_path = collections.defaultdict(list)
    for index_in_refs, ref in enumerate(refs):
        wanted_by_path[ref.path].append((index_in_refs, ref))
    for path, wanted in wanted_by_path.items():
        data = np.load(path)
        # The episodes lie one after another: episode i ends at the cumulative row count.
        step_end = np.cumsum(data['length'])
        goal_end = np.cumsum(data['switches'])
        arrays = {key: data[key] for key in keys}
        for index_in_refs, ref in wanted:
            position = ref.position
            step_rows = slice(step_end[position] - data['length'][position], step_end[position])
            goal_rows = slice(goal_end[position] - data['switches'][position], goal_end[position])
            episode = {key: arrays[key][goal_rows if key == 'goal' else step_rows] for key in keys}
            episode.update(step=ref.step, worker=ref.worker)
            loaded[index_in_refs] = episode
    return loaded


def write_merged(merged_path, episodes):
    data = {
        'step': np.array([episode['step'] for episode in episodes], np.int64),
        'worker': np.array([episode['worker'] for episode in episodes], np.int64),
        'length': np.array([len(episode['reward']) for episode in episodes], np.int64),
        'switches': np.array([len(episode['goal']) for episode in episodes], np.int64),
    }
    for key in PER_STEP + ('goal',):
        data[key] = np.concatenate([episode[key] for episode in episodes])
    temporary = merged_path.with_suffix('.tmp')
    with temporary.open('wb') as file:
        np.savez_compressed(file, **data)
    temporary.replace(merged_path)


def merge_one_file(job):
    """Merge the episode files of one interval, then remove the episode files."""
    merged_path, paths = job
    episodes = [dict(np.load(path)) for path in paths]
    write_merged(merged_path, episodes)
    for path in paths:
        path.unlink()
    return merged_path.name, len(paths)


def interval_ends(kept_steps, last_episode_step):
    """The step that names each merged file: every kept checkpoint step up to the first one at or
    after the last episode; if no kept step lies there, the last episode's own step."""
    before = [step for step in kept_steps if step < last_episode_step]
    at_or_after = [step for step in kept_steps if step >= last_episode_step]
    return before + [min(at_or_after) if at_or_after else last_episode_step]


def merge(logdir, workers=4):
    """Merge the per-episode files of <logdir>/goal_logs into one file per kept-checkpoint
    interval and remove them. Does nothing when there are no per-episode files."""
    logdir = pathlib.Path(logdir)
    folder = logdir / 'goal_logs'
    paths = sorted(path for path in folder.glob('*.npz') if EPISODE_FILE.match(path.name))
    if not paths:
        print('Goal logs: no per-episode files to merge.')
        return
    episode_steps = [int(EPISODE_FILE.match(path.name).group(1)) for path in paths]
    kept_steps = sorted(
        int(checkpoint.stem.split('-')[1]) for checkpoint in logdir.glob('checkpoint-*.pkl')
    )
    ends = interval_ends(kept_steps, episode_steps[-1])
    paths_by_end = collections.defaultdict(list)
    for step, path in zip(episode_steps, paths):
        first_end_at_or_after = next(end for end in ends if step <= end)
        paths_by_end[first_end_at_or_after].append(path)
    jobs = [
        (folder / f'{end:012d}.npz', interval_paths)
        for end, interval_paths in sorted(paths_by_end.items())
    ]
    with Pool(workers) as pool:
        merged = pool.map(merge_one_file, jobs, chunksize=1)
    episode_count = sum(count for _, count in merged)
    print(f'Goal logs: {episode_count} episodes merged into {len(merged)} files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['merge'])
    parser.add_argument('logdir')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    merge(args.logdir, args.workers)
