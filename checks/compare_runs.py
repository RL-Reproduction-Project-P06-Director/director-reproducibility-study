"""Compare two runs of cpu_test.sh (or any two study runs) for the seeding
check: the sets of episode contents, the sets of goal-log contents and the
training losses must be identical for the same seed and differ otherwise.
The replay's file names carry timestamps and random ids, so contents are hashed.

Usage: uv run python compare_runs.py <run-a> <run-b>   (from this directory)
Prints one line per category and exits 0 if all three are identical.
"""

import hashlib
import json
import pathlib
import sys

import numpy as np


def content_hashes(directory):
    """One hash per .npz file of the directory, over its arrays; sorted, so two directories
    with the same contents under different file names compare equal."""
    hashes = []
    for path in sorted(directory.glob('*.npz')):
        data = np.load(path)
        digest = hashlib.sha256()
        for key in sorted(data.files):
            digest.update(key.encode())
            digest.update(np.ascontiguousarray(data[key]).tobytes())
        hashes.append(digest.hexdigest())
    return sorted(hashes)


def losses(path):
    """The train/* values of metrics.jsonl by step, as strings of four decimals (so that
    nan equals nan)."""
    by_step = {}
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            train = {key: f'{value:.4f}' for key, value in row.items() if key.startswith('train/')}
            if train:
                by_step[row['step']] = train
    return by_step


def verdict(equal):
    return 'identical' if equal else 'DIFFERENT'


def main(run_a, run_b):
    all_equal = True
    for folder in ('episodes', 'goal_logs'):
        hashes_a, hashes_b = content_hashes(run_a / folder), content_hashes(run_b / folder)
        equal = hashes_a == hashes_b
        all_equal &= equal
        print(f'{folder}: {len(hashes_a)} vs {len(hashes_b)} files, {verdict(equal)}')
    losses_a, losses_b = losses(run_a / 'metrics.jsonl'), losses(run_b / 'metrics.jsonl')
    equal = losses_a == losses_b
    all_equal &= equal
    print(
        f'losses (train/*, 4 decimals) at {len(losses_a)} vs {len(losses_b)} steps: '
        f'{verdict(equal)}'
    )
    sys.exit(0 if all_equal else 1)


if __name__ == '__main__':
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
