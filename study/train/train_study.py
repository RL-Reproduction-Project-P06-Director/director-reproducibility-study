"""Study entry point: the original Director trainer, wrapped.

Runs embodied/agents/director/train.py unchanged with the wrapper package
installed first: seeding, kept checkpoint copies and per-step goal logging
(see wrapper/*.py). When the trainer returns, the per-episode goal log files are
merged into one file per kept-checkpoint interval (goal_logs.py). Only --keep_every is the
wrapper's own flag; everything else, --seed and --logdir included, goes to train.py as given.

Usage (inside the container, see jobs/train.sh):
  python3 /work/study/train/train_study.py --logdir /logdir --configs <c> --task <t> \
      [--seed N] [--keep_every N] [any train.py flag]
"""

import argparse
import pathlib
import sys

# The wrapper is imported first: it imports director before anything else does.
from wrapper import checkpoint, goal_logging, seeding  # isort: skip
import goal_logs  # isort: skip
from director import train as director_train  # isort: skip


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--keep_every', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--logdir', required=True)
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    logdir = pathlib.Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)

    seeding.install(args.seed)  # first: the globals, before anything draws
    checkpoint.install(args.keep_every)  # replaces embodied.Checkpoint
    goal_logging.install(logdir)  # replaces embodied.Driver and Counter, patches the policy
    print(f'Study wrapper: seed {args.seed}, keep_every {args.keep_every}')
    director_train.main(['--logdir', args.logdir, '--seed', str(args.seed)] + rest)
    goal_logs.merge(logdir)


if __name__ == '__main__':
    main()
