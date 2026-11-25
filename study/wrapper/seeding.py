"""Seeding. Upstream leaves four random sources without a per-run seed: the
replay samplers (RandomState(0) hardcoded), the random prefill agent's action
spaces, Pin Pad's spawn generator in the env workers, and the TF, numpy and
Python globals. Every seed here derives from (run seed, salt) so the four
sources draw from separate streams. The run seed is the --seed flag, which
jobs/train.sh records in the run's args.txt.

Bounds: XLA and cuDNN are nondeterministic and TF's categorical sampling
under XLA ignores seeds, so GPU runs are seeded in data and initialisation,
not bitwise repeatable.
"""

import itertools
import random

import numpy as np
import tensorflow as tf

import embodied


def derive(seed, salt):
    # One stream per (seed, salt); the modulus keeps the result in int32 range.
    return (seed * 100003 + salt) % (2**31 - 1)


def seed_parent(seed):
    tf.random.set_seed(derive(seed, 0))
    np.random.seed(derive(seed, 1))
    random.seed(derive(seed, 2))
    counter = itertools.count()

    # Replay samplers: upstream uses RandomState(seed=0) in all three.
    for name in ('FixedLength', 'Consecutive', 'Prioritized'):
        cls = getattr(embodied.replay, name)
        orig = cls.__init__

        def init(self, *args, _orig=orig, **kwargs):
            _orig(self, *args, **kwargs)
            self.random = np.random.RandomState(derive(seed, 100 + next(counter)))

        cls.__init__ = init

    # Random prefill agent: its act_space objects come pickled from the env
    # workers with whatever generator state they had; reseed them here.
    orig_random_agent = embodied.RandomAgent.__init__

    def random_agent_init(self, act_space):
        orig_random_agent(self, act_space)
        for _, space in sorted(act_space.items()):
            space._random = np.random.RandomState(derive(seed, 200 + next(counter)))

    embodied.RandomAgent.__init__ = random_agent_init


def make_worker_initializer():
    """Runs inside every env worker process (cloudpickled by value). Pin Pad
    ignores the per-env `seed` that load_single_env receives; route it to the
    env's spawn generator. Other suites already take the seed upstream."""

    def initializer():
        import numpy as np

        import embodied
        from embodied.envs import pinpad

        orig_load = embodied.envs.load_single_env
        orig_pinpad = pinpad.PinPad.__init__
        current = {}

        def pinpad_init(self, *args, **kwargs):
            orig_pinpad(self, *args, **kwargs)
            self.random = np.random.RandomState(current['seed'])

        def load_single_env(task, *args, **kwargs):
            current['seed'] = kwargs['seed']
            return orig_load(task, *args, **kwargs)

        pinpad.PinPad.__init__ = pinpad_init
        embodied.envs.load_single_env = load_single_env

    return initializer


def install(seed):
    """Seed the parent process and register the env-worker initializer."""
    seed_parent(seed)
    embodied.Worker.add_initializer(make_worker_initializer())
