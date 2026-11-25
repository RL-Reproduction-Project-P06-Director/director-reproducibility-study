"""Per-step goal logging. The hierarchy's policy also returns the skill, the
decoded goal, the feature and the switch flag (keys log_*, which the replay
drops). The driver writes each training episode that the policy played from
its first step to <logdir>/goal_logs/<step>-<worker>.npz. Not logged:
the random prefill episodes and, per env, the one episode the policy takes
over mid-way. When training ends the files are merged into one per
kept-checkpoint interval (study/goal_logs.py), which is what every reader uses.

Per file: skill index, feature (float16), reward, action and episode flags at
every step; the goal at switch steps.

Alignment: row t holds one policy call's action, skill, goal and feature (of
the state the policy saw), with the reward and flags that action produced.
Row 0 (the reset) is zeros. The switch counter is the original's policy carry,
which is not reset between episodes: switches fall every K steps from the
start of the run, not of the episode.
"""

import pathlib

import numpy as np
import tensorflow as tf

import embodied
from director import hierarchy


def patch_policy():
    orig_policy = hierarchy.Hierarchy.policy

    def policy(self, latent, carry, imag=False):
        outs, new_carry = orig_policy(self, latent, carry, imag)
        if not imag:
            duration = self.config.env_skill_duration
            outs = dict(outs)
            outs['log_switch'] = (carry['step'] % duration) == 0
            outs['log_skill'] = new_carry['skill']
            outs['log_goalvec'] = new_carry['goal']
            outs['log_feat'] = tf.cast(self.feat(latent), tf.float32)
        return outs, new_carry

    hierarchy.Hierarchy.policy = policy


class GoalLogger:
    def __init__(self, directory):
        self.directory = pathlib.Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.step = None  # the trainer's step counter, set by patch_counter

    def __call__(self, episode, worker):
        if 'log_skill' not in episode:
            return  # random prefill agent
        length = len(episode['reward'])
        logged = len(episode['log_skill'])
        if logged != length:
            # The random prefill ends mid-episode and the policy finishes it, so
            # the log_* arrays of that first episode per env are shorter. Skip it.
            print(f'Goal log: skipping partial episode ({logged} of {length} steps logged).')
            return
        # skill_shape is (8, 8): eight categorical variables with eight classes.
        skill = (
            episode['log_skill']
            .reshape(length, -1, episode['log_skill'].shape[-1])
            .argmax(-1)
            .astype(np.uint8)
        )
        switch = episode['log_switch'].astype(bool)
        data = dict(
            skill=skill,
            switch=switch,
            goal=episode['log_goalvec'][switch].astype(np.float16),
            feat=episode['log_feat'].astype(np.float16),
            reward=episode['reward'].astype(np.float32),
            action=episode['action'],
            is_first=episode['is_first'].astype(bool),
            is_last=episode['is_last'].astype(bool),
            is_terminal=episode['is_terminal'].astype(bool),
            step=np.int64(int(self.step)),
            worker=np.int64(worker),
        )
        name = f'{int(self.step):012d}-{worker}.npz'
        np.savez_compressed(self.directory / name, **data)


def patch_driver(goal_logger):
    base = embodied.Driver

    class StudyDriver(base):
        def __init__(self, env, **kwargs):
            super().__init__(env, **kwargs)
            self.on_episode(goal_logger)

    embodied.Driver = StudyDriver


def patch_counter(goal_logger):
    """Hands the trainer's step counter to the logger."""
    base = embodied.Counter

    class StudyCounter(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            goal_logger.step = self

    embodied.Counter = StudyCounter


def install(logdir):
    goal_logger = GoalLogger(pathlib.Path(logdir) / 'goal_logs')
    patch_counter(goal_logger)
    patch_policy()
    patch_driver(goal_logger)
