"""Experiment A: the goal interventions and their per-episode state.

An intervention replaces the manager's goal in the hierarchy's policy carry
{'step', 'skill', 'goal'} between calls of the compiled policy, from Python,
so the agent's code is untouched (see eval_interventions.py for the loop):

  control      the manager's goal, switched every K steps (reference)
  identity     the manager's goal written back through the replacement
               path (harness check: must match control)
  hold         the first goal of the episode, held (switching suppressed)
  lag1, lag2   the goal the manager chose one or two switches earlier
  shuffle      the goal sequence of control episode 0 in random order
  constant     a fixed goal vector from --constant <file.npy> (e.g. the mean
               of logged goals; off the decoder's manifold)
  random       a skill drawn from the uniform prior at every switch and
               decoded to its goal (the goal decoder reads only the skill)
"""

import numpy as np
import tensorflow as tf

# Position in this list salts the per-(intervention, episode) seeds.
NAMES = [
    'control',
    'hold',
    'lag1',
    'lag2',
    'shuffle',
    'constant',
    'random',
    'identity',
]


def seed_index(name):
    return NAMES.index(name)


class Intervention:
    """One episode's goal replacement: its name and what it needs to choose a goal."""

    def __init__(self, name, hierarchy, rng, constant=None, shuffle_source=None):
        self.name = name
        self.hierarchy = hierarchy
        self.rng = rng
        self.constant = constant
        self.shuffle_source = shuffle_source  # list of goal arrays from a control episode
        self.lag = int(name[3:]) if name.startswith('lag') else 0

    def reset(self):
        self.history = []  # manager goals in this episode, in order
        self.sequence = None  # shuffled sequence for 'shuffle'
        if self.name == 'shuffle':
            self.sequence = list(self.shuffle_source)
            self.rng.shuffle(self.sequence)

    def random_skill(self):
        """The skill code of `random` at a switch: uniform over the codes."""
        skill_shape = self.hierarchy.config.skill_shape
        return self.rng.randint(0, skill_shape[-1], size=skill_shape[:-1])


def decode_skills(hierarchy, skill_codes, features):
    """The goal vectors of a batch of skill codes, through the hierarchy's goal decoder."""
    one_hot = tf.one_hot(np.stack(skill_codes), hierarchy.config.skill_shape[-1], dtype=tf.float32)
    return hierarchy.dec({'skill': one_hot, 'context': features}).mode().numpy()


def replacements(interventions, manager_goals, features, hierarchy):
    """The goal each row's worker gets at a switch: row i of the batch runs under
    interventions[i]. Given the manager's new goals and the features of the states the policy
    saw. The skills that `random` draws are decoded in one batched call."""
    goals = [None] * len(interventions)
    random_skills = {}  # batch row -> skill code still to decode
    for row, intervention in enumerate(interventions):
        intervention.history.append(manager_goals[row])
        switch_index = len(intervention.history) - 1
        name = intervention.name
        if name in ('control', 'identity'):
            goals[row] = manager_goals[row]
        elif name == 'hold':
            goals[row] = intervention.history[0]
        elif intervention.lag:
            goals[row] = intervention.history[max(0, switch_index - intervention.lag)]
        elif name == 'shuffle':
            goals[row] = intervention.sequence[switch_index]
        elif name == 'constant':
            goals[row] = intervention.constant
        elif name == 'random':
            random_skills[row] = intervention.random_skill()
        else:
            raise ValueError(name)
    if random_skills:
        rows = list(random_skills)
        decoded = decode_skills(hierarchy, list(random_skills.values()), features[rows])
        for row, goal in zip(rows, decoded):
            goals[row] = goal
    return np.stack(goals).astype(np.float32)


def inner_envs(batch_env):
    """The innermost env objects behind the BatchEnv and its wrappers, one per batch row.
    Wrappers forward attribute reads, so `hasattr` on a wrapper says nothing
    about where an attribute lives and assignment on a wrapper does not reach
    the env; walk the chain by each object's own `env` entry."""
    innermost = []
    for env in vars(batch_env)['_envs']:
        while 'env' in vars(env):
            env = vars(env)['env']
        innermost.append(env)
    return innermost


def seed_inner(env, seed):
    """Reseed an innermost env's episode generator on the env object itself:
    DMLab draws one Lab seed per reset from `_random`; Pin Pad draws the spawn
    from `random`; dm_control tasks draw the initial state from `task._random`.
    Raises if the env has none of these."""
    attributes = vars(env)
    if '_random' in attributes:
        env._random = np.random.RandomState(seed)
    elif 'random' in attributes:
        env.random = np.random.RandomState(seed)
    elif hasattr(getattr(attributes.get('_env'), 'task', None), '_random'):
        attributes['_env'].task._random = np.random.RandomState(seed)
    else:
        raise ValueError(f'no episode generator found on {type(env).__name__}')
