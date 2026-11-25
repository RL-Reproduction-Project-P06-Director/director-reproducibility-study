"""Experiment A: evaluate a frozen checkpoint with the manager's goal replaced.

Loads a study run's checkpoint (same flags as the run, from args.txt),
builds B parallel envs and runs N episodes per intervention, B at a time
with one batched policy call per environment step. The interventions are
defined in interventions.py.

At a switch step the policy is called twice from the same state: once to
obtain the manager's new goals (recorded), once with the per-row replaced
goals and a non-switch step count to obtain the workers' actions.
Non-switch steps run once with the carry goal replaced. All B episodes
switch at the same step: the goal switches every K steps from reset and
episodes have a fixed length on Pin Pad, DMLab and Walker (asserted;
variable-length tasks are not supported).

Seeds: episode e of every intervention runs its env with seed env_seed + e
(the same episode set for every intervention); the intervention's own draws
are seeded by (intervention, e); TensorFlow's global seed (policy sampling)
is set per batch from (intervention, first episode of the batch).

Writes <out>/<intervention>.csv with one row per episode: return, length,
first reward step, mean goal achievement (cosine_max between the goal and
the feature at the next switch), number of switches; and the manager's goal
sequences as <intervention>-goals.npy, an array (episodes, switches, goal
size) whose row e is episode e. Both are written when the intervention's last
episode has ended. Shuffle takes its sequence from episode 0 of
control-goals.npy, so control runs first.

Usage (inside the container):
  python3 /work/study/exp_a/eval_interventions.py /logdir --checkpoint checkpoint-<step>.pkl \
      --interventions control,hold,constant,random --episodes 30 --batch 10 \
      --constant /consts/constant-goalvec.npy --out /out
"""

import argparse
import collections
import csv
import functools
import json
import pathlib

import numpy as np
import tensorflow as tf
from interventions import (
    Intervention,
    inner_envs,
    replacements,
    seed_index,
    seed_inner,
)
from metrics import cosine_max
from wrapper import offline

FIELDS = ['episode', 'ret', 'length', 'first_reward', 'achievement', 'switches']

# The checkpoint as loaded: everything evaluate() needs that does not change
# between interventions. envs are the innermost env objects, one per batch row.
Loaded = collections.namedtuple('Loaded', 'agent env envs hierarchy skill_duration')

# What one batch of episodes produced, one entry per batch row (length: one number,
# the episodes of a batch end together).
BatchResult = collections.namedtuple('BatchResult', 'total length first_reward achievement goals')


class BatchTally:
    """Per-row results of one batch, filled in step by step."""

    def __init__(self, size):
        self.goals = [[] for _ in range(size)]  # the manager's goal at every switch
        self.achievement = [[] for _ in range(size)]
        self.total = np.zeros(size)
        self.length = 0
        self.first_reward = [None] * size  # the step of the first reward
        self.current_goals = None  # the goals the workers follow since the last switch

    def add_reward(self, reward):
        self.total += reward
        self.length += 1
        for row in range(len(self.first_reward)):
            if self.first_reward[row] is None and reward[row] > 0:
                self.first_reward[row] = self.length

    def result(self):
        return BatchResult(self.total, self.length, self.first_reward, self.achievement, self.goals)


def switch_step(loaded, interventions, obs, state, tally):
    """The policy at a switch step; returns (outs, state).

    Called once for the manager's new goals (recorded in tally) and, unless
    this is control, again from the same state with the replaced goals and a
    non-switch step count for the workers' actions."""
    latent, carry, expl_state, action = state
    rows = range(len(interventions))
    # 1) the manager's choice from this state
    manager_outs, manager_state = offline.policy(
        loaded.agent, obs, (latent, carry, expl_state, action), mode='train'
    )
    manager_goals = np.asarray(manager_state[1]['goal'])
    features = np.asarray(manager_state[0]['deter'])

    # achievement of the previous goal: cosine_max between it and the
    # feature at this switch (the worker's own reward definition)
    if tally.current_goals is not None:
        for row in rows:
            achieved = cosine_max(tally.current_goals[row], features[row])
            tally.achievement[row].append(float(achieved))

    worker_goals = replacements(interventions, manager_goals, features, loaded.hierarchy)
    for row in rows:
        tally.goals[row].append(manager_goals[row])

    if interventions[0].name == 'control':
        outs, state = manager_outs, manager_state
    else:
        # 2) the workers' actions with the replaced goals, from the same state
        worker_carry = dict(carry)
        worker_carry['goal'] = worker_goals
        worker_carry['step'] = carry['step'] + 1  # not a multiple of K: no switch
        outs, state = offline.policy(
            loaded.agent, obs, (latent, worker_carry, expl_state, action), mode='train'
        )
        state = offline.numpy_state(state)
        state[1]['step'] = carry['step'] + 1
        state[1]['skill'] = np.asarray(manager_state[1]['skill'])
    tally.current_goals = worker_goals
    return outs, state


def batch_step(loaded, interventions, obs, state, tally):
    """One environment step of the whole batch; returns (obs, state)."""
    if state is None:
        # TFAgent wraps the Agent
        state = offline.numpy_state(loaded.agent.agent.initial_policy_state(obs))
    latent, carry, expl_state, action = state
    carry = {key: np.array(value) for key, value in carry.items()}
    assert (carry['step'] == carry['step'][0]).all(), 'rows out of sync'
    if (carry['step'][0] % loaded.skill_duration) == 0:
        outs, state = switch_step(
            loaded, interventions, obs, (latent, carry, expl_state, action), tally
        )
    else:
        outs, state = offline.policy(
            loaded.agent, obs, (latent, carry, expl_state, action), mode='train'
        )
    state = offline.numpy_state(state)
    obs = loaded.env.step(
        {'action': np.asarray(outs['action']), 'reset': np.zeros(len(interventions), bool)}
    )
    tally.add_reward(np.asarray(obs['reward'], np.float64))
    return obs, state


def run_batch(loaded, interventions):
    """One episode per row, row i under interventions[i], all to their common end.
    Returns the BatchResult."""
    batch_size = len(interventions)
    for intervention in interventions:
        intervention.reset()
    obs = loaded.env.step(
        {
            'action': np.zeros((batch_size,) + loaded.env.act_space['action'].shape, np.float32),
            'reset': np.ones(batch_size, bool),
        }
    )
    state = None
    tally = BatchTally(batch_size)
    while True:
        obs, state = batch_step(loaded, interventions, obs, state, tally)
        last = np.asarray(obs['is_last'])
        if last.any():
            assert last.all(), (
                'episodes of unequal length; batched harness needs fixed-length tasks'
            )
            break
    return tally.result()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('logdir')
    parser.add_argument('--checkpoint', default='checkpoint.pkl')
    parser.add_argument('--interventions', default='control,hold')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--batch', type=int, default=10)
    parser.add_argument('--constant', default=None, help='.npy goal vector for "constant"')
    parser.add_argument('--env_seed', type=int, default=12345)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', required=True)
    return parser.parse_args()


def load(args):
    """Build the run's agent with a batch of envs and load the checkpoint into it."""
    logdir = pathlib.Path(args.logdir)
    agent, env, config = offline.build_agent(logdir, args.env_seed, amount=args.batch)
    step = offline.load_checkpoint(agent, logdir / args.checkpoint)
    print(f'Loaded {args.checkpoint} at step {step}, batch {args.batch}.', flush=True)
    args.execution = offline.execution(config)
    print(f'Execution: {args.execution}', flush=True)
    hierarchy = agent.agent.task_behavior  # TFAgent wraps the Agent
    return Loaded(agent, env, inner_envs(env), hierarchy, config.env_skill_duration)


# The two seeds of the module docstring's "Seeds" paragraph.
def episode_seed(seed, intervention_index, episode):
    return seed + 1 + 1000 * intervention_index + episode


def batch_seed(seed, intervention_index, first_episode):
    return seed * 100003 + 1000 * intervention_index + first_episode


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def run_episodes(name, episodes, loaded, args, make_intervention):
    """One batch: the given episode numbers of intervention name. Returns the BatchResult."""
    intervention_index = seed_index(name)
    # Pad the last batch to full size; padded rows are not recorded.
    padding = [episodes[-1] + 1 + extra for extra in range(args.batch - len(episodes))]
    interventions = []
    for row, episode in enumerate(episodes + padding):
        seed_inner(loaded.envs[row], args.env_seed + episode)
        rng = np.random.RandomState(episode_seed(args.seed, intervention_index, episode))
        interventions.append(make_intervention(rng))
    tf.random.set_seed(batch_seed(args.seed, intervention_index, episodes[0]))
    return run_batch(loaded, interventions)


def compact(goals):
    """Goal array as float16 when that is exact (the mixed-precision agent's
    goals are float16 values), else unchanged; halves the goal files."""
    half = goals.astype(np.float16)
    return half if np.array_equal(half.astype(goals.dtype), goals) else goals


def csv_row(name, episode, row, result):
    """The csv row of an episode (batch row `row` of the result)."""
    first_reward = result.first_reward[row]
    achievement = result.achievement[row]
    fields = dict(
        episode=episode,
        ret=float(result.total[row]),
        length=result.length,
        first_reward=first_reward if first_reward is not None else -1,
        achievement=float(np.mean(achievement)) if achievement else float('nan'),
        switches=len(result.goals[row]),
    )
    print(
        f'{name} ep {episode}: return {fields["ret"]:.1f} length {result.length} '
        f'first {first_reward} ach {fields["achievement"]:.3f}',
        flush=True,
    )
    return fields


def evaluate(name, loaded, args, out, make_intervention):
    """All episodes of one intervention; writes <out>/<name>.csv and <name>-goals.npy."""
    rows, goals = [], []
    for episodes in batches(list(range(args.episodes)), args.batch):
        result = run_episodes(name, episodes, loaded, args, make_intervention)
        for row, episode in enumerate(episodes):
            rows.append(csv_row(name, episode, row, result))
            goals.append(np.stack(result.goals[row]))
    np.save(out / f'{name}-goals.npy', compact(np.stack(goals)))
    with (out / f'{name}.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    returns = np.array([fields['ret'] for fields in rows])
    standard_error = returns.std(ddof=1) / np.sqrt(len(returns))
    print(
        f'== {name}: return {returns.mean():.1f} ± {standard_error:.1f} (n={len(returns)})',
        flush=True,
    )


def record_execution(args, out):
    """Append how this invocation ran to execution.jsonl, one line per invocation."""
    entry = {
        'checkpoint': args.checkpoint,
        'interventions': args.interventions,
        **args.execution,
    }
    with (out / 'execution.jsonl').open('a') as file:
        file.write(json.dumps(entry) + '\n')


def main():
    args = parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    loaded = load(args)
    record_execution(args, out)
    constant = np.load(args.constant).astype(np.float32) if args.constant else None

    # shuffle draws from a control episode's goal sequence, so control runs first.
    names = args.interventions.split(',')
    control_goals_file = out / 'control-goals.npy'
    if 'shuffle' in names and 'control' not in names and not control_goals_file.exists():
        names = ['control'] + names

    for name in names:
        shuffle_source = None
        if name == 'shuffle':
            shuffle_source = list(np.load(control_goals_file)[0])

        make_intervention = functools.partial(
            Intervention,
            name,
            loaded.hierarchy,
            constant=constant,
            shuffle_source=shuffle_source,
        )
        evaluate(name, loaded, args, out, make_intervention)
    loaded.env.close()


if __name__ == '__main__':
    main()
