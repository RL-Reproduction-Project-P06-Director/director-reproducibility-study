"""Rebuild a trained agent outside the trainer, for the evaluations.

A study run is described by its args.txt (configs, task, flags). The agent
is built with the same config, its variables are created by one training
step on zeros (the upstream loader assigns by structure), and a checkpoint
pickle is loaded. The mixed-precision policy is always set here (upstream
sets it only on the gpu platforms): a checkpoint trained with it holds the
optimizers' loss-scale variables, so the rebuilt agent must have them too.
This loads runs trained on a GPU at precision 16, which every study run is.

Execution: the policy runs as a traced graph (tf.jit on), compiled with XLA
when TF_FUNCTION_JIT_COMPILE_DEFAULT=1 (the study image's default). This is
the one mode of every evaluation and rollout. execution() records it with
the results.
"""

import os
import pathlib
import pickle

import numpy as np
import tensorflow as tf

import embodied
from director import agent as agnt


def read_args(logdir):
    """(configs, task, flags) from args.txt, without the wrapper's own flag."""
    lines = (pathlib.Path(logdir) / 'args.txt').read_text().split()
    configs, task, flags = lines[0], lines[1], lines[2:]
    flags = [
        f
        for i, f in enumerate(flags)
        if f != '--keep_every' and (i == 0 or flags[i - 1] != '--keep_every')
    ]
    return configs, task, flags


def build_agent(logdir, env_seed=12345, amount=1):
    """The run's agent with all variables created, and its env."""
    configs, task, flags = read_args(logdir)
    parsed, other = embodied.Flags(configs=['defaults']).parse_known(['--configs', configs] + flags)
    config = embodied.Config(agnt.Agent.configs['defaults'])
    for name in parsed.configs:
        config = config.update(agnt.Agent.configs[name])
    config = embodied.Flags(config).parse(other)
    config = config.update(
        {
            'task': task,
            'tf.platform': 'gpu',
            'tf.precision': 16,
            'tf.jit': True,
            'env.parallel': 'none',
            'env.amount': amount,
            'env.seed': env_seed,
        }
    )
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    env = embodied.envs.load_env(config.task, mode='eval', logdir='/dev/null', **config.env)
    agent = agnt.Agent(env.obs_space, env.act_space, embodied.Counter(), config)
    # Variables are created by a train and a policy step at batch 1. Run them
    # eagerly: traced, they would compile the whole train step (XLA) and leave
    # a policy traced for batch 1 in TFAgent's cache, which the real batch
    # cannot call. The policy is traced at its first real call instead.
    tf.config.run_functions_eagerly(True)
    agent._cache_fns = False
    try:
        init_variables(agent, env.obs_space, env.act_space, config)
    finally:
        tf.config.run_functions_eagerly(False)
        agent._cache_fns = True
        agent._cached_fns = {}
    return agent, env, config


def execution(config):
    """How the policy runs, for the results' provenance."""
    xla = os.environ.get('TF_FUNCTION_JIT_COMPILE_DEFAULT')
    return {
        'mode': 'graph+xla' if xla == '1' else 'graph',
        'tf_jit': bool(config.tf.jit),
        'TF_FUNCTION_JIT_COMPILE_DEFAULT': xla,
        'tensorflow': tf.__version__,
        'platform': config.tf.platform,
    }


def _float32(x):
    return x.astype(np.float32) if isinstance(x, np.ndarray) and x.dtype == np.float64 else x


def policy(agent, obs, state, mode):
    """agent.policy, with float64 numpy inputs cast to float32: the traced
    function accepts only the dtypes of its first call (training's driver
    feeds float32; the evaluations' env returns some float64)."""
    obs = tf.nest.map_structure(_float32, obs)
    state = tf.nest.map_structure(_float32, state) if state is not None else None
    return agent.policy(obs, state, mode=mode)


def load_checkpoint(agent, path):
    """Load a checkpoint pickle into the built agent; returns its step."""
    with pathlib.Path(path).open('rb') as f:
        data = pickle.load(f)
    agent.load(data['agent'])
    return int(data['step'])


def numpy_state(state):
    """The policy state tuple (latent, carry, expl_state, action) with the carry
    dict's values as numpy arrays, so the evaluations can read and replace them."""
    return (
        state[0],
        {key: np.asarray(value) for key, value in state[1].items()},
        state[2],
        state[3],
    )


def init_variables(agent, obs_space, act_space, config):
    """Create every variable of the agent before `agent.load`: one training step and one
    policy step on zero batches. Upstream does it with one training step on real data
    before `checkpoint.load_or_save()` (embodied/run/train.py)."""
    # Variable shapes do not depend on the batch shape; a tiny batch keeps the
    # CPU memory of an offline build small (a full 16x64 step needed >30 GB).
    B, T = 1, 8
    data = {k: np.zeros((B, T) + v.shape, v.dtype) for k, v in obs_space.items()}
    data.update({k: np.zeros((B, T) + v.shape, v.dtype) for k, v in act_space.items()})
    data['is_first'][:, 0] = True
    agent.train(data)
    obs = {k: v[:, 0] for k, v in data.items() if k in obs_space}
    agent.policy(obs)
