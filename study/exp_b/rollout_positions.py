"""B2 rollouts: frozen checkpoints in fresh DMLab mazes with positions recorded.

For each checkpoint and episode writes <out>/<step>/ep<NNN>.npz with per step:
  feat (T, 1024) float16   the agent's deterministic state (the goal space)
  pos (T, 3), rot (T, 3)   DEBUG.POS.TRANS / DEBUG.POS.ROT at the time of observation t,
                           i.e. aligned with feat[t], before action t
  reward (T,), switch (T,) bool, skill (T, 8) uint8, action (T,)
  goal (S, 1024) float16   the goal at each switch
  layout (str)             DEBUG.MAZE.LAYOUT of this episode (the maze changes every episode)
The agent sees only the image; the debug observations are read from Python. Env seeds
12345+episode, as in Experiment A.

Usage (inside the container, GPU; graph + XLA like every evaluation):
  python3 /work/study/exp_b/rollout_positions.py /logdir --steps 760000,1510000 \
      --episodes 10 --out /out
"""

import argparse
import collections
import pathlib
import sys

import deepmind_lab
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'exp_a'))
from interventions import inner_envs, seed_inner  # noqa: E402
from wrapper import offline  # noqa: E402

DEBUG_OBS = ['DEBUG.POS.TRANS', 'DEBUG.POS.ROT', 'DEBUG.MAZE.LAYOUT']


def patch_lab():
    """Make every Lab the wrapper constructs also serve the debug observations. They have to
    be requested when the Lab is first built: closing it and constructing a second Lab in
    the same process segfaults at the first reset."""
    original_lab = deepmind_lab.Lab

    def lab_with_debug_observations(level, observations, **kwargs):
        return original_lab(level=level, observations=list(observations) + DEBUG_OBS, **kwargs)

    deepmind_lab.Lab = lab_with_debug_observations


# The rollout setup as loaded: the agent, its env, the DMLab env object that
# owns the Lab (`_env`), and the skill duration K.
Loaded = collections.namedtuple('Loaded', 'agent env lab skill_duration')

# One episode's per-step records as saved, and its return.
Episode = collections.namedtuple(
    'Episode', 'features positions rotations rewards switches skills actions goals total'
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('logdir')
    parser.add_argument('--steps', required=True, help='comma-separated checkpoint steps')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--env_seed', type=int, default=12345)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', required=True)
    return parser.parse_args()


def load(args):
    """Patch Lab for the debug observations, then build the run's agent and env."""
    logdir = pathlib.Path(args.logdir)
    patch_lab()
    agent, env, config = offline.build_agent(logdir, args.env_seed)
    return Loaded(agent, env, inner_envs(env)[0], config.env_skill_duration)


def pose(observations):
    """(position, rotation) from a Lab observation dict."""
    return observations['DEBUG.POS.TRANS'], observations['DEBUG.POS.ROT']


def rollout_episode(loaded, obs, position, rotation):
    """Run the policy from the reset observation obs (taken at the given pose)
    to the end of the episode; returns its Episode."""
    features, positions, rotations, rewards = [], [], [], []
    switches, skills, actions, goals = [], [], [], []
    total = 0.0
    state = None
    while True:
        if state is None:
            state = loaded.agent.agent.initial_policy_state(obs)
        latent, carry, expl_state, action = state
        is_switch = (int(np.asarray(carry['step'])[0]) % loaded.skill_duration) == 0
        outs, state = loaded.agent.policy(obs, (latent, carry, expl_state, action), mode='train')
        state = offline.numpy_state(state)
        features.append(np.asarray(state[0]['deter'])[0].astype(np.float16))
        positions.append(position)
        rotations.append(rotation)
        switches.append(is_switch)
        skills.append(np.asarray(state[1]['skill'])[0].argmax(-1).astype(np.uint8))
        if is_switch:
            goals.append(np.asarray(state[1]['goal'])[0].astype(np.float16))
        chosen = np.asarray(outs['action'])
        actions.append(int(chosen[0].argmax()))  # one-hot
        obs = loaded.env.step({'action': chosen, 'reset': np.zeros(1, bool)})
        if loaded.lab._env.is_running():
            position, rotation = pose(loaded.lab._env.observations())
        reward = float(obs['reward'][0])
        rewards.append(reward)
        total += reward
        if obs['is_last'][0]:
            break
    return Episode(features, positions, rotations, rewards, switches, skills, actions, goals, total)


def save_episode(path, episode, step, episode_number, layout):
    np.savez_compressed(
        path,
        feat=np.stack(episode.features),
        pos=np.stack(episode.positions).astype(np.float32),
        rot=np.stack(episode.rotations).astype(np.float32),
        reward=np.array(episode.rewards, np.float32),
        switch=np.array(episode.switches, bool),
        skill=np.stack(episode.skills),
        action=np.array(episode.actions, np.int16),
        goal=np.stack(episode.goals),
        step=np.int64(step),
        episode=np.int64(episode_number),
        layout=np.array(layout),
    )


def print_summary(step, episode_number, episode):
    moved = np.linalg.norm(np.diff(np.stack(episode.positions)[:, :2], axis=0), axis=1)
    print(
        f'step {step} ep {episode_number}: return {episode.total:.0f} '
        f'length {len(episode.rewards)} switches {len(episode.goals)} '
        f'moved {moved.sum():.0f} units, max step {moved.max():.1f}',
        flush=True,
    )


def run_episode(loaded, args, step, episode_number, path):
    """Seed and reset the env for this episode, roll it out and save it to path."""
    seed_inner(loaded.lab, args.env_seed + episode_number)
    tf.random.set_seed(args.seed * 100003 + episode_number)
    obs = loaded.env.step(
        {
            'action': np.zeros((1,) + loaded.env.act_space['action'].shape, np.float32),
            'reset': np.ones(1, bool),
        }
    )
    observations = loaded.lab._env.observations()
    layout = observations['DEBUG.MAZE.LAYOUT']
    episode = rollout_episode(loaded, obs, *pose(observations))
    save_episode(path, episode, step, episode_number, layout)
    print_summary(step, episode_number, episode)


def main():
    args = parse_args()
    logdir, out = pathlib.Path(args.logdir), pathlib.Path(args.out)
    loaded = load(args)

    for step in [int(text) for text in args.steps.split(',')]:
        checkpoint_step = offline.load_checkpoint(loaded.agent, logdir / f'checkpoint-{step}.pkl')
        print(f'Loaded checkpoint-{step}.pkl (step {checkpoint_step}).', flush=True)
        step_dir = out / str(step)
        step_dir.mkdir(parents=True, exist_ok=True)
        for episode_number in range(args.episodes):
            path = step_dir / f'ep{episode_number:03d}.npz'
            run_episode(loaded, args, step, episode_number, path)
    loaded.env.close()


if __name__ == '__main__':
    main()
