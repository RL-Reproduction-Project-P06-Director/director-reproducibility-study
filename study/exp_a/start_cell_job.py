"""Where the agent is, on Pin Pad: two measurements on one kept checkpoint.

Runs inside the study container (Python 3.8), through the evaluator's own code
(eval_interventions.py, imported, not modified), in the evaluations' mode (graph + XLA).
It writes two files, under 2 MB per checkpoint:

  control_cells.npz  control on the sweep's episodes (env seeds --env_seed + 0..29), run first in
                     the job, so these are the recorded control episodes of --reference (the
                     returns are compared). The recorded goal files of those episodes say which
                     goal the manager gave at every switch; this adds where the agent was.
      cell     (T, 30, 2) int8   the agent's cell (x, y) seen at step t, before its action
      reward   (T, 30)           the reward of step t
      returns  (30,)
  hold_map.npz       hold from every cell of the map: --repeats episodes per cell, with env
                     seeds from --env_seed + --offset on, chosen so that the episode starts there.
      start       (E, 2) int8    the cell the episode was meant to start in
      env_seed    (E,)
      returns     (E,)
      first_goal  (E, 1024) float16   the manager's first goal, which hold keeps
      cell        (T, E, 2) int8      as above

Usage (in the container, with <run> the run folder):
  python3 /work/study/exp_a/start_cell_job.py <run> --checkpoint checkpoint-<step>.pkl \
      --reference <run>/evalA/<step> --out <run>/first_goal/<step>
"""

import argparse
import csv
import functools
import itertools
import pathlib
import sys

import numpy as np

sys.path.insert(0, '/work/study/exp_a')
import eval_interventions as ev  # noqa: E402

BATCH = 30


class Cells:
    """Wraps the evaluator's batch step to keep every env's agent cell and reward per step."""

    def __init__(self, envs):
        self.envs, self.batch_step = envs, ev.batch_step
        ev.batch_step = self.wrapped
        self.cell, self.reward = [], []

    def wrapped(self, loaded, interventions, obs, state, tally):
        self.cell.append([e.player for e in self.envs])
        obs, state = self.batch_step(loaded, interventions, obs, state, tally)
        self.reward.append(np.asarray(obs['reward'], np.float32))
        return obs, state

    def take(self):
        """(cell (T, B, 2), reward (T, B)) of the batch just run."""
        out = np.array(self.cell, np.int8), np.stack(self.reward)
        self.cell, self.reward = [], []
        return out


def seeds_per_cell(cells, first_seed, repeats):
    """For every cell `repeats` env seeds whose episode starts there: the env draws the start
    cell as spawns[RandomState(seed).randint(len(spawns))] (embodied/envs/pinpad.py)."""
    found = {cell: [] for cell in cells}
    for seed in itertools.count(first_seed):
        cell = cells[np.random.RandomState(seed).randint(len(cells))]
        if len(found[cell]) < repeats:
            found[cell].append(seed)
            if all(len(v) == repeats for v in found.values()):
                return [(cell, seeds[r]) for r in range(repeats) for cell, seeds in found.items()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('logdir')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--reference', required=True, help='the evaluation folder of this checkpoint')
    p.add_argument('--out', required=True)
    p.add_argument('--repeats', type=int, default=2, help='hold episodes per start cell')
    p.add_argument('--offset', type=int, default=100000, help='first env seed of the hold map')
    p.add_argument('--platform', default='gpu')
    p.add_argument('--env_seed', type=int, default=12345)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    a.batch, a.mode = BATCH, 'sample'
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    loaded = ev.load(a)
    cells = Cells(loaded.envs)

    def run(name, episodes):
        make = functools.partial(ev.Intervention, name, loaded.hierarchy)
        total, _, _, _, goals = ev.run_episodes(name, episodes, loaded, a, make)
        return (np.asarray(total), goals) + cells.take()

    returns, _, cell, reward = run('control', list(range(BATCH)))
    with (pathlib.Path(a.reference) / 'control.csv').open() as f:
        recorded = {int(r['episode']): float(r['ret']) for r in csv.DictReader(f)}
    same = sum(recorded[e] == returns[e] for e in range(BATCH))
    print(f'control: {same} of {BATCH} returns identical to {a.reference}', flush=True)
    np.savez_compressed(out / 'control_cells.npz', cell=cell, reward=reward, returns=returns)

    plan = seeds_per_cell(loaded.envs[0].spawns, a.env_seed + a.offset, a.repeats)
    kept = {'returns': [], 'first_goal': [], 'cell': []}
    for batch in ev.batches(plan, BATCH):
        returns, goals, cell, _ = run('hold', [seed - a.env_seed for _, seed in batch])
        n = len(batch)  # the evaluator pads the last batch to full size; the padding is dropped
        started = sum(tuple(cell[0, b]) == batch[b][0] for b in range(n))
        print(f'hold: {started} of {n} episodes start in the intended cell', flush=True)
        kept['returns'].append(returns[:n])
        kept['first_goal'].append(np.stack([goals[b][0] for b in range(n)]))
        kept['cell'].append(cell[:, :n])
    np.savez_compressed(
        out / 'hold_map.npz',
        start=np.array([cell for cell, _ in plan], np.int8),
        env_seed=np.array([seed for _, seed in plan]),
        returns=np.concatenate(kept['returns']),
        first_goal=np.concatenate(kept['first_goal']).astype(np.float16),
        cell=np.concatenate(kept['cell'], axis=1),
    )
    loaded.env.close()


if __name__ == '__main__':
    main()
