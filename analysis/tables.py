"""Computes the results tables from the run folders in runs/.

Usage: python analysis/tables.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[1]
RUNS = REPOSITORY / 'runs'  # one folder per training run
PAPER_CURVES = {
    'pinpad-three': REPOSITORY / 'plotting/paper/paper-fig5-pinpad-three.csv',
    'dmlab-goals': REPOSITORY / 'plotting/paper/paper-a1-dmlab-goals-small.csv',
    'walker-walk': REPOSITORY / 'plotting/paper/paper-a1-walker-walk.csv',
}
TABLES = REPOSITORY / 'results/tables'

# A folder with another part between K and seed is not a run of the study and does not match.
RUN_FOLDER = re.compile(r'(?P<task>[a-z-]+)-k(?P<k>\d+)-s(?P<seed>\d+)-\d{8}-\d{6}')
RUN = ['task', 'k', 'seed']

PINPAD = 'pinpad-three'  # the task that was run with several K
DMLAB = 'dmlab-goals'  # the task whose maze changes with every episode
PAPER_K = 8  # the K of the paper, run on every task
BIN_STEPS = 100_000
THIRDS = 3
FIRST_REWARD_LEVEL = 100
LEVELS = [100, 200, 300, 400, 500]
INTERVENTIONS = ['control', 'lag1', 'lag2', 'shuffle', 'constant', 'hold', 'random']
# Limits on a hold episode's share of control's return, and on a held goal's cosine.
LOW_SHARE = 0.2
HIGH_SHARE = 0.8
ALIGNED_COSINE = 0.5
KINDS = ['mean-aligned', 'mixed', 'off-mean']
# The checkpoints of a Pin Pad Three run with a start-cell job: the kept one nearest to each
# full million of steps.
MAP_STEPS = [1_000_000, 2_020_000, 3_010_000, 4_000_000, 5_020_000, 6_010_000]


def study_runs():
    """One row per run of the study: task, k, seed, folder."""
    rows = []
    for folder in RUNS.iterdir():
        name = RUN_FOLDER.fullmatch(folder.name)
        if name:
            rows.append((name['task'], int(name['k']), int(name['seed']), folder))
    return pd.DataFrame(rows, columns=[*RUN, 'folder'])


def training_episodes(runs):
    """One row per finished training episode, in log order: task, k, seed, step, score."""
    rows = []
    for run in runs.itertuples():
        for line in open(run.folder / 'metrics.jsonl'):
            record = json.loads(line)
            if 'episode/score' in record:
                rows.append((run.task, run.k, run.seed, record['step'], record['episode/score']))
    return pd.DataFrame(rows, columns=[*RUN, 'step', 'score'])


def in_last_third(step, end):
    """The steps from 0 to `end` are cut into three equal parts. A part includes its upper bound."""
    return step * THIRDS > end * (THIRDS - 1)


def last_third_checkpoints(runs):
    """One row per evaluated checkpoint in the last third of the task's steps, for the runs with
    the paper's K: task, k, seed, step, folder.

    A task's steps end at its last evaluated checkpoint over all its runs.
    """
    rows = [
        (run.task, run.k, run.seed, int(folder.name), folder)
        for run in runs.itertuples()
        for folder in (run.folder / 'evalA').iterdir()
    ]
    checkpoints = pd.DataFrame(rows, columns=[*RUN, 'step', 'folder'])
    end = checkpoints.groupby('task').step.transform('max')
    return checkpoints[in_last_third(checkpoints.step, end) & (checkpoints.k == PAPER_K)]


def hold_episodes(checkpoints):
    """One row per evaluation episode under hold: task, k, seed, step, folder, episode, share.

    The share is the episode's return divided by the mean return of the control episodes of the
    same checkpoint. A checkpoint whose control mean is 0 has no share and is left out.
    """
    tables = []
    for checkpoint in checkpoints.itertuples(index=False):
        control_mean = pd.read_csv(checkpoint.folder / 'control.csv').ret.mean()
        if control_mean != 0:
            hold = pd.read_csv(checkpoint.folder / 'hold.csv')
            episodes = {'episode': hold.episode, 'share': hold.ret / control_mean}
            tables.append(pd.DataFrame({**checkpoint._asdict(), **episodes}))
    return pd.concat(tables, ignore_index=True)


def unit(vectors):
    """The vectors scaled to length 1."""
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def mean_direction(evaluation):
    """The sum of all control goals of a checkpoint's evaluation, each scaled to length 1. The
    sum is itself scaled to length 1."""
    control_goals = np.load(evaluation / 'control-goals.npy', mmap_mode='r')
    return unit(unit(control_goals.astype(np.float32)).sum(axis=(0, 1)))


def runs_table(runs):
    """Per task and K: the number of runs, and the smallest and the largest steps trained.

    A run's steps trained are the step of its last kept checkpoint.
    """
    steps = [
        max(int(file.stem.removeprefix('checkpoint-')) for file in folder.glob('checkpoint-*.pkl'))
        for folder in runs.folder
    ]
    trained = runs.assign(steps=steps).groupby(['task', 'k'])['steps']
    return trained.agg(seeds='size', steps_min='min', steps_max='max').reset_index()


def k_training_score(episodes):
    """Per run and bin of steps: the number of training episodes and their mean score."""
    binned = episodes.assign(bin=episodes.step // BIN_STEPS * BIN_STEPS)
    scores = binned.groupby([*RUN, 'bin'])['score']
    return scores.agg(episodes='size', score_mean='mean').reset_index()


def k_score_at_end(training_score, episodes):
    """Per run: the mean of the bin means of the last third of the task's steps.

    The task's steps end at the largest logged step of its runs. A bin belongs to the third in
    which its middle lies.
    """
    middle = training_score.bin + BIN_STEPS / 2
    last_third = training_score[in_last_third(middle, episodes.step.max())]
    return last_third.groupby(RUN)['score_mean'].agg(bins='size', score_mean='mean').reset_index()


def k_level_reached(training_score):
    """Per run and level: the lowest bin whose mean score is the level or more."""
    bins = training_score.merge(pd.DataFrame({'level': LEVELS}), how='cross')
    reached = bins[bins.score_mean >= bins.level]
    return reached.groupby([*RUN, 'level'])['bin'].min().reset_index(name='first_bin_at_level')


def k_first_reward(episodes, level_reached):
    """Per run: the first training episode with a score above 0, and the bin of the first level."""
    numbered = episodes.assign(episodes_before=episodes.groupby(RUN).cumcount())
    first = numbered[numbered.score > 0].groupby(RUN)[['step', 'episodes_before']].first()
    first = first.rename(columns={'step': 'first_reward_step'}).reset_index()
    at_level = level_reached[level_reached.level == FIRST_REWARD_LEVEL].drop(columns='level')
    return first.merge(at_level, on=RUN)


def paper_comparison(episodes):
    """Per run and point of the paper's curve: the mean score of the run's training episodes in
    the stretch that ends at the point and is as wide as the paper's spacing.

    A point beyond the run's last logged step is left out.
    """
    rows = []
    for (task, k, seed), log in episodes.groupby(RUN):
        paper = pd.read_csv(PAPER_CURVES[task])
        spacing = paper.step.diff().median()
        for point in paper[paper.step <= log.step.max()].itertuples():
            in_stretch = (log.step > point.step - spacing) & (log.step <= point.step)
            scores = log.score[in_stretch]
            rows.append(
                (task, k, seed, point.step, len(scores), scores.mean())
                + (point.mean, point.low, point.high)
            )
    measured = [*RUN, 'step', 'episodes', 'score_mean']
    table = pd.DataFrame(rows, columns=[*measured, 'paper_mean', 'paper_low', 'paper_high'])
    table['difference'] = table.score_mean - table.paper_mean
    table['inside_band'] = table.score_mean.between(table.paper_low, table.paper_high)
    return table


def paper_comparison_at_end(points):
    """Per run, over the last third of the paper's points that the run reaches: the mean of our
    score, the mean of the paper's mean, and the number of points inside the paper's band."""
    ordered = points.sort_values([*RUN, 'step'])
    reached = ordered.groupby(RUN)['step'].transform('size')
    from_end = ordered.groupby(RUN).cumcount(ascending=False)
    last_third = ordered[from_end < reached // THIRDS].groupby(RUN)
    at_end = last_third.agg(
        points=('step', 'size'),
        score_mean=('score_mean', 'mean'),
        paper_mean=('paper_mean', 'mean'),
        inside_band=('inside_band', 'sum'),
    ).reset_index()
    return at_end.assign(difference=at_end.score_mean - at_end.paper_mean)


def rq1_replacement_returns(checkpoints):
    """Per checkpoint and intervention: the number of evaluation episodes and their mean return."""
    rows = []
    for checkpoint in checkpoints.itertuples():
        for intervention in INTERVENTIONS:
            returns = pd.read_csv(checkpoint.folder / f'{intervention}.csv').ret
            rows.append(
                (checkpoint.task, checkpoint.k, checkpoint.seed, checkpoint.step)
                + (intervention, len(returns), returns.mean())
            )
    columns = [*RUN, 'step', 'intervention', 'episodes', 'ret_mean']
    return pd.DataFrame(rows, columns=columns).sort_values([*RUN, 'step', 'intervention'])


def rq1_replacement_shares(returns):
    """Per run and replacement: the mean return over the checkpoints, divided by the same mean
    under control."""
    values = returns.groupby([*RUN, 'intervention'])['ret_mean']
    means = values.agg(checkpoints='size', ret_mean='mean').reset_index()
    control = means[means.intervention == 'control'].set_index(RUN).ret_mean
    shares = means[means.intervention != 'control'].join(control.rename('control_mean'), on=RUN)
    return shares.assign(share=shares.ret_mean / shares.control_mean)


def rq1_shuffle_same_maze(checkpoints):
    """Per DMLab run: the mean return under shuffle with goals from the same maze over the
    checkpoints, divided by the same mean under control.

    The same-maze job kept one maze running for many usual episode lengths per checkpoint. A
    checkpoint's value is the mean return per usual episode length.
    """
    rows = []
    for checkpoint in checkpoints[checkpoints.task == DMLAB].itertuples():
        job = checkpoint.folder.parents[1] / 'shuffle_same_maze' / str(checkpoint.step)
        returns = pd.read_csv(job / 'segments.csv').groupby('arm').ret.mean()
        rows.append((checkpoint.task, checkpoint.k, checkpoint.seed, returns.control, returns.same))
    values = pd.DataFrame(rows, columns=[*RUN, 'control_mean', 'ret_mean']).groupby(RUN)
    means = values.agg(
        checkpoints=('ret_mean', 'size'),
        ret_mean=('ret_mean', 'mean'),
        control_mean=('control_mean', 'mean'),
    ).reset_index()
    return means.assign(share=means.ret_mean / means.control_mean)


def rq1_replacement_scaled(returns):
    """Per checkpoint and intervention: the mean return divided by the median of the run's
    control values. This one median serves a box plot, whose line is a median."""
    control = returns[returns.intervention == 'control']
    median = control.groupby(RUN)['ret_mean'].median().rename('control_median')
    scaled = returns.join(median, on=RUN)
    return scaled.assign(scaled=scaled.ret_mean / scaled.control_median)


def rq1_hold_episodes(hold):
    """Per run: the number of hold episodes, and how many have a share below the low limit,
    above the high limit, or between them. A share on a limit is between."""
    below = hold.share < LOW_SHARE
    above = hold.share > HIGH_SHARE
    marked = hold.assign(episodes=1, below=below, between=~below & ~above, above=above)
    return marked.groupby(RUN)[['episodes', 'below', 'between', 'above']].sum().reset_index()


def first_goal_hold_episodes(hold):
    """Per hold episode: the cosine of the goal it held to the mean direction of its checkpoint.

    The goal an episode held is its first one.
    """
    tables = []
    for folder, episodes in hold.groupby('folder'):
        hold_goals = np.load(folder / 'hold-goals.npy', mmap_mode='r')
        held_goals = hold_goals[episodes.episode.to_numpy(), 0].astype(np.float32)
        tables.append(episodes.assign(cosine=unit(held_goals) @ mean_direction(folder)))
    table = pd.concat(tables)
    table['kind'] = np.where(table.cosine < ALIGNED_COSINE, 'off-mean', 'mean-aligned')
    table['solved'] = table.share > HIGH_SHARE
    columns = [*RUN, 'step', 'episode', 'cosine', 'share', 'kind', 'solved']
    return table[columns].sort_values([*RUN, 'step', 'episode'])


def first_goal_hold_by_kind(first_goals):
    """Per run and kind of held goal: the number of hold episodes, solved and not solved."""
    solved = first_goals.groupby([*RUN, 'kind'])['solved']
    counts = solved.agg(hold_episodes='size', solved='sum').reset_index()
    return counts.assign(not_solved=counts.hold_episodes - counts.solved)


def first_goal_start_cells(runs):
    """Per Pin Pad Three run, map checkpoint and start cell: the kind of the first goal of the
    episodes that start in the cell.

    The start-cell job ran hold from every cell of the map, with the same number of episodes
    per cell. A first goal is off-mean if its cosine to the mean direction of the checkpoint is
    below the limit. A cell has a kind if all its episodes have it, otherwise it is mixed.
    """
    tables = []
    for run in runs[runs.task == PINPAD].itertuples():
        for step in MAP_STEPS:
            job = np.load(run.folder / 'first_goal' / str(step) / 'hold_map.npz')
            first_goals = unit(job['first_goal'].astype(np.float32))
            cosine = first_goals @ mean_direction(run.folder / 'evalA' / str(step))
            x, y = job['start'].T
            episodes = pd.DataFrame({'x': x, 'y': y, 'off_mean': cosine < ALIGNED_COSINE})
            of_cell = episodes.groupby(['x', 'y'])['off_mean']
            cells = of_cell.agg(episodes='size', off_mean='mean').reset_index()
            all_or_none = [cells.off_mean == 0, cells.off_mean == 1]
            cells['kind'] = np.select(all_or_none, ['mean-aligned', 'off-mean'], 'mixed')
            tables.append(cells.assign(task=run.task, k=run.k, seed=run.seed, step=step))
    columns = [*RUN, 'step', 'x', 'y', 'episodes', 'kind']
    return pd.concat(tables)[columns].sort_values([*RUN, 'step', 'x', 'y'])


def first_goal_cells_over_training(start_cells):
    """Per run and map checkpoint: the number of start cells of each kind."""
    counts = start_cells.groupby([*RUN, 'step', 'kind']).size().unstack(fill_value=0)
    return counts.reindex(columns=KINDS, fill_value=0).rename_axis(columns=None).reset_index()


def main():
    runs = study_runs()
    episodes = training_episodes(runs)
    pinpad_episodes = episodes[episodes.task == PINPAD]

    training_score = k_training_score(pinpad_episodes)
    level_reached = k_level_reached(training_score)
    checkpoints = last_third_checkpoints(runs)
    replacement_returns = rq1_replacement_returns(checkpoints)
    hold = hold_episodes(checkpoints)
    first_goals = first_goal_hold_episodes(hold[hold.task == PINPAD])
    start_cells = first_goal_start_cells(runs)
    paper_points = paper_comparison(episodes[episodes.k == PAPER_K])
    tables = {
        'k_training_score': training_score,
        'k_score_at_end': k_score_at_end(training_score, pinpad_episodes),
        'k_first_reward': k_first_reward(pinpad_episodes, level_reached),
        'k_level_reached': level_reached,
        'paper_comparison': paper_points,
        'paper_comparison_at_end': paper_comparison_at_end(paper_points),
        'rq1_replacement_returns': replacement_returns,
        'rq1_replacement_shares': rq1_replacement_shares(replacement_returns),
        'rq1_shuffle_same_maze': rq1_shuffle_same_maze(checkpoints),
        'runs_table': runs_table(runs),
        'rq1_replacement_scaled': rq1_replacement_scaled(replacement_returns),
        'rq1_hold_episodes': rq1_hold_episodes(hold),
        'first_goal_hold_episodes': first_goals,
        'first_goal_hold_by_kind': first_goal_hold_by_kind(first_goals),
        'first_goal_start_cells': start_cells,
        'first_goal_cells_over_training': first_goal_cells_over_training(start_cells),
    }
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(TABLES / f'{name}.csv', index=False)


if __name__ == '__main__':
    main()
