"""Writes the tables as they are printed in the report, from the results tables in
results/tables/. It selects columns, turns rows into columns and rounds. It computes nothing.

Usage: python analysis/printed.py
"""

from pathlib import Path

import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[1]
TABLES = REPOSITORY / 'results/tables'
PRINTED = REPOSITORY / 'results/printed'

TASK_NAME = {
    'pinpad-three': 'Pin Pad Three',
    'dmlab-goals': 'DMLab Goals Small',
    'walker-walk': 'Walker Walk',
}
REPLACEMENTS = ['lag1', 'lag2', 'shuffle', 'constant', 'hold', 'random']


def read(name):
    return pd.read_csv(TABLES / f'{name}.csv')


def in_task_order(table, more=('seed',)):
    """The rows in the order of the report's tasks, with the tasks' printed names."""
    order = table.task.map(list(TASK_NAME).index)
    ordered = table.assign(order=order).sort_values(['order', *more]).drop(columns='order')
    return ordered.assign(task=ordered.task.map(TASK_NAME))


def whole(numbers):
    return numbers.map('{:.0f}'.format)


def share(numbers):
    return numbers.map('{:.2f}'.format)


def millions(steps, digits):
    return (steps / 1e6).map(f'{{:.{digits}f}}'.format)


def paper_comparison_at_end():
    at_end = in_task_order(read('paper_comparison_at_end'))
    return pd.DataFrame(
        {
            'task': at_end.task,
            'seed': at_end.seed,
            'ours': whole(at_end.score_mean),
            'paper': whole(at_end.paper_mean),
            'difference': at_end.difference.map('{:+.0f}'.format),
        }
    )


def replacement_shares():
    shares = read('rq1_replacement_shares')
    control = shares.groupby(['task', 'seed']).control_mean.first()
    wide = shares.pivot(index=['task', 'seed'], columns='intervention', values='share')
    wide = wide[REPLACEMENTS].apply(share)
    wide.insert(0, 'control_return', whole(control))
    return in_task_order(wide.reset_index())


def shuffle_same_maze():
    same = read('rq1_shuffle_same_maze').set_index('seed').share
    shares = read('rq1_replacement_shares')
    dmlab = shares[shares.task == 'dmlab-goals'].pivot(
        index='intervention', columns='seed', values='share'
    )
    rows = {
        'shuffle with goals from the same maze': same,
        'shuffle with goals from other mazes': dmlab.loc['shuffle'],
        'random': dmlab.loc['random'],
    }
    table = pd.DataFrame(rows).T.apply(share)
    return table.rename(columns='seed_{}'.format).rename_axis('replacement').reset_index()


def hold_episodes():
    counts = in_task_order(read('rq1_hold_episodes'))
    return counts[['task', 'seed', 'episodes', 'below', 'between', 'above']]


def first_goal_hold_by_kind():
    counts = read('first_goal_hold_by_kind')
    return counts[['seed', 'kind', 'hold_episodes', 'solved']]


def k_level_reached():
    reached = read('k_level_reached')
    levels = reached.pivot(index=['k', 'seed'], columns='level', values='first_bin_at_level')
    levels = levels.apply(millions, digits=1).rename(columns='level_{}'.format)
    score = read('k_score_at_end').set_index(['k', 'seed']).score_mean
    return levels.assign(score_last_third=whole(score)).reset_index()


def runs():
    table = in_task_order(read('runs_table'), more=('k',))
    least, most = millions(table.steps_min, 2), millions(table.steps_max, 2)
    steps = most.where(least == most, least + ' and ' + most)
    return pd.DataFrame({'task': table.task, 'k': table.k, 'seeds': table.seeds, 'steps': steps})


PRINTED_TABLES = [
    paper_comparison_at_end,
    replacement_shares,
    shuffle_same_maze,
    hold_episodes,
    first_goal_hold_by_kind,
    k_level_reached,
    runs,
]


def main():
    PRINTED.mkdir(parents=True, exist_ok=True)
    for table in PRINTED_TABLES:
        table().to_csv(PRINTED / f'{table.__name__}.csv', index=False)


if __name__ == '__main__':
    main()
