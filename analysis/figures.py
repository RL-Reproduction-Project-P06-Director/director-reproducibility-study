"""Draws the figures from the results tables in results/tables/.

Usage: python analysis/figures.py
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.patches import Patch, Rectangle
from matplotlib.patheffects import withStroke
from tables import ALIGNED_COSINE, BIN_STEPS, INTERVENTIONS, KINDS

REPOSITORY = Path(__file__).resolve().parents[1]
TABLES = REPOSITORY / 'results/tables'
FIGURES = REPOSITORY / 'results/figures'
PINPAD_SOURCE = REPOSITORY / 'original-repo/embodied/envs/pinpad.py'  # holds the map's layout

WIDTH = 6.5  # inches, the text width of the report
INK, MUTED, GRID = '#191919', '#666666', '#e4e3df'
SEED_COLOR = {0: '#257de0', 1: '#f47230', 2: '#00b894'}
PAPER_COLOR = '#8a8985'
LEVEL_COLOR = ['#ccd4ed', '#99a9db', '#667ec9', '#3353b7', '#0028a5']  # one blue, light to dark
KIND_COLOR = ['#e6e1f5', '#a798dc', '#4f3aa3']  # one purple, in the order of the kinds
WALL_COLOR = '#cfcdc8'
TASK_TITLE = {
    'pinpad-three': 'Pin Pad Three (sparse reward)',
    'dmlab-goals': 'DMLab Goals Small (standard)',
    'walker-walk': 'Walker Walk (standard)',
}
PINPAD_STEPS = 6.1  # millions: the right edge of the last bin of a Pin Pad Three run
JITTER = 0.27  # a dot lies up to this far above or below the middle of its lane

plt.rcParams.update(
    {
        'font.size': 9,
        'text.color': INK,
        'axes.labelcolor': INK,
        'axes.titlesize': 9,
        'axes.titlelocation': 'left',
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'axes.edgecolor': GRID,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'axes.axisbelow': True,
        'grid.color': GRID,
        'xtick.major.size': 0,
        'ytick.major.size': 0,
        'legend.frameon': False,
        'figure.constrained_layout.use': True,
    }
)


def seed_legend(fig, seeds, more=()):
    """The seeds' colours in one row below the panels."""
    handles = [plt.Line2D([], [], color=SEED_COLOR[seed], label=f'seed {seed}') for seed in seeds]
    fig.legend(handles=[*handles, *more], loc='outside lower center', ncols=len(seeds) + len(more))


def paper_comparison(points):
    """Training score of our runs with the paper's K over the paper's curve of the same task: a
    panel per task, a line per seed, the paper's mean on its band."""
    fig, axes = plt.subplots(1, len(TASK_TITLE), figsize=(WIDTH, 2.3))
    for ax, task in zip(axes, TASK_TITLE, strict=True):
        ours = points[points.task == task].sort_values('step')
        paper = ours.drop_duplicates('step')
        frames = paper.step / 1e6
        ax.fill_between(frames, paper.paper_low, paper.paper_high, color=PAPER_COLOR, alpha=0.25)
        ax.plot(frames, paper.paper_mean, color=PAPER_COLOR, linewidth=2)
        for seed, run in ours.groupby('seed'):
            ax.plot(run.step / 1e6, run.score_mean, color=SEED_COLOR[seed], linewidth=1.5)
        ax.set_title(TASK_TITLE[task].split(' (')[0])
        ax.set_xlabel('environment frames (millions)')
    axes[0].set_ylabel('training score')
    paper_handle = plt.Line2D([], [], color=PAPER_COLOR, linewidth=2, label='paper: mean and band')
    seed_legend(fig, sorted(points.seed.unique()), [paper_handle])
    return fig


def replacement_boxes(values, column, ylabel, sharey):
    """A panel per task. Along the axis control and each replacement, a box per seed over the
    checkpoints of the last third. A box spans the quartiles, its line is the median, the
    whiskers reach the farthest value within 1.5 box heights, values beyond are dots."""
    fig, axes = plt.subplots(len(TASK_TITLE), 1, figsize=(WIDTH, 5.6), sharex=True, sharey=sharey)
    labels = [name.replace('lag', 'lag ') for name in INTERVENTIONS]
    for ax, task in zip(axes, TASK_TITLE, strict=True):
        of_task = values[values.task == task]
        seeds = sorted(of_task.seed.unique())
        width = 0.8 / len(seeds)
        for (name, seed), checkpoints in of_task.groupby(['intervention', 'seed']):
            at = INTERVENTIONS.index(name) + (seeds.index(seed) - (len(seeds) - 1) / 2) * width
            color = SEED_COLOR[seed]
            line = {'color': color, 'linewidth': 1}
            outlier = {'marker': 'o', 'markersize': 2.5, 'markerfacecolor': color}
            ax.boxplot(
                checkpoints[column],
                positions=[at],
                widths=0.8 * width,
                patch_artist=True,
                manage_ticks=False,
                boxprops={'facecolor': to_rgba(color, 0.15), 'edgecolor': color},
                medianprops={'color': color, 'linewidth': 2},
                whiskerprops=line,
                capprops=line,
                flierprops={**outlier, 'markeredgewidth': 0},
            )
        ax.axvspan(-0.5, 0.5, color=GRID, alpha=0.45)  # control stands apart
        ax.set_title(TASK_TITLE[task], pad=3)
        ax.set_xlim(-0.5, len(INTERVENTIONS) - 0.5)
        ax.set_xticks(range(len(INTERVENTIONS)), labels)
        ax.tick_params(labelbottom=True)
        ax.grid(axis='x', visible=False)
    axes[1].set_ylabel(ylabel)
    seed_legend(fig, sorted(values.seed.unique()))
    return fig


def rq1_replacement_returns(returns):
    """Mean return of a checkpoint under control and under each replacement of the goal."""
    return replacement_boxes(returns, 'ret_mean', 'mean return of a checkpoint', sharey=False)


def rq1_replacement_scaled(scaled):
    """The same returns as a share of the run's median control return, so that the line of a
    control box lies at 1."""
    fig = replacement_boxes(scaled, 'scaled', "share of control's return", sharey=True)
    for ax in fig.axes:
        ax.axhline(1, color=MUTED, linewidth=0.8)
    return fig


def first_goal_hold_episodes(episodes, by_kind):
    """Every hold episode of a Pin Pad Three seed, in a lane for solved and one for not solved,
    by the cosine of the goal it held. The dashed line is the limit between an off-mean and a
    mean-aligned goal. The number at each end of a lane counts its episodes on that side.

    A dot's height inside its lane is random and only keeps the dots apart.
    """
    seeds = sorted(episodes.seed.unique())
    height = episodes.solved + np.random.default_rng(0).uniform(-JITTER, JITTER, len(episodes))
    counts = by_kind.set_index(['seed', 'kind'])
    fig, axes = plt.subplots(len(seeds), 1, figsize=(WIDTH, 3.6), sharex=True, sharey=True)
    for ax, seed in zip(axes, seeds, strict=True):
        of_seed = episodes.seed == seed
        dots = {'markersize': 3, 'alpha': 0.3, 'markeredgewidth': 0, 'color': SEED_COLOR[seed]}
        ax.plot(episodes.cosine[of_seed], height[of_seed], 'o', **dots)
        ax.axvline(ALIGNED_COSINE, color=MUTED, linewidth=1, linestyle='--')
        for kind, at, side in [('off-mean', -0.45, 'right'), ('mean-aligned', 1.04, 'left')]:
            for lane, column in enumerate(['not_solved', 'solved']):
                ax.text(at, lane, counts.loc[(seed, kind), column], ha=side, va='center')
        ax.set_title(f'seed {seed}')
        ax.set_yticks([0, 1], ['not solved', 'solved'])
        ax.set_ylim(-0.55, 1.55)
        ax.tick_params(axis='y', labelcolor=INK)
        ax.grid(visible=False)
    axes[-1].set_xlim(-0.6, 1.17)
    axes[-1].set_xlabel('cosine of the held goal to the mean direction of the control goals')
    return fig


def first_goal_start_cells(start_cells):
    """The map of Pin Pad Three, a row per run and a column per checkpoint. A start cell has the
    colour of the kind of first goal the manager gave there. Walls are grey, the three pads are
    framed and numbered."""
    layout = re.search(r'LAYOUT_THREE = """\n(.*?)\n"""', PINPAD_SOURCE.read_text(), re.S)[1]
    grid = np.array([list(line) for line in layout.split('\n')])  # indexed [y, x]
    runs = start_cells.groupby(['k', 'seed'])
    steps = sorted(start_cells.step.unique())
    colors = ListedColormap([WALL_COLOR, *KIND_COLOR])
    halo = [withStroke(linewidth=1.5, foreground='white')]  # keeps a number readable on a dark cell
    number = {'ha': 'center', 'va': 'center', 'fontsize': 7, 'path_effects': halo}
    fig, axes = plt.subplots(len(runs), len(steps), figsize=(WIDTH, 7.4))
    for row, ((k, seed), of_run) in zip(axes, runs, strict=True):
        for ax, step in zip(row, steps, strict=True):
            cells = of_run[of_run.step == step]
            field = np.zeros(grid.shape)  # 0 is a wall
            field[cells.y, cells.x] = cells.kind.map(KINDS.index) + 1
            ax.pcolormesh(field, cmap=colors, vmin=0, vmax=len(KINDS), edgecolors='face')
            for pad in '123':
                ys, xs = np.nonzero(grid == pad)
                size = np.ptp(xs) + 1, np.ptp(ys) + 1
                ax.add_patch(Rectangle((xs.min(), ys.min()), *size, fill=False, edgecolor=INK))
                ax.text(xs.mean() + 0.5, ys.mean() + 0.5, pad, **number)
            ax.set_aspect('equal')
            ax.invert_yaxis()
            ax.set_axis_off()
        beside = {'transform': row[0].transAxes, 'ha': 'right', 'va': 'center'}
        row[0].text(-0.08, 0.5, f'K = {k}\nseed {seed}', **beside)
    for ax, step in zip(axes[0], steps, strict=True):
        ax.set_title(f'{step / 1e6:.2f}M steps', loc='center')
    handles = [
        Patch(color=color, label=kind) for kind, color in zip(KINDS, KIND_COLOR, strict=True)
    ]
    title = 'first goal of the episodes that start in a cell'
    fig.legend(handles=handles, title=title, loc='outside lower center', ncols=len(KINDS))
    return fig


def first_goal_cells_over_training(counts):
    """The number of start cells of Pin Pad Three with a mean-aligned first goal, at the
    checkpoints that have a map: a panel per K, a line per seed."""
    ks = sorted(counts.k.unique())
    cells = counts[KINDS].sum(axis=1).max()
    fig, axes = plt.subplots(1, len(ks), figsize=(WIDTH, 2.2), sharey=True)
    for ax, k in zip(axes, ks, strict=True):
        for seed, run in counts[counts.k == k].sort_values('step').groupby('seed'):
            ax.plot(run.step / 1e6, run['mean-aligned'], 'o-', color=SEED_COLOR[seed], markersize=4)
        ax.set_title(f'K = {k}')
        ax.set_xlabel('training step (millions)')
        ax.set_ylim(-0.04 * cells, 1.04 * cells)
        ax.set_yticks([0, cells / 2, cells])
    axes[0].set_ylabel('start cells with a\nmean-aligned first goal')
    seed_legend(fig, sorted(counts.seed.unique()))
    return fig


def k_training_score(training_score):
    """Training score on Pin Pad Three: a panel per K, a line per seed."""
    ks = sorted(training_score.k.unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(WIDTH, 2.2), sharey=True)
    for ax, k in zip(axes, ks, strict=True):
        for seed, run in training_score[training_score.k == k].groupby('seed'):
            middle = (run.bin + BIN_STEPS / 2) / 1e6
            ax.plot(middle, run.score_mean, color=SEED_COLOR[seed], linewidth=1.5)
        ax.set_title(f'K = {k}')
        ax.set_xlabel('training step (millions)')
    axes[0].set_ylabel('training score')
    seed_legend(fig, sorted(training_score.seed.unique()))
    return fig


def k_level_reached(level_reached):
    """The training step at which a Pin Pad Three run first reaches each score level: a row per
    run, a dot per level."""
    levels = sorted(level_reached.level.unique())
    color = dict(zip(levels, LEVEL_COLOR, strict=True))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    dot = {'marker': 'o', 'linestyle': 'none', 'markersize': 8}
    labels, row = {}, 0
    for k, of_k in level_reached.groupby('k'):
        for seed, run in of_k.groupby('seed'):
            step = run.set_index('level').first_bin_at_level / 1e6
            ax.plot([step.min(), step.max()], [row, row], color=GRID, linewidth=3, zorder=2)
            for level in levels:
                edge = {'markeredgecolor': 'white', 'zorder': 3}
                ax.plot(step[level], row, color=color[level], **dot, **edge)
            labels[row] = f'K = {k}, seed {seed}'
            row -= 1
        row -= 0.6  # a gap between the K
    ax.set_yticks(list(labels), list(labels.values()))
    ax.tick_params(axis='y', labelcolor=INK)
    ax.grid(axis='y', visible=False)
    ax.set_xlim(0, PINPAD_STEPS)
    ax.set_xlabel('training step (millions)')
    handles = [plt.Line2D([], [], color=color[level], label=level, **dot) for level in levels]
    ax.legend(handles=handles, title='score level', loc='center left', bbox_to_anchor=(1, 0.5))
    return fig


FIGURE_TABLES = {
    paper_comparison: ['paper_comparison'],
    rq1_replacement_returns: ['rq1_replacement_returns'],
    rq1_replacement_scaled: ['rq1_replacement_scaled'],
    first_goal_hold_episodes: ['first_goal_hold_episodes', 'first_goal_hold_by_kind'],
    first_goal_start_cells: ['first_goal_start_cells'],
    first_goal_cells_over_training: ['first_goal_cells_over_training'],
    k_training_score: ['k_training_score'],
    k_level_reached: ['k_level_reached'],
}


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for draw, tables in FIGURE_TABLES.items():
        figure = draw(*(pd.read_csv(TABLES / f'{table}.csv') for table in tables))
        figure.savefig(FIGURES / f'{draw.__name__}.pdf')


if __name__ == '__main__':
    main()
