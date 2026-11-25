"""B2 readings from rollout_positions.py output.

Reads <root>/<step>/ep*.npz. One row per switch interval: the goal given at switch s, up
to the next switch s+1. Skipped: the last interval of an episode and intervals with a
respawn (a position jump > 200 units; on this level the agent is teleported at every
reward pickup). Distances are straight-line in units (*_units) and shortest-path in maze
cells (*_cells, BFS through the layout), always within one episode: the maze changes
every episode.

  reading 1
    reached_*          from the position at s to the position at s+1
  reading 2
    nearest_*          from the position at s to the episode's state that matches the goal
                       best (highest cosine_max); nearest_match is that match
    nearest_dt         steps from s to that state; nearest_in_window: whether it lies
                       between s and s+1
    match_p95          95th percentile of the goal's cosine_max over the episode's states
    nearest_match_all  the goal's best match over all episodes of the checkpoint
    rand_*             chance: from the position at s to a uniformly random state of the
                       episode
    shuf_*             chance: as nearest_* and match_p95, for the goal at the same switch
                       index of the next episode
  reading 3
    reg_units          from the position at s to the goal's position as predicted by a
                       ridge regression feature -> (x, y), fitted across mazes on all
                       episodes but the last two; reg_heldout_units is its error on
                       those two
  cos_feat, cos_next, cosmax_next, cos_prev, goal_norm, feat_norm
                       as in goal_log_metrics.py, on the same switches

Writes <out-prefix>-intervals.csv with one row per interval and <out-prefix>.csv with one
row per checkpoint (median and mean of every column over the intervals).

Usage: uv run python study/exp_b/rollout_metrics.py <root> <out-prefix>
"""

import collections
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # study/
from metrics import cosine, cosine_max_matrix  # noqa: E402

CELL = 100.0  # units per maze cell
JUMP = 200.0  # a move of more units in one step is a respawn


def parse_layout(text):
    """The maze as a boolean grid, True where a cell is walkable ('*' is a wall)."""
    lines = [line for line in text.strip('\n').split('\n') if line]
    return np.array([[character != '*' for character in line] for line in lines])


def to_cell(position, grid):
    """The (row, column) of the grid cell a position lies in. DMLab: x grows with the column,
    y with the row from the bottom; cells are 100 units wide."""
    column = int(position[0] // CELL)
    row = grid.shape[0] - 1 - int(position[1] // CELL)
    return (min(max(row, 0), grid.shape[0] - 1), min(max(column, 0), grid.shape[1] - 1))


def path_lengths_from(grid, start):
    """Shortest path, in cells, from the start cell to every walkable cell (breadth-first
    search over the four neighbours); -1 where there is no path."""
    distance = -np.ones(grid.shape, int)
    distance[start] = 0
    queue = collections.deque([start])
    while queue:
        row, column = queue.popleft()
        for row_step, column_step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            next_row, next_column = row + row_step, column + column_step
            inside = 0 <= next_row < grid.shape[0] and 0 <= next_column < grid.shape[1]
            if inside and grid[next_row, next_column] and distance[next_row, next_column] < 0:
                distance[next_row, next_column] = distance[row, column] + 1
                queue.append((next_row, next_column))
    return distance


def path_cells(grid, position_from, position_to, cache):
    """Shortest path in cells between two positions; nan if there is none. cache holds the
    path lengths per start cell."""
    cell_from, cell_to = to_cell(position_from, grid), to_cell(position_to, grid)
    if cell_from not in cache:
        cache[cell_from] = path_lengths_from(grid, cell_from)
    cells = cache[cell_from][cell_to]
    return float(cells) if cells >= 0 else float('nan')


def with_bias_column(inputs):
    return np.concatenate([inputs, np.ones((len(inputs), 1))], 1)


def ridge(inputs, targets, penalty=1.0):
    """Ridge regression weights, the bias (last row) unpenalised."""
    design = with_bias_column(inputs)
    gram = design.T @ design + penalty * np.eye(design.shape[1])
    gram[-1, -1] -= penalty
    return np.linalg.solve(gram, design.T @ targets)


def predict(weights, inputs):
    return with_bias_column(inputs) @ weights


AVERAGED_COLUMNS = (
    'reached_units',
    'reached_cells',
    'nearest_units',
    'nearest_cells',
    'nearest_match',
    'match_p95',
    'nearest_match_all',
    'rand_units',
    'rand_cells',
    'shuf_units',
    'shuf_cells',
    'shuf_match',
    'shuf_p95',
    'reg_units',
    'cos_feat',
    'cos_next',
    'cosmax_next',
    'cos_prev',
    'goal_norm',
    'feat_norm',
)


def features(episode):
    return episode['feat'].astype(np.float32)


def positions_xy(episode):
    return episode['pos'][:, :2]


def straight_units(positions, start, target):
    return float(np.linalg.norm(positions[target] - positions[start]))


def fit_position_regressor(episodes):
    """Reading 3's setup: ridge feature -> (x, y) fitted on all episodes but the last two.
    Returns the weights and the per-state held-out error in units over those two. Needs at
    least three episodes."""
    train, held_out = episodes[:-2], episodes[-2:]
    weights = ridge(
        np.concatenate([features(episode) for episode in train]),
        np.concatenate([positions_xy(episode) for episode in train]),
    )
    errors = [
        np.linalg.norm(predict(weights, features(episode)) - positions_xy(episode), axis=1)
        for episode in held_out
    ]
    return weights, np.concatenate(errors)


def match_goals(goals, episode_features):
    """cosine_max of every goal against every state (S, T), the best-matching state per goal and
    the 95th percentile of the match per goal."""
    match = cosine_max_matrix(goals, episode_features)
    return match, match.argmax(1), np.percentile(match, 95, axis=1)


def episode_rows(episodes, episode_index, all_features, regressor_weights, rng):
    """One row per switch interval of episodes[episode_index], skipping intervals with a respawn
    and the last interval. Draws one random state from rng per kept interval."""
    episode = episodes[episode_index]
    positions = positions_xy(episode)
    episode_features = features(episode)
    goals = episode['goal'].astype(np.float32)
    grid = parse_layout(str(episode['layout']))
    switch_steps = np.flatnonzero(episode['switch'])
    respawns = np.linalg.norm(np.diff(positions, axis=0), axis=1) > JUMP
    path_cache = {}
    match_same_episode, nearest_same_episode, spread_same_episode = match_goals(
        goals, episode_features
    )
    best_match_all_episodes = cosine_max_matrix(goals, all_features).max(1)  # feature space only
    # chance: goals of another episode
    other_goals = episodes[(episode_index + 1) % len(episodes)]['goal'].astype(np.float32)
    match_other_goal, nearest_other_goal, spread_other_goal = match_goals(
        other_goals, episode_features
    )
    predicted_goal_positions = predict(regressor_weights, goals)

    rows = []
    for switch_index in range(len(switch_steps) - 1):
        start, end = switch_steps[switch_index], switch_steps[switch_index + 1]
        if respawns[start:end].any():
            continue
        goal = goals[switch_index]
        random_step = rng.randint(len(positions))
        nearest = nearest_same_episode[switch_index]
        nearest_for_other_goal = nearest_other_goal[switch_index]
        rows.append(
            dict(
                step=int(episode['step']),
                episode=episode_index,
                switch=switch_index,
                reached_units=straight_units(positions, start, end),
                reached_cells=path_cells(grid, positions[start], positions[end], path_cache),
                nearest_units=straight_units(positions, start, nearest),
                nearest_cells=path_cells(grid, positions[start], positions[nearest], path_cache),
                nearest_match=float(match_same_episode[switch_index, nearest]),
                match_p95=float(spread_same_episode[switch_index]),
                nearest_match_all=float(best_match_all_episodes[switch_index]),
                nearest_dt=int(nearest - start),
                nearest_in_window=float(start <= nearest <= end),
                rand_units=straight_units(positions, start, random_step),
                rand_cells=path_cells(grid, positions[start], positions[random_step], path_cache),
                shuf_units=straight_units(positions, start, nearest_for_other_goal),
                shuf_cells=path_cells(
                    grid, positions[start], positions[nearest_for_other_goal], path_cache
                ),
                shuf_match=float(match_other_goal[switch_index, nearest_for_other_goal]),
                shuf_p95=float(spread_other_goal[switch_index]),
                reg_units=float(
                    np.linalg.norm(predicted_goal_positions[switch_index] - positions[start])
                ),
                cos_feat=float(cosine(goal, episode_features[start])),
                cos_next=float(cosine(goal, episode_features[end])),
                cosmax_next=float(match_same_episode[switch_index, end]),
                cos_prev=(
                    float(cosine(goal, goals[switch_index - 1])) if switch_index else float('nan')
                ),
                goal_norm=float(np.linalg.norm(goal)),
                feat_norm=float(np.linalg.norm(episode_features[start])),
            )
        )
    return rows


def summarize(episodes, rows, heldout_error):
    """The per-checkpoint row: counts, mean score, the regressor's held-out error, and the median
    and mean over intervals of every column in AVERAGED_COLUMNS."""
    summary = dict(
        step=rows[0]['step'],
        episodes=len(episodes),
        intervals=len(rows),
        score=float(np.mean([episode['reward'].sum() for episode in episodes])),
        reg_heldout_units=float(np.nanmedian(heldout_error)),
    )
    summary['nearest_in_window'] = float(np.mean([row['nearest_in_window'] for row in rows]))
    summary['nearest_abs_dt_med'] = float(np.median([abs(row['nearest_dt']) for row in rows]))
    for column in AVERAGED_COLUMNS:
        values = np.array([row[column] for row in rows], float)
        summary[column + '_med'] = float(np.nanmedian(values))
        summary[column + '_mean'] = float(np.nanmean(values))
    return summary


def checkpoint(step_dir):
    files = sorted(glob.glob(os.path.join(step_dir, 'ep*.npz')))
    episodes = [np.load(file) for file in files]
    all_features = np.concatenate([features(episode) for episode in episodes])
    regressor_weights, heldout_error = fit_position_regressor(episodes)
    rng = np.random.RandomState(0)
    rows = []
    for episode_index in range(len(episodes)):
        rows += episode_rows(episodes, episode_index, all_features, regressor_weights, rng)
    return summarize(episodes, rows, heldout_error), rows


def print_summary(summary):
    print(
        f'step {summary["step"]:>9} eps {summary["episodes"]:2d} '
        f'intervals {summary["intervals"]:4d} score {summary["score"]:5.0f}'
        f' | reached {summary["reached_units_med"]:5.0f} u {summary["reached_cells_med"]:.1f} c'
        f' | nearest {summary["nearest_units_med"]:5.0f} u {summary["nearest_cells_med"]:.1f} c'
        f' match {summary["nearest_match_med"]:.3f} p95 {summary["match_p95_med"]:.3f}'
        f' | chance: random state {summary["rand_units_med"]:4.0f} u,'
        f' shuffled goal {summary["shuf_units_med"]:4.0f} u match {summary["shuf_match_med"]:.3f}'
        f' | reg heldout {summary["reg_heldout_units"]:4.0f} u'
        f' | cos a {summary["cos_feat_mean"]:.3f} b {summary["cos_next_mean"]:.3f}'
        f' cmax {summary["cosmax_next_mean"]:.3f}',
        flush=True,
    )


def write_csv(path, rows):
    with open(path, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root, out_prefix = sys.argv[1], sys.argv[2]
    # The checkpoint folders are the entries of root that hold episodes, named by their step.
    step_dirs = [
        entry
        for entry in glob.glob(os.path.join(root, '*'))
        if glob.glob(os.path.join(entry, 'ep*.npz'))
    ]
    step_dirs.sort(key=lambda step_dir: int(os.path.basename(step_dir)))
    summaries, interval_rows = [], []
    for step_dir in step_dirs:
        summary, rows = checkpoint(step_dir)
        summaries.append(summary)
        interval_rows += rows
        print_summary(summary)
    write_csv(out_prefix + '.csv', summaries)
    write_csv(out_prefix + '-intervals.csv', interval_rows)


if __name__ == '__main__':
    main()
