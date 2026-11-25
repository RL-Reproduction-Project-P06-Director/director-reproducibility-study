"""Director's learning curves from the paper's figures, as csv.

Hafner et al. 2022, arXiv:2206.04114; the figures are the vector PDFs of
its arXiv TeX source (figures/ in arXiv-2206.04114v1.tar.gz), two of which
are kept in paper/original-figures/. A curve is read exactly from the
figure's paths (PyMuPDF): the blue (Director) or green (Plan2Explore) line
is the mean, the matching translucent polygon the band (the paper does not
say what the band is; its main-text figures use the std over 5 seeds). The
panel's grey grid lines calibrate page coordinates to data values; their
tick values are listed by hand in CURVES, read off the figure.

Usage, from the repository root (rewrites the csvs in paper/):

  uv run python plotting/paper_curves.py
"""

import pathlib

import numpy as np
import pymupdf

HERE = pathlib.Path(__file__).resolve().parent
FIGURES = HERE / 'paper' / 'original-figures'
OUT = HERE / 'paper'

# name, figure, panel (index among the colour's bands, row-major), colour,
# x ticks (environment frames) and y ticks of the panel's grid lines.
CURVES = [
    (
        'paper-a1-dmlab-goals-small',
        'standard/standard.pdf',
        10,
        'blue',
        [0, 15_000_000, 30_000_000, 45_000_000],
        [0, 40, 80, 120, 160],
    ),
    (
        'paper-a1-pong',
        'standard/standard.pdf',
        2,
        'blue',
        [0, 15_000_000, 30_000_000, 45_000_000],
        [-20, -10, 0, 10, 20],
    ),
    (
        'paper-a1-walker-walk',
        'standard/standard.pdf',
        9,
        'blue',
        [0, 4_000_000, 8_000_000, 12_000_000],
        [600, 700, 800, 900],
    ),
    (
        'paper-fig5-pinpad-three',
        'pinpads/curves.pdf',
        0,
        'blue',
        [0, 2_000_000, 4_000_000, 6_000_000],
        [0, 200, 400, 600],
    ),
    (
        'paper-fig5-pinpad-three-p2e',
        'pinpads/curves.pdf',
        0,
        'green',
        [0, 2_000_000, 4_000_000, 6_000_000],
        [0, 200, 400, 600],
    ),
]

COLORS = {'blue': (0.0, 0.133, 1.0), 'green': (0.2, 0.667, 0.0)}
GRID = (0.933, 0.933, 0.933)


def same(color, reference):
    return color is not None and np.allclose(color, reference, atol=0.002)


def vertices(drawing):
    """A path of line segments as an array of points, page coordinates (y down)."""
    segments = drawing['items']
    pts = [seg[1] for seg in segments] + [segments[-1][2]]
    return np.array([(p.x, p.y) for p in pts])


def read_figure(pdf, color):
    """The colour's stroked lines (panel order, legend swatch last), its
    translucent band polygons and the grey grid lines."""
    lines, bands, grid = [], [], []
    for d in pymupdf.open(pdf)[0].get_drawings():
        if d['type'] == 's' and same(d['color'], color):
            lines.append(vertices(d))
        elif d['type'] == 'f' and same(d['fill'], color) and d['fill_opacity'] < 1:
            bands.append(vertices(d))
        elif d['type'] == 's' and same(d['color'], GRID):
            grid.append(vertices(d))
    return lines, bands, grid


def calibrate(ticks, positions):
    """Linear map from page coordinates to data values; the fit must hit every tick."""
    positions = sorted(positions)
    if len(positions) != len(ticks):
        raise SystemExit(f'found {len(positions)} grid lines, expected {len(ticks)} ticks')
    slope, offset = np.polyfit(positions, ticks, 1)
    error = np.abs(slope * np.array(positions) + offset - np.array(ticks)).max()
    if error > 0.01 * (max(ticks) - min(ticks)):
        raise SystemExit(f'grid lines are not evenly spaced for these ticks (error {error:.3g})')
    return lambda v: slope * np.asarray(v) + offset


def band_edges(step, band_x, band_y):
    """Lower and upper band edge at every step. The polygon has a vertex pair
    per step; a missing vertex (one figure lacks one) is linearly interpolated
    from its neighbours, which is what the drawn polygon edge is there."""
    spacing = np.diff(step).mean()
    low, high = np.full(len(step), np.nan), np.full(len(step), np.nan)
    single = np.zeros(len(step), bool)
    for i, x in enumerate(step):
        ys = band_y[np.abs(band_x - x) < spacing / 2]
        if len(ys) >= 2:
            low[i], high[i] = ys.min(), ys.max()
        elif len(ys) == 1:
            low[i] = high[i] = ys[0]
            single[i] = True
    ok = ~single
    for i in np.where(single)[0]:
        guess_low, guess_high = (np.interp(step[i], step[ok], e[ok]) for e in (low, high))
        # the lone vertex belongs to the edge it is closer to; the other edge is interpolated
        if abs(low[i] - guess_low) <= abs(high[i] - guess_high):
            high[i] = guess_high
        else:
            low[i] = guess_low
    return low, high


def extract(name, figure, panel, color, xticks, yticks):
    lines, bands, grid = read_figure(FIGURES / figure, COLORS[color])
    line, band = lines[panel], bands[panel]
    x0, x1 = line[:, 0].min() - 5, line[:, 0].max() + 5
    y0, y1 = line[:, 1].min() - 40, line[:, 1].max() + 40
    inside = [
        g
        for g in grid
        if x0 < g[:, 0].min() and g[:, 0].max() < x1 and y0 < g[:, 1].min() and g[:, 1].max() < y1
    ]
    vertical = {round(g[0, 0], 2) for g in inside if np.isclose(g[0, 0], g[-1, 0])}
    horizontal = {round(g[0, 1], 2) for g in inside if np.isclose(g[0, 1], g[-1, 1])}
    to_x = calibrate(xticks, vertical)
    to_y = calibrate(sorted(yticks, reverse=True), horizontal)  # page y grows downward
    step, mean = to_x(line[:, 0]), to_y(line[:, 1])
    low, high = band_edges(step, to_x(band[:, 0]), to_y(band[:, 1]))
    rows = ['step,mean,low,high'] + [
        f'{s:.0f},{m:.2f},{lo:.2f},{hi:.2f}' for s, m, lo, hi in zip(step, mean, low, high)
    ]
    out = OUT / f'{name}.csv'
    out.write_text('\n'.join(rows) + '\n')
    print(f'wrote {out.name}: {len(step)} points, step {step[0]:.3g} to {step[-1]:.3g}')


if __name__ == '__main__':
    for curve in CURVES:
        extract(*curve)
