"""
Automated Gating: a threshold that bends along the gap between two populations.

Lay summary
-----------
The other sloped thresholds follow the edge of the negative cells, so they
need cells negative for the marker on both sides of the other marker. Two
markers that exclude each other do not have them: nearly all CD4- T cells are
CD8+, and the cells low for CD62L are high for CD44. Here the threshold
follows the path along which there are fewest cells instead, as a hand-drawn
gate does.

Method
------
It is the density valley of openCyto's gate_mindensity() and flowDensity's
deGate(), found along the whole other channel at once. Each place on the path
costs the density there, as a share of the highest density at that value of
the other channel; bending and leaving the straight threshold cost something
too. Where few cells lie near the threshold or there is no gap, these costs
keep the path straight. The path with the lowest cost is found by dynamic
programming.

The path changes the shape of a threshold, not its height: on average, over
the cells near it, it lies on the straight threshold. A threshold calculated
on one side of the other marker (``within_x``, ``within_y``: CD44 on the
CD62L+ cells) stays as calculated on that side and bends on the other.

The same method and settings as AutoGating's density_path.R; all on the
display scale (0 to 1).
"""

from __future__ import annotations

import numpy as np

# Grid of the density on both channels.
GRID_LO, GRID_STEP, GRID_N = -0.2, 0.005, 261
# Bandwidths on the separation channel and on the other one, in grid steps.
SMOOTH_SEPARATION, SMOOTH_OTHER = 4, 8
# Grid steps from one place on the path to the next, and the share of the
# events left out at each end of the other channel.
EVERY = 4
BODY = 0.005
# Furthest distance from the straight threshold.
REACH = 0.15
# Cost of bending (times the squared change from one place to the next) and
# of lying REACH away from the straight threshold.
BEND = 200.0
LEAVE = 0.15
# Events per grid step at which the density counts half, and fewest events.
FEW = 20.0
MIN_PATH_EVENTS = 200


def _smoothed(m: np.ndarray, sd: float, axis: int, mode: str = 'constant') -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(m, dtype=float), sd, axis=axis, mode=mode)


def density_on_the_way(density: np.ndarray) -> np.ndarray:
    """The density at each distance from the straight threshold, or the
    largest climb in density on the way there where that is more, so that a
    path can go down into a gap but not through a population to the empty
    space behind it."""
    climb = np.maximum.accumulate(density - np.minimum.accumulate(density))
    return np.maximum(density, climb)


def density_path(values, cond, straight: float, hold=None) -> tuple[np.ndarray | None, str]:
    """The path of least density along *cond*, the other channel, near the
    *straight* threshold on *values* (see the module notes).

    hold : None, or a function of values of the other channel, True where the
           threshold keeps its height. Without it the path as a whole keeps
           the height of the straight threshold.

    Returns (knots, note) as ag_core.fit_sloped_threshold."""
    v, c = np.asarray(values, dtype=float), np.asarray(cond, dtype=float)
    ok = np.isfinite(v) & np.isfinite(c)
    v, c = v[ok], c[ok]
    if len(v) < MIN_PATH_EVENTS:
        return None, (f"{len(v)} events are too few for a curved threshold (at least "
                      f"{MIN_PATH_EVENTS} needed); a straight threshold was used")
    grid = GRID_LO + GRID_STEP * np.arange(GRID_N)
    lo, hi = np.quantile(c, [BODY, 1.0 - BODY])
    along = np.flatnonzero((grid >= lo) & (grid <= hi))[::EVERY]
    near = np.flatnonzero(np.abs(grid - straight) <= REACH)
    if len(along) < 4 or len(near) < 3:
        return None, ("the cells do not spread along the other channel; a straight threshold "
                      "was used")

    def binned(x):
        return np.clip(np.floor((x - GRID_LO) / GRID_STEP + 0.5), 0, GRID_N - 1).astype(int)

    counts = np.bincount(binned(v) * GRID_N + binned(c), minlength=GRID_N ** 2)
    density = _smoothed(_smoothed(counts.reshape(GRID_N, GRID_N), SMOOTH_SEPARATION, 0),
                        SMOOTH_OTHER, 1)[:, along]
    at = grid[near]
    off = at - straight
    middle = int(np.argmin(np.abs(off)))
    held = np.zeros(len(along), dtype=bool) if hold is None else np.asarray(hold(grid[along]))
    cost = np.empty((len(near), len(along)))
    for j in range(len(along)):
        d = density[near, j] / max(float(density[:, j].max()), 1e-12)
        d[middle:] = density_on_the_way(d[middle:])
        d[middle::-1] = density_on_the_way(d[middle::-1])
        events = float(density[:, j].sum())
        cost[:, j] = (events / (events + FEW) * np.sqrt(d) + LEAVE * (off / REACH) ** 2
                      + (1000.0 * off ** 2 if held[j] else 0.0))
    turn = BEND * (at[:, None] - at[None, :]) ** 2
    best = cost[:, 0]
    came_from = np.zeros(cost.shape, dtype=int)
    for j in range(1, len(along)):
        total = turn + best[None, :]
        came_from[:, j] = np.argmin(total, axis=1)
        best = total[np.arange(len(near)), came_from[:, j]] + cost[:, j]
    path = np.empty(len(along), dtype=int)
    path[-1] = int(np.argmin(best))
    for j in range(len(along) - 1, 0, -1):
        path[j - 1] = came_from[path[j], j]
    moved = _smoothed(off[path], 2, 0, 'nearest')
    if hold is None:
        beside = c[np.abs(v - straight) <= REACH]
        if len(beside):
            moved = moved - float(np.mean(np.interp(beside, grid[along], moved)))
    else:
        moved[held] = 0.0
    return np.column_stack([grid[along], straight + np.clip(moved, -REACH, REACH)]), ''
