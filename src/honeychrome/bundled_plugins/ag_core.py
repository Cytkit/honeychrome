"""
ag_core.py — automated gating engine shared by the gating plugins
=================================================================

Pure computation, no Qt: gate threshold algorithms, boundary calculation,
gate application, population statistics, and the ``.agmodel`` file format.
Used by the Gating Model Builder (training) and Automated Gating
(application) plugins. The file name does not end in ``_tab.py``, so the
plugin loader does not treat it as a tab.

The gate algorithms are ported from the AutoGating R package
(MIT licence, © 2026 Oliver Burton).

Data conventions
----------------
* Event arrays are already transformed (logicle etc.), one column per
  channel; ``channel_index`` maps channel name → column.
* A gate definition (``gate_def``) is a dict with ``gate_name``,
  ``gate_type`` (``singlets``, ``1dsep``, ``2dsep``, ``free``,
  ``replicate``), ``gate_marker_x``/``gate_marker_y``, ``parent_gate``,
  ``parent_popul``, ``populations`` ({name: {label, label_pos, region}}),
  ``algorithm``, ``gate_param``, ``stats_parent`` and ``origin_gate``.
* Boundaries are ``{gate_name: {pop_name: entry}}``. Each entry has a
  display polygon ``boundary``, ``threshold_x``/``threshold_y`` for
  threshold gates, a ``region`` saying which side of the thresholds the
  population lies on, and ``n_events``/``fraction`` from the data it was
  computed on.
* A ``1dsep`` gate separates on ``gate_marker_x``; ``gate_marker_y`` is the
  view channel it is drawn against (None: a histogram of the separation
  channel). ``sep_axis`` ('x' or 'y') is the plot axis the separation
  channel is drawn on (see ``plot_channels``).
* A threshold can be sloped (``boundary_shape``, see BOUNDARY_SHAPES): its
  value then depends on the other plot channel (a 1dsep gate's view
  channel, the other marker of a 2dsep gate). Its boundary entries hold
  ``curve_x`` / ``curve_y``: knots ``[[c, t], ...]`` in ascending ``c``,
  where ``c`` is the other channel's value and ``t`` the threshold there,
  joined by straight lines and flat beyond the first and last knots.
  ``threshold_x`` / ``threshold_y`` then hold the first knot's threshold.
* A threshold gate axis whose algorithm is ``replicate`` takes its
  threshold from elsewhere (``gate_param['replicate_x']`` /
  ``['replicate_y']``): ``{'gate': name}`` copies the threshold another gate
  has on the same channel; ``{'population': 'gate/pop', 'algorithm': a}``
  calculates it with algorithm *a* on the events of that population, which
  is usually marked as a reference population (``populations[pop]
  ['reference']``): one whose biology is known and whose events are
  plentiful, so its positive/negative boundary can be transferred.
  ``populations[pop]['anchor']`` marks the anchor population
  (``anchor_population``): the default reference of replicated thresholds
  in the Gating Model Builder and the default abundance anchor of
  enrichment analysis.
* An imported gate's ``template`` may hold its shapes as drawn: entries
  with ``shape_channels`` (the channels of the plot it was drawn on) and a
  closed ``boundary`` polygon, or a ``range`` for a 1-D shape. While the
  gate's algorithm is ``imported`` these shapes are applied exactly; the
  gate's type, regions and ``proposed_algorithm`` describe the trainable
  gate it converts to.

Threshold gates are open-ended: a population is every event on its side of
the thresholds, however far outside the display range. Polygon gates
(``singlets``, ``free``) and shapes as drawn contain the events inside their
polygon or range; when display limits are given, events beyond them are
tested where the plots show them, on the axis edge, so a shape drawn up to
an axis includes the off-scale events past it.

Model application modes
-----------------------
``fixed``        — apply the stored boundaries as they are.
``recalculate``  — re-run the gate's algorithm on each sample, keep the
                   stored boundary as a reference, and flag (or replace)
                   results that move further than ``drift_limit``.
"""

from __future__ import annotations

import functools
import hashlib
import heapq
import json
import logging
import math
import pickle
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

_LOG_ROOT = 'honeychrome.plugins.autogating'
_log_configured = False


def get_logger(module_name: str) -> logging.Logger:
    """Logger under the automated-gating plugins' root logger.

    The level comes from the HONEYCHROME_AG_LOGLEVEL environment variable
    (default INFO). A stdout handler is added unless the host application
    already configured one for this branch.
    """
    global _log_configured
    if not _log_configured:
        import os
        import sys
        root = logging.getLogger(_LOG_ROOT)
        level = os.environ.get('HONEYCHROME_AG_LOGLEVEL', 'INFO').upper()
        root.setLevel(getattr(logging, level, logging.INFO))
        if not root.handlers:
            handler = logging.StreamHandler(stream=sys.stdout)
            handler.setFormatter(logging.Formatter('[AutoGating %(levelname)s] %(message)s'))
            root.addHandler(handler)
            root.propagate = False
        _log_configured = True
    short = module_name.rsplit('.', 1)[-1] if module_name else 'plugin'
    return logging.getLogger(f'{_LOG_ROOT}.{short}')


log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

GATE_TYPES: tuple[str, ...] = ('singlets', '1dsep', '2dsep', 'free', 'replicate')
THRESHOLD_TYPES = frozenset({'1dsep', '2dsep'})
POLYGON_TYPES = frozenset({'singlets', 'free'})

# 'imported' keeps the boundary stored in the gate definition's ``template``
# (e.g. a gate imported from a FlowJo workspace) instead of calculating one.
ALGORITHM_IMPORTED = 'imported'

# 'replicate' takes a threshold from another gate or a reference population.
ALGORITHM_REPLICATE = 'replicate'
# 'upper_edge': the upper edge of cells that are nearly all negative.
ALGORITHM_UPPER_EDGE = 'upper_edge'

# Offered in order of preference.
ALGORITHMS_BY_GATE_TYPE: dict[str, list[str]] = {
    'singlets':  ['singlets', 'singlets_mixture', ALGORITHM_IMPORTED],
    '1dsep':     ['mixture', 'tail', ALGORITHM_REPLICATE, 'otsu', 'bimodal', 'kde_min',
                  'blend', 'robust_tail', 'positive_tail', ALGORITHM_UPPER_EDGE, ALGORITHM_IMPORTED],
    '2dsep':     ['mixture', 'tail', ALGORITHM_REPLICATE, 'otsu', 'bimodal', 'kde_min',
                  'blend', 'robust_tail', 'positive_tail', ALGORITHM_UPPER_EDGE, ALGORITHM_IMPORTED],
    'free':      ['cells', 'landmarks', 'lymphocytes', 'not_debris', 'all', ALGORITHM_IMPORTED],
    'replicate': ['replicate'],
}
# Algorithms that calculate a threshold from data (replicate sources use one),
# in order of preference.
THRESHOLD_ALGORITHMS = ('mixture', 'tail', 'otsu', 'bimodal', 'kde_min', 'blend',
                        'robust_tail', 'positive_tail', ALGORITHM_UPPER_EDGE)
# Algorithms that place the threshold at a tail fraction (gate_param
# 'tail_fraction') of a population.
TAIL_ALGORITHMS = frozenset({'tail', 'robust_tail', 'positive_tail', 'blend',
                             ALGORITHM_UPPER_EDGE})

# Colour (RGB) of each algorithm: its name in algorithm pickers and its
# threshold or boundary on review plots.
ALGORITHM_COLOURS: dict[str, tuple] = {
    'mixture':           (142, 68, 173),
    'tail':              (220, 110, 0),
    'blend':             (100, 80, 200),
    'robust_tail':       (190, 60, 30),
    'positive_tail':     (90, 130, 20),
    ALGORITHM_UPPER_EDGE: (20, 110, 170),
    ALGORITHM_REPLICATE: (30, 100, 220),
    'otsu':              (0, 140, 140),
    'bimodal':           (200, 40, 120),
    'kde_min':           (140, 95, 40),
    ALGORITHM_IMPORTED:  (30, 160, 50),
}
DEFAULT_ALGORITHM_COLOUR = (30, 160, 50)


def algorithm_colour(algorithm: str | None) -> tuple:
    """RGB colour of an algorithm (see ALGORITHM_COLOURS)."""
    return ALGORITHM_COLOURS.get(algorithm or '', DEFAULT_ALGORITHM_COLOUR)


def default_axis_lo(algorithm: str | None) -> float:
    """Default lower crop (``axis_lo``) of a threshold calculation.

    ``tail``, ``robust_tail``, ``blend`` and ``upper_edge`` measure the
    negative population, so cropping the bottom of the axis would
    trim the very events they need; they start uncropped. Other algorithms
    crop the lowest 1% of the range.
    """
    return 0.0 if algorithm in ('tail', 'robust_tail', 'blend', ALGORITHM_UPPER_EDGE) else 0.01

MODEL_FORMAT_VERSION = 2
DEFAULT_TAIL_FRACTION = 0.0001
# Calculated thresholds are multiplied by this factor in raw (untransformed)
# units: 2 doubles the threshold intensity, 0.5 halves it.
DEFAULT_THRESHOLD_FACTOR = 1.0
THRESHOLD_FACTOR_RANGE = (0.01, 100.0)
DEFAULT_EDGE_DENSITY = 0.002        # cells: density fall-off, fraction of the peak
CELL_SIDE_CELLS = 'cells'           # cells: keep the events above the debris cut
CELL_SIDE_DEBRIS = 'debris'         # cells: keep the events below it
DEFAULT_DEBRIS_ALGORITHM = 'mixture'  # cells: threshold algorithm of the debris cut
DEFAULT_DEBRIS_MAX_DENSITY = 0.5     # debris cut: highest density at the algorithm's cut, fraction of the cells' peak
DEFAULT_DEBRIS_MIXTURE_COMPONENTS = 3  # debris cut: mixture components (debris, dead cells, cells)
DEFAULT_DEBRIS_MIXTURE_CUT = 'upper'   # debris cut: mixture crossover between the two highest components
SCALE_TOP = 1.0                      # top of scale on the display scale (the instrument's T)
DEFAULT_DEBRIS_VALLEY_MAX = 0.5      # debris cut: highest valley density, fraction of the lower peak
# not_debris: mixture components tried on log forward + log side scatter, and
# how far (log10 units) below the main cell component a component's mean must
# lie to count as debris.
NOT_DEBRIS_MAX_COMPONENTS = 5
DEFAULT_DEBRIS_GAP = 0.8
# not_debris: weight of forward scatter in the curve FSC^w x SSC^(2-w) =
# constant (1: equal weights; towards 2 the curve becomes a forward-scatter
# cut, towards 0 a side-scatter cut), and its allowed range.
DEFAULT_DEBRIS_FSC_WEIGHT = 1.0
DEBRIS_FSC_WEIGHT_RANGE = (0.25, 1.75)
# singlets_mixture: mixture components tried on log(height / area); a
# component is a singlet population when it holds at least
# SINGLET_MIN_WEIGHT of the events and its ratio is within a factor
# SINGLET_RATIO_STEP of the largest population's (doublets sit near half).
SINGLET_MAX_COMPONENTS = 4
SINGLET_MIN_WEIGHT = 0.05
SINGLET_RATIO_STEP = 1.4
# Events the scatter mixtures are fitted on (a seeded subsample).
SCATTER_FIT_EVENTS = 20000
# Tail fraction of kde_min's fallback when the density has a single peak.
KDE_MIN_FALLBACK_TAIL = 0.01
# The tail algorithm takes as the negative population the tallest density
# peak in the lower TAIL_PEAK_WINDOW of the values' range (after the
# axis_lo/axis_hi crop), so a positive population larger than the negatives
# (CD4 T cells outnumbering CD8 and DN cells on CD4) is not mirrored instead.
# A peak counts when its density reaches TAIL_PEAK_MIN of the highest; with
# none in that window, the highest density is the negatives' peak.
TAIL_PEAK_WINDOW = 0.5
TAIL_PEAK_MIN = 0.05
# blend: the weight of the mixture threshold is a logistic curve of the
# separation of its two components (Ashman's D), one half at
# BLEND_SEPARATION and rising over a width of BLEND_WIDTH; 0 when a
# component holds less than BLEND_MIN_WEIGHT of the events.
BLEND_SEPARATION = 1.25
BLEND_WIDTH = 0.25
BLEND_MIN_WEIGHT = 0.05
# Dim cells beside bright ones (gate_param 'mixture_cut' MIXTURE_CUT_SEPARATE
# and 'lower_on_positive'; e.g. tissue macrophages, which carry less CD45
# than other leukocytes). Distances between two mixture components are in
# mean standard deviations: at least DIM_MARKER_SEPARATION for the marker
# that shows the dim cells, DIM_SEPARATION between dim and bright cells, with
# at least DIM_MIN_WEIGHT of the cells in each. The lower threshold lies
# DIM_SPREADS spreads below the lowest density peak (of at least DIM_PEAK of
# the highest) of at least DIM_MIN_EVENTS marked cells; without separate
# populations, DIM_BELOW of the other cells lie below the threshold.
MIXTURE_CUT_SEPARATE = 'separate'
DIM_MARKER_SEPARATION = 3.0
DIM_SEPARATION = 2.5
DIM_MIN_EVENTS = 50
DIM_MIN_WEIGHT = 0.02
DIM_PEAK = 0.1
DIM_SPREADS = 3.0
DIM_BELOW = 0.02
# Naive cells beside memory cells (gate_param 'mixture_cut' MIXTURE_CUT_NAIVE;
# CD44 on the CD62L+ T cells, see threshold_naive). At least NAIVE_MIN_EVENTS
# cells on the side with the naive ones. Density peaks count from NAIVE_PEAK of
# the highest among these cells and NAIVE_OTHER_PEAK among the others; with fewer
# cells than NAIVE_PEAK_EVENTS / NAIVE_PEAK, a memory peak counts from the share
# NAIVE_PEAK_EVENTS / cells, so that a few stray cells do not make one. The
# naive peak lies NAIVE_BELOW spreads of the memory cells below theirs and
# reaches NAIVE_MAIN of the highest such peak; at most NAIVE_TAIL of the naive
# cells lie beyond the threshold. NAIVE_GROUPS: place of the upper mixture
# component between the naive (0) and the memory peak (1) up to which the edge
# of the naive cells, and from which the mixture, is used.
MIXTURE_CUT_NAIVE = 'naive'
NAIVE_MIN_EVENTS = 50
NAIVE_PEAK = 0.05
NAIVE_OTHER_PEAK = 0.25
NAIVE_PEAK_EVENTS = 100
NAIVE_BELOW = 2.0
NAIVE_MAIN = 0.5
NAIVE_TAIL = 0.01
NAIVE_GROUPS = (0.4, 0.6)
# Upper edge of cells that hardly carry a marker (threshold_upper_edge), and the
# naive T cells for activation markers (ag_expression.naive_threshold).
# EDGE_TAIL: smallest share of the cells beyond the edge. Density peaks count
# from EDGE_PEAK of the highest; two are two groups of cells where the density
# between them falls below EDGE_VALLEY of the lower one and each side holds
# EDGE_GROUP of the cells. At least EDGE_MIN_EVENTS naive
# cells, with a note below EDGE_FEW_EVENTS. A threshold EDGE_CARRIED above that
# of the naive cells of the other lineage means that naive cells carry the
# marker.
EDGE_TAIL = 1e-3
EDGE_PEAK = 0.05
EDGE_VALLEY = 0.8
EDGE_GROUP = 0.1
EDGE_MIN_EVENTS = 100
EDGE_FEW_EVENTS = 500
EDGE_CARRIED = 0.08
NO_NAIVE_CELLS = ("no clear naive cells on the side given by the other marker; threshold "
                  "calculated on all cells")
MODE_FIXED = 'fixed'
MODE_RECALCULATE = 'recalculate'
APPLICATION_MODES = (MODE_FIXED, MODE_RECALCULATE)
DEFAULT_DRIFT_LIMIT = 0.05
MIN_EVENTS = 10
# Above this many events, kernel densities are computed from finely binned
# events (see _kde_grid) instead of summing one kernel per event.
KDE_EXACT_MAX_EVENTS = 20_000

# Densities and split boundaries kept for the same events (see _remembered).
KDE_CACHE_SIZE = 512
SLOPE_CACHE_SIZE = 256

# Shape of a threshold (gate_param 'boundary_shape' of a 1dsep gate,
# 'boundary_shape_x' / 'boundary_shape_y' of a 2dsep gate): one value
# ('straight'), or a line along the other plot channel ('sloped') that follows
# the upper edge of the negative population. See fit_sloped_threshold.
BOUNDARY_STRAIGHT = 'straight'
BOUNDARY_SLOPED = 'sloped'
BOUNDARY_SHAPES = (BOUNDARY_STRAIGHT, BOUNDARY_SLOPED)
SLOPED_SHAPES = frozenset({BOUNDARY_SLOPED})
# The edge is traced over the main body of the negative population on
# the other channel, between its quantiles DEFAULT_SLOPE_BODY and
# 1 − DEFAULT_SLOPE_BODY (gate_param 'slope_body'), in DEFAULT_SLOPE_SLICES
# slices of equal width ('slope_slices'), each with at least
# DEFAULT_SLOPE_MIN_EVENTS negative events ('slope_min_events'); at least
# SLOPE_MIN_SLICES slices are needed. How far from their peak the negatives end
# follows from the tail fraction (gate_param 'tail_fraction', per axis on a
# 2dsep gate; default DEFAULT_TAIL_FRACTION), whatever the gate's algorithm.
DEFAULT_SLOPE_BODY = 0.02
DEFAULT_SLOPE_SLICES = 20
DEFAULT_SLOPE_MIN_EVENTS = 50
SLOPE_MIN_SLICES = 4
# The traced edge is smoothed by LOWESS over this fraction of the slices,
# extended past each end of the main body by SLOPE_EXTEND of its width along
# its end slope, and held flat (capped) beyond that.
SLOPE_SMOOTH_FRACTION = 0.5
SLOPE_EXTEND = 0.05
# Which events are the negatives traced (gate_param 'slope_negatives'):
# SLOPE_NEGATIVES_MAIN, the population below the straight threshold; or
# SLOPE_NEGATIVES_RARE, for positives too rare to form a population of
# their own, every population with a density peak in a slice, of which the
# one furthest up the separation channel is traced (a spillover stream
# drifting beside the main population counts as negative). A peak counts
# when its density reaches SLOPE_RARE_PEAK of the slice's highest peak.
# The rare-population boundary is never inside that population's own upper
# edge, so a stream that trails further up than down stays negative; that
# upper edge is looked for no further from the peak than SLOPE_RARE_SKEW
# times the mirrored edge's distance, so a rare positive event beside the
# stream is not taken for its edge. Above
# its top knot on the other channel it closes off: a step to
# SLOPE_CLOSE_MARGIN of the separation channel's axis span past its upper
# limit, so the positive side ends in a horizontal edge there (as a gate
# drawn under a diagonal stream does) instead of running on as a vertical
# line beside the stream's brightest, most variable end.
SLOPE_NEGATIVES_MAIN = 'main'
SLOPE_NEGATIVES_RARE = 'rare'
# SLOPE_NEGATIVES_SPLIT sets a threshold on the cells negative and on the cells
# positive for the other channel's marker and joins the two
# (fit_split_threshold); SLOPE_NEGATIVES_AUTO does the same where both sides
# show the negatives, and follows the gap between the populations elsewhere.
# SLOPE_NEGATIVES_GAP always follows the gap: the threshold is calculated
# straight and then bent along it (ag_density_path.density_path).
SLOPE_NEGATIVES_SPLIT = 'split'
SLOPE_NEGATIVES_AUTO = 'auto'
SLOPE_NEGATIVES_GAP = 'gap'
SLOPE_NEGATIVES = (SLOPE_NEGATIVES_MAIN, SLOPE_NEGATIVES_RARE, SLOPE_NEGATIVES_SPLIT,
                   SLOPE_NEGATIVES_AUTO, SLOPE_NEGATIVES_GAP)
DEFAULT_SLOPE_NEGATIVES = SLOPE_NEGATIVES_MAIN
SLOPE_RARE_PEAK = 0.05
SLOPE_CLOSE_MARGIN = 0.05
SLOPE_RARE_SKEW = 2.0
# With SLOPE_NEGATIVES_AUTO the two thresholds lie between SLOPE_FALL times
# the negatives' spread below and SLOPE_AUTO_RISE times above the straight
# threshold, and the negatives' peak above the split within SLOPE_AUTO_SHIFT
# times it of the peak of all negatives.
SLOPE_FALL = 1.0
SLOPE_AUTO_RISE = 1.5
SLOPE_AUTO_SHIFT = 1.0
# Events the densest point of a side is found on, and knots of the bend above
# the upper point of a split boundary.
SLOPE_DENSITY_EVENTS = 20_000
SLOPE_EASE_POINTS = 12
# Groups of cells negative for both markers (dimmest_peak): smallest share of the
# cells in one, and highest density between two as a share of the lower peak.
SLOPE_GROUP_SHARE = 0.1
SLOPE_GROUP_VALLEY = 0.8
# Points along a sloped threshold when it is drawn or exported.
CURVE_POINTS = 64
# Exported polygons of sloped thresholds reach this many axis spans past the
# boundary's own range, so they stay open-ended in practice.
EXPORT_SPAN_MARGIN = 100.0

REGION_BELOW = 'below'
REGION_ABOVE = 'above'
REGION_INSIDE = 'inside'
REGION_OUTSIDE = 'outside'          # polygon gates: the events the polygon leaves out
QUADRANT_REGIONS = ('x-y-', 'x+y-', 'x-y+', 'x+y+')
REGION_JOIN = '|'


def region_quadrants(region: str | None) -> tuple:
    """Quadrants of a 2dsep region, in QUADRANT_REGIONS order. A region is
    one quadrant ('x+y-') or several joined with '|' ('x-y-|x-y+' is the
    whole x- side; three quadrants make an L shape)."""
    parts = set(str(region or '').split(REGION_JOIN))
    return tuple(q for q in QUADRANT_REGIONS if q in parts)


def join_quadrants(quadrants) -> str:
    """Region string of a set of quadrants (see region_quadrants)."""
    parts = set(quadrants)
    return REGION_JOIN.join(q for q in QUADRANT_REGIONS if q in parts)


def region_sign(region: str | None, axis: str) -> str | None:
    """'+' or '-' when every quadrant of a 2dsep region lies on that side
    of the *axis* ('x' or 'y') threshold, else None."""
    k = 1 if axis == 'x' else 3
    signs = {q[k] for q in region_quadrants(region)}
    return signs.pop() if len(signs) == 1 else None


def quadrant_mask(region: str | None, above_x: np.ndarray, above_y: np.ndarray) -> np.ndarray:
    """Events of a 2dsep region given which events are at or above each
    threshold."""
    out = np.zeros(len(above_x), dtype=bool)
    for q in region_quadrants(region):
        mx = above_x if q[1] == '+' else ~above_x
        my = above_y if q[3] == '+' else ~above_y
        out |= mx & my
    return out


def threshold_sides(gate_def: dict, axis: str) -> set:
    """Sides ('-', '+') of the other axis on which a 2dsep gate's threshold
    on *axis* ('x' or 'y') separates two populations, or a population from
    none (a joined region needs it on one side only)."""
    owner = {}
    for pop, region in population_regions(gate_def).items():
        for q in region_quadrants(region):
            owner[q] = pop
    out = set()
    for s in '-+':
        pair = (f'x-y{s}', f'x+y{s}') if axis == 'x' else (f'x{s}y-', f'x{s}y+')
        if owner.get(pair[0]) != owner.get(pair[1]):
            out.add(s)
    return out


def region_polygon(region: str | None, tx: float, ty: float, x_lo: float, x_hi: float,
                   y_lo: float, y_hi: float) -> list:
    """Closed outline of a 2dsep region's quadrants within the limits: a
    rectangle for one quadrant or a side, an L for three quadrants, two
    rectangles meeting at the threshold crossing for opposite quadrants."""
    quads = set(region_quadrants(region))
    xs = {'-': (x_lo, tx), '+': (tx, x_hi)}
    ys = {'-': (y_lo, ty), '+': (ty, y_hi)}
    if len(quads) == 4:
        return _rect(x_lo, x_hi, y_lo, y_hi)
    if len(quads) == 1:
        q = next(iter(quads))
        return _rect(*xs[q[1]], *ys[q[3]])
    if len(quads) == 2:
        sx, sy = {q[1] for q in quads}, {q[3] for q in quads}
        if len(sx) == 1:
            return _rect(*xs[sx.pop()], y_lo, y_hi)
        if len(sy) == 1:
            return _rect(x_lo, x_hi, *ys[sy.pop()])
        a, b = sorted(quads)
        ra, rb = _rect(*xs[a[1]], *ys[a[3]]), _rect(*xs[b[1]], *ys[b[3]])
        return _opposite_outline(ra, rb, tx, ty)
    missing = (set(QUADRANT_REGIONS) - quads).pop() if len(quads) == 3 else None
    if missing is None:
        return []
    cx = x_lo if missing[1] == '-' else x_hi
    cy = y_lo if missing[3] == '-' else y_hi
    ox = x_hi if missing[1] == '-' else x_lo
    oy = y_hi if missing[3] == '-' else y_lo
    pts = [[tx, cy], [ox, cy], [ox, oy], [cx, oy], [cx, ty], [tx, ty], [tx, cy]]
    return [[float(a), float(b)] for a, b in pts]


def _opposite_outline(ra: list, rb: list, tx: float, ty: float) -> list:
    """Outline of two rectangles touching only at (tx, ty), traced through
    that point."""
    def from_corner(r):
        pts = r[:-1]
        k = min(range(len(pts)), key=lambda i: abs(pts[i][0] - tx) + abs(pts[i][1] - ty))
        return pts[k:] + pts[:k]
    a, b = from_corner(ra), from_corner(rb)
    pts = a + [a[0]] + b[1:] + [b[0]]
    return [[float(x), float(y)] for x, y in pts]

ALWAYS_EXCLUDED_CHANNELS = frozenset({'Time', 'ribbon', 'event_id'})


def default_populations_for_type(gate_type: str) -> dict:
    """Default populations for a new gate, with their regions."""
    if gate_type == '1dsep':
        return {
            'neg': {'label': 'neg', 'label_pos': 1, 'region': REGION_BELOW},
            'pos': {'label': 'pos', 'label_pos': 2, 'region': REGION_ABOVE},
        }
    if gate_type == '2dsep':
        return {
            'DN': {'label': 'DN', 'label_pos': 3, 'region': 'x-y-'},
            'X+': {'label': 'X+', 'label_pos': 4, 'region': 'x+y-'},
            'Y+': {'label': 'Y+', 'label_pos': 1, 'region': 'x-y+'},
            'DP': {'label': 'DP', 'label_pos': 2, 'region': 'x+y+'},
        }
    if gate_type in POLYGON_TYPES:
        return {'in': {'label': 'in', 'label_pos': 1, 'region': REGION_INSIDE}}
    return {}


def axis_algorithm(gate_def: dict, axis: str) -> str:
    """Algorithm of one axis ('x' or 'y') of a threshold gate: the per-axis
    ``algorithm_x``/``algorithm_y`` of a 2dsep gate, else the gate's."""
    default = gate_def.get('algorithm') or 'tail'
    if gate_def.get('gate_type') != '2dsep':
        return default
    return (gate_def.get('gate_param') or {}).get(f'algorithm_{axis}') or default


def threshold_axes(gate_def: dict) -> tuple:
    """The data axes a threshold gate separates on: ('x',) or ('x', 'y')."""
    return ('x', 'y') if gate_def.get('gate_type') == '2dsep' else ('x',)


def axis_channel(gate_def: dict, axis: str):
    return gate_def.get('gate_marker_x' if axis == 'x' else 'gate_marker_y')


# ---------------------------------------------------------------------------
# Sloped thresholds
# ---------------------------------------------------------------------------

def boundary_shape_key(gate_def: dict, axis: str) -> str:
    """gate_param key holding the shape of one axis's threshold."""
    return f'boundary_shape_{axis}' if gate_def.get('gate_type') == '2dsep' else 'boundary_shape'


def condition_channel(gate_def: dict, axis: str):
    """The channel a sloped threshold on *axis* changes with: the other plot
    channel (a 1dsep gate's view channel), or None for a histogram."""
    return gate_def.get('gate_marker_y' if axis == 'x' else 'gate_marker_x')


def boundary_shape(gate_def: dict, axis: str = 'x') -> str:
    """Shape of the threshold on *axis* (see BOUNDARY_SHAPES). Always
    straight for gates other than threshold gates, for imported gates and
    for a 1dsep gate drawn as a histogram."""
    if gate_def.get('gate_type') not in THRESHOLD_TYPES \
            or gate_def.get('algorithm') == ALGORITHM_IMPORTED \
            or axis not in threshold_axes(gate_def) or not condition_channel(gate_def, axis):
        return BOUNDARY_STRAIGHT
    shape = (gate_def.get('gate_param') or {}).get(boundary_shape_key(gate_def, axis))
    if shape in ('hinge', 'curve'):
        # Names used by an earlier form of the sloped threshold.
        shape = BOUNDARY_SLOPED
    return shape if shape in BOUNDARY_SHAPES else BOUNDARY_STRAIGHT


def sloped_axes(gate_def: dict) -> tuple:
    """The axes of a threshold gate whose threshold is sloped."""
    return tuple(a for a in threshold_axes(gate_def) if boundary_shape(gate_def, a) in SLOPED_SHAPES)


def entry_curve(entry: dict | None, axis: str) -> np.ndarray | None:
    """Knots (k × 2, ascending in the other channel) of a boundary entry's
    sloped threshold on *axis*, or None when that threshold is straight."""
    knots = np.asarray((entry or {}).get(f'curve_{axis}') or [], dtype=float)
    if knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2:
        return None
    return knots[np.argsort(knots[:, 0], kind='stable')]


def curve_values(knots: np.ndarray, c) -> np.ndarray:
    """Threshold of a sloped threshold at the other channel's values *c*:
    straight lines between knots, flat beyond the outermost ones."""
    return np.interp(np.asarray(c, dtype=float), knots[:, 0], knots[:, 1])


def clean_knots(points) -> list:
    """Knots from points [[c, t], ...]: finite, in ascending c, one per c
    (the mean threshold of repeated values)."""
    pts = np.asarray(points if points is not None else [], dtype=float).reshape(-1, 2)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if not len(pts):
        return []
    cs, inverse = np.unique(pts[:, 0], return_inverse=True)
    ts = np.bincount(inverse, weights=pts[:, 1]) / np.bincount(inverse)
    return [[float(c), float(t)] for c, t in zip(cs, ts)]


def threshold_function(knots: np.ndarray | None, constant: float):
    """f(values of the other channel) -> threshold: a sloped threshold, or a
    constant. ``f.breaks`` holds the other channel's values at the knots,
    where the outline of a sloped threshold must have a vertex."""
    if knots is None:
        def f(c):
            return np.full(np.shape(c), float(constant), dtype=float)
        f.breaks = np.empty(0)
    else:
        def f(c):
            return curve_values(knots, c)
        f.breaks = knots[:, 0].copy()
    return f


def curve_points(knots: np.ndarray, lo: float, hi: float,
                 n: int = CURVE_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """(other channel values, thresholds) along a sloped threshold from *lo*
    to *hi* on the other channel: *n* even steps plus the knots between."""
    lo, hi = float(min(lo, hi)), float(max(lo, hi))
    c = np.linspace(lo, hi, max(int(n), 2))
    inner = knots[(knots[:, 0] > lo) & (knots[:, 0] < hi), 0]
    c = np.unique(np.concatenate([c, inner]))
    return c, curve_values(knots, c)


def threshold_crossing(fx, fy, x_lo: float, x_hi: float, y_lo: float, y_hi: float,
                       n: int = 1024) -> tuple[float, float]:
    """Point where the x threshold (x = fx(y)) meets the y threshold
    (y = fy(x)) within the limits, or the closest point to a meeting when
    they do not meet there."""
    ys = np.linspace(y_lo, y_hi, n)
    xs = fx(ys)
    g = fy(xs) - ys
    change = np.flatnonzero(np.signbit(g[:-1]) != np.signbit(g[1:]))
    if len(change):
        i = int(change[0])
        denom = g[i] - g[i + 1]
        frac = float(g[i] / denom) if denom != 0 else 0.0
        y = float(ys[i] + frac * (ys[i + 1] - ys[i]))
    else:
        y = float(ys[int(np.argmin(np.abs(g)))])
    return float(fx(np.array([y]))[0]), y


def threshold_steps(f, a: float, b: float, n: int = CURVE_POINTS) -> np.ndarray:
    """Values of the other channel from *a* to *b* (in that order) at which
    to draw the threshold function *f*: *n* even steps plus its breaks
    between them."""
    lo, hi = min(a, b), max(a, b)
    breaks = np.asarray(getattr(f, 'breaks', []), dtype=float)
    v = np.unique(np.concatenate([np.linspace(lo, hi, n), breaks[(breaks > lo) & (breaks < hi)]]))
    return v if a <= b else v[::-1]


def _line_along_x_threshold(fx, y0: float, y1: float) -> list:
    ys = threshold_steps(fx, y0, y1)
    return [[float(x), float(y)] for x, y in zip(fx(ys), ys)]


def _line_along_y_threshold(fy, x0: float, x1: float) -> list:
    xs = threshold_steps(fy, x0, x1)
    return [[float(x), float(y)] for x, y in zip(xs, fy(xs))]


def _close_outline(pts: list) -> list:
    if pts and pts[0] != pts[-1]:
        pts = pts + [list(pts[0])]
    return pts


def sloped_region_polygon(region: str | None, fx, fy, x_lo: float, x_hi: float,
                          y_lo: float, y_hi: float) -> list:
    """Closed outline of a 2dsep region whose thresholds may be sloped:
    *fx* gives the x threshold at each y, *fy* the y threshold at each x
    (see _threshold_function). Shaped as region_polygon: one quadrant, a
    side, an L of three quadrants, or two opposite quadrants traced through
    the crossing of the thresholds."""
    quads = set(region_quadrants(region))
    if not quads:
        return []
    if len(quads) == 4:
        return _rect(x_lo, x_hi, y_lo, y_hi)
    cx, cy = threshold_crossing(fx, fy, x_lo, x_hi, y_lo, y_hi)
    x_end = {'-': x_lo, '+': x_hi}
    y_end = {'-': y_lo, '+': y_hi}

    def quadrant(q):
        xe, ye = x_end[q[1]], y_end[q[3]]
        pts = _line_along_x_threshold(fx, cy, ye) + [[xe, ye]] \
            + _line_along_y_threshold(fy, xe, cx)
        return _close_outline(pts)

    if len(quads) == 1:
        return quadrant(next(iter(quads)))
    if len(quads) == 2:
        sx, sy = {q[1] for q in quads}, {q[3] for q in quads}
        if len(sx) == 1:
            xe = x_end[sx.pop()]
            return _close_outline(_line_along_x_threshold(fx, y_lo, y_hi) + [[xe, y_hi], [xe, y_lo]])
        if len(sy) == 1:
            ye = y_end[sy.pop()]
            return _close_outline(_line_along_y_threshold(fy, x_lo, x_hi) + [[x_hi, ye], [x_lo, ye]])
        a, b = sorted(quads)
        return quadrant(a) + quadrant(b)
    missing = (set(QUADRANT_REGIONS) - quads).pop()
    xm, ym = x_end[missing[1]], y_end[missing[3]]
    x_opp = x_hi if xm == x_lo else x_lo
    y_opp = y_hi if ym == y_lo else y_lo
    start = [float(fx(np.array([ym]))[0]), ym]
    pts = [start, [x_opp, ym], [x_opp, y_opp], [xm, y_opp]] \
        + _line_along_y_threshold(fy, xm, cx) + _line_along_x_threshold(fx, cy, ym)
    return _close_outline(pts)


def sloped_line_points(gate_def: dict, entry: dict | None, view_limits) -> tuple | None:
    """(plot x values, plot y values) along a 1dsep gate's sloped threshold
    across its view channel's *view_limits*, in plot coordinates (see
    plot_channels), or None when the threshold is straight."""
    knots = entry_curve(entry, 'x')
    if knots is None or gate_def.get('gate_type') != '1dsep' or view_limits is None:
        return None
    c, t = curve_points(knots, float(view_limits[0]), float(view_limits[1]))
    return (c, t) if separation_axis(gate_def) == 'y' else (t, c)


def sloped_side_polygon(knots: np.ndarray, region: str, t_lo: float, t_hi: float,
                        c_lo: float, c_hi: float) -> list:
    """Closed outline of one side of a sloped 1dsep threshold, in
    (separation channel, view channel) coordinates: the events at or above
    it (*region* REGION_ABOVE) or below it, within the limits."""
    c, t = curve_points(knots, c_lo, c_hi)
    line = [[float(a), float(b)] for a, b in zip(t, c)]
    edge = t_hi if region == REGION_ABOVE else t_lo
    return _close_outline(line + [[edge, float(c[-1])], [edge, float(c[0])]])


def replicate_sources(gate_def: dict) -> dict:
    """{axis: source} for the axes of a threshold gate that replicate a
    threshold (see the module notes); a missing source is None."""
    if gate_def.get('gate_type') not in THRESHOLD_TYPES \
            or gate_def.get('algorithm') == ALGORITHM_IMPORTED:
        return {}
    gp = gate_def.get('gate_param') or {}
    out = {}
    for axis in threshold_axes(gate_def):
        if axis_algorithm(gate_def, axis) == ALGORITHM_REPLICATE:
            src = gp.get(f'replicate_{axis}')
            out[axis] = src if isinstance(src, dict) and (src.get('gate') or src.get('population')) \
                else None
    return out


def source_parts(src: dict | None) -> list[dict]:
    """The parts of a replicate source that name a 'gate' or 'population': the
    source itself and, for a threshold taken from naive T cells
    (ag_expression.naive_threshold), the naive cells of the other lineage
    ('beside') and the source used where naive cells are too few
    ('otherwise')."""
    if not isinstance(src, dict):
        return []
    parts = [src, src.get('beside'), (src.get('otherwise') or {}).get('replicate')]
    return [p for p in parts if isinstance(p, dict)]


def gate_sources(gate_param: dict | None) -> list[dict]:
    """Every part of the settings of a gate that names another 'gate' or
    'population': its replicate sources (source_parts), and the naive cells
    that the gate of transitional B cells is calculated on (ag_outlines)."""
    gp = gate_param or {}
    return [part for key in ('replicate_x', 'replicate_y', 'outline_from') for part in source_parts(gp.get(key))]


def gate_dependencies(gate_def: dict, gates=None) -> set:
    """Names of the gates that must be calculated before *gate_def*: its
    parent, a replicate gate's origin, and the gates or reference
    populations its replicated thresholds and its diagonal outline
    (ag_outlines) come from. *gates*: the model's gate names, for reading
    population keys (see split_population_key)."""
    deps = {d for d in (gate_def.get('parent_gate'), gate_def.get('origin_gate')) if d}
    for src in replicate_sources(gate_def).values():
        for part in source_parts(src):
            if part.get('gate'):
                deps.add(part['gate'])
            elif part.get('population'):
                deps.add(split_population_key(part['population'], gates)[0])
    for part in source_parts((gate_def.get('gate_param') or {}).get('outline_from')):
        if part.get('population'):
            deps.add(split_population_key(part['population'], gates)[0])
    return deps


def reference_populations(gate_defs: list[dict]) -> list[str]:
    """'gate/pop' keys of every population marked as a reference."""
    out = []
    for g in gate_defs:
        for pop, meta in (g.get('populations') or {}).items():
            if (meta or {}).get('reference'):
                out.append(population_key(g['gate_name'], pop))
    return out


ANCHOR_FLAG = 'anchor'


def viability_channels(channels) -> set:
    """Channels whose fluorophore is a viability dye (``is.viability`` in
    Honeychrome's fluorophore database, matched by name and synonyms)."""
    return set(_viability_lookup(tuple(sorted({str(c) for c in channels if c}))))


_VIABILITY_CACHE: dict = {}


def _viability_lookup(channels: tuple) -> tuple:
    if channels in _VIABILITY_CACHE:
        return _VIABILITY_CACHE[channels]
    try:
        from honeychrome.controller_components.label_matching import (
            get_fluorophore_db, match_fluorophore)
        db = get_fluorophore_db()
    except Exception:
        return ()
    viable = {r.get('fluorophore') for r in db
              if str(r.get('is.viability', '')).strip().upper() == 'TRUE'}
    out = tuple(ch for ch in channels if match_fluorophore(ch, db) in viable)
    _VIABILITY_CACHE[channels] = out
    return out


def anchor_population(gate_defs: list[dict], viability=()) -> str | None:
    """'gate/pop' key of the anchor population: the one marked with
    ANCHOR_FLAG; else the viable population of the deepest gate using a
    viability dye channel (its population on the dye's negative side, or
    its only population); else the deepest singlets population; else the
    population labelled 'Cells'. None when there is none of these.
    *viability* names channels labelled as a viability stain whose dye is
    not known as one."""
    for g in gate_defs:
        for pop, meta in (g.get('populations') or {}).items():
            if (meta or {}).get(ANCHOR_FLAG):
                return population_key(g['gate_name'], pop)
    ordered = ordered_gate_defs(gate_defs)
    by_name = gates_by_name(gate_defs)
    depth: dict = {}
    for g in ordered:
        parent = g.get('parent_gate')
        depth[g['gate_name']] = depth.get(parent, -1) + 1 if parent in by_name else 0
    used = set()
    for g in gate_defs:
        used |= set(referenced_channels(g))
    viability = viability_channels(used) | (used & set(viability))

    def deepest(gates):
        return max(gates, key=lambda g: depth.get(g['gate_name'], 0)) if gates else None

    via = deepest([g for g in ordered if viability & set(referenced_channels(g))])
    if via is not None:
        pops = list(population_regions(via).items())
        if len(pops) == 1:
            return population_key(via['gate_name'], pops[0][0])
        dye = next(c for c in referenced_channels(via) if c in viability)
        for pop, region in pops:
            if via.get('gate_type') == '1dsep' and via.get('gate_marker_x') == dye \
                    and region == REGION_BELOW:
                return population_key(via['gate_name'], pop)
            if via.get('gate_type') == '2dsep':
                axis = 'x' if via.get('gate_marker_x') == dye else 'y'
                if region_sign(region, axis) == '-':
                    return population_key(via['gate_name'], pop)
        return population_key(via['gate_name'], pops[0][0])
    singlets = deepest([g for g in ordered if g.get('gate_type') == 'singlets'])
    if singlets is not None:
        return population_key(singlets['gate_name'], next(iter(singlets.get('populations') or {'': 0})))
    for g in ordered:
        for pop, meta in (g.get('populations') or {}).items():
            if str((meta or {}).get('label') or pop).strip().lower() == 'cells':
                return population_key(g['gate_name'], pop)
    return None


def default_algorithm_for_type(gate_type: str) -> str:
    """Starting algorithm for a gate type (``tail`` for threshold gates)."""
    if gate_type in THRESHOLD_TYPES:
        return 'tail'
    if gate_type == 'free':
        return 'all'
    return gate_type


def population_key(gate_name: str, pop_name: str) -> str:
    """Stable identifier of a population across the model: ``gate/pop``."""
    return f"{gate_name}/{pop_name}"


def split_population_key(key: str, gates=None) -> tuple[str, str]:
    """(gate, population) of a population key ``gate/pop``.

    Gate and population names should not contain '/' (see safe_name), but
    models saved before that rule may. With *gates*, the gate names of the
    model (any container: a set, gates_by_name(), a GatingResult's masks),
    each '/' is tried from the left and the first split whose gate is one
    of them is used, preferring one whose population that gate has when
    *gates* maps names to gate definitions or to {population: value}.
    Without *gates*, or when no split names one of them, the key is split
    at its first '/'.
    """
    key = str(key)
    if gates is not None:
        fallback = None
        i = key.find('/')
        while i >= 0:
            gate, pop = key[:i], key[i + 1:]
            if gate in gates:
                entry = gates.get(gate) if isinstance(gates, dict) else None
                if isinstance(entry, dict):
                    pops = entry.get('populations') if 'gate_name' in entry else entry
                else:
                    pops = None
                if not isinstance(pops, dict) or pop in pops:
                    return gate, pop
                if fallback is None:
                    fallback = (gate, pop)
            i = key.find('/', i + 1)
        if fallback is not None:
            return fallback
    gate, _, pop = key.partition('/')
    return gate, pop


SLASH_SUBSTITUTE = '\u2215'


def safe_name(name: str) -> str:
    """*name* with each '/' replaced by '∕' (division slash), which looks
    the same: '/' separates gate and population in population keys, so gate
    and population names may not contain it."""
    return str(name).replace('/', SLASH_SUBSTITUTE)


def replace_name_slashes(gate_defs: list[dict], trained: dict | None = None,
                         keyed=()) -> list[str]:
    """Replace '/' by '∕' (safe_name) in every gate name, population name
    and population label of *gate_defs*, in place, with every reference to
    them: parents, replicate origins and sources, statistics parents, the
    shapes as drawn, import records and shared names. *trained* (trained
    boundaries) and each dict of *keyed* (keyed by gate name, such as the
    gates' modes) are re-keyed in place.

    Nothing changes when a new name would equal another gate's name or
    another population of the same gate. Returns the names of the gates
    whose name or populations changed, as they were before.
    """
    old_names = [g['gate_name'] for g in gate_defs]
    has_slash = any('/' in n for n in old_names) or any(
        '/' in str(p) or '/' in str((info or {}).get('label') or '')
        for g in gate_defs for p, info in (g.get('populations') or {}).items())
    if not has_slash:
        return []
    new_names = [safe_name(n) for n in old_names]
    if len(set(new_names)) != len(new_names):
        return []
    for g in gate_defs:
        pops = [safe_name(p) for p in g.get('populations') or {}]
        if len(set(pops)) != len(pops):
            return []
    by_name = gates_by_name(gate_defs)

    def ref(value):
        """A statistics parent or replicate source: a gate name, a
        population key or 'root'."""
        v = str(value)
        if v in by_name:
            return safe_name(v)
        gate, pop = split_population_key(v, by_name)
        if gate in by_name:
            return population_key(safe_name(gate), safe_name(pop))
        return value

    def rekey(d):
        return {safe_name(k): v for k, v in d.items()}

    changed = []
    for g in gate_defs:
        old = g['gate_name']
        pops = g.get('populations') or {}
        if '/' in old or any('/' in str(p) or '/' in str((info or {}).get('label') or '')
                             for p, info in pops.items()):
            changed.append(old)
        for info in pops.values():
            if isinstance(info, dict) and isinstance(info.get('label'), str):
                info['label'] = safe_name(info['label'])
        g['populations'] = rekey(pops)
        for part in ('template', 'template_original'):
            if isinstance(g.get(part), dict):
                g[part] = rekey(g[part])
        src = g.get('source')
        if isinstance(src, dict):
            for part in ('populations', 'counts'):
                if isinstance(src.get(part), dict):
                    src[part] = rekey(src[part])
        if g.get('name_group'):
            g['name_group'] = safe_name(g['name_group'])
        if g.get('parent_gate'):
            g['parent_gate'] = safe_name(g['parent_gate'])
            g['parent_popul'] = safe_name(g.get('parent_popul') or 'root')
        if g.get('origin_gate'):
            g['origin_gate'] = safe_name(g['origin_gate'])
        for rsrc in gate_sources(g.get('gate_param')):
            if rsrc.get('gate'):
                rsrc['gate'] = safe_name(rsrc['gate'])
            if rsrc.get('population'):
                rsrc['population'] = ref(rsrc['population'])
        sp = g.get('stats_parent')
        if isinstance(sp, dict):
            for k in list(sp):
                sp[k] = ref(sp[k])
            g['stats_parent'] = rekey(sp)
        g['gate_name'] = safe_name(old)
    if isinstance(trained, dict):
        renamed = {safe_name(k): (rekey(v) if isinstance(v, dict) else v)
                   for k, v in trained.items()}
        trained.clear()
        trained.update(renamed)
    for d in keyed:
        if isinstance(d, dict):
            renamed = rekey(d)
            d.clear()
            d.update(renamed)
    return changed


def _gate_place(gate_def: dict) -> str:
    """The qualifier a gate's name adds to its name group: 'CD4 Treg' for
    'CD38+ (CD4 Treg)' or 'CD38+ (CD4 Treg) 2' in name group 'CD38+'; ''
    when the name has none."""
    name = str(gate_def.get('gate_name') or '')
    base = str(gate_def.get('name_group') or '')
    if not base or not name.startswith(f"{base} ("):
        return ''
    rest = name[len(base) + 2:]
    head, sep, number = rest.rpartition(') ')
    if sep and number.isdigit():
        rest = head + ')'
    return rest[:-1] if rest.endswith(')') else ''


def population_display_names(populations) -> dict:
    """Display name of each population ({key: name}): its label where no
    other population of the model shares it. A shared label is qualified
    by where its gate sits, "label (place)", when the gate's name carries
    a place; where that repeats, a gate numbered "base (place) N" adds its
    number, "label (place) N". Otherwise, or when the name still repeats,
    it is "gate label".

    populations : iterable of (key, gate name, label) or (key, gate name,
                  label, place); a key that repeats (for example one row
                  per sample) counts once.
    """
    by_key: dict = {}
    for key, gate, label, *place in populations:
        by_key.setdefault(key, (str(gate), str(label), str(place[0] or '') if place else ''))
    uses: dict[str, int] = {}
    for _gate, label, _place in by_key.values():
        uses[label] = uses.get(label, 0) + 1
    names = {}
    for key, (gate, label, place) in by_key.items():
        if uses[label] == 1:
            names[key] = label
        elif place:
            names[key] = f"{label} ({place})"
        else:
            names[key] = f"{gate} {label}"
    repeats = _name_counts(names)
    for key, (gate, label, place) in by_key.items():
        if place and uses[label] > 1 and repeats[names[key]] > 1:
            number = gate.rpartition(f"({place})")[2]
            if number.strip().isdigit():
                names[key] = f"{label} ({place}){number}"
    repeats = _name_counts(names)
    for key, (gate, label, place) in by_key.items():
        if place and uses[label] > 1 and repeats[names[key]] > 1:
            names[key] = f"{gate} {label}"
    return names


def _name_counts(names: dict) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in names.values():
        counts[name] = counts.get(name, 0) + 1
    return counts


def gate_population_names(gate_defs: list[dict]) -> dict:
    """population_display_names for every population of *gate_defs*, keyed
    by population_key; those of replicate gates are included."""
    return population_display_names(
        (population_key(g['gate_name'], pop), g['gate_name'],
         (info or {}).get('label') or pop, _gate_place(g))
        for g in effective_gate_defs(gate_defs) for pop, info in (g.get('populations') or {}).items())


def transform_columns(unmixed: np.ndarray, channels: list[str], transforms: dict) -> np.ndarray:
    """float32 copy of *unmixed* with each channel's display transform applied.

    transforms : {channel: Transform}; channels without one (or whose
                 Transform has no ``xform``) are passed through.
    """
    out = np.asarray(unmixed, dtype=np.float32).copy()
    for col, ch in enumerate(channels):
        if col >= out.shape[1]:
            break
        xform = getattr(transforms.get(ch), 'xform', None)
        if xform is None:
            continue
        out[:, col] = np.asarray(xform.apply(out[:, col].astype(np.float64)), dtype=np.float32)
    return out


# ---------------------------------------------------------------------------
# Threshold algorithms (1D, transformed scale)
# ---------------------------------------------------------------------------

def trim_quantiles(data: np.ndarray, q: float = 0.001) -> np.ndarray:
    """Drop rows outside the [q, 1 − q] quantiles on any column."""
    data = np.asarray(data)
    if len(data) == 0 or q <= 0:
        return data
    squeeze = data.ndim == 1
    arr = data.reshape(-1, 1) if squeeze else data
    lo = np.quantile(arr, q, axis=0)
    hi = np.quantile(arr, 1 - q, axis=0)
    keep = np.all((arr >= lo) & (arr <= hi), axis=1)
    out = arr[keep]
    return out.ravel() if squeeze else out


def crop_to_region(col: np.ndarray, lo_frac: float, hi_frac: float) -> np.ndarray:
    """Restrict *col* to a window of its own [min, max] range.

    ``lo_frac``/``hi_frac`` are fractions of the empirical range (not
    percentiles), as R's ``region.min``/``region.max``.
    """
    col = np.asarray(col)
    if len(col) == 0:
        return col
    c_min, c_max = float(col.min()), float(col.max())
    floor = (1 - lo_frac) * c_min + lo_frac * c_max
    ceiling = (1 - hi_frac) * c_min + hi_frac * c_max
    return col[(col >= floor) & (col <= ceiling)]


def _content_key(value):
    """Hashable key of an argument by content (arrays by their digest)."""
    if isinstance(value, np.ndarray):
        return (hashlib.blake2b(value.tobytes(), digest_size=16).hexdigest(), value.shape,
                value.dtype.str)
    if isinstance(value, dict):
        return tuple((k, _content_key(value[k])) for k in sorted(value))
    if isinstance(value, (list, tuple)):
        return tuple(_content_key(v) for v in value)
    return value


def _remembered(size: int):
    """Decorator: the results of the last *size* different calls are kept,
    keyed by the content of the arguments. Comparing candidate thresholds
    calculates the same densities and slopes on the same events many times.
    Arrays in the results are read-only; safe to call from several threads."""
    def wrap(function):
        kept: OrderedDict = OrderedDict()
        lock = threading.Lock()

        @functools.wraps(function)
        def call(*args, **kwargs):
            key = (_content_key(args), _content_key(kwargs))
            with lock:
                if key in kept:
                    kept.move_to_end(key)
                    return kept[key]
            out = function(*args, **kwargs)
            for part in out if isinstance(out, tuple) else (out,):
                if isinstance(part, np.ndarray):
                    part.setflags(write=False)
            with lock:
                kept[key] = out
                while len(kept) > size:
                    kept.popitem(last=False)
            return out
        return call
    return wrap


@_remembered(KDE_CACHE_SIZE)
def _kde_grid(x: np.ndarray, n_grid: int = 512):
    """Gaussian kernel density of *x* (Scott's bandwidth, as scipy's
    gaussian_kde) at *n_grid* points spanning its range.

    Up to KDE_EXACT_MAX_EVENTS events it is scipy's gaussian_kde. Beyond
    that the events are linearly binned on a grid at least eight times
    finer than the output (and fine enough for four points per
    bandwidth), and the bin weights convolved with the kernel, out to
    where it underflows as scipy's does. The density then agrees with
    gaussian_kde to about 1e-5 of its peak at a cost linear in the number
    of events rather than proportional to events × grid points (about
    10 ms instead of 8 s for a million events).
    """
    x = np.asarray(x, dtype=float)
    grid = np.linspace(float(x.min()), float(x.max()), n_grid)
    if len(x) > KDE_EXACT_MAX_EVENTS and np.isfinite(x).all():
        density = _binned_kde(x, grid)
        if density is not None:
            return grid, density
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(x, bw_method='scott')
    return grid, kde(grid)


def _binned_kde(x: np.ndarray, grid: np.ndarray, max_refine: int = 2048,
                bandwidth: float | None = None):
    """Binned Gaussian kernel density of *x* at the evenly spaced *grid*
    (see _kde_grid), with Scott's bandwidth unless *bandwidth* is given; None
    when the bandwidth is too small for the range."""
    n = len(x)
    lo, hi = float(grid[0]), float(grid[-1])
    if bandwidth is None:
        bandwidth = float(np.std(x, ddof=1)) * n ** -0.2
    if not bandwidth > 0 or hi <= lo:
        return None
    n_grid = len(grid)
    refine = max(8, int(np.ceil(4.0 * (hi - lo) / ((n_grid - 1) * bandwidth))))
    if refine > max_refine:
        return None
    m = (n_grid - 1) * refine + 1
    step = (hi - lo) / (m - 1)
    pos = (x - lo) / step
    left = np.clip(np.floor(pos).astype(np.int64), 0, m - 2)
    frac = pos - left
    weights = (np.bincount(left, weights=1.0 - frac, minlength=m)
               + np.bincount(left + 1, weights=frac, minlength=m))
    # Kernel out to 37.5 bandwidths, where exp() underflows to 0, or across
    # the whole grid if that is shorter
    half = min(int(np.ceil(37.5 * bandwidth / step)), m - 1)
    offsets = np.arange(-half, half + 1) * step
    kernel = np.exp(-0.5 * (offsets / bandwidth) ** 2) / (bandwidth * np.sqrt(2 * np.pi) * n)
    density = np.convolve(weights, kernel)[half:half + m]
    return density[::refine]


def kde_mode(x: np.ndarray) -> float:
    """Location of the highest kernel-density peak."""
    x = np.asarray(x, dtype=float)
    if len(x) < 3 or float(x.max()) == float(x.min()):
        return float(np.median(x)) if len(x) else 0.0
    grid, density = _kde_grid(x)
    return float(grid[int(np.argmax(density))])


def negative_peak(x: np.ndarray) -> float:
    """Location of the tallest density peak in the lower TAIL_PEAK_WINDOW of
    the range of *x*: the negative population's peak for the tail
    algorithm. Peaks below TAIL_PEAK_MIN of the highest density do not
    count; with none there, the highest density (as kde_mode)."""
    from scipy.signal import find_peaks
    x = np.asarray(x, dtype=float)
    if len(x) < 3 or float(x.max()) == float(x.min()):
        return float(np.median(x)) if len(x) else 0.0
    grid, density = _kde_grid(x)
    cut = float(x.min()) + TAIL_PEAK_WINDOW * (float(x.max()) - float(x.min()))
    peaks, _ = find_peaks(density)
    peaks = peaks[(grid[peaks] <= cut)
                  & (density[peaks] >= TAIL_PEAK_MIN * float(density.max()))]
    if not len(peaks):
        return float(grid[int(np.argmax(density))])
    return float(grid[int(peaks[np.argmax(density[peaks])])])


def threshold_tail(x: np.ndarray, tail_fraction: float = DEFAULT_TAIL_FRACTION) -> float:
    """Upper tail of the negative population, assuming it is symmetric.

    The negative population's peak is the tallest density peak in the
    lower half of the values' range (negative_peak, TAIL_PEAK_WINDOW). The
    events below it are mirrored about it to estimate the whole negative
    population; the threshold is that population's ``1 − tail_fraction``
    quantile, i.e. ``2·peak − quantile(events below the peak,
    2·tail_fraction)``.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < MIN_EVENTS:
        return float(np.median(x)) if len(x) else 0.0
    mode = negative_peak(x)
    lower = x[x <= mode]
    if len(lower) < 5:
        return float(np.quantile(x, 1 - tail_fraction))
    q = min(max(2.0 * float(tail_fraction), 0.0), 1.0)
    return float(2.0 * mode - np.quantile(lower, q))


def negative_spread(x: np.ndarray, peak: float) -> float:
    """Standard deviation of the negative population from the events below
    its *peak* alone, taking it as symmetric.

    The 2% to 50% quantiles of the events' distances from the peak are
    regressed through the origin on those of a half-normal distribution (an
    M-estimate with Tukey's bisquare weights, so points off the line count
    little or not at all). Neither a few outliers far below the negatives
    nor a departure from the normal shape in part of the range decides the
    result. With fewer than 20 events it is the median distance over its
    normal value. NaN without events below the peak."""
    from scipy.stats import norm
    x = np.asarray(x, dtype=float)
    distance = peak - x[x <= peak]
    if not len(distance):
        return float('nan')
    if len(distance) < 20:
        return float(np.median(distance) / norm.ppf(0.75))
    p = 0.02 + 0.04 * np.arange(13)
    normal = norm.ppf(1.0 - p / 2.0)
    observed = np.quantile(distance, 1.0 - p)
    slope = float(normal @ observed / (normal @ normal))
    residual = observed - slope * normal
    for _ in range(50):
        scale = float(np.median(np.abs(residual))) / 0.6745
        if not scale > 0:
            break
        weight = (1.0 - np.minimum(np.abs(residual / scale) / 4.685, 1.0) ** 2) ** 2
        slope = float((weight * normal) @ observed / ((weight * normal) @ normal))
        previous, residual = residual, observed - slope * normal
        if np.sum((previous - residual) ** 2) <= 1e-8 * max(np.sum(previous ** 2), 1e-20):
            break
    return slope if np.isfinite(slope) and slope > 0 else float(np.median(observed / normal))


def threshold_robust_tail(x: np.ndarray, tail_fraction: float = DEFAULT_TAIL_FRACTION) -> float:
    """Upper tail of the negative population, assuming it is symmetric and
    normal: peak + z(1 − *tail_fraction*) × spread, with the spread from the
    whole of the population's lower side (negative_spread).
    ``threshold_tail`` mirrors the lowest events instead, so a few outliers
    below the negatives move it."""
    from scipy.stats import norm
    x = np.asarray(x, dtype=float)
    peak = negative_peak(x)
    if len(x) < MIN_EVENTS or int(np.sum(x <= peak)) < 5:
        return threshold_tail(x, tail_fraction)
    f = min(max(float(tail_fraction), 1e-12), 0.5)
    return float(peak + norm.ppf(1.0 - f) * negative_spread(x, peak))


def threshold_upper_edge(x: np.ndarray, tail_fraction: float = DEFAULT_TAIL_FRACTION) -> float:
    """Upper edge of cells that hardly carry a marker, such as naive T cells
    for an activation marker: peak + z(1 - f) x spread, with the spread read at
    half the height of the peak on its upper side, which the few positive cells
    do not reach. f is *tail_fraction*, at least EDGE_TAIL. Where the cells are
    in two clear groups (Ly6C on naive CD8 T cells), the lowest density between
    them."""
    from scipy.signal import find_peaks
    from scipy.stats import norm
    x = np.asarray(x, dtype=float)
    if len(x) < MIN_EVENTS or not float(np.ptp(x)) > 0:
        return float(np.median(x)) if len(x) else 0.0
    grid, density = _kde_grid(x)
    peaks = [int(p) for p in find_peaks(density)[0] if density[p] >= EDGE_PEAK * density.max()]
    main = max(peaks, key=lambda p: density[p]) if peaks else int(np.argmax(density))
    valleys = []
    for p in peaks:
        if p == main:
            continue
        lo, hi = min(p, main), max(p, main)
        at = lo + int(np.argmin(density[lo:hi + 1]))
        above = float(np.mean(x > grid[at]))
        if density[at] < EDGE_VALLEY * density[p] and min(above, 1.0 - above) > EDGE_GROUP:
            valleys.append(at)
    if valleys:
        return float(grid[min(valleys, key=lambda i: density[i])])
    down = np.flatnonzero(density[main + 1:] <= density[main] / 2.0)
    half = grid[main + 1 + down[0]] if len(down) else grid[-1]
    f = min(max(float(tail_fraction), EDGE_TAIL), 0.5)
    spread = (half - grid[main]) / np.sqrt(2.0 * np.log(2.0))
    return float(grid[main] + norm.ppf(1.0 - f) * spread)


def threshold_positive_tail(x: np.ndarray, tail_fraction: float = DEFAULT_TAIL_FRACTION) -> float:
    """Lower edge of the positive population, for a marker nearly all events
    carry: ``threshold_robust_tail`` turned round, leaving *tail_fraction* of
    the positive population below the threshold."""
    x = np.asarray(x, dtype=float)
    return -threshold_robust_tail(-x, tail_fraction) if len(x) else 0.0


def mixture_weight(x: np.ndarray, seed: int = 0) -> float:
    """Weight, 0 to 1, of the 2-component mixture threshold in a ``blend``:
    a logistic curve of the components' separation (see BLEND_SEPARATION)."""
    means, weights, stds = _fitted_mixture(np.asarray(x, dtype=float), 2, seed)
    if float(weights.min()) < BLEND_MIN_WEIGHT:
        return 0.0
    separation = np.sqrt(2.0) * abs(means[0] - means[1]) / np.sqrt(np.sum(stds ** 2))
    return float(1.0 / (1.0 + np.exp(-(separation - BLEND_SEPARATION) / BLEND_WIDTH)))


def threshold_blend(x: np.ndarray, tail_fraction: float = DEFAULT_TAIL_FRACTION) -> float:
    """Weighted mean of the 2-component ``mixture`` and ``robust_tail``
    thresholds, nearer to the mixture the better its two components
    separate (mixture_weight). Two clear populations are divided by the
    mixture and a rare or absent positive population by the tail, without a
    jump between the two."""
    x = np.asarray(x, dtype=float)
    tail = threshold_robust_tail(x, tail_fraction)
    if len(x) < 20:
        return tail
    w = mixture_weight(x)
    return tail if w == 0 else float(w * threshold_mixture(x) + (1.0 - w) * tail)


def threshold_kde_min(x: np.ndarray) -> float:
    """Density minimum between the two highest density peaks.

    Falls back to ``threshold_tail`` (KDE_MIN_FALLBACK_TAIL) when the
    density has a single peak.
    """
    from scipy.signal import find_peaks
    x = np.asarray(x, dtype=float)
    if len(x) < 20 or float(x.max()) == float(x.min()):
        return float(np.median(x)) if len(x) else 0.0
    grid, density = _kde_grid(x)
    peaks, _ = find_peaks(density)
    if len(peaks) < 2:
        return threshold_tail(x, tail_fraction=KDE_MIN_FALLBACK_TAIL)
    top_two = sorted(peaks[np.argsort(density[peaks])[::-1][:2]])
    p1, p2 = int(top_two[0]), int(top_two[1])
    valley = p1 + int(np.argmin(density[p1:p2 + 1]))
    return float(grid[valley])


MIXTURE_CUTS = ('outer', 'lower', 'upper')


# Fitted mixtures by (events, components, seed), most recently used last, so
# that fitting the same events again (e.g. the 3-component candidates with a
# lower and an upper cut) reuses one fit. Shared with worker threads.
MIXTURE_CACHE_SIZE = 256
_mixture_cache: OrderedDict = OrderedDict()
_mixture_cache_lock = threading.Lock()


def _fit_mixture_1d(x: np.ndarray, n_components: int, seed: int, tol: float = 1e-3,
                    max_iter: int = 200, floor: float = 1e-6) -> tuple:
    """(means, weights, standard deviations) of a Gaussian mixture fitted to
    the 1-D array *x* by expectation maximisation, started from k-means
    clusters. The same steps, start and stopping rule as scikit-learn's
    GaussianMixture (n_init 1), written for one dimension, where it takes a
    fraction of the time: each step shares every event out between the
    components by their density there, then sets each component to the
    weighted mean, variance (plus *floor*) and share of its events, until the
    mean log-likelihood changes by less than *tol*."""
    from sklearn.cluster import KMeans
    n, k = len(x), int(n_components)
    if n < k:
        raise ValueError(f"{n} events are too few for {k} components")
    start = KMeans(n_clusters=k, n_init=1, random_state=np.random.RandomState(seed)) \
        .fit(x.reshape(-1, 1)).labels_
    tiny = 10 * np.finfo(float).eps
    share = np.zeros((k, n))
    share[start, np.arange(n)] = 1.0
    squares = x * x
    bound = change = -np.inf
    buffer = np.empty_like(share)
    for step in range(max_iter + 1):
        total = share.sum(axis=1) + tiny
        means = share @ x / total
        # The weighted variance about the mean, from the raw moments
        spread = (share @ squares - 2.0 * means * (share @ x) + means ** 2 * share.sum(axis=1)) \
            / total + floor
        weights = total / total.sum()
        if abs(change) < tol or step == max_iter:
            break
        for j in range(k):
            np.subtract(x, means[j], out=buffer[j])
            np.multiply(buffer[j], buffer[j], out=buffer[j])
            buffer[j] *= -0.5 / spread[j]
            buffer[j] += np.log(weights[j]) - 0.5 * np.log(2.0 * np.pi * spread[j])
        # Relative to the likeliest component, so that far events do not underflow
        top = buffer.max(axis=0)
        np.subtract(buffer, top, out=share)
        np.exp(share, out=share)
        norm = share.sum(axis=0)
        share /= norm
        previous, bound = bound, float((top + np.log(norm)).mean())
        change = bound - previous
    return means, weights, np.sqrt(spread)


def _fitted_mixture(x: np.ndarray, n_components: int, seed: int) -> tuple:
    """(means, weights, standard deviations) of a 1-D Gaussian mixture
    fitted to the float array *x*. A fit of the same events, in the same
    memory layout (which can change a fit in its last digits), with the same
    number of components and seed is returned from the cache; the arrays
    are read-only."""
    key = (hashlib.blake2b(x.tobytes(), digest_size=16).hexdigest(), x.shape, x.strides,
           int(n_components), int(seed))
    with _mixture_cache_lock:
        fit = _mixture_cache.get(key)
        if fit is not None:
            _mixture_cache.move_to_end(key)
            return fit
    fit = _fit_mixture_1d(x, n_components, seed)
    for arr in fit:
        arr.setflags(write=False)
    with _mixture_cache_lock:
        _mixture_cache[key] = fit
        while len(_mixture_cache) > MIXTURE_CACHE_SIZE:
            _mixture_cache.popitem(last=False)
    return fit


def threshold_mixture(x: np.ndarray, n_components: int = 2, seed: int = 0,
                      cut: str = 'outer') -> float:
    """Density crossover between two components of a Gaussian mixture,
    ordered by mean: the lowest and highest (*cut* 'outer'), the lowest
    two ('lower') or the highest two ('upper'). With two components the
    three are the same."""
    from scipy.optimize import brentq
    from scipy.stats import norm

    x = np.asarray(x, dtype=float)
    if len(x) < 20:
        return float(np.median(x)) if len(x) else 0.0
    means, weights, stds = _fitted_mixture(x, n_components, seed)
    order = np.argsort(means)
    lo, hi = {'lower': (0, 1), 'upper': (-2, -1)}.get(cut, (0, -1))
    mu1, mu2 = means[order[lo]], means[order[hi]]
    w1, w2 = weights[order[lo]], weights[order[hi]]
    s1, s2 = stds[order[lo]], stds[order[hi]]

    def diff(v):
        return w1 * norm.pdf(v, mu1, s1) - w2 * norm.pdf(v, mu2, s2)

    try:
        return float(brentq(diff, mu1, mu2))
    except ValueError:
        return float((mu1 + mu2) / 2.0)


def component_separation(x: np.ndarray) -> float:
    """Distance between the means of a 2-component mixture on *x*, in mean
    standard deviations; 0 when a component holds less than DIM_MIN_WEIGHT
    of the events."""
    means, weights, stds = _fitted_mixture(np.asarray(x, dtype=float), 2, 0)
    if float(weights.min()) < DIM_MIN_WEIGHT:
        return 0.0
    return float(abs(means[0] - means[1]) / np.mean(stds))


def threshold_separate(x: np.ndarray, other: np.ndarray | None = None) -> float:
    """Threshold between dim and bright cells of *x* (CD45 of the CD11b+
    cells): the mixture's crossover when the two are separate populations
    (DIM_SEPARATION). Otherwise all of *x* may be dim or none, and the
    threshold is the lower edge of the *other* cells of the gate, or of *x*
    when those are too few."""
    x = np.asarray(x, dtype=float)
    if len(x) < 20:
        return threshold_mixture(x)
    if component_separation(x) >= DIM_SEPARATION:
        return threshold_mixture(x)
    enough = other is not None and len(other) >= MIN_EVENTS
    return threshold_positive_tail(other if enough else x, DIM_BELOW)


def _peaks_above(values: np.ndarray, min_height: float) -> np.ndarray:
    """Rows (place, height, spread) of the density peaks of *values* that
    reach *min_height* of the highest density. The spread is read from the
    upper half of a peak, as a standard deviation."""
    from scipy.signal import find_peaks
    if not float(np.ptp(values)) > 0:
        return np.empty((0, 3))
    grid, density = _kde_grid(values)
    rows = []
    for i in find_peaks(density)[0]:
        if density[i] >= min_height * density.max():
            down = np.flatnonzero(density[i + 1:] <= density[i] / 2.0)
            half = grid[i + 1 + down[0]] if len(down) else grid[-1]
            rows.append((grid[i], density[i], (half - grid[i]) / np.sqrt(2.0 * np.log(2.0))))
    return np.array(rows, dtype=float).reshape(-1, 3)


def threshold_naive(x: np.ndarray, other: np.ndarray | None = None) -> float | None:
    """Threshold between naive and memory T cells on CD44. *x*: the CD62L+
    cells, which hold the naive cells and a varying share of central memory
    cells; *other*: the CD62L- cells.

    Memory cells are bright: their place is the brightest density peak of
    either side. Naive cells are the brightest main peak of *x* clearly below
    it, so that two levels of CD44 on naive cells are not taken for naive and
    memory cells. Where *x* is nearly all naive, the threshold is the upper
    edge of the naive peak: as many spreads above it as below the memory peak,
    and at most at NAIVE_TAIL of the naive cells. Where *x* is in two groups,
    the upper of them nearer to the memory than to the naive peak and with at
    least NAIVE_PEAK of the cells, it is the crossing of their 2-component
    mixture. In between the two are averaged.

    None with too few cells or without a peak below the memory cells."""
    from scipy.stats import norm
    x = np.asarray(x, dtype=float)
    other = np.asarray([] if other is None else other, dtype=float)
    if len(x) < NAIVE_MIN_EVENTS or len(other) < MIN_EVENTS:
        return None
    own = _peaks_above(x, NAIVE_PEAK)
    if not len(own):
        return None
    counted = own[own[:, 1] >= min(1.0, NAIVE_PEAK_EVENTS / len(x)) * own[:, 1].max()]
    bright = np.vstack([counted, _peaks_above(other, NAIVE_OTHER_PEAK)])
    memory, _height, memory_spread = bright[int(np.argmax(bright[:, 0]))]
    own = own[own[:, 0] < memory - NAIVE_BELOW * memory_spread]
    if not len(own):
        return None
    own = own[own[:, 1] >= NAIVE_MAIN * own[:, 1].max()]
    naive, _height, spread = own[int(np.argmax(own[:, 0]))]

    edge = min(naive + float(norm.ppf(1.0 - NAIVE_TAIL)) * spread,
               (naive * memory_spread + memory * spread) / (spread + memory_spread))
    means, weights, _stds = _fitted_mixture(x, 2, 0)
    top = int(np.argmax(means))
    upper = (float(means[top]) - naive) / (memory - naive) if weights[top] >= NAIVE_PEAK else 0.0
    low, high = NAIVE_GROUPS
    w = min(1.0, max(0.0, (upper - low) / (high - low)))
    return float(edge if w == 0 else w * threshold_mixture(x) + (1.0 - w) * edge)


def has_naive_cut(gate_def: dict) -> bool:
    """Whether the gate cuts between naive and memory cells on an axis."""
    gp = gate_def.get('gate_param') or {}
    return MIXTURE_CUT_NAIVE in [gp.get(f'mixture_cut_{a}') for a in ('x', 'y')]


def threshold_without_negatives(x: np.ndarray, threshold: float, zero: float) -> float:
    """*threshold*, lowered when hardly any cell is negative.

    Negative cells lie around *zero* (raw 0 on the display scale). When the
    lower of two mixture components is centred nearer to the upper one than
    to zero, both are positive (CD45 on spleen cells) and a threshold
    between them would divide the positive cells. It is then set halfway
    between zero and the upper component, or, when the lowest of three
    components does lie at zero, between the lowest two."""
    x = np.asarray(x, dtype=float)
    if len(x) < 20:
        return float(threshold)
    means = _fitted_mixture(x, 2, 0)[0]
    halfway = (zero + float(means.max())) / 2.0
    if float(means.min()) <= halfway:
        return float(threshold)
    if float(_fitted_mixture(x, 3, 0)[0].min()) < (zero + halfway) / 2.0:
        halfway = threshold_mixture(x, 3, cut='lower')
    return float(min(threshold, halfway))


def stepped_threshold(x: np.ndarray, marker: np.ndarray, threshold: float,
                      floor: float) -> np.ndarray | None:
    """Knots (rows of marker, threshold) of a threshold on *x* that steps down
    for the cells positive for *marker* (CD45, lower on CD11b+ tissue
    macrophages): the lower edge of those cells' dimmest population, not
    below *floor*. None when the marker does not separate two populations
    or its positive cells do not reach below *threshold*."""
    from scipy.signal import find_peaks
    x, marker = np.asarray(x, dtype=float), np.asarray(marker, dtype=float)
    stained = marker[x > threshold]
    if len(stained) < 20 or component_separation(stained) < DIM_MARKER_SEPARATION:
        return None
    at = threshold_mixture(stained)
    v = x[(marker > at) & (x > floor)]
    if len(v) < DIM_MIN_EVENTS or not float(np.ptp(v)) > 0:
        return None
    grid, density = _kde_grid(v)
    peaks, _ = find_peaks(density)
    peaks = peaks[density[peaks] > DIM_PEAK * float(density.max())]
    peak = float(grid[int(peaks[0]) if len(peaks) else int(np.argmax(density))])
    below = v[v < peak]
    if not len(below):
        return None
    lower = max(floor, peak - DIM_SPREADS * float(np.sqrt(np.mean((below - peak) ** 2))))
    if not np.isfinite(lower) or lower >= threshold:
        return None
    step = 1e-3 * float(np.ptp(marker))
    return np.array([[at - step, threshold], [at, lower]], dtype=float)


def threshold_otsu(x: np.ndarray, n_bins: int = 256) -> float:
    """Otsu (1979): the histogram split that maximises between-class
    variance.

    Split ``i`` puts bins ``0..i`` in the lower class, so the threshold is
    the upper edge of bin ``i``: with ``x < t`` as the negative side, every
    event in the lower class falls below it.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 20 or float(x.max()) == float(x.min()):
        return float(np.median(x)) if len(x) else 0.0
    hist, edges = np.histogram(x, bins=n_bins)
    centres = (edges[:-1] + edges[1:]) / 2.0
    hist = hist.astype(float)
    w0 = np.cumsum(hist)
    w1 = np.cumsum(hist[::-1])[::-1]
    m0 = np.cumsum(hist * centres) / np.maximum(w0, 1e-12)
    m1 = (np.cumsum((hist * centres)[::-1]) / np.maximum(w1[::-1], 1e-12))[::-1]
    between = w0[:-1] * w1[1:] * (m0[:-1] - m1[1:]) ** 2
    return float(edges[int(np.argmax(between)) + 1])


def threshold_bimodal(x: np.ndarray) -> float:
    """Valley between two clearly separated modes (see threshold_kde_min)."""
    return threshold_kde_min(x)


def compute_threshold(x: np.ndarray, algorithm: str, params: dict | None = None) -> float:
    """Run the named threshold algorithm; unknown names use ``tail``."""
    params = params or {}
    tf = float(params.get('tail_fraction', DEFAULT_TAIL_FRACTION))
    nc = int(params.get('mixture_components', 2))
    if algorithm == 'kde_min':
        return threshold_kde_min(x)
    if algorithm == 'mixture':
        cut = str(params.get('mixture_cut', 'outer'))
        if cut == MIXTURE_CUT_SEPARATE:
            return threshold_separate(x, params.get('other_cells'))
        if cut == MIXTURE_CUT_NAIVE:
            other = params.get('other_cells')
            t = threshold_naive(x, other)
            if t is not None:
                return t
            return threshold_blend(x if other is None else np.concatenate([x, other]),
                                   tail_fraction=tf)
        return threshold_mixture(x, n_components=nc, cut=cut)
    if algorithm == 'robust_tail':
        return threshold_robust_tail(x, tail_fraction=tf)
    if algorithm == 'positive_tail':
        return threshold_positive_tail(x, tail_fraction=tf)
    if algorithm == ALGORITHM_UPPER_EDGE:
        return threshold_upper_edge(x, tail_fraction=tf)
    if algorithm == 'blend':
        return threshold_blend(x, tail_fraction=tf)
    if algorithm == 'otsu':
        return threshold_otsu(x)
    if algorithm == 'bimodal':
        return threshold_bimodal(x)
    return threshold_tail(x, tail_fraction=tf)


# Tail fraction of the gates without one of their own; None is the default.
_model_tail_fraction: ContextVar = ContextVar('model_tail_fraction', default=None)


def checked_tail_fraction(value) -> float:
    """*value* as a number; ValueError when it is not above 0 and at most
    0.5."""
    try:
        fraction = float(value)
    except (TypeError, ValueError):
        fraction = float('nan')
    if not 0.0 < fraction <= 0.5:
        raise ValueError("The tail fraction must be a number above 0 and at most 0.5, such as "
                         "0.001 for 0.1%.")
    return fraction


@contextmanager
def model_tail_fraction(fraction: float | None):
    """Within this block, gates without a tail fraction of their own use
    *fraction* (the tail strictness of a model); None keeps the one in use.
    It holds for the current thread only."""
    if fraction is None:
        yield
        return
    token = _model_tail_fraction.set(checked_tail_fraction(fraction))
    try:
        yield
    finally:
        _model_tail_fraction.reset(token)


def shared_tail_fraction() -> float:
    """The tail fraction of gates without one of their own."""
    fraction = _model_tail_fraction.get()
    return DEFAULT_TAIL_FRACTION if fraction is None else fraction


def own_tail_fraction(gate_param: dict | None, suffix: str = '') -> float | None:
    """The tail fraction set on a gate for one axis (``tail_fraction`` +
    *suffix* '_x' or '_y' of a 2dsep gate, else ``tail_fraction``), or
    None."""
    gp = gate_param or {}
    value = gp.get(f'tail_fraction{suffix}')
    value = gp.get('tail_fraction') if value is None else value
    return None if value is None else float(value)


def set_own_tail_fraction(gate_param: dict, suffix: str, value: float | None) -> None:
    """Give one axis (*suffix* as in own_tail_fraction) of a gate a tail
    fraction of its own, or none, so that it follows the model. A value that
    both axes share is first given to each."""
    shared = gate_param.pop('tail_fraction', None) if suffix else None
    if shared is not None:
        for s in ('_x', '_y'):
            gate_param.setdefault(f'tail_fraction{s}', shared)
    if value is None:
        gate_param.pop(f'tail_fraction{suffix}', None)
    else:
        gate_param[f'tail_fraction{suffix}'] = float(value)


def follows_model_tail(gate_def: dict) -> bool:
    """Whether the model's tail fraction can move a threshold of this gate:
    one that depends on a tail fraction and has none of its own, or one whose
    algorithm was chosen from the expected expression, as that can become a
    tail (ag_population_shape)."""
    gp = gate_def.get('gate_param') or {}
    if gate_def.get('gate_type') not in THRESHOLD_TYPES:
        return False
    two = gate_def.get('gate_type') == '2dsep'
    expected = {a for a in threshold_axes(gate_def) if gp.get(f'expected_{a}')}
    return bool(two and expected) or any(
        own_tail_fraction(gp, f'_{a}' if two else '') is None
        for a in {*axes_with_tail(gate_def), *expected})


def tail_fraction_of(gate_param: dict | None, suffix: str = '') -> float:
    """The tail fraction one axis is calculated with: the gate's own, else
    the model's (model_tail_fraction), else DEFAULT_TAIL_FRACTION."""
    own = own_tail_fraction(gate_param, suffix)
    return shared_tail_fraction() if own is None else own


def axes_with_tail(gate_def: dict, boundary: dict | None = None) -> list[str]:
    """Axes of an effective definition whose threshold depends on the tail
    fraction. Thresholds set by hand or copied from another gate do not. A
    sloped one of another algorithm does, but where *boundary* is given only
    if the calculation gave a slope, as it can fall back to a straight one."""
    if gate_def.get('gate_type') not in THRESHOLD_TYPES \
            or gate_def.get('algorithm') == ALGORITHM_IMPORTED:
        return []
    gp = gate_def.get('gate_param') or {}
    first = next(iter(boundary.values()), {}) if boundary else None
    out = []
    for axis in threshold_axes(gate_def):
        if gp.get(f'fixed_threshold_{axis}') is not None or gp.get(f'fixed_curve_{axis}'):
            continue
        algorithm = axis_algorithm(gate_def, axis)
        if algorithm == ALGORITHM_REPLICATE:
            source = gp.get(f'replicate_{axis}') or {}
            if not source.get('population'):
                continue
            algorithm = source.get('algorithm') or 'tail'
        if algorithm in TAIL_ALGORITHMS or (
                boundary_shape(gate_def, axis) in SLOPED_SHAPES
                and (first is None or entry_curve(first, axis) is not None)):
            out.append(axis)
    return out


def tail_fraction_text(fraction: float) -> str:
    """'0.01%' for 0.0001."""
    return f"{100 * float(fraction):.3g}%"


def gate_tail_text(gate_def: dict, model_fraction: float | None = None,
                   boundary: dict | None = None, used=None) -> str:
    """The tail fraction of each threshold of a gate: '0.01%', or '1% (own) /
    -' for a gate on two markers whose x threshold has its own and whose y
    threshold does not depend on one; '' when none does. *used*: the axes
    recorded when the gate was trained (``tail_axes`` of its status), else
    those of axes_with_tail."""
    used = axes_with_tail(gate_def, boundary) if used is None else used
    axes = threshold_axes(gate_def)
    if gate_def.get('gate_type') not in THRESHOLD_TYPES or not set(axes) & set(used):
        return ''
    parts = []
    for axis in axes:
        own = own_tail_fraction(gate_def.get('gate_param'), f'_{axis}' if len(axes) == 2 else '')
        shared = DEFAULT_TAIL_FRACTION if model_fraction is None else model_fraction
        parts.append('-' if axis not in used else tail_fraction_text(shared) if own is None
                     else f'{tail_fraction_text(own)} (own)')
    return ' / '.join(parts)


def threshold_factor(gate_param: dict | None, suffix: str = '') -> float:
    """Threshold factor of one axis (``threshold_factor`` + *suffix*, falling
    back to ``threshold_factor``)."""
    gp = gate_param or {}
    try:
        return float(gp.get(f'threshold_factor{suffix}',
                            gp.get('threshold_factor', DEFAULT_THRESHOLD_FACTOR)))
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLD_FACTOR


def threshold_shift(gate_param: dict | None, axis: str) -> float:
    """Shift of one axis's threshold on the display scale
    (``threshold_shift_x`` / ``threshold_shift_y``), added whenever the
    threshold is calculated, or of a singlet band's lower edge as the log10
    of the height-to-area ratio (*axis* 'ratio'). Written by backgating
    (ag_backgating)."""
    try:
        v = float((gate_param or {}).get(f'threshold_shift_{axis}') or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return v if np.isfinite(v) else 0.0


def trim_quantile(gate_param: dict | None) -> float:
    """Share of events trimmed from each end of a channel before a threshold
    is calculated (``quantile_trim``): 0.001 by default, and 0 for a split
    boundary, whose rare positive cells can be a good part of the brightest
    0.1%."""
    gp = gate_param or {}
    default = 0.0 if gp.get('slope_negatives') == SLOPE_NEGATIVES_SPLIT else 0.001
    return float(gp.get('quantile_trim', default))


def axis_window(gate_def: dict, axis: str, algorithm: str | None) -> tuple[float, float]:
    """Default (axis_lo, axis_hi) of one threshold: the whole range on a
    2dsep gate with a split boundary, else default_axis_lo and 0.99."""
    if gate_def.get('gate_type') == '2dsep' and sloped_axes(gate_def) \
            and (gate_def.get('gate_param') or {}).get('slope_negatives') == SLOPE_NEGATIVES_SPLIT:
        return 0.0, 1.0
    return default_axis_lo(algorithm), 0.99


def bends_along_gap(gate_def: dict, axis: str) -> bool:
    """Whether the threshold on *axis* is calculated straight and then bent
    along the gap between the populations (SLOPE_NEGATIVES_GAP)."""
    return ((gate_def.get('gate_param') or {}).get('slope_negatives') == SLOPE_NEGATIVES_GAP
            and boundary_shape(gate_def, axis) in SLOPED_SHAPES)


def display_zero(transform) -> float:
    """Position of raw 0 on the display scale of *transform*."""
    xf = _xform(transform)
    return float(np.asarray(xf.apply(np.array([0.0])), dtype=float)[0]) if xf else 0.0


def _xform(transform):
    """Object with apply()/inverse() for a Honeychrome Transform, a transform
    parameter dict or such an object; None for the identity."""
    if transform is None:
        return None
    if isinstance(transform, dict):
        return make_transform(transform)
    xform = getattr(transform, 'xform', None)
    if xform is not None:
        return xform
    if hasattr(transform, 'apply') and hasattr(transform, 'inverse'):
        return transform
    return None


def scale_threshold(t: float, factor: float, transform=None) -> tuple[float, str]:
    """*t* (display units) multiplied by *factor* in raw units.

    Returns (threshold, note); the note is non-empty when the factor could
    not be applied (a threshold at or below zero in raw units).
    """
    f = float(factor)
    if f == 1.0 or not np.isfinite(f) or f <= 0:
        return float(t), ''
    xf = _xform(transform)
    raw = float(np.asarray(xf.inverse(np.array([float(t)])), dtype=float)[0]) if xf else float(t)
    if not raw > 0:
        return float(t), (f"threshold {raw:.4g} is not above zero in raw units; "
                          f"factor {f:g} not applied")
    new = raw * f
    return (float(np.asarray(xf.apply(np.array([new])), dtype=float)[0]) if xf else new), ''


def bimodality_delta_bic(x: np.ndarray, max_events: int = 5000, trim: float = 0.001,
                         seed: int = 0) -> float:
    """BIC(1 component) − BIC(2 components) of Gaussian mixtures on *x*.

    Large positive values favour two populations. Uses a seeded subsample
    of at most *max_events* after quantile trimming.
    """
    from sklearn.mixture import GaussianMixture

    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x = trim_quantiles(x, trim)
    if len(x) < 50:
        return 0.0
    if len(x) > max_events:
        x = np.random.default_rng(seed).choice(x, max_events, replace=False)
    xs = x.reshape(-1, 1)
    bics = []
    for k in (1, 2):
        gm = GaussianMixture(n_components=k, covariance_type='full',
                             random_state=seed, max_iter=200)
        gm.fit(xs)
        bics.append(gm.bic(xs))
    return float(bics[0] - bics[1])


def bimodality_ashman_d(x: np.ndarray, max_events: int = 5000, trim: float = 0.001,
                        seed: int = 0) -> float:
    """Ashman's D of a 2-component Gaussian mixture on *x*: the distance
    between the two means over the components' pooled spread,
    D = √2 |μ1 − μ2| / √(σ1² + σ2²). Two populations are cleanly separated
    when D is at least 2. Unlike bimodality_delta_bic it does not grow with
    the number of events, so a skewed single population does not pass for
    two on a large sample. Uses a seeded subsample of at most *max_events*
    after quantile trimming; 0 for fewer than 50 events."""
    from sklearn.mixture import GaussianMixture

    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x = trim_quantiles(x, trim)
    if len(x) < 50:
        return 0.0
    if len(x) > max_events:
        x = np.random.default_rng(seed).choice(x, max_events, replace=False)
    gm = GaussianMixture(n_components=2, covariance_type='full', random_state=seed,
                         max_iter=200).fit(x.reshape(-1, 1))
    mu = gm.means_[:, 0]
    var = gm.covariances_.reshape(2)
    return float(np.sqrt(2.0) * abs(mu[0] - mu[1]) / np.sqrt(var.sum()))


def recommend_algorithm(gate_def: dict, data: np.ndarray, channel_index: dict,
                        min_delta_bic: float = 10.0) -> str:
    """Suggest an algorithm for *gate_def* from the parent-population data.

    Threshold gates get ``mixture`` when any gated axis looks bimodal
    (ΔBIC > *min_delta_bic*), otherwise ``tail``. Other gate types keep
    their default algorithm.
    """
    gate_type = gate_def.get('gate_type', 'free')
    if gate_type not in THRESHOLD_TYPES:
        return gate_def.get('algorithm') or default_algorithm_for_type(gate_type)
    axes = [gate_def.get('gate_marker_x')]
    if gate_type == '2dsep':
        axes.append(gate_def.get('gate_marker_y'))
    for ch in axes:
        if ch in channel_index and len(data) >= 100:
            if bimodality_delta_bic(data[:, channel_index[ch]]) > min_delta_bic:
                return 'mixture'
    return 'tail'


def fit_sloped_threshold(values: np.ndarray, cond: np.ndarray, algorithm: str,
                         params: dict | None = None, shape: str = BOUNDARY_SLOPED,
                         cond_limits: tuple | None = None) -> tuple[np.ndarray | None, str]:
    """A positive boundary on *values* that follows the negative population
    along *cond*, the other plot channel.

    A straight threshold is set by the widest negatives, too high where they
    are narrow. Spillover spread widens them the brighter the other marker
    is (the trumpet of CD4 T cells on the CD8 axis), and the boundary opens
    with them. What it does depends on ``slope_negatives``:

    SLOPE_NEGATIVES_MAIN (default), for positives that form a population of
    their own: the upper edge of the negatives is estimated in slices along
    the other channel from the peak and lower half of each slice, and joined
    into a line that never falls towards higher values of the other marker,
    since spillover only adds signal. With ``mixture``, ``blend``,
    ``robust_tail`` and ``positive_tail`` the line is shifted through the
    algorithm's straight threshold at the negatives' median on the other
    channel. See ag_thresholds_above.traced_threshold.

    SLOPE_NEGATIVES_RARE, for positives too rare to form a population of
    their own, such as antigen-specific T cells beside a stream of spillover
    from a bright marker on the other channel:

    1. The main body of all events on the other channel, between their
       quantiles ``slope_body`` and 1 − ``slope_body`` (default
       DEFAULT_SLOPE_BODY), is cut into ``slope_slices`` slices of equal
       width (default DEFAULT_SLOPE_SLICES), each with at least
       ``slope_min_events`` events (default DEFAULT_SLOPE_MIN_EVENTS).
    2. In each slice the negatives are the population of the highest density
       peak furthest up the separation channel (peaks below SLOPE_RARE_PEAK
       of the slice's highest are ignored). Its lower edge is the
       2 × ``tail_fraction`` quantile of its events between the density
       valley on its left and its peak (the lower half of a population, so
       the same edge as ``tail_fraction`` of the whole), mirrored about that
       peak. Where the population trails further up than down (as a
       spillover stream does, wider on its bright side), its own upper edge
       is used instead: the 1 − 2 × ``tail_fraction`` quantile of its events
       between its peak and the first density dip above it.
    3. The line is smoothed by LOWESS (a running local straight-line fit,
       over SLOPE_SMOOTH_FRACTION of the slices), extended past each end of
       the main body by SLOPE_EXTEND of its width along its end slope, and
       held flat beyond that.

    With SLOPE_NEGATIVES_SPLIT or SLOPE_NEGATIVES_AUTO the boundary comes
    from fit_split_threshold.

    *shape* and *cond_limits* are accepted for the caller's convenience;
    the boundary is flat beyond its knots whatever the display limits. The
    gate's threshold factor then nudges the whole line (scale_knots).

    Returns (knots, note): knots (rows of c, t) as for entry_curve, or None
    with a note saying why, in which case the straight threshold is used.
    """
    params = params or {}
    v = np.asarray(values, dtype=float)
    c = np.asarray(cond, dtype=float)
    ok = np.isfinite(v) & np.isfinite(c)
    v, c = v[ok], c[ok]
    if params.get('slope_negatives') in (SLOPE_NEGATIVES_SPLIT, SLOPE_NEGATIVES_AUTO):
        return fit_split_threshold(v, c, algorithm, params)
    min_events = max(int(params.get('slope_min_events', DEFAULT_SLOPE_MIN_EVENTS)), MIN_EVENTS)
    if len(v) < SLOPE_MIN_SLICES * min_events:
        return None, (f"{len(v)} events are too few for a sloped threshold (at least "
                      f"{SLOPE_MIN_SLICES * min_events} negative events needed); a straight "
                      "threshold was used")
    if params.get('slope_negatives', DEFAULT_SLOPE_NEGATIVES) == SLOPE_NEGATIVES_RARE:
        return _rare_boundary(v, c, params, min_events)
    import ag_thresholds_above
    knots = ag_thresholds_above.traced_threshold(v, c, algorithm, {
        'tail_fraction': DEFAULT_TAIL_FRACTION, 'axis_lo': default_axis_lo(algorithm),
        'axis_hi': 0.99, **params})
    if knots is None:
        return None, (f"fewer than {SLOPE_MIN_SLICES} slices along the other channel hold "
                      f"{min_events} negative events; a straight threshold was used")
    return knots, ''


def _rare_boundary(v: np.ndarray, c: np.ndarray, params: dict,
                   min_events: int) -> tuple[np.ndarray | None, str]:
    """(knots, note) of the SLOPE_NEGATIVES_RARE boundary, see
    fit_sloped_threshold."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    body = min(max(float(params.get('slope_body', DEFAULT_SLOPE_BODY)), 0.0), 0.45)
    lo, hi = (float(x) for x in np.quantile(c, [body, 1.0 - body]))
    if not hi > lo:
        return None, ("the negative population does not spread along the other channel; "
                      "a straight threshold was used")
    q = min(max(float(params.get('tail_fraction', DEFAULT_TAIL_FRACTION)), 0.0), 0.5)
    k = max(int(params.get('slope_slices', DEFAULT_SLOPE_SLICES)), SLOPE_MIN_SLICES)
    edges = np.linspace(lo, hi, k + 1)
    centres, bounds = [], []
    for j in range(k):
        s = (c >= edges[j]) & ((c < edges[j + 1]) if j < k - 1 else (c <= edges[j + 1]))
        bound = _rare_slice_boundary(v[s], q) if int(s.sum()) >= min_events else None
        if bound is not None:
            centres.append(float(np.median(c[s])))
            bounds.append(bound)
    if len(centres) < SLOPE_MIN_SLICES:
        return None, (f"only {len(centres)} slices of the negative population hold "
                      f"{min_events} events (at least {SLOPE_MIN_SLICES} needed); a straight "
                      "threshold was used")
    cs = np.asarray(centres)
    smooth = lowess(np.asarray(bounds), cs, frac=SLOPE_SMOOTH_FRACTION, return_sorted=False)
    m = min(3, len(cs))
    slope_lo = float(np.polyfit(cs[:m], smooth[:m], 1)[0])
    slope_hi = float(np.polyfit(cs[-m:], smooth[-m:], 1)[0])
    reach = SLOPE_EXTEND * (hi - lo)
    knots = np.column_stack([
        np.concatenate([[cs[0] - reach], cs, [cs[-1] + reach]]),
        np.concatenate([[smooth[0] - slope_lo * reach], smooth, [smooth[-1] + slope_hi * reach]])])
    return np.asarray(clean_knots(knots), dtype=float), ''


@_remembered(SLOPE_CACHE_SIZE)
def fit_split_threshold(values: np.ndarray, cond: np.ndarray, algorithm: str,
                        params: dict | None = None) -> tuple[np.ndarray | None, str]:
    """A boundary on *values* (FOXP3) from the cells negative and the cells
    positive for the other plot channel's marker *cond* (CD127), joined into
    one line that never falls towards higher values of the other marker.

    1. A 2-component mixture on *cond* splits the cells.
    2. The threshold of the cells below the split comes from *algorithm*,
       that of the cells above it from their robust tail, where that is
       higher. Most cells below the split can be positive (their density
       peak lies above the robust tail of the others), as for naive B cells;
       the few negatives are then hidden and the threshold lies between the
       negative peak above the split and that positive peak, equally many
       spreads from both.
    3. Each threshold is placed where its cells are densest on *cond*, and
       the two points are joined by a straight line.
    4. Below the lower point the line falls to the robust tail of the cells
       below the split one level up in the hierarchy (``slope_above``, an
       n × 2 array of both channels), which it reaches at the other
       channel's zero (``slope_zero``), and is flat below that. It is flat
       from the lower point on when that tail is not lower, when the cells
       below the split are themselves at zero, when either is not known, or
       with ``slope_level`` (a threshold between dim and bright cells).
    5. Above the upper point the slope eases off to flat, within one spread
       of the negatives (negative_spread).

    With SLOPE_NEGATIVES_AUTO the boundary follows the gap between the
    populations instead (ag_density_path.density_path) when it would have to
    fall, when one side has too few cells, or when the cells above the split
    do not show the negatives (two markers of the same cells, such as CD19
    and CD20, or of cells that exclude each other, such as CD4 and CD8):
    their density peak is above the straight threshold or more
    than SLOPE_AUTO_SHIFT spreads from the peak of all negatives, or one of
    the two points lies more than SLOPE_FALL spreads below or
    SLOPE_AUTO_RISE above the straight threshold. In all cases the line is
    lower beside the cells negative for both markers
    (lower_beside_negatives).

    Returns (knots, note) as fit_sloped_threshold."""
    params = params or {}
    min_events = max(int(params.get('slope_min_events', DEFAULT_SLOPE_MIN_EVENTS)), MIN_EVENTS)
    split = threshold_mixture(cond) if len(cond) else float('nan')
    low = cond < split
    n_low, n_high = int(low.sum()), int(len(cond) - low.sum())
    auto = params.get('slope_negatives') == SLOPE_NEGATIVES_AUTO

    def straight_threshold(x, lo, hi):
        window = crop_to_region(x, lo, hi)
        return compute_threshold(window if len(window) >= MIN_EVENTS else x, algorithm, params)

    if auto:
        from ag_density_path import density_path
        straight = straight_threshold(values,
                                      float(params.get('axis_lo', default_axis_lo(algorithm))),
                                      float(params.get('axis_hi', 0.99)))
    tf = float(params.get('tail_fraction', DEFAULT_TAIL_FRACTION))

    def beside(knots):
        return lower_beside_negatives(knots, values, cond, straight, split, tf, min_events)

    if auto and min(n_low, n_high) < min_events:
        knots, note = density_path(values, cond, straight)
        return beside(knots), note
    if min(n_low, n_high) < min_events:
        return None, (f"{n_low} and {n_high} events on the two sides of the other marker are too "
                      f"few for a sloped threshold (at least {min_events} each); a straight "
                      "threshold was used")
    t_low = straight_threshold(values[low], float(params.get('axis_lo', 0.0)),
                               float(params.get('axis_hi', 1.0)))
    t_high = threshold_robust_tail(values[~low], tf)
    negatives, positives = kde_mode(values[~low]), kde_mode(values[low])
    if positives > t_high:
        below = negative_spread(values[~low], negatives)
        above = negative_spread(-values[low], -positives)
        t_low = min(t_high, negatives + (positives - negatives) * below / (below + above))
    rises = t_high >= t_low
    t_high = max(t_high, t_low)
    if auto:
        dim = values[values < straight]
        shown = False
        if len(dim) >= 20:
            middle = kde_mode(dim)
            spread = negative_spread(dim, middle)
            shown = (negatives < straight
                     and abs(negatives - middle) <= SLOPE_AUTO_SHIFT * spread
                     and t_low >= straight - SLOPE_FALL * spread
                     and t_high <= straight + SLOPE_AUTO_RISE * spread)
        if not (shown and rises):
            knots, note = density_path(values, cond, straight)
            return beside(knots), note
    c_low, c_high = densest_value(cond[low]), densest_value(cond[~low])
    knots = [[c_low, t_low], [c_high, t_high]]
    zero, above = params.get('slope_zero'), params.get('slope_above')
    if zero is not None and above is not None and not params.get('slope_level') \
            and c_low - float(zero) > negative_spread(cond[low], c_low):
        above = np.asarray(above, dtype=float)
        tail = above[np.all(np.isfinite(above), axis=1) & (above[:, 1] < split), 0]
        if len(tail) >= min_events:
            knots.insert(0, [float(zero), min(threshold_robust_tail(tail, tf), t_low)])
    slope = (t_high - t_low) / (c_high - c_low) if c_high > c_low else 0.0
    rise = negative_spread(values, kde_mode(values))
    if slope > 0 and np.isfinite(rise) and rise > 0:
        # Over four times the distance in which the slope alone would rise by
        # one spread, the line comes within 2% of its final height.
        along = np.linspace(0.0, 4.0, SLOPE_EASE_POINTS + 1)[1:]
        knots.extend(np.column_stack([c_high + along * rise / slope,
                                      t_high + rise * (1.0 - np.exp(-along))]).tolist())
    knots = np.asarray(clean_knots(knots), dtype=float)
    return (beside(knots) if auto else knots), ''


def dimmest_peak(x: np.ndarray, share: float = SLOPE_GROUP_SHARE,
                 valley: float = SLOPE_GROUP_VALLEY) -> float:
    """Density peak of the dimmest group of cells that holds at least *share*
    of *x*. Two peaks are two groups where the density between them falls
    below *valley* times the lower one. The highest peak (kde_mode) where no
    group is large enough."""
    from scipy.signal import find_peaks
    x = np.asarray(x, dtype=float)
    if len(x) < 3 or float(x.max()) == float(x.min()):
        return kde_mode(x)
    grid, density = _kde_grid(x)
    top, start = None, -np.inf
    for p in find_peaks(density)[0]:
        if top is not None:
            low = top + int(np.argmin(density[top:p + 1]))
            if density[low] < valley * min(density[top], density[p]):
                if np.mean((x > start) & (x <= grid[low])) >= share:
                    return float(grid[top])
                top, start = None, grid[low]
        if top is None or density[p] > density[top]:
            top = p
    return float(grid[top]) if top is not None and np.mean(x > start) >= share else kde_mode(x)


def lower_beside_negatives(knots: np.ndarray | None, values: np.ndarray, cond: np.ndarray,
                           straight: float, split: float, tail_fraction: float,
                           min_events: int) -> np.ndarray | None:
    """*knots* of a sloped threshold, lowered for the cells negative for the
    other marker.

    These cells carry none of the other marker's spillover spread, so their
    negatives reach less far up than those of all cells: CD4- CD8- T cells
    end well below the CD8 T cells on CD4. Each marker has one cut for all
    cells (*straight*, and *split* for the other marker), which tells the two
    sides of the other marker apart. On the side negative for the other
    marker the threshold is then the robust tail of the cells negative for
    both, where that is lower than the line. The tail is measured from the peak
    of the dimmest group that holds a fair share of these cells
    (dimmest_peak): a few dimmer cells can form a small peak below the
    negatives, and dim cells, such as CD8 dim T cells of the gut, a higher one
    above them. From the densest place of these cells on the other channel the
    line bends up, and it joins the line as it was at *split*. Unchanged with fewer than *min_events* cells negative for
    both, or a tail that is not lower; otherwise the line as it was is in a
    third column (see shift_knots)."""
    from scipy.stats import norm
    both = (values < straight) & (cond < split)
    if knots is None or int(both.sum()) < min_events:
        return knots
    peak = dimmest_peak(values[both])
    level = peak + float(norm.ppf(1.0 - min(max(float(tail_fraction), 1e-12), 0.5))) \
        * negative_spread(values[both], peak)
    start = kde_mode(cond[both])
    if not (level < float(curve_values(knots, start)) and start < split):
        return knots
    share = np.linspace(0.0, 1.0, SLOPE_EASE_POINTS + 1)
    at = start + share * (split - start)
    line = curve_values(knots, at)
    weight = share ** 2 * (3.0 - 2.0 * share)
    as_it_was = knots[:, [0, 1, 1]]
    return np.vstack([as_it_was[(knots[:, 0] < start) & (knots[:, 1] < level)],
                      np.column_stack([at, np.minimum(line, level) * (1.0 - weight)
                                       + line * weight, line]),
                      as_it_was[knots[:, 0] > split]])


def shift_knots(knots: np.ndarray, shift: float) -> np.ndarray:
    """*knots* of a sloped threshold moved by *shift*, in two columns.

    Backgating moves a threshold that cuts into a population. Where the line
    was lowered beside the cells negative for both markers
    (lower_beside_negatives, the line as it was in a third column), a move up
    first takes that back: the rest of the line keeps its place until the
    lowered part has reached it."""
    knots = np.asarray(knots, dtype=float)
    if knots.shape[1] < 3 or shift <= 0:
        return np.column_stack([knots[:, 0], knots[:, 1] + shift])
    lowered = float(np.max(knots[:, 2] - knots[:, 1]))
    return np.column_stack([knots[:, 0], np.minimum(knots[:, 2], knots[:, 1] + shift)
                            + max(0.0, shift - lowered)])


def densest_value(x: np.ndarray) -> float:
    """Position of the highest point of the density of *x*, with the
    bandwidth of Sheather and Jones (1991), which resolves the peak of a
    skewed or many-peaked distribution better than Scott's, on at most
    SLOPE_DENSITY_EVENTS evenly spaced order statistics."""
    x = np.asarray(x, dtype=float)
    lo, hi = float(x.min()), float(x.max())
    if lo == hi:
        return lo
    if len(x) > SLOPE_DENSITY_EVENTS:
        x = np.sort(x)[np.round(np.linspace(0, len(x) - 1, SLOPE_DENSITY_EVENTS)).astype(int)]
    grid = np.linspace(lo, hi, 1024)
    density = _binned_kde(x, grid, bandwidth=sheather_jones_bandwidth(x))
    return float(grid[int(np.argmax(density))]) if density is not None else kde_mode(x)


def sheather_jones_bandwidth(x: np.ndarray, n_bins: int = 1000) -> float:
    """Kernel bandwidth by the solve-the-equation method of Sheather and
    Jones (1991), on pairwise distances binned to *n_bins*; the rule of
    thumb 0.9 × min(SD, IQR / 1.34) × n^(−1/5) when it has no solution."""
    from scipy.optimize import brentq
    x = np.asarray(x, dtype=float)
    n = len(x)
    sd = float(np.std(x, ddof=1))
    iqr = float(np.subtract(*np.quantile(x, [0.75, 0.25])))
    rule_of_thumb = 0.9 * (min(sd, iqr / 1.34) or sd) * n ** -0.2
    scale = min(sd, iqr / 1.349)
    if not scale > 0:
        return rule_of_thumb
    width = 1.01 * float(np.ptp(x)) / n_bins
    counts = np.bincount(np.floor((x - x.min()) / width).astype(int), minlength=n_bins).astype(float)
    pairs = np.correlate(counts, counts, mode='full')[n_bins - 1:]
    pairs[0] = float(np.sum(counts * (counts - 1.0)) / 2.0)
    distance = np.arange(n_bins) * width

    def fourth(h):
        d = (distance / h) ** 2
        total = np.sum(pairs * np.exp(-d / 2.0) * (d * d - 6.0 * d + 3.0))
        return (2.0 * total + 3.0 * n) / (n * (n - 1.0) * h ** 5 * np.sqrt(2.0 * np.pi))

    def sixth(h):
        d = (distance / h) ** 2
        total = np.sum(pairs * np.exp(-d / 2.0) * (d ** 3 - 15.0 * d * d + 45.0 * d - 15.0))
        return (2.0 * total - 15.0 * n) / (n * (n - 1.0) * h ** 7 * np.sqrt(2.0 * np.pi))

    curvature = -sixth(1.23 * scale * n ** (-1.0 / 9.0))
    if not np.isfinite(curvature) or curvature <= 0:
        return rule_of_thumb
    ratio = 1.357 * (fourth(1.24 * scale * n ** (-1.0 / 7.0)) / curvature) ** (1.0 / 7.0)

    def equation(h):
        return (1.0 / (2.0 * np.sqrt(np.pi) * n * fourth(ratio * h ** (5.0 / 7.0)))) ** 0.2 - h

    upper = 1.144 * scale * n ** -0.2
    lower = 0.1 * upper
    for k in range(99):
        if equation(lower) * equation(upper) <= 0:
            return float(brentq(equation, lower, upper, xtol=1e-3 * lower))
        if k % 2:
            lower /= 1.2
        else:
            upper *= 1.2
    return rule_of_thumb


def _rare_slice_boundary(x: np.ndarray, q: float) -> float | None:
    """Upper boundary, in one slice, of the population whose density peak
    lies furthest up the separation channel (see SLOPE_NEGATIVES_RARE): the
    larger of its mirrored lower edge (2 × peak − the 2 × *q* quantile of
    its events between the deepest density dip on its left, above any lower
    peak, and the peak; a few events of another population trailing below
    it are left out) and its own
    upper edge (the 1 − 2 × *q* quantile of its events between the peak and
    the first density dip above it, at most SLOPE_RARE_SKEW times the
    mirrored edge's distance from the peak). None when the slice has no
    such events."""
    from scipy.signal import find_peaks
    if float(np.ptp(x)) <= 0:
        return None
    grid, density = _kde_grid(x)
    peaks, _ = find_peaks(density)
    if not len(peaks):
        peaks = np.array([int(np.argmax(density))])
    peaks = peaks[density[peaks] >= SLOPE_RARE_PEAK * float(density[peaks].max())]
    top = int(peaks.max())
    left = peaks[peaks < top]
    start = int(left.max()) if len(left) else 0
    dips, _ = find_peaks(-density)
    below = dips[(dips > start) & (dips < top)]
    if len(below):
        valley = float(grid[int(below[np.argmin(density[below])])])
    elif len(left):
        valley = float(grid[start + int(np.argmin(density[start:top + 1]))])
    else:
        valley = -np.inf
    peak = float(grid[top])
    half = x[(x >= valley) & (x <= peak)]
    if len(half) < MIN_EVENTS:
        return None
    mirrored = 2.0 * peak - float(np.quantile(half, min(2.0 * q, 1.0)))
    dips = dips[dips > top]
    ceiling = float(grid[int(dips.min())]) if len(dips) else np.inf
    ceiling = min(ceiling, peak + SLOPE_RARE_SKEW * (mirrored - peak))
    upper = x[(x >= peak) & (x <= ceiling)]
    if len(upper) < MIN_EVENTS:
        return mirrored
    return max(mirrored, float(np.quantile(upper, max(1.0 - 2.0 * q, 0.0))))


def close_knots(knots: np.ndarray, top: float, span: float) -> np.ndarray:
    """*knots* closed off above the top knot on the other channel: one more
    knot just above it (by a millionth of the knots' range there) at
    *top* + SLOPE_CLOSE_MARGIN × *span* on the separation channel, past
    every event, so nothing above the top knot is on the positive side and
    the boundary turns horizontal there."""
    knots = np.asarray(knots, dtype=float)
    width = float(np.ptp(knots[:, 0])) or 1.0
    beyond = float(top) + SLOPE_CLOSE_MARGIN * max(float(span), 0.0)
    if knots[-1, 1] >= beyond:
        return knots
    return np.vstack([knots, [knots[-1, 0] + 1e-6 * width, beyond]])


def scale_knots(knots: np.ndarray, factor: float, transform=None) -> tuple[np.ndarray, str]:
    """Each knot's threshold multiplied by *factor* in raw units (see
    scale_threshold). Returns (knots, note)."""
    out = np.array(knots, dtype=float)
    notes = set()
    for k in range(1, out.shape[1]):
        for i in range(len(out)):
            out[i, k], note = scale_threshold(out[i, k], factor, transform)
            if note:
                notes.add(note)
    return out, '; '.join(sorted(notes))


# ---------------------------------------------------------------------------
# Gate tree
# ---------------------------------------------------------------------------

def gates_by_name(gate_defs: list[dict]) -> dict[str, dict]:
    return {g['gate_name']: g for g in gate_defs if g.get('gate_name')}


def ordered_gate_defs(gate_defs: list[dict]) -> list[dict]:
    """Gate definitions ordered so every gate follows the gates it depends
    on (see gate_dependencies).

    Ties are broken by ``gate_number`` then name. Raises ValueError on a
    cycle.
    """
    by_name = gates_by_name(gate_defs)

    def sort_key(g):
        try:
            num = int(g.get('gate_number', 10 ** 6))
        except (TypeError, ValueError):
            num = 10 ** 6
        return (num, str(g.get('gate_name', '')))

    ranked = sorted(gate_defs, key=sort_key)
    waiting: dict[str, list[int]] = {}
    unmet: list[set[str]] = []
    ready: list[int] = []
    for rank, g in enumerate(ranked):
        deps = gate_dependencies(g, by_name) & set(by_name)
        unmet.append(deps)
        if not deps:
            ready.append(rank)
        for dep in deps:
            waiting.setdefault(dep, []).append(rank)
    heapq.heapify(ready)
    placed: set[str] = set()
    done = [False] * len(ranked)
    out: list[dict] = []
    while ready:
        rank = heapq.heappop(ready)
        g = ranked[rank]
        done[rank] = True
        out.append(g)
        name = g['gate_name']
        if name in placed:
            continue
        placed.add(name)
        for dependent in waiting.get(name, ()):
            unmet[dependent].discard(name)
            if not unmet[dependent]:
                heapq.heappush(ready, dependent)
    if len(out) < len(ranked):
        names = [g.get('gate_name') for rank, g in enumerate(ranked) if not done[rank]]
        raise ValueError(f"Gate hierarchy has a cycle among: {names}")
    return out


def effective_gate_def(gate_def: dict, by_name: dict[str, dict]) -> dict:
    """For a replicate gate, the origin's type, axes and populations under
    the replicate's own name and parent. Other gates are returned as is."""
    if gate_def.get('gate_type') != 'replicate':
        return gate_def
    origin = by_name.get(gate_def.get('origin_gate') or '')
    seen = {gate_def.get('gate_name')}
    while origin is not None and origin.get('gate_type') == 'replicate':
        if origin.get('gate_name') in seen:
            return gate_def
        seen.add(origin.get('gate_name'))
        origin = by_name.get(origin.get('origin_gate') or '')
    if origin is None:
        return gate_def
    merged = deepcopy(origin)
    for key in ('gate_name', 'gate_number', 'parent_gate', 'parent_popul',
                'stats_parent', 'origin_gate'):
        merged[key] = gate_def.get(key)
    merged['replicate_of'] = origin.get('gate_name')
    return merged


def effective_gate_defs(gate_defs: list[dict]) -> list[dict]:
    """The gates in their order, each replicate gate with its origin's type,
    axes and populations (effective_gate_def). A replicate gate stores no
    populations of its own, so anything that lists populations starts from
    these."""
    by_name = gates_by_name(gate_defs)
    return [effective_gate_def(g, by_name) for g in gate_defs]


def steps_with_view(gate_def: dict) -> bool:
    """Whether a 1dsep gate's threshold is lower for the cells positive for
    its view channel (gate_param ``lower_on_positive``, see
    stepped_threshold)."""
    return (gate_def.get('gate_type') == '1dsep' and bool(gate_def.get('gate_marker_y'))
            and gate_def.get('algorithm') != ALGORITHM_IMPORTED
            and bool((gate_def.get('gate_param') or {}).get('lower_on_positive')))


def landmark_channels_of(gate_def: dict) -> list[str]:
    """Channels of a scatter gate's landmark markers (gate_param
    ``landmarks``, see ag_landmarks), when its algorithm uses them."""
    if gate_def.get('algorithm') not in ('landmarks', 'lymphocytes'):
        return []
    out = []
    for value in ((gate_def.get('gate_param') or {}).get('landmarks') or {}).values():
        out.extend(value.values() if isinstance(value, dict) else [value])
    return [c for c in out if c]


def gate_channels(gate_def: dict) -> list[str]:
    """Channels a gate reads (y only for 2D gate types and a 1dsep gate
    whose threshold slopes or steps with its view channel)."""
    chans = [gate_def.get('gate_marker_x')]
    two_d = (gate_def.get('gate_type') in ('2dsep', 'singlets', 'free')
             or bool(sloped_axes(gate_def)) or steps_with_view(gate_def))
    if two_d and gate_def.get('gate_marker_y'):
        chans.append(gate_def.get('gate_marker_y'))
    return [c for c in chans if c]


def separation_axis(gate_def: dict) -> str:
    """Plot axis ('x' or 'y') a 1dsep gate's separation channel is drawn on.
    Always 'x' for other gate types and for histograms."""
    if gate_def.get('gate_type') != '1dsep' or not gate_def.get('gate_marker_y'):
        return 'x'
    return 'y' if gate_def.get('sep_axis') == 'y' else 'x'


def plot_channels(gate_def: dict) -> tuple:
    """(x channel, y channel or None) of the plot a gate is drawn on."""
    x = gate_def.get('gate_marker_x') or None
    y = gate_def.get('gate_marker_y') or None
    if separation_axis(gate_def) == 'y':
        return y, x
    return x, y


def is_shape_boundary(boundary: dict | None) -> bool:
    """True when boundary entries are shapes as drawn (see module notes)."""
    return bool(boundary) and all(
        isinstance(e, dict) and e.get('shape_channels') for e in boundary.values())


def shape_channels(gate_def: dict) -> tuple:
    """Channels of the plot an imported gate's template was drawn on, or ()."""
    template = gate_def.get('template') or {}
    if not is_shape_boundary(template):
        return ()
    return tuple(c for c in next(iter(template.values()))['shape_channels'] if c)


def boundary_channels(gate_def: dict, boundary: dict | None) -> list[str]:
    """Channels *boundary* is applied on: a shape's own channels, else the
    gate's (see gate_channels)."""
    if is_shape_boundary(boundary):
        return [c for c in next(iter(boundary.values()))['shape_channels'] if c]
    return gate_channels(gate_def)


def boundary_plot_channels(gate_def: dict, boundary: dict | None) -> tuple:
    """(x channel, y channel or None) to draw *boundary* on: a shape's own
    channels, else the gate's plot axes (see plot_channels)."""
    if is_shape_boundary(boundary):
        chans = [c for c in next(iter(boundary.values()))['shape_channels'] if c]
        return chans[0], (chans[1] if len(chans) > 1 else None)
    return plot_channels(gate_def)


def referenced_channels(gate_def: dict) -> list[str]:
    """Every channel a gate reads or is drawn on, including a 1dsep view
    channel, the channels of an imported shape and a scatter gate's landmark
    markers."""
    out = list(gate_channels(gate_def))
    for ch in ((gate_def.get('gate_marker_y'),) + shape_channels(gate_def)
               + tuple(landmark_channels_of(gate_def))):
        if ch and ch not in out:
            out.append(ch)
    return out


def display_entries(gate_def: dict, entries: dict) -> dict:
    """Boundary entries in plot coordinates (see plot_channels): a 1dsep
    gate drawn with its separation channel on the y axis has its threshold
    as ``threshold_y`` (a sloped one as ``curve_y``, whose knots are then
    [plot x, threshold on plot y]) and its polygons transposed. Shapes as
    drawn and every other gate are returned unchanged."""
    if separation_axis(gate_def) != 'y' or is_shape_boundary(entries):
        return entries
    out = {}
    for pop, entry in (entries or {}).items():
        e = dict(entry)
        e['threshold_y'], e['threshold_x'] = entry.get('threshold_x'), None
        e['curve_y'] = entry.get('curve_x')
        e.pop('curve_x', None)
        if e['curve_y'] is None:
            e.pop('curve_y')
        coords = np.asarray(entry.get('boundary') or [], dtype=float)
        if coords.ndim == 2 and coords.shape[1] == 2:
            e['boundary'] = coords[:, ::-1].tolist()
        out[pop] = e
    return out


def population_regions(gate_def: dict, boundary: dict | None = None) -> dict[str, str]:
    """{population: region} for a gate.

    Taken from the boundary entries or population definitions when set;
    otherwise inferred. A 1dsep population without a region takes the side
    the populations with one leave free (an added 'Non-B' beside 'B cells'
    above takes the events below); when no side or both sides are taken,
    population order decides (first below, the rest above). 2dsep
    populations follow DN/X+/Y+/DP order.
    """
    pops = list((gate_def.get('populations') or {}).keys()) or list((boundary or {}).keys())
    gate_type = gate_def.get('gate_type')
    regions: dict[str, str] = {}
    for pop in pops:
        region = ((boundary or {}).get(pop) or {}).get('region') \
            or ((gate_def.get('populations') or {}).get(pop) or {}).get('region')
        if region:
            regions[pop] = region
    sides = {r for r in regions.values() if r in (REGION_BELOW, REGION_ABOVE)}
    free_side = ({REGION_BELOW, REGION_ABOVE} - sides).pop() if len(sides) == 1 else None
    for i, pop in enumerate(pops):
        if pop in regions:
            continue
        if gate_type == '1dsep':
            region = free_side or (REGION_BELOW if i == 0 else REGION_ABOVE)
        elif gate_type == '2dsep':
            region = QUADRANT_REGIONS[i] if i < 4 else None
        else:
            region = REGION_INSIDE
        if region:
            regions[pop] = region
    return {pop: regions[pop] for pop in pops if pop in regions}


# ---------------------------------------------------------------------------
# Boundary calculation
# ---------------------------------------------------------------------------

def _rect(x_lo: float, x_hi: float, y_lo: float = 0.0, y_hi: float = 1.0) -> list:
    return [[x_lo, y_lo], [x_hi, y_lo], [x_hi, y_hi], [x_lo, y_hi], [x_lo, y_lo]]


class RoutineNote(str):
    """A note on how a threshold was placed where the gate left that open,
    such as a slope tried and not needed. Other notes are about a setting
    that could not be used."""


def log_notes(name: str, notes: list[str]):
    """Log a gate's notes: routine ones for debugging only, others as a
    warning. The gate's status holds them all."""
    routine = [n for n in notes if isinstance(n, RoutineNote)]
    others = [n for n in notes if not isinstance(n, RoutineNote)]
    if others:
        log.warning("gate %s: %s", name, '; '.join(others))
    if routine:
        log.debug("gate %s: %s", name, '; '.join(routine))


class GateCalculator:
    """Compute one gate's boundary from its parent population's events.

    axis_limits : {channel: (lo, hi)} display limits, used only to draw the
                  rectangles of threshold gates. Missing channels use the
                  data range.
    transforms  : {channel: Transform or parameter dict} the data are in,
                  for threshold factors (raw units). Missing channels are
                  untransformed.
    notes       : messages from the last ``calculate`` (factors not applied).
    """

    def __init__(self, axis_limits: dict | None = None, transforms: dict | None = None):
        self.axis_limits = dict(axis_limits or {})
        self.transforms = dict(transforms or {})
        self.notes: list[str] = []

    def _scaled(self, t: float, gate_param: dict, suffix: str, channel: str) -> float:
        t, note = scale_threshold(t, threshold_factor(gate_param, suffix),
                                  self.transforms.get(channel))
        if note:
            self.notes.append(f"{channel}: {note}")
        return t

    def _limits(self, channel: str, values: np.ndarray) -> tuple[float, float]:
        lim = self.axis_limits.get(channel)
        if lim is not None and len(lim) >= 2:
            return float(lim[0]), float(lim[1])
        if len(values):
            return float(np.min(values)), float(np.max(values))
        return 0.0, 1.0

    def calculate(self, data: np.ndarray, gate_def: dict, channel_index: dict,
                  trained: dict | None = None, by_name: dict | None = None) -> dict:
        """Return ``{pop_name: entry}`` for *gate_def*, or {} if it cannot be
        computed (missing channels, too few events, no origin boundary).

        trained : boundaries computed earlier in the same run; replicate
                  gates copy their origin's boundary from here.
        """
        by_name = by_name or {}
        self.notes = []
        gate_type = gate_def.get('gate_type', 'free')
        origin_name = gate_def.get('replicate_of') or (
            gate_def.get('origin_gate') if gate_type == 'replicate' else None)
        if origin_name:
            origin = (trained or {}).get(origin_name)
            return deepcopy(origin) if origin else {}
        for ch in gate_channels(gate_def):
            if ch not in channel_index:
                return {}
        dispatch = {
            'singlets': self._calc_singlets,
            '1dsep': self._calc_1dsep,
            '2dsep': self._calc_2dsep,
            'free': self._calc_free,
        }
        if gate_def.get('algorithm') == ALGORITHM_IMPORTED:
            calc = self._calc_imported
        else:
            calc = dispatch.get(gate_type, self._calc_free)
        result = calc(np.asarray(data), gate_def, channel_index)
        pops = gate_def.get('populations') or {}
        for pop_name, entry in result.items():
            entry['label'] = (pops.get(pop_name) or {}).get('label', pop_name)
        return result

    def _calc_imported(self, data, gate_def, channel_index) -> dict:
        """The boundary stored in the gate's ``template``. Shapes as drawn
        are kept as they are; threshold gates keep their thresholds and
        redraw their rectangles to the axis limits."""
        template = gate_def.get('template') or {}
        if not template:
            return {}
        if is_shape_boundary(template):
            if any(ch not in channel_index for ch in shape_channels(gate_def)):
                return {}
            return deepcopy(template)
        if gate_def.get('gate_type') in THRESHOLD_TYPES:
            first = next(iter(template.values()))
            tx, ty = first.get('threshold_x'), first.get('threshold_y')
            if tx is None or (gate_def.get('gate_type') == '2dsep' and ty is None):
                return {}
            x = data[:, channel_index[gate_def['gate_marker_x']]] if len(data) else None
            y = None
            if gate_def.get('gate_type') == '2dsep' and len(data):
                y = data[:, channel_index[gate_def['gate_marker_y']]]
            return self.threshold_boundaries(gate_def, float(tx),
                                             None if ty is None else float(ty), x, y)
        out = {}
        for pop, entry in template.items():
            keep = {k: deepcopy(entry[k]) for k in ('boundary', 'range', 'threshold_x',
                                                     'threshold_y', 'region') if k in entry}
            out[pop] = keep
        return out

    def _calc_singlets(self, data, gate_def, channel_index) -> dict:
        """Trapezoid around the main diagonal of the area and height (or
        width) channels.

        The line runs through the origin, with the slope a robust Huber
        M-estimate (statsmodels RLM with HuberT) of the height-to-area
        ratio: a single particle's pulse height is proportional to its
        area, from debris to the largest cells, while a line with an
        intercept, fitted to the cells, misses the small events. The
        spread about it grows with the signal, so the residuals are taken
        relative to the area value, and the half-width at area x is
        ``width_sd`` (default 3) SDs times x. The SD comes from the
        residuals above the line only (the singlet side; doublets lie below
        it): the median positive relative residual divided by 0.6745, the
        half-normal median, so doublets do not widen the band.

        The band runs between the lowest and highest points where the area
        channel's density is at least ``edge_density`` (default
        DEFAULT_EDGE_DENSITY) of its peak, ending just below a saturated
        pile on the area channel (more than ``saturation_fraction`` of the
        events, default 0.0005). The gate removes doublets only: debris and
        dead cells on the diagonal stay in it, for the scatter gates to
        separate. Saturated events and events at or below zero on the area
        channel are left out of the fit.

        The 'singlets_mixture' algorithm instead takes the band from the
        populations on the height-to-area ratio (singlet_ratio_band), so
        populations with different ratios (neutrophils and lymphocytes)
        are not mistaken for spread, moves its lower edge by gate_param
        ``threshold_shift_ratio`` (log10 of the ratio), and runs it from the lowest event to
        the saturation cut or the top of the axis. It needs debris removed
        upstream (a 'not_debris' gate)."""
        import statsmodels.api as sm
        from scipy.stats import norm
        gp = gate_def.get('gate_param', {}) or {}
        q = float(gp.get('quantile_trim', 0.001))
        width_sd = float(gp.get('width_sd', 3.0))
        sat_fraction = float(gp.get('saturation_fraction', 0.0005))
        edge = float(gp.get('edge_density', DEFAULT_EDGE_DENSITY))
        ix = channel_index[gate_def['gate_marker_x']]
        iy = channel_index[gate_def['gate_marker_y']]
        full_x = data[:, ix]
        xy = data[:, [ix, iy]]
        unsaturated = np.ones(len(xy), dtype=bool)
        x_pile = None
        for k in range(2):
            pile = saturation_cut(xy[:, k], sat_fraction)
            if pile is not None:
                unsaturated &= xy[:, k] < pile
                if k == 0:
                    x_pile = pile
        sel = unsaturated & (full_x > 0.0)
        xy = trim_quantiles(xy[sel], q)
        xy = xy[xy[:, 0] > 0]
        if len(xy) < 50:
            return {}
        x, y = xy[:, 0], xy[:, 1]
        pop = next(iter(gate_def.get('populations') or {'in': {}}))
        if gate_def.get('algorithm') == 'singlets_mixture':
            lo_r, hi_r = singlet_ratio_band(x, y, width_sd)
            lo_r *= 10.0 ** threshold_shift(gp, 'ratio')
            x_left = float(x.min())
            x_right = x_pile if x_pile is not None else self._limits(gate_def['gate_marker_x'],
                                                                      full_x)[1]
            poly = [[x_left, lo_r * x_left], [x_right, lo_r * x_right],
                    [x_right, hi_r * x_right], [x_left, hi_r * x_left],
                    [x_left, lo_r * x_left]]
            return {pop: {'boundary': [[float(a), float(b)] for a, b in poly],
                          'threshold_x': None, 'threshold_y': None, 'region': REGION_INSIDE}}

        ratio = y / x
        fit = sm.RLM(ratio, np.ones_like(ratio), M=sm.robust.norms.HuberT()).fit(maxiter=100)
        slope = float(fit.params[0])
        rel = (y - slope * x) / x
        up = rel[rel > 0]
        sigma = (float(np.median(up)) / norm.ppf(0.75)) if len(up) else 0.0
        if not sigma > 0:
            sigma = 0.01
        x_left, x_right = density_edges(trim_quantiles(full_x[sel], q), edge)
        if x_pile is not None:
            x_right = min(x_right, x_pile)
        if not x_right > x_left:
            x_left, x_right = float(x.min()), float(x.max())

        def line(v):
            return slope * v

        def half(v):
            return width_sd * sigma * abs(v)

        poly = [
            [x_left, line(x_left) - half(x_left)],
            [x_right, line(x_right) - half(x_right)],
            [x_right, line(x_right) + half(x_right)],
            [x_left, line(x_left) + half(x_left)],
            [x_left, line(x_left) - half(x_left)],
        ]
        return {pop: {'boundary': [[float(a), float(b)] for a, b in poly],
                      'threshold_x': None, 'threshold_y': None, 'region': REGION_INSIDE}}

    def sloped_knots(self, gate_def: dict, axis: str, values: np.ndarray, cond: np.ndarray,
                      algorithm: str, params: dict, suffix: str) -> np.ndarray | None:
        """Knots of the sloped threshold on *axis* (fit_sloped_threshold)
        multiplied by the axis's threshold factor, or None (with a note)
        when there are too few events for one. A rare-population threshold
        is closed off above its top knot (see close_knots)."""
        channel = axis_channel(gate_def, axis)
        limits = self._limits(condition_channel(gate_def, axis), cond)
        if params.get('slope_negatives') in (SLOPE_NEGATIVES_SPLIT, SLOPE_NEGATIVES_AUTO):
            params = dict(params)
            scale = self.transforms.get(condition_channel(gate_def, axis))
            if scale is not None:
                params['slope_zero'] = display_zero(scale)
            params['slope_above'] = (gate_def.get('gate_param') or {}).get(f'slope_above_{axis}')
        knots, note = fit_sloped_threshold(values, cond, algorithm, params,
                                           boundary_shape(gate_def, axis), limits)
        if knots is None:
            tried = params.get('slope_negatives') == SLOPE_NEGATIVES_AUTO
            self.notes.append((RoutineNote if tried else str)(f"{channel}: {note}"))
            return None
        knots, note = scale_knots(knots, threshold_factor(gate_def.get('gate_param'), suffix),
                                  self.transforms.get(channel))
        if note:
            self.notes.append(f"{channel}: {note}")
        if params.get('slope_negatives', DEFAULT_SLOPE_NEGATIVES) == SLOPE_NEGATIVES_RARE:
            lo, hi = self._limits(channel, values)
            knots = close_knots(knots, max(hi, float(np.max(values)) if len(values) else hi),
                                hi - lo)
        return knots

    def gap_knots(self, gate_def: dict, axis: str, pair: np.ndarray, straight: float,
                  hold=None) -> np.ndarray | None:
        """Knots of the threshold on *axis* bent along the gap between the
        populations (ag_density_path.density_path), or None (with a note)
        when it stays straight. *pair*: the axis's channel and the other
        one."""
        from ag_density_path import density_path
        knots, note = density_path(pair[:, 0], pair[:, 1], straight, hold)
        if knots is None:
            self.notes.append(f"{axis_channel(gate_def, axis)}: {note}")
        return knots

    def _shifted_boundaries(self, gate_def: dict, tx: float, ty: float | None,
                            x_values, y_values, curves: dict | None = None) -> dict:
        """threshold_boundaries of calculated thresholds, with the gate's
        threshold shifts added (see threshold_shift)."""
        gp = gate_def.get('gate_param')
        shift = {a: threshold_shift(gp, a) for a in ('x', 'y')}
        moved = {a: shift_knots(k, shift[a]) for a, k in (curves or {}).items()}
        at = {'x': float(tx) + shift['x'], 'y': None if ty is None else float(ty) + shift['y']}
        at.update({a: float(k[0, 1]) for a, k in moved.items()})
        return self.threshold_boundaries(gate_def, at['x'], at['y'], x_values, y_values,
                                         curves=moved)

    def _calc_1dsep(self, data, gate_def, channel_index) -> dict:
        """One threshold: straight, sloped along the view channel, or lower
        for the cells positive for the view channel (``lower_on_positive``,
        see stepped_threshold). ``negatives_may_lack`` lowers it when hardly
        any cell is negative (threshold_without_negatives)."""
        gp = dict(gate_def.get('gate_param') or {})
        gp['tail_fraction'] = tail_fraction_of(gp)
        q = trim_quantile(gp)
        ch = gate_def['gate_marker_x']
        full = data[:, channel_index[ch]]
        view_ch = gate_def.get('gate_marker_y')
        view = data[:, channel_index[view_ch]] if view_ch in channel_index else None
        fixed_curve = gp.get('fixed_curve_x')
        if fixed_curve and view is not None:
            knots = np.asarray(fixed_curve, dtype=float)
            return self._shifted_boundaries(gate_def, knots[0, 1], None, full, view, {'x': knots})
        gap = view is not None and bends_along_gap(gate_def, 'x')

        def along_gap(t):
            knots = self.gap_knots(gate_def, 'x', trim_quantiles(np.column_stack([full, view]), q), t)
            if knots is None:
                return self._shifted_boundaries(gate_def, t, None, full, None)
            return self._shifted_boundaries(gate_def, knots[0, 1], None, full, view, {'x': knots})

        fixed = gp.get('fixed_threshold_x')
        if fixed is not None and gap and gp.get('bend_x'):
            return along_gap(float(fixed))
        if fixed is not None:
            # A replicated threshold needs no events of this population.
            return self._shifted_boundaries(gate_def, fixed, None, full, None)
        if gate_def.get('algorithm') == ALGORITHM_REPLICATE:
            return {}
        algo = gate_def.get('algorithm', 'tail')
        if boundary_shape(gate_def, 'x') in SLOPED_SHAPES and view is not None and not gap:
            pair = trim_quantiles(np.column_stack([full, view]), q)
            if len(pair) >= MIN_EVENTS:
                knots = self.sloped_knots(gate_def, 'x', pair[:, 0], pair[:, 1], algo, gp, '')
                if knots is not None:
                    return self._shifted_boundaries(gate_def, knots[0, 1], None, full, view,
                                                    {'x': knots})
        col = trim_quantiles(full, q)
        if len(col) < MIN_EVENTS:
            return {}
        calc = crop_to_region(col, float(gp.get('axis_lo', default_axis_lo(algo))),
                              float(gp.get('axis_hi', 0.99)))
        if len(calc) < MIN_EVENTS:
            calc = col
        t = compute_threshold(calc, algo, gp)
        scale = self.transforms.get(ch)
        if gp.get('negatives_may_lack') and scale is not None:
            t = threshold_without_negatives(calc, t, display_zero(scale))
        if steps_with_view(gate_def) and view is not None:
            pair = trim_quantiles(np.column_stack([full, view]), q)
            knots = stepped_threshold(pair[:, 0], pair[:, 1], t, display_zero(scale))
            if knots is not None:
                knots[:, 1] = [self._scaled(v, gp, '', ch) for v in knots[:, 1]]
                return self._shifted_boundaries(gate_def, knots[0, 1], None, full, view,
                                                {'x': knots})
        t = self._scaled(t, gp, '', ch)
        return along_gap(t) if gap else self._shifted_boundaries(gate_def, t, None, full, None)

    def _calc_2dsep(self, data, gate_def, channel_index) -> dict:
        """Two thresholds, each calculated on all events of the parent. With
        ``within_x`` or ``within_y`` ('+' or '-') that threshold is
        calculated only on the events on that side of the other one (CCR7 on
        the CD45RA- cells); when both are set only ``within_x`` counts. With
        SLOPE_NEGATIVES_GAP the thresholds are calculated straight and then
        bent along the gap between the populations."""
        gp = gate_def.get('gate_param', {}) or {}
        ix = channel_index[gate_def['gate_marker_x']]
        iy = channel_index[gate_def['gate_marker_y']]
        xy = trim_quantiles(data[:, [ix, iy]], trim_quantile(gp))
        both_fixed = all(gp.get(f'fixed_threshold_{a}') is not None or gp.get(f'fixed_curve_{a}')
                         for a in ('x', 'y'))
        if len(xy) < 20 and not both_fixed:
            return {}
        default_algo = gate_def.get('algorithm', 'tail')

        def axis_params(axis: str, algo: str) -> dict:
            p = dict(gp)
            p['tail_fraction'] = tail_fraction_of(gp, f'_{axis}')
            p['mixture_components'] = int(gp.get(f'mixture_components_{axis}',
                                                 gp.get('mixture_components', 2)))
            p['mixture_cut'] = gp.get(f'mixture_cut_{axis}', gp.get('mixture_cut', 'outer'))
            lo, hi = axis_window(gate_def, axis, algo)
            p['axis_lo'] = float(gp.get(f'axis_lo_{axis}', lo))
            p['axis_hi'] = float(gp.get(f'axis_hi_{axis}', hi))
            return p

        within = {a: gp.get(f'within_{a}') if gp.get(f'within_{a}') in ('+', '-') else ''
                  for a in ('x', 'y')}
        if all(within.values()):
            within['y'] = ''
        thresholds, curves = {}, {}
        for axis in sorted(('x', 'y'), key=lambda a: bool(within[a])):
            k = 'xy'.index(axis)
            fixed_curve = gp.get(f'fixed_curve_{axis}')
            if fixed_curve:
                curves[axis] = np.asarray(fixed_curve, dtype=float)
                thresholds[axis] = float(curves[axis][0, 1])
                continue
            fixed = gp.get(f'fixed_threshold_{axis}')
            if fixed is not None:
                thresholds[axis] = float(fixed)
                continue
            algo = gp.get(f'algorithm_{axis}') or default_algo
            if algo == ALGORITHM_REPLICATE:
                return {}
            params = axis_params(axis, algo)
            used = xy
            if within[axis]:
                other = 'y' if axis == 'x' else 'x'
                limit = threshold_function(curves.get(other), thresholds[other])
                side = (xy[:, 1 - k] >= limit(xy[:, k])) == (within[axis] == '+')
                if int(side.sum()) >= MIN_EVENTS:
                    used = xy[side]
                params['other_cells'] = xy[~side, k]
            naive = algo == 'mixture' and params['mixture_cut'] == MIXTURE_CUT_NAIVE
            if naive and (not within[axis] or used is xy):
                params['other_cells'] = None
            col = used[:, k]
            if boundary_shape(gate_def, axis) in SLOPED_SHAPES \
                    and not bends_along_gap(gate_def, axis):
                knots = self.sloped_knots(gate_def, axis, col, used[:, 1 - k], algo, params,
                                           f'_{axis}')
                if knots is not None:
                    curves[axis] = knots
                    thresholds[axis] = float(knots[0, 1])
                    continue
            calc = crop_to_region(col, params['axis_lo'], params['axis_hi'])
            if len(calc) < MIN_EVENTS:
                calc = col
            if naive and threshold_naive(calc, params['other_cells']) is None:
                self.notes.append(f"{axis_channel(gate_def, axis)}: {NO_NAIVE_CELLS}")
            t = compute_threshold(calc, algo, params)
            thresholds[axis] = self._scaled(t, gp, f'_{axis}', axis_channel(gate_def, axis))
        for k, axis in enumerate('xy'):
            if not bends_along_gap(gate_def, axis) or axis in curves or (
                    gp.get(f'fixed_threshold_{axis}') is not None and not gp.get(f'bend_{axis}')):
                continue
            other = thresholds['yx'[k]]
            hold = {'+': lambda c, t=other: c >= t, '-': lambda c, t=other: c < t,
                    '': None}[within[axis]]
            knots = self.gap_knots(gate_def, axis, xy[:, [k, 1 - k]], thresholds[axis], hold)
            if knots is not None:
                curves[axis] = knots
        for axis, knots in curves.items():
            thresholds[axis] = float(knots[0, 1])
        return self._shifted_boundaries(gate_def, thresholds['x'], thresholds['y'],
                                        data[:, ix], data[:, iy], curves)

    def threshold_boundaries(self, gate_def: dict, tx: float, ty: float | None,
                             x_values: np.ndarray | None = None,
                             y_values: np.ndarray | None = None,
                             curves: dict | None = None) -> dict:
        """Boundary entries for a threshold gate at (tx[, ty]).

        curves : {axis: knots} of the axes whose thresholds are sloped (see
                 entry_curve); their entries keep the knots as ``curve_x`` /
                 ``curve_y`` and their outlines follow them. A 1dsep gate's
                 sloped threshold is drawn against its view channel
                 (*y_values*).
        """
        curves = {a: np.asarray(k, dtype=float) for a, k in (curves or {}).items()
                  if k is not None and len(k) >= 2}
        x_ch = gate_def.get('gate_marker_x')
        x_lo, x_hi = self._limits(x_ch, np.asarray(x_values if x_values is not None else []))
        x_lo, x_hi = min(x_lo, tx), max(x_hi, tx)
        regions = population_regions(gate_def)
        out = {}
        y_ch = gate_def.get('gate_marker_y')
        y_lo, y_hi = self._limits(y_ch, np.asarray(y_values if y_values is not None else []))
        kx, ky = curves.get('x'), curves.get('y')
        if kx is not None:
            x_lo, x_hi = min(x_lo, float(kx[:, 1].min())), max(x_hi, float(kx[:, 1].max()))
            y_lo, y_hi = min(y_lo, float(kx[:, 0].min())), max(y_hi, float(kx[:, 0].max()))
        if gate_def.get('gate_type') == '1dsep':
            for pop, region in regions.items():
                if kx is not None:
                    out[pop] = {'boundary': sloped_side_polygon(kx, region, x_lo, x_hi, y_lo, y_hi),
                                'threshold_x': float(tx), 'threshold_y': None, 'region': region,
                                'curve_x': kx.tolist()}
                    continue
                box = _rect(x_lo, tx) if region == REGION_BELOW else _rect(tx, x_hi)
                out[pop] = {'boundary': box, 'threshold_x': float(tx),
                            'threshold_y': None, 'region': region}
            return out
        y_lo, y_hi = min(y_lo, ty), max(y_hi, ty)
        if ky is not None:
            y_lo, y_hi = min(y_lo, float(ky[:, 1].min())), max(y_hi, float(ky[:, 1].max()))
            x_lo, x_hi = min(x_lo, float(ky[:, 0].min())), max(x_hi, float(ky[:, 0].max()))
        fx, fy = threshold_function(kx, tx), threshold_function(ky, ty)
        for pop, region in regions.items():
            if curves:
                boundary = sloped_region_polygon(region, fx, fy, x_lo, x_hi, y_lo, y_hi)
            else:
                boundary = region_polygon(region, tx, ty, x_lo, x_hi, y_lo, y_hi)
            out[pop] = {'boundary': boundary, 'threshold_x': float(tx),
                        'threshold_y': float(ty), 'region': region}
            for axis, knots in curves.items():
                out[pop][f'curve_{axis}'] = knots.tolist()
        return out

    def _calc_free(self, data, gate_def, channel_index) -> dict:
        """A polygon gate. The polygon belongs to the gate's first population
        not defined as REGION_OUTSIDE; populations defined so share the
        polygon and hold the events it leaves out."""
        regions = population_regions(gate_def)
        outside = [p for p, r in regions.items() if r == REGION_OUTSIDE]
        pop = next((p for p in regions if p not in outside), None if outside else 'in')
        entry = self._free_polygon(data, gate_def, channel_index, 'in').get('in')
        if not entry:
            return {}
        out = {} if pop is None else {pop: entry}
        for p in outside:
            out[p] = {**deepcopy(entry), 'region': REGION_OUTSIDE}
        return out

    def _free_polygon(self, data, gate_def, channel_index, pop) -> dict:
        """{*pop*: boundary entry} of a polygon gate's polygon, or {}."""
        gp = gate_def.get('gate_param', {}) or {}
        q = float(gp.get('quantile_trim', 0.001))
        ix = channel_index[gate_def['gate_marker_x']]
        y_ch = gate_def.get('gate_marker_y')
        if gate_def.get('algorithm') in ('landmarks', 'lymphocytes') and y_ch:
            import ag_landmarks
            calc = (ag_landmarks.landmark_gate if gate_def['algorithm'] == 'landmarks'
                    else ag_landmarks.lymphocyte_gate)
            polygon, notes = calc(data, gate_def, channel_index, self.transforms)
            self.notes.extend(notes)
            if polygon is None and gate_def['algorithm'] == 'landmarks':
                return self._calc_cells(data, gate_def, channel_index, pop)
            if polygon is None:
                return {}
            return {pop: {'boundary': polygon, 'threshold_x': None, 'threshold_y': None,
                          'region': REGION_INSIDE}}
        if gate_def.get('algorithm') == 'cells' and y_ch:
            return self._calc_cells(data, gate_def, channel_index, pop)
        if gate_def.get('algorithm') == 'not_debris' and y_ch:
            return self._calc_not_debris(data, gate_def, channel_index, pop)
        if not y_ch:
            col = trim_quantiles(data[:, ix], q)
            if len(col) < MIN_EVENTS:
                return {}
            lo, hi = float(col.min()), float(col.max())
            return {pop: {'boundary': _rect(lo, hi), 'range': [lo, hi],
                          'threshold_x': None, 'threshold_y': None, 'region': REGION_INSIDE}}
        cols = trim_quantiles(data[:, [ix, channel_index[y_ch]]], q)
        if len(cols) < 4:
            return {}
        if gate_def.get('algorithm') == 'ellipse':
            poly = _ellipse_polygon(cols, n_points=ELLIPSE_VERTICES)
        else:
            poly = _convex_hull_polygon(cols)
        if poly is None:
            return {}
        return {pop: {'boundary': poly, 'threshold_x': None, 'threshold_y': None,
                      'region': REGION_INSIDE}}

    def _calc_cells(self, data, gate_def, channel_index, pop) -> dict:
        """Cell gate on a pair of scatter channels: a rectangle from the
        debris cut on the forward-scatter axis to where the cells' density
        ends on each side.

        The debris cut is the lower side on the forward-scatter axis
        (``gate_param['debris_axis']``, 'x' or 'y'): a threshold between
        the debris and dead cells and the cells, by the gate's
        ``debris_algorithm`` (default DEFAULT_DEBRIS_ALGORITHM; see
        debris_cut), multiplied by its ``threshold_factor`` in raw units.
        On the events above the cut, the other three sides are the
        outermost points where each axis's density is still at least its
        fall-off (``edge_density_x`` / ``edge_density_y``, else
        ``edge_density``, default DEFAULT_EDGE_DENSITY) of its peak
        (density_edges). ``cell_side`` CELL_SIDE_DEBRIS keeps the events
        below the cut instead (a debris gate): the cut is then the upper
        side on the forward-scatter axis and the other sides come from the
        events below it. A pile of events at the top of either axis
        (saturation, more than ``saturation_fraction`` of the events,
        default 0.0005) is cut just below the pile; off-scale events (above
        SCALE_TOP) are left out of the calculation and the gate stops at
        the top of scale (saturation_cut).
        """
        gp = gate_def.get('gate_param', {}) or {}
        q = float(gp.get('quantile_trim', 0.001))
        chans = [gate_def['gate_marker_x'], gate_def['gate_marker_y']]
        xy = data[:, [channel_index[c] for c in chans]]
        if len(xy) < 50:
            return {}
        d = 1 if gp.get('debris_axis') == 'y' else 0
        sat_fraction = float(gp.get('saturation_fraction', 0.0005))
        piles = [saturation_cut(xy[:, k], sat_fraction) for k in range(2)]
        on = np.ones(len(xy), dtype=bool)
        for k in range(2):
            if piles[k] is not None:
                on &= xy[:, k] < piles[k]
        if int(on.sum()) >= 50:
            xy = xy[on]
        cut = self._scaled(debris_cut(xy[:, d], gp), gp, '', chans[d])
        debris = gp.get('cell_side') == CELL_SIDE_DEBRIS
        kept = xy[xy[:, d] < cut] if debris else xy[xy[:, d] >= cut]
        if len(kept) < 50:
            kept = xy
        bounds = []
        for k, ch in enumerate(chans):
            edge = float(gp.get(f'edge_density_{"xy"[k]}',
                                gp.get('edge_density', DEFAULT_EDGE_DENSITY)))
            lo, hi = density_edges(trim_quantiles(kept[:, k], q), edge)
            if k == d:
                if debris:
                    hi = cut
                else:
                    lo = cut
            if piles[k] is not None:
                hi = min(hi, piles[k])
            bounds.append((lo, hi))
        (x0, x1), (y0, y1) = bounds
        return {pop: {'boundary': _rect(x0, x1, y0, y1), 'threshold_x': None,
                      'threshold_y': None, 'region': REGION_INSIDE}}


    def _calc_not_debris(self, data, gate_def, channel_index, pop) -> dict:
        """Everything but the debris corner of a forward against side
        scatter plot: the events above the curve FSC^w x SSC^(2-w) =
        constant placed by not_debris_cut, out to the axis limits (or just
        below a saturated pile). Cells are kept wherever they sit on forward
        scatter, so a population that moves between samples (neutrophils in
        fixed whole blood) is not cut by a forward-scatter threshold. With
        no debris population the gate is the whole plot. ``debris_majority``
        is for samples in which the corner population is the large majority
        (see not_debris_cut); without cells above it the gate fails.

        The cut is placed with equal weights (w = 1); its pivot is the
        point on that curve at the median log forward-to-side ratio of the
        events near it. ``debris_fsc_weight`` (w, default
        DEFAULT_DEBRIS_FSC_WEIGHT, within DEBRIS_FSC_WEIGHT_RANGE) turns the
        curve about the pivot, changing its shape only: above 1 it leans
        towards a cut on forward scatter, below 1 towards a cut on side
        scatter. ``threshold_factor`` then moves the curve out from the
        corner (above 1) or in towards it (below 1) by that factor on both
        axes."""
        gp = gate_def.get('gate_param', {}) or {}
        chans = [gate_def['gate_marker_x'], gate_def['gate_marker_y']]
        xy = data[:, [channel_index[c] for c in chans]]
        if len(xy) < 50:
            return {}
        sat_fraction = float(gp.get('saturation_fraction', 0.0005))
        piles = [saturation_cut(xy[:, k], sat_fraction) for k in range(2)]
        lims = []
        for k, ch in enumerate(chans):
            lo, hi = self._limits(ch, xy[:, k])
            if piles[k] is not None:
                hi = min(hi, piles[k])
            lims.append((lo, hi))
        on = (xy[:, 0] > 0) & (xy[:, 1] > 0) & (xy[:, 0] < lims[0][1]) & (xy[:, 1] < lims[1][1])
        if int(on.sum()) < 50:
            return {}
        lx, ly = np.log10(xy[on, 0]), np.log10(xy[on, 1])
        s = lx + ly
        majority = bool(gp.get('debris_majority'))
        cut = not_debris_cut(s, float(gp.get('debris_gap', DEFAULT_DEBRIS_GAP)),
                             majority=majority)
        (x0, x1), (y0, y1) = lims
        if cut is None and majority:
            self.notes.append("no cells were found above the corner population")
            return {}
        if cut is None:
            return {pop: {'boundary': _rect(x0, x1, y0, y1), 'threshold_x': None,
                          'threshold_y': None, 'region': REGION_INSIDE}}
        near = np.abs(s - cut) <= 0.1
        d = float(np.median((lx - ly)[near] if near.sum() >= 20 else lx - ly))
        wx = float(np.clip(float(gp.get('debris_fsc_weight', DEFAULT_DEBRIS_FSC_WEIGHT)),
                           *DEBRIS_FSC_WEIGHT_RANGE))
        wy = 2.0 - wx
        cut = wx * (cut + d) / 2.0 + wy * (cut - d) / 2.0
        cut += (wx + wy) * np.log10(threshold_factor(gp, ''))

        def curve_y(v):
            return 10.0 ** ((cut - wx * np.log10(v)) / wy)

        def curve_x(v):
            return 10.0 ** ((cut - wy * np.log10(v)) / wx)

        floor = 1e-6 * max(x1, y1)
        xa = max(x0, curve_x(y1), floor)
        xb = min(x1, curve_x(max(y0, floor)))
        if not xb > xa:
            return {pop: {'boundary': _rect(x0, x1, y0, y1), 'threshold_x': None,
                          'threshold_y': None, 'region': REGION_INSIDE}}
        xs = np.geomspace(xa, xb, CURVE_POINTS)
        poly = [[float(v), float(curve_y(v))] for v in xs]
        if xb < x1:
            poly.append([float(x1), float(curve_y(xb))])
        poly += [[float(x1), float(y1)], [float(xa), float(y1)], poly[0]]
        return {pop: {'boundary': poly, 'threshold_x': None, 'threshold_y': None,
                      'region': REGION_INSIDE}}


def not_debris_cut(s: np.ndarray, gap: float = DEFAULT_DEBRIS_GAP, seed: int = 0,
                   majority: bool = False) -> float | None:
    """Cut on *s* = log10(forward scatter) + log10(side scatter) between the
    debris and the cells, or None when there is no debris population.

    A Gaussian mixture (2 to NOT_DEBRIS_MAX_COMPONENTS components, chosen by
    BIC) is fitted to *s*. The main cell component is the heaviest of all
    but the lowest one; every component whose mean lies at least *gap*
    below it is debris. The cut is the lowest point above the debris means
    and below the main mean where the debris components' posterior falls
    below 0.5. On a scatter plot the cut is the curve forward x side =
    constant, which follows the edge of the debris corner, so cells low on
    forward scatter but higher on side scatter stay above it.

    With *majority* the corner population is the large majority of the
    events (erythrocytes, debris) and the cells a minority above it: the
    heaviest component is the corner, those whose mean lies at least *gap*
    above it are cells, and the cut is the lowest point between the means of
    the other components and the lowest cell mean where the cell
    components' posterior reaches 0.5. None when there are no such cells.
    """
    from sklearn.mixture import GaussianMixture
    s = np.asarray(s, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) < 50:
        return None
    rng = np.random.default_rng(seed)
    sub = s if len(s) <= SCATTER_FIT_EVENTS else rng.choice(s, SCATTER_FIT_EVENTS, replace=False)
    sub = sub.reshape(-1, 1)
    best = None
    for k in range(2, NOT_DEBRIS_MAX_COMPONENTS + 1):
        gm = GaussianMixture(k, random_state=seed, n_init=2).fit(sub)
        bic = gm.bic(sub)
        if best is None or bic < best[0]:
            best = (bic, gm)
    gm = best[1]
    mu, w = gm.means_[:, 0], gm.weights_
    if majority:
        cells = mu >= mu[int(np.argmax(w))] + gap
        if not cells.any():
            return None
        grid = np.linspace(float(np.quantile(s, 0.001)), float(np.quantile(s, 0.999)), 512)
        post = gm.predict_proba(grid.reshape(-1, 1))[:, cells].sum(axis=1)
        hits = np.flatnonzero((grid > float(mu[~cells].max())) & (grid < float(mu[cells].min()))
                              & (post >= 0.5))
        return float(grid[hits[0]]) if len(hits) else None
    order = np.argsort(mu)
    main = max(order[1:], key=lambda j: w[j])
    debris = [j for j in range(len(mu)) if mu[j] <= mu[main] - gap]
    if not debris:
        return None
    grid = np.linspace(float(np.quantile(s, 0.001)), float(np.quantile(s, 0.999)), 512)
    post = gm.predict_proba(grid.reshape(-1, 1))[:, debris].sum(axis=1)
    between = (grid > float(mu[debris].max())) & (grid < float(mu[main])) & (post < 0.5)
    hits = np.flatnonzero(between)
    return float(grid[hits[0]]) if len(hits) else None


def singlet_ratio_band(area: np.ndarray, height: np.ndarray, width_sd: float = 3.0,
                       seed: int = 0) -> tuple[float, float]:
    """(lowest, highest) height-to-area ratio of the singlets.

    A Gaussian mixture (1 to SINGLET_MAX_COMPONENTS components, chosen by
    BIC) is fitted to log10(height / area). The singlet populations are the
    heaviest component and any other holding at least SINGLET_MIN_WEIGHT of
    the events whose ratio is within a factor SINGLET_RATIO_STEP of it;
    doublets, with about twice the area at the same height, sit near half
    the ratio and are left out. The band runs from the lowest singlet
    component's mean minus *width_sd* of its SDs to the highest one's mean
    plus *width_sd* SDs, so each population's own spread sets the width
    rather than the distance between populations.
    """
    from sklearn.mixture import GaussianMixture
    area = np.asarray(area, dtype=float)
    height = np.asarray(height, dtype=float)
    ok = (area > 0) & (height > 0)
    lr = np.log10(height[ok] / area[ok])
    lr = lr[np.isfinite(lr) & (lr > -1.0) & (lr < 0.3)]
    if len(lr) < 50:
        return 0.5, 1.2
    rng = np.random.default_rng(seed)
    sub = lr if len(lr) <= SCATTER_FIT_EVENTS else rng.choice(lr, SCATTER_FIT_EVENTS, replace=False)
    sub = sub.reshape(-1, 1)
    best = None
    for k in range(1, SINGLET_MAX_COMPONENTS + 1):
        gm = GaussianMixture(k, random_state=seed, n_init=2).fit(sub)
        bic = gm.bic(sub)
        if best is None or bic < best[0]:
            best = (bic, gm)
    gm = best[1]
    mu = gm.means_[:, 0]
    sd = np.sqrt(gm.covariances_.reshape(len(mu), -1)[:, 0])
    w = gm.weights_
    top = mu[int(np.argmax(w))]
    singlets = [j for j in range(len(mu))
                if mu[j] >= top - np.log10(SINGLET_RATIO_STEP) and w[j] >= SINGLET_MIN_WEIGHT]
    lo = min(mu[j] - width_sd * sd[j] for j in singlets)
    hi = max(mu[j] + width_sd * sd[j] for j in singlets)
    return float(10.0 ** lo), float(10.0 ** hi)


def debris_algorithm(gate_param: dict | None) -> str:
    """Threshold algorithm of a cells gate's debris cut
    (``gate_param['debris_algorithm']``, default DEFAULT_DEBRIS_ALGORITHM)."""
    algo = (gate_param or {}).get('debris_algorithm')
    return algo if algo in THRESHOLD_ALGORITHMS else DEFAULT_DEBRIS_ALGORITHM


def debris_cut(x: np.ndarray, gate_param: dict | None = None) -> float:
    """Forward-scatter value separating debris and dead cells from the
    cells (see GateCalculator._calc_cells), before any threshold factor.

    A pile of events at the top of *x* (saturation_cut) is left out and the
    rest quantile-trimmed (``quantile_trim``); the density used below leaves
    out the top 1% of the values (off-scale events would otherwise stretch
    its grid). Then, in order:

    1. the density minimum between the two highest density peaks, when it
       is a dip (density at most ``debris_valley_max``, default
       DEFAULT_DEBRIS_VALLEY_MAX, of the lower peak) with at least half of
       the events above it (debris and cells as two peaks, e.g. adipose
       tissue);
    2. else the gate's debris_algorithm on the values cropped to the
       ``axis_lo``/``axis_hi`` window, with the gate's own parameters
       (``mixture_components``, ``mixture_cut``, ``tail_fraction``), when the
       density at the cut is at most ``debris_max_density`` (default
       DEFAULT_DEBRIS_MAX_DENSITY) of the highest density above it (the
       cells' peak, whether or not debris is the tallest peak overall).
       The mixture is fitted on log10 scatter, where debris, dead cells and
       live cells are each close to a normal distribution (on a linear axis
       the cells' long right tail takes a component of its own), with
       DEFAULT_DEBRIS_MIXTURE_COMPONENTS components cut between the two
       highest (DEFAULT_DEBRIS_MIXTURE_CUT): debris and dead cells below,
       live cells above;
    3. else the lower point where the density falls to ``edge_density``
       (default DEFAULT_EDGE_DENSITY) of its peak: there is no debris
       population to separate (e.g. spleen after singlet gating).
    """
    from scipy.signal import find_peaks
    gp = gate_param or {}
    x = np.asarray(x, dtype=float)
    pile = saturation_cut(x, float(gp.get('saturation_fraction', 0.0005)))
    if pile is not None:
        x = x[x < pile]
    col = trim_quantiles(x, float(gp.get('quantile_trim', 0.001)))
    if len(col) < MIN_EVENTS:
        return float(col.min()) if len(col) else 0.0
    grid, density = _kde_grid(col[col <= np.quantile(col, 0.99)])
    peaks, _ = find_peaks(density)
    if len(peaks) >= 2:
        top = sorted(peaks[np.argsort(density[peaks])[::-1][:2]])
        p1, p2 = int(top[0]), int(top[1])
        v = p1 + int(np.argmin(density[p1:p2 + 1]))
        valley_max = float(gp.get('debris_valley_max', DEFAULT_DEBRIS_VALLEY_MAX))
        if density[v] <= valley_max * min(density[p1], density[p2]) \
                and float((col > grid[v]).mean()) >= 0.5:
            return float(grid[v])
    falloff = density_edges(col, float(gp.get('edge_density', DEFAULT_EDGE_DENSITY)))[0]
    algo = debris_algorithm(gp)
    calc = crop_to_region(col, float(gp.get('axis_lo', default_axis_lo(algo))),
                          float(gp.get('axis_hi', 0.99)))
    if len(calc) < MIN_EVENTS:
        calc = col
    if algo == 'mixture':
        positive = calc[calc > 0]
        t = float(10 ** threshold_mixture(
            np.log10(positive),
            n_components=int(gp.get('mixture_components', DEFAULT_DEBRIS_MIXTURE_COMPONENTS)),
            cut=str(gp.get('mixture_cut', DEFAULT_DEBRIS_MIXTURE_CUT)))) if len(positive) else 0.0
    else:
        t = float(compute_threshold(calc, algo, gp))
    above = grid > t
    if not above.any():
        return float(falloff)
    rel = float(np.interp(t, grid, density)) / float(density[above].max())
    max_density = float(gp.get('debris_max_density', DEFAULT_DEBRIS_MAX_DENSITY))
    return t if rel <= max_density else float(falloff)


def density_edges(x: np.ndarray, rel_density: float = DEFAULT_EDGE_DENSITY) -> tuple[float, float]:
    """(lo, hi): the lowest and highest points where the density of *x* is
    at least *rel_density* of its peak height (the extent of the events,
    leaving out sparse tails; a second population above that height is
    kept)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 20 or float(x.max()) == float(x.min()):
        return (float(x.min()), float(x.max())) if len(x) else (0.0, 0.0)
    grid, density = _kde_grid(x)
    keep = np.flatnonzero(density >= rel_density * float(density.max()))
    return float(grid[keep[0]]), float(grid[keep[-1]])


def saturation_cut(values: np.ndarray, min_fraction: float = 0.0005) -> float | None:
    """Cut that leaves out off-scale and saturated events: events above
    SCALE_TOP are off scale; a pile of events within 0.1% of the top of
    scale of the maximum on-scale value is saturated. Returns the value just
    below the pile, SCALE_TOP when there are off-scale events and no pile,
    or None when there is neither."""
    values = np.asarray(values, dtype=float)
    off = SCALE_TOP if bool(np.any(values > SCALE_TOP)) else None
    values = values[values <= SCALE_TOP]
    if not len(values):
        return off
    edge = float(values.max()) - 1e-3 * SCALE_TOP
    if float(np.mean(values >= edge)) <= min_fraction:
        return off
    return edge - 1e-3 * SCALE_TOP


def _convex_hull_polygon(xy: np.ndarray) -> list | None:
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(xy)
    except Exception:
        return None
    verts = [[float(a), float(b)] for a, b in xy[hull.vertices]]
    verts.append(verts[0])
    return verts


ELLIPSE_VERTICES = 10


def ellipse_area_scale(n_points: int) -> float:
    """Radius factor giving an n-vertex polygon the area of its ellipse."""
    return math.sqrt(2.0 * math.pi / (n_points * math.sin(2.0 * math.pi / n_points)))


def _ellipse_polygon(xy: np.ndarray, n_points: int = ELLIPSE_VERTICES,
                     n_sd: float = 3.0) -> list | None:
    """The 3 SD ellipse of *xy* as an n-vertex polygon of the same area
    (models saved with the retired 'ellipse' algorithm)."""
    try:
        cx, cy = xy[:, 0].mean(), xy[:, 1].mean()
        vals, vecs = np.linalg.eigh(np.cov(xy.T))
    except Exception:
        return None
    k = ellipse_area_scale(n_points)
    a = k * n_sd * math.sqrt(abs(vals[0]))
    b = k * n_sd * math.sqrt(abs(vals[1]))
    angle = math.atan2(vecs[1, 0], vecs[0, 0])
    t = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    xr = a * np.cos(t) * math.cos(angle) - b * np.sin(t) * math.sin(angle) + cx
    yr = a * np.cos(t) * math.sin(angle) + b * np.sin(t) * math.cos(angle) + cy
    poly = [[float(p), float(q)] for p, q in zip(xr, yr)]
    poly.append(poly[0])
    return poly


def ellipse_as_polygon(coords, n_points: int = ELLIPSE_VERTICES) -> list:
    """The ellipse traced by the closed polygon *coords* as an n-vertex
    polygon of the same area, vertices spaced evenly in the ellipse's own
    angle: used to turn stored ellipses into 10-vertex polygons.

    The ellipse is recovered from the polygon's area moments (centroid and
    second moments), which a densely traced ellipse matches exactly.
    """
    pts = np.asarray(coords, dtype=float)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        return [list(map(float, p)) for p in coords]
    x, y = pts[:, 0], pts[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = cross.sum() / 2.0
    if abs(area) < 1e-15:
        return [list(map(float, p)) for p in coords]
    cx = ((x + xn) * cross).sum() / (6.0 * area)
    cy = ((y + yn) * cross).sum() / (6.0 * area)
    sxx = ((x * x + x * xn + xn * xn) * cross).sum() / (12.0 * area) - cx * cx
    syy = ((y * y + y * yn + yn * yn) * cross).sum() / (12.0 * area) - cy * cy
    sxy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cross).sum() / (24.0 * area) - cx * cy
    vals, vecs = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]))
    # A uniform ellipse with semi-axes a, b has second moments a²/4 and b²/4.
    axes = 2.0 * np.sqrt(np.clip(vals, 0.0, None)) * ellipse_area_scale(n_points)
    t = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    out = [[float(cx + axes[0] * math.cos(a) * vecs[0, 0] + axes[1] * math.sin(a) * vecs[0, 1]),
            float(cy + axes[0] * math.cos(a) * vecs[1, 0] + axes[1] * math.sin(a) * vecs[1, 1])]
           for a in t]
    out.append(list(out[0]))
    return out


# ---------------------------------------------------------------------------
# Replicated thresholds
# ---------------------------------------------------------------------------

def _threshold_on_channel(gate_def: dict, entries: dict, channel: str):
    """The threshold a calculated threshold gate has on *channel*, or None."""
    if not entries or is_shape_boundary(entries) \
            or gate_def.get('gate_type') not in THRESHOLD_TYPES:
        return None
    first = next(iter(entries.values()))
    if gate_def.get('gate_marker_x') == channel and first.get('threshold_x') is not None:
        return float(first['threshold_x'])
    if gate_def.get('gate_type') == '2dsep' and gate_def.get('gate_marker_y') == channel \
            and first.get('threshold_y') is not None:
        return float(first['threshold_y'])
    return None


def channel_thresholds(gate_defs: list[dict], boundaries: dict) -> dict[str, float]:
    """Where positive events start on each channel, as the model's gates place
    it: {channel: median threshold of the trained threshold gates on it}.
    Channels without a trained threshold gate are left out."""
    by_name = gates_by_name(gate_defs)
    found: dict[str, list[float]] = {}
    for g in gate_defs:
        eff = effective_gate_def(g, by_name)
        if eff.get('gate_type') not in THRESHOLD_TYPES:
            continue
        entries = boundaries.get(g['gate_name']) or {}
        for channel in {eff.get('gate_marker_x'), eff.get('gate_marker_y')} - {None, ''}:
            t = _threshold_on_channel(eff, entries, channel)
            if t is not None:
                found.setdefault(channel, []).append(t)
    return {channel: float(np.median(v)) for channel, v in found.items()}


def scatter_reference_population(gate_defs: list[dict], marker_channels) -> str | None:
    """The population an unstained sample is measured in: the deepest
    population on the way to the anchor population (anchor_population)
    reached through gates on no channel of *marker_channels*, such as the
    scatter singlets above a viability gate. None without an anchor or when
    the first gate on the way already uses a marker channel."""
    anchor = anchor_population(gate_defs)
    if not anchor:
        return None
    by_name = gates_by_name(gate_defs)
    gate, pop = split_population_key(anchor, by_name)
    path = []
    while gate and gate in by_name and (gate, pop) not in path:
        path.append((gate, pop))
        g = by_name[gate]
        gate, pop = g.get('parent_gate'), g.get('parent_popul')
    markers = set(marker_channels)
    found = None
    for gate, pop in reversed(path):
        if set(gate_channels(effective_gate_def(by_name[gate], by_name))) & markers:
            break
        found = population_key(gate, pop)
    return found


def _curve_on_channel(gate_def: dict, entries: dict, channel: str, cond: str | None):
    """Knots of a sloped threshold a calculated threshold gate has on
    *channel*, changing with *cond*, or None."""
    if not cond or not entries or is_shape_boundary(entries) \
            or gate_def.get('gate_type') not in THRESHOLD_TYPES:
        return None
    first = next(iter(entries.values()))
    for axis in threshold_axes(gate_def):
        if axis_channel(gate_def, axis) == channel and condition_channel(gate_def, axis) == cond:
            knots = entry_curve(first, axis)
            if knots is not None:
                return knots
    return None


def resolve_replicates(gate_def: dict, data: np.ndarray, channel_index: dict,
                       result: 'GatingResult', by_name: dict,
                       transforms: dict | None = None,
                       notes: list | None = None,
                       axis_limits: dict | None = None,
                       borrow_below: int = 0,
                       cache: dict | None = None,
                       tail: dict | None = None) -> tuple[dict, str]:
    """Copy of *gate_def* (an effective definition) with the thresholds of
    its replicated axes fixed in ``gate_param['fixed_threshold_x/y']``, and
    the knots of its sloped replicated axes in ``fixed_curve_x/y``.

    *result* holds the gates applied so far to *data* (boundaries and
    population masks over its rows). Returns (definition, '') or
    (None, reason) when a source is missing or cannot be calculated.
    A threshold calculated on a reference population is multiplied by the
    axis's threshold factor (raw units, *transforms*); one copied from a
    gate is copied as it is. Factors not applied are added to *notes*.
    A sloped axis copies a source gate's sloped threshold when that gate
    has one on the same channel against the same other channel (otherwise
    its straight threshold), and calculates a sloped threshold on a
    reference population against the other channel there (display limits
    *axis_limits*, see GateCalculator).

    Thresholds that the populations above place better are fixed too: see
    ag_thresholds_above.thresholds_from_above (gates on two markers with
    SLOPE_NEGATIVES_AUTO) and, with *borrow_below* above 0,
    ag_thresholds_above.borrow_thresholds. An algorithm chosen from the
    expected expression that does not suit the cells is replaced
    (ag_population_shape; *cache*: a dict shared by the gates of one run), and
    so is one borrowed from a population that differs too much from the parent.
    *tail*, a dict, is given what axes_with_tail needs to tell which
    thresholds depend on the tail fraction: 'axes' already placed with it, and
    'gate_def', the definition before its replicated axes are fixed.
    """
    import ag_population_shape
    import ag_thresholds_above as above
    placed: set = set()
    gate_def = without_naive_cells(gate_def, result, by_name, notes)
    gate_def = above.thresholds_from_above(gate_def, data, channel_index, result, by_name,
                                           transforms, notes, placed)
    gate_def = ag_population_shape.checked_on_parent(gate_def, data, channel_index, result,
                                                     by_name, transforms, notes)
    gate_def = ag_population_shape.thresholds_by_shape(gate_def, data, channel_index, result,
                                                       by_name, transforms, notes, cache, placed)
    gate_def = above.borrow_thresholds(gate_def, data, channel_index, result, by_name,
                                       borrow_below, notes)
    if tail is not None:
        tail.update(axes=placed, gate_def=gate_def)
    return fix_replicated_axes(gate_def, data, channel_index, result, by_name, transforms, notes,
                               axis_limits)


def without_naive_cells(gate_def: dict, result: 'GatingResult', by_name: dict,
                        notes: list | None = None) -> dict:
    """*gate_def*, in which a threshold taken from naive T cells
    (ag_expression.naive_threshold) is calculated as its source's 'otherwise'
    says where there are fewer than EDGE_MIN_EVENTS of them."""
    out = gate_def
    for axis, src in replicate_sources(gate_def).items():
        if not src or not src.get('otherwise'):
            continue
        gate, population = split_population_key(src['population'], by_name)
        mask = result.population_mask(gate, population)
        n = 0 if mask is None else int(np.count_nonzero(mask))
        channel = axis_channel(gate_def, axis)
        if notes is not None and n < EDGE_FEW_EVENTS:
            notes.append(f"{channel}: only {n} cells of {population}, too few for its threshold"
                         if n < EDGE_MIN_EVENTS else
                         f"{channel}: threshold rests on only {n} cells of {population}")
        if n >= EDGE_MIN_EVENTS:
            continue
        if out is gate_def:
            out = deepcopy(gate_def)
        gp, before = out['gate_param'], src['otherwise']
        two = gate_def.get('gate_type') == '2dsep'
        s = f'_{axis}' if two else ''
        for key, name in ((f'replicate_{axis}', 'replicate'), (f'expected_{axis}', 'expected'),
                          (f'borrowed_{axis}', 'borrowed'), (f'mixture_components{s}', 'components'),
                          (f'mixture_cut{s}', 'cut')):
            if before.get(name) is None:
                gp.pop(key, None)
            else:
                gp[key] = deepcopy(before[name])
        if before.get('tail') is not None and own_tail_fraction(gp, s) is None:
            gp[f'tail_fraction{s}'] = before['tail']
        if two:
            gp[f'algorithm_{axis}'] = before['algorithm']
        if not two or axis == 'x':
            out['algorithm'] = before['algorithm']
    return out


def _limited(threshold: float, values: np.ndarray, src: dict) -> float:
    """*threshold*, lowered where fewer of *values* than the replicate source's
    'at_least_above' (a share) lie above it."""
    share = src.get('at_least_above')
    return threshold if share is None else min(threshold, float(np.quantile(values, 1.0 - share)))


def fix_replicated_axes(gate_def: dict, data: np.ndarray, channel_index: dict,
                        result: 'GatingResult', by_name: dict, transforms: dict | None = None,
                        notes: list | None = None, axis_limits: dict | None = None
                        ) -> tuple[dict, str]:
    """The part of resolve_replicates for the axes set to replicate, and the
    events above the parent that a split boundary uses: thresholds that the
    gate calculates itself stay as they are."""
    import ag_thresholds_above as above
    gate_def = above.with_events_above_parent(gate_def, data, channel_index, result, by_name)
    sources = replicate_sources(gate_def)
    if not sources:
        return gate_def, ''
    out = deepcopy(gate_def)
    gp = out.setdefault('gate_param', {})
    for axis, src in sources.items():
        channel = axis_channel(gate_def, axis)
        cond = condition_channel(gate_def, axis)
        sloped = boundary_shape(gate_def, axis) in SLOPED_SHAPES
        # A curve along the gap is found on the gate's own cells.
        gap = bends_along_gap(gate_def, axis)
        if not src:
            return None, f"no replicate source chosen for {channel}"
        if src.get('gate'):
            origin = by_name.get(src['gate'])
            if origin is None:
                return None, f"replicate source gate '{src['gate']}' does not exist"
            eff = effective_gate_def(origin, by_name)
            entries = result.boundaries.get(src['gate'])
            knots = _curve_on_channel(eff, entries, channel, cond) if sloped else None
            if knots is not None:
                gp[f'fixed_curve_{axis}'] = knots.tolist()
                gp[f'fixed_threshold_{axis}'] = float(knots[0, 1])
                continue
            t = _threshold_on_channel(eff, entries, channel)
            if t is None:
                return None, (f"gate '{src['gate']}' has no threshold on {channel} "
                              "to replicate")
        else:
            key = src['population']
            mask = result.population_mask(*split_population_key(key, result.masks))
            if mask is None or channel not in channel_index:
                return None, f"reference population {key} is not available"
            q = trim_quantile(gp)
            suffix = f'_{axis}' if gate_def.get('gate_type') == '2dsep' else ''
            algo = src.get('algorithm') if src.get('algorithm') in THRESHOLD_ALGORITHMS else 'tail'
            params = {'tail_fraction': tail_fraction_of(gp, suffix),
                      'mixture_components': gp.get(f'mixture_components{suffix}',
                                                   gp.get('mixture_components', 2)),
                      'mixture_cut': gp.get(f'mixture_cut{suffix}', gp.get('mixture_cut', 'outer')),
                      'axis_lo': float(gp.get(f'axis_lo{suffix}', default_axis_lo(algo))),
                      'axis_hi': float(gp.get(f'axis_hi{suffix}', 0.99))}
            for k in ('slope_slices', 'slope_min_events', 'slope_body', 'slope_negatives',
                      'slope_level'):
                if k in gp:
                    params[k] = gp[k]
            if sloped and not gap and cond in channel_index:
                pair = trim_quantiles(np.asarray(data)[mask][:, [channel_index[channel],
                                                                 channel_index[cond]]], q)
                calc = GateCalculator(axis_limits, transforms)
                knots = calc.sloped_knots(gate_def, axis, pair[:, 0], pair[:, 1], algo,
                                           params, suffix) if len(pair) >= MIN_EVENTS else None
                if notes is not None:
                    notes.extend(calc.notes)
                if knots is not None:
                    gp[f'fixed_curve_{axis}'] = knots.tolist()
                    gp[f'fixed_threshold_{axis}'] = float(knots[0, 1])
                    continue
            values = trim_quantiles(np.asarray(data)[mask, channel_index[channel]], q)
            if len(values) < MIN_EVENTS:
                return None, f"reference population {key} has too few events"
            calc = crop_to_region(values, params['axis_lo'], params['axis_hi'])
            if len(calc) < MIN_EVENTS:
                calc = values
            t = _limited(compute_threshold(calc, algo, params), values, src)
            beside = (src.get('beside') or {}).get('population')
            if beside:
                here, there = split_population_key(key, result.masks), \
                    split_population_key(beside, result.masks)
                mask = result.population_mask(*there)
                other = np.empty(0) if mask is None else trim_quantiles(
                    np.asarray(data)[mask, channel_index[channel]], q)
                if len(other) >= EDGE_MIN_EVENTS:
                    t_other = _limited(compute_threshold(
                        crop_to_region(other, params['axis_lo'], params['axis_hi']), algo, params),
                        other, src)
                    if t - t_other > EDGE_CARRIED:
                        t = t_other
                        if notes is not None:
                            notes.append(f"{channel}: {here[1]} carry it; threshold of {there[1]}")
            t, note = scale_threshold(t,
                                      threshold_factor(gp, suffix),
                                      (transforms or {}).get(channel))
            if note and notes is not None:
                notes.append(f"{channel}: {note}")
            if gap:
                gp[f'bend_{axis}'] = True
        gp[f'fixed_threshold_{axis}'] = float(t)
    return out, ''


# ---------------------------------------------------------------------------
# Gate application
# ---------------------------------------------------------------------------

def _edge_clamped(values: np.ndarray, limits) -> np.ndarray:
    """*values* with off-scale events moved just inside the display limits,
    where the plots draw them."""
    if limits is None or len(limits) < 2:
        return values
    lo, hi = float(limits[0]), float(limits[1])
    if not hi > lo:
        return values
    eps = 1e-6 * (hi - lo)
    return np.clip(values, lo + eps, hi - eps)

def population_masks(gate_def: dict, boundary: dict, data: np.ndarray,
                     channel_index: dict, axis_limits: dict | None = None,
                     tissue=None) -> dict[str, np.ndarray]:
    """Boolean masks over *data* rows for each population of one gate.

    *gate_def* must be the effective definition (see effective_gate_def).
    axis_limits : {channel: (lo, hi)} display limits; polygons and ranges
                  test off-scale events on the axis edge (see the module
                  notes). Thresholds are open-ended and ignore them.
    tissue      : tissue of the events (one name, or an array), which chooses
                  among the outlines of a population (ag_outlines).
    Returns {} when a channel is missing or the boundary is empty.
    """
    if not boundary:
        return {}
    chans = gate_channels(gate_def)
    if any(ch not in channel_index for ch in chans):
        return {}
    limits = axis_limits or {}
    if is_shape_boundary(boundary):
        return _shape_masks(boundary, data, channel_index, limits)
    gate_type = gate_def.get('gate_type')
    n = len(data)
    x = data[:, channel_index[chans[0]]] if chans else np.zeros(n)
    regions = population_regions(gate_def, boundary)
    masks: dict[str, np.ndarray] = {}

    if gate_type in THRESHOLD_TYPES:
        first = next(iter(boundary.values()))
        tx = first.get('threshold_x')
        if tx is None:
            return {}
        curve_x, curve_y = entry_curve(first, 'x'), entry_curve(first, 'y')
        cond_x = gate_def.get('gate_marker_y')
        if curve_x is not None:
            if cond_x not in channel_index:
                return {}
            above_x = x >= curve_values(curve_x, data[:, channel_index[cond_x]])
        else:
            above_x = x >= float(tx)
        if gate_type == '1dsep':
            for pop in boundary:
                region = regions.get(pop, REGION_ABOVE)
                masks[pop] = above_x.copy() if region == REGION_ABOVE else ~above_x
            return masks
        ty = first.get('threshold_y')
        if ty is None or len(chans) < 2:
            return {}
        y = data[:, channel_index[chans[1]]]
        above_y = y >= (curve_values(curve_y, x) if curve_y is not None else float(ty))
        for pop in boundary:
            masks[pop] = quadrant_mask(regions.get(pop, 'x+y+'), above_x, above_y)
        if any(entry.get('outlines') for entry in boundary.values()):
            import ag_outlines
            masks = ag_outlines.outline_masks(masks, boundary, x, y, tissue)
        return masks

    from matplotlib.path import Path as MplPath
    x = _edge_clamped(x, limits.get(chans[0])) if chans else x
    y = (_edge_clamped(data[:, channel_index[chans[1]]], limits.get(chans[1]))
         if len(chans) > 1 else None)
    for pop, entry in boundary.items():
        rng = entry.get('range')
        if rng is not None and len(chans) == 1:
            masks[pop] = (x >= float(rng[0])) & (x <= float(rng[1]))
            continue
        coords = np.asarray(entry.get('boundary') or [], dtype=float)
        if coords.ndim != 2 or coords.shape[0] < 3 or y is None:
            masks[pop] = np.zeros(n, dtype=bool)
            continue
        inside = MplPath(coords).contains_points(np.column_stack([x, y]))
        masks[pop] = ~inside if regions.get(pop) == REGION_OUTSIDE else inside
    return masks


def _shape_masks(boundary: dict, data: np.ndarray, channel_index: dict,
                 axis_limits: dict | None = None) -> dict[str, np.ndarray]:
    """Masks of shapes as drawn: inside each polygon, or within each range,
    on the entry's own ``shape_channels``, with off-scale events on the
    axis edge (see population_masks). {} when a channel is missing."""
    from matplotlib.path import Path as MplPath
    limits = axis_limits or {}
    n = len(data)
    masks: dict[str, np.ndarray] = {}
    for pop, entry in boundary.items():
        chans = [c for c in entry['shape_channels'] if c]
        if any(c not in channel_index for c in chans):
            return {}
        x = _edge_clamped(data[:, channel_index[chans[0]]], limits.get(chans[0]))
        if len(chans) == 1:
            rng = entry.get('range')
            masks[pop] = ((x >= float(rng[0])) & (x <= float(rng[1]))
                          if rng is not None else np.zeros(n, dtype=bool))
            continue
        coords = np.asarray(entry.get('boundary') or [], dtype=float)
        if coords.ndim != 2 or coords.shape[0] < 3:
            masks[pop] = np.zeros(n, dtype=bool)
            continue
        y = _edge_clamped(data[:, channel_index[chans[1]]], limits.get(chans[1]))
        inside = MplPath(coords).contains_points(np.column_stack([x, y]))
        masks[pop] = ~inside if entry.get('region') == REGION_OUTSIDE else inside
    return masks


def boundary_drift(gate_def: dict, boundary: dict, reference: dict) -> float | None:
    """How far a recalculated boundary moved from the reference, in
    transformed units: the largest threshold shift for threshold gates (for
    a sloped threshold, the largest shift along it, over the other channel's
    range covered by either boundary's knots), the centroid distance for
    polygon gates."""
    if not boundary or not reference:
        return None
    gate_type = gate_def.get('gate_type')
    a = next(iter(boundary.values()))
    b = next(iter(reference.values()))
    if gate_type in THRESHOLD_TYPES:
        shifts = []
        for axis in ('x', 'y'):
            key = f'threshold_{axis}'
            if a.get(key) is None or b.get(key) is None:
                continue
            ka, kb = entry_curve(a, axis), entry_curve(b, axis)
            if ka is None and kb is None:
                shifts.append(abs(float(a[key]) - float(b[key])))
                continue
            ends = np.concatenate([k[:, 0] for k in (ka, kb) if k is not None])
            c = np.linspace(float(ends.min()), float(ends.max()), CURVE_POINTS)
            fa = threshold_function(ka, float(a[key]))
            fb = threshold_function(kb, float(b[key]))
            shifts.append(float(np.max(np.abs(fa(c) - fb(c)))))
        return max(shifts) if shifts else None
    shifts = []
    for pop, entry in boundary.items():
        ref = reference.get(pop)
        if not ref:
            continue
        pa = np.asarray(entry.get('boundary') or [], dtype=float)
        pb = np.asarray(ref.get('boundary') or [], dtype=float)
        if pa.ndim == 2 and pb.ndim == 2 and len(pa) and len(pb):
            shifts.append(float(np.linalg.norm(pa.mean(axis=0) - pb.mean(axis=0))))
    return max(shifts) if shifts else None


class GatingStopped(Exception):
    """Raised by run_gating when its stop_check asks it to stop."""


@dataclass
class GatingResult:
    """Outcome of running a gate hierarchy on one event array.

    boundaries   : {gate: {pop: entry}} as applied, with n_events/fraction.
    masks        : {gate: {pop: bool mask over the array's rows}}.
    parent_masks : {gate: bool mask of the events the gate was applied to}.
    status       : {gate: {'source', 'drift', 'flag', 'message'}}; source is
                   'trained', 'fixed', 'recalculated' or 'reference';
                   flag is None, 'drift', 'failed' or 'skipped'.
    stopped      : True when the run was stopped before every gate was
                   applied (see run_gating's keep_partial).
    """
    boundaries: dict = field(default_factory=dict)
    masks: dict = field(default_factory=dict)
    parent_masks: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    stopped: bool = False

    def population_mask(self, gate_name: str, pop_name: str) -> np.ndarray | None:
        return (self.masks.get(gate_name) or {}).get(pop_name)


class TissueOfEvents:
    """Tissue of each event of one array: one name for all, or an array."""

    def __init__(self, tissue, n: int):
        self.one = tissue if isinstance(tissue, str) else None
        self.each = None if tissue is None or isinstance(tissue, str) or len(tissue) != n \
            else np.asarray(tissue)

    def of(self, mask: np.ndarray):
        return self.one if self.each is None else self.each[mask]

    def where_lives(self, population: dict | None, mask: np.ndarray) -> np.ndarray | None:
        """Which events of *mask* are from a sample that can hold the
        population; None when it can live in all of them."""
        from ag_cell_types import lives_here
        lives_in = (population or {}).get('tissue')
        if not lives_in or (self.one is None and self.each is None):
            return None
        if self.each is None:
            return None if lives_here(lives_in, self.one) else np.zeros(int(mask.sum()), dtype=bool)
        names, at = np.unique(self.each[mask], return_inverse=True)
        return np.array([lives_here(lives_in, str(t)) for t in names], dtype=bool)[at]

    def where_any_lives(self, gate_def: dict, mask: np.ndarray) -> np.ndarray | None:
        """Which events of *mask* set the thresholds of a gate: those of the
        tissues that its tissue-specific populations live in, or None for all
        (also when these are too few)."""
        special = [p for p in (gate_def.get('populations') or {}).values() if (p or {}).get('tissue')]
        here = [self.where_lives(p, mask) for p in special]
        if not here or any(h is None for h in here):
            return None
        rows = np.logical_or.reduce(here)
        return rows if int(rows.sum()) >= MIN_EVENTS else None


def run_gating(gate_defs: list[dict], data: np.ndarray, channel_index: dict,
               reference: dict | None = None, modes: dict | None = None,
               default_mode: str = MODE_FIXED,
               drift_limit: float = DEFAULT_DRIFT_LIMIT,
               drift_action: str = 'flag',
               axis_limits: dict | None = None,
               stop_check=None, keep_partial: bool = False,
               transforms: dict | None = None, borrow_below: int = 0,
               tissue=None, tail_fraction: float | None = None, sample=None) -> GatingResult:
    """Run a gate hierarchy on one transformed event array.

    Without *reference* every gate is calculated from the data (training).
    With *reference*, each gate uses its mode from *modes* (default
    *default_mode*): ``fixed`` applies the reference boundary;
    ``recalculate`` computes a new one, falls back to the reference if that
    fails, and flags a shift larger than *drift_limit*. With
    ``drift_action='reference'`` a flagged gate uses the reference instead.

    Each gate is applied to its parent population only, in hierarchy order.
    *stop_check*, when given, is called before each gate; when it returns
    True the run stops by raising GatingStopped, or, with *keep_partial*,
    returns the gates applied so far with ``stopped`` set.
    *transforms* (see GateCalculator) are needed for threshold factors.
    With *borrow_below*, tail thresholds of a calculated gate whose parent
    has fewer events than this are calculated on a larger population above
    it (ag_thresholds_above.borrow_thresholds); 0 always uses the parent.
    *tissue* names the tissue of the events (one name, or an array with one
    per event; several joined by ';'). A population that lives in one tissue
    (``populations[pop]['tissue']``) is left out where the tissue is another,
    with the gates below it, and its gate is calculated on the events of its
    own tissue (ag_outlines, ag_cell_types.lives_here).
    *tail_fraction* is the tail fraction of the gates without one of their
    own (the model's tail strictness); by default DEFAULT_TAIL_FRACTION. The
    status of a calculated gate lists the axes whose thresholds depend on it
    in ``tail_axes``.
    *sample* names the sample of each event, when they are of several: the
    gate of transitional B cells is calculated on those with memory B cells
    (ag_outlines.add_transitional).
    """
    with model_tail_fraction(tail_fraction):
        return _run_gating(gate_defs, data, channel_index, reference, modes, default_mode,
                           drift_limit, drift_action, axis_limits, stop_check, keep_partial,
                           transforms, borrow_below, tissue, sample)


def _run_gating(gate_defs, data, channel_index, reference, modes, default_mode, drift_limit,
                drift_action, axis_limits, stop_check, keep_partial, transforms, borrow_below,
                tissue, sample) -> GatingResult:
    """run_gating with the tail fraction in use (model_tail_fraction)."""
    import ag_outlines
    data = np.asarray(data)
    n = len(data)
    tissues = TissueOfEvents(tissue, n)
    elsewhere: set[str] = set()          # populations of other tissues
    shape_cache: dict = {}
    by_name = gates_by_name(gate_defs)
    calc = GateCalculator(axis_limits, transforms)
    modes = modes or {}
    result = GatingResult()
    root = np.ones(n, dtype=bool)

    for gate_def in ordered_gate_defs(gate_defs):
        if stop_check is not None and stop_check():
            if keep_partial:
                result.stopped = True
                return result
            raise GatingStopped()
        name = gate_def['gate_name']
        eff = effective_gate_def(gate_def, by_name)
        parent_gate = gate_def.get('parent_gate')
        if parent_gate:
            parent_pop = gate_def.get('parent_popul')
            parent_mask = result.population_mask(parent_gate, parent_pop)
            if population_key(parent_gate, parent_pop) in elsewhere:
                elsewhere |= {population_key(name, p) for p in population_regions(eff)}
                result.status[name] = {'source': None, 'drift': None, 'flag': None,
                                       'message': f"{parent_gate}/{parent_pop} is not a population "
                                                  "of this tissue"}
                continue
            if parent_mask is None:
                result.status[name] = {'source': None, 'drift': None, 'flag': 'skipped',
                                       'message': f"parent population {parent_gate}/{parent_pop} "
                                                  "is not available"}
                continue
        else:
            parent_mask = root
        parent_data = data[parent_mask]
        parent_tissue = tissues.of(parent_mask)

        ref = (reference or {}).get(name)
        mode = modes.get(name, default_mode) if reference is not None else MODE_RECALCULATE
        status = {'source': None, 'drift': None, 'flag': None, 'message': ''}
        boundary: dict = {}

        if mode == MODE_FIXED:
            boundary = deepcopy(ref) if ref else {}
            status['source'] = 'fixed'
            if not boundary:
                status['flag'] = 'failed'
                status['message'] = 'no stored boundary'
        else:
            notes: list[str] = []
            tail: dict = {}
            try:
                resolved, reason = resolve_replicates(eff, data, channel_index, result, by_name,
                                                      transforms=calc.transforms, notes=notes,
                                                      axis_limits=calc.axis_limits,
                                                      borrow_below=borrow_below, cache=shape_cache,
                                                      tail=tail)
                if resolved is None:
                    status['message'] = reason
                    boundary = {}
                else:
                    if parent_gate:
                        resolved = ag_outlines.limit_to_outline(
                            resolved, by_name.get(parent_gate),
                            (result.boundaries.get(parent_gate) or {}).get(parent_pop))
                    here = tissues.where_any_lives(eff, parent_mask)
                    own = parent_data if here is None else parent_data[here]
                    boundary = calc.calculate(own, resolved, channel_index,
                                              trained=result.boundaries, by_name=by_name)
                    boundary = ag_outlines.add_outlines(eff, boundary, parent_data, channel_index,
                                                        parent_tissue, ref)
                    boundary, straight = ag_outlines.add_transitional(
                        eff, boundary, data, channel_index, result, by_name, sample, ref)
                    notes.extend([*calc.notes, *([straight] if straight else [])])
                    if notes:
                        log_notes(name, notes)
                        status['message'] = '; '.join(notes)
            except Exception as exc:
                log.warning("gate %s: calculation failed: %s", name, exc)
                status['message'] = str(exc)
                boundary = {}
            status['source'] = 'trained' if reference is None else 'recalculated'
            if tail:
                status['tail_axes'] = sorted({*tail['axes'],
                                              *axes_with_tail(tail['gate_def'], boundary)})
            if not boundary:
                if ref:
                    boundary = deepcopy(ref)
                    status['source'] = 'reference'
                    status['flag'] = 'failed'
                    status['message'] = status['message'] or 'too few events to calculate'
                else:
                    status['flag'] = 'failed'
                    status['message'] = status['message'] or 'too few events to calculate'
            elif ref:
                drift = boundary_drift(eff, boundary, ref)
                status['drift'] = drift
                if drift is not None and drift > drift_limit:
                    status['flag'] = 'drift'
                    status['message'] = f"moved {drift:.3g} from the reference"
                    if drift_action == 'reference':
                        boundary = deepcopy(ref)
                        status['source'] = 'reference'

        result.status[name] = status
        if not boundary:
            continue
        masks_parent = population_masks(eff, boundary, parent_data, channel_index,
                                        axis_limits=calc.axis_limits, tissue=parent_tissue)
        if not masks_parent:
            status['flag'] = status['flag'] or 'failed'
            status['message'] = status['message'] or 'gate channels not in the data'
            continue
        parent_idx = np.flatnonzero(parent_mask)
        full_masks = {}
        n_parent = int(parent_mask.sum())
        for pop, m in masks_parent.items():
            here = tissues.where_lives((eff.get('populations') or {}).get(pop), parent_mask)
            if here is not None:
                if len(here) and not here.any():
                    elsewhere.add(population_key(name, pop))
                    continue
                m = m & here
            full = np.zeros(n, dtype=bool)
            full[parent_idx[m]] = True
            full_masks[pop] = full
            if pop in boundary:
                k = int(m.sum())
                boundary[pop]['n_events'] = k
                boundary[pop]['fraction'] = float(k / n_parent) if n_parent else 0.0
        result.masks[name] = full_masks
        result.parent_masks[name] = parent_mask
        result.boundaries[name] = boundary
    return result


def train_boundaries(gate_defs: list[dict], data: np.ndarray, channel_index: dict,
                     axis_limits: dict | None = None, done: dict | None = None,
                     stop_check=None, transforms: dict | None = None,
                     tissue=None, tail_fraction: float | None = None, sample=None) -> GatingResult:
    """Calculate every gate from pooled training data (see run_gating).

    done       : {gate: boundary} already trained (a paused training run);
                 these are applied as they are and only the other gates are
                 calculated.
    stop_check : called before each gate; when it returns True training
                 stops and the gates trained so far are returned with
                 ``stopped`` set.
    """
    if not done:
        return run_gating(gate_defs, data, channel_index, reference=None,
                          axis_limits=axis_limits, stop_check=stop_check, keep_partial=True,
                          transforms=transforms, tissue=tissue, tail_fraction=tail_fraction,
                          sample=sample)
    modes = {g['gate_name']: (MODE_FIXED if g['gate_name'] in done else MODE_RECALCULATE)
             for g in gate_defs}
    result = run_gating(gate_defs, data, channel_index, reference=dict(done), modes=modes,
                        axis_limits=axis_limits, stop_check=stop_check, keep_partial=True,
                        transforms=transforms, tissue=tissue, tail_fraction=tail_fraction,
                        sample=sample)
    for status in result.status.values():
        if status.get('source') in ('recalculated', 'fixed'):
            status['source'] = 'trained'
    return result


# ---------------------------------------------------------------------------
# Population statistics
# ---------------------------------------------------------------------------

def _resolve_stats_parent(spec, result: GatingResult) -> tuple[str, np.ndarray | None]:
    """Mask of a stats-parent spec: 'root', 'gate/pop', or a gate name whose
    applied-to events are used. The mask is None for 'root' (all events) and
    for a spec naming no gate or population gated in this sample."""
    if spec in (None, '', 'root'):
        return 'root', None
    spec = str(spec)
    if spec in result.parent_masks:
        return spec, result.parent_masks[spec]
    if '/' in spec:
        gate, pop = split_population_key(spec, result.masks)
        return spec, result.population_mask(gate, pop)
    return spec, None


def population_table(gate_defs: list[dict], result: GatingResult,
                     n_total: int | None = None) -> list[dict]:
    """One row per population with counts and fractions.

    Columns: key ('gate/pop'), gate, population, label, n_events,
    parent_key, n_parent, fraction_of_parent, and — when the gate's
    ``stats_parent`` names a reference for this population — stats_parent,
    n_stats_parent and fraction_of_stats_parent. ``stats_parent`` maps a
    population name to 'root', 'gate/pop', or a gate name. When the reference
    is not found in this sample, n_stats_parent is None, the fraction is NaN
    and stats_parent_missing is True.
    """
    rows = []
    for gate_def in ordered_gate_defs(gate_defs):
        name = gate_def['gate_name']
        masks = result.masks.get(name)
        if not masks:
            continue
        parent_mask = result.parent_masks.get(name)
        n_parent = int(parent_mask.sum()) if parent_mask is not None else int(n_total or 0)
        parent_key = (population_key(gate_def['parent_gate'], gate_def.get('parent_popul'))
                      if gate_def.get('parent_gate') else 'root')
        pops = gate_def.get('populations') or {}
        stats_parent = gate_def.get('stats_parent') or {}
        for pop, m in masks.items():
            k = int(m.sum())
            row = {
                'key': population_key(name, pop),
                'gate': name,
                'population': pop,
                'label': (pops.get(pop) or {}).get('label', pop),
                'n_events': k,
                'parent_key': parent_key,
                'n_parent': n_parent,
                'fraction_of_parent': float(k / n_parent) if n_parent else float('nan'),
            }
            spec = stats_parent.get(pop) if isinstance(stats_parent, dict) else None
            if spec:
                label, sp_mask = _resolve_stats_parent(spec, result)
                row['stats_parent'] = label
                if sp_mask is None and label != 'root':
                    row['n_stats_parent'] = None
                    row['fraction_of_stats_parent'] = float('nan')
                    row['stats_parent_missing'] = True
                else:
                    n_sp = int(sp_mask.sum()) if sp_mask is not None else int(n_total or len(m))
                    row['n_stats_parent'] = n_sp
                    row['fraction_of_stats_parent'] = float(k / n_sp) if n_sp else float('nan')
            rows.append(row)
    return rows


def population_medians(gate_defs: list[dict], result: GatingResult, data: np.ndarray,
                       channel_index: dict, channels: list[str],
                       min_events: int = 1) -> dict[tuple[str, str], float]:
    """Median of each channel within each population: {(pop key, channel): value}.
    Populations with fewer than *min_events* events are left out."""
    out: dict[tuple[str, str], float] = {}
    cols = [(ch, channel_index[ch]) for ch in channels if ch in channel_index]
    for gate_def in gate_defs:
        name = gate_def['gate_name']
        for pop, m in (result.masks.get(name) or {}).items():
            if int(m.sum()) < min_events:
                continue
            sub = data[m]
            key = population_key(name, pop)
            for ch, ci in cols:
                out[(key, ch)] = float(np.median(sub[:, ci]))
    return out


def ancestor_channels(gate_defs: list[dict], gate_name: str) -> list[str]:
    """Channels used by a gate and all its ancestors (its 'type' markers)."""
    by_name = gates_by_name(gate_defs)
    chans: list[str] = []
    seen = set()
    cur = by_name.get(gate_name)
    while cur is not None and cur.get('gate_name') not in seen:
        seen.add(cur.get('gate_name'))
        for ch in gate_channels(effective_gate_def(cur, by_name)):
            if ch not in chans:
                chans.append(ch)
        cur = by_name.get(cur.get('parent_gate') or '')
    return chans


# ---------------------------------------------------------------------------
# Transforms and portability
# ---------------------------------------------------------------------------

TRANSFORM_KEYS = ('id', 'scale_t', 'linear_a', 'logicle_w', 'logicle_m', 'logicle_a',
                  'log_m', 'limits')


def transform_params(transform) -> dict:
    """JSON-safe parameters of a Honeychrome Transform object."""
    out = {}
    for key in TRANSFORM_KEYS:
        value = getattr(transform, key, None)
        if isinstance(value, np.generic):
            value = value.item()
        if key == 'limits' and value is not None:
            value = [float(v) for v in value]
        out[key] = value
    return out


class _Identity:
    def apply(self, v):
        return np.asarray(v, dtype=float)

    def inverse(self, v):
        return np.asarray(v, dtype=float)


def make_transform(params: dict | None):
    """Object with apply()/inverse() for a transform parameter dict.

    Linear (id 0), logicle (1) and log (2) use FlowKit, as Honeychrome's
    Transform does; anything else (e.g. time) is the identity.
    """
    if not params:
        return _Identity()
    tid = params.get('id')
    from flowkit import transforms as fk
    if tid == 0:
        return fk.LinearTransform(param_t=float(params.get('scale_t', 262144)),
                                  param_a=float(params.get('linear_a', 100)))
    if tid == 1:
        return fk.LogicleTransform(param_t=float(params.get('scale_t', 262144)),
                                   param_w=float(params.get('logicle_w', 0.5)),
                                   param_m=float(params.get('logicle_m', 4.5)),
                                   param_a=float(params.get('logicle_a', 0.0)))
    if tid == 2:
        return fk.LogTransform(param_t=float(params.get('scale_t', 262144)),
                               param_m=float(params.get('log_m', 6)))
    return _Identity()


def same_transform(a: dict | None, b: dict | None, tol: float = 1e-9) -> bool:
    """True when two parameter dicts define the same transform (limits are
    display-only and ignored)."""
    if not a or not b:
        return False
    for key in TRANSFORM_KEYS:
        if key == 'limits':
            continue
        va, vb = a.get(key), b.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            if abs(float(va) - float(vb)) > tol * max(1.0, abs(float(va))):
                return False
        elif va != vb:
            return False
    return True


def densify_polygon(coords, points_per_edge: int = 64,
                    max_spacing: float | None = None) -> np.ndarray:
    """Insert evenly spaced points along each polygon edge, so the shape
    survives a non-linear change of axis transform.

    points_per_edge : pieces each edge is cut into.
    max_spacing : when given, an edge is cut only into as many pieces (up
        to *points_per_edge*) as keep them no longer than this, so a
        polygon whose edges are already short gains no points and repeated
        conversions do not multiply its vertices.
    """
    coords = np.asarray(coords, dtype=float)
    if len(coords) < 2:
        return coords
    out = []
    for a, b in zip(coords[:-1], coords[1:]):
        pieces = points_per_edge
        if max_spacing:
            length = float(np.hypot(*(b - a)))
            pieces = min(points_per_edge, max(1, int(np.ceil(length / max_spacing))))
        t = np.linspace(0.0, 1.0, pieces, endpoint=False)[:, None]
        out.append(a + t * (b - a))
    out.append(coords[-1:])
    return np.vstack(out)


def _convert(values, src, dst) -> np.ndarray:
    return np.asarray(dst.apply(src.inverse(np.asarray(values, dtype=float))), dtype=float)


def simplify_polygon(coords, tolerance: float) -> np.ndarray:
    """Drop the vertices of a closed polygon that lie within *tolerance* of
    the straight line through the vertices kept on either side of them
    (Douglas-Peucker). The outline moves by at most *tolerance*; the first
    and last vertex are kept, so a closed polygon stays closed."""
    coords = np.asarray(coords, dtype=float)
    n = len(coords)
    if n < 4:
        return coords
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    split = int(np.argmax(np.hypot(*(coords - coords[0]).T)))
    keep[split] = True
    stack = [(0, split), (split, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = coords[i], coords[j]
        pts = coords[i + 1:j]
        ab = b - a
        length = float(np.hypot(*ab))
        if length == 0.0:
            dist = np.hypot(*(pts - a).T)
        else:
            dist = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / length
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return coords[keep]


# Longest piece of a polygon edge when boundaries are converted between axis
# transforms, and the largest shift allowed when the converted outline is
# simplified again; both on the transformed scale (where an axis spans about
# 0 to 1).
DENSIFY_SPACING = 1.0 / 256
SIMPLIFY_TOLERANCE = 1e-4


def remap_boundaries(gate_defs: list[dict], boundaries: dict, src_params: dict,
                     dst_params: dict, transform_factory=make_transform,
                     points_per_edge: int = 64) -> tuple[dict, dict]:
    """Convert boundaries from one set of channel transforms to another.

    src_params / dst_params : {channel: transform parameter dict}, keyed by
        the channel names used in *gate_defs*. Channels whose transforms
        match, or that have no source parameters, are left unchanged.

    Returns (new boundaries, {channel: 'same' | 'remapped' | 'unknown'}).
    Thresholds convert exactly. With *points_per_edge* above 1, polygon
    edges longer than DENSIFY_SPACING are cut into pieces (at most
    *points_per_edge*) before conversion, and the converted outline is
    simplified to within SIMPLIFY_TOLERANCE, so repeated conversions keep
    the vertices the shape needs rather than multiplying them.
    """
    report: dict[str, str] = {}
    cache: dict[str, tuple] = {}

    def converter(ch):
        if ch in cache:
            return cache[ch]
        sp, dp = (src_params or {}).get(ch), (dst_params or {}).get(ch)
        if not sp or not dp:
            report[ch] = 'unknown'
            cache[ch] = None
        elif same_transform(sp, dp):
            report[ch] = 'same'
            cache[ch] = None
        else:
            report[ch] = 'remapped'
            cache[ch] = (transform_factory(sp), transform_factory(dp))
        return cache[ch]

    by_name = gates_by_name(gate_defs)
    out = deepcopy(boundaries)
    for name, entries in out.items():
        gdef = by_name.get(name)
        if gdef is None:
            continue
        eff = effective_gate_def(gdef, by_name)
        chans = gate_channels(eff)
        for entry in entries.values():
            shape = [c for c in (entry.get('shape_channels') or []) if c]
            convs = [converter(ch) for ch in (shape or chans)]
            if not any(convs):
                continue
            for key, k in (('threshold_x', 0), ('threshold_y', 1)):
                if entry.get(key) is not None and k < len(convs) and convs[k]:
                    entry[key] = float(_convert([entry[key]], *convs[k])[0])
            for axis in ('x', 'y'):
                knots = entry_curve(entry, axis)
                if knots is None or shape:
                    continue
                along = converter(axis_channel(eff, axis))
                across = converter(condition_channel(eff, axis))
                if along:
                    knots[:, 1] = _convert(knots[:, 1], *along)
                if across:
                    knots[:, 0] = _convert(knots[:, 0], *across)
                entry[f'curve_{axis}'] = clean_knots(knots)
            if entry.get('range') is not None and convs[0]:
                entry['range'] = [float(v) for v in _convert(entry['range'], *convs[0])]
            for outline in entry.get('outlines') or []:
                points = densify_polygon(np.asarray(outline['boundary'], dtype=float),
                                         points_per_edge, max_spacing=DENSIFY_SPACING)
                for k in range(min(2, len(convs))):
                    if convs[k]:
                        points[:, k] = _convert(points[:, k], *convs[k])
                outline['boundary'] = simplify_polygon(points, SIMPLIFY_TOLERANCE).tolist()
            coords = np.asarray(entry.get('boundary') or [], dtype=float)
            if coords.ndim == 2 and coords.shape[1] == 2 and len(coords):
                dense = points_per_edge > 1 and (eff.get('gate_type') in POLYGON_TYPES or shape)
                if dense:
                    coords = densify_polygon(coords, points_per_edge,
                                             max_spacing=DENSIFY_SPACING)
                for k in range(min(2, len(convs))):
                    if convs[k]:
                        coords[:, k] = _convert(coords[:, k], *convs[k])
                if dense:
                    coords = simplify_polygon(coords, SIMPLIFY_TOLERANCE)
                entry['boundary'] = coords.tolist()
    return out, report


def remap_model(model: dict, dst_params: dict,
                transform_factory=make_transform) -> tuple[dict, list[str]]:
    """Convert a normalised model's boundaries to the transforms *dst_params*.

    *dst_params* is {channel: transform parameter dict} for the experiment
    the model is being used in. The model's own ``transforms`` are the
    source; a model without them (format 1) is returned unchanged, since
    normalize_model has already warned about it.

    Returns (model, messages). The returned model's ``transforms`` describe
    the converted boundaries.
    """
    src = model.get('transforms') or {}
    if not src:
        return model, []
    gate_defs = model.get('gate_definitions') or []
    new_boundaries, report = remap_boundaries(
        gate_defs, model.get('trained_boundaries') or {},
        src, dst_params, transform_factory=transform_factory,
    )
    out = deepcopy(model)
    out['trained_boundaries'] = new_boundaries
    for key in ('template', 'template_original'):
        templates = {g['gate_name']: g[key] for g in gate_defs if g.get(key)}
        if not templates:
            continue
        new_templates, template_report = remap_boundaries(
            gate_defs, templates, src, dst_params, transform_factory=transform_factory,
        )
        for ch, status in template_report.items():
            report.setdefault(ch, status)
        for g in out['gate_definitions']:
            if g.get('gate_name') in new_templates:
                g[key] = new_templates[g['gate_name']]
    remapped = sorted(ch for ch, s in report.items() if s == 'remapped')
    for ch in remapped:
        out['transforms'][ch] = deepcopy(dst_params[ch])
    messages = []
    if remapped:
        messages.append(
            "Boundaries were converted to this experiment's axis transforms on: "
            + ", ".join(remapped)
        )
    no_source = sorted(ch for ch, s in report.items() if s == 'unknown' and ch not in src)
    no_target = sorted(ch for ch, s in report.items()
                       if s == 'unknown' and ch in src and ch not in (dst_params or {}))
    if no_source:
        messages.append(
            "The model has no stored transform for: " + ", ".join(no_source)
            + ". Boundaries on these channels are used as stored."
        )
    if no_target:
        messages.append(
            "This experiment has no transform for: " + ", ".join(no_target)
            + ". Boundaries on these channels are used as stored."
        )
    return out, messages


def gates_on_channel(gate_defs: list[dict], boundaries: dict, channel: str) -> set:
    """Names of the gates whose definition, imported shapes or stored
    boundary use *channel*."""
    by_name = gates_by_name(gate_defs)
    out = {g['gate_name'] for g in gate_defs
           if channel in referenced_channels(effective_gate_def(g, by_name))}
    for name, entries in (boundaries or {}).items():
        if any(channel in ((e or {}).get('shape_channels') or []) for e in (entries or {}).values()):
            out.add(name)
    return out


def remap_channel_transform(gate_defs: list[dict], trained_boundaries: dict, channel: str,
                            old_params: dict, new_params: dict,
                            transform_factory=make_transform,
                            points_per_edge: int = 1) -> bool:
    """Convert, in place, every boundary on *channel* from one transform to another.

    Used when the axis transform of a channel is changed while a model is
    open, so that gates keep their place in the data. Covers the trained
    boundaries and each gate's ``template`` and ``template_original``.
    The transform is changed in many small steps (an axis being dragged), so
    polygon edges are not subdivided by default: only the vertices move, and
    repeated conversions do not multiply them.
    Returns True when the two transforms differ and boundaries were converted.
    """
    if not old_params or not new_params or same_transform(old_params, new_params):
        return False
    src, dst = {channel: old_params}, {channel: new_params}
    names = gates_on_channel(gate_defs, trained_boundaries, channel)
    converted, _ = remap_boundaries(gate_defs,
                                    {n: trained_boundaries[n] for n in names if n in trained_boundaries},
                                    src, dst, transform_factory=transform_factory,
                                    points_per_edge=points_per_edge)
    trained_boundaries.update(converted)
    for key in ('template', 'template_original'):
        templates = {g['gate_name']: g[key] for g in gate_defs
                     if g.get(key) and g['gate_name'] in names}
        if not templates:
            continue
        converted, _ = remap_boundaries(gate_defs, templates, src, dst,
                                        transform_factory=transform_factory,
                                        points_per_edge=points_per_edge)
        for g in gate_defs:
            if g.get('gate_name') in converted:
                g[key] = converted[g['gate_name']]
    return True


def rename_channels(gate_defs: list[dict], alignment: dict) -> list[dict]:
    """Copy of *gate_defs* with axis channels, and the channels of imported
    shapes and landmark markers, renamed via {old: new}."""
    out = deepcopy(gate_defs)
    for g in out:
        for key in ('gate_marker_x', 'gate_marker_y'):
            if g.get(key) in alignment:
                g[key] = alignment[g[key]]
        landmarks = (g.get('gate_param') or {}).get('landmarks')
        if landmarks:
            g['gate_param']['landmarks'] = {
                role: ({m: alignment.get(c, c) for m, c in value.items()}
                       if isinstance(value, dict) else alignment.get(value, value))
                for role, value in landmarks.items()}
        for key in ('template', 'template_original'):
            if g.get(key):
                g[key] = rename_boundary_channels({'g': g[key]}, alignment)['g']
    return out


def rename_boundary_channels(boundaries: dict, alignment: dict) -> dict:
    """Copy of {gate: {pop: entry}} with each shape's channels renamed via
    {old: new}."""
    out = deepcopy(boundaries or {})
    for entries in out.values():
        for entry in (entries or {}).values():
            if isinstance(entry, dict) and entry.get('shape_channels'):
                entry['shape_channels'] = [alignment.get(c, c) for c in entry['shape_channels']]
    return out


def rekey(mapping: dict | None, alignment: dict) -> dict:
    """Copy of a per-channel dict with keys renamed via {old: new}.

    A renamed entry takes precedence over an unrenamed one that already has
    the new name."""
    mapping = mapping or {}
    out = {k: v for k, v in mapping.items() if k not in alignment}
    out.update({alignment[k]: v for k, v in mapping.items() if k in alignment})
    return out


# ---------------------------------------------------------------------------
# .agmodel format
# ---------------------------------------------------------------------------

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def to_jsonable(obj):
    """Copy of *obj* with numpy values converted to JSON types and
    non-finite floats replaced by None."""
    return _jsonable(obj)


def _digest_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    return str(obj)


def content_digest(obj) -> str:
    """SHA-256 of *obj* pickled: a quick test, within one session, of
    whether nested state has changed. Pickling skips writing every number
    as text, so large states (gate templates of many populations) are
    digested several times faster than as JSON. The same content built
    with dictionary keys in another order can give another digest, which
    costs only a refresh or save that was not needed. Objects that cannot
    be pickled are digested as sorted JSON, numpy values converted and
    other objects counted by their text. Not for digests kept on disk.
    """
    try:
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    except (pickle.PicklingError, TypeError, AttributeError):
        try:
            text = json.dumps(obj, sort_keys=True, default=_digest_default)
        except (TypeError, ValueError):
            text = json.dumps(_jsonable(obj), sort_keys=True, default=_digest_default)
        data = text.encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def serialisable_boundaries(boundaries: dict) -> dict:
    """Boundaries with numpy values converted for JSON."""
    return _jsonable(boundaries)


def new_model(gate_defs: list[dict], boundaries: dict, *, channel_map: dict,
              transforms: dict, training_summary: dict, metadata: dict,
              af: dict | None = None, qc: dict | None = None,
              application: dict | None = None) -> dict:
    """Assemble a format-2 model dict. *application* may hold the model's
    ``tail_fraction`` (see run_gating), which is left out when it is the
    default."""
    modes = {g['gate_name']: MODE_FIXED for g in gate_defs}
    app = {'mode_per_gate': modes, 'default_mode': MODE_FIXED,
           'drift_limit': DEFAULT_DRIFT_LIMIT, 'drift_action': 'flag'}
    app.update(application or {})
    if app.get('tail_fraction') in (None, DEFAULT_TAIL_FRACTION):
        app.pop('tail_fraction', None)
    meta = dict(metadata)
    meta.setdefault('n_gates', len(gate_defs))
    meta.setdefault('n_populations', sum(len(g.get('populations') or {}) for g in gate_defs))
    return _jsonable({
        'format_version': MODEL_FORMAT_VERSION,
        'metadata': meta,
        'gate_definitions': gate_defs,
        'trained_boundaries': boundaries,
        'channel_map': channel_map,
        'transforms': transforms,
        'training_summary': training_summary,
        'af': af or {'sample_af_profiles': {}},
        'qc': qc or {'enabled': False, 'settings': {}, 'fingerprints': {}},
        'application': app,
    })


def normalize_model(model: dict, copy: bool = True,
                    simplify: bool = True) -> tuple[dict, list[str]]:
    """Validate a loaded model and upgrade format 1 to format 2.

    copy : work on a deep copy of *model* (the default); False completes
        *model* itself, for a model dict nothing else refers to.
    simplify : drop template vertices that do not change an outline by more
        than SIMPLIFY_TOLERANCE (see simplify_templates).

    Returns (model, warnings). Raises ValueError for unsupported versions or
    a malformed gate list.
    """
    warnings: list[str] = []
    version = model.get('format_version')
    if version not in (1, 2):
        raise ValueError(f"Unsupported model format_version {version!r}.")
    m = deepcopy(model) if copy else model
    gate_defs = m.get('gate_definitions')
    if not isinstance(gate_defs, list):
        raise ValueError("Model has no gate_definitions list.")
    repaired = []
    for g in gate_defs:
        if not g.get('gate_name'):
            raise ValueError("A gate definition has no gate_name.")
        g.setdefault('populations', {})
        g.setdefault('gate_param', {})
        g.setdefault('stats_parent', {})
        g.setdefault('origin_gate', None)
        if not g.get('parent_gate'):
            g['parent_gate'] = None
            g['parent_popul'] = 'root'
        sp = g['stats_parent']
        if isinstance(sp, dict):
            for k, v in list(sp.items()):
                if isinstance(v, str) and v.endswith('/'):
                    sp[k] = v.rstrip('/')
                    if g['gate_name'] not in repaired:
                        repaired.append(g['gate_name'])
    slashed = replace_name_slashes(
        gate_defs, m.setdefault('trained_boundaries', {}),
        keyed=((m.get('application') or {}).get('mode_per_gate'),
               (m.get('training_summary') or {}).get('gate_fingerprints')))
    if slashed:
        shown = _name_summary(slashed)
        warnings.append(
            f"{len(slashed)} gate(s) had '/' in their gate or population names, where it "
            f"separates gate and population. It is now '\u2215' (division slash), which looks "
            f"the same: {shown}. Results gated with the old names need gating again.")
    if repaired:
        shown = _name_summary(repaired)
        warnings.append(
            f"The statistics parents of {len(repaired)} gate(s) ended in '/' and named no "
            f"population, so their frequencies were divided by all events. They now name the "
            f"gate itself: {shown}. Run gating again to update their frequencies."
        )
    ordered_gate_defs(gate_defs)
    if simplify:
        simplify_templates(gate_defs)
    m.setdefault('trained_boundaries', {})
    m.setdefault('channel_map', {})
    if version == 1:
        warnings.append(
            "This model was saved before transform settings were recorded; "
            "gates are applied as stored, without checking that the experiment's "
            "axis transforms match."
        )
        m['transforms'] = {}
        m.setdefault('af', {'sample_af_profiles': {}})
        m.setdefault('qc', {'enabled': False, 'settings': {}, 'fingerprints': {}})
        m['format_version'] = MODEL_FORMAT_VERSION
    m.setdefault('transforms', {})
    m.setdefault('training_summary', {})
    m.setdefault('af', {'sample_af_profiles': {}})
    m.setdefault('qc', {'enabled': False, 'settings': {}, 'fingerprints': {}})
    app = m.setdefault('application', {})
    app.setdefault('default_mode', MODE_FIXED)
    app.setdefault('drift_limit', DEFAULT_DRIFT_LIMIT)
    app.setdefault('drift_action', 'flag')
    if app.get('tail_fraction') is None:
        app.pop('tail_fraction', None)
    else:
        try:
            app['tail_fraction'] = checked_tail_fraction(app['tail_fraction'])
        except ValueError:
            warnings.append(f"The tail strictness of the model ({app.pop('tail_fraction')}) is not "
                            f"valid; {tail_fraction_text(DEFAULT_TAIL_FRACTION)} is used.")
    modes = app.setdefault('mode_per_gate', {})
    for g in gate_defs:
        if modes.get(g['gate_name']) not in APPLICATION_MODES:
            modes[g['gate_name']] = app['default_mode']
    retired = migrate_retired_algorithms(gate_defs, m['trained_boundaries'])
    if retired:
        warnings.append(
            "The 'ellipse' algorithm is no longer offered; these gates now use 'cells' "
            "and their stored ellipses were converted to 10-vertex polygons (train again "
            "to calculate them with 'cells'): " + _name_summary(retired))
    untrained = [g['gate_name'] for g in gate_defs
                 if g['gate_name'] not in m['trained_boundaries']]
    if untrained and len(untrained) == len(gate_defs):
        warnings.append(f"None of the {len(gate_defs)} gates is trained yet; train the model "
                        "to calculate them.")
    elif untrained:
        warnings.append(f"{len(untrained)} of {len(gate_defs)} gates are untrained (train the "
                        f"model to calculate them): {_name_summary(untrained)}.")
    return m, warnings


def _name_summary(names: list, shown: int = 8) -> str:
    """The first *shown* names, then how many more there are, so a long list
    stays one line in a message."""
    head = ", ".join(names[:shown])
    return head + (f" and {len(names) - shown} more" if len(names) > shown else '')


def simplify_templates(gate_defs: list[dict]) -> int:
    """Simplify, in place, the polygon outlines in each gate's ``template``
    and ``template_original`` to within SIMPLIFY_TOLERANCE. Outlines saved
    before conversions simplified them can hold many thousands of vertices
    along edges that are straight on the plot. Returns the number of
    vertices removed."""
    by_name = gates_by_name(gate_defs)
    removed = 0
    for g in gate_defs:
        eff = effective_gate_def(g, by_name)
        for key in ('template', 'template_original'):
            for entry in (g.get(key) or {}).values():
                if not isinstance(entry, dict):
                    continue
                if eff.get('gate_type') not in POLYGON_TYPES and not any(entry.get('shape_channels') or []):
                    continue
                coords = entry.get('boundary')
                if not coords or len(coords) < 4:
                    continue
                arr = np.asarray(coords, dtype=float)
                if arr.ndim != 2 or arr.shape[1] != 2:
                    continue
                kept = simplify_polygon(arr, SIMPLIFY_TOLERANCE)
                if len(kept) < len(arr):
                    removed += len(arr) - len(kept)
                    entry['boundary'] = kept.tolist()
    return removed


def migrate_retired_algorithms(gate_defs: list[dict], boundaries: dict) -> list[str]:
    """Replace the retired 'ellipse' algorithm with 'cells', in place, and
    turn the stored ellipses of those gates into 10-vertex polygons of the
    same area. Returns the names of the gates changed."""
    changed = []
    for g in gate_defs:
        hit = False
        if g.get('algorithm') == 'ellipse':
            g['algorithm'] = 'cells'
            hit = True
            for entry in (boundaries.get(g['gate_name']) or {}).values():
                coords = entry.get('boundary')
                if coords and len(coords) > ELLIPSE_VERTICES + 1:
                    entry['boundary'] = ellipse_as_polygon(coords)
        if g.get('proposed_algorithm') == 'ellipse':
            g['proposed_algorithm'] = 'cells'
            hit = True
        if hit:
            changed.append(g['gate_name'])
    return changed


def read_model(path, simplify: bool = True) -> tuple[dict, list[str]]:
    """Load and normalise an ``.agmodel`` file (*simplify*: see normalize_model)."""
    with open(path, 'r', encoding='utf-8') as fh:
        return normalize_model(json.load(fh), copy=False, simplify=simplify)


def write_model(path, model: dict) -> None:
    """Write a model dict as indented JSON.

    The file is written beside *path* and then moved into place, so an
    interrupted write leaves any previous file intact.
    """
    import os
    from pathlib import Path

    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(_jsonable(model), fh, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Export to a FlowKit GatingStrategy
# ---------------------------------------------------------------------------

def sloped_export_outlines(gate_def: dict, entries: dict) -> dict:
    """{population: closed outline} of a threshold gate with sloped
    thresholds, reaching EXPORT_SPAN_MARGIN spans of the boundary's own range
    past it on every side, so the exported polygon gates hold the events
    beyond the display limits as the open-ended thresholds do. {} when no
    threshold is sloped."""
    first = next(iter((entries or {}).values()), {})
    tx, ty = first.get('threshold_x'), first.get('threshold_y')
    curves = {a: entry_curve(first, a) for a in ('x', 'y')}
    curves = {a: k for a, k in curves.items() if k is not None}
    if tx is None or not curves:
        return {}
    xs, ys = [float(tx)], [] if ty is None else [float(ty)]
    for axis, knots in curves.items():
        along, across = (xs, ys) if axis == 'x' else (ys, xs)
        along.extend(knots[:, 1].tolist())
        across.extend(knots[:, 0].tolist())

    def wide(values):
        lo, hi = float(min(values)), float(max(values))
        span = max(hi - lo, 1.0)
        return lo - EXPORT_SPAN_MARGIN * span, hi + EXPORT_SPAN_MARGIN * span

    limits = {gate_def.get('gate_marker_x'): wide(xs), gate_def.get('gate_marker_y'): wide(ys or [0.0, 1.0])}
    built = GateCalculator(limits).threshold_boundaries(
        gate_def, float(tx), None if ty is None else float(ty), curves=curves)
    return {pop: e['boundary'] for pop, e in built.items()}


def model_to_gating_strategy(gate_defs: list[dict], boundaries: dict, transformations: dict,
                             gate_name_prefix: str = '', tissue: str | None = None):
    """Build a FlowKit GatingStrategy from model gates, in Honeychrome's
    conventions: coordinates on the transformed scale with
    ``transformation_ref`` set to the channel.

    transformations : {channel: Transform} (only ``.xform`` is used).

    Threshold gates become one open-ended rectangle gate per population (a
    region of three quadrants, or of two opposite ones, a polygon gate on
    its outline; a gate with a sloped threshold, a polygon gate reaching far
    past the data, see sloped_export_outlines); polygon gates become polygon
    gates, and a population outside one its complement. A population with an
    elliptical outline for samples of *tissue* becomes that polygon, and one
    that does not live in *tissue* is left out. Each population is a gate named
    ``{prefix}{gate}/{pop}``, nested under its parent population.
    """
    import flowkit as fk
    from flowkit import gates as fk_gates

    import ag_outlines
    from ag_cell_types import lives_here

    def dim(ch, lo=None, hi=None):
        tref = ch if getattr(transformations.get(ch), 'xform', None) is not None else None
        return fk.Dimension(ch, compensation_ref='uncompensated', transformation_ref=tref,
                            range_min=lo, range_max=hi)

    gs = fk.GatingStrategy()
    for ch, tr in transformations.items():
        if getattr(tr, 'xform', None) is not None:
            gs.transformations[ch] = tr.xform
    by_name = gates_by_name(gate_defs)
    paths: dict[str, tuple] = {}
    for gate_def in ordered_gate_defs(gate_defs):
        name = gate_def['gate_name']
        entries = boundaries.get(name)
        if not entries:
            continue
        eff = effective_gate_def(gate_def, by_name)
        chans = gate_channels(eff)
        if gate_def.get('parent_gate'):
            parent_key = population_key(gate_def['parent_gate'], gate_def.get('parent_popul'))
            if parent_key not in paths:
                continue
            gate_path = paths[parent_key] + (gate_name_prefix + parent_key,)
        else:
            gate_path = ('root',)
        regions = population_regions(eff, entries)
        entries, _beside = ag_outlines.drawn_boundary(entries, tissue)
        for pop, entry in entries.items():
            key = population_key(name, pop)
            gname = gate_name_prefix + key
            gtype = eff.get('gate_type')
            if not lives_here(((eff.get('populations') or {}).get(pop) or {}).get('tissue'), tissue):
                continue
            if entry.get('outlined'):
                gate = fk_gates.PolygonGate(gname, [dim(chans[0]), dim(chans[1])],
                                            [tuple(v) for v in entry['boundary']])
            elif gtype in THRESHOLD_TYPES and any(entry_curve(entry, a) is not None
                                                 for a in ('x', 'y')):
                verts = [tuple(v) for v in sloped_export_outlines(eff, entries).get(pop, [])]
                y_ch = eff.get('gate_marker_y')
                if len(verts) < 3 or not y_ch:
                    continue
                if verts[0] == verts[-1]:
                    verts = verts[:-1]
                gate = fk_gates.PolygonGate(gname, [dim(chans[0]), dim(y_ch)], verts)
            elif gtype in THRESHOLD_TYPES:
                region = regions.get(pop, '')
                tx = entry.get('threshold_x')
                if gtype == '1dsep':
                    lo, hi = (tx, None) if region == REGION_ABOVE else (None, tx)
                    dims = [dim(chans[0], lo, hi)]
                else:
                    ty = entry.get('threshold_y')
                    sx, sy = region_sign(region, 'x'), region_sign(region, 'y')
                    n_quads = len(region_quadrants(region))
                    if not ((n_quads == 1) or (n_quads == 2 and (sx or sy))):
                        verts = [tuple(v) for v in (entry.get('boundary') or [])]
                        if len(verts) < 3:
                            continue
                        if verts[0] == verts[-1]:
                            verts = verts[:-1]
                        gs.add_gate(fk_gates.PolygonGate(gname, [dim(chans[0]), dim(chans[1])],
                                                         verts), gate_path=gate_path)
                        paths[key] = gate_path
                        continue
                    xr = {'+': (tx, None), '-': (None, tx)}.get(sx, (None, None))
                    yr = {'+': (ty, None), '-': (None, ty)}.get(sy, (None, None))
                    dims = [dim(chans[0], *xr), dim(chans[1], *yr)]
                gate = fk_gates.RectangleGate(gname, dims)
            else:
                verts = [tuple(v) for v in (entry.get('boundary') or [])]
                if len(chans) < 2 or len(verts) < 3:
                    continue
                if verts[0] == verts[-1]:
                    verts = verts[:-1]
                gate = fk_gates.PolygonGate(gname, [dim(chans[0]), dim(chans[1])], verts)
                if regions.get(pop) == REGION_OUTSIDE:
                    # The complement of the polygon, which is exported beside it.
                    shape = f'{gname} (excluded)'
                    gs.add_gate(fk_gates.PolygonGate(shape, gate.dimensions, verts),
                                gate_path=gate_path)
                    gate = fk_gates.BooleanGate(gname, 'not', [
                        {'ref': shape, 'path': gate_path, 'complement': False}])
            gs.add_gate(gate, gate_path=gate_path)
            paths[key] = gate_path
    return gs
