"""
Automated Gating: thresholds taken from the populations above a gate.

Lay summary
-----------
A threshold is normally calculated from the cells a gate is drawn on. That
fails when those cells do not show where the negatives end:

- Nearly all cells of the population carry the marker (CD127 on CD4 T
  cells). The few negatives are hidden and the calculated threshold tends to
  cut through the positive cells. The populations further up the hierarchy
  still hold plenty of negatives, so the threshold is worked out there and
  then followed down, step by step, towards the negatives that are left
  (thresholds_from_above).
- The population is very small. A tail threshold then rests on a handful of
  events, and is better calculated on a larger population above
  (borrow_thresholds, off unless a number of events is set).

Method of thresholds_from_above
-------------------------------
The threshold is fitted on the anchor, the population left by the last
clean-up gate, as a line along the other marker (traced_threshold). At each
level below, the upper edge e of the negatives (density peak + z x spread) is
measured on the cells low and on the cells high for the other marker. Each
side of the line moves by n / (n + N) x (e - e_previous), where n is the
number of negatives at this level and N the number counted so far, so a level
with few negatives hardly moves it. The result replaces the population's own
threshold only when

- fewer than MIN_NEGATIVE of the cells lie below it,
- no more cells lie on it than on the population's own threshold, so it does
  not cut through a population brighter than the negatives above, and
- the cells between the two are nowhere clearly denser than on the
  population's own threshold, which would otherwise be the gap beside a
  population of its own.
"""

from __future__ import annotations

import numpy as np

import ag_core

# Fewest events of the anchor, and fewest negatives on one side of the other
# marker.
MIN_ANCHOR_EVENTS = 200
MIN_SIDE_EVENTS = 20
# Largest share of the cells below a threshold taken from above.
MIN_NEGATIVE = 0.25
# Cells within this distance of a threshold lie on it (display scale);
# number of lines compared between the two thresholds; highest density
# between them, as a multiple of that on the population's own threshold.
ON_LINE = 0.01
N_LINES = 21
MAX_BETWEEN = 1.2

# Tracing: passes in which the negatives are found again below the line;
# events a slice is thinned to; largest share of positive cells in a slice
# above the negatives' median; largest distance of a slice's edge from the
# edge of all negatives, in spreads.
TRACE_PASSES = 3
SLICE_EVENTS = 500
SLICE_POSITIVES = 0.35
SLICE_SHIFT = 2.0
# Algorithms whose straight threshold the traced line passes through.
ANCHORED = frozenset({'mixture', 'robust_tail', 'positive_tail', 'blend'})

# borrow_thresholds: fewest events of the population a threshold is borrowed
# from; how far (display scale) the parent's peak must lie above that
# population's for its cells to count as mostly positive, and the fewest
# negatives (share of the parent) for the comparison.
BORROW_SOURCE_EVENTS = 10_000
PEAK_SHIFT = 0.1
PEAK_NEGATIVES = 0.05


# ---------------------------------------------------------------------------
# Tracing the edge of the negatives
# ---------------------------------------------------------------------------

def _thinned(x: np.ndarray) -> np.ndarray:
    """*x*, or SLICE_EVENTS of its sorted values at even steps."""
    if len(x) <= SLICE_EVENTS:
        return x
    return np.sort(x)[np.round(np.linspace(0, len(x) - 1, SLICE_EVENTS)).astype(int)]


def _edge_distance(x: np.ndarray, algorithm: str, tail_fraction: float) -> float:
    """Distance of the negatives' edge from their peak, in spreads. A
    threshold at the edge moves with it; one in the gap between two separate
    populations moves half as far when the negatives widen, so the distance
    falls to half for ``mixture`` and ``blend`` as the populations separate
    (ag_core.mixture_weight)."""
    from scipy.stats import norm
    share = 1.0
    if algorithm in ('mixture', 'blend') and len(x) >= 20:
        share = 1.0 - ag_core.mixture_weight(x) / 2.0
    return share * float(norm.ppf(1.0 - min(max(tail_fraction, 1e-12), 0.5)))


def _rising(y: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Weighted least-squares fit to *y* that nowhere decreases (isotonic
    regression): spillover and autofluorescence only add signal."""
    from sklearn.isotonic import isotonic_regression
    return isotonic_regression(y, sample_weight=np.maximum(np.round(size / size.min()), 1.0))


def _traced_line(v, c, limit, edge, params, min_events, highest):
    """(slice middles, smoothed edges, width of the main body) of the
    negatives (events of *v* below *limit*) along *c*, or None with too few
    slices. Slices above the negatives' median whose events are mostly
    positive (above *highest*) are left out: where two markers go together,
    the few events below the line there are the lower end of the positives."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    negative = v < limit
    body = min(max(float(params.get('slope_body', ag_core.DEFAULT_SLOPE_BODY)), 0.0), 0.45)
    lo, hi = np.quantile(c[negative], [body, 1.0 - body])
    if not hi > lo:
        return None
    centre = float(np.median(c[negative]))
    k = max(int(params.get('slope_slices', ag_core.DEFAULT_SLOPE_SLICES)),
            ag_core.SLOPE_MIN_SLICES)
    breaks = np.linspace(lo, hi, k + 1)
    order = np.argsort(c, kind='stable')
    ends = np.searchsorted(c[order], breaks, side='left')
    ends[-1] = np.searchsorted(c[order], hi, side='right')
    middles, edges, size = [], [], []
    start = 0
    for j in range(k):
        rows = order[ends[start]:ends[j + 1]]
        low = rows[negative[rows]]
        if len(low) < min_events:
            continue
        start = j + 1
        middle = float(np.median(c[low]))
        if middle > centre and float(np.mean(v[rows] > highest)) > SLICE_POSITIVES:
            continue
        e = edge(v[low])
        if e is not None and np.isfinite(e):
            middles.append(middle)
            edges.append(e)
            size.append(len(low))
    if len(middles) < ag_core.SLOPE_MIN_SLICES:
        return None
    middles, edges, size = (np.asarray(a, dtype=float) for a in (middles, edges, size))
    smooth = lowess(edges, middles, frac=ag_core.SLOPE_SMOOTH_FRACTION, return_sorted=False)
    smooth = np.clip(smooth, edges.min(), edges.max())
    # A higher edge at the low end is made by positives, so below the median
    # the line takes the lowest edge between a slice and the median.
    lower = middles <= centre
    smooth[lower] = np.minimum.accumulate(smooth[lower][::-1])[::-1]
    return middles, _rising(smooth, size), float(hi - lo)


def traced_threshold(values, cond, algorithm: str, params: dict) -> np.ndarray | None:
    """Knots (rows of other channel, threshold) of a threshold that follows
    the upper edge of the negatives along the other plot channel and passes
    through *algorithm*'s straight threshold at their median there, or None
    with too few events or slices.

    The edge of a slice is its density peak plus the spread of its lower
    half (ag_core.negative_spread) out to the tail fraction, smoothed by
    LOWESS and never falling. The negatives are taken again below the line
    and the line traced again (TRACE_PASSES in all), so positive cells found
    at one end only do not lift it. It is extended past each end by
    ag_core.SLOPE_EXTEND of its width and flat beyond."""
    v, c = np.asarray(values, dtype=float), np.asarray(cond, dtype=float)
    ok = np.isfinite(v) & np.isfinite(c)
    v, c = v[ok], c[ok]
    min_events = max(int(params.get('slope_min_events', ag_core.DEFAULT_SLOPE_MIN_EVENTS)),
                     ag_core.MIN_EVENTS)
    fewest = ag_core.SLOPE_MIN_SLICES * min_events
    if len(v) < fewest:
        return None
    window = ag_core.crop_to_region(v, params['axis_lo'], params['axis_hi'])
    if len(window) < ag_core.MIN_EVENTS:
        window = v
    straight = ag_core.compute_threshold(window, algorithm, params)
    z = _edge_distance(v, algorithm, float(params['tail_fraction']))

    def upper_edge(x):
        x = _thinned(x)
        peak = ag_core.kde_mode(x)
        return peak + z * ag_core.negative_spread(x, peak) if np.sum(x <= peak) >= 20 else None

    limit = min(straight, ag_core.threshold_mixture(window)) if len(window) >= 20 else straight
    negatives = _thinned(v[v < limit])
    spread, whole = np.inf, None
    if len(negatives) >= 20:
        spread = ag_core.negative_spread(negatives, ag_core.kde_mode(negatives))
        whole = upper_edge(negatives)

    def near(x):
        e = upper_edge(x)
        if e is None or whole is None:
            return e
        return min(max(e, whole - SLICE_SHIFT * spread), whole + SLICE_SHIFT * spread)

    highest, line, middle = limit + spread, None, None
    for _ in range(TRACE_PASSES):
        negative = v < limit
        if int(negative.sum()) < fewest:
            break
        traced = _traced_line(v, c, limit, near, params, min_events, highest)
        if traced is None:
            break
        line, middle = traced, float(np.median(c[negative]))
        limit = np.interp(c, line[0], line[1])
    if line is None:
        return None
    cs, ts, width = line
    m = min(3, len(cs))
    reach = ag_core.SLOPE_EXTEND * width
    first, last = np.polyfit(cs[:m], ts[:m], 1)[0], np.polyfit(cs[-m:], ts[-m:], 1)[0]
    at = np.concatenate([[cs[0] - reach], cs, [cs[-1] + reach]])
    boundary = np.maximum.accumulate(
        np.concatenate([[ts[0] - first * reach], ts, [ts[-1] + last * reach]]))
    if algorithm in ANCHORED:
        boundary = boundary + straight - float(np.interp(middle, at, boundary))
        if np.isfinite(spread):
            boundary = np.clip(boundary, straight - ag_core.SLOPE_FALL * spread,
                               straight + SLICE_SHIFT * spread)
    return np.asarray(ag_core.clean_knots(np.column_stack([at, boundary])), dtype=float)


# ---------------------------------------------------------------------------
# Following a threshold down the hierarchy
# ---------------------------------------------------------------------------

def anchor_line(gate_def: dict, by_name: dict) -> list[tuple]:
    """The (gate, population) pairs from the anchor down to the parent of
    *gate_def*. The anchor is the population of the last clean-up gate: one
    with a single population, drawn on scatter or a threshold on one marker
    (viability, CD45), with only such gates above it."""
    line = []
    g = gate_def
    while g is not None and g.get('parent_gate'):
        step = (g['parent_gate'], g.get('parent_popul') or '')
        if step in line:
            break
        line.insert(0, step)
        g = by_name.get(step[0])
    last = 0
    for name, _pop in line:
        g = ag_core.effective_gate_def(by_name.get(name) or {}, by_name)
        if len(g.get('populations') or {}) != 1 or g.get('gate_type') == '2dsep':
            break
        last += 1
    return line[max(last, 1) - 1:]


def _negative_edges(pair: np.ndarray, knots: np.ndarray, split: float, z: float) -> tuple:
    """(positions on the other channel, upper edges, numbers) of the
    negatives, the events below *knots*, among the cells below and the cells
    above *split* on the other channel; NaN with too few."""
    negative = pair[:, 0] < ag_core.curve_values(knots, pair[:, 1])
    low = pair[:, 1] < split
    at, edge, n = np.full(2, np.nan), np.full(2, np.nan), np.zeros(2)
    for i, rows in enumerate((negative & low, negative & ~low)):
        n[i] = int(rows.sum())
        if n[i] < MIN_SIDE_EVENTS:
            continue
        x = _thinned(pair[rows, 0])
        peak = ag_core.kde_mode(x)
        at[i] = float(np.median(pair[rows, 1]))
        edge[i] = peak + z * ag_core.negative_spread(x, peak)
    return at, edge, n


def _straight(values: np.ndarray, algorithm: str, params: dict) -> float:
    window = ag_core.crop_to_region(values, params['axis_lo'], params['axis_hi'])
    return ag_core.compute_threshold(window if len(window) >= ag_core.MIN_EVENTS else values,
                                     algorithm, params)


def threshold_from_above(pairs: list, level: int, algorithm: str, params: dict):
    """Knots of the threshold fitted on the first population of *pairs*
    (n x 2 arrays of separation and other channel, anchor first) and
    followed down to the last, or None when the gate's own threshold, which
    is calculated on population *level*, is to be used (see the module
    notes)."""
    anchor = pairs[0]
    if level < 1 or len(anchor) < MIN_ANCHOR_EVENTS:
        return None
    knots = traced_threshold(anchor[:, 0], anchor[:, 1], algorithm, params)
    if knots is None:
        t = _straight(anchor[:, 0], algorithm, params)
        knots = np.array([[anchor[:, 1].min(), t], [anchor[:, 1].max(), t]], dtype=float)
    split = ag_core.threshold_mixture(anchor[:, 1])
    z = _edge_distance(anchor[:, 0], algorithm, float(params['tail_fraction']))
    at, edge, counted = _negative_edges(anchor, knots, split, z)
    for i, pair in enumerate(pairs[1:], start=1):
        here, now, n = _negative_edges(pair, knots, split, z)
        found = np.isfinite(now)
        here = np.where(found, here, at)
        if np.all(np.isfinite(here)) and here[1] > here[0]:
            move = np.zeros(2)
            known = found & np.isfinite(edge)
            move[known] = (n / np.maximum(n + counted, 1) * (now - edge))[known]
            knots = np.vstack([knots, np.column_stack([here, ag_core.curve_values(knots, here)])])
            knots = knots[np.unique(knots[:, 0], return_index=True)[1]]
            knots[:, 1] = np.maximum.accumulate(knots[:, 1] + np.interp(knots[:, 0], here, move))
            edge = edge + move
            counted = counted + np.where(found, n, 0)
        if i == level:
            below = pair[:, 0] < ag_core.curve_values(knots, pair[:, 1])
            if not len(pair) or not float(np.mean(below)) < MIN_NEGATIVE:
                return None
    if len(knots) < 2 or not np.all(np.isfinite(knots)):
        return None
    own = _straight(pairs[level][:, 0], algorithm, params)
    gated = pairs[-1]
    if not len(gated):
        return None
    above = ag_core.curve_values(knots, gated[:, 1])
    lying_on = [float(np.mean(np.abs(gated[:, 0] - (1.0 - k) * above - k * own) < ON_LINE))
                for k in np.linspace(0.0, 1.0, N_LINES)]
    if lying_on[0] > lying_on[-1] or max(lying_on) > MAX_BETWEEN * lying_on[-1]:
        return None
    return knots


def _rests_on_events(gate_def: dict, axis: str) -> bool:
    """Whether the threshold on *axis* is still to be calculated."""
    gp = gate_def.get('gate_param') or {}
    return gp.get(f'fixed_threshold_{axis}') is None and not gp.get(f'fixed_curve_{axis}')


def _with_params(gate_def: dict, **params) -> dict:
    """Copy of *gate_def* with gate parameters replaced (removed when None)."""
    gp = {**(gate_def.get('gate_param') or {}), **params}
    return {**gate_def, 'gate_param': {k: v for k, v in gp.items() if v is not None}}


def _axis_algorithm(gate_def: dict, axis: str) -> str:
    gp = gate_def.get('gate_param') or {}
    own = gp.get(f'algorithm_{axis}') if gate_def.get('gate_type') == '2dsep' else None
    return own or gate_def.get('algorithm') or 'tail'


def _with_algorithm(gate_def: dict, axis: str, algorithm: str) -> dict:
    if gate_def.get('gate_type') == '2dsep':
        return _with_params(gate_def, **{f'algorithm_{axis}': algorithm})
    return {**gate_def, 'algorithm': algorithm}


def thresholds_from_above(gate_def: dict, data, channel_index: dict, result, by_name: dict,
                          transforms: dict | None = None, notes: list | None = None,
                          placed: set | None = None) -> dict:
    """*gate_def* (an effective definition) with the sloped thresholds that
    the populations above place better fixed in ``fixed_curve_x/y`` (see the
    module notes).

    Applies to threshold gates on two markers with ``slope_negatives``
    'auto', except axes with algorithm ``kde_min`` (a valley between two
    populations, not the edge of the negatives), with a 3-component mixture
    (its lowest levels are those of the gated population) or copied from
    another gate. *result* holds the gates applied so far to *data*. The axes
    fixed are added to *placed*."""
    gp = gate_def.get('gate_param') or {}
    if gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES or not gate_def.get('parent_gate') \
            or gp.get('slope_negatives') != ag_core.SLOPE_NEGATIVES_AUTO:
        return gate_def
    line = anchor_line(gate_def, by_name)
    keys = [ag_core.population_key(*step) for step in line]
    masks = [result.population_mask(*step) for step in line]
    if any(m is None for m in masks):
        return gate_def
    data = np.asarray(data)
    out = gate_def
    for axis in ag_core.sloped_axes(gate_def):
        channel = ag_core.axis_channel(gate_def, axis)
        cond = ag_core.condition_channel(gate_def, axis)
        if channel not in channel_index or cond not in channel_index \
                or not _rests_on_events(gate_def, axis):
            continue
        algorithm, level = _axis_algorithm(gate_def, axis), len(line) - 1
        if algorithm == ag_core.ALGORITHM_REPLICATE:
            source = gp.get(f'replicate_{axis}') or {}
            if source.get('population') not in keys:
                continue
            level = keys.index(source['population'])
            algorithm = source.get('algorithm') or 'tail'
        suffix = f'_{axis}' if gate_def.get('gate_type') == '2dsep' else ''

        def setting(key, default):
            return gp.get(f'{key}{suffix}', gp.get(key, default))

        if algorithm == 'kde_min' \
                or (algorithm == 'mixture' and int(setting('mixture_components', 2)) > 2):
            continue
        params = {'tail_fraction': ag_core.tail_fraction_of(gp, suffix),
                  'axis_lo': float(setting('axis_lo', ag_core.default_axis_lo(algorithm))),
                  'axis_hi': float(setting('axis_hi', 0.99))}
        params.update({k: gp[k] for k in ('slope_slices', 'slope_min_events', 'slope_body')
                       if k in gp})
        columns = [channel_index[channel], channel_index[cond]]
        pairs = [ag_core.trim_quantiles(data[m][:, columns]) for m in masks]
        knots = threshold_from_above(pairs, level, algorithm, params)
        if knots is None:
            continue
        knots, note = ag_core.scale_knots(knots, ag_core.threshold_factor(gp, suffix),
                                          (transforms or {}).get(channel))
        out = _with_params(_with_algorithm(out, axis, algorithm),
                           **{f'fixed_curve_{axis}': knots.tolist(),
                              f'fixed_threshold_{axis}': float(knots[0, 1]),
                              f'replicate_{axis}': None})
        if placed is not None:
            placed.add(axis)
        if notes is not None:
            notes.append(ag_core.RoutineNote(
                f"{channel}: threshold taken from the populations above"))
            if note:
                notes.append(f"{channel}: {note}")
    return out


def with_events_above_parent(gate_def: dict, data, channel_index: dict, result,
                             by_name: dict) -> dict:
    """*gate_def* with the events of the population above its parent in
    ``slope_above_x/y`` for each sloped axis, which a split boundary needs
    (ag_core.fit_split_threshold)."""
    gp = gate_def.get('gate_param') or {}
    if gp.get('slope_negatives') not in (ag_core.SLOPE_NEGATIVES_SPLIT,
                                         ag_core.SLOPE_NEGATIVES_AUTO):
        return gate_def
    parent = by_name.get(gate_def.get('parent_gate') or '')
    if parent is None:
        return gate_def
    data = np.asarray(data)
    if parent.get('parent_gate'):
        mask = result.population_mask(parent['parent_gate'], parent.get('parent_popul'))
    else:
        mask = np.ones(len(data), dtype=bool)
    if mask is None or not mask.any():
        return gate_def
    found = {}
    for axis in ag_core.sloped_axes(gate_def):
        channels = (ag_core.axis_channel(gate_def, axis), ag_core.condition_channel(gate_def, axis))
        if _rests_on_events(gate_def, axis) and all(ch in channel_index for ch in channels):
            found[f'slope_above_{axis}'] = ag_core.trim_quantiles(
                data[mask][:, [channel_index[ch] for ch in channels]], ag_core.trim_quantile(gp))
    return _with_params(gate_def, **found) if found else gate_def


# ---------------------------------------------------------------------------
# Borrowing thresholds
# ---------------------------------------------------------------------------

def borrow_thresholds(gate_def: dict, data, channel_index: dict, result, by_name: dict,
                      borrow_below: int, notes: list | None = None) -> dict:
    """*gate_def* with tail thresholds calculated on a population above it.

    ``tail`` and ``robust_tail`` thresholds of a parent with fewer than
    *borrow_below* events are calculated on the nearest population above
    with at least BORROW_SOURCE_EVENTS. A ``robust_tail`` threshold is also
    calculated above when most of the parent's cells are positive: the
    parent's density peak lies more than PEAK_SHIFT above that of the larger
    population. 0 changes nothing. *notes* says what was borrowed, or that no
    population above is large enough."""
    if borrow_below <= 0 or not gate_def.get('parent_gate') \
            or gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES:
        return gate_def
    parent = result.population_mask(gate_def['parent_gate'], gate_def.get('parent_popul'))
    if parent is None:
        return gate_def
    n_parent = int(parent.sum())
    few = n_parent < borrow_below
    axes = [a for a in ag_core.threshold_axes(gate_def)
            if _axis_algorithm(gate_def, a) in (('tail', 'robust_tail') if few else ('robust_tail',))
            and _rests_on_events(gate_def, a)
            and ag_core.axis_channel(gate_def, a) in channel_index]
    if not axes:
        return gate_def
    large = []
    seen = set()
    g = by_name.get(gate_def['parent_gate'])
    while g is not None and g.get('parent_gate') and g['gate_name'] not in seen:
        seen.add(g['gate_name'])
        mask = result.population_mask(g['parent_gate'], g.get('parent_popul'))
        if mask is not None and int(mask.sum()) >= BORROW_SOURCE_EVENTS:
            large.append((ag_core.population_key(g['parent_gate'], g.get('parent_popul')), mask))
        g = by_name.get(g['parent_gate'])

    def borrowed(definition, axis, population):
        algorithm = _axis_algorithm(definition, axis)
        return _with_algorithm(
            _with_params(definition, **{f'replicate_{axis}': {'population': population,
                                                              'algorithm': algorithm}}),
            axis, ag_core.ALGORITHM_REPLICATE)

    out, taken = gate_def, []
    if few:
        reason = f"its parent has {n_parent} events"
        if large:
            taken = [large[0][0]]
            for axis in axes:
                out = borrowed(out, axis, large[0][0])
    else:
        reason = "most of the parent's cells are positive"
        data = np.asarray(data)
        for axis in axes:
            column = channel_index[ag_core.axis_channel(gate_def, axis)]
            x = data[parent, column]
            peak = ag_core.negative_peak(ag_core.trim_quantiles(x))
            for key, mask in large:
                lower = ag_core.negative_peak(ag_core.trim_quantiles(data[mask, column]))
                if peak - lower > PEAK_SHIFT and float(np.mean(x <= lower)) >= PEAK_NEGATIVES:
                    out = borrowed(out, axis, key)
                    taken.append(key)
                    break
    if notes is not None:
        if taken:
            notes.append(ag_core.RoutineNote(
                f"tail threshold calculated on {', '.join(dict.fromkeys(taken))}: {reason}"))
        elif few:
            notes.append(f"{reason}, and no population above it has enough to calculate its "
                         "threshold on")
    return out
