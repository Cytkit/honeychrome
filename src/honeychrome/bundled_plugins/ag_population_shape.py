"""
Automated Gating: thresholds that fit the cells rather than the expectation.

Lay summary
-----------
The expected expression of a marker chooses how its threshold is calculated
(ag_expression), but a stain can be weak, cells can be activated, and for
many markers there is no expectation. A method that suits two clear groups
of cells divides the negative ones when there is only one group. When a gate
is trained, the cells are therefore looked at first: are most of them
positive, are there two groups, or are nearly all negative? When the chosen
method does not suit what is there, another is used.

Only thresholds chosen from the expected expression are changed (gate_param
``expected_x/y`` holds the algorithm that was chosen). Manual thresholds,
algorithms chosen by the user or by a rule for one marker, and mixtures of
three components stay as they are, and so does every model without expected
algorithms.

Method
------
Four measures on the display scale, for the lowest main density peak of the
population:

shift     its distance from the peak of the anchor (the cells left by the last
          clean-up gate), in spreads of the anchor's negative cells
height    its distance from zero in the usual spread of negative cells: the
          median, over the markers of the model, of the spread below the
          anchor's peak; used where the scale extends below zero
mirrored  negative cells lie symmetrically about their peak, so the cells below
          the mirror image of a cut are as many as the negatives above it:
          their number as a share of all cells above the cut between two
          mixture components
dip       lowest density between the peak and a further one above it

In this order:

positive  shift of SHIFT or more: the robust tail of the anchor, or that of
          negatives of usual spread round zero where this is lower. Where a
          smaller, brighter group lies beyond a dip, the choice is kept.
two       mirrored share of at most MIRRORED: an expected mixture is kept, and
          a robust tail below the blend; otherwise the blend
positive  height of HEIGHT or more: as above
dip       a dip below the robust tail: the threshold is the dip
unclear   height of UNCLEAR or more: the choice is kept
negative  all others: the robust tail, unless a mixture was expected and at
          least half of the cells beyond 2 spreads are not mirrored (dim
          positive cells). In a gate that keeps one side of its other axis,
          the cells on that side must be negative as well.
"""

from __future__ import annotations

import numpy as np

import ag_core
import ag_thresholds_above

MIN_CELLS = 200             # fewest events of the population and of the anchor
FIT_EVENTS = 20_000         # most events the mixture is fitted on
SHIFT = 3.0
HEIGHT = 3.0
UNCLEAR = 2.0
MIRRORED = 0.5
DIP_RISE = 1.25             # the further peak against the density in the dip
DIP_ABOVE = 0.005           # smallest share of cells above the dip
BRIGHT = 0.25               # largest share of a brighter group
LOGICLE = 1                 # transform id of scales that extend below zero


def _mirrored_share(x: np.ndarray, peak: float, cut: float) -> float:
    if cut <= peak:
        return 1.0
    return min(1.0, float(np.sum(x < 2 * peak - cut)) / max(int(np.sum(x > cut)), 1))


def _dip_above(x: np.ndarray, peak: float) -> float:
    """Lowest density between *peak* and a further peak, or NaN."""
    from scipy.signal import find_peaks
    grid, density = ag_core._kde_grid(x)
    start = int(np.argmin(np.abs(grid - peak)))
    dip = None
    for j in find_peaks(density)[0]:
        if j <= start:
            continue
        low = start + int(np.argmin(density[start:j + 1]))
        if density[j] >= DIP_RISE * density[low] and np.mean(x > grid[low]) >= DIP_ABOVE \
                and (dip is None or density[low] < density[dip]):
            dip = low
    return float('nan') if dip is None else float(grid[dip])


def population_shape(x: np.ndarray, anchor: np.ndarray, zero: float = float('nan'),
                     usual: float = float('nan'),
                     tail_fraction: float = ag_core.DEFAULT_TAIL_FRACTION) -> dict:
    """Whether *x* is mostly 'positive', in 'two' parts, 'negative', has a
    'dip' above its negatives, or is 'unclear' (see the module notes).

    anchor : the same channel on the anchor population.
    zero, usual : position of zero and the usual spread of negative cells, or
                  NaN where the scale does not extend below zero.
    Returns {'shape', 'threshold' (NaN unless the shape places it), 'shift',
    'height', 'mirrored', 'mirrored_edge' (beyond 2 spreads)}."""
    from scipy.stats import norm
    tail = ag_core.threshold_robust_tail
    peak = ag_core.negative_peak(x)
    anchor_peak = ag_core.negative_peak(anchor)
    with np.errstate(divide='ignore', invalid='ignore'):
        shift = float(np.divide(peak - anchor_peak, ag_core.negative_spread(anchor, anchor_peak)))
        height = float(np.divide(peak - zero, usual))
    fitted = x if len(x) <= FIT_EVENTS else \
        x[np.random.default_rng(0).choice(len(x), FIT_EVENTS, replace=False)]
    out = {'shape': 'negative', 'threshold': float('nan'), 'shift': shift, 'height': height,
           'mirrored': _mirrored_share(x, peak, ag_core.threshold_mixture(fitted)),
           'mirrored_edge': _mirrored_share(x, peak, peak + 2 * ag_core.negative_spread(x, peak))}
    if shift >= SHIFT:
        out['shape'] = 'positive'
    elif out['mirrored'] <= MIRRORED:
        out['shape'] = 'two'
    elif height >= HEIGHT:
        out['shape'] = 'positive'
    else:
        dip = _dip_above(x, peak)
        if dip < tail(x, tail_fraction):
            out.update(shape='dip', threshold=dip)
        elif height >= UNCLEAR:
            out['shape'] = 'unclear'
    if out['shape'] == 'positive':
        dip = _dip_above(x, peak)
        if np.isfinite(dip) and np.mean(x > dip) <= BRIGHT:
            out['shape'] = 'unclear'
        else:
            edge = zero + norm.ppf(1 - tail_fraction) * usual
            if edge < tail(anchor, tail_fraction):
                out['threshold'] = float(edge)
    return out


def _values(column: np.ndarray) -> np.ndarray:
    return ag_core.crop_to_region(ag_core.trim_quantiles(column), 0.0, 0.99)


def _is_logicle(transforms: dict, channel: str) -> bool:
    transform = transforms.get(channel)
    if isinstance(transform, dict):
        return transform.get('id') == LOGICLE
    return getattr(transform, 'id', None) == LOGICLE


def _usual_spread(data, mask, channel_index, by_name, transforms) -> float:
    """Median spread of the negative cells of the population *mask* over the
    markers that the model gates."""
    channels = dict.fromkeys(ag_core.axis_channel(g, a) for g in by_name.values()
                             if g.get('gate_type') in ag_core.THRESHOLD_TYPES
                             for a in ag_core.threshold_axes(g))
    spreads = []
    for ch in channels:
        if ch in channel_index and _is_logicle(transforms, ch):
            v = _values(data[mask, channel_index[ch]])
            if len(v) >= MIN_CELLS:
                spreads.append(ag_core.negative_spread(v, ag_core.negative_peak(v)))
    spreads = [s for s in spreads if np.isfinite(s)]
    return float(np.median(spreads)) if spreads else float('nan')


def _kept_side(gate_def, axis, data, mask, channel_index) -> np.ndarray:
    """The events of *mask* on the side of the other axis that the gate
    keeps; all of them when it keeps both."""
    if gate_def['gate_type'] != '2dsep':
        return mask
    other = 'y' if axis == 'x' else 'x'
    sides = {q[q.index(other) + 1] for r in ag_core.population_regions(gate_def).values()
             for q in ag_core.region_quadrants(r)}
    channel = ag_core.axis_channel(gate_def, other)
    if len(sides) != 1 or channel not in channel_index:
        return mask
    column = data[:, channel_index[channel]]
    beyond = column >= ag_core.threshold_blend(_values(column[mask]), ag_core.shared_tail_fraction())
    return mask & (beyond if sides == {'+'} else ~beyond)


def thresholds_by_shape(gate_def: dict, data, channel_index: dict, result, by_name: dict,
                        transforms: dict | None = None, notes: list | None = None,
                        cache: dict | None = None, edges: set | None = None) -> dict:
    """*gate_def* (an effective definition) with the thresholds whose
    expected algorithm does not suit the cells changed (see the module
    notes). *result* holds the gates applied so far to *data*; *cache* keeps
    the usual spreads of one run. The axes whose threshold was placed at the
    edge of negative cells around zero, which the tail fraction sets, are
    added to *edges*."""
    gp = gate_def.get('gate_param') or {}
    if gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES or not gate_def.get('parent_gate') \
            or not (gp.get('expected_x') or gp.get('expected_y')):
        return gate_def
    cache = {} if cache is None else cache
    transforms = transforms or {}
    source = gp.get('replicate_x') or {}
    if gate_def['gate_type'] == '1dsep' and gate_def.get('algorithm') == ag_core.ALGORITHM_REPLICATE \
            and source.get('population') and gp.get('expected_x') == source.get('algorithm'):
        return _on_source(gate_def, source, data, channel_index, result, by_name, transforms,
                          notes, cache, edges)
    parent = result.population_mask(gate_def['parent_gate'], gate_def.get('parent_popul'))
    anchor = ag_thresholds_above.anchor_line(gate_def, by_name)[0]
    on_anchor = result.population_mask(*anchor)
    if parent is None or on_anchor is None:
        return gate_def
    anchor_key = ag_core.population_key(*anchor)
    data = np.asarray(data)
    out = gate_def
    two = gate_def['gate_type'] == '2dsep'
    for axis in ag_core.threshold_axes(gate_def):
        suffix = f'_{axis}' if two else ''

        def setting(key, default):
            return gp.get(f'{key}{suffix}', gp.get(key, default))

        channel = ag_core.axis_channel(gate_def, axis)
        algorithm = ag_core.axis_algorithm(gate_def, axis)
        if gp.get(f'expected_{axis}') != algorithm or channel not in channel_index \
                or int(setting('mixture_components', 2)) > 2 or gp.get(f'within_{axis}') \
                or gp.get(f'fixed_threshold_{axis}') is not None or gp.get(f'fixed_curve_{axis}'):
            continue
        column = data[:, channel_index[channel]]
        x, above = _values(column[parent]), _values(column[on_anchor])
        if min(len(x), len(above)) < MIN_CELLS:
            continue
        if anchor_key not in cache:
            cache[anchor_key] = _usual_spread(data, on_anchor, channel_index, by_name, transforms)
        usual = cache[anchor_key]
        zero = ag_core.display_zero(transforms[channel]) if _is_logicle(transforms, channel) \
            else float('nan')
        if not zero > UNCLEAR * usual:
            zero = float('nan')
        fraction = ag_core.tail_fraction_of(gp, suffix)
        found = population_shape(x, above, zero, usual, fraction)
        shape, threshold = found['shape'], found['threshold']
        wanted = 'robust_tail' if shape in ('negative', 'positive') else algorithm
        if shape == 'two' and algorithm != 'mixture' and not (
                algorithm == 'robust_tail' and ag_core.threshold_blend(x, fraction)
                >= ag_core.threshold_robust_tail(x, fraction)):
            # A tail that lies below the blend leaves no more negatives above it.
            wanted = 'blend'
        if shape == 'negative':
            side = _values(column[_kept_side(gate_def, axis, data, parent, channel_index)])
            if MIN_CELLS <= len(side) < len(x):
                kept = population_shape(side, above, zero, usual, fraction)
                if kept['shape'] != 'negative' or kept['mirrored_edge'] <= MIRRORED:
                    continue
        placed = np.isfinite(threshold)
        dim = shape == 'negative' and algorithm == 'mixture' and found['mirrored_edge'] <= MIRRORED
        sloped = ag_core.boundary_shape(gate_def, axis) in ag_core.SLOPED_SHAPES
        if dim or (shape == 'positive' and sloped) \
                or (shape != 'positive' and not placed and wanted == algorithm):
            continue
        change = ag_thresholds_above._with_params
        if placed:
            t, _note = ag_core.scale_threshold(threshold, ag_core.threshold_factor(gp, suffix),
                                               transforms.get(channel))
            out = change(out, **{f'fixed_threshold_{axis}': t, ag_core.boundary_shape_key(
                gate_def, axis): ag_core.BOUNDARY_STRAIGHT})
            if shape == 'positive' and edges is not None:
                edges.add(axis)
        elif shape == 'positive':
            out = ag_thresholds_above._with_algorithm(
                change(out, **{f'replicate_{axis}': {'population': anchor_key,
                                                      'algorithm': wanted}}),
                axis, ag_core.ALGORITHM_REPLICATE)
        else:
            out = ag_thresholds_above._with_algorithm(out, axis, wanted)
        if notes is not None:
            notes.append(f'{channel}: ' + _explain(shape, placed, anchor_key))
    if two and out is not gate_def:
        out = {**out, 'algorithm': out['gate_param'].get('algorithm_x') or out.get('algorithm')}
    return out


def _explain(shape: str, placed: bool, anchor: str) -> str:
    if shape == 'positive':
        return 'most cells are positive; ' + (
            'threshold at the edge of negative cells around zero' if placed
            else f'tail threshold calculated on {anchor}')
    return {'two': 'a positive and a negative part; blend threshold',
            'dip': 'threshold at the dip above the negative cells',
            'negative': 'nearly all cells are negative; tail threshold'}[shape]


def _on_source(gate_def, source, data, channel_index, result, by_name, transforms, notes, cache,
               edges):
    """thresholds_by_shape for a threshold calculated on a population that
    stands in for the parent: the shape is read from that population."""
    gate, population = ag_core.split_population_key(source['population'], by_name)
    gp = {k: v for k, v in gate_def['gate_param'].items() if k != 'replicate_x'}
    there = {**gate_def, 'algorithm': source['algorithm'], 'parent_gate': gate,
             'parent_popul': population, 'gate_param': gp}
    said: list[str] = []
    shaped = thresholds_by_shape(there, data, channel_index, result, by_name, transforms, said, cache,
                                 edges)
    if shaped is there:
        return gate_def
    params, algorithm = dict(shaped['gate_param']), shaped['algorithm']
    if algorithm != ag_core.ALGORITHM_REPLICATE and params.get('fixed_threshold_x') is None:
        params['replicate_x'] = {'population': source['population'], 'algorithm': algorithm}
        algorithm = ag_core.ALGORITHM_REPLICATE
    if notes is not None:
        notes.extend(f"{text} (read on {source['population']})" for text in said)
    return {**gate_def, 'algorithm': algorithm, 'gate_param': params}
