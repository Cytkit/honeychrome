"""
Automated Gating: elliptical outlines of small populations.

Lay summary
-----------
Two kinds of cells are cut badly by straight thresholds. Plasmablasts lie
apart from the other B cells, beyond the memory B cells in both CD27 and
CD38, but are too few to show on either marker alone. Mouse macrophages with
little CD45, such as microglia, form a tilted cloud, because their CD45
signal rises with CD11b. Both get an ellipse drawn round them in place of
the thresholds, when the cells really do form a population of their own;
otherwise the thresholds of the gate hold.

Method
------
The cells between the thresholds of the gate start a mixture of
two-dimensional normal distributions, fitted by expectation maximisation
with 2 to N components and an even background, the number chosen by BIC. The
first component is the population. Its covariance S is held near a common
shape C by counting that shape as *weight* cells,
(sum of squares + weight C) / (n + weight), while its centre is free. The
ellipse holds *width* of the component (a chi-squared limit on the
Mahalanobis distance).

Dim cells (gate_param ``outline`` 'ellipse'): one ellipse per tissue, as the
brightness of CD45 differs between tissues; none for blood. Bright cells
(``outline`` 'bright', ``outline_bright`` the axis that tells the cells that
start the fit): one ellipse from all samples together, as one sample often
has fewer than ten such cells. Outlines are stored with the population
('outlines': [{'tissue', 'boundary'}]); 'all' is for every sample without an
outline of its own.
"""

from __future__ import annotations

import numpy as np

import ag_core
from ag_cell_types import plain_marker

ELLIPSE, BRIGHT = 'ellipse', 'bright'
EVERY_TISSUE = 'all'
OUTLINE_POINTS = 64

# width       share of the population inside the ellipse (gate_param outline_width)
# min_events  fewest cells to start from; max_events: most cells of one fit
# components  most components of the mixture
# spread, correlation   common shape; weight: number of cells it counts for
# noise       share of cells spread evenly at the start of the fit
# pure        smallest share of the population among the cells in the ellipse
DIM = {'width': 0.98, 'min_events': 50, 'max_events': 5000, 'components': 4,
       'spread': (0.036, 0.033), 'correlation': 0.62, 'weight': 200.0, 'noise': 0.02, 'pure': 0.7,
       'core': 0.95,     # share of the component in which its purity is measured
       'twin': 0.5,      # components centred inside this share of it count with it
       'holds': 0.4}     # smallest share of the cells between the thresholds that it explains
BRIGHT_CELLS = {'width': 0.95, 'min_events': 8, 'max_events': 30000, 'components': 6,
                'spread': (0.07, 0.07), 'correlation': 0.2, 'weight': 100.0, 'noise': 0.02,
                'pure': 0.4,
                'edge': 1.0}  # highest density at the lower edge, as a share of the centre's
# Populations with an outline of bright cells: their two markers, of which
# the second tells the cells that start the fit.
BRIGHT_POPULATIONS = {'CD27+CD38+ B cell': ('CD27', 'CD38')}


# ---------------------------------------------------------------------------
# The mixture
# ---------------------------------------------------------------------------

def _distance(xy: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance."""
    d = xy - mean
    return np.einsum('ij,ij->i', d @ np.linalg.inv(cov), d)


def _limit(share: float) -> float:
    from scipy.stats import chi2
    return float(chi2.ppf(share, 2))


def _starting_groups(xy: np.ndarray, start: np.ndarray, k: int) -> np.ndarray | None:
    """Component of each event at the start: the population's cells are 0,
    the others k-means groups 1 to k - 1."""
    group = np.zeros(len(xy), dtype=int)
    others = np.flatnonzero(~start)
    if len(others) < 10 * (k - 1):
        return None
    if k == 2:
        group[others] = 1
        return group
    from sklearn.cluster import KMeans
    by_x = others[np.argsort(xy[others, 0], kind='stable')]
    at = np.round((np.arange(k - 1) + 0.5) / (k - 1) * len(others)).astype(int) - 1
    centres = xy[by_x[at]]
    if len(np.unique(centres, axis=0)) < k - 1:
        return None
    group[others] = 1 + KMeans(k - 1, init=centres, n_init=1, max_iter=50).fit_predict(xy[others])
    return group


def fit_population(xy: np.ndarray, start: np.ndarray, k: int, settings: dict) -> dict | None:
    """Mixture of *k* normal distributions and an even background on *xy*
    (n x 2), the first component starting from the events *start*:
    {'mean', 'cov', 'posterior' (n x k+1), 'bic'}, or None when a component
    is lost."""
    group = _starting_groups(xy, start, k)
    if group is None:
        return None
    n = len(xy)
    spread = np.asarray(settings['spread'])
    common = np.diag(spread ** 2)
    common[0, 1] = common[1, 0] = float(np.prod(spread)) * settings['correlation']
    p = np.full((n, k), 0.1 / k)
    p[np.arange(n), group] += 0.9
    p = np.column_stack([p * (1 - settings['noise']), np.full(n, settings['noise'])])
    background = -float(np.sum(np.log(np.ptp(xy, axis=0))))
    last, weight = -np.inf, settings['weight']
    for step in range(200):
        size = p.sum(axis=0)
        if np.any(size[:k] < 5):
            return None
        means, covs = [], []
        logs = np.full((n, k + 1), np.log(max(size[k], 1e-300) / n) + background)
        for j in range(k):
            mean = p[:, j] @ xy / size[j]
            d = xy - mean
            squares = (d * p[:, j, None]).T @ d
            cov = (squares + weight * common) / (size[j] + weight) if j == 0 \
                else squares / size[j] + np.eye(2) * 1e-5
            means.append(mean)
            covs.append(cov)
            logs[:, j] = np.log(size[j] / n) - np.log(2 * np.pi) \
                - (_distance(xy, mean, cov) + np.log(np.linalg.det(cov))) / 2
        top = logs.max(axis=1)
        each = top + np.log(np.exp(logs - top[:, None]).sum(axis=1))
        p = np.exp(logs - each[:, None])
        total = float(each.sum())
        if step > 4 and abs(total - last) < 1e-6 * abs(total):
            break
        last = total
    return {'mean': means, 'cov': covs, 'posterior': p, 'bic': 2 * total - 6 * k * np.log(n)}


def _best_fit(xy, start, settings) -> tuple | None:
    """(events, start flags, fit) of the mixture with the best BIC."""
    ok = np.isfinite(xy).all(axis=1)
    xy, start = xy[ok], start[ok]
    if len(xy) > settings['max_events']:
        used = np.round(np.linspace(0, len(xy) - 1, settings['max_events'])).astype(int)
        xy, start = xy[used], start[used]
    if int(start.sum()) < settings['min_events']:
        return None
    fits = [fit_population(xy, start, k, settings) for k in range(2, settings['components'] + 1)]
    fits = [f for f in fits if f is not None]
    return (xy, start, max(fits, key=lambda f: f['bic'])) if fits else None


def _ellipse(fit: dict, width: float) -> list:
    angle = np.linspace(0, 2 * np.pi, OUTLINE_POINTS, endpoint=False)
    circle = np.column_stack([np.cos(angle), np.sin(angle)])
    points = fit['mean'][0] + np.sqrt(_limit(width)) * circle @ np.linalg.cholesky(fit['cov'][0]).T
    return np.vstack([points, points[:1]]).tolist()


def outline_dim_population(xy: np.ndarray, low: np.ndarray, settings: dict = DIM) -> list | None:
    """Ellipse round the population that the events *low* belong to, or None
    when they do not form one."""
    found = _best_fit(xy, low, settings)
    if found is None:
        return None
    xy, low, fit = found
    mean, cov, p = fit['mean'][0], fit['cov'][0], fit['posterior']
    inside = _distance(xy, mean, cov) < _limit(settings['core'])
    # A second component in the middle of the first describes the same population.
    own = [0] + [j for j in range(1, len(fit['mean']))
                 if _distance(fit['mean'][j][None], mean, cov)[0] < _limit(settings['twin'])]
    of_population = p[:, own].sum(axis=1)
    if not inside.any() or np.mean((of_population + p[:, -1])[inside]) < settings['pure'] \
            or np.mean(of_population[low]) < settings['holds']:
        return None
    return _ellipse(fit, settings['width'])


def outline_bright_population(xy: np.ndarray, start: np.ndarray, settings: dict = BRIGHT_CELLS,
                              bright: int = 1) -> list | None:
    """Ellipse round the population that the events *start* belong to, or
    None when it does not lie apart; *bright*: column of the marker the
    population is brightest in."""
    found = _best_fit(xy, start, settings)
    if found is None:
        return None
    xy, _start, fit = found
    distance = _distance(xy, fit['mean'][0], fit['cov'][0])
    inside = distance < _limit(settings['width'])
    if not inside.any() or np.mean(fit['posterior'][inside, 0]) < settings['pure']:
        return None
    # Density at the lower edge of the ellipse against that in its centre.
    way = np.sqrt(distance / _limit(0.95))[xy[:, bright] < fit['mean'][0][bright]]
    centre = np.sum(way < 0.7) / 0.7 ** 2
    if centre == 0 or np.sum((way >= 0.7) & (way < 1)) / (1 - 0.7 ** 2) / centre >= settings['edge']:
        return None
    return _ellipse(fit, settings['width'])


# ---------------------------------------------------------------------------
# Outlines of a gate
# ---------------------------------------------------------------------------

def threshold_distance(gate_def: dict, boundary: dict, axis: str, data: np.ndarray,
                       channel_index: dict) -> np.ndarray:
    """Distance of each event from the threshold on *axis*, on the display
    scale; positive above it."""
    entry = next(iter(boundary.values()))
    knots = ag_core.entry_curve(entry, axis)
    at = entry[f'threshold_{axis}'] if knots is None else ag_core.curve_values(
        knots, data[:, channel_index[ag_core.condition_channel(gate_def, axis)]])
    return data[:, channel_index[ag_core.axis_channel(gate_def, axis)]] - at


def _settings(gate_def: dict, settings: dict) -> dict:
    width = (gate_def.get('gate_param') or {}).get('outline_width')
    return {**settings, 'width': float(width)} if width else settings


def _concerned(gate_def: dict, boundary: dict, region: str, axes: str) -> list[str]:
    """Populations of *region* that an outline can replace: none for a drawn
    shape, a missing threshold or a manual one on *axes*."""
    if gate_def.get('gate_type') != '2dsep' or not boundary or ag_core.is_shape_boundary(boundary):
        return []
    gp = gate_def.get('gate_param') or {}
    entry = next(iter(boundary.values()))
    if any(entry.get(f'threshold_{a}') is None for a in 'xy') \
            or any(gp.get(f'fixed_threshold_{a}') is not None for a in axes):
        return []
    return [p for p, r in ag_core.population_regions(gate_def, boundary).items() if r == region]


def add_outlines(gate_def: dict, boundary: dict, data: np.ndarray, channel_index: dict,
                 tissue=None, reference: dict | None = None) -> dict:
    """*boundary*, calculated on the parent's events *data*, with the
    outlines that the gate asks for (see the module notes). *tissue*: tissue
    of each event; *reference*: a trained boundary, whose outlines are kept
    where these events show none."""
    kind = (gate_def.get('gate_param') or {}).get('outline')
    if kind == ELLIPSE:
        return _add_dim(gate_def, boundary, data, channel_index, tissue, reference or {})
    if kind == BRIGHT:
        return _add_bright(gate_def, boundary, data, channel_index, reference or {})
    return boundary


def _add_dim(gate_def, boundary, data, channel_index, tissue, reference):
    if (gate_def.get('gate_param') or {}).get('mixture_cut_y') != ag_core.MIXTURE_CUT_SEPARATE:
        return boundary
    concerned = _concerned(gate_def, boundary, 'x+y-', 'y')
    if not concerned:
        return boundary
    settings = _settings(gate_def, DIM)
    xy = data[:, [channel_index[c] for c in ag_core.gate_channels(gate_def)[:2]]]
    tissue = event_tissues(tissue, len(data))
    positive = threshold_distance(gate_def, boundary, 'x', data, channel_index) >= 0
    low = threshold_distance(gate_def, boundary, 'y', data, channel_index) < 0
    outlines = []
    for name in dict.fromkeys(tissue.tolist()):
        if name == 'Blood':
            continue
        rows = positive & (tissue == name)
        outline = outline_dim_population(xy[rows], low[rows], settings)
        if outline is not None:
            outlines.append({'tissue': name, 'boundary': outline})
    found = {o['tissue'] for o in outlines}
    known = (reference.get(concerned[0]) or {}).get('outlines') or []
    outlines += [o for o in known if o['tissue'] not in found]
    return _with_outlines(boundary, concerned, outlines)


def _add_bright(gate_def, boundary, data, channel_index, reference):
    concerned = _concerned(gate_def, boundary, 'x+y+', 'xy')
    if not concerned:
        return boundary
    known = (reference.get(concerned[0]) or {}).get('outlines')
    if concerned[0] in reference and not known:
        return boundary
    bright = gate_def['gate_param'].get('outline_bright') or 'y'
    above = {a: threshold_distance(gate_def, boundary, a, data, channel_index) >= 0 for a in 'xy'}
    both = above['x'] & above['y']
    v = data[:, channel_index[ag_core.axis_channel(gate_def, bright)]]
    start = both & (v > np.median(v[both])) if both.any() else both
    rows = above['x' if bright == 'y' else 'y']
    xy = data[:, [channel_index[c] for c in ag_core.gate_channels(gate_def)[:2]]]
    outline = outline_bright_population(xy[rows], start[rows], _settings(gate_def, BRIGHT_CELLS),
                                        'xy'.index(bright))
    outlines = known if outline is None else [{'tissue': EVERY_TISSUE, 'boundary': outline}]
    return _with_outlines(boundary, concerned, outlines)


def _with_outlines(boundary, populations, outlines):
    out = dict(boundary)
    for p in populations:
        out[p] = {k: v for k, v in boundary[p].items() if k != 'outlines'}
        if outlines:
            out[p]['outlines'] = outlines
    return out


def drawn_boundary(boundary: dict, tissue: str | None = None) -> tuple[dict, list]:
    """What to draw of *boundary*: its entries, those with one outline for
    the events shown having it as their ``boundary``, and a list of
    (tissue, polygon) to draw beside them, the outlines of several tissues.
    *tissue*: that of the events shown, None when it is not known."""
    entries, beside = dict(boundary or {}), {}
    for pop, entry in entries.items():
        outlines = entry.get('outlines') or []
        own = next((o for o in outlines if tissue and o['tissue'] == tissue), None) or next(
            (o for o in outlines if o['tissue'] == EVERY_TISSUE), None)
        if own is not None:
            entries[pop] = {**entry, 'boundary': own['boundary'], 'outlined': True}
        elif tissue is None or tissue == '':
            for o in outlines:
                beside[repr(o)] = (o['tissue'], o['boundary'])
    return entries, list(beside.values())


def all_outlines(boundary: dict) -> list:
    """Every outline of *boundary* as (tissue, polygon), each once."""
    return list({repr(o): (o['tissue'], o['boundary']) for e in (boundary or {}).values()
                 for o in e.get('outlines') or []}.values())


def event_tissues(tissue, n: int) -> np.ndarray:
    """Tissue of each of *n* events from one name for all, an array of
    names, or None."""
    if tissue is None or isinstance(tissue, str):
        return np.full(n, tissue or '')
    tissue = np.asarray(tissue)
    return tissue if len(tissue) == n else np.full(n, '')


def outline_masks(masks: dict, boundary: dict, x: np.ndarray, y: np.ndarray, tissue) -> dict:
    """*masks* ({population: rows}) with the events of an outlined population
    chosen by its outline, for the samples it is for."""
    from matplotlib.path import Path as MplPath
    if not any((boundary.get(p) or {}).get('outlines') for p in masks):
        return masks
    tissue = event_tissues(tissue, len(x))
    out = dict(masks)
    for p, mask in masks.items():
        outlines = (boundary.get(p) or {}).get('outlines') or []
        own = [o['tissue'] for o in outlines]
        mask = mask.copy()
        for o in outlines:
            rows = ~np.isin(tissue, own) if o['tissue'] == EVERY_TISSUE else tissue == o['tissue']
            mask[rows] = MplPath(np.asarray(o['boundary'], dtype=float)).contains_points(
                np.column_stack([x[rows], y[rows]]))
        out[p] = mask
    return out


def limit_to_outline(gate_def: dict, parent_def: dict | None, parent_entry: dict | None) -> dict:
    """A one-marker gate on a population with an outline for every sample:
    its threshold is the lower end of that outline, so that the second cut
    keeps the whole population."""
    every = next((o for o in (parent_entry or {}).get('outlines') or []
                  if o['tissue'] == EVERY_TISSUE), None)
    if every is None or gate_def.get('gate_type') != '1dsep':
        return gate_def
    channels = ag_core.gate_channels(parent_def)
    if gate_def['gate_marker_x'] not in channels:
        return gate_def
    side = channels.index(gate_def['gate_marker_x'])
    gp = {k: v for k, v in (gate_def.get('gate_param') or {}).items()
          if k not in ('threshold_shift_x', 'boundary_shape', 'boundary_shape_x')}
    gp['fixed_threshold_x'] = float(np.min(np.asarray(every['boundary'])[:, side]))
    return {**gate_def, 'gate_param': gp}


def give_bright_outline(gate_def: dict, types: dict, channel_map: dict) -> dict:
    """A gate that selects one of BRIGHT_POPULATIONS on its two markers, with
    an outline of bright cells; *types*: {'gate/pop': cell type}."""
    if gate_def.get('gate_type') != '2dsep':
        return gate_def
    selected = [types.get(ag_core.population_key(gate_def['gate_name'], p))
                for p in ag_core.population_regions(gate_def)]
    markers = next((BRIGHT_POPULATIONS[t] for t in selected if t in BRIGHT_POPULATIONS), None)
    if markers is None:
        return gate_def
    carried = {a: plain_marker(channel_map.get(ag_core.axis_channel(gate_def, a))
                               or ag_core.axis_channel(gate_def, a)) for a in 'xy'}
    if set(carried.values()) != {plain_marker(m) for m in markers}:
        return gate_def
    gp = {**(gate_def.get('gate_param') or {}), 'outline': BRIGHT,
          'outline_bright': next(a for a, m in carried.items() if m == plain_marker(markers[1]))}
    return {**gate_def, 'gate_param': gp}
