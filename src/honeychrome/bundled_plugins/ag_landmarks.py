"""
Automated Gating: scatter gates placed from cells found by their markers.

Lay summary
-----------
Debris makes it hard to draw the first gate from forward and side scatter
alone. The 'landmarks' algorithm turns the order round: it first finds cells
that are certainly cells by their staining (viable, CD45+ where stained, and
positive for a lineage marker such as CD3 or CD14), looks where these lie on
scatter, and draws the gate round them. Monocytes and lymphocytes both stay
in, however the debris lies.

The 'lymphocytes' algorithm sets an upper limit on side scatter for a gate
of lymphocytes, which keeps large autofluorescent tissue cells that look
positive for every marker out of the T cells.

Method
------
Landmark cells: each marker is cut by a 2-component Gaussian mixture on the
events left by the one before. The outline of a landmark is the contour of
its two-dimensional kernel density that holds KEEP of the density; every
landmark counts the same whatever its size, and the gate is the convex hull
of all outlines. T cells have one size, so a second peak of smaller ones on
forward scatter is dying cells when dead cells are at least SMALL_DEAD times
as frequent there (always, for mouse tissues); they are cut off at the lowest
density between the peaks.

Lymphocyte limit: the lowest density peak on side scatter plus
LIMIT_SPREADS times the root mean square distance of the events below it.

The markers are in gate_param ``landmarks``: {'markers': {marker: channel}}
for human samples (in a panel without CD3 or CD14, the first lymphocyte marker
found on enough cells and, without CD14, the viable cells without any marker),
{'lymphoid': *markers*, 'myeloid': *markers*} for mouse samples
(without 'myeloid' in a panel that lacks such a marker: the viable cells without
a lymphocyte marker then stand in for the myeloid cells),
and optionally 'viability' and 'cd45' (a channel each).
"""

from __future__ import annotations

import re

import numpy as np

import ag_core
from ag_cell_types import carried_markers

HUMAN, MOUSE = 'human', 'mouse'
SPECIES = (HUMAN, MOUSE)
HUMAN_MARKERS = ('CD3', 'CD4', 'CD14', 'CD16', 'CD56')
# Taken instead in a panel without CD3 or CD14, first choice first.
HUMAN_OTHER = ('CD3', 'CD4', 'CD8', 'CD19', 'CD20', 'CD56', 'CD14', 'CD16')
NOT_LYMPHOID = ('CD14', 'CD16')
# First choice first.
MOUSE_LYMPHOID = ('CD4', 'CD3', 'CD19', 'B220', 'CD8')
MOUSE_MYELOID = ('CD11b', 'Gr-1', 'Ly6G', 'Ly6C', 'F4/80')
# Markers stained in panels of one species only, used to guess the species.
HUMAN_ONLY = ('CD14', 'CD16', 'CD56', 'CD45RA', 'CD45RO', 'HLA-DR', 'CD123', 'CD57', 'Vd2', 'CD15')
MOUSE_ONLY = ('B220', 'Gr-1', 'Ly6G', 'Ly6C', 'F4/80', 'NK1.1', 'CD45.1', 'CD45.2', 'I-A/I-E',
              'CD49b', 'Siglec-F', 'H-2Kb')
WHOLE_BLOOD = 'whole blood'
# The viable cells without a marker, in panels without a myeloid marker.
UNMARKED = 'unmarked'

MIN_LANDMARK_EVENTS = 100
KEEP = 0.95
OUTLINE_EVENTS = 4000
OUTLINE_GRID = 100
# Small dying T cells: deepest point between them and full-sized ones, as a
# fraction of the small cells' peak; how many times more frequent dead cells
# must be at their size; smallest peak and largest relative size (mouse).
SMALL_DIP = 0.9
SMALL_DEAD = 3.0
SMALL_PEAK = 0.05
SMALL_SIZE = 0.75
# Largest share of the viable events outside the gate and above the T cells
# on side scatter.
LARGEST_OUTSIDE = 0.2
# Landmark that neutrophils carry; in whole blood they may be smaller than
# the T cells.
GRANULOCYTE_MARKER = 'CD16'
# Limit of the lymphocyte gate: smallest peak on side scatter that counts,
# as a fraction of the highest, and distance of the limit from it in spreads.
LIMIT_PEAK = 0.1
LIMIT_SPREADS = 4.0


# ---------------------------------------------------------------------------
# Choosing the markers
# ---------------------------------------------------------------------------

def _plain(marker: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(marker).lower())


ALIASES = {
    'CD8': ('CD8', 'CD8a'), 'CD3': ('CD3', 'CD3e'), 'Ly6G': ('Ly6G', 'Ly-6G'),
    'B220': ('B220', 'CD45R', 'CD45R/B220'), 'Gr-1': ('Gr-1', 'Gr1'), 'CD56': ('CD56', 'NCAM'),
}
VIABILITY = re.compile(r'viab|live.?dead|\bl.?d\b|zombie|fixable|\bdead\b|7.?aad|dapi|\bpi\b|\bfvs|'
                       r'\bfvd|sytox', re.IGNORECASE)


def _stained(labels: dict) -> dict:
    """{plain marker name: channel} from {channel: marker label}. A label
    such as 'CD3 BUV395' is read by its first word too, and one with several
    markers, such as 'CD4_IgM', by each of them."""
    out = {}
    for channel, label in labels.items():
        text = str(label or channel).strip()
        words = text.split()
        for name in ([text] + words[:1] + carried_markers(text)):
            out.setdefault(_plain(name), channel)
    out.pop('', None)
    return out


def _find(stained: dict, marker: str):
    return next((stained[_plain(m)] for m in ALIASES.get(marker, (marker,))
                 if _plain(m) in stained), None)


def guess_species(labels: dict) -> str:
    """Species whose markers *labels* ({channel: marker}) name more of; human
    when neither leads."""
    stained = _stained(labels)
    n_human = sum(_find(stained, m) is not None for m in HUMAN_ONLY)
    n_mouse = sum(_find(stained, m) is not None for m in MOUSE_ONLY)
    return MOUSE if n_mouse > n_human else HUMAN


def _roles(among, species: str) -> dict | None:
    """The markers of a ``landmarks`` definition, or None without a
    lymphocyte marker. among : function (markers) -> {marker: channel} of
    those stained."""
    if species == MOUSE:
        out = {'lymphoid': among(MOUSE_LYMPHOID), 'myeloid': among(MOUSE_MYELOID)}
        if not out['lymphoid']:
            return None
        if not out['myeloid']:
            del out['myeloid']
        return out
    markers = among(HUMAN_MARKERS)
    if not {'CD3', 'CD14'} <= set(markers):
        markers = among(HUMAN_OTHER)
    return {'markers': markers} if set(markers) - set(NOT_LYMPHOID) else None


def choose_landmarks(labels: dict, species: str | None = None) -> dict | None:
    """The ``landmarks`` of a panel ({channel: marker label}), or None when it
    has no lymphocyte marker."""
    species = species if species in SPECIES else guess_species(labels)
    stained = _stained({ch: m for ch, m in labels.items()
                        if not re.match(r'(FSC|SSC|Time|AF\b)', str(ch), re.IGNORECASE)})

    def among(markers):
        return {m: _find(stained, m) for m in markers if _find(stained, m) is not None}

    out = _roles(among, species)
    if out is None:
        return None
    viability = next((ch for ch, m in labels.items() if VIABILITY.search(str(m or ch))), None)
    if viability is not None:
        out['viability'] = viability
    if _find(stained, 'CD45') is not None:
        out['cd45'] = _find(stained, 'CD45')
    return out


def landmarks_of(stained: dict, species: str) -> dict | None:
    """As choose_landmarks, from the stained channels of a panel
    ({plain marker name: channel}, see ag_cell_types.stained_channels)."""
    from ag_cell_types import VIABILITY as DYE, plain_marker

    def among(markers):
        return {m: stained[plain_marker(m)] for m in markers if plain_marker(m) in stained}

    out = _roles(among, species)
    if out is None:
        return None
    for role, marker in (('viability', DYE), ('cd45', 'CD45')):
        if marker in stained:
            out[role] = stained[marker]
    return out


def landmarks_species(landmarks: dict | None) -> str:
    return HUMAN if (landmarks or {}).get('markers') else MOUSE


def describe_landmarks(landmarks: dict | None) -> str:
    """The markers of *landmarks* in one line."""
    if not landmarks:
        return ''
    names = []
    for role in ('markers', 'lymphoid', 'myeloid'):
        names.extend(landmarks.get(role) or {})
    extra = [text for role, text in (('viability', 'viability'), ('cd45', 'CD45'))
             if landmarks.get(role)]
    return ', '.join(names + extra)


# ---------------------------------------------------------------------------
# Landmark cells
# ---------------------------------------------------------------------------

def _landmark_cells(data, scatter, landmarks: dict, channel_index: dict, transforms: dict) -> dict:
    """Events found by their markers: boolean arrays ``on_scale``,
    ``viable``, ``live`` (viable and CD45+), ``found`` ({marker: array}) and
    the marker names ``lymphoid`` and ``myeloid`` the gate is placed from.

    Events positive for both of these are left out, and human CD16 and CD56
    count on the cells without the lymphoid marker only. In mouse samples CD45 is cut before viability,
    since debris without CD45 would set the viability threshold, and
    lymphocytes with the markers of another lineage (autofluorescent cells)
    are left out."""
    def column(channel):
        return data[:, channel_index[channel]]

    mouse = not landmarks.get('markers')
    on = np.all(np.isfinite(data[:, scatter]), axis=1)
    for k in scatter:
        pile = ag_core.saturation_cut(data[:, k])
        if pile is not None:
            on &= data[:, k] < pile

    def cut(channel, among):
        x = column(channel)[among]
        return ag_core.threshold_mixture(x[(x > -0.5) & (x < 1.2)])

    def leukocytes(among):
        channel = landmarks.get('cd45')
        if not channel:
            return among
        t = cut(channel, among)
        if mouse and transforms.get(channel) is not None:
            t = ag_core.threshold_without_negatives(column(channel)[among], t,
                                                    ag_core.display_zero(transforms[channel]))
        return among & (column(channel) > t)

    live = leukocytes(on) if mouse else on
    if landmarks.get('viability'):
        live = live & (column(landmarks['viability']) < cut(landmarks['viability'], live))
    viable = live
    if not mouse:
        live = leukocytes(live)
    channels = {}
    for role in ('markers', 'lymphoid', 'myeloid'):
        channels.update(landmarks.get(role) or {})
    found = {m: live & (column(ch) > cut(ch, live)) for m, ch in channels.items()}
    unmarked = live & ~np.logical_or.reduce(list(found.values()))

    def first(markers):
        n = {m: int(found[m].sum()) for m in markers}
        return next((m for m in markers if n[m] >= MIN_LANDMARK_EVENTS), max(n, key=n.get))

    lymphoid, myeloid = 'CD3', 'CD14'
    if not mouse and not {'CD3', 'CD14'} <= set(found):
        lymphoid = first([m for m in found if m not in NOT_LYMPHOID])
        if 'CD14' not in found:
            myeloid = UNMARKED
            found[UNMARKED] = unmarked
    if mouse:
        found = _clean_lymphocytes(found)
        lymphoid = first(landmarks['lymphoid'])
        if landmarks.get('myeloid'):
            myeloid = first(landmarks['myeloid'])
        else:
            myeloid = UNMARKED
            found[UNMARKED] = unmarked
        if int(found[lymphoid].sum()) < MIN_LANDMARK_EVENTS:
            found[lymphoid] = np.logical_or.reduce([found[m] for m in landmarks['lymphoid']])
        found = {m: found[m] for m in (lymphoid, myeloid)}
    t_cells = found[lymphoid]
    both = t_cells & found[myeloid]
    found = {m: rows & ~both for m, rows in found.items()}
    for m in ('CD16', 'CD56'):
        if m in found and m != lymphoid:
            found[m] = found[m] & ~t_cells
    return {'on_scale': on, 'viable': viable, 'live': live, 'found': found,
            'lymphoid': lymphoid, 'myeloid': myeloid}


def _clean_lymphocytes(found: dict) -> dict:
    """*found* with B cells that carry no T cell or myeloid marker, and T
    cells that carry no B cell or myeloid marker and do carry CD3 where it
    is stained; each lineage is told by its first marker there is."""
    t_cell, b_cell = ('CD3', 'CD4', 'CD8'), ('CD19', 'B220')
    myeloid = ('CD11b', 'Ly6G', 'F4/80')

    def carries(*lineages):
        first = [next((m for m in markers if m in found), None) for markers in lineages]
        rows = [found[m] for m in first if m]
        return np.logical_or.reduce(rows) if rows else False

    out = dict(found)
    for m in t_cell:
        if m in found:
            out[m] = found[m] & ~np.asarray(carries(b_cell, myeloid)) & found.get('CD3', True)
    for m in b_cell:
        if m in found:
            out[m] = found[m] & ~np.asarray(carries(t_cell, myeloid))
    return out


def _dying_cell_cut(forward, side, cells: dict, mouse: bool) -> float | None:
    """Forward-scatter cut between small dying T cells and those of full
    size, or None when there are none (see the module notes). In mouse
    tissues the small cells may outnumber the others, so full size is the
    peak with the least side scatter."""
    from scipy.signal import find_peaks
    lymphoid = cells['found'][cells['lymphoid']]
    low = cells['on_scale'] & (side < np.quantile(side[lymphoid], 0.95))
    x = forward[lymphoid & low]
    grid, density = ag_core._kde_grid(x[x <= np.quantile(x, 0.99)])
    main = int(np.argmax(density))
    peaks, _ = find_peaks(density)
    if mouse:
        near = 5 * (grid[1] - grid[0])
        peaks = peaks[density[peaks] > SMALL_PEAK * density[main]]
        if len(peaks):
            height = [np.median(side[lymphoid & low & (np.abs(forward - grid[p]) < near)])
                      for p in peaks]
            main = int(peaks[int(np.argmin(height))])
        peaks = peaks[grid[peaks] < SMALL_SIZE * grid[main]]
    peaks = peaks[(peaks < main) & (density[peaks] > 0.05 * density[main])]
    if not len(peaks):
        return None
    small = int(peaks[np.argmax(density[peaks])])
    dip = small + int(np.argmin(density[small:main + 1]))
    if density[dip] > SMALL_DIP * density[small]:
        return None
    cut = float(grid[dip])
    if mouse:
        return cut
    sized = low & (forward > np.quantile(x, 0.01))
    small_cells, full_size = sized & (forward < cut), sized & (forward >= cut)
    if not small_cells.any() or not full_size.any():
        return None
    dead_small, dead_full = np.mean(~cells['live'][small_cells]), np.mean(~cells['live'][full_size])
    return cut if dead_small >= SMALL_DEAD * dead_full else None


# ---------------------------------------------------------------------------
# Outlines
# ---------------------------------------------------------------------------

def _density_outline(xy: np.ndarray, limits: tuple) -> np.ndarray:
    """Points of the contour that holds KEEP of the two-dimensional kernel
    density of *xy* (normal reference bandwidths), without pieces smaller
    than 5% of the largest."""
    from contourpy import contour_generator
    if len(xy) > OUTLINE_EVENTS:
        xy = xy[np.round(np.linspace(0, len(xy) - 1, OUTLINE_EVENTS)).astype(int)]
    axes, kernels = [], []
    for k in range(2):
        v = xy[:, k]
        iqr = float(np.subtract(*np.quantile(v, [0.75, 0.25])))
        width = 1.06 * min(float(np.std(v, ddof=1)), iqr / 1.34) * len(v) ** -0.2
        if not width > 0:
            width = max(float(np.ptp(v)), 1e-6) * 0.0025
        grid = np.linspace(*limits[k], OUTLINE_GRID)
        axes.append(grid)
        kernels.append(np.exp(-0.5 * ((grid[:, None] - v[None, :]) / width) ** 2))
    z = kernels[1] @ kernels[0].T
    ranked = np.sort(z, axis=None)[::-1]
    share = np.cumsum(ranked) / ranked.sum()
    level = float(ranked[int(np.argmax(share >= KEEP))])
    lines = contour_generator(axes[0], axes[1], z).lines(level)
    sizes = [abs(np.sum(ln[:, 0] * np.roll(ln[:, 1], -1) - np.roll(ln[:, 0], -1) * ln[:, 1])) / 2.0
             for ln in lines]
    return np.vstack([ln for ln, a in zip(lines, sizes) if a > 0.05 * max(sizes)])


def _hull(points: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull
    hull = points[ConvexHull(points).vertices]
    return np.vstack([hull, hull[:1]])


def _margins(xy: np.ndarray) -> tuple:
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = 0.05 * (hi - lo)
    return tuple((float(a), float(b)) for a, b in zip(lo - pad, hi + pad))


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------

def landmark_gate(data, gate_def: dict, channel_index: dict, transforms: dict) -> tuple:
    """(polygon or None, notes) of a scatter gate drawn round the landmark
    cells (see the module notes). None asks for the 'cells' rectangle
    instead: the markers are not all measured, too few cells carry them, or
    more than LARGEST_OUTSIDE of the viable cells lie outside the gate high on side
    scatter (the granulocytes of whole blood).

    With gate_param ``sample`` WHOLE_BLOOD the gate takes granulocytes in:
    CD16+ cells are kept whatever their size, and viable cells high on side
    scatter without a landmark get an outline of their own."""
    from matplotlib.path import Path as MplPath
    gp = gate_def.get('gate_param') or {}
    landmarks = gp.get('landmarks')
    channels = ag_core.landmark_channels_of(gate_def)
    if not landmarks or not channels or any(ch not in channel_index for ch in channels):
        return None, ["the landmark markers are not all measured; a rectangle was used"]
    scatter = [channel_index[gate_def['gate_marker_x']], channel_index[gate_def['gate_marker_y']]]
    cells = _landmark_cells(data, scatter, landmarks, channel_index, transforms)
    found, lymphoid = cells['found'], cells['lymphoid']
    mouse = not landmarks.get('markers')

    def enough():
        return [m for m, rows in found.items() if int(rows.sum()) >= MIN_LANDMARK_EVENTS]

    if not {lymphoid, cells['myeloid']} <= set(enough()):
        return None, [f"too few {lymphoid} or {cells['myeloid']} cells to place the gate; "
                      "a rectangle was used"]
    forward, side = data[:, scatter[0]], data[:, scatter[1]]
    top = float(np.quantile(side[found[lymphoid]], 0.95))
    notes = []
    small = _dying_cell_cut(forward, side, cells, mouse)
    if small is not None:
        found[lymphoid] = found[lymphoid] & (forward >= small)
        notes.append(f"small dying cells below {small:.3g} on {gate_def['gate_marker_x']} "
                     "were left out")
    lowest = float(np.quantile(forward[found[lymphoid]], (1.0 - KEEP) / 2.0))
    blood = gp.get('sample') == WHOLE_BLOOD
    for m in found:
        if not (blood and m == GRANULOCYTE_MARKER):
            found[m] = found[m] & (forward >= lowest)

    def outline():
        parts = [data[found[m]][:, scatter] for m in enough()]
        limits = _margins(np.vstack(parts))
        return _hull(np.vstack([_density_outline(xy, limits) for xy in parts]))

    if not enough():
        return None, ["too few landmark cells to place the gate; a rectangle was used"]
    hull = outline()
    if mouse:
        for k in range(2):
            pile = ag_core.saturation_cut(data[:, scatter[k]])
            if pile is not None:
                hull[:, k] = np.minimum(hull[:, k], pile)
    whole = cells['live'] if mouse else cells['viable']
    outside = whole & (side > top)
    outside[outside] = ~MplPath(hull).contains_points(data[outside][:, scatter])
    if int(outside.sum()) > LARGEST_OUTSIDE * int(whole.sum()):
        if not blood:
            return None, ["many cells high on side scatter carry no landmark marker; "
                          "a rectangle was used"]
        found[UNMARKED] = found.get(UNMARKED, False) | (outside & (forward >= lowest))
        hull = outline()
    return [[float(a), float(b)] for a, b in hull], notes


def lymphocyte_limit(side: np.ndarray) -> float:
    """Side-scatter limit of lymphocytes among which larger cells may be
    mixed (see the module notes)."""
    from scipy.signal import find_peaks
    grid, density = ag_core._kde_grid(side[side <= np.quantile(side, 0.99)])
    peaks, _ = find_peaks(density)
    peaks = peaks[density[peaks] > LIMIT_PEAK * float(density.max())]
    peak = float(grid[int(peaks[0]) if len(peaks) else int(np.argmax(density))])
    lower = side[side < peak]
    return peak + LIMIT_SPREADS * float(np.sqrt(np.mean((lower - peak) ** 2)))


def lymphocyte_gate(data, gate_def: dict, channel_index: dict, transforms: dict) -> tuple:
    """(rectangle or None, notes): all events below lymphocyte_limit on side
    scatter. The limit is set on the lymphocytes found by their markers, or
    on all events of the gate when these are not measured or too few."""
    scatter = [channel_index[gate_def['gate_marker_x']], channel_index[gate_def['gate_marker_y']]]
    data = data[np.all(np.isfinite(data[:, scatter]), axis=1)]
    if len(data) < ag_core.MIN_EVENTS:
        return None, []
    side = data[:, scatter[1]]
    if not float(np.ptp(side)) > 0:
        return None, []
    landmarks = (gate_def.get('gate_param') or {}).get('landmarks')
    channels = ag_core.landmark_channels_of(gate_def)
    marked, notes = np.zeros(len(data), dtype=bool), []
    if landmarks and channels and all(ch in channel_index for ch in channels):
        cells = _landmark_cells(data, scatter, landmarks, channel_index, transforms)
        marked = cells['found'][cells['lymphoid']]
    if int(marked.sum()) < MIN_LANDMARK_EVENTS:
        notes.append("too few marked lymphocytes; the limit was set on all cells of the gate")
        marked[:] = True
    (x0, x1), (y0, y1) = _margins(data[:, scatter])
    return ag_core._rect(x0, x1, y0, min(lymphocyte_limit(side[marked]), y1)), notes
