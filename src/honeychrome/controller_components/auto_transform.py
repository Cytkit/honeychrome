"""
auto_transform.py — logicle widths set from the events
=======================================================
The width basis W of a logicle axis decides how much of the axis is spent on
the values around zero. Too narrow and a negative population is split into two
peaks; too wide and it is squashed against the dim positive cells. The width
here follows from the spread of the negative events (Parks, Roederer & Moore
2006), read from several samples so that no single one sets a scale that the
whole experiment shares.

  • parks_moore_w          — W of one channel from its events, one array per
                             sample.
  • matched_axes           — W and M of several channels by the robust tail,
                             with zero at the same place on every axis.
  • scaling_population     — the gate whose events set the widths: viable
                             single cells where the experiment has them.
  • stained_sample_keys    — the fully stained samples of an experiment.
  • spread_picks           — a few items spaced evenly over a list.
  • pool_population_events — the events of one population, pooled evenly over
                             samples.

Nothing here uses Qt widgets, and everything except stained_sample_keys and
viability_channels, which read the live experiment, can run in a worker
thread.
"""

from __future__ import annotations

import math
import re

import numpy as np

# Events of the chosen population pooled over the samples for display and
# Auto-transform: ample for the 5th percentile of the negative events.
TRANSFORM_TARGET_EVENTS = 30_000
# Auto-transform headroom: W is chosen so the axis reaches about this many
# times the 5th-percentile negative value (W rises by log10(k) / 2), keeping
# the negative tail on scale rather than piled up at the axis edge.
AUTO_W_HEADROOM = 2
# A sample's negative events count towards Auto-transform only when they are
# a population: at least this fraction of its events and (for an estimate of
# its own) at least this many events. Below that, the negatives are mostly
# outliers and their 5th percentile says nothing about the spread at zero.
AUTO_W_MIN_NEGATIVE_FRACTION = 0.01
AUTO_W_MIN_NEGATIVE_EVENTS = 50
# Fewest events read from each sample when many samples share the target.
MIN_EVENTS_PER_SAMPLE = 2_000
# Most events read from one sample while topping up a rare population.
MAX_EVENTS_READ_PER_SAMPLE = 2_000_000
# Samples pooled when the user has not chosen them.
MAX_POOLED_SAMPLES = 6


def negative_reference(arrays) -> float | None:
    """The negative value r of Parks, Roederer & Moore 2006 for one channel,
    with *arrays* one array per sample.

    A sample counts only when its negative events are a population (at
    least AUTO_W_MIN_NEGATIVE_FRACTION of its events): in a channel where
    nearly every event is positive, the few negative events are outliers
    whose 5th percentile can lie a hundred times further out than the
    spread at zero. r is the median over the samples with at least
    AUTO_W_MIN_NEGATIVE_EVENTS negative events of each one's 5th percentile
    of the negative events, so one sample cannot set it; when no sample has
    that many, the 5th percentile of the counted samples' negative events
    pooled, if they reach AUTO_W_MIN_NEGATIVE_EVENTS together. None when
    no sample counts."""
    own, counted = [], []
    for a in arrays:
        a = np.asarray(a, dtype=float)
        a = a[np.isfinite(a)]
        if not len(a):
            continue
        neg = a[a < 0]
        if not len(neg) or len(neg) < AUTO_W_MIN_NEGATIVE_FRACTION * len(a):
            continue
        counted.append(neg)
        if len(neg) >= AUTO_W_MIN_NEGATIVE_EVENTS:
            own.append(float(np.percentile(neg, 5)))
    if own:
        return float(np.median(own))
    if counted and sum(len(n) for n in counted) >= AUTO_W_MIN_NEGATIVE_EVENTS:
        return float(np.percentile(np.concatenate(counted), 5))
    return None


def parks_moore_w(arrays, top: float, decades: float) -> float | None:
    """Logicle width basis for one channel, after Parks, Roederer & Moore
    2006 (Eq. 6): W = (M − log10(T / (k·|r|))) / 2, with r from
    negative_reference(*arrays*) (one array per sample), k =
    AUTO_W_HEADROOM, T the channel's top of scale and M the channel's own
    logicle M (decades). Clamped to [0, M/2]. None when the channel has no
    negative population to set W from."""
    r = negative_reference(arrays)
    if r is None:
        return None
    try:
        w = (decades - math.log10(top / (AUTO_W_HEADROOM * abs(r)))) / 2.0
    except (ValueError, ZeroDivisionError):
        return None
    return max(0.0, min(decades / 2.0, w))


# ---------------------------------------------------------------------------
# Robust tail, and axes that look alike across experiments
# ---------------------------------------------------------------------------

# 5th percentile of the negative half of a normal distribution, in SDs: what
# negative_reference measures on a clean negative population.
ROBUST_TAIL_Z = 1.959964
# A density peak counts from this fraction of the highest one.
ROBUST_PEAK_MIN = 0.05
# Events further below the peak than this many SDs (by the median distance)
# belong to something else: dead cells, debris, wrongly compensated events.
ROBUST_REACH = 5.0
# Fewest events of a sample for an estimate of its own.
ROBUST_MIN_EVENTS = 100
# Where zero sits on a matched axis (0 = bottom, 1 = top of scale).
MATCHED_ZERO = 0.2


def _peak_nearest_zero(y) -> float:
    """The density peak of *y* nearest zero, of those at least
    ROBUST_PEAK_MIN as high as the highest."""
    counts, edges = np.histogram(y, bins=512, range=(float(y.min()), float(y.max())))
    centres = (edges[1:] + edges[:-1]) / 2
    step = edges[1] - edges[0]
    sigma = max(1.0, float(np.std(y)) * len(y) ** -0.2 / step)
    half = int(math.ceil(4 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    f = np.convolve(counts, kernel / kernel.sum())[half:half + 512]
    padded = np.concatenate([[-1.0], f, [-1.0]])
    peaks = np.flatnonzero((f > padded[:-2]) & (f >= padded[2:]) & (f >= ROBUST_PEAK_MIN * f.max()))
    return float(centres[peaks[np.argmin(np.abs(centres[peaks]))]])


def negative_population(a) -> tuple[float, float]:
    """(peak, SD) of the negative population of one sample's raw values.

    The peak is the density peak nearest zero on an arcsinh scale, so the
    dead cells and debris that compensation throws far below zero, a peak of
    their own in some channels, are not taken for it. The SD comes from the
    events just below that peak alone (``ag_core.negative_spread``, the
    robust tail of the gating algorithms), which outliers hardly move."""
    try:                    # the application puts the bundled plugins on the path
        from ag_core import negative_spread
    except ImportError:
        from honeychrome.bundled_plugins.ag_core import negative_spread
    cofactor = max(float(np.quantile(np.abs(a), 0.25)), 1e-6)
    peak = spread = float('nan')
    for _ in range(2):      # the second round is on a scale set by the spread itself
        y = np.arcsinh(a / cofactor)
        low, high = np.quantile(y, [0.001, 0.999])
        y = y[(y >= low) & (y <= high)]
        if not high > low:
            break
        peak = float(cofactor * math.sinh(_peak_nearest_zero(y)))
        below = peak - a[a <= peak]
        if not len(below):
            break
        near = ROBUST_REACH * float(np.median(below)) / 0.6744898
        spread = float(negative_spread(a[a >= peak - near], peak))
        if not spread > 0:
            break
        cofactor = spread
    return peak, spread


def robust_reference(arrays) -> tuple[float | None, bool]:
    """(r, has negatives) for one channel: a robust stand-in for the
    magnitude of negative_reference, *arrays* one array per sample.

    A sample's r is the smaller of two estimates of the 5th percentile of
    its negative events: from the SD of its negative population
    (negative_population), and from the median of the events below zero,
    where they are a population. Dead cells inflate the second, and a
    channel in which every cell is bright inflates the first. The result is
    the median over the samples. Without a negative population in any
    sample, r is an upper bound only."""
    values, negatives = [], False
    for a in arrays:
        a = np.asarray(a, dtype=float)
        a = a[np.isfinite(a)]
        if len(a) < ROBUST_MIN_EVENTS:
            continue
        found = []
        spread = negative_population(a)[1]
        if spread > 0:
            found.append(ROBUST_TAIL_Z * spread)
        neg = a[a < 0]
        if len(neg) >= max(AUTO_W_MIN_NEGATIVE_EVENTS, AUTO_W_MIN_NEGATIVE_FRACTION * len(a)):
            negatives = True
            found.append(ROBUST_TAIL_Z * float(np.median(-neg)) / 0.6744898)
        if found:
            values.append(min(found))
    return (float(np.median(values)) if values else None), negatives


def robust_references(channel_arrays: dict) -> dict:
    """{channel: r} by robust_reference for {channel: arrays}. A channel
    without negatives takes the median r of the others where that is
    smaller than its own upper bound."""
    found = {ch: robust_reference(arrays) for ch, arrays in channel_arrays.items()}
    known = [r for r, negatives in found.values() if r and negatives]
    typical = float(np.median(known)) if known else None
    return {ch: (r if negatives or typical is None else min(r, typical))
            for ch, (r, negatives) in found.items() if r}


def matched_axis(r: float, top: float, zero: float = MATCHED_ZERO) -> dict:
    """Logicle W and M that put zero at *zero* and T at 1 on the display.

    parks_moore_w ties W to a fixed M, so zero (at W/M) moves with the ratio
    of top of scale to noise, which differs between instruments, channels and
    voltages. Solving its equation together with W/M = *zero* gives
    M = log10(T / (k·r)) / (1 − 2·zero): the same room for the negative
    population and the same place for zero on every axis."""
    m = max(math.log10(top / (AUTO_W_HEADROOM * r)), 1.0) / (1.0 - 2.0 * zero)
    return {'logicle_w': zero * m, 'logicle_m': m}


def matched_axes(channel_arrays: dict, top: float, zero: float = MATCHED_ZERO) -> dict:
    """{channel: {'scale_t', 'logicle_w', 'logicle_m', 'logicle_a'}} for
    {channel: one array of raw values per sample}: robust_references, then
    matched_axis. For comparing or pooling experiments; fit it on each
    experiment separately."""
    return {ch: {'scale_t': float(top), **matched_axis(r, top, zero), 'logicle_a': 0.0}
            for ch, r in robust_references(channel_arrays).items()}


def split_by_counts(events, counts) -> list:
    """Pooled *events* (one column, or rows) split back into one array per
    sample; *counts* is {key: n events} in pooling order."""
    sizes = [int(n) for n in (counts or {}).values()]
    if not sizes or sum(sizes) != len(events):
        return [events]
    return [part for part in np.split(events, np.cumsum(sizes)[:-1]) if len(part)]


# Gate names of the viable cells (as ag_gating_plan reads them).
VIABLE_NAME = re.compile(r'viab|\blive\b|\balive\b', re.IGNORECASE)
NOT_VIABLE_NAME = re.compile(r'\b(low|non|not|dead)\b|\+\s*$', re.IGNORECASE)


def default_population(gate_names) -> str:
    """The population a transform view opens on: viable cells, else Singlets,
    else Cells, else the root (names matched without regard to case). Dead
    cells and debris spread far below zero and would widen the axes."""
    names = list(gate_names or [])
    lower = {n.lower(): n for n in names}
    for n in names:
        if VIABLE_NAME.search(n) and not NOT_VIABLE_NAME.search(n):
            return n
    for wanted in ('singlets', 'single cells'):
        if wanted in lower:
            return lower[wanted]
    for n in names:
        if 'singlet' in n.lower():
            return n
    if 'cells' in lower:
        return lower['cells']
    for n in names:
        if 'cells' in n.lower():
            return n
    return 'root'


# Channel labels of a viability stain whose dye is not known as one.
VIABILITY_LABEL = re.compile(r'viab|\blive\b|\bdead\b|\bl/d\b|livedead', re.IGNORECASE)
SINGLETS_NAME = re.compile(r'singlet|single[ _-]?cell', re.IGNORECASE)


def viability_channels(controller) -> set:
    """Unmixed channels of a viability stain, by the dye or by the label."""
    from honeychrome.controller_components.label_matching import get_fluorophore_db, match_fluorophore

    channels = controller.experiment.settings['unmixed']['fluorescence_channels'] or []
    labels = controller.data_for_cytometry_plots_unmixed.get('pnn_labels') or {}
    db = get_fluorophore_db()
    dyes = {r.get('fluorophore') for r in db if str(r.get('is.viability', '')).strip().upper() == 'TRUE'}
    return {ch for ch in channels
            if match_fluorophore(ch, db) in dyes or VIABILITY_LABEL.search(str(labels.get(ch) or ch))}


def _centre_on(gate, channels) -> float | None:
    """Middle of *gate* on its axis among *channels* (0 to 1 on the display);
    None for a gate not drawn on one of them, or of a shape without edges."""
    for i, dim in enumerate(getattr(gate, 'dimensions', None) or []):
        if dim.id not in channels:
            continue
        if getattr(gate, 'vertices', None) is not None:
            edges = [float(v[i]) for v in gate.vertices]
            return (min(edges) + max(edges)) / 2
        if getattr(gate, 'coordinates', None) is not None:
            return float(gate.coordinates[i])
        if hasattr(dim, 'min') and hasattr(dim, 'max'):
            low = 0.0 if dim.min is None else max(float(dim.min), 0.0)
            high = 1.0 if dim.max is None else min(float(dim.max), 1.0)
            return (low + high) / 2
    return None


def scaling_population(gating, viability=()) -> tuple[str, bool]:
    """(gate name, whether its cells are viable): the gate of *gating* whose
    events set the axis widths.

    Dead cells and debris spread far below zero and doublets add to them, so
    this is the viable single cells. The viable gate is the one around the
    dim side of a *viability* channel, whatever its name, else one named so.
    Where the singlets are gated after the viable cells, they are taken from
    there. Without a viable gate, default_population."""
    ids = gating.get_gate_ids()
    found = []
    for name, path in ids:
        centre = _centre_on(gating._get_gate_node(name, path).gate, viability)
        named = VIABLE_NAME.search(name) and not NOT_VIABLE_NAME.search(name)
        if (centre is not None and centre < 0.5) or named:
            single = any(SINGLETS_NAME.search(g) for g in path)
            found.append((centre is None, not single, len(path), name, path))
    if not found:
        return default_population([name for name, _ in ids]), False
    _, doublets, _, name, path = min(found)
    if doublets:
        below = [(len(p), n) for n, p in ids if name in p and SINGLETS_NAME.search(n)]
        if below:
            return max(below)[1], True
    return name, True


def stained_sample_keys(controller) -> list:
    """Keys of the fully stained cell samples, in experiment order.

    Left out are the single-stain controls (by folder, and any tube the
    spectral model uses as one), samples marked or named as unstained, and
    beads."""
    from honeychrome.controller_components.particle_type import control_tube_path, is_bead_sample
    from honeychrome.controller_components.sample_loader import analysis_sample_keys
    from honeychrome.controller_components.unstained_selection import is_unstained_name

    samples = controller.experiment.samples
    names = samples.get('all_samples') or {}
    control_tubes = {control_tube_path(samples, control)
                     for control in controller.experiment.process.get('spectral_model') or []
                     if control.get('control_type') == 'Single Stained Spectral Control'}
    return [key for key in analysis_sample_keys(controller)
            if key not in control_tubes
            and not is_unstained_name(names.get(key), key)
            and not is_bead_sample(samples, key, names.get(key))]


def spread_picks(items, n: int) -> list:
    """At most *n* of *items*, spaced evenly from the first to the last."""
    items = list(items)
    if len(items) <= n:
        return items
    return [items[i] for i in sorted(set(np.linspace(0, len(items) - 1, n).round().astype(int).tolist()))]


def pool_population_events(experiment_dir, keys, snap, gating, pnn, gates,
                           target: int = TRANSFORM_TARGET_EVENTS, seed: int = 42,
                           max_read: int = MAX_EVENTS_READ_PER_SAMPLE,
                           min_share: int = MIN_EVENTS_PER_SAMPLE):
    """About *target* events of a population, pooled evenly over samples.

    Each sample is read with an equal share of *target* (at least
    *min_share*, so many samples still give each one enough events) as its
    event cap
    (only those events are read from the file; see
    ``sample_loader.load_unmixed``), unmixed and gated with its own gates.
    A sample whose share of the population falls short is read again with
    a cap raised from the fraction it showed (at most *max_read* events),
    so a small population still reaches its share where the file holds
    enough events. Worker-safe.

    keys   : sample keys (paths relative to *experiment_dir*).
    snap   : unmixing snapshot (``sample_loader.snapshot_unmix_state``).
    gating : ``SampleGating``, or None to keep every event.
    pnn    : unmixed channel names, in column order.
    gates  : gate names whose union is kept; None, [] or ['root'] keeps all.

    Returns (events, {key: n_events}) with the events as float32.
    """
    from honeychrome.controller_components.sample_loader import load_unmixed

    keys = [str(k) for k in keys]
    gates = [g for g in (gates or []) if g != 'root']
    share = max(1, int(min_share), int(math.ceil(target / max(len(keys), 1))))

    def _load(key, cap):
        out = load_unmixed(experiment_dir, key, snap, max_events=cap, seed=seed)
        events = np.asarray(out['unmixed'], dtype=np.float32)
        n_read = len(events)
        if gates and gating is not None:
            events = events[gating.population_mask(key, events, list(pnn), list(gates))]
        return events, n_read, int(out['n_events_kept'])

    chunks, counts = {}, {}
    for key in keys:
        events, n_read, n_kept = _load(key, share)
        if len(events) < share and n_read < n_kept:
            fraction = len(events) / max(n_read, 1)
            wanted = int(math.ceil(1.2 * share / fraction)) if fraction > 0 else max_read
            cap = min(max(wanted, n_read + 1), max_read, n_kept)
            if cap > n_read:
                events, _n_read, _n_kept = _load(key, cap)
                if len(events) > share:
                    keep = (np.arange(share, dtype=np.int64) * len(events)) // share
                    events = events[keep]
        chunks[key] = events
        counts[key] = int(len(events))
    pooled = (np.concatenate(list(chunks.values()), axis=0) if chunks
              else np.empty((0, len(pnn)), dtype=np.float32))
    return pooled, counts
