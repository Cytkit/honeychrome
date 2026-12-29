"""
variant_terms.py
----------------
Spectral variant terms for the noise model (M2pg). No Qt.

In plain terms
    In cells that are bright for a dye, small cell-to-cell differences in
    that dye's spectrum are reported as signal in other fluorophores: the
    negatives of those fluorophores get wider beside the dye. Each dye's
    term describes how its spectrum varies from cell to cell, learnt from
    the single-stained control assigned to it in the spectral model. M2pg is
    then told that, in an event bright for the dye, the dye's spectrum may
    differ along the term's shapes by an amount that grows with the event's
    brightness, and gives less weight to whatever part of the event's
    detector pattern such a difference could explain. No spectrum is
    changed and no variant is chosen per cell; only the weighting changes,
    and only in events bright for a dye that has a term.

Learning (``learn_terms``, worker thread)
    Each fluorophore's term comes from the one control the spectral model
    assigns to it, a cell or a bead control, against that control's
    universal negative ("Neg Unstained" gate) or, without one, the noise
    model's unstained sample. Up to ``MAX_EVENTS`` events of the control's
    base gate are read, events with a detector at the ceiling dropped, and
    put in a random order. A dye's abundance is read by least squares
    against the spectra (with the unstained sample's first AF row for
    cells); its positives are the events above the 99.5th percentile of
    the negatives.

    Cell control: the covariance of the dye's spectrum per unit abundance
    squared is how the positives' covariance grows with brightness: over
    ``GROWTH_BINS`` quantile bins of the abundance, the slope of each bin's
    covariance (the reference spectrum and the positives' linear trend with
    the dye removed, the noise model's variance taken off) against the
    bin's mean abundance squared. What the positives carry that does not
    grow with the dye (their own AF differences, a mismatch with the
    negatives) is the intercept and drops out.

    Bead control: the beads are one brightness, so the covariance is the
    positives' excess over the negatives (both with the reference spectrum
    removed, the noise model's difference taken off) over the positives'
    mean abundance squared. With ``MIN_SHARED_CONTROLS`` bead controls or
    more, the part all of them share (the element-wise median of their
    covariances in signal units) is removed first: it belongs to the beads,
    not to any one dye.

    Replicated across halves: the events are split into two halves, the
    covariance is measured in each, and its directions (eigenvectors) are
    taken from the first half and sized in the second. A direction counts
    when its size in the second half is at least ``REPLICATED_SHARE`` of
    its size in the first and more than ``REPLICATED_SCATTERS`` times the
    spread (normalised median absolute deviation) of all directions'
    second-half sizes, most of which hold nothing, and when it matters at
    the control's own brightness (its ramp, below, starts at or below the
    root mean square abundance of the first half's positives). Of those,
    the ``MAX_RANK`` that carry most variance into the other fluorophores
    are the term's shapes.

    Which dyes get a term: ``rho_q99``, the variance the term predicts it
    adds to the other fluorophore it reaches most, at the 99th percentile
    of the dye's abundance among its control's positives, over that
    fluorophore's variance in the negatives. A dye keeps its term at
    ``RHO_MIN`` or more; below it the term would change nothing worth its
    cost.

Use (``VariantTerms.event_variances``, inside ``gls_unmix.unmix_m2pg``)
    A first M2pg pass gives each event's abundance a_f. A dye's term acts
    only in events above its threshold (the 99.5th percentile of the
    negatives) and is ramped in: r rises linearly in log abundance from 0
    where the term adds 0.1 times the negatives' variance to the
    fluorophore it reaches most to 1 where it adds as much as that variance.
    The second pass solves with the detector covariance V(mu) + E_AF' T_AF
    E_AF + sum_f r_f^2 a_f^2 E_f' T_f E_f (the AF shape bend's and the
    dyes' shapes stacked, Woodbury identity in the compiled kernel). The
    second pass needs each event's AF fixed, so for samples with an AF
    profile the terms act only with the noise-aware AF abundance.

Storage
    ``process['noise_variant_terms']`` describes the learning (per dye: the
    control, its particle type, the events, the shapes, rho_q99, whether it
    has a term and why not) and names ``AutoSpectral/noise_variant_terms.npz``
    with the shapes, variances, thresholds and ramps. Both carry the
    fingerprint of what the terms were learnt from (``terms_fingerprint``:
    the noise fit, the spectra, the control assignments and the unstained
    sample); terms whose fingerprint no longer matches are not used.

v1 simplifications
    * Terms are learnt against the base spectra and used unchanged with a
      corrected spectra set.
    * A bead-learnt term is applied with thresholds and negatives from the
      unstained cell sample when there is one (cells are what is unmixed
      with AF); its rho_q99 is read at the beads' brightness.
    * The positive beads are those above the negatives' 99.5th percentile;
      no separate split of positive and negative beads within a control.
    * The two halves use the negatives of the whole control for the ramp
      that decides whether a direction matters.
    * Viability dyes are not treated apart from the others.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from honeychrome.controller_components.autospectral_functions import AF_SUBDIR

logger = logging.getLogger(__name__)

PROCESS_KEY = 'noise_variant_terms'
TERMS_FILE = 'noise_variant_terms.npz'
TERMS_VERSION = 1

MAX_EVENTS = 40_000
SATURATED_FRAC = 0.999
POSITIVE_QUANTILE = 0.995
MIN_OWN_NEGATIVES = 2000
MIN_POSITIVES = 400
GROWTH_BINS = 6
MIN_HALF_BEADS = 200
MIN_SHARED_CONTROLS = 3
TRIM_QUANTILE = 0.999
MAX_RANK = 3
RHO_FROM = 0.1
RHO_FULL = 1.0
REPLICATED_SHARE = 0.5
REPLICATED_SCATTERS = 5.0
RHO_MIN = 5.0
DYE_QUANTILE = 0.99
_EPS = 1e-300


# ---------------------------------------------------------------------------
# Measuring a dye's covariance
# ---------------------------------------------------------------------------

def unmixing_matrix(design: np.ndarray) -> np.ndarray:
    """(K, D) least-squares unmixing matrix of the (K, D) design."""
    return np.linalg.solve(design @ design.T, design)


def leak(p: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """diag(P Sigma P'): the variance each row of p receives from the detector covariance sigma."""
    return np.einsum('td,de,te->t', p, sigma, p)


def trimmed_cov(x: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Covariance of the rows of x without the 0.1% furthest from the median in noise units."""
    z = np.linalg.norm((x - np.median(x, axis=0)) / sd, axis=1)
    return np.cov(x[z <= np.quantile(z, TRIM_QUANTILE)], rowvar=False)


def _detrended(y: np.ndarray, a: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Events with the dye's reference spectrum removed (q) and their linear trend with its abundance a."""
    r = y @ q.T
    trend = np.column_stack([np.ones(len(a)), a])
    return r - trend @ np.linalg.lstsq(trend, r, rcond=None)[0]


def growth_covariance(y: np.ndarray, a: np.ndarray, q: np.ndarray, variance) -> np.ndarray:
    """
    Covariance of the dye's spectrum per unit abundance squared from how the
    positives' covariance grows with brightness (module docstring): the
    least-squares slope, over GROWTH_BINS quantile bins of a, of each bin's
    covariance less the noise model's variance against the bin's mean a^2.
    """
    r = _detrended(y, a, q)
    rank = np.argsort(np.argsort(a, kind='stable'), kind='stable')
    which = np.minimum(rank * GROWTH_BINS // len(a), GROWTH_BINS - 1)
    covs, a2 = [], []
    for b in range(GROWTH_BINS):
        sel = which == b
        v = variance(y[sel]).mean(axis=0)
        covs.append(trimmed_cov(r[sel], np.sqrt(v)) - (q * v) @ q.T)
        a2.append(float(np.mean(a[sel] ** 2)))
    covs, a2 = np.array(covs), np.array(a2)
    da = a2 - a2.mean()
    c = np.tensordot(da, covs - covs.mean(axis=0), axes=1) / float(da @ da)
    return 0.5 * (c + c.T)


def excess_covariance(y: np.ndarray, a: np.ndarray, y0: np.ndarray, q: np.ndarray, variance) -> np.ndarray:
    """
    Covariance of the dye's spectrum from one-brightness positives y (bead
    control) in signal units: the positives' covariance (reference spectrum
    and linear trend with a removed) less the negatives' and less the noise
    model's difference between them. Divide by the mean a^2 for per unit.
    """
    r = _detrended(y, a, q)
    v_y, v_0 = variance(y).mean(axis=0), variance(y0).mean(axis=0)
    c = trimmed_cov(r, np.sqrt(v_y)) - trimmed_cov(y0 @ q.T, np.sqrt(v_0)) - (q * (v_y - v_0)) @ q.T
    return 0.5 * (c + c.T)


def dye_context(design: np.ndarray, f: int, n_fluors: int, y0: np.ndarray, y: np.ndarray | None = None) -> dict:
    """
    What a dye's term is read and applied against: the unmixing matrix of
    the design, the dye's positivity threshold (POSITIVE_QUANTILE of the
    negatives y0), and the negatives' variance per fluorophore, from the
    control's own events below the threshold when y holds MIN_OWN_NEGATIVES
    of them.
    """
    from honeychrome.controller_components.gls_unmix import robust_sd

    p = unmixing_matrix(design)
    threshold = float(np.quantile(y0 @ p[f], POSITIVE_QUANTILE))
    if y is not None:
        own = y[y @ p[f] <= threshold]
        if len(own) >= MIN_OWN_NEGATIVES:
            y0 = own
    return {'p': p, 'threshold': threshold, 'neg_var': robust_sd(y0 @ p.T) ** 2,
            'others': np.array([t for t in range(n_fluors) if t != f])}


def ramp_bounds(context: dict, shapes: np.ndarray, var: np.ndarray) -> tuple:
    """
    (from, full): the dye abundances at which a term (shapes, variances per
    unit abundance squared) adds RHO_FROM and RHO_FULL times the negatives'
    variance to the other fluorophore it reaches most under the linear
    unmix; (inf, inf) for a term that reaches none.
    """
    if not len(var):
        return float('inf'), float('inf')
    others = context['others']
    reached = leak(context['p'][others], (shapes.T * var) @ shapes)
    ok = reached > 0.0
    if not ok.any():
        return float('inf'), float('inf')
    base = float(np.sqrt(np.min(context['neg_var'][others][ok] / reached[ok])))
    return float(np.sqrt(RHO_FROM)) * base, float(np.sqrt(RHO_FULL)) * base


def replicated_term(c_first: np.ndarray, c_second: np.ndarray, a2_first: float, context: dict) -> tuple:
    """
    (shapes (L, D), variances (L,)) of a term whose directions are the
    eigenvectors of c_first and whose sizes are their variances in c_second
    (both per unit abundance squared, from the two halves); see the module
    docstring for which directions count.
    """
    ev, vec = np.linalg.eigh(c_first)
    held = np.einsum('di,de,ei->i', vec, c_second, vec)
    scatter = 1.4826 * float(np.median(np.abs(held - np.median(held))))
    counts = (ev > 0.0) & (held >= REPLICATED_SHARE * ev) & (held > REPLICATED_SCATTERS * scatter)
    for i in np.flatnonzero(counts):
        start, _full = ramp_bounds(context, vec[:, i:i + 1].T, held[i:i + 1])
        counts[i] = start * start <= a2_first
    carried = held * np.sum((context['p'][context['others']] @ vec) ** 2, axis=0)
    keep = [i for i in np.argsort(carried)[::-1] if counts[i]][:MAX_RANK]
    return vec[:, keep].T.copy(), held[keep].copy()


def _halves(y: np.ndarray) -> tuple:
    return y[0::2], y[1::2]


def cell_covariances(y: np.ndarray, context: dict, f: int, variance) -> tuple | None:
    """
    (c_first, c_second, a2_first): the growth covariance of each half of a
    cell control's events and the first half's mean abundance squared;
    None when a half has fewer than GROWTH_BINS x MIN_POSITIVES positives.
    """
    p = context['p']
    q = np.eye(p.shape[1]) - np.outer(_design_row(context, f), p[f])
    out = []
    for half in _halves(y):
        a = half @ p[f]
        pos = a > context['threshold']
        if int(pos.sum()) < GROWTH_BINS * MIN_POSITIVES:
            return None
        out.append((growth_covariance(half[pos], a[pos], q, variance), float(np.mean(a[pos] ** 2))))
    return out[0][0], out[1][0], out[0][1]


def bead_excess(y: np.ndarray, y0: np.ndarray, context: dict, f: int, variance) -> list | None:
    """
    Per half of a bead control's events: (excess covariance in signal units,
    the positives' mean abundance squared, q); None when a half has fewer
    than MIN_HALF_BEADS positives.
    """
    p = context['p']
    q = np.eye(p.shape[1]) - np.outer(_design_row(context, f), p[f])
    out = []
    for half in _halves(y):
        a = half @ p[f]
        pos = a > context['threshold']
        if int(pos.sum()) < MIN_HALF_BEADS:
            return None
        out.append((excess_covariance(half[pos], a[pos], y0, q, variance), float(np.mean(a[pos] ** 2)), q))
    return out


def _design_row(context: dict, f: int) -> np.ndarray:
    return context['design'][f]


def dye_q99(y: np.ndarray, context: dict, f: int) -> float:
    """The DYE_QUANTILE of the dye's abundance among the positives of y under the context; 0 without positives."""
    a = y @ context['p'][f]
    pos = a[a > context['threshold']]
    return float(np.quantile(pos, DYE_QUANTILE)) if len(pos) else 0.0


def rho_q99(a_q99: float, ramp: tuple) -> float:
    """Variance the term adds to the fluorophore it reaches most at a_q99, over that fluorophore's negatives'."""
    full = ramp[1]
    return float((a_q99 / full) ** 2) if np.isfinite(full) and full > 0 else 0.0


# ---------------------------------------------------------------------------
# Learning from the experiment's controls
# ---------------------------------------------------------------------------

def terms_fingerprint(controller) -> str | None:
    """
    Digest of what the terms are learnt from: the noise fit, the spectra,
    each fluorophore's control and negative, and the unstained sample.
    None without a noise model or spectra.
    """
    from honeychrome.controller_components import gls_unmix as gu
    from honeychrome.controller_components.spread_model import control_records, raw_layout

    process = controller.experiment.process
    entry = process.get(gu.PROCESS_KEY)
    names, spectra = gu.fluor_names_and_spectra(controller)
    if not entry or spectra is None:
        return None
    records = control_records(controller, list(names), raw_layout(controller)['detectors'])
    payload = {'noise': [entry.get('fingerprint'), entry.get('fitted')], 'unstained': entry.get('unstained'),
               'controls': [[r['label'], r['path'], r['neg_path'], r['is_cell']] for r in records],
               'version': TERMS_VERSION}
    return gu.fingerprint(np.asarray(spectra, dtype=np.float64), payload)


def terms_snapshot(controller) -> dict | None:
    """
    Everything learn_terms needs, read on the main thread; None without a
    noise model that reads for the current detectors.
    """
    from honeychrome.controller_components import gls_unmix as gu
    from honeychrome.controller_components.spread_model import raw_layout, spread_snapshot

    process = controller.experiment.process
    entry = process.get(gu.PROCESS_KEY)
    names, spectra = gu.fluor_names_and_spectra(controller)
    if not entry or spectra is None:
        return None
    layout = raw_layout(controller)
    state = gu.load_noise_state(process, controller.experiment_dir, layout['detectors'])
    if state is None:
        return None
    unstained = entry.get('unstained')
    snap = spread_snapshot(controller, list(names), np.asarray(spectra, dtype=np.float64), unstained)
    af = controller.get_combined_af_spectra_for_sample(unstained) if unstained else None
    snap.update(noise=state, fingerprint=terms_fingerprint(controller),
                af_row=None if af is None or not len(af) else np.asarray(af, dtype=np.float64)[0])
    return snap


def _read(loader, snap: dict, path: str, gate: str | None, rng) -> np.ndarray | None:
    """Up to MAX_EVENTS unsaturated events of a sample in its gate, in a random order."""
    try:
        fl, _sc = loader(snap['experiment_dir'], path, gate, snap['layout'], snap['gating'])
    except Exception as exc:
        logger.warning('Variant terms: %s not loaded (%s)', path, exc)
        return None
    fl = np.asarray(fl, dtype=np.float64)
    if not len(fl):
        return None
    top = max(float(snap['layout']['ceiling'] or 0.0), float(fl.max()))
    fl = fl[~(fl >= SATURATED_FRAC * top).any(axis=1)]
    if len(fl) > MAX_EVENTS:
        fl = fl[np.sort(rng.choice(len(fl), MAX_EVENTS, replace=False))]
    return np.ascontiguousarray(fl[rng.permutation(len(fl))])


def learn_terms(snap: dict, progress, loader=None, seed: int = 0) -> dict:
    """
    Every fluorophore's term from its assigned control (module docstring).
    progress(text) is called before each control. Returns {'dyes': {label:
    description}, 'terms': {label: arrays}, 'fingerprint'}, for
    ``store_terms``.
    """
    from honeychrome.controller_components.spread_model import _load_negative, load_events

    loader = loader or load_events
    rng = np.random.default_rng(seed)
    names, spectra = snap['fluor_names'], snap['spectra']
    n_f = len(names)
    state = snap['noise']
    cell_var = state.model_for(False).variance
    bead_var = state.model_for(True).variance
    af_row = snap.get('af_row')
    cell_design = spectra if af_row is None else np.vstack([spectra, af_row])
    negatives = {}

    def negative(path):
        if path not in negatives:
            got = _load_negative(loader, snap, path)
            fl = None if got is None else np.asarray(got[0], dtype=np.float64)
            if fl is not None and len(fl) > MAX_EVENTS:
                fl = fl[np.sort(rng.choice(len(fl), MAX_EVENTS, replace=False))]
            negatives[path] = fl
        return negatives[path]

    dyes, terms, beads = {}, {}, {}
    controls = snap['controls']
    for n, rec in enumerate(controls):
        label, f = rec['label'], rec['fluor_idx']
        progress(f'Variant terms: {label} ({n + 1}/{len(controls)})')
        desc = {'control': Path(rec['path']).stem, 'particle': 'cells' if rec['is_cell'] else 'beads',
                'events': 0, 'shapes': 0, 'rho_q99': 0.0, 'term': False, 'reason': ''}
        dyes[label] = desc
        desc['dye_q99'] = 0.0
        y = _read(loader, snap, rec['path'], snap['base_gate'], rng)
        y0 = negative(rec['neg_path'])
        if y is None or y0 is None or len(y0) < 2:
            desc['reason'] = 'no events' if y is None else 'no negative'
            continue
        desc['events'] = int(len(y))
        if rec['is_cell']:
            design = cell_design
            context = dict(dye_context(design, f, n_f, y0, y), design=design)
            desc['dye_q99'] = dye_q99(y, context, f)
            halves = cell_covariances(y, context, f, cell_var)
            if halves is None:
                desc['reason'] = 'too few positives'
                continue
            c_first, c_second, a2_first = halves
            _finish(desc, terms, label, context, context, y, f, c_first, c_second, a2_first)
        else:
            context = dict(dye_context(spectra, f, n_f, y0, y), design=spectra)
            desc['dye_q99'] = dye_q99(y, context, f)
            measured = bead_excess(y, y0, context, f, bead_var)
            if measured is None:
                desc['reason'] = 'too few positives'
                continue
            beads[label] = (f, y, context, measured)

    if beads:
        shared = None
        if len(beads) >= MIN_SHARED_CONTROLS:
            shared = [np.median(np.array([m[3][i][0] for m in beads.values()]), axis=0) for i in (0, 1)]
        for label, (f, y, context, measured) in beads.items():
            parts = []
            for i, (c, a2, q) in enumerate(measured):
                if shared is not None:
                    c = c - q @ shared[i] @ q.T
                parts.append(c / a2)
            applied = context
            unstained = negative(None)
            if unstained is not None and len(unstained) >= 2:
                applied = dict(dye_context(cell_design, f, n_f, unstained), design=cell_design)
            _finish(dyes[label], terms, label, context, applied, y, f, parts[0], parts[1], measured[0][1])
    return {'dyes': dyes, 'terms': terms, 'fingerprint': snap.get('fingerprint'),
            'shared_removed': bool(beads) and len(beads) >= MIN_SHARED_CONTROLS}


def _finish(desc: dict, terms: dict, label: str, learnt: dict, applied: dict, y: np.ndarray, f: int,
            c_first: np.ndarray, c_second: np.ndarray, a2_first: float) -> None:
    """
    The replicated term of one dye, its rho_q99 and whether it is kept:
    directions judged against the context it was learnt in, threshold, ramp
    and rho_q99 against the one it is applied in.
    """
    desc['dye_q99'] = dye_q99(y, applied, f)
    shapes, var = replicated_term(c_first, c_second, a2_first, learnt)
    desc['shapes'] = int(len(var))
    if not len(var):
        desc['reason'] = 'no replicated variation'
        return
    ramp = ramp_bounds(applied, shapes, var)
    desc['rho_q99'] = rho_q99(desc['dye_q99'], ramp)
    if desc['rho_q99'] < RHO_MIN:
        desc['reason'] = f'rho_q99 below {RHO_MIN:g}'
        return
    desc['term'] = True
    terms[label] = {'shapes': shapes, 'var': var, 'threshold': applied['threshold'],
                    'ramp': np.array(ramp, dtype=np.float64)}


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def store_terms(process: dict, experiment_dir, learnt: dict) -> None:
    """Save the learnt terms' arrays and describe them in ``process``."""
    arrays = {'fingerprint': np.array(learnt['fingerprint'] or '')}
    for i, (label, t) in enumerate(learnt['terms'].items()):
        arrays[f'label_{i}'] = np.array(label)
        arrays[f'shapes_{i}'] = np.asarray(t['shapes'], dtype=np.float64)
        arrays[f'var_{i}'] = np.asarray(t['var'], dtype=np.float64)
        arrays[f'threshold_{i}'] = np.array(float(t['threshold']))
        arrays[f'ramp_{i}'] = np.asarray(t['ramp'], dtype=np.float64)
    folder = Path(experiment_dir) / AF_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / TERMS_FILE, **arrays)
    process[PROCESS_KEY] = {
        'file': TERMS_FILE, 'fingerprint': learnt['fingerprint'], 'learnt': time.strftime('%Y-%m-%d %H:%M'),
        'rho_min': RHO_MIN, 'version': TERMS_VERSION, 'shared_removed': bool(learnt.get('shared_removed')),
        'dyes': learnt['dyes'],
    }


def terms_are_current(controller) -> bool:
    """Stored terms that match what they would be learnt from now."""
    entry = controller.experiment.process.get(PROCESS_KEY)
    return bool(entry) and entry.get('fingerprint') == terms_fingerprint(controller)


class VariantTerms:
    """Stored terms aligned to the fluorophores' order, ready for M2pg."""

    def __init__(self, fluor_idx: list, shapes: list, var: list, threshold: list, ramp: list, fingerprint: str):
        self.fluor_idx = list(fluor_idx)
        self.shapes = shapes
        self.var = var
        self.threshold = threshold
        self.ramp = ramp
        self.fingerprint = fingerprint

    def __len__(self) -> int:
        return len(self.fluor_idx)

    def event_variances(self, x_ref: np.ndarray) -> tuple:
        """
        Stacked shapes (L, D) and each event's prior variances (n, L) at its
        first-pass abundances x_ref (module docstring); (None, None) when no
        event is bright enough for any term.
        """
        shapes, t2 = [], []
        for f, s, v, thr, (lo, hi) in zip(self.fluor_idx, self.shapes, self.var, self.threshold, self.ramp):
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                continue
            a = np.maximum(x_ref[:, f], 0.0)
            r = np.clip((np.log(np.maximum(a, _EPS)) - np.log(lo)) / (np.log(hi) - np.log(lo)), 0.0, 1.0)
            a2 = np.where(x_ref[:, f] > thr, a * a, 0.0) * r * r
            if not np.any(a2 > 0.0):
                continue
            shapes.append(s)
            t2.append(a2[:, np.newaxis] * v[np.newaxis, :])
        if not shapes:
            return None, None
        return np.ascontiguousarray(np.vstack(shapes)), np.ascontiguousarray(np.hstack(t2))


def load_terms(process: dict, experiment_dir, fluor_names: list, n_detectors: int,
               fingerprint: str | None) -> VariantTerms | None:
    """The stored terms when their file reads and matches ``fingerprint``; None otherwise or without any term."""
    entry = process.get(PROCESS_KEY)
    if not entry or fingerprint is None or entry.get('fingerprint') != fingerprint:
        return None
    try:
        with np.load(Path(experiment_dir) / AF_SUBDIR / entry.get('file', TERMS_FILE), allow_pickle=False) as data:
            if str(data['fingerprint']) != fingerprint:
                return None
            idx, shapes, var, threshold, ramp = [], [], [], [], []
            i = 0
            while f'label_{i}' in data.files:
                label = str(data[f'label_{i}'])
                s = np.asarray(data[f'shapes_{i}'], dtype=np.float64)
                if label in fluor_names and s.ndim == 2 and s.shape[1] == n_detectors:
                    idx.append(list(fluor_names).index(label))
                    shapes.append(s)
                    var.append(np.asarray(data[f'var_{i}'], dtype=np.float64))
                    threshold.append(float(data[f'threshold_{i}']))
                    ramp.append(tuple(float(v) for v in data[f'ramp_{i}']))
                i += 1
    except Exception as exc:
        logger.warning('Variant terms: %s not read (%s)', entry.get('file'), exc)
        return None
    if not idx:
        return None
    return VariantTerms(idx, shapes, var, threshold, ramp, fingerprint)
