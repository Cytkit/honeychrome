"""
spread_model.py
---------------
Spillover spread of the spectral model's single-stain controls, for the
negative-envelope AF scoring.

For each control, the Residual Model (AutoSpectral's get.fluor.variants())
fits how much variance the control's dye adds to every other fluorophore's
unmixed channel per unit of its own abundance. The variance line is fitted
through per-bin variances (squared normalised MAD) over quantile bins of the
dye's abundance. The result is the source x target spread matrix stored as
experiment.process['af_spread'].

Public API
----------
spread_snapshot(controller, fluor_names, fluor_spectra, unstained_path)
    Main-thread snapshot of everything compute_spread_entry needs.

compute_spread_entry(snapshot, progress, loader, projection_sets)
    Spread for every control; safe to run on a worker thread. Returns the
    dict stored as experiment.process['af_spread'], or None when no control
    gave an estimate. With projection_sets ({id: spectra}), the spread under
    each of those spectra instead, {id: entry}: each control's residual is
    taken against its own (snapshot) spectrum and projected through the
    unmixing matrix of each set.

refit_spread(snapshot, unmix, base, progress, loader)
    Second pass: the spread read again on the controls as the experiment's
    own method unmixes them. Returns a matrix of the same form as 'spread'.

unstained_negatives_without_af(controller)
    The cell controls' unstained samples that have no AF profiles yet.

control_refit_job(controller)
    Main-thread snapshot for settle_spread: the controls, the AF library
    each cell control is unmixed with, the unmixing state and the
    first-pass matrix.

settle_spread(job, progress, max_rounds, settled, on_round, loader, refit_priors, half_step)
    refit_spread on the controls as the noise model unmixes them, repeated
    until the matrix settles.

settled_fingerprint(process, fluor_names, fluor_spectra)
store_settled_spread(process, experiment_dir, result, fingerprint)
load_settled_spread(process, experiment_dir, fingerprint)
    The settled spread kept with the noise model (a file beside it and an
    entry in experiment.process['noise_model']), and what it depends on.

variance_terms(x, values, n_bins, square)
    How each target's variance grows with a dye's brightness: per unit of
    brightness and, optionally, per unit of brightness squared.

spread_is_current(entry, fluor_names, fluor_spectra)
    Whether a stored spread still matches the current spectra.

residual_model_spread_one(pos_raw, pos_scatter, neg_raw, neg_scatter, spectra,
                          fluor_idx, peak_ch_idx, raw_pos_threshold, af_pcs,
                          is_cell_control, saturation_ceiling)
    Spread of one control (NumPy only).
"""

import logging
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from honeychrome.controller_components.autospectral_functions import spectra_unchanged
from honeychrome.controller_components.spectral_cleaning import knn_scatter_match
from honeychrome.controller_components.spectral_refinement import huber_fit

logger = logging.getLogger(__name__)

SPREAD_ESTIMATOR = 'binned_mad'
NEGATIVE_GATE = 'Neg Unstained'
N_BINS = 20
MIN_BIN_EVENTS = 20
HUBER_K = 1.345
_MAX_NEGATIVE_EVENTS = 100_000
MAX_ROUNDS = 8
SETTLED_CHANGE = 0.01
AF_FROM_NEGATIVE, AF_SINGLE, AF_BY_SCATTER = 'negative', 'single', 'scatter'
HALF_STEP_NEVER, HALF_STEP_REVERSING, HALF_STEP_ALWAYS = 'never', 'reversing', 'always'
SETTLED_FILE = 'noise_spread.npz'
SETTLED_VERSION = 1
_settled_cache: dict = {}


# ---------------------------------------------------------------------------
# Residual Model for one control
# ---------------------------------------------------------------------------

def _binned_variance_line(b: np.ndarray, proj: np.ndarray, n_bins: int, min_bin_events: int,
                          huber_k: float) -> tuple:
    """
    Huber line of per-bin variance (squared normalised MAD) on the bin's mean
    abundance, over quantile bins of b. Returns (coef, converged) as
    huber_fit does; nothing converges with fewer than three bins.
    """
    n_bins = int(max(1, min(n_bins, len(b) // max(min_bin_events, 1))))
    n_targets = proj.shape[1]
    if n_bins < 3:
        return np.zeros((2, n_targets)), np.zeros(n_targets, dtype=bool)
    edges = np.quantile(b, np.linspace(0.0, 1.0, n_bins + 1))
    which = np.clip(np.searchsorted(edges, b, side='right') - 1, 0, n_bins - 1)
    centres, variances = [], []
    for i in range(n_bins):
        sel = which == i
        if sel.sum() < min_bin_events:
            continue
        p = proj[sel]
        centres.append(b[sel].mean())
        variances.append((1.4826 * np.median(np.abs(p - np.median(p, axis=0)), axis=0)) ** 2)
    if len(centres) < 3:
        return np.zeros((2, n_targets)), np.zeros(n_targets, dtype=bool)
    return huber_fit(np.array(centres), np.array(variances), k=huber_k)


def residual_model_spread_one(
    pos_raw: np.ndarray,
    pos_scatter: np.ndarray | None,
    neg_raw: np.ndarray | None,
    neg_scatter: np.ndarray | None,
    spectra: np.ndarray,
    fluor_idx: int,
    peak_ch_idx: int,
    raw_pos_threshold: float,
    af_pcs: np.ndarray | None,
    is_cell_control: bool,
    saturation_ceiling: float,
    k_neighbors: int = 3,
    af_collinear_threshold: float = 0.95,
    max_events: int = 20_000,
    min_events: int = 20,
    projection_spectra: dict | None = None,
) -> dict | None:
    """
    Spillover spread of one single-stain control by the Residual Model.

    Positive events (peak channel above raw_pos_threshold, unsaturated, the
    brightest max_events) are background corrected by kNN scatter matching to
    the negative, then fitted with a low-rank design: the AF principal
    components plus this fluorophore's own row (cells, when the row is not
    collinear with AF), or the row alone. b_h is the row's abundance and the
    residual is projected through the full-panel OLS unmixing matrix;
    Var(unmixed_k) = intercept_k + slope_k * b_h is fitted through binned
    variances, and slope_k is SS(fluor, k), the variance added per unit of
    on-channel abundance.

    Returns {'slope', 'intercept'} ((F,), NaN on the diagonal and where the
    fit did not converge) and 'n', or None with fewer than min_events
    positive events. With projection_spectra ({id: spectra}), 'sets' holds
    {id: slope} for the same residual projected through each set's
    unmixing matrix.
    """
    pos_raw = np.asarray(pos_raw, dtype=np.float64)
    unsaturated = ~np.any(pos_raw >= 0.999 * saturation_ceiling, axis=1)
    pos = pos_raw[unsaturated]
    scatter = None if pos_scatter is None else np.asarray(pos_scatter, dtype=np.float64)[unsaturated]

    idx = np.where(pos[:, peak_ch_idx] > raw_pos_threshold)[0]
    if len(idx) > max_events:
        idx = idx[np.argsort(pos[idx, peak_ch_idx])[::-1][:max_events]]
    if len(idx) < min_events:
        return None

    if (neg_raw is not None and len(neg_raw) > 0 and scatter is not None
            and neg_scatter is not None and len(neg_scatter) > 0):
        corrected, _ = knn_scatter_match(pos[idx], scatter[idx], np.asarray(neg_raw, dtype=np.float64),
                                         np.asarray(neg_scatter, dtype=np.float64), k=k_neighbors)
    else:
        rest = np.setdiff1d(np.arange(len(pos)), idx)
        background = pos[rest].mean(axis=0) if len(rest) > 50 else np.zeros(pos.shape[1])
        corrected = pos[idx] - background

    reference = spectra[fluor_idx]
    design = reference[np.newaxis, :]
    if is_cell_control and af_pcs is not None and len(af_pcs) > 0:
        pc_norms = np.linalg.norm(af_pcs, axis=1) + 1e-9
        cosine = np.abs(af_pcs @ reference) / (pc_norms * (np.linalg.norm(reference) + 1e-9))
        if float(cosine.max()) < af_collinear_threshold:
            design = np.vstack([af_pcs, reference])

    low_rank = corrected @ np.linalg.pinv(design)
    b_h = low_rank[:, -1]
    resid = corrected - low_rank @ design

    def project(set_spectra):
        unmix_full = np.linalg.solve(set_spectra @ set_spectra.T, set_spectra)
        coef, converged = _binned_variance_line(b_h, resid @ unmix_full.T, N_BINS, MIN_BIN_EVENTS, HUBER_K)
        intercept = np.where(converged, coef[0], np.nan)
        slope = np.where(converged, coef[1], np.nan)
        intercept[fluor_idx] = np.nan
        slope[fluor_idx] = np.nan
        return slope, intercept

    slope, intercept = project(spectra)
    out = {'slope': slope, 'intercept': intercept, 'n': int(len(b_h))}
    if projection_spectra:
        out['sets'] = {key: project(np.asarray(s, dtype=np.float64))[0] for key, s in projection_spectra.items()}
    return out


def variance_terms(x: np.ndarray, values: np.ndarray, n_bins: int = 20, square: bool = True) -> tuple:
    """
    How the variance of each column of ``values`` grows with the brightness
    ``x`` of the events' own dye: (per unit of brightness, per unit of
    brightness squared), both non-negative and fitted together with a
    constant through the squared normalised MADs of quantile bins of x,
    each bin weighted by the inverse of its variance so that dim and bright
    bins count alike. Photon noise gives the first term; differences in the
    dye's own spectrum from cell to cell give the second. Without
    ``square`` only the first is fitted and the second is zero.
    """
    from scipy.optimize import nnls

    edges = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    which = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, n_bins - 1)
    centre = np.array([x[which == b].mean() for b in range(n_bins)])
    spread = np.array([(1.4826 * np.median(np.abs(values[which == b] - np.median(values[which == b], axis=0)),
                                           axis=0)) ** 2 for b in range(n_bins)])
    top = max(float(centre.max()), 1.0)
    terms = np.stack([np.ones(n_bins), centre / top] + ([(centre / top) ** 2] if square else []), axis=1)
    per_unit, per_square = np.zeros(values.shape[1]), np.zeros(values.shape[1])
    for g in range(values.shape[1]):
        weight = 1.0 / np.maximum(spread[:, g], 0.05 * np.median(spread[:, g]) + 1e-300)
        coef = nnls(terms * weight[:, np.newaxis], spread[:, g] * weight)[0]
        per_unit[g] = coef[1] / top
        if square:
            per_square[g] = coef[2] / top ** 2
    return per_unit, per_square


def refit_spread(snapshot: dict, unmix, base: np.ndarray, progress, loader=None, max_events: int = 20_000,
                 min_events: int = 1000, seed: int = 0, with_scatter: bool = False) -> np.ndarray | None:
    """
    The spread of every control in the snapshot read on its events as the
    experiment unmixes them: ``unmix(record, raw_fluorescence)`` returns the
    (n, F) unmixed values (None to leave a control out). The Residual Model
    of the first pass works on a residual that no per-cell AF or noise
    weighting has touched, so it describes a noise the unmixed values no
    longer have. Here each control's row is the straight line of
    ``variance_terms`` through its bright events (own abundance above 2% of
    its 99th percentile, at most ``max_events``): the form every user of the
    spread takes. Which events are read depends on the control and ``seed``
    alone, not on the other controls or on the unmixed values: each control
    has a fixed random order of its events and the first ``max_events``
    bright ones in that order are taken, so that repeated calls with a
    changing ``unmix`` read the same events as far as they stay bright. Rows of fluorophores without a control
    of ``min_events`` such events keep ``base`` (the first pass's matrix).
    With ``with_scatter`` the call is ``unmix(record, raw_fluorescence,
    scatter)``, the scatter of the same events.
    Returns the matrix (F x F), or None when no control could be fitted.
    """
    loader = loader or load_events
    spread = np.array(base, dtype=np.float64, copy=True)
    controls = snapshot['controls']
    fitted = 0
    for n, rec in enumerate(controls):
        progress(f'Spread on the unmixed controls: {rec["label"]} ({n + 1}/{len(controls)})')
        try:
            loaded = loader(snapshot['experiment_dir'], rec['path'], snapshot['base_gate'],
                            snapshot['layout'], snapshot['gating'])
            raw = np.asarray(loaded[0], dtype=np.float64)
            scatter = np.asarray(loaded[1], dtype=np.float64) if with_scatter else None
        except Exception as exc:
            logger.warning(f'Spread: control {rec["label"]} not loaded ({exc})')
            continue
        rng = np.random.default_rng([seed, int(rec['fluor_idx'])])
        if len(raw) > 4 * max_events:
            keep = np.sort(rng.choice(len(raw), 4 * max_events, replace=False))
            raw = raw[keep]
            scatter = None if scatter is None else scatter[keep]
        if len(raw) < min_events:
            continue
        priority = rng.random(len(raw))
        unmixed = unmix(rec, raw, scatter) if with_scatter else unmix(rec, raw)
        if unmixed is None:
            continue
        own = unmixed[:, rec['fluor_idx']]
        bright = np.flatnonzero(own > 0.02 * np.quantile(own, 0.99))
        if bright.size > max_events:
            bright = np.sort(bright[np.argsort(priority[bright])[:max_events]])
        if bright.size < min_events:
            continue
        row = variance_terms(own[bright], unmixed[bright], square=False)[0]
        row[rec['fluor_idx']] = 0.0
        spread[rec['fluor_idx']] = row
        fitted += 1
    return _align_spread(spread) if fitted else None


def _align_spread(slope: np.ndarray) -> np.ndarray:
    """Finite, non-negative, zero diagonal."""
    spread = np.maximum(np.where(np.isfinite(slope), slope, 0.0), 0.0)
    np.fill_diagonal(spread, 0.0)
    return spread


def _af_pcs(unstained_raw: np.ndarray, n_pcs: int = 4) -> np.ndarray:
    """Top AF principal components of the negative, unit length."""
    centred = unstained_raw - unstained_raw.mean(axis=0)
    n_eff = max(1, min(n_pcs, centred.shape[0], centred.shape[1]))
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    pcs = vt[:n_eff]
    norms = np.linalg.norm(pcs, axis=1, keepdims=True)
    return pcs / np.where(norms < 1e-12, 1.0, norms)


def spread_is_current(entry: dict | None, fluor_names, fluor_spectra: np.ndarray) -> bool:
    """Whether a stored spread matches the current fluorophores within the spectral tolerance."""
    return bool(entry) and spectra_unchanged(entry['fluor_names'], entry['fluor_spectra'],
                                             fluor_names, fluor_spectra)


# ---------------------------------------------------------------------------
# Controls and events
# ---------------------------------------------------------------------------

def raw_layout(controller) -> dict:
    """Raw channel selectors for get_raw_events, remapped to the whitelisted order."""
    raw = controller.experiment.settings['raw']
    full = raw['event_channels_pnn']
    pnn = raw.get('whitelisted_pnn') or full
    fl_ids = [pnn.index(full[i]) for i in controller.filtered_raw_fluorescence_channel_ids]
    sc_ids = [pnn.index(full[i]) for i in raw['scatter_channel_ids']]
    return {
        'fl_ids': fl_ids, 'sc_ids': sc_ids, 'col_order': raw.get('whitelisted_pnn'),
        'detectors': [pnn[i] for i in fl_ids],
        'ceiling': float(raw.get('magnitude_ceiling') or 2 ** 18),
        'n_scatter': len(sc_ids),
    }


def control_records(controller, fluor_names: list, detectors: list) -> list:
    """Single-stain controls of the spectral model, one dict per fluorophore."""
    process = controller.experiment.process
    samples = controller.experiment.samples.get('all_samples', {})
    by_name = {v: k for k, v in samples.items()}
    profiles = process.get('profiles') or {}
    records = []
    for c in process.get('spectral_model', []):
        label = c.get('label')
        if not label or label == 'AF' or 'unstained' in label.lower() or label not in fluor_names:
            continue
        path = by_name.get(c.get('sample_name') or '')
        if path is None:
            continue
        try:
            peak = detectors.index(c.get('gate_channel'))
        except ValueError:
            peak = int(np.argmax(profiles[label]))
        records.append({
            'label': label, 'fluor_idx': fluor_names.index(label), 'path': path,
            'neg_path': by_name.get(c.get('universal_negative_name') or ''),
            'peak': peak, 'is_cell': str(c.get('particle_type', 'cells')).lower() == 'cells',
        })
    return records


def spread_snapshot(controller, fluor_names: list, fluor_spectra: np.ndarray, unstained_path: str) -> dict:
    """
    Everything compute_spread_entry needs, read on the main thread. The
    positives are the controls' events in the base gate; the negative is the
    control's universal negative ("Neg Unstained" gate) when it has one, else
    the unstained sample the AF profile is extracted from, without the events
    its AF contaminant screen removed. Each sample is gated with its own
    gates (its per-sample overrides and Time range).
    """
    from honeychrome.controller_components.af_contaminants import excluded_for_sample
    from honeychrome.controller_components.functions import resolve_base_gate
    from honeychrome.controller_components.per_sample_gating_functions import SampleGating

    base_gate, _ = resolve_base_gate(controller.raw_gating, controller.experiment.process.get('base_gate_priority_order', []))
    layout = raw_layout(controller)
    return {
        'experiment_dir': str(controller.experiment_dir),
        'gating': SampleGating.from_controller(controller, scope='raw'), 'layout': layout,
        'fluor_names': list(fluor_names), 'spectra': np.asarray(fluor_spectra, dtype=np.float64),
        'controls': control_records(controller, list(fluor_names), layout['detectors']),
        'unstained_path': unstained_path, 'base_gate': base_gate,
        'unstained_excluded': excluded_for_sample(controller.experiment_dir,
                                                  controller.experiment.process.get('af_profiles'), unstained_path),
    }


def load_events(experiment_dir, rel_path: str, gate_label: str | None, layout: dict, gating,
                excluded: np.ndarray | None = None) -> tuple:
    """(fluorescence, scatter) raw events of one sample inside gate_label (all events when None).
    rel_path is the sample's experiment key; gating a SampleGating or GatingStrategy; excluded the
    file-order indices of events to leave out (an AF contaminant screen's)."""
    from honeychrome.controller_components.af_contaminants import keep_mask
    from honeychrome.controller_components.functions import sample_from_fcs
    from honeychrome.controller_components.spectral_functions import get_raw_events

    sample = sample_from_fcs(str(Path(experiment_dir) / rel_path))
    keep = keep_mask(excluded, int(sample.event_count)) if excluded is not None else None
    fl, sc = get_raw_events(sample, layout['fl_ids'], gate_label=gate_label, gating_strategy=gating,
                            extra_channel_ids=layout['sc_ids'], col_order=layout['col_order'],
                            sample_key=rel_path, event_keep=keep)
    return np.asarray(fl, dtype=np.float64), np.asarray(sc, dtype=np.float64)


def _load_negative(loader, snapshot: dict, path: str | None):
    """Negative events of a control: its own sample first, then the unstained sample (without the
    events its AF contaminant screen removed)."""
    for source in (path, snapshot['unstained_path']):
        if source is None:
            continue
        excluded = snapshot.get('unstained_excluded') if source == snapshot['unstained_path'] else None
        extra = {} if excluded is None else {'excluded': excluded}
        for gate in (NEGATIVE_GATE, snapshot['base_gate']):
            try:
                fl, sc = loader(snapshot['experiment_dir'], source, gate, snapshot['layout'], snapshot['gating'],
                                **extra)
            except Exception as exc:
                logger.warning(f'Spread: {source} not loaded in gate "{gate}" ({exc})')
                continue
            if len(fl) > 0:
                return fl, sc
    return None


def compute_spread_entry(snapshot: dict, progress, loader=None, projection_sets: dict | None = None):
    """
    Spillover spread for every control in the snapshot (see the module
    docstring). progress(text) is called before each control. Returns the
    dict stored as experiment.process['af_spread'], or None when no control
    gave an estimate; with projection_sets, {id: such a dict} for the
    spectra of each set (an id is left out when no control gave an
    estimate).
    """
    loader = loader or load_events
    names, spectra, layout = snapshot['fluor_names'], snapshot['spectra'], snapshot['layout']
    n_fluors = len(names)
    slope = np.full((n_fluors, n_fluors), np.nan)
    set_slopes = {key: np.full((n_fluors, n_fluors), np.nan) for key in (projection_sets or {})}
    negatives = {}

    def negative(path):
        if path not in negatives:
            loaded = _load_negative(loader, snapshot, path)
            if loaded is None:
                negatives[path] = None
            else:
                fl, sc = loaded
                rng = np.random.default_rng(0)
                sub = fl if len(fl) <= _MAX_NEGATIVE_EVENTS else fl[
                    np.sort(rng.choice(len(fl), _MAX_NEGATIVE_EVENTS, replace=False))]
                negatives[path] = (fl, sc, _af_pcs(sub), np.percentile(sub, 99.5, axis=0))
        return negatives[path]

    controls = snapshot['controls']
    for n, rec in enumerate(controls):
        progress(f'Spread: {rec["label"]} ({n + 1}/{len(controls)})')
        try:
            pos_fl, pos_sc = loader(snapshot['experiment_dir'], rec['path'], snapshot['base_gate'],
                                    layout, snapshot['gating'])
        except Exception as exc:
            logger.warning(f'Spread: control {rec["label"]} not loaded ({exc})')
            continue
        neg = negative(rec['neg_path'])
        if neg is None:
            logger.warning(f'Spread: no negative events for {rec["label"]}')
            continue
        neg_fl, neg_sc, af_pcs, raw_thr = neg
        n_sc = layout['n_scatter']
        row = residual_model_spread_one(
            pos_fl, pos_sc[:, :n_sc], neg_fl, neg_sc[:, :n_sc], spectra, rec['fluor_idx'], rec['peak'],
            raw_thr[rec['peak']], af_pcs if rec['is_cell'] else None, rec['is_cell'], layout['ceiling'],
            projection_spectra=projection_sets)
        if row is not None:
            slope[rec['fluor_idx']] = row['slope']
            for key, values in (row.get('sets') or {}).items():
                set_slopes[key][rec['fluor_idx']] = values

    def entry(values, set_spectra):
        n_estimated = int(np.sum(np.isfinite(values).any(axis=1)))
        if n_estimated == 0:
            return None
        return {
            'fluor_names': list(names),
            'fluor_spectra': np.asarray(set_spectra, dtype=np.float64).tolist(),
            'spread': _align_spread(values).tolist(),
            'n_estimated': n_estimated,
            'estimator': SPREAD_ESTIMATOR,
        }

    if projection_sets is None:
        return entry(slope, spectra)
    out = {}
    for key, set_spectra in projection_sets.items():
        built = entry(set_slopes[key], set_spectra)
        if built is not None:
            out[key] = built
    return out


# ---------------------------------------------------------------------------
# Spread settled on the cell controls as the noise model unmixes them
# ---------------------------------------------------------------------------

def unstained_negatives_without_af(controller) -> list:
    """
    The unstained cell samples that the spectral model gives its cell
    controls as negatives and that no AF profile has been extracted from
    (sample keys, in the spectral model's order). Main thread.
    """
    from honeychrome.controller_components.af_auto_assign import reference_sources
    from honeychrome.controller_components.gls_unmix import unstained_cell_samples

    process, samples = controller.experiment.process, controller.experiment.samples
    all_samples = samples.get('all_samples') or {}
    by_name = {name: key for key, name in all_samples.items()}
    unstained = {str(p) for p, _name in unstained_cell_samples(samples)}
    sources = reference_sources(process.get('af_profiles') or {}, all_samples)
    out = []
    for control in process.get('spectral_model', []):
        if str(control.get('particle_type', 'cells')).lower() != 'cells':
            continue
        negative = by_name.get(control.get('universal_negative_name') or '')
        if negative in unstained and negative not in sources and negative not in out:
            out.append(negative)
    return out


def control_refit_job(controller) -> dict | None:
    """
    What settle_spread needs, read on the main thread. None when the
    experiment has no noise model or no first-pass spread for its current
    spectra.

    Each cell control is unmixed with one AF library, chosen in this order:
    the profiles extracted from the unstained cell sample the spectral model
    gives the control as its negative (AF_FROM_NEGATIVE); else the profiles
    of the only unstained sample the experiment has profiles from
    (AF_SINGLE); else those of the unstained sample whose forward and side
    scatter match the control's best (AF_BY_SCATTER, found by
    resolve_control_af off the main thread). ``to_extract`` lists the
    controls' unstained negatives that have no AF profiles yet. Bead
    controls need no AF library: they are unmixed as bead samples are.
    """
    from honeychrome.controller_components import af_posterior, unmix_method
    from honeychrome.controller_components.af_auto_assign import reference_sources
    from honeychrome.controller_components.gls_unmix import fluor_names_and_spectra
    from honeychrome.controller_components.particle_type import (
        is_bead_sample, scatter_ceilings, scatter_channel_pair,
    )
    from honeychrome.controller_components.sample_loader import resolve_af_for_profiles

    experiment = controller.experiment
    process, samples = experiment.process, experiment.samples
    names, spectra = fluor_names_and_spectra(controller)
    state = unmix_method.method_state(controller)
    entry = process.get('af_spread')
    if spectra is None or state is None or state.noise is None:
        return None
    spectra = np.asarray(spectra, dtype=np.float64)
    if not spread_is_current(entry, list(names), spectra):
        return None
    state = replace(state, settled_spread=None)
    unstained = (process.get('noise_model') or {}).get('unstained') or process.get('default_cell_unstained')
    snapshot = spread_snapshot(controller, list(names), spectra, unstained)

    all_samples = samples.get('all_samples') or {}
    beads = [p for p in all_samples if is_bead_sample(samples, p)]
    sources = reference_sources(process.get('af_profiles') or {}, all_samples, exclude=beads)
    libraries = {}
    for source, profile_names in sources.items():
        af = resolve_af_for_profiles(controller, profile_names)
        if af is not None and af.precomputed and af.precomputed.get('envelope') is not None:
            libraries[source] = af
    af_of, rule, to_match, to_extract = {}, {}, [], unstained_negatives_without_af(controller)
    for rec in snapshot['controls']:
        if not rec['is_cell']:
            continue
        negative = rec.get('neg_path')
        if negative in libraries:
            af_of[rec['path']], rule[rec['path']] = negative, AF_FROM_NEGATIVE
        elif len(sources) == 1 and libraries:
            af_of[rec['path']], rule[rec['path']] = next(iter(libraries)), AF_SINGLE
        elif libraries:
            to_match.append(rec['path'])

    raw = experiment.settings['raw']
    pair = scatter_channel_pair(raw, experiment.cytometry.get('raw_plots'))
    context = af_posterior.noise_context(controller)
    ssc_column = None
    if context is not None:
        context = replace(context, scratch={})
        pnn = raw.get('whitelisted_pnn') or raw['event_channels_pnn']
        scatter_names = [pnn[i] for i in snapshot['layout']['sc_ids']]
        if context.ssc_name in scatter_names:
            ssc_column = scatter_names.index(context.ssc_name)
    return {
        'snapshot': snapshot, 'state': state, 'context': context, 'ssc_column': ssc_column,
        'libraries': libraries, 'af_of': af_of, 'rule': rule, 'to_match': to_match, 'to_extract': to_extract,
        'pair': pair, 'ceilings': None if pair is None else scatter_ceilings(raw, pair),
        'base': np.asarray(entry['spread'], dtype=np.float64), 'frozen': {},
        'fingerprint': settled_fingerprint(process, list(names), spectra),
    }


def resolve_control_af(job: dict, progress) -> dict:
    """
    The job with the AF library of every control still to be matched by
    scatter (AF_BY_SCATTER): its single best unstained reference
    (af_auto_assign). Reads the samples' scatter; safe on a worker thread.
    Controls that match nothing are left without a library.
    """
    if not job['to_match'] or job['pair'] is None:
        return job
    from honeychrome.controller_components.af_auto_assign import suggest_af_profiles

    found = suggest_af_profiles(job['snapshot']['experiment_dir'], {source: [] for source in job['libraries']},
                                list(job['to_match']), job['pair'], job['ceilings'], progress=progress,
                                max_references=1)
    af_of, rule = dict(job['af_of']), dict(job['rule'])
    for path in job['to_match']:
        chosen = (found['details'].get(path) or {}).get('references') or []
        if chosen and chosen[0] in job['libraries']:
            af_of[path], rule[path] = chosen[0], AF_BY_SCATTER
    return {**job, 'af_of': af_of, 'rule': rule, 'to_match': []}


def control_unmix(job: dict, spread: np.ndarray, refit_priors: bool = True):
    """
    ``unmix(record, raw_fluorescence, scatter)`` for refit_spread: a
    control unmixed by the noise model as a sample is. A cell control has
    ``spread`` in its AF library's envelope and, when the experiment uses
    the noise-aware AF abundance, its posterior attached. The posterior is
    fitted under the envelope it is used with; with ``refit_priors`` off,
    the one fitted under the first-pass spread is kept. A bead control is
    unmixed without AF, with ``spread`` as the no-AF spread. None for a
    cell control without an AF library.
    """
    from honeychrome.controller_components import unmix_method

    state, context, column = job['state'], job['context'], job['ssc_column']
    bead_state = replace(state, spread_no_af=spread)

    def unmix(rec, raw_fl, scatter):
        if not rec['is_cell']:
            return np.asarray(unmix_method.unmix_fluorescence(raw_fl, bead_state, None, rec['path'],
                                                              method=unmix_method.M2PG)['unmixed'], dtype=np.float64)
        source = job['af_of'].get(rec['path'])
        if source is None:
            return None
        af = job['libraries'][source]
        used = replace(af, precomputed={**af.precomputed, 'envelope': {**af.precomputed['envelope'],
                                                                      'spread': spread}})
        if context is not None and refit_priors:
            used = context.attach(used, rec['path'])
        elif context is not None:
            if rec['path'] not in job['frozen']:
                job['frozen'][rec['path']] = context.posterior_for(af, rec['path'])
            used = replace(used, posterior=job['frozen'][rec['path']])
        log_ssc = None
        if used.posterior is not None and column is not None and scatter is not None and scatter.shape[1] > column:
            log_ssc = np.log(np.maximum(scatter[:, column], 1.0))
        return np.asarray(unmix_method.unmix_fluorescence(raw_fl, state, used, rec['path'], method=unmix_method.M2PG,
                                                          log_ssc=log_ssc)['unmixed'], dtype=np.float64)
    return unmix


def fitted_controls(job: dict) -> list:
    """The controls settle_spread fits: every bead control and the cell controls with an AF library."""
    return [rec for rec in job['snapshot']['controls'] if not rec['is_cell'] or rec['path'] in job['af_of']]


def settle_spread(job: dict, progress, max_rounds: int = MAX_ROUNDS, settled: float = SETTLED_CHANGE,
                  on_round=None, loader=None, refit_priors: bool = True,
                  half_step: str = HALF_STEP_REVERSING) -> dict | None:
    """
    The spread of the controls as the noise model unmixes them
    (refit_spread), fitted again with each result in use until the fitted
    rows change by less than ``settled`` at the median, at most
    ``max_rounds`` times. The first round unmixes with the first-pass matrix.
    Some controls' rows swing between two matrices from one round to the
    next and never come to rest; with ``half_step`` HALF_STEP_REVERSING a
    row that moves the opposite way to the round before (in more than half
    of its targets) goes only half of the way from then on, which brings
    such a row to the middle of its swing (HALF_STEP_ALWAYS: every row,
    every round; HALF_STEP_NEVER: none).
    The spread is used in the unmixing itself (each cell's AF choice and
    the prior against values below zero), so a matrix read from the unmixed
    values changes those values when it is put to use: the fit is repeated
    until what is read matches what was used. Worker-safe.

    Returns {'spread' (F x F, the last round), 'settled', 'rounds': [{'round',
    'rows', 'half_stepped', 'change_q50', 'change_q95', 'seconds'}], 'rule': {control: how
    its AF library was chosen}, 'af_of': {control: unstained sample}}, or
    None when no control could be fitted. ``on_round(entry, matrix)`` is
    called after every round.
    """
    job = resolve_control_af(job, progress)
    usable = fitted_controls(job)
    if not usable:
        return None
    snapshot = {**job['snapshot'], 'controls': usable}
    first = np.asarray(job['base'], dtype=np.float64)
    latest, rounds, done = first, [], False
    direction, slowed = None, set()
    for n in range(1, max_rounds + 1):
        started = time.perf_counter()
        fitted = refit_spread(snapshot, control_unmix(job, latest, refit_priors), latest,
                              lambda text, n=n: progress(f'{text}, round {n}'), loader=loader, with_scatter=True)
        if fitted is None:
            return None
        rows = np.flatnonzero((fitted != first).any(axis=1) | (latest != first).any(axis=1))
        both = (fitted > 0) & (latest > 0)
        moved = np.where(both, np.log(np.where(both, fitted, 1.0) / np.where(both, latest, 1.0)), np.nan)
        if half_step == HALF_STEP_ALWAYS:
            slowed.update(int(i) for i in rows)
        elif half_step == HALF_STEP_REVERSING and direction is not None:
            for i in rows:
                seen = np.isfinite(moved[i]) & np.isfinite(direction[i]) & (np.abs(moved[i]) > 0.002)
                if seen.sum() >= 5 and np.mean(np.sign(moved[i][seen]) != np.sign(direction[i][seen])) > 0.5:
                    slowed.add(int(i))
        if slowed:
            half = sorted(slowed)
            fitted[half] = 0.5 * (fitted[half] + latest[half])
        direction = moved
        held = latest[rows] > 0
        step = np.abs(fitted[rows] - latest[rows])[held] / latest[rows][held]
        entry = {'round': n, 'rows': int(rows.size), 'half_stepped': len(slowed),
                 'change_q50': float(np.median(step)) if step.size else 0.0,
                 'change_q95': float(np.quantile(step, 0.95)) if step.size else 0.0,
                 'seconds': round(time.perf_counter() - started, 1)}
        rounds.append(entry)
        latest = fitted
        if on_round is not None:
            on_round(entry, fitted)
        if step.size and entry['change_q50'] < settled:
            done = True
            break
    return {'spread': latest, 'settled': done, 'rounds': rounds, 'rule': dict(job['rule']),
            'af_of': dict(job['af_of'])}


def settled_fingerprint(process: dict, fluor_names, fluor_spectra) -> str | None:
    """
    What a settled spread depends on: the spectra, the noise fit, the
    first-pass spread, the AF abundance setting, the controls of the
    spectral model and the AF profiles they can be unmixed with. None
    without a noise fit or without a first-pass spread for the spectra.
    """
    from honeychrome.controller_components.af_posterior import af_abundance_mode
    from honeychrome.controller_components.unmix_method import digest

    noise = process.get('noise_model') or {}
    entry = process.get('af_spread')
    if not noise.get('fingerprint') or not spread_is_current(entry, list(fluor_names), fluor_spectra):
        return None
    controls = [[c.get('label'), c.get('sample_name'), c.get('universal_negative_name'), c.get('particle_type')]
                for c in process.get('spectral_model', [])]
    profiles = [[name, e.get('source_fcs'), np.asarray(e['spectra'], dtype=np.float64)]
                for name, e in sorted((process.get('af_profiles') or {}).items()) if e.get('spectra') is not None]
    return digest(SETTLED_VERSION, list(fluor_names), np.asarray(fluor_spectra, dtype=np.float64),
                  noise.get('fingerprint'), np.asarray(entry['spread'], dtype=np.float64),
                  af_abundance_mode(process), controls, profiles)


def store_settled_spread(process: dict, experiment_dir, result: dict, fingerprint: str) -> None:
    """Save settle_spread's matrix beside the noise model and describe it in the noise model's entry."""
    from honeychrome.controller_components.autospectral_functions import AF_SUBDIR

    path = Path(experiment_dir) / AF_SUBDIR / SETTLED_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, spread=np.asarray(result['spread'], dtype=np.float64), fingerprint=np.array(fingerprint))
    _settled_cache.clear()
    process['noise_model']['spread'] = {
        'file': SETTLED_FILE, 'fingerprint': fingerprint, 'settled': bool(result['settled']),
        'rounds': len(result['rounds']), 'controls': int(result['rounds'][-1]['rows']) if result['rounds'] else 0,
        'fitted': time.strftime('%Y-%m-%d %H:%M'),
    }


def load_settled_spread(process: dict, experiment_dir, fingerprint: str | None) -> np.ndarray | None:
    """The stored settled spread when it was fitted for ``fingerprint``, else None."""
    entry = (process.get('noise_model') or {}).get('spread')
    if not entry or fingerprint is None or entry.get('fingerprint') != fingerprint:
        return None
    from honeychrome.controller_components.autospectral_functions import AF_SUBDIR

    path = Path(experiment_dir) / AF_SUBDIR / entry.get('file', SETTLED_FILE)
    try:
        key = (str(path), path.stat().st_mtime_ns, fingerprint)
        if key not in _settled_cache:
            with np.load(path, allow_pickle=False) as data:
                if str(data['fingerprint']) != fingerprint:
                    return None
                _settled_cache.clear()
                _settled_cache[key] = np.asarray(data['spread'], dtype=np.float64)
        return _settled_cache[key]
    except Exception as exc:
        logger.warning('Spread: the settled spread could not be read (%s); the first-pass spread is used.', exc)
        return None
