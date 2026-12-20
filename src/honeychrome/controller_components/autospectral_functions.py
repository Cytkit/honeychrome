"""
autospectral_functions.py
--------------------------
AutoSpectral AF extraction for Honeychrome.

Public API
----------
get_af_spectra(unstained_raw, fluor_spectra, som_dim)
    Identifies AF spectral profiles from an unstained sample using SOM
    clustering (KMeans when the compiled SOM kernel is unavailable), with
    optional solver-validated refinement for poorly corrected cells.
    Returns an (n_af, n_channels) ndarray of L-inf-normalised AF spectra,
    with the population mean prepended as row 0.

get_som_codes(data, som_dim, dist)
    Batch SOM codebook via the compiled SOM kernel, falling back to KMeans.

assign_af_joint_l2(raw_data, fluor_spectra, af_spectra)
    Per-cell AF assignment by the joint covariance-weighted L2 fluorophore
    error x L2 residual error criterion.

apply_af_unmixing(raw_data, precomputed, af_spectra)
    Per-cell AF extraction and OLS unmixing for fluorescence channels only.
    When precomputed carries a negative envelope, cells are scored with the
    positivity-weighted fluorophore term and events with saturated detectors
    are re-fitted on the remaining detectors; otherwise the joint L2 score
    is used.

build_af_precomputed(fluor_spectra, af_spectra, envelope)
    precompute_af_matrices plus the joint covariance weights and, when given,
    the runtime negative envelope.

make_envelope_entry / refresh_envelope_entry / build_runtime_envelope
    Build, keep current and expand the negative envelope stored with an AF
    profile (the variance of the negative at the profile's mean AF, from a
    5,000-event unstained sample).

precompute_af_matrices(fluor_spectra, af_spectra)
    Precomputes projection matrices; call once after spectral process refresh
    and cache the result on the controller.

apply_af_transfer(raw_event_data, transfer_matrix, af_precomputed, af_spectra, settings)
    Assembles a full unmixed event array, overwriting fluorescence columns
    with AF-corrected OLS values.

rank_af_spectra(af_spectra) / af_index_lookup(af_profiles, profile_names)
    Experiment-wide AF Index numbering: every spectrum of every stored
    profile gets one index, ranked within its profile by spectral angle to
    the profile's mean spectrum.

save_af_profile_csv(af_spectra, channel_names, source_fcs_path, experiment_dir)
    Saves an AF profile as a CSV file in the experiment's AutoSpectral folder.
    Returns the profile name (str) used as the key in experiment.process['af_profiles'].

load_af_profile_csv(csv_path)
    Loads an AF profile from a CSV file previously saved by save_af_profile_csv.
    Returns (profile_name, spectra_ndarray, channel_names).
"""

import logging
import sys
from pathlib import Path

import numpy as np
from scipy.special import erfc


logger = logging.getLogger(__name__)

# Sub-folder inside the experiment directory where CSV files are stored
AF_SUBDIR = 'AutoSpectral'

# Negative-envelope (positivity-weighted) AF scoring
ENVELOPE_SATURATED_FRAC = 0.999   # detector counts as saturated at this x ceiling
ENVELOPE_SAMPLE_EVENTS = 5000     # unstained events stored per AF profile
NULL_VAR_BINS = 20                # quantile bins of the mean AF abundance
NULL_VAR_MIN_BIN_EVENTS = 20      # events a bin needs to count
NULL_VAR_FLOOR = 0.05             # constant term floored at this share of the overall variance
SPECTRA_TOLERANCE_DEG = 2.0       # spectra may move this far before a rebuild
_SCORE_EPS = 1e-12
_TIE_TOLERANCE = 1e-9
_VAR_FLOOR = 1e-24


# ---------------------------------------------------------------------------
# CSV save / load
# ---------------------------------------------------------------------------

def save_af_profile_csv(
    af_spectra: np.ndarray,
    channel_names: list,
    source_fcs_path: str,
    experiment_dir: Path,
) -> str:
    """
    Save an AF profile to CSV and return the profile name.

    The CSV file has:
      - Column headers: 'AF_index', then one column per detector
      - Rows: 0 = population mean, 1..n = cluster AF spectra

    File name: "<stem of source_fcs_path> AutoSpectral AF.csv"
    Location:  <experiment_dir>/AutoSpectral/

    Parameters
    ----------
    af_spectra : ndarray, shape (n_af, n_channels)
    channel_names : list[str]
        Detector names for the fluorescence channels, in column order.
    source_fcs_path : str
        Relative (or absolute) path of the FCS file used to extract the profile.
        Only the stem is used for naming.
    experiment_dir : Path
        Root experiment directory (contains the .kit file's sibling folder).

    Returns
    -------
    str
        Profile name, e.g. "Spleen_unstained AutoSpectral AF".
        This is the key used in experiment.process['af_profiles'].
    """
    import pandas as pd

    stem = Path(source_fcs_path).stem
    profile_name = f'{stem} AutoSpectral AF'

    out_dir = Path(experiment_dir) / AF_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f'{profile_name}.csv'

    n_af = af_spectra.shape[0]
    row_labels = ['mean'] + [str(i) for i in range(1, n_af)]

    df = pd.DataFrame(af_spectra, columns=channel_names)
    df.insert(0, 'AF_index', row_labels)
    df.to_csv(csv_path, index=False)

    logger.info(f'AutoSpectral: saved AF profile "{profile_name}" to {csv_path}')
    return profile_name


def load_af_profile_csv(csv_path: str | Path):
    """
    Load an AF profile from a CSV file.

    Parameters
    ----------
    csv_path : str or Path

    Returns
    -------
    tuple (profile_name, af_spectra, channel_names)
        profile_name : str — derived from the file stem
        af_spectra   : ndarray, shape (n_af, n_channels)
        channel_names: list[str]
    """
    import pandas as pd

    csv_path = Path(csv_path)
    profile_name = csv_path.stem  # e.g. "Spleen_unstained AutoSpectral AF"

    df = pd.read_csv(csv_path)
    channel_names = [c for c in df.columns if c != 'AF_index']
    af_spectra = df[channel_names].to_numpy(dtype=float)

    logger.info(
        f'AutoSpectral: loaded AF profile "{profile_name}" '
        f'({af_spectra.shape[0]} spectra, {af_spectra.shape[1]} channels) '
        f'from {csv_path}'
    )
    return profile_name, af_spectra, channel_names


# ---------------------------------------------------------------------------
# Precomputation (run once per spectral process / per-sample AF assignment)
# ---------------------------------------------------------------------------

def precompute_af_matrices(fluor_spectra: np.ndarray, af_spectra: np.ndarray) -> dict:
    """
    Precompute the matrices needed for per-cell AF unmixing.

    Parameters
    ----------
    fluor_spectra : ndarray, shape (n_fluors, n_channels)
        L-infinity-normalised fluorophore spectral profiles.
    af_spectra : ndarray, shape (n_af, n_channels)
        AF spectral profiles from get_af_spectra().

    Returns
    -------
    dict with keys:
        P           : (n_fluors, n_channels)  OLS unmixing matrix
        S_t         : (n_channels, n_fluors)
        v_library   : (n_fluors, n_af)  in-span projection of each AF variant
        r_library   : (n_channels, n_af)  out-of-span residual of each variant
        r_dots      : (n_af,)  squared norm of each r_library column. Not
                      floored for identifiability here; that floor depends on
                      the whole library, which may be several profiles
                      combined, so it is applied at scoring time.
    """
    P = np.linalg.solve(fluor_spectra @ fluor_spectra.T, fluor_spectra)
    S_t = fluor_spectra.T
    AF_t = af_spectra.T

    v_library = P @ AF_t
    r_library = AF_t - S_t @ v_library
    r_dots = np.einsum('ij,ij->j', r_library, r_library)
    r_dots = np.where(r_dots <= 0.0, 1e-10, r_dots)

    return {
        'P': P,
        'S_t': S_t,
        'v_library': v_library,
        'r_library': r_library,
        'r_dots': r_dots,
    }


def precompute_joint_cov_extras(precomputed: dict, af_spectra: np.ndarray) -> dict:
    """
    Covariance-based fluorophore error weights for joint-cov L2 scoring: the
    AF library's spectral covariance propagated into fluorophore space, with
    the square root of its diagonal as the per-fluorophore weight. Call once
    after precompute_af_matrices() (or after combining profiles, since the
    weights depend on the full library); cache alongside af_precomputed.
    """
    P = precomputed['P']   # (n_fluors, n_channels)
    n_channels = af_spectra.shape[1]
    af_cov = (np.cov(af_spectra, rowvar=False)
              if af_spectra.shape[0] > 1
              else np.zeros((n_channels, n_channels)))
    fluor_cov = P @ af_cov @ P.T
    af_error_weights = np.sqrt(np.abs(np.diag(fluor_cov)))
    if af_error_weights.max() < 1e-12:
        af_error_weights = np.ones(P.shape[0])
    return {'af_error_weights': af_error_weights}


def combine_af_precomputed(precomputed_list: list) -> dict:
    """
    Combine a list of per-profile precomputed dicts into one combined dict.

    Because all the column-wise arrays (v_library, r_library, r_dots) are
    independent across profiles, combination is simply np.hstack — no further
    matrix algebra is needed.  P and S_t are identical for all profiles (they
    depend only on fluor_spectra) so we take them from the first entry.
    af_error_weights depend on the combined library and must be recomputed
    with precompute_joint_cov_extras() afterwards.

    Parameters
    ----------
    precomputed_list : list of dict
        Each element is the output of precompute_af_matrices() for one profile.
        Must be non-empty.

    Returns
    -------
    dict — same structure as precompute_af_matrices() output, but with
    v_library, r_library, and r_dots spanning all profiles combined. When every
    profile carries a negative envelope, the combined envelope is
    combine_envelopes() of them; if any profile lacks one, the combined
    library is scored by joint L2.
    """
    if len(precomputed_list) == 1:
        return precomputed_list[0]

    combined = {
        'P':         precomputed_list[0]['P'],        # (n_fluors, n_channels) — shared
        'S_t':       precomputed_list[0]['S_t'],      # (n_channels, n_fluors) — shared
        'v_library': np.hstack([d['v_library'] for d in precomputed_list]),
        'r_library': np.hstack([d['r_library'] for d in precomputed_list]),
        'r_dots':    np.concatenate([d['r_dots'] for d in precomputed_list]),
    }
    merged = combine_envelopes([d.get('envelope') for d in precomputed_list],
                               [d['v_library'].shape[1] for d in precomputed_list])
    if merged is not None:
        combined['envelope'] = merged
    return combined


def combine_envelopes(envelopes: list, library_sizes: list) -> dict | None:
    """
    Envelope of a combined AF library whose profiles are stacked in the order
    given, library_sizes[i] spectra each: the row of each profile's mean AF
    spectrum in the combined library, with that profile's null variance in
    the same order, and the spread matrix the profiles share. None when the
    list is empty or any profile has no envelope.
    """
    if not envelopes or any(e is None for e in envelopes):
        return None
    if len(envelopes) == 1:
        return envelopes[0]
    merged = dict(envelopes[0])
    merged['null_var'] = np.concatenate([np.asarray(e['null_var'], dtype=np.float64) for e in envelopes])
    offsets = np.concatenate([[0], np.cumsum(library_sizes)[:-1]]).astype(np.intp)
    merged['mean_rows'] = np.concatenate(
        [_envelope_mean_rows(e) + offset for e, offset in zip(envelopes, offsets)])
    return merged


# ---------------------------------------------------------------------------
# Negative envelope: built at extraction, stored with the AF profile
# ---------------------------------------------------------------------------

def spectral_angles_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between corresponding rows of a and b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dots = np.einsum('ij,ij->i', a, b)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.degrees(np.arccos(np.clip(dots / np.maximum(norms, 1e-300), -1.0, 1.0)))


def spectra_unchanged(stored_names, stored_spectra, fluor_names, fluor_spectra,
                      tolerance_deg: float = SPECTRA_TOLERANCE_DEG) -> bool:
    """
    True when the fluorophores are the same, in the same order, and no
    spectrum has moved by more than tolerance_deg from the stored one.
    """
    if list(stored_names) != list(fluor_names):
        return False
    stored = np.asarray(stored_spectra, dtype=np.float64)
    current = np.asarray(fluor_spectra, dtype=np.float64)
    if stored.shape != current.shape:
        return False
    return bool(np.all(spectral_angles_deg(stored, current) <= tolerance_deg))


def _robust_var(x: np.ndarray) -> np.ndarray:
    """Squared normalised MAD per column."""
    median = np.median(x, axis=0)
    return (1.4826 * np.median(np.abs(x - median), axis=0)) ** 2


def mean_af_position(raw: np.ndarray, fluor_spectra: np.ndarray, af_spectra: np.ndarray) -> tuple:
    """
    (position, k0): each event's AF-free OLS unmix with the library's mean
    AF spectrum (row 0) removed, (n, n_fluors), and that spectrum's
    abundance, (n,), estimated as in the per-cell AF score.
    """
    precomputed = build_af_precomputed(fluor_spectra, af_spectra)
    _w, k_denom, _c = _joint_l2_library_terms(precomputed, af_spectra)
    raw = np.ascontiguousarray(raw, dtype=np.float64)
    k0 = np.maximum(raw @ precomputed['r_library'][:, 0] / k_denom[0], 0.0)
    position = raw @ precomputed['P'].T - k0[:, np.newaxis] * precomputed['v_library'][:, 0]
    return position, k0


def positivity_null_variance(unstained_raw: np.ndarray, fluor_spectra: np.ndarray,
                             af_spectra: np.ndarray) -> np.ndarray:
    """
    Variance of the negative at the profile's mean AF spectrum (row 0) as
    c0 + c1 k + c2 k^2 in the mean AF abundance k, from unstained events.

    The events' fluorophores with the mean AF removed (mean_af_position) are
    split into NULL_VAR_BINS quantile bins of k, and the quadratic is fitted
    to each bin's squared normalised MAD by non-negative least squares on
    the relative error, so the variance never falls with brighter AF. The
    linear part is photon noise of the AF, the quadratic part the AF spectra
    varying in shape more than the library resolves. With fewer than 4
    usable bins the variance is the overall MAD squared; c0 is floored at
    NULL_VAR_FLOOR times that. Returns (3, n_fluors): c0, c1, c2.
    """
    position, k0 = mean_af_position(unstained_raw, fluor_spectra, af_spectra)
    return fit_null_variance(position, k0)


def fit_null_variance(position: np.ndarray, k0: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
    """
    c0 + c1 k + c2 k^2 per fluorophore from unstained events' fluorophore
    values (position, (n, n_fluors)) and their AF abundance (k0, (n,)), as
    positivity_null_variance describes. ``extra`` (n, n_fluors), when given,
    is variance each event already carries from another source (the spillover
    spread at its own values). Each bin's null variance v is then the value at
    which position / sqrt(v + extra) has a robust SD of 1, as the positivity
    score computes z, so the two are not counted twice; the extra variance
    of a few events, however large, cannot drive v to zero for the others.
    Returns (3, n_fluors).
    """
    from scipy.optimize import nnls

    position = np.asarray(position, dtype=np.float64)
    k0 = np.asarray(k0, dtype=np.float64)
    extra = None if extra is None else np.asarray(extra, dtype=np.float64)
    overall = _robust_var(position) if extra is None else _null_given_extra(position, extra)
    n_fluors = position.shape[1]
    coef = np.zeros((3, n_fluors))
    coef[0] = overall
    n_bins = int(max(1, min(NULL_VAR_BINS, len(k0) // NULL_VAR_MIN_BIN_EVENTS)))
    if n_bins >= 4:
        edges = np.quantile(k0, np.linspace(0.0, 1.0, n_bins + 1))
        which = np.clip(np.searchsorted(edges, k0, side='right') - 1, 0, n_bins - 1)
        centres, variances = [], []
        for i in range(n_bins):
            sel = which == i
            if sel.sum() >= NULL_VAR_MIN_BIN_EVENTS:
                centres.append(k0[sel].mean())
                variances.append(_robust_var(position[sel]) if extra is None
                                 else _null_given_extra(position[sel], extra[sel]))
        if len(centres) >= 4:
            centres, variances = np.array(centres), np.array(variances)
            scale = np.array([1.0, max(centres.max(), 1e-12), max(centres.max(), 1e-12) ** 2])
            design = np.column_stack([np.ones_like(centres), centres, centres ** 2]) / scale
            for f in range(n_fluors):
                v = np.maximum(variances[:, f], _VAR_FLOOR)
                coef[:, f] = nnls(design / v[:, np.newaxis], np.ones_like(v))[0] / scale
    coef[0] = np.maximum(coef[0], NULL_VAR_FLOOR * overall)
    return coef


def _null_given_extra(position: np.ndarray, extra: np.ndarray, steps: int = 48) -> np.ndarray:
    """
    Per column, the variance v at which position / sqrt(v + extra) has a
    robust SD (normalised MAD about its median) of 1. The robust SD falls as
    v grows; at v = the column's own robust variance it is at most 1, so v is
    found by bisection on the log scale between that and a millionth of it.
    """
    upper = np.maximum(_robust_var(position), _VAR_FLOOR)
    lo = np.log(upper * 1e-6)
    hi = np.log(upper)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        z = position / np.sqrt(np.exp(mid)[None, :] + extra)
        wide = _robust_var(z) > 1.0
        lo = np.where(wide, mid, lo)
        hi = np.where(wide, hi, mid)
    return np.exp(0.5 * (lo + hi))


def _envelope_entry(sample: np.ndarray, fluor_names, fluor_spectra: np.ndarray,
                    af_spectra: np.ndarray, sample_file: str) -> dict:
    return {
        'null_var': positivity_null_variance(sample, fluor_spectra, af_spectra).tolist(),
        'fluor_names': list(fluor_names),
        'fluor_spectra': np.asarray(fluor_spectra, dtype=np.float64).tolist(),
        'unstained_file': sample_file,
    }


def make_envelope_entry(unstained_raw: np.ndarray, fluor_names, fluor_spectra: np.ndarray,
                        af_spectra: np.ndarray, sample_file: str = '', seed: int = 0) -> tuple:
    """
    Negative envelope for a newly extracted AF profile.

    Returns (entry, sample): entry is the JSON-ready dict stored as
    af_profiles[name]['envelope'] (the null variance, the fluorophore names
    and spectra it was built with, and the sidecar file name); sample is the
    ENVELOPE_SAMPLE_EVENTS-event float32 unstained subsample to save with
    save_envelope_sample(). The null variance is computed from that float32
    sample so a later rebuild reproduces it exactly.
    """
    raw = np.asarray(unstained_raw, dtype=np.float64)
    if len(raw) > ENVELOPE_SAMPLE_EVENTS:
        rng = np.random.default_rng(seed)
        raw = raw[np.sort(rng.choice(len(raw), ENVELOPE_SAMPLE_EVENTS, replace=False))]
    sample = raw.astype(np.float32)
    entry = _envelope_entry(sample.astype(np.float64), fluor_names, fluor_spectra, af_spectra, sample_file)
    return entry, sample


def envelope_sample_name(profile_name: str) -> str:
    """Sidecar file name for a profile's unstained subsample."""
    return f'{profile_name} unstained.npy'


def save_envelope_sample(sample: np.ndarray, experiment_dir, file_name: str) -> None:
    """Save the unstained subsample in the experiment's AutoSpectral folder."""
    out_dir = Path(experiment_dir) / AF_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / file_name, np.asarray(sample, dtype=np.float32))


def refresh_envelope_entry(entry: dict | None, fluor_names, fluor_spectra: np.ndarray,
                           af_spectra: np.ndarray, experiment_dir,
                           tolerance_deg: float = SPECTRA_TOLERANCE_DEG) -> tuple:
    """
    Keep a stored envelope current. Returns (entry, changed).

    The entry is kept as it is while the fluorophores are the same and no
    spectrum has moved more than tolerance_deg from the spectra it was built
    with. Otherwise the null variance is rebuilt from the stored unstained
    subsample (changed is True). An entry stored without a null variance (by
    an earlier version, which stored boundaries instead) gains it from the
    subsample, computed with the spectra the entry was built with (changed
    is True). If the subsample cannot be read, the old entry is kept when the
    fluorophores are unchanged and dropped (None) when they are not, which
    means joint L2 scoring.
    """
    if not entry:
        return None, False
    unchanged = spectra_unchanged(entry['fluor_names'], entry['fluor_spectra'], fluor_names,
                                  fluor_spectra, tolerance_deg)
    if unchanged and 'null_var' in entry:
        return entry, False
    path = Path(experiment_dir) / AF_SUBDIR / str(entry.get('unstained_file', ''))
    try:
        sample = np.load(path).astype(np.float64)
        if sample.shape[1] != np.asarray(af_spectra).shape[1]:
            raise ValueError('detector count differs from the AF profile')
    except (OSError, ValueError) as exc:
        logger.warning(f'refresh_envelope_entry: {path} not usable ({exc}).')
        if list(entry['fluor_names']) == list(fluor_names):
            return entry, False
        return None, False
    if unchanged:
        upgraded = dict(entry)
        upgraded['null_var'] = positivity_null_variance(
            sample, np.asarray(entry['fluor_spectra'], dtype=np.float64), af_spectra).tolist()
        return upgraded, True
    return _envelope_entry(sample, fluor_names, fluor_spectra, af_spectra,
                           entry.get('unstained_file', '')), True


def envelope_needs_source(entry: dict | None, fluor_names, fluor_spectra: np.ndarray, experiment_dir,
                          tolerance_deg: float = SPECTRA_TOLERANCE_DEG) -> bool:
    """
    True when a stored profile's negative envelope cannot be kept current
    from what is stored (see refresh_envelope_entry): there is none, or its
    unstained subsample cannot be found while the entry lacks a null variance
    or the fluorophores have changed beyond tolerance_deg. Such an envelope
    can only be built again from the profile's source sample.
    """
    envelope = (entry or {}).get('envelope')
    if not envelope:
        return True
    if 'null_var' in envelope and spectra_unchanged(envelope.get('fluor_names', []),
                                                    envelope.get('fluor_spectra', []),
                                                    fluor_names, fluor_spectra, tolerance_deg):
        return False
    sidecar = str(envelope.get('unstained_file') or '')
    return not (sidecar and (Path(experiment_dir) / AF_SUBDIR / sidecar).is_file())


def build_runtime_envelope(entry: dict, spread_entry: dict | None, fluor_names,
                           fluor_spectra: np.ndarray, ceiling: float) -> dict | None:
    """
    The envelope used in scoring: the stored null variance, as (1, 3,
    n_fluors), plus the spillover spread when spread_entry matches the
    current fluorophores within the spectral tolerance (otherwise None, and
    only the unstained variance applies). mean_rows holds the library row of
    the profile's mean AF spectrum (row 0, as get_af_spectra() returns it),
    where positivity is judged. None, meaning joint L2 scoring, for an entry
    without a null variance.
    """
    if 'null_var' not in entry:
        logger.warning('AF negative envelope has no null variance and its unstained sample could not be '
                       'read; the profile is scored by joint L2. Extracting the AF profile again stores it.')
        return None
    spread = None
    if spread_entry and spectra_unchanged(spread_entry['fluor_names'], spread_entry['fluor_spectra'],
                                          fluor_names, fluor_spectra):
        spread = np.asarray(spread_entry['spread'], dtype=np.float64)
    return {
        'null_var': np.asarray(entry['null_var'], dtype=np.float64)[np.newaxis],
        'spread': spread,
        'unstained_file': str(entry.get('unstained_file') or ''),
        'mean_rows': np.array([0], dtype=np.intp),
        'ceiling': float(ceiling),
        'saturated_frac': ENVELOPE_SATURATED_FRAC,
    }


def _envelope_mean_rows(envelope: dict) -> np.ndarray:
    """Library rows of the mean AF spectra in a runtime envelope; row 0 when it names none."""
    return np.asarray(envelope.get('mean_rows', [0]), dtype=np.intp)


def build_af_precomputed(fluor_spectra: np.ndarray, af_spectra: np.ndarray,
                         envelope: dict | None = None) -> dict:
    """
    precompute_af_matrices plus the joint covariance weights, with the
    runtime envelope attached when given. Without an envelope the library is
    scored by joint L2.
    """
    precomputed = precompute_af_matrices(fluor_spectra, af_spectra)
    precomputed.update(precompute_joint_cov_extras(precomputed, af_spectra))
    if envelope is not None:
        precomputed['envelope'] = envelope
    return precomputed


# ---------------------------------------------------------------------------
# Helper: assemble full unmixed event array
# ---------------------------------------------------------------------------

def rank_af_spectra(af_spectra: np.ndarray) -> np.ndarray:
    """
    Order of one AF profile's spectra by spectral angle to the profile's mean
    spectrum, closest first.

    The spectral angle between two spectra is arccos of their cosine
    similarity, so ranking by descending cosine similarity to the mean is
    ranking by ascending angle. Ties keep their stored order.

    Returns an int array of row indices into af_spectra.
    """
    spectra = np.asarray(af_spectra, dtype=np.float64)
    if spectra.ndim != 2 or spectra.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    norms = np.linalg.norm(spectra, axis=1)
    norms = np.where(norms < 1e-12, 1.0, norms)
    mean = spectra.mean(axis=0)
    mean_norm = max(float(np.linalg.norm(mean)), 1e-12)
    cosine = (spectra @ mean) / (norms * mean_norm)
    return np.argsort(-cosine, kind='stable')


def af_index_lookup(af_profiles: dict, profile_names) -> np.ndarray | None:
    """
    Experiment-wide AF Index for each row of a sample's combined AF library.

    Every spectrum of every stored profile gets one index, 1..N, where N is
    the total number of AF spectra in the experiment. Profiles are numbered
    in their stored order (af_profiles is insertion ordered), and within a
    profile the spectra are numbered by rank_af_spectra(), so index order
    follows spectral angle from that profile's mean.

    Parameters
    ----------
    af_profiles   : experiment.process['af_profiles']
    profile_names : the sample's assigned profile names, in the order their
                    spectra are stacked into its combined library. Names not
                    in af_profiles are skipped, as they are when the library
                    is built.

    Returns
    -------
    int64 ndarray, one experiment-wide index per combined-library row (so
    lookup[af_idx - 1] converts a per-sample af_idx), or None when none of
    the names is stored.
    """
    af_profiles = af_profiles or {}
    offsets = {}
    offset = 0
    for name, entry in af_profiles.items():
        spectra = np.asarray(entry.get('spectra') or [], dtype=np.float64)
        rank = np.empty(len(spectra), dtype=np.int64)
        rank[rank_af_spectra(spectra)] = np.arange(len(spectra))
        offsets[name] = offset + rank + 1
        offset += len(spectra)
    parts = [offsets[name] for name in (profile_names or []) if name in offsets]
    if not parts:
        return None
    return np.concatenate(parts)


def apply_af_transfer(raw_event_data, transfer_matrix, af_precomputed, af_spectra, settings,
                      filtered_fl_ids_raw=None, spillover=None, af_index_map=None, af_posterior=None,
                      pnn_raw=None, shape_bend=True):
    """
    Assemble a full unmixed event array with AF-corrected fluorescence columns.
    Scatter, time, and event_id columns come from the standard transfer_matrix path;
    the AF Abundance and AF Index columns, when present, hold af_scale and the
    AF Index. With af_index_map (from af_index_lookup) the AF Index column holds
    the experiment-wide index; otherwise it holds af_idx. The returned 'af_idx'
    is always the per-sample index into af_spectra.

    The AF unmixing (apply_af_unmixing) produces abundances in plain OLS fluorophore
    space. If a spillover matrix is provided, the fluorescence columns are compensated
    (unmix_method.compensation_matrix) so the result matches the compensated
    transfer_matrix path.

    With ``af_posterior`` (af_posterior.AFPosterior) the AF abundance is the
    noise-aware one; the prior mean then reads each event's SSC from the
    column of ``raw_event_data`` named in ``pnn_raw`` (default: the channel
    whitelist when set, else every raw channel, the order raw events are
    loaded in). ``shape_bend`` False leaves out the posterior's AF shape
    bend (see apply_af_unmixing).
    """
    from honeychrome.controller_components.functions import apply_transfer_matrix

    raw_settings = settings['raw']
    unmixed_settings = settings['unmixed']

    if filtered_fl_ids_raw is not None:
        fl_ids_raw = np.array(filtered_fl_ids_raw)
    else:
        fl_ids_raw = np.array(raw_settings['fluorescence_channel_ids'])
        
    fl_ids_unmixed = np.array(unmixed_settings['fluorescence_channel_ids'])

    unmixed = raw_event_data @ transfer_matrix

    raw_fl = raw_event_data[:, fl_ids_raw]
    log_ssc = None
    if af_posterior is not None:
        if pnn_raw is None:
            pnn_raw = raw_settings.get('whitelisted_pnn') or raw_settings['event_channels_pnn']
        log_ssc = af_posterior.log_ssc(raw_event_data, pnn_raw)
    result = apply_af_unmixing(raw_fl, af_precomputed, af_spectra, af_posterior=af_posterior, log_ssc=log_ssc,
                               shape_bend=shape_bend)
    af_unmixed_fl = result['unmixed']  # (n_cells, n_fluors) — plain OLS space

    if spillover is not None:
        from honeychrome.controller_components.unmix_method import compensation_matrix
        af_unmixed_fl = (compensation_matrix(spillover) @ af_unmixed_fl.T).T

    unmixed[:, fl_ids_unmixed] = af_unmixed_fl

    # Per-cell AF abundance and library index go in the AF channels when the
    # unmixed channel list has them (the transfer matrix leaves them at 0).
    from honeychrome.settings import af_abundance_channel, af_index_channel
    pnn_unmixed = unmixed_settings.get('event_channels_pnn') or []
    af_index = result['af_idx']
    if af_index_map is not None:
        af_index = np.asarray(af_index_map)[result['af_idx'] - 1]
    for label, values in ((af_abundance_channel, result['af_scale']),
                          (af_index_channel, af_index)):
        if label in pnn_unmixed and pnn_unmixed.index(label) < unmixed.shape[1]:
            unmixed[:, pnn_unmixed.index(label)] = values

    return {
        'unmixed': unmixed,
        'af_scale': result['af_scale'],   # (n_cells,)
        'af_idx':   result['af_idx'],     # (n_cells,)
    }


# ---------------------------------------------------------------------------
# Per-cell AF assignment and unmixing
# ---------------------------------------------------------------------------

def _joint_l2_library_terms(precomputed: dict, af_spectra: np.ndarray):
    """
    Per-variant constants for the joint L2 score, taken across the whole
    (possibly combined) AF library.

    Returns (w, k_denom, c_fluor):
        w       : (n_fluors,) covariance-derived fluorophore error weights
        k_denom : (n_af,) r_dots floored at 1% of the largest. An AF variant
                  lying almost inside the fluorophore span has a vanishing
                  out-of-span residual, so its abundance is not identifiable
                  and the raw ratio explodes; the floor caps that. Used for
                  the abundance estimate both inside the score and in the
                  reported abundance (apply_af_unmixing), as in the compiled
                  joint kernel.
        c_fluor : (n_af,) sum_f w_f * v_library[f, j]^2, the curvature of the
                  weighted squared fluorophore error.
    """
    w = precomputed.get('af_error_weights')
    if w is None:
        w = precompute_joint_cov_extras(precomputed, af_spectra)['af_error_weights']
    r_dots = precomputed['r_dots']
    k_denom = np.maximum(r_dots, 0.01 * max(float(r_dots.max()), 1e-10))
    c_fluor = w @ (precomputed['v_library'] ** 2)
    return w, k_denom, c_fluor


def _spread_variance(position: np.ndarray, envelope: dict) -> np.ndarray | None:
    """
    Spillover variance added to each fluorophore at the given positions,
    sum_a SS[a, f] * max(x_a, 0), (n, n_fluors); None without a spread matrix.
    """
    spread = envelope.get('spread')
    if spread is None or not np.any(spread):
        return None
    return np.maximum(position, 0.0) @ spread


def positivity_weight(position: np.ndarray, var: np.ndarray) -> np.ndarray:
    """
    1 - p per channel, where p = erf(max(x, 0) / sqrt(2 var)) is the share of
    the negative's distribution (normal, variance var) lying closer to zero
    than x. The weight is 1 at and below zero and falls smoothly as the
    channel turns positive (0.317, 0.046 and 0.0027 at 1, 2 and 3 SDs),
    never reaching exactly 0.
    """
    z = np.maximum(position, 0.0)
    z /= np.sqrt(np.maximum(var, _VAR_FLOOR))
    z *= 1.0 / np.sqrt(2.0)
    return erfc(z)


def _positivity_fluor_term(u, k, e_resid, v_library, w, envelope):
    """
    Fluorophore term of the positivity-weighted score for every candidate,
    (n, n_af).

    Positivity is judged once per event, at the library's mean AF spectrum
    (of combined profiles, the mean with the smallest residual term), where
    no candidate can move it: x = u - k_m v_m, with u the AF-free unmix. The
    negative there is taken as normal with variance c0 + c1 k_m + c2 k_m^2
    (that profile's null variance) plus sum_a SS[a, f] * max(x_a, 0), the
    spillover spread at the event's abundances. Each channel then counts
    with weight w_f (1 - p_f) (positivity_weight), and the term is

        sum_f w_f (1 - p_f) (u_f - k_j v_jf)^2 / sum_f w_f (1 - p_f) u_f^2

    so a negative channel rewards the candidate that brings it towards 0 and
    a positive one counts less the more clearly positive it is, without a
    boundary. As in the joint L2 term, the weighted error is a quadratic in
    k_j, so the term is two matrix products.
    """
    n = len(u)
    rows = np.arange(n)
    mean_rows = _envelope_mean_rows(envelope)
    null_var = np.asarray(envelope['null_var'], dtype=np.float64)        # (n_means, 3, n_fluors)
    if mean_rows.size > 1:
        pick = np.argmin(e_resid[:, mean_rows], axis=1)
        coef = null_var[pick]                                            # (n, 3, n_fluors)
        c0, c1, c2 = coef[:, 0], coef[:, 1], coef[:, 2]
    else:
        pick = np.zeros(n, dtype=np.intp)
        c0, c1, c2 = null_var[0]
    mean_j = mean_rows[pick]
    k_mean = k[rows, mean_j][:, np.newaxis]
    position = u - k_mean * v_library.T[mean_j]
    var = c0 + k_mean * (c1 + k_mean * c2)
    spread_var = _spread_variance(position, envelope)
    if spread_var is not None:
        var = var + spread_var
    weight = positivity_weight(position, var)
    weight *= w

    base = np.einsum('ij,ij->i', weight, u * u) + 1e-6
    e_fluor = (weight * u) @ v_library
    e_fluor *= -2.0 * k
    e_fluor += k * k * (weight @ (v_library * v_library))
    e_fluor += base[:, np.newaxis]
    np.maximum(e_fluor, 0.0, out=e_fluor)
    e_fluor /= base[:, np.newaxis]
    return e_fluor


def _first_within_tolerance(score: np.ndarray) -> np.ndarray:
    """
    Per row, the first column whose score is within _TIE_TOLERANCE of the
    row minimum. Candidates that tie (for example every variant with a zero
    abundance) therefore resolve to the lowest index whichever code path
    computed the score.
    """
    return np.argmax(score <= score.min(axis=1, keepdims=True) + _TIE_TOLERANCE, axis=1)


def fluorophores_identifiable(fluor_spectra: np.ndarray, keep: np.ndarray, min_ratio: float = 1e-6) -> bool:
    """Whether every fluorophore is still identifiable from the detectors in keep."""
    if keep.sum() < fluor_spectra.shape[0] + 2:
        return False
    sv = np.linalg.svd(fluor_spectra[:, keep], compute_uv=False)
    return bool(sv[-1] > min_ratio * sv[0])


def _refit_saturated(raw_data, precomputed, af_spectra, envelope, unmixed_out, af_scale_out, af_idx_out,
                     af_posterior=None, log_ssc=None):
    """
    Re-fit events with saturated detectors on the unsaturated detectors only.
    Events are grouped by their pattern of saturated detectors; a pattern
    that leaves a fluorophore unidentifiable keeps its first-pass result.
    A noise-aware posterior is applied with the noise of the unsaturated
    detectors.
    """
    saturated = raw_data >= envelope['saturated_frac'] * envelope['ceiling']
    rows_any = np.flatnonzero(saturated.any(axis=1))
    if rows_any.size == 0:
        return
    fluor_spectra = precomputed['S_t'].T
    patterns, inverse = np.unique(saturated[rows_any], axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    for p, pattern in enumerate(patterns):
        keep = ~pattern
        if not fluorophores_identifiable(fluor_spectra, keep):
            continue
        rows = rows_any[inverse == p]
        sub_fluor = np.ascontiguousarray(fluor_spectra[:, keep])
        sub_af = np.ascontiguousarray(af_spectra[:, keep])
        sub = build_af_precomputed(sub_fluor, sub_af, envelope)
        out = apply_af_unmixing(np.ascontiguousarray(raw_data[rows][:, keep]), sub, sub_af,
                                handle_saturation=False,
                                af_posterior=None if af_posterior is None else af_posterior.subset(keep),
                                log_ssc=None if log_ssc is None else log_ssc[rows])
        unmixed_out[rows] = out['unmixed']
        af_scale_out[rows] = out['af_scale']
        af_idx_out[rows] = out['af_idx']


def _assign_af_chunk(chunk, precomputed, w, k_denom, c_fluor, envelope=None):
    """
    Joint covariance-weighted L2 fluorophore x L2 residual AF scoring for one
    chunk of cells (port of AutoSpectral's assign.af.joint.cov.l2()). With an
    envelope the fluorophore term is the positivity-weighted term instead
    (see _positivity_fluor_term) and ties resolve to the first variant.

    For variant j with abundance k (clamped >= 0), both error terms are
    quadratics in k:
        e_fluor_j = base_e_fluor - 2k <w*u, v_j> + k^2 c_fluor_j
        e_resid_j = base_e_resid - 2k <resid, r_j> + k^2 |r_j|^2
    where u is the AF-free OLS unmix and resid the raw-space residual against
    its non-negative part. Each term is one matrix product across the chunk,
    so no (cells x fluors x variants) temporary is formed. The score is the
    product of the two proportional errors; the variant minimising it wins.

    Returns (best_j, numerator, unmixed):
        best_j    : (B,) 0-based variant index
        numerator : (B, n_af) chunk @ r_library
        unmixed   : (B, n_fluors) AF-free OLS unmix
    """
    P         = precomputed['P']
    S_t       = precomputed['S_t']
    v_library = precomputed['v_library']
    r_library = precomputed['r_library']
    r_dots    = precomputed['r_dots']

    unmixed = chunk @ P.T
    resid   = chunk - np.maximum(unmixed, 0.0) @ S_t.T

    base_e_resid = np.einsum('ij,ij->i', resid, resid) + 1e-6

    numerator = chunk @ r_library
    k  = np.maximum(numerator / k_denom, 0.0)
    k2 = k * k

    e_resid = resid @ r_library
    e_resid *= -2.0 * k
    e_resid += k2 * r_dots
    e_resid += base_e_resid[:, np.newaxis]
    np.maximum(e_resid, 0.0, out=e_resid)
    e_resid /= base_e_resid[:, np.newaxis]

    if envelope is not None:
        e_fluor = _positivity_fluor_term(unmixed, k, e_resid, v_library, w, envelope)
        score = np.log(e_fluor + _SCORE_EPS) + np.log(e_resid + _SCORE_EPS)
        return _first_within_tolerance(score), numerator, unmixed

    base_e_fluor = (unmixed * unmixed) @ w + 1e-6
    e_fluor = (unmixed * w) @ v_library
    e_fluor *= -2.0 * k
    e_fluor += k2 * c_fluor
    e_fluor += base_e_fluor[:, np.newaxis]
    np.maximum(e_fluor, 0.0, out=e_fluor)
    e_fluor /= base_e_fluor[:, np.newaxis]

    e_fluor *= e_resid
    best_j = np.argmin(e_fluor, axis=1)
    return best_j, numerator, unmixed


def assign_af_joint_l2(
    raw_data: np.ndarray,
    fluor_spectra: np.ndarray,
    af_spectra: np.ndarray,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """
    Assign each cell its best-fitting AF variant by the joint
    covariance-weighted L2 fluorophore x L2 residual criterion.

    Parameters
    ----------
    raw_data      : (n_cells, n_channels) raw fluorescence only
    fluor_spectra : (n_fluors, n_channels)
    af_spectra    : (n_af, n_channels)
    chunk_size    : cells per processing batch

    Returns
    -------
    ndarray (n_cells,) int64, 0-based row index into af_spectra.
    """
    precomputed = precompute_af_matrices(fluor_spectra, af_spectra)
    precomputed.update(precompute_joint_cov_extras(precomputed, af_spectra))
    w, k_denom, c_fluor = _joint_l2_library_terms(precomputed, af_spectra)

    n_cells = raw_data.shape[0]
    best = np.empty(n_cells, dtype=np.int64)
    for start in range(0, n_cells, chunk_size):
        end   = min(start + chunk_size, n_cells)
        chunk = np.ascontiguousarray(raw_data[start:end], dtype=np.float64)
        best[start:end] = _assign_af_chunk(chunk, precomputed, w, k_denom, c_fluor)[0]
    return best


def apply_af_unmixing(
    raw_data: np.ndarray,
    precomputed: dict,
    af_spectra: np.ndarray,
    chunk_size: int = 50_000,
    handle_saturation: bool = True,
    af_posterior=None,
    log_ssc: np.ndarray | None = None,
    shape_bend: bool = True,
) -> dict:
    """
    Per-cell AF extraction and OLS unmixing (fluorescence channels only).

    Each cell is assigned the AF variant minimising the joint
    covariance-weighted L2 fluorophore x L2 residual score (see
    _assign_af_chunk), then solved jointly with the fluorophores by
    Frisch-Waugh-Lovell, as in AutoSpectral's unmix.af.fwl(): the AF
    abundance is the projection of the cell onto the variant's out-of-span
    residual direction, and the fluorophore abundances are the AF-free OLS
    solution minus that abundance times the variant's in-span projection.
    As in the compiled joint kernel, the AF abundance is clamped at 0 and its
    denominator is floored (see _joint_l2_library_terms) so a variant lying
    almost inside the fluorophore span cannot receive an exploding abundance.
    Where neither applies this is identical to an OLS solve against
    [fluor_spectra; af_spectra[j]].

    When precomputed holds an 'envelope' (see build_af_precomputed), each
    channel of the fluorophore term is weighted by how likely it is to be
    negative (see _positivity_fluor_term), so a variant earns little for
    cancelling real dye signal and no channel switches on or off at a
    boundary, and events with a detector at the ceiling are re-fitted on the
    unsaturated detectors. The abundance estimate and the residual term are
    unchanged.

    With ``af_posterior`` (af_posterior.AFPosterior) the clamp is replaced by
    the noise-aware abundance: the unclamped estimate on the chosen variant
    weighed against the sample's prior by its noise (see af_posterior), so
    it is always positive and is pulled towards the typical AF of cells of
    the same SSC when the event's spectrum says little about its AF. The
    variant choice is unchanged. When the posterior carries an AF shape bend
    (af_shape_bend), the fluorophores of high-AF events are reported with
    their AF bent along the learnt shapes; the AF abundance and index are
    unchanged.

    Parameters
    ----------
    raw_data    : (n_cells, n_channels) raw fluorescence only
    precomputed : dict from precompute_af_matrices(), optionally extended
                  with precompute_joint_cov_extras() merged in (computed here
                  from af_spectra when absent)
    af_spectra  : (n_af, n_channels)
    chunk_size  : cells per processing batch
    handle_saturation : with an envelope, re-fit events that have saturated
                  detectors (False when called for such a re-fit)
    af_posterior : noise-aware posterior of the sample, None for the clamped
                  abundance
    log_ssc     : (n_cells,) log SSC of each event for the posterior's prior
                  mean; None gives every event the sample's median
    shape_bend  : apply the posterior's AF shape bend when it has one (False
                  when only the AF abundance and index are wanted)

    Returns
    -------
    dict with keys: unmixed (n_cells, n_fluors), af_scale (n_cells,),
                    af_idx (n_cells,) 1-based
    """
    v_library = precomputed['v_library']   # (n_fluors, n_af)
    w, k_denom, c_fluor = _joint_l2_library_terms(precomputed, af_spectra)
    envelope = precomputed.get('envelope')

    n_cells  = raw_data.shape[0]
    n_fluors = precomputed['P'].shape[0]
    v_library_t = np.ascontiguousarray(v_library.T)

    unmixed_out  = np.empty((n_cells, n_fluors), dtype=np.float64)
    af_scale_out = np.empty(n_cells,             dtype=np.float64)
    af_idx_out   = np.empty(n_cells,             dtype=np.int32)

    bend = getattr(af_posterior, 'bend', None) if shape_bend and af_posterior is not None else None
    if bend is not None:
        from honeychrome.controller_components.af_shape_bend import apply_bend

    for start in range(0, n_cells, chunk_size):
        end   = min(start + chunk_size, n_cells)
        chunk = np.ascontiguousarray(raw_data[start:end], dtype=np.float64)

        best_j, numerator, unmixed = _assign_af_chunk(
            chunk, precomputed, w, k_denom, c_fluor, envelope
        )

        if af_posterior is None:
            best_k = np.maximum(numerator[np.arange(end - start), best_j], 0.0) / k_denom[best_j]
        else:
            k_hat = numerator[np.arange(end - start), best_j] / k_denom[best_j]
            best_k = af_posterior.abundance(k_hat, unmixed, best_j, precomputed, af_spectra, k_denom,
                                            None if log_ssc is None else log_ssc[start:end])
        unmixed_out[start:end]  = unmixed - best_k[:, np.newaxis] * v_library_t[best_j]
        if bend is not None:
            unmixed_out[start:end] = apply_bend(chunk, unmixed_out[start:end], best_k, best_j, precomputed,
                                                af_spectra, af_posterior.noise, bend)
        af_scale_out[start:end] = best_k
        af_idx_out[start:end]   = best_j + 1

    if envelope is not None and handle_saturation:
        _refit_saturated(raw_data, precomputed, af_spectra, envelope,
                         unmixed_out, af_scale_out, af_idx_out, af_posterior, log_ssc)

    return {'unmixed': unmixed_out, 'af_scale': af_scale_out, 'af_idx': af_idx_out}


# ---------------------------------------------------------------------------
# Clustering engine: batch SOM with KMeans fallback
# ---------------------------------------------------------------------------

def _load_som_kernel():
    """
    Return the som_kernel_wrapper module from bundled_plugins/ when its
    compiled kernel is importable, else None.
    """
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        plugin_dir = Path(meipass) / 'honeychrome' / 'bundled_plugins'
    else:
        plugin_dir = Path(__file__).resolve().parent.parent / 'bundled_plugins'
    if not (plugin_dir / 'som_kernel_wrapper.py').exists():
        return None
    if str(plugin_dir) not in sys.path:
        sys.path.append(str(plugin_dir))
    try:
        import som_kernel_wrapper
    except Exception as e:
        logger.info(f'get_som_codes: SOM kernel wrapper could not be imported ({e}).')
        return None
    return som_kernel_wrapper if som_kernel_wrapper.SOM_KERNEL_AVAILABLE else None


def get_som_codes(
    data: np.ndarray,
    som_dim: int,
    dist: int = 2,
    rlen: int = 10,
    random_state: int = 42,
    n_threads: int = 0,
    unit_norm: bool = False,
):
    """
    Codebook of a som_dim x som_dim self-organising map trained on `data`.

    Mirrors AutoSpectral's get.som.codes(): a batch SOM on a square grid with
    Chebyshev neighbour distances, the neighbourhood radius annealing over
    `rlen` epochs from the 67th percentile of grid distances to a tenth of
    that, and the codebook initialised from a random sample of rows. Uses the
    compiled OpenMP kernel (bundled_plugins/som_kernel_wrapper.py) when it is
    available; otherwise falls back to KMeans (MiniBatchKMeans above 200,000
    rows) with som_dim**2 clusters. Under dist=4 the fallback clusters
    unit-length rows but returns each cluster's mean on the original scale,
    matching the SOM's cosine assignment with raw-value code updates.

    With unit_norm=True every row is scaled to unit L2 length before
    training (all-zero rows are dropped), as get.som.codes(unit.norm = TRUE)
    does. Under dist=4 this makes each code the mean of unit event vectors,
    so bright events do not dominate it. Cosine assignments are unchanged,
    and the returned codes are on the unit-normalised scale.

    Parameters
    ----------
    data         : (n, n_features)
    som_dim      : grid side length; the codebook has som_dim**2 rows
    dist         : 1 manhattan, 2 euclidean, 3 chebyshev, 4 cosine. The
                   KMeans fallback treats anything other than 4 as euclidean.
    rlen         : SOM training epochs
    random_state : seed for the initial codebook / KMeans
    n_threads    : OpenMP threads for the SOM kernel, 0 = all cores
    unit_norm    : scale rows to unit L2 length before training

    Returns
    -------
    (codes, engine) — codes (som_dim**2, n_features) float64; engine is
    'som' or 'kmeans'.
    """
    data = np.ascontiguousarray(data, dtype=np.float64)
    if unit_norm:
        norms = np.linalg.norm(data, axis=1)
        keep = norms > 0
        data = np.ascontiguousarray(data[keep] / norms[keep, np.newaxis])
    n_codes = int(som_dim) ** 2
    if data.shape[0] < n_codes:
        raise ValueError(
            f'Not enough events ({data.shape[0]}) to initialise a '
            f'{som_dim}x{som_dim} SOM ({n_codes} nodes).'
        )

    som = _load_som_kernel()
    if som is not None:
        grid = np.array([(i, j) for j in range(1, som_dim + 1) for i in range(1, som_dim + 1)],
                        dtype=np.float64)
        nhbrdist = np.abs(grid[:, np.newaxis, :] - grid[np.newaxis, :, :]).max(axis=2)
        radius_start = float(np.percentile(nhbrdist, 67))
        radii = np.linspace(radius_start, 0.1 * radius_start, rlen)
        rng = np.random.default_rng(random_state)
        init_codes = data[rng.choice(data.shape[0], n_codes, replace=False)]
        codes = som.train_som_batch(
            data, init_codes, nhbrdist, radii, dist=dist, n_threads=n_threads,
        )
        return codes, 'som'

    from sklearn.cluster import KMeans, MiniBatchKMeans

    if data.shape[0] > 200_000:
        km = MiniBatchKMeans(n_clusters=n_codes, random_state=random_state, n_init='auto')
    else:
        km = KMeans(n_clusters=n_codes, random_state=random_state, n_init='auto')

    if dist == 4:
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        labels = km.fit_predict(data / norms)
        codes = np.zeros((n_codes, data.shape[1]), dtype=np.float64)
        counts = np.bincount(labels, minlength=n_codes)
        np.add.at(codes, labels, data)
        filled = counts > 0
        codes[filled] /= counts[filled, np.newaxis]
        codes[~filled] = km.cluster_centers_[~filled]
        return codes, 'kmeans'

    km.fit(data)
    return km.cluster_centers_, 'kmeans'


# ---------------------------------------------------------------------------
# AF spectra identification (training step)
# ---------------------------------------------------------------------------

def _row_normalise(m: np.ndarray) -> np.ndarray:
    """Scale each row to unit L2 length (zero rows left as zero)."""
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return m / norms


def _cosine_similarity_matrix(a: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity for rows of a.
    Returns an (n, n) matrix in [-1, 1].
    """
    a_norm = _row_normalise(a)
    return a_norm @ a_norm.T


def _deduplicate_spectra(
    spectra: np.ndarray,
    cosine_threshold: float = 0.999,
) -> np.ndarray:
    """
    Greedy cosine-similarity deduplication.

    Iterates through rows in order, keeping a row only if its cosine
    similarity to every already-kept row is below cosine_threshold. Row 0 is
    always kept.

    Parameters
    ----------
    spectra : ndarray, shape (n, n_channels)
        L-inf-normalised spectra.
    cosine_threshold : float
        Rows at or above this similarity to any kept row are dropped.

    Returns
    -------
    ndarray, shape (m, n_channels), m <= n
    """
    if len(spectra) == 0:
        return spectra

    sim = _cosine_similarity_matrix(spectra)
    kept = []
    for i in range(len(spectra)):
        if all(sim[i, j] < cosine_threshold for j in kept):
            kept.append(i)
    return spectra[kept]


def _qc_af_spectra(
    af_spectra: np.ndarray,
    fluor_spectra: np.ndarray,
    cosine_threshold: float = 0.99,
) -> np.ndarray:
    """
    Remove any AF spectrum whose cosine similarity to any fluorophore
    spectrum exceeds cosine_threshold — these are likely contamination
    from single-stained controls in the unstained sample.

    Parameters
    ----------
    af_spectra : ndarray, shape (n_af, n_channels)
    fluor_spectra : ndarray, shape (n_fluors, n_channels)
    cosine_threshold : float

    Returns
    -------
    ndarray — filtered af_spectra (may be shorter than input)
    """
    if len(af_spectra) == 0:
        return af_spectra

    # sim[i, j] = cosine similarity of af_spectra[i] to fluor_spectra[j]
    sim = _row_normalise(af_spectra) @ _row_normalise(fluor_spectra).T
    contaminated = (sim > cosine_threshold).any(axis=1)
    n_removed = contaminated.sum()
    if n_removed:
        logger.warning(
            f'get_af_spectra: removed {n_removed} AF spectrum/spectra '
            f'with cosine similarity > {cosine_threshold} to a fluorophore '
            f'(likely control contamination in unstained sample).'
        )
    return af_spectra[~contaminated]


def get_af_spectra(
    unstained_raw: np.ndarray,
    fluor_spectra: np.ndarray,
    som_dim: int = 10,
    min_cells: int = 100,
    random_state: int = 42,
    deduplicate: bool = True,
    duplication_threshold: float = 0.999,
    refine: bool = True,
    problem_quantile: float = 0.99,
    k_neighbors: int = 15,
    refine_improvement_threshold: float = 0.005,
    refine_min_shift_n: int = 8,
    remove_contaminants: bool = True,
    contaminant_threshold: float = 0.99,
    refine_guard: dict | None = None,
) -> np.ndarray:
    """
    Identify AF spectral profiles from an unstained sample. Port of
    AutoSpectral's get.af.spectra().

    Events contaminated by single-stain controls are removed before this is
    called (af_contaminants.screen_unstained); refine_guard carries that
    screen's limits into the refinement stage.

    Stage 1 — Base spectra
    ----------------------
    The events are clustered in raw + OLS-unmixed space with a som_dim x som_dim SOM
    (KMeans fallback, see get_som_codes). Node codes are L-inf normalised,
    their mean is prepended as row 0, spectra resembling a fluorophore are
    removed, and near-duplicates are collapsed by cosine similarity.

    Stage 2 — Refine
    ----------------
    Every event is assigned an AF variant (assign_af_joint_l2) and unmixed.
    Cells whose post-correction fluorophore L2 norm is above problem_quantile
    are "problem cells". They are grouped by the pattern of their
    detector-space error (normalised by AF abundance) with a second SOM, and
    each group's cells seed a k_neighbors nearest-neighbour search across the
    whole population, so a candidate spectrum is built from a density-boosted
    set rather than from the sparse seeds alone. A candidate is appended only
    when, added to the library, the per-cell solver moves at least
    refine_min_shift_n of its seeds onto it and those cells' cosine
    similarity to their assigned spectrum improves: median gain at least
    refine_improvement_threshold and 25th-percentile gain above zero, paired
    per cell. With refine_guard, a candidate is rejected first when one of
    the guarded dyes takes more of it than its limit (af_contaminants.
    guard_rejects): contaminated cells fit the library poorly and would
    otherwise seed a contaminated spectrum.

    Parameters
    ----------
    unstained_raw : ndarray, shape (n_cells, n_channels)
        Raw fluorescence channel data from the unstained control.
    fluor_spectra : ndarray, shape (n_fluors, n_channels)
        L-infinity-normalised fluorophore spectra (from spectral model).
    som_dim : int
        SOM grid side length; up to som_dim**2 base spectra before QC and
        deduplication. Shrunk automatically below 500 events.
    min_cells : int
        Minimum events required.
    random_state : int
        Random seed for reproducibility.
    deduplicate : bool
        Whether to collapse near-identical base spectra.
    duplication_threshold : float
        Cosine similarity at or above which a spectrum counts as a duplicate
        of one already kept; also the novelty bar for refine candidates.
    refine : bool
        Whether to run the refinement stage.
    problem_quantile : float
        Quantile of post-correction fluorophore L2 norm defining problem
        cells; stepped down by 0.05 until at least 500 cells qualify.
    k_neighbors : int
        Nearest neighbours recruited per seed cell for each candidate.
    refine_improvement_threshold : float
        Minimum median paired cosine gain for a candidate to be accepted.
    refine_min_shift_n : int
        Minimum seed cells that must switch to a candidate before it is
        evaluated.
    remove_contaminants : bool
        Whether to drop AF spectra and refine candidates that resemble a
        fluorophore.
    contaminant_threshold : float
        Cosine similarity to a fluorophore at which a base spectrum (>) or a
        refine candidate (>=) is dropped.
    refine_guard : dict or None
        {fluorophore row: largest share} from af_contaminants; refine
        candidates exceeding a share are rejected.

    Returns
    -------
    ndarray, shape (n_af, n_channels)
        Row 0 is the population mean of the base spectra; subsequent rows
        are the retained base spectra followed by any accepted refine
        spectra.
    """
    unstained_raw = np.asarray(unstained_raw, dtype=np.float64)
    fluor_spectra = np.asarray(fluor_spectra, dtype=np.float64)
    n_channels = unstained_raw.shape[1]

    # -------------------------------------------------------------------------
    # Stage 1 — Base spectra
    # -------------------------------------------------------------------------

    n_cells = unstained_raw.shape[0]
    if n_cells < min_cells:
        raise ValueError(
            f'Insufficient cells in unstained sample: {n_cells} < {min_cells}. '
            f'Provide a larger unstained control.'
        )
    if n_cells < 500:
        som_dim = max(2, int(np.floor(np.sqrt(n_cells / 3))))

    # OLS unmix without AF — used as additional clustering features
    P = np.linalg.solve(fluor_spectra @ fluor_spectra.T, fluor_spectra)
    unmixed_no_af = unstained_raw @ P.T
    cluster_input = np.concatenate([unstained_raw, unmixed_no_af], axis=1)

    codes, engine = get_som_codes(cluster_input, som_dim, dist=2, random_state=random_state)
    logger.info(f'get_af_spectra: {som_dim}x{som_dim} codebook via {engine}')

    # L-infinity normalise; codes with no signal are dropped
    centres_spectral = codes[:, :n_channels]
    peak_vals = np.abs(centres_spectral).max(axis=1)
    usable = peak_vals > 1e-12
    af_candidates = centres_spectral[usable] / peak_vals[usable, np.newaxis]
    af_candidates = af_candidates[~np.isnan(af_candidates).any(axis=1)]

    # Prepend the population mean of all node spectra
    mean_af = af_candidates.mean(axis=0)
    mean_peak = np.abs(mean_af).max()
    if mean_peak > 1e-12:
        mean_af = mean_af / mean_peak
    af_spectra = np.vstack([mean_af[np.newaxis, :], af_candidates])

    # Contamination QC: remove any spectrum resembling a fluorophore
    if remove_contaminants:
        af_spectra = _qc_af_spectra(af_spectra, fluor_spectra, contaminant_threshold)
        if len(af_spectra) == 0:
            raise ValueError(
                'All AF candidate spectra were removed by contamination QC. '
                'Check whether the unstained sample contains single-stained events.'
            )

    if deduplicate:
        n_before = len(af_spectra)
        af_spectra = _deduplicate_spectra(af_spectra, duplication_threshold)
        logger.info(
            f'get_af_spectra: {len(af_spectra)} base spectra retained after '
            f'deduplication (dropped {n_before - len(af_spectra)})'
        )

    logger.info(f'get_af_spectra: {af_spectra.shape[0]} spectra after stage 1')

    # -------------------------------------------------------------------------
    # Stage 2 — Refine
    # -------------------------------------------------------------------------

    if refine:
        af_spectra = _refine_af_spectra(
            unstained_raw, fluor_spectra, af_spectra,
            problem_quantile=problem_quantile,
            k_neighbors=k_neighbors,
            improvement_threshold=refine_improvement_threshold,
            min_shift_n=refine_min_shift_n,
            duplication_threshold=duplication_threshold,
            remove_contaminants=remove_contaminants,
            contaminant_threshold=contaminant_threshold,
            random_state=random_state,
            guard=refine_guard,
        )

    logger.info(f'get_af_spectra: returning {af_spectra.shape[0]} AF spectra total')
    return af_spectra


def _refine_af_spectra(
    unstained_raw: np.ndarray,
    fluor_spectra: np.ndarray,
    af_spectra: np.ndarray,
    problem_quantile: float,
    k_neighbors: int,
    improvement_threshold: float,
    min_shift_n: int,
    duplication_threshold: float,
    remove_contaminants: bool,
    contaminant_threshold: float,
    random_state: int,
    guard: dict | None = None,
) -> np.ndarray:
    """
    Refinement stage of get_af_spectra(): discover AF spectra for cells the
    base library under-corrects, keeping only candidates the per-cell solver
    demonstrably prefers. Returns the (possibly extended) library.
    """
    from sklearn.neighbors import NearestNeighbors

    from honeychrome.controller_components.af_contaminants import guard_rejects

    # First-pass per-cell AF assignment and unmixing
    precomputed = precompute_af_matrices(fluor_spectra, af_spectra)
    precomputed.update(precompute_joint_cov_extras(precomputed, af_spectra))
    first_pass = apply_af_unmixing(unstained_raw, precomputed, af_spectra)

    unmixed_fluors = first_pass['unmixed']
    af_abundance   = first_pass['af_scale']
    af_assign      = first_pass['af_idx'].astype(np.int64) - 1

    # Detector-space error: raw minus fitted AF, i.e. residual plus the
    # fluorophore projection — all of it is error in an unstained sample.
    error = unstained_raw - af_abundance[:, np.newaxis] * af_spectra[af_assign]

    # Problem cells: still furthest from zero after correction. Step the
    # quantile down in 5% increments until at least 500 cells qualify.
    error_magnitude = np.sqrt(np.sum(unmixed_fluors ** 2, axis=1))
    pq = problem_quantile
    while True:
        threshold   = np.quantile(error_magnitude, pq)
        problem_idx = np.where(error_magnitude > threshold)[0]
        if len(problem_idx) >= 500:
            break
        pq -= 0.05
        if pq < 0.5:
            threshold   = np.quantile(error_magnitude, pq)
            problem_idx = np.where(error_magnitude > threshold)[0]
            break
    problem_n = len(problem_idx)

    logger.info(
        f'get_af_spectra refine: {problem_n} problem cells selected '
        f'(quantile = {pq:.2f}, threshold = {threshold:.2f})'
    )
    if problem_n <= 10:
        logger.info('get_af_spectra refine: insufficient problem cells - skipping.')
        return af_spectra

    # Group problem cells by their error pattern (spill ratios)
    af_abundance_problem = af_abundance[problem_idx].copy()
    af_abundance_problem[af_abundance_problem == 0] = 1e-6
    spill_ratios = error[problem_idx] / af_abundance_problem[:, np.newaxis]

    som_dim_error = min(10, max(2, int(np.floor(np.sqrt(problem_n / 3)))))
    codes_error, _engine = get_som_codes(
        spill_ratios, som_dim_error, dist=2, random_state=random_state,
    )
    sq_dist = (
        np.sum(spill_ratios ** 2, axis=1)[:, np.newaxis]
        - 2.0 * spill_ratios @ codes_error.T
        + np.sum(codes_error ** 2, axis=1)[np.newaxis, :]
    )
    error_assign = np.argmin(sq_dist, axis=1)
    _, first_seen = np.unique(error_assign, return_index=True)
    cluster_ids = error_assign[np.sort(first_seen)]

    # Density boost: each seed recruits its nearest neighbours (unit-length
    # spectra) from the whole population.
    pool_unit = _row_normalise(unstained_raw)
    k_eff = min(int(k_neighbors), len(pool_unit))
    nn_index = NearestNeighbors(n_neighbors=k_eff).fit(pool_unit).kneighbors(
        pool_unit[problem_idx], return_distance=False
    )

    accepted_n = 0
    for cl in cluster_ids:
        cl_sub_idx = np.where(error_assign == cl)[0]
        seed_idx   = problem_idx[cl_sub_idx]
        enriched_idx = np.unique(np.concatenate([seed_idx, nn_index[cl_sub_idx].ravel()]))

        candidate = pool_unit[enriched_idx].mean(axis=0)
        peak = np.abs(candidate).max()
        if peak <= 1e-12:
            continue
        candidate = candidate / peak
        candidate_unit = candidate / np.linalg.norm(candidate)

        # Cheap novelty and contamination filters before the solver check
        if np.max(_row_normalise(af_spectra) @ candidate_unit) >= duplication_threshold:
            continue
        if remove_contaminants and \
                np.max(_row_normalise(fluor_spectra) @ candidate_unit) >= contaminant_threshold:
            continue
        if guard and guard_rejects(candidate, af_spectra, guard, fluor_spectra):
            logger.info(f'get_af_spectra refine: group {cl} rejected by the contaminant guard')
            continue

        # Does the solver prefer this candidate for its own seeds?
        trial_spectra = np.vstack([af_spectra, candidate[np.newaxis, :]])
        candidate_row = trial_spectra.shape[0] - 1
        trial_assign = assign_af_joint_l2(unstained_raw[seed_idx], fluor_spectra, trial_spectra)
        shifted = np.where(trial_assign == candidate_row)[0]
        if len(shifted) < min_shift_n:
            continue

        # Paired before/after cosine similarity of each switching cell to its
        # assigned spectrum
        shifted_global  = seed_idx[shifted]
        raw_shifted     = unstained_raw[shifted_global]
        before_spectrum = af_spectra[af_assign[shifted_global]]
        raw_norm = np.linalg.norm(raw_shifted, axis=1)

        before_denom = raw_norm * np.linalg.norm(before_spectrum, axis=1)
        after_denom  = raw_norm * np.linalg.norm(candidate)
        with np.errstate(invalid='ignore', divide='ignore'):
            before_cos = np.where(
                before_denom > 0,
                np.einsum('ij,ij->i', raw_shifted, before_spectrum) / before_denom,
                np.nan,
            )
            after_cos = np.where(after_denom > 0, (raw_shifted @ candidate) / after_denom, np.nan)
        delta = after_cos - before_cos
        if not np.isfinite(delta).any():
            continue
        median_delta = float(np.nanmedian(delta))
        q25_delta    = float(np.nanquantile(delta, 0.25))

        # The typical switching cell must clear the margin, and the worse-off
        # quarter must still gain, so a few large gains cannot carry the rest.
        if median_delta < improvement_threshold or q25_delta <= 0:
            continue

        af_spectra = trial_spectra
        accepted_n += 1
        logger.info(
            f'get_af_spectra refine: group {cl} accepted - {len(shifted)}/{len(seed_idx)} '
            f'seed cells shifted (n={len(enriched_idx)} enriched), median cosine gain '
            f'{median_delta:.4f}.'
        )

    if accepted_n > 0:
        if remove_contaminants:
            af_spectra = _qc_af_spectra(af_spectra, fluor_spectra, contaminant_threshold)
        logger.info(
            f'get_af_spectra refine: {af_spectra.shape[0]} total AF spectra '
            f'after discovery and QC'
        )
    else:
        logger.info('get_af_spectra refine: no candidate spectra cleared validation - nothing appended.')

    return af_spectra
