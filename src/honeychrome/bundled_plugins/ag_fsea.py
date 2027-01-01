"""
ag_fsea.py — Flow Set Enrichment Analysis (FSEA) for the Automated Gating plugin
===============================================================================
Pure computation (no Qt). Asks whether the features of a curated immune
state (``ag_fsea_library``) shift together between two sample groups, in
the manner of GSEA (Subramanian et al. 2005) with sample-label permutation.

Features (``build_features``), from the gated per-sample summaries:

* positivity — log2 odds of a positivity population ("PD1+ (CD8 TEM)")
  within its parent: the fraction of the parent positive for the marker;
* subset — log2 odds of a phenotype population within its parent;
* abundance — log2 odds of a phenotype population within the anchor
  population (viable cells by default), so samples with different event
  totals or debris are compared on the same footing;
* marker — per-population marker medians (transformed units) of phenotype
  populations only; medians inside positivity gates repeat their parent
  and are not used.

Exact duplicates and exact mirrors (the two halves of a two-way split of
one parent) are collapsed to one feature (``collapse_redundant``).

Statistics, per comparison:

* each feature's moderated linear model (Smyth 2004, the same model as the
  Results page) gives the ranking statistic r = sign(logFC) · −log10 p with
  the ordinary p-value (no TREAT threshold), or the moderated t;
* a state's enrichment score ES is the weighted Kolmogorov–Smirnov running
  sum (exponent 1) over the features ranked by r, with DOWN members' r
  negated, so ES > 0 means the state is gained and ES < 0 lost;
* the null distribution comes from permuting the sample labels and
  refitting every feature (GSEA's phenotype permutation), which keeps the
  correlation between features; with redundant cytometry features a null
  made by drawing random feature sets is far too liberal. With groups only,
  permutations use
  group sums over all features at once (identical to ``lm_fit`` +
  ``e_bayes``); with pairing or covariates, residuals of the model without
  the group terms are permuted (Freedman & Lane 1983), within pairs when
  pairing is set, and every feature is refitted with ``lm_fit``;
* with the individual as a random effect (several samples per mouse or
  donor, each individual in one group; ``pairing_mode``), every feature is
  fitted by generalised least squares with the correlation between an
  individual's samples (limma's duplicateCorrelation, estimated once from
  the observed labels), and the null moves the group labels individual by
  individual, so an individual's samples keep one label. Few individuals
  give few distinct labellings: all of them are used when there are no
  more than the permutations asked for, and a comparison with fewer than
  ``min_relabelings`` is not tested (the smallest p-value is about one
  over their number);
* NES = ES / mean of the null ES of the same sign; p from the same-sign
  null, (1 + exceedances) / (1 + permutations) so it is never zero
  (Phipson & Smyth 2010); BH FDR over the testable states of a
  comparison; FWER as the
  fraction of permutations whose largest same-sign null NES reaches the NES
  (GSEA's estimate; liberal in the 15-sample IMMPROVE calibration, 10% of
  null labellings below 0.05, so FDR is the figure to read);
* only the samples of the two groups compared exchange labels; the other
  groups of a reference-mode design keep theirs (they share the model's
  residual variance but are not part of the comparison);
* the ES depends only on where members rank, so with large differences
  between groups it saturates: it cannot exceed 1, and shuffled labellings
  reproduce much of the real ranking. Two statistics that use effect sizes
  are reported beside it, each with BH FDR over the states of a
  comparison:
  - self-contained ("did the state change?"): the mean signed moderated t
    of the members, with its p-value from the same label permutations;
  - competitive ("did it change more than the other features?"): CAMERA
    (Wu & Smyth 2012), the members' signed z-scores against all other
    features', with the variance inflated by the members' mean correlation
    (VIF = 1 + (m − 1) ρ̄), on min(residual df, features − 2) degrees of
    freedom.

With a numeric variable (age, time; ``trend_enrichment``) the features are
ranked by the signed slope of the trend model of the Results page and the
same statistics are made from it; a further self-contained statistic, the
mean normal score of the members' curve-test p-values, finds states that
change in any direction (a rise and fall included). The null permutes the
residuals of the model without the variable within exchangeable units
(within groups, within donors sampled several times, or whole pairs that
share the value). ``pattern_overrepresentation`` asks which states'
populations gather in a shape pattern of the trend results (hypergeometric
test).

A comparison is tested only with at least ``MIN_TOTAL_SAMPLES`` samples in
its two groups and ``MIN_GROUP_SAMPLES`` in each (``enforce_min_samples``
exists for validation on smaller data, not for the UI).

v1 simplifications: random permutations without enumeration; members tied
with non-members rank ahead of them; features not estimable under a
permutation take r = 0; CAMERA's ρ̄ is the mean pairwise correlation of the
members' signed residuals (pairs with at least 3 shared samples, so
features missing in some samples take part), clipped at 0, rather than
limma's estimate from orthogonal residual effects.

References
----------
Subramanian A et al. (2005) PNAS 102:15545–15550. doi:10.1073/pnas.0506580102
Smyth GK (2004) Stat Appl Genet Mol Biol 3:Article 3. doi:10.2202/1544-6115.1027
Freedman D, Lane D (1983) J Bus Econ Stat 1:292–298. doi:10.2307/1391660
Phipson B, Smyth GK (2010) Stat Appl Genet Mol Biol 9:Article 39.
    doi:10.2202/1544-6115.1585
Wu D, Smyth GK (2012) Nucleic Acids Res 40:e133. doi:10.1093/nar/gks461

The file name does not end in ``_tab.py``, so the plugin loader does not
treat it as a tab.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import special, stats

import ag_core
import ag_fsea_library as fl
import ag_results

log = ag_core.get_logger(__name__)

FORMAT_VERSION = 1
MIN_TOTAL_SAMPLES = 30
MIN_GROUP_SAMPLES = 10
MIN_SET_SIZE = 5
DEFAULT_N_PERM = 2000
MAX_N_PERM = 20000
DEFAULT_MIN_RELABELINGS = 100   # distinct individual-level labellings a comparison needs (p can reach 0.01)
DEFAULT_SEED = 42
PERM_CHUNK = 250
FEATURE_TYPES = ('positivity', 'subset', 'abundance', 'marker')
RANK_METRICS = ('signed_log10p', 'moderated_t')
# Features need this many observed samples in each group of a comparison.
MIN_OBSERVED_PER_GROUP = 3
_P_FLOOR_LOG10 = 300.0

__all__ = [
    'FORMAT_VERSION', 'MIN_TOTAL_SAMPLES', 'MIN_GROUP_SAMPLES', 'MIN_SET_SIZE',
    'DEFAULT_N_PERM', 'MAX_N_PERM', 'DEFAULT_SEED', 'FEATURE_TYPES', 'RANK_METRICS',
    'DEFAULT_MIN_RELABELINGS', 'individual_relabellings', 'enough_relabellings',
    'FseaBlocked', 'FseaCancelled',
    'default_anchor', 'anchor_choices', 'build_features', 'collapse_redundant',
    'comparison_plans', 'prepare', 'group_rank_stats', 'enrichment_scores', 'running_sum',
    'run_enrichment', 'result_to_jsonable', 'result_from_jsonable', 'result_tables',
    'state_curve', 'trend_enrichment', 'pattern_overrepresentation', 'run_trend_enrichment',
    'comparison_labels', 'trend_label',
]


class FseaBlocked(RuntimeError):
    """No comparison has enough samples (or nothing can be tested)."""


class FseaCancelled(RuntimeError):
    """The run was stopped by the caller."""


# ---------------------------------------------------------------------------
# Anchor
# ---------------------------------------------------------------------------

def anchor_choices(pop_info: dict) -> list[str]:
    """Phenotype populations that can serve as the abundance anchor, in
    hierarchy order, with 'root' (all gated events) first."""
    return ['root'] + [k for k, r in pop_info.items() if r['kind'] == 'phenotype']


def default_anchor(pop_info: dict, gate_defs: list[dict] | None = None) -> str:
    """The model's anchor population (ag_core.anchor_population: the one
    marked as anchor in the Gating Model Builder, else the viable population
    of the deepest gate using a viability dye channel, else the deepest
    singlets population, else the population labelled 'Cells') when it is a
    phenotype population, else 'root'."""
    key = ag_core.anchor_population(gate_defs) if gate_defs else None
    if key in pop_info and pop_info[key]['kind'] == 'phenotype':
        return key
    return 'root'


def _descendants(pop_info: dict, key: str) -> list[str]:
    children: dict[str, list[str]] = {}
    for k, r in pop_info.items():
        children.setdefault(r['parent_key'], []).append(k)
    out, stack = [], list(children.get(key, []))
    while stack:
        k = stack.pop()
        out.append(k)
        stack.extend(children.get(k, []))
    return out


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

META_COLUMNS = ('feature', 'type', 'pop_key', 'parent_key', 'label', 'marker', 'marker_source',
                'channel', 'depth')


def _feature_label(ftype: str, rec: dict, pop_info: dict, marker: str = '',
                   channel: str = '', anchor_label: str = '') -> str:
    parent = pop_info.get(rec.get('parent_key'), {}).get('label', 'root')
    if ftype == 'positivity':
        return f"{rec['label']} in {parent}"
    if ftype == 'subset':
        return f"{rec['label']} (% of {parent})"
    if ftype == 'abundance':
        return f"{rec['label']} (% of {anchor_label})"
    return f"{marker or channel} median in {rec['label']}"


def build_features(summaries: dict, samples: list[str], gate_defs: list[dict], *,
                   anchor_key: str = '', feature_types=FEATURE_TYPES,
                   use_stats_parent: bool = True, min_parent_events: int = 0,
                   min_marker_events: int = ag_results.DEFAULT_MIN_MARKER_EVENTS,
                   exclude_gating_markers: bool = True,
                   channel_antigens: dict | None = None,
                   pop_info: dict | None = None, populations=None) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Samples × features table and feature metadata.

    Returns (values, meta, notes). Feature ids are '<type>:<population
    key>' (marker features '<type>:<population key> | <channel>'); meta has
    META_COLUMNS. populations : keys the features are limited to.
    """
    from honeychrome.controller_components import differential_stats as ds

    info = pop_info if pop_info is not None else fl.population_info(gate_defs)
    types = set(feature_types)
    notes: list[str] = []
    frames: list[pd.DataFrame] = []
    metas: list[dict] = []

    counts, denom, dropped = ag_results.population_tables(summaries, samples, use_stats_parent,
                                                          min_parent_events)
    if dropped:
        notes.append(f"{len(dropped)} population(s) measurable or non-empty in fewer than "
                     f"{ag_results.MIN_MEASURED_SAMPLES} samples were left out.")
    for ftype, kind in (('positivity', 'positivity'), ('subset', 'phenotype')):
        if ftype not in types:
            continue
        keys = [k for k in counts.columns if info.get(k, {}).get('kind') == kind
                and info[k]['parent_key'] != 'root']
        if not keys:
            continue
        vals = ds.logit_proportions(counts[keys], denom[keys])
        vals.columns = [f"{ftype}:{k}" for k in keys]
        frames.append(vals)
        for k in keys:
            rec = info[k]
            metas.append({'feature': f"{ftype}:{k}", 'type': ftype, 'pop_key': k,
                          'parent_key': rec['parent_key'],
                          'label': _feature_label(ftype, rec, info),
                          'marker': rec['marker'] if ftype == 'positivity' else '',
                          'marker_source': 'gate' if ftype == 'positivity' else '',
                          'channel': rec['channel'], 'depth': rec['depth']})

    if 'abundance' in types:
        anchor = anchor_key or default_anchor(info, gate_defs)
        under = set(_descendants(info, anchor)) if anchor != 'root' else set(info)
        keys = [k for k, r in info.items() if r['kind'] == 'phenotype' and k in under
                and (populations is None or k in populations)]
        n_ev = {s: {row['key']: float(row['n_events'])
                    for row in (summaries.get(s) or {}).get('populations', [])} for s in samples}
        if anchor == 'root':
            anchor_n = pd.Series({s: float((summaries.get(s) or {}).get('n_total') or 0)
                                  for s in samples})
        else:
            anchor_n = pd.Series({s: n_ev[s].get(anchor, np.nan) for s in samples})
        anchor_n = anchor_n.where(anchor_n > 0)
        cnt = pd.DataFrame({k: {s: (n_ev[s].get(k, 0.0) if np.isfinite(anchor_n[s]) else np.nan)
                                for s in samples} for k in keys}, index=list(samples), dtype=float)
        sparse = set(ds.sparse_features(cnt, ag_results.MIN_NONZERO_SAMPLES))
        keys = [k for k in keys if k not in sparse]
        if keys:
            den = pd.DataFrame({k: anchor_n for k in keys}, index=list(samples), dtype=float)
            vals = ds.logit_proportions(cnt[keys], den)
            vals.columns = [f"abundance:{k}" for k in keys]
            frames.append(vals)
            anchor_label = info.get(anchor, {}).get('label', 'all events')
            for k in keys:
                rec = info[k]
                metas.append({'feature': f"abundance:{k}", 'type': 'abundance', 'pop_key': k,
                              'parent_key': rec['parent_key'],
                              'label': _feature_label('abundance', rec, info,
                                                      anchor_label=anchor_label),
                              'marker': '', 'marker_source': '', 'channel': '',
                              'depth': rec['depth']})
        if sparse:
            notes.append(f"{len(sparse)} population(s) with events in fewer than "
                         f"{ag_results.MIN_NONZERO_SAMPLES} samples were left out of the "
                         "abundance features.")

    if 'marker' in types:
        phen = {k for k, r in info.items() if r['kind'] == 'phenotype'}
        sub = {s: {'populations': (summaries.get(s) or {}).get('populations', []),
                   'markers': ag_results.select_markers(
                       (summaries.get(s) or {}).get('markers'), phen)}
               for s in samples}
        values, mmeta, _dropped = ag_results.marker_table(
            sub, samples, gate_defs, exclude_gating_markers=exclude_gating_markers,
            min_events=min_marker_events)
        if len(mmeta):
            resolved = fl.resolve_channel_markers(
                info, sorted(set(mmeta['cluster_id'])), sorted(set(mmeta['channel'])),
                channel_antigens)
            values = values[list(mmeta['feature'])]
            values.columns = [f"marker:{f}" for f in mmeta['feature']]
            frames.append(values)
            n_amb = 0
            for _i, m in mmeta.iterrows():
                rec = info.get(m['cluster_id'], {'label': m['cluster_id'], 'parent_key': '',
                                                  'depth': 0})
                marker, source = resolved.get((m['cluster_id'], m['channel']), ('', 'ambiguous'))
                n_amb += source == 'ambiguous'
                metas.append({'feature': f"marker:{m['feature']}", 'type': 'marker',
                              'pop_key': m['cluster_id'], 'parent_key': rec.get('parent_key', ''),
                              'label': _feature_label('marker', rec, info, marker=marker,
                                                      channel=m['channel']),
                              'marker': marker, 'marker_source': source, 'channel': m['channel'],
                              'depth': rec.get('depth', 0)})
            if n_amb:
                notes.append(f"{n_amb} marker feature(s) are on channels whose marker could not be "
                             "told from the gate names in that lineage; they are tested but match "
                             "no library row.")
    if not frames:
        return pd.DataFrame(index=list(samples)), pd.DataFrame(columns=list(META_COLUMNS)), notes
    values = pd.concat(frames, axis=1)
    meta = pd.DataFrame(metas, columns=list(META_COLUMNS))
    return values, meta, notes


def collapse_redundant(values: pd.DataFrame, meta: pd.DataFrame
                       ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Collapse exact duplicates and exact mirrors (x = −y in every sample,
    with the same missing samples), and drop constant features.

    Returns (values of the kept features, meta with 'kept' (the feature
    each one is represented by; '' when dropped as constant) and
    'orientation' (+1, or −1 for a mirror), hygiene table: feature, kind
    ('duplicate' | 'mirror' | 'constant'), of).
    """
    arr = values.to_numpy(dtype=float)
    seen: dict[bytes, int] = {}
    kept_cols, kept_of, orient, hygiene = [], {}, {}, []
    names = list(values.columns)
    sentinel = 1e300
    for j, name in enumerate(names):
        col = arr[:, j]
        fin = col[np.isfinite(col)]
        if fin.size == 0 or np.ptp(fin) <= 1e-12:
            kept_of[name], orient[name] = '', 1
            hygiene.append({'feature': name, 'kind': 'constant', 'of': ''})
            continue
        r = np.round(col, 9) + 0.0
        key = np.where(np.isfinite(r), r, sentinel).tobytes()
        neg = np.where(np.isfinite(r), -r + 0.0, sentinel).tobytes()
        if key in seen:
            first = names[seen[key]]
            kept_of[name], orient[name] = first, 1
            hygiene.append({'feature': name, 'kind': 'duplicate', 'of': first})
        elif neg in seen:
            first = names[seen[neg]]
            kept_of[name], orient[name] = first, -1
            hygiene.append({'feature': name, 'kind': 'mirror', 'of': first})
        else:
            seen[key] = j
            kept_cols.append(name)
            kept_of[name], orient[name] = name, 1
    meta = meta.copy()
    meta['kept'] = [kept_of.get(f, f) for f in meta['feature']]
    meta['orientation'] = [orient.get(f, 1) for f in meta['feature']]
    return (values[kept_cols], meta,
            pd.DataFrame(hygiene, columns=['feature', 'kind', 'of']))


# ---------------------------------------------------------------------------
# Comparisons and designs
# ---------------------------------------------------------------------------

def comparison_plans(samples: list[str], groups: dict, *, group_order=None,
                     contrast_mode: str = 'reference', reference: str = '',
                     pairing: dict | None = None, covariates: pd.DataFrame | None = None,
                     numeric_covariates=None, enforce_min_samples: bool = True,
                     pairing_mode: str = 'fixed'
                     ) -> tuple[list[dict], list[dict], list[str]]:
    """Designs to fit and the comparisons read from them, as the Results
    page builds them (``ag_results.run_statistics``). *pairing_mode* is
    ``differential_stats.resolve_pairing``'s: when the pairing resolves to
    a random effect, it is left out of the design and each plan's
    'block_vec' holds every sample's individual (None otherwise).

    Returns (plans, blocked, used samples). Each plan: samples, X, columns
    ({other group: design column}), group_codes (base 0, others 1…),
    comparisons [(base, other)], pairing_vec, reduced (X without the group
    columns), fast (no pairing and no covariates). blocked: [{'comparison',
    'reason'}] for comparisons with too few samples.
    """
    from honeychrome.controller_components import differential_stats as ds

    names = ag_results.qualifying_groups(samples, groups, list(group_order or []))
    if len(names) < 2:
        raise FseaBlocked(f"At least two groups need {ag_results.MIN_SAMPLES_PER_GROUP} or more "
                          "gated samples each.")
    if contrast_mode == 'reference' and reference not in names:
        reference = names[0]
    contrasts = ds.build_contrasts(names, contrast_mode, reference)
    used = [s for s in samples if (groups.get(s) or '') in names]
    blocked, plans = [], []
    cov_all = None
    if covariates is not None and len(covariates.columns):
        cov_all = ds.covariate_frame(covariates, used, list(covariates.columns),
                                     numeric=list(numeric_covariates or []), allow_missing=True)

    def _gate(base, other, gvec):
        n_b, n_o = gvec.count(base), gvec.count(other)
        if not enforce_min_samples:
            return None
        if n_b + n_o < MIN_TOTAL_SAMPLES or min(n_b, n_o) < MIN_GROUP_SAMPLES:
            return (f"{other} vs {base}: {n_o} + {n_b} samples; enrichment needs at least "
                    f"{MIN_TOTAL_SAMPLES} in the two groups and {MIN_GROUP_SAMPLES} in each.")
        return None

    pvec_all = [str((pairing or {}).get(s, '')) for s in used] if pairing else None
    random_effect = False
    if pvec_all is not None:
        _fixed, block_all, _mode = ds.resolve_pairing([groups[s] for s in used], pvec_all, pairing_mode)
        if block_all is not None:
            random_effect, pvec_all = True, None
    parts = ds.comparison_plan([groups[s] for s in used], contrasts, pvec_all, cov_all,
                               contrast_mode)
    if parts is not None:
        # Missing covariate values, or pairing that does not link the groups:
        # each comparison on its own samples, covariates and pairing.
        subsets = []
        for part in parts:
            b, o = part['contrast']
            if not part['tested']:
                blocked.append({'comparison': f"{o} vs {b}", 'reason': ' '.join(part['notes'])})
                continue
            subsets.append(([s for s, keep in zip(used, part['mask']) if keep], [(b, o)],
                            part['covariates'], part['paired']))
    elif contrast_mode == 'reference':
        subsets = [(used, contrasts, cov_all, True)]
    else:
        subsets = []
        for b, o in contrasts:
            sub = [s for s in used if groups[s] in (b, o)]
            subsets.append((sub, [(b, o)], None if cov_all is None else cov_all.loc[sub], True))
    for sub, comps, cov, use_pairing in subsets:
        gvec = [groups[s] for s in sub]
        ok = []
        for b, o in comps:
            reason = _gate(b, o, gvec)
            if reason:
                blocked.append({'comparison': f"{o} vs {b}", 'reason': reason})
            else:
                ok.append((b, o))
        if not ok:
            continue
        base = comps[0][0]
        pvec = ([str((pairing or {}).get(s, '')) for s in sub]
                if pairing and use_pairing and not random_effect else None)
        bvec = [str((pairing or {}).get(s, '')) for s in sub] if random_effect else None
        X, _cn, gcols = ds.build_design(gvec, base, pvec, cov)
        group_idx = sorted(gcols.values())
        reduced = np.delete(X, group_idx, axis=1)
        order = [base] + [g for g in dict.fromkeys(gvec) if g != base]
        code = {g: i for i, g in enumerate(order)}
        plans.append({'samples': sub, 'group_vec': gvec, 'X': X, 'columns': gcols,
                      'group_codes': np.array([code[g] for g in gvec]), 'groups': order,
                      'comparisons': ok, 'pairing_vec': pvec, 'block_vec': bvec, 'reduced': reduced,
                      'fast': pvec is None and cov is None and bvec is None})
    return plans, blocked, used


# ---------------------------------------------------------------------------
# Ranking statistics
# ---------------------------------------------------------------------------

def _prior_columns(s2: np.ndarray, d: np.ndarray):
    """``moderated_stats.fit_prior_variance`` for every column of s2/d."""
    from honeychrome.controller_components import moderated_stats as ms

    use = np.isfinite(s2) & (s2 > 0) & (d > 0)
    dd = np.where(use, d, 2.0)
    e = np.where(use, np.log(np.where(use, s2, 1.0)) - special.digamma(dd / 2.0)
                 + np.log(dd / 2.0), np.nan)
    n = use.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        e_mean = np.nanmean(np.where(use, e, np.nan), axis=0)
        e_var = np.nansum((e - e_mean) ** 2, axis=0) / np.maximum(n - 1, 1)
        tri = np.nanmean(np.where(use, special.polygamma(1, dd / 2.0), np.nan), axis=0)
        s2_mean = np.nanmean(np.where(use, s2, np.nan), axis=0)
    excess = e_var - tri
    d0 = np.full(s2.shape[1], np.inf)
    s0 = s2_mean.copy()
    fit = (n >= 2) & (excess > 0)
    if fit.any():
        d0[fit] = 2.0 * ms.trigamma_inverse(excess[fit])
        s0[fit] = np.exp(e_mean[fit] + special.digamma(d0[fit] / 2.0) - np.log(d0[fit] / 2.0))
    return d0, s0


def _signed_stat(b, t, df_total, metric: str):
    if metric == 'moderated_t':
        return t
    at = np.abs(t)
    with np.errstate(invalid='ignore'):
        lsf = np.where(np.isinf(df_total), stats.norm.logsf(at),
                       stats.t.logsf(at, np.where(np.isfinite(df_total), df_total, 1.0)))
    nl = -(np.log(2.0) + lsf) / np.log(10.0)
    return np.sign(b) * np.minimum(np.maximum(nl, 0.0), _P_FLOOR_LOG10)


def group_rank_stats(Y: np.ndarray, codes: np.ndarray, metric: str = 'signed_log10p') -> dict:
    """Moderated statistics of every feature for many labellings at once,
    for a design of an intercept and group indicators (base code 0).

    Y     : (features, samples), NaN where not measured.
    codes : (labellings, samples) integer group codes.

    Identical to ``lm_fit`` + ``e_bayes`` read out per group coefficient:
    a group with no observed samples has no coefficient, a feature without
    observed baseline samples is not estimable. Returns {group code ≥ 1:
    {'logFC', 't', 'df', 'r'}} with (labellings, features) arrays.
    """
    codes = np.atleast_2d(codes)
    obs = np.isfinite(Y)
    with np.errstate(invalid='ignore'):
        centre = np.where(obs.any(axis=1), np.nanmean(np.where(obs, Y, np.nan), axis=1), 0.0)
    Y0 = np.where(obs, Y - centre[:, None], 0.0)
    O = obs.astype(float)
    Y2 = Y0 * Y0
    K = int(codes.max()) + 1
    sums, ns, ss = [], [], []
    for k in range(K):
        A = (codes == k).T.astype(float)              # (samples, labellings)
        n_k, s_k, q_k = O @ A, Y0 @ A, Y2 @ A          # (features, labellings)
        sums.append(s_k)
        ns.append(n_k)
        with np.errstate(invalid='ignore', divide='ignore'):
            ss.append(np.where(n_k > 0, q_k - s_k * s_k / np.where(n_k > 0, n_k, 1.0), 0.0))
    n_obs = sum(ns)
    present = sum((n > 0).astype(float) for n in ns)
    est = ns[0] > 0
    d = np.where(est, n_obs - present, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        s2 = np.where(est & (d > 0), np.maximum(sum(ss), 0.0) / np.where(d > 0, d, 1.0), np.nan)
    d0, s0 = _prior_columns(s2, d)
    s2_obs = np.where(np.isfinite(s2), s2, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        post = np.where(np.isinf(d0)[None, :], s0[None, :], (d0 * s0 + d * s2_obs) / (d0 + d))
    post = np.where(est, post, np.nan)
    df_pooled = np.where(est, d, 0.0).sum(axis=0)
    df_total = np.where(df_pooled > 0, np.minimum(d0 + d, df_pooled), d0)
    df_total = np.where(est, df_total, np.nan)
    out = {}
    with np.errstate(invalid='ignore', divide='ignore'):
        m0 = sums[0] / np.where(ns[0] > 0, ns[0], 1.0)
        for k in range(1, K):
            ok = est & (ns[k] > 0)
            b = np.where(ok, sums[k] / np.where(ns[k] > 0, ns[k], 1.0) - m0, np.nan)
            u = np.sqrt(1.0 / np.where(ns[k] > 0, ns[k], np.nan) + 1.0 / np.where(est, ns[0], np.nan))
            t = b / (u * np.sqrt(post))
            out[k] = {'logFC': b.T, 't': t.T, 'df': df_total.T,
                      'r': _signed_stat(b, t, df_total, metric).T}
    return out


def _model_rank_stats(Y: np.ndarray, X: np.ndarray, cols: dict, metric: str,
                      block=None, rho: float = 0.0) -> dict:
    """``lm_fit`` + ``e_bayes`` for one design, or with *block* the
    generalised least squares fit with correlation *rho* between an
    individual's samples; {group: {'logFC','t','df','r'}} with (features,)
    arrays."""
    from honeychrome.controller_components import moderated_stats as ms

    fit = ms.e_bayes(ms.lm_fit(Y, X) if block is None else ms.gls_lm_fit(Y, X, block, rho))
    out = {}
    for g, c in cols.items():
        b = fit.coefficients[:, c]
        t = fit.t[:, c]
        out[g] = {'logFC': b, 't': t, 'df': fit.df_total,
                  'r': _signed_stat(b, t, fit.df_total, metric)}
    return out


def _within_block_permutation(rng, blocks: np.ndarray | None, n: int,
                              movable: np.ndarray | None = None) -> np.ndarray:
    """A permutation of range(n) that moves only the *movable* positions
    (all when None), within each block of *blocks* when given."""
    idx = np.arange(n)
    out = idx.copy()
    movable = np.ones(n, dtype=bool) if movable is None else np.asarray(movable, dtype=bool)
    parts = [movable] if blocks is None else [movable & (blocks == b) for b in np.unique(blocks)]
    for part in parts:
        members = idx[part]
        out[members] = rng.permutation(members)
    return out


def _distinct_arrangements(labels: list):
    """Every distinct ordering of the multiset *labels*, in a fixed order."""
    if len(labels) <= 1:
        yield tuple(labels)
        return
    for first in sorted(set(labels)):
        rest = list(labels)
        rest.remove(first)
        for tail in _distinct_arrangements(rest):
            yield (first,) + tail


def individual_relabellings(codes: np.ndarray, block, compared: np.ndarray, n_perm: int,
                            seed: int = DEFAULT_SEED) -> tuple[np.ndarray, int, bool]:
    """
    Relabellings that move group labels individual by individual.

    codes    : (samples,) group codes; block : each sample's individual;
    compared : (samples,) True for the two groups compared (only their
               individuals exchange labels).

    Returns (perms, total, exhaustive): perms are (relabellings, samples)
    index permutations whose ``codes[perm]`` is a relabelled code vector
    (only that vector is used); total counts the distinct relabellings,
    the observed one included; with total - 1 at most *n_perm* every
    other relabelling is listed once (exhaustive), otherwise *n_perm* are
    drawn with *seed*. Raises FseaBlocked when an individual's compared
    samples carry more than one group.
    """
    from math import factorial
    codes = np.asarray(codes)
    block = np.asarray([str(b) for b in block], dtype=object)
    idx = np.flatnonzero(compared)
    units = list(dict.fromkeys(block[idx]))
    unit_code = []
    for u in units:
        cs = set(codes[idx[block[idx] == u]].tolist())
        if len(cs) > 1:
            raise FseaBlocked(f"Individual {u!r} has samples in both compared groups, so labels cannot be "
                              "moved individual by individual. Use fixed pairing for this design.")
        unit_code.append(cs.pop())
    total = factorial(len(units))
    for c in set(unit_code):
        total //= factorial(unit_code.count(c))
    members = [idx[block[idx] == u] for u in units]
    by_code = {c: np.flatnonzero(codes == c) for c in set(unit_code)}

    def as_perm(new_codes) -> np.ndarray:
        perm = np.arange(codes.size)
        for rows, c in zip(members, new_codes):
            perm[rows] = by_code[c][0]
        return perm

    exhaustive = total - 1 <= n_perm
    if exhaustive:
        observed = tuple(unit_code)
        arrangements = [a for a in _distinct_arrangements(unit_code) if a != observed]
    else:
        rng = np.random.default_rng(int(seed))
        arrangements = [tuple(rng.permutation(unit_code)) for _ in range(int(n_perm))]
    perms = np.array([as_perm(a) for a in arrangements], dtype=int).reshape(len(arrangements), codes.size)
    return perms, int(total), bool(exhaustive)


# ---------------------------------------------------------------------------
# Enrichment scores
# ---------------------------------------------------------------------------

def enrichment_scores(R: np.ndarray, sets: list[tuple[np.ndarray, np.ndarray]],
                      R_sorted: np.ndarray | None = None) -> np.ndarray:
    """Weighted KS enrichment scores (exponent 1) of every set in every row.

    R    : (rows, features) ranking statistics.
    sets : [(feature indices, signs ±1)]; members' statistics are multiplied
           by their sign before ranking.
    Returns (rows, sets).
    """
    R = np.atleast_2d(R)
    nrow, G = R.shape
    Rs = np.sort(R, axis=1) if R_sorted is None else R_sorted
    all_idx = np.concatenate([s[0] for s in sets]) if sets else np.zeros(0, int)
    all_sgn = np.concatenate([s[1] for s in sets]) if sets else np.zeros(0)
    Xall = R[:, all_idx] * all_sgn
    greater = np.empty(Xall.shape)
    for i in range(nrow):
        greater[i] = G - np.searchsorted(Rs[i], Xall[i], side='right')
    out = np.zeros((nrow, len(sets)))
    start = 0
    for j, (idx, _sgn) in enumerate(sets):
        m = len(idx)
        X = Xall[:, start:start + m]
        member_greater = (R[:, idx][:, None, :] > X[:, :, None]).sum(axis=2)
        misses = greater[:, start:start + m] - member_greater
        start += m
        out[:, j] = _es_from_hits(X, misses, G, m)[0]
    return out


def _es_from_hits(X: np.ndarray, misses: np.ndarray, G: int, m: int):
    """ES from members' (signed) statistics and the number of non-members
    ranked above each. Returns (ES, order, peak index, Ph, miss fraction)."""
    order = np.argsort(-X, axis=1, kind='stable')
    Xs = np.take_along_axis(X, order, axis=1)
    Ms = np.take_along_axis(misses, order, axis=1)
    w = np.abs(Xs)
    NR = w.sum(axis=1, keepdims=True)
    w = np.where(NR > 0, w, 1.0)
    NR = np.where(NR > 0, NR, m)
    Ph = np.cumsum(w, axis=1) / NR
    Pprev = Ph - w / NR
    miss = Ms / max(G - m, 1)
    hi = Ph - miss
    lo = Pprev - miss
    top = np.maximum(hi.max(axis=1), 0.0)
    bottom = np.minimum(lo.min(axis=1), 0.0)
    es = np.where(top >= -bottom, top, bottom)
    peak = np.where(top >= -bottom, hi.argmax(axis=1), lo.argmin(axis=1))
    return es, order, peak, Ph, miss


def running_sum(r: np.ndarray, idx: np.ndarray, signs: np.ndarray) -> dict:
    """The running enrichment curve of one set over one ranking, for plots.

    Returns {'curve' (G + 1 values from 0), 'positions' (members' ranks,
    0 = top, in member order), 'ordered' (set-specific ranking statistics,
    descending), 'es', 'leading' (bool per member)}.
    """
    r = np.asarray(r, dtype=float)
    G, m = r.size, len(idx)
    x = r[idx] * signs
    rs = np.sort(r)
    greater = G - np.searchsorted(rs, x, side='right')
    member_greater = (r[idx][None, :] > x[:, None]).sum(axis=1)
    misses = (greater - member_greater)[None, :]
    es, order, peak, _Ph, _miss = _es_from_hits(x[None, :], misses, G, m)
    order, peak, es = order[0], int(peak[0]), float(es[0])
    pos = np.empty(m, dtype=int)
    pos[order] = misses[0][order] + np.arange(m)
    w = np.abs(x)
    NR = w.sum() if w.sum() > 0 else float(m)
    w = w if w.sum() > 0 else np.ones(m)
    inc = np.full(G, -1.0 / max(G - m, 1))
    inc[pos] = w / NR
    curve = np.concatenate([[0.0], np.cumsum(inc)])
    leading = np.zeros(m, dtype=bool)
    if es >= 0:
        leading[order[:peak + 1]] = True
    else:
        leading[order[peak:]] = True
    rest = np.delete(r, idx)
    ordered = np.sort(np.concatenate([rest, x]))[::-1]
    return {'curve': curve, 'positions': pos, 'ordered': ordered, 'es': es, 'leading': leading}


def _null_summary(es_obs: np.ndarray, null: np.ndarray):
    """NES, nominal p and FWER from the null ES (permutations × sets)."""
    S = es_obs.size
    nes = np.full(S, np.nan)
    p = np.full(S, np.nan)
    norm_null = np.full(null.shape, np.nan)
    for j in range(S):
        col = null[:, j]
        pos, neg = col[col >= 0], col[col < 0]
        mp = pos.mean() if pos.size else np.nan
        mn = -neg.mean() if neg.size else np.nan
        with np.errstate(invalid='ignore', divide='ignore'):
            norm_null[:, j] = np.where(col >= 0, col / mp, col / mn)
        if es_obs[j] >= 0:
            nes[j] = es_obs[j] / mp if mp and np.isfinite(mp) else np.nan
            p[j] = (1 + np.sum(pos >= es_obs[j])) / (1 + pos.size)
        else:
            nes[j] = es_obs[j] / mn if mn and np.isfinite(mn) else np.nan
            p[j] = (1 + np.sum(neg <= es_obs[j])) / (1 + neg.size)
    B = null.shape[0]
    with np.errstate(invalid='ignore'):
        max_pos = np.nanmax(np.where(norm_null >= 0, norm_null, -np.inf), axis=1)
        min_neg = np.nanmin(np.where(norm_null < 0, norm_null, np.inf), axis=1)
    fwer = np.full(S, np.nan)
    for j in range(S):
        if not np.isfinite(nes[j]):
            continue
        hits = np.sum(max_pos >= nes[j]) if nes[j] >= 0 else np.sum(min_neg <= nes[j])
        fwer[j] = (1 + hits) / (1 + B)
    return nes, p, fwer


def _set_mean_t(T: np.ndarray, sets: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Mean signed moderated t of every set in every row of *T*
    ((rows, features) or (features,)), over the members with a finite t.
    Returns (rows, sets)."""
    T = np.atleast_2d(np.asarray(T, dtype=float))
    out = np.full((T.shape[0], len(sets)), np.nan)
    for j, (idx, sgn) in enumerate(sets):
        v = T[:, idx] * sgn
        ok = np.isfinite(v)
        n = ok.sum(axis=1)
        out[:, j] = np.where(n > 0, np.where(ok, v, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)
    return out


def _zscore_t(t: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Normal deviates with the same tail probability as moderated t
    statistics on *df* degrees of freedom (infinite df: t itself)."""
    t = np.asarray(t, dtype=float)
    df = np.broadcast_to(np.asarray(df, dtype=float), t.shape)
    finite = np.isfinite(df)
    with np.errstate(invalid='ignore'):
        lsf = np.where(finite, stats.t.logsf(np.abs(t), np.where(finite, df, 1.0)),
                       stats.norm.logsf(np.abs(t)))
    return np.sign(t) * stats.norm.isf(np.exp(np.maximum(lsf, -700.0)))


def camera_scores(Y: np.ndarray, X: np.ndarray, t: np.ndarray, df: np.ndarray,
                  sets: list[tuple[np.ndarray, np.ndarray]], df_max: int | None = None) -> dict:
    """CAMERA competitive test (Wu & Smyth 2012) of every set.

    The members' signed z-scores (from their moderated t) are compared with
    those of all other features by a two-sample t statistic whose variance
    is inflated by VIF = 1 + (m − 1) ρ̄, where ρ̄ is the mean pairwise
    correlation of the members' residuals from the fit of *Y* on *X* (each
    member's residuals multiplied by its sign; pairs need 3 shared
    samples; clipped at 0). Correlated members are then not mistaken for
    independent evidence.

    Y : (features, samples), NaN where not measured; t, df : per feature.
    df_max : most degrees of freedom to allow, for samples that are not
    independent of each other.
    Returns {'t', 'cor', 'p'} per set; p two-sided on min(residual df,
    features − 2, df_max) degrees of freedom.
    """
    from honeychrome.controller_components import moderated_stats as ms

    n_sets = len(sets)
    out = {'t': np.full(n_sets, np.nan), 'cor': np.full(n_sets, np.nan),
           'p': np.full(n_sets, np.nan)}
    if not n_sets:
        return out
    fit = ms.lm_fit(Y, X)
    resid = Y - np.nan_to_num(fit.coefficients) @ X.T
    z = _zscore_t(t, df)
    G = z.size
    df_cam = max(min(X.shape[0] - int(np.linalg.matrix_rank(X)), G - 2), 1)
    if df_max is not None:
        df_cam = max(min(df_cam, int(df_max)), 1)
    for j, (idx, sgn) in enumerate(sets):
        m = len(idx)
        if m < 2 or G - m < 2:
            continue
        member = np.zeros(G, dtype=bool)
        member[idx] = True
        zs, rest = z[idx] * sgn, z[~member]
        corr = pd.DataFrame((resid[idx] * sgn[:, None]).T).corr(min_periods=3).to_numpy()
        off = corr[~np.eye(m, dtype=bool)]
        cor = max(float(np.nanmean(off)), 0.0) if np.isfinite(off).any() else 0.0
        vif = 1.0 + (m - 1) * cor
        delta = zs.mean() - rest.mean()
        var_pooled = ((m - 1) * zs.var(ddof=1) + (G - m - 1) * rest.var(ddof=1)) / (G - 2)
        stat = delta / np.sqrt(var_pooled * (vif / m + 1.0 / (G - m)))
        out['t'][j], out['cor'][j] = stat, cor
        out['p'][j] = 2.0 * stats.t.sf(abs(stat), df_cam)
    return out


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def prepare(summaries: dict, samples: list[str], gate_defs: list[dict],
            library: pd.DataFrame, *, anchor_key: str = '', feature_types=FEATURE_TYPES,
            marker_readout: str = 'positivity', use_stats_parent: bool = True,
            min_marker_events: int = ag_results.DEFAULT_MIN_MARKER_EVENTS,
            exclude_gating_markers: bool = True, channel_antigens: dict | None = None,
            cell_type_overrides: dict | None = None, min_set_size: int = MIN_SET_SIZE,
            min_parent_events: int = 0, populations=None, refine=None) -> dict:
    """Features, cell types and library matching, without any test.

    populations   : keys the features are limited to; None for all.
    refine(values, meta) : optional; returns the features to go on with,
                    before duplicates are collapsed.

    Returns {'anchor', 'values' (kept features), 'features' (metadata of
    every feature, with kept, orientation and cell_type), 'hygiene',
    'cell_types' (population → cell type mapping), 'matches', 'sets',
    'notes', 'pop_info'}.
    """
    info = fl.population_info(gate_defs)
    anchor = (anchor_key if (anchor_key in info or anchor_key == 'root')
              else default_anchor(info, gate_defs))
    values, meta, notes = build_features(
        summaries, samples, gate_defs, anchor_key=anchor, feature_types=feature_types,
        use_stats_parent=use_stats_parent, min_parent_events=min_parent_events,
        min_marker_events=min_marker_events, exclude_gating_markers=exclude_gating_markers,
        channel_antigens=channel_antigens, pop_info=info, populations=populations)
    if refine is not None:
        values, meta = refine(values, meta)
    kept_values, meta, hygiene = collapse_redundant(values, meta)
    pop_map = fl.map_populations(info, overrides=cell_type_overrides)
    meta['cell_type'] = [(pop_map.get(k) or {}).get('cell_type') or '' for k in meta['pop_key']]
    matches = fl.match_library(library, meta, pop_map, marker_readout)
    sets = fl.build_sets(matches, library, min_set_size)
    n_dup = int((hygiene['kind'] == 'duplicate').sum())
    n_mir = int((hygiene['kind'] == 'mirror').sum())
    if n_dup or n_mir:
        notes.append(f"{n_dup} exact duplicate and {n_mir} mirror feature(s) collapsed.")
    return {'anchor': anchor, 'values': kept_values, 'features': meta, 'hygiene': hygiene,
            'cell_types': pop_map, 'matches': matches, 'sets': sets, 'notes': notes,
            'pop_info': info}


def run_enrichment(summaries: dict, samples: list[str], groups: dict, gate_defs: list[dict],
                   library: pd.DataFrame, *, library_info: dict | None = None,
                   group_order=None, contrast_mode: str = 'reference', reference: str = '',
                   pairing: dict | None = None, covariates: pd.DataFrame | None = None,
                   numeric_covariates=None, anchor_key: str = '',
                   feature_types=FEATURE_TYPES, marker_readout: str = 'positivity',
                   rank_metric: str = 'signed_log10p', use_stats_parent: bool = True,
                   min_parent_events: int = 0,
                   min_marker_events: int = ag_results.DEFAULT_MIN_MARKER_EVENTS,
                   exclude_gating_markers: bool = True, channel_antigens: dict | None = None,
                   cell_type_overrides: dict | None = None, n_perm: int = DEFAULT_N_PERM,
                   seed: int = DEFAULT_SEED, min_set_size: int = MIN_SET_SIZE,
                   enforce_min_samples: bool = True, pairing_mode: str = 'auto',
                   min_relabelings: int = DEFAULT_MIN_RELABELINGS, progress=None,
                   stop_check=None) -> dict:
    """Flow Set Enrichment Analysis of gated results.

    groups, pairing, pairing_mode, covariates, numeric_covariates,
    contrast_mode and reference are as for ``ag_results.run_statistics``.
    With the individual as a random effect, a comparison whose individuals
    give fewer than *min_relabelings* distinct labellings is not tested. library is a
    ``ag_fsea_library.load_library`` table; library_info is stored with the
    result (path, sha256, version, messages).

    progress(fraction, message) and stop_check() (True to stop) are called
    between permutation chunks; stopping raises FseaCancelled.

    Raises FseaBlocked when no comparison has enough samples or no state is
    testable. Returns the result dict (see ``result_tables`` for its
    tables).
    """
    t_start = time.perf_counter()
    if rank_metric not in RANK_METRICS:
        raise ValueError(f"rank_metric must be one of {RANK_METRICS}")
    n_perm = int(min(max(int(n_perm), 100), MAX_N_PERM))

    def _progress(frac, msg):
        if progress is not None:
            progress(float(frac), msg)
        if stop_check is not None and stop_check():
            raise FseaCancelled("Enrichment stopped.")

    plans, blocked, used = comparison_plans(
        samples, groups, group_order=group_order, contrast_mode=contrast_mode,
        reference=reference, pairing=pairing, covariates=covariates,
        numeric_covariates=numeric_covariates, enforce_min_samples=enforce_min_samples,
        pairing_mode=pairing_mode)
    plans = enough_relabellings(plans, blocked, min_relabelings)
    if not plans:
        raise FseaBlocked("No comparison has enough samples for enrichment.\n"
                          + "\n".join(b['reason'] for b in blocked))

    _progress(0.0, "Building features …")
    prep = prepare(summaries, used, gate_defs, library, anchor_key=anchor_key,
                   feature_types=feature_types, marker_readout=marker_readout,
                   use_stats_parent=use_stats_parent, min_marker_events=min_marker_events,
                   exclude_gating_markers=exclude_gating_markers,
                   channel_antigens=channel_antigens, cell_type_overrides=cell_type_overrides,
                   min_set_size=min_set_size, min_parent_events=min_parent_events)
    if prep['values'].shape[1] < 3:
        raise FseaBlocked("Fewer than three features to rank.")
    kept_values, meta, hygiene = prep['values'], prep['features'], prep['hygiene']
    matches, sets, pop_map, notes = prep['matches'], prep['sets'], prep['cell_types'], prep['notes']
    anchor = prep['anchor']
    if not any(s['testable'] for s in sets):
        raise FseaBlocked(f"No immune state has {min_set_size} or more matched features.")
    states, members, ranks = enrich_sets(kept_values, meta, sets, plans, rank_metric=rank_metric,
                                         n_perm=n_perm, seed=seed, min_set_size=min_set_size,
                                         progress=_progress)
    if any(p.get('block_vec') is not None for p in plans):
        engine = 'individual relabelling (random individual effect)'
    elif all(p['fast'] for p in plans):
        engine = 'group-label permutation'
    else:
        engine = 'residual permutation (Freedman–Lane)'
    return {
        'format_version': FORMAT_VERSION,
        'settings': {'anchor': anchor, 'feature_types': list(feature_types),
                     'marker_readout': marker_readout, 'rank_metric': rank_metric,
                     'n_perm': n_perm, 'seed': int(seed), 'min_set_size': int(min_set_size),
                     'contrast_mode': contrast_mode, 'use_stats_parent': bool(use_stats_parent),
                     'min_marker_events': int(min_marker_events),
                     'min_parent_events': int(min_parent_events),
                     'exclude_gating_markers': bool(exclude_gating_markers),
                     'enforce_min_samples': bool(enforce_min_samples), 'engine': engine,
                     'pairing_mode': pairing_mode, 'min_relabelings': int(min_relabelings),
                     'block_correlation': {f"{o} vs {b}": p['block_correlation'] for p in plans
                                           if 'block_correlation' in p for b, o in p['comparisons']}},
        'library': dict(library_info or {}),
        'samples': list(used), 'group_vec': [groups[s] for s in used],
        'comparisons': [list(c) for p in plans for c in p['comparisons']],
        'blocked': blocked, 'notes': notes,
        'features': meta, 'hygiene': hygiene, 'matches': matches, 'states': states,
        'members': members, 'ranks': ranks,
        'sets': [{k: v for k, v in s.items()} for s in sets],
        'cell_types': {k: v for k, v in pop_map.items()},
        'seconds': round(time.perf_counter() - t_start, 2),
    }


def enough_relabellings(plans: list[dict], blocked: list[dict], min_relabelings: int) -> list[dict]:
    """The plans with only the comparisons that have at least
    *min_relabelings* distinct labellings; plans without a random
    individual effect are kept whole. Each comparison left out is added to
    *blocked* with the reason."""
    kept = []
    for plan in plans:
        block = plan.get('block_vec')
        if block is None:
            kept.append(plan)
            continue
        codes = plan['group_codes']
        ok = []
        for base, other in plan['comparisons']:
            compared = (codes == 0) | (codes == plan['groups'].index(other))
            _perms, total, _exhaustive = individual_relabellings(codes, block, compared, 0)
            if total < int(min_relabelings):
                n_of = {g: len({str(b) for b, c in zip(block, codes) if c == plan['groups'].index(g)})
                        for g in (other, base)}
                blocked.append({'comparison': f"{other} vs {base}",
                                'reason': f"{other} vs {base}: the samples come from only "
                                          f"{sum(n_of.values())} individuals ("
                                          + ", ".join(f"{g}: {n}" for g, n in n_of.items())
                                          + "), and the test shuffles individuals between the "
                                          f"groups, not samples. That gives {total} distinct "
                                          "labellings, so no p-value could be below about "
                                          f"{1 / max(total, 1):.2g}; enrichment needs at least "
                                          f"{int(min_relabelings)} (Least distinct labellings)."})
            else:
                ok.append((base, other))
        if ok:
            plan['comparisons'] = ok
            kept.append(plan)
    return kept


def index_sets(testable: list[dict], features, min_set_size: int) -> tuple[list, list[int]]:
    """Positions and signs of each set's members among *features*, and which
    sets keep at least *min_set_size* members."""
    col_of = {f: i for i, f in enumerate(features)}
    out = []
    for s in testable:
        pairs = [(col_of[f], sg) for f, sg in zip(s['features'], s['signs']) if f in col_of]
        out.append((np.array([p[0] for p in pairs], dtype=int),
                    np.array([p[1] for p in pairs], dtype=float)))
    return out, [i for i, (idx, _s) in enumerate(out) if len(idx) >= min_set_size]


def comparison_tables(comp: str, testable: list[dict], sets_idx: list, ok_sets: list[int],
                      features, observed: dict, camera: dict, label_of: dict, min_set_size: int,
                      null: np.ndarray | None = None, mean_t_null: np.ndarray | None = None
                      ) -> tuple[list[dict], list[dict], pd.DataFrame]:
    """State rows, member rows and the ranking of one comparison.

    sets_idx, ok_sets : from ``index_sets``; observed : {'logFC', 't', 'df',
    'r'} per feature; camera : ``camera_scores`` of the sets in ok_sets.
    null, mean_t_null : enrichment scores and mean signed t of those sets
    under relabelling (relabellings × sets). Without them the NES, p, FDR,
    FWER and self-contained columns are empty and the direction is that of
    the competitive test; a state whose running sum peaks on the other side
    then has no leading edge.
    """
    from honeychrome.controller_components import moderated_stats as ms

    sets_eval = [sets_idx[i] for i in ok_sets]
    n = len(sets_eval)
    r_obs = observed['r']
    es = enrichment_scores(r_obs[None, :], sets_eval)[0] if n else np.zeros(0)
    mean_t = _set_mean_t(observed['t'], sets_eval)[0]
    nes, p, fdr, fwer, p_self, fdr_self = (np.full(n, np.nan) for _i in range(6))
    if null is not None:
        nes, p, fwer = _null_summary(es, null)
        fdr = ms.bh_adjust(p)
        p_self = (1 + (np.abs(mean_t_null) >= np.abs(mean_t)).sum(axis=0)) / (1 + len(null))
        fdr_self = ms.bh_adjust(p_self)
    fdr_cam = ms.bh_adjust(camera['p'])
    state_rows, member_rows = [], []
    for j, j_set in enumerate(ok_sets):
        s = testable[j_set]
        idx, sg = sets_idx[j_set]
        rs = running_sum(r_obs, idx, sg)
        gained = es[j] >= 0 if null is not None else camera['t'][j] >= 0
        leading = np.asarray(rs['leading'], dtype=bool)
        if gained != (es[j] >= 0):
            leading = np.zeros(len(idx), dtype=bool)
        lead = [features[i] for i, flag in zip(idx, leading) if flag]
        state_rows.append({
            'comparison': comp, 'immune_state': s['name'], 'n_library': s['n_library'],
            'n_matched': s['n_matched'], 'n_tested': int(len(idx)),
            'ES': float(es[j]), 'NES': float(nes[j]), 'p': float(p[j]),
            'FDR': float(fdr[j]), 'FWER': float(fwer[j]),
            'mean_t': float(mean_t[j]), 'p_self': float(p_self[j]),
            'FDR_self': float(fdr_self[j]), 'camera_t': float(camera['t'][j]),
            'camera_cor': float(camera['cor'][j]), 'p_camera': float(camera['p'][j]),
            'FDR_camera': float(fdr_cam[j]), 'direction': 'gained' if gained else 'lost',
            'leading_edge': '; '.join(label_of.get(f, f) for f in lead),
            'n_leading': len(lead), 'note': s['note']})
        for i, sign, flag, pos in zip(idx, sg, leading, rs['positions']):
            f = features[i]
            member_rows.append({
                'comparison': comp, 'immune_state': s['name'], 'feature': f,
                'label': label_of.get(f, f), 'sign': int(sign),
                'logFC': float(observed['logFC'][i]), 't': float(observed['t'][i]),
                'r': float(r_obs[i]), 'rank': int(pos) + 1, 'leading_edge': bool(flag)})
    for j_set, s in enumerate(testable):
        if j_set not in ok_sets:
            n_measured = len(sets_idx[j_set][0])
            state_rows.append(_empty_state(comp, s, n_measured,
                                           f"not testable in this comparison: {n_measured} "
                                           f"features measured / {min_set_size}"))
    ranks = pd.DataFrame({'comparison': comp, 'feature': features, 'logFC': observed['logFC'],
                          't': observed['t'], 'df': observed['df'], 'r': r_obs})
    return state_rows, member_rows, ranks


def _empty_state(comp: str, s: dict, n_tested: int, note: str) -> dict:
    """The row of a state that could not be tested."""
    return {'comparison': comp, 'immune_state': s['name'], 'n_library': s['n_library'],
            'n_matched': s['n_matched'], 'n_tested': n_tested, 'ES': np.nan, 'NES': np.nan,
            'p': np.nan, 'FDR': np.nan, 'FWER': np.nan, 'direction': '', 'leading_edge': '',
            'n_leading': 0, 'note': note}


def untestable_rows(comp: str, sets: list[dict]) -> list[dict]:
    """Rows of *comp* for the states with too few matched features."""
    return [_empty_state(comp, s, 0, s['note']) for s in sets if not s['testable']]


def reading_columns(states: pd.DataFrame) -> dict:
    """The columns to read a table of states by: the enrichment score's,
    or CAMERA's when a tested comparison of the table had no relabelling
    test, so that all its rows show one statistic.

    Returns {'score', 'p', 'fdr': column names, 'name': the score's name}.
    """
    tested = states[states['ES'].notna()] if 'ES' in states.columns else states
    if len(tested) and tested['NES'].isna().all():
        bare = True
    elif len(tested) and 'comparison' in tested.columns:
        bare = bool(tested.groupby('comparison')['NES'].apply(lambda v: v.isna().all()).any())
    else:
        bare = False
    if bare:
        return {'score': 'camera_t', 'p': 'p_camera', 'fdr': 'FDR_camera', 'name': 'CAMERA t'}
    return {'score': 'NES', 'p': 'p', 'fdr': 'FDR', 'name': 'NES'}


def enrich_sets(values: pd.DataFrame, meta: pd.DataFrame, sets: list[dict], plans: list[dict], *,
                rank_metric: str = 'signed_log10p', n_perm: int = DEFAULT_N_PERM,
                seed: int = DEFAULT_SEED, min_set_size: int = MIN_SET_SIZE,
                permutations=None, progress=None) -> tuple:
    """The enrichment statistics of the module docstring for feature sets.

    values  : (samples, features) feature values, NaN where not measured.
    meta    : feature metadata with at least 'feature' and 'label'.
    sets    : ``ag_fsea_library.build_sets`` output.
    plans   : ``comparison_plans`` output.
    permutations(plan, base, other) : optional; returns the relabellings to
              use for one comparison as (relabellings, plan samples) index
              permutations that move only the samples of the two compared
              groups (within pairs when the plan is paired; for a plan
              with 'block_vec', only ``codes[perm]`` is used, as the
              relabelled groups). By default ``n_perm`` random permutations
              are drawn with *seed* (individual by individual with
              'block_vec').
    progress(fraction, message) : optional; called between permutation
              chunks (it may raise to stop).

    Returns (states, members, ranks) as in ``run_enrichment``'s result.
    """
    from honeychrome.controller_components import moderated_stats as ms

    def _progress(frac, msg):
        if progress is not None:
            progress(frac, msg)

    testable = [s for s in sets if s['testable']]
    chosen = {}
    if permutations is not None:
        for plan in plans:
            for base, other in plan['comparisons']:
                chosen[(id(plan), base, other)] = np.atleast_2d(np.asarray(permutations(plan, base, other),
                                                                           dtype=int))
    rng = np.random.default_rng(int(seed))
    label_of = dict(zip(meta['feature'], meta['label']))
    state_rows, member_rows, rank_frames = [], [], []
    total_steps = (sum(len(v) for v in chosen.values()) if chosen
                   else sum(len(p['comparisons']) for p in plans) * n_perm)
    total_steps = max(total_steps, 1)
    done = 0
    for plan in plans:
        sub = plan['samples']
        Y = values.loc[sub].to_numpy(dtype=float).T          # (features, samples)
        codes = plan['group_codes']
        feats = np.array(values.columns)
        block = plan.get('block_vec')
        rho = 0.0
        if block is not None:
            bc = ms.block_correlation(Y, plan['X'], block)
            rho = float(bc.consensus) if np.isfinite(bc.consensus) else 0.0
            plan['block_correlation'] = rho
        # Observed fit with the Results page's model.
        obs_stats = _model_rank_stats(Y, plan['X'], plan['columns'], rank_metric, block, rho)
        for base, other in plan['comparisons']:
            k = plan['groups'].index(other)
            ob = obs_stats[other]
            n_b = np.isfinite(Y[:, codes == 0]).sum(axis=1)
            n_o = np.isfinite(Y[:, codes == k]).sum(axis=1)
            usable = ((n_b >= MIN_OBSERVED_PER_GROUP) & (n_o >= MIN_OBSERVED_PER_GROUP)
                      & np.isfinite(ob['r']))
            usable_feats = feats[usable]
            sets_idx, ok_sets = index_sets(testable, usable_feats, min_set_size)
            sets_eval = [sets_idx[i] for i in ok_sets]
            comp = f"{other} vs {base}"
            Yu = Y[usable]
            given = chosen.get((id(plan), base, other))
            n_null = n_perm if given is None else len(given)
            null = np.zeros((n_null, len(sets_eval)))
            mt_null = np.zeros((n_null, len(sets_eval)))
            compared = (codes == 0) | (codes == k)
            if block is not None and sets_eval:
                if given is None:
                    given, _total, _exhaustive = individual_relabellings(codes, block, compared, n_perm,
                                                                         int(rng.integers(2 ** 31)))
                    n_null = len(given)
                    null = np.zeros((n_null, len(sets_eval)))
                    mt_null = np.zeros((n_null, len(sets_eval)))
                col = plan['columns'][other]
                for i, perm in enumerate(given):
                    Xp = plan['X'].copy()
                    relabelled = codes[perm]
                    for g, c in plan['columns'].items():
                        Xp[:, c] = (relabelled == plan['groups'].index(g)).astype(float)
                    st = _model_rank_stats(Yu, Xp, {other: col}, rank_metric, block, rho)[other]
                    null[i] = enrichment_scores(np.nan_to_num(st['r'])[None, :], sets_eval)[0]
                    mt_null[i] = _set_mean_t(st['t'], sets_eval)[0]
                    done += 1
                    if (i + 1) % 50 == 0 or i + 1 == n_null:
                        _progress(done / total_steps, f"{comp}: {i + 1} of {n_null} relabellings")
            elif given is not None and sets_eval:
                Xr = plan['reduced']
                fit_r = ms.lm_fit(Yu, Xr)
                fitted = np.nan_to_num(fit_r.coefficients) @ Xr.T
                resid = Yu - fitted
                col = plan['columns'][other]
                for c0 in range(0, n_null, PERM_CHUNK):
                    chunk = given[c0:c0 + PERM_CHUNK]
                    if plan['fast']:
                        stats_k = group_rank_stats(Yu, codes[chunk], rank_metric)[k]
                        null[c0:c0 + len(chunk)] = enrichment_scores(np.nan_to_num(stats_k['r']), sets_eval)
                        mt_null[c0:c0 + len(chunk)] = _set_mean_t(stats_k['t'], sets_eval)
                    else:
                        for i, perm in enumerate(chunk, c0):
                            st = _model_rank_stats(fitted + resid[:, perm], plan['X'], {other: col},
                                                   rank_metric)[other]
                            null[i] = enrichment_scores(np.nan_to_num(st['r'])[None, :], sets_eval)[0]
                            mt_null[i] = _set_mean_t(st['t'], sets_eval)[0]
                    done += len(chunk)
                    _progress(done / total_steps, f"{comp}: {c0 + len(chunk)} of {n_null} relabellings")
            elif plan['fast'] and sets_eval:
                pos = np.flatnonzero(compared)
                for c0 in range(0, n_perm, PERM_CHUNK):
                    b = min(PERM_CHUNK, n_perm - c0)
                    perm_codes = np.tile(codes, (b, 1))
                    for row in perm_codes:
                        row[pos] = rng.permutation(codes[pos])
                    stats_k = group_rank_stats(Yu, perm_codes, rank_metric)[k]
                    R = np.nan_to_num(stats_k['r'])
                    null[c0:c0 + b] = enrichment_scores(R, sets_eval)
                    mt_null[c0:c0 + b] = _set_mean_t(stats_k['t'], sets_eval)
                    done += b
                    _progress(done / total_steps, f"{comp}: {c0 + b} of {n_perm} permutations")
            elif sets_eval:
                Xr = plan['reduced']
                fit_r = ms.lm_fit(Yu, Xr)
                fitted = np.nan_to_num(fit_r.coefficients) @ Xr.T
                resid = Yu - fitted
                blocks = (np.array(plan['pairing_vec']) if plan['pairing_vec'] is not None
                          else None)
                col = plan['columns'][other]
                for i in range(n_perm):
                    pi = _within_block_permutation(rng, blocks, len(sub), compared)
                    st = _model_rank_stats(fitted + resid[:, pi], plan['X'], {other: col},
                                           rank_metric)[other]
                    null[i] = enrichment_scores(np.nan_to_num(st['r'])[None, :], sets_eval)[0]
                    mt_null[i] = _set_mean_t(st['t'], sets_eval)[0]
                    done += 1
                    if (i + 1) % 50 == 0 or i + 1 == n_perm:
                        _progress(done / total_steps, f"{comp}: {i + 1} of {n_perm} permutations")
            observed = {k_: v[usable] for k_, v in ob.items()}
            cam = camera_scores(Yu, plan['X'], observed['t'], observed['df'], sets_eval)
            s_rows, m_rows, rank_frame = comparison_tables(
                comp, testable, sets_idx, ok_sets, usable_feats, observed, cam, label_of,
                min_set_size, null, mt_null)
            state_rows += s_rows
            member_rows += m_rows
            rank_frames.append(rank_frame)
            state_rows += untestable_rows(comp, sets)
    _progress(1.0, "Enrichment complete.")
    states = pd.DataFrame(state_rows).sort_values(['comparison', 'p'], kind='stable',
                                                  na_position='last').reset_index(drop=True)
    ranks = pd.concat(rank_frames, ignore_index=True) if rank_frames else pd.DataFrame()
    return states, pd.DataFrame(member_rows), ranks


# ---------------------------------------------------------------------------
# Enrichment with a numeric variable (age, time)
# ---------------------------------------------------------------------------

def _f_scores(p) -> np.ndarray:
    """Normal scores of curve-test p-values: large when the change is
    strong, about 0 on average when there is none."""
    p = np.asarray(p, dtype=float)
    return np.where(np.isfinite(p), stats.norm.isf(np.clip(p, 1e-300, 1.0 - 1e-12)), np.nan)


def _trend_rank_stats(Y: np.ndarray, design, metric: str) -> dict:
    """Per feature: slope, its moderated t and df, the ranking statistic r
    of the slope, and the curve test's p-value and normal score."""
    from honeychrome.controller_components import moderated_stats as ms

    f = ms.f_test(Y, design.X_s, design.cols_s)
    line = ms.e_bayes(ms.lm_fit(Y, design.X_l))
    j = design.cols_l[0]
    b, t, df = line.coefficients[:, j], line.t[:, j], line.df_total
    return {'slope': b, 't': t, 'df': df, 'r': _signed_stat(b, t, df, metric),
            'p_curve': f.p_value, 'z_curve': _f_scores(f.p_value)}


def trend_enrichment(prep: dict, samples: list[str], time, *, variable: str = 'time',
                     group_vec: list[str] | None = None, scale: str = 'linear',
                     shape: str = 'curve', k: int = 2, interaction: bool = False,
                     baseline: str | None = None, pairing_vec: list[str] | None = None,
                     covariates: pd.DataFrame | None = None,
                     rank_metric: str = 'signed_log10p', n_perm: int = DEFAULT_N_PERM,
                     seed: int = DEFAULT_SEED, min_set_size: int = MIN_SET_SIZE,
                     progress=None, return_null: bool = False) -> dict:
    """
    Immune states that change with a numeric variable, on prepared features
    (``prepare``). The trend model is that of the Results page
    (``trend_stats.trend_design``: groups, pairing and covariates as
    adjustment, a curve and a straight line in the variable).

    * Directional ("gained or lost with age"): features ranked by the
      signed slope statistic; ES/NES, the mean signed slope t (self-
      contained) and CAMERA (competitive), as for group comparisons.
    * Any direction ("changed with age, whatever the shape"): the mean of
      the members' curve-test normal scores (p turned into a z-score), so
      a state whose members rise and fall is found even when their slopes
      are near zero.
    * Null: residuals of the model without the variable are permuted
      (Freedman & Lane 1983) within the exchangeable units of
      ``TrendDesign.permutation`` (within groups; within donors sampled
      several times; whole pairs when the pair shares the value) and every
      feature refitted. p = (1 + exceedances) / (1 + permutations).

    samples, time, group_vec, pairing_vec : per sample, in the same order.
    return_null : also return the observed and permutation statistics
                  ('null': {'states', 'es', 'mean_t', 'curve_score' and the
                  same with an '_obs' suffix}), so that runs with different
                  seeds can be pooled.
    Returns {'label', 'states', 'members', 'ranks', 'notes', 'n_perm',
    'seed', 'samples'}.
    """
    from honeychrome.controller_components import moderated_stats as ms
    from honeychrome.controller_components import trend_stats as ts

    values = prep['values'].reindex(samples)
    design = ts.trend_design(samples, time, variable=variable, scale=scale, shape=shape, k=k,
                             group_vec=group_vec, interaction=interaction, baseline=baseline,
                             pairing_vec=pairing_vec, covariates=covariates)
    Y = values.iloc[design.rows].to_numpy(dtype=float).T
    feats = np.array(values.columns)
    obs = _trend_rank_stats(Y, design, rank_metric)
    n_obs = np.isfinite(Y).sum(axis=1)
    usable = (np.isfinite(obs['r']) & np.isfinite(obs['z_curve'])
              & (n_obs >= design.X_s.shape[1] + MIN_OBSERVED_PER_GROUP))
    col_of = {f: i for i, f in enumerate(feats[usable])}
    testable = [s for s in prep['sets'] if s['testable']]
    sets_idx = []
    for s in testable:
        pairs = [(col_of[f], sg) for f, sg in zip(s['features'], s['signs']) if f in col_of]
        sets_idx.append((np.array([p[0] for p in pairs], dtype=int),
                         np.array([p[1] for p in pairs], dtype=float)))
    ok_sets = [i for i, (idx, _s) in enumerate(sets_idx) if len(idx) >= min_set_size]
    sets_eval = [sets_idx[i] for i in ok_sets]
    unsigned = [(idx, np.ones(len(idx))) for idx, _sg in sets_eval]
    Yu = Y[usable]
    r_obs = obs['r'][usable]
    t_obs = obs['t'][usable]
    es_obs = enrichment_scores(r_obs[None, :], sets_eval)[0] if sets_eval else np.zeros(0)
    mt_obs = _set_mean_t(t_obs, sets_eval)[0]
    fz_obs = _set_mean_t(obs['z_curve'][usable], unsigned)[0]
    n_perm = int(min(max(int(n_perm), 100), MAX_N_PERM))
    null = np.zeros((n_perm, len(sets_eval)))
    mt_null = np.zeros((n_perm, len(sets_eval)))
    fz_null = np.zeros((n_perm, len(sets_eval)))
    rng = np.random.default_rng(int(seed))
    if sets_eval:
        Xn = design.X_null
        fit_n = ms.lm_fit(Yu, Xn)
        fitted = np.nan_to_num(fit_n.coefficients) @ Xn.T
        resid = Yu - fitted
        for i in range(n_perm):
            st = _trend_rank_stats(fitted + resid[:, design.permutation(rng)], design,
                                   rank_metric)
            null[i] = enrichment_scores(np.nan_to_num(st['r'])[None, :], sets_eval)[0]
            mt_null[i] = _set_mean_t(st['t'], sets_eval)[0]
            fz_null[i] = _set_mean_t(st['z_curve'], unsigned)[0]
            if progress is not None and ((i + 1) % 50 == 0 or i + 1 == n_perm):
                progress((i + 1) / n_perm, f"{i + 1} of {n_perm} permutations")
    nes, p, fwer = _null_summary(es_obs, null)
    with np.errstate(invalid='ignore'):
        p_self = (1 + (np.abs(mt_null) >= np.abs(mt_obs)).sum(axis=0)) / (1 + n_perm)
        p_any = (1 + (fz_null >= fz_obs).sum(axis=0)) / (1 + n_perm)
    cam = camera_scores(Yu, design.X_l, t_obs, obs['df'][usable], sets_eval)
    label = trend_label(variable, design.order, interaction)
    label_of = dict(zip(prep['features']['feature'], prep['features']['label']))
    usable_feats = feats[usable]
    state_rows, member_rows = [], []
    for j_eval, j_set in enumerate(ok_sets):
        s = testable[j_set]
        idx, sg = sets_idx[j_set]
        rs = running_sum(r_obs, idx, sg)
        lead = [usable_feats[i] for i, flag in zip(idx, rs['leading']) if flag]
        state_rows.append({
            'comparison': label, 'immune_state': s['name'], 'n_library': s['n_library'],
            'n_matched': s['n_matched'], 'n_tested': int(len(idx)),
            'ES': float(es_obs[j_eval]), 'NES': float(nes[j_eval]), 'p': float(p[j_eval]),
            'FWER': float(fwer[j_eval]), 'mean_t': float(mt_obs[j_eval]),
            'p_self': float(p_self[j_eval]), 'camera_t': float(cam['t'][j_eval]),
            'camera_cor': float(cam['cor'][j_eval]), 'p_camera': float(cam['p'][j_eval]),
            'curve_score': float(fz_obs[j_eval]), 'p_any': float(p_any[j_eval]),
            'direction': 'gained' if es_obs[j_eval] >= 0 else 'lost',
            'leading_edge': '; '.join(label_of.get(f, f) for f in lead),
            'n_leading': len(lead), 'note': s['note']})
        for i, sign, flag, pos in zip(idx, sg, rs['leading'], rs['positions']):
            f = usable_feats[i]
            member_rows.append({
                'comparison': label, 'immune_state': s['name'], 'feature': f,
                'label': label_of.get(f, f), 'sign': int(sign),
                'logFC': float(obs['slope'][usable][i]), 't': float(t_obs[i]),
                'r': float(r_obs[i]), 'p_curve': float(obs['p_curve'][usable][i]),
                'rank': int(pos) + 1, 'leading_edge': bool(flag)})
    states = pd.DataFrame(state_rows)
    if len(states):
        for col, fdr in (('p', 'FDR'), ('p_self', 'FDR_self'), ('p_camera', 'FDR_camera'),
                         ('p_any', 'FDR_any')):
            states[fdr] = ms.bh_adjust(states[col].to_numpy(dtype=float))
        states = states.sort_values('p', kind='stable').reset_index(drop=True)
    ranks = pd.DataFrame({'comparison': label, 'feature': usable_feats,
                          'logFC': obs['slope'][usable], 't': t_obs, 'df': obs['df'][usable],
                          'r': r_obs, 'p_curve': obs['p_curve'][usable]})
    out = {'label': label, 'states': states, 'members': pd.DataFrame(member_rows),
           'ranks': ranks, 'notes': list(design.notes), 'n_perm': n_perm, 'seed': int(seed),
           'samples': [samples[i] for i in design.rows]}
    if return_null:
        out['null'] = {'states': [testable[j]['name'] for j in ok_sets], 'es': null,
                       'mean_t': mt_null, 'curve_score': fz_null, 'es_obs': es_obs,
                       'mean_t_obs': mt_obs, 'curve_score_obs': fz_obs}
    return out


def pattern_overrepresentation(patterns: pd.Series, prep: dict,
                               min_overlap: int = 2) -> pd.DataFrame:
    """
    Over-representation of each immune state's populations among each
    shape pattern's populations.

    patterns : pattern name per tested population key ('' when not called),
               e.g. the 'pattern' column of a frequency trend table indexed
               by population key.
    prep     : ``prepare`` output; a state's populations are those of its
               matched features.

    For each pattern and state: the overlap of the pattern's populations
    with the state's tested populations, the fold enrichment against all
    tested populations, the hypergeometric p (one-sided, more than
    expected) and BH FDR over all pattern × state pairs with an overlap of
    at least *min_overlap*.
    """
    from honeychrome.controller_components import moderated_stats as ms

    pop_of = dict(zip(prep['features']['feature'], prep['features']['pop_key']))
    universe = set(str(k) for k in patterns.index)
    N = len(universe)
    rows = []
    for name in [p for p in dict.fromkeys(patterns) if p]:
        in_pattern = set(str(k) for k, v in patterns.items() if v == name)
        for s in prep['sets']:
            if not s['testable']:
                continue
            members = {str(pop_of.get(f)) for f in s['features']} & universe
            overlap = len(members & in_pattern)
            if not members or overlap < min_overlap:
                continue
            expected = len(members) * len(in_pattern) / N if N else np.nan
            rows.append({'pattern': name, 'immune_state': s['name'], 'n_pattern': len(in_pattern),
                         'n_state': len(members), 'overlap': overlap,
                         'fold': overlap / expected if expected else np.nan,
                         'p': float(stats.hypergeom.sf(overlap - 1, N, len(members),
                                                       len(in_pattern))),
                         'populations': '; '.join(sorted(members & in_pattern))})
    out = pd.DataFrame(rows, columns=['pattern', 'immune_state', 'n_pattern', 'n_state',
                                      'overlap', 'fold', 'p', 'populations'])
    out['FDR'] = ms.bh_adjust(out['p'].to_numpy(dtype=float)) if len(out) else []
    return out.sort_values('p', kind='stable').reset_index(drop=True)



def run_trend_enrichment(summaries: dict, samples: list[str], groups: dict, gate_defs: list[dict],
                         library: pd.DataFrame, *, time: dict, variable: str, unit: str = '',
                         scale: str = 'linear', shape: str = 'curve', k: int = 2,
                         interaction: bool = False, baseline: str = '',
                         pairing: dict | None = None, covariates: pd.DataFrame | None = None,
                         numeric_covariates=None, patterns: pd.Series | None = None,
                         library_info: dict | None = None, anchor_key: str = '',
                         feature_types=FEATURE_TYPES, marker_readout: str = 'positivity',
                         rank_metric: str = 'signed_log10p', use_stats_parent: bool = True,
                         min_parent_events: int = 0,
                         min_marker_events: int = ag_results.DEFAULT_MIN_MARKER_EVENTS,
                         exclude_gating_markers: bool = True, channel_antigens: dict | None = None,
                         cell_type_overrides: dict | None = None, n_perm: int = DEFAULT_N_PERM,
                         seed: int = DEFAULT_SEED, min_set_size: int = MIN_SET_SIZE,
                         progress=None, stop_check=None) -> dict:
    """
    Flow Set Enrichment Analysis of gated results against a numeric
    variable (``trend_enrichment``), in the result layout of
    ``run_enrichment`` with one labelled test instead of comparisons
    ('labels'; see ``comparison_labels``) and 'kind' 'trend' in settings.

    time       : {sample: value of the variable}; samples without one are
                 left out.
    groups, pairing, covariates, numeric_covariates : as for the trend test
                 on the Results page; with *interaction* exactly two groups.
    patterns   : optional shape pattern of each population key (the
                 'pattern' column of a frequency trend result), for the
                 pattern × state over-representation table
                 ('pattern_states').

    Raises FseaBlocked with fewer than MIN_TOTAL_SAMPLES samples with a
    value, or no testable state.
    """
    from time import perf_counter

    from honeychrome.controller_components import differential_stats as ds

    t_start = perf_counter()
    if rank_metric not in RANK_METRICS:
        raise ValueError(f"rank_metric must be one of {RANK_METRICS}")

    def _progress(frac, msg):
        if progress is not None:
            progress(float(frac), msg)
        if stop_check is not None and stop_check():
            raise FseaCancelled("Enrichment stopped.")

    used = [s for s in samples if groups.get(s) and np.isfinite(_as_float(time.get(s)))]
    if len(used) < MIN_TOTAL_SAMPLES:
        raise FseaBlocked(f"Only {len(used)} sample(s) have a value for '{variable}'; "
                          f"enrichment needs at least {MIN_TOTAL_SAMPLES}.")
    _progress(0.0, "Building features …")
    prep = prepare(summaries, used, gate_defs, library, anchor_key=anchor_key,
                   feature_types=feature_types, marker_readout=marker_readout,
                   use_stats_parent=use_stats_parent, min_marker_events=min_marker_events,
                   exclude_gating_markers=exclude_gating_markers,
                   channel_antigens=channel_antigens, cell_type_overrides=cell_type_overrides,
                   min_set_size=min_set_size, min_parent_events=min_parent_events)
    if prep['values'].shape[1] < 3:
        raise FseaBlocked("Fewer than three features to rank.")
    if not any(s['testable'] for s in prep['sets']):
        raise FseaBlocked(f"No immune state has {min_set_size} or more matched features.")
    cov = None
    if covariates is not None and len(covariates.columns):
        names = [c for c in covariates.columns if c != variable]
        if names:
            cov = ds.covariate_frame(covariates[names], used, names,
                                     numeric=list(numeric_covariates or []), allow_missing=True)
    group_vec = [groups[s] for s in used]
    res = trend_enrichment(
        prep, used, [_as_float(time.get(s)) for s in used], variable=variable,
        group_vec=group_vec, scale=scale, shape=shape, k=k, interaction=interaction,
        baseline=baseline or None,
        pairing_vec=[str(pairing.get(s, f"__unpaired_{s}")) for s in used] if pairing else None,
        covariates=cov, rank_metric=rank_metric, n_perm=n_perm, seed=seed,
        min_set_size=min_set_size,
        progress=lambda f, m: _progress(f, f"{variable}: {m}"))
    states = res['states']
    tested = {s['name'] for s in prep['sets'] if s['testable']}
    extra = [{'comparison': res['label'], 'immune_state': s['name'], 'n_library': s['n_library'],
              'n_matched': s['n_matched'], 'n_tested': 0, 'NES': np.nan, 'p': np.nan,
              'FDR': np.nan, 'FWER': np.nan, 'direction': '', 'leading_edge': '',
              'n_leading': 0, 'note': s['note'] if s['name'] not in tested else
              f"not testable with this variable: fewer than {min_set_size} features measured"}
             for s in prep['sets'] if s['name'] not in set(states.get('immune_state', []))]
    if extra:
        states = pd.concat([states, pd.DataFrame(extra)], ignore_index=True)
    pattern_states = (pattern_overrepresentation(patterns, prep) if patterns is not None
                      and (patterns.astype(str) != '').any() else pd.DataFrame())
    _progress(1.0, "Enrichment complete.")
    notes = list(prep['notes']) + list(res['notes'])
    return {
        'format_version': FORMAT_VERSION,
        'settings': {'anchor': prep['anchor'], 'feature_types': list(feature_types),
                     'marker_readout': marker_readout, 'rank_metric': rank_metric,
                     'n_perm': res['n_perm'], 'seed': int(seed), 'min_set_size': int(min_set_size),
                     'use_stats_parent': bool(use_stats_parent),
                     'min_marker_events': int(min_marker_events),
                     'min_parent_events': int(min_parent_events),
                     'exclude_gating_markers': bool(exclude_gating_markers),
                     'engine': 'residual permutation (Freedman–Lane), trend', 'kind': 'trend',
                     'variable': variable, 'unit': unit, 'scale': scale, 'shape': shape,
                     'interaction': bool(interaction)},
        'library': dict(library_info or {}),
        'samples': list(res['samples']), 'group_vec': [groups[s] for s in res['samples']],
        'comparisons': [], 'labels': [res['label']], 'blocked': [], 'notes': notes,
        'features': prep['features'], 'hygiene': prep['hygiene'], 'matches': prep['matches'],
        'states': states, 'members': res['members'], 'ranks': res['ranks'],
        'pattern_states': pattern_states,
        'sets': [{k2: v for k2, v in s.items()} for s in prep['sets']],
        'cell_types': {k2: v for k2, v in prep['cell_types'].items()},
        'seconds': round(perf_counter() - t_start, 2),
    }


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float('nan')


def trend_label(variable: str, groups: list[str] | None = None,
                interaction: bool = False) -> str:
    """Name of a trend test: 'Trend with age', or for a group × trend test
    'Spleen − Blood × age' (*groups* with the baseline first)."""
    if interaction and groups and len(groups) == 2:
        return f"{groups[1]} − {groups[0]} × {variable}"
    return f"Trend with {variable}"


def comparison_labels(result: dict) -> list[str]:
    """Labels of the tests of an enrichment result: 'Other vs Base' per
    comparison, or the trend's label."""
    if result.get('labels'):
        return list(result['labels'])
    return [f"{o} vs {b}" for b, o in result.get('comparisons') or []]

# ---------------------------------------------------------------------------
# Tables, curves and saving
# ---------------------------------------------------------------------------

_FRAMES = ('features', 'hygiene', 'matches', 'states', 'members', 'ranks', 'pattern_states')


def result_tables(result: dict) -> dict[str, pd.DataFrame]:
    """The result's tables for CSV export: states, leading_edge (members),
    matches, features, hygiene."""
    out = {'states': result['states'], 'leading_edge': result['members'],
           'matches': result['matches'], 'features': result['features'],
           'hygiene': result['hygiene']}
    pattern_states = result.get('pattern_states')
    if pattern_states is not None and len(pattern_states):
        out['pattern_states'] = pattern_states
    if (result.get('coherence') or {}).get('coherence') is not None:
        import ag_coherence
        out.update(ag_coherence.result_tables(result['coherence']))
    return out


def state_curve(result: dict, comparison: str, state: str) -> dict | None:
    """Running-sum curve of one state in one comparison, for plotting."""
    ranks = result['ranks']
    rk = ranks[ranks['comparison'] == comparison]
    members = result['members']
    mb = members[(members['comparison'] == comparison) & (members['immune_state'] == state)]
    if rk.empty or mb.empty:
        return None
    pos = {f: i for i, f in enumerate(rk['feature'])}
    idx = np.array([pos[f] for f in mb['feature'] if f in pos], dtype=int)
    sg = np.array([s for f, s in zip(mb['feature'], mb['sign']) if f in pos], dtype=float)
    out = running_sum(rk['r'].to_numpy(dtype=float), idx, sg)
    out['signs'] = sg
    out['labels'] = [lab for f, lab in zip(mb['feature'], mb['label']) if f in pos]
    return out


def result_to_jsonable(result: dict) -> dict:
    """*result* as JSON-safe values (tables in split orientation)."""
    out = {k: v for k, v in result.items() if k not in _FRAMES and k != 'coherence'}
    out = ag_core.to_jsonable(out)
    for key in _FRAMES:
        frame = result.get(key)
        out[key] = ag_results._frame_to_jsonable(frame) if frame is not None else None
    if result.get('coherence'):
        import ag_coherence
        out['coherence'] = ag_coherence.to_jsonable(result['coherence'])
    return out


def result_from_jsonable(payload: dict) -> dict:
    """The result ``result_to_jsonable`` saved."""
    out = {k: v for k, v in payload.items() if k not in _FRAMES and k != 'coherence'}
    for key in _FRAMES:
        obj = payload.get(key)
        out[key] = ag_results._frame_from_jsonable(obj) if obj else pd.DataFrame()
    if payload.get('coherence'):
        import ag_coherence
        out['coherence'] = ag_coherence.from_jsonable(payload['coherence'])
    return out
