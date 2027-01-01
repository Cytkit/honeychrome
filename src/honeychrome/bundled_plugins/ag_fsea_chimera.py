"""
ag_fsea_chimera.py — immune state enrichment for mixed chimeras
===============================================================
Pure computation (no Qt). ``ag_fsea`` asks whether the features of an immune
state shift together between two groups of samples. In a mixed chimera each
sample holds the cells of two donors, and the donors are what is compared.
Here every feature is measured on each donor's cells separately, and its value
is the donor difference D = compared donor − reference donor inside the
sample (``ag_chimera``), so whatever acts on both donors alike (tissue, age,
irradiation, engraftment, staining) cancels.

The comparisons are those of the Results page:

* between groups of samples: is D in one group different from D in another,
  for example knockout chimeras against wild-type control chimeras;
* within each group: is the mean of D different from zero.

Every feature is fitted with the model of the Results page (moderated linear
model of D on the group and the centred covariates; with several samples per
mouse, the mouse is a random effect by generalised least squares). The
features are ranked by the result and the statistics of ``ag_fsea`` are made
from the ranking.

Two tests, chosen for each comparison by the number of mice:

* relabelling, as in ``ag_fsea``, when the mice can be rearranged in at least
  ``min_relabelings`` ways. Between groups the group labels move mouse by
  mouse. Within a group the mice's labels say nothing; when the donors do not
  differ, D is as likely to be −D, so the null swaps the two donors mouse by
  mouse (sign changes of the residuals of the model without that group's
  mean), 2 to the power of the number of mice ways;
* CAMERA alone (Wu & Smyth 2012) otherwise. It needs no relabelling: the
  members' scores are compared with those of all other features, with the
  variance inflated by the correlation between the members, which is
  estimated from what the model leaves over in all samples. Its degrees of
  freedom are the number of mice less the number of groups, because several
  tissues of one mouse are not independent evidence. It answers the
  competitive question ("more than the other features?") and relies on the
  model where relabelling does not.
"""

from __future__ import annotations

import time
from itertools import product

import numpy as np
import pandas as pd

import ag_chimera
import ag_core
import ag_fsea
import ag_fsea_library as fl
import ag_results

log = ag_core.get_logger(__name__)

KIND = 'donors'
MIN_MICE = 3        # in each group of a comparison


def donor_features(summaries: dict, samples: list[str], gate_defs: list[dict],
                   library: pd.DataFrame, layout: dict, donors: tuple[str, str],
                   anchor_key: str = '', **settings) -> dict:
    """``ag_fsea.prepare`` on the donor differences.

    layout, donors : from ``ag_chimera.detect``; donors is (reference,
    compared). settings : those of ``ag_fsea.prepare``; use_stats_parent
    does not apply. 'values' of the result has one row per sample: the
    compared donor's value minus the reference donor's, NaN where one donor
    was not measured.
    """
    parents = ag_chimera.donor_parents(gate_defs, layout, donors)
    records, n_inconsistent = ag_chimera.split_summaries(summaries, samples, layout, parents,
                                                         donors)
    keys = {(s, d): ag_chimera.row_key(s, d) for s in samples for d in donors}
    rows = [keys[s, d] for d in donors for s in samples]
    split = {keys[k]: records[k] for k in keys}

    info = fl.population_info(gate_defs)
    top = [k for k, above in parents.items() if above is None]
    wanted = anchor_key if anchor_key in info else ag_fsea.default_anchor(info, gate_defs)
    anchor = wanted if wanted in parents else top[0]
    settings['use_stats_parent'] = False

    def refine(values, meta):
        # The donors differ on the alleles by definition, and a population
        # with no donor-gated population above it has no frequency.
        drop = (meta['channel'].isin(layout['channels']) & (meta['type'] == 'marker')
                | meta['pop_key'].isin(top) & meta['type'].isin(('positivity', 'subset')))
        meta = meta[~drop].reset_index(drop=True)
        diff = ag_chimera.donor_difference(values[list(meta['feature'])], keys, samples, donors)
        return diff, meta

    prep = ag_fsea.prepare(split, rows, gate_defs, library, anchor_key=anchor,
                           populations=set(parents), refine=refine, **settings)
    if anchor_key and anchor != anchor_key:
        prep['notes'].insert(0, "The chosen anchor population is not divided by donor; "
                                f"{info.get(anchor, {}).get('label', anchor)} was used.")
    if n_inconsistent:
        prep['notes'].append(f"In {n_inconsistent} case(s) a population held more cells of a "
                             "donor than its parent, because their donor gates differ; these "
                             "were left out.")
    return prep


def comparisons(samples: list[str], groups: dict, donors: tuple[str, str], *, group_order=None,
                contrast_mode: str = 'reference', reference: str = '',
                pairing: dict | None = None,
                min_relabelings: int = ag_fsea.DEFAULT_MIN_RELABELINGS
                ) -> tuple[list[dict], list[dict], list[str]]:
    """(plans, blocked, samples used) of the donor comparisons.

    pairing names the mouse of each sample; without it every sample counts as
    a mouse. Each plan: 'comparison' (its label), 'names' ((baseline, other)
    as shown), 'base' and 'other' (groups of samples; 'other' is None for the
    comparison inside 'base'), 'mice' {group: number}, 'arrangements' (ways
    to rearrange the mice) and 'relabel' (whether there are enough of them).
    A comparison with fewer than MIN_MICE mice in a group is blocked.
    """
    from math import comb
    names = ag_results.qualifying_groups(samples, groups, list(group_order or []))
    if contrast_mode == 'reference' and reference not in names:
        reference = names[0] if names else ''
    used = [s for s in samples if (groups.get(s) or '') in names]
    mouse = {s: str((pairing or {}).get(s, s)) for s in used}
    of_group = {g: {mouse[s] for s in used if groups[s] == g} for g in names}
    contrasts, named = ag_chimera.donor_comparisons(names, donors, contrast_mode, reference)
    pairs = list(contrasts) + [(g, None) for g in names]
    plans, blocked = [], []
    for (base, other), (base_name, other_name) in zip(pairs, named):
        label = f"{other_name} vs {base_name}"
        mice = {g: len(of_group[g]) for g in (other, base) if g is not None}
        short = [f"{g}: {n}" for g, n in mice.items() if n < MIN_MICE]
        if short:
            blocked.append({'comparison': label, 'reason':
                            f"{label}: at least {MIN_MICE} mice are needed in each group "
                            f"({', '.join(short)})."})
            continue
        shared = of_group[base] & of_group[other] if other is not None else set()
        if other is None:
            ways = 2 ** mice[base]
        else:
            ways = 0 if shared else comb(mice[base] + mice[other], mice[base])
        plans.append({'comparison': label, 'names': (base_name, other_name), 'base': base,
                      'other': other, 'mice': mice, 'arrangements': ways,
                      'relabel': ways >= int(min_relabelings)})
    return plans, blocked, used


def sign_changes(mice: list[str], n_max: int, seed: int) -> np.ndarray:
    """(arrangements, samples) of ±1 that swap the donors mouse by mouse: a
    mouse's samples change sign together. Every arrangement but the observed
    one when there are at most *n_max* of them, otherwise *n_max* random
    ones."""
    units = {u: i for i, u in enumerate(dict.fromkeys(mice))}
    member = np.array([units[u] for u in mice])
    if 2 ** len(units) - 1 <= n_max:
        signs = np.array(list(product((1.0, -1.0), repeat=len(units))))[1:]
    else:
        signs = np.random.default_rng(seed).choice((1.0, -1.0), size=(n_max, len(units)))
    return signs[:, member]


def run_donor_enrichment(summaries: dict, samples: list[str], groups: dict,
                         gate_defs: list[dict], library: pd.DataFrame, layout: dict,
                         donors: tuple[str, str], *, library_info: dict | None = None,
                         group_order=None, contrast_mode: str = 'reference', reference: str = '',
                         pairing: dict | None = None, covariates: pd.DataFrame | None = None,
                         numeric_covariates=None, rank_metric: str = 'signed_log10p',
                         n_perm: int = ag_fsea.DEFAULT_N_PERM, seed: int = ag_fsea.DEFAULT_SEED,
                         min_set_size: int = ag_fsea.MIN_SET_SIZE,
                         min_relabelings: int = ag_fsea.DEFAULT_MIN_RELABELINGS, progress=None,
                         stop_check=None, **features) -> dict:
    """Immune state enrichment of the donor differences (see the module text).

    layout, donors : from ``ag_chimera.detect``. features : the settings of
    ``ag_fsea.prepare``. The other arguments, the exceptions and the result
    are those of ``ag_fsea.run_enrichment``; pairing names the mouse of each
    sample and is always a random effect. The result's settings have 'kind'
    'donors', 'donors' (reference, compared) and 'relabelled' {comparison:
    number of relabellings; 0 when CAMERA alone was used}; for those the
    NES, p, FDR, FWER and self-contained columns are empty.
    """
    from honeychrome.controller_components import differential_stats as ds
    from honeychrome.controller_components import moderated_stats as ms

    t_start = time.perf_counter()
    if rank_metric not in ag_fsea.RANK_METRICS:
        raise ValueError(f"rank_metric must be one of {ag_fsea.RANK_METRICS}")
    n_perm = int(min(max(int(n_perm), 100), ag_fsea.MAX_N_PERM))

    def _progress(frac, msg):
        if progress is not None:
            progress(float(frac), msg)
        if stop_check is not None and stop_check():
            raise ag_fsea.FseaCancelled("Enrichment stopped.")

    plans, blocked, used = comparisons(
        samples, groups, donors, group_order=group_order, contrast_mode=contrast_mode,
        reference=reference, pairing=pairing, min_relabelings=min_relabelings)
    cov, notes = None, []
    if covariates is not None and len(covariates.columns):
        cov = ds.covariate_frame(covariates, used, list(covariates.columns),
                                 numeric=list(numeric_covariates or []), allow_missing=True)
        missing = cov.isna().to_numpy().any(axis=1)
        if missing.any():
            notes.append(f"{int(missing.sum())} sample(s) without a value for every adjustment "
                         "covariate were left out.")
            left = [s for s, gone in zip(used, missing) if not gone]
            plans, blocked, used = comparisons(
                left, groups, donors, group_order=group_order, contrast_mode=contrast_mode,
                reference=reference, pairing=pairing, min_relabelings=min_relabelings)
            cov = cov.loc[used]
    if not plans:
        raise ag_fsea.FseaBlocked("No comparison has enough mice for enrichment.\n"
                                  + "\n".join(b['reason'] for b in blocked))

    _progress(0.0, "Building features …")
    prep = donor_features(summaries, used, gate_defs, library, layout, donors,
                          min_set_size=min_set_size, **features)
    values, meta, sets = prep['values'], prep['features'], prep['sets']
    if values.shape[1] < 3:
        raise ag_fsea.FseaBlocked("Fewer than three features to rank.")
    testable = [s for s in sets if s['testable']]
    if not testable:
        raise ag_fsea.FseaBlocked(f"No immune state has {min_set_size} or more matched features.")

    vec = [groups[s] for s in used]
    names = list(dict.fromkeys(vec))
    codes = np.array([names.index(g) for g in vec])
    mice = [str((pairing or {}).get(s, s)) for s in used]
    block = mice if len(set(mice)) < len(mice) else None
    Y = values.loc[used].to_numpy(dtype=float).T
    n_measured = {g: np.isfinite(Y[:, codes == i]).sum(axis=1) for i, g in enumerate(names)}
    designs = {g: ds.difference_design(vec, g, cov) for g in names}
    rho = 0.0
    if block is not None:
        found = ms.block_correlation(Y, designs[names[0]][0], block)
        rho = float(found.consensus) if np.isfinite(found.consensus) else 0.0
    else:
        notes.append("Every sample was counted as a separate mouse. If a mouse gave several "
                     "samples (tissues), add a covariate that names the mouse and choose it under "
                     "Pair samples by.")

    def score(y, x, column):
        return ag_fsea._model_rank_stats(y, x, {'d': column}, rank_metric, block, rho)['d']

    rng = np.random.default_rng(int(seed))
    label_of = dict(zip(meta['feature'], meta['label']))
    features_all = np.array(values.columns)
    state_rows, member_rows, rank_frames, relabelled = [], [], [], {}
    for i_plan, plan in enumerate(plans):
        base, other, comp = plan['base'], plan['other'], plan['comparison']
        X, columns = designs[base]
        column = 0 if other is None else columns[other]
        observed = score(Y, X, column)
        usable = np.isfinite(observed['r'])
        for g in plan['mice']:
            usable &= n_measured[g] >= ag_fsea.MIN_OBSERVED_PER_GROUP
        observed = {k: v[usable] for k, v in observed.items()}
        measured, Yu = features_all[usable], Y[usable]
        sets_idx, ok_sets = ag_fsea.index_sets(testable, measured, min_set_size)
        sets_eval = [sets_idx[i] for i in ok_sets]
        null = mean_t = None
        relabelled[comp] = 0
        if plan['relabel'] and sets_eval:
            own_seed = int(rng.integers(2 ** 31))
            if other is None:
                inside = codes == names.index(base)
                flips = sign_changes([m for m, k in zip(mice, inside) if k], n_perm, own_seed)
                changes = np.ones((len(flips), len(used)))
                changes[:, inside] = flips
                # The model with a mean for every group but this one.
                Xr = np.column_stack([(codes == j).astype(float) for j, g in enumerate(names)
                                      if g != base] + [X[:, 1 + len(columns):]])
                if Xr.shape[1]:
                    fit = (ms.lm_fit(Yu, Xr) if block is None
                           else ms.gls_lm_fit(Yu, Xr, block, rho))
                    fitted = np.nan_to_num(fit.coefficients) @ Xr.T
                else:
                    fitted = np.zeros_like(Yu)
                rest = Yu - fitted
                draws = ((fitted + rest * c, X) for c in changes)
                n_draws = len(changes)
            else:
                compared = (codes == names.index(base)) | (codes == names.index(other))
                perms, _total, _all = ag_fsea.individual_relabellings(codes, mice, compared,
                                                                      n_perm, own_seed)

                def moved(perm, X=X, columns=columns):
                    Xp = X.copy()
                    for g, c in columns.items():
                        Xp[:, c] = codes[perm] == names.index(g)
                    return Yu, Xp
                draws = (moved(perm) for perm in perms)
                n_draws = len(perms)
            null, mean_t = np.zeros((n_draws, len(sets_eval))), np.zeros((n_draws, len(sets_eval)))
            for i, (y, x) in enumerate(draws):
                drawn = score(y, x, column)
                null[i] = ag_fsea.enrichment_scores(np.nan_to_num(drawn['r'])[None, :],
                                                    sets_eval)[0]
                mean_t[i] = ag_fsea._set_mean_t(drawn['t'], sets_eval)[0]
                if (i + 1) % 50 == 0 or i + 1 == n_draws:
                    _progress((i_plan + (i + 1) / n_draws) / len(plans),
                              f"{comp}: {i + 1} of {n_draws} relabellings")
            relabelled[comp] = n_draws
        camera = ag_fsea.camera_scores(Yu, X, observed['t'], observed['df'], sets_eval,
                                       df_max=len(set(mice)) - len(names))
        rows, members, ranks = ag_fsea.comparison_tables(
            comp, testable, sets_idx, ok_sets, measured, observed, camera, label_of,
            min_set_size, null, mean_t)
        state_rows += rows + ag_fsea.untestable_rows(comp, sets)
        member_rows += members
        rank_frames.append(ranks)
        _progress((i_plan + 1) / len(plans), f"{comp}: done")
    states = pd.DataFrame(state_rows)
    states = states.sort_values(['comparison', 'p', 'p_camera'], kind='stable',
                                na_position='last').reset_index(drop=True)
    few = [p for p in plans if not p['relabel']]
    if few:
        notes.append("Tested with CAMERA only, because the mice can be rearranged in fewer than "
                     f"{int(min_relabelings)} ways: "
                     + ", ".join(f"{p['comparison']} ({p['arrangements']})" for p in few) + ".")
    return {
        'format_version': ag_fsea.FORMAT_VERSION,
        'settings': {'kind': KIND, 'donors': list(donors), 'relabelled': relabelled,
                     'anchor': prep['anchor'], 'rank_metric': rank_metric, 'n_perm': n_perm,
                     'seed': int(seed), 'min_set_size': int(min_set_size),
                     'contrast_mode': contrast_mode, 'min_relabelings': int(min_relabelings),
                     'engine': 'donor differences within samples; '
                               + ('CAMERA' if len(few) == len(plans) else
                                  'relabelling mouse by mouse' + (' or CAMERA' if few else '')),
                     'block_correlation': {p['comparison']: rho for p in plans}
                     if block is not None else {},
                     **{k: v for k, v in features.items()
                        if k in ('feature_types', 'marker_readout', 'min_marker_events',
                                 'min_parent_events', 'exclude_gating_markers')}},
        'library': dict(library_info or {}), 'samples': list(used), 'group_vec': vec,
        'comparisons': [list(p['names']) for p in plans], 'blocked': blocked,
        'notes': notes + prep['notes'], 'features': meta, 'hygiene': prep['hygiene'],
        'matches': prep['matches'], 'states': states, 'members': pd.DataFrame(member_rows),
        'ranks': pd.concat(rank_frames, ignore_index=True),
        'sets': [dict(s) for s in sets], 'cell_types': dict(prep['cell_types']),
        'seconds': round(time.perf_counter() - t_start, 2)}
