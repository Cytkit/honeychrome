"""
differential_stats.py — differential testing between sample groups
===================================================================

Shared engine for group comparisons of per-sample features: cluster or
gated-population frequencies, raw counts, and per-population marker
intensities. Used by the Honeycluster and Automated Gating plugins.

* ``run_moderated`` — moderated linear model per feature (``moderated_stats``:
  least squares, empirical Bayes variance moderation after Smyth 2004).
* ``run_glm_counts`` — negative-binomial GLM per feature on raw counts, with
  a log library-size offset. The offset is the sample's total by default, or
  a per-feature denominator (e.g. each population's parent count). Two
  tests: ``'wald'`` (per-feature Cameron–Trivedi dispersion, Wald z) and
  ``'ql'`` (quasi-likelihood F test after Lund et al. 2012 and edgeR's
  glmQLFit: a negative-binomial dispersion that trends with abundance,
  each feature's taken from the features of similar mean count, then a
  per-feature quasi-dispersion moderated by empirical Bayes). With
  ``'ql'`` each comparison is fitted on the samples of its two groups
  only, with the dispersions estimated once on every sample, so groups
  that vary more or less than the rest (e.g. tissues with fewer cells) do
  not set another comparison's noise level.
  For small counts each unit deviance is rescaled, and its residual
  degrees of freedom set, by how far its mean and variance depart from
  their large-count values (after edgeR v4, Chen et al. 2024), which keeps
  the test calibrated for features with few events per sample;
  observations fitted exactly as zero carry no degrees of freedom. The
  reported log fold change comes from a fit with edgeR's prior count, so a
  group with no events gives a finite estimate.
* ``run_moderated`` with ``weights='capped'`` — for counts out of library
  sizes that differ a lot between samples (e.g. FlowCode tissues of 40 and
  4,000 barcoded cells). Each comparison is fitted on its own two groups,
  on log2 odds with a prior count that is the same share of every sample
  (edgeR's scaling of the prior count), and each observation is weighted
  by the inverse of its counting (binomial) variance plus one variance
  between samples shared by the whole experiment. The shared variance is
  the median, over the comparisons whose groups are deep enough for
  counting noise not to dominate, of each comparison's residual variance
  beyond counting; it caps the weight of a deep sample at what samples
  actually agree to, so an expanded clone in one mouse is not taken as
  precise.
* ``library_sizes`` — effective library sizes for compositional data:
  the totals, a robust (trimmed) rescaling that a few dominant features
  cannot move, or the totals of chosen control features.
* ``apply_significance`` — TREAT p-values (McCarthy & Smyth 2009),
  Benjamini–Hochberg FDR pooled over every comparison or within each, and
  optional two-stage testing of markers within clusters (Benjamini &
  Bogomolov 2014).

Every test builds one design matrix: an intercept, one indicator per
non-baseline group, optional pairing (blocking) levels, and optional
adjustment covariates — columns the caller marks numeric (age, CRP) enter
as centred continuous terms, all others as treatment-coded factors.

Several samples from one individual enter in one of two ways
(``resolve_pairing``):

* fixed pairing — one design column per individual, so groups are
  compared within individuals (before/after, two populations sorted from
  one animal). Needs individuals with samples in more than one group.
* a random effect — ``run_moderated(block_vec=)``: the individual's
  samples are correlated rather than given their own columns, after
  limma's duplicateCorrelation (``moderated_stats.block_correlation``).
  Used when each individual belongs to one group (e.g. four tissues of
  each knockout or wild-type mouse): the group difference is then judged
  against the variation between individuals, not between samples. The
  counts GLM has no random-effect form and is not run in this mode.

Frequency scales:

* ``log2_frequencies`` — log2 percentage of a total; differences are log2
  fold changes. Suited to rare clusters.
* ``logit_proportions`` — log2 odds of a population within its parent, with
  a prior count added to both the population and its complement. Suited to
  gated populations, whose fractions often sit near 0 or 1.

Both keep empty features finite with a prior count that is the same share
of every sample's denominator: half an event scaled by the denominator over
the mean denominator of the samples given (edgeR's scaling of the prior
count by library size; McCarthy, Chen & Smyth 2012). A population at 0% or
100% of its parent then has the same value in every sample whatever the
parent's size, so a difference in parent size between groups is not read as
a difference in frequency. ``share_prior=False`` adds half an event to
every sample instead.

Results carry the estimate's standard error and degrees of freedom, so a
threshold change re-derives p-values and significance without refitting.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from honeychrome.controller_components import moderated_stats as ms
from honeychrome.controller_components.user_errors import AnalysisInputError

log = logging.getLogger(__name__)

__all__ = [
    'build_contrasts', 'covariate_kind', 'missing_covariate_values',
    'covariate_frame', 'is_missing_value', 'comparison_parts', 'comparison_plan',
    'pairing_absorbed', 'build_design', 'log2_frequencies',
    'logit_proportions', 'sparse_features', 'run_moderated', 'run_glm_counts',
    'apply_significance', 'suggest_groupings_from_names', 'library_sizes',
    'pairing_nested', 'resolve_pairing',
    'COUNT_TESTS', 'NORMALISATIONS', 'MODERATED_WEIGHTS', 'PAIRING_MODES',
]

#: Counts tests offered by run_glm_counts(method=).
COUNT_TESTS = ('ql', 'wald')
#: Library-size methods offered by library_sizes(method=).
NORMALISATIONS = ('total', 'robust', 'control')
#: Observation weights offered by run_moderated(weights=).
MODERATED_WEIGHTS = (None, 'capped')
#: How the pairing variable enters the model (resolve_pairing): 'auto'
#: picks 'random' when every individual belongs to one group, else 'fixed'.
PAIRING_MODES = ('auto', 'fixed', 'random')
#: Capped weights: comparisons whose two groups have at least this many
#: events per feature in their median sample set the shared variance
#: between samples (shallower groups inflate it with counting noise).
CAP_MIN_EVENTS_PER_FEATURE = 9


# ---------------------------------------------------------------------------
# Groupings suggested from sample names
# ---------------------------------------------------------------------------

def suggest_groupings_from_names(
    sample_rel_paths: list[str],
    display_names: dict[str, str] | None = None,
    current_groups: dict[str, str] | None = None,
    separators: str = ' _',
) -> dict:
    """
    Scan sample names for repeated, delimiter-separated tokens that could
    serve as a Group or pairing/covariate column -- e.g. 'Mouse1_Spleen.fcs' / 'Mouse1_LN.fcs' / 'Mouse2_Spleen.fcs'
    suggests a 2-level Spleen/LN grouping field and a per-mouse pairing
    field, since 'Mouse1' recurs across two different tissue values.

    Tokenizes both the raw filename (Path(rel_path).name) and, when
    given, the experiment's display name for that sample (already
    FCS-keyword-derived when Settings -> Sample name source is
    'tubename'/'fil' -- see experiment_model.py) -- so no separate FCS
    keyword read is needed here.

    ``separators`` holds the characters that split a name into fields (the
    app passes Settings -> Sample name separators; spaces and underscores by
    default). A space stands for any whitespace. Any other character stays
    part of its field, so a mouse tag such as 'LSRB31.3a' is one field unless
    '.' is a separator. With no separators each name is a single field.

    Names are compared position by position over their leading fields:
    the longest field count that at least 90% of the names reach (names
    often end in a varying folder or panel suffix), or the most common
    field count when that covers more names. Names with fewer fields are
    reported under 'irregular_samples' and excluded from every suggestion.

    The group is the field with the fewest distinct values (2-8). A field is
    a pairing variable when each of its values occurs at most once per group
    value and recurs across group values (one sample per mouse per tissue);
    other repeated fields are covariates.

    With ``current_groups`` ({sample: group}, at least two groups) the
    samples already have groups: no group is suggested from the names, and
    pairing is judged against the current groups, so a donor number shared
    by two tissues of one donor is offered as the pairing variable.
    Samples without a group take no part in that judgement.

    Returns:
        {
            'suggestions': [
                {
                    'field_name':  str,   -- e.g. 'Name field 2 of 3 (filename)'
                    'source':      'filename' | 'display_name',
                    'position':    int,
                    'values':      dict[sample_rel_path, str],
                    'n_distinct':  int,
                    'examples':    list[str],   -- up to 5 distinct values
                    'role_guess':  'group' | 'pairing' | 'covariate',
                },
                ...
            ],
            'irregular_samples': list[str],  -- rel paths excluded from all suggestions
            'judged_against_groups': bool,   -- pairing judged against current_groups
        }
    Returns {'suggestions': [], 'irregular_samples': [...]} if no usable
    pattern is found (e.g. fewer than 2 samples, or every position is
    either constant or fully unique).
    """
    import re
    from collections import Counter

    split_chars = ''.join(r'\s' if c.isspace() else re.escape(c) for c in dict.fromkeys(separators or ''))
    splitter = re.compile(f'[{split_chars}]+') if split_chars else None

    def _tokenize(name: str) -> list[str]:
        stem = re.sub(r'\.fcs$', '', Path(name).name, flags=re.IGNORECASE)
        if splitter is None:
            return [stem] if stem else []
        return [t for t in splitter.split(stem) if t]

    sources: list[tuple[str, dict[str, list[str]]]] = []

    filename_tokens = {sp: _tokenize(Path(sp).name) for sp in sample_rel_paths}
    sources.append(('filename', filename_tokens))

    if display_names:
        display_tokens = {
            sp: _tokenize(display_names[sp])
            for sp in sample_rel_paths if sp in display_names
        }
        # Only worth treating as a separate source if it actually differs
        # from the filename tokenization for at least one sample --
        # otherwise it's the same information twice (plain-filename mode).
        if any(display_tokens.get(sp) != filename_tokens.get(sp) for sp in display_tokens):
            sources.append(('display_name', display_tokens))

    all_suggestions = []
    irregular_all: set[str] = set()
    given = {sp: g for sp, g in (current_groups or {}).items() if g and sp in sample_rel_paths}
    use_given = len(set(given.values())) >= 2

    for source_label, tokens_by_sample in sources:
        if len(tokens_by_sample) < 2:
            continue
        lengths = Counter(len(v) for v in tokens_by_sample.values())
        modal_length, modal_count = lengths.most_common(1)[0]
        n_names = len(tokens_by_sample)
        leading = max((n for n in lengths
                       if sum(c for m, c in lengths.items() if m >= n) >= 0.9 * n_names), default=0)
        n_leading = sum(c for m, c in lengths.items() if m >= leading)
        if leading and n_leading > modal_count:
            field_count = leading
            regular = {sp: toks[:leading] for sp, toks in tokens_by_sample.items() if len(toks) >= leading}
        else:
            field_count = modal_length
            regular = {sp: toks for sp, toks in tokens_by_sample.items() if len(toks) == modal_length}
        irregular = set(tokens_by_sample) - set(regular)
        irregular_all |= irregular
        n_samples = len(regular)
        if n_samples < 2 or field_count == 0:
            continue

        candidates = []
        for pos in range(field_count):
            values = {sp: toks[pos] for sp, toks in regular.items()}
            n_distinct = len(set(values.values()))
            if n_distinct <= 1 or n_distinct >= n_samples:
                continue  # constant, or no repeats at all -- not usable
            candidates.append((pos, values, n_distinct))

        if not candidates:
            continue

        # Primary "group" candidate: smallest distinct count within a
        # sane range for a comparison group (2-8 levels).
        group_candidates = [c for c in candidates if 2 <= c[2] <= 8]
        primary = min(group_candidates, key=lambda c: c[2]) if group_candidates else None
        if use_given:
            primary = (None, given, len(set(given.values())))

        for pos, values, n_distinct in sorted(candidates, key=lambda c: c[2]):
            if primary is not None and pos == primary[0]:
                role = 'group'
            elif primary is not None:
                # Against the group: a pairing value occurs at most once per
                # group value (one sample per mouse per tissue) and recurs
                # across group values; a value repeated within a group value
                # (a cohort or batch) or nested in one group value is a
                # covariate.
                _, group_values, _ = primary
                judged = {sp: v for sp, v in values.items() if sp in group_values}
                pairs = Counter((v, group_values[sp]) for sp, v in judged.items())
                co_occurrence: dict[str, set[str]] = {}
                for sp, v in judged.items():
                    co_occurrence.setdefault(v, set()).add(group_values[sp])
                crosses = sum(1 for s in co_occurrence.values() if len(s) >= 2)
                once = bool(pairs) and max(pairs.values()) == 1
                role = 'pairing' if once and crosses > len(co_occurrence) / 2 else 'covariate'
            else:
                role = 'covariate'

            distinct_vals = sorted(set(values.values()))
            all_suggestions.append({
                'field_name': f"Name field {pos + 1} of {field_count} ({source_label})",
                'source': source_label,
                'position': pos,
                'values': values,
                'n_distinct': n_distinct,
                'examples': distinct_vals[:5],
                'role_guess': role,
            })

    # Group suggestions first, then pairing, then covariate; smallest
    # n_distinct first within each role.
    role_order = {'group': 0, 'pairing': 1, 'covariate': 2}
    all_suggestions.sort(key=lambda s: (role_order[s['role_guess']], s['n_distinct']))

    return {'suggestions': all_suggestions, 'irregular_samples': sorted(irregular_all),
            'judged_against_groups': use_given}


# ---------------------------------------------------------------------------
# Contrasts
# ---------------------------------------------------------------------------

def build_contrasts(group_names: list[str], mode: str,
                    reference: str | None) -> list[tuple[str, str]]:
    """
    Returns the list of (baseline, other) pairs to test.

    mode='reference': (reference, other) for every OTHER qualifying group —
        one joint fit, multiple coefficients.
    mode='pairwise':  every unique pair among group_names, in group_names
        order — each pair gets its own independent fit.
    """
    if mode == 'reference':
        if reference not in group_names:
            raise AnalysisInputError(
                f"Reference group {reference!r} is not one of the groups "
                f"qualifying for this run ({group_names!r})."
            )
        return [(reference, g) for g in group_names if g != reference]
    elif mode == 'pairwise':
        pairs = []
        for i, g1 in enumerate(group_names):
            for g2 in group_names[i + 1:]:
                pairs.append((g1, g2))
        return pairs
    else:
        raise ValueError(f"contrast_mode must be 'reference' or 'pairwise', got {mode!r}")


# ---------------------------------------------------------------------------
# Design matrix and covariates
# ---------------------------------------------------------------------------

#: Covariate values read as "no value" (any case), besides a blank cell.
MISSING_WORDS = frozenset({'na', 'n/a', 'n.a.', 'nan', 'none', 'null', 'missing', '#n/a',
                           '-', '--', '.', 'not applicable'})
#: Fewest samples per group a comparison keeps after samples without a
#: covariate value are left out.
MIN_COMPARISON_SAMPLES = 3


def is_missing_value(value) -> bool:
    """True for a blank cell, None/NaN, or a word such as 'NA', 'n/a' or '-'
    (MISSING_WORDS). 'Unknown' is a value: Check table offers to change it to NA."""
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    text = str(value).strip()
    return not text or text.lower() in MISSING_WORDS


def _is_numeric_column(values) -> bool:
    """True when every value that is not missing parses as a finite float."""
    seen = False
    for v in values:
        if is_missing_value(v):
            continue
        text = str(v).strip()
        try:
            if not np.isfinite(float(text)):
                return False
        except ValueError:
            return False
        seen = True
    return seen


def covariate_kind(values) -> str:
    """'numeric' when every filled value is a number (so the column can be
    used as a continuous covariate), else 'categorical'."""
    return 'numeric' if _is_numeric_column(values) else 'categorical'


def missing_covariate_values(covariates: pd.DataFrame | None, sample_ids: list[str],
                             names: list[str]) -> dict[str, list[str]]:
    """
    {covariate name: [sample ids with no value]} for each of ``names`` that
    is missing (blank, or NA and the like; see is_missing_value) for at least
    one sample in ``sample_ids``. ``covariates`` is indexed by sample id, one
    column per covariate.
    """
    missing: dict[str, list[str]] = {}
    cov = covariates
    for name in names:
        bad = [
            sid for sid in sample_ids
            if cov is None or name not in cov.columns or sid not in cov.index
            or is_missing_value(cov.loc[sid, name])
        ]
        if bad:
            missing[name] = bad
    return missing


def covariate_frame(covariates: pd.DataFrame | None, sample_ids: list[str],
                    names: list[str],
                    numeric: Iterable[str] | None = None,
                    allow_missing: bool = False) -> pd.DataFrame | None:
    """
    Adjustment covariates for ``sample_ids`` (rows in that order). Columns
    named in ``numeric`` are returned as floats and enter the design as
    continuous terms; every other column is returned as strings and enters
    as a factor. With ``numeric=None`` a column is numeric when all of its
    values are numbers.

    With ``allow_missing`` a sample without a value (see is_missing_value)
    gets None (NaN in a numeric column); run_moderated and run_glm_counts
    then resolve the missing values comparison by comparison
    (comparison_parts). Otherwise a missing value raises.

    Returns None when ``names`` is empty. Raises RuntimeError if a sample
    lacks a value (without ``allow_missing``), or a column named in
    ``numeric`` holds a value that is not a number.
    """
    names = [n for n in names if n]
    if not names:
        return None
    missing = missing_covariate_values(covariates, sample_ids, names)
    if missing and not allow_missing:
        detail = "; ".join(
            f"'{name}': " + ", ".join(Path(r).stem for r in rels[:5])
            + (" …" if len(rels) > 5 else "")
            for name, rels in missing.items()
        )
        raise AnalysisInputError(f"Adjustment covariates have missing values — {detail}")
    def _cell(sid, name):
        if covariates is None or name not in covariates.columns or sid not in covariates.index:
            return None
        value = covariates.loc[sid, name]
        return None if is_missing_value(value) else str(value).strip()

    columns = {name: [_cell(sid, name) for sid in sample_ids] for name in names}
    if numeric is None:
        as_numeric = {n for n in names
                      if covariate_kind([v for v in columns[n] if v is not None]) == 'numeric'}
    else:
        as_numeric = set(names) & set(numeric)
    for name in sorted(as_numeric):
        bad = [sid for sid, v in zip(sample_ids, columns[name])
               if v is not None and not _is_numeric_column([v])]
        if bad:
            raise AnalysisInputError(
                f"Covariate '{name}' is set to numeric but has values that are not "
                "numbers for: " + ", ".join(Path(r).stem for r in bad[:5])
                + (" …" if len(bad) > 5 else "")
                + ". Untick 'Numeric' for this covariate or correct the values.")
        columns[name] = [np.nan if v is None else float(v) for v in columns[name]]
    return pd.DataFrame(columns, index=list(sample_ids))


def comparison_parts(group_vec: list[str], contrasts: list[tuple[str, str]],
                     covariates: pd.DataFrame | None,
                     min_per_group: int = MIN_COMPARISON_SAMPLES,
                     pairing_vec: list[str] | None = None) -> list[dict]:
    """
    How each comparison is fitted on its own samples: when covariates have
    missing values (None/NaN, from covariate_frame(allow_missing=True)), or
    when the pairing does not link the groups of every comparison.

    For each (base, other): a covariate with no value for any sample of one
    of the two groups is left out of that comparison's model; then samples
    of the two groups without a value for a remaining covariate are left out
    of that comparison. A comparison with fewer than ``min_per_group``
    samples left in a group is not tested. With ``pairing_vec``, a
    comparison whose two groups share no pairing value (no donor has samples
    in both, e.g. healthy donors against patients) is fitted without
    pairing. Samples without a pairing value carry a level of their own
    ('__unpaired_<sample>'): they count towards the group difference but
    not towards the within-pair comparison.

    Returns, per contrast, {'contrast', 'mask' (rows of the two groups kept),
    'covariates' (those rows and the kept columns, or None), 'tested',
    'paired' (fit with the pairing), 'notes' (plain-language lines for the
    results)}.
    """
    groups = np.asarray(group_vec, dtype=object)
    if covariates is None:
        missing = np.zeros((len(group_vec), 0), dtype=bool)
        names, index = [], []
    else:
        missing = covariates.isna().to_numpy()
        names = list(covariates.columns)
        index = list(covariates.index)
    parts = []
    for base, other in contrasts:
        label = f"{other} vs {base}"
        in_pair = (groups == base) | (groups == other)
        notes, kept = [], []
        for j, name in enumerate(names):
            empty = [g for g in (base, other) if missing[groups == g, j].all()]
            if empty:
                notes.append(f"{label}: '{name}' was left out of the model (no value for any "
                             f"{' or '.join(empty)} sample).")
            else:
                kept.append(j)
        mask = in_pair.copy()
        for j in kept:
            gone = mask & missing[:, j]
            if gone.any():
                shown = [Path(str(index[i])).stem for i in np.flatnonzero(gone)]
                notes.append(f"{label}: {len(shown)} sample(s) without a value for "
                             f"'{names[j]}' were left out: " + ", ".join(shown[:5])
                             + (" …" if len(shown) > 5 else "") + ".")
                mask &= ~missing[:, j]
        n_base, n_other = int((groups[mask] == base).sum()), int((groups[mask] == other).sum())
        tested = min(n_base, n_other) >= min_per_group
        if not tested:
            notes.append(f"{label} was not tested: {n_other} + {n_base} samples are left after "
                         f"leaving out missing covariate values (needs {min_per_group} per group).")
        rows = np.flatnonzero(mask)
        sub = covariates.iloc[rows, kept] if kept else None
        paired = pairing_vec is not None
        if paired and tested:
            sub_groups = list(groups[rows])
            sub_pairing = [pairing_vec[i] for i in rows]
            try:
                build_design(sub_groups, base, None, sub)
            except RuntimeError:
                pass  # a covariate problem; reported when the comparison is fitted
            else:
                try:
                    build_design(sub_groups, base, sub_pairing, sub)
                except RuntimeError:
                    paired = False
                    notes.append(f"{label} was fitted without pairing: no pairing value has "
                                 "samples in both groups. A random individual effect keeps "
                                 "the individual in the model in this case.")
            if paired:
                unpaired = sum(1 for p in sub_pairing if str(p).startswith('__unpaired_'))
                if unpaired:
                    notes.append(f"{label}: {unpaired} sample(s) without a pairing value are "
                                 "unpaired.")
                notes.extend(_absorbed_note(name, label)
                             for name in pairing_absorbed(sub, sub_pairing))
        parts.append({'contrast': (base, other), 'mask': mask, 'covariates': sub,
                      'tested': tested, 'paired': paired, 'notes': notes})
    return parts


def comparison_plan(group_vec: list[str], contrasts: list[tuple[str, str]],
                    pairing_vec: list[str] | None, covariates: pd.DataFrame | None,
                    mode: str) -> list[dict] | None:
    """None when the usual fit works: no missing covariate value and, with
    pairing, a design that links the groups (in 'reference' mode over every
    group at once). Otherwise each comparison's own fit (comparison_parts)."""
    missing = _has_missing(covariates)
    if not missing and pairing_vec is None:
        return None
    parts = comparison_parts(group_vec, contrasts, covariates, pairing_vec=pairing_vec)
    if missing or any(p['tested'] and not p['paired'] for p in parts):
        return parts
    if mode == 'reference':
        try:
            build_design(group_vec, contrasts[0][0], pairing_vec, covariates)
        except RuntimeError:
            return parts
    return None


def _has_missing(covariates: pd.DataFrame | None) -> bool:
    return covariates is not None and bool(covariates.isna().to_numpy().any())


def pairing_absorbed(covariates: pd.DataFrame | None,
                     pairing_vec: list[str] | None) -> list[str]:
    """
    Covariates that take a single value within every pairing level
    (missing values aside), e.g. the age shared by two tissues of one
    donor. With pairing in the design such a covariate is already
    accounted for — its column lies in the span of the pairing indicators —
    so build_design leaves it out instead of reporting a rank-deficient
    design. Rows of ``covariates`` align with ``pairing_vec``.
    """
    if covariates is None or pairing_vec is None or not len(covariates.columns):
        return []
    levels = np.array([str(p) for p in pairing_vec], dtype=object)
    absorbed = []
    for name in covariates.columns:
        column = covariates[name].reset_index(drop=True)
        if column.nunique(dropna=True) < 2:
            continue
        if (column.groupby(levels).nunique(dropna=True) <= 1).all():
            absorbed.append(name)
    return absorbed


def _absorbed_note(name: str, label: str = '') -> str:
    text = (f"'{name}' is the same within every pairing level, so the pairing already "
            "accounts for it; it was left out of the model.")
    return f"{label}: {text}" if label else text


def _fit_by_comparison(parts, fit, group_vec, pairing_vec, finish):
    """Fit each comparison on its own samples, covariates and pairing
    (comparison_plan), stack the results, then ``finish`` them
    (significance). ``fit(rows, groups, contrast, pairing, covariates)``
    returns one table. The plain-language notes are kept in the result's
    ``attrs['notes']``, and the fits' notes on a random individual effect in
    ``attrs['block_notes']``."""
    frames, notes, block_notes = [], [], []
    for part in parts:
        notes.extend(part['notes'])
        if not part['tested']:
            continue
        rows = np.flatnonzero(part['mask'])
        pairing = ([pairing_vec[i] for i in rows]
                   if pairing_vec is not None and part['paired'] else None)
        frame = fit(rows, [group_vec[i] for i in rows], part['contrast'], pairing,
                    part['covariates'])
        block_notes.extend(frame.attrs.get('block_notes', []))
        frames.append(frame)
    for note in notes:
        log.info("comparison fitted on its own: %s", note)
    if not frames:
        raise AnalysisInputError("No comparison could be tested after leaving out missing covariate "
                                 "values. " + " ".join(notes))
    combined = finish(pd.concat(frames, ignore_index=True))
    combined.attrs['notes'] = notes
    if block_notes:
        combined.attrs['block_notes'] = block_notes
    return combined


def _pairing_level_label(level: str) -> str:
    """Display form of a pairing level; samples without a value carry the
    level '__unpaired_<sample>'."""
    if level.startswith('__unpaired_'):
        return f"sample {Path(level[len('__unpaired_'):]).stem}"
    return repr(level)


def _pairing_confounded_message(group_vec: list[str], pairing_vec: list[str]) -> str:
    """
    Plain-language reason that pairing makes the design rank-deficient.

    With an intercept, group indicators and pairing indicators, the design
    is full rank exactly when the groups are linked to one another through
    shared pairing levels. It fails when no two samples share a level, when
    every level lies within a single group (pairing nested in group, e.g.
    each mouse has one genotype), or when the groups split into sets that
    share no levels.
    """
    level_groups: dict[str, list[str]] = {}
    level_n: dict[str, int] = {}
    for g, p in zip(group_vec, pairing_vec):
        gs = level_groups.setdefault(p, [])
        if g not in gs:
            gs.append(g)
        level_n[p] = level_n.get(p, 0) + 1

    if all(n == 1 for n in level_n.values()):
        return (
            "Pairing can't be used for this comparison: no two samples share a "
            "pairing value, so there is nothing to pair. Check the pairing values "
            "for missing entries or spelling differences, or switch pairing off."
        )

    if all(len(gs) == 1 for gs in level_groups.values()):
        named = [p for p in level_groups if not p.startswith('__unpaired_')]
        example = sorted(named or level_groups, key=lambda p: (-level_n[p], p))[0]
        return (
            "Pairing can't be used for this comparison: every pairing value has "
            "samples in only one group (for example, all samples of "
            f"{_pairing_level_label(example)} are in {level_groups[example][0]!r}). "
            "Pairing compares the groups within each pairing value, such as before "
            "and after samples from one donor, or two cell populations sorted from "
            "the same animal, so each value needs samples in more than one group. "
            "Here the pairing value already decides the group, so pairing would "
            "remove the very difference being tested. "
            "Enter the individual as a random effect instead, or switch pairing off. "
            "Adjustment covariates, such as tissue, can stay. Without pairing, several "
            "samples from one individual are counted as independent, which overstates "
            "the sample size; a random individual effect avoids this."
        )

    groups = list(dict.fromkeys(group_vec))
    parent = {g: g for g in groups}

    def _root(g: str) -> str:
        while parent[g] != g:
            g = parent[g]
        return g

    for gs in level_groups.values():
        for g in gs[1:]:
            parent[_root(g)] = _root(gs[0])
    sets: dict[str, list[str]] = {}
    for g in groups:
        sets.setdefault(_root(g), []).append(g)
    if len(sets) > 1:
        described = " and ".join(
            "(" + ", ".join(repr(g) for g in members) + ")" for members in sets.values()
        )
        return (
            "Pairing can't be used for this comparison: the groups fall into sets "
            f"that share no pairing values: {described}. Pairing compares groups "
            "within each pairing value, so groups in different sets can't be "
            "compared. Give these groups shared pairing values, leave the separate "
            "set out of the test, or switch pairing off."
        )
    return "The design is rank-deficient with the pairing variable."


def pairing_nested(group_vec: list[str], pairing_vec: list[str]) -> bool:
    """True when every pairing value with more than one sample lies within
    one group (each mouse has one genotype) and at least one value has
    several samples: the individuals carry repeated samples but no
    within-individual group comparison."""
    level_groups: dict[str, set] = {}
    level_n: dict[str, int] = {}
    for g, p in zip(group_vec, pairing_vec):
        level_groups.setdefault(p, set()).add(g)
        level_n[p] = level_n.get(p, 0) + 1
    repeated = [p for p, n in level_n.items() if n > 1]
    return bool(repeated) and all(len(level_groups[p]) == 1 for p in repeated)


def resolve_pairing(group_vec: list[str], pairing_vec: list[str] | None,
                    mode: str = 'auto') -> tuple[list[str] | None, list[str] | None, str]:
    """
    How the pairing variable enters the model: returns (pairing_vec for a
    fixed pairing term, block_vec for a random effect, 'fixed' | 'random' |
    ''). Exactly one of the two vectors is set, or neither without pairing.

    'auto': a random effect when the individuals are nested in the groups
    (pairing_nested), so the fixed term would remove the group difference;
    fixed pairing otherwise. 'fixed' and 'random' force the choice.
    """
    if pairing_vec is None:
        return None, None, ''
    if mode not in PAIRING_MODES:
        raise ValueError(f"pairing mode must be one of {PAIRING_MODES}, got {mode!r}")
    if mode == 'random' or (mode == 'auto' and pairing_nested(group_vec, pairing_vec)):
        return None, list(pairing_vec), 'random'
    return list(pairing_vec), None, 'fixed'


def build_design(group_vec: list[str], baseline: str,
                 pairing_vec: list[str] | None = None,
                 covariates: pd.DataFrame | None = None):
    """
    Treatment-coded design matrix.

    Columns, in order: intercept; one indicator per non-baseline group (in
    order of first appearance); one indicator per pairing level except the
    first in sorted order; then each covariate — numeric columns centred,
    categorical columns as indicators for every level except the first in
    sorted order. A column is numeric when it has a numeric dtype (see
    covariate_frame()); string columns are always categorical. Covariates
    that are constant over these samples are dropped, and so, with pairing,
    are covariates constant within every pairing level (pairing_absorbed).

    Returns (X, column_names, group_columns) where group_columns maps each
    non-baseline group to its column index. Raises RuntimeError naming the
    term that makes the design rank-deficient.
    """
    n = len(group_vec)
    cols = [np.ones(n)]
    names = ['(Intercept)']
    group_cols: dict[str, int] = {}
    for g in dict.fromkeys(group_vec):
        if g == baseline:
            continue
        group_cols[g] = len(cols)
        cols.append(np.array([1.0 if x == g else 0.0 for x in group_vec]))
        names.append(f"group[{g}]")
    if baseline not in group_vec:
        raise AnalysisInputError(f"Baseline group {baseline!r} has no samples in this comparison.")

    def _rank_ok() -> bool:
        return np.linalg.matrix_rank(np.column_stack(cols)) == len(cols)

    if pairing_vec is not None:
        levels = sorted(set(pairing_vec))
        for lvl in levels[1:]:
            cols.append(np.array([1.0 if x == lvl else 0.0 for x in pairing_vec]))
            names.append(f"pair[{lvl}]")
        if not _rank_ok():
            raise AnalysisInputError(_pairing_confounded_message(group_vec, pairing_vec))

    if covariates is not None:
        absorbed = set(pairing_absorbed(covariates, pairing_vec))
        for name in covariates.columns:
            values = covariates[name].tolist()
            if len(set(values)) < 2:
                log.info("covariate %r is constant over these samples — dropped", name)
                continue
            if name in absorbed:
                log.info("covariate %r is constant within every pairing level — accounted "
                         "for by the pairing", name)
                continue
            added = []
            if pd.api.types.is_numeric_dtype(covariates[name]):
                x = np.array([float(v) for v in values])
                added.append((x - x.mean(), f"{name}"))
            else:
                for lvl in sorted(set(values))[1:]:
                    added.append((np.array([1.0 if v == lvl else 0.0 for v in values]),
                                  f"{name}[{lvl}]"))
            for col, label in added:
                cols.append(col)
                names.append(label)
            if not _rank_ok():
                raise AnalysisInputError(
                    f"Covariate '{name}' is confounded with group or pairing in this "
                    "comparison (e.g. every sample of one group shares one level). "
                    "Remove it from the adjustment list."
                )

    X = np.column_stack(cols)
    if not _rank_ok():
        raise AnalysisInputError("The design matrix is rank-deficient.")
    return X, names, group_cols


def _subset_rows(values, mask):
    return None if values is None else [v for v, m in zip(values, mask) if m]


# ---------------------------------------------------------------------------
# Frequency scales
# ---------------------------------------------------------------------------

def _share_prior(denominators: np.ndarray, mean_denominator=None) -> np.ndarray:
    """
    Prior counts that are the same share of every denominator: 0.5 ·
    denominator / mean denominator, half an event at the mean. The mean is
    taken down each column (over the samples) of the positive, finite
    denominators, or given as ``mean_denominator`` (one number, or one per
    column) to put other samples on the scale of a fitted set. A
    denominator that is not positive gives NaN.
    """
    d = np.asarray(denominators, dtype=float)
    usable = np.isfinite(d) & (d > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        if mean_denominator is None:
            mean = np.where(usable, d, 0.0).sum(axis=0) / usable.sum(axis=0)
        else:
            mean = np.asarray(mean_denominator, dtype=float)
        return np.where(usable, 0.5 * d / mean, np.nan)


def log2_frequencies(counts_df: pd.DataFrame, totals, share_prior: bool = True,
                     mean_total: float | None = None) -> pd.DataFrame:
    """
    log2 of each feature's percentage of the sample's events,
    log2((count + p) / (total + 2p) · 100). Differences on this scale are
    log2 fold changes of frequency.

    The prior count p keeps empty features finite. It is the same share of
    every sample, p = 0.5 · total / mean total over the samples given (or
    ``mean_total``, to put other samples on the scale of a fitted set), so
    an empty feature has the same value in every sample. With
    ``share_prior=False`` p is half an event in every sample:
    log2((count + 0.5) / (total + 1) · 100).
    """
    totals = np.asarray(totals, dtype=float)[:, None]
    counts = counts_df.values.astype(float)
    if share_prior:
        prior = _share_prior(totals, mean_total)
        with np.errstate(invalid='ignore', divide='ignore'):
            vals = np.log2((counts + prior) / (totals + 2.0 * prior) * 100.0)
    else:
        vals = np.log2((counts + 0.5) / (totals + 1.0) * 100.0)
    return pd.DataFrame(vals, index=counts_df.index, columns=counts_df.columns)


def logit_proportions(counts_df: pd.DataFrame, denominators_df: pd.DataFrame,
                      share_prior: bool = True, mean_denominator=None) -> pd.DataFrame:
    """
    Empirical log2 odds of each feature within its own denominator,
    log2((count + p) / (denominator − count + p)). Differences on this
    scale are log2 odds ratios.

    ``denominators_df`` has the same shape, index and columns as
    ``counts_df`` (e.g. each population's parent count per sample). The
    prior count p, added to both the population and its complement, keeps
    0% and 100% finite. It is the same share of every sample's denominator,
    p = 0.5 · denominator / the feature's mean denominator over the samples
    given (or ``mean_denominator``: one number, or one per feature), so 0%
    and 100% are ∓log2(1 + 2 · mean) in every sample whatever the
    denominator. A denominator of 0 gives NaN.

    With ``share_prior=False`` p is half an event, and a zero count maps to
    -log2(2 · denominator + 1), a function of the denominator alone: where
    the groups' denominators differ, features that are empty in (nearly)
    every sample then show a spurious group difference.
    """
    counts = counts_df.values.astype(float)
    denom = denominators_df.reindex(index=counts_df.index,
                                    columns=counts_df.columns).values.astype(float)
    if np.any(counts > denom):
        raise ValueError("A population count exceeds its denominator.")
    if share_prior:
        prior = _share_prior(denom, mean_denominator)
        with np.errstate(invalid='ignore', divide='ignore'):
            vals = np.log2((counts + prior) / (denom - counts + prior))
    else:
        vals = np.log2((counts + 0.5) / (denom - counts + 0.5))
    return pd.DataFrame(vals, index=counts_df.index, columns=counts_df.columns)


def sparse_features(counts_df: pd.DataFrame, min_samples: int) -> list[str]:
    """
    Features whose count is above zero in fewer than ``min_samples`` samples,
    in column order. NaN counts (samples where the feature was not measured)
    are not above zero.

    With so few observations the fitted difference between groups reflects
    the pseudo-count and the denominators rather than the biology, and the
    features distort the variance prior shared by the rest. Drop them
    before run_moderated() or run_glm_counts().
    """
    nonzero = (counts_df.fillna(0.0) > 0).sum(axis=0)
    return [f for f in counts_df.columns if nonzero[f] < min_samples]


# ---------------------------------------------------------------------------
# Library sizes for compositional counts
# ---------------------------------------------------------------------------

ROBUST_TRIM = 0.2
_ROBUST_ITERATIONS = 4


def _geometric_unit(factors: np.ndarray) -> np.ndarray:
    """Factors rescaled to geometric mean 1; non-finite or non-positive → 1."""
    f = np.where(np.isfinite(factors) & (factors > 0), factors, 1.0)
    return f / np.exp(np.mean(np.log(f)))


def _robust_factors(counts: np.ndarray, totals: np.ndarray, trim: float) -> np.ndarray:
    """
    Trimmed ratio-of-sums scaling factor per sample. The reference is the
    per-feature median of the samples' scaled proportions. Per sample, the
    features whose log ratio to the reference lies in the [trim, 1 − trim]
    quantiles give the factor as (their observed events) / (their expected
    events). Zero counts take part, so small samples are not inflated (as a
    median of ratios over positive counts is). NaN counts are left out.
    """
    f = np.ones(counts.shape[0])
    for _ in range(_ROBUST_ITERATIONS):
        with np.errstate(divide='ignore', invalid='ignore'):
            scaled = counts / (totals * f)[:, None]
        ref = np.nanmedian(np.where(np.isfinite(scaled), scaled, np.nan), axis=0)
        ref = np.where(np.isfinite(ref), ref, 0.0)
        if ref.sum() <= 0:
            return np.ones(counts.shape[0])
        ref = ref / ref.sum()
        new = np.ones(counts.shape[0])
        for s in range(counts.shape[0]):
            use = (ref > 0) & np.isfinite(counts[s])
            if use.sum() < 3 or totals[s] <= 0:
                continue
            expected = totals[s] * f[s] * ref[use]
            ratio = np.log((counts[s, use] + 0.5) / (expected + 0.5))
            lo, hi = np.quantile(ratio, [trim, 1.0 - trim])
            keep = (ratio >= lo) & (ratio <= hi)
            denom = totals[s] * ref[use][keep].sum()
            if denom > 0 and counts[s, use][keep].sum() > 0:
                new[s] = counts[s, use][keep].sum() / denom
        f = _geometric_unit(new)
    return f


def library_sizes(counts_df: pd.DataFrame, totals, method: str = 'total',
                  control: Iterable[str] | None = None,
                  trim: float = ROBUST_TRIM) -> np.ndarray:
    """
    Effective library size per sample (rows of counts_df), for the offset of
    run_glm_counts() or the totals of log2_frequencies().

    method:
      'total'   — the totals as given.
      'robust'  — totals × a trimmed ratio-of-sums factor (geometric mean 1).
                  One feature that dominates a sample (an expanded clone)
                  changes the total but not the factor.
      'control' — proportional to the summed counts of the ``control``
                  features (e.g. non-targeting barcodes), rescaled so the
                  factors relative to the totals have geometric mean 1.

    NaN counts (features not measured in a sample) are left out.
    """
    totals = np.asarray(totals, dtype=float)
    if method == 'total':
        return totals.copy()
    counts = counts_df.values.astype(float)
    if method == 'robust':
        return totals * _robust_factors(counts, totals, trim)
    if method == 'control':
        cols = [c for c in (control or []) if c in counts_df.columns]
        if not cols:
            raise ValueError("Control normalisation needs at least one control feature.")
        ctrl = np.nansum(counts_df[cols].values.astype(float), axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            factors = (ctrl + 0.5) / (totals + 1.0)
        return totals * _geometric_unit(factors)
    raise ValueError(f"method must be one of {NORMALISATIONS}, got {method!r}")


# ---------------------------------------------------------------------------
# Moderated linear model
# ---------------------------------------------------------------------------

_TOO_FEW_FEATURES = (
    "Only {n} feature(s) to test (need >= 3) for {other!r} vs {base!r}."
)


def block_note(correlation: float, n_estimated: int, label: str = '',
               name: str = 'individual') -> str:
    """Plain-language note on the random individual effect of a fit; *name*
    is the pairing variable (e.g. 'Mouse')."""
    if not np.isfinite(correlation):
        text = (f"{name} as a random effect: no feature had enough samples to estimate the "
                f"correlation within each {name}, so the samples were treated as independent.")
    else:
        text = (f"{name} as a random effect: samples of one {name} correlate by "
                f"{correlation:.2f} (consensus over {n_estimated} features).")
        if correlation <= 0:
            text += (" There is no shared individual effect, so this is the same as treating "
                     "the samples as independent.")
        elif correlation > 0.9:
            text += (" The samples of an individual are nearly identical; the individual, not "
                     "the sample, carries almost all of the information.")
    return f"{label}: {text}" if label else text


def _block_fit(expr: np.ndarray, X: np.ndarray, block_vec: list[str]):
    """lm_fit by generalised least squares with the consensus correlation
    within individuals (block_correlation), and that correlation's note."""
    bc = ms.block_correlation(expr, X, block_vec)
    rho = bc.consensus if np.isfinite(bc.consensus) else 0.0
    log.info("random individual effect: consensus correlation %.4g over %d features",
             bc.consensus, bc.n_estimated)
    return ms.gls_lm_fit(expr, X, block_vec, rho), bc


def _moderated_fit_contrasts(data_df: pd.DataFrame, group_vec: list[str],
                             contrasts: list[tuple[str, str]],
                             pairing_vec: list[str] | None,
                             covariates: pd.DataFrame | None,
                             too_few_hint: str = '',
                             block_vec: list[str] | None = None,
                             block_name: str = 'individual') -> pd.DataFrame:
    """
    One moderated fit over data_df's samples, read out for every contrast
    in ``contrasts`` (all sharing one baseline). Returns the stacked
    per-contrast tables with 'feature' and 'comparison' columns. With
    ``block_vec`` the individual is a random effect (generalised least
    squares, block_correlation); the note on its correlation is in
    ``attrs['block_notes']``.
    """
    base = contrasts[0][0]
    X, _names, group_cols = build_design(group_vec, base, pairing_vec, covariates)
    expr = data_df.values.T.astype(float)            # (features, samples)
    n_features = expr.shape[0]
    if n_features < 3:
        msg = _TOO_FEW_FEATURES.format(n=n_features, other=contrasts[0][1], base=base)
        raise AnalysisInputError(f"{msg} {too_few_hint}".strip())
    notes = []
    try:
        if block_vec is None:
            fit = ms.e_bayes(ms.lm_fit(expr, X))
        else:
            gls, bc = _block_fit(expr, X, block_vec)
            fit = ms.e_bayes(gls)
            label = f"{contrasts[0][1]} vs {base}" if len(contrasts) == 1 else ''
            notes.append(block_note(bc.consensus, bc.n_estimated, label, block_name))
    except ValueError as exc:
        raise AnalysisInputError(
            f"{exc} ({contrasts[0][1]!r} vs {base!r}). Too few features "
            "have enough observed samples to fit."
        ) from exc
    log.info("moderated fit: %d features, %d samples, d0=%.3g, s0²=%.3g",
             n_features, X.shape[0], fit.df_prior, fit.s2_prior)

    frames = []
    for b, other in contrasts:
        tt = ms.top_table(fit, group_cols[other])
        tt.insert(0, 'feature', list(data_df.columns))
        tt['comparison'] = f"{other} vs {b}"
        frames.append(tt)
    combined = pd.concat(frames, ignore_index=True)
    combined.attrs['block_notes'] = notes
    return combined


def _scaled_logits(counts: np.ndarray, library: np.ndarray) -> np.ndarray:
    """(features x samples) log2 odds of each count within its sample's
    library size, log2((c + p) / (L - c + p)), with a prior count p of half
    an event scaled by L over the mean library size, so the floor is the
    same share of every sample. NaN counts stay NaN, and a sample with a
    library size of 0 (no events, so no odds) is NaN throughout."""
    lib = np.asarray(library, dtype=float)
    with np.errstate(invalid='ignore', divide='ignore'):
        prior = 0.5 * lib / np.mean(lib)
        logits = np.log2((counts + prior) / (np.maximum(lib - counts, 0.0) + prior))
    return np.where(lib > 0, logits, np.nan)


def _counting_variance(counts: np.ndarray, library: np.ndarray) -> np.ndarray:
    """(features x samples) binomial variance of each observation's log2
    odds, 1 / (ln(2)^2 (c + 1/2)(L - c + 1/2) / (L + 1))."""
    lib = np.asarray(library, dtype=float)
    precision = (counts + 0.5) * (np.maximum(lib - counts, 0.0) + 0.5) / (lib + 1.0)
    return 1.0 / (precision * np.log(2.0) ** 2)


def _variance_beyond_counting(y: np.ndarray, v: np.ndarray, X: np.ndarray) -> float:
    """Median over features of the unweighted residual variance minus the
    feature's mean counting variance, at least 0."""
    fit = ms.lm_fit(y, X)
    with np.errstate(invalid='ignore'):
        excess = fit.sigma2 - np.nanmean(np.where(np.isfinite(y), v, np.nan), axis=1)
    ok = np.isfinite(excess) & (fit.df_residual > 0)
    return max(float(np.median(excess[ok])), 0.0) if ok.any() else 0.0


def _capped_fit_contrasts(counts_df: pd.DataFrame, library, group_vec: list[str],
                          contrasts: list[tuple[str, str]], pairing_vec: list[str] | None,
                          covariates: pd.DataFrame | None, too_few_hint: str = '') -> pd.DataFrame:
    """
    The capped-weights moderated fit (module docstring): every comparison on
    its own samples, covariates and pairing (comparison_parts), weights
    1 / (counting variance + shared variance between samples). Returns the
    stacked per-comparison tables with 'feature' and 'comparison' columns;
    ``attrs['notes']`` holds the comparison notes and the shared variance.
    """
    counts_all = counts_df.to_numpy(dtype=float)
    lib_all = np.asarray(library, dtype=float)
    parts = comparison_parts(group_vec, contrasts, covariates, pairing_vec=pairing_vec)
    prepared, variances, deep, notes = [], [], [], []
    for part in parts:
        notes.extend(part['notes'])
        if not part['tested']:
            continue
        rows = np.flatnonzero(part['mask'])
        base, other = part['contrast']
        groups = [group_vec[i] for i in rows]
        pairing = ([pairing_vec[i] for i in rows]
                   if pairing_vec is not None and part['paired'] else None)
        X, _names, group_cols = build_design(groups, base, pairing, part['covariates'])
        c = counts_all[rows].T
        lib = lib_all[rows]
        measured = np.isfinite(c).any(axis=1)
        if int(measured.sum()) < 3:
            msg = _TOO_FEW_FEATURES.format(n=int(measured.sum()), other=other, base=base)
            raise AnalysisInputError(f"{msg} {too_few_hint}".strip())
        y, v = _scaled_logits(c, lib), _counting_variance(c, lib)
        variances.append(_variance_beyond_counting(y, v, X))
        g = np.asarray(groups, dtype=object)
        depth = min(float(np.median(lib[g == base])), float(np.median(lib[g == other])))
        deep.append(depth >= CAP_MIN_EVENTS_PER_FEATURE * int(measured.sum()))
        prepared.append((base, other, y, v, X, group_cols))
    if not prepared:
        raise AnalysisInputError("No comparison could be tested. " + " ".join(notes))
    pool = [x for x, d in zip(variances, deep) if d] or variances
    shared = float(np.median(pool))
    source = (f"{len(pool)} comparison(s) with at least {CAP_MIN_EVENTS_PER_FEATURE} events per feature "
              "in each group's median sample" if any(deep) else
              f"all {len(pool)} comparison(s), none having {CAP_MIN_EVENTS_PER_FEATURE} events per feature "
              "in each group's median sample")
    notes.append(f"Frequencies: each sample weighted by its counting precision, capped by a variance "
                 f"between samples of {shared:.3g} (log2 odds), the median over {source}.")
    log.info("capped moderated fit: shared variance %.4g from %d of %d comparison(s)",
             shared, len(pool), len(prepared))

    frames = []
    for base, other, y, v, X, group_cols in prepared:
        with np.errstate(invalid='ignore', divide='ignore'):
            w = np.where(np.isfinite(y), 1.0 / (v + shared), np.nan)
            w = w / np.nanmean(w, axis=1, keepdims=True)
        try:
            fit = ms.e_bayes(ms.weighted_lm_fit(y, X, w))
        except ValueError as exc:
            raise AnalysisInputError(f"{exc} ({other!r} vs {base!r}). Too few features have enough "
                                     "observed samples to fit.") from exc
        tt = ms.top_table(fit, group_cols[other])
        tt.insert(0, 'feature', list(counts_df.columns))
        tt['comparison'] = f"{other} vs {base}"
        frames.append(tt)
    combined = pd.concat(frames, ignore_index=True)
    combined.attrs['notes'] = notes
    return combined


def _pair_subsets(data_df, group_vec, contrasts, pairing_vec, covariates):
    """Yield (sub_df, sub_groups, sub_pairing, sub_covariates, base, other) per pair."""
    for base, other in contrasts:
        mask = [g in (base, other) for g in group_vec]
        sub_df = data_df.loc[[sid for sid, m in zip(data_df.index, mask) if m]]
        sub_groups = _subset_rows(group_vec, mask)
        n_a, n_b = sub_groups.count(base), sub_groups.count(other)
        if n_a < 3 or n_b < 3:
            raise AnalysisInputError(
                f"Not enough samples for {other} vs {base}: {base}={n_a}, {other}={n_b}."
            )
        sub_cov = covariates.loc[sub_df.index] if covariates is not None else None
        yield sub_df, sub_groups, _subset_rows(pairing_vec, mask), sub_cov, base, other


def run_moderated(data_df: pd.DataFrame | None, group_vec: list[str],
                  contrasts: list[tuple[str, str]], mode: str,
                  pval_threshold: float, fc_threshold: float,
                  pairing_vec: list[str] | None = None,
                  fdr_scope: str = 'global',
                  covariates: pd.DataFrame | None = None,
                  use_treat: bool = True,
                  feature_meta: pd.DataFrame | None = None,
                  hierarchical: bool = False,
                  too_few_hint: str = '',
                  weights: str | None = None,
                  counts_df: pd.DataFrame | None = None,
                  library=None,
                  block_vec: list[str] | None = None,
                  block_name: str = 'individual') -> pd.DataFrame:
    """
    Moderated linear model test of every feature, for N groups and
    multiple contrasts.

    data_df   : rows = samples (aligned to group_vec/pairing_vec/covariates),
                columns = features
    contrasts : (baseline, other) pairs from build_contrasts()
    mode      : 'reference' — one fit across all samples, one coefficient
                  read per contrast (the variance prior is shared).
                'pairwise'  — each contrast fitted on its two groups only.
    covariates: optional adjustment covariates (covariate_frame()).
    feature_meta: optional columns merged onto the results by 'feature'
                (e.g. cluster, cluster_id, channel for marker intensities).
    use_treat, hierarchical, fdr_scope: see apply_significance().
    too_few_hint: appended to the error raised when fewer than three
                features can be tested.
    weights   : None (every observation weighted equally), or 'capped': the
                response is worked out from ``counts_df`` (rows = samples)
                and ``library`` (one library size per sample) as log2 odds,
                each comparison is fitted on its own two groups whatever the
                mode, and observations are weighted as described in the
                module docstring. ``data_df`` is not used then (pass None);
                logFC is a log2 odds ratio.
    block_vec : the individual of each sample, entered as a random effect
                (resolve_pairing); mutually exclusive with ``pairing_vec``
                and with ``weights``. Each fit estimates the consensus
                correlation within individuals on its own samples; the
                result's ``attrs['block_notes']`` reports it, naming the
                pairing variable ``block_name``.

    When covariates have missing values, or the pairing does not link the
    groups, each comparison is fitted on its own samples (comparison_plan)
    whatever the mode; the result's ``attrs['notes']`` says which
    covariates and samples were left out and which comparisons were fitted
    without pairing.

    Returns one row per (feature, comparison): feature, logFC, CI.L, CI.R,
    AveExpr, t, P.Value, adj.P.Val, SE, df.total, comparison,
    adj.P.Val.global, threshold, significant (plus the cluster-level
    columns when hierarchical).
    """
    if weights not in MODERATED_WEIGHTS:
        raise ValueError(f"weights must be one of {MODERATED_WEIGHTS}, got {weights!r}")
    if block_vec is not None and (pairing_vec is not None or weights is not None):
        raise ValueError("block_vec cannot be combined with pairing_vec or weights")
    if weights == 'capped':
        if counts_df is None or library is None:
            raise ValueError("weights='capped' needs counts_df and library")
        combined = _capped_fit_contrasts(counts_df, library, group_vec, contrasts, pairing_vec,
                                         covariates, too_few_hint)
        notes = combined.attrs.get('notes', [])
        if feature_meta is not None:
            combined = combined.merge(feature_meta, on='feature', how='left', sort=False)
        combined = apply_significance(combined, pval_threshold, fc_threshold, fdr_scope=fdr_scope,
                                      use_treat=use_treat, hierarchical=hierarchical)
        combined.attrs['notes'] = notes
        return combined
    parts = comparison_plan(group_vec, contrasts, pairing_vec, covariates, mode)
    if parts is not None:
        return _fit_by_comparison(
            parts,
            lambda rows, groups, contrast, pairing, cov: run_moderated(
                data_df.iloc[rows], groups, [contrast], 'reference', pval_threshold,
                fc_threshold, pairing_vec=pairing, fdr_scope=fdr_scope, covariates=cov,
                use_treat=use_treat, feature_meta=feature_meta, hierarchical=hierarchical,
                too_few_hint=too_few_hint,
                block_vec=None if block_vec is None else [block_vec[i] for i in rows],
                block_name=block_name),
            group_vec, pairing_vec,
            lambda df: apply_significance(df, pval_threshold, fc_threshold, fdr_scope=fdr_scope,
                                          use_treat=use_treat, hierarchical=hierarchical))
    if mode == 'reference':
        baseline = contrasts[0][0]
        if any(b != baseline for b, _o in contrasts):
            raise ValueError("reference mode expects a shared baseline")
        combined = _moderated_fit_contrasts(data_df, group_vec, contrasts, pairing_vec,
                                            covariates, too_few_hint, block_vec=block_vec,
                                            block_name=block_name)
        fit_notes = list(combined.attrs.get('block_notes', []))
    elif mode == 'pairwise':
        frames, fit_notes = [], []
        for base, other in contrasts:
            mask = [g in (base, other) for g in group_vec]
            sub_df, sub_groups, sub_pair, sub_cov, _b, _o = next(_pair_subsets(
                data_df, group_vec, [(base, other)], pairing_vec, covariates))
            frame = _moderated_fit_contrasts(sub_df, sub_groups, [(base, other)], sub_pair,
                                             sub_cov, too_few_hint,
                                             block_vec=_subset_rows(block_vec, mask),
                                             block_name=block_name)
            fit_notes.extend(frame.attrs.get('block_notes', []))
            frames.append(frame)
        combined = pd.concat(frames, ignore_index=True)
    else:
        raise ValueError(f"mode must be 'reference' or 'pairwise', got {mode!r}")

    if feature_meta is not None:
        combined = combined.merge(feature_meta, on='feature', how='left', sort=False)

    combined = apply_significance(combined, pval_threshold, fc_threshold,
                                  fdr_scope=fdr_scope, use_treat=use_treat,
                                  hierarchical=hierarchical)
    absorbed = pairing_absorbed(covariates, pairing_vec)
    if absorbed:
        combined.attrs['notes'] = [_absorbed_note(name) for name in absorbed]
    if fit_notes:
        combined.attrs['block_notes'] = fit_notes
    log.info("moderated test: %d rows across %d comparison(s), %d significant (%s FDR%s%s)",
             len(combined), combined['comparison'].nunique(),
             int(combined['significant'].sum()), fdr_scope,
             ", TREAT" if use_treat else "", ", cluster-first" if hierarchical else "")
    return combined


def difference_design(group_vec: list[str], base: str,
                      covariates: pd.DataFrame | None = None) -> tuple[np.ndarray, dict]:
    """(design, {group: column}) of the model for differences measured inside
    each sample: the first column's coefficient is the mean of *base* at the
    average of the covariates, the other groups' are their differences from
    it."""
    X, _names, group_cols = build_design(group_vec, base, None, covariates)
    first_covariate = 1 + len(group_cols)
    X[:, first_covariate:] -= X[:, first_covariate:].mean(axis=0)
    return X, group_cols


def run_sample_differences(diff_df: pd.DataFrame, group_vec: list[str], group_names: list[str],
                           contrasts: list[tuple[str, str]], *, between_label, within_label,
                           pval_threshold: float, fc_threshold: float,
                           block_vec: list[str] | None = None, block_name: str = 'individual',
                           covariates: pd.DataFrame | None = None, fdr_scope: str = 'global',
                           use_treat: bool = True, feature_meta: pd.DataFrame | None = None,
                           hierarchical: bool = False) -> pd.DataFrame:
    """
    Moderated test of a difference measured inside each sample, such as one
    donor's cells minus the other's in a mixed chimera.

    diff_df     : rows = samples, columns = features; NaN = not measured.
    group_names : the groups whose mean difference is tested against zero.
    contrasts   : (baseline, other) groups whose mean differences are
                  compared with each other; may be empty.
    between_label, within_label : functions giving the comparison's name for
                  (baseline, other) and for one group.
    block_vec   : the individual of each sample, a random effect, when an
                  individual gave several samples.
    covariates  : adjustment covariates (covariate_frame()), centred, so each
                  group's mean is that at the average of the covariates.
                  Samples without a value are left out, with a note.

    One linear model with a mean per group is fitted to all samples. Every
    test is read from it, so they share the residual variance, the variance
    prior and the correlation within individuals. The groups' means are read
    by writing the same model with each group in turn as the baseline.

    Returns the table of run_moderated(), 'between' comparisons first.
    """
    groups = np.asarray(group_vec, dtype=object)
    keep = np.ones(len(groups), dtype=bool)
    notes = []
    if covariates is not None and len(covariates.columns):
        missing = covariates.isna().to_numpy().any(axis=1)
        if missing.any():
            keep &= ~missing
            notes.append(f"{int(missing.sum())} sample(s) without a value for every adjustment "
                         "covariate were left out.")
        covariates = covariates.loc[keep]
    vec = list(groups[keep])
    small = [g for g in group_names if vec.count(g) < MIN_COMPARISON_SAMPLES]
    if small:
        raise AnalysisInputError(f"Fewer than {MIN_COMPARISON_SAMPLES} samples are left in "
                                 f"{', '.join(map(str, small))}.")
    expr = diff_df.to_numpy(dtype=float)[keep].T
    if expr.shape[0] < 3:
        raise AnalysisInputError(f"Only {expr.shape[0]} feature(s) could be measured in both "
                                 "parts of enough samples; at least three are needed.")
    block = _subset_rows(block_vec, keep)
    correlation, block_notes, fits = 0.0, [], {}
    for base in group_names:
        X, group_cols = difference_design(vec, base, covariates)
        if block is not None and not fits:
            found = ms.block_correlation(expr, X, block)
            correlation = found.consensus if np.isfinite(found.consensus) else 0.0
            block_notes.append(block_note(found.consensus, found.n_estimated, name=block_name))
        try:
            fit = ms.e_bayes(ms.lm_fit(expr, X) if block is None
                             else ms.gls_lm_fit(expr, X, block, correlation))
        except ValueError as exc:
            raise AnalysisInputError(
                f"{exc} Too few features have enough samples to fit.") from exc
        fits[base] = fit, group_cols

    def table(base, column, label):
        out = ms.top_table(fits[base][0], column)
        out.insert(0, 'feature', list(diff_df.columns))
        out['comparison'] = label
        return out
    frames = [table(b, fits[b][1][o], between_label(b, o)) for b, o in contrasts]
    frames += [table(g, 0, within_label(g)) for g in group_names]
    combined = pd.concat(frames, ignore_index=True)
    if feature_meta is not None:
        combined = combined.merge(feature_meta, on='feature', how='left', sort=False)
    combined = apply_significance(combined, pval_threshold, fc_threshold, fdr_scope=fdr_scope,
                                  use_treat=use_treat, hierarchical=hierarchical)
    combined.attrs['notes'], combined.attrs['block_notes'] = notes, block_notes
    return combined


# ---------------------------------------------------------------------------
# Negative-binomial GLM on counts
# ---------------------------------------------------------------------------

def _glm_fit_one_feature(y: np.ndarray, design: np.ndarray, offset: np.ndarray):
    """Poisson-then-NB fit for one feature's raw counts, with the NB
    dispersion from the Cameron & Trivedi auxiliary-OLS estimate.
    ``offset`` is the log of the per-sample denominator (a library-size
    term), so the fit compares rates, not raw totals, across samples.
    Returns the fitted GLM result, or None when the feature cannot be
    tested: no events in any sample (there is nothing to fit, and the
    Poisson starting values are 0/0), or the Poisson fit fails."""
    import statsmodels.api as sm

    if not np.any(y):
        log.debug("GLM skipped: feature has no events in any sample")
        return None
    try:
        poisson_fit = sm.GLM(y, design, family=sm.families.Poisson(), offset=offset).fit()
    except Exception as e:
        log.warning("Poisson GLM failed (%s) — marking untestable", e)
        return None
    try:
        mu = poisson_fit.mu
        aux_y = ((y - mu) ** 2 - y) / mu
        alpha = float(sm.OLS(aux_y, mu).fit().params[0])
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("non-positive alpha estimate")
        return sm.GLM(y, design, family=sm.families.NegativeBinomial(alpha=alpha), offset=offset).fit()
    except Exception as e:
        log.warning("NB GLM failed (%s), falling back to Poisson", e)
        return poisson_fit


def _glm_fit_observed(y: np.ndarray, design: np.ndarray, offset: np.ndarray):
    """Fit one feature on the samples where it was measured (finite count
    and offset), on the full-rank basis of ``moderated_stats.estimable_columns``
    (columns all zero over those samples, e.g. a group with no measured
    sample, and columns aliased with earlier ones are left out). Returns
    (fit, columns of *design* the fit's parameters belong to, −1 for a
    parameter whose coefficient is not estimable), or (None, None) when
    the feature cannot be tested: too few measured samples for the basis,
    or no estimable coefficient."""
    observed = np.isfinite(y) & np.isfinite(offset)
    columns, estimable = ms.estimable_columns(design[observed])
    if observed.sum() <= columns.size or not estimable.any():
        return None, None
    sub_design = design[np.ix_(observed, columns)]
    fit = _glm_fit_one_feature(y[observed], sub_design, offset[observed])
    return (fit, np.where(estimable, columns, -1)) if fit is not None else (None, None)


class _GLMFit(NamedTuple):
    """The parts of a statsmodels GLM result the contrasts read."""
    params: np.ndarray
    bse: np.ndarray
    tvalues: np.ndarray
    mu: np.ndarray


_FLOAT_EPS = np.finfo(float).eps


def _glm_deviance(Y: np.ndarray, mu: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    """Row-wise deviance with statsmodels' Poisson / NegativeBinomial
    arithmetic, operation for operation."""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        endog_mu = np.clip(Y / mu, _FLOAT_EPS, np.inf)
        if alpha is None:
            resid_dev = 2 * (Y * np.log(endog_mu) - (Y - mu))
        else:
            inv_alpha = 1 / alpha[:, None]
            endog_alpha = Y + inv_alpha
            mu_alpha = mu + inv_alpha
            resid_dev = Y * np.log(endog_mu)
            resid_dev -= endog_alpha * np.log(endog_alpha / mu_alpha)
            resid_dev = 2 * resid_dev
    return np.sum(resid_dev, axis=1)


def _glm_irls(Y: np.ndarray, X: np.ndarray, offset: np.ndarray,
              alpha: np.ndarray | None, maxiter: int = 100, tol: float = 1e-8) -> list:
    """
    statsmodels' GLM IRLS (GLM._fit_irls; log link, Poisson or negative
    binomial with a per-row alpha) for many features sharing one design.
    The element-wise steps run on every row at once; each row's weighted
    least squares (np.linalg.lstsq), linear predictor and final pinv fit
    run on that row alone, exactly as statsmodels runs them, so every row
    reaches statsmodels' numbers and stops at statsmodels' iteration.

    Y, offset: (features, samples); X: (samples, coefficients), full rank.
    Returns a _GLMFit per row, or None where statsmodels would raise or not
    converge within maxiter (the caller fits those rows with statsmodels).
    """
    from statsmodels.tools.tools import pinv_extended

    out: list = [None] * Y.shape[0]
    mu = (Y + Y.mean(axis=1, keepdims=True)) / 2.
    lin_pred = np.log(np.clip(mu, _FLOAT_EPS, np.inf))
    dev = _glm_deviance(Y, mu, alpha)
    rows = np.flatnonzero(~np.isnan(dev))
    weights = np.empty_like(Y)
    wlsendog = np.empty_like(Y)
    for iteration in range(maxiter):
        if rows.size == 0:
            break
        y, m = Y[rows], mu[rows]
        p = np.clip(m, _FLOAT_EPS, np.inf)
        deriv = 1. / p
        var = np.power(np.fabs(m), 1.) if alpha is None else p + alpha[rows, None] * p ** 2
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            w = 1. / (deriv ** 2 * var)
            z = lin_pred[rows] + deriv * (y - m) - offset[rows]
            w_half = np.sqrt(w)
        finite = np.all(np.isfinite(w_half), axis=1) & np.all(np.isfinite(z), axis=1)
        rows, w, z, w_half = rows[finite], w[finite], z[finite], w_half[finite]
        new_lin = np.empty_like(z)
        for j in range(rows.size):
            params = np.linalg.lstsq(w_half[j][:, None] * X, w_half[j] * z[j], rcond=-1)[0]
            new_lin[j] = np.dot(X, params)
        new_lin += offset[rows]
        with np.errstate(over='ignore'):
            new_mu = np.exp(new_lin)
        new_dev = _glm_deviance(Y[rows], new_mu, None if alpha is None else alpha[rows])
        lin_pred[rows], mu[rows] = new_lin, new_mu
        weights[rows], wlsendog[rows] = w, z
        with np.errstate(invalid='ignore'):
            converged = (np.abs(dev[rows] - new_dev) <= tol) | (dev[rows] == new_dev)
        dev[rows] = new_dev
        for i in rows[converged]:
            sw = np.sqrt(weights[i])
            pinv_wexog, _ = pinv_extended(sw[:, None] * X)
            params = np.dot(pinv_wexog, sw * wlsendog[i])
            bse = np.sqrt(np.diag(np.dot(pinv_wexog, np.transpose(pinv_wexog)) * 1.0))
            fitted = np.exp(np.dot(X, params) + offset[i] + 0.)
            out[i] = _GLMFit(params, bse, params / bse, fitted)
        rows = rows[~converged]
    return out


def _glm_fit_batch(Y: np.ndarray, X: np.ndarray, offset: np.ndarray) -> list:
    """
    _glm_fit_one_feature for every row of Y (features sharing one design):
    Poisson, the Cameron & Trivedi alpha from the Poisson fit, then the
    negative binomial; Poisson where alpha is not positive. Rows _glm_irls
    leaves unfitted go to _glm_fit_one_feature itself. Returns a _GLMFit,
    statsmodels result or None per row.
    """
    from statsmodels.tools.tools import pinv_extended

    poisson = _glm_irls(Y, X, offset, None)
    alpha = np.full(Y.shape[0], np.nan)
    for i, fit in enumerate(poisson):
        if fit is not None:
            aux_y = ((Y[i] - fit.mu) ** 2 - Y[i]) / fit.mu
            pinv_mu, _ = pinv_extended(fit.mu[:, None])
            alpha[i] = float(np.dot(pinv_mu, aux_y)[0])       # sm.OLS(aux_y, mu)
    use_nb = np.array([fit is not None for fit in poisson]) & np.isfinite(alpha) & (alpha > 0)
    nb_rows = np.flatnonzero(use_nb)
    nb = _glm_irls(Y[nb_rows], X, offset[nb_rows], alpha[nb_rows])
    n_poisson = sum(fit is not None for fit in poisson) - nb_rows.size
    if n_poisson:
        log.warning("NB GLM: %d feature(s) with a non-positive alpha estimate fitted as Poisson",
                    n_poisson)

    fits = list(poisson)
    for j, i in enumerate(nb_rows):
        fits[i] = nb[j]
    return [fit if fit is not None else _glm_fit_one_feature(Y[i], X, offset[i])
            for i, fit in enumerate(fits)]


def _glm_fit_features(counts: np.ndarray, design: np.ndarray, offsets: np.ndarray) -> list:
    """
    _glm_fit_observed for every feature (rows of counts and offsets), with
    the features that share a pattern of measured samples fitted together
    by _glm_fit_batch. Returns (fit, columns) or (None, None) per feature.
    """
    out = [(None, None)] * counts.shape[0]
    patterns: dict[bytes, list[int]] = {}
    for i in range(counts.shape[0]):
        observed = np.isfinite(counts[i]) & np.isfinite(offsets[i])
        if np.any(counts[i][observed]):        # no events: nothing to fit
            patterns.setdefault(observed.tobytes(), []).append(i)
    for key, rows in patterns.items():
        observed = np.frombuffer(key, dtype=bool)
        columns, estimable = ms.estimable_columns(design[observed])
        if observed.sum() <= columns.size or not estimable.any():
            continue
        sub_design = design[np.ix_(observed, columns)]
        readable = np.where(estimable, columns, -1)
        cols = np.flatnonzero(observed)
        fits = _glm_fit_batch(counts[np.ix_(rows, cols)], sub_design, offsets[np.ix_(rows, cols)])
        for i, fit in zip(rows, fits):
            if fit is not None:
                out[i] = (fit, readable)
    return out


# ---------------------------------------------------------------------------
# Quasi-likelihood F test
# ---------------------------------------------------------------------------

_LOG_ALPHA_GRID = np.linspace(np.log(1e-4), np.log(1e2), 141)
_MIN_PRIOR_VARIANCE = 0.25          # floor of the log-dispersion prior variance
_ZERO_FIT = 1e-4                    # count and fitted mean below this: an exact zero fit
PRIOR_COUNT = 0.125                 # edgeR's default prior count for reported log fold changes


def _add_prior_count(counts: np.ndarray, log_offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Counts and log offsets with edgeR's prior count added (addPriorCount):
    PRIOR_COUNT × (library size / the feature's mean library size) on every
    count, and twice that on the library size. A fit on these gives a
    finite log fold change when a group has no events, where the
    maximum-likelihood coefficient diverges. Used only for the reported
    logFC; the tests use the unshrunk fit. NaN entries stay NaN.
    """
    with np.errstate(invalid='ignore', over='ignore'):
        lib = np.exp(log_offsets)
        prior = PRIOR_COUNT * lib / np.nanmean(lib, axis=1, keepdims=True)
    return counts + prior, np.log(lib + 2.0 * prior)


_DEVIANCE_GRID_MU = np.geomspace(1e-3, 1e3, 73)
_DEVIANCE_GRID_ALPHA = np.geomspace(1e-3, 10.0, 41)
_deviance_shape: tuple | None = None


def _unit_deviance_shape() -> tuple:
    """
    Degrees of freedom k and scale s of the scaled χ² that matches the mean
    m and variance v of the negative-binomial unit deviance (k = 2m²/v,
    s = v/2m), on a grid of means (_DEVIANCE_GRID_MU) by dispersions
    (_DEVIANCE_GRID_ALPHA). Each is taken relative to its value at the
    grid's largest mean for the same dispersion, so both are 1 for large
    counts. The moments are sums over the NB distribution; the table is
    built on first use. Returns (k, log s), dispersions × means.
    """
    global _deviance_shape
    if _deviance_shape is None:
        from scipy import special
        from scipy import stats as sstats
        k = np.empty((_DEVIANCE_GRID_ALPHA.size, _DEVIANCE_GRID_MU.size))
        s = np.empty_like(k)
        for i, a in enumerate(_DEVIANCE_GRID_ALPHA):
            for j, mu in enumerate(_DEVIANCE_GRID_MU):
                top = int(mu + 12.0 * np.sqrt(mu + a * mu * mu) + 30)
                y = np.arange(top + 1.0)
                p = sstats.nbinom.pmf(y, 1.0 / a, 1.0 / (1.0 + a * mu))
                d = 2.0 * (special.xlogy(y, y / mu) - (y + 1.0 / a) * np.log((1.0 + a * y) / (1.0 + a * mu)))
                m = np.sum(p * d)
                v = np.sum(p * d * d) - m * m
                k[i, j], s[i, j] = 2.0 * m * m / v, v / (2.0 * m)
        _deviance_shape = (k / k[:, -1:], np.log(s / s[:, -1:]))
    return _deviance_shape


def _low_count_shape(mu: np.ndarray, alpha: np.ndarray) -> tuple:
    """
    Relative df k and scale s of _unit_deviance_shape at each fitted mean
    (rows of mu, one dispersion per row), interpolated on log scales; means
    and dispersions outside the grid take its edge.
    """
    from scipy.interpolate import RegularGridInterpolator
    k_rel, log_s_rel = _unit_deviance_shape()
    axes = (np.log(_DEVIANCE_GRID_ALPHA), np.log(_DEVIANCE_GRID_MU))
    log_a = np.clip(np.log(np.broadcast_to(alpha[:, None], mu.shape)), axes[0][0], axes[0][-1])
    log_mu = np.clip(np.log(np.clip(mu, 1e-300, None)), axes[1][0], axes[1][-1])
    points = np.column_stack([log_a.ravel(), log_mu.ravel()])
    k = RegularGridInterpolator(axes, k_rel)(points).reshape(mu.shape)
    s = np.exp(RegularGridInterpolator(axes, log_s_rel)(points)).reshape(mu.shape)
    return k, s


def _adjusted_deviance(Y: np.ndarray, mu: np.ndarray, X: np.ndarray, alpha: np.ndarray) -> tuple:
    """
    Residual deviance and residual df per row, adjusted for small counts.
    Each unit deviance is divided by its relative scale s and given its
    relative df k (_low_count_shape) times one minus its leverage under the
    NB weights. For large counts s = k = 1, giving the residual deviance on
    n − p df. Observations fitted exactly as zero (count and fitted mean
    below _ZERO_FIT, e.g. every sample of a pairing level with no events)
    carry no information on the dispersion and no df. Returns
    (adjusted deviance, residual df) per row.
    """
    a = alpha[:, None]
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        unit = 2.0 * (np.where(Y > 0, Y * np.log(Y / mu), 0.0)
                      - (Y + 1.0 / a) * np.log((1.0 + a * Y) / (1.0 + a * mu)))
    k, scale = _low_count_shape(mu, alpha)
    w = mu / (1.0 + a * mu)
    xtwx = (X.T[None, :, :] * w[:, None, :]) @ X
    leverage = w * np.einsum('np,fpq,nq->fn', X, np.linalg.pinv(xtwx), X)
    zero = (Y < _ZERO_FIT) & (mu < _ZERO_FIT)
    df = np.where(zero, 0.0, k * np.clip(1.0 - leverage, 0.0, 1.0))
    dev = np.where(zero, 0.0, np.maximum(unit, 0.0) / scale)
    return dev.sum(axis=1), df.sum(axis=1)


class _Block(NamedTuple):
    """Features measured in the same samples, fitted on one sub-design."""
    rows: np.ndarray        # feature indices
    columns: np.ndarray     # design columns kept (−1: not estimable)
    Y: np.ndarray           # counts, features × observed samples
    O: np.ndarray           # log offsets
    X: np.ndarray           # sub-design


def _fit_rows(Y: np.ndarray, X: np.ndarray, O: np.ndarray, alpha: np.ndarray | None) -> list:
    """
    Fitted means and coefficients per row for a Poisson (alpha None) or
    negative-binomial GLM with a fixed alpha per row: the batched IRLS, with
    statsmodels for the rows it leaves unfitted. Returns (params, mu) or
    None per row.
    """
    import statsmodels.api as sm

    out = []
    for r, fit in enumerate(_glm_irls(Y, X, O, alpha)):
        if fit is not None:
            out.append((np.asarray(fit.params), np.asarray(fit.mu)))
            continue
        family = (sm.families.Poisson() if alpha is None
                  else sm.families.NegativeBinomial(alpha=float(alpha[r])))
        try:
            res = sm.GLM(Y[r], X, family=family, offset=O[r]).fit()
            out.append((np.asarray(res.params), np.asarray(res.mu)))
        except Exception as e:
            log.warning("count GLM failed (%s): feature left untested", e)
            out.append(None)
    return out


def _nb_profile_loglik(Y: np.ndarray, mu: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Cox–Reid adjusted negative-binomial log-likelihood of each row at every
    point of _LOG_ALPHA_GRID, for fixed means: features × grid. The
    adjustment, −½ log det(XᵀWX) with W = μ/(1 + αμ), accounts for the
    fitted coefficients.
    """
    from scipy import special

    out = np.empty((Y.shape[0], _LOG_ALPHA_GRID.size))
    lgy = special.gammaln(Y + 1.0)
    Xt = X.T[None, :, :]
    for g, la in enumerate(_LOG_ALPHA_GRID):
        a = np.exp(la)
        inv = 1.0 / a
        w = mu / (1.0 + a * mu)
        _sign, logdet = np.linalg.slogdet((Xt * w[:, None, :]) @ X)
        out[:, g] = np.sum(special.gammaln(Y + inv) - special.gammaln(inv) - lgy
                           + Y * np.log(a * mu / (1.0 + a * mu)) - inv * np.log1p(a * mu),
                           axis=1) - 0.5 * logdet
    return out


def _grid_argmax(values: np.ndarray) -> np.ndarray:
    """Location of each row's maximum on _LOG_ALPHA_GRID, refined by a
    parabola through the best point and its neighbours."""
    k = np.argmax(values, axis=1)
    x = _LOG_ALPHA_GRID[k].copy()
    h = _LOG_ALPHA_GRID[1] - _LOG_ALPHA_GRID[0]
    inner = (k > 0) & (k < _LOG_ALPHA_GRID.size - 1)
    i = np.flatnonzero(inner)
    y0, y1, y2 = values[i, k[i] - 1], values[i, k[i]], values[i, k[i] + 1]
    curve = y0 - 2.0 * y1 + y2
    with np.errstate(divide='ignore', invalid='ignore'):
        step = np.where(curve < 0, 0.5 * h * (y0 - y2) / curve, 0.0)
    x[i] += np.clip(np.nan_to_num(step), -h, h)
    return x


def _common_dispersion(blocks: list, mus: list) -> float:
    """
    One negative-binomial dispersion for every feature: the median of the
    features' Cox–Reid maximum-likelihood log α (for the fitted means
    *mus*), over the features off the Poisson boundary. Used by
    _ql_dispersion when there are too few features for a trend.
    """
    lls = [_nb_profile_loglik(b.Y, mu, b.X) for b, mu in zip(blocks, mus)]
    mle = np.concatenate([_LOG_ALPHA_GRID[np.argmax(ll, axis=1)] for ll in lls])
    usable = mle > _LOG_ALPHA_GRID[0] + 2.0          # off the Poisson boundary
    if usable.sum() < 3:
        usable = np.ones_like(usable)
    return float(np.exp(np.median(mle[usable])))


def _ql_blocks(counts: np.ndarray, design: np.ndarray, offsets: np.ndarray) -> tuple[list, list]:
    """
    Features (rows of counts and offsets; NaN = not measured) grouped by
    their pattern of measured samples, each group fitted on its sub-design
    by a Poisson GLM. Returns the _Blocks and their fitted means.
    """
    patterns: dict[bytes, list[int]] = {}
    for i in range(counts.shape[0]):
        observed = np.isfinite(counts[i]) & np.isfinite(offsets[i])
        if np.any(counts[i][observed]):
            patterns.setdefault(observed.tobytes(), []).append(i)
    blocks, mus = [], []
    for key, rows in patterns.items():
        observed = np.frombuffer(key, dtype=bool)
        columns, estimable = ms.estimable_columns(design[observed])
        if observed.sum() <= columns.size or not estimable.any():
            continue
        X = design[np.ix_(observed, columns)]
        columns = np.where(estimable, columns, -1)
        rows = np.asarray(rows)
        obs = np.flatnonzero(observed)
        Y, O = counts[np.ix_(rows, obs)], offsets[np.ix_(rows, obs)]
        fits = _fit_rows(Y, X, O, None)
        ok = np.array([f is not None for f in fits])
        if not ok.any():
            continue
        blocks.append(_Block(rows[ok], columns, Y[ok], O[ok], X))
        mus.append(np.array([f[1] for f in fits if f is not None]))
    return blocks, mus


_TREND_SPAN = 0.3            # fraction of features pooled for each feature's dispersion
_TREND_MIN_FEATURES = 10     # fewer features: one common dispersion


def _abundance(blocks: list) -> np.ndarray:
    """log2(mean count + 0.5) of each feature over its measured samples,
    in block order: the covariate of the dispersion trend."""
    return np.concatenate([np.log2(b.Y.mean(axis=1) + 0.5) for b in blocks])


def _trended_dispersion(blocks: list, mus: list) -> np.ndarray:
    """
    Negative-binomial dispersion of each feature (block order) from the
    features of similar abundance, after edgeR's trended dispersion. The
    features are ranked by _abundance; for each one, the Cox–Reid profile
    log-likelihoods (_nb_profile_loglik, for the fitted means *mus*) of the
    nearest _TREND_SPAN fraction of features are summed with tricube
    weights on rank distance and maximised over _LOG_ALPHA_GRID, a local
    common dispersion. Rare features, whose counts vary more relative to
    their size, so get a larger dispersion than abundant ones. With fewer
    than _TREND_MIN_FEATURES features every feature takes
    _common_dispersion.
    """
    ll = np.concatenate([_nb_profile_loglik(b.Y, mu, b.X) for b, mu in zip(blocks, mus)])
    n = ll.shape[0]
    if n < _TREND_MIN_FEATURES:
        return np.full(n, _common_dispersion(blocks, mus))
    k = max(_TREND_MIN_FEATURES, int(np.ceil(_TREND_SPAN * n)))
    rank = np.empty(n)
    rank[np.argsort(_abundance(blocks), kind='stable')] = np.arange(n)
    pooled = np.empty_like(ll)
    for start in range(0, n, 512):
        dist = np.abs(rank[start:start + 512, None] - rank[None, :])
        h = np.partition(dist, k - 1, axis=1)[:, k - 1:k] + 1.0
        w = np.clip(1.0 - (dist / h) ** 3, 0.0, None) ** 3
        pooled[start:start + 512] = w @ ll
    return np.exp(_grid_argmax(pooled))


def _split_blocks(values: np.ndarray, blocks: list) -> list:
    """*values* in block order, split into one array per block."""
    return np.split(values, np.cumsum([b.Y.shape[0] for b in blocks])[:-1])


def _ql_dispersion(blocks: list, mus: list) -> tuple[list, list]:
    """
    The trended dispersion of *blocks* (_trended_dispersion; two rounds:
    from the Poisson means, then from the negative-binomial means at those
    dispersions), one array per block, and the fitted means at the final
    values.
    """
    alphas = []
    for _round in range(2):
        alphas = _split_blocks(_trended_dispersion(blocks, mus), blocks)
        full = [_fit_rows(b.Y, b.X, b.O, a) for b, a in zip(blocks, alphas)]
        mus = [np.array([f[1] if f is not None else m for f, m in zip(fb, mu)])
               for fb, mu in zip(full, mus)]
    return alphas, mus


def ql_dispersion(counts: np.ndarray, design: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """The QL test's negative-binomial dispersion of each row of *counts*
    (features) over every sample of *design* (``_ql_dispersion``); NaN for
    a feature that cannot be fitted."""
    out = np.full(counts.shape[0], np.nan)
    blocks, mus = _ql_blocks(counts, design, offsets)
    if blocks:
        alphas, _mus = _ql_dispersion(blocks, mus)
        out[np.concatenate([b.rows for b in blocks])] = np.concatenate(alphas)
    return out


def ql_block_dispersions(blocks: list, mus: list, alpha: np.ndarray | None = None) -> tuple[list, list]:
    """
    Dispersions of *blocks* (one array per block) and their fitted means
    at those dispersions. *alpha*: per-feature dispersions indexed like the
    rows of the counts the blocks came from (``ql_dispersion``); a feature
    with none takes their median. Without *alpha* they are estimated on
    the blocks' own samples (_ql_dispersion).
    """
    if alpha is None or not np.any(np.isfinite(alpha)):
        return _ql_dispersion(blocks, mus)
    alpha = np.asarray(alpha, dtype=float)
    fill = float(np.nanmedian(alpha))
    alphas = [np.where(np.isfinite(alpha[b.rows]), alpha[b.rows], fill) for b in blocks]
    full = [_fit_rows(b.Y, b.X, b.O, a) for b, a in zip(blocks, alphas)]
    mus = [np.array([f[1] if f is not None else m for f, m in zip(fb, mu)])
           for fb, mu in zip(full, mus)]
    return alphas, mus


def ql_comparisons(group_vec: list[str], contrasts: list[tuple[str, str]], pairing_vec: list[str] | None,
                   covariates: pd.DataFrame | None):
    """
    The QL test's fit for each contrast: the samples of its two groups only.
    Yields (base, other, sample mask, design, group column of *other*).
    With pairing, a pairing level that the two groups never share makes the
    design rank-deficient only when no level is shared at all; the
    comparison is then fitted without pairing (logged).
    """
    for base, other in contrasts:
        mask = np.array([g in (base, other) for g in group_vec])
        sub_groups = _subset_rows(group_vec, mask)
        sub_pairing = _subset_rows(pairing_vec, mask) if pairing_vec is not None else None
        sub_cov = covariates.loc[covariates.index[mask]] if covariates is not None else None
        try:
            design, _names, group_cols = build_design(sub_groups, base, sub_pairing, sub_cov)
        except RuntimeError:
            if sub_pairing is None:
                raise
            log.warning("QL counts: %s vs %s share no pairing level; fitted without pairing", other, base)
            design, _names, group_cols = build_design(sub_groups, base, None, sub_cov)
        yield base, other, mask, design, group_cols[other]


def _glm_ql_tests(counts: np.ndarray, design: np.ndarray, offsets: np.ndarray,
                  coefs: list[int], alpha: np.ndarray | None = None) -> dict:
    """
    Quasi-likelihood F test of each design column in ``coefs`` for every
    feature (rows of counts and offsets; NaN = not measured).

    Features sharing a pattern of measured samples are fitted together on
    that sub-design (_ql_blocks). Each feature's negative-binomial
    dispersion is *alpha* (per row, ``ql_dispersion``), or the trended
    dispersion of this design (_ql_dispersion). The quasi-dispersion of
    each feature (residual deviance / residual df) is moderated with
    moderated_stats.fit_prior_variance, as limma moderates variances;
    F = (deviance without the column − deviance with it) / moderated
    quasi-dispersion, on 1 and df + d0 degrees of freedom. The
    quasi-dispersion is the low-count adjusted residual deviance over its
    fractional residual df (_adjusted_deviance); a feature with no df left
    takes the prior quasi-dispersion.

    Returns {coef: (logFC (log2), SE, t, df_total)}. logFC comes from a fit
    with the prior count (_add_prior_count), so it is finite when a group
    has no events; SE = |logFC| / √F and t = sign(logFC) √F, so a t test
    with df_total reproduces the F test and TREAT and threshold changes work
    from the stored columns.
    """
    n_features = counts.shape[0]
    blocks, mus = _ql_blocks(counts, design, offsets)
    out = {j: tuple(np.full(n_features, np.nan) for _ in range(4)) for j in coefs}
    if not blocks:
        return out

    alphas, mus = ql_block_dispersions(blocks, mus, alpha)
    full = [_fit_rows(b.Y, b.X, b.O, a) for b, a in zip(blocks, alphas)]
    mus = [np.array([f[1] if f is not None else m for f, m in zip(fb, mu)])
           for fb, mu in zip(full, mus)]

    dev_full = [_glm_deviance(b.Y, mu, a) for b, mu, a in zip(blocks, mus, alphas)]
    adjusted = [_adjusted_deviance(b.Y, mu, b.X, a) for b, mu, a in zip(blocks, mus, alphas)]
    res_df = [df for _dev, df in adjusted]
    with np.errstate(divide='ignore', invalid='ignore'):
        phi = np.concatenate([np.where(df > 0, d / df, 0.0) for d, df in adjusted])
    df_all = np.concatenate(res_df)
    d0, s0 = ms.fit_prior_variance(phi, df_all)
    if np.isinf(d0):
        post = np.full(phi.shape, s0)
    else:
        post = (d0 * s0 + df_all * phi) / (d0 + df_all)
    all_alpha = np.concatenate(alphas)
    log.info("QL counts test: %d features, dispersion %.3g–%.3g, quasi-dispersion prior d0=%.3g s0²=%.3g",
             phi.size, all_alpha.min(), all_alpha.max(), d0, s0)

    shrunk = []
    for b, a in zip(blocks, alphas):
        Y_prior, O_prior = _add_prior_count(b.Y, b.O)
        shrunk.append(_fit_rows(Y_prior, b.X, O_prior, a))

    LN2 = np.log(2.0)
    for j in coefs:
        logfc, se, tvals, dft = (np.full(n_features, np.nan) for _ in range(4))
        start = 0
        for b, fb, sh, mu, a, dev, rdf in zip(blocks, full, shrunk, mus, alphas, dev_full, res_df):
            n_rows = b.Y.shape[0]
            block_post = post[start:start + n_rows]
            start += n_rows
            position = np.flatnonzero(b.columns == j)
            if position.size == 0:
                continue
            k = int(position[0])
            reduced = _fit_rows(b.Y, np.delete(b.X, k, axis=1), b.O, a)
            mu_red = np.array([f[1] if f is not None else m for f, m in zip(reduced, mu)])
            dev_red = _glm_deviance(b.Y, mu_red, a)
            with np.errstate(divide='ignore', invalid='ignore'):
                f_stat = np.maximum(dev_red - dev, 0.0) / block_post
            for r, i in enumerate(b.rows):
                if fb[r] is None or reduced[r] is None or sh[r] is None or not np.isfinite(f_stat[r]):
                    continue
                lfc = sh[r][0][k] / LN2
                root = np.sqrt(f_stat[r])
                logfc[i] = lfc
                tvals[i] = np.copysign(root, lfc)
                se[i] = abs(lfc) / root if root > 0 and lfc != 0 else np.inf
                dft[i] = rdf[r] + d0
        out[j] = (logfc, se, tvals, dft)
    return out


def _glm_counts_contrasts(counts_df: pd.DataFrame, group_vec: list[str],
                          contrasts: list[tuple[str, str]],
                          pairing_vec: list[str] | None,
                          covariates: pd.DataFrame | None,
                          offset_df: pd.DataFrame | None = None,
                          method: str = 'wald') -> pd.DataFrame:
    """
    Per-feature NB/Poisson fits read out for every contrast in
    ``contrasts``. The offset is log(row total of counts_df) unless
    ``offset_df`` gives a per-feature denominator. The coefficient is a rate
    difference between groups, reported on the log2 scale. method 'wald':
    one design over every sample (shared baseline), Wald z tests
    (df.total = inf); 'ql': quasi-likelihood F tests (_glm_ql_tests), each
    contrast fitted on the samples of its two groups (ql_comparisons) with
    the dispersions estimated on every sample (ql_dispersion), so the
    contrasts may have different baselines. With either, logFC comes from
    a fit with the prior count (_add_prior_count) and SE is |logFC| over
    the test statistic, so a group with no events gives a finite logFC and
    the stored columns reproduce the test.
    NaN counts or offsets mark samples where a feature was not measured:
    each feature is fitted on the samples that have it, and is untestable
    (NaN result) when a compared group has none.
    """
    if method not in COUNT_TESTS:
        raise ValueError(f"method must be one of {COUNT_TESTS}, got {method!r}")
    base = contrasts[0][0]
    design_mat, _names, group_cols = build_design(group_vec, base, pairing_vec, covariates)

    features = list(counts_df.columns)
    if offset_df is None:
        totals = counts_df.sum(axis=1).values.astype(float)
        row_offset = np.log(np.maximum(totals, 1.0))
        offsets = {f: row_offset for f in features}
    else:
        denom = offset_df.reindex(index=counts_df.index, columns=counts_df.columns)
        offsets = {f: np.log(np.maximum(denom[f].values.astype(float), 1.0)) for f in features}

    LN2 = np.log(2.0)
    Z95 = 1.959963984540054
    counts = counts_df[features].values.T.astype(float)
    log_offsets = (np.array([offsets[f] for f in features], dtype=float)
                   .reshape(len(features), len(counts_df)))

    if method == 'ql':
        alpha = ql_dispersion(counts, design_mat, log_offsets)
        frames = []
        for b, other, mask, sub_design, coef in ql_comparisons(group_vec, contrasts, pairing_vec, covariates):
            tests = _glm_ql_tests(counts[:, mask], sub_design, log_offsets[:, mask], [coef], alpha)
            logfc, se, tvals, dft = tests[coef]
            p = ms.treat_pvalues(logfc, se, dft, 0.0)
            with np.errstate(invalid='ignore'):
                q = ms._t_isf(np.full(logfc.shape, 0.025), np.where(np.isfinite(dft), dft, np.inf))
            frames.append(pd.DataFrame({
                'feature':   features,
                'logFC':     logfc,
                'CI.L':      logfc - q * se,
                'CI.R':      logfc + q * se,
                't':         tvals,
                'P.Value':   p,
                'adj.P.Val': ms.bh_adjust(p),
                'SE':        se,
                'df.total':  dft,
                'comparison': f"{other} vs {b}",
            }))
        return pd.concat(frames, ignore_index=True)

    fits = _glm_fit_features(counts, design_mat, log_offsets)
    prior_counts, prior_offsets = _add_prior_count(counts, log_offsets)
    shrunk = _glm_fit_features(prior_counts, design_mat, prior_offsets)

    frames = []
    for b, other in contrasts:
        j = group_cols[other]
        logfc = np.full(len(features), np.nan)
        se = np.full(len(features), np.nan)
        tvals = np.full(len(features), np.nan)
        for i, ((fit, columns), (fit_prior, _columns)) in enumerate(zip(fits, shrunk)):
            if fit is None or fit_prior is None:
                continue
            position = np.flatnonzero(columns == j)
            if position.size == 0:
                continue
            k = int(position[0])
            lfc = fit_prior.params[k] / LN2
            z = fit.tvalues[k]
            logfc[i] = lfc
            se[i] = abs(lfc / z) if lfc != 0 and z != 0 else np.inf
            tvals[i] = z
        p = ms.treat_pvalues(logfc, se, np.inf, 0.0)
        frames.append(pd.DataFrame({
            'feature':   features,
            'logFC':     logfc,
            'CI.L':      logfc - Z95 * se,
            'CI.R':      logfc + Z95 * se,
            't':         tvals,
            'P.Value':   p,
            'adj.P.Val': ms.bh_adjust(p),
            'SE':        se,
            'df.total':  np.inf,
            'comparison': f"{other} vs {b}",
        }))
    return pd.concat(frames, ignore_index=True)


def run_glm_counts(counts_df: pd.DataFrame, group_vec: list[str],
                   contrasts: list[tuple[str, str]], mode: str,
                   pval_threshold: float, fc_threshold: float,
                   pairing_vec: list[str] | None = None,
                   fdr_scope: str = 'global',
                   covariates: pd.DataFrame | None = None,
                   use_treat: bool = True,
                   offset_df: pd.DataFrame | None = None,
                   method: str = 'wald') -> pd.DataFrame:
    """
    Per-feature negative-binomial GLM differential abundance test on raw
    event counts, with the same contrasts/mode/pairing/covariate semantics
    as run_moderated(). With 'wald', 'reference' mode fits each feature once
    and reads every contrast from that fit, and 'pairwise' fits each pair
    separately. With 'ql' both modes fit each contrast on its two groups'
    samples, with the dispersions estimated on every sample; 'pairwise' keeps
    its check that each group of a pair has at least three samples.

    offset_df: optional per-sample, per-feature denominators (same index and
        columns as counts_df), e.g. each gated population's parent count.
        Default: the sample's total over all features.
    method: 'wald' — per-feature Cameron–Trivedi dispersion (Poisson where
        it is not positive) and Wald z. Liberal with few residual degrees of
        freedom (paired designs, few samples per group). 'ql' —
        quasi-likelihood F test (_glm_ql_tests).

    With missing covariate values, or pairing that does not link the
    groups, each comparison is fitted on its own samples, dispersions
    included (comparison_plan; see run_moderated).

    Returns the same schema as run_moderated() minus AveExpr.
    """
    if mode not in ('reference', 'pairwise'):
        raise ValueError(f"mode must be 'reference' or 'pairwise', got {mode!r}")
    parts = comparison_plan(group_vec, contrasts, pairing_vec, covariates, mode)
    if parts is not None:
        return _fit_by_comparison(
            parts,
            lambda rows, groups, contrast, pairing, cov: run_glm_counts(
                counts_df.iloc[rows], groups, [contrast], 'reference', pval_threshold,
                fc_threshold, pairing_vec=pairing, fdr_scope=fdr_scope, covariates=cov,
                use_treat=use_treat,
                offset_df=None if offset_df is None else offset_df.iloc[rows], method=method),
            group_vec, pairing_vec,
            lambda df: apply_significance(df, pval_threshold, fc_threshold, fdr_scope=fdr_scope,
                                          use_treat=use_treat))
    pairs = (list(_pair_subsets(counts_df, group_vec, contrasts, pairing_vec, covariates))
             if mode == 'pairwise' else [])
    if mode == 'reference' or method == 'ql':
        combined = _glm_counts_contrasts(counts_df, group_vec, contrasts, pairing_vec,
                                         covariates, offset_df, method)
    else:
        frames = [
            _glm_counts_contrasts(sub_df, sub_groups, [(base, other)], sub_pair, sub_cov,
                                  None if offset_df is None else offset_df.loc[sub_df.index],
                                  method)
            for sub_df, sub_groups, sub_pair, sub_cov, base, other in pairs
        ]
        combined = pd.concat(frames, ignore_index=True)

    combined = apply_significance(combined, pval_threshold, fc_threshold,
                                  fdr_scope=fdr_scope, use_treat=use_treat)
    absorbed = pairing_absorbed(covariates, pairing_vec)
    if absorbed:
        combined.attrs['notes'] = [_absorbed_note(name) for name in absorbed]
    log.info("GLM counts (%s): %d rows across %d comparison(s), %d significant (%s FDR), "
             "%d untestable", method, len(combined), combined['comparison'].nunique(),
             int(combined['significant'].sum()), fdr_scope, int(combined['logFC'].isna().sum()))
    return combined


# ---------------------------------------------------------------------------
# Significance
# ---------------------------------------------------------------------------

def apply_significance(results: pd.DataFrame, pval_threshold: float,
                       fc_threshold: float, fdr_scope: str = 'global',
                       use_treat: bool = True,
                       hierarchical: bool = False) -> pd.DataFrame:
    """
    Recompute p-values, FDR and the 'significant' flag of a results table
    for the given thresholds, without refitting. Returns a new DataFrame.

    use_treat   : True — P.Value is the TREAT p-value for |logFC| >
                  fc_threshold (McCarthy & Smyth 2009). False — P.Value
                  tests logFC ≠ 0 and fc_threshold only filters estimates.
    fdr_scope   : 'global' — BH pooled over every comparison in the table
                  decides significance; 'per_comparison' — each
                  comparison's own BH. Both adj.P.Val (per comparison) and
                  adj.P.Val.global are always written.
    hierarchical: family-first testing for tables with a 'cluster_id'
                  column (marker intensities). Adds cluster.P.Value (Simes
                  over the family's markers), cluster.adj.P.Val (BH over
                  families) and stagewise.adj.P.Val; a marker is
                  significant when its stage-wise value ≤ pval_threshold.

    Tables without SE/df.total columns (results saved before these columns
    existed) keep their stored p-values and use fc_threshold as a filter.
    """
    df = results.copy()
    tau = float(fc_threshold) if use_treat else 0.0
    can_retest = {'SE', 'df.total', 'logFC'}.issubset(df.columns)
    if can_retest:
        df['P.Value'] = ms.treat_pvalues(df['logFC'].values, df['SE'].values,
                                         df['df.total'].values.astype(float), tau)
        df['threshold'] = tau
        adj = np.full(len(df), np.nan)
        for _comp, idx in df.groupby('comparison', sort=False).indices.items():
            adj[idx] = ms.bh_adjust(df['P.Value'].values[idx])
        df['adj.P.Val'] = adj
    df['adj.P.Val.global'] = ms.bh_adjust(df['P.Value'].values.astype(float))

    q_col = 'adj.P.Val.global' if fdr_scope == 'global' else 'adj.P.Val'
    passes_fc = df['logFC'].abs() >= fc_threshold

    if hierarchical and 'cluster_id' in df.columns:
        fam_p = np.full(len(df), np.nan)
        fam_adj = np.full(len(df), np.nan)
        stage = np.full(len(df), np.nan)
        groups = ({'all': np.arange(len(df))} if fdr_scope == 'global'
                  else df.groupby('comparison', sort=False).indices)
        for _key, idx in groups.items():
            family = [f"{c}\x1f{k}" for c, k in
                      zip(df['comparison'].values[idx], df['cluster_id'].values[idx])]
            res = ms.stagewise_adjust(df['P.Value'].values[idx].astype(float), family,
                                      pval_threshold)
            fam_p[idx] = res['family_p']
            fam_adj[idx] = res['family_adj']
            stage[idx] = res['adjusted']
        df['cluster.P.Value'] = fam_p
        df['cluster.adj.P.Val'] = fam_adj
        df['stagewise.adj.P.Val'] = stage
        df['significant'] = (df['stagewise.adj.P.Val'] <= pval_threshold) & passes_fc
    else:
        for col in ('cluster.P.Value', 'cluster.adj.P.Val', 'stagewise.adj.P.Val'):
            if col in df.columns:
                df = df.drop(columns=[col])
        df['significant'] = (df[q_col] <= pval_threshold) & passes_fc
    return df
