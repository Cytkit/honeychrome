"""
ag_chimera.py: donor comparisons within mixed chimeras for Automated Gating
===========================================================================
In a mixed bone-marrow chimera every mouse carries cells of two donors, told
apart by the CD45 allele (CD45.1 or CD45.2). The question is whether the two
donors' cells behave differently inside the same mouse, and, when some mice
received a wild-type donor in place of the knockout, whether that difference
is larger than between two wild-type donors.

The gating holds a donor gate (a gate on CD45.1, CD45.2 or both) below each
cell type. ``donor_layout`` finds these gates, ``split_summaries`` turns each
sample into one record per donor, in which every cell type is counted among
that donor's cells only, and ``run_chimera_statistics`` tests the difference
between the two records of each sample:

* Frequencies: a cell type's log2 odds within its parent, counted on the
  compared donor's cells, minus the same on the reference donor's cells. How
  many cells each donor contributes to the mouse cancels out, so uneven
  engraftment does not bias it. The parent is the nearest population above
  that also has a donor gate.
* Counts: the same relative to the anchor population's cells of each donor.
* Marker medians: the compared donor's median minus the reference donor's.

One value per sample goes into the model
(``differential_stats.run_sample_differences``), which tests it against zero
in each group of samples and between groups. A mouse that gave several
samples (tissues) enters as a random effect.

The result has the form of ``ag_results.run_statistics``, with one row per
sample and donor and one per sample for the difference, and a 'chimera'
entry that says which sample, group and donor each row and column stands for.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import ag_core
import ag_results
from ag_cell_types import plain_marker
from drc_logging import get_logger

log = get_logger(__name__)

#: Channels whose marker is one of these tell the donors apart.
ALLELES = ('CD451', 'CD452')
#: A sample counts as mixed when each donor has at least this share of the
#: two donors' cells, and a study when this many samples are.
MIN_DONOR_SHARE = 0.02
MIN_MIXED_SAMPLES = 3

#: What a donor difference in frequency or counts is, for axes.
DIFFERENCE_LABEL = 'log2 odds ratio'

#: Share of white in the colour of a group's reference donor.
REFERENCE_TINT = 0.6

MODES = {
    'auto': "Automatic (when CD45.1/CD45.2 is gated)",
    'on': "On",
    'off': "Off: compare samples only",
}


# ---------------------------------------------------------------------------
# Donor gates
# ---------------------------------------------------------------------------

def donor_layout(gate_defs: list[dict], antigens: dict) -> dict:
    """The donor gates of a model.

    antigens : {channel: marker}.

    Returns {'populations': names of the donor populations, 'gates':
    {population key gated: {donor population name: its key}}, 'channels': the
    allele channels, 'other': keys of the populations of every donor gate}.
    'gates' is empty without a gate that separates on the alleles alone.
    """
    names: list[str] = []
    gates: dict[str, dict] = {}
    other: set[str] = set()
    for gate in ag_core.effective_gate_defs(gate_defs):
        # A sloped one-marker gate also reads the channel it is viewed against.
        channels = ([gate['gate_marker_x']] if gate.get('gate_type') == '1dsep'
                    and gate.get('gate_marker_x') else ag_core.gate_channels(gate))
        if not channels or any(plain_marker(antigens.get(c) or c) not in ALLELES
                               for c in channels):
            continue
        parent = (ag_core.population_key(gate['parent_gate'], gate.get('parent_popul'))
                  if gate.get('parent_gate') else 'root')
        children = {pop: ag_core.population_key(gate['gate_name'], pop)
                    for pop in gate.get('populations') or {}}
        other |= set(children.values())
        if len(children) < 2:
            continue
        gates.setdefault(parent, children)
        ordered = list(children)
        if len(channels) == 1:
            # The CD45.1+ side first, whatever the populations are called.
            first = 'above' if plain_marker(antigens.get(channels[0]) or channels[0]) == ALLELES[0] \
                else 'below'
            ordered.sort(key=lambda p: (gate['populations'][p] or {}).get('region') != first)
        names += [p for p in ordered if p not in names]
    return {'populations': names, 'gates': gates, 'other': other,
            'channels': [c for c, a in antigens.items() if plain_marker(a or c) in ALLELES]}


def default_donors(names: list[str]) -> tuple[str, str] | None:
    """(reference, compared) among the donor populations: the CD45.1 cells
    are the reference, being the wild-type competitor in most designs, and
    the cells without CD45.1 are compared with them. The first two
    populations when the names do not say (donor_layout lists the CD45.1+ side of a
    one-marker gate first). None with fewer than two."""
    if len(names) < 2:
        return None

    def carries(name, allele):
        text = str(name).upper().replace(' ', '')
        if f'{allele}+' in text:
            return True
        return False if f'{allele}-' in text else None
    first = [n for n in names if carries(n, 'CD45.1') is True and carries(n, 'CD45.2') is not True]
    second = [n for n in names if carries(n, 'CD45.1') is False and carries(n, 'CD45.2') is not False]
    if not first and not second:
        first = [n for n in names if carries(n, 'CD45.2') is False]
        second = [n for n in names if carries(n, 'CD45.2') is True]
    if first and second:
        return first[0], second[0]
    return names[0], names[1]


def chosen_donors(layout: dict, reference: str = '', compared: str = '') -> tuple[str, str] | None:
    """(reference, compared): the populations asked for where the model has
    them and they differ, else default_donors."""
    names = layout['populations']
    default = default_donors(names)
    if default is None:
        return None
    if reference not in names and compared not in names:
        return default
    if reference not in names:
        reference = next(n for n in (*default, *names) if n != compared)
    if compared not in names or compared == reference:
        compared = next(n for n in (*reversed(default), *names) if n != reference)
    return reference, compared


def _depth(key: str, parent_of: dict) -> int:
    n = 0
    while key in parent_of and n < len(parent_of):
        key, n = parent_of[key], n + 1
    return n


def _records(summary: dict) -> dict:
    return {r['key']: r for r in (summary or {}).get('populations') or []}


def mixed_samples(summaries: dict, samples: list[str], layout: dict,
                  donors: tuple[str, str]) -> list[str]:
    """The samples in which both donors have at least MIN_DONOR_SHARE of the
    cells, judged at the donor gate with the most cells."""
    out = []
    for s in samples:
        rows = _records(summaries.get(s))
        best = (0, 0)
        for children in layout['gates'].values():
            pair = tuple(int((rows.get(children.get(d)) or {}).get('n_events') or 0)
                         for d in donors)
            best = max(best, pair, key=sum)
        if sum(best) and min(best) >= MIN_DONOR_SHARE * sum(best):
            out.append(s)
    return out


def detect(gate_defs: list[dict], antigens: dict, summaries: dict, samples: list[str],
           mode: str = 'auto', reference: str = '', compared: str = '') -> dict:
    """Whether the donors are compared within samples, and why.

    Returns {'active', 'reason' (one plain sentence), 'layout', 'donors'
    ((reference, compared) or None), 'mixed' (mixed_samples)}. In 'auto' mode
    they are compared when at least two cell types have a donor gate and at
    least MIN_MIXED_SAMPLES samples are mixed; 'on' needs the gates only.
    """
    layout = donor_layout(gate_defs, antigens)
    donors = chosen_donors(layout, reference, compared)
    out = {'active': False, 'layout': layout, 'donors': donors, 'mixed': [], 'reason': ''}
    if donors is None:
        out['reason'] = "No gate separates cells on CD45.1 or CD45.2."
        return out
    usable = [p for p, children in layout['gates'].items() if all(d in children for d in donors)]
    if len(usable) < 2:
        out['reason'] = ("Only one population is split by CD45.1/CD45.2. Add the same gate below "
                         "each cell type to compare the donors.")
        return out
    out['mixed'] = mixed_samples(summaries, samples, layout, donors)
    if mode == 'off':
        out['reason'] = "The donors are not compared within samples."
        return out
    if mode == 'auto' and len(out['mixed']) < MIN_MIXED_SAMPLES:
        out['reason'] = (f"CD45.1/CD45.2 is gated, but only {len(out['mixed'])} of {len(samples)} "
                         f"samples hold at least {MIN_DONOR_SHARE:.0%} of both donors' cells.")
        return out
    out['active'] = True
    out['reason'] = (f"{donors[1]} cells are compared with {donors[0]} cells inside each sample "
                     f"({len(out['mixed'])} of {len(samples)} samples hold both).")
    return out


# ---------------------------------------------------------------------------
# One record per sample and donor
# ---------------------------------------------------------------------------

def row_key(sample: str, part: str) -> str:
    """Row name of one part of a sample: the sample's path with ' · <part>'
    added to its file name, so plots labelled by file name show it."""
    p = Path(sample)
    label = str(part).replace('/', '\u2215').replace('\\', '\u2215')
    return str(p.with_name(f"{p.stem} \u00b7 {label}{p.suffix}"))


def donor_parents(gate_defs: list[dict], layout: dict, donors: tuple[str, str]) -> dict:
    """{population key: the nearest population above it that has a donor gate
    with both donors, or None} for the populations that have one themselves."""
    parent_of = {}
    for gate in ag_core.effective_gate_defs(gate_defs):
        above = (ag_core.population_key(gate['parent_gate'], gate.get('parent_popul'))
                 if gate.get('parent_gate') else 'root')
        for pop in gate.get('populations') or {}:
            parent_of[ag_core.population_key(gate['gate_name'], pop)] = above
    usable = {p for p, children in layout['gates'].items() if all(d in children for d in donors)}
    out = {}
    for key in sorted(usable, key=lambda k: _depth(k, parent_of)):
        above, seen = parent_of.get(key), set()
        while above is not None and above not in usable and above not in seen:
            seen.add(above)
            above = parent_of.get(above)
        out[key] = above if above in usable else None
    return out


def split_summaries(summaries: dict, samples: list[str], layout: dict, parents: dict,
                    donors: tuple[str, str]) -> tuple[dict, int]:
    """One ag_results.summarise_sample record per sample and donor.

    In a donor's record every population of *parents* has that donor's events
    only: its count is the donor gate's count below it, its parent the
    nearest population above with a donor gate, and its marker medians those
    of the donor's cells.

    A population with more of a donor's events than its parent, which happens
    when the donor gates of the two were set differently, is left out there.

    Returns ({(sample, donor): record}, number of population records left
    out for that reason).
    """
    out, n_inconsistent = {}, 0
    for s in samples:
        rows = _records(summaries.get(s))
        markers = ag_results.as_marker_summary((summaries.get(s) or {}).get('markers'))
        for donor in donors:
            records, old, new = [], [], []
            for key, above in parents.items():
                child = layout['gates'][key][donor]
                row = rows.get(child)
                if row is None:
                    continue
                n = int(row['n_events'])
                n_parent = n
                if above is not None:
                    parent_row = rows.get(layout['gates'][above][donor])
                    if parent_row is None:
                        continue
                    n_parent = int(parent_row['n_events'])
                    if n > n_parent:
                        n_inconsistent += 1
                        continue
                own = rows.get(key) or {}
                records.append({'key': key, 'gate': own.get('gate', ''),
                                'population': own.get('population', ''),
                                'label': own.get('label', key), 'n_events': n,
                                'parent_key': above or 'root', 'n_parent': n_parent,
                                'fraction_of_parent': n / n_parent if n_parent else float('nan')})
                if child in markers:
                    old.append(child)
                    new.append(key)
            index = {p: i for i, p in enumerate(markers.populations)}
            take = [index[c] for c in old]
            out[s, donor] = {
                'populations': records,
                'markers': ag_results.MarkerSummary(
                    new, markers.channels, markers.values[take],
                    None if markers.present is None else markers.present[take]),
                'n_total': int((summaries.get(s) or {}).get('n_total') or 0)}
    return out, n_inconsistent


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def donor_group(group: str, donor: str, several: bool) -> str:
    """Name of one donor's rows in one group of samples."""
    return f"{group} {donor}" if several else donor


def difference_group(group: str, donors: tuple[str, str]) -> str:
    """Name of the donor difference's rows in one group of samples."""
    return f"{group} ({donors[1]} over {donors[0]})"


def donor_comparisons(names: list[str], donors: tuple[str, str], contrast_mode: str = 'reference',
                      reference: str = '') -> tuple[list[tuple], list[tuple]]:
    """The (baseline, other) pairs of sample groups whose donor differences
    are compared, and the named comparisons: one for each of those pairs,
    then in each group the compared donor against the reference donor."""
    from honeychrome.controller_components import differential_stats as ds

    several = len(names) > 1
    contrasts = ds.build_contrasts(names, contrast_mode, reference) if several else []
    named = [(difference_group(b, donors), difference_group(o, donors)) for b, o in contrasts]
    named += [(donor_group(g, donors[0], several), donor_group(g, donors[1], several))
              for g in names]
    return contrasts, named


def donor_difference(values: pd.DataFrame, keys: dict, samples: list[str],
                donors: tuple[str, str]) -> pd.DataFrame:
    """samples × features: the compared donor's value minus the reference's."""
    ref = values.loc[[keys[s, donors[0]] for s in samples]].to_numpy(dtype=float)
    cmp_ = values.loc[[keys[s, donors[1]] for s in samples]].to_numpy(dtype=float)
    return pd.DataFrame(cmp_ - ref, index=list(samples), columns=values.columns)


def run_chimera_statistics(summaries: dict, samples: list[str], groups: dict,
                           gate_defs: list[dict], layout: dict, donors: tuple[str, str], *,
                           group_order: list[str] | None = None,
                           contrast_mode: str = 'reference', reference: str = '',
                           pairing: dict | None = None, covariates: pd.DataFrame | None = None,
                           numeric_covariates: list[str] | None = None,
                           pval_threshold: float = 0.05, fc_threshold: float = 0.5,
                           marker_threshold: float = 0.03, use_treat: bool = True,
                           fdr_scope: str = 'global', run_freq: bool = True,
                           run_counts: bool = False, run_markers: bool = True,
                           use_stats_parent: bool = True, markers_population_first: bool = True,
                           exclude_gating_markers: bool = True,
                           min_marker_events: int = ag_results.DEFAULT_MIN_MARKER_EVENTS,
                           background: dict | None = None, counts_method: str = 'moderated',
                           counts_reference: str = 'anchor',
                           min_parent_events: int = ag_results.DEFAULT_MIN_PARENT_EVENTS,
                           anchor_key: str | None = None, pairing_mode: str = 'auto',
                           individual: str = 'Individual') -> dict:
    """Compare the two donors' cells within samples (see the module text).

    layout, donors : from ``detect``; donors is (reference, compared).
    The other settings are those of ``ag_results.run_statistics``, with these
    differences: one group of samples is enough; *pairing* names the mouse of
    each sample and is always a random effect; the counts are always tested
    with the moderated model; *use_stats_parent* does not apply.

    Comparisons, in order: for each pair of groups compared, the donor
    difference in one against the other ('KO (CD45.1- over CD45.1+)' against
    'WT (CD45.1- over CD45.1+)'); then, in each group, the compared donor against the
    reference donor.

    Returns the dict of ``run_statistics`` plus 'chimera': {'reference',
    'compared', 'rows': {row: [sample, donor, or '' for the difference]},
    'groups': {column group: [sample group, donor or '']}, 'parents':
    {population: population its frequency is a share of}, 'donor_gates':
    {population: {donor: population key of its cells}}}.
    """
    from honeychrome.controller_components import anova_stats
    from honeychrome.controller_components import differential_stats as ds
    from honeychrome.controller_components.user_errors import AnalysisInputError

    names = ag_results.qualifying_groups(samples, groups, list(group_order or []))
    if not names:
        raise AnalysisInputError(f"At least one group needs {ag_results.MIN_SAMPLES_PER_GROUP} "
                                 "or more gated samples.")
    if contrast_mode == 'reference' and reference not in names:
        reference = names[0]
    used = [s for s in samples if (groups.get(s) or '') in names]
    group_vec = [groups[s] for s in used]
    several = len(names) > 1
    ref_donor, cmp_donor = donors
    notes: list[str] = []

    cov = None
    if covariates is not None and len(covariates.columns):
        cov = ds.covariate_frame(covariates, used, list(covariates.columns),
                                 numeric=list(numeric_covariates or []), allow_missing=True)
    block = [str((pairing or {}).get(s, s)) for s in used] if pairing else None
    if block is not None and len(set(block)) == len(block):
        block = None
    if block is None:
        notes.append("Every sample was counted as a separate mouse. If a mouse gave several "
                     "samples (tissues), add a covariate that names the mouse and choose it under "
                     "Pair samples by.")

    parents = donor_parents(gate_defs, layout, donors)
    records, n_inconsistent = split_summaries(summaries, used, layout, parents, donors)
    if n_inconsistent:
        notes.append(f"In {n_inconsistent} case(s) a population held more cells of a donor than "
                     "its parent, because their donor gates differ; these were left out.")
    keys = {(s, d): row_key(s, d) for s in used for d in donors}
    rows = [keys[s, d] for d in donors for s in used]
    split = {keys[s, d]: records[s, d] for s in used for d in donors}

    contrasts, comparisons = donor_comparisons(names, donors, contrast_mode, reference)
    row_groups = [donor_group(groups[s], d, several) for d in donors for s in used]
    out = {
        'samples': rows + used,
        'group_vec': row_groups + [difference_group(g, donors) for g in group_vec],
        'comparisons': comparisons, 'freq': None, 'freq_values': None, 'counts': None,
        'counts_values': None, 'markers': None, 'marker_values': None, 'anova_freq': None,
        'anova_markers': None, 'pairing_mode': 'random' if block else '', 'notes': notes,
        'chimera': {
            'reference': ref_donor, 'compared': cmp_donor, 'n_samples': len(used),
            'rows': {**{keys[s, d]: [s, d] for s in used for d in donors},
                     **{s: [s, ''] for s in used}},
            'groups': {**{donor_group(g, d, several): [g, d] for g in names for d in donors},
                       **{difference_group(g, donors): [g, ''] for g in names}},
            'parents': dict(parents),
            'donor_gates': {k: {d: layout['gates'][k][d] for d in donors} for k in parents}}}

    def fit(diff, threshold, meta=None, hierarchical=False):
        return ds.run_sample_differences(
            diff, group_vec, names, contrasts,
            between_label=lambda b, o: f"{difference_group(o, donors)} vs "
                                       f"{difference_group(b, donors)}",
            within_label=lambda g: f"{donor_group(g, cmp_donor, several)} vs "
                                   f"{donor_group(g, ref_donor, several)}",
            pval_threshold=pval_threshold, fc_threshold=threshold, block_vec=block,
            block_name=individual, covariates=cov, fdr_scope=fdr_scope, use_treat=use_treat,
            feature_meta=meta, hierarchical=hierarchical)

    def variance(diff, meta=None):
        if not several:
            return None
        try:
            table = anova_stats.run_anova(diff, group_vec, block_vec=block, individual=individual,
                                          covariates=cov, feature_meta=meta)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            notes.append(f"Variance table not made: {exc}")
            return None
        notes.extend(n for n in table.attrs.get('notes', []) if n not in notes)
        return table

    def measured(diff):
        """The features with both donors measured in enough samples."""
        n = np.isfinite(diff.to_numpy(dtype=float)).sum(axis=0)
        return [c for c, k in zip(diff.columns, n) if k >= ag_results.MIN_MEASURED_SAMPLES]

    tables = []
    if run_freq:
        tables.append(('freq', 'parent'))
    if run_counts:
        tables.append(('counts', counts_reference))
        if counts_method != 'moderated':
            notes.append("Counts were tested with the moderated log odds: the quasi-likelihood "
                         "test does not compare donors within samples.")
        out['counts_reference'], out['counts_method'] = counts_reference, 'moderated'
        out['counts_anchor'] = ''
    names_of = ag_core.gate_population_names(gate_defs)
    top = [k for k, above in parents.items() if above is None]
    for kind, against in tables:
        if against == 'parent':
            counts, denom, dropped = ag_results.population_tables(split, rows, False,
                                                                  min_parent_events)
        else:
            anchor = anchor_key or ag_core.anchor_population(gate_defs)
            if anchor not in parents:
                anchor = top[0]
            counts, denom, dropped = ag_results.anchor_tables(split, rows, anchor)
            thin = denom < min_parent_events
            counts, denom = counts.mask(thin), denom.mask(thin)
            out['counts_anchor'] = anchor
            notes.append("Counts are relative to each donor's cells in the anchor population "
                         f"({names_of.get(anchor, anchor)}).")
        keep = [k for k in counts.columns if k not in top]
        counts, denom = counts[keep], denom[keep]
        diff = donor_difference(ds.logit_proportions(counts, denom), keys, used, donors)
        keep = measured(diff)
        left = [k for k in dict.fromkeys(dropped + list(counts.columns))
                if k not in keep and k not in top]
        if left:
            notes.append(f"Populations measurable in both donors in fewer than "
                         f"{ag_results.MIN_MEASURED_SAMPLES} samples (their parent needs "
                         f"{min_parent_events} events of each donor) were left out: "
                         + ag_results._name_list([names_of.get(k, k) for k in left]))
        counts, denom, diff = counts[keep], denom[keep], diff[keep]
        out[kind] = fit(diff, fc_threshold)
        shown = 100.0 * counts / denom if kind == 'freq' else counts
        out[f'{kind}_values'] = pd.concat([shown, diff])
        if kind == 'freq':
            out['anova_freq'] = variance(diff)

    if run_markers:
        values, meta, dropped = ag_results.marker_table(
            split, rows, gate_defs, exclude_gating_markers=exclude_gating_markers,
            min_events=min_marker_events, population_labels=names_of,
            groups=dict(zip(rows, row_groups)), background=background)
        if values.attrs.get('dropped_background'):
            notes.append(ag_results.background_note(values.attrs['dropped_background'],
                                                    background))
        if dropped:
            notes.append("Populations with too few cells of a donor were left out of the marker "
                         "tests: " + ag_results._name_list([names_of.get(k, k) for k in dropped]))
        # The donors differ on the alleles by definition.
        meta = meta[~meta['channel'].isin(layout['channels'])]
        diff = donor_difference(values[list(meta['feature'])], keys, used, donors)
        keep = measured(diff)
        meta = meta[meta['feature'].isin(keep)].reset_index(drop=True)
        diff = diff[keep]
        out['markers'] = fit(diff, marker_threshold, meta, markers_population_first)
        out['marker_values'] = pd.concat([values[keep], diff])
        out['anova_markers'] = variance(diff, meta)
    for kind, title in (('freq', 'Frequencies'), ('counts', 'Counts'), ('markers', 'Markers')):
        frame = out[kind]
        if frame is not None:
            notes.extend(n for n in frame.attrs.get('notes', []) if n not in notes)
            notes.extend(f"{title}: {n}" for n in frame.attrs.get('block_notes', []))
    log.info("chimera statistics: %d samples, %s against %s, %d comparison(s)", len(used),
             cmp_donor, ref_donor, len(comparisons))
    return out


# ---------------------------------------------------------------------------
# Reading the result
# ---------------------------------------------------------------------------

def is_difference(stats: dict, group: str) -> bool:
    """Whether a column group of *stats* holds donor differences."""
    entry = ((stats or {}).get('chimera') or {}).get('groups', {}).get(group)
    return bool(entry) and not entry[1]


def _tint(colour: str, share: float) -> str:
    """*colour* ('#rrggbb') mixed with *share* of white."""
    parts = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(c + (255 - c) * share):02x}' for c in parts)


def group_colours(chimera: dict, colours: dict) -> dict:
    """{column group: colour} for the 'chimera' entry of a result, from
    *colours* ({group of samples: '#rrggbb'}): each group's colour for its
    compared donor and its donor difference, a light tint of it for its
    reference donor."""
    return {name: _tint(colours[group], REFERENCE_TINT) if donor == chimera['reference']
            else colours[group]
            for name, (group, donor) in chimera['groups'].items() if group in colours}


def group_markers(stats: dict | None) -> dict | None:
    """{column group: matplotlib marker} by donor (circles for the reference
    donor, triangles for the compared one), in the order the groups are
    listed, or None for a result without donors."""
    chimera = (stats or {}).get('chimera')
    if not chimera:
        return None
    return {name: 'o' if donor == chimera['reference'] else '^'
            for name, (_group, donor) in chimera['groups'].items() if donor}


def donor_rows(stats: dict) -> dict:
    """*stats* without the difference rows, for figures that show every row
    together, such as the sample PCA. Other results are returned as is."""
    info = (stats or {}).get('chimera')
    if not info:
        return stats
    keep = [s for s in stats['samples'] if info['rows'][s][1]]
    out = dict(stats, samples=keep,
               group_vec=[g for s, g in zip(stats['samples'], stats['group_vec'])
                          if info['rows'][s][1]])
    for key in ('freq_values', 'counts_values', 'marker_values'):
        if stats.get(key) is not None:
            out[key] = stats[key].loc[keep]
    return out


def population_values(stats: dict, pop_key: str, kind: str = 'freq') -> dict:
    """{column group: [(sample, value)]} of one population: the values
    *stats* was run on, % of parent (*kind* 'freq') or events ('counts') for
    a donor's rows and the log2 odds ratio for the difference."""
    values = stats.get(f'{kind}_values')
    out: dict[str, list] = {}
    if values is None or pop_key not in values.columns:
        return out
    rows = stats['chimera']['rows']
    for row, group, value in zip(stats['samples'], stats['group_vec'], values[pop_key]):
        if np.isfinite(value):
            out.setdefault(group, []).append((rows[row][0], float(value)))
    return out


def row_samples(stats: dict) -> list[str]:
    """The samples behind the rows of *stats*, each once."""
    info = (stats or {}).get('chimera')
    rows = (stats or {}).get('samples') or []
    return list(dict.fromkeys(info['rows'][r][0] for r in rows)) if info else list(rows)
