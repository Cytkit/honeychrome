"""
drc_expected_expression.py -- cell-type scoring against expected expression,
for Honeycluster's Cluster ID
================================================================================

Lay summary
-----------
A cell-type definition only says which markers should be on and which off.
Real cells are less clear-cut: about half of human CD4 T cells carry CD45RA,
for example. ag_marker_expression.csv records, for each cell type and marker,
what percentage of the cells is positive, measured by CITE-seq, AbSeq and
flow cytometry. Here each cluster's percentage of positive cells is compared with the percentage expected of every
cell type, marker by marker, and the cell type that agrees best is suggested.
The markers that define a cell type count double, so that a naive T cell is
still told from a memory one by CD45RA and CCR7 and not by the many markers
the two share.

Method
------
For cluster c, cell type t and marker m, f_cm is the fraction of the
cluster's cells above the channel's positivity threshold and p_tm the
expected fraction:

  1. the table's percentage for t; else
  2. DEFINED_POSITIVE or DEFINED_NEGATIVE for a marker in t's definition; else
  3. the percentage of the nearest broader cell type that has one; else
  4. the mean of p over the cell types that have a value, which favours none.

For a marker in t's definition, a percentage from the table is averaged with
DEFINED_POSITIVE or DEFINED_NEGATIVE, and its weight w_tm is
DEFINITION_WEIGHT; every other marker has weight 1. The agreement is

    A_ct = 1 - sum_m( w_tm |f_cm - p_tm| ) / sum_m( w_tm )

between 0 and 1. A marker that no cell type has a value for is left out.

Positivity threshold. The threshold from an unstained sample lies just above
background, so dim, non-specific staining counts as positive: half of naive T
cells can pass it for FoxP3. That matters little for a median, but it shifts a
percentage. positivity_thresholds therefore uses the cut between the negative
and the positive cells (Otsu) where it is the higher of the two, except for a
marker that nearly every cell carries, such as CD3 after gating on T cells:
there is no negative population to cut against, and Otsu would split the
positive one.

The table's brightness levels are not used: they depend on the brightest cell
type of the panel being in the experiment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from honeychrome.controller_components import cell_type_panel

from ag_expression import marker_expression
from drc_logging import get_logger

log = get_logger(__name__)

DEFINED_POSITIVE = 0.95
DEFINED_NEGATIVE = 0.03
DEFINITION_WEIGHT = 2.0
# Cell types whose expected fractions differ by less than this on every
# marker of the panel are suggested together.
SAME_PROFILE = 0.05
# A marker is carried by nearly every cell when more than this fraction of
# the pooled cells is above the unstained threshold.
UNIFORMLY_POSITIVE = 0.9


def positivity_thresholds(pooled: dict[str, dict[int, np.ndarray]], unstained: dict[str, float],
                          otsu: dict[str, float]) -> dict[str, float]:
    """
    Threshold of each channel of *pooled* for counting positive cells.

    unstained: thresholds from the unstained sample; may lack channels.
    otsu: the Otsu threshold of every channel.
    """
    out = {}
    for ch, by_cluster in pooled.items():
        low = unstained.get(ch)
        if low is None:
            out[ch] = otsu[ch]
            continue
        values = np.concatenate([np.asarray(v, dtype=float) for v in by_cluster.values()] or [np.empty(0)])
        values = values[np.isfinite(values)]
        uniform = values.size > 0 and np.mean(values > low) > UNIFORMLY_POSITIVE
        out[ch] = low if uniform else max(low, otsu[ch])
    return out


def cluster_positive_fractions(pooled: dict[str, dict[int, np.ndarray]],
                               thresholds: dict[str, float]) -> pd.DataFrame:
    """(cluster x channel) fraction of a cluster's finite values above the
    channel's threshold; NaN where the cluster has no data."""
    channels = list(pooled)
    clusters = sorted({cl for by_cl in pooled.values() for cl in by_cl})
    out = pd.DataFrame(index=clusters, columns=channels, dtype=float)
    for ch in channels:
        for cl, values in pooled[ch].items():
            values = np.asarray(values, dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                out.loc[cl, ch] = float(np.mean(values > thresholds[ch]))
    return out


def _broader(entry: dict, cell_type_db: list[dict], table) -> str | None:
    """The cell type *entry* is gated from or, without one, the cell type of
    the table with the most positive markers that are all among those of
    *entry*, and no marker of opposite sign."""
    if entry.get('gate_parent'):
        return entry['gate_parent']
    positive, negative = set(entry['positive']), set(entry['negative'])
    best = None
    for other in cell_type_db:
        theirs = set(other['positive'])
        if not theirs or not theirs < positive or other['cell_type'] not in table \
                or theirs & negative or set(other['negative']) & positive:
            continue
        if best is None or len(theirs) > len(best['positive']):
            best = other
    return best['cell_type'] if best else None


def expected_fractions(cell_type_db: list[dict], markers: list[str],
                       species: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Expected fraction of positive cells and weight of each marker, both
    (cell types x markers), by rules 1 to 4 of the module notes. A marker
    without a value for any cell type is NaN with weight 0.

    cell_type_db: entries of drc_cluster_id.load_cell_type_database.
    markers: canonical marker names.
    species: 'human' or 'mouse'; None uses the first species of each entry.
    """
    expected = np.full((len(cell_type_db), len(markers)), np.nan)
    weight = np.ones_like(expected)
    parents = {(e['cell_type'], e['species']): e.get('gate_parent') for e in cell_type_db}
    for i, entry in enumerate(cell_type_db):
        table = marker_expression(species or entry['species'].split(';')[0])
        above, name = [], _broader(entry, cell_type_db, table)
        while name and name not in above:
            above.append(name)
            name = parents.get((name, entry['species']))
        for j, marker in enumerate(markers):
            sign = DEFINED_POSITIVE if marker in entry['positive'] \
                else DEFINED_NEGATIVE if marker in entry['negative'] else None
            row = table.entry(entry['cell_type'], marker)
            if row is not None:
                expected[i, j] = row['percent'] / 100
            if sign is not None:
                expected[i, j] = sign if row is None else (expected[i, j] + sign) / 2
                weight[i, j] = DEFINITION_WEIGHT
            elif row is None:
                broader = next((r for r in (table.entry(t, marker) for t in above) if r is not None), None)
                if broader is not None:
                    expected[i, j] = broader['percent'] / 100
    known = np.isfinite(expected)
    n_known = known.sum(axis=0)
    mean = np.divide(np.where(known, expected, 0.0).sum(axis=0), n_known,
                     out=np.full(len(markers), np.nan), where=n_known > 0)
    expected = np.where(known, expected, mean)
    weight[:, n_known == 0] = 0.0
    return expected, weight


def agreement(fractions: np.ndarray, expected: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """(clusters x cell types) agreement A of the module notes. A marker
    without data in a cluster is left out of that cluster's sums."""
    has_data = np.isfinite(fractions)
    f = np.where(has_data, fractions, 0.0)[:, None, :]
    w = weight[None] * has_data[:, None, :]
    total = w.sum(axis=2)
    distance = (w * np.abs(f - np.nan_to_num(expected)[None])).sum(axis=2)
    return 1.0 - np.divide(distance, total, out=np.ones_like(total), where=total > 0)


def score_expected_expression(fractions: pd.DataFrame, channel_marker_map: dict[str, str],
                              cell_type_db: list[dict], species: str | None = None,
                              min_agreement: float = 0.65) -> pd.DataFrame:
    """
    Suggest a cell type for each cluster from expected expression.

    fractions: (cluster x channel) result of cluster_positive_fractions.
    channel_marker_map, cell_type_db: as for drc_cluster_id.score_cell_types.
    min_agreement: a cluster whose best agreement is below this gets no
        suggestion.

    A cell type is considered for a cluster only when more than half of the
    cluster's cells carry at least one of its positive markers, so that
    debris and dead cells do not win on absent markers. Cell types that share
    their signs on the panel and have the same expected profile
    (SAME_PROFILE) are suggested together, under their signs.

    Returns the columns of drc_cluster_id.score_cell_types, with the
    agreement as 'score'; 'low_confidence' is always False.
    """
    columns: dict[str, str] = {}
    for channel in fractions.columns:
        marker = channel_marker_map.get(channel)
        if marker:
            columns.setdefault(marker, channel)
    markers = list(columns)
    observed = fractions[[columns[m] for m in markers]].to_numpy(dtype=float)
    suggested, scores, separated = [], [], []
    grouped = cell_type_panel.panel_groups(
        [(str(i), e['positive'], e['negative']) for i, e in enumerate(cell_type_db)], markers)
    if cell_type_db and markers:
        expected, weight = expected_fractions(cell_type_db, markers, species)
        positive = np.array([[m in e['positive'] for m in markers] for e in cell_type_db])
        carried = (np.nan_to_num(observed) > 0.5).astype(float) @ positive.T.astype(float) > 0
        score = np.where(carried, agreement(observed, expected, weight), -np.inf)
    else:
        score = np.full((len(observed), 1), -np.inf)
    for row in score:
        best = int(np.argmax(row))
        if not row[best] >= min_agreement:
            suggested.append('')
            scores.append(np.nan)
            separated.append('')
            continue
        group = grouped.groups[grouped.group_of(str(best))]
        alike = [i for i in map(int, group.names)
                 if np.nanmax(np.abs(expected[i] - expected[best])) < SAME_PROFILE]
        names = [cell_type_db[i]['cell_type'] for i in alike]
        suggested.append(names[0] if len(names) == 1 else f'{group.signs}: {" / ".join(names)}')
        separated.append(', '.join(group.separated_by) if len(names) > 1 else '')
        scores.append(round(float(row[best]), 2))
    index = pd.Index(fractions.index, name='cluster')
    log.info("score_expected_expression: %d cluster(s), %d cell type(s), %d marker(s), %d suggestion(s)",
             len(index), len(cell_type_db), len(markers), sum(map(bool, suggested)))
    return pd.DataFrame({'suggested_type': pd.Series(suggested, index=index, dtype=object),
                         'score': pd.Series(scores, index=index, dtype=float),
                         'low_confidence': pd.Series(False, index=index, dtype=bool),
                         'separated_by': pd.Series(separated, index=index, dtype=object)})
