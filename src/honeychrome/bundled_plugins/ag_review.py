"""
ag_review.py — review of imported gates in the Gating Model Builder
====================================================================

Pure computation, no Qt: chooses which populations can be reviewed, groups
a population's daughter gates by the parameters they use (one biplot per
parameter set), compares Honeychrome's population fractions with the
counts recorded at import, and rewrites a gate's imported boundary when the
user moves it.

Imported gates carry a ``template`` (their boundary in display units),
``template_original`` (the boundary as imported) and a ``source`` record
(see ag_flowjo.build_gate_definitions). The file name does not end in
``_tab.py``, so the plugin loader does not treat it as a tab.

Also here: keeping gates that share a name (``name_group``, e.g. every
'CD80+') on one algorithm, the sources a replicated threshold can come
from, and deleting, copying and pasting gates and branches.
"""

from __future__ import annotations

import functools
import itertools
import json
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

import ag_core
import ag_expression
from ag_cell_types import HUMAN, GatingDatabase, detect_species, gating_database, plain_marker

log = ag_core.get_logger('review')

__all__ = [
    'ROOT', 'ABS_TOLERANCE', 'REL_TOLERANCE',
    'reference_boundaries', 'population_choices', 'population_tree', 'daughter_groups',
    'imported_fraction', 'fraction_discrepancy', 'matches_import_sample',
    'with_thresholds', 'with_polygon', 'with_range', 'reset_template',
    'polygon_vertices', 'convert_target', 'is_free_shape', 'drawn_channels',
    'trainable_algorithms', 'trainable_definition', 'has_drawn_shape', 'split_2dsep',
    'histogram_proposal', 'name_group', 'sync_members', 'sync_fingerprint',
    'apply_name_sync', 'sync_conflicts', 'conflicting_gate_names', 'gates_below_population',
    'feed_forward', 'conversion_check', 'SYNC_USER', 'SYNC_AUTO', 'SYNC_DRAWN',
    'replicate_choices', 'descendants', 'delete_gates', 'delete_population',
    'copy_gates', 'paste_gates', 'rename_references', 'plan_text_rename',
    'convert_threshold_regions',
    'orphaned_by_populations', 'rename_populations', 'population_ancestors',
    'overlapping_populations', 'overlap_flags', 'OVERLAP_LIMIT', 'OVERLAP_MIN_EVENTS',
    'RULE_HISTOGRAM', 'RULE_FRACTION', 'positive_fractions', 'proposed_axis_algorithms',
    'CENTRED_BELOW_ZERO', 'SPANS_ZERO_BELOW', 'REPLICATE_POSITIVE', 'SEPARATES_MIN',
    'FIT_ALGORITHMS', 'FIT_CANDIDATES', 'FIT_LABELS', 'axis_cuts', 'separating_axis_dropped',
    'without_axis',
    'default_reference', 'split_steps', 'conversion_evidence', 'ConversionEvidence', 'evidence_key',
    'gates_drawn_alike', 'evidence_axes',
    'CellTypes', 'cell_types', 'ConversionEvidence', 'evidence_key',
    'reference_algorithm', 'proposed_definition', 'apply_conversion', 'default_source_axes',
    'SLOPED_EDGE_MIN', 'SLOPED_EDGE_MONOTONE', 'sloped_edge_channels', 'diagonal_axis_dropped',
    'RARE_POSITIVE_FRACTION',
]

ROOT = ('', 'root')

# proposal_rule of an imported threshold gate: its proposed algorithm follows
# the share of the parent on each axis's positive side (see histogram_proposal).
RULE_HISTOGRAM = 'histogram'    # histogram gates (from the import's counts)
RULE_FRACTION = 'fraction'      # other threshold gates (review samples only)

# A fraction of parent differs from the import's when it moves by this many
# fractional units (0.02 = 2 percentage points) or by this relative amount.
ABS_TOLERANCE = 0.02
REL_TOLERANCE = 0.05
_MIN_REFERENCE = 0.0005
# Two populations overlap when they share at least this share of the events
# in either (intersection over union) and neither lies below the other.
OVERLAP_LIMIT = 0.5
OVERLAP_MIN_EVENTS = 20
# A population sharing this share of its events with a population above it
# is treated as that population when looking for overlaps.
OVERLAP_SAME_AS_ANCESTOR = 0.9


# An imported threshold gate is proposed with a sloped threshold on a
# channel when a drawn shape's separating edge on that channel leans across
# the plot: it moves at least SLOPED_EDGE_MIN transformed units over the
# middle 80% of the shape's extent on the other channel, and steadily in one
# direction (Spearman correlation of its position with the other channel at
# least SLOPED_EDGE_MONOTONE in size, which an ellipse's rounded edge is not).
SLOPED_EDGE_MIN = 0.05
SLOPED_EDGE_MONOTONE = 0.6
_SLOPED_EDGE_ROWS = 25
# A sloped threshold is proposed with the rare-population negatives
# (ag_core.SLOPE_NEGATIVES_RARE) when the shapes as drawn hold less than
# this share of the parent on the positive side.
RARE_POSITIVE_FRACTION = 0.02


def reference_boundaries(gate_defs: list[dict], trained: dict | None) -> dict:
    """{gate: boundary entries} used to apply the hierarchy for review: the
    trained boundary where there is one, else the imported template."""
    out = {}
    for g in gate_defs:
        name = g['gate_name']
        boundary = (trained or {}).get(name) or g.get('template')
        if boundary:
            out[name] = boundary
    return out


def _channels(gate_def: dict, by_name: dict) -> tuple:
    return drawn_channels(ag_core.effective_gate_def(gate_def, by_name))


def _plot_order_key(channel_order):
    """Sort key for a plot's channels: the position of its x channel in
    *channel_order*, then of its y channel. Channels not in the order follow
    the ones that are, by name; a gate without channels comes last. With no
    order every key is equal, so a stable sort keeps the hierarchy order."""
    if channel_order is None:
        return lambda chans: ()
    rank = {ch: i for i, ch in enumerate(channel_order)}
    n = len(rank)

    def key(chans):
        if not chans:
            return ((n + 1, ''),)
        return tuple((rank[ch], '') if ch in rank else (n, str(ch)) for ch in chans)
    return key


def has_drawn_shape(gate_def: dict) -> bool:
    """True when the gate's template holds its shapes as drawn."""
    return ag_core.is_shape_boundary(gate_def.get('template'))


def drawn_channels(gate_def: dict) -> tuple:
    """Channels of the plot a gate is reviewed on: the plot its shapes were
    drawn on when it has them, else the plot its type is drawn on."""
    shape = ag_core.shape_channels(gate_def)
    if shape:
        return shape
    return tuple(c for c in ag_core.plot_channels(gate_def) if c)


def trainable_algorithms(gate_def: dict) -> list[str]:
    """Learning algorithms a gate's type offers (``imported`` excluded)."""
    return [a for a in ag_core.ALGORITHMS_BY_GATE_TYPE.get(gate_def.get('gate_type'), [])
            if a != ag_core.ALGORITHM_IMPORTED]


def trainable_definition(gate_def: dict, algorithm: str | None = None,
                         axis_algorithms: dict | None = None) -> dict:
    """Copy of *gate_def* using a learning algorithm: *algorithm*, else the
    gate's own when it is not ``imported``, else its conversion target.
    *axis_algorithms* ({axis: algorithm}) fills the per-axis algorithms of
    a 2dsep gate that has none set."""
    out = deepcopy(gate_def)
    if algorithm is None:
        algorithm = gate_def.get('algorithm')
        if algorithm == ag_core.ALGORITHM_IMPORTED:
            algorithm = convert_target(gate_def)[0]
    out['algorithm'] = algorithm
    if axis_algorithms and out.get('gate_type') == '2dsep':
        gp = out.setdefault('gate_param', {})
        for axis, algo in axis_algorithms.items():
            gp.setdefault(f'algorithm_{axis}', algo)
    return out


def population_choices(gate_defs: list[dict]) -> list[dict]:
    """Populations that have daughter gates, root first, in hierarchy order.

    Each choice is ``{'gate', 'pop', 'label', 'n_gates'}``; the root has
    gate None and pop 'root'. Populations of imported gates are labelled
    with their own names (the FlowJo or hierarchy names); others as
    ``gate / population``.
    """
    ordered = ag_core.ordered_gate_defs(gate_defs)
    by_name = ag_core.gates_by_name(gate_defs)
    counts: dict = {}
    for g in ordered:
        key = (g.get('parent_gate') or None, g.get('parent_popul') or 'root')
        counts[key] = counts.get(key, 0) + 1

    choices = []
    if (None, 'root') in counts:
        choices.append({'gate': None, 'pop': 'root', 'label': 'All events (root)',
                        'n_gates': counts[(None, 'root')]})
    for g in ordered:
        gate_def = by_name[g['gate_name']]
        imported = bool(gate_def.get('source'))
        for pop in (gate_def.get('populations') or {}):
            n = counts.get((gate_def['gate_name'], pop))
            if not n:
                continue
            label = pop if imported else f"{gate_def['gate_name']} / {pop}"
            choices.append({'gate': gate_def['gate_name'], 'pop': pop,
                            'label': label, 'n_gates': n})
    return choices


def population_tree(gate_defs: list[dict], channel_order=None) -> list[dict]:
    """Every population of the hierarchy as tree nodes, parents before children.

    Each node is ``{'gate', 'pop', 'label', 'parent', 'n_gates', 'view'}``.
    ``parent`` is the ``(gate, pop)`` key of the population the node's gate is
    drawn on, None for the root; the root has gate '' and pop 'root'.
    ``n_gates`` counts the gates drawn on the population. ``view`` is the
    ``(gate, pop)`` whose daughter gates are shown to review the node: the
    node itself when gates are drawn on it, else its parent (the plot it is
    gated on). Labels follow ``population_choices``; reference populations
    and the anchor population (ag_core.anchor_population) are marked.

    With *channel_order* (channel names), the populations below each
    population are ordered by the channels of the gates that define them,
    as ``daughter_groups`` orders its plots; populations of the same gate,
    or of gates on the same plot, keep their hierarchy order.
    """
    ordered = ag_core.ordered_gate_defs(gate_defs)
    by_name = ag_core.gates_by_name(gate_defs)
    if not ordered:
        return []

    def key_of(gate, pop):
        return (gate or '', pop or 'root')

    anchor = ag_core.anchor_population(gate_defs)
    anchor_node = key_of(*ag_core.split_population_key(anchor, by_name)) if anchor else None

    counts: dict = {}
    for g in ordered:
        k = key_of(g.get('parent_gate'), g.get('parent_popul') if g.get('parent_gate') else 'root')
        counts[k] = counts.get(k, 0) + 1

    root = key_of(None, 'root')
    nodes = [{'gate': '', 'pop': 'root', 'label': 'All events (root)', 'parent': None,
              'n_gates': counts.get(root, 0), 'view': root}]
    known = {root}
    for g in ordered:
        gate_def = by_name[g['gate_name']]
        parent_gate = gate_def.get('parent_gate') or ''
        parent = key_of(parent_gate, gate_def.get('parent_popul') if parent_gate else 'root')
        if parent not in known:
            parent = root
        imported = bool(gate_def.get('source'))
        for pop in (gate_def.get('populations') or {}):
            key = key_of(gate_def['gate_name'], pop)
            if key in known:
                continue
            n = counts.get(key, 0)
            label = pop if imported else f"{gate_def['gate_name']} / {pop}"
            if ((gate_def.get('populations') or {}).get(pop) or {}).get('reference'):
                label += '  [reference]'
            if key_of(gate_def['gate_name'], pop) == anchor_node:
                label += '  [anchor]'
            nodes.append({'gate': gate_def['gate_name'], 'pop': pop, 'label': label,
                          'parent': parent, 'n_gates': n, 'view': key if n else parent})
            known.add(key)
    if channel_order is None:
        return nodes

    plot_key = _plot_order_key(channel_order)
    children: dict = {}
    for node in nodes[1:]:
        children.setdefault(node['parent'], []).append(node)
    out, stack = [], [nodes[0]]
    while stack:
        node = stack.pop()
        out.append(node)
        below = sorted(children.get(key_of(node['gate'], node['pop']), []),
                       key=lambda n: plot_key(_channels(by_name[n['gate']], by_name)))
        stack.extend(reversed(below))
    return out


def daughter_groups(gate_defs: list[dict], parent_gate, parent_pop,
                    channel_order=None) -> list[dict]:
    """Daughter gates of one population grouped by parameter set.

    Returns ``[{'channels': (x,) or (x, y), 'gates': [gate_def, ...]}]`` in
    hierarchy order, or, with *channel_order* (channel names), ordered by
    the position of each set's x channel and then its y channel in it; the
    gates of a set keep their hierarchy order. Each group is drawn as one
    biplot (or histogram).
    """
    by_name = ag_core.gates_by_name(gate_defs)
    parent_gate = parent_gate or None
    parent_pop = parent_pop or 'root'
    groups: dict = {}
    for g in ag_core.ordered_gate_defs(gate_defs):
        if (g.get('parent_gate') or None) != parent_gate:
            continue
        if parent_gate is not None and (g.get('parent_popul') or 'root') != parent_pop:
            continue
        chans = _channels(g, by_name)
        if not chans:
            continue
        groups.setdefault(chans, []).append(by_name[g['gate_name']])
    plot_key = _plot_order_key(channel_order)
    return [{'channels': chans, 'gates': groups[chans]}
            for chans in sorted(groups, key=plot_key)]


def imported_fraction(gate_def: dict, pop: str):
    """Fraction of its parent that *pop* held in the imported sample, from the
    counts recorded at import, or None when they were not recorded."""
    src = gate_def.get('source') or {}
    count = (src.get('counts') or {}).get(pop)
    parent = src.get('parent_count')
    if not count or not parent:
        return None
    return float(count) / float(parent)


def fraction_discrepancy(current, imported, abs_tol: float = ABS_TOLERANCE,
                         rel_tol: float = REL_TOLERANCE) -> bool:
    """True when *current* differs from *imported* by at least *abs_tol*
    (fractional units) or *rel_tol* (relative to *imported*)."""
    if current is None or imported is None:
        return False
    diff = abs(float(current) - float(imported))
    if diff >= abs_tol:
        return True
    return imported >= _MIN_REFERENCE and diff / imported >= rel_tol


def matches_import_sample(gate_def: dict, sample_key: str) -> bool:
    """True when *sample_key* is the sample the counts were recorded on."""
    name = (gate_def.get('source') or {}).get('sample')
    if not name or not sample_key:
        return False
    key = str(sample_key).replace('\\', '/').rsplit('/', 1)[-1]
    return key.lower() == str(name).replace('\\', '/').rsplit('/', 1)[-1].lower()


def _labelled(gate_def: dict, entries: dict) -> dict:
    pops = gate_def.get('populations') or {}
    for name, entry in entries.items():
        entry['label'] = (pops.get(name) or {}).get('label', name)
    return entries


def with_thresholds(gate_def: dict, tx: float, ty: float | None,
                    axis_limits: dict | None = None, curves: dict | None = None) -> dict:
    """Template entries for a threshold gate moved to (tx[, ty]); *curves*
    ({axis: knots}) gives the axes whose thresholds are sloped (see
    ag_core.entry_curve)."""
    calc = ag_core.GateCalculator(axis_limits)
    return _labelled(gate_def, calc.threshold_boundaries(gate_def, float(tx),
                                                          None if ty is None else float(ty),
                                                          curves=curves))


def with_polygon(gate_def: dict, pop: str, polygon) -> dict:
    """Template entries with *pop*'s polygon replaced (closed), also for the
    populations that hold the events outside it."""
    entries = deepcopy(gate_def.get('template') or {})
    pts = [[float(x), float(y)] for x, y in polygon]
    if pts and pts[0] != pts[-1]:
        pts.append(list(pts[0]))
    entry = entries.setdefault(pop, {'threshold_x': None, 'threshold_y': None,
                                     'region': ag_core.REGION_INSIDE})
    entry['boundary'] = pts
    entry.pop('range', None)
    for other in entries.values():
        if other.get('region') == ag_core.REGION_OUTSIDE:
            other['boundary'] = deepcopy(pts)
    return _labelled(gate_def, entries)


def with_range(gate_def: dict, pop: str, lo: float, hi: float) -> dict:
    """Template entries with a 1-D range gate's limits replaced."""
    entries = deepcopy(gate_def.get('template') or {})
    lo, hi = float(min(lo, hi)), float(max(lo, hi))
    entry = entries.setdefault(pop, {'threshold_x': None, 'threshold_y': None,
                                     'region': ag_core.REGION_INSIDE})
    entry['range'] = [lo, hi]
    entry['boundary'] = [[lo, 0.0], [hi, 0.0], [hi, 1.0], [lo, 1.0], [lo, 0.0]]
    return _labelled(gate_def, entries)


def reset_template(gate_def: dict) -> dict:
    """The boundary as imported, or {} when no original was kept."""
    return deepcopy(gate_def.get('template_original') or {})


def polygon_vertices(polygon, max_vertices: int = 32) -> list:
    """An open vertex list for editing: the closing point dropped and, for
    long polygons, evenly thinned to *max_vertices*."""
    pts = np.asarray(polygon, dtype=float)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) > max_vertices:
        pts = pts[np.linspace(0, len(pts), max_vertices, endpoint=False).astype(int)]
    return [[float(x), float(y)] for x, y in pts]


def is_free_shape(gate_def: dict) -> bool:
    """True for a gate whose imported boundary is a drawn shape that no
    learning algorithm reproduces (a free polygon or 1-D range)."""
    return gate_def.get('gate_type') == 'free'


def histogram_proposal(gate_def: dict, positive_fraction, axis: str = 'x') -> str | None:
    """The algorithm the import's rule proposes for one axis of an imported
    threshold gate whose proposal follows the rule (``proposal_rule``
    RULE_HISTOGRAM or RULE_FRACTION), given the fraction of its parent on
    the positive side: 'mixture' above 25%, else 'tail'. *positive_fraction*
    is a number (the x axis) or {axis: fraction} (see positive_fractions).
    None when the rule does not apply or the fraction is unknown."""
    if gate_def.get('proposal_rule') not in (RULE_HISTOGRAM, RULE_FRACTION):
        return None
    if isinstance(positive_fraction, dict):
        positive_fraction = positive_fraction.get(axis)
    if positive_fraction is None:
        return None
    import ag_flowjo
    return ag_flowjo.histogram_algorithm(positive_fraction)


def positive_fractions(gate_def: dict, fractions: dict) -> dict:
    """{axis: fraction of the parent on the positive side} of a threshold
    gate, from its populations' fractions of the parent (*fractions*, e.g.
    the shapes as drawn on the review samples): the populations wholly on
    the positive side, else one minus those wholly on the negative side.
    Axes with neither are left out."""
    if gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES:
        return {}
    regions = ag_core.population_regions(gate_def)
    out = {}
    for axis in ag_core.threshold_axes(gate_def):
        def side(region):
            if gate_def.get('gate_type') == '1dsep':
                return '+' if region == ag_core.REGION_ABOVE else '-'
            return ag_core.region_sign(region, axis)
        plus = [fractions.get(p) for p, r in regions.items() if side(r) == '+']
        minus = [fractions.get(p) for p, r in regions.items() if side(r) == '-']
        if plus and None not in plus:
            out[axis] = float(sum(plus))
        elif minus and None not in minus:
            out[axis] = 1.0 - float(sum(minus))
    return out


def proposed_axis_algorithms(gate_def: dict, recommendation: str | None = None,
                             positive_fraction=None, evidence: dict | None = None) -> dict:
    """{axis: algorithm} a threshold gate trains with: its own per-axis
    algorithms once converted; while imported, the conversion target on x
    (convert_target) and, on y of a 2dsep gate, the algorithm chosen for y,
    else the rule's for y (evidence_axes when *evidence* from the review
    events is given, else histogram_proposal), else x's. The axes are those
    of evidence['definition'] when given (a gate converting to 1dsep has x
    only). {} for other gates."""
    gate_def = _scatter_source(gate_def, evidence)
    definition = (evidence or {}).get('definition') or gate_def
    if gate_def.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
        if gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES:
            return {}
        return {a: ag_core.axis_algorithm(gate_def, a) for a in ag_core.threshold_axes(gate_def)}
    if definition.get('gate_type') not in ag_core.THRESHOLD_TYPES:
        return {}
    axes = ag_core.threshold_axes(definition)
    ruled = evidence_axes(evidence) if evidence and gate_def.get('proposal_rule') in (
        RULE_HISTOGRAM, RULE_FRACTION) else {}
    x = convert_target(gate_def, recommendation, positive_fraction, evidence)[0]
    out = {'x': x}
    if 'y' in axes:
        gp = gate_def.get('gate_param') or {}
        y = gp.get('algorithm_y') or (ruled['y'][0] if 'y' in ruled else
                                      histogram_proposal(gate_def, positive_fraction, 'y'))
        out['y'] = y if y in trainable_algorithms(definition) else x
    return out


def convert_target(gate_def: dict, recommendation: str | None = None,
                   positive_fraction=None, evidence: dict | None = None):
    """The learning algorithm an imported gate converts to.

    Returns ``(algorithm, note)``; *algorithm* is None when the gate is not
    using its imported boundary. A gate still on the import's rule (see
    histogram_proposal) uses the rules on the review events (evidence_axes)
    when *evidence* is given, else *positive_fraction* (a number or {axis:
    fraction}) when one is given;
    otherwise the algorithm proposed at import comes first, then for
    threshold gates the recommended algorithm when there is one, else
    'tail'; singlet gates use 'singlets' and scatter shapes 'cells'.
    """
    if gate_def.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
        return None, ''
    gate_def = _scatter_source(gate_def, evidence)
    gate_type = gate_def.get('gate_type')
    allowed = trainable_algorithms(gate_def)
    if evidence and gate_def.get('proposal_rule') in (RULE_HISTOGRAM, RULE_FRACTION):
        ruled = evidence_axes(evidence).get('x')
        if ruled and ruled[0] in allowed:
            return ruled[0], ruled[1]
    by_rule = histogram_proposal(gate_def, positive_fraction)
    if by_rule in allowed:
        return by_rule, ''
    proposed = gate_def.get('proposed_algorithm')
    if proposed in allowed:
        return proposed, ''
    if gate_type in ag_core.THRESHOLD_TYPES:
        return (recommendation if recommendation in allowed else 'tail'), ''
    if gate_type == 'singlets':
        return 'singlets', ''
    if gate_type == 'free' and 'cells' in allowed:
        return 'cells', ''
    return (allowed[0] if allowed else None), ''


def convert_threshold_regions(populations: dict, old_type: str, old_x, old_y,
                              new_type: str, new_x, new_y) -> tuple[dict | None, str]:
    """Populations of a threshold gate changed between 1dsep and 2dsep,
    keeping their names (so the gates below them stay attached) and their
    sides of the shared separation parameter.

    2dsep → 1dsep separating on one of the two parameters: each population
    takes its side of that parameter; populations that span both sides, or
    share a side, cannot be kept (Split into 1D gates instead).
    1dsep → 2dsep with the separation parameter on one axis: each side
    becomes that half of the plot (two quadrants). Populations that all
    carry quadrants already (chosen in the gate editor) keep them.

    Returns (populations, '') or (None, reason). Other type changes return
    (populations unchanged, '').
    """
    out = deepcopy(populations)
    if (old_type, new_type) == ('2dsep', '1dsep'):
        axis = 'x' if new_x == old_x else ('y' if new_x == old_y else None)
        if axis is None:
            return None, "The separation parameter must be one of the 2dsep gate's two parameters."
        sides: dict = {}
        for pop, meta in out.items():
            region = meta.get('region')
            # A side already chosen in the gate editor's Side column stands.
            sign = ({ag_core.REGION_ABOVE: '+', ag_core.REGION_BELOW: '-'}.get(region)
                    or ag_core.region_sign(region, axis))
            if sign is None:
                return None, (f"'{pop}' lies on both sides of {new_x}; use Split into 1D gates "
                              "instead.")
            if sign in sides:
                return None, (f"'{sides[sign]}' and '{pop}' are on the same side of {new_x}; "
                              "use Split into 1D gates instead.")
            sides[sign] = pop
            meta['region'] = ag_core.REGION_ABOVE if sign == '+' else ag_core.REGION_BELOW
            meta['label_pos'] = 2 if sign == '+' else 1
        return out, ''
    if (old_type, new_type) == ('1dsep', '2dsep'):
        if out and all(ag_core.region_quadrants(m.get('region')) for m in out.values()):
            return out, ''
        axis = 'x' if old_x == new_x else ('y' if old_x == new_y else None)
        if axis is None:
            return None, "One of the 2dsep gate's parameters must be the 1dsep separation parameter."
        for pop, meta in out.items():
            sign = '+' if meta.get('region') == ag_core.REGION_ABOVE else '-'
            k = 1 if axis == 'x' else 3
            meta['region'] = ag_core.join_quadrants(q for q in ag_core.QUADRANT_REGIONS
                                                    if q[k] == sign)
        return out, ''
    return out, ''


# ---------------------------------------------------------------------------
# Conversion proposals from the review events
# ---------------------------------------------------------------------------

# Threshold axes, from the review events: the candidates of FIT_CANDIDATES
# are scored on every axis by how well their thresholds reproduce the shapes
# as drawn. The default is the threshold from a population above where that
# is a candidate, else tail; another candidate has to agree at least
# MIXTURE_MARGIN better, or UPSTREAM_MARGIN better where at most half of the
# population above carries the marker (see evidence_axes).
MIXTURE_MARGIN = 0.05
UPSTREAM_MARGIN = 0.10
# Without a fit, per axis: this much of the parent below raw zero gives
# tail, a cleanly separated 2-component fit (Ashman's D at least
# BIMODAL_ASHMAN_D) mixture, otherwise the 25% rule.
CENTRED_BELOW_ZERO = 0.40
BIMODAL_ASHMAN_D = 2.0
# 1dsep gates with less than SPANS_ZERO_BELOW of the parent below zero and
# more than REPLICATE_POSITIVE drawn positive: replicate (from the anchor).
SPANS_ZERO_BELOW = 0.05
REPLICATE_POSITIVE = 0.40
# A marker that more than UPSTREAM_FROM of the parent is drawn positive for
# leaves too few negative cells there to find the threshold. Candidates are
# then mixtures on the nearest UPSTREAM_LEVELS populations above that at most
# UPSTREAM_POSITIVE of the cells carry the marker in (see upstream_references).
UPSTREAM_FROM = 0.40
UPSTREAM_POSITIVE = 0.80
UPSTREAM_LEVELS = 4
MOSTLY_POSITIVE = 0.50
# A marker of a 2dsep gate drawn positive on less than this share of the
# parent has too few positive cells for a 2-component mixture.
LOW_POSITIVE = 0.10
# A two-marker gate's thresholds are sloped unless straight ones agree this
# much better with the shapes as drawn.
STRAIGHT_MARGIN = 0.10
# Outliers below the negatives count when they put tail more than this many
# times as far above the negatives' peak as robust_tail.
OUTLIER_RATIO = 3.0
# A drawn shape's axis whose edges leave out at most this share of the
# parent's events within the shape's band on the other axis separates
# nothing: the gate converts to 1dsep on the other axis. A scatter shape's
# edge leaving out more than this cuts there (see scatter_threshold).
SEPARATES_MIN = 0.01
# On an axis of a single shape only the edge on the side of its region
# counts, unless both edges leave out more than this share of the parent.
SEPARATES_BOTH = 0.05
FIT_ALGORITHMS = ('tail', 'robust_tail', 'blend', 'mixture', ag_core.ALGORITHM_REPLICATE)
UPSTREAM_CANDIDATES = tuple(f'upstream{k}' for k in range(1, UPSTREAM_LEVELS + 1))
WITHIN_CANDIDATES = ('mixture_low', 'mixture_high')
TAIL_CANDIDATES = ('robust_tail', 'tail')
_TWO = {'mixture_components': 2, 'mixture_cut': 'outer'}
# Candidates the shapes as drawn are fitted with: label → (algorithm, parameters).
FIT_CANDIDATES = {
    'tail': ('tail', {}),
    'robust_tail': ('robust_tail', {}),
    'blend': ('blend', {}),
    'mixture': ('mixture', _TWO),
    'mixture3_lower': ('mixture', {'mixture_components': 3, 'mixture_cut': 'lower'}),
    'mixture3_upper': ('mixture', {'mixture_components': 3, 'mixture_cut': 'upper'}),
    **{label: (ag_core.ALGORITHM_REPLICATE, {}) for label in UPSTREAM_CANDIDATES},
    'mixture_low': ('mixture', {**_TWO, 'within': '-'}),
    'mixture_high': ('mixture', {**_TWO, 'within': '+'}),
}
# Drawn edges on a channel at least this far apart are distinct levels (see
# three_component_cuts); a 3-component mixture's cut may move by less than
# this when the number of events changes.
DISTINCT_EDGE = 0.1
FIT_LABELS = {'tail': 'tail', 'robust_tail': 'robust_tail', 'blend': 'blend', 'mixture': 'mixture',
              'mixture3_lower': '3-component mixture, lower cut',
              'mixture3_upper': '3-component mixture, upper cut',
              **{label: 'mixture on a population above' for label in UPSTREAM_CANDIDATES},
              'mixture_low': 'mixture on the cells low on the other axis',
              'mixture_high': 'mixture on the cells high on the other axis'}
# Markers of CD4 T cells whose threshold is placed on the memory cells, which
# lie on this side of the threshold of the marker on the other axis: naive
# cells are nearly all CCR7+ and hide the negative ones.
MEMORY_MARKERS = {'CCR7': {'CD45RA': '-', 'CD45RO': '+'}, 'CD62L': {'CD45RA': '-', 'CD45RO': '+'}}
FIT_MAX_EVENTS = 10_000
EVIDENCE_MIN_EVENTS = 50
# A conversion is poor when one of the gate's populations shares less than
# this with the shape as drawn (population_agreements).
AGREEMENT_LIMIT = 0.5
# Populations with fewer events than this, drawn and calculated, say too
# little about a conversion to be compared.
AGREEMENT_MIN_EVENTS = 20
# A threshold gate drawn on the same channels as a gate above it, with drawn
# edges within this of that gate's, repeats it (see repeated_ancestor).
REPEAT_EDGE = 0.05


@dataclass
class CellTypes:
    """What the names of a model's populations and the panel say about the
    cells, for the expected marker expression (ag_expression)."""
    channel_map: dict       # channel → marker
    types: dict             # 'gate/pop' → cell type
    table: ag_expression.ExpressionTable
    db: GatingDatabase

    def antigen(self, channel) -> str:
        return str(self.channel_map.get(channel) or channel)


def cell_types(gate_defs: list[dict], channel_map: dict | None = None,
               species: str | None = None) -> CellTypes:
    """CellTypes of a model. Without *species* the panel's markers decide,
    and human is taken when they do not."""
    channel_map = channel_map or {}
    species = species or detect_species(channel_map)['species'] or HUMAN
    table = ag_expression.marker_expression(species)
    return CellTypes(channel_map, ag_expression.population_cell_types(gate_defs, table=table,
                                                                     species=species),
                     table, gating_database(species))


def _agreement(drawn: dict, calculated: dict) -> float | None:
    """Mean over the drawn populations of the events in both / events in
    the larger of drawn and calculated."""
    scores = []
    for pop, d in drawn.items():
        c = calculated.get(pop)
        if c is None:
            scores.append(0.0)
            continue
        nd, nc = int(d.sum()), int(c.sum())
        scores.append(float((c & d).sum()) / max(nd, nc) if max(nd, nc) else 1.0)
    return float(np.mean(scores)) if scores else None


def _shape_extent(gate_def: dict, pop: str, channel: str):
    """(lo, hi) of population *pop*'s drawn shape on *channel*, or None."""
    entry = (gate_def.get('template') or {}).get(pop) or {}
    chans = list(entry.get('shape_channels') or [])
    if channel not in chans:
        return None
    k = chans.index(channel)
    if entry.get('range') is not None and k == 0:
        return float(entry['range'][0]), float(entry['range'][1])
    coords = np.asarray(entry.get('boundary') or [], dtype=float)
    if coords.ndim != 2 or coords.shape[1] <= k or not len(coords):
        return None
    return float(coords[:, k].min()), float(coords[:, k].max())


def axis_cuts(gate_def: dict, parent: np.ndarray, index: dict) -> dict:
    """{axis: the largest share, over the gate's drawn shapes, of the
    parent's events within a shape's band on the other axis that the
    shape's edges on this axis leave out}, for a 2dsep gate with drawn
    shapes; {} otherwise. With a single shape only the edge on the side its
    region uses counts, unless both edges leave out more than SEPARATES_BOTH
    of the parent. An axis is left out when a shape's band holds fewer than
    20 events."""
    pops = list(gate_def.get('populations') or {})
    if gate_def.get('gate_type') != '2dsep' or not pops or not has_drawn_shape(gate_def):
        return {}
    chans = {a: ag_core.axis_channel(gate_def, a) for a in ('x', 'y')}
    if any(ch not in index for ch in chans.values()):
        return {}
    cuts = {'x': [], 'y': []}
    regions = ag_core.population_regions(gate_def)
    for pop in pops:
        ext = {a: _shape_extent(gate_def, pop, ch) for a, ch in chans.items()}
        if any(e is None for e in ext.values()):
            return {}
        if len(pops) == 1:
            for a, (lo, hi) in ext.items():
                v = parent[:, index[chans[a]]]
                if float(((v < lo) | (v > hi)).mean()) > SEPARATES_BOTH:
                    continue
                sign = ag_core.region_sign(regions[pop], a)
                ext[a] = (lo, np.inf) if sign == '+' else (-np.inf, hi) if sign == '-' else (lo, hi)
        inside = {a: (parent[:, index[chans[a]]] >= ext[a][0])
                  & (parent[:, index[chans[a]]] <= ext[a][1]) for a in ('x', 'y')}
        for a, other in (('x', 'y'), ('y', 'x')):
            band = inside[other]
            cuts[a].append(1.0 - float(inside[a][band].mean()) if int(band.sum()) >= 20 else None)
    return {a: max(v) for a, v in cuts.items() if v and all(c is not None for c in v)}


def separating_axis_dropped(gate_def: dict, parent: np.ndarray, index: dict) -> str | None:
    """The axis of a 2dsep gate whose drawn edges separate nothing: none of
    the shapes' edges on it leave out more than SEPARATES_MIN of the events
    in the shape's band on the other axis (see axis_cuts), or None. When
    both qualify, scatter goes before a marker (a viability gate on a sample
    with few dead cells), else the one leaving out fewer events. A single
    shape over three quadrants keeps both axes."""
    regions = list(ag_core.population_regions(gate_def).values())
    if len(regions) == 1 and len(ag_core.region_quadrants(regions[0])) == 3:
        return None
    cuts = axis_cuts(gate_def, parent, index)
    if len(cuts) != 2:
        return None
    none = [a for a, v in cuts.items() if v <= SEPARATES_MIN]
    if len(none) == 2:
        scatter = [a for a in none if ag_expression.is_scatter(ag_core.axis_channel(gate_def, a))]
        if len(scatter) == 1:
            return scatter[0]
    return min(cuts, key=cuts.get) if none else None


def diagonal_axis_dropped(gate_def: dict) -> str | None:
    """The axis of a single-shape 2dsep gate whose cut is the same leaning
    edge as the other axis's, or None.

    A shape drawn below a diagonal stream (Spike+ cells under a stream of
    CD57 spillover, say, drawn as x+y-) has one leaning edge, which is the
    separating edge of both axes: the lowest crossing on x at each height and
    the highest on y at each column trace the same line. Such a gate is one
    sloped separation, not two cuts: the axis whose population lies below
    (sign '-') is dropped and the other separates, drawn against it. When
    both or neither side is '-', None."""
    template = gate_def.get('template') or {}
    if gate_def.get('gate_type') != '2dsep' or len(template) != 1 \
            or not ag_core.is_shape_boundary(template):
        return None
    pop, entry = next(iter(template.items()))
    chx, chy = gate_def.get('gate_marker_x'), gate_def.get('gate_marker_y')
    chans = [c for c in entry.get('shape_channels') or [] if c]
    if len(chans) != 2 or set(chans) != {chx, chy} or chx == chy:
        return None
    if sloped_edge_channels(gate_def) != {chx, chy}:
        return None
    region = ag_core.population_regions(gate_def).get(pop)
    signs = {a: ag_core.region_sign(region, a) for a in ('x', 'y')}
    if sorted(str(v) for v in signs.values()) != ['+', '-']:
        return None
    coords = np.asarray(entry.get('boundary') or [], dtype=float)
    kx, ky = chans.index(chx), chans.index(chy)
    ys, x_edge = _separating_edge(coords, kx, signs['x'])
    xs, y_edge = _separating_edge(coords, ky, signs['y'])
    if len(ys) < 2 or len(xs) < 2:
        return None
    order = np.argsort(ys)
    inside = (y_edge >= ys.min()) & (y_edge <= ys.max())
    if inside.sum() < 2:
        return None
    gap = np.abs(np.interp(y_edge[inside], ys[order], x_edge[order]) - xs[inside])
    if float(np.mean(gap <= SLOPED_EDGE_MIN)) < 0.5:
        return None
    return 'x' if signs['x'] == '-' else 'y'


def without_axis(gate_def: dict, axis: str) -> dict:
    """Copy of a 2dsep gate as a 1dsep gate separating on its other axis,
    drawn against the dropped one on the same plot axes. Populations keep
    their names and sides; per-axis parameters of the kept axis become the
    1dsep's."""
    keep = 'y' if axis == 'x' else 'x'
    sep, view = ag_core.axis_channel(gate_def, keep), ag_core.axis_channel(gate_def, axis)
    pops, reason = convert_threshold_regions(gate_def.get('populations') or {}, '2dsep',
                                             gate_def.get('gate_marker_x'),
                                             gate_def.get('gate_marker_y'), '1dsep', sep, view)
    if pops is None:
        raise ValueError(reason)
    out = deepcopy(gate_def)
    out.update(gate_type='1dsep', gate_marker_x=sep, gate_marker_y=view, sep_axis=keep,
               populations=pops)
    gp = out.get('gate_param') or {}
    new_gp = {k: v for k, v in gp.items()
              if not (k.endswith('_x') or k.endswith('_y')) and k != 'algorithm'}
    for key in ('tail_fraction', 'mixture_components', 'mixture_cut', 'axis_lo', 'axis_hi',
                'threshold_factor', 'boundary_shape'):
        if f'{key}_{keep}' in gp:
            new_gp[key] = gp[f'{key}_{keep}']
    if ag_core.threshold_shift(gp, keep):
        new_gp['threshold_shift_x'] = ag_core.threshold_shift(gp, keep)
    if isinstance(gp.get(f'replicate_{keep}'), dict):
        new_gp['replicate_x'] = deepcopy(gp[f'replicate_{keep}'])
    out['gate_param'] = new_gp
    if gp.get(f'algorithm_{keep}') and out.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
        out['algorithm'] = gp[f'algorithm_{keep}']
    return out


_UNSET = object()


def default_reference(gate_defs: list[dict], gate_def: dict, anchor=_UNSET) -> str | None:
    """The anchor population (ag_core.anchor_population, or *anchor* when
    the caller has it) when it lies above the population *gate_def* is
    drawn on; None otherwise (a gate drawn on the anchor, above it or
    beside it has no default reference)."""
    if anchor is _UNSET:
        anchor = ag_core.anchor_population(gate_defs)
    if anchor is None:
        return None
    by_name = ag_core.gates_by_name(gate_defs)
    g = by_name.get(gate_def.get('parent_gate'))
    seen = set()
    while g is not None and g['gate_name'] not in seen and g.get('parent_gate'):
        seen.add(g['gate_name'])
        if ag_core.population_key(g['parent_gate'], g.get('parent_popul') or 'root') == anchor:
            return anchor
        g = by_name.get(g['parent_gate'])
    return None


def _drawn_threshold(gate_def: dict) -> float | None:
    """A 1dsep gate's drawn threshold on its separation channel: the lower
    edge of the shapes on the positive side, else the upper edge of those
    on the negative side."""
    ch = gate_def.get('gate_marker_x')
    regions = ag_core.population_regions(gate_def)
    above = [_shape_extent(gate_def, p, ch) for p, r in regions.items() if r == ag_core.REGION_ABOVE]
    below = [_shape_extent(gate_def, p, ch) for p, r in regions.items() if r == ag_core.REGION_BELOW]
    if above and None not in above:
        return min(e[0] for e in above)
    if below and None not in below:
        return max(e[1] for e in below)
    return None


def split_steps(gate_def: dict, names: dict | None = None) -> list[dict] | None:
    """Steps for split_2dsep when a 2dsep gate has one population on a whole
    side of one channel and one population in each quadrant on the other
    side: that channel first, then the other on that side. Each step's
    'algorithm' is 'tail' (the gates are proposed afresh after the split).
    None for other layouts."""
    if gate_def.get('gate_type') != '2dsep':
        return None
    regions = ag_core.population_regions(gate_def)
    if len(regions) != 3:
        return None
    chans = {'x': gate_def.get('gate_marker_x'), 'y': gate_def.get('gate_marker_y')}
    for a, b in (('x', 'y'), ('y', 'x')):
        whole = [p for p, r in regions.items()
                 if ag_core.region_sign(r, a) is not None and ag_core.region_sign(r, b) is None]
        if len(whole) != 1:
            continue
        side = ag_core.region_sign(regions[whole[0]], a)
        rest = [r for p, r in regions.items() if p != whole[0]]
        if all(len(ag_core.region_quadrants(r)) == 1 and ag_core.region_sign(r, a) not in (None, side)
               for r in rest) and len({ag_core.region_sign(r, b) for r in rest}) == 2:
            return [{'channel': chans[a], 'algorithm': 'tail', 'view': chans[b], 'sep_axis': a},
                    {'channel': chans[b], 'algorithm': 'tail', 'view': chans[a], 'sep_axis': b}]
    return None


def _apply_candidate(definition: dict, axis: str, label: str) -> None:
    """Give one axis of a threshold gate the FIT_CANDIDATES entry *label*,
    in place."""
    algo, params = FIT_CANDIDATES[label]
    gp = definition.setdefault('gate_param', {})
    suffix = f'_{axis}' if definition.get('gate_type') == '2dsep' else ''
    if suffix:
        gp[f'algorithm_{axis}'] = algo
    else:
        definition['algorithm'] = algo
    for key in ('mixture_components', 'mixture_cut', 'within'):
        gp.pop(f'{key}{suffix}', None)
    for key, value in params.items():
        gp[f'{key}{suffix}'] = value


@dataclass(frozen=True)
class _Cut:
    """Threshold of one axis, with the knots of a sloped one."""
    threshold: float
    curve: tuple = ()

    @classmethod
    def of(cls, entry: dict, axis: str):
        t = entry.get(f'threshold_{axis}')
        return None if t is None else cls(float(t), tuple(map(tuple, entry.get(f'curve_{axis}') or ())))

    def fix(self, gate_param: dict, axis: str) -> None:
        gate_param[f'fixed_threshold_{axis}'] = self.threshold
        gate_param.pop(f'fixed_curve_{axis}', None)
        if self.curve:
            gate_param[f'fixed_curve_{axis}'] = [list(k) for k in self.curve]


def _calculated(calc, events: np.ndarray, definition: dict, index: dict) -> dict:
    """Boundary of a candidate definition, {} when it cannot be calculated."""
    try:
        return calc.calculate(events, definition, index) or {}
    except Exception:
        return {}


def _fit_scores(gate_def: dict, parent: np.ndarray, index: dict, drawn: dict,
                calc, candidates: dict, given: dict | None = None) -> dict:
    """{tuple of per-axis candidate labels: agreement with the drawn masks}
    for every combination of *candidates* ({axis: [FIT_CANDIDATES labels]},
    [None] for an axis kept as it is). Each candidate's thresholds are
    calculated once; the combinations reuse them. *given* ({axis: {label:
    _Cut}}) holds the cuts found on populations above."""
    axes = list(candidates)
    given = given or {}
    ready = {*UPSTREAM_CANDIDATES, *WITHIN_CANDIDATES}
    labels = sorted({lab for a in axes for lab in candidates[a] if lab} - ready)
    cuts = {}
    for label in labels or [None]:
        d = deepcopy(gate_def)
        if d.get('gate_type') == '2dsep':
            d['algorithm'] = 'tail'
        for a in axes:
            if label is not None and label in candidates[a]:
                _apply_candidate(d, a, label)
        boundary = _calculated(calc, parent, d, index)
        if boundary:
            first = next(iter(boundary.values()))
            cuts[label] = {a: _Cut.of(first, a) for a in axes}
    if not cuts:
        return {}
    kept = next(iter(cuts.values()))
    for a in axes:
        for label, cut in (given.get(a) or {}).items():
            cuts.setdefault(label, {})[a] = cut
    one_side: dict = {}

    def cut_within(axis, label, limit):
        """Cut of a mixture on the cells on one side of the other axis's cut."""
        key = (axis, label, limit)
        if key not in one_side:
            one_side[key] = None
            other = 'y' if axis == 'x' else 'x'
            along = parent[:, index[ag_core.axis_channel(gate_def, axis)]]
            v = parent[:, index[ag_core.axis_channel(gate_def, other)]]
            knots = np.asarray(limit.curve) if limit.curve else None
            side = (v >= ag_core.threshold_function(knots, limit.threshold)(along)) \
                == (FIT_CANDIDATES[label][1]['within'] == '+')
            if int(side.sum()) >= EVIDENCE_MIN_EVENTS:
                d = deepcopy(gate_def)
                _apply_candidate(d, axis, label)
                d['algorithm'] = 'tail'
                d['gate_param'].pop(f'within_{axis}', None)
                limit.fix(d['gate_param'], other)
                boundary = _calculated(calc, parent[side], d, index)
                if boundary:
                    one_side[key] = _Cut.of(next(iter(boundary.values())), axis)
        return one_side[key]

    out = {}
    for combo in itertools.product(*(candidates[a] for a in axes)):
        within = [lab in WITHIN_CANDIDATES for lab in combo]
        if sum(within) > 1:
            continue
        chosen: dict = {}
        for k in sorted(range(len(axes)), key=lambda i: within[i]):
            a, lab = axes[k], combo[k]
            if within[k]:
                cut = cut_within(a, lab, chosen[axes[1 - k]])
            else:
                cut = kept.get(a) if lab is None else cuts.get(lab, {}).get(a)
            if cut is None:
                break
            chosen[a] = cut
        if len(chosen) < len(axes):
            continue
        d = deepcopy(gate_def)
        d['algorithm'] = 'tail'
        for a, cut in chosen.items():
            cut.fix(d.setdefault('gate_param', {}), a)
        boundary = _calculated(calc, parent, d, index)
        if not boundary:
            continue
        try:
            masks = ag_core.population_masks(d, boundary, parent, index)
        except Exception:
            continue
        score = _agreement(drawn, masks) if masks else None
        if score is not None:
            out[combo] = score
    return out


def _shape_scores(gate_def: dict, definition: dict, parent: np.ndarray, index: dict, drawn: dict,
                  calc, candidates: dict, upstream: dict) -> dict:
    """_fit_scores of *definition* with its slopes or, for the combinations
    where that agrees at least STRAIGHT_MARGIN better, without them. An axis
    whose drawn edge leans, or whose shape was chosen for *gate_def* by hand,
    keeps its shape."""
    def given(straight=()):
        return {a: {lab: u['straight'] if a in straight else u['cut'] for lab, u in found.items()
                    if a not in straight or u['straight'] is not None}
                for a, found in upstream.items()}

    sloped = _fit_scores(definition, parent, index, drawn, calc, candidates, given())
    axes = _free_slopes(gate_def, definition)
    keys = [ag_core.boundary_shape_key(definition, a) for a in axes]
    if not any(definition['gate_param'].get(k) == ag_core.BOUNDARY_SLOPED for k in keys):
        return sloped
    flat = deepcopy(definition)
    flat['gate_param'].update({k: ag_core.BOUNDARY_STRAIGHT for k in keys})
    straight = _fit_scores(flat, parent, index, drawn, calc, candidates, given(axes))
    return {combo: straight[combo] if combo in straight and (
                combo not in sloped or straight[combo] >= sloped[combo] + STRAIGHT_MARGIN)
            else sloped[combo] for combo in {**sloped, **straight}}


def _free_slopes(gate_def: dict, definition: dict) -> list:
    """Axes of *definition* whose threshold may be sloped or straight as
    agrees better: the drawn edge does not lean and no shape was chosen for
    the gate by hand."""
    leaning = sloped_edge_channels(gate_def)
    own = gate_def.get('gate_param') or {}
    return [a for a in ag_core.threshold_axes(definition)
            if ag_core.axis_channel(definition, a) not in leaning
            and (gate_def.get('gate_type') != definition.get('gate_type')
                 or own.get(ag_core.boundary_shape_key(definition, a)) is None)]


def channel_edge(gate_def: dict, channel: str) -> float | None:
    """Drawn edge of a threshold gate on *channel*: the median, over the
    populations wholly on one side of the channel's threshold, of their
    drawn edge (lower edge on the positive side, upper edge on the negative
    side); None when there is none."""
    if gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES \
            or not ag_core.is_shape_boundary(gate_def.get('template') or {}):
        return None
    axes = [a for a in ag_core.threshold_axes(gate_def) if ag_core.axis_channel(gate_def, a) == channel]
    if not axes:
        return None
    vals = []
    for pop, region in ag_core.population_regions(gate_def).items():
        if gate_def.get('gate_type') == '1dsep':
            sign = '+' if region == ag_core.REGION_ABOVE else '-'
        else:
            sign = ag_core.region_sign(region, axes[0])
        ext = _shape_extent(gate_def, pop, channel)
        if sign is None or ext is None:
            continue
        vals.append(ext[0] if sign == '+' else ext[1])
    return float(np.median(vals)) if vals else None


def three_component_cuts(gate_def: dict, gate_defs: list[dict]) -> dict:
    """{channel: 'lower' or 'upper'}: the axes offered a 3-component
    mixture. The drawn edges that the imported threshold gates on the same
    population or on one below it (the gate included) draw on each of the
    gate's channels fall into clusters at least DISTINCT_EDGE apart; with two or more, a gate
    whose edge lies in the lowest cluster is offered the lower cut, in the
    highest the upper cut."""
    out = {}
    if gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES:
        return out
    def line(g):
        return [key for key, _type in ag_expression.parent_line(g, gate_defs, {})]

    parent = next(iter(line(gate_def)), None)
    sibs = [g for g in gate_defs if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED
            and (parent is None or parent in line(g))]
    for axis in ag_core.threshold_axes(gate_def):
        ch = ag_core.axis_channel(gate_def, axis)
        own = channel_edge(gate_def, ch)
        if own is None:
            continue
        edges = np.sort([e for g in sibs if (e := channel_edge(g, ch)) is not None])
        if len(edges) < 2:
            continue
        cluster = np.concatenate([[0], np.cumsum(np.diff(edges) >= DISTINCT_EDGE)])
        if cluster.max() == 0:
            continue
        k = int(cluster[int(np.argmin(np.abs(edges - own)))])
        if k == 0:
            out[ch] = 'lower'
        elif k == int(cluster.max()):
            out[ch] = 'upper'
    return out


def repeated_ancestor(gate_def: dict, gate_defs: list[dict]) -> str | None:
    """The closest gate above a threshold gate that is drawn on the same
    threshold channels with drawn edges within REPEAT_EDGE of its own on
    every channel (the gate only splits its parent again on the thresholds
    that defined it), or None."""
    def channels(g):
        return [ag_core.axis_channel(g, a) for a in ag_core.threshold_axes(g)]

    if gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES \
            or not ag_core.is_shape_boundary(gate_def.get('template') or {}):
        return None
    chans = channels(gate_def)
    by_name = ag_core.gates_by_name(gate_defs)
    g = by_name.get(gate_def.get('parent_gate'))
    seen = set()
    while g is not None and g['gate_name'] not in seen:
        seen.add(g['gate_name'])
        if g.get('gate_type') in ag_core.THRESHOLD_TYPES \
                and ag_core.is_shape_boundary(g.get('template') or {}):
            other = channels(g)
            if len(other) == len(chans) and set(other) == set(chans):
                edges = [(channel_edge(gate_def, ch), channel_edge(g, ch)) for ch in chans]
                if all(a is not None and b is not None and abs(a - b) <= REPEAT_EDGE
                       for a, b in edges):
                    return g['gate_name']
        g = by_name.get(g.get('parent_gate')) if g.get('parent_gate') else None
    return None


def scatter_threshold(gate_def: dict, parent: np.ndarray, index: dict, d: int,
                      peak: float) -> dict | None:
    """A free gate with one drawn scatter shape as a threshold gate, or None
    when it stays a cell gate.

    For each scatter axis, the shares of the parent's events within the
    shape's band on the other axis that its lower and upper edges leave out.
    The shape stays a cell gate when its lower edge on the debris axis *d*
    lies below the density peak there (*peak*) and leaves out more than
    SEPARATES_MIN (a debris cut), unless its lower edge on the other axis
    leaves out more than that and more than MOSTLY_POSITIVE: the cells high
    there (monocytes on side scatter) take a threshold on that axis alone,
    marked 'above_debris'. Otherwise each axis takes the side of its
    edge leaving out more, when that is more than SEPARATES_MIN: both axes
    make a 2dsep gate, one a 1dsep gate drawn against the other. The result
    is still imported, with proposal rule RULE_FRACTION."""
    template = gate_def.get('template') or {}
    if len(template) != 1:
        return None
    pop, entry = next(iter(template.items()))
    chans = list(ag_core.shape_channels(gate_def))
    coords = np.asarray(entry.get('boundary') or [], dtype=float)
    if len(chans) != 2 or coords.ndim != 2 or coords.shape[1] != 2:
        return None
    ext = [(float(coords[:, k].min()), float(coords[:, k].max())) for k in (0, 1)]
    cut = np.zeros((2, 2))
    for k in (0, 1):
        o = 1 - k
        vo = parent[:, index[chans[o]]]
        band = (vo >= ext[o][0]) & (vo <= ext[o][1])
        if int(band.sum()) < 20:
            return None
        v = parent[band, index[chans[k]]]
        cut[k] = (float((v < ext[k][0]).mean()), float((v > ext[k][1]).mean()))
    debris = ext[d][0] < peak and cut[d, 0] > SEPARATES_MIN
    if debris and cut[1 - d, 0] <= max(MOSTLY_POSITIVE, cut[d, 0]):
        return None
    signs = [None if cut[k].max() <= SEPARATES_MIN else ('+' if cut[k, 0] >= cut[k, 1] else '-')
             for k in (0, 1)]
    if debris:
        signs[d] = None
    if all(s is None for s in signs):
        return None
    out = deepcopy(gate_def)
    if None in signs:
        k = 0 if signs[0] is not None else 1
        out.update(gate_type='1dsep', gate_marker_x=chans[k], gate_marker_y=chans[1 - k],
                   sep_axis='xy'[k])
        region = ag_core.REGION_ABOVE if signs[k] == '+' else ag_core.REGION_BELOW
    else:
        out.update(gate_type='2dsep', gate_marker_x=chans[0], gate_marker_y=chans[1], sep_axis='x')
        region = f"x{signs[0]}y{signs[1]}"
    pos = {v['region']: v['label_pos']
           for v in ag_core.default_populations_for_type(out['gate_type']).values()}
    out['populations'][pop].update(region=region, label_pos=pos.get(region, 1))
    out['template'][pop]['region'] = region
    out['gate_param'] = {k: v for k, v in (gate_def.get('gate_param') or {}).items()
                         if k not in ('debris_axis', 'cell_side')}
    out.update(algorithm=ag_core.ALGORITHM_IMPORTED, proposed_algorithm='mixture',
               proposal_rule=RULE_FRACTION)
    if debris:
        out['above_debris'] = True
    return out


def _stable_cuts(cuts, sample: np.ndarray, everything: np.ndarray) -> list:
    """Those of the 3-component mixture *cuts* ('lower', 'upper') that lie
    within DISTINCT_EDGE of each other on the sampled and on all events of
    the parent (on half of the sample when it holds them all): the third
    component can settle elsewhere when the number of events changes."""
    if len(everything) <= len(sample):
        everything = sample[::2]
    lo = ag_core.default_axis_lo('mixture')

    def at(v, cut):
        return ag_core.threshold_mixture(ag_core.crop_to_region(v, lo, 1.0), 3, cut=cut)
    return [c for c in cuts if abs(at(sample, c) - at(everything, c)) < DISTINCT_EDGE]


def _outlying_negatives(populations) -> bool:
    """Whether outliers below the negatives displace the tail threshold in
    any of the arrays: it lies more than OUTLIER_RATIO times as far above the
    negatives' peak as robust_tail."""
    for x in populations:
        if len(x) < ag_core.MIN_EVENTS:
            continue
        peak = ag_core.negative_peak(x)
        if ag_core.threshold_tail(x) - peak > \
                OUTLIER_RATIO * (ag_core.threshold_robust_tail(x) - peak):
            return True
    return False


def upstream_references(gate_def: dict, axis: str, gate_defs: list[dict], data: np.ndarray,
                        index: dict, result, anchor: str | None, calc, preferred=None) -> dict:
    """Populations above a gate to find the threshold of *axis* on, nearest
    first: {UPSTREAM_CANDIDATES label: {'population', 'share' (of the parent
    above the drawn edge), 'share_above' (of that population), 'cut' and
    'straight' (the mixture's _Cut there with and without a slope)}}.

    {} when at most UPSTREAM_FROM of the parent lies above the drawn edge,
    or no population above it, up to the anchor, has at most
    UPSTREAM_POSITIVE of its events there. *preferred*, called
    with the populations found, gives the ones that gates drawn at the same
    place use; the first of them is tried first."""
    channel = ag_core.axis_channel(gate_def, axis)
    edge = channel_edge(gate_def, channel)
    if edge is None or channel not in index or ag_expression.is_scatter(channel):
        return {}
    values = data[:, index[channel]]
    share = float((values[result.parent_masks[gate_def['gate_name']]] >= edge).mean())
    line = [key for key, _type in ag_expression.parent_line(gate_def, gate_defs, {})]
    if share <= UPSTREAM_FROM or not line or line[0] == anchor:
        return {}
    above = line[1:line.index(anchor) + 1] if anchor in line else line[1:]
    by_name = ag_core.gates_by_name(gate_defs)
    shares = {}
    for key in above:
        mask = result.population_mask(*ag_core.split_population_key(key, by_name))
        if mask is not None and int(mask.sum()) >= EVIDENCE_MIN_EVENTS:
            positive = float((values[mask] >= edge).mean())
            if positive <= UPSTREAM_POSITIVE and positive < share:
                shares[key] = positive
    order = list(itertools.islice(preferred(shares), 1)) if preferred and len(shares) > 1 else []
    out = {}
    for population in order + [k for k in shares if k not in order]:
        if len(out) == UPSTREAM_LEVELS:
            break
        d = deepcopy(gate_def)
        gp = d.setdefault('gate_param', {})
        gp[f'replicate_{axis}'] = {'population': population, 'algorithm': 'mixture'}
        if d.get('gate_type') == '2dsep':
            d['algorithm'] = gp['algorithm_x'] = gp['algorithm_y'] = 'tail'
            gp[f'algorithm_{axis}'] = ag_core.ALGORITHM_REPLICATE
        else:
            d['algorithm'] = ag_core.ALGORITHM_REPLICATE
        found = []
        for _shape in ('as set', 'straight'):
            fixed, _reason = ag_core.fix_replicated_axes(d, data, index, result, by_name,
                                                         calc.transforms,
                                                         axis_limits=calc.axis_limits)
            fgp = (fixed or {}).get('gate_param') or {}
            found.append(_Cut.of({f'threshold_{axis}': fgp.get(f'fixed_threshold_{axis}'),
                                  f'curve_{axis}': fgp.get(f'fixed_curve_{axis}')}, axis))
            gp[ag_core.boundary_shape_key(d, axis)] = ag_core.BOUNDARY_STRAIGHT
        if found[0] is None or not np.isfinite(found[0].threshold):
            continue
        out[UPSTREAM_CANDIDATES[len(out)]] = {
            'population': population, 'share': share, 'share_above': shares[population],
            'cut': found[0], 'straight': found[1]}
    return out


def _pick_fit(fit: dict, clear: list | None = None) -> tuple | None:
    """The candidate combination chosen from fit scores ({per-axis labels:
    agreement}): the best-scoring one, then, axis by axis, the default (a
    threshold from a population above, nearest first, where that is a
    candidate, else robust_tail or tail) unless the other agrees at least
    MIXTURE_MARGIN better. *clear* lists per axis the labels of populations
    above of which at most half carry the marker: these give way only to an
    agreement UPSTREAM_MARGIN better."""
    if not fit:
        return None
    best = max(fit, key=fit.get)
    for k in range(len(best)):
        labels = {combo[k] for combo in fit}
        above = [lab for lab in UPSTREAM_CANDIDATES if lab in labels]
        default = above or [lab for lab in TAIL_CANDIDATES if lab in labels][:1]
        if best[k] is None:
            continue
        simpler = default[:default.index(best[k])] if best[k] in default else default
        for lab in simpler:
            alt = best[:k] + (lab,) + best[k + 1:]
            margin = UPSTREAM_MARGIN if clear and lab in clear[k] and best[k] not in above \
                else MIXTURE_MARGIN
            if alt in fit and fit[alt] > fit[best] - margin:
                best = alt
                break
    return best


def axis_agreements(fit: dict, chosen: tuple | None) -> list:
    """Per axis of the chosen combination (None for an axis kept as it
    is): (agreement with the default tail, agreement with the best-scoring
    other candidate, that candidate's label, 'tail' or 'robust_tail'), the
    other axis as chosen."""
    out = []
    if chosen is None:
        return out
    for k, lab in enumerate(chosen):
        if lab is None:
            out.append(None)
            continue
        labels = {c[k] for c in fit}
        default = next((t for t in TAIL_CANDIDATES if t in labels), 'tail')
        same = {c[k]: v for c, v in fit.items()
                if c[:k] + c[k + 1:] == chosen[:k] + chosen[k + 1:]}
        others = {c: v for c, v in same.items() if c not in (None, default)}
        best = max(others, key=others.get) if others else None
        out.append((same.get(default), others.get(best), best, default))
    return out


def _scatter_source(gate_def: dict, evidence: dict | None) -> dict:
    """The gate a proposal starts from: a single scatter shape the evidence
    turned into a threshold gate (evidence['scatter_threshold']), else the
    gate itself."""
    if evidence and evidence.get('scatter_threshold'):
        return evidence['definition']
    return gate_def


def _split_type(gate_def: dict, line: list, types: dict) -> str | None:
    """Cell type that decides on a split boundary: that of the nearest
    recognised population from the parent upwards, or NK cells when the
    parent is not recognised and the gate divides it into CD56bright and
    CD56dim NK cells."""
    daughters = {types.get(ag_core.population_key(gate_def['gate_name'], p))
                 for p in gate_def.get('populations') or {}}
    if line and line[0][1] is None and {'CD56bright NK', 'CD56dim NK'} <= daughters:
        return 'NK'
    return next((t for _key, t in line if t), None)


def conversion_evidence(gate_def: dict, gate_defs: list[dict], data: np.ndarray, index: dict,
                        result, axis_limits: dict | None, zeros: dict, anchor=_UNSET,
                        transforms: dict | None = None, cells: CellTypes | None = None,
                        evidence_of=None) -> dict:
    """What the review events say about converting an imported gate.

    *result* gates *data* with the hierarchy as reviewed (parent masks and
    population masks); *zeros* is {channel: raw zero in display units}.
    *cells* (cell_types) says what the names of the populations and markers
    mean; by default it is read from *gate_defs*. *evidence_of* returns the
    evidence of another gate: gates drawn at the same place then share the
    population above that their thresholds are found on.
    Returns {} when the gate has no drawn shape or too few parent events,
    else a dict with:

    definition        the gate the proposal applies to: the gate itself,
                      as 1dsep when the drawn edges on an axis separate
                      nothing (drop_axis), or a single scatter shape as a
                      threshold gate (scatter_threshold); with the slopes of
                      a gate on two markers (ag_expression.give_slopes) or
                      a split boundary (split_rule);
    drop_axis         that axis, or None;
    scatter_threshold True when a scatter shape became a threshold gate
                      (see scatter_threshold);
    repeats           the gate above whose thresholds it repeats
                      (repeated_ancestor), or None;
    positive          {axis: fraction of the parent on the positive side}
                      of the shapes as drawn (positive_fractions);
    below_zero        {axis: fraction of the parent below raw zero};
    bimodal           {axis: parent cleanly bimodal (BIMODAL_ASHMAN_D)},
                      used when no fit is available;
    fit               {per-axis candidate tuple: agreement with the shapes
                      as drawn}, for the candidates each axis is offered
                      (_axis_candidates);
    upstream          {axis: upstream_references};
    split_rule        ag_expression.find_split_rule of the gate, or None;
    straight          axes whose slope is given up, because a straight
                      threshold agrees STRAIGHT_MARGIN better, and
                      main_negatives True when slopes for rare populations
                      agree no better than those of the main negatives;
    expected          {axis: (algorithm, reason, parameters)} replacing tail
                      where most of the parent should carry the marker
                      (ag_expression.algorithms_for_positives);
    reference         default reference population (default_reference)
                      of a 1dsep gate, with reference_positive (its share
                      on the positive side of the drawn threshold);
    split             split_steps of a 2dsep gate without a split_rule, or
                      None;
    cell_side         for a scatter shape kept as a cell gate:
                      CELL_SIDE_DEBRIS when the drawn shape's upper edge on
                      the forward-scatter axis lies below the density peak
                      (kde_mode), else CELL_SIDE_CELLS.
    """
    name = gate_def['gate_name']
    parent_mask = result.parent_masks.get(name) if result is not None else None
    template = gate_def.get('template') or {}
    if parent_mask is None or not ag_core.is_shape_boundary(template) \
            or int(parent_mask.sum()) < EVIDENCE_MIN_EVENTS:
        return {}
    parent = data[parent_mask]
    if len(parent) > FIT_MAX_EVENTS:
        rng = np.random.default_rng(42)
        parent = parent[np.sort(rng.choice(len(parent), FIT_MAX_EVENTS, replace=False))]
    if any(ch not in index for ch in ag_core.shape_channels(gate_def)):
        return {}
    drawn = ag_core.population_masks(gate_def, template, parent, index, axis_limits=axis_limits)
    evidence = {'definition': gate_def, 'drop_axis': None, 'n': int(parent_mask.sum()),
                'repeats': repeated_ancestor(gate_def, gate_defs)}
    if gate_def.get('gate_type') == 'free':
        gp = gate_def.get('gate_param') or {}
        d = 1 if gp.get('debris_axis') == 'y' else 0
        chans = ag_core.shape_channels(gate_def)
        if len(chans) != 2 or not drawn:
            return evidence
        peak = ag_core.kde_mode(parent[:, index[chans[d]]])
        upper = max(float(np.asarray(e['boundary'], dtype=float)[:, d].max())
                    for e in template.values())
        if upper < peak:
            evidence['cell_side'] = ag_core.CELL_SIDE_DEBRIS
            return evidence
        scatter = scatter_threshold(gate_def, parent, index, d, peak)
        if scatter is None:
            evidence['cell_side'] = ag_core.CELL_SIDE_CELLS
            return evidence
        gate_def = scatter
        above_debris = bool(gate_def.pop('above_debris', False))
        evidence.update(definition=scatter, scatter_threshold=True)
    else:
        above_debris = False
    if gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES:
        return evidence
    cells = cell_types(gate_defs) if cells is None else cells
    if anchor is _UNSET:
        anchor = ag_core.anchor_population(gate_defs)
    line = ag_expression.parent_line(gate_def, gate_defs, cells.types)
    split_type = _split_type(gate_def, line, cells.types)
    definition = gate_def
    drop = separating_axis_dropped(gate_def, data[parent_mask], index)
    if drop is None:
        drop = diagonal_axis_dropped(gate_def)
    rule = ag_expression.find_split_rule(gate_def, split_type, cells.channel_map)
    if rule is not None and rule['alone'] and gate_def.get('gate_type') == '2dsep':
        drop = 'y' if rule['axis'] == 'x' else 'x'
    if drop is not None:
        try:
            definition = without_axis(gate_def, drop)
            evidence['drop_axis'] = drop
        except ValueError:
            definition = gate_def
    rule = ag_expression.find_split_rule(definition, split_type, cells.channel_map)
    definition = (ag_expression.give_slopes(definition, cells.channel_map) if rule is None
                  else ag_expression.give_split_boundary(definition, rule))
    evidence.update(definition=definition, split_rule=rule,
                    split=split_steps(definition) if rule is None else None)
    fractions = {p: float(m.mean()) for p, m in drawn.items()}
    evidence['positive'] = positive_fractions(definition, fractions)
    below, bimodal = {}, {}
    for axis in ag_core.threshold_axes(definition):
        ch = ag_core.axis_channel(definition, axis)
        if ch not in index:
            continue
        if ch in zeros:
            below[axis] = float((parent[:, index[ch]] < float(zeros[ch])).mean())
        bimodal[axis] = ag_core.bimodality_ashman_d(parent[:, index[ch]], seed=42) >= BIMODAL_ASHMAN_D
    evidence['below_zero'] = below
    evidence['bimodal'] = bimodal
    calc = ag_core.GateCalculator(axis_limits, transforms)
    evidence['upstream'] = upstream = {}
    for axis in ag_core.threshold_axes(definition):
        found = upstream_references(
            definition, axis, gate_defs, data, index, result, anchor, calc,
            functools.partial(_shared_populations, definition, axis, gate_defs, evidence_of))
        if found:
            upstream[axis] = found
    gp = definition.get('gate_param') or {}
    three = three_component_cuts(gate_def, gate_defs)
    two = definition.get('gate_type') == '2dsep'
    if not two and above_debris:
        candidates = {'x': ['mixture']}
    else:
        everything = data[parent_mask]
        above = data[result.parent_masks[gate_def['parent_gate']]] \
            if gate_def.get('parent_gate') in result.parent_masks else data[:0]
        candidates = {
            a: [None] if two and gp.get(f'algorithm_{a}') else
            _axis_candidates(definition, a, parent, everything, above, index, three, line, cells,
                             list(upstream.get(a) or {}))
            for a in ag_core.threshold_axes(definition)}
    if not two or ag_core.ALGORITHM_REPLICATE not in (gp.get('algorithm_x'), gp.get('algorithm_y')):
        evidence['fit'] = _shape_scores(gate_def, definition, parent, index, drawn, calc, candidates,
                                        upstream)
    if not two:
        ref = default_reference(gate_defs, definition, anchor)
        threshold = _drawn_threshold(definition)
        ch = definition.get('gate_marker_x')
        if ref is not None and threshold is not None and ch in index:
            mask = result.population_mask(*ag_core.split_population_key(ref, result.masks))
            if mask is not None and int(mask.sum()) >= EVIDENCE_MIN_EVENTS:
                evidence['reference'] = ref
                evidence['reference_positive'] = float((data[mask, index[ch]] >= threshold).mean())
    evidence.update(_better_slopes(gate_def, evidence, gate_defs, data, index, result, calc,
                                   parent, drawn))
    if gate_def.get('proposal_rule') in (RULE_HISTOGRAM, RULE_FRACTION):
        evidence['expected'] = ag_expression.algorithms_for_positives(
            proposed_definition(gate_def, evidence=evidence), gate_defs, cells.channel_map,
            cells.types, cells.table)
    return evidence


def gates_drawn_alike(gate_def: dict, gate_defs: list[dict], channel: str | None = None) -> list:
    """The threshold gates before *gate_def* in the hierarchy whose drawn edge
    on *channel* (default: any of its channels) lies within REPEAT_EDGE of
    its own."""
    channels = [ag_core.axis_channel(gate_def, a) for a in ag_core.threshold_axes(gate_def)] \
        if channel is None else [channel]
    edges = {ch: e for ch in channels if (e := channel_edge(gate_def, ch)) is not None}
    out = []
    if not edges:
        return out
    for g in ag_core.ordered_gate_defs(gate_defs):
        if g['gate_name'] == gate_def['gate_name']:
            break
        others = {ch: channel_edge(g, ch) for ch in edges}
        if any(o is not None and abs(o - edges[ch]) <= REPEAT_EDGE for ch, o in others.items()):
            out.append(g)
    return out


def _shared_populations(definition: dict, axis: str, gate_defs: list[dict], evidence_of,
                        populations):
    """The ones of *populations* that the gates before this one, drawn at the
    same place on the channel, take their threshold from, in the order of the
    gates."""
    if evidence_of is None:
        return
    channel = ag_core.axis_channel(definition, axis)
    for g in gates_drawn_alike(definition, gate_defs, channel):
        if not any(key in populations for key, _type in ag_expression.parent_line(g, gate_defs, {})):
            continue
        if g.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
            chosen = [(g.get('gate_param') or {}).get(f'replicate_{a}')
                      for a in ag_core.threshold_axes(g)
                      if ag_core.axis_channel(g, a) == channel
                      and ag_core.axis_algorithm(g, a) == ag_core.ALGORITHM_REPLICATE]
        else:
            evidence = evidence_of(g)
            layout = evidence.get('definition') or g
            chosen = [params.get('replicate')
                      for a, (_algorithm, _reason, params) in evidence_axes(evidence).items()
                      if ag_core.axis_channel(layout, a) == channel]
        for src in chosen:
            if isinstance(src, dict) and not src.get('default') \
                    and src.get('population') in populations:
                yield src['population']


def _axis_candidates(definition: dict, axis: str, parent: np.ndarray, everything: np.ndarray,
                     above: np.ndarray, index: dict, three: dict, line: list, cells: CellTypes,
                     upstream: list) -> list:
    """FIT_CANDIDATES labels offered to one axis.

    tail, with robust_tail where outliers lie below the negatives of the
    parent (*everything*) or of the population it is gated from (*above*);
    blend; a 2-component mixture; both cuts of a 3-component one where the
    marker has three levels in the parent (ag_expression.expected_levels),
    or the one drawn (*three*), if they are stable; and the populations
    above (*upstream*), which replace tail where most of the parent should
    carry the marker. A marker drawn on less than LOW_POSITIVE of a 2dsep
    gate's parent gets no 2-component mixture, and CCR7 or CD62L of CD4 T
    cells against CD45RA or CD45RO only the memory cells' (MEMORY_MARKERS)."""
    ch = ag_core.axis_channel(definition, axis)
    if ch not in index:
        return ['tail', 'mixture']
    k, antigen, scatter = index[ch], cells.antigen(ch), ag_expression.is_scatter(ch)
    two = definition.get('gate_type') == '2dsep'
    near = next((t for _key, t in line if t), None)
    tail = ['tail'] if scatter or not _outlying_negatives([everything[:, k], above[:, k]]) \
        else list(TAIL_CANDIDATES)
    cuts = ['lower', 'upper'] if ag_expression.expected_levels(near, antigen, cells.table,
                                                               cells.db) > 2 \
        else [three[ch]] if ch in three else []
    cuts = [f'mixture3_{c}' for c in _stable_cuts(cuts, parent[:, k], everything[:, k])] if cuts else []
    edge = channel_edge(definition, ch)
    if two and not scatter and edge is not None and float((parent[:, k] >= edge).mean()) < LOW_POSITIVE:
        return tail + ['blend'] + cuts
    if two and near == 'CD4':
        other = cells.antigen(ag_core.condition_channel(definition, axis))
        side = next((sides[m] for name, sides in MEMORY_MARKERS.items() for m in sides
                     if plain_marker(name) == plain_marker(antigen)
                     and plain_marker(m) == plain_marker(other)), None)
        if side:
            return ['mixture_low' if side == '-' else 'mixture_high']
    known = next((e for _key, t in line if t
                  and (e := cells.table.entry(t, antigen)) is not None), None)
    mostly = known is not None and known['percent'] > ag_expression.MAJORITY
    return ([] if mostly and upstream else tail) + ['blend', 'mixture'] + cuts + upstream


def _better_slopes(gate_def: dict, evidence: dict, gate_defs: list[dict], data: np.ndarray,
                   index: dict, result, calc, parent: np.ndarray, drawn: dict) -> dict:
    """{'straight': axes, 'main_negatives': bool} (see conversion_evidence),
    judged on the events *parent* with the masks of the shapes as *drawn*.

    A sloped threshold is traced along the negatives' own edge, which need
    not lie where the drawn edge does, so the proposal is calculated with
    and without the slope of each axis that is free to lose it
    (_free_slopes). A split boundary is kept."""
    proposed = proposed_definition(gate_def, evidence=evidence)
    rare = (proposed.get('gate_param') or {}).get('slope_negatives') == ag_core.SLOPE_NEGATIVES_RARE
    free = _free_slopes(gate_def, proposed)
    axes = [a for a in ag_core.sloped_axes(proposed) if a in free]
    if evidence.get('split_rule') or not (axes or rare):
        return {}
    by_name = ag_core.gates_by_name(gate_defs)

    def agreement(definition):
        fixed, _reason = ag_core.fix_replicated_axes(definition, data, index, result, by_name,
                                                     calc.transforms, axis_limits=calc.axis_limits)
        boundary = _calculated(calc, parent, fixed, index) if fixed is not None else {}
        if not boundary:
            return float('nan')
        return _agreement(drawn, ag_core.population_masks(fixed, boundary, parent, index))

    out: dict = {}
    score = agreement(proposed)
    if rare:
        main = _with_slopes(proposed, main_negatives=True)
        other = agreement(main)
        if other >= score:
            proposed, score, out['main_negatives'] = main, other, True
    ways = [[a] for a in axes] + ([axes] if len(axes) > 1 else [])
    scores = [agreement(_with_slopes(proposed, straight=way)) for way in ways]
    if scores and not np.all(np.isnan(scores)):
        best = int(np.nanargmax(scores))
        if scores[best] >= score + STRAIGHT_MARGIN:
            out['straight'] = ways[best]
    return out


def _with_slopes(proposed: dict, straight=(), main_negatives: bool = False) -> dict:
    """*proposed* without the slopes of the axes in *straight*, and with
    slopes along the main negatives instead of a rare population's."""
    out = deepcopy(proposed)
    gp = out.setdefault('gate_param', {})
    if main_negatives:
        gp.pop('slope_negatives', None)
    if straight:
        if set(straight) >= set(ag_core.sloped_axes(out)):
            gp.pop('slope_negatives', None)
        for axis in straight:
            gp.pop(ag_core.boundary_shape_key(out, axis), None)
    return out


def evidence_key(gate_def: dict) -> tuple:
    """Identifies what a gate's evidence depends on in the gate itself."""
    return (gate_def['gate_name'], sync_fingerprint(gate_def), gate_def.get('gate_type'),
            json.dumps(gate_def.get('populations'), sort_keys=True, default=str))


class ConversionEvidence:
    """conversion_evidence of the gates of one model on one set of gated
    review events, each gathered once: *found* maps evidence_key to the
    evidence and may be shared with the caller. *tail_fraction* is that of
    the gates without one of their own (ag_core.run_gating)."""

    def __init__(self, gate_defs: list[dict], data: np.ndarray, index: dict, result,
                 axis_limits: dict | None, zeros: dict, transforms: dict | None = None,
                 channel_map: dict | None = None, species: str | None = None,
                 found: dict | None = None, tail_fraction: float | None = None):
        self._tail_fraction = tail_fraction
        self.found = {} if found is None else found
        self._about = (gate_defs, data, index, result, axis_limits, zeros,
                       ag_core.anchor_population(gate_defs))
        self._more = {'transforms': transforms,
                      'cells': cell_types(gate_defs, channel_map, species)}

    def of(self, gate_def: dict) -> dict:
        """{} (not kept) for a gate that the review events were not gated on."""
        if gate_def['gate_name'] not in self._about[3].parent_masks:
            return {}
        key = evidence_key(gate_def)
        if key not in self.found:
            try:
                with ag_core.model_tail_fraction(self._tail_fraction):
                    self.found[key] = conversion_evidence(gate_def, *self._about,
                                                          evidence_of=self.of, **self._more)
            except Exception:
                log.exception("conversion evidence of %s failed", gate_def.get('gate_name'))
                self.found[key] = {}
        return self.found[key]

    def agreements(self, gate_def: dict) -> dict:
        """{population: agreement} (population_agreements) of an imported
        gate's shapes as drawn with the trainable gate it converts to, both
        on the review events of its parent population. A 2dsep gate that
        converts to two sequential gates is compared through both. {} when
        the trainable gate cannot be calculated."""
        evidence = self.of(gate_def)
        if evidence and 'agreements' not in evidence:
            try:
                with ag_core.model_tail_fraction(self._tail_fraction):
                    evidence['agreements'] = self._agreements(gate_def, evidence)
            except Exception:
                log.exception("agreement of %s not found", gate_def.get('gate_name'))
                evidence['agreements'] = {}
        return evidence.get('agreements') or {}

    def _agreements(self, gate_def: dict, evidence: dict) -> dict:
        defs, data, index, result, limits, zeros, anchor = self._about
        name = gate_def['gate_name']
        rows = np.flatnonzero(result.parent_masks[name])
        if len(rows) > FIT_MAX_EVENTS:
            rng = np.random.default_rng(42)
            rows = np.sort(rng.choice(rows, FIT_MAX_EVENTS, replace=False))
        calc = ag_core.GateCalculator(limits, self._more['transforms'])

        def drawn_masks(g, events):
            return ag_core.population_masks(g, g['template'], events, index, axis_limits=limits)

        def calculated(definition, events, gated, by_name):
            return calculated_masks(definition, events, data, index, gated, by_name, calc, limits,
                                    self._more['transforms'])[1]

        drawn = drawn_masks(gate_def, data[rows])
        if not evidence.get('split'):
            masks = calculated(proposed_definition(gate_def, evidence=evidence), data[rows], result,
                               ag_core.gates_by_name(defs))
            return population_agreements(drawn, masks) if masks else {}
        # Each half is proposed on the shapes as drawn above it, as when the
        # gate is split, then calculated on the cells the first half keeps.
        labels = {c: a for c, a in self._more['cells'].channel_map.items() if a}
        halves, new = split_2dsep(defs, name, evidence['split'], names=labels, keep_drawn=True)
        by_name = ag_core.gates_by_name(halves)
        gated = ag_core.GatingResult(dict(result.boundaries), dict(result.masks),
                                     dict(result.parent_masks), dict(result.status))
        masks, reached = {}, {}
        for half in (by_name[n] for n in new):
            first = half['gate_name'] == new[0]
            above = result.parent_masks[name] if first else \
                gated.masks[half['parent_gate']][half['parent_popul']]
            full = np.zeros((len(half['populations']), len(data)), bool)
            shapes = drawn_masks(half, data[above])
            for k, pop in enumerate(half['populations']):
                if pop in shapes:
                    full[k, above] = shapes[pop]
            gated.parent_masks[half['gate_name']] = above
            gated.masks[half['gate_name']] = dict(zip(half['populations'], full))
            gated.boundaries[half['gate_name']] = half['template']
            found = conversion_evidence(half, halves, data, index, gated, limits, zeros, anchor,
                                        evidence_of=self.of, **self._more)
            on = np.ones(len(rows), bool) if first else reached[half['parent_popul']]
            part = calculated(proposed_definition(half, evidence=found), data[rows[on]], gated,
                              by_name) if on.any() else None
            if part is None:
                return {}
            for pop, m in part.items():
                whole = np.zeros(len(rows), bool)
                whole[on] = m
                (masks if pop in drawn else reached)[pop] = whole
        return population_agreements(drawn, masks)


def evidence_axes(evidence: dict) -> dict:
    """{axis: (algorithm, reason, parameters)} the rules propose for the
    gate in evidence['definition'] (see conversion_evidence); {} when the
    evidence does not cover it. *parameters* are gate_param entries for the
    axis without suffix (e.g. mixture_components and mixture_cut), with the
    source of a replicated threshold as 'replicate' and an algorithm chosen
    from the expected expression as 'expected'.

    1dsep gates with less than SPANS_ZERO_BELOW of the parent below zero and
    more than REPLICATE_POSITIVE drawn positive take replicate (from the
    default reference population). Otherwise the fit decides each axis
    (_pick_fit); the reason gives the agreements (axis_agreements). The
    markers of a split boundary (split_rule) have fixed algorithms, and tail
    gives way where most of the parent should carry the marker
    ('expected'). Without a fit, per
    axis: tail when at least CENTRED_BELOW_ZERO of the parent lies below
    zero, mixture when the parent is cleanly bimodal, else the 25% rule.
    """
    d = evidence.get('definition')
    if not d or d.get('gate_type') not in ag_core.THRESHOLD_TYPES:
        return {}
    pos = evidence.get('positive') or {}
    fit = evidence.get('fit') or {}
    below = evidence.get('below_zero') or {}
    axes = ('x', 'y') if d.get('gate_type') == '2dsep' else ('x',)

    def by_rule(axis):
        b0 = below.get(axis)
        if b0 is not None and b0 >= CENTRED_BELOW_ZERO:
            return 'tail', f"{100 * b0:.0f}% of the parent below zero (centred on zero)", {}
        f = pos.get(axis)
        if f is None:
            return None
        if (evidence.get('bimodal') or {}).get(axis):
            return ('mixture', f"{100 * f:.1f}% of the parent drawn positive; two separated "
                    "populations", {})
        import ag_flowjo
        return ag_flowjo.histogram_algorithm(f), f"{100 * f:.1f}% of the parent drawn positive", {}

    rule = evidence.get('split_rule')
    if rule and (d.get('gate_param') or {}).get('slope_negatives') != ag_core.SLOPE_NEGATIVES_SPLIT:
        rule = None

    def finished(out):
        for axis, new in (evidence.get('expected') or {}).items():
            if axis in out and out[axis][0] == 'tail':
                out[axis] = new
        if rule:
            out[rule['axis']] = (
                rule['algorithm'], f"{rule['algorithm']} on the cells negative for the other "
                "marker, robust tail on the positive ones, joined by a slope", {})
            if rule['other']:
                other = 'y' if rule['axis'] == 'x' else 'x'
                if other in axes:
                    out[other] = (rule['other'], 'splits the cells for the sloped threshold', {})
        return out

    if d.get('gate_type') == '1dsep' and not rule:
        b0, f = below.get('x'), pos.get('x')
        if b0 is not None and b0 < SPANS_ZERO_BELOW and f is not None \
                and f > REPLICATE_POSITIVE and evidence.get('reference'):
            return {'x': (ag_core.ALGORITHM_REPLICATE,
                          f"{100 * f:.0f}% of the parent drawn positive and {100 * b0:.1f}% below "
                          "zero: its own events cannot place the threshold", {})}
    upstream = evidence.get('upstream') or {}
    clear = [[lab for lab, u in (upstream.get(a) or {}).items()
              if u['share_above'] <= MOSTLY_POSITIVE] for a in axes]
    chosen = _pick_fit(fit, clear)
    if chosen is None:
        return finished({a: r for a in axes if (r := by_rule(a)) is not None})
    out = {}
    for axis, lab, agree in zip(axes, chosen, axis_agreements(fit, chosen)):
        if lab is None:
            continue
        algo, params = FIT_CANDIDATES[lab]
        params = dict(params)
        if lab in UPSTREAM_CANDIDATES:
            u = upstream[axis][lab]
            params['replicate'] = {'population': u['population'], 'algorithm': 'mixture'}
            out[axis] = (algo, f"{100 * u['share']:.0f}% of the parent is on the positive side; "
                               f"mixture on '{u['population']}', where "
                               f"{100 * u['share_above']:.0f}% is", params)
            continue
        tail, best, best_label, default = agree

        def num(v):
            return 'n/a' if v is None else f"{v:.2f}"
        why = (f"{default} unless another agrees {MIXTURE_MARGIN:.2f} better" if lab == default
               else f"best fit: {FIT_LABELS[lab]}")
        out[axis] = (algo, f"agreement with the shapes as drawn: {default} {num(tail)}, "
                           f"{FIT_LABELS[best_label or 'mixture']} {num(best)}; {why}", params)
    return finished(out)


def reference_algorithm(evidence: dict) -> str:
    """Algorithm the anchor population calculates a replicated threshold
    with: the 25% rule on its share above the drawn threshold."""
    import ag_flowjo
    return ag_flowjo.histogram_algorithm(evidence.get('reference_positive'))


def _separating_edge(coords: np.ndarray, k: int, sign: str) -> tuple[np.ndarray, np.ndarray]:
    """(other channel values, edge positions) of a closed polygon's
    separating edge on its column *k*: at each of _SLOPED_EDGE_ROWS rows
    across the middle 80% of its extent on the other column, the lowest
    crossing of the outline (*sign* '+', a population above the threshold)
    or the highest ('-')."""
    sep, cond = coords[:, k], coords[:, 1 - k]
    lo, hi = float(cond.min()), float(cond.max())
    if not hi > lo:
        return np.empty(0), np.empty(0)
    rows = np.linspace(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo), _SLOPED_EDGE_ROWS)
    a_s, b_s = sep, np.roll(sep, -1)
    a_c, b_c = cond, np.roll(cond, -1)
    cs, edges = [], []
    for c in rows:
        hit = ((a_c <= c) & (b_c > c)) | ((b_c <= c) & (a_c > c))
        if not hit.any():
            continue
        frac = (c - a_c[hit]) / (b_c[hit] - a_c[hit])
        crossings = a_s[hit] + frac * (b_s[hit] - a_s[hit])
        cs.append(float(c))
        edges.append(float(crossings.min() if sign == '+' else crossings.max()))
    return np.asarray(cs), np.asarray(edges)


def sloped_edge_channels(gate_def: dict) -> set:
    """Separation channels of an imported threshold gate along which a
    drawn shape's separating edge leans across the plot (see
    SLOPED_EDGE_MIN), so that a sloped threshold fits it better than a
    straight one."""
    from scipy.stats import spearmanr
    template = gate_def.get('template') or {}
    if gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES \
            or not ag_core.is_shape_boundary(template):
        return set()
    regions = ag_core.population_regions(gate_def)
    out = set()
    for axis in ag_core.threshold_axes(gate_def):
        ch, other = ag_core.axis_channel(gate_def, axis), ag_core.condition_channel(gate_def, axis)
        if not ch or not other:
            continue
        for pop, entry in template.items():
            chans = [c for c in entry.get('shape_channels') or [] if c]
            if len(chans) != 2 or set(chans) != {ch, other}:
                continue
            region = regions.get(pop)
            if gate_def.get('gate_type') == '1dsep':
                sign = {ag_core.REGION_ABOVE: '+', ag_core.REGION_BELOW: '-'}.get(region)
            else:
                sign = ag_core.region_sign(region, axis)
            coords = np.asarray(entry.get('boundary') or [], dtype=float)
            if sign is None or coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3:
                continue
            cs, edges = _separating_edge(coords, chans.index(ch), sign)
            if len(edges) < 5 or float(np.ptp(edges)) < SLOPED_EDGE_MIN:
                continue
            rho = spearmanr(cs, edges).statistic
            if np.isfinite(rho) and abs(float(rho)) >= SLOPED_EDGE_MONOTONE:
                out.add(ch)
                break
    return out


def proposed_definition(gate_def: dict, recommendation: str | None = None,
                        positive_fraction=None, evidence: dict | None = None) -> dict:
    """The trainable gate an imported gate converts to: as 1dsep when the
    evidence drops an axis, with the proposed algorithms (an axis chosen by
    hand keeps its choice), a default reference population for a proposed
    replicate axis without a source (marked 'default', to be confirmed),
    the debris side for a scatter shape drawn on the debris, and a single
    scatter shape that cuts elsewhere as a threshold gate (see
    scatter_threshold). A gate on two markers gets sloped thresholds, but for
    the axes on which straight ones agree better with the shapes as drawn
    (evidence 'straight'). A gate no longer imported is returned as it is (a
    copy)."""
    if gate_def.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
        return deepcopy(gate_def)
    evidence = evidence or {}
    gate_def = _scatter_source(gate_def, evidence)
    base = evidence.get('definition') or gate_def
    axes = proposed_axis_algorithms(gate_def, recommendation, positive_fraction, evidence)
    algorithm = axes.get('x') or convert_target(gate_def, recommendation, positive_fraction,
                                                evidence)[0]
    out = trainable_definition(dict(base, algorithm=ag_core.ALGORITHM_IMPORTED), algorithm, axes)
    gp = out.setdefault('gate_param', {})
    ruled = evidence_axes(evidence) if evidence and gate_def.get('proposal_rule') in (
        RULE_HISTOGRAM, RULE_FRACTION) else {}
    suffix_of = (lambda a: f'_{a}') if out.get('gate_type') == '2dsep' else (lambda a: '')
    for axis, algo in axes.items():
        rule = ruled.get(axis)
        if rule and rule[0] == algo:
            for k, v in rule[2].items():
                name = f'{k}_{axis}' if k in ('replicate', 'expected') else f'{k}{suffix_of(axis)}'
                gp.setdefault(name, deepcopy(v))
        key = f'replicate_{axis}'
        if algo == ag_core.ALGORITHM_REPLICATE and not isinstance(gp.get(key), dict) \
                and evidence.get('reference'):
            gp[key] = {'population': evidence['reference'],
                       'algorithm': reference_algorithm(evidence), 'default': True}
    if evidence.get('cell_side') and out.get('gate_type') == 'free' and 'cell_side' not in gp:
        gp['cell_side'] = evidence['cell_side']
    if out.get('gate_type') in ag_core.THRESHOLD_TYPES:
        leaning = sloped_edge_channels(gate_def)
        for axis in ag_core.threshold_axes(out):
            if ag_core.axis_channel(out, axis) in leaning and ag_core.condition_channel(out, axis):
                gp.setdefault(ag_core.boundary_shape_key(out, axis), ag_core.BOUNDARY_SLOPED)
        sloped = [a for a in ag_core.sloped_axes(out) if ag_core.axis_channel(out, a) in leaning]
        shares = [(evidence.get('positive') or {}).get(a) for a in sloped]
        if sloped and None not in shares and max(shares) < RARE_POSITIVE_FRACTION \
                and gp.get('slope_negatives') is None:
            gp['slope_negatives'] = ag_core.SLOPE_NEGATIVES_RARE
        if evidence.get('main_negatives') or evidence.get('straight'):
            out = _with_slopes(out, evidence.get('straight') or (),
                               bool(evidence.get('main_negatives')))
    return out


def apply_conversion(gate_def: dict, proposed: dict) -> None:
    """Make an imported gate the trainable gate *proposed*
    (proposed_definition), in place: type, channels, separation axis,
    populations, parameters and algorithm. The shapes as drawn stay."""
    for key in ('gate_type', 'gate_marker_x', 'gate_marker_y', 'sep_axis', 'populations',
                'gate_param', 'algorithm'):
        if key in proposed:
            gate_def[key] = deepcopy(proposed[key])


def default_source_axes(gate_def: dict) -> list[str]:
    """Axes whose replicate source is a default reference population not
    yet confirmed by the user."""
    gp = gate_def.get('gate_param') or {}
    return [a for a in ('x', 'y') if isinstance(gp.get(f'replicate_{a}'), dict)
            and gp[f'replicate_{a}'].get('default')]


def orphaned_by_populations(gate_defs: list[dict], gate_name: str, removed) -> list[str]:
    """Gates drawn on one of the *removed* populations of *gate_name*."""
    removed = set(removed)
    return [g['gate_name'] for g in gate_defs
            if g.get('parent_gate') == gate_name and g.get('parent_popul') in removed]


def rename_populations(gate_defs: list[dict], gate_name: str, renames: dict,
                       trained: dict | None = None) -> None:
    """Rename populations of *gate_name* ({old: new}) everywhere, in place:
    the gate's shapes as drawn, import record and trained boundaries, and
    the parents, replicate sources and statistics parents of other gates."""
    renames = {o: n for o, n in renames.items() if o != n}
    if not renames:
        return

    def key(value):
        gate, pop = ag_core.split_population_key(str(value), {gate_name})
        if gate == gate_name and pop in renames:
            return ag_core.population_key(gate_name, renames[pop])
        return value

    for g in gate_defs:
        if g.get('gate_name') == gate_name:
            for field in ('template', 'template_original'):
                entries = g.get(field)
                if isinstance(entries, dict):
                    g[field] = {renames.get(p, p): e for p, e in entries.items()}
            src = g.get('source') or {}
            for field in ('populations', 'counts'):
                if isinstance(src.get(field), dict):
                    src[field] = {renames.get(p, p): v for p, v in src[field].items()}
        if g.get('parent_gate') == gate_name and g.get('parent_popul') in renames:
            g['parent_popul'] = renames[g['parent_popul']]
        gp = g.get('gate_param') or {}
        for axis in ('x', 'y'):
            for src in ag_core.source_parts(gp.get(f'replicate_{axis}')):
                if src.get('population'):
                    src['population'] = key(src['population'])
        sp = g.get('stats_parent')
        if isinstance(sp, dict):
            for k, v in list(sp.items()):
                sp[k] = key(v)
    if trained and isinstance(trained.get(gate_name), dict):
        trained[gate_name] = {renames.get(p, p): e for p, e in trained[gate_name].items()}


def _split_name(text: str) -> str:
    return ag_core.safe_name(text).strip()


def split_2dsep(gate_defs: list[dict], gate_name: str, steps: list[dict],
                names: dict | None = None, keep_drawn: bool = False
                ) -> tuple[list[dict], list[str]]:
    """Replace a 2dsep gate with sequential 1dsep gates.

    *steps* gives the order: two dicts with 'channel' (one of the gate's
    two channels), 'algorithm', 'view' (view channel or None for a
    histogram) and 'sep_axis'. The first step's gate separates the parent
    population on its channel into '<channel>-' and '<channel>+' (the
    channel as named in *names*, e.g. its antigen, when given). On each
    side holding any of the 2dsep gate's populations, a second gate
    separates on the other channel; it carries those populations under
    their own names, so gates drawn on them keep their parent population
    and move to it. Per-axis parameters of the 2dsep gate
    (``algorithm_x``, ``tail_fraction_y``, …) go to the matching gate.

    *keep_drawn* (for a gate with shapes as drawn): the new gates stay
    imported, each population keeping its drawn shape (a side population
    of the first gate is drawn as the convex hull of the shapes on that
    side), with each step's algorithm as the proposal and the gate's
    proposal rule.

    Returns (new gate definition list, names of the new gates); raises
    ValueError when a new name is taken or the steps do not match the gate.
    """
    by_name = ag_core.gates_by_name(gate_defs)
    g = by_name.get(gate_name)
    if g is None or g.get('gate_type') != '2dsep':
        raise ValueError(f"'{gate_name}' is not a 2dsep gate.")
    axes = {g.get('gate_marker_x'): 'x', g.get('gate_marker_y'): 'y'}
    if len(steps) != 2 or {st.get('channel') for st in steps} != set(axes):
        raise ValueError("The steps must separate on the gate's two channels.")
    first, second = steps
    a_axis, b_axis = axes[first['channel']], axes[second['channel']]
    params = deepcopy(g.get('gate_param') or {})

    def param_for(axis: str) -> dict:
        p = {'quantile_trim': ag_core.trim_quantile(params),
             'mixture_components': int(params.get(f'mixture_components_{axis}',
                                                  params.get('mixture_components', 2)))}
        fraction = ag_core.own_tail_fraction(params, f'_{axis}')
        if fraction is not None:
            p['tail_fraction'] = fraction
        for key in ('axis_lo', 'axis_hi'):
            value = params.get(f'{key}_{axis}', 0.0)
            if value:
                p[key] = float(value)
        factor = ag_core.threshold_factor(params, f'_{axis}')
        if factor != ag_core.DEFAULT_THRESHOLD_FACTOR:
            p['threshold_factor'] = factor
        cut = params.get(f'mixture_cut_{axis}', params.get('mixture_cut'))
        if cut:
            p['mixture_cut'] = cut
        shift = ag_core.threshold_shift(params, axis)
        if shift:
            p['threshold_shift_x'] = shift
        if params.get(f'boundary_shape_{axis}'):
            p['boundary_shape'] = params[f'boundary_shape_{axis}']
        for key in ('slope_slices', 'slope_min_events', 'slope_body', 'slope_negatives',
                    'slope_level'):
            if key in params:
                p[key] = params[key]
        return p

    sign = ag_core.region_sign

    regions = ag_core.population_regions(g)
    spanning = [p for p, r in regions.items() if sign(r, a_axis) is None]
    if spanning:
        raise ValueError(
            f"{', '.join(repr(p) for p in spanning)} lies on both sides of "
            f"{first['channel']}; separate on {second['channel']} first.")
    src = g.get('source') or {}
    names = names or {}
    a = _split_name(names.get(first['channel']) or first['channel'])
    b = _split_name(names.get(second['channel']) or second['channel'])
    drawn = keep_drawn and has_drawn_shape(g)
    template = g.get('template') or {}
    side_members: dict[str, list] = {}
    name_a = f"{gate_name} · {a}"
    side_pop = {'-': f"{a}-", '+': f"{a}+"}
    gate_a = {
        'gate_name': name_a, 'gate_type': '1dsep',
        'gate_marker_x': first['channel'], 'gate_marker_y': first.get('view'),
        'sep_axis': first.get('sep_axis') or 'x',
        'parent_gate': g.get('parent_gate'), 'parent_popul': g.get('parent_popul', 'root'),
        'populations': {
            side_pop['-']: {'label': side_pop['-'], 'label_pos': 1, 'region': ag_core.REGION_BELOW},
            side_pop['+']: {'label': side_pop['+'], 'label_pos': 2, 'region': ag_core.REGION_ABOVE},
        },
        'algorithm': first['algorithm'], 'gate_param': param_for(a_axis),
        'stats_parent': {}, 'origin_gate': None,
    }
    new = [gate_a]
    moved: dict[str, str] = {}
    for side in ('-', '+'):
        pops = {p: r for p, r in regions.items() if sign(r, a_axis) == side}
        if not pops:
            continue
        side_members[side] = list(pops)
        whole = [p for p, r in pops.items() if sign(r, b_axis) is None]
        if whole:
            if len(pops) > 1:
                raise ValueError(f"'{whole[0]}' covers the whole {a}{side} side, which other "
                                 "populations of the gate share.")
            p = whole[0]
            meta = dict((g.get('populations') or {}).get(p) or {})
            side_meta = gate_a['populations'].pop(side_pop[side])
            gate_a['populations'][p] = dict(side_meta, label=meta.get('label', p))
            moved[p] = name_a
            continue
        name_b = f"{gate_name} · {b} ({a}{side})"
        populations = {}
        for p, r in pops.items():
            region = ag_core.REGION_ABOVE if sign(r, b_axis) == '+' else ag_core.REGION_BELOW
            meta = dict((g.get('populations') or {}).get(p) or {})
            populations[p] = {'label': meta.get('label', p),
                              'label_pos': 2 if region == ag_core.REGION_ABOVE else 1,
                              'region': region}
            moved[p] = name_b
        gate_b = {
            'gate_name': name_b, 'gate_type': '1dsep',
            'gate_marker_x': second['channel'], 'gate_marker_y': second.get('view'),
            'sep_axis': second.get('sep_axis') or 'x',
            'parent_gate': name_a, 'parent_popul': side_pop[side],
            'populations': populations,
            'algorithm': second['algorithm'], 'gate_param': param_for(b_axis),
            'stats_parent': {}, 'origin_gate': None,
        }
        if drawn:
            gate_b['template'] = {p: dict(deepcopy(template[p]), region=meta['region'])
                                  for p, meta in populations.items() if p in template}
        if src.get('populations'):
            gate_b['source'] = {
                'origin': src.get('origin'), 'workspace': src.get('workspace'),
                'gating_source': src.get('gating_source'), 'sample': src.get('sample'),
                'parent_count': None,
                'populations': {p: v for p, v in src['populations'].items() if p in populations},
                'counts': {p: v for p, v in (src.get('counts') or {}).items() if p in populations},
            }
        new.append(gate_b)

    if drawn:
        entries = {}
        for side, members in side_members.items():
            pop = next((p for p in gate_a['populations'] if p in members), None) \
                or side_pop[side]
            region = gate_a['populations'][pop]['region']
            if pop in template:
                entries[pop] = dict(deepcopy(template[pop]), region=region)
                continue
            shapes = [np.asarray(template[p].get('boundary') or [], dtype=float)
                      for p in members if p in template]
            shapes = [c for c in shapes if c.ndim == 2 and len(c) >= 3]
            if not shapes:
                continue
            first_entry = template[members[0]]
            hull = ag_core._convex_hull_polygon(np.vstack(shapes))
            if hull is None:
                continue
            entries[pop] = {'shape_channels': list(first_entry.get('shape_channels') or []),
                            'boundary': hull, 'region': region, 'label': pop}
        gate_a['template'] = entries
        for d in new:
            step = first if d is gate_a else second
            d['proposed_algorithm'] = step['algorithm']
            d['algorithm'] = ag_core.ALGORITHM_IMPORTED
            d['proposal_rule'] = g.get('proposal_rule') or RULE_FRACTION
            d['template_original'] = deepcopy(d.get('template') or {})
            d['name_group'] = d['gate_name']

    taken = {d['gate_name'] for d in gate_defs if d['gate_name'] != gate_name}
    clash = [d['gate_name'] for d in new if d['gate_name'] in taken]
    if clash:
        raise ValueError("Gate name(s) already exist: " + ', '.join(f"'{c}'" for c in clash))

    out = []
    for d in gate_defs:
        if d['gate_name'] == gate_name:
            out.extend(new)
            continue
        d = deepcopy(d)
        if d.get('parent_gate') == gate_name:
            target = moved.get(d.get('parent_popul'))
            if target is None:
                raise ValueError(f"'{d['gate_name']}' is drawn on '{d.get('parent_popul')}', "
                                 f"which is not a population of '{gate_name}'.")
            d['parent_gate'] = target
        out.append(d)
    for k, d in enumerate(ag_core.ordered_gate_defs(out), start=1):
        d['gate_number'] = k
    out.sort(key=lambda d: d['gate_number'])
    return out, [d['gate_name'] for d in new]


def repoint_split_sources(gate_defs: list[dict], old_name: str,
                          new_names: list[str]) -> tuple[dict, list[str]]:
    """Point the replicated thresholds that came from *old_name*, now split
    into the 1dsep gates *new_names* (split_2dsep), at the new gates, in
    place. A threshold copied from the gate moves to the one new gate
    separating on the same channel; one calculated on a population of the
    gate moves to the new gate holding that population. A source without a
    single new home is cleared, so that axis asks for a source again.

    Returns ({gate: new source gate}, names of the gates whose source was
    cleared).
    """
    by_name = ag_core.gates_by_name(gate_defs)
    new = [by_name[n] for n in new_names if n in by_name]
    moved, cleared = {}, set()
    for g in gate_defs:
        gp = g.get('gate_param') or {}
        for axis in ('x', 'y'):
            src = gp.get(f'replicate_{axis}')
            if not isinstance(src, dict):
                continue
            if src.get('gate') == old_name:
                channel = ag_core.axis_channel(g, axis)
                homes = [d['gate_name'] for d in new if d.get('gate_marker_x') == channel]
            elif src.get('population') \
                    and ag_core.split_population_key(src['population'], {old_name})[0] == old_name:
                pop = ag_core.split_population_key(src['population'], {old_name})[1]
                homes = [d['gate_name'] for d in new if pop in (d.get('populations') or {})]
            else:
                continue
            if len(homes) != 1:
                gp[f'replicate_{axis}'] = None
                cleared.add(g['gate_name'])
            elif src.get('gate'):
                src['gate'] = homes[0]
                moved[g['gate_name']] = homes[0]
            else:
                src['population'] = ag_core.population_key(homes[0], pop)
                moved[g['gate_name']] = homes[0]
    return moved, sorted(cleared)


# ---------------------------------------------------------------------------
# Gates that share a name
# ---------------------------------------------------------------------------

SYNC_USER = 'user'      # the algorithm was chosen for this gate by the user
SYNC_AUTO = 'auto'      # the algorithm was copied from same-named gates
SYNC_DRAWN = 'drawn'    # the user returned this gate to its shapes as drawn

# gate_param keys that are part of a gate's trainable configuration.
SYNC_PARAM_KEYS = (
    'algorithm_x', 'algorithm_y', 'replicate_x', 'replicate_y',
    'tail_fraction', 'tail_fraction_x', 'tail_fraction_y',
    'mixture_components', 'mixture_components_x', 'mixture_components_y',
    'axis_lo', 'axis_hi', 'axis_lo_x', 'axis_hi_x', 'axis_lo_y', 'axis_hi_y',
    'quantile_trim', 'width_sd', 'debris_axis', 'debris_algorithm', 'edge_density',
    'edge_density_x', 'edge_density_y', 'cell_side', 'saturation_fraction',
    'mixture_cut', 'mixture_cut_x', 'mixture_cut_y',
    'threshold_factor', 'threshold_factor_x', 'threshold_factor_y',
    'boundary_shape', 'boundary_shape_x', 'boundary_shape_y', 'slope_slices', 'slope_min_events',
    'slope_body', 'slope_negatives', 'slope_level', 'debris_fsc_weight', 'debris_gap', 'debris_majority',
    'landmarks', 'sample', 'within_x', 'within_y', 'lower_on_positive', 'negatives_may_lack',
)


def name_group(gate_def: dict) -> str:
    """The name a gate shares with its replicates: the name it was imported
    with (``name_group``), else its own name."""
    return gate_def.get('name_group') or gate_def['gate_name']


def _sync_key(gate_def: dict) -> tuple:
    return (name_group(gate_def), gate_def.get('gate_type'),
            gate_def.get('gate_marker_x'), gate_def.get('gate_marker_y'))


def sync_members(gate_defs: list[dict], gate_name: str) -> list[dict]:
    """The gates treated as replicates of *gate_name*: the same imported
    name, type and channels. Empty when the gate has no such partners."""
    by_name = ag_core.gates_by_name(gate_defs)
    g = by_name.get(gate_name)
    if g is None:
        return []
    key = _sync_key(g)
    members = [o for o in gate_defs if _sync_key(o) == key]
    return members if len(members) > 1 else []


def sync_fingerprint(gate_def: dict) -> str:
    """The gate's trainable configuration as a comparable string: its
    algorithm and the gate_param keys in SYNC_PARAM_KEYS (a default
    reference population counts as 'default', whichever it is)."""
    gp = gate_def.get('gate_param') or {}
    params = {}
    for k in SYNC_PARAM_KEYS:
        if k not in gp:
            continue
        v = gp[k]
        if isinstance(v, dict) and v.get('default'):
            v = {'default': True, 'algorithm': v.get('algorithm')}
        params[k] = v
    return json.dumps({'algorithm': gate_def.get('algorithm'), 'params': params},
                      sort_keys=True, default=str)


def _synced_params(gate_defs: list[dict], target: dict, tgp: dict, anchor=_UNSET) -> dict:
    """*target*'s gate_param with the SYNC_PARAM_KEYS of *tgp*; a default
    reference population becomes the target's own (default_reference)."""
    gp = {k: v for k, v in (target.get('gate_param') or {}).items() if k not in SYNC_PARAM_KEYS}
    for k in SYNC_PARAM_KEYS:
        if k not in tgp:
            continue
        v = deepcopy(tgp[k])
        if isinstance(v, dict) and v.get('default'):
            ref = default_reference(gate_defs, target, anchor)
            v = dict(v, population=ref) if ref else None
        gp[k] = v
    return gp


def _source_gates(tgp: dict, gates=None) -> set:
    """Gates a configuration's replicate sources come from, leaving out
    default reference populations (each gate has its own). *gates*: the
    model's gate names, for reading population keys."""
    out = set()
    for src in (tgp.get('replicate_x'), tgp.get('replicate_y')):
        if not isinstance(src, dict) or src.get('default'):
            continue
        if src.get('gate'):
            out.add(src['gate'])
        elif src.get('population'):
            out.add(ag_core.split_population_key(src['population'], gates)[0])
    return out


def _user_set(gate_def: dict) -> bool:
    """Converted to trainable by the user (gates converted before syncing
    existed count as the user's choice)."""
    return (gate_def.get('algorithm') != ag_core.ALGORITHM_IMPORTED
            and gate_def.get('sync_origin') not in (SYNC_AUTO, SYNC_DRAWN))


def _decides_sync(gate_def: dict, member_names: set) -> bool:
    """A user-set member whose configuration is the group's: one copying a
    threshold from another gate of its own group is that gate's own choice,
    so it is neither copied to the others nor counted as a disagreement."""
    return _user_set(gate_def) and not any(
        src and src.get('gate') in member_names
        for src in ag_core.replicate_sources(gate_def).values())


def _follows_sync(gate_def: dict) -> bool:
    """Updated to match its replicates: still as drawn, or set automatically."""
    if gate_def.get('sync_origin') == SYNC_DRAWN:
        return False
    return (gate_def.get('algorithm') == ag_core.ALGORITHM_IMPORTED
            or gate_def.get('sync_origin') == SYNC_AUTO)


def _group_label(members: list[dict]) -> str:
    return name_group(members[0])


def apply_name_sync(gate_defs: list[dict], gate_name: str) -> tuple[list[str], str | None]:
    """Bring the replicates of *gate_name* in line with the configuration
    the user chose for them.

    The user-set members decide, except those copying a threshold from a
    gate of the group (see _decides_sync). When they all agree, every
    member that is still as drawn, or was set automatically, takes their
    algorithm and parameters and is marked SYNC_AUTO; members the user set,
    or returned to their shapes as drawn, are left alone. A member is also
    left alone when the configuration would make it replicate a threshold
    from itself or from a gate below it. A configuration replicating an axis
    whose source is not chosen yet is not passed on. When the deciding
    members disagree nothing changes and the group's name is returned as a
    conflict.

    Returns (names of the gates changed, conflicting group name or None).
    """
    members = sync_members(gate_defs, gate_name)
    if not members:
        return [], None
    names = {m['gate_name'] for m in members}
    chosen = [m for m in members if _decides_sync(m, names)]
    if not chosen:
        return [], None
    prints = {sync_fingerprint(m) for m in chosen}
    if len(prints) > 1:
        return [], _group_label(members)
    template = chosen[0]
    if any(src is None for src in ag_core.replicate_sources(template).values()):
        return [], None
    target = sync_fingerprint(template)
    tgp = template.get('gate_param') or {}
    sources = _source_gates(tgp, ag_core.gates_by_name(gate_defs))
    anchor = _UNSET
    changed = []
    for m in members:
        if not _follows_sync(m):
            continue
        if m.get('algorithm') != ag_core.ALGORITHM_IMPORTED and sync_fingerprint(m) == target:
            continue
        below = {m['gate_name']} | descendants(gate_defs, m['gate_name'])
        if sources & below:
            continue
        if anchor is _UNSET:
            anchor = ag_core.anchor_population(gate_defs)
        m['gate_param'] = _synced_params(gate_defs, m, tgp, anchor)
        m['algorithm'] = template.get('algorithm')
        m['sync_origin'] = SYNC_AUTO
        changed.append(m['gate_name'])
    return changed, None


def _sync_groups(gate_defs: list[dict]) -> list[list[dict]]:
    """Every group of two or more replicates (see sync_members), in the
    order their first member appears; one pass over the gates."""
    groups: dict[tuple, list[dict]] = {}
    for g in gate_defs:
        if g.get('gate_name'):
            groups.setdefault(_sync_key(g), []).append(g)
    return [members for members in groups.values() if len(members) > 1]


def sync_conflicts(gate_defs: list[dict]) -> list[str]:
    """Names of the groups of same-named gates whose user-set members use
    different configurations, so the others are not updated."""
    out = []
    for members in _sync_groups(gate_defs):
        names = {m['gate_name'] for m in members}
        prints = {sync_fingerprint(m) for m in members if _decides_sync(m, names)}
        if len(prints) > 1:
            out.append(_group_label(members))
    return out


def conflicting_gate_names(gate_defs: list[dict]) -> set:
    """Names of every gate in a same-named group whose user-set members use
    different configurations (see sync_conflicts)."""
    out = set()
    for members in _sync_groups(gate_defs):
        names = {m['gate_name'] for m in members}
        if len({sync_fingerprint(m) for m in members if _decides_sync(m, names)}) > 1:
            out |= {m['gate_name'] for m in members}
    return out


def gates_below_population(gate_defs: list[dict], parent_gate, parent_pop: str) -> set:
    """Names of every gate drawn on population (parent_gate, parent_pop) or
    on any population below it; parent_gate None is the root."""
    parent_gate = parent_gate or None
    on_it = {g['gate_name'] for g in gate_defs
             if (g.get('parent_gate') or None) == parent_gate
             and (parent_gate is None or (g.get('parent_popul') or 'root') == parent_pop)}
    out = set(on_it)
    for name in on_it:
        out |= descendants(gate_defs, name)
    return out


def feed_forward(gate_defs: list[dict], gate_name: str,
                 everywhere: bool = False) -> tuple[list[str], list[str]]:
    """Give the gates that share *gate_name*'s name, type and channels and
    lie below the population it is drawn on (anywhere in the model with
    *everywhere*) the same trainable configuration (algorithm and the
    SYNC_PARAM_KEYS parameters), in place.

    The copies count as the user's choice (SYNC_USER). A gate is left
    alone when the configuration would make it replicate a threshold from
    itself or from a gate below it.

    Returns (names changed, names skipped).
    """
    by_name = ag_core.gates_by_name(gate_defs)
    source = by_name.get(gate_name)
    if source is None or source.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
        return [], []
    key = _sync_key(source)
    if everywhere:
        scope = {g['gate_name'] for g in gate_defs} - {gate_name}
    else:
        scope = gates_below_population(gate_defs, source.get('parent_gate'),
                                       source.get('parent_popul') or 'root') - {gate_name}
    tgp = source.get('gate_param') or {}
    sources = _source_gates(tgp, ag_core.gates_by_name(gate_defs))
    anchor = _UNSET
    changed, skipped = [], []
    for g in ag_core.ordered_gate_defs(gate_defs):
        name = g['gate_name']
        if name not in scope or _sync_key(g) != key:
            continue
        if sources & ({name} | descendants(gate_defs, name)):
            skipped.append(name)
            continue
        target = by_name[name]
        if anchor is _UNSET:
            anchor = ag_core.anchor_population(gate_defs)
        gp = _synced_params(gate_defs, target, tgp, anchor)
        if (target.get('algorithm') == source.get('algorithm')
                and sync_fingerprint(dict(target, gate_param=gp)) == sync_fingerprint(target)):
            continue
        target['gate_param'] = gp
        target['algorithm'] = source.get('algorithm')
        target['sync_origin'] = SYNC_USER
        changed.append(name)
    return changed, skipped


def threshold_reuse_candidates(gate_defs: list[dict], source_name: str) -> list[dict]:
    """Gates that can copy *source_name*'s threshold, in hierarchy order:
    threshold gates other than the source with an axis on one of its
    channels. Gates the source depends on (its ancestors and the sources of
    its own replicated thresholds) are left out, since copying from it would
    make them depend on themselves.

    Each entry: {'gate': name, 'population': the population it is drawn on,
    'axes': {axis: channel} it would copy, 'same_name': shares the source's
    name, 'copies': copies the source on all those axes already,
    'imported': still applies its shapes as drawn}.
    """
    by_name = ag_core.gates_by_name(gate_defs)
    source = by_name.get(source_name)
    if source is None or source.get('gate_type') not in ag_core.THRESHOLD_TYPES:
        return []
    channels = {ag_core.axis_channel(source, a) for a in ag_core.threshold_axes(source)} - {None}
    upstream, stack = set(), [source_name]
    while stack:
        name = stack.pop()
        g = by_name.get(name)
        if g is None or name in upstream:
            continue
        upstream.add(name)
        deps = ag_core.gate_dependencies(g, by_name)
        if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
            deps |= ag_core.gate_dependencies(trainable_definition(g), by_name)
        stack.extend(deps - upstream)
    group = name_group(source)
    out = []
    for g in ag_core.ordered_gate_defs(gate_defs):
        if g['gate_name'] in upstream or g.get('gate_type') not in ag_core.THRESHOLD_TYPES:
            continue
        axes = {a: ag_core.axis_channel(g, a) for a in ag_core.threshold_axes(g)
                if ag_core.axis_channel(g, a) in channels}
        if not axes:
            continue
        gp = g.get('gate_param') or {}
        imported = g.get('algorithm') == ag_core.ALGORITHM_IMPORTED
        copies = not imported and all(
            ag_core.axis_algorithm(g, a) == ag_core.ALGORITHM_REPLICATE
            and (gp.get(f'replicate_{a}') or {}).get('gate') == source_name for a in axes)
        out.append({'gate': g['gate_name'], 'population': g.get('parent_popul') or 'root',
                    'axes': axes, 'same_name': name_group(g) == group, 'copies': copies,
                    'imported': imported})
    return out


def reuse_threshold(gate_defs: list[dict], source_name: str, targets: dict) -> list[str]:
    """Make each gate of *targets* ({gate: axes}) copy *source_name*'s
    threshold on those axes, in place: the axes replicate from the source
    gate (see threshold_reuse_candidates for the gates that can). A 2dsep
    target keeps the algorithm of an axis it does not copy (an imported
    gate's proposed one). A gate still as drawn becomes trainable on its own
    layout. The targets count as the user's choice (SYNC_USER).

    Returns the names of the gates changed.
    """
    by_name = ag_core.gates_by_name(gate_defs)
    changed = []
    for name, axes in targets.items():
        g = by_name.get(name)
        if g is None or name == source_name or not axes \
                or g.get('gate_type') not in ag_core.THRESHOLD_TYPES:
            continue
        before = deepcopy((g.get('algorithm'), g.get('gate_param')))
        imported = g.get('algorithm') == ag_core.ALGORITHM_IMPORTED
        gp = g.setdefault('gate_param', {})
        two_d = g.get('gate_type') == '2dsep'
        if two_d:
            for a in ('x', 'y'):
                if a not in axes and not gp.get(f'algorithm_{a}'):
                    gp[f'algorithm_{a}'] = ((g.get('proposed_algorithm') if imported
                                             else g.get('algorithm'))
                                            or ag_core.default_algorithm_for_type('2dsep'))
            for a in axes:
                gp[f'algorithm_{a}'] = ag_core.ALGORITHM_REPLICATE
        for a in axes:
            gp[f'replicate_{a}'] = {'gate': source_name}
        g['algorithm'] = gp['algorithm_x'] if two_d else ag_core.ALGORITHM_REPLICATE
        g.pop('proposal_rule', None)
        g['sync_origin'] = SYNC_USER
        if (g.get('algorithm'), g.get('gate_param')) != before:
            changed.append(name)
    return changed


def population_agreements(drawn_masks: dict, calculated_masks: dict) -> dict:
    """{population: events in both / events in the larger of the two} for the
    populations with at least AGREEMENT_MIN_EVENTS in the larger: 1 when the
    calculated boundary holds the cells of the drawn one, 0 when they share
    none."""
    out = {}
    for pop, d in drawn_masks.items():
        c = calculated_masks.get(pop)
        larger = max(int(d.sum()), int(c.sum())) if c is not None else 0
        if larger >= AGREEMENT_MIN_EVENTS:
            out[pop] = float((c & d).sum()) / larger
    return out


def worst_agreement(agreements: dict | None) -> tuple:
    """(population, agreement) that agrees least when below AGREEMENT_LIMIT,
    else (None, None)."""
    if agreements:
        worst = min(agreements, key=agreements.get)
        if agreements[worst] < AGREEMENT_LIMIT:
            return worst, agreements[worst]
    return None, None


def calculated_masks(definition: dict, events: np.ndarray, data: np.ndarray, index: dict, result,
                     by_name: dict, calc, axis_limits: dict | None,
                     transforms: dict | None = None) -> tuple:
    """(boundaries, {population: mask over *events*}) of a trainable gate
    calculated on *events* of its parent population; replicated thresholds
    come from the populations of *result* on *data*. (None, None) when it
    cannot be calculated."""
    eff = ag_core.effective_gate_def(definition, by_name)
    resolved, _reason = ag_core.resolve_replicates(eff, data, index, result, by_name,
                                                   transforms=transforms, axis_limits=axis_limits)
    boundaries = None if resolved is None else calc.calculate(
        events, resolved, index, trained=result.boundaries, by_name=by_name)
    if not boundaries:
        return None, None
    return boundaries, ag_core.population_masks(eff, boundaries, events, index,
                                                axis_limits=axis_limits)


def conversion_check(gate_def: dict, drawn: dict, proposed: dict, drawn_fractions: dict,
                     proposed_fractions: dict, shift_limit: float = 0.1,
                     fraction_limit: float = 0.1, agreements: dict | None = None) -> dict | None:
    """Compare a gate's imported boundary (*drawn*) with its trainable form
    (*proposed*) on the same events.

    shift    : the largest move of a threshold, in transformed axis units
               (thresholds of both; None when either is a shape).
    fraction : the largest change of a population's fraction of the parent.
    agreement: the lowest of *agreements* (population_agreements) when below
               AGREEMENT_LIMIT, which shows a rare population replaced by
               other cells where its fraction of the parent hardly moves.

    Returns {'shift', 'fraction', 'agreement', 'message'} when shift or
    fraction exceeds its limit or an agreement is poor, else None.
    """
    shift = None
    first_d = next(iter(drawn.values()), {}) if drawn else {}
    first_p = next(iter(proposed.values()), {}) if proposed else {}
    if not ag_core.is_shape_boundary(drawn) and first_d and first_p:
        moves = [abs(float(first_p[k]) - float(first_d[k])) for k in ('threshold_x', 'threshold_y')
                 if first_d.get(k) is not None and first_p.get(k) is not None]
        shift = max(moves) if moves else None
    pops = set(drawn_fractions) & set(proposed_fractions)
    fraction = max((abs(float(proposed_fractions[p]) - float(drawn_fractions[p])) for p in pops),
                   default=None)
    over_shift = shift is not None and shift > shift_limit
    over_fraction = fraction is not None and fraction > fraction_limit
    worst, agreement = worst_agreement(agreements)
    if not (over_shift or over_fraction or worst):
        return None
    parts = []
    if shift is not None:
        parts.append(f"threshold moves {shift:.3f} axis units")
    if fraction is not None:
        parts.append(f"a population changes by {100 * fraction:.1f} percentage points")
    if worst:
        parts.append(f"only {100 * agreement:.0f}% of '{worst}' is shared")
    return {'shift': shift, 'fraction': fraction, 'agreement': agreement,
            'message': "Trainable form far from the imported boundary: " + "; ".join(parts) + "."}


# ---------------------------------------------------------------------------
# Replicated thresholds
# ---------------------------------------------------------------------------

def descendants(gate_defs: list[dict], gate_name: str) -> set:
    """Names of every gate below *gate_name*."""
    out, frontier = set(), {gate_name}
    while frontier:
        frontier = {g['gate_name'] for g in gate_defs if g.get('parent_gate') in frontier} - out
        out |= frontier
    return out


def replicate_choices(gate_defs: list[dict], gate_name: str, axis: str,
                      anchor=_UNSET, proposed: dict | None = None) -> list[tuple]:
    """Sources a replicated threshold of *gate_name* on *axis* can come from,
    as (label, source) pairs: other threshold gates separating on the same
    channel (their threshold is copied), then the reference populations
    (the threshold is calculated on their events), the anchor population
    when it lies above the gate (default_reference) and the population the
    axis replicates from now. The gate itself and the gates below it are
    left out, since they are calculated after it. *proposed*: the form an
    imported gate converts to, whose axes and sources then count."""
    by_name = ag_core.gates_by_name(gate_defs)
    g = proposed or by_name.get(gate_name)
    if g is None:
        return []
    channel = ag_core.axis_channel(g, axis)
    excluded = {gate_name} | descendants(gate_defs, gate_name)
    out = []
    for o in ag_core.ordered_gate_defs(gate_defs):
        if o['gate_name'] in excluded:
            continue
        eff = ag_core.effective_gate_def(o, by_name)
        if eff.get('gate_type') not in ag_core.THRESHOLD_TYPES:
            continue
        chans = [eff.get('gate_marker_x')]
        if eff.get('gate_type') == '2dsep':
            chans.append(eff.get('gate_marker_y'))
        if channel in chans:
            out.append((f"Copy from gate: {o['gate_name']}", {'gate': o['gate_name']}))
    for key in ag_core.reference_populations(gate_defs):
        gate, pop = ag_core.split_population_key(key, by_name)
        if gate in excluded:
            continue
        out.append((f"Reference population: {pop} ({gate})", {'population': key, 'algorithm': 'tail'}))
    listed = {src.get('population') for _label, src in out}
    anchor = default_reference(gate_defs, g, anchor)
    current = (g.get('gate_param') or {}).get(f'replicate_{axis}')
    extra = [anchor] + ([current.get('population')] if isinstance(current, dict) else [])
    for key in extra:
        if not key or key in listed:
            continue
        gate, pop = ag_core.split_population_key(key, by_name)
        if gate in excluded:
            continue
        listed.add(key)
        kind = "Anchor population" if key == anchor else "Population"
        out.append((f"{kind}: {pop} ({gate})", {'population': key, 'algorithm': 'tail'}))
    return out


# ---------------------------------------------------------------------------
# Deleting, copying and pasting
# ---------------------------------------------------------------------------

def _forget_sources(src: dict, gone) -> None:
    """Drop from a replicate source taken from naive T cells its further parts
    (ag_core.source_parts) for which *gone* is true."""
    if isinstance(src.get('beside'), dict) and gone(src['beside']):
        src.pop('beside')
    inner = (src.get('otherwise') or {}).get('replicate')
    if isinstance(inner, dict) and gone(inner):
        src.pop('otherwise')


def _clear_sources(gate_defs: list[dict], removed: set) -> list[str]:
    """Clear replicate sources that point at removed gates or their
    populations. Returns the names of the gates affected."""
    hit = []
    known = {g['gate_name'] for g in gate_defs} | set(removed)
    for g in gate_defs:
        gp = g.get('gate_param') or {}
        for axis in ('x', 'y'):
            src = gp.get(f'replicate_{axis}')
            if not isinstance(src, dict):
                continue
            gate = src.get('gate') or ag_core.split_population_key(src.get('population') or '',
                                                                   known)[0]
            _forget_sources(src, lambda part, known=known: (
                part.get('gate') or ag_core.split_population_key(part.get('population') or '',
                                                                 known)[0]) in removed)
            if gate in removed:
                gp[f'replicate_{axis}'] = None
                if g['gate_name'] not in hit:
                    hit.append(g['gate_name'])
    return hit


def delete_gates(gate_defs: list[dict], names) -> tuple[list[dict], list[str], list[str]]:
    """Remove gates with everything below them, and old-style replicate
    gates copying them. Statistics parents naming a removed gate or one of
    its populations are cleared, so those populations are counted against
    their own parent.

    Returns (remaining definitions, removed names, names of remaining gates
    whose replicate source was removed and must be chosen again).
    """
    removed = set()
    frontier = set(names)
    while frontier:
        removed |= frontier
        nxt = set()
        for g in gate_defs:
            if g['gate_name'] in removed:
                continue
            if g.get('parent_gate') in removed or (
                    g.get('gate_type') == 'replicate' and g.get('origin_gate') in removed):
                nxt.add(g['gate_name'])
        frontier = nxt
    out = [deepcopy(g) for g in gate_defs if g['gate_name'] not in removed]
    orphaned = _clear_sources(out, removed)
    known = {g['gate_name'] for g in gate_defs}
    for g in out:
        sp = g.get('stats_parent')
        if isinstance(sp, dict):
            for k, v in list(sp.items()):
                if v in removed or ag_core.split_population_key(str(v), known)[0] in removed:
                    sp.pop(k)
    return out, [g['gate_name'] for g in gate_defs if g['gate_name'] in removed], orphaned


def delete_population(gate_defs: list[dict], gate_name: str, pop: str
                      ) -> tuple[list[dict], list[str], list[str]]:
    """Remove one population of a gate with the gates below it; a gate left
    with no population is removed. Returns as delete_gates."""
    by_name = ag_core.gates_by_name(gate_defs)
    g = by_name.get(gate_name)
    if g is None or pop not in (g.get('populations') or {}):
        return [deepcopy(x) for x in gate_defs], [], []
    if len(g['populations']) == 1:
        return delete_gates(gate_defs, [gate_name])
    below = [o['gate_name'] for o in gate_defs
             if o.get('parent_gate') == gate_name and o.get('parent_popul') == pop]
    out, removed, orphaned = delete_gates(gate_defs, below) if below else (
        [deepcopy(x) for x in gate_defs], [], [])
    target = ag_core.gates_by_name(out)[gate_name]
    target['populations'].pop(pop, None)
    for key in ('template', 'template_original'):
        if target.get(key):
            target[key].pop(pop, None)
    src = target.get('source') or {}
    for key in ('populations', 'counts'):
        if isinstance(src.get(key), dict):
            src[key].pop(pop, None)
    for o in out:
        sp = o.get('stats_parent')
        if isinstance(sp, dict):
            for k, v in list(sp.items()):
                if v == ag_core.population_key(gate_name, pop):
                    sp.pop(k)
    gone_key = ag_core.population_key(gate_name, pop)
    for o in out:
        gp = o.get('gate_param') or {}
        for axis in ('x', 'y'):
            src_ = gp.get(f'replicate_{axis}')
            if isinstance(src_, dict):
                _forget_sources(src_, lambda part: part.get('population') == gone_key)
            if isinstance(src_, dict) and src_.get('population') == gone_key:
                gp[f'replicate_{axis}'] = None
                if o['gate_name'] not in orphaned:
                    orphaned.append(o['gate_name'])
    return out, removed, orphaned


def copy_gates(gate_defs: list[dict], names, branch: bool = False) -> list[dict]:
    """Copies of the named gates (and, with *branch*, every gate below
    them), parents before children, for pasting elsewhere."""
    wanted = set(names)
    if branch:
        for n in list(wanted):
            wanted |= descendants(gate_defs, n)
    return [deepcopy(g) for g in ag_core.ordered_gate_defs(gate_defs) if g['gate_name'] in wanted]


def _paste_name(base: str, place: str, taken: set) -> str:
    cand = f"{base} ({place})"
    stem, k = cand, 2
    while cand in taken:
        cand = f"{stem} {k}"
        k += 1
    return cand


def paste_gates(gate_defs: list[dict], clipboard: list[dict], target_gate, target_pop: str
                ) -> tuple[list[dict], list[str]]:
    """Add copies of *clipboard* (see copy_gates) below the population
    (target_gate, target_pop); target_gate None or '' is the root.

    Copied gates whose parent was not copied are drawn on the target;
    the others keep their place in the copied branch. Each copy is named
    after its name group and the population it now sits in, keeps the name
    group (so it follows its same-named gates), and is untrained.
    Replicate sources pointing inside the copied branch follow the copies.

    Returns (new definition list, names of the new gates).
    """
    target_gate = target_gate or None
    taken = {g['gate_name'] for g in gate_defs}
    copied = {g['gate_name'] for g in clipboard}
    renamed: dict[str, str] = {}
    new = []
    inner = set()
    number = max((int(g.get('gate_number', 0) or 0) for g in gate_defs), default=0)
    for g in clipboard:
        c = deepcopy(g)
        if c.get('parent_gate') in copied:
            place = c.get('parent_popul') or 'root'
            inner.add(id(c))
        else:
            place = target_pop if target_gate else 'All events'
            c['parent_gate'], c['parent_popul'] = target_gate, (target_pop if target_gate else 'root')
        base = name_group(g)
        name = _paste_name(base, place, taken)
        taken.add(name)
        renamed[g['gate_name']] = name
        c['name_group'] = base
        c['gate_name'] = name
        c.pop('sync_origin', None)
        for meta in (c.get('populations') or {}).values():
            if isinstance(meta, dict):
                meta.pop(ag_core.ANCHOR_FLAG, None)
        number += 1
        c['gate_number'] = number
        new.append(c)
    for c in new:
        if id(c) in inner:
            c['parent_gate'] = renamed[c['parent_gate']]
        if c.get('origin_gate') in renamed:
            c['origin_gate'] = renamed[c['origin_gate']]
        gp = c.get('gate_param') or {}
        for axis in ('x', 'y'):
            for src in ag_core.source_parts(gp.get(f'replicate_{axis}')):
                if src.get('gate') in renamed:
                    src['gate'] = renamed[src['gate']]
                elif src.get('population'):
                    gate, pop = ag_core.split_population_key(src['population'], renamed)
                    if gate in renamed:
                        src['population'] = ag_core.population_key(renamed[gate], pop)
        sp = c.get('stats_parent')
        if isinstance(sp, dict):
            for k, v in list(sp.items()):
                gate, pop = ag_core.split_population_key(str(v), renamed)
                if pop and gate in renamed:
                    sp[k] = ag_core.population_key(renamed[gate], pop)
                elif v in renamed:
                    sp[k] = renamed[v]
    out = [deepcopy(g) for g in gate_defs] + new
    ag_core.ordered_gate_defs(out)
    return out, [c['gate_name'] for c in new]


def rename_references(gate_defs: list[dict], old: str, new: str) -> None:
    """Point every reference to gate *old* at *new*, in place: parents,
    replicate origins and sources, and statistics parents."""
    for g in gate_defs:
        if g.get('parent_gate') == old:
            g['parent_gate'] = new
        if g.get('origin_gate') == old:
            g['origin_gate'] = new
        gp = g.get('gate_param') or {}
        for axis in ('x', 'y'):
            for src in ag_core.source_parts(gp.get(f'replicate_{axis}')):
                if src.get('gate') == old:
                    src['gate'] = new
                elif src.get('population'):
                    gate, pop = ag_core.split_population_key(src['population'], {old})
                    if gate == old:
                        src['population'] = ag_core.population_key(new, pop)
        sp = g.get('stats_parent')
        if isinstance(sp, dict):
            for k, v in list(sp.items()):
                gate, pop = ag_core.split_population_key(str(v), {old})
                if pop and gate == old:
                    sp[k] = ag_core.population_key(new, pop)
                elif v == old:
                    sp[k] = new


def plan_text_rename(gate_defs: list[dict], names, find: str, replace: str, *,
                     regex: bool = False, match_case: bool = True,
                     populations: bool = True) -> tuple[list[dict], list[str]]:
    """Find-and-replace in the names of the gates *names*: their gate names,
    the name they share with their replicates (``name_group``) and, with
    *populations*, their population names and labels. Nothing is changed;
    the result says what would change.

    *find* is matched as plain text, or as a Python regular expression when
    *regex* is set, in which case *replace* may refer to its groups (``\\1``).

    Returns (changes, problems). One change per gate where something
    changes: {'gate': name now, 'new_gate': new name, 'name_group': new
    shared name or None when unchanged, 'populations': {old: new},
    'labels': {population (old name): new label}}. Problems are the reasons
    the renaming cannot be applied: an empty name, a gate name given to two
    gates, a new name that another renamed gate has now, or two populations
    of one gate given the same name. Raises ValueError for an invalid
    regular expression or replacement.
    """
    if not find:
        return [], []
    try:
        pattern = re.compile(find if regex else re.escape(find),
                             0 if match_case else re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"Invalid regular expression: {exc}") from exc

    def sub(text: str) -> str:
        try:
            return ag_core.safe_name(
                pattern.sub(replace if regex else (lambda _m: replace), text)).strip()
        except (re.error, IndexError) as exc:
            raise ValueError(f"Invalid replacement: {exc}") from exc

    wanted = set(names)
    changes, problems = [], []
    for g in gate_defs:
        old = g['gate_name']
        if old not in wanted:
            continue
        new = sub(old)
        if not new:
            problems.append(f"'{old}': the new gate name would be empty.")
        group = g.get('name_group')
        new_group = (sub(group) or None) if group else None
        pops, labels = {}, {}
        if populations:
            for pop, info in (g.get('populations') or {}).items():
                renamed = sub(pop)
                if renamed != pop:
                    pops[pop] = renamed
                label = (info or {}).get('label')
                if label and sub(label) != label:
                    labels[pop] = sub(label) or pops.get(pop, pop)
            final = Counter(pops.get(p, p) for p in g.get('populations') or {})
            if final.get(''):
                problems.append(f"'{old}': a population name would be empty.")
            twice = sorted(p for p, n in final.items() if p and n > 1)
            if twice:
                problems.append(f"'{old}': two populations would be named "
                                + ", ".join(f"'{p}'" for p in twice) + ".")
        if new != old or (new_group and new_group != group) or pops or labels:
            changes.append({'gate': old, 'new_gate': new,
                            'name_group': new_group if new_group != group else None,
                            'populations': pops, 'labels': labels})

    renamed = {c['gate']: c['new_gate'] for c in changes if c['new_gate'] != c['gate']}
    final_names = Counter(renamed.get(g['gate_name'], g['gate_name']) for g in gate_defs)
    for name in sorted(n for n, count in final_names.items() if n and count > 1):
        problems.append(f"More than one gate would be named '{name}'.")
    for old, new in renamed.items():
        if new in renamed:
            problems.append(f"'{old}' would take the name of '{new}', which is renamed too. "
                            "Rename them in two steps.")
    return changes, problems


# ---------------------------------------------------------------------------
# Overlapping populations
# ---------------------------------------------------------------------------

def population_ancestors(gate_defs: list[dict]) -> dict:
    """{(gate, pop): set of (gate, pop) populations above it}."""
    by_name = ag_core.gates_by_name(gate_defs)
    out: dict = {}

    def above(gate_name: str, seen: set) -> set:
        g = by_name.get(gate_name)
        parent = g.get('parent_gate') if g else None
        if not parent or parent in seen or parent not in by_name:
            return set()
        key = (parent, g.get('parent_popul'))
        return {key} | above(parent, seen | {gate_name})

    for g in gate_defs:
        chain = above(g['gate_name'], set())
        for pop in (g.get('populations') or {}):
            out[(g['gate_name'], pop)] = chain
    return out


def overlapping_populations(gate_defs: list[dict], masks: dict, limit: float = OVERLAP_LIMIT,
                            min_events: int = OVERLAP_MIN_EVENTS) -> list[tuple]:
    """Populations defined twice in the hierarchy: ``[(a, b, share)]`` with
    *a* and *b* ``(gate, pop)`` keys holding largely the same events
    (*share*, the intersection over the union, at least *limit*) although
    neither lies below the other.

    Only populations that gates are drawn on (branches of the hierarchy,
    not end-point marker gates) and that are distinct from every population
    above them are compared: a population sharing at least
    OVERLAP_SAME_AS_ANCESTOR of its events with one of its ancestors is
    represented by that ancestor, so each population defined twice is
    reported once rather than for every gate below it. Populations of one
    gate are not compared, nor populations with fewer than *min_events*
    events.

    masks : {(gate, pop): boolean event mask}, all over the same events.
    """
    ancestors = population_ancestors(gate_defs)
    parents = {(g.get('parent_gate'), g.get('parent_popul')) for g in gate_defs
               if g.get('parent_gate')}
    keys = [k for k, m in masks.items() if m is not None and int(np.count_nonzero(m)) >= min_events]
    if len(keys) < 2:
        return []
    index = {k: i for i, k in enumerate(keys)}
    mat = np.vstack([np.asarray(masks[k], dtype=np.float32) for k in keys])
    sizes = mat.sum(axis=1)
    inter = mat @ mat.T
    union = sizes[:, None] + sizes[None, :] - inter
    share = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    distinct = np.array([k in parents and not any(
        index.get(a) is not None and share[index[k], index[a]] >= OVERLAP_SAME_AS_ANCESTOR
        for a in ancestors.get(k, ())) for k in keys])
    out = []
    rows, cols = np.nonzero(np.triu((share >= limit) & distinct[:, None] & distinct[None, :], k=1))
    for i, j in zip(rows.tolist(), cols.tolist()):
        a, b = keys[i], keys[j]
        if a[0] == b[0] or a in ancestors.get(b, ()) or b in ancestors.get(a, ()):
            continue
        out.append((a, b, float(share[i, j])))
    out.sort(key=lambda t: -t[2])
    return out


def overlap_flags(pairs: list[tuple]) -> dict:
    """{gate: {'pairs': [[pop, other gate, other pop, share]], 'message'}}
    from overlapping_populations, each pair listed under both gates."""
    flags: dict = {}
    for (ga, pa), (gb, pb), share in pairs:
        for (g, p), (og, op) in (((ga, pa), (gb, pb)), ((gb, pb), (ga, pa))):
            flags.setdefault(g, {'pairs': []})['pairs'].append([p, og, op, round(share, 4)])
    for g, flag in flags.items():
        parts = [f"'{p}' shares {100 * sh:.0f}% of its events with '{op}' ({og})"
                 for p, og, op, sh in flag['pairs'][:5]]
        more = len(flag['pairs']) - 5
        flag['message'] = ("Overlap: " + "; ".join(parts)
                           + (f"; and {more} more" if more > 0 else '') + ".")
    return flags
