"""
Automated Gating: how to calculate a threshold, from the expected expression
of its marker.

Lay summary
-----------
A good way to place a threshold depends on how many cells carry the marker.
Two clear groups of cells are divided between them; a rare marker needs the
upper edge of the negative cells; and where nearly every cell is positive
the negatives have to be looked for in another population. This module
looks up, in a table made from published and in-house panels, what share of
each cell type carries each marker, and chooses the algorithm and the
population to calculate on from it.

Method
------
ag_marker_expression.csv has one row per cell type and marker:
``percent_positive`` (averaged over the studies on the logit scale),
``peaks`` (density peaks of the marker on the cell type), ``level`` (median
brightness, 1 for negative cells to 10 for the brightest cell type) and
``level_positive`` (that of the cells above the threshold). For a marker on
a parent population:

1. A population of the gate that is HIGH_MARGIN levels brighter than the
   parent's own positive cells needs a threshold above these: a 3-component
   mixture, cut between its upper two components.
2. Else a 2-component mixture on the nearest population, from the parent
   upwards, with RARE to COMMON percent positive cells and two peaks.
3. Else by the parent's percentage: robust tail under RARE, blend up to
   MAJORITY, and positive tail when it is over COMMON there and on every
   population above. Over MAJORITY in one peak, that peak is the positive
   cells: the nearest population above with at most MAJORITY is used, or
   blend on the largest population there is.
4. Where 2 or 3 leave the T, B or NK cells for a larger population, or find
   no negative cells, the threshold is taken from the one of the other two
   with the fewest positive cells, if it has enough negative ones: they
   resemble the gated cells more than all leukocytes do.
5. MAIT cells vary much between donors: a threshold on them is that of the
   CD4 Tconv cells, or of the population above.

A marker without an entry gets ``blend``. Markers with a rule of their own
are in MARKER_RULES. A threshold calculated on the parent itself is marked
as chosen this way (gate_param ``expected_x/y``), so that training can
overrule it when the cells look different (ag_population_shape). One taken
from other lymphocytes (4) is marked ``borrowed_x/y``, so that training can
compare it with the cells of the parent.
"""

from __future__ import annotations

import re
from copy import deepcopy
from functools import lru_cache

import ag_core
from ag_cell_types import (HUMAN, MOUSE, VIABILITY, carried_markers, cell_type_aliases, of_species,
                           plain_marker, plain_name, read_csv, stained_channels)

RARE, MAJORITY, COMMON = 10.0, 50.0, 90.0
HIGH_MARGIN = 2.0
HIGH_POSITIVE = 5.0         # percent: fewest positive cells of the parent for rule 1
LYMPHOCYTES = ('T cell', 'B cell', 'NK')
STEADIER = {'MAIT': 'CD4 Tconv'}
# Activation markers take their thresholds from these cells (naive_threshold),
# but not the markers that naive T cells carry.
NAIVE = {'CD4': ('Na\u00efve CD4 Tconv',), 'CD8': ('Na\u00efve CD8', 'Na\u00efve CD8 Tconv')}
ON_NAIVE = ('CD2', 'CD3', 'TCRab', 'TCRbeta', 'CD5', 'CD6', 'CD7', 'CD27', 'CD28', 'CD31', 'CD45',
            'CD45RA', 'CD45RB', 'CD62L', 'CD90', 'CD90.2', 'CD127', 'CCR7', 'Bcl-2', 'LEF1', 'TCF1')
# At least this share of the naive cells stays above such a threshold.
NAIVE_ABOVE = 0.005

# Markers with a rule of their own, by the population that is split:
#   marker     the marker whose threshold it sets
#   on         cell types of the parent population
#   algorithm, components, cut   as in the gate parameters
#   within     second marker of the gate and the side of it whose cells are used
#   beside     only for a gate on two markers, of which this is the other
#   source     calculate on the population of this cell type instead of the
#              parent: one above it, else any of the model
#   species    species the rule is for; both when absent
#   negatives_may_lack   lower the threshold where nearly all cells are positive
#   outline    by the second marker, 'ellipse': in tissues where the dim cells
#              form a population of their own, their outline is used
#   lower_on   the first of these markers that is stained is shown beside the
#              marker, and its positive cells get a lower threshold where they
#              are dimmer
#   pass_down  the gates below the same CD4 or CD8 T cells copy both thresholds
#              of the gate instead of calculating their own
#              (pass_down_thresholds)
# CD45 divides the viable cells by a mixture: debris, erythrocytes and tissue
# cells can outnumber the leukocytes. Without a viability gate above it, it is
# cut at the edge of the negative events, so that cells with little CD45
# (monocytes, basophils) are kept.
# CCR7 has three levels on memory CD4 T cells and CD45RA three on CD8 T cells;
# the lowest two are parted. CD123 leaves a gap below basophils and
# plasmacytoid dendritic cells that is found more reliably than the edge of
# the negative cells. Most conventional dendritic cells carry CD1c, so its
# negative cells are taken from all dendritic cells, and the CD56-negative
# cells of the natural killer gate from all cells that are neither T nor B.
# CD15 and CD66b part the granulocytes from the other cells first: neutrophils
# carry CD16 and are bright in many channels. Plasmablasts are the brightest B
# cells in CD38, but memory B cells reach into the first cut; among the CD27+
# CD38+ B cells they lack CD20 or are the brighter part in CD38.
# Mouse macrophages with little CD45 are parted from the others where they
# form a population of their own, else at the lower edge of the leukocytes.
# On blood CD4 T cells the CXCR5+ and the PD-1+ cells are a shoulder on the
# negative ones, and the negative ones are not centred on zero for PD-1, so
# the mirror image of their lower half ends beyond nearly all positive cells.
# The blend is cut where the shoulder begins. Follicular regulatory cells are
# few and get the thresholds of the follicular helper cells. CD123 is often on
# the fluorophore of a marker of NK cells (ag_gating_plan.STACKED_PARENTS);
# basophils are then gated once these are out, at the threshold found on
# dendritic cells, whose plasmacytoid ones are a clear CD123+ group. Most
# conventional DCs carry some CD141, and cDC1 are the few bright ones. 'bright'
# puts the threshold at the dip below such a group (ag_population_shape).
# CD44 of the mouse rises gradually on CD4 T cells, and the naive cells alone
# have two levels in some stains, so neither all T cells nor a mixture show
# where the memory cells begin. It does show on the CD62L+ cells, nearly all
# naive in the lymphoid organs of young mice and in two groups where central
# memory is common (ag_core.threshold_naive). In tissues hardly any T cell
# carries CD62L, and a mixture would divide the negative ones, so CD62L is cut
# by the blend. CD4 and CD8 T cells each have thresholds of their own;
# regulatory T cells, which are less clearly divided, and other gates below
# them copy these.
MARKER_RULES = (
    {'marker': 'CD45', 'on': ('Leukocyte',), 'algorithm': 'mixture', 'cut': 'separate',
     'within': {'CD11b': '+', 'CD64': '+', 'F4/80': '+'}, 'outline': {'CD11b': 'ellipse'}},
    {'marker': 'CD45', 'on': ('Cells', 'Single cells', 'Leukocyte'), 'species': MOUSE,
     'algorithm': 'mixture', 'negatives_may_lack': True, 'lower_on': ('CD11b', 'CD64', 'F4/80')},
    {'marker': 'CD45', 'on': ('Leukocyte',), 'species': HUMAN, 'algorithm': 'mixture',
     'negatives_may_lack': True},
    {'marker': 'F4/80', 'on': ('Leukocyte',), 'species': MOUSE, 'algorithm': 'mixture',
     'components': 3, 'cut': 'upper', 'source': 'Leukocyte'},
    {'marker': 'CD64', 'on': ('Leukocyte',), 'species': MOUSE, 'algorithm': 'mixture',
     'components': 3, 'cut': 'upper', 'source': 'Leukocyte'},
    {'marker': 'CD11c', 'on': ('Microglia',), 'algorithm': 'robust_tail'},
    {'marker': 'CD9', 'on': ('Microglia',), 'algorithm': 'robust_tail'},
    {'marker': 'CD45', 'on': ('Cells', 'Single cells'), 'algorithm': 'robust_tail'},
    {'marker': 'CCR7', 'on': ('CD4', 'CD4 Tconv'), 'algorithm': 'mixture', 'components': 3,
     'cut': 'lower', 'within': {'CD45RA': '-', 'CD45RO': '+'}},
    {'marker': 'CCR7', 'on': ('CD8', 'CD8 Tconv'), 'algorithm': 'mixture',
     'within': {'CD45RA': '-', 'CD45RO': '+'}},
    {'marker': 'CD45RA', 'on': ('CD8', 'CD8 Tconv'), 'algorithm': 'mixture', 'components': 3,
     'cut': 'lower'},
    {'marker': 'CD44', 'on': ('CD4', 'CD4 Tconv', 'CD8', 'CD8 Tconv'), 'species': MOUSE,
     'algorithm': 'mixture', 'cut': 'naive', 'within': {'CD62L': '+', 'CCR7': '+'},
     'pass_down': True},
    {'marker': 'CD62L', 'on': ('CD4', 'CD4 Tconv'), 'species': MOUSE, 'algorithm': 'blend',
     'beside': 'CD44'},
    {'marker': 'CD62L', 'on': ('CD8', 'CD8 Tconv'), 'species': MOUSE, 'algorithm': 'blend',
     'beside': 'CD44', 'source': 'T cell'},
    {'marker': 'CD15', 'on': ('Non-T non-B',), 'species': HUMAN, 'algorithm': 'mixture'},
    {'marker': 'CD66b', 'on': ('Non-T non-B',), 'species': HUMAN, 'algorithm': 'mixture'},
    {'marker': 'CD123', 'on': ('Non-T non-B', 'Non-granulocyte', 'DC'), 'algorithm': 'kde_min'},
    {'marker': 'CD123', 'on': ('Neither NK nor ILC',), 'species': HUMAN, 'algorithm': 'kde_min',
     'source': 'DC', 'bright': True},
    {'marker': 'CD141', 'on': ('cDC',), 'species': HUMAN, 'algorithm': 'robust_tail',
     'bright': True},
    {'marker': 'CD20', 'on': ('CD27+CD38+ B cell',), 'algorithm': 'mixture'},
    {'marker': 'CD38', 'on': ('CD27+CD38+ B cell',), 'algorithm': 'mixture'},
    {'marker': 'CD38', 'on': ('B cell',), 'species': HUMAN, 'algorithm': 'mixture',
     'components': 3, 'cut': 'upper'},
    {'marker': 'CD1c', 'on': ('cDC',), 'algorithm': 'robust_tail', 'source': 'DC'},
    {'marker': 'CD56', 'on': ('NK or ILC',), 'algorithm': 'blend', 'source': 'Non-T non-B'},
    {'marker': 'CXCR5', 'on': ('CD4 Tconv',), 'species': HUMAN, 'algorithm': 'blend',
     'beside': 'PD-1'},
    {'marker': 'PD-1', 'on': ('CD4 Tconv',), 'species': HUMAN, 'algorithm': 'blend',
     'beside': 'CXCR5'},
    {'marker': 'CXCR5', 'on': ('CD4 Treg',), 'species': HUMAN, 'algorithm': 'blend',
     'beside': 'PD-1', 'source': 'CD4 Tconv'},
    {'marker': 'PD-1', 'on': ('CD4 Treg',), 'species': HUMAN, 'algorithm': 'blend',
     'beside': 'CXCR5', 'source': 'CD4 Tconv'},
    {'marker': 'TCRgd', 'on': ('T cell',), 'species': HUMAN, 'algorithm': 'blend'},
    {'marker': 'TCRgd', 'on': ('T cell',), 'species': MOUSE, 'algorithm': 'mixture',
     'components': 3, 'cut': 'upper'},
)

# Tail fraction by the population a gate selects, where it differs from the
# default: many of these cells are only a little brighter than the negatives.
TAIL_FRACTIONS = {HUMAN: {'CD4 Treg': 1e-2, 'CD8 Tconv': 1e-2, 'NK': 1e-2}, MOUSE: {}}

# Cells that lack a marker and show how far its negatives reach, for the
# second, lower cut that removes the last cells of other lineages.
CLEAN_UP_REFERENCE = {'CD3': 'B cell', 'CD14': 'T cell', 'CD11c': 'T cell'}
CLEAN_UP_TAIL = 1e-2

# Boundaries whose negatives and positives of the other marker are cut apart
# (slope_negatives 'split'), as (marker, against, cell type or None,
# algorithm, algorithm of the other marker or None, whether a drawn gate is
# converted without a threshold on the other marker, whether the threshold is
# level where the other marker is negative). CD56 against CD16 is level there:
# the cells below it are few NK cells, too few to show where they end.
SPLIT_RULES = (
    ('FOXP3', 'CD127', None, 'mixture', 'mixture', False, False),
    ('CD56', 'CD16', 'NK', 'mixture', None, False, True),
    ('CD3', 'CD27', 'B cell', 'mixture', None, False, False),
    ('CD123', 'CD45', None, 'blend', None, True, False),
)
# Markers that exclude each other by degrees: T cells lose CD62L as they gain
# CD44. Both thresholds follow the gap between the populations
# (slope_negatives 'gap'), because few cells are negative for both.
GAP_PAIRS = (('CD44', 'CD62L'),)
# Thresholds that stay straight against another marker because the cells
# positive for that one carry less of the marker itself.
STRAIGHT_PAIRS = (('IgD', 'CD27'), ('CD38', 'CD24'), ('CD24', 'CD38'),
                  ('CD21', 'CD27'), ('CD27', 'CD21'))

# Markers that say where a cell comes from, not what it is: the genotype in a
# chimera or transfer (CD45.1, CD45.2), and CD45 antibody injected shortly
# before the end, which stains the cells in the blood vessels. Injected CD45
# has three levels, of which only the uppermost is positive.
ORIGIN_MARKERS = {
    'CD45.1': {'algorithm': 'mixture', 'components': 2, 'cut': 'outer'},
    'CD45.2': {'algorithm': 'mixture', 'components': 2, 'cut': 'outer'},
    'ivCD45': {'algorithm': 'mixture', 'components': 3, 'cut': 'upper'},
}


# ---------------------------------------------------------------------------
# The expression table
# ---------------------------------------------------------------------------

def _letters(marker) -> str:
    return re.sub('[^a-z0-9]', '', str(marker).lower())


class ExpressionTable(dict):
    """{cell type: {marker: {'percent', 'peaks', 'level', 'level_positive'}}}
    from rows of the expression table; the marker names are compared by
    their letters and digits. Unknown levels are NaN."""

    def __init__(self, rows):
        super().__init__()
        for row in rows:
            entry = {key: _number(row.get(column)) for key, column in
                     (('percent', 'percent_positive'), ('peaks', 'peaks'), ('level', 'level'),
                      ('level_positive', 'level_positive'))}
            self.setdefault(row['cell_type'], {}).setdefault(_letters(row['marker']), entry)

    def entry(self, cell_type, antigen) -> dict | None:
        """Row of the first marker of *antigen* (a channel's label) that the
        cell type has one for."""
        rows = self.get(cell_type) or {}
        return next((rows[_letters(a)] for a in carried_markers(antigen) if _letters(a) in rows),
                    None)


def _number(text) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float('nan')


@lru_cache(maxsize=None)
def marker_expression(species: str = HUMAN) -> ExpressionTable:
    return ExpressionTable(r for r in read_csv('ag_marker_expression.csv')
                           if of_species(r.get('species'), species))


# ---------------------------------------------------------------------------
# Cell types of the populations of a model
# ---------------------------------------------------------------------------

def population_keys(gate_defs: list[dict]) -> list[str]:
    by_name = ag_core.gates_by_name(gate_defs)
    return [ag_core.population_key(g['gate_name'], p) for g in ag_core.ordered_gate_defs(gate_defs)
            for p in ag_core.effective_gate_def(g, by_name).get('populations') or {}]


def population_cell_types(gate_defs: list[dict], given: dict | None = None,
                          table: ExpressionTable | None = None, species: str = HUMAN) -> dict:
    """{'gate/pop': cell type} for the populations whose name is a cell type
    or another name of one; *given* types take precedence."""
    table = marker_expression(species) if table is None else table
    names: dict[str, str] = {}
    for name, cell_type in [(t, t) for t in table] + list(cell_type_aliases(species)):
        names.setdefault(plain_name(name), cell_type)
    by_name = ag_core.gates_by_name(gate_defs)
    out = {}
    for key in population_keys(gate_defs):
        cell_type = (given or {}).get(key) \
            or names.get(plain_name(ag_core.split_population_key(key, by_name)[1]))
        if cell_type:
            out[key] = cell_type
    return out


def parent_line(gate_def: dict, gate_defs: list[dict], types: dict) -> list[tuple]:
    """List of ('gate/pop', cell type or None) from the parent of *gate_def*
    upwards."""
    by_name = ag_core.gates_by_name(gate_defs)
    out, seen, g = [], set(), gate_def
    while g is not None and g.get('parent_gate') and g['gate_name'] not in seen:
        seen.add(g['gate_name'])
        key = ag_core.population_key(g['parent_gate'], g.get('parent_popul') or '')
        out.append((key, types.get(key)))
        g = by_name.get(g['parent_gate'])
    return out


def lymphocyte_populations(types: dict) -> list[str]:
    """Keys of the T, B and NK cell populations; those named after the cell
    type count before those that only have its markers."""
    out = []
    for cell_type in LYMPHOCYTES:
        keys = [k for k, t in types.items() if t == cell_type]
        own = [k for k in keys if plain_name(k.rsplit('/', 1)[-1]) == plain_name(cell_type)]
        out += own or keys
    return out


def independent_populations(keys, gate_def: dict, gate_defs: list[dict]) -> list[str]:
    """Those of *keys* that can be calculated without *gate_def*."""
    by_name = ag_core.gates_by_name(gate_defs)
    out = []
    for key in keys:
        waiting, seen = {ag_core.split_population_key(key, by_name)[0]}, set()
        while waiting:
            seen |= waiting
            waiting = {d for n in waiting if n in by_name
                       for d in ag_core.gate_dependencies(by_name[n], by_name)} - seen
            waiting &= set(by_name)
        if gate_def['gate_name'] not in seen:
            out.append(key)
    return out


def other_lymphocytes(gate_def: dict, gate_defs: list[dict], types: dict, line: list) -> dict:
    """{key: cell type} of the two of T, B and NK cells that *gate_def* does
    not lie on; empty when it lies on none of the three."""
    keys = lymphocyte_populations(types)
    above = {k for k, _t in line} & set(keys)
    if not above:
        return {}
    first: dict[str, str] = {}
    for k in keys:
        if types[k] not in {types[a] for a in above}:
            first.setdefault(types[k], k)
    return {k: types[k] for k in independent_populations(first.values(), gate_def, gate_defs)}


# ---------------------------------------------------------------------------
# Choosing the algorithm
# ---------------------------------------------------------------------------

def _percent(value: float) -> str:
    return f"{float(f'{value:.2g}'):g}%"


def _on_line(antigen: str, line: list, daughters: list, table: ExpressionTable) -> dict:
    """Rules 1 to 3 (see the module notes): {'algorithm', 'reason'} and, where
    they apply, 'components', 'cut' and 'population'."""
    entries = [table.entry(t, antigen) if t else None for _key, t in line]
    known = [i for i, e in enumerate(entries) if e is not None]
    if not known:
        return {'algorithm': 'blend', 'reason': f"no expected expression of {antigen} on this "
                                                "population or those above"}
    own = known[0]

    def says(i):
        return f"{antigen} expected {_percent(entries[i]['percent'])} positive on {line[i][1]}"

    def on(i):
        return {'population': line[i][0]} if i > 0 else {}

    for daughter in daughters:
        bright = table.entry(daughter, antigen)
        if bright is not None and entries[own]['percent'] >= HIGH_POSITIVE \
                and bright['level'] >= entries[own]['level_positive'] + HIGH_MARGIN:
            return {'algorithm': 'mixture', 'components': 3, 'cut': 'upper', 'reason':
                    f"{antigen} is brighter on {daughter} (level {bright['level']:.1f}) than on the "
                    f"positive cells of {line[own][1]} ({entries[own]['level_positive']:.1f})"}
    for i in known:
        if RARE <= entries[i]['percent'] <= COMMON and entries[i]['peaks'] >= 2:
            return {'algorithm': 'mixture', 'components': 2, 'cut': 'outer', **on(i),
                    'reason': f"{says(i)}, in two peaks"}
    i = next((k for k in known if entries[k]['percent'] <= MAJORITY), None)
    if i is None and all(entries[k]['percent'] > COMMON for k in known):
        return {'algorithm': 'positive_tail', **on(own), 'reason': f"{says(own)}, in one peak"}
    if i is None:
        top = max(k for k, (_key, t) in enumerate(line) if t)
        return {'algorithm': 'blend', **on(top),
                'reason': f"{says(own)}, in one peak; calculated on {line[top][1]}"}
    return {'algorithm': 'robust_tail' if entries[i]['percent'] < RARE else 'blend',
            **(on(i) if i != own else {}),
            'reason': says(i) if i == own else f"{says(own)}; {says(i)}"}


def choose_threshold(antigen: str, line: list, daughters: list, table: ExpressionTable,
                     others: dict | None = None) -> dict:
    """Algorithm for *antigen* on the first population of *line* (see
    parent_line), by rules 1 to 4 of the module notes. *daughters*: cell
    types on the positive side of the gate; *others*: see
    other_lymphocytes."""
    chosen = _on_line(antigen, line, daughters, table)
    lymphocyte = [i for i, (_key, t) in enumerate(line) if t in LYMPHOCYTES]
    if not lymphocyte or not others:
        return chosen
    used = next((i for i, (key, _t) in enumerate(line) if key == chosen.get('population')), 0)
    if used <= max(lymphocyte) and chosen['algorithm'] != 'positive_tail':
        return chosen
    entries = {key: table.entry(t, antigen) for key, t in others.items()}
    usable = {key: e for key, e in entries.items() if e is not None
              and (e['percent'] <= MAJORITY or (e['percent'] <= COMMON and e['peaks'] >= 2))}
    if not usable:
        return chosen
    source = min(usable, key=lambda key: usable[key]['percent'])
    percent = usable[source]['percent']
    mixture = percent >= RARE and usable[source]['peaks'] >= 2
    return {'algorithm': 'mixture' if mixture else 'blend' if percent >= RARE else 'robust_tail',
            **({'components': 2, 'cut': 'outer'} if mixture else {}), 'population': source,
            'reason': f"{chosen['reason'].split(';')[0]}; {_percent(percent)} on {others[source]}, "
                      "which has negative cells"}


def _set(params: dict, key: str, value) -> None:
    """Set a gate parameter, or remove it when *value* is None."""
    if value is None:
        params.pop(key, None)
    else:
        params[key] = value


def is_threshold_gate(gate_def: dict) -> bool:
    return gate_def.get('gate_type') in ag_core.THRESHOLD_TYPES


def _suffix(gate_def: dict, axis: str) -> str:
    return f'_{axis}' if gate_def.get('gate_type') == '2dsep' else ''


def _copy(gate_def: dict) -> dict:
    out = deepcopy(gate_def)
    out['gate_param'] = dict(out.get('gate_param') or {})
    return out


def _set_algorithm(gate_def: dict, axis: str, algorithm: str) -> None:
    if gate_def.get('gate_type') == '2dsep':
        gate_def['gate_param'][f'algorithm_{axis}'] = algorithm
    else:
        gate_def['algorithm'] = algorithm


def _finish_axes(gate_def: dict) -> None:
    """The gate's own algorithm of a 2dsep gate is that of its x axis."""
    if gate_def.get('gate_type') == '2dsep':
        gate_def['algorithm'] = gate_def['gate_param'].get('algorithm_x') or gate_def.get('algorithm')


def threshold_on_population(gate_def: dict, axis: str, population: str) -> None:
    """Calculate the threshold on *axis* on another population ('gate/pop')
    with the algorithm it has (changes *gate_def*)."""
    gate_def['gate_param'][f'replicate_{axis}'] = {
        'population': population, 'algorithm': ag_core.axis_algorithm(gate_def, axis)}
    _set_algorithm(gate_def, axis, ag_core.ALGORITHM_REPLICATE)


def recommend_for_types(gate_def: dict, gate_defs: list[dict], channel_map: dict, types: dict,
                        table: ExpressionTable) -> tuple[dict, dict]:
    """(copy of *gate_def* with the algorithms chosen from the expected
    expression, {axis: reason}). Manual thresholds are kept."""
    if not is_threshold_gate(gate_def):
        return gate_def, {}
    out, reason = _copy(gate_def), {}
    gp = out['gate_param']
    line = parent_line(gate_def, gate_defs, types)
    others = other_lymphocytes(gate_def, gate_defs, types, line)
    regions = ag_core.population_regions(gate_def)
    two = gate_def['gate_type'] == '2dsep'
    viability = stained_channels(channel_map).get(VIABILITY)
    for axis in ag_core.threshold_axes(gate_def):
        if gp.get(f'fixed_threshold_{axis}') is not None:
            reason[axis] = 'manual threshold kept'
            continue
        above = [p for p, r in regions.items()
                 if (ag_core.region_sign(r, axis) == '+' if two else r == ag_core.REGION_ABOVE)]
        daughters = [types[k] for k in (ag_core.population_key(gate_def['gate_name'], p)
                                        for p in above) if k in types]
        channel = ag_core.axis_channel(gate_def, axis)
        chosen = choose_threshold(str(channel_map.get(channel) or channel), line, daughters, table,
                                  others)
        s = _suffix(gate_def, axis)
        three = chosen['algorithm'] == 'mixture' and chosen['components'] > 2
        _set(gp, f'mixture_components{s}', chosen['components'] if three else None)
        _set(gp, f'mixture_cut{s}', chosen['cut'] if three else None)
        gp.pop(f'replicate_{axis}', None)
        _set_algorithm(out, axis, chosen['algorithm'])
        own = 'population' not in chosen
        _set(gp, f'expected_{axis}', chosen['algorithm'] if own and channel != viability else None)
        _set(gp, f'borrowed_{axis}', chosen['algorithm'] if chosen.get('population') in others else None)
        if not own:
            threshold_on_population(out, axis, chosen['population'])
        reason[axis] = chosen['reason']
    _finish_axes(out)
    return out, reason


def algorithms_for_positives(gate_def: dict, gate_defs: list[dict], channel_map: dict, types: dict,
                             table: ExpressionTable) -> dict:
    """{axis: (algorithm, reason, parameters)} for the axes set to tail on
    a marker that most of the parent is expected to carry: tail would take
    the positive cells for the negatives. *parameters* are gate_param entries
    without the axis suffix, with 'replicate' for a population above."""
    if not is_threshold_gate(gate_def):
        return {}
    known = [t for _key, t in parent_line(gate_def, gate_defs, types) if t]
    gp, advice, out = gate_def.get('gate_param') or {}, None, {}
    for axis in ag_core.threshold_axes(gate_def):
        if ag_core.axis_algorithm(gate_def, axis) != 'tail' or gp.get(f'within_{axis}'):
            continue
        channel = ag_core.axis_channel(gate_def, axis)
        antigen = str(channel_map.get(channel) or channel)
        nearest = next((e for t in known if (e := table.entry(t, antigen)) is not None), None)
        if nearest is None or not nearest['percent'] > MAJORITY:
            continue
        if advice is None:
            advice = recommend_for_types(gate_def, gate_defs, channel_map, types, table)
        chosen, reason = advice
        s = _suffix(gate_def, axis)
        given = {'mixture_components': f'mixture_components{s}', 'mixture_cut': f'mixture_cut{s}',
                 'replicate': f'replicate_{axis}'}
        if not s:
            given['expected'] = f'expected_{axis}'
        out[axis] = (ag_core.axis_algorithm(chosen, axis), reason[axis],
                     {key: chosen['gate_param'][name] for key, name in given.items()
                      if chosen['gate_param'].get(name) is not None})
    return out


# A brighter or dimmer cell type counts as a level of its own from this many
# levels on; cell types with more than MIXED percent of either kind say
# nothing about the levels.
LEVEL_GAP, MIXED = 2.0, 30.0


def expected_levels(cell_type: str | None, antigen: str, table: ExpressionTable, db) -> int:
    """Number of brightness levels of a marker among the cell types that a
    population divides into: CD56 has three on leukocytes (negative, CD56dim
    and CD56bright NK) and two on T cells. *cell_type* None counts as all
    leukocytes. A population that carries the marker itself has lost most, but
    not all, of its negative cells, so the population above it counts. 2 when
    the table does not say."""
    if cell_type not in db:
        cell_type = 'Leukocyte'
    if cell_type not in db:
        return 2
    own = table.entry(cell_type, antigen)
    while own is not None and own['percent'] > MAJORITY and db[cell_type]['gate_parent']:
        cell_type = db[cell_type]['gate_parent']
        # Some steps of the hierarchy are no cell types of the table.
        while cell_type not in table and db[cell_type]['gate_parent']:
            cell_type = db[cell_type]['gate_parent']
        own = table.entry(cell_type, antigen)
    parents = {row['gate_parent'] for row in db.values()}
    levels = []
    for leaf in db:
        entry = None if leaf in parents or cell_type not in db.line(leaf) \
            else table.entry(leaf, antigen)
        if entry is not None and (entry['percent'] <= MIXED or entry['percent'] >= 100 - MIXED) \
                and entry['level'] == entry['level']:
            levels.append(entry['level'])
    levels.sort()
    return max(2, 1 + sum(b - a >= LEVEL_GAP for a, b in zip(levels, levels[1:])))


def threshold_from_steadier(gate_def: dict, reason: dict, gate_defs: list[dict], channel_map: dict,
                            types: dict, table: ExpressionTable) -> tuple[dict, dict]:
    """Rule 5 of the module notes for a gate on one marker: (definition,
    reason)."""
    def single(g):
        gp = g.get('gate_param') or {}
        return g.get('gate_type') == '1dsep' and int(gp.get('mixture_components', 2)) <= 2 \
            and not gp.get('within_x')

    if not single(gate_def) or not (gate_def.get('gate_param') or {}).get('expected_x'):
        return gate_def, reason
    line = parent_line(gate_def, gate_defs, types)
    if not line or line[0][1] not in STEADIER:
        return gate_def, reason
    wanted = [k for k, t in types.items() if t == STEADIER[line[0][1]]]
    sources = independent_populations(wanted, gate_def, gate_defs) + [k for k, t in line[1:] if t]
    if not sources:
        return gate_def, reason
    source = sources[0]
    by_name = ag_core.gates_by_name(gate_defs)
    same = next((g for g in gate_defs
                 if g['gate_name'] != gate_def['gate_name'] and single(g)
                 and g.get('gate_marker_x') == gate_def.get('gate_marker_x')
                 and ag_core.population_key(g.get('parent_gate') or '',
                                            g.get('parent_popul') or '') == source
                 and independent_populations([ag_core.population_key(g['gate_name'], '')],
                                             gate_def, gate_defs)), None)
    out = _copy(gate_def)
    if same is not None:
        out['algorithm'] = ag_core.ALGORITHM_REPLICATE
        out['gate_param']['replicate_x'] = {'gate': same['gate_name']}
        out['gate_param'].pop('expected_x', None)
    else:
        gate, population = ag_core.split_population_key(source, by_name)
        there, _why = recommend_for_types({**gate_def, 'parent_gate': gate,
                                           'parent_popul': population},
                                          gate_defs, channel_map, types, table)
        if there['algorithm'] != ag_core.ALGORITHM_REPLICATE:
            threshold_on_population(there, 'x', source)
        out['algorithm'], out['gate_param'] = there['algorithm'], there['gate_param']
    return out, {**reason, 'x': f"{line[0][1]} vary between donors; threshold of the {types[source]}"}


def recommend_algorithm(gate_def: dict, gate_defs: list[dict], channel_map: dict,
                        cell_types: dict | None = None, table: ExpressionTable | None = None,
                        species: str = HUMAN) -> tuple[dict, dict]:
    """(copy of *gate_def* with the algorithms chosen from the expected
    expression, {axis: reason}) for a gate of a model. *cell_types*:
    {'gate/pop': cell type} where the names do not say it."""
    table = marker_expression(species) if table is None else table
    others = [g for g in gate_defs if g['gate_name'] != gate_def['gate_name']]
    types = population_cell_types(others + [gate_def], cell_types, table, species)
    out, reason = recommend_for_types(gate_def, gate_defs, channel_map, types, table)
    out, reason = threshold_from_steadier(out, reason, gate_defs, channel_map, types, table)
    out, reason = naive_threshold(out, reason, gate_defs, channel_map, types, table)
    return apply_origin_rules(out, origin_channels(stained_channels(channel_map)), reason)


# ---------------------------------------------------------------------------
# Rules for single markers
# ---------------------------------------------------------------------------

def _carries(gate_def: dict, axis: str, marker: str, channel_map: dict) -> bool:
    channel = ag_core.axis_channel(gate_def, axis)
    return plain_marker(marker) in {plain_marker(m) for m in
                                    carried_markers(channel_map.get(channel) or channel)}


def apply_marker_rules(gate_def: dict, line: list, channel_map: dict, reason: dict | None = None,
                       species: str = HUMAN, types: dict | None = None) -> tuple[dict, dict]:
    """(definition, reasons) with the first of MARKER_RULES that fits each
    axis. *types*: {'gate/pop': cell type} of the model's populations."""
    reason = dict(reason or {})
    if not is_threshold_gate(gate_def):
        return gate_def, reason
    cell_type = next((t for _key, t in line if t), None)
    out = _copy(gate_def)
    gp = out['gate_param']
    two = gate_def['gate_type'] == '2dsep'
    stained = stained_channels(channel_map)
    for axis in ag_core.threshold_axes(gate_def):
        for rule in MARKER_RULES:
            if cell_type not in rule['on'] or rule.get('species', species) != species \
                    or not _carries(gate_def, axis, rule['marker'], channel_map):
                continue
            other = 'y' if axis == 'x' else 'x'
            if 'beside' in rule and not (two and _carries(gate_def, other, rule['beside'],
                                                          channel_map)):
                continue
            beside = None
            if 'within' in rule:
                beside = next((m for m in rule['within']
                               if two and _carries(gate_def, other, m, channel_map)), None)
                if beside is None:
                    continue
            s = _suffix(gate_def, axis)
            gp.pop(f'replicate_{axis}', None)
            gp.pop(f'expected_{axis}', None)
            gp.pop(f'borrowed_{axis}', None)
            _set(gp, f'bright_group_{axis}', rule['algorithm'] if rule.get('bright') else None)
            _set(gp, f'mixture_components{s}', rule.get('components'))
            _set(gp, f'mixture_cut{s}', rule.get('cut'))
            if beside is not None:
                gp[f'within_{axis}'] = rule['within'][beside]
                if axis == 'y' and beside in rule.get('outline', {}):
                    gp['outline'] = rule['outline'][beside]
            if not two:
                _set(gp, 'negatives_may_lack', rule.get('negatives_may_lack'))
                lower = next((stained[plain_marker(m)] for m in rule.get('lower_on', ())
                              if plain_marker(m) in stained), None)
                if lower is not None:
                    out['gate_marker_y'] = lower
                    gp['lower_on_positive'] = True
            _set_algorithm(out, axis, rule['algorithm'])
            # A part of a gate that leads to a cell type also has its type.
            sources = [k for k, t in [*line, *(types or {}).items()]
                       if t and t == rule.get('source')]
            source = next((k for k in sources if plain_name(k.rsplit('/', 1)[-1])
                           == plain_name(rule['source'])), next(iter(sources), None))
            if source is not None:
                threshold_on_population(out, axis, source)
            reason[axis] = f"rule for {rule['marker']} on {cell_type}"
            break
    _finish_axes(out)
    return out, reason


def t_cell_lineage(gate_def: dict, gate_defs: list[dict], types: dict) -> str | None:
    """'CD4' or 'CD8' for a threshold gate below one of these T cells."""
    if not is_threshold_gate(gate_def):
        return None
    above = {re.sub(' Tconv$', '', t) for _k, t in parent_line(gate_def, gate_defs, types) if t}
    found = above & {'CD4', 'CD8'}
    return found.pop() if len(found) == 1 else None


def _share_naive_tail(gate_def: dict) -> None:
    """Keep the thresholds taken from naive T cells (naive_threshold) the same
    for all subsets, in place: a tail fraction of the gate's own
    (TAIL_FRACTIONS) goes to the source's 'otherwise' ('tail'), for samples
    with too few naive cells."""
    gp = gate_def['gate_param']
    for axis in ag_core.threshold_axes(gate_def):
        src = gp.get(f'replicate_{axis}')
        s = _suffix(gate_def, axis)
        own = ag_core.own_tail_fraction(gp, s)
        if own is not None and isinstance(src, dict) and src.get('otherwise'):
            src['otherwise']['tail'] = own
            ag_core.set_own_tail_fraction(gp, s, None)


def naive_threshold(gate_def: dict, reason: dict, gate_defs: list[dict], channel_map: dict,
                    types: dict, table: ExpressionTable) -> tuple[dict, dict]:
    """(definition, reasons) in which the thresholds of activation markers on
    CD4 or CD8 T cells are the robust tail of the naive cells of that lineage
    (ag_core.threshold_robust_tail), the same for all its subsets, regulatory T
    cells included. Naive cells are largely negative for these markers, so
    their tail is steadier than a threshold calculated on activated cells, and
    the subsets can be compared.

    Left as they are: thresholds set by hand, with a rule for the marker or on
    one side of the gate's other marker; the markers of the gate of the naive
    cells; the brighter part of positive cells; and markers that naive cells
    carry (ON_NAIVE, or more than MAJORITY percent of them by the table).

    When the gates are trained, the threshold of the other lineage's naive
    cells ('beside') is used where it is clearly lower: naive CD8 T cells of
    mice carry CD103. The threshold leaves at least NAIVE_ABOVE of the naive
    cells above it ('at_least_above'): where their background is wide, the tail
    can lie above all T cells. Where naive cells are too few, 'otherwise' holds
    how the threshold is calculated without them (ag_core.without_naive_cells)."""
    lineage = t_cell_lineage(gate_def, gate_defs, types)
    gp = gate_def.get('gate_param') or {}
    if lineage is None or gate_def.get('algorithm') == ag_core.ALGORITHM_IMPORTED \
            or gp.get('slope_negatives') == 'split' or gp.get('outline') or gp.get('clean_up'):
        return gate_def, reason
    naive = {line: next(iter(independent_populations([k for k, t in types.items() if t in names],
                                                     gate_def, gate_defs)), None)
             for line, names in NAIVE.items()}
    own = naive.pop(lineage)
    beside = next(iter(naive.values()))
    if own is None:
        return gate_def, reason
    by_name = ag_core.gates_by_name(gate_defs)
    source = by_name[ag_core.split_population_key(own, by_name)[0]]
    taken = {source.get('gate_marker_x'), source.get('gate_marker_y'),
             *origin_channels(stained_channels(channel_map))}
    line = [types[own]] + [t for _k, t in parent_line(source, gate_defs, types) if t]
    carried = {plain_marker(m) for m in ON_NAIVE}
    out, reason = _copy(gate_def), dict(reason)
    gp = out['gate_param']
    for axis in ag_core.threshold_axes(gate_def):
        channel = ag_core.axis_channel(gate_def, axis)
        antigen = str(channel_map.get(channel) or channel)
        s = _suffix(gate_def, axis)
        cut = gp.get(f'mixture_cut{s}')
        old = gp.get(f'replicate_{axis}')
        if channel in taken or carried & {plain_marker(m) for m in carried_markers(antigen)} \
                or gp.get(f'fixed_threshold_{axis}') is not None or gp.get(f'fixed_curve_{axis}') \
                or gp.get(f'within_{axis}') or gp.get(f'bright_group_{axis}') \
                or cut in ('upper', ag_core.MIXTURE_CUT_NAIVE) \
                or str(reason.get(axis, '')).startswith('rule for ') \
                or (isinstance(old, dict) and old.get('otherwise')):
            continue
        entry = next((e for t in line if (e := table.entry(t, antigen)) is not None), None)
        if entry is not None and entry['percent'] > MAJORITY:
            continue
        otherwise = {'algorithm': ag_core.axis_algorithm(gate_def, axis), 'replicate': old,
                     'expected': gp.pop(f'expected_{axis}', None),
                     'borrowed': gp.pop(f'borrowed_{axis}', None),
                     'components': gp.pop(f'mixture_components{s}', None),
                     'cut': gp.pop(f'mixture_cut{s}', None)}
        gp[f'replicate_{axis}'] = {
            'population': own, 'algorithm': 'robust_tail',
            'at_least_above': NAIVE_ABOVE,
            **({'beside': {'population': beside}} if beside else {}),
            'otherwise': {k: v for k, v in otherwise.items() if v is not None}}
        _set_algorithm(out, axis, ag_core.ALGORITHM_REPLICATE)
        if s:
            gp[ag_core.boundary_shape_key(gate_def, axis)] = ag_core.BOUNDARY_STRAIGHT
        reason[axis] = f"robust tail of the naive {lineage} T cells, the same for all {lineage} T cells"
    _share_naive_tail(out)
    _finish_axes(out)
    return out, reason


def pass_down_thresholds(gate_defs: list[dict], types: dict, channel_map: dict,
                         reason: dict | None = None) -> tuple[list, dict]:
    """(definitions, reasons) in which the gates of a lineage, CD4 or CD8 T
    cells, copy the thresholds of its gate between naive and memory cells
    (rules with 'pass_down') for the same channels, unless that gate depends
    on them. *reason*: {gate: {axis: reason}}."""
    reason = dict(reason or {})

    lineage = [t_cell_lineage(g, gate_defs, types) for g in gate_defs]
    sources = {}
    for g, line in zip(gate_defs, lineage):
        if line and ag_core.has_naive_cut(g):
            sources.setdefault(line, g)
    out = []
    for g, line in zip(gate_defs, lineage):
        source = sources.get(line)
        if source is None or g['gate_name'] == source['gate_name'] or not independent_populations(
                [ag_core.population_key(source['gate_name'], '')], g, gate_defs):
            out.append(g)
            continue
        given = {ag_core.axis_channel(source, a) for a in ag_core.threshold_axes(source)}
        g, why = _copy(g), dict(reason.get(g['gate_name'], {}))
        gp = g['gate_param']
        for axis in ag_core.threshold_axes(g):
            channel = ag_core.axis_channel(g, axis)
            if channel not in given or gp.get(f'fixed_threshold_{axis}') is not None:
                continue
            s = _suffix(g, axis)
            for key in (f'expected_{axis}', f'borrowed_{axis}', f'bright_group_{axis}',
                        f'within_{axis}', f'mixture_components{s}', f'mixture_cut{s}'):
                gp.pop(key, None)
            gp[f'replicate_{axis}'] = {'gate': source['gate_name']}
            _set_algorithm(g, axis, ag_core.ALGORITHM_REPLICATE)
            why[axis] = f"{channel_map.get(channel) or channel} threshold of the {line} T cells"
        _finish_axes(g)
        if why:
            reason[g['gate_name']] = why
        out.append(g)
    return out, reason


def clean_up_gate(gate_def: dict, types: dict, channel_map: dict) -> dict:
    """*gate_def* as a second, lower cut on lineage markers that rare cell
    types lack: the robust tail at CLEAN_UP_TAIL of cells known to lack the
    marker (CLEAN_UP_REFERENCE) where the model has them, else of the
    parent."""
    out = _copy(gate_def)
    out['algorithm'] = 'robust_tail'
    out['gate_param'] = {'tail_fraction': CLEAN_UP_TAIL, 'clean_up': True}
    for axis in ag_core.threshold_axes(gate_def):
        out['gate_param'][ag_core.boundary_shape_key(gate_def, axis)] = ag_core.BOUNDARY_STRAIGHT
        _set_algorithm(out, axis, 'robust_tail')
        channel = ag_core.axis_channel(gate_def, axis)
        marker = plain_marker(channel_map.get(channel) or channel)
        lacking = [t for m, t in CLEAN_UP_REFERENCE.items() if plain_marker(m) == marker]
        source = next((k for k, t in types.items() if t in lacking), None)
        if source is not None:
            threshold_on_population(out, axis, source)
    return out


def apply_tail_fractions(gate_def: dict, planned: dict, species: str = HUMAN) -> dict:
    """*gate_def* with the tail fraction that the populations it selects ask
    for (TAIL_FRACTIONS); *planned*: {'gate/pop': cell type}."""
    if not is_threshold_gate(gate_def):
        return gate_def
    selected = {planned.get(ag_core.population_key(gate_def['gate_name'], p))
                for p in ag_core.population_regions(gate_def)}
    fractions = [f for t, f in TAIL_FRACTIONS[species].items() if t in selected]
    if not fractions:
        return gate_def
    out = _copy(gate_def)
    out['gate_param']['tail_fraction'] = max(fractions)
    _share_naive_tail(out)
    return out


# ---------------------------------------------------------------------------
# Sloped boundaries
# ---------------------------------------------------------------------------

def _pair(gate_def: dict, axis: str, channel_map: dict) -> tuple | None:
    """Plain names of the marker on *axis* and of the other plot marker."""
    channels = (ag_core.axis_channel(gate_def, axis), ag_core.condition_channel(gate_def, axis))
    if not all(channels):
        return None
    return tuple(plain_marker(channel_map.get(ch) or ch) for ch in channels)


def find_split_rule(gate_def: dict, cell_type: str | None, channel_map: dict) -> dict | None:
    """The first of SPLIT_RULES for this gate, with the axis it is for."""
    if not is_threshold_gate(gate_def):
        return None
    for axis in ag_core.threshold_axes(gate_def):
        pair = _pair(gate_def, axis, channel_map)
        for marker, against, on, algorithm, other, alone, level in SPLIT_RULES:
            if pair == (plain_marker(marker), plain_marker(against)) and on in (None, cell_type):
                return {'axis': axis, 'algorithm': algorithm, 'other': other, 'alone': alone,
                        'level': level}
    return None


def give_split_boundary(gate_def: dict, rule: dict) -> dict:
    out = _copy(gate_def)
    gp = out['gate_param']
    for axis in ag_core.threshold_axes(gate_def):
        own = axis == rule['axis']
        if gate_def['gate_type'] == '2dsep' and not gp.get(f'algorithm_{axis}'):
            _set(gp, f'algorithm_{axis}', rule['algorithm'] if own else rule['other'])
        gp.setdefault(ag_core.boundary_shape_key(gate_def, axis),
                      ag_core.BOUNDARY_SLOPED if own else ag_core.BOUNDARY_STRAIGHT)
    gp.setdefault('slope_negatives', ag_core.SLOPE_NEGATIVES_SPLIT)
    if rule['level']:
        gp.setdefault('slope_level', True)
    return out


def is_scatter(channel) -> bool:
    return bool(re.match(r'(FSC|SSC)', str(channel), re.IGNORECASE))


def give_slopes(gate_def: dict, channel_map: dict) -> dict:
    """Sloped thresholds that follow the negatives along the other marker
    (slope_negatives 'auto') for a gate on two markers, but for
    STRAIGHT_PAIRS and thresholds calculated within one side. Both
    thresholds of GAP_PAIRS follow the gap (slope_negatives 'gap')."""
    out = _copy(gate_def)
    gp = out['gate_param']
    if gate_def.get('gate_type') == '2dsep' and gp.get('slope_negatives') is None \
            and set(_pair(gate_def, 'x', channel_map) or ()) in \
            [{plain_marker(m) for m in pair} for pair in GAP_PAIRS]:
        for axis in 'xy':
            gp.setdefault(ag_core.boundary_shape_key(gate_def, axis), ag_core.BOUNDARY_SLOPED)
        gp['slope_negatives'] = ag_core.SLOPE_NEGATIVES_GAP
        return out
    straight = {(plain_marker(a), plain_marker(b)) for a, b in STRAIGHT_PAIRS}
    given = False
    for axis in ag_core.threshold_axes(gate_def):
        key = ag_core.boundary_shape_key(gate_def, axis)
        pair = _pair(gate_def, axis, channel_map)
        if pair is None or pair in straight or gp.get(key) is not None or gp.get(f'within_{axis}') \
                or any(is_scatter(gate_def.get(f'gate_marker_{a}')) for a in 'xy'):
            continue
        gp[key] = ag_core.BOUNDARY_SLOPED
        given = True
    if given:
        gp.setdefault('slope_negatives', ag_core.SLOPE_NEGATIVES_AUTO)
    return out


def slope_along_scatter(gate_def: dict, side_scatter: str | None) -> dict:
    """A gate on one marker with a threshold that rises with side scatter:
    granular cells are brighter with a viability dye, but alive."""
    if not side_scatter or gate_def.get('gate_type') != '1dsep' or gate_def.get('gate_marker_y') \
            or (gate_def.get('gate_param') or {}).get('boundary_shape') is not None:
        return gate_def
    out = _copy(gate_def)
    out['gate_marker_y'] = side_scatter
    out['gate_param'].update(boundary_shape=ag_core.BOUNDARY_SLOPED,
                             slope_negatives=ag_core.SLOPE_NEGATIVES_MAIN)
    return out


# ---------------------------------------------------------------------------
# Markers of a cell's origin
# ---------------------------------------------------------------------------

def origin_channels(stained: dict) -> dict:
    """{origin marker: channel} of a panel. CD45.2 without CD45 and CD45.1 is
    the marker of all leukocytes, not a genotype."""
    out = {m: stained[plain_marker(m)] for m in ORIGIN_MARKERS if plain_marker(m) in stained}
    if 'CD45' not in stained and 'CD451' not in stained:
        out.pop('CD45.2', None)
    return out


def apply_origin_rules(gate_def: dict, origin: dict, reason: dict | None = None
                       ) -> tuple[dict, dict]:
    """(definition, reasons) with a straight mixture threshold for the
    markers of ORIGIN_MARKERS."""
    reason = dict(reason or {})
    if not origin or not is_threshold_gate(gate_def):
        return gate_def, reason
    out = _copy(gate_def)
    gp = out['gate_param']
    for axis in ag_core.threshold_axes(gate_def):
        channel = ag_core.axis_channel(gate_def, axis)
        marker = next((m for m, ch in origin.items() if ch == channel), None)
        if marker is None or gp.get(f'fixed_threshold_{axis}') is not None:
            continue
        rule, s = ORIGIN_MARKERS[marker], _suffix(gate_def, axis)
        for key in ('replicate', 'within', 'expected'):
            gp.pop(f'{key}_{axis}', None)
        gp[f'mixture_components{s}'] = rule['components']
        gp[f'mixture_cut{s}'] = rule['cut']
        gp[ag_core.boundary_shape_key(gate_def, axis)] = ag_core.BOUNDARY_STRAIGHT
        _set_algorithm(out, axis, rule['algorithm'])
        reason[axis] = f"rule for {marker}"
    _finish_axes(out)
    return out, reason


def replicate_origin_gates(gate_defs: list[dict], origin: dict) -> list[dict]:
    """*gate_defs* in which a gate on origin markers alone copies the gate on
    the same markers that lies highest above it. Its threshold does not
    depend on the cell type, so rare cell types need none of their own."""
    if not origin:
        return gate_defs
    by_name = ag_core.gates_by_name(gate_defs)
    channels = {n: tuple(c for c in (g.get('gate_marker_x'), g.get('gate_marker_y')) if c)
                for n, g in by_name.items()}
    ours = [n for n, g in by_name.items()
            if is_threshold_gate(g) and all(c in origin.values() for c in channels[n])]

    def on(g):
        return ag_core.population_key(g.get('parent_gate') or '', g.get('parent_popul') or '')

    out = []
    for g in gate_defs:
        name = g['gate_name']
        above = [k for k, _t in parent_line(g, gate_defs, {})][1:]
        same = [n for n in ours if name in ours and n != name and channels[n] == channels[name]
                and set(g['populations']) <= set(by_name[n]['populations'])
                and on(by_name[n]) in above]
        if same:
            highest = max(same, key=lambda n: above.index(on(by_name[n])))
            out.append({'gate_name': name, 'gate_number': g.get('gate_number'),
                        'gate_type': 'replicate', 'origin_gate': highest,
                        'parent_gate': g.get('parent_gate'), 'parent_popul': g.get('parent_popul')})
        else:
            out.append(g)
    return out
