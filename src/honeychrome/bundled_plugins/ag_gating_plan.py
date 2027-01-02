"""
Automated Gating: gates from marker names, without drawn gates.

Lay summary
-----------
Knowing which markers are stained is enough to write down a gating
hierarchy: T cells are CD3+ CD19-, CD4 T cells are the CD4+ CD8- of them, and
so on. This module makes that hierarchy from the cell types a user picks, or
from the population names of a FlowJo workspace, and turns it into gate
definitions that are then trained on the experiment's own events.

The plan
--------
A plan is a list of rows, parents before children, that can be edited before
the gates are built:

path          names from the top of the hierarchy, joined by ' > '
population    the last of them
gate_markers  what defines the population within its parent: marker signs
              joined by ';' ('+', '-', 'hi', 'dim'), 'not X' (the rest of the
              parent after its population X), 'any A+;B+' (positive for one of
              two markers or both), 'clean A-;B-' (a second, lower cut on
              lineage markers that the population lacks), 'scatter:cells',
              'scatter:singlets' or 'scatter:lymphocytes', 'same' (as the
              population above); None when not known
cell_type     cell type of the database, for the expected expression
note          what was assumed, or why a row cannot be gated

From plan to gates
------------------
Signs that a population above already guarantees are left out. Siblings on
the same markers share a gate: one marker gives a one-marker gate, two a
quadrant gate; more than two are gated two at a time. 'hi' is the brighter
part of the positive cells (a 3-component mixture cut between its upper two
components) and 'dim' the rest. How each threshold is calculated comes from
the expected expression (ag_expression). A population that cannot be gated is
skipped; cell types below it are gated from the nearest population above, as
their definition does not depend on it, while populations named by markers
alone ('CD25+') are skipped with it.
"""

from __future__ import annotations

import re

import ag_core
import ag_expression as expression
import ag_landmarks
from ag_cell_types import (HUMAN, MARKER_SYNONYMS, MOUSE, VIABILITY, GatingDatabase,
                           gating_database, offered_in, plain_marker, plain_name,
                           split_label, stained_channels)

SEP = ' > '
SAME = 'same'
SAMPLE_DEFAULT, WHOLE_BLOOD = 'default', ag_landmarks.WHOLE_BLOOD
SAMPLES = (SAMPLE_DEFAULT, WHOLE_BLOOD)
# Populations that clean the data up, before any cell type.
CLEAN_UP = ('Cells', 'Single cells', 'Viable cells', 'Leukocyte')
SIGNS = {'+': r'\+{1,3}|pos(itive)?', 'hi': 'hi(gh)?|bri(ght)?', 'dim': 'dim|int(ermediate)?',
         '-': '-|\u2212|neg(ative)?|lo(w)?'}
_SIGN = re.compile(r'^(.+?)(\+|-|hi|dim)$')
_SCATTER_AREA = {'x': re.compile('^FSC.*A$'), 'y': re.compile('^SSC.*A$')}


# Cell types gated on a marker that may share its fluorophore with one of NK
# cells, such as CD123 with T-bet, and the population that is gated first in
# that case. Their marker alone cannot tell them from NK cells, so they do not
# move the gates above them (see is_stand_in).
STACKED_PARENTS = {'Basophil': 'Neither NK nor ILC'}


class PlanError(ValueError):
    """A plan or population that cannot be made, with a message for the user."""


def row(names, gate_markers=None, cell_type=None, note='') -> dict:
    return {'path': SEP.join(names), 'population': names[-1], 'gate_markers': gate_markers,
            'cell_type': cell_type, 'note': note}


def path_names(path: str) -> list[str]:
    return path.split(SEP)


def parent_path(path: str) -> str:
    return path.rpartition(SEP)[0]


# ---------------------------------------------------------------------------
# Marker signs
# ---------------------------------------------------------------------------

def parse_signs(text: str) -> list[tuple[str, str]]:
    """List of (marker, sign) of 'CD3+;CD19-'."""
    out = []
    for part in text.split(';'):
        m = _SIGN.match(part.strip())
        if not m:
            raise PlanError(f"'{text}' is not a list of markers with +, -, hi or dim.")
        out.append(m.groups())
    return out


def join_signs(signs) -> str:
    return ';'.join(m + s for m, s in signs)


def sign_relation(marker: str, sign: str, known: dict) -> str:
    """Whether a sign is 'new', 'implied' by the *known* signs ({plain
    marker: sign}) or 'contradicts' them."""
    before = known.get(plain_marker(marker))
    if before is None:
        return 'new'
    if before == sign or (sign == '+' and before != '-'):
        return 'implied'
    return 'new' if before == '+' and sign != '-' else 'contradicts'


def _is(definition: str, *kinds) -> bool:
    return definition.startswith(kinds)


def usable_definition(cell_type: str, db: GatingDatabase, stained: dict, known: dict | None = None,
                      above=()) -> str | None:
    """The first gating definition of *cell_type* whose markers are stained
    and do not contradict the populations above, or None."""
    known = known or {}
    for option in db[cell_type]['gate_markers'].split('|'):
        if _is(option, 'scatter:'):
            return option
        if _is(option, 'clean '):
            signs = [s for s in parse_signs(option[6:]) if plain_marker(s[0]) in stained]
            if signs:
                return 'clean ' + join_signs(signs)
            continue
        if _is(option, 'not '):
            other = option[4:]
            source = db[other]['gate_parent']
            # Without the markers of a gate that only leaves cells out, such as
            # granulocytes, its parent takes its place.
            skipped = '+' not in db[source]['gate_markers'] \
                and not _is(db[source]['gate_markers'], 'not ') \
                and usable_definition(source, db, stained) is None
            if db[source]['gate_optional'] and source not in above and not skipped:
                continue
            if usable_definition(other, db, stained, known, above) is not None:
                return option
            continue
        # With both alleles stained, leukocytes carry one or the other.
        if option == 'CD45.2+' and 'CD451' in stained:
            if 'CD452' in stained:
                return 'any CD45.1+;CD45.2+'
            continue
        signs = parse_signs(option)
        if any(plain_marker(m) not in stained or sign_relation(m, s, known) == 'contradicts'
               for m, s in signs):
            continue
        # Alpha-beta T cells do not carry the gamma-delta receptor.
        if '+' in (known.get('TCRAB'), known.get('TCRBETA')) and ('TCRgd', '+') in signs:
            continue
        return option
    return None


def extend_signs(known: dict, definition: str | None) -> dict:
    """*known* with the signs of *definition*."""
    if definition is None or _is(definition, 'scatter:', 'not ', 'any '):
        return known
    return {**known, **{plain_marker(m): s for m, s in
                        parse_signs(definition.removeprefix('clean '))}}


def is_stand_in(cell_type: str | None, signs, known: dict, db: GatingDatabase) -> bool:
    """Whether a gate tells a cell type only by the missing marker of another
    type, as CD8 T cells gated as the CD4- T cells: all *signs* that it adds
    are negative, although the first definition of the type has a positive
    marker of its own. Backgating uses such a population with care (see
    ag_backgating)."""
    if cell_type not in db or not all(s == '-' for _m, s in signs):
        return False
    first = (db[cell_type]['gate_markers'] or '').split('|')[0]
    if not first or _is(first, 'scatter:', 'not ', 'any ', 'clean ', SAME):
        return False
    return any(s != '-' and known.get(plain_marker(m), '-') == '-' for m, s in parse_signs(first))


def is_part_of_type(path: str, n_markers: int, plan) -> bool:
    """Whether the population at *path* of *plan*, defined by *n_markers*
    markers, is only a part of the cell type above it, as the PD-1+ cells
    among central memory T cells: it has no cell type of its own and none
    below it, and one marker defines it or the nearest cell type above it is
    not divided into other cell types. Such cells lie wherever the cell type
    does, so backgating does not place the gates above by them."""
    typed = [r['path'] for r in plan if r['cell_type']]

    def below(p):
        return any(t.startswith(p + SEP) for t in typed)
    if path in typed or below(path):
        return False
    above = [t for t in typed if path.startswith(t + SEP)]
    return n_markers == 1 or bool(above) and not below(max(above, key=len))


# ---------------------------------------------------------------------------
# Plans from cell types
# ---------------------------------------------------------------------------

def shares_channel_with_nk_marker(cell_type: str, db: GatingDatabase, stained: dict) -> bool:
    """Whether a positive marker of *cell_type* is on the channel of a marker
    that most NK cells are expected to carry."""
    definition = usable_definition(cell_type, db, stained)
    if definition is None or _is(definition, 'scatter:', 'not ', 'any ', 'clean '):
        return False
    channels = {stained[plain_marker(m)]: plain_marker(m) for m, s in parse_signs(definition)
                if s != '-'}
    table = expression.marker_expression(db.species)
    for marker, channel in stained.items():
        if channels.get(channel, marker) != marker:
            entry = table.entry('NK', marker)
            if entry is not None and entry['percent'] > expression.MAJORITY:
                return True
    return False


def gating_line(cell_type: str, db: GatingDatabase, stained: dict) -> list[str]:
    """*cell_type* with the cell types it is gated from, topmost first
    (see STACKED_PARENTS)."""
    first = STACKED_PARENTS.get(cell_type)
    if first in db and shares_channel_with_nk_marker(cell_type, db, stained) \
            and resolve_line(first, db, stained) is not None:
        return [*db.line(first), cell_type]
    return db.line(cell_type)


def resolve_line(cell_type: str, db: GatingDatabase, stained: dict) -> dict | None:
    """{population: definition} from the top of the hierarchy down to
    *cell_type*, or None when the panel cannot gate it."""
    known: dict = {}
    out: dict = {}
    for t in gating_line(cell_type, db, stained):
        definition = usable_definition(t, db, stained, known, out)
        if definition is None:
            if t != cell_type and db[t]['gate_optional']:
                continue
            return None
        out[t] = definition
        known = extend_signs(known, definition)
    return out


def gateable_populations(channel_map: dict, species: str = HUMAN, tissues=None) -> list[dict]:
    """List of {'cell_type', 'parent', 'gate_markers'}: the cell types that a
    panel can gate. Types that live in one tissue only are listed for
    samples of that tissue (*tissues*)."""
    db = gating_database(species)
    stained = stained_channels(channel_map)
    out = []
    for cell_type, info in db.items():
        line = resolve_line(cell_type, db, stained)
        if line and offered_in(info['tissue'], tissues):
            names = list(line)
            out.append({'cell_type': cell_type, 'parent': names[-2] if len(names) > 1 else '',
                        'gate_markers': line[cell_type]})
    return out


def plan_populations(populations, channel_map: dict, species: str = HUMAN,
                     origin_gates: bool | None = None) -> list[dict]:
    """Plan for the chosen cell types with the populations they are gated
    from. *origin_gates*: add the gates on CD45.1, CD45.2 and injected CD45
    below every cell type (default: for mouse samples)."""
    db = gating_database(species)
    stained = stained_channels(channel_map)
    types = {p: name_cell_type(p, '', db) for p in populations}
    unknown = [p for p, t in types.items() if t is None]
    if unknown:
        raise PlanError(f"Not in the cell type database: {', '.join(unknown)}.")
    rows = {}
    for cell_type in dict.fromkeys(types.values()):
        line = resolve_line(cell_type, db, stained)
        if line is None:
            wanted = ', from '.join(db[t]['gate_markers'] for t in db.line(cell_type))
            raise PlanError(f"'{cell_type}' cannot be gated with these markers ({wanted}).")
        names = list(line)
        for i, t in enumerate(names):
            rows[SEP.join(names[:i + 1])] = row(names[:i + 1], line[t], t)
    order = {t: i for i, t in enumerate(db)}
    out = sorted(rows.values(), key=lambda r: (r['path'].count(SEP), order[r['cell_type']]))
    if species == MOUSE:
        out = plan_lymphocyte_gate(out, channel_map)
    if origin_gates if origin_gates is not None else species == MOUSE:
        out = plan_origin_gates(out, channel_map, species)
    return out


def plan_lymphocyte_gate(plan: list[dict], channel_map: dict) -> list[dict]:
    """*plan* with the T cells of mouse tissues gated once more on side
    scatter, which leaves large autofluorescent cells out."""
    at = next((i for i, r in enumerate(plan) if r['cell_type'] == 'T cell'), None)
    if at is None or not all(any(p.match(ch) for ch in channel_map) for p in _SCATTER_AREA.values()) \
            or _is(plan[at]['gate_markers'] or SAME, 'scatter:', 'not ', 'any ', SAME):
        return plan
    t_cell = path_names(plan[at]['path'])
    n = len(t_cell)
    by_marker = t_cell[:-1] + [plan[at]['gate_markers'].replace(';', '')]
    out = [dict(r) for r in plan]
    for r in out:
        names = path_names(r['path'])
        if names[:n] == t_cell:
            r['path'] = SEP.join(by_marker + names[n - 1:])
    marker_row = row(by_marker, plan[at]['gate_markers'])
    out[at].update(gate_markers='scatter:lymphocytes',
                   note='on side scatter, without autofluorescent cells')
    return out[:at] + [marker_row] + out[at:]


def origin_populations(origin: dict) -> dict:
    """{population name: definition} on the origin markers of a panel."""
    alleles = [m for m in ('CD45.1', 'CD45.2') if m in origin]
    if len(alleles) == 2:
        signs = ['CD45.1+;CD45.2-', 'CD45.1-;CD45.2+', 'CD45.1+;CD45.2+']
    else:
        signs = [m + s for m in alleles for s in '+-']
    out = {s.replace(';', ' '): s for s in signs}
    if 'ivCD45' in origin:
        out.update({'Injected CD45+': 'ivCD45+', 'Injected CD45-': 'ivCD45-'})
    return out


def plan_origin_gates(plan: list[dict], channel_map: dict, species: str = MOUSE) -> list[dict]:
    """*plan* with the populations of the origin markers (genotype, injected
    CD45) below the last clean-up population and below every cell type."""
    found = origin_populations(expression.origin_channels(stained_channels(channel_map)))
    if not found or not plan:
        return plan
    helpers = gating_database(species).gating_only
    clean = [r for r in plan if r['cell_type'] in CLEAN_UP]
    last = [max(clean, key=lambda r: r['path'].count(SEP))] if clean else []
    own = [r for r in plan if r['cell_type'] and r['cell_type'] not in helpers]
    more = [row(path_names(r['path']) + [name], definition)
            for r in last + own for name, definition in found.items()]
    return plan + more


# ---------------------------------------------------------------------------
# Plans from the names in a hierarchy
# ---------------------------------------------------------------------------

def name_cell_type(name: str, above: str, db: GatingDatabase) -> str | None:
    """Cell type of a population name below the cell type *above* ('' for
    none), or None. 'Tem' below CD8 T cells is a CD8 effector memory cell."""
    # Viable cells stand for leukocytes in the expression table only.
    names: dict[str, str] = {}
    for other, cell_type in [(t, t) for t in db] + [
            a for a in db.aliases if a[1] != 'Leukocyte' or 'CD45' in a[0]]:
        names.setdefault(plain_name(other), cell_type)
    lineages = [t for t in db.line(above) if t in ('CD4', 'CD8', 'B cell', 'NK', 'DC')] if above else []
    lineage = lineages[-1] if lineages else None
    for n in dict.fromkeys((name, re.sub(r'\(.*\)\s*$', '', name).strip())):
        tries = [n] + ([f'{lineage} {n}', f'{n} {lineage}'] if lineage else [])
        # 'Naive T cells' below CD8
        t_cells = re.compile(r' T[ -]?cells?$', re.IGNORECASE)
        if lineage in ('CD4', 'CD8') and re.search(r'[a-z] T[ -]?cells?$', n, re.IGNORECASE):
            tries.append(f"{lineage} {t_cells.sub('', n)}")
        for t in tries:
            if names.get(plain_name(t)) in db:
                return names[plain_name(t)]
    if re.search(r'singlet|single[ -]?cell', name, re.IGNORECASE):
        return 'Single cells'
    if re.search(r'viab|\blive\b|\balive\b', name, re.IGNORECASE) \
            and not re.search(r'\b(low|non|not|dead)\b', name, re.IGNORECASE):
        return 'Viable cells'
    return None


def quadrant_name(name: str) -> str:
    """'ICOS+CD39-' for FlowJo's 'Q2: ICOS (CD278)-A+ , CD39-A-'."""
    m = re.match(r'^Q[0-9]+: *(.+?)([+-]) *, *(.+?)([+-]) *$', name)
    if not m:
        return name

    def marker(text):
        return re.sub(r'\(.*\)', '', re.sub('-[AHW]$', '', text.strip())).strip()
    return f'{marker(m[1])}{m[2]}{marker(m[3])}{m[4]}'


def name_signs(name: str, markers) -> tuple[dict, str]:
    """({marker: sign}, the rest) of a name that starts with marker signs:
    'CD38+ B cells' gives ({'CD38': '+'}, 'B cells')."""
    out: dict = {}
    rest = name
    spelled = [(m, '[-_ .]?'.join(re.sub('[^A-Za-z0-9]', '', m)))
               for m in sorted(markers, key=lambda m: -len(m))]
    # Names that cannot start the text are left out before the slower search.
    while True:
        rest = re.sub('^[ ,;&]+', '', rest)
        letters = re.sub('[^A-Za-z0-9]', '', rest).lower()
        for marker, pattern in spelled:
            if not letters.startswith(re.sub('[^A-Za-z0-9]', '', marker).lower()):
                continue
            hit = next(((s, m) for s, text in SIGNS.items() for m in [re.match(
                f'{pattern} ?({text})(?![A-Za-z])|{pattern} ?({text})(?=CD|HLA|CC?R|CX|Ig|TCR)',
                rest, re.IGNORECASE)] if m), None)
            if hit:
                out[marker] = hit[0]
                rest = rest[hit[1].end():]
                break
        else:
            return out, rest.strip()


def signs_cell_type(known: dict, base: dict, above: str, db: GatingDatabase) -> str | None:
    """Cell type below *above* that is defined by the signs added to *base*."""
    added = {m: s for m, s in known.items() if base.get(m) != s}
    if not added:
        return None
    parents = {above}
    while True:
        more = {t for t, i in db.items() if i['gate_parent'] in parents and i['gate_optional']} - parents
        if not more:
            break
        parents |= more
    for cell_type, info in db.items():
        if info['gate_parent'] not in parents or info['tissue']:
            continue
        for option in info['gate_markers'].split('|'):
            if _is(option, 'scatter:', 'not ', 'clean '):
                continue
            signs = [(plain_marker(m), s) for m, s in parse_signs(option)
                     if sign_relation(m, s, base) != 'implied']
            if {m for m, _s in signs} == set(added) and all(added[m] == s for m, s in signs):
                return cell_type
    return None


def opposite_sign(cell_type: str, db: GatingDatabase, stained: dict, known: dict) -> str | None:
    """The one sign of the cells that are not *cell_type*, or None when it
    takes more than one."""
    definition = usable_definition(cell_type, db, stained, known)
    if definition is None or _is(definition, 'scatter:', 'not ', 'any ', 'clean '):
        return None
    signs = [(m, s) for m, s in parse_signs(definition) if sign_relation(m, s, known) == 'new']
    if len(signs) != 1 or signs[0][1] not in '+-':
        return None
    return signs[0][0] + ('-' if signs[0][1] == '+' else '+')


def _panel_markers(channel_map: dict, db: GatingDatabase) -> list[str]:
    """Spellings of markers to look for in population names."""
    antigens = list(dict.fromkeys(a for label in channel_map.values() for a in split_label(label)))
    in_db = [m for info in db.values() for option in info['gate_markers'].split('|')
             if not _is(option, 'scatter:', 'not ', 'clean ') for m, _s in parse_signs(option)]
    plain = {plain_marker(m) for m in in_db}
    out = dict.fromkeys(in_db + [a for a in antigens if plain_marker(a) not in plain] + antigens
                        + list(MARKER_SYNONYMS) + list(MARKER_SYNONYMS.values()))
    return [m for m in out if re.search('[A-Za-z0-9]', m)]


class _HierarchyReader:
    """Reads population names from the top of a hierarchy down, remembering
    for each path the nearest cell type and the signs known there."""

    def __init__(self, hierarchy, channel_map, db):
        self.hierarchy = hierarchy
        self.db = db
        self.stained = stained_channels(channel_map)
        self.markers = _panel_markers(channel_map, db)
        self.rows: dict = {}
        self.at = {'': ('', {}, {})}     # path -> (cell type, known signs, signs of the cell type)

    def usable(self, cell_type, known, above=()):
        return usable_definition(cell_type, self.db, self.stained, known, above)

    def read(self, names):
        path = SEP.join(names)
        if path in self.rows:
            return
        up = SEP.join(names[:-1])
        above, known, base = self.at.get(up, ('', {}, {}))
        name = quadrant_name(names[-1])
        cell_type = name_cell_type(name, above, self.db)
        definition, note, extra = None, '', []
        if cell_type is None:
            cell_type, definition, note, extra = self._from_signs(name, names, above, known)
        if cell_type == 'Single cells':
            # A second singlet gate uses the next pair of scatter channels.
            definition = 'scatter:singlets'
        elif cell_type and above and cell_type in self.db.line(above):
            definition, note = SAME, 'same as the population above'
        elif cell_type:
            definition, note = self._from_type(cell_type, above, known, bool(extra), note)
        if extra and definition is not None:
            definition = ';'.join(([definition] if definition != SAME else []) + [join_signs(extra)])
            note, cell_type = '', None
        if cell_type is None and definition is not None and not _is(definition, 'not '):
            cell_type = signs_cell_type(extend_signs(known, definition), base, above, self.db)
        now = known if definition == SAME else extend_signs(known, definition)
        self.at[path] = (cell_type or above, now, now if cell_type else base)
        self.rows[path] = row(names, definition, cell_type, note)

    def _from_signs(self, name, names, above, known):
        """(cell type, definition, note, extra signs) of a name that is not a
        cell type."""
        signs, rest = name_signs(name, self.markers)
        off = [m for m in signs if plain_marker(m) not in self.stained]
        cell_type, definition, note, extra = None, None, '', []
        if signs and not rest:
            if off:
                note = f"not stained: {', '.join(off)}"
            else:
                definition = join_signs(signs.items())
        elif re.match('non[- ]?', name, re.IGNORECASE):
            other = re.sub('^non[- ]?', '', name, flags=re.IGNORECASE)
            siblings = [h[-1] for h in self.hierarchy if len(h) == len(names) and h[:-1] == names[:-1]]
            hit = [s for s in siblings if plain_name(s) == plain_name(other)]
            if not hit:
                x = name_cell_type(other, above, self.db) or name_cell_type(f'{other} cell', above, self.db)
                if x:
                    hit = [s for s in siblings if name_cell_type(s, above, self.db) == x] + [x]
            if hit:
                definition = f'not {hit[0]}'
        elif signs and not off:
            cell_type = name_cell_type(rest, above, self.db)
            own = self.usable(cell_type, {}) if cell_type else None
            now = extend_signs(known, own)
            extra = [(m, s) for m, s in signs.items() if sign_relation(m, s, now) != 'implied']
        if definition is None and cell_type is None and not note:
            note = f"no marker '{name[:-1]}' in the panel" \
                if re.match(r'^[A-Za-z][A-Za-z0-9.-]*[+-]$', name) else 'name not recognised'
        return cell_type, definition, note, extra

    def _from_type(self, cell_type, above, known, joined, note):
        """(definition, note) of a cell type from the nearest population it
        shares with the line above, without the optional populations that the
        hierarchy leaves out."""
        db = self.db
        over = db.line(above) if above else []
        line = [t for t in db.line(cell_type) if t not in over]
        line = [t for t in line if t == cell_type or not (
            db[t]['gate_optional'] or _is(db[t]['gate_markers'], 'scatter:'))]
        parts, now = [], known
        for t in line:
            d = self.usable(t, now, over)
            if d is None:
                return None, f"{t} cannot be gated here: {db[t]['gate_markers']}"
            if _is(d, 'not ') and (len(line) > 1 or joined):
                # Joined to other signs, the rest of a gate has to be a sign too.
                d = opposite_sign(d[4:], db, self.stained, now)
                if d is None:
                    return None, f'{t} cannot be gated from here in one step'
            parts.append(d)
            now = extend_signs(now, d)
        if len(line) > 1:
            note = f"also gated by the definition of {', '.join(t for t in line if t != cell_type)}"
        return ';'.join(parts), note


def plan_hierarchy(hierarchy, channel_map: dict, species: str = HUMAN) -> list[dict]:
    """Plan from the population names of a hierarchy: a list of paths, each
    a list of names from the top or a text joined by ' > '."""
    paths = [path_names(p) if isinstance(p, str) else list(p) for p in hierarchy]
    reader = _HierarchyReader(paths, channel_map, gating_database(species))
    for names in paths:
        reader.read(names)
    out = list(reader.rows.values())
    if VIABILITY in reader.stained and not any(
            r['cell_type'] == 'Viable cells' or 'Viability' in (r['gate_markers'] or '') for r in out):
        out = _insert_viable(out)
    return out


def _insert_viable(plan: list[dict]) -> list[dict]:
    """*plan* with a viability gate below its scatter gates."""
    scatter = [r for r in plan if r['cell_type'] in ('Cells', 'Single cells')]
    top = path_names(max(scatter, key=lambda r: r['path'].count(SEP))['path']) if scatter else []
    n = len(top)
    out, at = [], None
    new = row(top + ['Viable cells'], 'Viability-', 'Viable cells',
              'added: the panel has a viability dye')
    for r in plan:
        names = path_names(r['path'])
        if r['cell_type'] not in ('Cells', 'Single cells') and len(names) > n and names[:n] == top:
            at = len(out) if at is None else at
            r = {**r, 'path': SEP.join(top + ['Viable cells'] + names[n:])}
        out.append(r)
    at = len(out) if at is None else at
    return out[:at] + [new] + out[at:]


def plan_flowjo(source, channel_map: dict, species: str = HUMAN, keep_hierarchy: bool = True
                ) -> list[dict]:
    """Plan from the population names of a FlowJo gating tree
    (ag_flowjo.FJSource); its drawn gates are not used. Without
    *keep_hierarchy*, only the cell types it names are taken, gated as the
    cell type database does."""
    plan = plan_hierarchy([p.path for p in source.iter_populations()], channel_map, species)
    if keep_hierarchy:
        return plan
    can = {r['cell_type'] for r in gateable_populations(channel_map, species)}
    named = [t for t in dict.fromkeys(r['cell_type'] for r in plan) if t in can]
    if not named:
        raise PlanError("None of the population names is a cell type that this panel can gate.")
    return plan_populations(named, channel_map, species)


# ---------------------------------------------------------------------------
# Editing a plan
# ---------------------------------------------------------------------------

def tree_order(plan: list[dict]) -> list[dict]:
    """*plan* with every population followed by those below it."""
    paths = {r['path'] for r in plan}
    children: dict[str, list] = {}
    for r in plan:
        up = parent_path(r['path'])
        children.setdefault(up if up in paths else '', []).append(r)
    out, stack = [], list(reversed(children.get('', [])))
    while stack:
        r = stack.pop()
        out.append(r)
        stack.extend(reversed(children.get(r['path'], [])))
    return out


def add_populations(plan: list[dict], populations, channel_map: dict, species: str = HUMAN
                    ) -> list[dict]:
    """*plan* with more cell types and the populations they are gated from."""
    if not populations:
        return plan
    there = {r['path'] for r in plan}
    new = plan_populations(populations, channel_map, species)
    return tree_order(plan + [r for r in new if r['path'] not in there])


def add_own(plan: list[dict], name: str, parent: str, gate_markers: str) -> list[dict]:
    """*plan* with a population of the user's own below the path *parent*
    ('' for the top), defined by marker signs such as 'CD25+;CD127-'."""
    name = (name or '').strip()
    if not name or '/' in name or SEP in name:
        raise PlanError("A population needs a name without '/' or ' > '.")
    if parent and parent not in {r['path'] for r in plan}:
        raise PlanError(f"'{parent}' is not in the plan.")
    parse_signs(gate_markers)
    new = row((path_names(parent) if parent else []) + [name], gate_markers)
    if new['path'] in {r['path'] for r in plan}:
        raise PlanError(f"The plan already has '{name}' there.")
    return tree_order(plan + [new])


def remove_populations(plan: list[dict], paths) -> list[dict]:
    """*plan* without *paths* and the populations below them."""
    return [r for r in plan if not any(r['path'] == p or r['path'].startswith(p + SEP)
                                       for p in paths)]


# ---------------------------------------------------------------------------
# From plan to gates
# ---------------------------------------------------------------------------

ALL_EVENTS = ()


class _Builder:
    """Collects the gates of a plan. A gate is known by the population it is
    on and its channels; a population by (gate, name), or ALL_EVENTS at the
    top. None stands for a population that cannot be gated."""

    def __init__(self, plan, channel_map, species, sample):
        self.plan = [dict(r, gate=None) for r in plan]
        self.db = gating_database(species)
        self.stained = stained_channels(channel_map)
        self.channels = list(channel_map)
        self.landmarks = ag_landmarks.landmarks_of(self.stained, species)
        self.sample = sample
        self.gates: dict = {}
        self.cell_types: dict = {}

    # populations -----------------------------------------------------------

    def place(self, on, gate_id, name, region, gate, cell_type):
        """Add a population to the gate *gate_id* below *on*, and the gate
        when it is new; returns the population's key."""
        gate_id = (on['key'], gate_id)
        if gate_id not in self.gates:
            self.gates[gate_id] = {**gate, 'on': on['key'], 'populations': {}, 'high': set()}
        g = self.gates[gate_id]
        name = ag_core.safe_name(name.strip()) or 'gate'
        while name in g['populations'] and g['populations'][name]['region'] != region:
            name += ' 2'
        g['populations'][name] = {'label': name, 'region': region}
        key = (gate_id, name)
        if cell_type:
            self.cell_types[key] = cell_type
        return key

    def by_signs(self, on, signs, name, cell_type):
        """Gates for the signs of one population; its key, or None when two
        of its markers share a channel."""
        signs = list(signs)
        while len(signs) > 2:
            two, signs = signs[:2], signs[2:]
            known = extend_signs(on['known'], join_signs(two))
            between = signs_cell_type(known, on['base'], on['type'], self.db)
            key = self.by_signs(on, two, ''.join(m + s for m, s in two), between)
            if key is None:
                return None
            on = {'key': key, 'known': known, 'base': known if between else on['base'],
                  'type': between or on['type']}
        signs.sort(key=lambda s: (plain_marker(s[0]), s[1] in ('hi', 'dim')))
        high = [s in ('hi', 'dim') for _m, s in signs]
        channels = [self.stained[plain_marker(m)] for m, _s in signs]
        side = ['+' if s in ('+', 'hi') else '-' for _m, s in signs]
        if len(set(channels)) < len(channels):
            return None
        gate = {'gate_type': '1dsep' if len(signs) == 1 else '2dsep', 'gate_marker_x': channels[0],
                'gate_marker_y': channels[1] if len(signs) == 2 else None}
        region = {'+': ag_core.REGION_ABOVE, '-': ag_core.REGION_BELOW}[side[0]] \
            if len(signs) == 1 else f'x{side[0]}y{side[1]}'
        key = self.place(on, tuple(zip(channels, high)), name, region, gate, cell_type)
        self.gates[key[0]]['high'] |= {a for a, h in zip('xy', high) if h}
        return key

    def new_signs(self, definition, known):
        """(signs not known yet, markers whose sign contradicts)."""
        signs, seen = [], set()
        for m, s in parse_signs(definition):
            if (plain_marker(m), s) not in seen:
                seen.add((plain_marker(m), s))
                signs.append((m, s, sign_relation(m, s, known)))
        return ([(m, s) for m, s, r in signs if r == 'new'],
                [m for m, _s, r in signs if r == 'contradicts'])

    def scatter_channel(self, pattern):
        return next((ch for ch in self.channels if re.match(pattern, ch)), None)

    # rows --------------------------------------------------------------------

    @staticmethod
    def note(r, text):
        r['note'] = '; '.join(t for t in (r['note'], text) if t)

    def build(self):
        built = {'': {'key': ALL_EVENTS, 'known': {}, 'base': {}, 'type': '', 'scatter': ()}}
        for r in sorted(self.plan, key=lambda r: r['path'].count(SEP)):
            definition = r['gate_markers']
            if not definition:
                continue
            up = parent_path(r['path'])
            direct = up in built
            if not direct and (not r['cell_type'] or _is(definition, 'not ')):
                self.note(r, 'not built: the population above is not')
                continue
            while up not in built:
                up = parent_path(up)
            on = dict(built[up])
            if not direct:
                self.note(r, f"gated from {path_names(up)[-1] if up else 'all events'}")
            if definition == SAME:
                built[r['path']] = on
                r['gate'] = on['key']
                continue
            step = self._scatter if _is(definition, 'scatter:') else self._rest \
                if _is(definition, 'not ') else self._any if _is(definition, 'any ') \
                else self._clean if _is(definition, 'clean ') else self._signs
            key, known = step(r, on, definition)
            if key is None:
                continue
            r['gate'] = key
            cell_type = r['cell_type']
            built[r['path']] = {'key': key, 'known': known, 'scatter': on['scatter'],
                                'base': known if cell_type else on['base'],
                                'type': cell_type if cell_type in self.db else on['type']}

    def _scatter(self, r, on, definition):
        known, name = on['known'], r['population']
        if definition == 'scatter:lymphocytes':
            x, y = self.scatter_channel('^FSC.*A$'), self.scatter_channel('^SSC.*A$')
            if x is None or y is None:
                self.note(r, 'no scatter channels; same as the population above')
                return on['key'], known
            landmarks = {k: v for k, v in (self.landmarks or {}).items()
                         if k not in ('viability', 'cd45')}
            return self.place(on, 'lymphocytes', name, ag_core.REGION_INSIDE,
                              {'gate_type': 'free', 'algorithm': 'lymphocytes', 'gate_marker_x': x,
                               'gate_marker_y': y, 'gate_param': {'landmarks': landmarks}},
                              r['cell_type']), known
        cells = definition == 'scatter:cells'
        for px, py in ([('^FSC.*A$', '^SSC.*A$')] if cells
                       else [('^FSC.*A$', '^FSC.*H$'), ('^SSC.*A$', '^SSC.*H$')]):
            x, y = self.scatter_channel(px), self.scatter_channel(py)
            gate_id = f'scatter {x} {y}'
            if x is None or y is None or gate_id in on['scatter']:
                continue
            gate = {'gate_type': 'free' if cells else 'singlets', 'gate_marker_x': x,
                    'gate_marker_y': y, 'algorithm': 'singlets_mixture' if not cells
                    else 'landmarks' if self.landmarks else 'cells'}
            if cells and self.landmarks:
                gate['gate_param'] = {'landmarks': self.landmarks}
                if self.sample != SAMPLE_DEFAULT:
                    gate['gate_param']['sample'] = self.sample
            elif cells:
                self.note(r, 'no lymphocyte marker is stained to find the cells by; the gate is '
                             'a rectangle')
            on['scatter'] = (*on['scatter'], gate_id)
            return self.place(on, gate_id, name, ag_core.REGION_INSIDE, gate, r['cell_type']), known
        self.note(r, 'no further scatter channels; same as the population above')
        return on['key'], known

    def _rest(self, r, on, definition):
        other, known = definition[4:], on['known']
        up = parent_path(r['path'])
        sibling = next((s for s in self.plan if parent_path(s['path']) == up
                        and other in (s['population'], s['cell_type']) and s['gate_markers']
                        and not _is(s['gate_markers'], 'not ')), None)
        d = sibling['gate_markers'] if sibling else \
            usable_definition(other, self.db, self.stained, known) if other in self.db else None
        signs = [] if d is None or _is(d, 'scatter:', 'not ', 'any ', 'clean ', SAME) \
            else self.new_signs(d, known)[0]
        if len(signs) not in (1, 2):
            self.note(r, f"not built: the rest after '{other}' needs one or two markers")
            return None, known
        key = self.by_signs(on, signs, r['population'], r['cell_type'])
        if key is None:
            return None, known
        population = self.gates[key[0]]['populations'][key[1]]
        if len(signs) == 1:
            population['region'] = ag_core.REGION_BELOW \
                if population['region'] == ag_core.REGION_ABOVE else ag_core.REGION_ABOVE
            marker, sign = signs[0]
            if sign in '+-':
                known = {**known, plain_marker(marker): '-' if sign == '+' else '+'}
        else:
            population['region'] = ag_core.REGION_JOIN.join(
                q for q in ag_core.QUADRANT_REGIONS if q != population['region'])
        return key, known

    def _any(self, r, on, definition):
        key = self.by_signs(on, parse_signs(definition[4:]), r['population'], r['cell_type'])
        if key is None:
            self.note(r, 'not built: two of its markers share a dye')
        else:
            self.gates[key[0]]['populations'][key[1]]['region'] = 'x+y+|x+y-|x-y+'
        return key, on['known']

    def _clean(self, r, on, definition):
        before = set(self.gates)
        key = self.by_signs(on, parse_signs(definition[6:]), r['population'], r['cell_type'])
        if key is None:
            self.note(r, 'not built: two of its markers share a dye')
        for gate_id in set(self.gates) - before:
            self.gates[gate_id]['clean'] = True
        return key, extend_signs(on['known'], definition)

    def _signs(self, r, on, definition):
        known = on['known']
        signs, contradicts = self.new_signs(definition, known)
        off = [m for m, _s in signs if plain_marker(m) not in self.stained]
        if off:
            self.note(r, f"not built: not stained: {', '.join(off)}")
            return None, known
        if contradicts:
            self.note(r, f"not built: {', '.join(contradicts)} contradicts a population above")
            return None, known
        if not signs:
            self.note(r, 'same as the population above')
            return on['key'], known
        key = self.by_signs(on, signs, r['population'], r['cell_type'])
        if key is None:
            self.note(r, 'not built: two of its markers share a dye')
        elif is_stand_in(r['cell_type'], signs, known, self.db) \
                or (on['type'] and STACKED_PARENTS.get(r['cell_type']) == on['type']):
            self.gates[key[0]]['populations'][key[1]]['stand_in'] = True
        elif is_part_of_type(r['path'], len(signs), self.plan):
            self.gates[key[0]]['populations'][key[1]]['subset'] = True
        return key, extend_signs(known, definition)

    # definitions -------------------------------------------------------------

    def titles(self) -> dict:
        """{gate id: gate name}: the names of its populations, with the one
        above where two gates would share them."""
        joined = {}
        for gate_id, g in self.gates.items():
            names = list(g['populations'])
            joined[gate_id] = ' & '.join(names[:4] + ([f'{len(names) - 4} more']
                                                     if len(names) > 4 else []))
        texts = list(joined.values())
        wanted = {i: f"{t} ({self.gates[i]['on'][1]})" if texts.count(t) > 1 and self.gates[i]['on']
                  else t for i, t in joined.items()}
        out, taken = {}, set(wanted.values())
        used = set()
        for gate_id, text in wanted.items():
            name, n = text, 0
            while name in used or (n and name in taken):
                n += 1
                name = f'{text} {n}'
            used.add(name)
            out[gate_id] = name
        return out

    def definitions(self) -> list[dict]:
        titles = self.titles()
        self.final = lambda key: ag_core.population_key(titles[key[0]], key[1]) if key else ''
        out = []
        for i, (gate_id, g) in enumerate(self.gates.items(), start=1):
            on = g['on']
            out.append({'gate_name': titles[gate_id], 'gate_number': i, 'gate_type': g['gate_type'],
                        'gate_marker_x': g['gate_marker_x'], 'gate_marker_y': g['gate_marker_y'],
                        'parent_gate': titles[on[0]] if on else None,
                        'parent_popul': on[1] if on else None, 'populations': g['populations'],
                        'algorithm': g.get('algorithm') or 'blend',
                        'gate_param': g.get('gate_param') or {}})
        return out


def _brighter_part(gate_def: dict, axes, reason: dict) -> None:
    """Cut between the upper two of three components on *axes*."""
    gp = gate_def['gate_param']
    two = gate_def['gate_type'] == '2dsep'
    for axis in sorted(axes):
        s = f'_{axis}' if two else ''
        gp[f'mixture_components{s}'] = 3
        gp[f'mixture_cut{s}'] = 'upper'
        gp.pop(f'replicate_{axis}', None)
        gp.pop(f'expected_{axis}', None)
        gp.pop(f'borrowed_{axis}', None)
        if two:
            gp[f'algorithm_{axis}'] = 'mixture'
        if axis == 'x':
            gate_def['algorithm'] = 'mixture'
        reason[axis] = 'the brighter part of the positive cells'


def build_gates(plan: list[dict], channel_map: dict, species: str = HUMAN,
                sample: str = SAMPLE_DEFAULT, table=None) -> dict:
    """Gate definitions for a plan.

    channel_map : {channel: marker label} of the experiment, scatter
                  channels included.
    sample      : WHOLE_BLOOD keeps granulocytes in the first gate (human).

    Returns {'gate_defs'; 'plan': the rows with 'gate' ('gate/pop', or None
    when not built) and notes; 'reason': {gate: {axis: why its algorithm was
    chosen}}}. Raises PlanError when nothing can be gated."""
    import ag_outlines
    if sample != SAMPLE_DEFAULT and species != HUMAN:
        raise PlanError(f"The sample type '{sample}' is for human samples only.")
    paths = [r['path'] for r in plan]
    twice = next((p for p in paths if paths.count(p) > 1), None)
    if twice:
        raise PlanError(f"The plan has a population twice: {twice}.")
    table = expression.marker_expression(species) if table is None else table
    builder = _Builder(plan, channel_map, species, sample)
    builder.build()
    if not builder.gates:
        raise PlanError('No population of the plan can be gated.')
    db, defs = builder.db, builder.definitions()
    final = builder.final
    types = expression.population_cell_types(
        defs, {final(k): t for k, t in builder.cell_types.items()}, table, species)
    types = {k: 'Leukocyte' if t == 'Viable cells' else t for k, t in types.items()}
    # Only the populations that the plan names: a part of a gate that merely
    # leads to one of them also has its type.
    planned = {}
    for r in builder.plan:
        r['gate'] = final(r['gate']) or None
        if r['gate']:
            planned.setdefault(r['gate'], []).append(r['cell_type'])
    selected = {k: next((t for t in ts if t), None) for k, ts in planned.items()}
    side_scatter = builder.scatter_channel('^SSC.*A$')
    origin = expression.origin_channels(builder.stained)
    reason: dict = {}
    for i, g in enumerate(builder.gates.values()):
        if g.get('clean'):
            defs[i] = expression.clean_up_gate(defs[i], types, channel_map)
            continue
        out, why = expression.recommend_for_types(defs[i], defs, channel_map, types, table)
        _brighter_part(out, g['high'], why)
        above = expression.parent_line(out, defs, types)
        out, why = expression.apply_marker_rules(out, above, channel_map, why, species, types)
        out, why = expression.apply_origin_rules(out, origin, why)
        keys = {p: ag_core.population_key(out['gate_name'], p) for p in out['populations']}
        if species == HUMAN and 'Viable cells' in {selected.get(k) for k in keys.values()}:
            out = expression.slope_along_scatter(out, side_scatter)
        out = expression.apply_tail_fractions(out, selected, species)
        rule = expression.find_split_rule(out, next((t for _k, t in above if t), None), channel_map)
        if rule:
            axes = ag_core.threshold_axes(out) if rule['other'] else (rule['axis'],)
            gp = {k: v for k, v in out['gate_param'].items()
                  if k not in ('mixture_components', 'mixture_cut')
                  and k not in {f'{p}_{a}' for a in axes for p in
                                ('algorithm', 'mixture_components', 'mixture_cut', 'replicate',
                                 'expected', 'borrowed')}}
            out = expression.give_split_boundary({**out, 'gate_param': gp}, rule)
            out['algorithm'] = out['gate_param'].get('algorithm_x') or rule['algorithm']
            why[rule['axis']] = (f"{rule['algorithm']} on the cells negative for the other marker, "
                                 'robust tail on the positive ones')
        elif out['gate_type'] == '2dsep':
            out = expression.give_slopes(out, channel_map)
        out = ag_outlines.give_bright_outline(out, selected, channel_map)
        for p, key in keys.items():
            lives_in = {(db.get(t) or {}).get('tissue') or '' for t in planned.get(key, ())}
            if len(lives_in) == 1 and '' not in lives_in:
                out['populations'][p]['tissue'] = lives_in.pop()
        defs[i] = out
        if why:
            reason[out['gate_name']] = why
    for i, g in enumerate(defs):
        defs[i], why = expression.threshold_from_steadier(g, reason.get(g['gate_name'], {}), defs,
                                                          channel_map, types, table)
        if why:
            reason[g['gate_name']] = why
    defs, reason = expression.pass_down_thresholds(defs, types, channel_map, reason)
    defs = list(defs)
    for i, g in enumerate(defs):
        defs[i], why = expression.naive_threshold(g, reason.get(g['gate_name'], {}), defs,
                                                  channel_map, types, table)
        if why:
            reason[g['gate_name']] = why
    defs = ag_outlines.give_transitional_outline(defs, selected, channel_map)
    straight = {ag_core.population_key(g['gate_name'], p) for g in defs for p in g['populations']
                if g['gate_type'] == '2dsep' and g['gate_param'].get('outline') != ag_outlines.DIAGONAL}
    for r in builder.plan:
        if species == HUMAN and r['cell_type'] in ag_outlines.TRANSITIONAL_POPULATIONS and r['gate'] in straight:
            builder.note(r, f'straight thresholds; the diagonal gate needs {ag_outlines.NAIVE_B}, '
                            'gated on IgD and CD27')
    return {'gate_defs': expression.replicate_origin_gates(defs, origin), 'plan': builder.plan,
            'reason': reason}
