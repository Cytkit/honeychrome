"""
Automated Gating: thresholds checked with the populations found below them.

Lay summary
-----------
Backgating is what a careful analyst does by eye: find the monocytes by
their markers, then look back at the viability gate to see whether it cut
some of them off. This module does it for every threshold. Each population
below a gate is found again without the marker of that gate, which shows
where it lies on the marker, also beyond the threshold. A threshold that
cuts into a population is moved to the population's far edge, but not into
other cells, and the gates are trained and checked again.

Some populations are told only by a marker that they lack, as CD8 T cells
gated as the CD4- T cells of a panel without CD8. Without the marker of a
gate higher up, such as CD3, all other CD4- cells look like them, whatever
is positive further up the line. They count for a gate above them only when
a marker between the two is positive on them (``stand_in``, set by
ag_gating_plan.build_gates).

A part of a cell type, such as the PD-1+ cells of the central memory T cells
(``subset``, set there too), does not count for the gates above it: the cell
type itself does. Without CCR7, the PD-1+ central memory cells also hold the
effector memory cells, and dead cells are bright in many channels.

Method
------
A population runs on past a threshold up to the first of three places: the
lowest density before it climbs again, the point where it falls to EDGE of
its peak, or REACH times the population's spread, measured on its uncut
side, from the peak. A threshold is moved when a population loses more than
LOST of its cells. When the populations on its two sides ask for different
places, it goes where the mean fraction lost is smallest, each population
counting the same whatever its size. It stops where it would climb into
cells that belong to none of the populations asking for the move.

Limits: a threshold that would have to move by MAX_SHIFT or more goes back
to the place that its algorithm found, as cells that ask for so large a move
are mostly of another type; so does one that is pulled clearly to one side
and then clearly to the other. Clean-up gates (viability, CD45) move by
MAX_CLEAN_UP at most. Between two named populations that a single marker
divides, a threshold takes at most half of the cells beyond it, since no
other marker tells whose cells they are.

The singlet gate is checked in the same way on the ratio of height to area:
its lower edge moves down when one population loses LOST_SINGLETS more of
its cells there than the others do, as large cells such as monocytes can,
but it stays above the doublets.

A move is stored in gate_param ``threshold_shift_x/y`` (display scale), or
``threshold_shift_ratio`` (log10 of the ratio) of a singlet gate, and added
to whatever threshold the algorithm finds, so gates are still calculated
anew for new data.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

import ag_core
import ag_outlines

MAX_ROUNDS = 4              # rounds of checking and training
MIN_CELLS = 60              # smallest population that counts
LOST = 0.03
LOST_SINGLETS = 0.1
# A larger fraction beyond the gate is another population, unless the gate
# has no population there (viability, CD45).
FOREIGN = 0.5
# A density minimum counts below this fraction of the peak and of the density
# beyond it.
VALLEY = 0.6
EDGE, REACH = 0.03, 3.0
# A threshold stops where the density of the other cells reaches CLIMB times
# its lowest on the way, unless it is below CLIMB_MIN of their peak.
CLIMB, CLIMB_MIN = 2.0, 0.1
MAX_SHIFT, MAX_CLEAN_UP = 0.3, 0.15
BOTH_WAYS = 0.05            # pulled this far to either side: back to its own place
MIN_STEP = 0.01
CLEAN_UP = frozenset({'Cells', 'Single cells', 'Viable cells', 'Leukocyte'})
RATIO = 'ratio'
_BINNED_FROM = 2000         # events from which the density is binned


def _density(v: np.ndarray) -> tuple:
    """(trimmed values, grid, density) of the values between the 0.1% and
    99.9% quantiles."""
    lo, hi = np.quantile(v, [0.001, 0.999])
    v = v[(v >= lo) & (v <= hi)]
    if len(v) > _BINNED_FROM:
        grid = np.linspace(lo, hi, 512)
        density = ag_core._binned_kde(v, grid)
        if density is not None:
            return v, grid, density
    return (v, *ag_core._kde_grid(v))


def population_reach(v: np.ndarray) -> dict | None:
    """How far a population runs past a threshold at 0, on whose lower side
    it lies: {'bound': its far edge, 'lost': fraction beyond the threshold,
    'n': cells inside, 'peak'}, or None with too few cells inside."""
    v = v[np.isfinite(v)]
    n = int(np.sum(v < 0))
    if n < MIN_CELLS or float(v.max()) == float(v.min()):
        return None
    x, grid, density = _density(v)
    inside = np.flatnonzero(grid < 0)
    if len(inside) < 3:
        return None
    top = int(inside[np.argmax(density[inside])])
    grid, d = grid[top:], density[top:]
    peak = d[0]
    lowest = np.minimum.accumulate(d)
    beyond = np.maximum.accumulate(d[::-1])[::-1]
    ends = [len(grid) - 1]
    # The first minimum that the density climbs away from.
    if np.any((d == lowest) & (beyond >= d / VALLEY) & (d <= VALLEY * peak)):
        climb = np.flatnonzero((d > lowest / VALLEY) & (lowest <= VALLEY * peak))
        if len(climb):
            ends.append(int(np.flatnonzero(d == lowest[climb[0]])[0]))
    spread = grid[0] - float(np.quantile(x[x <= grid[0]], 1 - 0.6827))
    thin = np.flatnonzero((d < EDGE * peak) | (grid > grid[0] + REACH * spread))
    if len(thin):
        ends.append(int(thin[0]))
    bound = float(grid[min(ends)])
    return {'bound': bound, 'lost': float(np.mean(x[x <= max(bound, 0.0)] > 0)), 'n': n,
            'peak': float(grid[0])}


def _free_range(v: np.ndarray, wanted: float) -> float:
    """How far, up to *wanted*, a threshold at 0 can move without climbing
    into the cells *v*."""
    v = v[np.isfinite(v)]
    if int(np.sum((v > 0) & (v < wanted))) < ag_core.MIN_EVENTS or float(v.max()) == float(v.min()):
        return wanted
    _x, grid, density = _density(v)
    way = np.flatnonzero((grid >= 0) & (grid <= wanted))
    d = density[way]
    stop = np.flatnonzero((d > CLIMB * np.minimum.accumulate(d)) & (d > CLIMB_MIN * density.max())) \
        if len(d) else ()
    return float(grid[way[int(np.argmin(d[:stop[0] + 1]))]]) if len(stop) else wanted


# ---------------------------------------------------------------------------
# Conditions of a population
# ---------------------------------------------------------------------------

def is_threshold_gate(gate_def: dict) -> bool:
    return gate_def.get('gate_type') in ag_core.THRESHOLD_TYPES


def is_ratio_gate(gate_def: dict) -> bool:
    return gate_def.get('gate_type') == 'singlets' and gate_def.get('algorithm') == 'singlets_mixture'


def backgated_axes(gate_def: dict) -> tuple:
    if is_ratio_gate(gate_def):
        return (RATIO,)
    return ag_core.threshold_axes(gate_def) if is_threshold_gate(gate_def) else ()


def _channel(gate_def: dict, axis: str) -> str:
    if axis == RATIO:
        return f"{gate_def['gate_marker_y']} / {gate_def['gate_marker_x']}"
    return ag_core.axis_channel(gate_def, axis)


def population_side(gate_def: dict, population: str, axis: str) -> str:
    """'+', '-' or '' (both) for the side of the threshold on *axis* that a
    population lies on."""
    region = ag_core.population_regions(gate_def).get(population)
    if gate_def['gate_type'] == '1dsep':
        return '+' if region == ag_core.REGION_ABOVE else '-'
    return ag_core.region_sign(region, axis) or ''


class _Condition:
    """One thing that a population's cells meet: a side of a threshold, or
    (without a side) a population of a gate. *stand_in*: that population is
    told only by a marker it lacks."""

    def __init__(self, gate, population, channels, axis='', side='', stand_in=False):
        self.gate, self.population, self.channels = gate, population, channels
        self.axis, self.side, self.stand_in = axis, side, stand_in


def _conditions(key: str, by_name: dict) -> list[_Condition]:
    """Conditions of a population, from its own gate up."""
    out, seen = [], set()
    while key and key not in seen:
        seen.add(key)
        name, pop = ag_core.split_population_key(key, by_name)
        g = by_name.get(name)
        if g is None:
            break
        axes = ag_core.threshold_axes(g) if is_threshold_gate(g) else ()
        sides = [population_side(g, pop, a) for a in axes]
        stand_in = bool(((g.get('populations') or {}).get(pop) or {}).get('stand_in'))
        if axes and all(sides):
            out += [_Condition(name, pop, (_channel(g, a),), a, s, stand_in)
                    for a, s in zip(axes, sides)]
        else:
            out.append(_Condition(name, pop, tuple(_channel(g, a) for a in backgated_axes(g)),
                                  stand_in=stand_in))
        key = ag_core.population_key(g['parent_gate'], g.get('parent_popul')) \
            if g.get('parent_gate') else None
    return out


class _Check:
    """The populations of one training result and their cells without a
    chosen marker."""

    def __init__(self, gate_defs, result, data, channel_index, tissue):
        self.data, self.index = data, channel_index
        self.boundaries = result.boundaries
        plain = ag_core.gates_by_name(gate_defs)
        self.by_name = {n: ag_core.effective_gate_def(g, plain) for n, g in plain.items()}
        above = {g.get('parent_gate') for g in gate_defs}
        # A copied gate shows nothing of its own and counts only for the gates below it.
        self.built = [n for n in result.boundaries
                      if plain[n].get('gate_type') != 'replicate' or n in above]
        self.tissues = ag_core.TissueOfEvents(tissue, len(data))
        self.masks = {n: ag_core.population_masks(self.by_name[n], result.boundaries[n], data,
                                                  channel_index, tissue=tissue) for n in self.built}
        self.distance = {n: {a: ag_outlines.threshold_distance(self.by_name[n], result.boundaries[n],
                                                               a, data, channel_index)
                             for a in ag_core.threshold_axes(self.by_name[n])}
                         for n in self.built if is_threshold_gate(self.by_name[n])
                         and not ag_core.is_shape_boundary(result.boundaries[n])}
        self.keys = [ag_core.population_key(n, p) for n in self.built
                     if plain[n].get('gate_type') != 'replicate'
                     for p in ag_core.population_regions(self.by_name[n])
                     if not ((self.by_name[n].get('populations') or {}).get(p) or {}).get('subset')]
        self.conditions = {k: _conditions(k, self.by_name) for k in self.keys}
        self._seen: dict = {}

    def without(self, key: str, channel: str) -> np.ndarray:
        """Events that meet every condition of a population but those on
        *channel*."""
        tag = (key, channel)
        if tag in self._seen:
            return self._seen[tag]
        name, pop = ag_core.split_population_key(key, self.by_name)
        keep = self.parent_without(name, channel).copy()
        if key not in self.conditions:
            self.conditions[key] = _conditions(key, self.by_name)
        for c in self.conditions[key]:
            if c.gate != name or channel in c.channels:
                continue
            if c.side and name in self.distance:
                keep &= (self.distance[name][c.axis] >= 0) == (c.side == '+')
            else:
                keep &= self.masks.get(name, {}).get(c.population, False)
        here = self.tissues.where_lives((self.by_name[name].get('populations') or {}).get(pop),
                                        np.ones(len(self.data), dtype=bool))
        self._seen[tag] = keep if here is None else keep & here
        return self._seen[tag]

    def parent_without(self, name: str, channel: str) -> np.ndarray:
        g = self.by_name[name]
        if not g.get('parent_gate'):
            return np.ones(len(self.data), dtype=bool)
        return self.without(ag_core.population_key(g['parent_gate'], g.get('parent_popul')), channel)

    def both_sides(self, name: str, axis: str) -> bool:
        g = self.by_name[name]
        return {'+', '-'} <= {population_side(g, p, axis) for p in ag_core.population_regions(g)}

    # one threshold ---------------------------------------------------------

    def threshold(self, name: str, axis: str) -> list[dict]:
        """One row per population that shows whether the threshold cuts into
        it: {'gate', 'axis', 'channel', 'population', 'side', 'events',
        'lost', 'bound', 'foreign', 'move'}; the move is that of the
        threshold. Only populations positive for another marker, down to
        this gate, count; below a stand-in type, that marker must lie between
        the two."""
        g = self.by_name[name]
        channel = ag_core.axis_channel(g, axis)
        d = self.distance[name][axis]
        rows = []
        for key in self.keys:
            line = self.conditions[key]
            at = [i for i, c in enumerate(line) if c.gate == name]
            if not at or at[0] == 0:
                continue
            here = next((line[i] for i in at if line[i].axis == axis), None)
            first = max((i for i in range(at[0]) if line[i].stand_in), default=0)
            if here is None or not any(c.side == '+' and channel not in c.channels
                                       for c in line[first:at[-1] + 1]):
                continue
            way = -1.0 if here.side == '+' else 1.0
            r = population_reach(way * d[self.without(key, channel)])
            if r is not None:
                rows.append({'gate': name, 'axis': axis, 'channel': channel, 'population': key,
                             'side': here.side, 'events': r['n'], 'lost': r['lost'],
                             'bound': way * r['bound'], 'foreign': r['lost'] >= FOREIGN, 'move': 0.0})
        if not rows:
            return rows
        two_sided = self.both_sides(name, axis)
        if not two_sided:
            for r in rows:
                r['foreign'] = False
        parent = self.parent_without(name, channel)
        move = self._move([r for r in rows if not r['foreign']], d, channel, parent)
        if len(self.distance[name]) == 1 and two_sided:
            move = _limit_move(move, d[parent], ag_core.threshold_shift(g.get('gate_param'), axis))
        for r in rows:
            r['move'] = move
        return rows

    def _move(self, rows, distance, channel, parent) -> float:
        if not rows or max(r['lost'] for r in rows) < LOST:
            return 0.0
        up = [r['side'] == '+' for r in rows]
        lo = max([r['bound'] for r, u in zip(rows, up) if not u], default=-np.inf)
        hi = min([r['bound'] for r, u in zip(rows, up) if u], default=np.inf)
        if lo <= hi:
            move = min(max(0.0, lo), hi)
        else:
            own = []
            for r, u in zip(rows, up):
                d = distance[self.without(r['population'], channel)]
                own.append(np.sort(d[d >= r['bound']] if u else d[d <= r['bound']]))
            at = np.linspace(hi, lo, 41)
            lost = np.mean([np.searchsorted(d, at, 'left') / max(len(d), 1) if u else
                            1 - np.searchsorted(d, at, 'right') / max(len(d), 1) for d, u in zip(own, up)],
                           axis=0)
            move = float(at[int(np.argmin(lost))])
        if move == 0:
            return 0.0
        others = parent.copy()
        for r, u in zip(rows, up):
            if u == (move < 0):
                others &= ~self.without(r['population'], channel)
        way = np.sign(move)
        return float(way * _free_range(way * distance[others], abs(move)))

    # singlets ----------------------------------------------------------------

    def ratio(self, name: str) -> list[dict]:
        """As threshold(), for the lower edge of a singlet band."""
        g = self.by_name[name]
        corner = np.asarray(next(iter(self.boundaries[name].values()))['boundary'], dtype=float)[1]
        area = self.data[:, self.index[g['gate_marker_x']]]
        height = self.data[:, self.index[g['gate_marker_y']]]
        below = np.full(len(area), np.nan)
        ok = (area > 0) & (height > 0)
        below[ok] = np.log10(corner[1] / corner[0]) - np.log10(height[ok] / area[ok])
        channel = _channel(g, RATIO)
        rows = []
        for key in self.keys:
            line = self.conditions[key]
            if not any(c.gate == name for c in line) or not any(c.side == '+' for c in line):
                continue
            r = population_reach(below[self.without(key, channel)])
            if r is not None:
                rows.append({'gate': name, 'axis': RATIO, 'channel': channel, 'population': key,
                             'side': '+', 'events': r['n'], 'lost': r['lost'], 'foreign': False,
                             'bound': -min(r['bound'],
                                           r['peak'] + np.log10(ag_core.SINGLET_RATIO_STEP)),
                             'move': 0.0})
        if rows:
            usual = float(np.median([r['lost'] for r in rows]))
            more = [r['bound'] for r in rows if r['lost'] - usual >= LOST_SINGLETS]
            for r in rows:
                r['move'] = min([0.0] + more)
        return rows


def _limit_move(move: float, distance: np.ndarray, shift: float) -> float:
    """*move* of a threshold already moved by *shift*, so that the total
    takes at most FOREIGN of the cells beyond the threshold's own place."""
    if move == 0:
        return 0.0
    way = float(np.sign(move))
    beyond = way * (distance + shift)
    beyond = beyond[beyond >= 0]
    if not len(beyond):
        return move
    room = float(np.quantile(beyond, FOREIGN)) - way * shift
    return way * max(0.0, min(abs(move), room))


def backgate_checks(gate_defs: list[dict], result, data: np.ndarray, channel_index: dict,
                    gates=None, tissue=None) -> list[dict]:
    """Checks of the thresholds and singlet bands of a training result
    (GatingResult) on its events; rows as in _Check.threshold. *gates*: the
    names of the gates to check."""
    check = _Check(gate_defs, result, np.asarray(data), channel_index, tissue)
    chosen = check.built if gates is None else [n for n in check.built if n in gates]
    rows = [r for n in chosen if n in check.distance for a in check.distance[n]
            for r in check.threshold(n, a)]
    return rows + [r for n in chosen if is_ratio_gate(check.by_name[n]) for r in check.ratio(n)]


# ---------------------------------------------------------------------------
# Training with backgating
# ---------------------------------------------------------------------------

def _movable(gate_def: dict, axis: str) -> bool:
    """Whether backgating may move a threshold: not a copied, imported or
    manual one, one taken from naive T cells, nor one with a place of its own
    (dim | bright and naive | memory cuts, second cut on lineage markers)."""
    gp = gate_def.get('gate_param') or {}
    if axis == RATIO:
        return True
    source = gp.get(f'replicate_{axis}') or {}
    cuts = [gp.get(f'mixture_cut_{axis}')] + ([gp.get('mixture_cut')] if axis == 'x' else [])
    return (is_threshold_gate(gate_def) and gate_def.get('algorithm') != ag_core.ALGORITHM_IMPORTED
            and source.get('algorithm') != ag_core.ALGORITHM_UPPER_EDGE and not source.get('otherwise')
            and gp.get(f'fixed_threshold_{axis}') is None and not gp.get(f'fixed_curve_{axis}')
            and not {ag_core.MIXTURE_CUT_SEPARATE, ag_core.MIXTURE_CUT_NAIVE} & set(cuts)
            and not gp.get('clean_up'))


def _is_clean_up(gate_def: dict) -> bool:
    return set(ag_core.population_regions(gate_def)) <= CLEAN_UP


def train_with_backgating(gate_defs: list[dict], data: np.ndarray, channel_index: dict,
                          done: dict | None = None, tissue=None, max_rounds: int = MAX_ROUNDS,
                          progress=None, **training) -> dict:
    """Train *gate_defs* and move the thresholds that cut into a population
    below them.

    done     : {gate: boundary} already trained; these gates stay as they are.
    A run stopped after the first training returns the last complete one.
    progress : called with (round, rounds) before each training.
    training : further arguments of ag_core.train_boundaries.

    Returns {'gate_defs' (with the moves in gate_param), 'result'
    (GatingResult), 'moves': [{'gate', 'channel', 'axis', 'move',
    'population', 'lost_before', 'lost_after'}]}."""
    done = done or {}
    defs = {g['gate_name']: deepcopy(g) for g in gate_defs}
    free = [n for n, g in defs.items() if n not in done and g.get('gate_type') != 'replicate'
            and any(_movable(g, a) for a in backgated_axes(g))]
    for name in free:
        for axis in ('x', 'y', RATIO):
            defs[name].setdefault('gate_param', {}).pop(f'threshold_shift_{axis}', None)
    # An outline of bright cells can hold fewer than a hundred cells, too few
    # to place the gates above it, so it is drawn when all thresholds are final.
    # That of transitional B cells follows the final naive B cells.
    late = {n: g['gate_param']['outline'] for n, g in defs.items()
            if (g.get('gate_param') or {}).get('outline') in ag_outlines.LATE}
    for name in late:
        del defs[name]['gate_param']['outline']

    def fit(i):
        if progress is not None:
            progress(i, max_rounds + 1)
        return ag_core.train_boundaries(list(defs.values()), data, channel_index, done=done,
                                        tissue=tissue, **training)

    result = fit(0)
    first: dict = {}
    last: dict = {}
    returned: set = set()
    settled = {n: dict(defs[n]['gate_param']) for n in free}     # settings of *result*
    for i in range(max_rounds + 1):
        if result.stopped:
            break
        rows = backgate_checks(list(defs.values()), result, data, channel_index, free, tissue)
        last = {(r['gate'], r['axis'], r['population']): r for r in rows if not r['foreign']}
        for key, r in last.items():
            first.setdefault(key, r)
        if i == max_rounds:
            break
        moved = False
        for (name, axis), move in {(r['gate'], r['axis']): r['move'] for r in rows}.items():
            gp = defs[name]['gate_param']
            if move == 0 or (name, axis) in returned or not _movable(defs[name], axis):
                continue
            old = ag_core.threshold_shift(gp, axis)
            limit = MAX_CLEAN_UP if _is_clean_up(defs[name]) else MAX_SHIFT
            new = max(-limit, min(limit, old + move))
            if abs(new) >= MAX_SHIFT or (old * new < 0 and min(abs(old), abs(new)) >= BOTH_WAYS):
                returned.add((name, axis))
                new = 0.0
            if abs(new - old) < MIN_STEP:
                continue
            gp[f'threshold_shift_{axis}'] = float(new)
            moved = True
        if not moved:
            break
        before = {n: dict(defs[n]['gate_param']) for n in free}
        checked = fit(i + 1)
        if checked.stopped:
            for n in free:
                defs[n]['gate_param'] = settled[n]
            break
        result, settled = checked, before
    for name, outline in late.items():
        defs[name]['gate_param']['outline'] = outline
    if late and not result.stopped:
        final = fit(max_rounds)
        result = result if final.stopped else final
    return {'gate_defs': list(defs.values()), 'result': result,
            'moves': _moves(defs, free, first, last, result)}


def _moves(defs, free, first, last, result) -> list[dict]:
    """What moved and why; also noted in the gates' training status."""
    out = []
    for name in free:
        for axis in backgated_axes(defs[name]):
            shift = ag_core.threshold_shift(defs[name].get('gate_param'), axis)
            before = [r for (g, a, _p), r in first.items() if (g, a) == (name, axis)]
            if shift == 0 or not before:
                continue
            worst = max(before, key=lambda r: r['lost'])
            after = last.get((name, axis, worst['population']))
            channel = _channel(defs[name], axis)
            out.append({'gate': name, 'channel': channel, 'axis': axis, 'move': shift,
                        'population': worst['population'], 'lost_before': worst['lost'],
                        'lost_after': after['lost'] if after else None})
            status = result.status.get(name)
            if status is not None:
                population = ag_core.split_population_key(worst['population'], defs)[1]
                what = 'lower edge (log10 of height to area) on' if axis == RATIO else 'threshold on'
                text = (f"{what} {channel} moved by {shift:+.2f}: it had cut off "
                        f"{100 * worst['lost']:.0f}% of {population}")
                status['message'] = '; '.join(t for t in (status.get('message'), text) if t)
    return out
