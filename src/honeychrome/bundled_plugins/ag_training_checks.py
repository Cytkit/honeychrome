"""
Automated Gating: checks of the trained gates.

Lay summary
-----------
A gate can be calculated without an error and still be wrong. Three checks
ask for a second look, and change nothing:

- one-sided: a threshold with nearly no cells on one side may have missed its
  population (or the marker may truly be absent, or on every cell).
- unstable: the training donors are split into two halves several times and
  every gate is calculated on each half. When the two versions select
  different cells, the gate depends on which donors it was trained on.
- depends on another: gates below an unstable gate, or copying from one.

Method
------
Both halves use the parent populations of the trained model, so a gate is
not marked down for the gates above it. The two versions of a threshold are
applied to the same events and compared by the overlap (F-measure,
2 |A and B| / (|A| + |B|)) of the cells above it and of the cells below it;
the lower of the two counts, because a threshold in the tail of a
distribution changes few cells of its parent however far it moves. Polygon
gates are compared by their populations, again taking the lowest. A
threshold is unstable when its lowest overlap over all splits is under
MIN_OVERLAP. A threshold shared by several gates is tested once.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

import ag_core

MIN_SHARE = 0.001           # smallest share of the parent expected on either side
MIN_PARENT = 1000           # fewest cells of a parent that is judged
N_SPLITS = 10
MIN_OVERLAP = 0.5
MAX_EVENTS = 50_000         # most events of one parent used in the stability check

ONE_SIDED, UNSTABLE, TOO_FEW, DEPENDS = 'one-sided', 'unstable', 'too few events', 'upstream'


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    n = int(a.sum()) + int(b.sum())
    return 1.0 if n == 0 else 2.0 * int(np.sum(a & b)) / n


def calculated_axes(gate_def: dict) -> dict:
    """{'x' / 'y' or 'shape': population its threshold is calculated on, or
    None for the parent} for the parts of a gate that are calculated from
    events: no manual, imported or copied ones."""
    if gate_def.get('gate_type') == 'replicate' or gate_def.get('replicate_of') \
            or gate_def.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
        return {}
    if gate_def.get('gate_type') not in ag_core.THRESHOLD_TYPES:
        return {'shape': None}
    gp, sources = gate_def.get('gate_param') or {}, ag_core.replicate_sources(gate_def)
    out = {}
    for axis in ag_core.threshold_axes(gate_def):
        if gp.get(f'fixed_threshold_{axis}') is not None or gp.get(f'fixed_curve_{axis}'):
            continue
        if axis in sources:
            if not (sources[axis] or {}).get('population'):
                continue
            out[axis] = sources[axis]['population']
        else:
            out[axis] = None
    return out


def _above(gate_def: dict, boundary: dict, axis: str, data, channel_index) -> np.ndarray:
    import ag_outlines
    return ag_outlines.threshold_distance(gate_def, boundary, axis, data, channel_index) >= 0


def _add(status: dict, text: str, flag: str) -> None:
    status['message'] = '; '.join(t for t in (status.get('message'), text) if t)
    status['flag'] = status.get('flag') or flag


# ---------------------------------------------------------------------------
# One-sided thresholds and dependent gates
# ---------------------------------------------------------------------------

def flag_one_sided(gate_defs: list[dict], result, data: np.ndarray, channel_index: dict,
                   gates=None) -> list[str]:
    """Note in the status of a training result the gates with less than
    MIN_SHARE of their parent on one side of a calculated threshold; returns
    their names."""
    by_name = ag_core.gates_by_name(gate_defs)
    out = []
    for name, boundary in result.boundaries.items():
        parent = result.parent_masks[name]
        n = int(parent.sum())
        if name not in by_name or (gates is not None and name not in gates) or n < MIN_PARENT \
                or ag_core.is_shape_boundary(boundary):
            continue
        g = ag_core.effective_gate_def(by_name[name], by_name)
        texts = []
        for axis in calculated_axes(g):
            if axis == 'shape':
                continue
            above = int(np.sum(_above(g, boundary, axis, data, channel_index) & parent))
            fewest = min(above, n - above)
            if fewest < MIN_SHARE * n:
                texts.append(f"only {fewest:,} of {n:,} cells lie "
                             f"{'above' if above == fewest else 'below'} the "
                             f"{ag_core.axis_channel(g, axis)} threshold")
        if texts:
            _add(result.status[name], '; '.join(texts), ONE_SIDED)
            out.append(name)
    return out


def flag_dependents(gate_defs: list[dict], status: dict) -> list[str]:
    """Note the gates that lie below a gate that is unstable or had too few
    events, or take a threshold or reference population from one; returns
    their names."""
    by_name = ag_core.gates_by_name(gate_defs)
    cause: dict[str, str] = {}
    out = []
    for g in ag_core.ordered_gate_defs(gate_defs):
        name, st = g['gate_name'], status.get(g['gate_name'])
        if st is None:
            continue
        if st.get('flag') in (UNSTABLE, TOO_FEW):
            cause[name] = name
            continue
        # A replicated gate shares its origin's settings, not its threshold.
        eff = {**ag_core.effective_gate_def(g, by_name), 'origin_gate': None}
        above = next((cause[d] for d in sorted(ag_core.gate_dependencies(eff, by_name))
                      if d in cause), None)
        if above is None:
            continue
        cause[name] = above
        if not st.get('flag'):
            _add(st, f"depends on gate '{above}' ({status[above]['flag']})", DEPENDS)
            out.append(name)
    return out


# ---------------------------------------------------------------------------
# Stability between donors
# ---------------------------------------------------------------------------

def donor_halves(n: int, n_splits: int = N_SPLITS, seed: int = 0) -> list[np.ndarray]:
    """Up to *n_splits* different ways to split *n* donors into two halves,
    each as a mask of the first half."""
    if n < 2 or n_splits < 1:
        return []
    half, even = n // 2, n % 2 == 0
    rng = np.random.default_rng(seed)
    if math.comb(n, half) <= 2000:
        sets = [s for s in itertools.combinations(range(n), half) if not even or 0 in s]
        if len(sets) > n_splits:
            sets = [sets[i] for i in sorted(rng.choice(len(sets), n_splits, replace=False))]
    else:
        drawn: dict = {}
        while len(drawn) < n_splits:
            s = set(rng.choice(n, half, replace=False).tolist())
            if even and 0 not in s:
                s = set(range(n)) - s
            drawn[tuple(sorted(s))] = None
        sets = list(drawn)
    return [np.isin(np.arange(n), s) for s in sets]


def gate_stability(gate_defs: list[dict], result, data: np.ndarray, channel_index: dict,
                   donors, n_splits: int = N_SPLITS, seed: int = 0, axis_limits: dict | None = None,
                   transforms: dict | None = None, gates=None, stop_check=None, progress=None,
                   tail_fraction: float | None = None) -> list[dict]:
    """Compare every calculated threshold and polygon between halves of the
    training donors (see the module notes).

    result : the GatingResult of the training on *data*.
    donors : donor of each event.
    gates  : names of the gates to test (default all).
    tail_fraction : of the gates without one of their own (ag_core.run_gating).

    Returns rows, least stable first: {'gate', 'gates' (all that share the
    threshold), 'axis', 'channel', 'calculated_on', 'n_events', 'n_splits',
    'overlap' (median), 'overlap_worst', 'flag'}."""
    data, donors = np.asarray(data), np.asarray(donors)
    names = np.unique(donors)
    halves = donor_halves(len(names), n_splits, seed)
    by_name = ag_core.gates_by_name(gate_defs)
    ordered = [g for g in ag_core.ordered_gate_defs(gate_defs)
               if g['gate_name'] in result.parent_masks]
    parts = {g['gate_name']: calculated_axes(ag_core.effective_gate_def(g, by_name)) for g in ordered}
    if not halves:
        return []
    rng = np.random.default_rng(seed)

    def capped(mask):
        rows = np.flatnonzero(mask)
        return rows if len(rows) <= MAX_EVENTS else np.sort(rng.choice(rows, MAX_EVENTS, replace=False))

    parents = {n: capped(result.parent_masks[n]) for n in parts}
    calc = ag_core.GateCalculator(axis_limits, transforms)

    def calculate(chosen):
        """Boundaries of every gate from the donors *chosen*, on the parent
        populations of the trained model."""
        rows = np.isin(donors, chosen)
        there = ag_core.GatingResult(masks={n: {p: m & rows for p, m in masks.items()}
                                            for n, masks in result.masks.items()})
        cache: dict = {}
        for g in ordered:
            name = g['gate_name']
            if stop_check is not None and stop_check():
                raise ag_core.GatingStopped()
            eff = ag_core.effective_gate_def(g, by_name)
            mine = parents[name][rows[parents[name]]]
            try:
                resolved, _why = ag_core.resolve_replicates(
                    eff, data, channel_index, there, by_name, transforms=transforms,
                    axis_limits=axis_limits, cache=cache)
                there.boundaries[name] = {} if resolved is None else calc.calculate(
                    data[mine], resolved, channel_index, trained=there.boundaries, by_name=by_name)
            except ag_core.GatingStopped:
                raise
            except Exception:
                there.boundaries[name] = {}
        return there.boundaries

    halved = []
    for i, half in enumerate(halves):
        if progress is not None:
            progress(i, len(halves))
        with ag_core.model_tail_fraction(tail_fraction):
            halved.append((calculate(names[half]), calculate(names[~half])))

    def compare(name, part):
        g = ag_core.effective_gate_def(by_name[name], by_name)
        source = parts[name][part]
        if source is None:
            rows = parents[name]
        else:
            mask = result.population_mask(*ag_core.split_population_key(source, result.masks))
            rows = capped(mask) if mask is not None else parents[name]
        events, out = data[rows], []
        for a, b in ((x.get(name), y.get(name)) for x, y in halved):
            if not a or not b:
                continue
            if part == 'shape':
                ma, mb = (ag_core.population_masks(g, x, events, channel_index, axis_limits=axis_limits)
                          for x in (a, b))
                out.append(min((overlap(ma[p], mb[p]) for p in ma if p in mb), default=0.0))
            else:
                ma, mb = (_above(g, x, part, events, channel_index) for x in (a, b))
                out.append(min(overlap(ma, mb), overlap(~ma, ~mb)))
        return out, int(len(rows))

    # Thresholds that agree on every half of the donors are one threshold.
    found: dict = {}
    for name, axes in parts.items():
        if gates is not None and name not in gates:
            continue
        for part, source in axes.items():
            g = ag_core.effective_gate_def(by_name[name], by_name)
            on = source or (ag_core.population_key(g['parent_gate'], g.get('parent_popul'))
                            if g.get('parent_gate') else 'all events')
            key = name
            if part != 'shape':
                entries = [next(iter((b.get(name) or {}).values()), {}) for pair in halved for b in pair]
                key = (ag_core.axis_channel(g, part), on, repr([
                    (e.get(f'threshold_{part}'), e.get(f'curve_{part}')) for e in entries]))
            found.setdefault(key, {'gate': name, 'axis': part, 'calculated_on': on, 'gates': []})
            found[key]['gates'].append(name)
    out = []
    for f in found.values():
        values, n = compare(f['gate'], f['axis'])
        g = ag_core.effective_gate_def(by_name[f['gate']], by_name)
        worst = min(values) if values else None
        out.append({**f, 'gates': list(dict.fromkeys(f['gates'])), 'n_events': n,
                    'channel': ' / '.join(ag_core.gate_channels(g)) if f['axis'] == 'shape'
                    else ag_core.axis_channel(g, f['axis']), 'n_splits': len(values),
                    'overlap': float(np.median(values)) if values else None, 'overlap_worst': worst,
                    'flag': TOO_FEW if len(values) < len(halves) else
                    UNSTABLE if worst < MIN_OVERLAP else None})
    return sorted(out, key=lambda r: -1.0 if r['overlap_worst'] is None else r['overlap_worst'])


def note_stability(rows: list[dict], status: dict) -> list[str]:
    """Note the result of gate_stability in the gates' training status;
    returns the names of the unstable gates."""
    out = []
    for r in rows:
        if r['flag'] is None:
            continue
        if r['flag'] == UNSTABLE:
            text = (f"{r['channel']} changes with the training samples used (overlap between halves: median "
                    f"{r['overlap']:.2f}, lowest {r['overlap_worst']:.2f})")
        else:
            text = f"{r['channel']} could not be calculated on every half of the training samples"
        for name in r['gates']:
            if name in status:
                _add(status[name], text, UNSTABLE if r['flag'] == UNSTABLE else TOO_FEW)
                if r['flag'] == UNSTABLE:
                    out.append(name)
    return list(dict.fromkeys(out))
