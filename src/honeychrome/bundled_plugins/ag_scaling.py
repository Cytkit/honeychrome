"""
ag_scaling.py — the axis widths of a model's first training
===========================================================
Debris, doublets and dead cells spread far below zero, so widths set from
every event come out much too wide on some channels. gated_widths therefore
sets them in the order the cells are gated:

  1. the scatter gates are calculated (scatter axes are linear);
  2. the viability dye gets its width from the cells they leave;
  3. the viability gate is calculated on that axis;
  4. every other channel gets its width from the viable cells.

AutoGating's auto.transform() does the same (scaling.events in R).
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

import ag_core

# Fewest gated events that widths are set from (ag.defaults$scaling.min.events
# in AutoGating); with fewer, every event is used.
MIN_EVENTS = 1000


def _without_anchor_flags(gate_defs: list[dict]) -> list[dict]:
    """Copies of *gate_defs* in which no population is marked as the anchor:
    the user's anchor may lie below gates on markers without a width yet."""
    gate_defs = deepcopy(gate_defs)
    for g in gate_defs:
        for meta in (g.get('populations') or {}).values():
            (meta or {}).pop(ag_core.ANCHOR_FLAG, None)
    return gate_defs


def gates_leading_to(gate_defs: list[dict], name: str) -> list[dict]:
    """The gate *name* and every gate it depends on."""
    by_name = ag_core.gates_by_name(gate_defs)
    found, open_ = set(), {name}
    while open_:
        found |= open_
        open_ = {d for n in open_ for d in ag_core.gate_dependencies(by_name[n], by_name) if d in by_name} - found
    return [g for g in gate_defs if g.get('gate_name') in found]


def gated_widths(events, sizes, channels, transforms: dict, gate_defs: list[dict], fit,
                 viability=(), tissue=None, stop_check=None, tail_fraction=None) -> tuple:
    """Set the widths of *transforms* from the viable cells of *events*.

    events     : pooled untransformed events, one column per channel of
                 *channels*; *sizes* the number of events of each sample, in
                 pooling order.
    transforms : {channel: Transform}, changed in place by *fit*.
    gate_defs  : the model's gates; their boundaries are not kept.
    fit        : fit(events, sizes, channels) sets the widths of those
                 channels from those events.
    viability  : channels labelled as a viability stain, besides those whose
                 dye is one.

    Returns (population, share of the events in it), or (None, 1.0) when the
    widths come from every event because the model has no scatter or
    viability gate or it leaves too few cells."""
    sizes = np.asarray(sizes, dtype=int)
    sample = np.repeat(np.arange(len(sizes)), sizes)
    index = {ch: i for i, ch in enumerate(channels)}

    def fit_on(mask, chosen):
        kept = events if mask is None else events[mask]
        n = sizes if mask is None else np.bincount(sample[mask], minlength=len(sizes))
        if chosen:
            fit(kept[:, [index[ch] for ch in chosen]], n, chosen)

    def calculate(gates, done=None):
        used = sorted({ch for g in gates for ch in ag_core.referenced_channels(g) if ch in index})
        columns = ag_core.transform_columns(events[:, [index[ch] for ch in used]], used, transforms)
        limits = {ch: tuple(map(float, transforms[ch].limits[:2])) for ch in used
                  if ch in transforms and getattr(transforms[ch], 'limits', None) is not None}
        return ag_core.train_boundaries(gates, columns, {ch: i for i, ch in enumerate(used)}, done=done,
                                        axis_limits=limits, transforms=transforms, tissue=tissue, sample=sample,
                                        stop_check=stop_check, tail_fraction=tail_fraction)

    anchor = ag_core.anchor_population(_without_anchor_flags(gate_defs), viability)
    fitted = []
    if anchor is not None:
        by_name = ag_core.gates_by_name(gate_defs)
        name, population = ag_core.split_population_key(anchor, by_name)
        chain = gates_leading_to(gate_defs, name)
        dyes = ag_core.viability_channels(channels) | set(viability)
        fitted = [ch for ch in channels if ch in dyes and ch in ag_core.referenced_channels(by_name[name])]
        done = None
        if fitted:
            above = [g for g in chain if g['gate_name'] != name]
            before = None
            if above:
                result = calculate(above)
                done = result.boundaries
                parent = by_name[name].get('parent_gate')
                if parent:
                    before = result.population_mask(parent, by_name[name].get('parent_popul'))
            if before is not None and before.sum() < MIN_EVENTS:
                before = None
            fit_on(before, fitted)
        inside = calculate(chain, done).population_mask(name, population)
        if inside is not None and inside.sum() >= MIN_EVENTS:
            fit_on(inside, [ch for ch in channels if ch not in fitted])
            return population, float(inside.mean())
    fit_on(None, [ch for ch in channels if ch not in fitted])
    return None, 1.0
