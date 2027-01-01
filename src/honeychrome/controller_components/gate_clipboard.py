"""
gate_clipboard.py — copy and paste of gates on the Raw Data and Unmixed Data tabs
=================================================================================
Gates are copied from the gating hierarchy or from a plot, alone or with every
gate below them, and pasted into any population of the same tab. A pasted gate
keeps its channels, shape and position, and its per-sample versions. It is
independent of the gate it was copied from.

Gate names, and the names of the four quadrants of a quadrant gate, are unique
in a hierarchy: statistics, lookup tables and plots refer to gates by name. A
copy whose name is in use is named after the population it is pasted into.

A NOT or AND gate is defined by other gates. Its copy refers to the copies of
those that were copied with it, and to the originals of the others.

Each tab has its own clipboard, kept with the data for its plots, so opening
another experiment empties it.
"""

import logging
from copy import deepcopy
from dataclasses import dataclass, field

from PySide6.QtCore import QObject, Slot

from honeychrome.controller_components import boolean_gates
from honeychrome.controller_components.functions import gate_channels
from honeychrome.controller_components.per_sample_gating_functions import install_custom_gate

logger = logging.getLogger(__name__)

CLIPBOARD_KEY = 'gate_clipboard'
COPY_PASTE_MODES = ('raw', 'unmixed')     # plots of other modes, such as a plugin's, do not offer it


@dataclass
class CopiedGate:
    gate: object
    ancestors: tuple        # names from the root down to the parent, when copied
    source: str             # the population the copied gates were taken from
    nested: bool            # its parent (or the quadrant gate that owns it) was copied too
    sample_gates: dict = field(default_factory=dict)   # {sample: its own version of the gate}

    @property
    def name(self):
        return self.gate.gate_name


@dataclass
class GateClipboard:
    gates: list             # CopiedGate, each after its parent and the gates it refers to

    @property
    def label(self):
        """The copied gates in a few words, for menus and messages."""
        tops = [g for g in self.gates if not g.nested]
        below = len(self.gates) - len(tops)
        text = f"'{tops[0].name}'" if len(tops) == 1 else f'{len(tops)} gates'
        return f'{text} and {below} below' if below else text


def is_quadrant(gating, name):
    """True for one of the four populations of a quadrant gate, which has no
    shape of its own."""
    paths = gating.find_matching_gate_paths(name)
    return bool(paths) and gating._get_gate_node(name, paths[0]).gate_type == 'Quadrant'


def can_paste(gating, clipboard, target):
    """Whether the copied gates can go below population *target*: the root, an
    ordinary gate or a single quadrant, but not the quadrant gate that owns the
    quadrants. A gate does not go into itself, where it would hold every event."""
    if clipboard is None or [g.name for g in clipboard.gates if not g.nested] == [target]:
        return False
    if target == 'root':
        return True
    paths = gating.find_matching_gate_paths(target)
    return bool(paths) and gating._get_gate_node(target, paths[0]).gate_type != 'QuadrantGate'


def has_gates_below(gating, name):
    return any(name in path and gating._get_gate_node(gate, path).gate_type != 'Quadrant'
               for gate, path in gating.get_gate_ids())


def copy_gates(gating, names, below=False, sample_gates=None):
    """A GateClipboard with the named gates and, with *below*, every gate
    under them. *sample_gates* is {sample: {gate name: gate}}. None when none
    of the names is a gate that can be copied."""
    ids = boolean_gates.evaluation_order(gating)
    wanted = {name for name, path in ids
              if gating._get_gate_node(name, path).gate_type != 'Quadrant'
              and (name in names or (below and set(path) & set(names)))}
    copied = []
    for name, path in ids:
        if name not in wanted:
            continue
        # the parent of a gate below a quadrant is copied when its quadrant gate is
        parent_is_quadrant = path[-1] != 'root' and gating._get_gate_node(path[-1], path[:-1]).gate_type == 'Quadrant'
        owner = path[-2] if parent_is_quadrant else path[-1]
        own = {sample: deepcopy(gates[name]) for sample, gates in (sample_gates or {}).items() if name in gates}
        source = next((above for above, gate in zip(path, path[1:]) if gate in wanted), path[-1])
        copied.append(CopiedGate(deepcopy(gating._get_gate_node(name, path).gate), path, source, owner in wanted, own))
    return GateClipboard(copied) if copied else None


def _numbered(name, taken):
    """*name*, followed by the first free number if it is in use."""
    if name not in taken:
        return name
    number = 2
    while f'{name} {number}' in taken:
        number += 1
    return f'{name} {number}'


def name_in_population(name, population, taken):
    """The name for a new gate or quadrant *name* in *population*: unchanged
    if free, otherwise with the population added."""
    return _numbered(f'{name} ({population})' if name in taken else name, taken)


def name_for_copy(name, copied, target, taken):
    """The name for *name*, a copied gate or one of its quadrants, in
    population *target*. It is unchanged if free. Otherwise the target is
    added, in place of the one added by an earlier paste, or a number when the
    copy stays in the population it came from."""
    if name not in taken:
        return name
    base = name
    for ancestor in copied.ancestors:
        base = base.removesuffix(f' ({ancestor})') or base
    return _numbered(f'{base} ({target})' if target != copied.source else name, taken)


def quadrant_signs(quadrant):
    """Whether a quadrant is on the positive side of the x and y dividers."""
    return tuple(quadrant.get_divider_range(ref)[0] is not None for ref in ('xdiv', 'ydiv'))


def _rename_quadrants(gate, names):
    for quadrant in gate.quadrants.values():
        quadrant.id = names.get(quadrant.id, quadrant.id)
    gate.quadrants = {q.id: q for q in gate.quadrants.values()}


def separate_quadrant_names(gating, sample_gates=None):
    """Give quadrants that share their names with those of another quadrant
    gate names of their own, as an experiment saved with such gates shows the
    counts of one of them for both.

    One gate keeps the names: that with gates below its quadrants, else the
    one nearest the root, else the first. Everything that refers to the
    quadrants by name, such as plots, stays with it. The quadrants of the
    others are named after their population, in *gating* and in *sample_gates*
    ({sample: {gate name: gate}}).

    Returns [(quadrant gate, population, {old name: new name})] of the
    renamed ones.
    """
    nodes = [node for node in gating._gate_tree.descendants if node.gate_type == 'QuadrantGate']
    nodes.sort(key=lambda node: (not any(quadrant.children for quadrant in node.children), node.depth))
    taken = {'root'} | {name for name, _path in gating.get_gate_ids()}
    kept, renamed = set(), []
    for node in nodes:
        name, population = node.name, node.parent.name
        quadrants = list(node.gate.quadrants)
        if not kept & set(quadrants):
            kept.update(quadrants)
            continue
        new_names = {}
        for quadrant in quadrants:
            new_names[quadrant] = name_in_population(quadrant, population, taken)
            taken.add(new_names[quadrant])
            path = tuple(ancestor.name for ancestor in node.path)
            gating.rename_gate(quadrant, new_names[quadrant], gate_path=path)
        for gates in (sample_gates or {}).values():
            if name in gates:
                _rename_quadrants(gates[name], new_names)
        renamed.append((name, population, new_names))
    return renamed


def swap_axes(gate):
    """Exchange the x and y axes of a two-channel gate, in place. It holds
    the same events, drawn on a plot with its axes the other way round."""
    first, second = gate.dimensions
    gate.dimensions = [second, first]
    if gate.gate_type == 'PolygonGate':
        gate.vertices = [(y, x) for x, y in gate.vertices]
    elif gate.gate_type == 'EllipsoidGate':
        gate.coordinates = gate.coordinates[::-1]
        gate.covariance_matrix = gate.covariance_matrix[::-1, ::-1]
    elif gate.gate_type == 'QuadrantGate':
        first.id, second.id = second.id, first.id
        for quadrant in gate.quadrants.values():
            ranges = quadrant._divider_ranges
            ranges[first.id], ranges[second.id] = ranges[second.id], ranges[first.id]


def _plot_channels(plot):
    keys = {'hist1d': ('channel_x',), 'hist2d': ('channel_x', 'channel_y')}.get(plot['type'], ())
    return [plot[k] for k in keys]


def _plot_for_gate(plots, parent, channels, preferred=None):
    """The plot of population *parent* to draw a gate on *channels* on, or
    None: *preferred* if it can show it, then a plot with the same axes, then
    one with its axes the other way round."""
    shown = [p for p in plots if p['source_gate'] == parent and _plot_channels(p)]
    if preferred is not None and any(p is preferred for p in shown) and \
            sorted(_plot_channels(preferred)) == sorted(channels):
        return preferred
    for wanted in (list(channels), list(channels)[::-1]):
        for plot in shown:
            if _plot_channels(plot) == wanted:
                return plot
    return None


@dataclass
class PasteResult:
    names: list = field(default_factory=list)          # every new gate, parents before children
    tops: list = field(default_factory=list)           # the new gates directly below the target
    skipped: list = field(default_factory=list)        # copied gates that could not be pasted
    changed_plots: list = field(default_factory=list)  # plots that show a new gate
    new_plots: list = field(default_factory=list)      # plot definitions to add
    sample_gates: dict = field(default_factory=dict)   # {sample: {new gate name: gate}}


def _references_of_copy(gating, gate, new_names, skipped):
    """The gate references for the copy of a NOT or AND gate: the copies of the
    gates that were copied with it, and the originals of the others. None when
    one of them was not pasted or no longer exists."""
    references = []
    for ref in gate.gate_refs:
        name = ref['ref']
        paths = gating.find_matching_gate_paths(name)
        if name in new_names:
            full_path = new_names[name]
        elif name in skipped or not paths:
            return None
        else:
            full_path = tuple(paths[0]) + (name,)
        references.append({**ref, 'ref': full_path[-1], 'path': full_path[:-1]})
    return references


def paste_gates(gating, clipboard, target, plots, channels, preferred_plot=None):
    """Add the gates of *clipboard* to *gating* below population *target*.

    Gates keep their arrangement: those copied with their parent go below the
    copy of that parent. Each is added to the child gates of a plot of its new
    parent on the same channels; where there is none, a plot is defined in the
    result for the caller to add. A NOT or AND gate is not drawn on a plot.
    Gates on channels that are not in *channels*, and NOT and AND gates that
    refer to a gate that is missing, are left out with the gates below them.
    """
    result = PasteResult()
    taken = {'root'} | {name for name, _path in gating.get_gate_ids()}
    target_path = () if target == 'root' else tuple(gating.find_matching_gate_paths(target)[0])
    target_path += (target,)
    new_names = {}      # {copied gate or quadrant: (new name, its path)}

    for copied in clipboard.gates:
        parent = copied.ancestors[-1]
        on_channels = gate_channels(copied.gate)
        is_boolean = boolean_gates.is_boolean(copied.gate)
        references = _references_of_copy(gating, copied.gate, new_names, result.skipped) if is_boolean else None
        if not (references or on_channels) or not set(on_channels) <= set(channels) or \
                (copied.nested and parent not in new_names):
            result.skipped.append(copied.name)
            continue
        path = new_names[parent] if copied.nested else target_path

        name = name_for_copy(copied.name, copied, target, taken)
        taken.add(name)
        gate = deepcopy(copied.gate)
        versions = [gate] + [deepcopy(g) for g in copied.sample_gates.values()]
        if gate.gate_type == 'QuadrantGate':
            quadrant_names = {}
            for quadrant in gate.quadrants:
                quadrant_names[quadrant] = name_for_copy(quadrant, copied, target, taken)
                taken.add(quadrant_names[quadrant])
                new_names[quadrant] = path + (name, quadrant_names[quadrant])
        else:
            new_names[copied.name] = path + (name,)

        result.names.append(name)
        if not copied.nested:
            result.tops.append(name)
        if is_boolean:
            gate.gate_name, gate.gate_refs = name, references
            gating.add_gate(gate, gate_path=path)
            continue

        plot = _plot_for_gate(list(plots) + result.new_plots, path[-1], on_channels, preferred_plot)
        if plot is None:
            plot = {'type': 'hist2d' if len(on_channels) == 2 else 'hist1d', 'channel_x': on_channels[0]}
            if len(on_channels) == 2:
                plot['channel_y'] = on_channels[1]
            plot.update(source_gate=path[-1], child_gates=[])
            result.new_plots.append(plot)
        elif not any(p is plot for p in result.changed_plots + result.new_plots):
            result.changed_plots.append(plot)
        swapped = _plot_channels(plot) != list(on_channels)

        for version in versions:
            version.gate_name = name
            if version.gate_type == 'QuadrantGate':
                _rename_quadrants(version, quadrant_names)
            if swapped:
                swap_axes(version)
        gating.add_gate(gate, gate_path=path)
        plot['child_gates'].append(name)
        for sample, version in zip(copied.sample_gates, versions[1:]):
            result.sample_gates.setdefault(sample, {})[name] = version
    return result


class GateCopyPaste(QObject):
    """Carries out the copy and paste requests of the plots and gating
    hierarchies on the experiment open in *controller*."""

    def __init__(self, controller, bus, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.bus = bus
        bus.copyGatesRequested.connect(self.copy)
        bus.pasteGatesRequested.connect(self.paste)

    def _data(self, mode):
        return self.controller.data_for_cytometry_plots_raw if mode == 'raw' \
            else self.controller.data_for_cytometry_plots_unmixed

    def _sample_gates(self, mode, gating):
        """Every sample's own versions of gates, with the loaded sample's
        taken from the hierarchy, where edits on the plots land first."""
        stored = self.controller.custom_sample_gates.get(mode, {})
        out = {sample: dict(gates) for sample, gates in stored.items()}
        shown = self.controller.current_sample_path
        for name in out.get(shown, {}):
            if gating.find_matching_gate_paths(name) and gating.is_custom_gate(shown, name):
                out[shown][name] = gating.get_gate(name, sample_id=shown)
        return out

    @Slot(str, list, bool)
    def copy(self, mode, names, below):
        data = self._data(mode)
        clipboard = copy_gates(data['gating'], names, below, self._sample_gates(mode, data['gating']))
        if clipboard is None:
            self.bus.statusMessage.emit('There is no gate to copy.')
            return
        data[CLIPBOARD_KEY] = clipboard
        self.bus.statusMessage.emit(f'Copied {clipboard.label}. Paste on a plot, or on a population in the '
                                    f'gating hierarchy.')

    @Slot(str, str, int)
    def paste(self, mode, target, plot_index):
        """Paste into population *target*; *plot_index* is the plot pasted on,
        or -1 for a paste in the gating hierarchy."""
        data = self._data(mode)
        gating, plots, clipboard = data['gating'], data['plots'], data.get(CLIPBOARD_KEY)
        if clipboard is None:
            self.bus.statusMessage.emit('There are no copied gates to paste.')
            return
        if not can_paste(gating, clipboard, target):
            self.bus.statusMessage.emit(f"{clipboard.label} cannot be pasted into '{target}'. "
                                        f'Choose another population.')
            return

        preferred = plots[plot_index] if 0 <= plot_index < len(plots) else None
        result = paste_gates(gating, clipboard, target, plots, data['pnn'], preferred)
        logger.info(f'GateCopyPaste: pasted {result.names} into {mode} {target!r}, skipped {result.skipped}')
        if result.names:
            self._install_sample_gates(mode, gating, result.sample_gates)
            self._announce(mode, plots, result)
            n_plots = len(result.new_plots)
            added = f', with {n_plots} new plot{"" if n_plots == 1 else "s"}' if n_plots else ''
            pasted = f"'{result.names[0]}'" if len(result.names) == 1 else f'{len(result.names)} gates'
            self.bus.statusMessage.emit(f"Pasted {pasted} into '{target}'{added}.")
        if result.skipped:
            n = len(result.skipped)
            self.bus.warningMessage.emit(
                f'{n} copied gate{" was" if n == 1 else "s were"} not pasted. Only gates drawn on channels that are '
                f'in the data can be pasted, with the gates below them. A NOT or AND gate also needs the gates '
                f'it refers to.')

    def _install_sample_gates(self, mode, gating, sample_gates):
        stored = self.controller.custom_sample_gates.setdefault(mode, {})
        for sample, gates in sample_gates.items():
            stored.setdefault(sample, {}).update(gates)
            if sample == self.controller.current_sample_path:
                for name, gate in gates.items():
                    install_custom_gate(gating, name, gate, sample)

    def _announce(self, mode, plots, result):
        """Draw the new gates, calculate them, then add the new plots, which
        need the populations they show to have been calculated."""
        for index, plot in enumerate(plots):
            if any(p is plot for p in result.changed_plots):
                self.bus.updateRois.emit(mode, index)
        self.bus.updateSourceChildGates.emit(mode, result.names[0])
        for name in result.tops:
            self.bus.changedGatingHierarchy.emit(mode, name)
        for plot in result.new_plots:
            plots.append(plot)
            self.bus.showNewPlot.emit(mode)
        if result.sample_gates:
            self.controller.refresh_custom_gates_on_current_tab_for_current_sample(mode)
