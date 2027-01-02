"""NOT and AND gates: populations defined by other gates instead of by a boundary.

A NOT gate holds the events of its parent that are outside one or more other
gates, an AND gate the events that are inside several gates at once, each of
which may also be asked for as "outside". Both are FlowKit ``BooleanGate``
objects in the gating strategy, so they are saved in the experiment as
standard GatingML. They have no channels and no boundary: their membership is
worked out from the membership of the gates they refer to, so it follows every
change to those gates, including the ones customised for a sample.

Gate names are unique in a Honeychrome gating strategy, so a gate is referred
to by name. FlowKit also keeps the path of each gate referred to;
``refresh_references`` brings those paths up to date and must be called after
gates were renamed, moved or removed.
"""
import logging

import numpy as np
from flowkit import gates

logger = logging.getLogger(__name__)

ROOT = 'root'


class GateInUseError(ValueError):
    """A gate cannot be removed or moved, because a NOT or AND gate depends on it."""


def is_boolean(gate) -> bool:
    return isinstance(gate, gates.BooleanGate)


def _nodes(gating) -> dict:
    """{gate name: tree node} in hierarchy order, without the root."""
    return {node.name: node for node in gating._gate_tree.descendants}


def _path(node) -> tuple:
    return tuple(ancestor.name for ancestor in node.ancestors)


def _references(node) -> list:
    return [ref['ref'] for ref in node.gate.gate_refs] if is_boolean(node.gate) else []


def members(gate) -> list:
    """[(gate name, inside)] of a NOT or AND gate. ``inside`` is False where
    the population excludes that gate."""
    negate = gate.type == 'not'
    return [(ref['ref'], bool(ref['complement']) == negate) for ref in gate.gate_refs]


def describe(chosen, joiner=' and ') -> str:
    """What a gate with members ``chosen`` ([(gate name, inside)]) holds, in words."""
    inside = [f'"{name}"' for name, is_in in chosen if is_in]
    outside = [f'"{name}"' for name, is_in in chosen if not is_in]
    parts = []
    if inside:
        parts.append('inside ' + joiner.join(inside))
    if outside:
        parts.append('outside ' + joiner.join(outside))
    return 'Events ' + joiner.join(parts)


def descriptions(gating) -> dict:
    """{gate name: what it holds, in words} of every NOT and AND gate."""
    return {name: describe(members(node.gate), ' or ' if node.gate.type == 'or' else ' and ')
            for name, node in _nodes(gating).items() if is_boolean(node.gate)}


def membership(gate, gate_membership: dict):
    """Mask of the events a boolean gate selects, before its parent is applied.
    None when a gate it refers to has no mask in ``gate_membership``."""
    masks = []
    for ref in gate.gate_refs:
        mask = gate_membership.get(ref['ref'])
        if mask is None:
            return None
        mask = np.asarray(mask, dtype=bool)
        masks.append(~mask if ref['complement'] else mask)
    if not masks:
        return None
    if gate.type == 'not':
        return ~masks[0]
    return (np.logical_or if gate.type == 'or' else np.logical_and).reduce(masks)


def evaluation_order(gating) -> list:
    """The gate ids of ``gating.get_gate_ids()``, ordered so that every gate
    follows its parent and the gates it refers to. Without NOT or AND gates
    this is the hierarchy order."""
    nodes = _nodes(gating)
    ordered, seen = [], {ROOT}

    def visit(name):
        if name in seen or name not in nodes:
            return
        seen.add(name)
        node = nodes[name]
        visit(node.parent.name)
        for reference in _references(node):
            visit(reference)
        ordered.append((name, _path(node)))

    for name in nodes:
        visit(name)
    return ordered


def with_requirements(gating, names) -> list:
    """``names`` and every gate needed to evaluate them (the gates above them
    and the gates that NOT and AND gates refer to), in evaluation order.
    Names that are not in the hierarchy are dropped."""
    nodes = _nodes(gating)
    wanted, pending = set(), list(names)
    while pending:
        name = pending.pop()
        if name in wanted or name not in nodes:
            continue
        wanted.add(name)
        pending += [*_path(nodes[name]), *_references(nodes[name])]
    return [name for name, _ in evaluation_order(gating) if name in wanted]


def with_dependents(gating, names) -> list:
    """``names`` and every gate whose events change with them: the gates below
    them and the NOT and AND gates that refer to any of these, in evaluation
    order. Names that are not in the hierarchy come first."""
    nodes = _nodes(gating)
    names = list(dict.fromkeys(names))
    affected = set(names)
    order = evaluation_order(gating)
    for name, path in order:
        if affected.intersection(path) or affected.intersection(_references(nodes[name])):
            affected.add(name)
    return [name for name in names if name not in nodes] + [name for name, _ in order if name in affected]


def gates_referring_to(gating, name) -> list:
    """Names of the NOT and AND gates that refer directly to ``name``, or to a
    quadrant of it when it is a quadrant gate."""
    nodes = _nodes(gating)
    if name not in nodes:
        return []
    targets = {name}
    if isinstance(nodes[name].gate, gates.QuadrantGate):
        targets.update(child.name for child in nodes[name].children)
    return [other for other, node in nodes.items() if targets.intersection(_references(node))]


def refresh_references(gating):
    """Bring the gate paths held by NOT and AND gates, and FlowKit's graph of
    the gates, up to date with the hierarchy."""
    nodes = _nodes(gating)
    for node in nodes.values():
        if not is_boolean(node.gate):
            continue
        for ref in node.gate.gate_refs:
            if ref['ref'] in nodes:
                ref['path'] = _path(nodes[ref['ref']])
            else:
                logger.warning(f'Gate "{node.name}" refers to "{ref["ref"]}", which does not exist')
    gating._rebuild_dag()
    gating.clear_cache()


def available_members(gating, editing=None) -> list:
    """Names of the gates a NOT or AND gate can refer to, in hierarchy order.
    A quadrant gate is left out, as its quadrants are the populations. So are
    the gate being edited and every gate that depends on it."""
    excluded = set(with_dependents(gating, [editing])) if editing else set()
    return [name for name, node in _nodes(gating).items()
            if name not in excluded and not isinstance(node.gate, gates.QuadrantGate)]


def available_parents(gating, chosen) -> list:
    """The populations a gate with members ``chosen`` ([(gate name, inside)])
    can be placed under, the closest first: the gates that contain all of its
    members, up to the root."""
    nodes = _nodes(gating)
    chosen = [(name, inside) for name, inside in chosen if name in nodes]
    if not chosen:
        return [ROOT]
    lines = []
    for name, inside in chosen:
        # an excluded gate cannot hold the population, and a single gate is never its own parent
        itself = (name,) if inside and len(chosen) > 1 else ()
        lines.append(_path(nodes[name]) + itself)
    shared = []
    for level in zip(*lines):
        if len(set(level)) > 1:
            break
        shared.append(level[0])
    return [name for name in reversed(shared)
            if name == ROOT or not isinstance(nodes[name].gate, gates.QuadrantGate)]


def _parent_node(gating, parent):
    return gating._gate_tree if parent == ROOT else gating._get_gate_node(parent)


def _definition(gating, chosen) -> tuple:
    """FlowKit's (type, gate references) for [(gate name, inside)]."""
    nodes = _nodes(gating)
    missing = [name for name, _ in chosen if name not in nodes]
    if missing or not chosen:
        raise ValueError(f'These gates do not exist: {", ".join(missing)}' if missing else 'Choose at least one gate.')
    if len(chosen) == 1 and not chosen[0][1]:
        return 'not', [{'ref': chosen[0][0], 'path': _path(nodes[chosen[0][0]]), 'complement': False}]
    return 'and', [{'ref': name, 'path': _path(nodes[name]), 'complement': not inside} for name, inside in chosen]


def add_boolean_gate(gating, name, chosen, parent=None):
    """Add a NOT or AND gate called ``name``.

    chosen : [(gate name, inside)]: the gates the events must be inside or outside.
    parent : gate it is placed under; by default the closest gate that
             contains every gate in ``chosen``.
    """
    if name == ROOT or gating.find_matching_gate_paths(name):
        raise ValueError(f'"{name}" already exists.')
    bool_type, references = _definition(gating, chosen)
    node = _parent_node(gating, parent or available_parents(gating, chosen)[0])
    path = (ROOT,) if node is gating._gate_tree else _path(node) + (node.name,)
    gating.add_gate(gates.BooleanGate(name, bool_type, references), gate_path=path)
    gating.clear_cache()


def update_boolean_gate(gating, name, chosen, parent):
    """Change what the NOT or AND gate ``name`` refers to and where it is
    placed. The gates below it are kept."""
    dependents = set(with_dependents(gating, [name]))
    circular = [other for other in [*(member for member, _ in chosen), parent] if other in dependents]
    if circular:
        raise GateInUseError(f'"{circular[0]}" depends on "{name}", so "{name}" cannot be made from it.')
    bool_type, references = _definition(gating, chosen)
    node = gating._get_gate_node(name)
    node.gate.type, node.gate.gate_refs = bool_type, references
    node.parent = _parent_node(gating, parent)
    refresh_references(gating)


def remove_with_dependents(gating, name) -> list:
    """Remove a gate, the gates below it, and the NOT and AND gates that refer
    to any of them with the gates below those. Returns the names removed."""
    removed = with_dependents(gating, [name])
    for other in reversed(removed):
        node = _nodes(gating).get(other)
        if node is not None and is_boolean(node.gate):
            gating.remove_gate(other)
    if gating.find_matching_gate_paths(name):
        gating.remove_gate(name)
    return removed


def replace_gate(gating, gate, gate_path):
    """Put ``gate`` under ``gate_path`` in place of any gate of the same name.
    The gates below the old one are removed, unless a NOT or AND gate refers to
    it: then only its boundary and position change."""
    name = gate.gate_name
    if gates_referring_to(gating, name) and gate_path[-1] not in with_dependents(gating, [name]):
        node = gating._get_gate_node(name)
        node.gate, node.gate_type = gate, type(gate).__name__
        node.custom_gates.clear()
        node.parent = _parent_node(gating, gate_path[-1])
        refresh_references(gating)
        return
    if gating.find_matching_gate_paths(name):
        remove_with_dependents(gating, name)
    gating.add_gate(gate, gate_path=gate_path)


def in_use_message(gating, names) -> str:
    """Why the gates ``names`` cannot be deleted; empty when nothing refers to them."""
    lines = []
    for name in names:
        users = ', '.join(f'"{user}"' for user in gates_referring_to(gating, name))
        if users:
            lines.append(f'"{name}" is used by {users}.')
    if not lines:
        return ''
    return '\n'.join(lines) + '\n\nDelete or edit the NOT and AND gates that use it first.'


def remove_boolean_gate(gating, name) -> str:
    """Remove a NOT or AND gate and place the gates below it under its parent.
    Returns the name of that parent."""
    message = in_use_message(gating, [name])
    if message:
        raise GateInUseError(message)
    parent = gating._get_gate_node(name).parent.name
    gating.remove_gate(name, keep_children=True)
    refresh_references(gating)
    return parent


def suggested_name(gating, chosen) -> str:
    """A free gate name that says what the members ``chosen`` select."""
    inside = ' and '.join(name for name, is_in in chosen if is_in)
    outside = ' or '.join(name for name, is_in in chosen if not is_in)
    name = f'{inside} not {outside}' if inside and outside else inside or f'Not {outside}'
    candidate, n = name, 2
    while candidate == ROOT or gating.find_matching_gate_paths(candidate):
        candidate, n = f'{name} ({n})', n + 1
    return candidate
