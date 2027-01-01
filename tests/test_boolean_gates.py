"""NOT and AND gates: their events, their place in the hierarchy, and what
happens to them when the gates they refer to change."""
from copy import deepcopy

import flowkit as fk
import numpy as np
import pytest
from flowkit import gates

from honeychrome.controller_components import boolean_gates as bg
from honeychrome.controller_components.functions import (
    apply_gates_in_place, calc_stats, define_quad_gates, define_range_gate, gate_lookup_tables,
    prune_gating_to_channels)
from honeychrome.controller_components.gml_functions_mod_from_flowkit import from_gml, to_gml
from honeychrome.controller_components.per_sample_gating_functions import SampleGating, install_custom_gate
from honeychrome.controller_components.spectral_functions import gate_event_mask
from honeychrome.controller_components.transform import Transform

PNN = ['A', 'B', 'C']


@pytest.fixture
def transforms():
    out = {}
    for channel in PNN:
        out[channel] = Transform()
        out[channel].set_transform(id=0, limits=[0, 1])
    return out


@pytest.fixture
def events(transforms):
    top = transforms['A'].xform.inverse(np.array([1.0]))[0]
    return np.random.default_rng(0).uniform(0, top, (4000, 3))


def range_gate(name, channel, low, high, transforms):
    return gates.RectangleGate(name, dimensions=[define_range_gate(low, high, channel, transforms)])


@pytest.fixture
def gating(transforms):
    """Cells (A) holds B+ and C+; B+ holds Deep; Q splits every event by A and B."""
    gs = fk.GatingStrategy()
    for channel in PNN:
        gs.transformations[channel] = transforms[channel].xform
    gs.add_gate(range_gate('Cells', 'A', 0.1, 0.8, transforms), ('root',))
    gs.add_gate(range_gate('B+', 'B', 0.5, 1.0, transforms), ('root', 'Cells'))
    gs.add_gate(range_gate('C+', 'C', 0.4, 1.0, transforms), ('root', 'Cells'))
    gs.add_gate(range_gate('Deep', 'C', 0.6, 1.0, transforms), ('root', 'Cells', 'B+'))
    dividers, quadrants = define_quad_gates(0.5, 0.5, 'A', 'B', transforms)
    gs.add_gate(gates.QuadrantGate('Q', dividers, quadrants), ('root',))
    return gs


def data_for(gating, transforms, events):
    tables = {}
    for name, path in gating.get_gate_ids():
        if gating._get_gate_node(name, path).gate_type != 'Quadrant':
            tables.update(gate_lookup_tables(gating.get_gate(name), name, transforms))
    return {'event_data': events, 'pnn': PNN, 'transformations': transforms, 'lookup_tables': tables,
            'gating': gating, 'gate_membership': {'root': np.ones(len(events), dtype=bool)}}


def memberships(gating, transforms, events):
    data = data_for(gating, transforms, events)
    apply_gates_in_place(data, [name for name, _ in gating.get_gate_ids()])
    return data['gate_membership']


def names(gating):
    return [name for name, _ in gating.get_gate_ids()]


def test_not_and_and_hold_the_expected_events(gating, transforms, events):
    bg.add_boolean_gate(gating, 'Not B+', [('B+', False)])
    bg.add_boolean_gate(gating, 'B+ and C+', [('B+', True), ('C+', True)])
    bg.add_boolean_gate(gating, 'B+ only', [('B+', True), ('C+', False)])
    bg.add_boolean_gate(gating, 'Neither', [('B+', False), ('C+', False)])
    m = memberships(gating, transforms, events)
    np.testing.assert_array_equal(m['Not B+'], m['Cells'] & ~m['B+'])
    np.testing.assert_array_equal(m['B+ and C+'], m['B+'] & m['C+'])
    np.testing.assert_array_equal(m['B+ only'], m['B+'] & ~m['C+'])
    np.testing.assert_array_equal(m['Neither'], m['Cells'] & ~m['B+'] & ~m['C+'])
    parts = m['B+ and C+'].sum() + m['B+ only'].sum() + m['Neither'].sum() + (m['C+'] & ~m['B+']).sum()
    assert parts == m['Cells'].sum()
    assert all(0 < m[k].sum() < m['Cells'].sum() for k in ('Not B+', 'B+ and C+', 'B+ only', 'Neither'))


def test_statistics_use_the_parent_of_the_gate(gating, transforms, events):
    bg.add_boolean_gate(gating, 'Not B+', [('B+', False)])
    data = data_for(gating, transforms, events)
    apply_gates_in_place(data, names(gating))
    stats = calc_stats(data)
    assert stats['Not B+']['p_gate_parent'] + stats['B+']['p_gate_parent'] == pytest.approx(1)


def test_gate_evaluated_after_the_gates_it_refers_to(gating, transforms, events):
    """A NOT gate high in the hierarchy can come before the gates it excludes."""
    bg.add_boolean_gate(gating, 'First', [('Deep', False)], parent='root')
    gating._get_gate_node('First').parent = None
    nodes = list(gating._gate_tree.children)
    first = bg.gates.BooleanGate('First', 'not', [{'ref': 'Deep', 'path': ('root', 'Cells', 'B+'), 'complement': False}])
    gating.add_gate(first, ('root',))
    gating._gate_tree.children = [gating._gate_tree.children[-1], *nodes]
    assert names(gating)[0] == 'First'
    m = memberships(gating, transforms, events)
    np.testing.assert_array_equal(m['First'], ~m['Deep'])


def test_hierarchy_order_is_unchanged_without_boolean_gates(gating):
    assert bg.evaluation_order(gating) == gating.get_gate_ids()


def test_same_events_as_flowkit(gating, transforms, events):
    gating.remove_gate('Q')  # FlowKit cannot report plain gates and quadrant gates together
    bg.add_boolean_gate(gating, 'Not B+', [('B+', False)])
    bg.add_boolean_gate(gating, 'Mix', [('Deep', False), ('C+', True)])
    m = memberships(gating, transforms, events)
    result = gating.gate_sample(fk.Sample(events, channel_labels=PNN, sample_id='s'))
    for name in ('Not B+', 'Mix'):
        # the lookup tables place a boundary on a bin edge, so a few events beside it may differ
        assert np.mean(result.get_gate_membership(name) != m[name]) < 0.01


@pytest.mark.parametrize('chosen, parents', [
    ([('B+', False)], ['Cells', 'root']),
    ([('B+', True), ('C+', True)], ['Cells', 'root']),
    ([('Cells', True), ('Deep', False)], ['Cells', 'root']),
    ([('B+', False), ('Deep', False)], ['Cells', 'root']),
    ([('A+ B+', False), ('A+ B-', False)], ['root']),
    ([('A+ B+', True), ('Cells', True)], ['root']),
])
def test_available_parents(gating, chosen, parents):
    assert set(name for name, _ in chosen) <= set(names(gating))
    assert bg.available_parents(gating, chosen) == parents


def test_survives_saving_and_loading(gating, transforms, events):
    bg.add_boolean_gate(gating, 'Not B+', [('B+', False)])
    bg.add_boolean_gate(gating, 'Mix', [('A+ B+', False), ('C+', True)])
    gating.add_gate(range_gate('Below', 'C', 0.2, 0.9, transforms), ('root', 'Cells', 'Not B+'))
    bg.add_boolean_gate(gating, 'Not below', [('Below', False)])
    loaded = from_gml(to_gml(gating))
    assert sorted(loaded.get_gate_ids()) == sorted(gating.get_gate_ids())
    before, after = (memberships(g, transforms, events) for g in (gating, loaded))
    for name in names(gating):
        if name != 'Q':
            np.testing.assert_array_equal(before[name], after[name])
    assert bg.members(loaded.get_gate('Mix')) == [('A+ B+', False), ('C+', True)]


def test_rename_and_move_keep_the_reference(gating, transforms, events):
    bg.add_boolean_gate(gating, 'Not deep', [('Deep', False)])
    before = memberships(gating, transforms, events)['Not deep']
    for old, new in (('Cells', 'Leukocytes'), ('Deep', 'Deeper')):
        gating.rename_gate(old, new)
        bg.refresh_references(gating)
    reference = gating.get_gate('Not deep').gate_refs[0]
    assert (reference['ref'], reference['path']) == ('Deeper', ('root', 'Leukocytes', 'B+'))
    np.testing.assert_array_equal(memberships(gating, transforms, events)['Not deep'], before)
    assert from_gml(to_gml(gating)).get_gate('Not deep').gate_refs[0]['ref'] == 'Deeper'


def test_dependents_and_requirements(gating, transforms):
    bg.add_boolean_gate(gating, 'Not deep', [('Deep', False)])
    gating.add_gate(range_gate('Below', 'C', 0.2, 0.9, transforms), ('root', 'Cells', 'B+', 'Not deep'))
    bg.add_boolean_gate(gating, 'Mix', [('Below', True), ('C+', True)])
    assert bg.with_dependents(gating, ['Deep']) == ['Deep', 'Not deep', 'Below', 'Mix']
    assert set(bg.with_requirements(gating, ['Mix'])) == {'Cells', 'B+', 'Deep', 'Not deep', 'Below', 'C+', 'Mix'}
    assert set(bg.with_dependents(gating, ['root'])) == {'root', *names(gating)}
    assert bg.available_members(gating, 'Not deep') == [
        'Cells', 'B+', 'Deep', 'C+', *gating.get_gate('Q').quadrants]


def test_circular_definitions_are_refused(gating):
    bg.add_boolean_gate(gating, 'Not B+', [('B+', False)])
    bg.add_boolean_gate(gating, 'Mix', [('Not B+', True), ('C+', True)])
    with pytest.raises(bg.GateInUseError):
        bg.update_boolean_gate(gating, 'Not B+', [('Mix', False)], 'Cells')
    bg.update_boolean_gate(gating, 'Not B+', [('B+', False), ('C+', False)], 'root')
    assert gating.find_matching_gate_paths('Not B+') == [('root',)]
    assert set(bg.gates_referring_to(gating, 'C+')) == {'Not B+', 'Mix'}


def test_follows_a_gate_customised_for_a_sample(gating, transforms, events):
    bg.add_boolean_gate(gating, 'Not B+', [('B+', False)])
    wide = range_gate('B+', 'B', 0.2, 1.0, transforms)
    sample_gating = SampleGating(gating, transforms, {'s1': {'B+': wide}})
    own, shared = (sample_gating.memberships(key, events, PNN, ['Not B+']) for key in ('s1', 's2'))
    for m in (own, shared):
        np.testing.assert_array_equal(m['Not B+'], m['Cells'] & ~m['B+'])
    assert own['Not B+'].sum() < shared['Not B+'].sum()
    assert sample_gating.chain_signature('s1', ['Not B+']) != sample_gating.chain_signature('s2', ['Not B+'])


def test_signature_changes_with_the_definition(gating, transforms):
    bg.add_boolean_gate(gating, 'New', [('B+', False)])
    before = SampleGating(gating, transforms).signature()
    bg.update_boolean_gate(gating, 'New', [('C+', False)], 'Cells')
    assert SampleGating(gating, transforms).signature() != before


def test_template_gating_of_all_events(gating, transforms, events):
    bg.add_boolean_gate(gating, 'Not B+', [('B+', False)])
    m = memberships(gating, transforms, events)
    strategy = deepcopy(gating)
    mask = gate_event_mask(events, PNN, 'Not B+', strategy)
    cells, positive = (gate_event_mask(events, PNN, name, strategy) for name in ('Cells', 'B+'))
    np.testing.assert_array_equal(mask, cells & ~positive)
    assert np.mean(mask != m['Not B+']) < 0.02


def test_channels_that_disappear_take_their_boolean_gates(gating):
    bg.add_boolean_gate(gating, 'Not deep', [('Deep', False)])
    bg.add_boolean_gate(gating, 'Not B+', [('B+', False)])
    bg.add_boolean_gate(gating, 'Not neither', [('Not deep', False), ('Not B+', False)])
    removed = prune_gating_to_channels(gating, ['A', 'B'])
    assert set(removed) == {'C+', 'Deep', 'Not deep', 'Not neither'}
    assert 'Not B+' in names(gating) and not set(removed) & set(names(gating))


def test_replacing_a_gate_keeps_the_gates_that_refer_to_it(gating, transforms, events):
    bg.add_boolean_gate(gating, 'Not C+', [('C+', False)])
    install_custom_gate(gating, 'C+', range_gate('C+', 'C', 0.1, 0.2, transforms), 's1')
    bg.replace_gate(gating, range_gate('C+', 'B', 0.3, 0.9, transforms), ('root',))
    assert gating.find_matching_gate_paths('C+') == [('root',)]
    assert not gating.is_custom_gate('s1', 'C+')
    m = memberships(gating, transforms, events)
    np.testing.assert_array_equal(m['Not C+'], m['Cells'] & ~m['C+'])
    bg.replace_gate(gating, range_gate('B+', 'B', 0.3, 0.9, transforms), ('root',))
    assert 'Deep' not in names(gating)


def test_not_recalculated_from_a_missing_mask(gating, transforms, events):
    bg.add_boolean_gate(gating, 'Not B+', [('B+', False)])
    data = data_for(gating, transforms, events)
    data['gate_membership']['Not B+'] = np.ones(len(events), dtype=bool)
    apply_gates_in_place(data, ['Cells', 'Not B+'])
    assert 'Not B+' not in data['gate_membership']


def test_description(gating):
    bg.add_boolean_gate(gating, 'Mix', [('B+', True), ('Deep', False)])
    assert bg.descriptions(gating) == {'Mix': 'Events inside "B+" and outside "Deep"'}
