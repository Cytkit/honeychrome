"""
test_ag_tail_strictness.py
--------------------------
Tests of the tail strictness of a gating model: one tail fraction for every
gate without one of its own, in training, in the state of the model pages and
in model files.

Usage:
    pytest tests/test_ag_tail_strictness.py
"""

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

_PLUGIN_DIR = Path(__file__).resolve().parents[1] / 'src' / 'honeychrome' / 'bundled_plugins'
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

import ag_builder  # noqa: E402
import ag_core as ag  # noqa: E402

INDEX = {'CD3': 0, 'CD25': 1, 'CD127': 2}


def _cells():
    r = np.random.default_rng(3)
    return np.column_stack([
        np.concatenate([r.normal(.2, .04, 6000), r.normal(.7, .05, 4000)]),
        np.concatenate([r.normal(.25, .05, 9000), r.normal(.45, .05, 1000)]),
        r.normal(.3, .06, 10000)])


def _gate(name, x, y=None, algorithm='robust_tail', parent=None, **params):
    return {'gate_name': name, 'gate_type': '2dsep' if y else '1dsep', 'gate_marker_x': x,
            'gate_marker_y': y, 'algorithm': algorithm, 'gate_param': params,
            'parent_gate': parent, 'parent_popul': '+' if parent else 'root',
            'populations': {'+': {'label': '+', 'region': 'x+y+' if y else 'above'}},
            'stats_parent': {}, 'origin_gate': None}


def _gates():
    return [_gate('T', 'CD3', algorithm='mixture'),
            _gate('CD25', 'CD25', parent='T'),
            _gate('own', 'CD25', tail_fraction=.01),
            _gate('two', 'CD25', 'CD127', tail_fraction_x=.02),
            _gate('blend', 'CD25', algorithm='blend'),
            _gate('on T', 'CD127', algorithm='replicate',
                  replicate_x={'population': 'T/+', 'algorithm': 'tail'}),
            _gate('copy', 'CD25', algorithm='replicate', replicate_x={'gate': 'own'})]


def _cuts(gates, fraction=None, axis='x'):
    result = ag.train_boundaries(gates, _cells(), INDEX, tail_fraction=fraction)
    return {n: next(iter(b.values())).get(f'threshold_{axis}') for n, b in result.boundaries.items()}


def _state(gates, fraction=ag.DEFAULT_TAIL_FRACTION):
    """A trained model as the Train page leaves it."""
    st = ag_builder.GatingModelState(gate_definitions=gates, tail_fraction=fraction)
    result = ag.train_boundaries(gates, _cells(), INDEX, tail_fraction=fraction)
    st.trained_boundaries = result.boundaries
    st.training_summary = {'gate_fingerprints': st.gate_fingerprints(), 'gate_status': result.status,
                           'tail_fraction': fraction}
    return st


# -- calculation ------------------------------------------------------------------

def test_the_strictness_moves_the_gates_without_a_value_of_their_own():
    before, after = _cuts(_gates()), _cuts(_gates(), .05)
    assert {n for n in before if after[n] != before[n]} == {'CD25', 'blend', 'on T'}
    assert all(after[n] < before[n] for n in ('CD25', 'blend', 'on T'))
    assert _cuts(_gates(), .05, 'y')['two'] < _cuts(_gates(), axis='y')['two']


def test_the_strictness_equals_the_same_value_on_every_gate():
    each = _gates()
    for g in each:
        g['gate_param'].setdefault('tail_fraction', .01)
    for axis in ('x', 'y'):
        assert _cuts(_gates(), .01, axis) == _cuts(each, axis=axis)
    assert _cuts(_gates(), ag.DEFAULT_TAIL_FRACTION) == _cuts(_gates())


def test_the_strictness_ends_with_the_run_and_stays_in_its_thread():
    with ag.model_tail_fraction(.05):
        assert ag.shared_tail_fraction() == .05
        with ag.model_tail_fraction(None):
            assert ag.shared_tail_fraction() == .05
        seen = []
        other = threading.Thread(target=lambda: seen.append(ag.shared_tail_fraction()))
        other.start()
        other.join()
        assert seen == [ag.DEFAULT_TAIL_FRACTION]
    assert ag.shared_tail_fraction() == ag.DEFAULT_TAIL_FRACTION
    for bad in (0, .6, 'a', None, float('nan')):
        with pytest.raises(ValueError, match='tail fraction'):
            ag.checked_tail_fraction(bad)


# -- what is shown ----------------------------------------------------------------

def test_the_tail_fraction_of_each_threshold_is_shown():
    text = {g['gate_name']: ag.gate_tail_text(g, .001) for g in _gates()}
    assert text == {'T': '', 'CD25': '0.1%', 'own': '1% (own)', 'two': '2% (own) / 0.1%',
                    'blend': '0.1%', 'on T': '0.1%', 'copy': ''}


def test_a_trained_gate_records_whether_its_threshold_became_a_tail():
    everything = _gate('all', 'CD3', fixed_threshold_x=-1.0)
    cytokine = _gate('IL4', 'CD127', algorithm='mixture', parent='all', expected_x='mixture')
    status = ag.train_boundaries([everything, cytokine], _cells(), INDEX).status['IL4']
    assert 'tail threshold' in status['message']
    assert ag.axes_with_tail(cytokine) == [] and status['tail_axes'] == ['x']
    assert ag.follows_model_tail(cytokine) and not ag.follows_model_tail(everything)


# -- the model pages --------------------------------------------------------------

def test_only_gates_that_follow_the_strictness_need_training_after_a_change():
    st = _state(_gates())
    assert st.stale_gates() == [] and not st.tail_changed_since_training()
    st.set_tail_fraction(.01)
    assert set(st.stale_gates()) == {'CD25', 'two', 'blend', 'on T'}
    assert st.tail_changed_since_training() and st.own_tail_gates() == ['own', 'two']
    st.set_tail_fraction(ag.DEFAULT_TAIL_FRACTION)
    assert st.stale_gates() == [] and not st.tail_changed_since_training()


def test_a_gate_that_repeats_the_default_follows_the_strictness():
    gates = [_gate('T', 'CD3', algorithm='mixture', tail_fraction=1e-4),
             _gate('CD25', 'CD25', tail_fraction=1e-4),
             _gate('two', 'CD25', 'CD127', tail_fraction=.02, tail_fraction_y=1e-4)]
    st = _state(gates)
    st.set_tail_fraction(.01)
    assert [g['gate_param'] for g in gates] == [{}, {}, {'tail_fraction': .02,
                                                        'tail_fraction_y': 1e-4}]
    assert st.stale_gates() == ['CD25']
    # Once another strictness is set, the default is a choice like any other.
    ag.set_own_tail_fraction(gates[1]['gate_param'], '', 1e-4)
    st.set_tail_fraction(.05)
    assert gates[1]['gate_param'] == {'tail_fraction': 1e-4}


def test_one_axis_can_give_up_a_shared_value():
    gp = {'tail_fraction': .01}
    ag.set_own_tail_fraction(gp, '_x', None)
    assert gp == {'tail_fraction_y': .01}
    ag.set_own_tail_fraction(gp, '_x', .02)
    assert gp == {'tail_fraction_x': .02, 'tail_fraction_y': .01}


# -- model files ------------------------------------------------------------------

def _model(**application):
    return ag.new_model(_gates(), {}, channel_map={}, transforms={}, training_summary={},
                        metadata={}, application=application)


def test_a_model_keeps_the_strictness_and_has_none_unless_it_was_set(tmp_path):
    path = tmp_path / 'm.agmodel'
    for given, kept in ((.05, .05), (ag.DEFAULT_TAIL_FRACTION, None)):
        ag.write_model(path, _model(tail_fraction=given))
        model, _warnings = ag.read_model(path)
        assert model['application'].get('tail_fraction') == kept
        st = ag_builder.GatingModelState()
        ag_builder.apply_model_to_state(model, st)
        assert st.tail_fraction == given


def test_an_invalid_strictness_in_a_file_is_replaced_by_the_default():
    model = _model()
    model['application']['tail_fraction'] = 3
    model, warnings = ag.normalize_model(model)
    assert 'tail_fraction' not in model['application']
    assert any('tail strictness' in w for w in warnings)


def test_a_trained_model_of_the_r_package_needs_no_training():
    model = _model(tail_fraction=.01)
    model['trained_boundaries'] = ag.train_boundaries(_gates(), _cells(), INDEX,
                                                      tail_fraction=.01).boundaries
    st = ag_builder.GatingModelState()
    ag_builder.apply_model_to_state(model, st)
    assert not st.tail_changed_since_training()
