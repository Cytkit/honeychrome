"""
Time QC: the method (against the results of the R package it is translated
from), the Time gate it sets in the raw and unmixed hierarchies, and the use
of that gate by the analyses that load samples themselves.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from flowkit import Dimension, gates

sys.path.insert(0, str(Path(__file__).resolve().parent))
import time_qc_synthetic as synthetic
from time_qc_synthetic import CONTROL, DISTURBED, LATE_START, RAW_PNN, STEADY, acquisition

from honeychrome.controller import Controller
from honeychrome.controller_components import plate_layout, run_qc, time_qc
from honeychrome.controller_components.gml_functions_mod_from_flowkit import from_gml, gate_from_gml, gate_to_gml
from honeychrome.controller_components.per_sample_gating_functions import SampleGating
from honeychrome.controller_components.sample_loader import load_unmixed, snapshot_unmix_state

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')

GATE = time_qc.TIME_GATE_NAME


def _check(events, **settings):
    return time_qc.time_qc([(RAW_PNN[1:], events[:, 1:])], events[:, 0], settings)


# --- Method ---------------------------------------------------------------

@pytest.mark.parametrize('arguments, signal, rate', [
    (dict(seed=1, clog=(0.40, 0.44)), range(80, 88), range(80, 88)),
    (dict(seed=3, start=0.05), range(0, 10), []),
    (dict(seed=2), [], []),
])
def test_slices_flagged_as_by_the_r_package(arguments, signal, rate):
    """Slices flagged by AutoGating's qc.time on the same events."""
    result = _check(acquisition(**arguments))
    assert np.flatnonzero(result.bins['signal_flag']).tolist() == list(signal)
    assert np.flatnonzero(result.bins['rate_flag']).tolist() == list(rate)
    assert result.summary['n_removed'] == 150 * len(signal)


def test_running_median_matches_r():
    """runmed(c(5,1,9,2,8,3,7,4,6,0), 7) in R."""
    expected = [5, 5, 5, 5, 4, 6, 4, 4, 4, 4]
    np.testing.assert_allclose(time_qc.running_median([5, 1, 9, 2, 8, 3, 7, 4, 6, 0], 7), expected)


def test_blocks_of_channels_give_the_same_result():
    events = acquisition(seed=1, clog=(0.4, 0.44))
    split = time_qc.time_qc([(RAW_PNN[1:3], events[:, 1:3]), (RAW_PNN[3:], events[:, 3:])], events[:, 0])
    np.testing.assert_array_equal(split.keep(), _check(events).keep())


def test_the_axis_scale_does_not_matter():
    events = acquisition(seed=1, clog=(0.4, 0.44))
    scaled = events.copy()
    scaled[:, 1:] = np.arcsinh(events[:, 1:] / 500)
    np.testing.assert_array_equal(_check(scaled).keep(), _check(events).keep())


def test_a_lasting_rate_change_is_kept():
    events = acquisition(seed=5)
    half = events[len(events) // 2, 0]
    late = events[:, 0] > half
    events[late, 0] = half + (events[late, 0] - half) * 2
    assert not _check(events).bins['rate_flag'].any()


def test_a_coarse_clock_is_not_a_disturbance():
    """With 10 ms ticks a slice spans three or four of them, which alone is
    not a change in flow; a real clog is still found."""
    steady = _check(acquisition(n=90000, seed=6, tick=0.01, distinct=False))
    assert steady.summary['fraction_removed'] < 0.01
    clogged = _check(acquisition(n=90000, seed=6, tick=0.01, distinct=False, clog=(0.5, 0.52)))
    assert 0.015 < clogged.summary['fraction_removed'] < 0.04


JUMPING = dict(n=30000, seed=5, jumps=4)


def test_a_signal_that_keeps_jumping_gets_a_proposed_second_cut():
    events = acquisition(**JUMPING)
    result = _check(events)
    summary, cut = result.summary, result.bins['proposed']
    assert (summary['second_cut'], summary['second_cut_channel']) == (time_qc.PROPOSED, 'B2-A')
    assert summary['fraction_proposed'] == pytest.approx(0.45, abs=0.05)
    assert summary['fraction_removed'] < 0.05 and not (cut & result.bins['removed']).any()
    before = result.keep()

    time_qc.decide_second_cut(result, time_qc.MADE)
    jumped = np.arange(len(events)) * 4 / len(events) % 1 >= 0.55
    assert (result.keep() == ~jumped).mean() > 0.95
    assert result.summary['flagged']
    time_qc.decide_second_cut(result, time_qc.DECLINED)
    np.testing.assert_array_equal(result.keep(), before)
    assert not result.summary['flagged']


def test_no_second_cut_for_ordinary_samples():
    for arguments in synthetic.SAMPLES.values():
        result = _check(acquisition(**arguments))
        assert result.summary['second_cut'] == '' and not result.bins['proposed'].any()
        with pytest.raises(ValueError):
            time_qc.decide_second_cut(result, time_qc.MADE)


def test_a_decision_is_kept_while_the_proposal_is_the_same():
    earlier, again, other = (_check(acquisition(**{**JUMPING, 'seed': seed})) for seed in (5, 5, 6))
    time_qc.decide_second_cut(earlier, time_qc.MADE)
    time_qc.keep_decision(again, earlier)
    assert again.summary['second_cut'] == time_qc.MADE
    np.testing.assert_array_equal(again.keep(), earlier.keep())
    other.bins['proposed'][0] = ~other.bins['proposed'][0]
    time_qc.keep_decision(other, earlier)
    assert other.summary['second_cut'] == time_qc.PROPOSED
    time_qc.keep_decision(other, None)


def test_too_few_events_are_left_alone():
    result = _check(acquisition(n=2500, clog=(0.4, 0.5)))
    assert result.keep().all() and not result.summary['checked']


@pytest.mark.parametrize('distinct', [True, False])
def test_time_window_keeps_the_same_events(distinct):
    """Only events that share their clock tick with the next slice can differ."""
    for arguments in (dict(seed=1, clog=(0.4, 0.44)), dict(seed=3, start=0.05), dict(seed=7, clog=(0.96, 1.0))):
        events = acquisition(**arguments, distinct=distinct)
        result = _check(events)
        low, high, excluded = result.time_window()
        time = events[:, 0]
        kept = (time >= (0 if low is None else low)) & (time < (np.inf if high is None else high))
        for start, end in excluded:
            kept &= ~((time >= start) & (time < end))
        assert not result.keep().all()
        differ = np.flatnonzero(kept != result.keep())
        assert np.isin(time[differ], time[np.flatnonzero(np.diff(time) == 0)]).all()
        assert len(differ) == 0 if distinct else len(differ) <= 2


# --- The Time gate --------------------------------------------------------

@pytest.fixture
def controller(tmp_path):
    return synthetic.make_experiment(tmp_path)


def _run(controller, keys=(DISTURBED, STEADY, LATE_START)):
    channels = time_qc.signal_channels(controller)
    results = {k: time_qc.check_file(controller.experiment_dir / k, channels, 'Time') for k in keys}
    time_qc.apply_results(controller, results)
    return results


def _events(key):
    return acquisition(**synthetic.SAMPLES[key])


def _gated(controller, scope, key, gate=GATE):
    events = _events(key)
    return SampleGating.from_controller(controller, scope).memberships(key, events[:, :3], RAW_PNN[:3], [gate])[gate]


def test_the_time_gate_is_the_first_gate_below_root(controller):
    _run(controller)
    for gating, plots in ((controller.raw_gating, controller.experiment.cytometry['raw_plots']),
                          (controller.unmixed_gating, controller.experiment.cytometry['plots'])):
        paths = dict(gating.get_gate_ids())
        assert paths[GATE] == ('root',)
        assert paths['Cells'] == ('root', GATE)
        assert paths['Singlets'] == ('root', GATE, 'Cells')
        time_plot, scatter = plots[0], plots[1]
        assert (time_plot['source_gate'], time_plot['child_gates']) == ('root', [GATE])
        assert (scatter['source_gate'], scatter['child_gates']) == (GATE, ['Cells'])


@pytest.mark.parametrize('scope', ['raw', 'unmixed'])
def test_each_sample_keeps_what_time_qc_kept(controller, scope):
    results = _run(controller)
    for key, result in results.items():
        np.testing.assert_array_equal(_gated(controller, scope, key), result.keep(), err_msg=key)
        everything = _gated(controller, scope, key, 'Cells')
        assert not (everything & ~result.keep()).any()
    assert set(controller.custom_sample_gates[scope]) == {DISTURBED, LATE_START}
    assert _gated(controller, scope, CONTROL).all()


def test_shown_sample_statistics_follow(controller):
    results = _run(controller)
    controller.load_sample(DISTURBED)
    for mode in ('Raw Data', 'Unmixed Data'):
        controller.set_mode(mode)
        shown = controller.data_for_cytometry_plots['statistics'][GATE]['n_events_gate']
        assert shown == results[DISTURBED].keep().sum()


def test_gates_survive_saving(controller):
    results = _run(controller)
    controller.save_experiment()
    reopened = Controller()
    reopened.load_experiment(controller.experiment.experiment_path)
    for scope in time_qc.SCOPES:
        np.testing.assert_array_equal(_gated(reopened, scope, DISTURBED), results[DISTURBED].keep())
    assert time_qc.is_active(reopened)


def test_running_again_and_undoing(controller):
    _run(controller)
    controller.load_sample(DISTURBED)
    _run(controller)
    assert [name for name, _ in controller.raw_gating.get_gate_ids()].count(GATE) == 1
    controller.load_sample(LATE_START)
    assert time_qc.remove_time_gates(controller) == 3
    for scope in time_qc.SCOPES:
        for key in synthetic.SAMPLES:
            assert _gated(controller, scope, key).all()
    assert not time_qc.is_active(controller)


def test_an_existing_time_gate_is_used(controller):
    """A Time range that everything already hangs from is the Time gate; other
    samples keep its range."""
    time_qc.ensure_time_gate(controller.raw_gating, controller.experiment.cytometry['raw_plots'],
                             controller.raw_transformations)
    controller.raw_gating.rename_gate(GATE, 'My time')
    controller.raw_gating.get_gate('My time').dimensions = [Dimension('Time', range_min=1, range_max=3)]
    results = _run(controller)
    names = [name for name, _ in controller.raw_gating.get_gate_ids()]
    assert 'My time' in names and GATE not in names
    for key in (DISTURBED, STEADY):
        np.testing.assert_array_equal(_gated(controller, 'raw', key, 'My time'), results[key].keep())
    assert 0 < _gated(controller, 'raw', CONTROL, 'My time').mean() < 1


def test_a_time_gate_beside_other_gates_is_left_as_it_is(controller):
    controller.raw_gating.add_gate(gates.RectangleGate('Late', dimensions=[
        Dimension('Time', range_min=1, range_max=3)]), gate_path=('root',))
    _run(controller)
    paths = dict(controller.raw_gating.get_gate_ids())
    assert paths['Late'] == ('root', GATE) and paths[GATE] == ('root',)


def test_unmixed_hierarchy_made_later_gets_the_time_gates(tmp_path):
    controller = synthetic.make_experiment(tmp_path, unmixed=False)
    results = _run(controller)
    synthetic.add_spectral_model(controller)
    assert dict(controller.unmixed_gating.get_gate_ids())['Cells'] == ('root', GATE)
    np.testing.assert_array_equal(_gated(controller, 'unmixed', DISTURBED), results[DISTURBED].keep())


def test_applying_to_the_group_keeps_each_samples_own_stretches(controller):
    _run(controller)
    controller.load_sample(DISTURBED)
    gate = controller.raw_gating.get_gate(GATE, sample_id=DISTURBED)
    gate.dimensions[0].min = 2.0
    controller.apply_custom_gate_to_group('raw', GATE)
    copied = controller.custom_sample_gates['raw'][STEADY][GATE]
    assert copied.dimensions[0].min == 2.0 and copied.excluded_ranges == ()
    assert controller.custom_sample_gates['raw'][DISTURBED][GATE].excluded_ranges


def test_a_stopped_and_resumed_acquisition_is_gated_on_one_running_clock(tmp_path):
    joined = 'Raw/joined.fcs'
    controller = synthetic.make_experiment(tmp_path, {joined: dict(seed=1, clog=(0.4, 0.44))})
    path = controller.experiment_dir / joined
    whole = _run(controller, [joined])[joined].keep()
    events = acquisition(seed=1, clog=(0.4, 0.44))
    for start in (9000, 20000):
        events[start:, 0] -= events[start, 0]
    synthetic.write_sample(path, events)
    result = _run(controller, [joined])[joined]
    assert result.summary['interruptions'] == 2
    assert result.summary['message'] == 'Stopped and resumed 2 times'
    np.testing.assert_array_equal(result.keep(), whole)
    controller.load_sample(joined)
    in_gate = SampleGating.from_controller(controller, 'raw').memberships(
        joined, controller.raw_event_data[:, :3], RAW_PNN[:3], [GATE])[GATE]
    np.testing.assert_array_equal(in_gate, whole)


def test_excluded_ranges_in_gatingml():
    gate = gates.RectangleGate('T', dimensions=[Dimension('Time', range_min=0, range_max=None)])
    assert not hasattr(gate_from_gml(gate_to_gml(gate), 'T'), 'excluded_ranges')
    gate.excluded_ranges = ((1.25, 2.5), (3.0, 3.125))
    assert gate_from_gml(gate_to_gml(gate), 'T').excluded_ranges == gate.excluded_ranges
    assert from_gml(gate_to_gml(gate)).get_gate('T').dimensions[0].max is None


# --- Analyses that load samples themselves --------------------------------

def test_loader_drops_the_events_outside_the_time_gate(controller):
    before = load_unmixed(controller.experiment_dir, DISTURBED, snapshot_unmix_state(controller))
    assert before['n_events_kept'] == before['n_events_file']
    results = _run(controller)
    snapshot = snapshot_unmix_state(controller)
    assert set(snapshot.qc_by_sample) == {DISTURBED, LATE_START}
    for cap in (None, 5000):
        loaded = load_unmixed(controller.experiment_dir, DISTURBED, snapshot, max_events=cap)
        assert loaded['n_events_kept'] == results[DISTURBED].keep().sum()
        assert results[DISTURBED].keep()[loaded['event_index']].all()
    plain = load_unmixed(controller.experiment_dir, DISTURBED, snapshot_unmix_state(controller, include_qc=False))
    assert plain['n_events_kept'] == 30000


def test_signature_follows_the_gates(controller):
    keys = list(synthetic.SAMPLES)
    assert time_qc.signature(controller, keys) == {}
    _run(controller)
    first = time_qc.signature(controller, keys)
    assert set(first) == {DISTURBED, LATE_START}
    controller.custom_sample_gates['unmixed'][LATE_START][GATE].dimensions[0].min += 0.5
    assert time_qc.signature(controller, keys) != first


# --- The run --------------------------------------------------------------

def test_results_are_saved_and_read_back(controller):
    results = _run(controller)
    time_qc.save_results(controller.experiment_dir, results, time_qc.DEFAULT_SETTINGS)
    read, settings = time_qc.load_results(controller.experiment_dir)
    assert settings == time_qc.DEFAULT_SETTINGS and list(read) == list(results)
    for key in results:
        assert read[key].summary == results[key].summary
        assert read[key].time_window() == results[key].time_window()
        np.testing.assert_array_equal(read[key].keep(), results[key].keep())


def test_run_table(controller):
    results = _run(controller)
    layout = plate_layout.read_layout(controller.experiment_dir, results)
    table = run_qc.run_table(dict(reversed(results.items())), layout, {})
    assert table['key'].tolist() == [DISTURBED, STEADY, LATE_START]
    assert table['Well'].tolist() == ['A1', 'B1', 'C1']
    assert table['Volume'].tolist() == [100.5] * 3
    assert table.loc[0, 'Removed'] == pytest.approx(4.0)
    assert 'Events' in run_qc.plottable(table)


def test_slow_samples_are_pointed_out():
    results = {f's{i}': _check(acquisition(n=10000, seed=i, rate=1500 if i == 6 else 5000 + 40 * i)) for i in range(8)}
    table = run_qc.run_table(results, {}, {})
    slow = table.set_index('key')['Notes'].str.contains('Slower')
    assert slow[slow].index.tolist() == ['s6']


@pytest.mark.parametrize('text, expected', [('      100.34', 100.34), ('100340', 100.34), ('0', None), ('', None)])
def test_volume_in_microlitres(text, expected):
    assert plate_layout._volume({'vol': text}) == expected
