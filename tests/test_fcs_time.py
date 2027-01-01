"""The Time channel of files whose clock restarted, slipped or was corrupted."""

import numpy as np
import pytest
from flowio import create_fcs

from honeychrome.controller_components.fcs_preview import file_clock_correction, read_fcs_rows
from honeychrome.controller_components.fcs_time import clock_correction
from honeychrome.controller_components.functions import sample_from_fcs


@pytest.fixture
def steady():
    return np.cumsum(np.random.default_rng(0).exponential(0.001, 20000))


def _restarted(time, *starts):
    time = time.copy()
    for start in starts:
        time[start:] -= time[start]
    return time


def test_an_ordinary_clock_is_left_alone(steady):
    assert clock_correction(steady) is None
    assert clock_correction(np.repeat(steady, 2)) is None
    assert clock_correction(np.empty(0)) is None


def test_the_clock_runs_on_after_each_restart(steady):
    time = _restarted(steady, 3000, 3400, 12000, 19990)
    correction = clock_correction(time)
    out = correction.apply(time)
    assert (np.diff(out) > -1e-9).all()
    np.testing.assert_allclose(out, steady, atol=0.05)
    assert correction.interruptions() == 3


def test_events_written_out_of_order_keep_their_time(steady):
    time = steady.copy()
    time[5000:5040] = time[5000:5040][::-1]
    assert clock_correction(time) is None


def test_impossible_time_stamps_take_the_time_before_them(steady):
    time = steady.copy()
    time[[0, 700, 701, 9000]] = [1.47e12, np.nan, 1.47e12, -np.inf]
    out = clock_correction(time).apply(time)
    np.testing.assert_array_equal(out[[0, 700, 701, 9000]], steady[[1, 699, 699, 8999]])
    ordinary = np.setdiff1d(np.arange(len(time)), [0, 700, 701, 9000])
    np.testing.assert_array_equal(out[ordinary], steady[ordinary])


def test_every_reader_gives_an_event_the_same_time(tmp_path, steady):
    time = _restarted(steady, 8000, 15000)
    time[[10, 9000]] = 1.47e12
    path = tmp_path / 'resumed.fcs'
    with open(path, 'wb') as stream:
        create_fcs(stream, np.column_stack([time, time]).ravel().tolist(), ['Time', 'FSC-A'],
                   metadata_dict={'timestep': '1'})
    whole = sample_from_fcs(path).get_events(source='raw')
    rows = np.sort(np.random.default_rng(1).choice(len(time), 500, replace=False))
    np.testing.assert_array_equal(read_fcs_rows(path, rows, ['Time'])[:, 0], whole[rows, 0])
    np.testing.assert_array_equal(whole[:, 1], time.astype(np.float32))
    assert (np.diff(whole[:, 0]) >= 0).all()
    assert file_clock_correction(path).interruptions() == 2
