"""The Time QC window, and the Time gate as drawn on the Time plot."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import time_qc_synthetic as synthetic
from time_qc_synthetic import CONTROL, DISTURBED, LATE_START, STEADY

from honeychrome.controller_components import time_qc
from honeychrome.view_components.event_bus import EventBus
from honeychrome.view_components.time_qc_window import ALL_SAMPLES, NEW_SAMPLES, TimeQCWindow


@pytest.fixture
def window(qtbot, tmp_path):
    controller = synthetic.make_experiment(tmp_path)
    controller.bus = EventBus()
    window = TimeQCWindow(controller.bus, controller)
    qtbot.addWidget(window)
    window.show()
    yield window
    window.shutdown()


def _run(qtbot, window):
    window.run_button.click()
    qtbot.waitUntil(lambda: window._thread is None, timeout=30000)


def test_run_sets_the_gates_and_fills_the_pages(qtbot, window):
    assert 'No samples' in window.status.text()
    _run(qtbot, window)
    assert set(window.results) == {DISTURBED, STEADY, LATE_START}
    assert '2 had disturbances' in window.status.text()
    assert set(window.controller.custom_sample_gates['raw']) == {DISTURBED, LATE_START}
    assert window.table_view.model().rowCount() == 3
    assert not window.controller.job_gate.is_held()
    for i in range(window.metric_combo.count()):
        window.metric_combo.setCurrentIndex(i)
    window.table_view.selectRow(2)
    assert window._shown_key == LATE_START and window.tabs.tabText(window.tabs.currentIndex()) == 'Sample'


def test_looking_without_gating(qtbot, window):
    window.gates_box.setChecked(False)
    window.controls_box.setChecked(True)
    _run(qtbot, window)
    assert CONTROL in window.results
    assert not time_qc.is_active(window.controller)
    assert 'Time gate' not in dict(window.controller.raw_gating.get_gate_ids())
    window.scope_combo.setCurrentIndex(window.scope_combo.findData(NEW_SAMPLES))
    assert window._to_check() == {}
    window.scope_combo.setCurrentIndex(window.scope_combo.findData(ALL_SAMPLES))
    assert len(window._to_check()) == 4


def test_cancel_changes_nothing(qtbot, window):
    window.run_button.click()
    window.cancel_button.click()
    qtbot.waitUntil(lambda: window._thread is None, timeout=30000)
    assert window.results == {} and not time_qc.is_active(window.controller)
    assert not window.controller.job_gate.is_held()


JUMPING, ALSO_JUMPING = 'Raw/jumping.fcs', 'Raw/jumping too.fcs'


def test_reviewing_second_cuts(qtbot, tmp_path):
    controller = synthetic.make_experiment(tmp_path, {
        STEADY: dict(seed=2), JUMPING: dict(seed=5, jumps=4), ALSO_JUMPING: dict(seed=6, jumps=5)})
    controller.bus = EventBus()
    window = TimeQCWindow(controller.bus, controller)
    qtbot.addWidget(window)
    window.show()
    _run(qtbot, window)
    window.tabs.setCurrentWidget(window._tab_pages['Sample'])
    assert '2 to review' in window.status.text()
    assert window._shown_key == JUMPING and window.review_bar.isVisible()
    kept = window.results[JUMPING].summary['n_removed']

    window.cut_button.click()
    result = window.results[JUMPING]
    assert result.summary['n_removed'] > kept and '1 sample left' in window.status.text()
    for scope in ('raw', 'unmixed'):
        gate = controller.custom_sample_gates[scope][JUMPING]['Time gate']
        low, high, excluded = result.time_window()
        assert gate.excluded_ranges == excluded and len(excluded) >= 3
    assert window.table_view.model().rowCount() == 3 and not window.decline_button.isVisible()

    window.next_button.click()
    assert window._shown_key == ALSO_JUMPING
    assert window._key_at(window.table_view.selectionModel().selectedRows()[0].row()) == ALSO_JUMPING
    window.decline_button.click()
    assert 'All second cuts' in window.status.text() and not window.next_button.isEnabled()
    notes = dict(zip(window._table['key'], window._table['Notes']))
    assert notes[JUMPING].startswith('Second cut made') and 'not made' in notes[ALSO_JUMPING]
    stored, _ = time_qc.load_results(controller.experiment_dir)
    assert [stored[k].summary['second_cut'] for k in (JUMPING, ALSO_JUMPING, STEADY)] == ['made', 'declined', '']

    _run(qtbot, window)
    assert window.results[JUMPING].summary['second_cut'] == 'made' and 'to review' not in window.status.text()
    window._draw_sample(JUMPING)
    window.cut_button.click()
    assert window.results[JUMPING].summary['n_removed'] == kept
    window._draw_sample(STEADY)
    assert not window.review_bar.isVisible()
    window.shutdown()


def test_undo(qtbot, window, monkeypatch):
    _run(qtbot, window)
    monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: QMessageBox.StandardButton.Yes)
    window.remove_button.click()
    assert not time_qc.is_active(window.controller)
    assert not any(window.controller.custom_sample_gates['raw'].values())


def test_unreadable_and_unusual_files_are_named(qtbot, window):
    folder = window.controller.experiment_dir
    (folder / STEADY).write_bytes(b'not a flow file')
    synthetic.write_sample(folder / LATE_START, synthetic.acquisition(n=1000), 2)
    _run(qtbot, window)
    assert 'steady' in window.status.text() and '1 could not be cleaned' in window.status.text()
    window.table_view.selectRow(1)


def test_export(qtbot, window, monkeypatch, tmp_path):
    _run(qtbot, window)
    path = tmp_path / 'table.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **k: (str(path), ''))
    with qtbot.waitSignal(window.bus.statusMessage):
        window.export_table()
    assert pd.read_csv(path)['File'].tolist() == [DISTURBED, STEADY, LATE_START]
