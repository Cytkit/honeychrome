"""Exporting a report returns the app to the tab it was started from, and a tab
change while it runs does not disturb it."""
import sys
from types import SimpleNamespace

import docx
import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication

from honeychrome import settings
from honeychrome.controller import Controller
from honeychrome.view_components.event_bus import EventBus
from honeychrome.view_components.sample_widget import ReportGenerator

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')

TABS = {
    'Raw Data': ('raw', 'data_for_cytometry_plots_raw'),
    'Spectral Process': ('process', 'data_for_cytometry_plots_process'),
    'Unmixed Data': ('unmixed', 'data_for_cytometry_plots_unmixed'),
    'Simple Stats': ('statistics', 'data_for_cytometry_plots_unmixed'),
}


@pytest.fixture
def controller(qtbot, tmp_path, monkeypatch):
    for section in ('raw', 'unmixed', 'process'):
        monkeypatch.setattr(settings, f'report_include_{section}_retrieved', False)
    controller = Controller()
    controller.new_experiment(tmp_path / 'exp')
    controller.current_sample = SimpleNamespace(event_count=10, get_metadata=dict)
    controller.current_sample_path = 'Raw/sample.fcs'
    # a mode switch would otherwise calculate plots for a sample that has no events here
    monkeypatch.setattr(controller, 'initialise_data_for_cytometry_plots', lambda *args, **kwargs: None)
    return controller


@pytest.mark.parametrize('tab', TABS)
def test_report_returns_to_the_tab_and_its_plot_data(controller, tab):
    mode, data = TABS[tab]
    controller.set_mode(tab)
    ReportGenerator(EventBus(), controller).export()
    assert (controller.experiment_dir / 'Reports' / 'sample.docx').exists()
    assert controller.current_mode == mode
    assert controller.data_for_cytometry_plots is getattr(controller, data)


def test_report_returns_to_a_plugin_tab(controller):
    controller.set_mode('Honeycluster')
    ReportGenerator(EventBus(), controller).export()
    assert controller.current_mode == 'Honeycluster'
    assert controller.data_for_cytometry_plots is None


def test_a_report_that_fails_also_returns_to_the_tab(controller, monkeypatch):
    colours = pg.getConfigOption('background'), pg.getConfigOption('foreground')
    controller.set_mode('Unmixed Data')
    monkeypatch.setattr(settings, 'report_include_raw_retrieved', True)

    def fail(*_args, **_kwargs):
        raise RuntimeError('cannot draw')

    monkeypatch.setattr(sys.modules[ReportGenerator.__module__], 'CytometryPlotWidget', fail)
    controller.data_for_cytometry_plots_raw['plots'] = [{'type': 'hist1d'}]
    with pytest.raises(RuntimeError):
        ReportGenerator(EventBus(), controller).export()
    assert controller.current_mode == 'unmixed'
    assert controller.data_for_cytometry_plots is controller.data_for_cytometry_plots_unmixed
    assert (pg.getConfigOption('background'), pg.getConfigOption('foreground')) == colours
    assert QApplication.overrideCursor() is None


@pytest.fixture
def controller_with_events(qtbot, tmp_path, monkeypatch):
    """A raw sample with its plots and gate statistics, open on the Raw Data tab."""
    for section in ('raw', 'unmixed', 'process'):
        monkeypatch.setattr(settings, f'report_include_{section}_retrieved', section == 'raw')
    controller = Controller()
    controller.new_experiment(tmp_path / 'exp')
    controller.current_sample = SimpleNamespace(event_count=260, get_metadata=dict)
    controller.current_sample_path = 'Raw/sample.fcs'
    n_channels = len(controller.data_for_cytometry_plots_raw['pnn'])
    controller.raw_event_data = np.random.default_rng(0).uniform(100, 200000, (260, n_channels))
    controller.set_mode('Raw Data')
    controller.calculate_lookup_tables()
    controller.initialise_data_for_cytometry_plots(force_recalc_histograms=True)
    return controller


@pytest.mark.parametrize('calculated', [True, False], ids=['plots ready', 'plots not calculated yet'])
def test_changing_to_a_plugin_tab_during_a_report_leaves_the_report_complete(controller_with_events, calculated):
    controller = controller_with_events
    raw = controller.data_for_cytometry_plots_raw
    events = {gate: str(line['n_events_gate']) for gate, line in raw['statistics'].items()}
    counts = [hist.sum() for hist in raw['histograms']]
    assert raw['plots'] and events['root'] == '260' and all(counts)
    if not calculated:
        controller.clear_data_for_cytometry_plots()
    bus = EventBus()
    modes = []

    def change_tab():
        controller.set_mode('Honeycluster')
        modes.append(controller.current_mode)

    def on_status(message):
        if message == 'ReportGenerator: adding Raw Data':
            QTimer.singleShot(0, change_tab)

    bus.statusMessage.connect(on_status)
    bus.statusMessage.connect(lambda message: modes.append('plot') if 'adding plot' in message else None)
    ReportGenerator(bus, controller).export()

    # the tab changed before the first plot was drawn
    assert modes == ['Honeycluster'] + ['plot'] * len(raw['plots'])
    report = docx.Document(controller.experiment_dir / 'Reports' / 'sample.docx')
    assert len(report.inline_shapes) == len(raw['plots'])
    assert {row.cells[0].text: row.cells[1].text for row in report.tables[0].rows[1:]} == events
    assert [hist.sum() for hist in raw['histograms']] == counts
    assert controller.current_mode == 'raw'
    assert controller.data_for_cytometry_plots is raw


def test_no_report_while_plots_are_being_calculated(controller_with_events):
    bus = EventBus()
    warnings = []
    bus.warningMessage.connect(warnings.append)
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        ReportGenerator(bus, controller_with_events).export()
    finally:
        QApplication.restoreOverrideCursor()
    assert len(warnings) == 1 and 'still calculating' in warnings[0]
    assert not (controller_with_events.experiment_dir / 'Reports' / 'sample.docx').exists()


def test_a_calculation_finishes_for_the_tab_it_was_started_for(controller_with_events):
    controller = controller_with_events
    raw = controller.data_for_cytometry_plots_raw
    events = {gate: line['n_events_gate'] for gate, line in raw['statistics'].items()}
    controller.clear_data_for_cytometry_plots()
    controller.bus = EventBus()
    recalculated = []
    controller.bus.histsStatsRecalculated.connect(lambda mode, _plots: recalculated.append(mode))
    QTimer.singleShot(0, lambda: controller.set_mode('Honeycluster'))
    controller.set_mode('Raw Data')
    assert {gate: line['n_events_gate'] for gate, line in raw['statistics'].items()} == events
    assert recalculated == ['raw']
    # the tab opened last stays current
    assert controller.current_mode == 'Honeycluster'
    assert controller.data_for_cytometry_plots is None
    assert not controller.mode_switch_in_progress
