"""Exporting a report returns the app to the tab it was started from."""
import sys
from types import SimpleNamespace

import pyqtgraph as pg
import pytest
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
