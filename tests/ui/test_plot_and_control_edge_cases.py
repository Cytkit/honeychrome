"""Actions on plots, controls and files at moments when something they need is
missing: a plot that changed type, events replaced by live acquisition, a
control without a profile, a file open in another program."""
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from honeychrome import main as app_main
from honeychrome.controller import Controller
from honeychrome.controller_components.differential_stats import build_design
from honeychrome.controller_components.spectral_controller import SpectralAutoGenerator
from honeychrome.controller_components.user_errors import AnalysisInputError
from honeychrome.view_components import exportable_plot_widget
from honeychrome.view_components.cytometry_grid_widget import CytometryGridWidget
from honeychrome.view_components.cytometry_toolbar import CytometryToolbar
from honeychrome.view_components.event_bus import EventBus
from honeychrome.view_components.nxn_grid import NxNGrid
from honeychrome.view_components.regions_of_interest import LabelEditDialog
from honeychrome.view_components.statistical_plotter import StatisticsPlotWidget

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')


def events_for(controller, n):
    n_channels = len(controller.data_for_cytometry_plots_raw['pnn'])
    return np.random.default_rng(0).uniform(100, 200000, (n, n_channels))


@pytest.fixture
def controller(qtbot, tmp_path):
    controller = Controller()
    controller.new_experiment(tmp_path / 'exp')
    controller.set_mode('Raw Data')
    controller.calculate_lookup_tables()
    controller.raw_event_data = events_for(controller, 260)
    controller.initialise_data_for_cytometry_plots(force_recalc_histograms=True)
    controller.bus = EventBus()
    controller.bus.changedGatingHierarchy.connect(controller.on_gate_change)
    controller.bus.plotChangeRequested.connect(controller.change_plot)
    controller.bus.axisTransformed.connect(controller.recalc_after_axis_transform)
    return controller


@pytest.fixture
def grid(qtbot, controller):
    tree = SimpleNamespace(toggle=lambda: None)
    grid = CytometryGridWidget(bus=controller.bus, mode='raw', gating_tree=tree)
    qtbot.addWidget(grid)
    grid.set_toolbar(CytometryToolbar(controller.bus, parent=grid))
    grid.init_plots(controller.data_for_cytometry_plots_raw)
    grid.resize(900, 700)
    grid.show()
    qtbot.wait(400)
    return grid


def gate_names(controller):
    return [g[0] for g in controller.raw_gating.get_gate_ids()]


# --- gate tools ---------------------------------------------------------

def test_gate_tools_do_nothing_without_a_selected_plot(grid):
    grid.select_plot(grid.plot_widgets[0])
    grid.init_plots(grid.data_for_cytometry_plots)
    toolbar = grid.toolbar
    for action in (toolbar.action_range_gate, toolbar.action_rectangle_gate, toolbar.action_polygon_gate,
                   toolbar.action_ellipse_gate, toolbar.action_quadrant_gates):
        assert not action.isVisible()
        action.trigger()


def test_gate_tools_follow_the_type_of_the_selected_plot(controller, grid):
    controller.create_new_plot('FSC-A', 'SSC-A')
    plot = grid.plot_widgets[-1]
    grid.select_plot(plot)
    assert grid.toolbar.action_polygon_gate.isVisible()
    plot.set_up_plot('Count')
    assert plot.plot['type'] == 'hist1d'
    assert not grid.toolbar.action_polygon_gate.isVisible()
    assert grid.toolbar.action_range_gate.isVisible()


def test_a_2d_gate_is_not_started_on_a_1d_plot(controller, grid):
    controller.create_new_plot('FSC-A', 'Count')
    plot = grid.plot_widgets[-1]
    before = gate_names(controller)
    plot.create_polygon_gate([QPointF(0.2, 0.2), QPointF(0.6, 0.2), QPointF(0.4, 0.6)])
    plot.new_rectangle_gate()
    plot.new_ellipse_gate()
    plot.new_quadrant_gate()
    assert plot.rois == []
    assert gate_names(controller) == before


def test_the_label_of_a_gate_that_is_gone_cannot_be_renamed(controller, grid, monkeypatch):
    plot = next(p for p in grid.plot_widgets if p.plot['child_gates'])
    label = plot.rois[0].label
    controller.raw_gating.remove_gate(label.gate_name, keep_children=True)
    monkeypatch.setattr(LabelEditDialog, 'exec', lambda self: pytest.fail('offered to rename a missing gate'))
    label.mouseDoubleClickEvent(None)


def test_dragging_a_gate_recalculates_after_the_mouse_event(qtbot, controller, grid):
    controller.create_new_plot('FSC-A', 'SSC-A')
    plot = grid.plot_widgets[-1]
    plot.new_rectangle_gate()
    qtbot.wait(400)
    scene = plot.vb.scene()
    start = plot.vb.mapViewToScene(plot.rois[0].pos() + plot.rois[0].size() / 2)
    releasing, inside_release = [], []
    controller.bus.changedGatingHierarchy.connect(lambda *_: inside_release.append(bool(releasing)))

    def send(kind, pos, button, buttons):
        view = plot.graphics_widget
        local = QPointF(view.mapFromScene(pos))
        QApplication.sendEvent(view.viewport(), QMouseEvent(
            kind, local, view.viewport().mapToGlobal(local), button, buttons, Qt.NoModifier))

    size = (controller.raw_gating.get_gate('R1').dimensions[0].min)
    send(QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    for step in range(1, 6):
        qtbot.wait(20)
        send(QEvent.MouseMove, start + QPointF(8 * step, 0), Qt.NoButton, Qt.LeftButton)
    releasing.append(True)
    send(QEvent.MouseButtonRelease, start + QPointF(40, 0), Qt.LeftButton, Qt.NoButton)
    releasing.clear()
    qtbot.waitUntil(lambda: len(inside_release) > 0)
    assert controller.raw_gating.get_gate('R1').dimensions[0].min != size
    assert not any(inside_release)
    assert scene.dragButtons == []


# --- gating the events on display ---------------------------------------

def test_a_gate_change_after_the_events_were_replaced(controller):
    data = controller.data_for_cytometry_plots
    data['event_data'] = events_for(controller, 1984)
    controller.on_gate_change('raw', 'Cells')
    assert {len(mask) for mask in data['gate_membership'].values()} == {1984}
    expected = data['statistics']['Cells']['n_events_gate']
    controller.initialise_data_for_cytometry_plots(force_recalc_histograms=True)
    controller.data_for_cytometry_plots['event_data'] = events_for(controller, 1984)
    controller.calc_hists_and_stats()
    assert data['statistics']['Cells']['n_events_gate'] == expected


def test_an_axis_change_while_a_gate_table_is_being_rebuilt(controller, grid):
    controller.create_new_plot('FSC-A', 'Count')
    grid.plot_widgets[-1].new_range_gate()
    table = controller.raw_lookup_tables.pop('Range1')
    controller.recalc_after_axis_transform('FSC-A')
    assert 'Range1' not in controller.data_for_cytometry_plots['gate_membership']
    controller.raw_lookup_tables['Range1'] = table
    controller.on_gate_change('raw', 'Range1')
    assert 'Range1' in controller.data_for_cytometry_plots['gate_membership']


# --- controls -----------------------------------------------------------

@pytest.mark.parametrize('label', ['', 'GFP'])
def test_a_control_without_a_profile_is_not_a_row_of_the_nxn_grid(qtbot, controller, label):
    unmixed = ['PE', 'APC']
    grid = NxNGrid(controller.bus, controller)
    qtbot.addWidget(grid)
    controller.experiment.settings['unmixed']['fluorescence_channels'] = unmixed
    controller.experiment.process['profiles'] = {name: [1.0] for name in unmixed}
    controller.data_for_cytometry_plots_process['plots'] = []
    grid.horizontal_headers = list(unmixed)
    grid.vertical_headers = list(unmixed)

    def rows():
        return {p.get('channel_y', p['channel_x']) for p in controller.data_for_cytometry_plots_process['plots']}

    grid.show_selected_rows([label])
    assert grid.vertical_headers == unmixed and rows() <= set(unmixed)
    grid.show_selected_rows(['APC', label])
    assert grid.vertical_headers == ['APC'] and rows() == {'APC'}


def test_generating_controls_without_fluorescence_channels_says_so(controller):
    raw = controller.experiment.settings['raw']
    raw['event_channels_pnn'] = [f'{c[:-2]}-H' if c.endswith('-A') else c for c in raw['event_channels_pnn']]
    controller.warning_collector = []
    SpectralAutoGenerator(controller.bus, controller).run()
    assert len(controller.warning_collector) == 1
    assert 'Using all fluorescence channels' in controller.warning_collector[0]


def test_a_new_sample_is_made_when_its_folder_is_missing(controller, monkeypatch):
    folder = controller.experiment_dir / controller.experiment.settings['raw']['raw_samples_subdirectory']
    shutil.rmtree(folder)
    monkeypatch.setattr(controller, 'load_sample', lambda _path: None)
    controller.new_sample('TESTING', None)
    assert (folder / 'TESTING.fcs').exists()


# --- files and messages --------------------------------------------------

def test_exporting_over_a_file_in_use_explains_why(qtbot, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda _parent, _title, text: shown.append(text))
    monkeypatch.setattr(QMessageBox, 'information', lambda *_a: pytest.fail('reported as exported'))

    def in_use(*_args, **_kwargs):
        raise PermissionError(13, 'Permission denied')

    monkeypatch.setattr(pd.DataFrame, 'to_csv', in_use)
    plot = SimpleNamespace(controller=SimpleNamespace(experiment_dir=tmp_path), export_filename='stats',
                           statistics_comparison={'data': {'a': [1]}}, figure=SimpleNamespace(savefig=in_use))
    StatisticsPlotWidget.export_csv(plot)
    StatisticsPlotWidget.export_graphic(plot)
    plot.experiment_dir = tmp_path
    exportable_plot_widget.ExportablePlotWidget.export_graphic(plot)
    assert len(shown) == 3 and all('open in another program' in text for text in shown)


def test_a_confounded_covariate_is_explained_and_not_sent_as_an_error_report():
    groups = ['a', 'a', 'b', 'b']
    with pytest.raises(AnalysisInputError, match='confounded') as raised:
        build_design(groups, 'a', None, pd.DataFrame({'Vacc2': groups}))
    hint = {'exc_info': (raised.type, raised.value, raised.tb)}
    assert app_main._sentry_before_send({}, hint) is None
    other = RuntimeError('fault')
    assert app_main._sentry_before_send({}, {'exc_info': (RuntimeError, other, None)}) is not None
