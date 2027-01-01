"""Auto on the axes of the Unmixed Data plots: where it is offered, what it
changes, and how it is undone."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from honeychrome.controller import Controller
from honeychrome.controller_components.transform import Transform
from honeychrome.view_components.cytometry_plot_widget import CytometryPlotWidget
from honeychrome.view_components.event_bus import EventBus

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')
PNN = ['FSC-A', 'CD4', 'CD8']


def transform(kind):
    tr = Transform(scale_t=4194304)
    tr.set_transform(id=kind, limits=[0, 1])
    return tr


@pytest.fixture
def controller(qtbot):
    """A controller showing two unmixed plots, with pooled events at hand."""
    c = Controller()
    c.bus = EventBus()
    rng = np.random.default_rng(0)
    events = np.column_stack([rng.uniform(1e5, 1e6, 6000), rng.normal(0, 3000, 6000), rng.uniform(1e3, 1e4, 6000)])
    c.unmixed_transformations = {'FSC-A': transform(0), 'CD4': transform(1), 'CD8': transform(1)}
    c.experiment.settings['unmixed'].update(event_channels_pnn=PNN, fluorescence_channels=['CD4', 'CD8'])
    c.data_for_cytometry_plots_unmixed.update(
        pnn=PNN, fluoro_indices=[1, 2], transformations=c.unmixed_transformations, gating=c.unmixed_gating,
        plots=[{'type': 'hist2d', 'channel_x': 'FSC-A', 'channel_y': 'CD4', 'source_gate': 'root',
                'child_gates': []},
               {'type': 'hist1d', 'channel_x': 'CD8', 'source_gate': 'root', 'child_gates': []}])
    c.data_for_cytometry_plots = c.data_for_cytometry_plots_unmixed
    c.current_mode = 'unmixed'
    c.auto_axes._pooled = {'signature': 'now', 'events': events, 'counts': {'a': 3000, 'b': 3000}, 'pnn': PNN,
                           'population': 'root', 'viable': False}
    c.auto_axes._job = lambda: {'signature': 'now'}
    c.recalculated = []
    c.bus.axisTransformed.connect(c.recalculated.append)
    c.bus.autoAxesRequested.connect(c.auto_axes.request)
    c.bus.autoAxesUndoRequested.connect(c.auto_axes.undo)
    return c


def plot(qtbot, controller, n, mode='unmixed'):
    data = controller.data_for_cytometry_plots_unmixed
    widget = CytometryPlotWidget(bus=controller.bus, mode=mode, n_in_plot_sequence=n, plot=data['plots'][n],
                                 data_for_cytometry_plots=data)
    qtbot.addWidget(widget)
    widget.resize(400, 400)
    widget.show()
    qtbot.wait(50)
    return widget


def double_click(widget, axis):
    view = widget.graphics_widget
    at = view.mapFromScene(axis.sceneBoundingRect().center())
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, at)
    QTest.mouseDClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, at)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, at)


def test_double_click_scales_that_axis_only(qtbot, controller, monkeypatch):
    popped_out = []
    monkeypatch.setattr(CytometryPlotWidget, 'mouseDoubleClickEvent', lambda *_: popped_out.append(1))
    widget = plot(qtbot, controller, 0)
    double_click(widget, widget.axis_left)
    trs = controller.unmixed_transformations
    assert trs['CD4'].logicle_w > 0.5 and trs['CD8'].logicle_w == 0.5
    assert controller.recalculated == ['CD4']
    assert not popped_out


def test_auto_is_offered_on_logicle_axes_of_unmixed_plots(qtbot, controller):
    widget = plot(qtbot, controller, 0)
    assert [text for text, _ in widget.label_y.rightClickExtraActions] == ['Auto']
    assert 'double-click for auto' in widget.axis_left.toolTip()
    assert widget.label_x.rightClickExtraActions == [] and widget.axis_bottom.toolTip() == ''
    double_click(widget, widget.axis_bottom)
    raw = plot(qtbot, controller, 0, mode='raw')
    assert raw.label_y.rightClickExtraActions == []
    double_click(raw, raw.axis_left)
    assert controller.recalculated == []


def test_undo_steps_back_and_a_reset_axis_stays_reset(qtbot, controller):
    trs = controller.unmixed_transformations
    trs['CD4'].logicle_w = 0.9
    trs['CD4'].set_transform()
    controller.auto_axes.request(['CD4'])
    assert trs['CD4'].logicle_w != 0.9
    controller.auto_axes.undo()
    assert trs['CD4'].logicle_w == 0.9 and trs['CD4'].width_before_auto is None

    controller.auto_axes.request(['CD4'])
    trs['CD4'] = transform(1)
    controller.auto_axes.undo()
    assert trs['CD4'].logicle_w == 0.5


def test_every_channel_reports_those_without_negative_cells(qtbot, controller):
    said = []
    controller.bus.popupMessage.connect(said.append)
    controller.auto_axes.request([])
    assert controller.unmixed_transformations['CD8'].logicle_w == 0.5
    assert len(said) == 1 and 'CD8' in said[0] and '2 fully stained samples (all events)' in said[0]
    assert 'No viability gate' in said[0]
    controller.auto_axes._pooled.update(population='Viable', viable=True)
    controller.auto_axes.request([])
    assert '(Viable)' in said[1] and 'No viability gate' not in said[1]


def test_nothing_changes_without_a_fully_stained_sample(qtbot, controller):
    said = []
    controller.bus.statusMessage.connect(said.append)
    controller.auto_axes._job = lambda: None
    controller.auto_axes.request(['CD4'])
    assert controller.unmixed_transformations['CD4'].logicle_w == 0.5
    assert 'fully stained' in said[-1]


def test_a_request_waits_for_the_unmixed_tab(qtbot, controller):
    controller.auto_axes.request(['FSC-A'])
    controller.auto_axes._wanted = ['CD4']
    controller.current_mode = 'raw'
    controller.auto_axes.on_mode_change('Raw Data')
    assert controller.unmixed_transformations['CD4'].logicle_w == 0.5
    controller.current_mode = 'unmixed'
    controller.auto_axes.on_mode_change('Unmixed Data')
    assert controller.unmixed_transformations['CD4'].logicle_w > 0.5


@pytest.mark.parametrize('mode', ['raw', 'unmixed'])
def test_reset_axes_puts_back_the_all_fluorescence_scale(qtbot, controller, mode):
    controller.current_mode = mode
    controller.experiment.settings[mode].update(event_channels_pnn=PNN, magnitude_ceiling=4194304)
    shown = controller.data_for_cytometry_plots
    shown['plots'] = [{'type': 'ribbon', 'channel_x': 'All Fluorescence', 'source_gate': 'root', 'child_gates': []}]
    shown['histograms'] = [None]
    controller.calc_hists_and_stats = lambda **_: None
    trs = controller.unmixed_transformations
    trs['ribbon'] = transform(1)
    trs['ribbon'].logicle_w = trs['CD4'].logicle_w = 1.2
    controller.bus.axesReset.connect(controller.reset_axes_transforms)
    CytometryPlotWidget.reset_axes_transforms(SimpleNamespace(plot=shown['plots'][0], bus=controller.bus))
    assert trs['ribbon'].logicle_w == 0.5 and trs['CD4'].logicle_w == 1.2
