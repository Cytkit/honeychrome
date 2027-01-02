"""Drawing a polygon gate must leave the gates already on the plot alone."""
import flowkit as fk
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from honeychrome.view_components.cytometry_plot_components import NoPanViewBox
from honeychrome.view_components.event_bus import EventBus
from honeychrome.view_components.regions_of_interest import (
    EllipseROI, PolygonROI, PolygonROIConstructor, QuadROI, RangeROI, RectangleROI,
)

LEFT = Qt.MouseButton.LeftButton
NO_BUTTON = Qt.MouseButton.NoButton


class _Plot(QWidget):
    """A view box on screen, with the attributes the gates and the drawing tool use."""

    def __init__(self):
        super().__init__()
        self.bus = EventBus()
        self.data_for_cytometry_plots = {'sample_id': None, 'statistics': {}}
        self.gating = fk.GatingStrategy()
        self.graphics_widget = pg.GraphicsLayoutWidget()
        QVBoxLayout(self).addWidget(self.graphics_widget)
        self.vb = NoPanViewBox()
        self.graphics_widget.addItem(self.vb)
        self.vb.setParent(self)
        self.vb.setRange(xRange=(0, 1), yRange=(0, 1), padding=0)
        self.created = []
        self.resize(500, 500)

    def create_polygon_gate(self, vertices):
        self.created.append([(v.x(), v.y()) for v in vertices])

    def pixel(self, x, y):
        return QPointF(self.graphics_widget.mapFromScene(self.vb.mapViewToScene(QPointF(x, y))))

    def send(self, kind, pos, button, buttons):
        viewport = self.graphics_widget.viewport()
        QApplication.sendEvent(viewport, QMouseEvent(
            kind, pos, QPointF(viewport.mapToGlobal(pos.toPoint())), button, buttons,
            Qt.KeyboardModifier.NoModifier))
        QTest.qWait(15)  # the scene ignores moves that follow each other too closely

    def click(self, x, y, slip=0, press=QEvent.Type.MouseButtonPress):
        """Press and release at a point, the pointer slipping by some pixels in between."""
        start = self.pixel(x, y)
        end = start + QPointF(slip, slip)
        self.send(QEvent.Type.MouseMove, start, NO_BUTTON, NO_BUTTON)
        self.send(press, start, LEFT, LEFT)
        if slip:
            self.send(QEvent.Type.MouseMove, end, NO_BUTTON, LEFT)
        self.send(QEvent.Type.MouseButtonRelease, end, LEFT, NO_BUTTON)

    def double_click(self, x, y, slip=0):
        self.click(x, y)
        self.click(x, y, slip, press=QEvent.Type.MouseButtonDblClick)


@pytest.fixture
def plot(qtbot):
    widget = _Plot()
    qtbot.addWidget(widget)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _gate(kind, plot):
    """An established gate, points on it that can be dragged, and a way to read its geometry."""
    args = ('G1', plot.gating, 'raw', plot.vb)
    if kind == 'polygon':
        roi = PolygonROI([(0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6)], *args)
        return roi, [(0.6, 0.6), (0.6, 0.3), (0.3, 0.3)], lambda: str(roi.getState())
    if kind == 'rectangle':
        roi = RectangleROI((0.2, 0.2), (0.4, 0.4), *args)
        return roi, [(0.6, 0.6), (0.3, 0.3)], lambda: str(roi.getState())
    if kind == 'ellipse':
        roi = EllipseROI((0.2, 0.2), (0.4, 0.4), 0, *args)
        return roi, [(0.6, 0.4), (0.4, 0.3)], lambda: str(roi.getState())
    if kind == 'range':
        roi = RangeROI(0.2, 0.6, *args)
        return roi, [(0.6, 0.6), (0.3, 0.3)], lambda: (roi.v1.value(), roi.v2.value())
    roi = QuadROI(0.5, 0.5, *args)
    return roi, [(0.5, 0.5), (0.5, 0.2), (0.2, 0.5)], lambda: (roi.vx.value(), roi.vy.value())


KINDS = ['polygon', 'rectangle', 'ellipse', 'range', 'quadrant']


@pytest.mark.parametrize('slip', [0, 8])
@pytest.mark.parametrize('kind', KINDS)
def test_drawing_over_a_gate_does_not_change_it(plot, kind, slip):
    roi, points, geometry = _gate(kind, plot)
    before = geometry()
    tool = PolygonROIConstructor(plot)
    for point in points:
        plot.click(*point, slip=slip)
    assert geometry() == before
    assert [(v.x(), v.y()) for v in tool.vertices] == [pytest.approx(p, abs=0.005) for p in points]


@pytest.mark.parametrize('slip', [0, 8])
def test_a_vertex_can_be_placed_on_a_gate_label(plot, slip):
    roi, _, _ = _gate('polygon', plot)
    roi.label.setPos(0.7, 0.9)
    before = roi.label.pos()
    tool = PolygonROIConstructor(plot)
    plot.click(0.72, 0.88, slip=slip)
    assert roi.label.pos() == before
    assert len(tool.vertices) == 1


@pytest.mark.parametrize('slip', [0, 3, 8])
def test_double_click_finishes_and_gates_can_be_moved_again(plot, slip):
    roi, _, geometry = _gate('polygon', plot)
    PolygonROIConstructor(plot)
    corners = [(0.61, 0.61), (0.9, 0.61), (0.9, 0.9)]
    for corner in corners[:-1]:
        plot.click(*corner)
    plot.double_click(*corners[-1], slip=slip)
    assert plot.created == [[pytest.approx(c, abs=0.005) for c in corners]]

    before = geometry()
    plot.click(0.6, 0.6, slip=20)
    assert geometry() != before
    label_before = roi.label.pos()
    roi.label.setPos(0.1, 0.9)
    plot.click(0.12, 0.88, slip=20)
    assert roi.label.pos() not in (label_before, QPointF(0.1, 0.9))
