"""
test_figure_dock.py
-------------------
FigureDock (view_components/figure_dock.py) moves registered figure areas
into one window and back to the same places: a layout (with its stretch),
a nested layout (a header) and a scroll area. Runs off screen.
"""

import os

import pytest

pytest.importorskip('PySide6')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtCore import QObject, Qt, Signal  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QHBoxLayout, QLabel, QScrollArea, QTabWidget, QVBoxLayout, QWidget,
)

from honeychrome.view_components import figure_dock as fd  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class _Bus(QObject):
    loadExpRequested = Signal(str)
    reloadExpRequested = Signal()


def _page():
    """A page with a figure tab widget in a layout (stretch 1) and, in a
    scroll area, a second one."""
    root = QWidget()
    lay = QVBoxLayout(root)
    above, below = QLabel('above'), QLabel('below')
    tabs = QTabWidget()
    tabs.addTab(QLabel('figure'), 'One')
    lay.addWidget(above)
    lay.addWidget(tabs, stretch=1)
    lay.addWidget(below)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scrolled = QTabWidget()
    scrolled.addTab(QLabel('enrichment'), 'Dot plot')
    scroll.setWidget(scrolled)
    lay.addWidget(scroll)
    return root, lay, tabs, scroll, scrolled


def test_undock_and_dock_restore_places(app):
    root, lay, tabs, scroll, scrolled = _page()
    bus = _Bus()
    dock = fd.FigureDock(root, 'test_dock', 'Test figures', bus=bus)
    button = dock.add(tabs, 'Figures')
    dock.add(scrolled, 'Enrichment')
    assert tabs.cornerWidget(Qt.Corner.TopRightCorner) is button
    assert button.text() == fd.UNDOCK_TEXT
    root.show()
    app.processEvents()

    dock.undock()
    app.processEvents()
    assert not dock.is_docked and button.text() == fd.DOCK_TEXT
    window = dock._window
    assert window.isVisible() and window.tabs.count() == 2
    assert tabs.window() is window and scrolled.window() is window
    assert lay.indexOf(tabs) < 0 and scroll.widget() is not scrolled
    assert lay.stretch(1) == 1
    assert tabs.minimumHeight() == 0

    window.close()                      # closing the window docks
    app.processEvents()
    assert dock.is_docked and not window.isVisible()
    assert lay.indexOf(tabs) == 1 and lay.stretch(1) == 1 and scroll.widget() is scrolled
    assert tabs.window() is root and not tabs.isHidden() and not scrolled.isHidden()

    dock.undock()
    bus.loadExpRequested.emit('x.kit')  # a new experiment docks
    assert dock.is_docked and lay.indexOf(tabs) == 1
    root.close()


def test_header_in_nested_layout_moves_with_its_area(app):
    root = QWidget()
    lay = QVBoxLayout(root)
    row = QHBoxLayout()
    row.addWidget(QLabel('View:'))
    selector = QLabel('selector')
    row.addWidget(selector, stretch=1)
    lay.addLayout(row)
    views = QWidget()
    lay.addWidget(views, stretch=1)
    dock = fd.FigureDock(root, 'test_dock_header', 'Header figures')
    button = dock.add(views, 'Results', header=selector)
    assert button.parent() is None       # placed by the caller
    root.show()
    dock.undock()
    app.processEvents()
    assert selector.window() is dock._window and row.indexOf(selector) < 0
    dock.dock()
    assert row.indexOf(selector) == 1 and row.stretch(1) == 1 and lay.indexOf(views) == 1
    root.close()


def test_showing_a_page_brings_its_area_forward(app):
    root, lay, tabs, scroll, scrolled = _page()
    pages = QTabWidget()
    other = QWidget()
    pages.addTab(root, 'Results')
    pages.addTab(other, 'Other')
    dock = fd.FigureDock(pages, 'test_dock_follow', 'Follow figures')
    dock.add(tabs, 'Figures')
    pages.show()
    dock.undock()
    window = dock._window
    blank = QWidget()
    window.tabs.addTab(blank, 'Blank')
    window.tabs.setCurrentWidget(blank)
    pages.setCurrentIndex(1)
    app.processEvents()
    pages.setCurrentIndex(0)            # the placeholder's page is shown again
    app.processEvents()
    assert window.tabs.currentWidget() is dock._areas[0].page
    dock.dock()
    pages.close()
