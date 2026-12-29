"""
Figures in their own window.

``FigureDock`` moves the figure areas a plugin registers (usually its figure
tab widgets) into one separate window per plugin, and back. The figure areas
are moved, not copied, so the window stays live: changing the comparison,
population, sample or figure options on the page redraws the figures in the
window. Pop Out, which opens a fixed copy of one figure, is unaffected.

While the figures are undocked, each area's place on its page holds a short
note with Show window and Dock buttons. Opening the page an area came from
brings that area to the front of the window, so the window follows the page
in use. Closing the window docks the figures, as does loading or reloading
an experiment. The window's size and position are remembered per plugin.

Use::

    dock = FigureDock(owner, 'automated_gating', "Automated Gating figures", bus=bus)
    dock.add(figure_tabs, "Figures")          # a QTabWidget gets the button in its corner
    button = dock.add(view_stack, "Results", header=view_stack.selector)
    selector_layout.addWidget(button)         # otherwise place the button yourself

*header* is a widget that belongs above the area in the window, such as the
drop-down that chooses its views; it moves with the area.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QPushButton, QScrollArea, QSplitter, QTabWidget, QToolButton,
    QVBoxLayout, QWidget,
)

__all__ = ['FigureDock', 'UNDOCK_TEXT', 'DOCK_TEXT']

log = logging.getLogger(__name__)

_SETTINGS = ('honeychrome', 'figure_dock')
UNDOCK_TEXT = "⇱ Undock"
DOCK_TEXT = "⇲ Dock"
_UNDOCK_TIP = ("Move the figures to their own window. The window stays up to date as you "
               "change the choices on the page, and can go on another screen.")
_DOCK_TIP = "Put the figures back on the page."
_DEFAULT_SIZE = (1000, 760)


def _layout_holding(layout, widget):
    """The layout, *layout* or one nested in it, that holds *widget*."""
    if layout is None:
        return None
    if layout.indexOf(widget) >= 0:
        return layout
    for i in range(layout.count()):
        found = _layout_holding(layout.itemAt(i).layout(), widget)
        if found is not None:
            return found
    return None


def _swap(old: QWidget, new: QWidget) -> bool:
    """Put *new* where *old* is (a scroll area, a splitter or a layout),
    taking *old* out. Returns False when *old*'s place is not one of these."""
    parent = old.parentWidget()
    if parent is None:
        return False
    scroll = parent.parentWidget()
    if isinstance(scroll, QScrollArea) and scroll.widget() is old:
        scroll.takeWidget()
        scroll.setWidget(new)
    elif isinstance(parent, QSplitter):
        parent.replaceWidget(parent.indexOf(old), new)
    else:
        layout = _layout_holding(parent.layout(), old)
        if layout is None:
            return False
        layout.replaceWidget(old, new, Qt.FindChildOption.FindDirectChildrenOnly)
    new.show()
    return True


class _Placeholder(QWidget):
    """What an undocked area's page shows: a note, Show window and Dock."""

    shown = Signal()

    def __init__(self, dock: 'FigureDock'):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        note = QLabel("These figures are in their own window.")
        note.setStyleSheet("color: grey;")
        layout.addWidget(note)
        row = QHBoxLayout()
        show_button = QPushButton("Show window")
        show_button.setToolTip('Bring the window with these figures to the front.')
        show_button.clicked.connect(dock.show_window)
        dock_button = QPushButton(DOCK_TEXT)
        dock_button.setToolTip(_DOCK_TIP)
        dock_button.clicked.connect(dock.dock)
        row.addWidget(show_button)
        row.addWidget(dock_button)
        row.addStretch()
        layout.addLayout(row)
        layout.addStretch()

    def showEvent(self, event):
        super().showEvent(event)
        self.shown.emit()


class _Area:
    """One registered figure area and the widgets that stand in for it."""

    def __init__(self, dock, container, label, header):
        self.container = container
        self.label = label
        self.header = header
        self.placeholder = _Placeholder(dock)
        self.header_placeholder = None
        if header is not None:
            self.header_placeholder = QLabel("in the figure window")
            self.header_placeholder.setStyleSheet("color: grey;")
        self.page = None
        self.min_height = 0
        self.undocked = False


class _FigureWindow(QWidget):
    """The separate window: one tab per area, the tab bar hidden when the
    plugin has a single area. Closing it docks the figures."""

    def __init__(self, dock: 'FigureDock', title: str, parent: QWidget):
        super().__init__(parent, Qt.WindowType.Window)
        self._dock = dock
        # Does not keep the application running once the main window closes.
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setWindowTitle(title)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setTabBarAutoHide(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.tabs)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(500)
        self._save_timer.timeout.connect(dock.save_geometry)

    def moveEvent(self, event):
        super().moveEvent(event)
        self._save_timer.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._save_timer.start()

    def closeEvent(self, event):
        self._dock.dock()
        event.accept()


class FigureDock(QObject):
    """
    One separate figure window for a plugin, holding the figure areas
    registered with ``add`` while undocked.

    owner : the plugin widget; the window belongs to it and closes with it.
    key   : the plugin's key for the remembered window size and position.
    title : the window title.
    bus   : the app's event bus; loading or reloading an experiment docks.
    """

    dockedChanged = Signal(bool)

    def __init__(self, owner: QWidget, key: str, title: str, bus=None):
        super().__init__(owner)
        self._owner = owner
        self._key = key
        self._title = title
        self._areas: list[_Area] = []
        self._buttons: list[QToolButton] = []
        self._window: _FigureWindow | None = None
        self._undocked = False
        if bus is not None:
            for name in ('loadExpRequested', 'reloadExpRequested'):
                signal = getattr(bus, name, None)
                if signal is not None:
                    signal.connect(lambda *_args: self.dock())

    @property
    def is_docked(self) -> bool:
        return not self._undocked

    def add(self, container: QWidget, label: str, header: QWidget | None = None) -> QToolButton:
        """Register *container* (shown in the window under the tab *label*,
        below *header* if given). Returns its Undock/Dock button, already in
        the top-right corner of a QTabWidget *container* without a header
        or corner widget; otherwise the caller places it."""
        area = _Area(self, container, label, header)
        area.placeholder.shown.connect(lambda a=area: self._bring_forward(a))
        self._areas.append(area)
        button = self.toggle_button()
        if (header is None and isinstance(container, QTabWidget)
                and container.cornerWidget(Qt.Corner.TopRightCorner) is None):
            container.setCornerWidget(button, Qt.Corner.TopRightCorner)
            button.show()
        if self._undocked:
            self._undock_area(area)
        return button

    def toggle_button(self) -> QToolButton:
        """A button that undocks or docks this plugin's figures."""
        button = QToolButton()
        button.setAutoRaise(True)
        button.clicked.connect(self.toggle)
        self._buttons.append(button)
        button.destroyed.connect(lambda _obj=None, b=button: self._forget_button(b))
        self._sync_button(button)
        # A tab widget with no tabs yet gives its corner no height.
        button.setMinimumHeight(button.sizeHint().height())
        return button

    def toggle(self):
        if self._undocked:
            self.dock()
        else:
            self.undock()

    def undock(self):
        """Move the figure areas into the window and show it."""
        if self._undocked or not self._areas:
            return
        window = self._ensure_window()
        moved = [self._undock_area(area) for area in self._areas]
        if not any(moved):
            return
        self._undocked = True
        self._restore_geometry()
        window.show()
        window.raise_()
        window.activateWindow()
        self._sync_buttons()
        self.dockedChanged.emit(False)

    def dock(self):
        """Put the figure areas back on their pages and hide the window."""
        if not self._undocked:
            return
        self.save_geometry()
        for area in self._areas:
            if not area.undocked:
                continue
            if area.header is not None:
                area.page.layout().removeWidget(area.header)
                _swap(area.header_placeholder, area.header)
                area.header_placeholder.hide()
            area.page.layout().removeWidget(area.container)
            _swap(area.placeholder, area.container)
            area.placeholder.hide()
            area.container.setMinimumHeight(area.min_height)
            area.undocked = False
        self._undocked = False
        if self._window is not None:
            self._window.hide()
        self._sync_buttons()
        self.dockedChanged.emit(True)

    def show_window(self):
        """Bring the window to the front, if undocked."""
        if self._undocked and self._window is not None:
            self._window.showNormal()
            self._window.raise_()
            self._window.activateWindow()

    def save_geometry(self):
        if self._window is not None and self._window.isVisible():
            QSettings(*_SETTINGS).setValue(f'{self._key}/geometry', self._window.saveGeometry())

    # ------------------------------------------------------------------

    def _ensure_window(self) -> _FigureWindow:
        if self._window is None:
            self._window = _FigureWindow(self, self._title, self._owner)
        return self._window

    def _undock_area(self, area: _Area) -> bool:
        window = self._ensure_window()
        if area.page is None:
            area.page = QWidget()
            page_layout = QVBoxLayout(area.page)
            page_layout.setContentsMargins(0, 0, 0, 0)
            page_layout.setSpacing(4)
            window.tabs.addTab(area.page, area.label)
        if not _swap(area.container, area.placeholder):
            log.warning("figure dock: %s could not be undocked from its page", area.label)
            return False
        if area.header is not None and not _swap(area.header, area.header_placeholder):
            area.header = None
        layout = area.page.layout()
        if area.header is not None:
            layout.addWidget(area.header)
            area.header.show()
        layout.addWidget(area.container, stretch=1)
        area.min_height = area.container.minimumHeight()
        area.container.setMinimumHeight(0)
        area.container.show()
        area.undocked = True
        return True

    def _restore_geometry(self):
        stored = QSettings(*_SETTINGS).value(f'{self._key}/geometry')
        if stored is None or not self._window.restoreGeometry(stored):
            self._window.resize(*_DEFAULT_SIZE)

    def _bring_forward(self, area: _Area):
        if self._undocked and area.undocked and self._window is not None:
            self._window.tabs.setCurrentWidget(area.page)

    def _sync_buttons(self):
        for button in list(self._buttons):
            self._sync_button(button)

    def _sync_button(self, button: QToolButton):
        try:
            button.setText(DOCK_TEXT if self._undocked else UNDOCK_TEXT)
            button.setToolTip(_DOCK_TIP if self._undocked else _UNDOCK_TIP)
        except RuntimeError:
            self._forget_button(button)

    def _forget_button(self, button):
        if button in self._buttons:
            self._buttons.remove(button)
