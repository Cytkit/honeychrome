"""
Right-click help and feedback for the whole app.

A right-click anywhere offers help on the item under the mouse, "Report a
problem" and "Request a change". Where the item has a right-click menu of its
own, the three entries are added to it as a "Help and Feedback" submenu;
elsewhere they are shown as a menu of their own. Widgets and plugins need no
code for this.

How it works: each window is watched for right-button presses. A press starts
the MenuWatcher, which adds the submenu to the first menu to open. If the button
is released without a drag and no menu or dialog has opened, the stand-alone
menu is shown. Waiting for the release suits every platform: macOS opens
right-click menus on the press and Windows on the release.

The help text is taken from what the app already has: the tooltip of the item
or of what contains it, the nearest "Show Help" text, and the matching page of
the online documentation. help_notes.py says how to add text where a tooltip or
a "Show Help" button does not fit.
"""
import re
from html import escape
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPoint, QTimer
from PySide6.QtGui import QAction, QGuiApplication, Qt, QTextDocumentFragment, QWindow
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QAbstractSlider, QAbstractSpinBox, QApplication,
                               QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGraphicsView, QGroupBox,
                               QHeaderView, QLabel, QLineEdit, QMainWindow, QMenu, QStackedWidget, QTabBar, QTabWidget,
                               QTextBrowser, QVBoxLayout, QWidget)
from shiboken6 import isValid

from honeychrome.controller_components.user_report import CHANGE_REQUEST, PROBLEM, recent_warnings, scrub_paths
from honeychrome.settings import experiments_folder
from honeychrome.view_components.help_notes import column_help, page_help
from honeychrome.view_components.help_toggle_widget import HelpToggleWidget
from honeychrome.view_components.report_dialog import ReportDialog
from honeychrome.view_components.side_tab_widget import SideTabWidget

MENU_TITLE = 'Help and Feedback'
_MENU_NAME = 'help_and_feedback'
_SEPARATOR_NAME = 'help_and_feedback_separator'
MAX_NAME_CHARS = 60

DOCS_URL = 'https://honeychrome.cytkit.com/docs/'
# documentation page by page name, the innermost page that is listed being used
DOC_PAGES = {
    'Raw Data': 'plots-and-gating/plots-and-gates/',
    'Unmixed Data': 'plots-and-gating/plots-and-gates/',
    'Spectral Process': 'unmixing/spectral-unmixing/',
    'AutoSpectral': 'unmixing/autospectral/',
    'Autofluorescence': 'unmixing/autofluorescence/',
    'Noise': 'unmixing/noise-model/',
    'Spectral Variants': 'unmixing/spectral-variants/',
    'Spectral Correction': 'unmixing/spectral-correction/',
    'Simple Stats': 'statistics/simple-stats/',
    'Cytkit Hardware': 'instrument/acquisition/',
    'Sample panel': 'instrument/acquisition/',
}

# buttons shared by many dialogs
_STANDARD_BUTTONS = {
    QDialogButtonBox.StandardButton.Ok: 'Apply the choices made here and close the window.',
    QDialogButtonBox.StandardButton.Cancel: 'Close the window without applying any change.',
    QDialogButtonBox.StandardButton.Close: 'Close the window.',
    QDialogButtonBox.StandardButton.RestoreDefaults: 'Put every setting in this window back to its original value.',
}

_KINDS = ((QHeaderView, 'table heading'), (QAbstractItemView, 'table or list'), (QGraphicsView, 'plot'),
          (QComboBox, 'drop-down'), (QAbstractSpinBox, 'number box'), (QAbstractSlider, 'slider'),
          (QLineEdit, 'text box'))


# ---------------------------------------------------------------- the clicked item

def _plain(text: str) -> str:
    """*text* on one line without mark-up, shortened to a name."""
    if Qt.mightBeRichText(text):
        text = QTextDocumentFragment.fromHtml(text).toPlainText()
    text = re.sub(r'\s+', ' ', text.replace('&&', '\0').replace('&', '').replace('\0', '&')).strip(' :')
    return text[:MAX_NAME_CHARS]


def _layout_holding(layout, widget):
    """The layout, *layout* itself or one nested in it, that holds *widget* directly."""
    if layout is None:
        return None
    if layout.indexOf(widget) >= 0:
        return layout
    for i in range(layout.count()):
        found = _layout_holding(layout.itemAt(i).layout(), widget)
        if found is not None:
            return found
    return None


def _label_beside(widget) -> str:
    """The text of the label that names *widget*: its form row's, or the one just before it."""
    parent = widget.parentWidget()
    layout = _layout_holding(QWidget.layout(parent), widget) if parent is not None else None
    if layout is None:
        return ''
    if isinstance(layout, QFormLayout):
        label = layout.labelForField(widget)
    else:
        index = layout.indexOf(widget)
        label = layout.itemAt(index - 1).widget() if index > 0 else None
    return _plain(label.text()) if isinstance(label, QLabel) else ''


def _control_beside(label):
    """The control that *label* names: its form row's, or the one just after it."""
    if label.buddy() is not None:
        return label.buddy()
    parent = label.parentWidget()
    layout = _layout_holding(QWidget.layout(parent), label) if parent is not None else None
    if layout is None:
        return None
    if isinstance(layout, QFormLayout):
        row, role = layout.getWidgetPosition(label)
        item = layout.itemAt(row, QFormLayout.ItemRole.FieldRole) if role == QFormLayout.ItemRole.LabelRole else None
    else:
        item = layout.itemAt(layout.indexOf(label) + 1)
    control = item.widget() if item is not None else None
    return None if isinstance(control, QLabel) else control


def _owner(widget):
    """The control *widget* belongs to: a table for its scrolled area, a drop-down for its text box."""
    parent = widget.parentWidget()
    if parent is None:
        return widget
    if hasattr(parent, 'viewport') and parent.viewport() is widget:
        return parent
    if isinstance(widget, QLineEdit) and isinstance(parent, (QComboBox, QAbstractSpinBox)):
        return parent
    return widget


def item_name(widget, global_pos: QPoint | None = None) -> str:
    """What the user would call *widget*, or '' if it has no name.

    The contents of tables and text boxes are never used, as they can hold sample names."""
    widget = _owner(widget)
    if isinstance(widget, QTabBar):
        index = widget.tabAt(widget.mapFromGlobal(global_pos)) if global_pos is not None else -1
        return f'{_plain(widget.tabText(index))} tab' if index >= 0 else ''
    if widget.accessibleName():
        return _plain(widget.accessibleName())
    if isinstance(widget, QAbstractButton) and _plain(widget.text()):
        return _plain(widget.text())
    if isinstance(widget, QLabel):
        # a longer text is a note, not a name
        text = _plain(widget.text())
        return text if len(text) < MAX_NAME_CHARS else ''
    if isinstance(widget, QGroupBox):
        return _plain(widget.title())
    for widget_class, kind in _KINDS:
        if isinstance(widget, widget_class):
            return _label_beside(widget) or kind
    return ''


def page_names(widget) -> list:
    """The pages *widget* is on, outermost first, e.g. ['Honeycluster', 'Stats']."""
    names = []
    ancestor = widget
    while ancestor is not None:
        if isinstance(ancestor, QTabWidget):
            for i in range(ancestor.count()):
                page = ancestor.widget(i)
                if page is widget or page.isAncestorOf(widget):
                    names.append(_plain(ancestor.tabText(i)))
                    break
        elif isinstance(ancestor, SideTabWidget):
            names.append(_plain(ancestor.tabText(ancestor.currentIndex())))
        elif ancestor.isWindow() and not isinstance(ancestor, QMainWindow) and ancestor.windowTitle():
            names.append(_plain(ancestor.windowTitle()))
        ancestor = ancestor.parentWidget()
    return [name for name in reversed(names) if name]


def _own_help(widget) -> str:
    """The text given to *widget* itself."""
    text = widget.toolTip() or widget.whatsThis()
    if not text and isinstance(widget, QAbstractButton) and isinstance(widget.parentWidget(), QDialogButtonBox):
        text = _STANDARD_BUTTONS.get(widget.parentWidget().standardButton(widget), '')
    return text


def _help_at(view, viewport_point: QPoint) -> str:
    """The text of the heading, cell, column or tab of *view* at this point."""
    tip = None
    if isinstance(view, QTabBar):
        tip = view.tabToolTip(view.tabAt(viewport_point))
    elif isinstance(view, QHeaderView):
        if view.model() is not None:
            section = view.logicalIndexAt(viewport_point)
            tip = view.model().headerData(section, view.orientation(), Qt.ItemDataRole.ToolTipRole)
            table = view.parentWidget()
            if not tip and view.orientation() == Qt.Orientation.Horizontal and isinstance(table, QAbstractItemView):
                tip = column_help(table, section)
    elif isinstance(view, QAbstractItemView):
        index = view.indexAt(viewport_point)
        tip = index.data(Qt.ItemDataRole.ToolTipRole) or column_help(view, index.column())
    return str(tip) if tip else ''


def tooltip_of(widget, global_pos: QPoint | None = None) -> str:
    """The text for the item at this point: its own, or that of what contains it."""
    if global_pos is not None:
        tip = _help_at(_owner(widget), widget.mapFromGlobal(global_pos))
        if tip:
            return tip
    if isinstance(widget, QLabel) and not _own_help(widget):
        control = _control_beside(widget)
        if control is not None and _own_help(control):
            return _own_help(control)
    cell = child = None
    while widget is not None:
        if cell is not None and isinstance(widget, QAbstractItemView) and child is widget.viewport():
            # a control inside a cell: its column's text
            tip = column_help(widget, widget.indexAt(cell.geometry().center()).column())
            if tip:
                return tip
        if _own_help(widget):
            return _own_help(widget)
        if widget.isWindow():
            break
        cell, child = child, widget
        widget = widget.parentWidget()
    return ''


def _is_on_open_page(widget, ancestor) -> bool:
    """False if *widget* is, within *ancestor*, on a page of a stack or tab set that is not the open one."""
    while widget is not ancestor:
        parent = widget.parentWidget()
        if isinstance(parent, QStackedWidget) and parent.currentWidget() is not widget:
            return False
        widget = parent
    return True


def _help_within(page) -> str:
    """The help text of *page*, or of the page open inside it."""
    if page_help(page):
        return page_help(page)
    candidates = [page] if isinstance(page, HelpToggleWidget) else page.findChildren(HelpToggleWidget)
    for candidate in candidates:
        if candidate.help_label.text() and _is_on_open_page(candidate, page):
            return candidate.help_label.text()
    return ''


def page_help_of(widget) -> str:
    """The help text of the page *widget* is on: the nearest there is.

    A "Show Help" button may itself be hidden, as it is in focus mode or before a page has data."""
    ancestor = widget
    while ancestor is not None:
        text = _help_within(ancestor)
        if text or ancestor.isWindow():
            return text
        ancestor = ancestor.parentWidget()
    return ''


def page_opened_by(widget, global_pos: QPoint | None):
    """(page, its name) for a right-click on the tab or side-list entry that opens it, else (None, '')."""
    if global_pos is None:
        return None, ''
    view = _owner(widget)
    point = widget.mapFromGlobal(global_pos)
    tabs = view.parentWidget()
    if isinstance(view, QTabBar) and isinstance(tabs, QTabWidget) and view.tabAt(point) >= 0:
        index = view.tabAt(point)
    elif isinstance(tabs, SideTabWidget) and isinstance(view, QAbstractItemView) and view.indexAt(point).isValid():
        index = view.indexAt(point).row()
    else:
        return None, ''
    return tabs.widget(index), _plain(tabs.tabText(index))


def docs_url_for(pages: list) -> str:
    """The documentation page for the innermost of *pages* that has one."""
    for name in reversed(pages):
        if name in DOC_PAGES:
            return DOCS_URL + DOC_PAGES[name]
    return DOCS_URL


class ClickContext:
    """Where a right-click landed."""

    def __init__(self, widget: QWidget, global_pos: QPoint | None = None):
        self.widget = widget
        self.global_pos = global_pos
        self.window = QWidget.window(widget)
        self.name = item_name(widget, global_pos)
        self.pages = page_names(widget)
        self.opens, self.opens_name = page_opened_by(widget, global_pos)

    @property
    def where(self) -> str:
        """The place in the app, e.g. 'Honeycluster › Stats › FDR threshold'."""
        return scrub_paths(' › '.join(self.pages + ([self.name] if self.name else [])))


class HelpDialog(QDialog):
    """The help found for one right-clicked item."""

    def __init__(self, context: ClickContext, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle('Help')
        self.resize(640, 480)
        sections = []
        if context.name:
            sections.append(f'<h2>{escape(context.name)}</h2>')
        if not context.widget.isEnabled():
            sections.append('<p><i>This is greyed out at the moment, so it cannot be used yet.</i></p>')
        tip = tooltip_of(context.widget, context.global_pos)
        if tip:
            sections.append(tip if Qt.mightBeRichText(tip)
                            else f'<p>{escape(tip)}</p>'.replace('\n', '<br>'))
        if context.opens is not None:
            pages = context.pages + [context.opens_name]
            about = _help_within(context.opens)
        else:
            pages = context.pages
            about = page_help_of(context.widget)
        if about:
            page = f': {escape(pages[-1])}' if pages else ''
            sections.append(f'<h2>About this page{page}</h2>{about}')
        if not tip and not about:
            sections.append('<p>There is no built-in help for this yet. The online documentation may cover it.</p>')
        sections.append(f'<p><a href="{docs_url_for(pages)}">Open the online documentation</a></p>')

        layout = QVBoxLayout(self)
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        self.browser.setHtml(''.join(sections))
        layout.addWidget(self.browser)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)


# ---------------------------------------------------------------- the right-click

class MenuWatcher(QObject):
    """Application event filter, installed only while a right-click is being handled.

    A menu is polished, or given its window, just before it is laid out; from
    then on its aboutToShow signal tells when entries can still be added. A menu
    that gave neither sign gets them as it is shown, and grows to fit."""

    _WATCHED = 'help_and_feedback_watched'

    def __init__(self, help_and_feedback):
        super().__init__(help_and_feedback)
        self._help_and_feedback = help_and_feedback

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in (QEvent.Type.Polish, QEvent.Type.PlatformSurface):
            if isinstance(obj, QMenu) and not obj.property(self._WATCHED):
                obj.setProperty(self._WATCHED, True)
                obj.aboutToShow.connect(self._on_about_to_show)
        elif kind == QEvent.Type.Show and isinstance(obj, QMenu):
            self._help_and_feedback.add_to_menu(obj)
        return False

    def _on_about_to_show(self):
        menu = self.sender()
        if isinstance(menu, QMenu):
            self._help_and_feedback.add_to_menu(menu)


class HelpAndFeedback(QObject):
    """Adds help and feedback to every right-click in *app*."""

    def __init__(self, app: QApplication, controller=None, parent=None):
        super().__init__(parent)
        self._app = app
        self._controller = controller
        self._context = None      # the right-click being handled, None once a menu has opened
        self._modal = None        # the modal dialog open at the press
        self._menu_watcher = MenuWatcher(self)
        app.focusWindowChanged.connect(self._watch_windows)
        self._watch_windows()

    def _watch_windows(self, _window=None):
        for window in QGuiApplication.topLevelWindows():
            if window.type() not in (Qt.WindowType.Popup, Qt.WindowType.ToolTip):
                window.installEventFilter(self)

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress and isinstance(obj, QWindow):
            self._finish()
            if event.button() == Qt.MouseButton.RightButton:
                self._start(event.globalPosition().toPoint())
        elif (kind == QEvent.Type.MouseButtonRelease and self._context is not None and isinstance(obj, QWindow)
                and event.button() == Qt.MouseButton.RightButton):
            moved = (event.globalPosition().toPoint() - self._context.global_pos).manhattanLength()
            if moved >= QApplication.startDragDistance():
                self._finish()
            else:
                # after every handler of this click has run
                QTimer.singleShot(0, self._show_own_menu)
        return False

    def _start(self, global_pos: QPoint):
        widget = QApplication.widgetAt(global_pos)
        if widget is None:
            return
        self._context = ClickContext(widget, global_pos)
        self._modal = QApplication.activeModalWidget()
        self._app.installEventFilter(self._menu_watcher)

    def _finish(self):
        """End the handling of this right-click and return where it was."""
        context, self._context = self._context, None
        self._modal = None
        if context is not None:
            self._app.removeEventFilter(self._menu_watcher)
        return context

    def _show_own_menu(self):
        if self._context is None:
            return
        something_opened = (QApplication.activePopupWidget() is not None
                            or QApplication.activeModalWidget() is not self._modal)
        context = self._finish()
        if something_opened or not isValid(context.widget):
            return
        menu = QMenu(context.window)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._add_actions(menu, context)
        menu.popup(context.global_pos)

    def add_to_menu(self, menu: QMenu):
        """Add the submenu to *menu*, opened by the right-click being handled."""
        context = self._finish()
        if context is None:
            return
        # a menu kept and shown again still has the entries of its last right-click
        for old in menu.findChildren(QMenu, _MENU_NAME, Qt.FindChildOption.FindDirectChildrenOnly):
            menu.removeAction(old.menuAction())
            old.deleteLater()
        for old in menu.findChildren(QAction, _SEPARATOR_NAME, Qt.FindChildOption.FindDirectChildrenOnly):
            menu.removeAction(old)
            old.deleteLater()
        if menu.actions():
            menu.addSeparator().setObjectName(_SEPARATOR_NAME)
            submenu = menu.addMenu(MENU_TITLE)
            submenu.setObjectName(_MENU_NAME)
            self._add_actions(submenu, context)
        else:
            self._add_actions(menu, context)

    def _add_actions(self, menu: QMenu, context: ClickContext):
        name = f' on “{context.name}”' if context.name else ''
        for text, slot in ((f'Help{name}'.replace('&', '&&'), lambda: self.show_help(context)),
                           ('Report a Problem', lambda: self.show_report(PROBLEM, context)),
                           ('Request a Change', lambda: self.show_report(CHANGE_REQUEST, context))):
            # once the menu has closed and the code that opened it has finished
            menu.addAction(text).triggered.connect(lambda _checked=False, s=slot: QTimer.singleShot(0, s))

    def show_help(self, context: ClickContext):
        if isValid(context.widget):
            HelpDialog(context, parent=context.window).show()

    def show_report(self, kind: str, context: ClickContext):
        """Open the form for *kind* (user_report.PROBLEM or CHANGE_REQUEST)."""
        if not isValid(context.window):
            return
        gate = getattr(self._controller, 'job_gate', None)
        holder = gate.holder if gate is not None else None
        ReportDialog(kind, where=context.where, window=context.window,
                     running_job=scrub_paths(str(holder[0])) if holder else '',
                     log_text=recent_warnings(Path.home() / experiments_folder / 'honeychrome.log'),
                     parent=context.window).show()
