"""Right-click help and feedback: when its menu appears, and what it finds.

Presses are sent to the window, as the system sends them, so they pass through
the same route as a real click.
"""
import pytest
import shiboken6
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QListWidget, QMenu,
                               QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout,
                               QWidget)

from honeychrome.controller_components.user_report import CHANGE_REQUEST, PROBLEM, ReportError
from honeychrome.view_components import report_dialog
from honeychrome.view_components.context_help import (MENU_TITLE, ClickContext, HelpAndFeedback, HelpDialog,
                                                      docs_url_for, page_help_of, tooltip_of)
from honeychrome.view_components.help_notes import column_help, page_help, set_column_help, set_page_help
from honeychrome.view_components.help_toggle_widget import HelpToggleWidget
from honeychrome.view_components.report_dialog import ReportDialog

OWN_ENTRIES = ['Report a Problem', 'Request a Change']


class _MenuButton(QPushButton):
    """A button with a right-click menu of its own, opened on the press."""

    def __init__(self, text, menu=None):
        super().__init__(text)
        self.kept_menu = menu
        self.chosen = 'nothing yet'

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            menu = self.kept_menu or QMenu(self)
            if self.kept_menu is None:
                menu.addAction('Own action')
            self.chosen = menu.exec(event.globalPosition().toPoint())


@pytest.fixture
def page(qtbot):
    tabs = QTabWidget()
    first = QWidget()
    layout = QVBoxLayout(first)
    layout.addWidget(HelpToggleWidget(text='<p>Help for the first page</p>'))
    tabs.plain = QPushButton('&Plain')
    tabs.plain.setToolTip('What the plain button does')
    tabs.disabled = QPushButton('Greyed')
    tabs.disabled.setToolTip('Needs a sample')
    tabs.disabled.setEnabled(False)
    tabs.own = _MenuButton('Own')
    tabs.kept = _MenuButton('Kept', QMenu())
    tabs.kept.kept_menu.addAction('Kept action')
    row = QHBoxLayout()
    tabs.spin = QSpinBox()
    row.addWidget(QLabel('FDR threshold:'))
    row.addWidget(tabs.spin)
    for widget in (tabs.plain, tabs.disabled, tabs.own, tabs.kept):
        layout.addWidget(widget)
    layout.addLayout(row)
    second = QWidget()
    form = QFormLayout(second)
    tabs.field = QSpinBox()
    form.addRow('Cells:', tabs.field)
    second_help = HelpToggleWidget(text='<p>Help for the second page</p>')
    form.addRow(second_help)
    tabs.addTab(first, 'Raw Data')
    tabs.addTab(second, 'Second')
    qtbot.addWidget(tabs)
    tabs.help = HelpAndFeedback(QApplication.instance())
    tabs.show()
    qtbot.waitExposed(tabs)
    tabs.help._watch_windows()
    yield tabs
    shiboken6.delete(tabs.help)


def _entries(menu):
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def _right_click(qtbot, page, widget, moved=QPoint(0, 0), choose=None):
    """Right-click *widget* and return the entries of every menu that opened."""
    from PySide6.QtCore import QTimer
    seen = []

    def look():
        menu = QApplication.activePopupWidget()
        if isinstance(menu, QMenu):
            seen.append(_entries(menu))
            for action in menu.actions():
                if action.text() == choose:
                    action.trigger()
            menu.close()

    timer = QTimer()
    timer.timeout.connect(look)
    timer.start(20)
    pos = widget.mapTo(page, widget.rect().center())
    window = page.windowHandle()
    QTest.mousePress(window, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, pos)
    QTest.mouseRelease(window, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, pos + moved)
    qtbot.wait(150)
    timer.stop()
    return seen


def test_plain_item_gets_one_menu(page, qtbot):
    seen = _right_click(qtbot, page, page.plain)
    assert seen == [['Help on “Plain”'] + OWN_ENTRIES]


def test_disabled_item_gets_the_menu(page, qtbot):
    assert _right_click(qtbot, page, page.disabled) == [['Help on “Greyed”'] + OWN_ENTRIES]


def test_item_with_its_own_menu_gets_only_that_menu_with_a_submenu(page, qtbot):
    assert _right_click(qtbot, page, page.own) == [['Own action', MENU_TITLE]]


def test_kept_menu_does_not_collect_submenus(page, qtbot):
    for _ in range(3):
        assert _right_click(qtbot, page, page.kept) == [['Kept action', MENU_TITLE]]


def test_drag_with_the_right_button_shows_no_menu(page, qtbot):
    assert _right_click(qtbot, page, page.plain, moved=QPoint(60, 0)) == []


def test_left_click_menu_is_left_alone(page, qtbot):
    QTest.mousePress(page.windowHandle(), Qt.MouseButton.RightButton)
    QTest.mousePress(page.windowHandle(), Qt.MouseButton.LeftButton)
    menu = QMenu(page)
    menu.addAction('Channel')
    menu.popup(page.mapToGlobal(QPoint(5, 5)))
    assert _entries(menu) == ['Channel']
    menu.close()


def test_text_box_keeps_its_standard_menu(page, qtbot):
    from PySide6.QtWidgets import QLineEdit
    box = page.spin.findChild(QLineEdit)
    pos = box.mapTo(page, box.rect().center())
    QTest.mousePress(page.windowHandle(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, pos)
    from PySide6.QtCore import QTimer
    seen = []

    def look():
        menu = QApplication.activePopupWidget()
        if menu is not None:
            seen.append(_entries(menu))
            menu.close()
    QTimer.singleShot(50, look)
    QApplication.sendEvent(box, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, box.rect().center(),
                                                  box.mapToGlobal(box.rect().center())))
    qtbot.wait(100)
    QTest.mouseRelease(page.windowHandle(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, pos)
    qtbot.wait(50)
    assert len(seen) == 1 and seen[0][-1] == MENU_TITLE and len(seen[0]) > 3
    assert QApplication.activePopupWidget() is None


def test_place_and_names(page):
    assert ClickContext(page.plain).where == 'Raw Data › Plain'
    assert ClickContext(page.spin).where == 'Raw Data › FDR threshold'
    page.setCurrentIndex(1)
    assert ClickContext(page.field).where == 'Second › Cells'


def test_help_comes_from_the_page_the_item_is_on(page):
    assert 'first page' in page_help_of(page.plain)
    page.setCurrentIndex(1)
    assert 'second page' in page_help_of(page.field)
    assert tooltip_of(page.disabled) == 'Needs a sample'


def test_help_dialog_shows_tooltip_page_help_and_docs(page, qtbot):
    dialog = HelpDialog(ClickContext(page.disabled), parent=page)
    qtbot.addWidget(dialog)
    text = dialog.browser.toPlainText()
    assert 'greyed out' in text and 'Needs a sample' in text and 'Help for the first page' in text
    assert 'plots-and-gating/plots-and-gates/' in dialog.browser.toHtml()


def test_page_that_keeps_its_layout_in_an_attribute_named_layout(qtbot):
    panel = QWidget()
    panel.layout = QVBoxLayout(panel)
    spin = QSpinBox()
    panel.layout.addWidget(QLabel('Level:'))
    panel.layout.addWidget(spin)
    qtbot.addWidget(panel)
    assert ClickContext(spin).where == 'Level'


def test_label_shows_the_help_of_the_control_it_names(page):
    page.spin.setToolTip('Share of false positives')
    label = next(w for w in page.findChildren(QLabel) if w.text() == 'FDR threshold:')
    assert tooltip_of(label) == 'Share of false positives'


def test_list_text_shows_only_on_right_click(qtbot):
    samples = QListWidget()
    samples.setWhatsThis('The samples')
    qtbot.addWidget(samples)
    assert samples.toolTip() == '' and tooltip_of(samples.viewport()) == 'The samples'


def test_help_set_on_a_page_without_a_help_button(page):
    set_page_help(page.widget(1), '<p>Set directly</p>')
    assert page_help(page.widget(1)) == '<p>Set directly</p>'
    page.setCurrentIndex(1)
    assert page_help_of(page.field) == '<p>Set directly</p>'


def test_tab_shows_the_help_of_the_page_it_opens(page, qtbot):
    bar = page.tabBar()
    context = ClickContext(bar, bar.mapToGlobal(bar.tabRect(1).center()))
    dialog = HelpDialog(context, parent=page)
    qtbot.addWidget(dialog)
    assert page.currentIndex() == 0 and 'second page' in dialog.browser.toPlainText()


def test_column_help_reaches_headings_cells_and_controls_in_cells(qtbot):
    table = QTableWidget(1, 2)
    table.setHorizontalHeaderLabels(['Gain', 'Extra'])
    set_column_help(table, {'Gain': 'Detector voltage', 'Not a column': 'Unused'})
    spin = QSpinBox()
    table.setCellWidget(0, 0, spin)
    table.setItem(0, 1, QTableWidgetItem('x'))
    qtbot.addWidget(table)
    table.show()
    qtbot.waitExposed(table)
    header = table.horizontalHeader().viewport()
    heading = QPoint(table.horizontalHeader().sectionViewportPosition(0) + 5, 5)
    assert column_help(table, 0) == 'Detector voltage' and column_help(table, 1) == ''
    assert tooltip_of(header, header.mapToGlobal(heading)) == 'Detector voltage'
    assert tooltip_of(spin, spin.mapToGlobal(spin.rect().center())) == 'Detector voltage'
    cell = table.visualItemRect(table.item(0, 1)).center()
    assert tooltip_of(table.viewport(), table.viewport().mapToGlobal(cell)) == ''


def test_column_help_survives_new_headings(qtbot):
    table = QTableWidget(0, 1)
    table.setHorizontalHeaderLabels(['Group'])
    set_column_help(table, {'Group': 'The group'})
    table.setColumnCount(2)
    table.setHorizontalHeaderLabels(['Sample', 'Group'])
    qtbot.addWidget(table)
    assert column_help(table, 1) == 'The group' and column_help(table, 0) == ''


def test_standard_buttons_are_explained(qtbot):
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
    qtbot.addWidget(box)
    assert 'without applying' in tooltip_of(box.button(QDialogButtonBox.StandardButton.Cancel))


def test_docs_page_of_the_innermost_page():
    assert docs_url_for(['AutoSpectral', 'Noise']).endswith('/unmixing/noise-model/')
    assert docs_url_for(['AutoSpectral', 'Unknown']).endswith('/unmixing/autospectral/')
    assert docs_url_for([]).endswith('/docs/')


def test_report_opens_from_the_menu(page, qtbot):
    _right_click(qtbot, page, page.plain, choose='Report a Problem')
    dialog = page.findChild(ReportDialog)
    assert dialog is not None and dialog.where.text() == 'Raw Data › Plain'
    dialog.close()


def test_form_needs_text_and_a_whole_email(page, qtbot):
    dialog = ReportDialog(PROBLEM, window=page)
    qtbot.addWidget(dialog)
    assert not dialog.send_button.isEnabled()
    dialog.description.setPlainText('It broke')
    assert dialog.send_button.isEnabled()
    dialog.email.setText('someone@')
    assert not dialog.send_button.isEnabled()
    dialog.email.setText('someone@lab.org')
    assert dialog.send_button.isEnabled()


def test_form_shows_the_log_it_sends_and_no_screenshot_by_default(page, qtbot):
    dialog = ReportDialog(PROBLEM, window=page, log_text='a warning')
    qtbot.addWidget(dialog)
    assert dialog.report().log_text == 'a warning' and 'a warning' in dialog.details.toPlainText()
    assert dialog.report().screenshot_png is None
    dialog.include_log.setChecked(False)
    assert dialog.report().log_text == '' and 'a warning' not in dialog.details.toPlainText()
    dialog.include_screenshot.setChecked(True)
    assert dialog.report().screenshot_png.startswith(b'\x89PNG')
    dialog.include_screenshot.setChecked(False)
    assert dialog.report().screenshot_png is None


def test_change_request_leaves_the_log_out(page, qtbot):
    dialog = ReportDialog(CHANGE_REQUEST, window=page, log_text='a warning')
    qtbot.addWidget(dialog)
    assert dialog.report().log_text == ''


def test_failed_sending_keeps_the_text(page, qtbot, monkeypatch):
    def fail(report):
        raise ReportError('No connection.')
    monkeypatch.setattr(report_dialog, 'send_report', fail)
    dialog = ReportDialog(PROBLEM, window=page)
    qtbot.addWidget(dialog)
    dialog.description.setPlainText('It broke')
    dialog.send_button.click()
    qtbot.waitUntil(lambda: 'Not sent' in dialog.status.text())
    assert dialog.description.toPlainText() == 'It broke' and dialog.send_button.isEnabled()

    sent = []
    monkeypatch.setattr(report_dialog, 'send_report', sent.append)
    dialog.send_button.click()
    qtbot.waitUntil(lambda: 'Thank you' in dialog.status.text())
    assert sent[0].description == 'It broke' and not dialog.send_button.isVisible()
