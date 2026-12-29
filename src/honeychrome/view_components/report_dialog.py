"""
The form behind "Report a problem" and "Request a change".

Everything that will be sent is on the form: what the user writes, the place in
the app, the technical details and, if ticked, a picture of the window.
"""
import re
import threading

from PySide6.QtCore import QBuffer, QIODevice, QObject, Qt, Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPlainTextEdit, QPushButton, QVBoxLayout)
from shiboken6 import isValid

from honeychrome.controller_components.user_report import (MAX_DESCRIPTION_CHARS, PROBLEM, ReportError, UserReport,
                                                           send_report, system_details)

SCREENSHOT_MAX_WIDTH = 1920
THUMBNAIL_WIDTH = 420
CONTACT_EMAIL = 'hello@cytkit.com'
_EMAIL = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')


class _Outcome(QObject):
    """Carries the result of sending from the background thread to the GUI thread."""
    finished = Signal(str)   # empty when the report was accepted, else what went wrong


class ReportDialog(QDialog):
    """Write, check and send one report.

    *where* is the place in the app the report is about, *window* the window a
    screenshot would show, *running_job* the label of a job in progress, and
    *log_text* the recent warnings offered with the report."""

    def __init__(self, kind, where='', window=None, running_job='', log_text='', parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.kind = kind
        self._window = window
        self._running_job = running_job
        self._log_text = log_text
        self._screenshot = None
        is_problem = kind == PROBLEM
        self.setWindowTitle('Report a Problem' if is_problem else 'Request a Change')
        self.resize(620, 560)

        layout = QVBoxLayout(self)
        intro = QLabel('This goes privately to the Honeychrome developers through Sentry. No account is needed. '
                       'Please leave out patient names and other confidential details.')
        intro.setWordWrap(True)
        layout.addWidget(intro)

        layout.addWidget(QLabel('What went wrong, and what were you doing at the time?' if is_problem
                                else 'What would you like Honeychrome to do?'))
        self.description = QPlainTextEdit()
        self.description.setToolTip(
            'Describe it in your own words. Leave out patient names and other confidential details.')
        self.description.setTabChangesFocus(True)
        self.description.textChanged.connect(self._update_send_button)
        layout.addWidget(self.description, stretch=2)

        form = QFormLayout()
        self.where = QLineEdit(where)
        self.where.setToolTip('The part of Honeychrome this is about. Edit it if it is wrong or names a sample.')
        form.addRow('Where:', self.where)
        self.email = QLineEdit()
        self.email.setToolTip('Only used to reply to you. Leave it empty to send the report without a name.')
        self.email.setPlaceholderText('Optional: only if you would like a reply')
        self.email.textChanged.connect(self._update_send_button)
        form.addRow('Your email:', self.email)
        layout.addLayout(form)

        self.include_log = QCheckBox('Include recent warnings from the log')
        self.include_log.setToolTip('User names in folder paths and data file names have been removed. '
                                    'Sample names can still appear, so check the text below.')
        self.include_log.setChecked(is_problem and bool(log_text))
        self.include_log.setEnabled(bool(log_text))
        self.include_log.toggled.connect(self._show_details)
        layout.addWidget(self.include_log)

        self.include_screenshot = QCheckBox('Include a picture of the window')
        self.include_screenshot.setToolTip('The picture shows whatever is in the window, including sample names.')
        self.include_screenshot.setEnabled(window is not None)
        self.include_screenshot.toggled.connect(self._toggle_screenshot)
        layout.addWidget(self.include_screenshot)
        self.thumbnail = QLabel()
        self.thumbnail.setVisible(False)
        layout.addWidget(self.thumbnail)

        layout.addWidget(QLabel('Also sent:'))
        self.details = QPlainTextEdit()
        self.details.setWhatsThis('Everything that is sent besides your description, so that you can check it first.')
        self.details.setReadOnly(True)
        self.details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        layout.addWidget(self.details, stretch=1)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.status.setOpenExternalLinks(True)
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        self.copy_button = QPushButton('Copy Report')
        self.copy_button.setToolTip('Copy the text of the report, for example to send it by email')
        self.copy_button.clicked.connect(self._copy)
        self.close_button = QPushButton('Cancel')
        self.close_button.setToolTip('Close this window without sending anything.')
        self.close_button.clicked.connect(self.close)
        self.send_button = QPushButton('Send')
        self.send_button.setToolTip('Send the report to the Honeychrome developers.')
        self.send_button.setDefault(True)
        self.send_button.clicked.connect(self._send)
        buttons.addWidget(self.copy_button)
        buttons.addStretch()
        buttons.addWidget(self.close_button)
        buttons.addWidget(self.send_button)
        layout.addLayout(buttons)

        self._outcome = _Outcome(self)
        self._outcome.finished.connect(self._on_finished)
        self._show_details()
        self._update_send_button()
        self.description.setFocus()

    def report(self) -> UserReport:
        """The report as the form stands."""
        return UserReport(kind=self.kind,
                          description=self.description.toPlainText().strip(),
                          where=self.where.text().strip(),
                          running_job=self._running_job,
                          log_text=self._log_text if self.include_log.isChecked() else '',
                          email=self.email.text().strip(),
                          screenshot_png=self._screenshot)

    def _details_text(self) -> str:
        details = system_details()
        lines = [f"Honeychrome {details['version']} ({details['install']})", details['system']]
        if self._running_job:
            lines.append(f'Running: {self._running_job}')
        if self.include_log.isChecked():
            lines += ['', self._log_text]
        return '\n'.join(lines)

    def _show_details(self):
        self.details.setPlainText(self._details_text())

    def _toggle_screenshot(self, checked):
        self._screenshot = None
        self.thumbnail.setVisible(False)
        if not checked or self._window is None or not isValid(self._window):
            return
        picture = self._window.grab()
        if picture.width() > SCREENSHOT_MAX_WIDTH:
            picture = picture.scaledToWidth(SCREENSHOT_MAX_WIDTH, Qt.TransformationMode.SmoothTransformation)
        picture.setDevicePixelRatio(1)
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        picture.save(buffer, 'PNG')
        self._screenshot = bytes(buffer.data())
        self.thumbnail.setPixmap(picture.scaledToWidth(THUMBNAIL_WIDTH, Qt.TransformationMode.SmoothTransformation))
        self.thumbnail.setVisible(True)

    def _update_send_button(self):
        length = len(self.description.toPlainText().strip())
        email = self.email.text().strip()
        problem = ''
        if length > MAX_DESCRIPTION_CHARS:
            problem = f'The description is too long to send ({length} of {MAX_DESCRIPTION_CHARS} characters).'
        elif email and not _EMAIL.match(email):
            problem = 'The email address is incomplete.'
        self.status.setText(problem)
        self.send_button.setEnabled(length > 0 and not problem)

    def _copy(self):
        report = self.report()
        QApplication.clipboard().setText(f'{self.windowTitle()}\n\n{report.description}\n\n'
                                         f'Where: {report.where}\n{self._details_text()}')
        self.status.setText('Copied.')

    def _set_editable(self, editable):
        for widget in (self.description, self.where, self.email):
            widget.setReadOnly(not editable)
        self.include_log.setEnabled(editable and bool(self._log_text))
        self.include_screenshot.setEnabled(editable and self._window is not None)
        self.send_button.setEnabled(editable)

    def _send(self):
        self._set_editable(False)
        self.status.setText('Sending')
        threading.Thread(target=self._send_in_background, args=(self.report(), self._outcome), daemon=True).start()

    @staticmethod
    def _send_in_background(report, outcome):
        problem = ''
        try:
            send_report(report)
        except ReportError as e:
            problem = str(e)
        except Exception as e:
            problem = f'The report could not be prepared ({type(e).__name__}).'
        try:
            outcome.finished.emit(problem)
        except RuntimeError:
            pass   # the form was closed before sending finished

    def _on_finished(self, problem):
        if problem:
            self._set_editable(True)
            self.status.setText(f'<b>Not sent.</b> {problem} You can also press Copy Report and email it to '
                                f'<a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a>.')
            return
        self.status.setText('<b>Sent. Thank you!</b>')
        self.send_button.setVisible(False)
        self.close_button.setText('Close')
