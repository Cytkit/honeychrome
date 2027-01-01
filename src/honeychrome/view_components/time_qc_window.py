"""
The Time QC window, opened from the toolbar of the Raw Data and Unmixed Data
tabs.

Checks each sample for disturbances of the flow (time_qc.py), sets its Time
gate to leave them out, and shows how the acquisitions went over the run and
across the plates (run_qc.py).
"""

import logging
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox,
    QProgressBar, QPushButton, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from honeychrome.controller_components import plate_layout, run_qc, time_qc
from honeychrome.controller_components.job_gate import acquire_job, guard_while_busy
from honeychrome.view_components import run_qc_plots
from honeychrome.view_components.copyable_table_widget import CopyableTableView
from honeychrome.view_components.help_notes import set_column_help, set_page_help
from honeychrome.view_components.help_texts import time_qc_help_text
from honeychrome.view_components.help_toggle_widget import WheelBlocker
from honeychrome.view_components.scalable_figure_widget import (
    FIT_WHOLE, ScalableFigureWidget, results_folder, start_path,
)

logger = logging.getLogger(__name__)

RESULTS_FOLDER = 'Time_QC_Reports'
ALL_SAMPLES, NEW_SAMPLES = 'all', 'new'

COLUMN_HELP = {
    'Order': 'Order of acquisition, from the start time in each file.',
    'Sample': 'The sample. Click a row to see its acquisition in the Sample tab; double-click to show the sample in '
              'the main window.',
    'Plate': 'Plate name written by the cytometer, if any.',
    'Well': 'Well the sample was acquired from, if the file says so.',
    'Notes': 'What stands out about the sample: a second cut to review, much of it removed, or a flow unlike the '
             'rest of the run.',
    'Start': 'When the acquisition started.',
    'Events': 'Events in the file.',
    'Removed (%)': 'Events in the stretches time QC found disturbed.',
    'Events/s': 'Flow rate: the median over the acquisition. A rate that falls from sample to sample points to a '
                'clog building up.',
    'Flow variation (%)': 'How much the flow rate wobbled during the acquisition. A steady flow gives a few percent.',
    'Duration (s)': 'Length of the acquisition.',
    'Volume (µL)': 'Volume acquired, if the cytometer recorded it.',
}


class TimeQCWorker(QObject):
    """Reads and checks samples one after another in a QThread."""
    progress = Signal(int, str)            # samples done, name of the next one
    finished = Signal(dict, dict, list)    # results, plate layout, names of files that could not be read

    def __init__(self, experiment_dir, names: dict, channels: list, time_channel: str, settings: dict):
        super().__init__()
        self._dir, self._names = Path(experiment_dir), names
        self._channels, self._time_channel, self._settings = channels, time_channel, settings
        self.cancelled = False

    @Slot()
    def run(self):
        results, layout, failed = {}, {}, []
        for done, (key, name) in enumerate(self._names.items()):
            if self.cancelled:
                break
            self.progress.emit(done, name)
            path = self._dir / key
            try:
                results[key] = time_qc.check_file(path, self._channels, self._time_channel, self._settings)
                layout[key] = plate_layout.read_well_info(path)
            except Exception:
                logger.exception('Time QC: %s could not be checked', path)
                failed.append(name)
        self.finished.emit(results, layout, failed)


class TimeQCWindow(QDialog):
    def __init__(self, bus, controller, parent=None):
        super().__init__(parent)
        self.bus, self.controller = bus, controller
        self.setWindowTitle('Time QC')
        self.resize(1200, 860)
        set_page_help(self, time_qc_help_text)
        self._thread = self._worker = self._token = None
        self._table = None
        self._keys = []
        self._shown_key = None
        self._wheel_blocker = WheelBlocker(self)
        self.results, stored = time_qc.load_results(controller.experiment_dir)
        self._run_settings = {**time_qc.DEFAULT_SETTINGS, **stored}
        self.layout_info = {}
        self._build(stored)
        self._show_results()

    # --- Layout -----------------------------------------------------------

    def _build(self, stored: dict):
        layout = QVBoxLayout(self)
        intro = QLabel('Finds clogs, bubbles and surges in each sample and sets its <b>Time gate</b>, the first gate '
                       'below root, to leave them out. Everything gated below it follows. You can still drag the '
                       'gate, or revert it from its right-click menu.')
        intro.setWordWrap(True)
        layout.addWidget(intro)

        row = QHBoxLayout()
        self.scope_combo = QComboBox()
        self.scope_combo.addItem('All samples', ALL_SAMPLES)
        self.scope_combo.addItem('Samples not checked yet', NEW_SAMPLES)
        self.scope_combo.setToolTip('Which samples to check.')
        self.controls_box = QCheckBox('Include single-stain controls')
        self.controls_box.setToolTip('Also check the single-stain controls. This changes the events their spectra are '
                                     'calculated from, so recalculate the spectral model afterwards.')
        self.gates_box = QCheckBox('Set the Time gates')
        self.gates_box.setChecked(True)
        self.gates_box.setToolTip('Set each checked sample\'s Time gate in the Raw Data and Unmixed Data tabs, in '
                                  'place of any Time gate it has now. Untick to look at the run without changing '
                                  'the gating.')
        self.run_button = QPushButton('Run Time QC')
        self.run_button.setDefault(True)
        self.run_button.setToolTip('Check the samples. Every event is read, so allow a few seconds per sample.')
        self.run_button.clicked.connect(self.start)
        self.cancel_button = QPushButton('Cancel')
        self.cancel_button.setToolTip('Stop after the sample being checked. Nothing is changed.')
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.hide()
        self.remove_button = QPushButton('Undo Time QC')
        self.remove_button.setToolTip('Return the Time gate of every checked sample to the one all samples share, '
                                      'which keeps every event unless you have changed it.')
        self.remove_button.clicked.connect(self.undo)
        for widget in (self.scope_combo, self.controls_box, self.gates_box):
            row.addWidget(widget)
        row.addStretch()
        for widget in (self.remove_button, self.cancel_button, self.run_button):
            row.addWidget(widget)
        layout.addLayout(row)

        self.advanced_box = QCheckBox('Advanced settings')
        self.advanced_box.setToolTip('Show the settings that decide what counts as a disturbance.')
        layout.addWidget(self.advanced_box)
        self.advanced = self._build_advanced({**time_qc.DEFAULT_SETTINGS, **stored})
        self.advanced.hide()
        self.advanced_box.toggled.connect(self.advanced.setVisible)
        layout.addWidget(self.advanced)

        self.progress_bar = QProgressBar()
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        metric_row = QHBoxLayout()
        metric_row.addWidget(QLabel('Show:'))
        self.metric_combo = QComboBox()
        self.metric_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.metric_combo.setToolTip('What the Run and Plate plots show for each sample.')
        self.metric_combo.currentIndexChanged.connect(self._draw_run)
        metric_row.addWidget(self.metric_combo)
        metric_row.addStretch()
        self.export_button = QPushButton('Export Table')
        self.export_button.setToolTip('Save the table below, with the median signal of every channel, as a CSV file.')
        self.export_button.clicked.connect(self.export_table)
        metric_row.addWidget(self.export_button)
        layout.addLayout(metric_row)

        splitter = QSplitter(Qt.Orientation.Vertical)
        self.tabs = QTabWidget()
        self._pages, self._tab_pages = {}, {}
        for name, text in (
                ('Run', 'Each sample against the time it was acquired. The dashed lines enclose the usual range of '
                        'the run and samples outside it are ringed. Hover over a point for its name.'),
                ('Plate', 'The same measure on a map of the plate, to see edge effects, a bad row or column, or a '
                          'drift along the order of acquisition. Hover over a well for its sample.'),
                ('Sample', 'The flow rate, and the largest change of any channel\'s signal, over one '
                           'acquisition. The stretches shaded red are left out. Those shaded amber are a proposed '
                           'second cut. Click a sample in the table to choose it.')):
            page = QWidget()
            QVBoxLayout(page).setContentsMargins(0, 0, 0, 0)
            page.setWhatsThis(text)
            self._pages[name] = page
            if name == 'Sample':
                page = self._with_review_bar(page)
            self.tabs.addTab(page, name)
            self._tab_pages[name] = page
        splitter.addWidget(self.tabs)
        self._table_holder = QWidget()
        QVBoxLayout(self._table_holder).setContentsMargins(0, 0, 0, 0)
        splitter.addWidget(self._table_holder)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([450, 240])
        layout.addWidget(splitter, stretch=1)
        guard_while_busy(self.controller, self.run_button, self.remove_button, self.cut_button)

    def _with_review_bar(self, page: QWidget) -> QWidget:
        """*page* below the text and buttons for reviewing a second cut."""
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        self.review_bar = QWidget()
        row = QHBoxLayout(self.review_bar)
        row.setContentsMargins(6, 4, 6, 0)
        self.review_text = QLabel()
        self.review_text.setWordWrap(True)
        self.cut_button = QPushButton()
        self.cut_button.clicked.connect(self._on_cut)
        self.decline_button = QPushButton('Keep These Events')
        self.decline_button.setToolTip('Do not make the second cut, and mark the sample as reviewed. The Time gate '
                                       'stays as it is.')
        self.decline_button.clicked.connect(lambda: self._decide(time_qc.DECLINED))
        self.next_button = QPushButton('Next to Review')
        self.next_button.setToolTip('Show the next sample whose second cut has not been decided.')
        self.next_button.clicked.connect(self._show_next)
        row.addWidget(self.review_text, stretch=1)
        for button in (self.cut_button, self.decline_button, self.next_button):
            row.addWidget(button)
        layout.addWidget(self.review_bar)
        layout.addWidget(page, stretch=1)
        self.review_bar.hide()
        return holder

    def _build_advanced(self, values: dict) -> QWidget:
        holder = QWidget()
        form = QFormLayout(holder)
        self._setting_boxes = {}
        for key, title, low, high, factor, text in (
                ('mad', 'Strictness (MADs)', 2, 20, 1,
                 'How far a time slice may lie from the usual slice, in units of the usual slice-to-slice wobble '
                 '(median absolute deviations). Lower removes more.'),
                ('max_bins', 'Time slices per sample', 50, 2000, 1,
                 'The acquisition is cut into at most this many slices. More slices find shorter disturbances.'),
                ('min_events_per_bin', 'Fewest events per slice', 50, 5000, 1,
                 'Slices are never smaller than this. Fewer events per slice make the check noisier.'),
                ('consecutive_bins', 'Shortest stable stretch (slices)', 1, 50, 1,
                 'A stable stretch between two disturbances is removed too when it is shorter than this.'),
                ('flag_removed', 'Point out samples losing more than (%)', 1, 100, 100,
                 'Samples losing more than this share of their events are pointed out in the Notes.'),
                ('review_shift', 'Propose a second cut for shifts above (%)', 5, 100, 100,
                 'Time slices that were kept although a channel\'s signal shifts by more than this are proposed for a '
                 'second cut. The shift is the change in the share of events above a quartile of the channel. Lower '
                 'proposes more.'),
                ('review_events', 'Smallest second cut to review (% of events)', 1, 100, 100,
                 'A second cut is proposed only when it holds at least this share of the sample\'s events.')):
            whole = key != 'mad'
            box = QSpinBox() if whole else QDoubleSpinBox()
            box.setRange(low, high)
            box.setValue(round(values[key] * factor) if whole else values[key])
            box.setToolTip(text)
            box.installEventFilter(self._wheel_blocker)
            box.setMaximumWidth(120)
            form.addRow(title, box)
            self._setting_boxes[key] = (box, factor)
        return holder

    def settings(self) -> dict:
        """The settings as chosen, complete."""
        chosen = {key: box.value() / factor if factor != 1 else box.value()
                  for key, (box, factor) in self._setting_boxes.items()}
        return {**time_qc.DEFAULT_SETTINGS, **chosen}

    # --- Running ----------------------------------------------------------

    def _to_check(self) -> dict:
        """{sample key: name} of the samples to check, as chosen."""
        samples = self.controller.experiment.samples
        controls = set(samples.get('single_stain_controls') or [])
        only_new = self.scope_combo.currentData() == NEW_SAMPLES
        return {key: name for key, name in samples['all_samples'].items()
                if (self.controls_box.isChecked() or key not in controls)
                and not (only_new and key in self.results)}

    @Slot()
    def start(self):
        controller = self.controller
        time_channel = time_qc.time_channel_name(controller.experiment)
        names = self._to_check()
        if time_channel is None:
            self.status.setText('The files of this experiment have no Time channel, so they cannot be checked.')
            return
        if controller.live_sample_path is not None:
            self.status.setText('A sample is being acquired. Run time QC once the acquisition has stopped.')
            return
        if not names:
            self.status.setText('There are no samples to check.')
            return
        self._token = acquire_job(controller, 'Time QC')
        if self._token is None:
            self.status.setText(controller.job_gate.busy_text())
            return
        self._run_settings = self.settings()
        self._set_gates = self.gates_box.isChecked()
        self.progress_bar.setRange(0, len(names))
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self._thread = QThread(self)
        self._worker = TimeQCWorker(controller.experiment_dir, names, time_qc.signal_channels(controller),
                                    time_channel, self._run_settings)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._thread.start()

    @Slot()
    def cancel(self):
        if self._worker is not None:
            self._worker.cancelled = True
            self.cancel_button.setEnabled(False)
            self.status.setText('Stopping after this sample.')

    @Slot(int, str)
    def _on_progress(self, done: int, name: str):
        self.progress_bar.setValue(done)
        if not self._worker.cancelled:
            self.status.setText(f'Checking {name} ({done + 1} of {self.progress_bar.maximum()})')

    @Slot(dict, dict, list)
    def _on_finished(self, results: dict, layout: dict, failed: list):
        cancelled = self._worker.cancelled
        self._thread.quit()
        self._thread.wait()
        self._thread = self._worker = None
        self._token.release()
        self.progress_bar.hide()
        self.cancel_button.hide()
        if cancelled:
            self.status.setText('Stopped. Nothing was changed.')
            return
        for key, result in results.items():
            time_qc.keep_decision(result, self.results.get(key), self._run_settings)
        self.results.update(results)
        self.layout_info.update(layout)
        failed_save = self._save()
        if self._set_gates:
            time_qc.apply_results(self.controller, results)
            self._request_autosave()
        self._show_results()
        self.status.setText(self._outcome(results, failed) + failed_save)

    def _save(self) -> str:
        """Store the results; returns what to tell the user if that failed."""
        try:
            time_qc.save_results(self.controller.experiment_dir, self.results, self._run_settings)
        except OSError as exc:
            logger.exception('Time QC: results not saved')
            return f' The results could not be saved ({exc.strerror or exc}).'
        return ''

    def _outcome(self, results: dict, failed: list) -> str:
        cleaned = [r for r in results.values() if r.summary['n_removed']]
        lines = [f'Checked {len(results)} sample{"" if len(results) == 1 else "s"}; '
                 f'{len(cleaned) or "none"} had disturbances'
                 + (' and their Time gates now leave them out.' if self._set_gates and cleaned else '.')]
        unset = [r for r in results.values() if not r.summary['checked']]
        if unset:
            lines.append(f'{len(unset)} could not be cleaned: see the Notes.')
        review = len(self._to_review())
        if review:
            lines.append(f'{review} to review: the signal still shifts, and a second cut is proposed in the Sample tab.')
        if failed:
            lines.append(f'{len(failed)} could not be read: {", ".join(failed[:3])}'
                         + (' and others.' if len(failed) > 3 else '.'))
        return ' '.join(lines)

    @Slot()
    def undo(self):
        if not time_qc.is_active(self.controller):
            self.status.setText('No Time gates have been set by time QC.')
            return
        answer = QMessageBox.question(self, 'Undo Time QC', 'Return the Time gate of every checked sample to the '
                                      'shared one? Changes you made to those gates by hand are lost too.')
        if answer != QMessageBox.StandardButton.Yes:
            return
        count = time_qc.remove_time_gates(self.controller)
        self._request_autosave()
        self.status.setText(f'The Time gates of {count} sample{"" if count == 1 else "s"} are back to the shared one.')

    def _request_autosave(self):
        if self.bus is not None:
            self.bus.autoSaveRequested.emit()

    # --- Results ----------------------------------------------------------

    def _show_results(self):
        """Fill the table and the plots from ``self.results``."""
        names = self.controller.experiment.samples['all_samples']
        self.results = {k: r for k, r in self.results.items() if k in names}
        missing = [k for k in self.results if k not in self.layout_info]
        self.layout_info.update(plate_layout.read_layout(self.controller.experiment_dir, missing))
        self._table = run_qc.run_table(self.results, self.layout_info, names)
        empty = self._table.empty
        self.export_button.setEnabled(not empty)
        self.metric_combo.setEnabled(not empty)
        if empty:
            self.status.setText('No samples have been checked yet.')
            return
        self.status.setText(f'{len(self.results)} sample{"" if len(self.results) == 1 else "s"} checked.')
        chosen = self.metric_combo.currentData()
        self.metric_combo.blockSignals(True)
        self.metric_combo.clear()
        for metric in run_qc.plottable(self._table):
            self.metric_combo.addItem(run_qc.metric_label(metric), metric)
        self.metric_combo.setCurrentIndex(max(self.metric_combo.findData(chosen), 0))
        self.metric_combo.blockSignals(False)
        self._fill_table()
        self._draw_run()
        key = self._shown_key
        if key not in self.results:
            key = next(iter(self._to_review()), self._table.loc[self._table['Removed'].idxmax(), 'key'])
        self._draw_sample(key)

    def _fill_table(self):
        rows = [{
            'Order': int(r['Order']), 'Sample': r['Sample'], 'Plate': r['Plate'], 'Well': r['Well'],
            'Start': r['Start'].strftime('%Y-%m-%d %H:%M:%S') if r['Start'] == r['Start'] and r['Start'] else '',
            'Events': int(r['Events']), 'Removed (%)': round(r['Removed'], 2),
            'Events/s': self._number(r['Flow rate'], 0), 'Flow variation (%)': self._number(r['Flow unevenness'], 1),
            'Duration (s)': self._number(r['Duration'], 1), 'Volume (µL)': self._number(r['Volume'], 1),
            'Notes': r['Notes'],
        } for r in self._table.to_dict('records')]
        self.table_view = CopyableTableView(rows, list(COLUMN_HELP))
        self.table_view.setWhatsThis('The samples checked, in the order they were acquired. Click a heading to sort. '
                                     'Ctrl/Cmd + C copies the selected rows.')
        set_column_help(self.table_view, COLUMN_HELP)
        self.table_view.selectionModel().selectionChanged.connect(lambda *_: self._on_row_selected())
        self.table_view.doubleClicked.connect(self._open_sample)
        self._replace(self._table_holder, self.table_view)

    @staticmethod
    def _number(value, digits: int):
        if value is None or value != value:
            return None
        return round(float(value), digits) if digits else int(round(value))

    @staticmethod
    def _replace(holder: QWidget, widget: QWidget):
        layout = holder.layout()
        while layout.count():
            old = layout.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        layout.addWidget(widget)

    def _key_at(self, row: int) -> str:
        order = self.table_view.model().value(row, 0)
        return self._table.loc[self._table['Order'] == order, 'key'].iloc[0]

    def _select(self, key: str):
        """Select the row of a sample, which shows it in the Sample tab."""
        for row in range(self.table_view.model().rowCount()):
            if self._key_at(row) == key:
                self.table_view.selectRow(row)
                return

    def _on_row_selected(self):
        rows = self.table_view.selectionModel().selectedRows()
        if len(rows) == 1:
            self._draw_sample(self._key_at(rows[0].row()))
            self.tabs.setCurrentWidget(self._tab_pages['Sample'])

    def _open_sample(self, index):
        self.bus.loadSampleRequested.emit(self._key_at(index.row()))

    def _figure(self, page: str, figure, title: str):
        widget = ScalableFigureWidget(figure, title=title, fit=FIT_WHOLE, fit_key='time_qc',
                                      experiment_dir=results_folder(self.controller.experiment_dir, RESULTS_FOLDER))
        handler = getattr(figure, '_hover_handler', None)
        if handler is not None:
            widget.canvas.mpl_connect('motion_notify_event', handler)
        self._replace(self._pages[page], widget)

    @Slot()
    def _draw_run(self):
        metric = self.metric_combo.currentData()
        if metric is None or self._table is None or self._table.empty:
            return
        self._figure('Run', run_qc_plots.make_run_order_figure(self._table, metric), f'Run {metric}')
        if run_qc_plots.has_plates(self._table):
            self._figure('Plate', run_qc_plots.make_plate_figure(self._table, metric), f'Plate {metric}')
        else:
            self._message('Plate', 'The files do not say which wells the samples were acquired from.')

    def _draw_sample(self, key: str):
        self._shown_key = key
        result = self.results[key]
        name = self.controller.experiment.samples['all_samples'][key]
        if result.bins:
            self._figure('Sample', run_qc_plots.make_sample_figure(result, name), f'Time QC {Path(key).stem}')
        else:
            self._message('Sample', f'{name}: {result.summary["message"]}.')
        self._show_review(result)

    # --- Second cut -------------------------------------------------------

    def _to_review(self) -> list:
        """Keys of the samples with an undecided second cut, in table order."""
        return [key for key in self._table['key'] if self.results[key].summary['second_cut'] == time_qc.PROPOSED]

    def _show_review(self, result):
        summary = result.summary
        state = summary['second_cut']
        self.review_bar.setVisible(bool(state))
        if not state:
            return
        made = state == time_qc.MADE
        share = f'{100 * summary["fraction_proposed"]:.1f}% of the events'
        self.review_text.setText({
            time_qc.PROPOSED: f'The signal still shifts, mostly in {summary["second_cut_channel"]}. A second cut '
                              f'(amber) would leave out another {share}.',
            time_qc.MADE: f'Second cut made: another {share} left out.',
            time_qc.DECLINED: f'Reviewed: the second cut (amber, {share}) was not made.',
        }[state])
        self.cut_button.setText('Undo Second Cut' if made else 'Make Second Cut')
        self.cut_button.setToolTip(
            'Put these events back.' if made else
            'Leave the amber stretches out too. This sets the sample\'s Time gate in the Raw Data and Unmixed Data '
            'tabs, in place of the one it has now.')
        self.decline_button.setVisible(state == time_qc.PROPOSED)
        self.next_button.setEnabled(any(key != self._shown_key for key in self._to_review()))

    @Slot()
    def _on_cut(self):
        made = self.results[self._shown_key].summary['second_cut'] == time_qc.MADE
        self._decide(time_qc.PROPOSED if made else time_qc.MADE)

    def _decide(self, state: str):
        """Record the decision on the sample shown, and follow it in its Time gate."""
        key, result = self._shown_key, self.results[self._shown_key]
        gate_changes = time_qc.MADE in (state, result.summary['second_cut'])
        time_qc.decide_second_cut(result, state, self._run_settings)
        failed_save = self._save()
        if gate_changes:
            time_qc.apply_results(self.controller, {key: result})
            self._request_autosave()
        self._show_results()
        left = len(self._to_review())
        self.status.setText((f'{left} sample{"" if left == 1 else "s"} left to review.' if left
                             else 'All second cuts have been reviewed.') + failed_save)

    @Slot()
    def _show_next(self):
        waiting = self._to_review()
        order = list(self._table['key'])
        at = order.index(self._shown_key)
        following = [key for key in waiting if order.index(key) > at] or waiting
        self._select(following[0])

    def _message(self, page: str, text: str):
        label = QLabel(text)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._replace(self._pages[page], label)

    @Slot()
    def export_table(self):
        folder = results_folder(self.controller.experiment_dir, RESULTS_FOLDER)
        proposed = start_path(folder, f'time_qc_{datetime.now():%Y%m%d}.csv')
        path, _ = QFileDialog.getSaveFileName(self, 'Export Table', proposed, 'CSV (*.csv)')
        if not path:
            return
        try:
            self._table.rename(columns={'key': 'File'}).to_csv(path, index=False)
        except OSError as exc:
            self.status.setText(f'The table could not be saved: {exc.strerror or exc}.')
            return
        self.bus.statusMessage.emit(f'Saved {path}')

    # --- Closing ----------------------------------------------------------

    def reject(self):
        """Escape and the close button hide the window; a run goes on."""
        self.hide()

    def shutdown(self):
        """Stop a run and wait for it: the main window is closing."""
        if self._thread is not None:
            self._worker.cancelled = True
            self._thread.quit()
            self._thread.wait()
