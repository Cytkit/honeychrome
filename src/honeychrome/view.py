'''
GUI:
-This is the MVC View
-Creates GUI widgets
-Serves and updates data from experiment control
--sample list
--settings
--plots
--histograms
--gates
--spectral model
--instrument control
--oscilloscope


Gui structure
Splash screen
Main window
Menus
Sample panel
Cytometry panel with tabs
Docking area- instrument control, statistics, oscilloscope, console

Serves sample list
Serves settings
Serves plots
Serves histograms
Serves oscilloscope
Instrument control buttons+status
Signals start and stop
Updates plots
Updates gating hierarchy
Updates transforms and dimensions
Updates spectral model

Sample panel has tree view, controls, samples, new button, make control/sample
Filled sample has fcs file (raw data)

Cytometry panel is grid, each plot widget occupies one tile.

Create list of icps, all share underlying data, so updated simultaneously. Icps have axes and rois. Icps can update gating and axes
'''
import os
import logging
import warnings
from pathlib import Path

from PySide6.QtGui import QPalette, QIcon
from PySide6.QtWidgets import (QMessageBox, QWidget, QFileDialog, QApplication, QDialog, QVBoxLayout,
                               QHBoxLayout, QLabel, QScrollArea, QDialogButtonBox, QStyle, QFrame)
from PySide6.QtCore import Signal, QObject, Slot, QTimer, Qt

import honeychrome.settings as settings
from honeychrome.view_components.busy_cursor import with_busy_cursor
from honeychrome.view_components.event_bus import EventBus
from honeychrome.view_components.splash_dialog import SplashScreen
from honeychrome.view_components.main_window import MainWindow
from honeychrome.view_components.import_fcs_files_widget import ImportFCSFilesWidget
from honeychrome.controller_components.functions import add_recent_file
from honeychrome.settings import experiments_folder, file_extension
from honeychrome.view_components.new_file_dialog import NewExperimentDialog, NewFileDialog, new_experiment_file_problem
from honeychrome import __version__

import pyqtgraph as pg
from shiboken6 import isValid
from honeychrome.experiment_model import ExperimentFileError, discard_new_experiment

base_directory = str(Path.home() / experiments_folder)

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)

logger = logging.getLogger(__name__)

logo_icon = resource_path(str(Path(__file__).resolve().parent / 'view_components' / 'assets' / 'cytkit_web_logo.ico'))

class View(QObject):
    def __init__(self, controller=None):
        super().__init__()
        self.bus = EventBus()
        self.main_window = None
        self.splash = SplashScreen(self)
        self.current_window = self.splash
        self.splash.show()
        self.splash.setWindowIcon(QIcon(logo_icon))
        self.controller = controller

        # debounce to avoid autosaving too frequently
        self.autosave_debounce_timer = QTimer(parent=self)
        self.autosave_debounce_timer.setSingleShot(True)
        self.autosave_debounce_timer.timeout.connect(lambda: self.controller.save_experiment(''))

        # set theme
        app = QApplication.instance()

        palette = app.palette()
        base_color = palette.color(QPalette.ColorRole.Base)
        self.is_dark = base_color.value() < 128


        if self.is_dark:  # dark theme
            pg.setConfigOptions(background='black', foreground='white')
        else:  # light theme
            pg.setConfigOptions(background='white', foreground='black')

        if self.controller is not None:
            self._connect_signals()

    def _connect_signals(self):
        # file actions
        self.bus.newExpRequested.connect(self.new_experiment)
        self.bus.newExpRequestedFromTemplate.connect(self.new_from_template)
        self.bus.newExpRequestedFromThisTemplate.connect(self.new_from_this_template)
        self.bus.openExpRequested.connect(self.open_experiment)
        self.bus.saveAsTemplateRequested.connect(self.save_as_template)
        self.bus.reloadExpRequested.connect(self.reload_main_window)
        self.bus.loadExpRequested.connect(self.load_main_window_with_experiment_and_template)
        self.bus.saveExpRequested.connect(self.controller.save_experiment)
        self.bus.autoSaveRequested.connect(lambda: self.autosave_debounce_timer.start(3000))

        # sample actions
        self.bus.loadSampleRequested.connect(self.controller.load_sample)
        self.bus.newSampleRequested.connect(self.controller.new_sample)

        # view
        # update oscilloscope

        # instrument control
        self.bus.findConnectInstrument.connect(self.controller.find_and_connect_instrument)
        self.bus.initialiseInstrument.connect(self.controller.initialise_instrument)
        self.bus.setSamplePumpFlowRate.connect(self.controller.set_sample_pump_flow_rate)
        self.bus.setSamplePumpStepsPerMicrolitre.connect(self.controller.set_sample_pump_steps_per_microlitre)
        self.bus.configPeakDetection.connect(self.controller.config_peak_detection)
        self.bus.startAcquisition.connect(self.controller.start_acquisition)
        self.bus.stopAcquisition.connect(self.controller.stop_acquisition)
        self.bus.restartAcquisition.connect(self.controller.restart_acquisition)
        self.bus.flushSip.connect(self.controller.flush_sip)
        self.bus.backFlushSip.connect(self.controller.backflush_sip)
        self.bus.gainChanged.connect(self.controller.on_gain_change)

        # update experiment preferences
        self.bus.resetAxisReloadSample.connect(self.controller.reset_axes_reload_sample)
        self.bus.modeChangeRequested.connect(self.controller.set_mode)
        # self.bus.tab_change_requested.connect(self.controller.on_tab_change, Qt.DirectConnection) # consider this if plots are refreshed before data is available
        self.bus.newPlotRequested.connect(self.controller.create_new_plot)
        self.bus.plotChangeRequested.connect(self.controller.change_plot)
        self.bus.changedGatingHierarchy.connect(self.controller.on_gate_change)
        self.bus.axisTransformed.connect(self.controller.recalc_after_axis_transform)
        self.bus.axesReset.connect(self.controller.reset_axes_transforms)
        self.bus.updateChildGateLabelOffset.connect(self.controller.update_child_gate_label_offset)

        # per-sample custom gates (customise / revert / adopt a single gate)
        self.bus.customiseGateRequested.connect(self.controller.customise_gate)
        self.bus.revertGateRequested.connect(self.controller.revert_gate_to_template)
        self.bus.adoptGateRequested.connect(self.controller.adopt_custom_gate_as_template)
        self.bus.applyGateToGroupRequested.connect(self.controller.apply_custom_gate_to_group)

        # change spectral model, unmix!, change fine tuning matrix
        self.bus.spectralModelUpdated.connect(self.controller.refresh_spectral_process)
        self.bus.spectralProcessRefreshed.connect(lambda : self.init_plot_grids_and_gating_trees('unmixed'))
        self.bus.channelLabelsChanged.connect(self.refresh_channel_labels)
        self.bus.requestUpdateProcessHists.connect(self.controller.reinitialise_data_for_process_plots)

        self.bus.setMainWindowTitle.connect(self.set_main_window_title)
        self.bus.popupMessage.connect(self.popup_message)
        self.bus.warningMessage.connect(self.warning_message)
        self.bus.aboutHoneychrome.connect(self.about_honeychrome)

        ### changing experiment triggers autosave
        self.bus.sampleTreeUpdated.connect(lambda: self.bus.autoSaveRequested.emit())
        self.bus.newPlotRequested.connect(lambda: self.bus.autoSaveRequested.emit())
        self.bus.plotChangeRequested.connect(lambda: self.bus.autoSaveRequested.emit())
        self.bus.updateSourceChildGates.connect(lambda: self.bus.autoSaveRequested.emit())
        self.bus.updateChildGateLabelOffset.connect(lambda: self.bus.autoSaveRequested.emit())
        self.bus.changedGatingHierarchy.connect(lambda: self.bus.autoSaveRequested.emit())
        self.bus.axisTransformed.connect(lambda: self.bus.autoSaveRequested.emit())
        self.bus.axesReset.connect(lambda: self.bus.autoSaveRequested.emit())
        self.bus.updateRois.connect(lambda: self.bus.autoSaveRequested.emit())
        self.bus.spectralModelUpdated.connect(lambda: self.bus.autoSaveRequested.emit())
        self.bus.spectralProcessRefreshed.connect(lambda: self.bus.autoSaveRequested.emit())

    @Slot()
    def about_honeychrome(self):
        self.popup_message(f'''
        <html>
        <body>
        <h3>Honeychrome<sup>TM</sup> is part of the Cytkit<sup>TM</sup> project</h3>
        <p>Version {__version__}</p>
        <p>This software is licensed as open source under the GNU Lesser General Public License (LGPL) V3.0</p>
        
        <p>
        For too long, our field lacked a general purpose, 
        free and open-source cytometry software package. 
        We are plugging that gap to provide a software package that is useful for everybody: 
        power cytometrists, biologists, students, innovators. 
        It is also fully open source, to provide a platform that innovators can exploit, 
        for developing both new instrumentation and new methods in data analysis/visualisation.
        <p>
                
        <p>Visit <a href="https://honeychrome.cytkit.com">https://honeychrome.cytkit.com</a> for more info.</p>
        <p>Send your feedback to <a href="mailto:hello@cytkit.com">hello@cytkit.com</a>.</p>
        </body>
        </html>
        ''')

    def _reload_refused(self) -> bool:
        """True (with a status message) while a heavy job holds the job gate: the
        main window is not rebuilt, nor the experiment replaced, under a running job."""
        gate = getattr(self.controller, 'job_gate', None)
        if gate is None or not gate.is_held():
            return False
        self.bus.statusMessage.emit(f'{gate.busy_text()}. The experiment can be opened, created or reloaded '
                                    'once it has finished.')
        return True

    @Slot()
    def reload_main_window(self):
        self.load_main_window_with_experiment_and_template(self.controller.experiment.experiment_path)

    @Slot(str)
    def load_main_window_with_experiment_and_template(self, experiment_file, new=False, template_path=None,
                                                      experiment_type='raw'):
        if self._reload_refused():
            return False
        try:
            self.current_window.blockSignals(True)

            if new:
                self.controller.new_experiment(experiment_file, template_path=template_path,
                                               experiment_type=experiment_type)
            else:
                self.controller.load_experiment(experiment_file)
            process = self.controller.experiment.process
            unmixed = self.controller.experiment.experiment_type == 'unmixed'
            if unmixed and process['spectral_model'] and not process['unmixing_matrix']:
                # just imported: unmix with the channel assignment the import made, before the window is built
                self.controller.refresh_spectral_process()

            # The new window takes the size, screen and maximised/full-screen state of the
            # one it replaces (saved now, since that window saves its state only on closing).
            if isinstance(self.current_window, MainWindow) and isValid(self.current_window):
                self.current_window.save_state()
            self.main_window = MainWindow(bus=self.bus, controller=self.controller, is_dark=self.is_dark)
            self.main_window.restore_state()
            if self.controller.cleaned_events:
                QTimer.singleShot(0, self.bus.cleaningResultsReady.emit)
            self.current_window.close() #used to crash on this line complaining Internal C++ object (MainWindow) already deleted, cytometry_grid_widget.py line 245, in init_grid, 'NoneType' object is not subscriptable

            if unmixed:
                # before the plots are made: plots made on a visible tab and laid out once it is hidden stay hidden
                self.main_window.tabs.blockSignals(True)
                self.main_window.tabs.setCurrentWidget(self.main_window.unmixed_tab)
                self.main_window.tabs.blockSignals(False)
            self.init_plot_grids_and_gating_trees()
            if unmixed:
                self.controller.set_mode('Unmixed Data')
            else:
                self.controller.set_mode('Raw Data')
            self.current_window = self.main_window

            self.bus.setMainWindowTitle.emit(str(self.controller.experiment_dir))
            if self.controller.experiment.samples['all_samples']:
                status = 'Experiment loaded. Select a sample to view plots.'
            else:
                status = 'Experiment ready.'
            self.bus.statusMessage.emit(status)
            # QTimer.singleShot(0, lambda: self.bus.statusMessage.emit(f'Failed to load sample.'))
            return True

        except (FileNotFoundError, ExperimentFileError) as e:
            warnings.warn(f'{e}')
            self.current_window.blockSignals(False)
            if self.bus:
                self.bus.warningMessage.emit(f'{e}')
            return False


    @Slot(str)
    def set_main_window_title(self, title):
        if self.main_window is not None and isValid(self.main_window):
            self.main_window.setWindowTitle(f'Honeychrome by Cytkit: {title}')

    @Slot()
    def refresh_channel_labels(self):
        # Antigen edits change only display labels: re-label the existing plots and NxN headers.
        if self.main_window is None or not isValid(self.main_window):
            return
        for plot_widget in self.main_window.cytometry_grid_unmixed.plot_widgets:
            plot_widget.configure_axes()
        nxn_model = self.main_window.nxn_viewer.model
        if nxn_model.horizontal_headers:
            nxn_model.headerDataChanged.emit(Qt.Horizontal, 0, len(nxn_model.horizontal_headers) - 1)
        if nxn_model.vertical_headers:
            nxn_model.headerDataChanged.emit(Qt.Vertical, 0, len(nxn_model.vertical_headers) - 1)

    @Slot(str)
    def init_plot_grids_and_gating_trees(self, scope=''):
        if self.main_window is None or not isValid(self.main_window):
            return
        # reinitialises widgets
        # called for new/load experiment, or on spectral process updated (just for scope = 'unmixed')
        # run this for first initialisation, then for updates
        if scope == '' or scope == 'raw':
            self.main_window.cytometry_grid_raw.init_plots(self.controller.data_for_cytometry_plots_raw)
            self.main_window.gating_tree_raw.init_data(self.controller.data_for_cytometry_plots_raw)
        if scope == '' or scope == 'unmixed':
            if self.controller.experiment.process['unmixing_matrix']:
                self.main_window.cytometry_grid_unmixed.setVisible(True)
                self.main_window.gating_tree_unmixed.setVisible(True)
                self.main_window.cytometry_toolbar_unmixed.setVisible(True)
                self.main_window.unmixed_splitter.setVisible(True)
                self.main_window.tip_unmixed.setVisible(False)
            else:
                self.main_window.cytometry_grid_unmixed.setVisible(False)
                self.main_window.gating_tree_unmixed.setVisible(False)
                self.main_window.cytometry_toolbar_unmixed.setVisible(False)
                self.main_window.unmixed_splitter.setVisible(False)
                self.main_window.tip_unmixed.setVisible(True)


            self.main_window.cytometry_grid_unmixed.init_plots(self.controller.data_for_cytometry_plots_unmixed)
            self.main_window.gating_tree_unmixed.init_data(self.controller.data_for_cytometry_plots_unmixed)
            self.main_window.similarity_viewer.refresh_heatmap()
            self.main_window.hotspot_viewer.refresh_heatmap()
            self.main_window.unmixing_viewer.refresh_heatmap()
            self.main_window.compensation_editor.refresh_heatmap()
            self.main_window.nxn_viewer.initialise()

        if self.controller.experiment.process['unmixing_matrix']:
            self.main_window.tip_statistics.setVisible(False)
            self.main_window.statistical_comparison_widget.setVisible(True)
        else:
            self.main_window.tip_unmixed.setVisible(True)
            self.main_window.statistical_comparison_widget.setVisible(False)

        # Show the profiles of the NxN rows (all controls, including library controls,
        # when every row is shown), so the profile display and NxN agree after a refresh.
        if self.controller.experiment.process.get('profiles'):
            nxn = self.main_window.nxn_viewer
            selected = [] if nxn.vertical_headers == nxn.horizontal_headers else list(nxn.vertical_headers)
            QTimer.singleShot(100, lambda: self.bus.showSelectedProfiles.emit(selected))


    @Slot(str)
    def popup_message(self, message, deferrals=0):
        # Opened as warning_message opens warnings: after a running job has finished,
        # window-modal and attached to the main window (a sheet on macOS), so it
        # appears over Honeychrome on whichever screen the main window is on.
        if QApplication.overrideCursor() is not None and deferrals < 100:
            QTimer.singleShot(100, lambda: self.popup_message(message, deferrals + 1))
            return
        box = QMessageBox(QMessageBox.Information, "Honeychrome by Cytkit", f"{message}", QMessageBox.Ok,
                          self.main_window)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.setWindowModality(Qt.WindowModal)
        box.open()

    @Slot(str)
    def warning_message(self, message, deferrals=0, parent=None):
        # A blocking dialog runs its own event loop; a busy-cursor job started from
        # that loop (e.g. by a signal queued just before the warning) makes the
        # dialog drop behind the main window when the job ends. So the warning
        # waits until a running job has finished (for at most about 10 s), and is
        # then opened window-modal without blocking, attached to the main window
        # (a sheet on macOS), where later jobs cannot hide it. *parent* is a dialog
        # open over the main window, or before there is one.
        if QApplication.overrideCursor() is not None and deferrals < 100:
            QTimer.singleShot(100, lambda: self.warning_message(message, deferrals + 1, parent))
            return
        parent = parent or self.main_window
        box = self._scrolling_warning_box(f"{message}", parent)
        if box is None:
            box = QMessageBox(QMessageBox.Warning, "Warning", f"{message}", QMessageBox.Ok, parent)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.setWindowModality(Qt.WindowModal)
        box.open()

    WARNING_TEXT_WIDTH = 520         # px; width the warning text is wrapped to
    WARNING_TEXT_MAX_HEIGHT = 360    # px; about one full warning (~22 lines); longer text scrolls

    def _scrolling_warning_box(self, message: str, parent):
        """A warning dialog whose text scrolls, for messages taller than
        WARNING_TEXT_MAX_HEIGHT when wrapped to WARNING_TEXT_WIDTH (typically several
        warnings combined after a run); None when the message fits a plain message box."""
        label = QLabel(message)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        if label.heightForWidth(self.WARNING_TEXT_WIDTH) <= self.WARNING_TEXT_MAX_HEIGHT:
            label.deleteLater()
            return None

        dialog = QDialog(parent)
        dialog.setWindowTitle("Warning")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(label)
        scroll.setFixedSize(self.WARNING_TEXT_WIDTH + scroll.verticalScrollBar().sizeHint().width(),
                            self.WARNING_TEXT_MAX_HEIGHT)

        icon = QLabel()
        icon.setPixmap(dialog.style().standardIcon(QStyle.SP_MessageBoxWarning).pixmap(48, 48))
        icon.setAlignment(Qt.AlignTop)

        row = QHBoxLayout()
        row.addWidget(icon)
        row.addWidget(scroll)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(dialog.accept)

        layout = QVBoxLayout(dialog)
        layout.addLayout(row)
        layout.addWidget(buttons)
        return dialog

    @Slot()
    def new_experiment(self):
        if self._reload_refused():
            return
        start = NewExperimentDialog(self.current_window)
        if start.exec() != QDialog.Accepted:
            return
        while True:
            # Modal: the experiment is loaded only after the native save panel has
            # fully closed, because loading closes the window that owns the dialog.
            new_file_dialog = NewFileDialog(self.current_window)
            if new_file_dialog.exec() != QFileDialog.Accepted:
                return
            file = Path(new_file_dialog.selectedFiles()[0]).with_suffix('.kit')
            problem = new_experiment_file_problem(file)
            if problem is None:
                break
            QMessageBox.warning(self.current_window, 'New Experiment', problem)
        if start.import_files:
            self._new_experiment_from_files(file, start.experiment_type)
        else:
            add_recent_file(file)
            self.load_main_window_with_experiment_and_template(file, new=True, experiment_type=start.experiment_type)

    def _new_experiment_from_files(self, file, experiment_type):
        """Import FCS files into a new experiment, then open it; cancelling the import discards it."""
        try:
            experiment = self.controller.prepare_experiment(file, experiment_type)
        except OSError as e:
            logger.exception(f'View: cannot create {file}')
            QMessageBox.warning(self.current_window, 'New Experiment', f'Cannot create the experiment:\n{e}')
            return
        dialog = ImportFCSFilesWidget(self.current_window, self.bus, self.controller, new_experiment=experiment)
        dialog.refused.connect(lambda text: self.warning_message(text, parent=dialog))
        if dialog.exec() != QDialog.Accepted:
            self._discard_new_experiment(file)
            return
        text, is_warning = dialog.import_fcs_controller.reload_message
        add_recent_file(file)
        if self.load_main_window_with_experiment_and_template(file):
            (self.bus.warningMessage if is_warning else self.bus.popupMessage).emit(text)

    def _discard_new_experiment(self, file):
        try:
            kept = discard_new_experiment(file)
        except OSError as e:
            logger.exception(f'View: cannot discard {file}')
            QMessageBox.warning(self.current_window, 'New Experiment', f'Cannot remove the new experiment:\n{e}')
            return
        if kept:
            QMessageBox.information(self.current_window, 'New Experiment',
                                    f'The new experiment was discarded. The {len(kept)} file(s) in its folder were kept:\n'
                                    f'{file.with_suffix("")}')

    @Slot()
    def open_experiment(self):
        if self._reload_refused():
            return
        file, _ = QFileDialog.getOpenFileName(self.current_window, "Open Experiment", base_directory, f"Experiment File (*.{file_extension})")
        if file:
            add_recent_file(file)
            self.load_main_window_with_experiment_and_template(file, new=False)

    @Slot()
    def new_from_template(self):
        if self._reload_refused():
            return
        template, _ = QFileDialog.getOpenFileName(self.current_window, "Select Template Experiment", base_directory, f"Experiment File (*.{file_extension})")
        if template:
            file, _ = QFileDialog.getSaveFileName(self.current_window, f"New Experiment from \"{Path(template)}\"", base_directory, f"Experiment File (*.{file_extension})")
            if file:
                file = Path(file).with_suffix('.kit')
                add_recent_file(file)
                self.load_main_window_with_experiment_and_template(file, new=True, template_path=template)

    @Slot()
    def new_from_this_template(self, template_path=None):
        if self._reload_refused():
            return
        if template_path:
            path = Path(template_path)
        else:
            path = self.controller.experiment_dir.with_suffix('.kit')

        new_file, _ = QFileDialog.getSaveFileName(self.current_window, f"New Experiment from \"{Path(path)}\"", base_directory, f"Experiment File (*.{file_extension})")
        if new_file:
            file = Path(new_file).with_suffix('.kit')
            add_recent_file(file)
            self.load_main_window_with_experiment_and_template(file, new=True, template_path=path)

    @Slot()
    def save_as_template(self):
        path, _ = QFileDialog.getSaveFileName(self.current_window, "Save File", str(base_directory), f"Experiment File (*.{file_extension})")
        if path:
            self.bus.saveExpRequested.emit(path)


if __name__ == "__main__":
    import sys
    from controller import Controller

    app =  QApplication(sys.argv)

    controller = Controller()
    view = View(controller=controller)
    controller.bus = view.bus

    exit_code = app.exec()
    sys.exit(exit_code)

