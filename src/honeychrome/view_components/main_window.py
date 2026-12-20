import functools
import os
from pathlib import Path

from honeychrome.controller_components.functions import q_settings
from honeychrome.controller_components.job_gate import guard_while_busy
# load_tabbed_plugins is imported inside _PluginLoaderWorker.run() to keep it off the main thread
# from honeychrome.controller_components.plugin_loaders import load_tabbed_plugins
from honeychrome.settings import file_extension, experiments_folder
from honeychrome.view_components.configuration_dialogs import AppConfigDialog, ExperimentSettings, InstrumentConfigDialog
from honeychrome.view_components.help_toggle_widget import HelpToggleWidget
from honeychrome.view_components.import_fcs_files_widget import ImportFCSFilesWidget
from honeychrome.view_components.oscilloscope_widget import OscilloscopeWidget
from honeychrome.view_components.statistical_plotter import StatisticalComparisonWidget

os.environ["QT_LOGGING_RULES"] = "qt.core.qobject.connect=false" #suppress pyqtgraph graphicslayoutwidget warning

from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import QMainWindow, QFileDialog, QWidget, QHBoxLayout, QSplitter, QTabWidget, QStatusBar, QVBoxLayout, QLabel, QProgressBar, QScrollArea, QPushButton, QMenu, QGroupBox, QSpinBox, QMessageBox, QCheckBox, QComboBox, QToolButton
from PySide6.QtCore import Qt, QSettings, QByteArray, QPoint, Slot, QTimer, QThread, Signal as QtSignal
from PySide6.QtWidgets import QApplication

from honeychrome.view_components.gating_hierarchy_widget import GatingHierarchyWidget
from honeychrome.view_components.heatmap_viewedit import HeatmapViewEditor
from honeychrome.view_components.nxn_grid import NxNGrid
from honeychrome.view_components.profiles_viewer import ProfilesViewer
from honeychrome.view_components.scatter_cleaning_viewer import ScatterCleaningViewer
from honeychrome.view_components.cosine_qc_viewer import CosineQCViewer
from honeychrome.view_components.spectral_model_editor import SpectralControlsEditor
from honeychrome.view_components.cytometry_grid_widget import CytometryGridWidget
from honeychrome.view_components.cytometry_toolbar import CytometryToolbar
from honeychrome.view_components.acquisition_widget import AcquisitionWidget
from honeychrome.view_components.gains_widget import GainsWidget
from honeychrome.view_components.icon_loader import icon
from honeychrome.view_components.sample_widget import SampleWidget
from honeychrome.view_components.help_texts import process_help_text
from honeychrome.view_components.autospectral_tab import AutoSpectralTab, TAB_NAME as AUTOSPECTRAL_TAB_NAME
from honeychrome.view_components import focus_mode

base_directory = Path.home() / experiments_folder

import logging
logger = logging.getLogger(__name__)

class _PluginLoaderWorker(QThread):
    """Imports plugin modules + runs _bootstrap() on a background thread."""
    finished_loading = QtSignal(dict)   # emits {module_name: module}

    def __init__(self, parent=None):
        super().__init__(parent)
        #self._bus = bus
        #self._controller = controller

    def run(self):
        from honeychrome.controller_components.plugin_loaders import load_plugin_modules
        loaded_modules = load_plugin_modules()
        # emit modules only, no widgets yet
        self.finished_loading.emit(loaded_modules)

class MainWindow(QMainWindow):
    def __init__(self, bus=None, controller=None, parent=None, is_dark=False):
        super().__init__(parent)

        self.is_dark = is_dark
        # connect all signals
        self.bus = bus
        # connect to data
        self.controller = controller
        # connect to QSettings
        self.settings = QSettings("honeychrome", "MainWindow")
        # Splitter layout captured when a plugin hides the sample panel, so
        # closing on that tab doesn't persist a zero-width left pane.
        self._splitter_state_with_browser = None
        # Focus mode: the chrome widgets it hid, and whether the tab on
        # screen wants the sample browser (shown as a drop-down meanwhile).
        self._focus_hidden = None
        self._browser_wanted = True
        self._import_fcs_dialog = None   # one Import FCS dialog at a time

        # autosave if window closed
        self.destroyed.connect(lambda: self.controller.save_experiment())

        ##### build menus/buttons/widgets
        unmixed = self.controller.experiment.experiment_type == 'unmixed'
        # left splitter
        self.sample_tree = SampleWidget(bus, parent=self, controller=self.controller)
        self.acquisition_widget = AcquisitionWidget(bus, parent=self)
        self.gains_widget = GainsWidget(bus, parent=self)
        self.sample_tree.set_selection(self.controller.current_sample_path)

        # raw
        self.gating_tree_raw = GatingHierarchyWidget(bus, mode='raw')
        self.cytometry_grid_raw = CytometryGridWidget(bus, parent=self, mode='raw', gating_tree=self.gating_tree_raw)
        self.cytometry_toolbar_raw = CytometryToolbar(bus, parent=self.cytometry_grid_raw)
        self.cytometry_grid_raw.set_toolbar(self.cytometry_toolbar_raw)
        self.gating_tree_raw.set_toolbar(self.cytometry_toolbar_raw)

        # process
        self.help_spectral_process = HelpToggleWidget(text=process_help_text, parent=self)
        self.spectral_controls_editor = SpectralControlsEditor(bus, self.controller, parent=self)
        # the Spectral Process decides the unmixing: not edited under a running job
        guard_while_busy(self.controller, self.spectral_controls_editor)
        self.profiles_viewer = ProfilesViewer(bus, self.controller, parent=self)
        self.scatter_cleaning_viewer = ScatterCleaningViewer(bus, self.controller, parent=self)
        self.cosine_qc_viewer = CosineQCViewer(bus, self.controller, parent=self)
        self.similarity_viewer = HeatmapViewEditor(bus, self.controller, 'similarity_matrix', is_dark, parent=self)
        self.hotspot_viewer = HeatmapViewEditor(bus, self.controller, 'hotspot_matrix', is_dark, parent=self)
        self.unmixing_viewer = HeatmapViewEditor(bus, self.controller, 'unmixing_matrix', is_dark, parent=self)
        self.compensation_editor = HeatmapViewEditor(bus, self.controller, 'spillover', is_dark, parent=self)
        guard_while_busy(self.controller, self.compensation_editor)
        self.nxn_viewer = NxNGrid(bus, self.controller, is_dark=is_dark, parent=self)

        # unmixed
        self.gating_tree_unmixed = GatingHierarchyWidget(bus, mode='unmixed')
        self.cytometry_grid_unmixed = CytometryGridWidget(bus, parent=self, mode='unmixed', gating_tree=self.gating_tree_unmixed)
        self.tip_unmixed = QWidget()
        container_layout = QVBoxLayout(self.tip_unmixed)
        if unmixed:
            tip = ('This experiment analyses FCS files that are already unmixed.\n'
                   'Put them in the Unmixed folder of the experiment, then use File > Import FCS Files.')
        else:
            tip = ('Unmixed data requires a spectral model.\nTo see unmixed data, first define the spectral controls '
                   '(spectral process tab) and calculate the unmixing matrix.')
        container_layout.addWidget(QLabel(tip))
        container_layout.addStretch(100)
        self.cytometry_toolbar_unmixed = CytometryToolbar(bus, parent=self.cytometry_grid_unmixed)
        self.cytometry_grid_unmixed.set_toolbar(self.cytometry_toolbar_unmixed)
        self.gating_tree_unmixed.set_toolbar(self.cytometry_toolbar_unmixed)

        # statistics
        self.tip_statistics = QWidget()
        container_layout = QVBoxLayout(self.tip_statistics)
        container_layout.addWidget(QLabel('Statistical comparison of samples requires unmixed data.\nTo make a statistical comparison, first define the spectral model (spectral process tab) and define at least one gate on the unmixed data (unmixed data tab).'))
        container_layout.addStretch(100)
        self.statistical_comparison_widget = StatisticalComparisonWidget(bus, self.controller)

        # --- Menu Bar ---
        menubar = self.menuBar()
        file_menu = menubar.addMenu("&File")
        edit_menu = menubar.addMenu("&Edit")
        view_menu = menubar.addMenu("&View")
        help_menu = menubar.addMenu("&Help")

        # file menu actions
        action_new = QAction(icon('file'), "New Experiment (default template)", self)
        action_new.triggered.connect(self.bus.newExpRequested)
        action_new_unmixed = QAction(icon('file'), "New Experiment (unmixed FCS files)", self)
        action_new_unmixed.triggered.connect(self.bus.newUnmixedExpRequested)
        action_new_from_this_template = QAction(icon('file-plus'), "New Experiment (this experiment as template)", self)
        action_new_from_this_template.triggered.connect(self.bus.newExpRequestedFromThisTemplate)
        action_new_from_choose_template = QAction(icon("file-spark"), "New Experiment (choose template)", self)
        action_new_from_choose_template.triggered.connect(self.bus.newExpRequestedFromTemplate)
        action_open = QAction(icon('file-upload'), "Open Experiment", self)
        action_open.triggered.connect(self.bus.openExpRequested)
        action_save = QAction(icon('file-download'), "Save Experiment As Template", self)
        action_save.triggered.connect(self.bus.saveAsTemplateRequested)
        action_new_sample = QAction(icon('square-plus'), "New Sample", self)
        action_new_sample.triggered.connect(self.bus.showNewSampleWidget)
        action_batch_add_samples = QAction(icon('files'), "Batch Add Samples from CSV", self)
        action_batch_add_samples.triggered.connect(self.bus.batchAddSamples)
        action_import_fcs_files = QAction(icon('files'), "Import FCS Files", self)
        action_import_fcs_files.triggered.connect(self.open_import_fcs_files_widget)
        action_export_all = QAction(icon('files'), "Batch Export FCS Files", self)
        action_export_all.triggered.connect(self.bus.showExportModal)
        action_generate_report = QAction(icon('file-type-docx'), "Generate Sample Report", self)
        action_generate_report.triggered.connect(self.bus.generateSampleReport)
        action_quit = QAction(icon('logout'), "Quit", self)
        action_quit.triggered.connect(self.close)


        # Create Recent Files submenu
        recent_menu = QMenu("Open Recent Experiment", self)
        self.populate_recent_menu(recent_menu)

        file_menu.addAction(action_new)
        file_menu.addAction(action_new_unmixed)
        file_menu.addAction(action_new_from_this_template)
        file_menu.addAction(action_new_from_choose_template)
        file_menu.addAction(action_open)
        file_menu.addMenu(recent_menu)
        file_menu.addAction(action_save)
        file_menu.addAction(action_new_sample)
        file_menu.addAction(action_batch_add_samples)
        file_menu.addAction(action_import_fcs_files)
        file_menu.addAction(action_export_all)
        file_menu.addAction(action_generate_report)
        file_menu.addAction(action_quit)
        # these replace the experiment or run a heavy job
        guard_while_busy(self.controller, action_new, action_new_unmixed, action_new_from_this_template,
                         action_new_from_choose_template,
                         action_open, recent_menu.menuAction(), action_import_fcs_files, action_export_all)

        # edit menu
        action_app_config = QAction(icon('adjustments'), "App Configuration", self)
        action_app_config.triggered.connect(self.app_config)
        action_instrument_config = QAction(icon('tool'), "Instrument Configuration", self)
        action_instrument_config.triggered.connect(self.instrument_config)
        action_experiment_settings = QAction(icon('settings'), "Experiment Settings", self)
        action_experiment_settings.triggered.connect(self.expt_settings)
        edit_menu.addAction(action_app_config)
        edit_menu.addAction(action_instrument_config)
        edit_menu.addAction(action_experiment_settings)

        # view menu
        # action_acquire = QAction(icon('player-play'), "Acquisition Panel", self)
        action_acquire = QAction("Acquisition Panel", self)
        action_acquire.setCheckable(True)
        action_acquire.setChecked(self.settings.value("acquisition_visible", True, type=bool))
        action_acquire.triggered.connect(lambda : self.acquisition_widget.setVisible(action_acquire.isChecked()))
        action_acquire.triggered.connect(lambda : self._save_visibility_state())
        view_menu.addAction(action_acquire)

        # action_gains = QAction(icon('adjustments'), "Gains Panel", self)
        action_gains = QAction("Gains Panel", self)
        action_gains.setCheckable(True)
        action_gains.setChecked(self.settings.value("gains_visible", True, type=bool))
        action_gains.triggered.connect(lambda : self.gains_widget.setVisible(action_gains.isChecked()))
        action_gains.triggered.connect(lambda : self._save_visibility_state())
        view_menu.addAction(action_gains)

        action_oscilloscope = QAction(icon('wave-sine'), "Oscilloscope Viewer", self)
        action_oscilloscope.triggered.connect(self.open_oscilloscope_widget)
        view_menu.addAction(action_acquire)
        view_menu.addAction(action_gains)
        view_menu.addAction(action_oscilloscope)

        action_reference_library = QAction(icon('table'), "Reference Library", self)
        action_reference_library.triggered.connect(self.open_reference_library_widget)
        view_menu.addAction(action_reference_library)

        self.action_focus = QAction("Focus Mode", self)
        self.action_focus.setCheckable(True)
        self.action_focus.setShortcut(QKeySequence("Ctrl+Shift+F"))
        self.action_focus.setToolTip("Hide the sample browser, section lists, help and the controls above the "
                                     "figures, so the figures get the window (Ctrl+Shift+F, or Esc to leave; "
                                     "Cmd on a Mac).")
        self.action_focus.toggled.connect(self.set_focus_mode)
        view_menu.addSeparator()
        view_menu.addAction(self.action_focus)
        self._focus_escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._focus_escape.setEnabled(False)
        self._focus_escape.activated.connect(lambda: self.action_focus.setChecked(False))

        # help menu
        action_forum = QAction(icon('bubble-text'), "Discussions", self)
        action_forum.triggered.connect(lambda: self.bus.popupMessage.emit('Do you want to ask a question, or discuss an issue or a feature request? Visit the <a href="https://github.com/salmansamson/honeychrome/discussions">Honeychrome discussions page on Github</a>.'))
        action_about = QAction(icon('carambola'), "About Honeychrome", self)
        action_about.triggered.connect(self.bus.aboutHoneychrome.emit)
        help_menu.addAction(action_forum)
        help_menu.addAction(action_about)


        # --- Central Widget Layout ---
        central_widget = QWidget()
        main_layout = QHBoxLayout()

        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left panel (samples list, acquisition panel, gains, dock)
        self.left_container = QWidget()
        left_layout = QVBoxLayout(self.left_container)

        left_layout.addWidget(self.sample_tree)
        left_layout.addWidget(self.acquisition_widget)
        left_layout.addWidget(self.gains_widget)

        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        self.splitter.addWidget(self.left_container)

        # Right panel (tab widget)
        self.tabs = QTabWidget()

        # --- Raw ---
        self.raw_tab = QWidget()
        self.raw_layout = QVBoxLayout()
        self.raw_layout.setContentsMargins(0, 0, 0, 0)
        self.raw_layout.setSpacing(0)
        self.raw_tab.setLayout(self.raw_layout)
        self.raw_layout.addWidget(self.cytometry_toolbar_raw)
        self.raw_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.raw_splitter.addWidget(self.cytometry_grid_raw)
        self.raw_splitter.addWidget(self.gating_tree_raw)
        self.gating_tree_raw.setParent(self.raw_splitter)
        self.raw_splitter.setStretchFactor(0, 1)
        self.raw_splitter.setStretchFactor(1, 0)
        self.raw_layout.addWidget(self.raw_splitter)
        self.tabs.addTab(self.raw_tab, "Raw Data")

        # --- Process ---
        self.process_tab = QWidget()
        scroll_area = QScrollArea()
        scroll_area.setWidget(self.process_tab)
        scroll_area.setWidgetResizable(True)
        self.process_layout = QVBoxLayout()
        self.process_layout.addWidget(self.help_spectral_process)
        self.process_layout.addWidget(self.spectral_controls_editor)
        self.process_layout.addWidget(self.profiles_viewer)

        # ---- AutoSpectral Control Cleaning boxed section ----
        self.cleaning_section = QGroupBox()
        self.cleaning_section.setStyleSheet("""
            QGroupBox {
                border: 2px solid #cccccc;
                border-radius: 6px;
                margin-top: 4px;
                padding: 8px;
            }
        """)
        cleaning_box_layout = QVBoxLayout(self.cleaning_section)
        cleaning_box_layout.setContentsMargins(8, 8, 8, 8)
        cleaning_box_layout.setSpacing(6)

        from honeychrome.settings import heading_style
        cleaning_title = QLabel("AutoSpectral Control Cleaning")
        cleaning_title.setStyleSheet(heading_style)
        cleaning_box_layout.addWidget(cleaning_title)

        clean_btn_row = QHBoxLayout()
        clean_btn_row.addWidget(self.spectral_controls_editor.clean_controls_btn)
        clean_btn_row.addStretch()
        cleaning_box_layout.addLayout(clean_btn_row)

        cleaning_box_layout.addWidget(self.profiles_viewer._hist_toggle)
        cleaning_box_layout.addWidget(self.profiles_viewer._hist_panel)
        cleaning_box_layout.addWidget(self.scatter_cleaning_viewer)
        cleaning_box_layout.addWidget(self.cosine_qc_viewer)

        self.cleaning_section.setVisible(False)
        self.process_layout.addWidget(self.cleaning_section)
        # ---- end cleaning section ----

        # --- Heatmap zoom control ---
        zoom_row = QHBoxLayout()
        zoom_label = QLabel("Heatmap cell size:")
        self._heatmap_cell_size = 60
        self._heatmap_zoom_minus = QPushButton("−")
        self._heatmap_zoom_plus = QPushButton("+")
        self._heatmap_zoom_minus.setFixedWidth(30)
        self._heatmap_zoom_plus.setFixedWidth(30)
        self._heatmap_zoom_minus.setToolTip("Decrease heatmap cell size")
        self._heatmap_zoom_plus.setToolTip("Increase heatmap cell size")
        self._heatmap_zoom_minus.clicked.connect(self._heatmap_zoom_out)
        self._heatmap_zoom_plus.clicked.connect(self._heatmap_zoom_in)
        self._heatmap_fit_check = QCheckBox("Fit to width")
        self._heatmap_fit_check.setToolTip("Shrink or enlarge the heatmap cells so every column fits the panel width")
        self._heatmap_fit_check.setChecked(self.settings.value("heatmap_fit_width", False, type=bool))
        self._heatmap_fit_check.toggled.connect(self._on_heatmap_fit_toggled)
        zoom_row.addWidget(zoom_label)
        zoom_row.addWidget(self._heatmap_zoom_minus)
        zoom_row.addWidget(self._heatmap_zoom_plus)
        zoom_row.addWidget(self._heatmap_fit_check)
        zoom_row.addSpacing(20)
        export_csv_button = QPushButton("Export CSV")
        export_csv_button.setToolTip("Save the spectral profiles and the unmixing, spillover and hotspot matrices as CSV files")
        export_csv_button.clicked.connect(self._export_process_csv)
        zoom_row.addWidget(export_csv_button)
        zoom_row.addStretch()
        self.process_layout.addLayout(zoom_row)
        # --- end zoom control ---

        if self._heatmap_fit_check.isChecked():
            self._on_heatmap_fit_toggled(True)

        self.process_layout.addWidget(self.similarity_viewer)
        self.process_layout.addWidget(self.hotspot_viewer)
        self.process_layout.addWidget(self.unmixing_viewer)
        self.process_layout.addWidget(self.compensation_editor)
        self.process_layout.addWidget(self.nxn_viewer)
        self.process_layout.addStretch()
        self.process_tab.setLayout(self.process_layout)
        process_index = self.tabs.addTab(scroll_area, "Spectral Process")
        # the controller and plugins know this tab as the Spectral Process, whatever its title
        self.tabs.tabBar().setTabData(process_index, 'Spectral Process')
        if unmixed:
            # files unmixed elsewhere only need their compensation fine-tuned
            self.tabs.setTabText(process_index, 'Compensation')
            # a hidden holder, as the heatmaps show themselves whenever they are refreshed
            self._spectral_model_holder = QWidget(self)
            self._spectral_model_holder.hide()
            for part in (self.help_spectral_process, self.spectral_controls_editor, self.profiles_viewer,
                         self.cleaning_section, self.similarity_viewer, self.hotspot_viewer, self.unmixing_viewer):
                self.process_layout.removeWidget(part)
                part.setParent(self._spectral_model_holder)

        # --- AutoSpectral tab ---
        self.autospectral_widget = AutoSpectralTab(bus, controller, parent=self)
        autospectral_tab_widget = QWidget()
        autospectral_tab_layout = QVBoxLayout()
        autospectral_tab_layout.setContentsMargins(0, 0, 0, 0)
        autospectral_tab_layout.setSpacing(0)
        autospectral_tab_widget.setLayout(autospectral_tab_layout)
        autospectral_tab_layout.addWidget(self.autospectral_widget)
        self.tabs.addTab(autospectral_tab_widget, AUTOSPECTRAL_TAB_NAME)
        if unmixed:
            # not used for experiments made from unmixed FCS files
            for tab in (self.raw_tab, autospectral_tab_widget):
                self.tabs.setTabVisible(self.tabs.indexOf(tab), False)
            self.tabs.setTabEnabled(self.tabs.indexOf(autospectral_tab_widget), False)

        # --- Unmixed ---
        self.unmixed_tab = QWidget()
        self.unmixed_layout = QVBoxLayout()
        self.unmixed_layout.setContentsMargins(0, 0, 0, 0)
        self.unmixed_layout.setSpacing(0)
        self.unmixed_tab.setLayout(self.unmixed_layout)
        self.unmixed_layout.addWidget(self.tip_unmixed)
        self.unmixed_layout.addWidget(self.cytometry_toolbar_unmixed)
        self.unmixed_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.unmixed_splitter.addWidget(self.cytometry_grid_unmixed)
        self.unmixed_splitter.addWidget(self.gating_tree_unmixed)
        self.gating_tree_unmixed.setParent(self.unmixed_splitter)
        self.unmixed_splitter.setStretchFactor(0, 1)
        self.unmixed_splitter.setStretchFactor(1, 0)
        self.unmixed_layout.addWidget(self.unmixed_splitter)
        self.tabs.addTab(self.unmixed_tab, "Unmixed Data")

        # --- Statistics ---
        self.statistics_tab = QWidget()
        self.statistics_layout = QVBoxLayout()
        self.statistics_layout.setContentsMargins(0, 0, 0, 0)
        self.statistics_layout.setSpacing(0)
        self.statistics_tab.setLayout(self.statistics_layout)
        self.statistics_layout.addWidget(self.tip_statistics)
        self.statistics_layout.addWidget(self.statistical_comparison_widget)
        self.tabs.addTab(self.statistics_tab, "Simple Stats")

        # --- visibility wiring ---
        self.bus.cleaningActivated.connect(self.cleaning_section.setVisible)
        self.bus.cleaningResultsReady.connect(self._on_cleaning_results_ready)

        # Restore cleaning UI state
        from PySide6.QtCore import QSettings as _QSettings
        _qs = _QSettings("honeychrome", "app_configuration")
        if _qs.value("show_autospectral_cleaning", True, type=bool):
            _help_expanded = _qs.value("cleaning_help_expanded", True, type=bool)
            self.spectral_controls_editor.activate_cleaning_checkbox.setChecked(True)
            # Restore help expanded/collapsed state (setChecked auto-expands help;
            # override here if the user had collapsed it last time)
            self.spectral_controls_editor.cleaning_help_widget.help_label.setVisible(_help_expanded)
            self.spectral_controls_editor.cleaning_help_widget.help_button.setText(
                "Hide Help" if _help_expanded else "Show Cleaning Help"
            )

        # --- Plugin tabs (placeholders + background load) ---
        self._plugin_placeholders = {}
        self._bus_ref = bus
        self._controller_ref = controller
        import ast
        _ps = QSettings("honeychrome", "app_configuration")
        _plugin_dir = Path.home() / experiments_folder / "plugins"
        for _fp in Path(_plugin_dir).glob("*_tab.py"):
            if _ps.value(f"EnablePlugin_{_fp}", False, type=bool):
                _name = _fp.stem.replace('_tab', '').replace('_', ' ').title()
                try:
                    _tree = ast.parse(_fp.read_text(encoding='utf-8'))
                    for _node in ast.walk(_tree):
                        if isinstance(_node, ast.Assign):
                            for _t in _node.targets:
                                if isinstance(_t, ast.Name) and _t.id == 'plugin_name':
                                    if isinstance(_node.value, ast.Constant):
                                        _name = _node.value.value
                except Exception:
                    pass
                _ph = QWidget()
                _ph_layout = QVBoxLayout(_ph)
                _ph_layout.setContentsMargins(20, 20, 20, 20)
                _ph_label = QLabel("Loading…")
                _ph_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
                _ph_layout.addWidget(_ph_label)
                _ph_layout.addStretch()
                _idx = self.tabs.addTab(_ph, _name)
                _module_name = f"{_plugin_dir.name}.{_fp.stem}"
                self._plugin_placeholders[_module_name] = _idx
        self._plugin_loader = _PluginLoaderWorker(parent=self)
        self._plugin_loader.finished_loading.connect(self._on_plugins_loaded)
        self._plugin_loader.start()

        # Focus mode button and, while the sample browser is hidden by it, a
        # sample drop-down, at the right of the main tab bar.
        corner = QWidget()
        corner_layout = QHBoxLayout(corner)
        corner_layout.setContentsMargins(0, 0, 4, 0)
        corner_layout.setSpacing(4)
        self.focus_sample_combo = QComboBox()
        self.focus_sample_combo.setMinimumContentsLength(24)
        self.focus_sample_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.focus_sample_combo.setToolTip("The sample shown, as picked in the sample browser.")
        self.focus_sample_combo.setVisible(False)
        self.focus_sample_combo.activated.connect(self._on_focus_sample_chosen)
        corner_layout.addWidget(self.focus_sample_combo)
        focus_button = QToolButton()
        focus_button.setDefaultAction(self.action_focus)
        focus_button.setText("⤢ Focus")
        corner_layout.addWidget(focus_button)
        self.tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)
        self.bus.loadSampleRequested.connect(self._sync_focus_sample)

        # Connect to tab change
        self.tabs.currentChanged.connect(self.on_tab_changed)

        # add to splitter
        self.splitter.addWidget(self.tabs)

        main_layout.addWidget(self.splitter)
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

        # --- Status Bar ---
        status = QStatusBar()
        self.setStatusBar(status)
        self.statusBar().showMessage("Ready")
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximumWidth(250)
        status.addPermanentWidget(self.progress_bar)
        self.progress_bar.setVisible(False)  # Hide initially
        self.job_label = QLabel()
        self.job_label.setToolTip('Right-click to release a job that has stopped without finishing.')
        self.job_label.setContextMenuPolicy(Qt.CustomContextMenu)
        self.job_label.customContextMenuRequested.connect(self._job_label_menu)
        status.addPermanentWidget(self.job_label)
        self.job_label.setVisible(False)
        if getattr(self.controller, 'job_gate', None) is not None:
            self.controller.job_gate.changed.connect(self._show_running_job)
            self._show_running_job()
        self.bus.progress.connect(self.update_progress)
        self.bus.statusMessage.connect(self.status_message)
        self.bus.sampleBrowserVisibilityRequested.connect(self._set_sample_browser_visible)
        self.bus.showAutoSpectralPage.connect(self._show_autospectral_page)

        # widgets visibility state
        self._restore_visibility_state()

        self.oscilloscope_widget = None
        if not self.controller.experiment_compatible_with_acquisition:
            action_new_sample.setEnabled(False)
            action_batch_add_samples.setEnabled(False)
            action_acquire.setEnabled(False)
            action_gains.setEnabled(False)
            action_oscilloscope.setEnabled(False)
            self.acquisition_widget.setVisible(False)
            self.gains_widget.setVisible(False)
        else:
            self.open_oscilloscope_widget() # todo remove this once baselines go to FPGA


        self.bus.openImportFCSWidget.connect(self.open_import_fcs_files_widget)


    @Slot(dict)
    def _on_plugins_loaded(self, loaded_modules):
        from honeychrome.controller_components.plugin_loaders import instantiate_plugin_widgets
        tab_plugins = instantiate_plugin_widgets(loaded_modules, self._bus_ref, self._controller_ref)
        self.tab_plugins = tab_plugins
        for module_name, plugin in tab_plugins.items():
            widget = plugin['widget']
            tab = QWidget()
            layout = QVBoxLayout()
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            tab.setLayout(layout)
            layout.addWidget(widget)
            idx = self._plugin_placeholders.get(module_name)
            if idx is not None:
                self.tabs.removeTab(idx)
                self.tabs.insertTab(idx, tab, plugin['module'].plugin_name)
            else:
                self.tabs.addTab(tab, plugin['module'].plugin_name)
        logger.info(f'MainWindow: {len(tab_plugins)} plugin tab(s) loaded')


    def populate_recent_menu(self, recent_menu: QMenu):
        recent_menu.clear()  # Clear old actions before repopulating
        recent_files = q_settings.value("recent_files", [])
        recent_files = [file for file in recent_files if Path(file).exists()]

        if not recent_files:
            # Add disabled placeholder
            empty_action = QAction("(No recent experiments)", self)
            empty_action.setEnabled(False)
            recent_menu.addAction(empty_action)
            return

        for path in recent_files:
            action = QAction(path, self)
            # Use functools.partial to bind filename to slot
            action.triggered.connect(functools.partial(self.bus.loadExpRequested.emit, path))
            recent_menu.addAction(action)

    @Slot()
    def _show_running_job(self):
        holder = self.controller.job_gate.holder
        self.job_label.setText(f'Running: {holder[0]}' if holder else '')
        self.job_label.setVisible(holder is not None)

    @Slot(QPoint)
    def _job_label_menu(self, pos):
        """Right-click on 'Running: <label>': release the job gate held by a job that has stopped."""
        gate = self.controller.job_gate
        holder = gate.holder
        if holder is None:
            return
        menu = QMenu(self)
        release = menu.addAction(f'Release "{holder[0]}"…')
        if menu.exec(self.job_label.mapToGlobal(pos)) is not release:
            return
        reply = QMessageBox.warning(
            self, 'Release the running job',
            f'"{holder[0]}" is holding the job gate, so no other heavy job can start and the experiment '
            'cannot be reloaded.\n\nRelease it only if the job has stopped: no progress and no result. '
            'A job that is still running carries on, and a job started now runs alongside it.\n\n'
            'Release it?',
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if reply == QMessageBox.Yes and gate.holder == holder:
            gate.force_release('released by the user')
            self.bus.statusMessage.emit(f'Released "{holder[0]}".')

    @Slot(int, int)
    def update_progress(self, n, m):
        self.progress_bar.setMaximum(m)
        self.progress_bar.setValue(n)
        if n != m:
            self.progress_bar.setVisible(True)
            self.statusBar().showMessage(f"Processing {n}/{m}")
        else:
            self.statusBar().showMessage("Ready")
            QTimer.singleShot(100, lambda: self.progress_bar.setVisible(False))

    @Slot(str)
    def status_message(self, message):
        self.statusBar().showMessage(message)

    def on_tab_changed(self, index):
        tab_name = self.tabs.tabBar().tabData(index) or self.tabs.tabText(index)
        logger.info(f'View: tab changed {tab_name}')
        # Focus mode belongs to the tab it was turned on in.
        self.action_focus.setChecked(False)
        # Every tab starts with the sample panel shown; a plugin that wants
        # it hidden re-requests that from its modeChangeRequested handler.
        self._set_sample_browser_visible(True)
        self.bus.modeChangeRequested.emit(tab_name)

    @Slot(str)
    def _show_autospectral_page(self, name: str):
        """Open the AutoSpectral tab at the page *name* (asked for by a plugin)."""
        if not self.autospectral_widget.show_page(name):
            return
        index = self.tabs.indexOf(self.autospectral_widget.parentWidget())
        if index >= 0 and self.tabs.isTabEnabled(index):
            self.tabs.setCurrentIndex(index)

    @Slot(bool)
    def set_focus_mode(self, on: bool):
        """Turn focus mode on or off for the tab on screen (focus_mode)."""
        if on == (self._focus_hidden is not None):
            return
        if on:
            self._browser_wanted = not self.left_container.isHidden()
            self._show_left_panel(False)
            page = self.tabs.currentWidget()
            self._focus_hidden = focus_mode.hide_chrome(page) if page is not None else []
            self._fill_focus_samples()
            self.focus_sample_combo.setVisible(self._browser_wanted)
        else:
            focus_mode.restore(self._focus_hidden)
            self._focus_hidden = None
            self.focus_sample_combo.setVisible(False)
            self._show_left_panel(self._browser_wanted)
        self._focus_escape.setEnabled(on)
        if self.action_focus.isChecked() != on:
            self.action_focus.setChecked(on)
        self.bus.focusModeChanged.emit(on)

    def _fill_focus_samples(self):
        """The focus-mode sample drop-down: every sample of the experiment,
        the current one selected."""
        combo = self.focus_sample_combo
        combo.blockSignals(True)
        combo.clear()
        samples = (getattr(self.controller.experiment, 'samples', None) or {}).get('all_samples') or {}
        for path, name in samples.items():
            combo.addItem(str(name), str(path))
        combo.blockSignals(False)
        self._sync_focus_sample(getattr(self.controller, 'current_sample_path', None))

    @Slot(str)
    def _sync_focus_sample(self, path):
        if path is None:
            return
        index = self.focus_sample_combo.findData(str(path).replace('\\', '/'))
        if index < 0:
            index = self.focus_sample_combo.findData(str(path))
        if index >= 0:
            self.focus_sample_combo.blockSignals(True)
            self.focus_sample_combo.setCurrentIndex(index)
            self.focus_sample_combo.blockSignals(False)

    @Slot(int)
    def _on_focus_sample_chosen(self, index: int):
        """Select the chosen sample in the (hidden) sample browser, which
        loads it as a click there would."""
        path = self.focus_sample_combo.itemData(index)
        if path:
            self.bus.selectSample.emit(path)

    @Slot(bool)
    def _set_sample_browser_visible(self, visible: bool):
        """Show or hide the left panel (sample browser, acquisition, gains).
        In focus mode the panel stays hidden; a tab that wants it gets the
        sample drop-down instead."""
        if self._focus_hidden is not None:
            self._browser_wanted = visible
            self.focus_sample_combo.setVisible(visible)
            return
        self._show_left_panel(visible)

    def _show_left_panel(self, visible: bool):
        if visible == (not self.left_container.isHidden()):
            return
        if not visible:
            self._splitter_state_with_browser = self.splitter.saveState()
        self.left_container.setHidden(not visible)
        if visible and self._splitter_state_with_browser is not None:
            # Back at the width it had before a plugin hid it.
            self.splitter.restoreState(self._splitter_state_with_browser)

    def closeEvent(self, event):
        self.save_state()

        # Flush every plugin's own persisted state before tearing down.
        for plugin in getattr(self, 'tab_plugins', {}).values():
            widget = plugin.get('widget')
            if widget is not None and hasattr(widget, 'save_state'):
                try:
                    widget.save_state()
                except Exception:
                    logger.exception(
                        f"Failed to save state for plugin {plugin.get('module')}"
                    )

        # Clean up child widgets
        for child in self.findChildren(QWidget):
            child.deleteLater()

        if self.oscilloscope_widget:
            self.oscilloscope_widget.close()

        # Disconnect all signals
        try:
            self.blockSignals(True)
        except:
            pass

        super().closeEvent(event)

        # Schedule widget for deletion
        self.deleteLater()
        event.accept()

    def app_config(self):
        dialog = AppConfigDialog(self, self.bus, self.controller)
        dialog.exec()

    def instrument_config(self):
        dialog = InstrumentConfigDialog(self, self.bus)
        dialog.exec()

    def expt_settings(self):
        dialog = ExperimentSettings(self.controller.experiment, self.bus, self)
        dialog.exec()

    def open_oscilloscope_widget(self):
        self.oscilloscope_widget = OscilloscopeWidget(self.controller, self.bus)
        self.oscilloscope_widget.start_polling()
        if self.oscilloscope_widget.isHidden():
            self.oscilloscope_widget.show()
        else:
            self.oscilloscope_widget.raise_()  # Bring to top
            self.oscilloscope_widget.activateWindow()  # Give focus

    def open_reference_library_widget(self):
        from honeychrome.view_components.reference_library_widget import ReferenceLibraryWidget
        widget = ReferenceLibraryWidget(self.controller, self.bus)
        if widget.isHidden():
            widget.show()
        else:
            widget.raise_()
            widget.activateWindow()

    @Slot(bool)
    def open_import_fcs_files_widget(self, failed_to_load_sample_warning=False):
        if self._import_fcs_dialog is not None and self._import_fcs_dialog.isVisible():
            self._import_fcs_dialog.raise_()
            self._import_fcs_dialog.activateWindow()
            return
        self._import_fcs_dialog = ImportFCSFilesWidget(self, self.bus, self.controller, failed_to_load_sample_warning)
        self._import_fcs_dialog.show()

    def save_state(self):
        # QByteArray returned by saveState() — stored directly in QSettings
        if self.left_container.isHidden() and self._splitter_state_with_browser is not None:
            self.settings.setValue("main_splitter_state", self._splitter_state_with_browser)
        else:
            self.settings.setValue("main_splitter_state", self.splitter.saveState())
        self.settings.setValue("raw_splitter_state", self.raw_splitter.saveState())
        self.settings.setValue("unmixed_splitter_state", self.unmixed_splitter.saveState())
        # Window geometry (normal size and position, and the screen it is on), and
        # whether the window is maximised or full screen.
        self.settings.setValue("window/maximized", self.isMaximized())
        self.settings.setValue("window/full_screen", self.isFullScreen())
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.settings.sync()

    def restore_state(self):
        state = self.settings.value("main_splitter_state")
        raw_state = self.settings.value("raw_splitter_state")
        unmixed_state = self.settings.value("unmixed_splitter_state")
        if state is not None:
            self.splitter.restoreState(state)
        if raw_state is not None:
            self.raw_splitter.restoreState(raw_state)
        if unmixed_state is not None:
            self.unmixed_splitter.restoreState(unmixed_state)
        # Restore the geometry first, so a maximised or full-screen window opens on its screen.
        maximized = self.settings.value("window/maximized", False, type=bool)
        full_screen = self.settings.value("window/full_screen", False, type=bool)
        geometry = self.settings.value("window/geometry")

        if geometry is None or not self.restoreGeometry(QByteArray(geometry)):
            self.resize(1000, 600)

        if full_screen:
            self.showFullScreen()
        elif maximized:
            self.showMaximized()
        else:
            self.showNormal()

    _HEATMAP_CELL_SIZES = [30, 40, 50, 60, 70, 80, 100, 120]

    def _heatmap_zoom_in(self):
        sizes = MainWindow._HEATMAP_CELL_SIZES
        idx = min(sizes.index(self._heatmap_cell_size) + 1, len(sizes) - 1) if self._heatmap_cell_size in sizes else 0
        self._heatmap_cell_size = sizes[idx]
        self._apply_heatmap_cell_size()

    def _heatmap_zoom_out(self):
        sizes = MainWindow._HEATMAP_CELL_SIZES
        idx = max(sizes.index(self._heatmap_cell_size) - 1, 0) if self._heatmap_cell_size in sizes else 0
        self._heatmap_cell_size = sizes[idx]
        self._apply_heatmap_cell_size()

    def _apply_heatmap_cell_size(self):
        for viewer in (self.similarity_viewer, self.hotspot_viewer,
                       self.unmixing_viewer, self.compensation_editor):
            viewer.view.set_cell_size(self._heatmap_cell_size)

    def _on_heatmap_fit_toggled(self, checked):
        """Fit heatmap cells to the panel width, or return to the +/- cell size."""
        self.settings.setValue("heatmap_fit_width", checked)
        self._heatmap_zoom_minus.setEnabled(not checked)
        self._heatmap_zoom_plus.setEnabled(not checked)
        for viewer in (self.similarity_viewer, self.hotspot_viewer,
                       self.unmixing_viewer, self.compensation_editor):
            viewer.set_fit_width(checked)
        if not checked:
            self._apply_heatmap_cell_size()

    def _export_process_csv(self):
        """Write the spectral profiles and the unmixing, spillover and hotspot matrices to CSV files.

        Each file has channel labels in the first row and column and full numeric
        precision, named <experiment>_<table>.csv in the chosen folder.
        """
        tables = {
            'spectral_profiles': self.profiles_viewer.profiles_dataframe(),
            'unmixing_matrix': self.unmixing_viewer.to_dataframe(),
            'spillover_matrix': self.compensation_editor.to_dataframe(),
            'hotspot_matrix': self.hotspot_viewer.to_dataframe(),
        }
        tables = {key: frame for key, frame in tables.items() if frame is not None}
        if not tables:
            QMessageBox.information(self, "Export CSV", "There are no profiles or matrices to export yet.")
            return

        experiment_dir = self.controller.experiment_dir
        folder = QFileDialog.getExistingDirectory(self, "Export profiles and matrices to folder", str(experiment_dir))
        if not folder:
            return

        paths = {key: Path(folder) / f"{experiment_dir.name}_{key}.csv" for key in tables}
        existing = [path.name for path in paths.values() if path.exists()]
        if existing:
            answer = QMessageBox.question(self, "Export CSV", "Overwrite existing files?\n\n" + "\n".join(existing))
            if answer != QMessageBox.StandardButton.Yes:
                return

        try:
            for key, frame in tables.items():
                frame.to_csv(paths[key], index_label='')
        except OSError as e:
            QMessageBox.warning(self, "Export CSV", f"Could not write the CSV files:\n{e}")
            return
        self.bus.statusMessage.emit(f"Exported {', '.join(path.name for path in paths.values())} to {folder}")

    def _save_visibility_state(self):
        for name, widget in {"gains": self.gains_widget, "acquisition": self.acquisition_widget}.items():
            # isHidden(), not isVisible(): the latter is also False while a
            # plugin has hidden the whole left panel.
            self.settings.setValue(f"{name}_visible", not widget.isHidden())

    def _restore_visibility_state(self):
        for name, widget in {"gains": self.gains_widget, "acquisition": self.acquisition_widget}.items():
            visible = self.settings.value(f"{name}_visible", True, type=bool)
            widget.setVisible(visible)

    @Slot()
    def _on_cleaning_results_ready(self):
        """Refresh the peak-channel histogram immediately after Clean Controls finishes."""
        if self.profiles_viewer._hist_toggle.isChecked():
            logger.info(f'MainWindow: calling _refresh_hist_combo and _refresh_histogram')
            self.profiles_viewer._refresh_hist_combo()
            self.profiles_viewer._refresh_histogram()

if __name__ == "__main__":
    import sys
    from honeychrome.controller import Controller
    from pathlib import Path
    from honeychrome.view_components.event_bus import EventBus

    app =  QApplication(sys.argv)

    kc = Controller()
    base_directory = Path.home() / 'spectral_cytometry'
    experiment_name = base_directory / '20240620 Spectral Symposium-poor cell unmixed'
    experiment_path = experiment_name.with_suffix('.kit')
    kc.load_experiment(experiment_path) # note this loads first sample too and runs calculate all histograms and statistics

    main_window = MainWindow(bus=EventBus(), controller=kc)
    main_window.restore_state()
    # main_window.show()

    main_window.gating_tree_raw.init_data(kc.data_for_cytometry_plots)

    exit_code = app.exec()
    sys.exit(exit_code)
