import json
import sys
from collections import Counter
from pathlib import Path
from typing import List, Any, Dict
from PySide6 import QtCore
from PySide6.QtCore import Qt, QModelIndex, QTimer, QThread, Slot, QObject, QEvent, QSize, Signal, QSettings
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QApplication, QFrame, QVBoxLayout, QHBoxLayout, QTableView, QPushButton, QStyledItemDelegate, QComboBox, QLineEdit, QMessageBox, QHeaderView, QLabel, QWidget, QCheckBox, QMenu, QInputDialog, QFileDialog)

from honeychrome.controller_components.functions import raw_gates_list, resolve_base_gate, build_display_label_map
from honeychrome.controller_components.job_gate import acquire_job
from honeychrome.controller_components.spectral_controller import (
    SpectralAutoGenerator, ProfileUpdater, SpectralCleaner, LowEventLog, control_gating,
    CLEANED_RESULT_KEYS, cleaned_result_matches, background_check_summary, unstained_check_summary,
)
from honeychrome.controller_components.spectral_reference_library import (
    cosine_similarity_to_reference, SpectralReferenceLibrary, compute_config_key, describe_profile,
    profile_id_from_description, cosine_qc_warning_threshold,
)
from honeychrome.view_components.cosine_qc_viewer import COSINE_QC_NOTE_BY_CYTOMETER
from honeychrome.controller_components.spectral_functions import sanitise_control_in_place
from honeychrome.controller_components.unstained_selection import default_cell_unstained, is_unstained_name
from honeychrome.controller_components.particle_type import is_bead_sample, set_bead_sample, match_bead_unstained, control_tube_path
from honeychrome.view_components.icon_loader import icon
from honeychrome.view_components.marker_import_dialog import import_markers
from honeychrome.settings import spectral_model_column_labels, heading_style, INTERNAL_NEGATIVE_SENTINEL
import honeychrome.settings as settings
from honeychrome.view_components.busy_cursor import with_busy_cursor
from honeychrome.view_components.help_toggle_widget import WheelBlocker, HelpToggleWidget
from honeychrome.view_components.help_texts import autospectral_cleaning_help_text
from honeychrome.controller_components.gml_functions_mod_from_flowkit import _rename_channel_in_gml

import logging
logger = logging.getLogger(__name__)

COLUMNS = list(spectral_model_column_labels.keys())
SSC_CONTROL_TYPE = "Single Stained Spectral Control"
LIBRARY_CONTROL_TYPE = "Single Stained Spectral Control from Library"
CONTROL_TYPES = [SSC_CONTROL_TYPE, LIBRARY_CONTROL_TYPE, "Channel Assignment"]
WARNING_TEXT_COLOUR = QColor('#c62828')  # text of rows marked ⚠
# text of rows marked ⚠ as looking unstained, by dark mode (light/dark theme)
UNSTAINED_TEXT_COLOUR = {False: QColor('#9a7b00'), True: QColor('#f2c94c')}
# Fields kept aside when a single stained control is switched to another type,
# and put back if it is switched back.
SSC_BACKUP_FIELDS = ("particle_type", "gate_channel", "gate_channel_locked", "sample_name", "sample_locked", "sample_path",
                     "gate_label", "neg_gate_label", "universal_negative_name", "use_cleaned")
PARTICLE_TYPES = ["Beads", "Cells"]
NEGATIVE_TYPES = ["Internal Negative", "Unstained Negative"]
# item data of the bulk-negative entry that leaves the cell unstained to auto-generate
AUTO_CELL_NEGATIVE = 'auto'



class ResizingTable(QTableView):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # No scrollbars
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # multiselect
        self.setSelectionBehavior(QTableView.SelectRows)
        self.setSelectionMode(QTableView.ExtendedSelection)

        # fixed row height
        self.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.setWordWrap(False)

        # no sorting, turn on row indices
        self.setSortingEnabled(False)
        self.verticalHeader().setVisible(True)


    def sizeHint(self):
        """
        Always compute the exact size needed for all rows and columns.
        """
        self.resizeRowsToContents()
        self.resizeColumnsToContents()

        h_scrollbar = self.horizontalScrollBar().height() if self.horizontalScrollBar().isVisible() else 0

        width = self.verticalHeader().width() + self.horizontalHeader().length()
        height = self.horizontalHeader().height() + self.verticalHeader().length() + h_scrollbar

        # Add a small margin
        return QSize(width + 4, max([height + 4, 60]))

    def resizeToFit(self):
        self.resizeRowsToContents()

        total_height = 0

        # Add height of all rows
        for row in range(self.model().rowCount()):
            total_height += self.rowHeight(row)

        # Add horizontal header height and scrollbar
        h_scrollbar = self.horizontalScrollBar().height() if self.horizontalScrollBar().isVisible() else 0
        total_height += self.horizontalHeader().height() + h_scrollbar

        # Add frame width (borders)
        total_height += 2 * self.frameWidth()

        # Apply the new height
        self.setMinimumHeight(total_height)
        # self.setMaximumHeight(total_height)

    # def wheelEvent(self, event):
    #     # We tell Qt we didn't handle this.
    #     # It will then look at the parent widget to handle it.
    #     event.ignore()


class _RecalcWorker(QObject):
    finished = Signal()

    def __init__(self, profile_updater, controls, search_results):
        super().__init__()
        self._profile_updater = profile_updater
        self._controls = controls
        self._search_results = search_results
        self.error: str | None = None   # read after finished

    @Slot()
    def run(self):
        try:
            self._profile_updater.flush()
            for control in self._controls:
                self._profile_updater.generate(control, self._search_results)
        except Exception as e:
            logger.exception('Profile recalculation failed')
            self.error = f'Profile recalculation failed: {e}'
        finally:
            self.finished.emit()

class ListTableModel(QtCore.QAbstractTableModel):
    dataEditedSignal = QtCore.Signal(int, int) # changed to track cosmetic vs function changes
    dataDeletedSignal = QtCore.Signal(list)

    def __init__(self, data: List[Dict[str, Any]], fluorescence_channels_pnn, parent=None):
        super().__init__(parent)
        self._data = data
        self.fluorescence_channels_pnn = fluorescence_channels_pnn
        self.has_cleaned = lambda control: False  # set by the editor; Use Cleaned is checkable only then
        self.warning_flag = lambda control: None  # set by the editor; tooltip text for a ⚠ label
        self.warning_colour = lambda control: WARNING_TEXT_COLOUR  # set by the editor; text colour of a ⚠ row

    def rowCount(self, parent=QModelIndex()):
        return len(self._data)

    def columnCount(self, parent=QModelIndex()):
        return len(COLUMNS)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self._data):
            return None
        row, col = index.row(), index.column()
        key = COLUMNS[col]
        val = self._data[row].get(key, None)
        if role in (Qt.DisplayRole, Qt.EditRole):
            if key == "use_cleaned":
                return None   # shown as a check state
            if role == Qt.DisplayRole and key == "label" and self.warning_flag(self._data[row]):
                return f"⚠ {'' if val is None else val}"
            return "" if val is None else str(val)
        if role == Qt.ToolTipRole and key == "label":
            return self.warning_flag(self._data[row])
        if role == Qt.ForegroundRole and self.warning_flag(self._data[row]):
            return self.warning_colour(self._data[row])
        if role == Qt.CheckStateRole and key == "use_cleaned" and self.has_cleaned(self._data[row]):
            return Qt.Unchecked if val is False else Qt.Checked
        if role == Qt.ToolTipRole and key == "use_cleaned" and self.has_cleaned(self._data[row]):
            return ('Use cleaned event pool for profile extraction.\n'
                    'Uncheck to revert to the standard gate-mean method for this control.')
        return None

    _COLUMN_TOOLTIPS = {
        'label': 'Name of the fluorophore, as used for the unmixed channel. Type to change it.',
        'antigen': 'The marker this fluorophore is on, shown with the label on plots. Type to change it.',
        'control_type': (
            'Single Stained Spectral Control: the spectrum comes from a sample of this experiment.\n'
            'Single Stained Spectral Control from Library: the spectrum comes from the reference library.\n'
            'Channel Assignment: the label is given to one detector channel, with no spectrum.'
        ),
        'particle_type': 'Whether the control sample is cells or beads.',
        'gate_channel': (
            'The detector where this fluorophore is brightest. The positive and negative events are chosen on it.'
        ),
        'sample_name': 'The single stained sample the spectrum is taken from.',
        'gate_label': 'The gate that holds the stained (positive) events of the control. Adjust it in the Raw Data tab.',
        'neg_gate_label': (
            'The gate that holds the background (negative) events of the control. Adjust it in the Raw Data tab.'
        ),
        'use_cleaned': (
            'Ticked: the spectrum from Clean Controls is used.\n'
            'Not ticked: the spectrum from the gates is used. Available once the control has been cleaned.'
        ),
        'universal_negative_name': (
            'The unstained sample used as the negative reference for this control.\n'
            'To add a sample here: right-click any sample in the Sample panel\n'
            'and choose "Mark as Unstained".'
        ),
    }

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal:
            if role == Qt.DisplayRole:
                return spectral_model_column_labels[COLUMNS[section]]
            if role == Qt.ToolTipRole:
                return self._COLUMN_TOOLTIPS.get(COLUMNS[section])
        if role == Qt.DisplayRole:
            return section + 1
        return None

    def flags(self, index):
        if not index.isValid():
            return Qt.ItemIsEnabled
        colname = COLUMNS[index.column()]
        base = Qt.ItemIsSelectable | Qt.ItemIsEnabled
        if colname in ("label", "antigen"):
            base |= Qt.ItemIsEditable
        if colname == "use_cleaned" and self.has_cleaned(self._data[index.row()]):
            base |= Qt.ItemIsUserCheckable
        return base

    def setData(self, index, value, role=Qt.EditRole):
        if not index.isValid():
            return False
        row, col = index.row(), index.column()
        key = COLUMNS[col]
        if role == Qt.CheckStateRole and key == "use_cleaned":
            self._data[row][key] = Qt.CheckState(value) == Qt.Checked
            self.dataChanged.emit(index, index, [Qt.CheckStateRole])
            self.dataEditedSignal.emit(row, col)
            return True
        if role != Qt.EditRole:
            return False
        if key == "label" and not str(value or '').strip():
            return False
        # if key == "gate_channel":
        #     try:
        #         value = int(value)
        #     except ValueError:
        #         return False
        if key == "control_type":
            previous = self._data[row].get(key)
            if previous == SSC_CONTROL_TYPE and value != SSC_CONTROL_TYPE:
                self._data[row]["ssc_backup"] = {k: self._data[row][k] for k in SSC_BACKUP_FIELDS if k in self._data[row]}
            self._data[row][key] = value
            if value == SSC_CONTROL_TYPE and previous != SSC_CONTROL_TYPE:
                self._data[row].update(self._data[row].pop("ssc_backup", None) or {})
        else:
            self._data[row][key] = value
        self.dataChanged.emit(index, index, [Qt.DisplayRole, Qt.EditRole])
        # changed to return col so we can track cosmetic vs functional changes
        self.dataEditedSignal.emit(row, col)
        return True

    def insertRow(self, position, parent=QModelIndex()):
        self.beginInsertRows(QModelIndex(), position, position)
        new_row = {c: None for c in COLUMNS}

        # if entering channel assignment, give the next unused raw channel
        if position > 0:
            if self._data[-1]['control_type'] == 'Channel Assignment':
                new_row['control_type'] = 'Channel Assignment'
                unused_raw_channels = self.unused_raw_channels()
                new_row['gate_channel'] = unused_raw_channels[0] if self.unused_raw_channels() else None

        self._data.insert(position, new_row)
        self.endInsertRows()
        # self.dataEditedSignal.emit(position)
        return True

    def unused_raw_channels(self, exception=None):
        allowed_channels = set(self.fluorescence_channels_pnn) - ({row['gate_channel'] for row in self._data} - {exception})
        return [c for c in self.fluorescence_channels_pnn if c in allowed_channels]

    def removeRows(self, position, rows=1, parent=QModelIndex()):
        if rows <= 0:
            return False
        self.beginRemoveRows(QModelIndex(), position, position + rows - 1)
        labels = []
        for i in range(position, position + rows):
            labels.append(self._data[i]['label'])
        del self._data[position:position + rows]
        self.endRemoveRows()
        self.dataDeletedSignal.emit(labels)
        return True

    # this is the one that actually seems to be used
    def delete_rows_by_indices(self, indices: List[int]):
        if not indices:
            return
        to_drop = sorted(set(indices), reverse=True)
        self.beginResetModel()
        labels = []
        for i in to_drop:
            labels.append(self._data[i]['label'])
            del self._data[i]
        self.endResetModel()
        self.dataDeletedSignal.emit(labels)

class LabelDelegate(QStyledItemDelegate):
    def createEditor(self, parent, option, index):
        return QLineEdit(parent)

    def setEditorData(self, editor, index):
        val = index.model().data(index, Qt.EditRole)
        editor.setText(val)

    def setModelData(self, editor, model, index):
        text = editor.text()
        model.setData(index, text, Qt.EditRole)

class SpectralControlsEditor(QFrame):
    def __init__(self, bus, controller, parent=None):
        super().__init__(parent)

        # connect
        self.bus = bus
        self.controller = controller

        # initialise data
        self.fluorescence_channels_pnn = []
        self.update_fluorescence_channels_pnn()
        self.model = ListTableModel(self.controller.experiment.process['spectral_model'], self.fluorescence_channels_pnn)
        self.model.has_cleaned = self._has_cleaned
        self.model.warning_flag = self._warning_flag
        self.model.warning_colour = self._warning_colour
        self.samples = self.controller.experiment.samples
        self.raw_gating = self.controller.raw_gating

        self.proxy = QtCore.QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.proxy.setFilterKeyColumn(-1)

        self.view = ResizingTable()
        self.view.setModel(self.proxy)
        self.bus.spectralModelUpdated.connect(self.view.resizeToFit)
        self.bus.spectralModelUpdated.connect(self._sort_model_by_gate_channel)
        self._autogenerate_state = None  # set while auto-generation is holding warnings for one dialog
        self._autoclean_warnings = None  # auto-generation warnings carried into the Clean Controls dialog
        self._job_token = None  # hold on the job gate for auto generate / Clean Controls / recalculation
        self.bus.spectralProcessRefreshed.connect(self._on_autogenerate_refreshed)
        self.bus.spectralControlAdded.connect(self.view.resizeToFit) #extends the table as autogeneration runs... looks interesting but a bit wonky
        self.bus.sampleTreeUpdated.connect(self.refresh_comboboxes) # check for changes to unstained samples
        self.bus.beadSampleToggled.connect(self._on_bead_sample_toggled)
        self.bus.rawGateRenamed.connect(self._on_raw_gate_renamed)
        self.view.selectionModel().selectionChanged.connect(self._show_selected_profiles)

        # right-click a control to save its spectrum to the Reference Library
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._show_row_context_menu)

        # Different resize modes for different columns
        # Column 0: label
        # Column 1, 2, 3...: control_type particle_type gate_channel gate_label
        # Column 4: sample_name
        # Column 5: gate_label
        # Column 6: universal_negative_name
        header = self.view.horizontalHeader()
        header.setMinimumSectionSize(100)
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.Interactive)   # label
        header.setSectionResizeMode(1, QHeaderView.Interactive)   # antigen
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)  # control_type
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)  # particle_type
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)  # gate_channel
        header.setSectionResizeMode(5, QHeaderView.Fixed)  # sample_name
        header.setDefaultSectionSize(200)
        header.resizeSection(5, 200)
        header.setSectionResizeMode(6, QHeaderView.ResizeToContents)  # gate_label
        header.setSectionResizeMode(7, QHeaderView.Fixed)  # universal_negative_name
        header.resizeSection(7, 200)
        header.setSectionResizeMode(8, QHeaderView.ResizeToContents)  # use_cleaned

        self.label_delegate = LabelDelegate()
        self.view.setItemDelegateForColumn(COLUMNS.index("label"), self.label_delegate)
        self.antigen_delegate = LabelDelegate()
        self.view.setItemDelegateForColumn(COLUMNS.index("antigen"), self.antigen_delegate)

        self.model.dataDeletedSignal.connect(self._on_delete_controls)

        # Debounce rapid edits and guard against re-entrant generate calls
        self._pending_update_index = None
        self._update_timer = QTimer()
        self._update_timer.setSingleShot(True)
        self._update_timer.setInterval(300)
        self._update_timer.timeout.connect(self._do_update_control)
        self.model.dataEditedSignal.connect(self._on_update_control)

        self.filter_edit = QLineEdit()
        self.filter_edit.setToolTip('Show only the rows that contain this text.')
        self.filter_edit.setPlaceholderText("Filter table...")
        self.filter_edit.textChanged.connect(self.proxy.setFilterFixedString)

        btn_top_layout = QHBoxLayout()
        self.auto_generate_button = QPushButton(icon('sparkles'), "Auto generate spectral controls")
        self.auto_generate_button.setToolTip('Loop through all single stained control samples (cells and beads, prioritising cells); \nautomatically each control with positive/negative gates in the relevant channel. \nAny previous controls will be cleared.')

        self.negatives_combo = QComboBox()
        self.negatives_combo.setToolTip(
            'Where the negative (background) signal of each control comes from: an unstained sample, or the '
            'dimmest events of the control itself.')
        self.negatives_combo.addItems(['Using unstained negative', 'Using internal negatives'])
        self.negatives_combo.installEventFilter(WheelBlocker(self.negatives_combo))
        self.negatives_combo.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.fluorescence_channel_filter_combo = QComboBox()
        self.fluorescence_channel_filter_combo.setToolTip(
            'Detector channels used for the spectra and the unmixing. Area channels only is usual. All '
            'fluorescence channels also uses the others in the files, such as height.')
        self.fluorescence_channel_filter_combo.addItems(['Using area channels only', 'Using all fluorescence channels'])
        self.fluorescence_channel_filter_combo.installEventFilter(WheelBlocker(self.fluorescence_channel_filter_combo))
        self.fluorescence_channel_filter_combo.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.unmixing_method_combo = QComboBox()
        self.unmixing_method_combo.addItems(['OLS', 'WLS'])
        self.unmixing_method_combo.installEventFilter(WheelBlocker(self.unmixing_method_combo))
        self.unmixing_method_combo.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.unmixing_method_combo.setToolTip(
            'OLS: uniform weights (default).\n'
            'WLS: shot-noise model'
        )
        self.update_combos()
        self.bus.spectralModelUpdated.connect(self.update_combos)

        self.force_recalc_btn = QPushButton(icon('refresh'), "Recalculate")
        self.force_recalc_btn.setToolTip('Recalculate the unmixing matrix; reset spillover and unmixed plots and gates. \n(Useful if the control data has been replaced or control gates have moved under the same names.) \nDoes not change the spectral controls table.')

        self.clean_controls_btn = QPushButton(icon('sparkles'), "Clean Controls")
        self.clean_controls_btn.setToolTip(
            'Run the cleaning pipeline for all cell controls that have an Unstained Negative assigned:\n'
            '  • Saturation exclusion\n'
            '  • Cosine-similarity event selection (least AF-like events)\n'
            '  • kNN scatter-matched AF subtraction\n'
            'Once complete, each control will have a "Use Cleaned" checkbox.\n'
            'Cleaned controls use the kNN-subtracted spectrum directly.'
        )
        self.clean_controls_btn.clicked.connect(self._on_clean_controls)

        btn_top_layout.addWidget(self.auto_generate_button)
        btn_top_layout.addWidget(self.negatives_combo)
        btn_top_layout.addWidget(self.fluorescence_channel_filter_combo)
        btn_top_layout.addWidget(self.unmixing_method_combo)
        btn_top_layout.addWidget(self.force_recalc_btn)
        btn_top_layout.addStretch()
        self.condition_number_label = QLabel()
        self.condition_number_label.setToolTip(
            'Condition number of the spectral profile matrix (fluorophores × detectors)\n'
            'from the last spectral process refresh. Higher values mean less stable unmixing.'
        )
        btn_top_layout.addWidget(self.condition_number_label)
        self._update_condition_number_label()
        self.bus.spectralProcessRefreshed.connect(self._update_condition_number_label)

        # ---- Bulk unstained-negative row ----
        bulk_neg_layout = QHBoxLayout()
        bulk_neg_layout.addWidget(QLabel("Set negative for all:"))

        self.bulk_particle_type_combo = QComboBox()
        self.bulk_particle_type_combo.setToolTip(
            'Whether to set the negative of the cell controls or of the bead controls.')
        self.bulk_particle_type_combo.addItems(["Cells", "Beads"])
        self.bulk_particle_type_combo.installEventFilter(WheelBlocker(self.bulk_particle_type_combo))
        self.bulk_particle_type_combo.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        bulk_neg_layout.addWidget(self.bulk_particle_type_combo)

        self.bulk_negative_combo = QComboBox()
        self.bulk_negative_combo.setToolTip(
            'The unstained sample to use as the negative of all these controls. Right-click a sample in the '
            'sample panel and choose "Mark as Unstained" to list it here.')
        self.bulk_negative_combo.installEventFilter(WheelBlocker(self.bulk_negative_combo))
        self.bulk_negative_combo.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        # A cell unstained picked here is auto-generate's preference; with the Auto
        # entry, auto-generate chooses the best-matching unstained itself.
        self._chosen_cell_negative = None
        self.bulk_negative_combo.activated.connect(self._on_bulk_negative_chosen)
        bulk_neg_layout.addWidget(self.bulk_negative_combo)

        self.bulk_apply_btn = QPushButton("Apply to all")
        self.bulk_apply_btn.setToolTip(
            'Set the Unstained Negative for every control whose particle type\n'
            'matches the selection on the left.'
        )
        self.bulk_apply_btn.clicked.connect(self._on_bulk_apply_negative)
        bulk_neg_layout.addWidget(self.bulk_apply_btn)
        bulk_neg_layout.addStretch()

        # Wrap in a widget so it can be shown/hidden as a unit
        self._bulk_neg_widget = QWidget()
        self._bulk_neg_widget.setLayout(bulk_neg_layout)
        self.bulk_particle_type_combo.currentTextChanged.connect(self._refresh_bulk_negative_combo)

        self.add_row_btn = QPushButton(icon('plus'), "Add Control")
        self.add_row_btn.setToolTip('Add an empty row, to define a control by hand.')
        self.import_markers_btn = QPushButton(icon('file-import'), "Import Markers")
        self.import_markers_btn.setToolTip(
            'Fill in the markers from a CSV or Excel (.xlsx) file that lists the fluorophores and their markers.\n'
            'The matches are shown for review first. Spectra, gates and unmixing are not changed.')
        self.select_all_btn = QPushButton("Select All")
        self.select_all_btn.setToolTip('Select every row, so that the matrices and NxN plots below show every label.')
        self.select_none_btn = QPushButton("Select None")
        self.select_none_btn.setToolTip('Clear the selection.')
        self.delete_btn = QPushButton("Delete Selected")
        self.delete_btn.setToolTip('Remove the selected controls from the spectral model. The sample files are kept.')

        self.auto_generate_button.clicked.connect(self.auto_generate)
        self._negative_type_timer = QTimer()
        self._negative_type_timer.setSingleShot(True)
        self._negative_type_timer.setInterval(250)
        self._negative_type_timer.timeout.connect(self.set_negative_type)
        self.negatives_combo.currentTextChanged.connect(self._negative_type_timer.start)
        self.fluorescence_channel_filter_combo.currentTextChanged.connect(self.set_fluorescence_channel_filter)
        _METHOD_MAP = {'OLS': 'OLS', 'WLS': 'WLS'}
        self.unmixing_method_combo.currentTextChanged.connect(
            lambda text: self._on_unmixing_method_changed(_METHOD_MAP[text])
        )
        self.force_recalc_btn.clicked.connect(self._on_force_recalc)
        self.add_row_btn.clicked.connect(self.add_row)
        self.import_markers_btn.clicked.connect(self.import_markers)
        self.select_all_btn.clicked.connect(self.view.selectAll)
        self.select_none_btn.clicked.connect(self.view.clearSelection)
        self.delete_btn.clicked.connect(self.delete_selected_rows)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.add_row_btn)
        btn_layout.addWidget(self.import_markers_btn)
        btn_layout.addWidget(self.select_all_btn)
        btn_layout.addWidget(self.select_none_btn)
        btn_layout.addWidget(self.delete_btn)
        btn_layout.addStretch()

        # ---- AutoSpectral Cleaning activation ----
        self.activate_cleaning_checkbox = QCheckBox("Show AutoSpectral Cleaning")
        self.activate_cleaning_checkbox.setStyleSheet("""
            QCheckBox {
                font-size: 13pt;
                font-weight: bold;
                spacing: 8px;
                padding: 6px 0px;
            }
        """)
        self.activate_cleaning_checkbox.setToolTip(
            'Show AutoSpectral Control Cleaning options: "Clean Controls" button, '
            '"Use Cleaned" table column, peak-channel histograms, '
            'scatter-matching and spectral QC diagnostic plots.'
        )

        self.auto_clean_checkbox = QCheckBox("Automatically Clean")
        self.auto_clean_checkbox.setStyleSheet("""
            QCheckBox {
                font-size: 13pt;
                spacing: 8px;
                padding: 6px 0px;
            }
        """)
        self.auto_clean_checkbox.setToolTip(
            'Continue "Auto generate spectral controls" straight into Clean Controls,\n'
            'refreshing the spectral process once at the end.\n'
            'Needs "Show AutoSpectral Cleaning" and an unstained cell sample.\n'
            'Saved with this experiment; the default for new experiments is in App Settings.'
        )
        auto_clean = self.controller.experiment.settings.get('auto_clean_controls')
        self.auto_clean_checkbox.setChecked(settings.auto_clean_controls_retrieved if auto_clean is None else bool(auto_clean))
        self.auto_clean_checkbox.setEnabled(False)  # follows Show AutoSpectral Cleaning

        self.cleaning_help_widget = HelpToggleWidget(
            title="Show Cleaning Help",
            text=autospectral_cleaning_help_text,
        )
        self.cleaning_help_widget.setVisible(False)

        # Persist cleaning help expanded/collapsed state whenever toggled
        self.cleaning_help_widget.help_button.clicked.connect(self._save_cleaning_help_state)

        # ---- Wiring ----
        self.activate_cleaning_checkbox.toggled.connect(self._on_activate_cleaning_toggled)
        self.auto_clean_checkbox.toggled.connect(self._on_auto_clean_toggled)

        # ---- Main layout ----
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Spectral Model Editor")
        layout.addWidget(title)
        title.setStyleSheet(heading_style)
        layout.addWidget(QLabel("Note: editing this table resets unmixed cytometry (plots, gates and fine-tuning (spillover) matrix)"))
        cleaning_row = QHBoxLayout()
        cleaning_row.addWidget(self.activate_cleaning_checkbox)
        cleaning_row.addWidget(self.auto_clean_checkbox)
        cleaning_row.addStretch()
        layout.addLayout(cleaning_row)
        layout.addWidget(self.cleaning_help_widget)
        layout.addLayout(btn_top_layout)
        layout.addWidget(self._bulk_neg_widget)
        layout.addWidget(self.filter_edit)
        layout.addWidget(self.view)
        layout.addLayout(btn_layout)
        self.setLayout(layout)

        # curated reference library; maps profile id -> profile for "from Library" controls
        self.reference_library = SpectralReferenceLibrary()
        self.reference_library.ensure_honeychrome_rows_populated()
        self.spectral_library_search_results = {}

        # Build combobox widgets after layout setup
        self.refresh_comboboxes()
        # Hide cleaning columns by default
        self._set_cleaning_columns_visible(False)
        self.thread = None
        self.spectral_auto_generator = None
        self.profile_updater = ProfileUpdater(self.controller, self.bus)
        # Populate bulk-negative combo now that all widgets exist
        self._refresh_bulk_negative_combo()

    def _set_cleaning_columns_visible(self, visible: bool):
        """Show or hide the cleaning-only table columns."""
        for col_name in ("use_cleaned",):
            col_idx = COLUMNS.index(col_name)
            header = self.view.horizontalHeader()
            if visible:
                header.showSection(col_idx)
            else:
                header.hideSection(col_idx)

    def _on_activate_cleaning_toggled(self, checked: bool):
        self.cleaning_help_widget.setVisible(checked)
        if checked:
            # Auto-expand help text when cleaning section is first shown
            self.cleaning_help_widget.help_label.setVisible(True)
            self.cleaning_help_widget.help_button.setText("Hide Help")
        self._set_cleaning_columns_visible(checked)
        self.auto_clean_checkbox.setEnabled(checked)
        QSettings("honeychrome", "app_configuration").setValue("show_autospectral_cleaning", checked)
        if self.bus:
            self.bus.cleaningActivated.emit(checked)

    def _on_auto_clean_toggled(self, checked: bool):
        self.controller.experiment.settings['auto_clean_controls'] = checked
        if self.bus:
            self.bus.autoSaveRequested.emit()

    def _save_cleaning_help_state(self):
        # Called after toggle_help has already flipped the label, so isVisible()
        # reflects the new state at the time this fires.
        QSettings("honeychrome", "app_configuration").setValue(
            "cleaning_help_expanded",
            self.cleaning_help_widget.help_label.isVisible()
        )
    
    def update_fluorescence_channels_pnn(self):
        event_channels_pnn = self.controller.experiment.settings['raw']['event_channels_pnn']
        fluorescence_channel_ids = self.controller.filtered_raw_fluorescence_channel_ids
        self.fluorescence_channels_pnn.clear()
        self.fluorescence_channels_pnn.extend([event_channels_pnn[i] for i in fluorescence_channel_ids])

    def set_negative_type(self):
        # Cancel any pending per-control update — the full refresh below supersedes it
        self._update_timer.stop()
        if self.negatives_combo.currentText() == 'Using unstained negative':
            self.controller.experiment.process['negative_type'] = 'unstained'
            self.negatives_combo.setToolTip('Negative set to "Neg Unstained" gate on Unstained sample')
            default_unstained = default_cell_unstained(self.samples, self.controller.experiment.process)

            for control in self.model._data:
                if control.get('control_type') == 'Single Stained Spectral Control':
                    if not control.get('universal_negative_name'):
                        if control.get('particle_type') == 'Cells' and default_unstained:
                            control['universal_negative_name'] = default_unstained
                        elif control.get('particle_type') == 'Beads':
                            control['universal_negative_name'] = self._default_negative(control)
                        else:
                            control['universal_negative_name'] = INTERNAL_NEGATIVE_SENTINEL
        else:
            self.controller.experiment.process['negative_type'] = 'internal'
            self.negatives_combo.setCurrentText('Using internal negatives')
            self.negatives_combo.setToolTip('Negative set to bottom percentile of each control sample')
        logger.info(f'SpectralModelEditor: set negative type to {self.controller.experiment.process["negative_type"]}')
        self._update_universal_negative_column_visibility()
        self.refresh_comboboxes()  # rebuilds all comboboxes, making layoutChanged redundant

        # Changing the negative type invalidates all existing profiles. Clear them
        # so that when the user presses Recalculate, the skip-if-valid logic in
        # _on_force_recalc cannot retain stale profiles computed with the old
        # negative type. Do not trigger recalculation automatically — the user
        # must press Recalculate to recompute with the new setting.
        self.profile_updater.profiles.clear()
        if self.bus:
            self.bus.statusMessage.emit(
                'Negative type changed — press Recalculate to update spectral profiles.'
            )

    def set_fluorescence_channel_filter(self):
        if self.model.rowCount():
            reply = QMessageBox.question(self,
                                         f"Change to {self.fluorescence_channel_filter_combo.currentText()}",
                                         f"This will clear the spectral model. Are you sure you wish to continue?",
                                         QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                self.model.delete_rows_by_indices(list(range(len(self.model._data))))
            else:
                self.update_combos()
                return

        if self.fluorescence_channel_filter_combo.currentText() == 'Using all fluorescence channels':
            self.controller.experiment.process['fluorescence_channel_filter'] = 'all_fluorescence'
            self.fluorescence_channel_filter_combo.setToolTip('Including both area and height channels in spectral model')
        else:
            self.controller.experiment.process['fluorescence_channel_filter'] = 'area_only'
            self.fluorescence_channel_filter_combo.setToolTip('Ignoring height channels in spectral model')
        logger.info(f'SpectralModelEditor: set fluorescence channel filter to {self.controller.experiment.process['fluorescence_channel_filter']}')

        # Refresh filtered channel state so -H/-W channels become
        # addable/removable immediately, matching auto_conventional().
        self.controller.filter_raw_fluorescence_channels()
        self.update_fluorescence_channels_pnn()

        if self.bus:
            self.bus.spectralModelUpdated.emit()
            self.bus.showSelectedProfiles.emit(None)

    def update_combos(self):
        # Block signals so that programmatic sync does not fire set_negative_type
        # or set_fluorescence_channel_filter, which would clear profiles and
        # trigger unnecessary recalculation.
        self.negatives_combo.blockSignals(True)
        self.fluorescence_channel_filter_combo.blockSignals(True)
        self.unmixing_method_combo.blockSignals(True)
        try:
            if self.controller.experiment.process['negative_type'] == 'unstained':
                self.negatives_combo.setCurrentText('Using unstained negative')
                self.negatives_combo.setToolTip('Negative set to "Neg Unstained" gate on Unstained sample')
            elif self.controller.experiment.process['negative_type'] == 'internal':
                self.negatives_combo.setCurrentText('Using internal negatives')
                self.negatives_combo.setToolTip('Negative set to bottom percentile of each control sample')

            if self.controller.experiment.process['fluorescence_channel_filter'] == 'area_only':
                self.fluorescence_channel_filter_combo.setCurrentText('Using area channels only')
                self.fluorescence_channel_filter_combo.setToolTip('Ignoring height channels in spectral model')
            elif self.controller.experiment.process['fluorescence_channel_filter'] == 'all_fluorescence':
                self.fluorescence_channel_filter_combo.setCurrentText('Using all fluorescence channels')
                self.fluorescence_channel_filter_combo.setToolTip('Including both area and height channels in spectral model')

            _REVERSE_METHOD_MAP = {'OLS': 'OLS', 'WLS': 'WLS'}
            saved_method = self.controller.experiment.settings.get('unmixing_method', 'OLS')
            self.unmixing_method_combo.setCurrentText(_REVERSE_METHOD_MAP.get(saved_method, 'OLS'))

            self._update_universal_negative_column_visibility()
        finally:
            self.negatives_combo.blockSignals(False)
            self.fluorescence_channel_filter_combo.blockSignals(False)
            self.unmixing_method_combo.blockSignals(False)

    def _update_universal_negative_column_visibility(self):
        using_unstained = self.controller.experiment.process.get('negative_type') == 'unstained'
        header = self.view.horizontalHeader()
        # Unstained Negative column — visible only when using unstained negatives
        col_unstained = COLUMNS.index("universal_negative_name")
        if using_unstained:
            header.showSection(col_unstained)
        else:
            header.hideSection(col_unstained)
        # Negative Gate column — visible only when using internal negatives
        col_neg = COLUMNS.index("neg_gate_label")
        if using_unstained:
            header.hideSection(col_neg)
        else:
            header.showSection(col_neg)
        # Bulk-negative row follows the same visibility as the column
        if hasattr(self, '_bulk_neg_widget'):
            self._bulk_neg_widget.setVisible(using_unstained)
            if using_unstained:
                self._refresh_bulk_negative_combo()

    def _refresh_bulk_negative_combo(self):
        """Populate bulk_negative_combo with options appropriate for the selected particle type."""
        particle_type = self.bulk_particle_type_combo.currentText()  # "Cells" or "Beads"
        all_samples = self.samples.get('all_samples', {})
        manually_tagged = set(self.samples.get('unstained_samples', []))

        options = []
        for p, tube_name in all_samples.items():
            is_unstained = p in manually_tagged or is_unstained_name(tube_name, p)
            if not is_unstained:
                continue
            is_bead = is_bead_sample(self.samples, p, tube_name)
            if particle_type == 'Beads' and not is_bead:
                continue
            if particle_type == 'Cells' and is_bead:
                continue
            options.append(tube_name)

        prev = self.bulk_negative_combo.currentText()
        self.bulk_negative_combo.blockSignals(True)
        self.bulk_negative_combo.clear()
        self.bulk_negative_combo.addItem(INTERNAL_NEGATIVE_SENTINEL)
        if particle_type == 'Cells' and options:
            # the unstained auto-generate chose, or before it has run, the default
            # (the controls' own unstained when the single-stain controls hold one)
            used = default_cell_unstained(self.samples, self.controller.experiment.process)
            self.bulk_negative_combo.addItem(f'Auto: {used}' if used in options else 'Auto (best match)',
                                             AUTO_CELL_NEGATIVE)
        self.bulk_negative_combo.addItems(options)
        # Cells: show the user's pick, else Auto.
        # Beads: restore the previous selection if still available.
        # Otherwise default to the first available unstained sample instead
        # of Internal Negative.
        if particle_type == 'Cells':
            shown = self._chosen_cell_negative
            idx = self.bulk_negative_combo.findText(shown) if shown else -1
            if idx < 0:
                idx = self.bulk_negative_combo.findData(AUTO_CELL_NEGATIVE)
        else:
            idx = self.bulk_negative_combo.findText(prev) if prev and prev != INTERNAL_NEGATIVE_SENTINEL else -1
        if idx >= 0:
            self.bulk_negative_combo.setCurrentIndex(idx)
        elif options:
            self.bulk_negative_combo.setCurrentIndex(1)   # first unstained entry
        # else: leave at 0 (sentinel) — no unstained samples available
        self.bulk_negative_combo.blockSignals(False)

    def _on_bulk_negative_chosen(self):
        """Remember a cell unstained the user picked, as auto-generate's preference;
        the Auto entry clears it."""
        if self.bulk_particle_type_combo.currentText() == 'Cells':
            auto = self.bulk_negative_combo.currentData() == AUTO_CELL_NEGATIVE
            self._chosen_cell_negative = None if auto else self.bulk_negative_combo.currentText()

    def _has_unstained_cell_sample(self) -> bool:
        """True if at least one loaded sample is tagged/named "unstained"
        and is not a bead sample.

        Clean Controls needs a genuine unstained CELL control as the
        negative reference for cosine-similarity selection and kNN
        scatter-matched AF subtraction. Without one, cell controls would
        otherwise fall back to the internal-negative approximation
        (top-bright minus bottom-dim within the same tube), which is not
        an adequate substitute.
        """
        all_samples = self.samples.get('all_samples', {})
        manually_tagged = set(self.samples.get('unstained_samples', []))
        for path, name in all_samples.items():
            is_unstained = path in manually_tagged or is_unstained_name(name, path)
            if not is_unstained:
                continue
            if is_bead_sample(self.samples, path, name):
                continue
            return True
        return False

    def _update_clean_controls_enabled(self):
        """Enable/disable Clean Controls based on unstained-cell-sample
        availability. Deliberately surfaced via button state + tooltip,
        never a popup: SpectralCleaner already emits bus.warningMessage
        (-> QMessageBox.warning) per failing control from its background
        thread, and multiple modal dialogs from that thread have previously
        caused native heap-corruption crashes on macOS/PySide6.
        """
        has_unstained_cell = self._has_unstained_cell_sample()
        self.clean_controls_btn.setEnabled(has_unstained_cell)
        if has_unstained_cell:
            self.clean_controls_btn.setToolTip(
                'Run the cleaning pipeline for all cell controls that have an Unstained Negative assigned:\n'
                '  • Saturation exclusion\n'
                '  • Cosine-similarity event selection (least AF-like events)\n'
                '  • kNN scatter-matched AF subtraction\n'
                'Once complete, each control will have a "Use Cleaned" checkbox.\n'
                'Cleaned controls use the kNN-subtracted spectrum directly.'
            )
        else:
            self.clean_controls_btn.setToolTip(
                'Disabled: no unstained cell sample found in this experiment.\n'
                'Clean Controls needs a genuine unstained cell control as the\n'
                'negative reference. Tag a sample as unstained (or include\n'
                '"unstained" in its tube name) to enable this.'
            )
    
    def _on_bulk_apply_negative(self):
        """Set universal_negative_name for all controls matching the selected particle type."""
        particle_type = self.bulk_particle_type_combo.currentText()
        new_negative = self.bulk_negative_combo.currentText()
        if self.bulk_negative_combo.currentData() == AUTO_CELL_NEGATIVE:
            new_negative = default_cell_unstained(self.samples, self.controller.experiment.process)
        if not new_negative:
            return

        changed = False
        for row, control in enumerate(self.model._data):
            if control.get('particle_type') != particle_type:
                continue
            if control.get('control_type') != 'Single Stained Spectral Control':
                continue
            control['universal_negative_name'] = new_negative
            changed = True

        if changed:
            # Rebuild per-row comboboxes so they reflect the new value
            self.refresh_comboboxes()
            # Clear cached profiles — they are now stale
            self.profile_updater.profiles.clear()
            if self.bus:
                self.bus.statusMessage.emit(
                    f'Unstained negative set to "{new_negative}" for all {particle_type} controls'
                    ' — press Recalculate to update spectral profiles.'
                )

    def _emit_spectral_model_updated_when_mode_switch_done(self):
        # Guards against emitting while controller.set_mode is mid-flight on its
        # own worker thread (e.g. a tab switch), which previously raced with
        # refresh_spectral_process and corrupted shared state / crashed.
        if getattr(self.controller, 'mode_switch_in_progress', False):
            QTimer.singleShot(50, self._emit_spectral_model_updated_when_mode_switch_done)
        else:
            self.bus.spectralModelUpdated.emit()

    def refresh_comboboxes(self):
        if getattr(self, '_refreshing_comboboxes', False):
            return
        self._refreshing_comboboxes = True
        self.spectral_library_search_results = {}  # rebuilt row by row below
        try:
            for row in range(self.model.rowCount()):
                self._add_comboboxes_to_row(row)
            if self.model.rowCount():
                uc_col = COLUMNS.index('use_cleaned')
                self.model.dataChanged.emit(self.model.index(0, uc_col),
                                            self.model.index(self.model.rowCount() - 1, uc_col),
                                            [Qt.CheckStateRole])
        finally:
            self._refreshing_comboboxes = False
        self._update_clean_controls_enabled()

    def _add_or_replace_combobox_if_enabled(self, idx, should_have_combobox, items,
                                         searchable=False, row=None, item_paths=None):
        proxy_index = self.proxy.mapFromSource(idx)

        # remove existing index widget (if any)
        old_widget = self.view.indexWidget(proxy_index)
        if old_widget is not None:
            self.view.setIndexWidget(proxy_index, None)  # unparents and hides immediately
            old_widget.hide()
            old_widget.setParent(None)                   # synchronous destruction path

        # now safely create and add a new combobox (if needed)
        if should_have_combobox:
            cb = QComboBox()
            cb.installEventFilter(WheelBlocker(cb))
            if item_paths is None:
                cb.addItems(items)
            else:
                # sample combo: each item carries its sample's path, so tubes
                # sharing a name are told apart
                for text, path in zip(items, item_paths):
                    cb.addItem(text, path)

            if searchable:
                from PySide6.QtWidgets import QCompleter
                cb.setEditable(True)
                cb.setInsertPolicy(QComboBox.NoInsert)
                completer = QCompleter(items, cb)
                completer.setFilterMode(Qt.MatchContains)
                completer.setCaseSensitivity(Qt.CaseInsensitive)
                cb.setCompleter(completer)

            # Click-only focus, set after setEditable (which can reset the policy):
            # a cell that takes focus also selects its row, so the scroll wheel
            # must never focus one.
            cb.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            self.view.setIndexWidget(proxy_index, cb)

            if item_paths is not None and row is not None:
                current_path = control_tube_path(self.samples, self.model._data[row])
                i = cb.findData(current_path) if current_path is not None else -1
            else:
                i = cb.findText(str(self.model.data(idx, Qt.EditRole)))
            if i >= 0:
                cb.setCurrentIndex(i)

            if searchable and row is not None:
                def _on_gate_channel_changed(val, i=idx, r=row):
                    self.model.setData(i, val)
                    if val:
                        self.model._data[r]['gate_channel_locked'] = True
                    else:
                        self.model._data[r].pop('gate_channel_locked', None)
                cb.currentTextChanged.connect(_on_gate_channel_changed)
            elif item_paths is not None and row is not None:
                def _on_sample_chosen(position, i=idx, r=row, box=cb):
                    path = box.itemData(position)
                    if not path:
                        self.model._data[r]['sample_path'] = ''
                        self.model.setData(i, '')
                        return
                    self.model._data[r]['sample_path'] = str(self.controller.experiment_dir / path)
                    self.model.setData(i, self.samples['all_samples'][path])
                cb.currentIndexChanged.connect(_on_sample_chosen)
            else:
                cb.currentTextChanged.connect(lambda val, i=idx: self.model.setData(i, val))


    def _reference_library_matches(self, label):
        """Reference library profiles matching this label for the current
        instrument and channel configuration."""
        label = (label or '').strip()
        if not label:
            return []
        raw = self.controller.experiment.settings['raw']
        config_key = compute_config_key(raw.get('cytometer_db_col') or '', list(self.fluorescence_channels_pnn))
        try:
            return self.reference_library.find_matches(label, config_key)
        except Exception as exc:
            logger.warning(f'SpectralControlsEditor: reference library lookup failed: {exc}')
            return []

    def _select_default_library_profile(self, control):
        """Give a "from Library" control a valid Reference Library profile and
        take its major channel from that profile.

        Switching a control to this type leaves the earlier sample name behind,
        which names no library profile. If the current choice is not among the
        matches for this label, select the first match (the profile marked as
        the reference, else the most recently updated) so a profile is
        available immediately. The major channel is the profile's own, so the
        control keeps its place in the table, which is ordered by major
        channel. With no match the sample name and major channel are cleared."""
        matches = self._reference_library_matches(control.get('label'))
        self.spectral_library_search_results.update({p.id: p.profile for p in matches})
        selected_id = profile_id_from_description(control.get('sample_name'))
        chosen = next((p for p in matches if p.id == selected_id), matches[0] if matches else None)
        if chosen is None:
            control['sample_name'] = ''
            control['gate_channel'] = ''
            return
        control['sample_name'] = describe_profile(chosen)
        control['gate_channel'] = chosen.gate_channel or max(chosen.profile, key=chosen.profile.get)

    def _add_comboboxes_to_row(self, row):
        current_control_list = []
        control_paths = None
        unused_raw_channels = []
        if self.model._data[row]['control_type'] == 'Single Stained Spectral Control':
            enable_particle_types_cb = True
            enable_gate_channel_cb = True # user may override the auto-detected major channel
            if self.model._data[row]['particle_type'] in ('Cells', 'Beads'):
                # a name shared by several samples is shown with its folder
                name_counts = Counter(self.samples['all_samples'].values())
                control_paths = list(self.samples['single_stain_controls'])
                current_control_list = [
                    self.samples['all_samples'][sample_path] if name_counts[self.samples['all_samples'][sample_path]] == 1
                    else f"{self.samples['all_samples'][sample_path]} ({Path(sample_path).parent.as_posix()})"
                    for sample_path in control_paths]
                enable_sample_name_cb = True
                enable_gate_label_cb = True
            else:
                enable_sample_name_cb = False
                enable_gate_label_cb = False

        elif self.model._data[row]['control_type'] == 'Channel Assignment':
            enable_particle_types_cb = False
            enable_gate_channel_cb = True
            enable_sample_name_cb = False
            enable_gate_label_cb = False
            unused_raw_channels = self.model.unused_raw_channels(self.model._data[row]['gate_channel'])

        elif self.model._data[row]['control_type'] == 'Single Stained Spectral Control from Library':
            enable_particle_types_cb = False
            enable_gate_channel_cb = False
            enable_gate_label_cb = False
            matches = self._reference_library_matches(self.model._data[row]['label'])
            # profile id -> profile, merged across rows for the profile generator
            self.spectral_library_search_results.update({p.id: p.profile for p in matches})
            current_control_list = [describe_profile(p) for p in matches]
            enable_sample_name_cb = bool(matches)

        else:
            enable_particle_types_cb = False
            enable_gate_channel_cb = False
            enable_sample_name_cb = False
            enable_gate_label_cb = False

        # Build list of available FCS file names for the universal negative combobox.
        # The sentinel option lets users explicitly opt back into the internal negative
        # for a specific control even when the global toggle is "Using unstained negative".
        all_samples = self.samples.get('all_samples', {})
        manually_tagged = set(self.samples.get('unstained_samples', []))
        particle_type = self.model._data[row].get('particle_type', '')

        # Restrict to samples from locations that are unstained (manually tagged
        # or regex-matched) and match the particle type of this control.
        unstained_options = []
        for p, tube_name in all_samples.items():
            is_unstained = p in manually_tagged or is_unstained_name(tube_name, p)
            if not is_unstained:
                continue
            is_bead = is_bead_sample(self.samples, p, tube_name)
            if particle_type == 'Beads' and not is_bead:
                continue
            if particle_type == 'Cells' and is_bead:
                continue
            unstained_options.append(tube_name)

        universal_negative_options = [INTERNAL_NEGATIVE_SENTINEL] + unstained_options
        is_cell_single_stain = (
            self.model._data[row]['control_type'] == 'Single Stained Spectral Control'
            and self.model._data[row]['particle_type'] == 'Cells'
        )
        is_bead_single_stain = (
            self.model._data[row]['control_type'] == 'Single Stained Spectral Control'
            and self.model._data[row]['particle_type'] == 'Beads'
        )
        enable_universal_negative_cb = is_cell_single_stain or is_bead_single_stain

        using_internal = self.controller.experiment.process.get('negative_type') == 'internal'
        enable_neg_gate_label_cb = enable_gate_label_cb and using_internal

        for col_name in ["control_type", "particle_type", "gate_channel", "sample_name", "gate_label", "neg_gate_label", "universal_negative_name"]:
            idx = self.model.index(row, COLUMNS.index(col_name))
            if col_name == "control_type":
                self._add_or_replace_combobox_if_enabled(idx, True, [""] + CONTROL_TYPES)
            elif col_name == "particle_type":
                self._add_or_replace_combobox_if_enabled(idx, enable_particle_types_cb, [""] + PARTICLE_TYPES)
            elif col_name == "gate_channel":
                self.update_fluorescence_channels_pnn()
                is_ssc = self.model._data[row].get('control_type') == 'Single Stained Spectral Control'
                if is_ssc:
                    channel_items = [""] + self.fluorescence_channels_pnn
                else:
                    channel_items = [""] + unused_raw_channels
                self._add_or_replace_combobox_if_enabled(
                    idx, enable_gate_channel_cb, channel_items,
                    searchable=is_ssc, row=row
                )
            elif col_name == "sample_name":
                self._add_or_replace_combobox_if_enabled(
                    idx, enable_sample_name_cb, [""] + current_control_list, row=row,
                    item_paths=None if control_paths is None else [None] + control_paths)
            elif col_name == "gate_label":
                self._add_or_replace_combobox_if_enabled(idx, enable_gate_label_cb, [""] + raw_gates_list(self.raw_gating))
            elif col_name == "neg_gate_label":
                self._add_or_replace_combobox_if_enabled(idx, enable_neg_gate_label_cb, [""] + raw_gates_list(self.raw_gating))
            elif col_name == "universal_negative_name":
                self._add_or_replace_combobox_if_enabled(idx, enable_universal_negative_cb, universal_negative_options)

                

    def add_row(self):
        pos = self.model.rowCount()
        self.model.insertRow(pos)
        self.refresh_comboboxes()
        self.view.scrollToBottom()
        self.view.resizeToFit()

        # focus and start editing the new label cell
        label_index = self.proxy.mapFromSource(self.model.index(pos, COLUMNS.index("label")))
        self.view.setCurrentIndex(label_index)
        self.view.edit(label_index)

        # self._on_spectral_control_added()

    def import_markers(self):
        """Fill the antigen column from a spreadsheet of fluorophores and markers,
        after the user has reviewed the matches."""
        if self._update_timer.isActive():   # finish an edit still waiting, such as a renamed label
            self._update_timer.stop()
            self._do_update_control()
        current = {control['label']: control.get('antigen') or '' for control in self.model._data
                   if control.get('label')}
        if not current:
            QMessageBox.information(self, 'Import Markers',
                                    'There are no controls to give a marker to yet. Use "Auto generate spectral '
                                    'controls" or "Add Control" first, then import the markers.')
            return
        path, _ = QFileDialog.getOpenFileName(self, 'Import Markers', str(self.controller.experiment_dir or ''),
                                              'Spreadsheets (*.csv *.tsv *.txt *.xlsx *.xlsm)')
        if not path:
            return
        markers = import_markers(self, path, current)
        if not markers:
            return
        column = COLUMNS.index('antigen')
        for control in self.model._data:
            if control.get('label') in markers:
                control['antigen'] = markers[control['label']]
        self.model.dataChanged.emit(self.model.index(0, column), self.model.index(self.model.rowCount() - 1, column),
                                    [Qt.DisplayRole, Qt.EditRole])
        self._refresh_marker_labels()
        self._show_selected_profiles()
        self.bus.statusMessage.emit(f'Filled in the markers of {len(markers)} controls from {Path(path).name}.')

    def _refresh_marker_labels(self):
        """Show changed antigens on the plots and save them. Channel names, gates,
        transforms and unmixed data do not depend on the antigen, so the shared
        label map is updated in place."""
        pnn_labels = self.controller.data_for_cytometry_plots_unmixed.get('pnn_labels')
        if pnn_labels:
            pnn_labels.update(build_display_label_map(
                list(pnn_labels), self.controller.experiment.process.get('spectral_model')))
            self.bus.channelLabelsChanged.emit()
        self.bus.autoSaveRequested.emit()

    def delete_selected_rows(self):
        sel = self.view.selectionModel().selectedRows()
        if not sel:
            QMessageBox.information(self, "No selection", "No rows selected to delete.")
            return
        indices = sorted([self.proxy.mapToSource(s).row() for s in sel])
        reply = QMessageBox.question(self, "Confirm delete", f"Are you sure you want to delete {len(indices)} row(s)?", QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.model.delete_rows_by_indices(indices)
            self.refresh_comboboxes()
            self.bus.spectralModelUpdated.emit() #spectral model already scrubbed at this point - this will clear unmixing matrix
            self.bus.showSelectedProfiles.emit(None)

    def _take_job(self, label: str) -> bool:
        """Hold the job gate for *label*, or keep holding it under *label* within a chain."""
        if self._job_token is not None and self._job_token.held:
            self._job_token.hand_over(label)
            return True
        self._job_token = acquire_job(self.controller, label)
        return self._job_token is not None

    def _release_job(self):
        token, self._job_token = self._job_token, None
        if token is not None:
            token.release()

    def auto_generate(self):
        if not self._take_job('Auto generate spectral controls'):
            return
        # labels and antigens to restore on the regenerated controls
        previous_controls = [
            {key: control.get(key) for key in ('label', 'antigen', 'sample_path', 'sample_name')}
            for control in self.model._data
        ]

        # if spectral model already exists, ask if user wants it cleared
        if self.model.rowCount():
            reply = QMessageBox.question(self, "Auto generate spectral model", f"This will overwrite the spectral model. Are you sure you wish to continue?", QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                self.model.delete_rows_by_indices(list(range(len(self.model._data))))
            else:
                self._release_job()
                return

        # then if the user has samples but no single stain controls, ask if channel assignment is desired
        if not self.controller.experiment.samples['single_stain_controls']:
            if self.controller.experiment.samples['all_samples']:
                reply = QMessageBox.question(self, "Do conventional cytometry?",
                                             "You have no spectral controls defined."
                                             "\nDo you wish to assign fluorophore names "
                                             "\nto all your raw FCS channels?"
                                             "\nYou can then edit the names.",
                                             QMessageBox.Yes | QMessageBox.No)
                if reply == QMessageBox.Yes:
                    self.auto_conventional()
                self._release_job()
                return

            # then if the user has no samples at all, just warn
            elif not self.controller.experiment.samples['all_samples'] and not self.controller.experiment.samples['single_stain_controls']:
                self.bus.warningMessage.emit('Can\'t autogenerate: your list of single stain controls is empty.'
                                             '\n\nPlease add your single stain controls or set the correct folder for '
                                             'single stain controls in experiment configuration. '
                                             '\n\nAlternatively, you can add controls from the spectral library (if previously added) '
                                             'or assign channels (for conventional cytometry).')
                self._release_job()
                return

        # continue into Clean Controls, with one spectral process refresh at the end
        auto_clean = self.activate_cleaning_checkbox.isChecked() and self.auto_clean_checkbox.isChecked()
        if auto_clean and not self._has_unstained_cell_sample():
            auto_clean = False
            if self.bus:
                self.bus.statusMessage.emit('Automatic cleaning skipped: no unstained cell sample found.')

        # particle types come from the bead list: check samples not yet checked
        if self.controller.experiment.check_bead_samples():
            self.bus.sampleTreeUpdated.emit()

        # if user gets through all above, run spectral auto generator
        self.setEnabled(False)
        self.thread = QThread(QApplication.instance())  # survives a main window rebuild mid-run
        # Read bulk_negative_combo directly
        if self.bulk_particle_type_combo.currentText() != 'Cells':
            self.bulk_particle_type_combo.setCurrentText('Cells')
        preferred = self._chosen_cell_negative
        if (not preferred or preferred == INTERNAL_NEGATIVE_SENTINEL
                or self.bulk_negative_combo.findText(preferred) < 0):
            preferred = None
        self.spectral_auto_generator = SpectralAutoGenerator(self.bus, self.controller,
                                                             preferred_unstained=preferred,
                                                             previous_controls=previous_controls,
                                                             defer_model_update=auto_clean)

        # Profile QC warnings raised by the recalculation are held and shown in one
        # dialog once the run has finished and the plots have been rebuilt.
        self.controller.warning_collector = []
        self._autogenerate_state = None if auto_clean else {'finished': False, 'refreshed': False}
        self.spectral_auto_generator.moveToThread(self.thread)
        self.bus.spectralControlAdded.connect(self._on_spectral_control_added_by_autogenerator)
        self.thread.started.connect(self.spectral_auto_generator.run)
        self.thread.finished.connect(QApplication.restoreOverrideCursor)
        self.thread.finished.connect(self.thread.deleteLater)
        self.spectral_auto_generator.generationFinished.connect(self.thread.quit)
        if auto_clean:
            self.thread.finished.connect(self._clean_after_autogenerate)
        else:
            self.bus.spectralModelUpdated.connect(self.thread.quit)
            self.thread.finished.connect(self.refresh_table_and_enable)
            self.thread.finished.connect(self._on_autogenerate_finished)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.thread.start()

    @Slot()
    def _clean_after_autogenerate(self):
        """Auto generation has ended without refreshing the spectral process: clean
        the new controls. The recalculation after cleaning emits spectralModelUpdated
        and shows the warnings of both steps in one dialog."""
        self._autoclean_warnings = list(self.controller.warning_collector or [])
        self._on_clean_controls()

    @Slot()
    def _on_autogenerate_finished(self):
        """The auto-generation thread has ended. The warnings are shown once the
        spectral process refresh has also completed, with a fallback in case it never does."""
        if self._autogenerate_state is None:
            return
        self._autogenerate_state['finished'] = True
        self._show_autogenerate_warnings_when_ready()
        QTimer.singleShot(5000, self._release_autogenerate_warnings)

    @Slot()
    def _on_autogenerate_refreshed(self):
        """The spectral process refresh has completed and has already added its warnings."""
        if self._autogenerate_state is None:
            return
        self._autogenerate_state['refreshed'] = True
        self._show_autogenerate_warnings_when_ready()

    def _show_autogenerate_warnings_when_ready(self):
        state = self._autogenerate_state
        if state is not None and state['finished'] and state['refreshed']:
            self._release_autogenerate_warnings()

    def _release_autogenerate_warnings(self):
        """Show the warnings collected during auto-generation in a single dialog.

        The refresh that completes the run is wrapped in with_busy_cursor, whose
        nested event loop is still running when the refresh signal arrives. A
        modal dialog opened inside that loop loses its modality when the loop
        exits, and can drop behind the main window, so the dialog waits until
        the busy cursor has been released (for at most about 10 s)."""
        state = self._autogenerate_state
        if state is None:
            return
        if QApplication.overrideCursor() is not None and state.get('deferrals', 0) < 100:
            state['deferrals'] = state.get('deferrals', 0) + 1
            QTimer.singleShot(100, self._release_autogenerate_warnings)
            return
        self._autogenerate_state = None
        self._release_job()
        messages = self.controller.warning_collector or []
        self.controller.warning_collector = None
        if messages and self.bus:
            self.bus.warningMessage.emit('\n\n'.join(messages))

    def auto_conventional(self):
        # first make sure all channels selected
        self.fluorescence_channel_filter_combo.blockSignals(True)
        self.controller.experiment.process['fluorescence_channel_filter'] = 'all_fluorescence'
        self.update_combos()
        self.controller.filter_raw_fluorescence_channels()
        self.profile_updater.refresh()
        self.update_fluorescence_channels_pnn()
        self.fluorescence_channel_filter_combo.blockSignals(False)

        # generate profiles
        spectral_model = self.controller.experiment.process['spectral_model']
        for n, channel in enumerate(self.fluorescence_channels_pnn):
            control = {'label': channel, 'control_type': 'Channel Assignment', 'particle_type': '', 'gate_channel': channel, 'sample_name': '', 'sample_path': '', 'gate_label': ''}
            spectral_model.append(control)
            self.profile_updater.generate(control, self.spectral_library_search_results)  # pass in search results in case control is from library

        # refresh and update
        self.refresh_table_and_enable() #comboboxes
        self.model.layoutChanged.emit() #table view
        self.bus.spectralModelUpdated.emit() #unmixing matrix etc

    def _on_spectral_control_added_by_autogenerator(self):
        self.model.layoutChanged.emit()
        # control = self.model._data[-1]['label']
        # if control:
        #     if control in self.controller.experiment.process['profiles']:
        #         self.bus.showSelectedProfiles.emit([control])

    def refresh_table_and_enable(self):
        # self.model.layoutChanged.emit() # consider refreshing at this point... but it may cause crash
        self.refresh_comboboxes()
        self._refresh_bulk_negative_combo()
        self.setEnabled(True)
        # show the selected controls' profiles (all of them when none is selected)
        QTimer.singleShot(300, self._show_selected_profiles)

    def _show_selected_profiles(self):
        selected_rows = set()
        for index in self.view.selectionModel().selectedRows():
            selected_rows.add(index.row())
        selected_rows = sorted(selected_rows)
        profile_list = [self.model._data[row]['label'] for row in selected_rows if self.model._data[row]['label']]
        self.bus.showSelectedProfiles.emit(profile_list)

    @Slot(int)
    def _on_update_control(self, index, col):
        self._pending_update_index = index
        self._pending_update_col = col # track cosmetic vs functional changes
        self._update_timer.start()  # restarts timer on each rapid edit

    def _do_update_control(self):
        index = self._pending_update_index
        col = self._pending_update_col
        changed_col = COLUMNS[col]
        if index is None:
            return
        current_labels = {c['label'] for c in self.model._data}
        rename_pending = any(k not in current_labels for k in self.profile_updater.profiles)
        if changed_col == 'antigen' and not rename_pending:
            # A label rename still waiting in the edit timer takes the full path below.
            self._refresh_marker_labels()
            self.bus.showSelectedProfiles.emit([self.model._data[index]['label']])
            return
        if changed_col in ('label', 'antigen'):
            control = self.model._data[index]

            if changed_col in ('label', 'antigen'):
                control = self.model._data[index]

                if changed_col == 'label':
                    attempted_label = control['label']
                    # Check for duplicate labels before mutating anything.
                    all_labels = [c['label'] for c in self.model._data if c['label']]
                    if len(all_labels) != len(set(all_labels)):
                        # Revert by restoring the old label from the profiles dict —
                        # the profiles key for this row hasn't been renamed yet so it
                        # still holds the pre-edit value.
                        old_label = next(
                            (k for k in self.profile_updater.profiles
                            if k not in [c['label'] for c in self.model._data]),
                            None
                        )
                        if old_label is not None:
                            control['label'] = old_label
                        self.model.dataChanged.emit(
                            self.model.index(index, col),
                            self.model.index(index, col),
                            [Qt.DisplayRole, Qt.EditRole]
                        )
                        self.bus.warningMessage.emit(
                            f'Label "{attempted_label}" is already in use. '
                            f'Each control must have a unique label.'
                        )
                        return
            
            # Rename the profiles dict key to match the new label. Include any labels where either label or antigen has been changed
            labels_from_profiles = self.profile_updater.profiles.keys()
            labels_from_spectral_model = [c['label'] for c in self.model._data]
            old_labels = [k for k in labels_from_profiles if k not in labels_from_spectral_model]
            new_labels = [c for c in labels_from_spectral_model if c not in labels_from_profiles]
            for old, new in zip(old_labels, new_labels):
                self.profile_updater.profiles[new] = self.profile_updater.profiles.pop(old)

            # append if label - antigen has been changed f'{antigen} {name}'.strip() if antigen else name
            if self.controller.data_for_cytometry_plots_unmixed.get('pnn_labels'):
                antigen_labels = [(f'{c.get("antigen") or ""} {c["label"]}'.strip() or c['label']) for c in self.model._data]
                full_labels_from_cytometry_plots = list(self.controller.data_for_cytometry_plots_unmixed['pnn_labels'].values())
                changed_antigen_label_indices_in_spectral_model = [n for n, k in enumerate(antigen_labels) if k not in full_labels_from_cytometry_plots]
                for n in changed_antigen_label_indices_in_spectral_model:
                    l = labels_from_spectral_model[n]
                    if l not in new_labels:
                        old_labels.append(l)
                        new_labels.append(l)

            if changed_col in ('label', 'antigen') and old_labels and new_labels:
                # A label rename leaves four downstream structures stale.
                # Propagate atomically without recalculating the unmixing matrix.
                for old, new in zip(old_labels, new_labels):
                    self._propagate_label_rename(old, new)
                # Rebuild ephemeral gating/transform objects from the updated experiment
                # state and refresh the UI. Does not touch the unmixing matrix,
                # spillover, fine-tuning, or AF cache.
                self.controller.initialise_ephemeral_data(scope=['unmixed'])
                if self.bus:
                    self.bus.spectralProcessRefreshed.emit()

            self.bus.showSelectedProfiles.emit([control['label']])
            logger.info(f'SpectralModelEditor: cosmetic edit on row {index}, col "{changed_col}" — skipping regeneration')
            return
        self.setEnabled(False)  # block further interaction during generate
        control = self.model._data[index]
        unused_raw_channels = self.model.unused_raw_channels(control['gate_channel'])
        if control['control_type'] == 'Channel Assignment' and not control['gate_channel'] and unused_raw_channels:
            control['gate_channel'] = unused_raw_channels[0]

        # If the user changed the major channel on an SSC, move the Pos/Neg gates
        # to the new channel before regenerating the profile.
        if (changed_col == 'gate_channel'
                and control.get('control_type') == 'Single Stained Spectral Control'
                and control.get('gate_channel')):
            # Guard against re-entry: only rebuild gates if the channel has
            # actually changed from what the current Pos/Neg gates are on.
            pos_gate_label = control.get('gate_label') or f'Pos {control["label"]}'
            existing_gate_paths = self.controller.raw_gating.find_matching_gate_paths(pos_gate_label)
            if existing_gate_paths:
                existing_gate = self.controller.raw_gating.get_gate(pos_gate_label)
                current_gate_channel = existing_gate.dimensions[0].id
            else:
                current_gate_channel = None
            if control['gate_channel'] != current_gate_channel:
                self._move_pos_neg_gates_to_channel(control)

        if changed_col == 'particle_type' and control.get('control_type') == SSC_CONTROL_TYPE:
            self._sync_particle_type(control)
        if changed_col == 'sample_name' and control.get('control_type') == SSC_CONTROL_TYPE:
            # A tube chosen here is kept: Clean Controls does not replace it
            # when it shows no clear stain (see the row's context menu).
            control['sample_locked'] = True
            self._sync_sample(control)
        reclean = (control.get('control_type') == SSC_CONTROL_TYPE
                   and changed_col in CLEANED_RESULT_KEYS
                   and self._invalidate_cleaned(control))

        sanitise_control_in_place(control)
        if control['control_type'] == 'Single Stained Spectral Control from Library':
            self._select_default_library_profile(control)
        self.profile_updater.flush()
        control_valid = self.profile_updater.generate(control, self.spectral_library_search_results)
        self.refresh_comboboxes()
        self.setEnabled(True)  # re-enable after generate completes
        if control_valid:
            self.bus.showSelectedProfiles.emit([control['label']])
            if changed_col == 'gate_channel':
                # Gates were moved to a new channel — update raw gating lookup
                # tables and histograms for just the affected gates, then emit
                # spectralModelUpdated once to recalculate the unmixing matrix.
                pos_gate_label = control.get('gate_label') or f'Pos {control["label"]}'
                self.bus.changedGatingHierarchy.emit('raw', pos_gate_label)
            if not reclean:
                self.bus.spectralModelUpdated.emit()
        logger.info(f'SpectralModelEditor: updated {"valid" if control_valid else "invalid"} control {control}')
        if reclean:
            self._on_clean_controls()  # ends with the recalculation and one spectralModelUpdated

    def _update_condition_number_label(self):
        cond = self.controller.experiment.process.get('condition_number')
        self.condition_number_label.setText('' if cond is None else f'Condition number: {cond:.1f}')

    def _has_cleaned(self, control: dict) -> bool:
        """Whether the control has a cleaned result made from its current sample,
        particle type, negative, major channel and files (Use Cleaned is offered
        only then)."""
        cleaned = self.controller.cleaned_events.get(control.get('label') or '')
        return (control.get('control_type') == SSC_CONTROL_TYPE and bool(cleaned)
                and cleaned_result_matches(control, cleaned, self.controller.experiment_dir))

    def _warning_flag(self, control: dict) -> str | None:
        """Tooltip for a control marked ⚠, else None: Clean Controls replaced it
        with the reference library profile it still uses, or its current
        cleaned result looks like an unstained sample (SpectralCleaner stain
        check) or shows no clear stain above its unstained (SpectralCleaner
        background check)."""
        if (control.get('fallback_warning') and control.get('control_type') == LIBRARY_CONTROL_TYPE
                and control.get('sample_name') == control.get('fallback_profile')):
            return control['fallback_warning']
        if not self._has_cleaned(control):
            return None
        label = control.get('label') or ''
        cleaned = self.controller.cleaned_events[label]
        unstained = unstained_check_summary(label, cleaned.get('unstained_check'))
        if unstained:
            return (unstained + '. If this sample is unstained, mark it as unstained: right-click it in '
                    'the Sample panel and choose "Mark as Unstained".')
        return background_check_summary(label, cleaned.get('background_check'))

    def _warning_colour(self, control: dict) -> QColor:
        """Text colour of a row marked ⚠: yellow when the control looks like an
        unstained sample, red otherwise."""
        cleaned = self.controller.cleaned_events.get(control.get('label') or '') or {}
        if ((cleaned.get('unstained_check') or {}).get('verdict') == 'unstained'
                and control.get('control_type') == SSC_CONTROL_TYPE):
            dark = QApplication.palette().color(QPalette.ColorRole.Base).value() < 128
            return UNSTAINED_TEXT_COLOUR[dark]
        return WARNING_TEXT_COLOUR

    def _invalidate_cleaned(self, control: dict) -> bool:
        """Drop the control's cleaned result once its sample, particle type,
        negative or major channel no longer match it. Returns whether to clean again now (Show
        AutoSpectral Cleaning and Automatically Clean ticked)."""
        label = control.get('label') or ''
        cleaned = self.controller.cleaned_events.get(label)
        if not cleaned or cleaned_result_matches(control, cleaned):
            return False
        del self.controller.cleaned_events[label]
        control['use_cleaned'] = None
        logger.info(f'SpectralModelEditor: cleaned result of "{label}" invalidated — sample, particle type, negative or major channel changed')
        if self.bus:
            self.bus.cleaningResultsReady.emit()
        return self.activate_cleaning_checkbox.isChecked() and self.auto_clean_checkbox.isChecked()

    def _sync_sample(self, control: dict) -> None:
        """Sample edited: the Particle Type follows the new sample's bead status,
        the negative is chosen for it (bead control: the matching unstained bead,
        else internal; cell control: kept if it is a cell unstained or internal,
        else the default cell unstained), the major channel is found again on it
        (unless locked) as auto-generate finds it, and the Pos/Neg gates are re-placed."""
        name_to_path = {name: path for path, name in self.samples['all_samples'].items()}
        path = control_tube_path(self.samples, control)
        if path is None:
            return
        particle_type = 'Beads' if is_bead_sample(self.samples, path) else 'Cells'
        control['particle_type'] = particle_type
        neg_name = control.get('universal_negative_name') or ''
        neg_path = name_to_path.get(neg_name)
        keep_negative = particle_type == 'Cells' and (
            neg_name in ('', INTERNAL_NEGATIVE_SENTINEL)
            or (neg_path is not None and not is_bead_sample(self.samples, neg_path, neg_name)))
        if not keep_negative:
            control['universal_negative_name'] = self._default_negative(control)
        if not control.get('gate_channel_locked'):
            self._find_major_channel(control, path, name_to_path.get(control.get('universal_negative_name') or ''))
        if control.get('gate_channel'):
            self._move_pos_neg_gates_to_channel(control)

    def _find_major_channel(self, control: dict, path: str, neg_path: str | None) -> None:
        """Set gate_channel to the empirical peak of the control sample's base-gated
        events after removing the AF direction, the AF reference being the negative
        tube's base-gated mean, or the dimmest quarter of the sample without one
        (as SpectralAutoGenerator.generate_spectral_control)."""
        import numpy as np
        from honeychrome.controller_components.functions import sample_from_fcs
        from honeychrome.controller_components.spectral_functions import get_raw_events
        from honeychrome.controller_components.spectral_cleaning import find_empirical_peak
        from honeychrome.controller_components.spread_model import raw_layout

        base_gate_label, _ = resolve_base_gate(self.controller.raw_gating, self.controller.experiment.process.get('base_gate_priority_order', []))
        gate_label = base_gate_label if base_gate_label != 'root' else None
        layout = raw_layout(self.controller)

        def _events(rel_path):
            sample = sample_from_fcs(str(self.controller.experiment_dir / rel_path))
            return get_raw_events(sample, layout['fl_ids'], gate_label=gate_label,
                                  gating_strategy=control_gating(self.controller),
                                  col_order=layout['col_order'], sample_key=rel_path)
        try:
            pos_events = _events(path)
            if len(pos_events) < 2:
                return
            neg_events = _events(neg_path) if neg_path and neg_path != path else None
            if neg_events is not None and len(neg_events) > 1:
                af_mean = neg_events.mean(axis=0)
            else:
                order = np.argsort(pos_events.max(axis=1))
                af_mean = pos_events[order[:max(2, len(pos_events) // 4)]].mean(axis=0)
            control['gate_channel'] = self.fluorescence_channels_pnn[find_empirical_peak(pos_events, af_mean)]
            logger.info(f'SpectralModelEditor: "{control.get("label")}" major channel on the new sample: {control["gate_channel"]}')
        except Exception as e:
            logger.warning(f'SpectralModelEditor: could not find the major channel of "{control.get("label")}" on the new sample: {e}')

    def _sync_particle_type(self, control: dict) -> None:
        """Particle Type edited: mark or unmark the control's sample as beads, and
        replace an unstained negative of the other particle type."""
        particle_type = control.get('particle_type')
        if particle_type not in ('Beads', 'Cells'):
            return
        name_to_path = {name: path for path, name in self.samples['all_samples'].items()}
        path = control_tube_path(self.samples, control)
        if path and set_bead_sample(self.samples, path, particle_type == 'Beads'):
            self.bus.sampleTreeUpdated.emit()

        neg_name = control.get('universal_negative_name') or ''
        if neg_name == INTERNAL_NEGATIVE_SENTINEL or (not neg_name and particle_type == 'Cells'):
            return  # internal, or blank (the global cell unstained)
        neg_path = name_to_path.get(neg_name)
        if neg_path is not None and is_bead_sample(self.samples, neg_path, neg_name) == (particle_type == 'Beads'):
            return
        control['universal_negative_name'] = self._default_negative(control)

    def _default_negative(self, control: dict) -> str:
        """Bead control: the unstained bead sample matching its scatter; cell control:
        the default cell unstained; else the internal negative."""
        if control.get('particle_type') == 'Cells':
            return default_cell_unstained(self.samples, self.controller.experiment.process) or INTERNAL_NEGATIVE_SENTINEL
        path = control_tube_path(self.samples, control)
        match = match_bead_unstained(self.samples, path) if path is not None else None
        return self.samples['all_samples'][match] if match else INTERNAL_NEGATIVE_SENTINEL

    @Slot(str)
    def _on_bead_sample_toggled(self, path: str) -> None:
        """Mark/Unmark as Beads in the sample tree: set the Particle Type of the
        single-stain controls made from that sample to match."""
        particle_type = 'Beads' if is_bead_sample(self.samples, path) else 'Cells'
        col = COLUMNS.index('particle_type')
        for row, control in enumerate(self.model._data):
            if (control.get('control_type') == SSC_CONTROL_TYPE
                    and control_tube_path(self.samples, control) == path
                    and control.get('particle_type') != particle_type):
                self.model.setData(self.model.index(row, col), particle_type)

    @with_busy_cursor
    def _move_pos_neg_gates_to_channel(self, control: dict) -> None:
        """
        Destroy the existing Pos/Neg gates for an SSC control and recreate them
        on the user-selected major channel, preserving gate labels so all downstream
        references (gate_label, neg_gate_label, plot child_gates) remain valid.
        """
        from flowkit import Dimension, gates
        import numpy as np
        from honeychrome.controller_components.functions import sample_from_fcs
        from honeychrome.controller_components.spectral_functions import get_raw_events
        from honeychrome.controller_components.spread_model import raw_layout
        import honeychrome.settings as settings

        label = control.get('label', '')
        channel_x = control.get('gate_channel', '')
        if not label or not channel_x:
            return

        pos_gate_label = control.get('gate_label') or f'Pos {label}'
        neg_gate_label = control.get('neg_gate_label') or f'Neg {label}'
        raw_gating = self.controller.raw_gating
        xform = self.controller.raw_gating.transformations.get(channel_x)
        if xform is None:
            logger.warning(f'_move_pos_neg_gates: no transform for "{channel_x}", aborting')
            return

        # Resolve base gate (same priority order as SpectralAutoGenerator)
        base_gate_label, base_path = resolve_base_gate(raw_gating, self.controller.experiment.process.get('base_gate_priority_order', []))

        # Derive gate bounds from the control sample on the new channel
        sample_rel_path = control_tube_path(self.controller.experiment.samples, control)
        try:
            if sample_rel_path is None:
                logger.warning(f'SpectralModelEditor: _move_pos_neg_gates: sample "{control.get("sample_name")}" not in experiment samples — using fallback bounds')
                raise ValueError("sample not found")  # caught by the existing except block

            sample_full_path = str(self.controller.experiment_dir / sample_rel_path)
            sample = sample_from_fcs(sample_full_path)
            fluor_ids = self.controller.filtered_raw_fluorescence_channel_ids
            event_channels_pnn = self.controller.experiment.settings['raw']['event_channels_pnn']
            ch_global_idx = event_channels_pnn.index(channel_x)
            fl_col = fluor_ids.index(ch_global_idx)

            gate_label_for_load = base_gate_label if base_gate_label != 'root' else None
            layout = raw_layout(self.controller)
            fl_events = get_raw_events(sample, layout['fl_ids'],
                                    gate_label=gate_label_for_load,
                                    gating_strategy=control_gating(self.controller),
                                    col_order=layout['col_order'],
                                    sample_key=sample_rel_path)
            ch_values = fl_events[:, fl_col]

            pos_pct = settings.spectral_positive_gate_percent_retrieved
            neg_pct = settings.spectral_negative_gate_percent_retrieved
            fl_top    = np.percentile(ch_values, [100 - pos_pct, 100])
            fl_bottom = np.percentile(ch_values, [0, neg_pct])
        except Exception as e:
            logger.warning(f'_move_pos_neg_gates: could not derive bounds for "{label}": {e} — using full-range fallback')
            transformation = self.controller.raw_transformations.get(channel_x)
            if transformation is None:
                return
            lo, hi = transformation.limits
            fl_top    = np.array([lo + 0.6 * (hi - lo), hi])
            fl_bottom = np.array([lo, lo + 0.25 * (hi - lo)])

        # Convert raw-space bounds to transformed space — mirrors the auto-generator exactly
        if xform is not None:
            pos_min = xform.apply(np.array([fl_top[0]]))[0]
            pos_max = xform.apply(np.array([fl_top[1]]))[0]
            neg_min = xform.apply(np.array([fl_bottom[0]]))[0]
            neg_max = xform.apply(np.array([fl_bottom[1]]))[0]
        else:
            pos_min, pos_max = float(fl_top[0]),    float(fl_top[1])
            neg_min, neg_max = float(fl_bottom[0]), float(fl_bottom[1])

        # Remove old gates and recreate on the new channel
        for gate_lbl in (pos_gate_label, neg_gate_label):
            if raw_gating.find_matching_gate_paths(gate_lbl):
                raw_gating.remove_gate(gate_lbl)

        pos_gate = gates.RectangleGate(pos_gate_label,
                        dimensions=[Dimension(channel_x, range_min=pos_min, range_max=pos_max,
                                            transformation_ref=channel_x)])
        neg_gate = gates.RectangleGate(neg_gate_label,
                        dimensions=[Dimension(channel_x, range_min=neg_min, range_max=neg_max,
                                            transformation_ref=channel_x)])
        raw_gating.add_gate(pos_gate, gate_path=base_path)
        raw_gating.add_gate(neg_gate, gate_path=base_path)

        # Update raw plots: remove gate refs from any old-channel plot, add to new-channel plot
        raw_plots = self.controller.experiment.cytometry.get('raw_plots', [])
        for n, plot in enumerate(raw_plots):
            for lbl in (pos_gate_label, neg_gate_label):
                if lbl in plot.get('child_gates', []):
                    plot['child_gates'].remove(lbl)
                    if self.bus:
                        self.bus.updateRois.emit('raw', n)

        target_plot = next(
            (p for p in raw_plots
            if p.get('type') == 'hist1d' and p.get('channel_x') == channel_x),
            None
        )
        if not target_plot:
            target_plot = {
                'type': 'hist1d',
                'channel_x': channel_x,
                'source_gate': base_gate_label,
                'child_gates': []
            }
            raw_plots.append(target_plot)
            if self.bus:
                self.bus.showNewPlot.emit('raw')

        for lbl in (pos_gate_label, neg_gate_label):
            if lbl not in target_plot['child_gates']:
                target_plot['child_gates'].append(lbl)
                n = raw_plots.index(target_plot)
                if self.bus:
                    self.bus.updateRois.emit('raw', n)


        if self.bus:
            self.bus.changedGatingHierarchy.emit('raw', pos_gate_label)
            self.bus.changedGatingHierarchy.emit('raw', neg_gate_label)

        logger.info(f'_move_pos_neg_gates: moved "{pos_gate_label}" and "{neg_gate_label}" to "{channel_x}"')

    def _propagate_label_rename(self, old: str, new: str):
        """
        Rename a fluorescence channel label in all experiment structures that
        reference it by name, without touching the unmixing matrix or any
        computed numerical state.

        Structures updated:
          - experiment.settings['unmixed']['fluorescence_channels']
          - experiment.settings['unmixed']['event_channels_pnn']
          - experiment.cytometry['transforms']  (dict keyed by channel name)
          - experiment.cytometry['gating']      (GML string — replace as text)
        """
        exp = self.controller.experiment

        # 1. fluorescence_channels list
        fl = exp.settings['unmixed'].get('fluorescence_channels', [])
        exp.settings['unmixed']['fluorescence_channels'] = [
            new if ch == old else ch for ch in fl
        ]

        # 2. event_channels_pnn list
        pnn = exp.settings['unmixed'].get('event_channels_pnn', [])
        exp.settings['unmixed']['event_channels_pnn'] = [
            new if ch == old else ch for ch in pnn
        ]

        # 3. cytometry transforms dict (rename the key)
        transforms = exp.cytometry.get('transforms') or {}
        if old in transforms:
            transforms[new] = transforms.pop(old)

        # 4. GML gating string — parse as XML and rename only the fcs-dimension
        #    name attributes that match exactly, avoiding substring corruption
        #    (e.g. renaming "PE" must not touch "PE-Cy7", "PE-CF594", etc.)
        gating_gml = exp.cytometry.get('gating')
        if gating_gml:
            exp.cytometry['gating'] = _rename_channel_in_gml(gating_gml, old, new)

        # 5. cytometry plots list — channel_x and channel_y are stored by name
        for plot in exp.cytometry.get('plots') or []:
            if plot.get('channel_x') == old:
                plot['channel_x'] = new
            if plot.get('channel_y') == old:
                plot['channel_y'] = new

        # 6. Update the live ephemeral dicts immediately so any widget that
        #    re-renders before spectralProcessRefreshed is handled sees
        #    consistent channel names. initialise_ephemeral_data will
        #    overwrite these properly afterwards.
        for data_dict in (self.controller.data_for_cytometry_plots_process,
                          self.controller.data_for_cytometry_plots_unmixed):
            pnn = data_dict.get('pnn')
            if pnn:
                data_dict['pnn'] = [new if ch == old else ch for ch in pnn]
            for plot in data_dict.get('plots') or []:
                if plot.get('channel_x') == old:
                    plot['channel_x'] = new
                if plot.get('channel_y') == old:
                    plot['channel_y'] = new
            transformations = data_dict.get('transformations')
            if transformations and old in transformations:
                transformations[new] = transformations.pop(old)

        logger.info(f'SpectralModelEditor: propagated label rename "{old}" -> "{new}"')

    def _sort_model_by_gate_channel(self):
        """Re-order the spectral model table rows by major channel order
        (position of gate_channel in fluorescence_channels_pnn). The selected
        controls stay selected across the model reset, without a selection-changed
        signal, so the profile display and NxN keep their rows."""
        if not self.model._data:
            return
        selected = {self.model._data[self.proxy.mapToSource(index).row()].get('label')
                    for index in self.view.selectionModel().selectedRows()}
        channel_order = {ch: i for i, ch in enumerate(self.fluorescence_channels_pnn)}
        self.model.beginResetModel()
        self.model._data.sort(
            key=lambda c: channel_order.get(c.get('gate_channel') or '', len(channel_order))
        )
        self.model.endResetModel()
        self.refresh_comboboxes()
        if selected:
            selection = QtCore.QItemSelection()
            for row, control in enumerate(self.model._data):
                if control.get('label') in selected:
                    index = self.proxy.mapFromSource(self.model.index(row, 0))
                    if index.isValid():
                        selection.select(index, index)
            selection_model = self.view.selectionModel()
            selection_model.blockSignals(True)
            selection_model.select(selection, QtCore.QItemSelectionModel.SelectionFlag.Select
                                   | QtCore.QItemSelectionModel.SelectionFlag.Rows)
            selection_model.blockSignals(False)
            self.view.viewport().update()

    @Slot(str, str)
    def _on_raw_gate_renamed(self, old_name: str, new_name: str):
        """
        A gate in raw gating was renamed by the user via the plot ROI label.
        Update any spectral model control whose gate_label matches the old name,
        so that generate() can still locate the gate without requiring Auto-Generate.
        Also updates raw_plots source_gate references in case the renamed gate is
        used as a plot source.
        """
        changed = False
        for control in self.model._data:
            if control.get('gate_label') == old_name:
                control['gate_label'] = new_name
                changed = True
                logger.info(
                    f'SpectralModelEditor: gate rename propagated to spectral model '
                    f'"{old_name}" -> "{new_name}" for control "{control["label"]}"'
                )
            if control.get('neg_gate_label') == old_name:
                control['neg_gate_label'] = new_name
                changed = True
                logger.info(
                    f'SpectralModelEditor: gate rename propagated to neg_gate_label '
                    f'"{old_name}" -> "{new_name}" for control "{control["label"]}"'
                )

        # Also fix any raw_plots that use the old name as source_gate
        for plot in self.controller.experiment.cytometry.get('raw_plots') or []:
            if plot.get('source_gate') == old_name:
                plot['source_gate'] = new_name
                changed = True

        if changed:
            self.model.dataChanged.emit(
                self.model.index(0, 0),
                self.model.index(self.model.rowCount() - 1, self.model.columnCount() - 1),
            )
            self.refresh_comboboxes()

    @Slot()
    def _on_force_recalc(self):
        if not self._take_job('Recalculate spectral process'):
            return
        try:
            self._force_recalc()
        finally:
            self._release_job()

    def _force_recalc(self):
        self.setEnabled(False)
        self.profile_updater.flush()  # remove profiles that are not in the model
        # Warnings from the profiles and the spectral process refresh are shown
        # together once the recalculation is done.
        own_collector = self.controller.warning_collector is None
        if own_collector:
            self.controller.warning_collector = []
        self.profile_updater.low_events = LowEventLog(self.controller, self.bus, collect=True)

        for index, control in enumerate(self.model._data):
            label = control.get('label', '')

            # Skip this control if its profile is already present, the gate it
            # references still exists in raw gating, and none of the gates its
            # profile was computed from has moved (template or per-sample
            # override). This avoids unnecessary re-extraction when only one or
            # two controls have changed.
            if label and label in self.profile_updater.profiles:
                # Library controls depend on spectral_library_search_results which is
                # only populated after refresh_comboboxes runs — always regenerate them
                # so the search_results lookup is performed with current data.
                is_library = control.get('control_type') == 'Single Stained Spectral Control from Library'
                gate_label = control.get('gate_label', '')
                gate_still_valid = (
                    not gate_label
                    or bool(self.raw_gating.find_matching_gate_paths(gate_label))
                )
                gating_unchanged = (self.profile_updater.profile_gating.get(label)
                                    == self.profile_updater.gating_signature(control))
                if gate_still_valid and gating_unchanged and not is_library:
                    logger.info(f'SpectralModelEditor: skipping recalc for "{label}" — profile present and gates unchanged')
                    continue

            control_valid = self.profile_updater.generate(control, self.spectral_library_search_results)
            if not control_valid:
                logger.warning(f'SpectralModelEditor: recalc failed for control at index {index}')
                # Do not break — attempt remaining controls so the user sees all
                # failures at once rather than stopping at the first one.

        low_event_text = self.profile_updater.low_events.text()
        self.profile_updater.low_events = LowEventLog(self.controller, self.bus, collect=False)
        if low_event_text:
            self.controller.warning_collector.append(low_event_text)

        try:
            self.bus.spectralModelUpdated.emit()
            self.refresh_table_and_enable()
        finally:
            if own_collector:
                messages = self.controller.warning_collector or []
                self.controller.warning_collector = None
                if messages and self.bus:
                    self.bus.warningMessage.emit('\n\n'.join(messages))
        logger.info(f'SpectralModelEditor: forced recalculation complete')

    def _on_unmixing_method_changed(self, method_key: str):
        self.controller.experiment.settings['unmixing_method'] = method_key
        self.controller.experiment.save()
        self.controller.refresh_spectral_process()
        if self.controller.current_sample_path:
            path = self.controller.current_sample_path
            QTimer.singleShot(0, lambda: self.controller.load_sample(path))

    @Slot()
    def _on_clean_controls(self):
        """Launch SpectralCleaner in a QThread. On completion, set use_cleaned=True
        for all successfully cleaned controls and trigger a full recalculate."""
        if not self._has_unstained_cell_sample():
            # Button should already be disabled in this state — this guard only
            # protects against a stale-enabled race. statusMessage only reaches the
            # status bar (see main_window.status_message), never a QMessageBox, so
            # it carries none of the modal-stacking risk warningMessage would.
            if self.bus:
                self.bus.statusMessage.emit(
                    'Clean Controls needs an unstained cell sample as the negative reference — none found.'
                )
            self._release_job()
            return
        if not self._take_job('Clean Controls'):
            return

        self.setEnabled(False)
        self.clean_controls_btn.setText("Cleaning…")
        self.controller.warning_collector = []

        self.cleaner_thread = QThread(QApplication.instance())  # survives a main window rebuild mid-run
        self.spectral_cleaner = SpectralCleaner(self.bus, self.controller)
        self.spectral_cleaner.moveToThread(self.cleaner_thread)

        self.cleaner_thread.started.connect(self.spectral_cleaner.run)
        self.spectral_cleaner.cleaningFinished.connect(self.cleaner_thread.quit)
        self.cleaner_thread.finished.connect(QApplication.restoreOverrideCursor)
        self.cleaner_thread.finished.connect(self.cleaner_thread.deleteLater)
        self.cleaner_thread.finished.connect(self._on_clean_controls_finished)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.cleaner_thread.start()

    def _apply_control_replacements(self) -> None:
        """Act on the controls Clean Controls rescued or found to show no clear stain.

        A control whose spectrum the cleaner recovered by narrowing the scatter
        gate of its tube gets that gate as a per-sample gate on the tube (shown
        in Raw Data, where it can be edited or reverted) and the unstained
        negative that gave the best spectrum. A control the cleaner switched to another tube of its fluorophore
        takes that tube, its particle type, negative and major channel, and its Pos/Neg gates
        are placed on the new tube (the cleaned result is already stored).
        A control with no such tube becomes a library control using the
        reference library profile for its fluorophore on this detector set,
        the user's own stored profile before the one shipped with Honeychrome,
        marked ⚠; its tube settings are kept to switch back to, and the
        warning names the other tubes of its fluorophore that were tried. A control with
        neither, or whose tube was chosen by hand, keeps its own spectrum,
        marked ⚠ by its background check.
        """
        cleaner = self.spectral_cleaner
        by_label = {c.get('label'): c for c in self.model._data}
        narrowed = []
        for rescue in cleaner.gate_rescues:
            control = by_label.get(rescue['label'])
            if control is None or control.get('control_type') != SSC_CONTROL_TYPE:
                continue
            control['universal_negative_name'] = rescue['universal_negative_name']
            path = rescue['sample_key']
            self.controller.custom_sample_gates.setdefault('raw', {}).setdefault(path, {})[rescue['gate_name']] = rescue['gate']
            if self.controller.current_sample_path == path:
                self.controller.apply_custom_sample_gates('raw')
                self.controller.refresh_custom_gates_on_current_tab_for_current_sample('raw')
            x, y = rescue['gate'].dimensions
            narrowed.append(
                f'  \u2022 {rescue["label"]}: "{control.get("sample_name")}" {rescue["gate_name"]} gate set to '
                f'{x.id} {x.min:.2f}\u2013{x.max:.2f}, {y.id} {y.min:.2f}\u2013{y.max:.2f} '
                f'({rescue["n_events"]:,} events), negative "{rescue["universal_negative_name"]}": cosine '
                f'similarity to the reference {rescue["cosine_before"]:.3f} \u2192 {rescue["cosine_after"]:.3f}')
        if narrowed and self.controller.warning_collector is not None:
            self.controller.warning_collector.append(
                'These controls gave a spectrum closer to their reference spectrum within a narrower scatter '
                'gate, where the stain stands out most above the unstained (bright autofluorescent cells in a '
                'broad gate can outshine a dim stain). The narrower gate was set for the control tube only, as '
                'a per-sample gate that can be edited or reverted in Raw Data:\n' + '\n'.join(narrowed))
        for substitution in cleaner.substitutions:
            control = by_label.get(substitution['label'])
            if (control is None or control.get('control_type') != SSC_CONTROL_TYPE
                    or control.get('sample_locked')):
                continue
            control.update({k: v for k, v in substitution.items() if k != 'label'})
            self._move_pos_neg_gates_to_channel(control)

        replaced = []
        for label in cleaner.unresolved:
            control = by_label.get(label)
            if (control is None or control.get('control_type') != SSC_CONTROL_TYPE
                    or control.get('sample_locked')):
                continue
            matches = self._reference_library_matches(label)
            chosen = (next((p for p in matches if p.origin == 'user'), None)
                      or next((p for p in matches if p.origin == 'honeychrome'), None))
            if chosen is None:
                continue
            tube = control.get('sample_name')
            source = 'your stored' if chosen.origin == 'user' else 'the Honeychrome'
            tried = cleaner.tried.get(label, [])
            if tried:
                tried_text = '; '.join(f'"{name}" ({outcome})' for name, outcome in tried)
                others = f'the other {label} controls in this experiment were tried: {tried_text}'
            else:
                others = f'there is no other {label} control in this experiment'
            control['ssc_backup'] = {k: control[k] for k in SSC_BACKUP_FIELDS if k in control}
            control['control_type'] = LIBRARY_CONTROL_TYPE
            sanitise_control_in_place(control)
            control['sample_name'] = describe_profile(chosen)
            self._select_default_library_profile(control)
            control['fallback_profile'] = control['sample_name']
            control['fallback_warning'] = (
                f'{label}: "{tube}" shows no clear stain and {others}, so {source} reference '
                f'library profile is used. Switch the Control Type back to use the tube.')
            replaced.append(f'  \u2022 {label}: {source} profile "{chosen.display_name}" '
                            f'in place of "{tube}"; {others}')
        if replaced and self.controller.warning_collector is not None:
            self.controller.warning_collector.append(
                'No single-stain control in this experiment shows a clear stain for these '
                'fluorophores, so a reference library profile is used instead (marked \u26a0):\n'
                + '\n'.join(replaced))

    @Slot()
    def _on_clean_controls_finished(self):
        """After SpectralCleaner.run() completes: apply its control replacements,
        mark controls as use_cleaned=True, recalculate profiles, refresh UI."""
        self._apply_control_replacements()
        for control in self.model._data:
            label = control.get('label') or ''
            if label in self.controller.cleaned_events:
                # Only set the default if not already explicitly set by the user
                if control.get('use_cleaned') is None:
                    control['use_cleaned'] = True

        self.clean_controls_btn.setText("Clean Controls")

        # Rebuild comboboxes now so that spectral_library_search_results is populated before the recalc worker runs
        self.refresh_comboboxes()

        # Negative-profile and low-event warnings from the recalculation are reported with the rest
        self.profile_updater.negative_profile_warnings = []
        self.profile_updater.low_events = LowEventLog(self.controller, self.bus, collect=True)

        # Run profile regeneration in a background thread so the main thread
        # stays responsive. _on_force_recalc is not thread-safe (it touches Qt
        # widgets directly), so we do only the pure computation here and defer
        # the UI update to the main thread via a signal.
        self._recalc_thread = QThread(QApplication.instance())  # survives a main window rebuild mid-run
        self._recalc_worker = _RecalcWorker(self.profile_updater, self.model._data, self.spectral_library_search_results)
        self._recalc_worker.moveToThread(self._recalc_thread)
        self._recalc_thread.started.connect(self._recalc_worker.run)
        self._recalc_worker.finished.connect(self._recalc_thread.quit)
        self._recalc_thread.finished.connect(self._recalc_thread.deleteLater)
        self._recalc_thread.finished.connect(self._on_recalc_finished)
        self._recalc_thread.finished.connect(self._release_job)  # after _on_recalc_finished, also if it raised
        if self._job_token is not None:
            self._job_token.hand_over('Recalculate spectral process')
        self._recalc_thread.start()

    @Slot()
    def _on_recalc_finished(self):
        self.bus.spectralModelUpdated.emit()
        self.refresh_table_and_enable()
        if self.bus:
            self.bus.cleaningResultsReady.emit()
        logger.info('SpectralControlsEditor: Clean Controls run complete.')

        # One dialog for everything raised during the run, auto generation included
        title = 'Clean Controls:' if self._autoclean_warnings is None else 'Auto generate and Clean Controls:'
        messages = (self._autoclean_warnings or []) + list(self.spectral_cleaner.warnings)
        if self._recalc_worker.error:
            messages.append(self._recalc_worker.error)
        self._autoclean_warnings = None
        negative_labels = self.profile_updater.negative_profile_warnings or []
        self.profile_updater.negative_profile_warnings = None
        if negative_labels:
            labels = ', '.join(f'"{label}"' for label in negative_labels)
            messages.append(
                f'Negative profile: the negative gate has higher mean fluorescence than the '
                f'positive for {labels}. Check the negative assigned to these controls.'
            )
        low_event_text = self.profile_updater.low_events.text()
        self.profile_updater.low_events = LowEventLog(self.controller, self.bus, collect=False)
        if low_event_text:
            messages.append(low_event_text)
        messages += self.controller.warning_collector or []
        self.controller.warning_collector = None
        low_cosine_text = self._low_cosine_warning_text()
        if low_cosine_text:
            messages.append(low_cosine_text)
        if messages and self.bus:
            self.bus.warningMessage.emit(title + '\n\n' + '\n\n'.join(messages))

    def _show_row_context_menu(self, position):
        """Right-click menu on a control row: save its spectrum to the Reference
        Library, carrying the antigen / particle type / major channel / source
        sample across from this tab, or delete the selected rows. Right-clicking
        a row outside the selection selects that row alone."""
        index = self.view.indexAt(position)
        if not index.isValid():
            return
        selection_model = self.view.selectionModel()
        if not selection_model.isRowSelected(index.row(), index.parent()):
            selection_model.select(index, QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect
                                   | QtCore.QItemSelectionModel.SelectionFlag.Rows)
        row = self.proxy.mapToSource(index).row()
        control = self.model._data[row]
        profile = (self.controller.experiment.process.get('profiles') or {}).get(control.get('label'))

        menu = QMenu(self)
        action = menu.addAction('Save to Reference Library')
        action.setEnabled(bool(profile))
        if not profile:
            action.setToolTip('Generate a profile for this control first')
        action.triggered.connect(lambda: self._save_control_to_reference_library(control, profile))
        if control.get('control_type') == SSC_CONTROL_TYPE and control.get('sample_locked'):
            unlock = menu.addAction('Let Clean Controls Choose the Tube')
            unlock.setToolTip('This tube was chosen by hand, so Clean Controls keeps it even when it '
                              'shows no clear stain. Allow Clean Controls to replace it with another '
                              'tube of the same fluorophore, or a library profile.')
            unlock.triggered.connect(lambda: control.pop('sample_locked', None))
        menu.addSeparator()
        n_selected = len(selection_model.selectedRows())
        delete = menu.addAction(f'Delete {n_selected} Selected Rows' if n_selected > 1 else 'Delete Row')
        delete.triggered.connect(self.delete_selected_rows)
        menu.exec(self.view.viewport().mapToGlobal(position))

    def _save_control_to_reference_library(self, control, profile):
        """Persist one generated control spectrum as a curated reference profile."""
        label = (control.get('label') or '').strip()
        channels = list(self.fluorescence_channels_pnn)
        if not label or not profile or len(profile) != len(channels):
            QMessageBox.warning(self, 'Save to Reference Library',
                                'This control has no profile matching the current channels.')
            return

        name, ok = QInputDialog.getText(self, 'Save to Reference Library',
                                        'Fluorophore name:', text=label)
        name = (name or '').strip()
        if not ok or not name:
            return
        notes, _ = QInputDialog.getText(self, 'Save to Reference Library', 'Notes (optional):')

        raw = self.controller.experiment.settings['raw']
        cytometer_key = raw.get('cytometer_db_col') or ''
        try:
            library = SpectralReferenceLibrary()
            library.save_profile(
                fluorophore=name,
                profile=dict(zip(channels, [float(v) for v in profile])),
                cytometer_key=cytometer_key,
                config_key=compute_config_key(cytometer_key, channels),
                channel_names=channels,
                antigen=control.get('antigen') or None,
                particle_type=control.get('particle_type') or None,
                gate_channel=control.get('gate_channel') or None,
                source_sample_name=control.get('sample_name') or None,
                source_experiment_dir=str(self.controller.experiment_dir or ''),
                notes=(notes or '').strip() or None,
            )
        except Exception as exc:
            logger.warning(f'Save to Reference Library failed: {exc}')
            QMessageBox.critical(self, 'Save to Reference Library', str(exc))
            return

        message = f'Saved "{name}" to the Reference Library.'
        if not cytometer_key:
            message += ' (Instrument not identified — saved as "unknown".)'
        if self.bus is not None:
            self.bus.statusMessage.emit(message)
            self.bus.referenceLibraryChanged.emit()  # refresh an open Reference Library window
        logger.info(f'SpectralControlsEditor: {message}')

    def _low_cosine_warning_text(self) -> str | None:
        """Text listing spectral-model controls with cosine similarity below
        the threshold for their instrument (cosine_qc_warning_threshold), or None.
        Controls without a reference entry are silently skipped."""
        cleaned = self.controller.cleaned_events
        pnn     = self.controller.experiment.settings['raw']['event_channels_pnn']
        model_labels = {control.get('label') for control in self.model._data}

        low: list[tuple[str, float, float]] = []
        low_cytometer_keys: set = set()
        for label, entry in cleaned.items():
            if label not in model_labels:
                continue
            if not entry.get('spectrum'):
                continue
            cytometer_key = entry.get('cytometer_key')
            if not cytometer_key:
                continue
            fluor_ch_ids = (entry.get('fluor_ch_ids')
                            or self.controller.filtered_raw_fluorescence_channel_ids)
            try:
                fluor_pnn = [pnn[i] for i in fluor_ch_ids]
            except (IndexError, KeyError):
                continue
            import numpy as np
            spectrum = np.array(entry['spectrum'], dtype=float)
            cs = cosine_similarity_to_reference(spectrum, fluor_pnn, label, cytometer_key)
            if cs is None:
                continue  # no reference available — skip
            threshold = cosine_qc_warning_threshold(cytometer_key)
            if cs < threshold:
                low.append((label, cs, threshold))
                low_cytometer_keys.add(cytometer_key)

        if not low:
            return None

        thresholds = sorted({threshold for _, _, threshold in low})
        if len(thresholds) == 1:
            threshold_text = f'{thresholds[0]}'
            lines = '\n'.join(f'  • {label}  (cosine = {cs:.4f})' for label, cs, _ in low)
        else:  # mixed instruments: state each control's own threshold
            threshold_text = 'its instrument threshold'
            lines = '\n'.join(
                f'  • {label}  (cosine = {cs:.4f}, threshold {threshold})'
                for label, cs, threshold in low
            )
        instrument_notes = ''.join(
            f'\n\n{COSINE_QC_NOTE_BY_CYTOMETER[key]}'
            for key in sorted(low_cytometer_keys, key=str)
            if key in COSINE_QC_NOTE_BY_CYTOMETER
        )
        return (
            f'Cosine QC: the following {len(low)} control(s) have a cosine similarity to the '
            f'reference library below {threshold_text}:\n\n'
            f'{lines}\n\n'
            f'Check the Cosine QC plots for details. If the Major Channel is '
            f'incorrect, update it in the Spectral Model table and re-run '
            f'Clean Controls.'
            + instrument_notes
        )


    @Slot(list)
    def _on_delete_controls(self, labels):
        for label in labels:
            self.profile_updater.pop_control(label)


if __name__ == "__main__":
    controls = [
        {'label': 'PE-Fire 810', 'control_type': 'Single Stained Spectral Control', 'particle_type': 'Cells', 'gate_channel': 'B6-A',
            'sample_name': 'PE-Fire 810 (Cells)',
            'sample_path': '/home/ssr/spectral_cytometry/20240620 Spectral Symposium-poor cell unmixed/Raw/Cell controls/Reference Group/G1 PE-Fire 810 (Cells)_Cell controls.fcs',
            'gate_label': 'Positive PE-Fire 810'},
        {'label': 'Spark', 'control_type': 'Single Stained Spectral Control', 'particle_type': 'Cells', 'gate_channel': 'B2-A',
            'sample_name': 'Spark (Beads)',
            'sample_path': '/home/ssr/spectral_cytometry/20240620 Spectral Symposium-poor cell unmixed/Raw/Bead controls/Reference Group/Spark (Beads)_Beads controls.fcs',
            'gate_label': 'Positive Spark'},
        {'label': 'FITC', 'control_type': 'Channel Assignment', 'particle_type': None, 'gate_channel': 'B1-A',
            'sample_name': None,
            'sample_path': None,
            'gate_label': None}
    ]

    samples = {'single_stain_controls': ['Raw/Cell controls/Reference Group/A1 Unstained (Cells)_Cell controls.fcs',
                                 'Raw/Cell controls/Reference Group/A10 BUV805 (Cells)_Cell controls.fcs',
                                 'Raw/Cell controls/Reference Group/A11 Super Bright 436 (Cells)_Cell controls.fcs',
                                 'Raw/Cell controls/Reference Group/A12 eFluor 450 (Cells)_Cell controls.fcs',
                                 'Raw/Cell controls/Reference Group/A2 Spark UV 387 (Cells)_Cell controls.fcs',
                                 'Raw/Cell controls/Reference Group/G7 APC-Fire 810 (Cells)_Cell controls.fcs']
    }

    gates = ['root', 'Cells', 'Singlets', 'Positive PE-Fire 810', 'Positive Spark']

    app = QApplication(sys.argv)

    from honeychrome.controller import Controller
    from pathlib import Path
    from event_bus import EventBus

    bus = EventBus()
    kc = Controller()
    kc.bus = bus
    # base_directory = Path.home() / 'spectral_cytometry'
    # experiment_name = base_directory / '20240620 Spectral Symposium-poor cell unmixed'
    # experiment_path = experiment_name.with_suffix('.kit')
    base_directory = Path.home() / 'Experiments'
    experiment_name = base_directory / 'Oleg K BD FACSAria III'
    experiment_path = experiment_name.with_suffix('.kit')
    kc.load_experiment(experiment_path) # note this loads first sample too and runs calculate all histograms and statistics

    frame = SpectralControlsEditor(bus, kc)
    frame.show()
    sys.exit(app.exec())

