"""
marker_import_dialog.py: review the markers of a spreadsheet before filling them in
===================================================================================

Shows which marker the spreadsheet gives to each control of the spectral model
(``controller_components.marker_table``) before anything changes. The sheet and
the two columns are found automatically and can be changed, marker names are
standardized unless the tick box is cleared, and every marker can be edited or
left out.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHeaderView, QLabel, QMessageBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from honeychrome.controller_components import marker_table

TITLE = 'Import Markers'
HEADERS = ('Control', 'Fluorophore in file', 'Marker in file', 'Marker to fill in', 'Current marker')
CONTROL, FILE_FLUOROPHORE, FILE_MARKER, NEW_MARKER, CURRENT_MARKER = range(len(HEADERS))
_LIST_LIMIT = 10
_NOTE_COLOUR = QColor('#c77700')


def _listed(names: list[str]) -> str:
    shown = ', '.join(names[:_LIST_LIMIT])
    return shown + (f' and {len(names) - _LIST_LIMIT} more' if len(names) > _LIST_LIMIT else '')


class MarkerImportDialog(QDialog):
    """Review of the markers read from *path* for the controls in *current*
    ({label: current marker}). ``markers()`` gives the ticked ones."""

    def __init__(self, path, sheets: dict[str, list[list[str]]], current: dict[str, str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f'{TITLE}: {Path(path).name}')
        self.resize(820, 620)
        self._sheets = sheets
        self._current = current
        self._match = marker_table.MarkerTableMatch()
        self._edited: dict[str, str] = {}   # markers typed here, kept when the table is refilled
        self._left_out: set[str] = set()
        self._filling = False

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.sheet_combo = QComboBox()
        self.sheet_combo.addItems(list(sheets))
        self.sheet_combo.setToolTip('The sheet of the Excel file that holds the panel.')
        self.sheet_combo.setCurrentText(marker_table.best_sheet(sheets))
        form.addRow('Sheet:', self.sheet_combo)
        form.setRowVisible(self.sheet_combo, len(sheets) > 1)
        self.fluorophore_combo = QComboBox()
        self.fluorophore_combo.setToolTip('The column of the file that names the fluorophores.')
        form.addRow('Fluorophore column:', self.fluorophore_combo)
        self.marker_combo = QComboBox()
        self.marker_combo.setToolTip(
            'The column of the file that names the markers. Choose the same column as for the fluorophores\n'
            'when each cell holds both, such as "CD4 BV421".')
        form.addRow('Marker column:', self.marker_combo)
        layout.addLayout(form)

        self.standardize_checkbox = QCheckBox('Standardize marker names')
        self.standardize_checkbox.setChecked(True)
        self.standardize_checkbox.setToolTip(
            'Ticked: markers get the name used in the marker database, so CD279 becomes PD-1.\n'
            'The gating and clustering plugins recognise markers by these names.\n'
            'Not ticked: markers are filled in as written in the file.')
        layout.addWidget(self.standardize_checkbox)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.verticalHeader().setVisible(False)
        self.table.setToolTip('Untick a control to leave its marker as it is. Double-click a marker to fill in to '
                              'change it.')
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(NEW_MARKER, QHeaderView.Stretch)
        layout.addWidget(self.table, stretch=1)

        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setTextFormat(Qt.PlainText)
        layout.addWidget(self.notes)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok_button = buttons.button(QDialogButtonBox.Ok)
        self.ok_button.setText('Fill In Markers')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.sheet_combo.currentTextChanged.connect(self._on_sheet_changed)
        self.fluorophore_combo.currentIndexChanged.connect(self._on_columns_changed)
        self.marker_combo.currentIndexChanged.connect(self._on_columns_changed)
        self.standardize_checkbox.toggled.connect(self._fill_table)
        self.table.itemChanged.connect(self._on_item_changed)
        self._on_sheet_changed()

    def markers(self) -> dict[str, str]:
        """{control label: marker} for the ticked rows with a marker."""
        result = {}
        for row in range(self.table.rowCount()):
            control = self.table.item(row, CONTROL)
            marker = self.table.item(row, NEW_MARKER).text().strip()
            if control.checkState() == Qt.Checked and marker:
                result[control.text()] = marker
        return result

    def _rows(self) -> list[list[str]]:
        return self._sheets[self.sheet_combo.currentText()]

    def _on_sheet_changed(self):
        rows = self._rows()
        self._layout = marker_table.find_layout(rows)
        names = marker_table.column_names(rows, self._layout.header_row)
        for combo, column in ((self.fluorophore_combo, self._layout.fluorophore_column),
                              (self.marker_combo, self._layout.marker_column)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            combo.setCurrentIndex(column)
            combo.blockSignals(False)
        self._on_columns_changed()

    def _on_columns_changed(self):
        self._layout.fluorophore_column = self.fluorophore_combo.currentIndex()
        self._layout.marker_column = self.marker_combo.currentIndex()
        self._match = marker_table.match_markers(self._rows(), self._layout, list(self._current))
        self._edited.clear()
        self._left_out.clear()
        self._fill_table()

    def _fill_table(self):
        standardize = self.standardize_checkbox.isChecked()
        self._filling = True
        self.table.setRowCount(len(self._match.assignments))
        for row, assignment in enumerate(self._match.assignments):
            marker = self._edited.get(assignment.label, assignment.marker(standardize))
            cells = (assignment.label, ', '.join(assignment.fluorophores), ', '.join(assignment.written), marker,
                     self._current.get(assignment.label) or '')
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
                if column == CONTROL:
                    flags |= Qt.ItemIsUserCheckable
                    item.setCheckState(Qt.Unchecked if assignment.label in self._left_out else Qt.Checked)
                elif column == NEW_MARKER:
                    flags |= Qt.ItemIsEditable
                    if standardize and assignment.unknown and assignment.label not in self._edited:
                        item.setForeground(QBrush(_NOTE_COLOUR))
                        item.setToolTip(f'Not in the marker database, kept as written: '
                                        f'{", ".join(assignment.unknown)}')
                item.setFlags(flags)
                self.table.setItem(row, column, item)
        self._filling = False
        self._update_texts()

    def _on_item_changed(self, item):
        if self._filling:
            return
        label = self.table.item(item.row(), CONTROL).text()
        if item.column() == NEW_MARKER:
            self._edited[label] = item.text()
            self._filling = True
            item.setData(Qt.ForegroundRole, None)
            item.setToolTip('')
            self._filling = False
        elif item.column() == CONTROL:
            if item.checkState() == Qt.Checked:
                self._left_out.discard(label)
            else:
                self._left_out.add(label)
        self._update_texts()

    def _update_texts(self):
        match = self._match
        markers = self.markers()
        self.ok_button.setEnabled(bool(markers))
        if match.assignments:
            self.summary.setText(f'The file gives a marker for {len(match.assignments)} of {len(self._current)} '
                                 f'controls. {len(markers)} will be filled in.')
        else:
            self.summary.setText('No fluorophore in this column matches a control. Check that the right columns '
                                 'are chosen above.')
        notes = []
        shared = [a.label for a in match.assignments if len(set(a.written)) > 1]
        unknown = [name for a in match.assignments for name in a.unknown]
        if shared:
            notes.append(f'More than one marker in the file, joined with an underscore: {_listed(shared)}.')
        if unknown and self.standardize_checkbox.isChecked():
            notes.append(f'Not in the marker database, kept as written: {_listed(unknown)}.')
        for name, labels in match.ambiguous.items():
            notes.append(f'{name} fits several controls and is left out: {_listed(labels)}.')
        if match.unmatched:
            notes.append(f'In the file, but not among the controls: {_listed(match.unmatched)}.')
        if match.assignments and match.labels_without_marker:
            notes.append(f'No marker in the file, left as they are: {_listed(match.labels_without_marker)}.')
        self.notes.setText('\n'.join(notes))
        self.notes.setVisible(bool(notes))


def import_markers(parent, path, current: dict[str, str]) -> dict[str, str] | None:
    """Read the panel at *path* and let the user review it. Returns the markers
    to fill in ({control label: marker}), or None when the file cannot be read
    or the user cancels. *current* holds the marker of every control."""
    try:
        sheets = marker_table.read_sheets(path)
    except marker_table.MarkerTableError as error:
        QMessageBox.warning(parent, TITLE, str(error))
        return None
    dialog = MarkerImportDialog(path, sheets, current, parent)
    accepted = dialog.exec() == QDialog.Accepted
    markers = dialog.markers() if accepted else None
    dialog.deleteLater()
    return markers
