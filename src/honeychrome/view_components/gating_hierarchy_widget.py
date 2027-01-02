import json
from pathlib import Path

import numpy as np
from PySide6.QtGui import QAction, QFont, QGuiApplication, QKeySequence, QClipboard
from PySide6.QtWidgets import (QApplication, QMainWindow, QTreeView, QWidget, QVBoxLayout, QHeaderView, QMenu,
                               QMessageBox, QDialog)
from PySide6.QtCore import Qt, QAbstractItemModel, QModelIndex, Slot, QMimeData

from honeychrome.controller_components import boolean_gates
from honeychrome.controller_components.gate_clipboard import COPY_PASTE_MODES
from honeychrome.view_components.boolean_gate_dialog import (AND, NOT, delete_boolean_gate, edit_boolean_gate,
                                                             make_boolean_gate)
from honeychrome.view_components.regions_of_interest import LabelEditDialog, add_copy_paste_actions, rename_gate_in_experiment
from honeychrome.view_components.help_notes import set_column_help

import logging
logger = logging.getLogger(__name__)

class TreeItem:
    def __init__(self, name, event_count, p_root, p_parent, event_conc, parent=None, gate_type=None):
        self.name = name
        self.event_count = event_count
        self.event_conc = event_conc
        self.p_root = p_root
        self.p_parent = p_parent
        self.parent_item = parent
        self.gate_type = gate_type   # flowkit gate type, e.g. 'RectangleGate' | 'Quadrant'
        self.child_items = []

    def append_child(self, item):
        self.child_items.append(item)

    def child(self, row):
        return self.child_items[row]

    def child_count(self):
        return len(self.child_items)

    def column_count(self):
        return 5

    def row(self):
        if self.parent_item:
            return self.parent_item.child_items.index(self)
        return 0

    def parent(self):
        return self.parent_item


class DictTreeModel(QAbstractItemModel):
    def __init__(self, gates=None, parent=None):
        super().__init__(parent)
        self.gating_hierarchy = None
        self.statistics = None
        self.descriptions = {}   # {name: what it holds} of the NOT and AND gates
        self.root_item = TreeItem("Root", "", "", "", "")
        if gates:
            self.setup_model_data(gates, self.root_item)

    def setup_model_data(self, hierarchy_dict_node, parent_item):
        # e.g.
        # data = {'name': 'root', 'children': [
        #     {'gate_type': 'RectangleGate', 'custom_gates': {}, 'name': 'Cells', 'children': [
        #         {'gate_type': 'RectangleGate', 'custom_gates': {}, 'name': 'Singlets', 'children': [
        #              {'gate_type': 'RectangleGate', 'custom_gates': {}, 'name': 'Positive Unstained'},
        #              {'gate_type': 'RectangleGate', 'custom_gates': {}, 'name': 'Positive BUV805'},
        #              {'gate_type': 'RectangleGate', 'custom_gates': {}, 'name': 'Positive Super Bright 436'}
        #         ]}
        #     ]}
        # ]}
        #
        # statistics = {'root': {'n_events_gate': 55385, 'p_gate_total': 1.0, 'p_gate_parent': 1.0},
        #               'Cells': {'n_events_gate': 55385, 'p_gate_total': 1.0, 'p_gate_parent': 1.0},
        #               'Singlets': {'n_events_gate': 55385, 'p_gate_total': 1.0, 'p_gate_parent': 1.0},
        #               'Positive Unstained': {'n_events_gate': 75, 'p_gate_total': 0.0013541572627967862,
        #                                      'p_gate_parent': 0.0013541572627967862},
        #               'Positive BUV805': {'n_events_gate': 0, 'p_gate_total': 0.0, 'p_gate_parent': 0.0},
        #               'Positive Super Bright 436': {'n_events_gate': 0, 'p_gate_total': 0.0, 'p_gate_parent': 0.0}
        #               }
        if hierarchy_dict_node:
            name = hierarchy_dict_node['name']
            if name in self.statistics.keys():
                n_events_gate = f'{self.statistics[name]['n_events_gate']}'
                p_root = f'{self.statistics[name]['p_gate_total']*100:.2f}'
                p_parent = f'{self.statistics[name]['p_gate_parent']*100:.2f}'
                event_conc = f'{self.statistics[name]['event_conc']:.2f}' if not np.isnan(self.statistics[name]['event_conc']) else ''
            else:
                n_events_gate = ''
                p_root = ''
                p_parent = ''
                event_conc = ''

            item = TreeItem(name, n_events_gate, p_root, p_parent, event_conc, parent_item,
                            gate_type=hierarchy_dict_node.get('gate_type'))
            parent_item.append_child(item)

            if 'children' in hierarchy_dict_node.keys():
                children = hierarchy_dict_node['children']
                for child in children:
                    self.setup_model_data(child, item)

    def update_statistics(self, new_statistics):
        """Update the statistics without rebuilding the tree. Nothing to do
        when the statistics object is the one already shown (unchanged)."""
        if new_statistics is getattr(self, 'statistics', None):
            return
        self.statistics = new_statistics
        # print(json.dumps(new_statistics, indent=2))

        # Start recursive update from root
        self._update_tree_item_data(self.root_item)

        # Notify the view, one dataChanged range per group of sibling rows
        self._emit_data_changed_for_tree(self.root_item)

    def _emit_data_changed_for_tree(self, item, parent_index=QModelIndex()):
        """Emit dataChanged for the statistics columns of every row below
        *item*: one range per group of siblings, as a dataChanged range must
        share a single parent. One emission per row would make the
        ResizeToContents columns re-measure the whole tree for every row."""
        if not item.child_items:
            return
        self.dataChanged.emit(self.index(0, 1, parent_index),
                              self.index(len(item.child_items) - 1, self.columnCount() - 1, parent_index),
                              [Qt.DisplayRole])
        for row, child in enumerate(item.child_items):
            self._emit_data_changed_for_tree(child, self.index(row, 0, parent_index))

    def _update_tree_item_data(self, item):
        """Recursively update TreeItem data based on new statistics"""
        if item.name in self.statistics:
            stats = self.statistics[item.name]

            # Update the TreeItem fields
            item.event_count = f"{stats['n_events_gate']}"
            item.p_root = f"{stats['p_gate_total'] * 100:.2f}"
            item.p_parent = f"{stats['p_gate_parent'] * 100:.2f}"
            item.event_conc = f"{stats['event_conc']:.2f}" if not np.isnan(stats['event_conc']) else ''

        # Recursively update children
        for child in item.child_items:
            self._update_tree_item_data(child)

    def columnCount(self, parent=QModelIndex()):
        return 5

    def rowCount(self, parent=QModelIndex()):
        if not parent.isValid():
            parent_item = self.root_item
        else:
            parent_item = parent.internalPointer()
        return parent_item.child_count()

    def index(self, row, column, parent=QModelIndex()):
        if not self.hasIndex(row, column, parent):
            return QModelIndex()

        if not parent.isValid():
            parent_item = self.root_item
        else:
            parent_item = parent.internalPointer()

        child_item = parent_item.child(row)
        if child_item:
            return self.createIndex(row, column, child_item)
        return QModelIndex()

    def parent(self, index):
        if not index.isValid():
            return QModelIndex()

        child_item = index.internalPointer()
        parent_item = child_item.parent()

        if parent_item == self.root_item or parent_item is None:
            return QModelIndex()

        return self.createIndex(parent_item.row(), 0, parent_item)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None

        item = index.internalPointer()
        col = index.column()

        if role == Qt.DisplayRole:
            if col == 0:
                return item.name
            elif col == 1:
                return item.event_count
            elif col == 2:
                return item.p_root
            elif col == 3:
                return item.p_parent
            elif col == 4:
                return item.event_conc
        elif role == Qt.TextAlignmentRole:
            if col != 0:
                return Qt.AlignRight | Qt.AlignVCenter
        elif role == Qt.ToolTipRole:
            return self.descriptions.get(item.name)
        elif role == Qt.FontRole and col == 0 and item.name in self.descriptions:
            font = QFont()
            font.setItalic(True)
            return font

        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return ["Gate Name", "Events", "%root", "%parent", "Conc [/uL]"][section]
        return None

    def flags(self, index):
        if not index.isValid():
            return Qt.NoItemFlags
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable

    def set_dict(self, gating_hierarchy, statistics):
        self.statistics = statistics
        self.beginResetModel()
        self.root_item = TreeItem("Root", "", "", "", "")

        # print(['ROOT ITEM', self.root_item, gating_hierarchy])
        self.setup_model_data(gating_hierarchy, self.root_item)
        self.endResetModel()

    def copy_hierarchy(self, index):
        """Copy entire model data (including headers) to clipboard."""

        # Get headers
        headers = [self.headerData(c, Qt.Horizontal, Qt.DisplayRole) for c in range(self.columnCount())]

        # Get all data
        data_rows = []
        if index is None:
            item = self.root_item
        else:
            item = index.internalPointer()
        self._collect_all_data(item, data_rows)

        # Combine as tab-separated values (good for Excel / Office)
        lines = ["\t".join(headers)]
        for row in data_rows:
            lines.append("\t".join(row))

        text = "\n".join(lines)

        # Put to clipboard
        QApplication.clipboard().setText(text, QClipboard.Clipboard)

        # Support clipboard for X11 selection (optional)
        if QApplication.clipboard().supportsSelection():
            QApplication.clipboard().setText(text, QClipboard.Selection)

    def _collect_all_data(self, item, data_rows, parent_index=QModelIndex()):
        """Recursively collect data from all items in the tree"""
        # Skip the root item itself (it doesn't contain display data)
        if item != self.root_item:
            # Get data for this item
            row = []
            for c in range(self.columnCount()):
                # Create the index for this item and column
                if item.parent_item:
                    # Find this item's row position within its parent
                    row_position = item.parent_item.child_items.index(item)
                    # Create the index
                    index = self.createIndex(row_position, c, item)
                else:
                    # For top-level items
                    index = self.createIndex(0, c, item)

                text = self.data(index, Qt.DisplayRole)
                row.append("" if text is None else str(text))
            data_rows.append(row)

        # Recursively process all children
        for child_item in item.child_items:
            self._collect_all_data(child_item, data_rows)

class GatingHierarchyWidget(QWidget):
    def __init__(self, bus=None, mode=None, toolbar=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bus = bus
        self.mode = mode
        self.toolbar = toolbar
        self.data_for_cytometry_plots = None
        self.gating_hierarchy = None

        self.tree_view = QTreeView()
        self.tree_view.setWhatsThis(
            'The gates, each under its parent, with their statistics for the selected sample. Double-click a name'
            ' to rename the gate. Right-click for more, such as copying the statistics or customising a gate for '
            'this sample. Ctrl/Cmd + C copies the selected gate with the gates below it, and Ctrl/Cmd + V pastes '
            'them into the selected population. Ctrl/Cmd + C also puts the whole table on the clipboard as text.')
        self.model = DictTreeModel()
        self.tree_view.setModel(self.model)
        set_column_help(self.tree_view, {
            'Gate Name': 'The gate, under its parent gate. The root is every event of the sample.',
            'Events': 'Number of events inside the gate.',
            '%root': 'Events in the gate as a percentage of all events of the sample.',
            '%parent': 'Events in the gate as a percentage of the events in its parent gate.',
            'Conc [/uL]': 'Cells per microlitre of sample. Not calculated yet in this version, so it stays empty.',
        })

        self.tree_view.setSelectionBehavior(QTreeView.SelectRows)
        # self.tree_view.setSelectionMode(QTreeView.ExtendedSelection)  # Multi-select
        # self.tree_view.setSelectionBehavior(QTreeView.SelectItems)
        self.tree_view.setAccessibleName('Gating hierarchy')
        self.tree_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree_view.customContextMenuRequested.connect(self.show_context_menu)
        self.tree_view.doubleClicked.connect(self.on_double_clicked)

        # gate names customised for the current sample (per-sample custom gates)
        self._custom_gates = set()

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.tree_view)
        self.setLayout(layout)

        # Call header() on the tree_view instance
        header = self.tree_view.header()
        # Different resize modes for different columns
        header.setStretchLastSection(False)
        # Column 0: name
        self.tree_view.setColumnWidth(0, 250)
        header.setSectionResizeMode(0, QHeaderView.Interactive)
        # Column 1: event count
        self.tree_view.setColumnWidth(1, 60)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        # Column 1: % root
        self.tree_view.setColumnWidth(2, 60)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        # Column 3: % parent
        self.tree_view.setColumnWidth(3, 60)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        # Column 4: event concentration
        self.tree_view.setColumnWidth(4, 60)
        header.setSectionResizeMode(4, QHeaderView.Stretch)

        if self.bus is not None:
            self.bus.changedGatingHierarchy.connect(self.update_hierarchy)
            self.bus.histsStatsRecalculated.connect(self.update_data)
            self.bus.customGatesChanged.connect(self.on_custom_gates_changed)
            self.bus.booleanGateRequested.connect(self.on_boolean_gate_requested)

        # Install event filter on tree view
        self.tree_view.installEventFilter(self)

    @Slot(str, list)
    def on_custom_gates_changed(self, scope, names):
        """Track which gates are customised for the current sample in this scope,
        so the context menu offers Customise vs Revert/Adopt for each gate."""
        if scope != self.mode:
            return
        self._custom_gates = set(names or [])

    def eventFilter(self, obj, event):
        if obj == self.tree_view and event.type() == event.Type.KeyPress:
            if event.matches(QKeySequence.Copy):
                self.model.copy_hierarchy(None)
                if self.mode in COPY_PASTE_MODES:
                    self.copy_selected_gate()
                return True  # Event handled
            if event.matches(QKeySequence.Paste) and self.mode in COPY_PASTE_MODES:
                self.paste_into_selected_gate()
                return True
        return super().eventFilter(obj, event)

    def _selected_item(self):
        """The TreeItem of the selected row, or None."""
        rows = self.tree_view.selectionModel().selectedRows()
        return rows[0].internalPointer() if rows else None

    def copy_selected_gate(self):
        """Copy the selected gate and every gate below it, for pasting."""
        item = self._selected_item()
        if self.bus is not None and item is not None and item.name != 'root' and item.gate_type != 'Quadrant':
            self.bus.copyGatesRequested.emit(self.mode, [item.name], True)

    def paste_into_selected_gate(self):
        """Paste the copied gates into the selected population."""
        if self.bus is None:
            return
        item = self._selected_item()
        if item is None:
            self.bus.statusMessage.emit('Select the population to paste into first.')
        else:
            self.bus.pasteGatesRequested.emit(self.mode, item.name, -1)

    @Slot(str, str, str)
    def on_boolean_gate_requested(self, mode, gate_name, kind):
        if mode == self.mode and self.data_for_cytometry_plots:
            make_boolean_gate(self.data_for_cytometry_plots['gating'], self.bus, mode, gate_name, kind, parent=self)

    def _add_boolean_gate_actions(self, menu, item):
        """Actions to make a NOT or AND gate from a population, and to edit or
        delete one. A quadrant gate has none: its quadrants are the populations."""
        name, gate_type = item.name, item.gate_type
        if gate_type == 'QuadrantGate':
            return
        menu.addSeparator()
        for kind, text in ((NOT, f"New NOT Gate from '{name}'"), (AND, f"New AND Gate from '{name}'")):
            menu.addAction(text).triggered.connect(
                lambda _checked=False, kind=kind: self.bus.booleanGateRequested.emit(self.mode, name, kind))
        if gate_type == 'BooleanGate':
            gating = self.data_for_cytometry_plots['gating']
            if gating.get_gate(name).type != 'or':
                menu.addAction(f"Edit '{name}'").triggered.connect(
                    lambda: edit_boolean_gate(gating, self.bus, self.mode, name, parent=self))
            menu.addAction(f"Delete '{name}'").triggered.connect(
                lambda: delete_boolean_gate(gating, self.bus, self.mode, name, parent=self))

    def set_toolbar(self, toolbar):
        self.toolbar = toolbar

    def toggle(self):
        sizes = self.parent().sizes()
        if sizes[1] > 0:  # Panel is visible
            sizes[1] = 0  # Collapse
            self.toolbar.action_toggle_gating_hierarchy.setChecked(False)
        else:  # Panel is collapsed
            width = sizes[0] + sizes[1]
            sizes[0] = 0.7 * width
            sizes[1] = 0.3 * width
            self.toolbar.action_toggle_gating_hierarchy.setChecked(True)
        self.parent().setSizes(sizes)

    def show_context_menu(self, position):
        # Get the index at the click position
        index = self.tree_view.indexAt(position)

        if index.isValid():
            # Item was clicked - get item data
            item_name = self.model.data(index.siblingAtColumn(0), Qt.DisplayRole)

            # Create context menu
            menu = QMenu(self)
            copy_action = menu.addAction(f"Copy hierarchy statistics from {item_name} downwards")
            copy_action.triggered.connect(lambda : self.model.copy_hierarchy(index))
            if self.bus is not None and item_name:
                add_copy_paste_actions(menu, self.bus, self.mode, self.data_for_cytometry_plots, item_name)

            # Per-sample custom gates: customise this gate for the current sample,
            # or (if already customised) revert to / adopt as the shared template /
            # apply to every sample in the same folder.
            # A QuadrantGate's four quadrants are not gates in their own right —
            # FlowKit refuses to return them ("specify the owning QuadrantGate"),
            # and their geometry comes entirely from the parent's dividers — so
            # customise the parent instead of offering a dead action here.
            item = index.internalPointer()
            is_quadrant = getattr(item, 'gate_type', None) == 'Quadrant'
            if self.bus is not None and item_name and item_name != 'root' and not is_quadrant:
                menu.addSeparator()
                rename_action = menu.addAction(f"Rename '{item_name}'")
                rename_action.triggered.connect(lambda: self.rename_item(item_name))
                if item.gate_type == 'BooleanGate':
                    pass  # it follows the gates it refers to, which can be customised
                elif item_name in self._custom_gates:
                    revert_action = menu.addAction(f"Revert '{item_name}' to template")
                    revert_action.triggered.connect(
                        lambda: self.bus.revertGateRequested.emit(self.mode, item_name))
                    adopt_action = menu.addAction(f"Adopt '{item_name}' custom gate as template")
                    adopt_action.triggered.connect(
                        lambda: self.bus.adoptGateRequested.emit(self.mode, item_name))
                    group_action = menu.addAction(f"Apply '{item_name}' custom gate to this sample's group")
                    group_action.triggered.connect(
                        lambda: self.bus.applyGateToGroupRequested.emit(self.mode, item_name))
                else:
                    customise_action = menu.addAction(f"Customise '{item_name}' for this sample")
                    customise_action.triggered.connect(
                        lambda: self.bus.customiseGateRequested.emit(self.mode, item_name))
            if self.bus is not None and item_name and item_name != 'root':
                self._add_boolean_gate_actions(menu, item)

        # todo add delete, should be integrated with delete menus on plots
        #
        # if index.isValid():
        #     # Item was clicked - get item data
        #     path = self.model.data(index.siblingAtColumn(2), Qt.DisplayRole)
        #     sample_name = str(Path(path).stem)
        #     # Add title to menu
        #     title_action = QAction(f"Actions for: {sample_name}", self)
        #     title_action.setEnabled(False)  # Make it non-clickable
        #     menu.addAction(title_action)
        #
        #     delete_action = QAction(f"Delete", self)
        #     delete_action.triggered.connect(lambda: self.delete_item(index))
        #     menu.addAction(delete_action)
        #
        #
        # # Show the menu at cursor position

        if index.isValid():
            menu.exec(self.tree_view.viewport().mapToGlobal(position))

    def on_double_clicked(self, index):
        """Double-click a gate's name to rename it, as on the plots. Root and
        the four quadrants of a QuadrantGate (not gates in their own right)
        are not renamable."""
        if self.bus is None or index.column() != 0:
            return
        item = index.internalPointer()
        if item is None or item.name == 'root' or getattr(item, 'gate_type', None) == 'Quadrant':
            return
        self.rename_item(item.name)

    def rename_item(self, item_name):
        """Rename a gate through the same path as the plot gate labels, so the
        plots, the spectral model and other views follow the new name."""
        gating = self.data_for_cytometry_plots['gating']
        gate_names = ['root'] + [g[0] for g in gating.get_gate_ids()]
        dlg = LabelEditDialog(item_name, existing_names=gate_names, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            new_name = dlg.getText()
            if new_name.strip():
                rename_gate_in_experiment(gating, self.data_for_cytometry_plots, self.bus,
                                          self.mode, item_name, new_name)

    def delete_item(self, index):
        item_name = self.model.data(index.siblingAtColumn(0), Qt.DisplayRole)
        reply = QMessageBox.question(self, "Delete", f"Are you sure you want to delete {item_name}?",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            QMessageBox.information(self, "Deleted", f"Deleted: {item_name}")

    def init_data(self, data_for_cytometry_plots):
        self.data_for_cytometry_plots = data_for_cytometry_plots
        if self.data_for_cytometry_plots['gating']:
            self.update_hierarchy(mode=self.mode)

    @Slot(str, str)
    def update_hierarchy(self, mode=None, top_gate_id=None):
        if mode == self.mode:
            if self.data_for_cytometry_plots is None or self.data_for_cytometry_plots['gating'] is None:
                return
            self.gating_hierarchy = self.data_for_cytometry_plots['gating'].get_gate_hierarchy(output='dict')
            self.model.descriptions = boolean_gates.descriptions(self.data_for_cytometry_plots['gating'])
            self.model.set_dict(self.gating_hierarchy, self.data_for_cytometry_plots['statistics'])
            self.tree_view.expandAll()
            logger.info(f'GatingTree {self.mode}: hierarchy refreshed')

    @Slot(str)
    def update_data(self, mode):
        if mode == self.mode:
            if self.data_for_cytometry_plots is None:
                return
            self.model.update_statistics(self.data_for_cytometry_plots['statistics'])
            logger.info(f'GatingTree {self.mode} updated stats')


if __name__ == "__main__":
    import sys
    from honeychrome.controller import Controller

    class MainWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.gating_tree = GatingHierarchyWidget(mode='raw')
            self.setCentralWidget(self.gating_tree)

            self.setWindowTitle("Gating Tree Viewer")
            self.resize(600, 800)

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()

    kc = Controller()
    base_directory = Path.home() / 'spectral_cytometry'
    experiment_name = base_directory / '20240620 Spectral Symposium-poor cell unmixed'
    experiment_path = experiment_name.with_suffix('.kit')
    kc.load_experiment(experiment_path) # note this loads first sample too and runs calculate all histograms and statistics

    # note every time tab is changed (or every time plots or transforms changed), calculate all histograms and statistics
    kc.set_mode('Raw Data')
    kc.initialise_data_for_cytometry_plots()
    kc.calculate_lookup_tables()  # (re)create all lookup tabels

    window.gating_tree.init_data(kc.data_for_cytometry_plots)

    kc.load_sample(kc.experiment.samples['raw_samples'][0])
    window.gating_tree.update_data('raw')


    sys.exit(app.exec())



