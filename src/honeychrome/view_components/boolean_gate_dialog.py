"""Making, editing and deleting NOT and AND gates from the gating hierarchy and the plots."""
from flowkit import gates
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from honeychrome.controller_components import boolean_gates
from honeychrome.view_components.help_notes import set_column_help

NOT, AND = 'not', 'and'
POPULATION, INSIDE, OUTSIDE = range(3)


class BooleanGateDialog(QDialog):
    """Choose the gates that the events of a NOT or AND gate are inside or outside.

    gating  : FlowKit GatingStrategy, which the dialog only reads.
    chosen  : [(gate name, inside)] ticked at first.
    editing : name of the gate to edit; None to make a new one.
    """

    def __init__(self, gating, chosen, editing=None, parent=None):
        super().__init__(parent)
        self.gating = gating
        self.editing = editing
        self.setWindowTitle(f"Edit '{editing}'" if editing else 'New NOT or AND Gate')
        self.resize(460, 480)

        self.name_edit = QLineEdit(editing or '')
        self.name_edit.setReadOnly(bool(editing))
        self.name_edit.setToolTip('The name of the gate in the hierarchy.' if not editing else
                                  'To rename the gate, double-click its name in the hierarchy.')
        self._named_by_user = bool(editing)
        self.name_edit.textEdited.connect(self._on_name_edited)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(['Population', 'Inside', 'Outside'])
        self.tree.setWhatsThis('The gates to combine. Tick Inside for a gate that the events must be in, and Outside '
                               'for one that they must not be in. Leave the others empty.')
        set_column_help(self.tree, {
            'Population': 'The gates of the experiment, each under its parent.',
            'Inside': 'Keep only events that are in this gate.',
            'Outside': 'Keep only events that are not in this gate.',
        })
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(POPULATION, QHeaderView.Stretch)
        for column in (INSIDE, OUTSIDE):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.items = {}
        self._fill_tree(dict(chosen))
        self.tree.itemChanged.connect(self._on_item_changed)

        self.parent_combo = QComboBox()
        self.parent_combo.setToolTip('The gate that the new population belongs to. Its events are the 100% of %parent, '
                                     'and events outside it are left out.')
        self._parent_by_user = gating._get_gate_node(editing).parent.name if editing else None
        self.parent_combo.activated.connect(self._on_parent_chosen)

        self.summary = QLabel()
        self.summary.setWordWrap(True)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.validate_and_accept)
        self.buttons.rejected.connect(self.reject)

        form = QFormLayout()
        form.addRow('Name', self.name_edit)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.tree)
        below = QFormLayout()
        below.addRow('Parent', self.parent_combo)
        layout.addLayout(below)
        layout.addWidget(self.summary)
        layout.addWidget(self.buttons)
        self._refresh()

    def _fill_tree(self, chosen):
        available = set(boolean_gates.available_members(self.gating, self.editing))

        def add(node, parent_item):
            is_container = isinstance(node.gate, gates.QuadrantGate)
            if node.name not in available and not is_container:
                return  # the gate being edited, or one that depends on it
            item = QTreeWidgetItem(parent_item, [node.name])
            if not is_container:
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                inside = chosen.get(node.name)
                item.setCheckState(INSIDE, Qt.Checked if inside is True else Qt.Unchecked)
                item.setCheckState(OUTSIDE, Qt.Checked if inside is False else Qt.Unchecked)
                self.items[node.name] = item
            for child in node.children:
                add(child, item)

        for node in self.gating._gate_tree.children:
            add(node, self.tree.invisibleRootItem())
        self.tree.expandAll()
        for name in chosen:
            if name in self.items:
                self.tree.scrollToItem(self.items[name])
                break

    def chosen(self) -> list:
        """[(gate name, inside)] of the ticked gates, in hierarchy order."""
        return [(name, item.checkState(INSIDE) == Qt.Checked) for name, item in self.items.items()
                if Qt.Checked in (item.checkState(INSIDE), item.checkState(OUTSIDE))]

    def gate_name(self) -> str:
        return self.name_edit.text().strip().replace('/', '∕')  # slash not allowed by flowkit

    def parent_gate(self) -> str:
        return self.parent_combo.currentText()

    def _on_item_changed(self, item, column):
        if column in (INSIDE, OUTSIDE) and item.checkState(column) == Qt.Checked:
            self.tree.blockSignals(True)
            item.setCheckState(OUTSIDE if column == INSIDE else INSIDE, Qt.Unchecked)
            self.tree.blockSignals(False)
        self._refresh()

    def _on_name_edited(self, text):
        self._named_by_user = bool(text.strip())

    def _on_parent_chosen(self, _index):
        self._parent_by_user = self.parent_gate()
        self._refresh()

    def _refresh(self):
        chosen = self.chosen()
        parents = boolean_gates.available_parents(self.gating, chosen)
        if self.editing and self._parent_by_user not in parents:
            current = self.gating._get_gate_node(self.editing).parent.name
            if current == self._parent_by_user:
                parents.append(current)  # a gate may have been placed elsewhere on purpose
        self.parent_combo.clear()
        self.parent_combo.addItems(parents)
        if self._parent_by_user in parents:
            self.parent_combo.setCurrentText(self._parent_by_user)

        complete = any(not inside for _, inside in chosen) or len(chosen) > 1
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(complete)
        if complete:
            text = boolean_gates.describe(chosen)
            parent = self.parent_gate()
            self.summary.setText(f'{text}.' if parent == boolean_gates.ROOT else f'{text}, within "{parent}".')
        else:
            self.summary.setText('Tick Outside for at least one gate (NOT), or Inside for at least two (AND).')
        if not self._named_by_user:
            self.name_edit.setText(boolean_gates.suggested_name(self.gating, chosen) if chosen else '')

    def validate_and_accept(self):
        name = self.gate_name()
        if not name:
            QMessageBox.warning(self, 'Name needed', 'Give the gate a name.')
        elif not self.editing and (name == boolean_gates.ROOT or self.gating.find_matching_gate_paths(name)):
            QMessageBox.warning(self, 'Name in use', f'"{name}" already exists.')
        else:
            self.accept()


def _announce(bus, mode, gate_name):
    if bus is not None:
        bus.updateSourceChildGates.emit(mode, gate_name)
        bus.changedGatingHierarchy.emit(mode, gate_name)


def make_boolean_gate(gating, bus, mode, gate_name, kind, parent=None):
    """Ask for a NOT or AND gate that starts from ``gate_name``, and add it."""
    dialog = BooleanGateDialog(gating, [(gate_name, kind == AND)], parent=parent)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        name = dialog.gate_name()
        boolean_gates.add_boolean_gate(gating, name, dialog.chosen(), dialog.parent_gate())
        _announce(bus, mode, name)


def edit_boolean_gate(gating, bus, mode, gate_name, parent=None):
    """Ask for a new definition of a NOT or AND gate, and apply it."""
    gate = gating.get_gate(gate_name)
    dialog = BooleanGateDialog(gating, boolean_gates.members(gate), editing=gate_name, parent=parent)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        boolean_gates.update_boolean_gate(gating, gate_name, dialog.chosen(), dialog.parent_gate())
        _announce(bus, mode, gate_name)


def delete_boolean_gate(gating, bus, mode, gate_name, parent=None):
    """Delete a NOT or AND gate, unless another one refers to it."""
    try:
        parent_gate = boolean_gates.remove_boolean_gate(gating, gate_name)
    except boolean_gates.GateInUseError as error:
        QMessageBox.warning(parent, 'Gate in use', str(error))
        return
    _announce(bus, mode, parent_gate)
