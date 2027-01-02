"""Making, editing and deleting NOT and AND gates from the hierarchy and the plots."""
from types import SimpleNamespace

import flowkit as fk
import pytest
from flowkit import gates
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QMenu, QMessageBox

from honeychrome.controller_components import boolean_gates as bg
from honeychrome.controller_components.functions import define_quad_gates, define_range_gate
from honeychrome.controller_components.transform import Transform
from honeychrome.view_components import gating_hierarchy_widget as ghw
from honeychrome.view_components.boolean_gate_dialog import INSIDE, OUTSIDE, BooleanGateDialog
from honeychrome.view_components.event_bus import EventBus
from honeychrome.view_components.regions_of_interest import exec_gate_menu, rename_gate_in_experiment


@pytest.fixture
def gating():
    transforms = {channel: Transform() for channel in 'AB'}
    gs = fk.GatingStrategy()

    def add(name, channel, path):
        gs.add_gate(gates.RectangleGate(name, dimensions=[define_range_gate(0.2, 0.8, channel, transforms)]), path)

    add('Cells', 'A', ('root',))
    add('T', 'B', ('root', 'Cells'))
    add('B', 'B', ('root', 'Cells'))
    add('Treg', 'A', ('root', 'Cells', 'T'))
    dividers, quadrants = define_quad_gates(0.5, 0.5, 'A', 'B', transforms)
    gs.add_gate(gates.QuadrantGate('Q', dividers, quadrants), ('root', 'Cells'))
    return gs


class _Menu(QMenu):
    last = None

    def exec(self, *_args):
        _Menu.last = self


@pytest.fixture
def tree(qtbot, gating, monkeypatch):
    monkeypatch.setattr(ghw, 'QMenu', _Menu)
    widget = ghw.GatingHierarchyWidget(bus=EventBus(), mode='unmixed')
    qtbot.addWidget(widget)
    widget.resize(500, 600)
    widget.init_data({'gating': gating, 'statistics': {}, 'plots': []})
    return widget


def menu_for(tree, name):
    index = tree.model.match(tree.model.index(0, 0), Qt.DisplayRole, name, 1,
                             Qt.MatchRecursive | Qt.MatchExactly)[0]
    tree.show_context_menu(tree.tree_view.visualRect(index).center())
    return {a.text(): a for a in _Menu.last.actions() if not a.isSeparator()}


def accept_with(monkeypatch, change=lambda dialog: None):
    """Answer the next dialogs with OK after ``change(dialog)``."""
    def answer(dialog):
        change(dialog)
        assert dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
        dialog.validate_and_accept()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(BooleanGateDialog, 'exec', answer)


def test_not_gate_from_the_hierarchy(tree, gating, monkeypatch):
    accept_with(monkeypatch)
    announced = []
    tree.bus.changedGatingHierarchy.connect(lambda *args: announced.append(args))
    menu_for(tree, 'T')["New NOT Gate from 'T'"].trigger()
    assert gating.find_matching_gate_paths('Not T') == [('root', 'Cells')]
    assert bg.members(gating.get_gate('Not T')) == [('T', False)]
    assert announced == [('unmixed', 'Not T')]
    index = tree.model.match(tree.model.index(0, 0), Qt.DisplayRole, 'Not T', 1, Qt.MatchRecursive)[0]
    assert tree.model.data(index, Qt.ToolTipRole) == 'Events outside "T"'


def test_and_gate_needs_a_second_population(qtbot, gating):
    dialog = BooleanGateDialog(gating, [('T', True)])
    qtbot.addWidget(dialog)
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not ok.isEnabled()
    dialog.items['A+ B+'].setCheckState(INSIDE, Qt.Checked)
    assert ok.isEnabled()
    assert dialog.gate_name() == 'T and A+ B+'
    assert dialog.parent_gate() == 'Cells'
    dialog.items['A+ B+'].setCheckState(OUTSIDE, Qt.Checked)
    assert dialog.items['A+ B+'].checkState(INSIDE) == Qt.Unchecked
    assert dialog.chosen() == [('T', True), ('A+ B+', False)]
    assert dialog.summary.text() == 'Events inside "T" and outside "A+ B+", within "Cells".'


def test_a_typed_name_and_a_chosen_parent_are_kept(qtbot, gating):
    dialog = BooleanGateDialog(gating, [('T', False)])
    qtbot.addWidget(dialog)
    dialog.name_edit.setText('Mine')
    dialog.name_edit.textEdited.emit('Mine')
    dialog.parent_combo.setCurrentText('root')
    dialog.parent_combo.activated.emit(1)
    dialog.items['B'].setCheckState(OUTSIDE, Qt.Checked)
    assert (dialog.gate_name(), dialog.parent_gate()) == ('Mine', 'root')


def test_a_quadrant_gate_offers_its_quadrants_only(tree):
    assert not any('NOT' in text for text in menu_for(tree, 'Q'))
    assert "New NOT Gate from 'A+ B+'" in menu_for(tree, 'A+ B+')


def test_editing(tree, gating, monkeypatch):
    bg.add_boolean_gate(gating, 'Not T', [('T', False)])
    bg.add_boolean_gate(gating, 'Both', [('Not T', True), ('B', True)])
    tree.update_hierarchy('unmixed')

    def change(dialog):
        assert 'Both' not in dialog.items and 'Not T' not in dialog.items
        assert dialog.chosen() == [('T', False)]
        dialog.items['B'].setCheckState(OUTSIDE, Qt.Checked)
    accept_with(monkeypatch, change)
    actions = menu_for(tree, 'Not T')
    assert not any('Customise' in text for text in actions)
    actions["Edit 'Not T'"].trigger()
    assert bg.members(gating.get_gate('Not T')) == [('T', False), ('B', False)]


def test_deleting_refuses_a_gate_in_use(tree, gating, monkeypatch):
    bg.add_boolean_gate(gating, 'Not T', [('T', False)])
    bg.add_boolean_gate(gating, 'Both', [('Not T', True), ('B', True)])
    tree.update_hierarchy('unmixed')
    shown = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: shown.append(args[-1]))
    menu_for(tree, 'Not T')["Delete 'Not T'"].trigger()
    assert '"Not T" is used by "Both"' in shown[0]
    menu_for(tree, 'Both')["Delete 'Both'"].trigger()
    menu_for(tree, 'Not T')["Delete 'Not T'"].trigger()
    assert not {'Both', 'Not T'} & {name for name, _ in gating.get_gate_ids()}


def test_renaming_a_gate_above_a_member(gating):
    bg.add_boolean_gate(gating, 'Not Treg', [('Treg', False)])
    rename_gate_in_experiment(gating, {'plots': []}, None, 'unmixed', 'Cells', 'Leukocytes')
    assert gating.get_gate('Not Treg').gate_refs[0]['path'] == ('root', 'Leukocytes', 'T')


def test_menu_of_a_gate_on_a_plot(tree, gating, monkeypatch):
    class Label:
        bus, mode, gate_name, current_sample_id = tree.bus, 'unmixed', 'T', 's'
        plot = SimpleNamespace(data_for_cytometry_plots=tree.data_for_cytometry_plots)
        parent_roi = SimpleNamespace(vb=SimpleNamespace(parent=lambda: Label.plot))

        def is_customised(self):
            return False

    accept_with(monkeypatch)
    menu = _Menu()
    exec_gate_menu(menu, Label(), None)
    exec_gate_menu(menu, Label(), None)
    texts = [a.text() for a in menu.actions()]
    assert texts.count("New NOT Gate from 'T'") == 1
    next(a for a in menu.actions() if a.text() == "New NOT Gate from 'T'").trigger()
    assert 'Not T' in {name for name, _ in gating.get_gate_ids()}
