"""The Import/Setup page of Automated Gating: the choice between making gates
from marker names, importing them and loading a model, and the page that makes
them from marker names."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import honeychrome

sys.path.insert(0, str(Path(honeychrome.__file__).parent / 'bundled_plugins'))
import ag_builder  # noqa: E402
import ag_marker_panel as mp  # noqa: E402
from ag_widgets import WrapRow  # noqa: E402

ag_builder._ensure_qt_imports()

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QMessageBox, QPushButton  # noqa: E402

HUMAN = ['Viability', 'CD45', 'CD3', 'CD19', 'CD14', 'CD16', 'CD56', 'CD4', 'CD8', 'CD45RA',
         'CCR7', 'CD27', 'CD38', 'CD20', 'HLA-DR', 'PD-1', 'TCR Va7.2']
MOUSE = ['Viability', 'CD45', 'CD11b', 'CD3', 'CD4', 'CD8', 'CD19', 'CD64', 'Ly6C', 'Ly6G']


def panel_map(markers):
    return {m: m for m in ['FSC-A', 'FSC-H', 'SSC-A', *markers]}


@pytest.fixture
def panel(qtbot):
    gates = []
    p = mp.MarkerGatesPanel(lambda: panel_map(HUMAN), lambda: ['Raw/Donor 1.fcs'], lambda: gates)
    qtbot.addWidget(p)
    p.gates = gates
    p.open()
    return p


def item(panel, name):
    return next(i for i in mp._items(panel.tree_types) if i.text(0) == name)


def shown(panel):
    return {i.text(0) for i in mp._items(panel.tree_types) if not i.isHidden()}


@pytest.fixture
def page(qtbot):
    from honeychrome.view_components.event_bus import EventBus
    pnn = ['FSC-A', 'FSC-H', 'SSC-A'] + [f'Dye {i}-A' for i in range(len(HUMAN))]
    controller = SimpleNamespace(
        experiment=SimpleNamespace(
            settings={'unmixed': {'event_channels_pnn': pnn,
                                  'fluorescence_channel_ids': list(range(3, len(pnn)))}},
            process={'spectral_model': [{'label': c, 'antigen': a}
                                        for c, a in zip(pnn[3:], HUMAN)]},
            samples={'all_samples': {'Raw/Donor 1.fcs': 'Donor 1'}}),
        experiment_dir=None, current_sample_path=None, unmixed_transformations={},
        unmixed_event_data=None, unmixed_gating=None)
    tab = ag_builder.HierarchyTab(ag_builder.GatingModelState(), EventBus(), controller,
                                  tf=SimpleNamespace(objects={}, params=lambda: {}))
    qtbot.addWidget(tab)
    tab.resize(1200, 800)
    tab.show()
    tab.refresh()
    return tab


# -- ticking populations ------------------------------------------------------

def test_ticking_a_population_ticks_those_it_is_gated_from(panel):
    item(panel, 'Plasmablast').setCheckState(0, Qt.Checked)
    ticked = {i.text(0) for i in mp._items(panel.tree_types) if i.checkState(0) == Qt.Checked}
    assert {'Cells', 'Single cells', 'Viable cells', 'Leukocyte', 'B cell', 'Plasmablast'} <= ticked
    assert 'T cell' not in ticked
    panel._update_plan()
    assert panel._built is not None and panel.btn_replace.isEnabled()


def test_unticking_a_population_unticks_those_below_it(panel):
    panel.tick(['CD4 Tconv EM', 'CD8', 'B cell'])
    item(panel, 'T cell').setCheckState(0, Qt.Unchecked)
    assert not {'T cell', 'CD4', 'CD8', 'CD4 Tconv EM'} & set(panel._ticked)
    assert {'Leukocyte', 'B cell'} <= set(panel._ticked)


def test_select_all_makes_every_population_of_the_panel(panel):
    panel.btn_all.click()
    assert panel._ticked == [r['cell_type'] for r in panel._offered]
    panel._update_plan()
    assert all(r.get('gate') for r in panel._built['plan'])
    panel.btn_none.click()
    assert panel._ticked == []


def test_select_all_after_a_search_takes_what_was_found(panel):
    panel.filter_bar.search.setText('NK')
    assert 'Leukocyte' in shown(panel) and 'T cell' not in shown(panel)
    panel.btn_all.click()
    assert {'NK', 'Leukocyte', 'Cells'} <= set(panel._ticked)
    assert 'T cell' not in panel._ticked


def test_each_species_keeps_its_selection(qtbot):
    p = mp.MarkerGatesPanel(lambda: panel_map(HUMAN + MOUSE), lambda: [], lambda: [])
    qtbot.addWidget(p)
    p.open()
    first = p.species()
    p.tick(['CD8'])
    kept = list(p._ticked)
    p.cb_species.setCurrentIndex(1 - p.cb_species.currentIndex())
    assert p.species() != first and p._ticked == []
    p.cb_species.setCurrentIndex(1 - p.cb_species.currentIndex())
    assert p._ticked == kept


def test_opening_the_page_again_keeps_the_selection(panel):
    panel.tick(['CD8'])
    kept = list(panel._ticked)
    panel.open()
    assert panel._ticked == kept


# -- the gates that will be made ----------------------------------------------

@pytest.mark.parametrize('text, signs', [
    ('CD3+ CD19-', 'CD3+;CD19-'),
    ('CD3+,CD19- ; CD4+', 'CD3+;CD19-;CD4+'),
    ('CD38hi CD27+ CD20dim HLA-DR-', 'CD38hi;CD27+;CD20dim;HLA-DR-'),
    ('TCR Va7.2+ CD161+', 'TCR Va7.2+;CD161+'),
    ('', '')])
def test_markers_are_read_from_what_was_typed(text, signs):
    assert mp.signs_from_text(text) == signs


def test_markers_of_a_population_can_be_changed(panel):
    panel.tick(['CD8'])
    panel._update_plan()
    row = next(i for i in mp._items(panel.tree_plan) if i.text(0) == 'CD8')
    assert row.flags() & Qt.ItemIsEditable
    row.setText(1, 'CD8+')
    panel._update_plan()
    made = next(r for r in panel._built['plan'] if r['population'] == 'CD8')
    assert made['gate_markers'] == 'CD8+' and made['gate']


def test_unreadable_markers_are_put_back(panel, monkeypatch):
    told = []
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: told.append(a[-1]))
    panel.tick(['CD8'])
    panel._update_plan()
    next(i for i in mp._items(panel.tree_plan) if i.text(0) == 'CD8').setText(1, 'CD8')
    panel._update_plan()
    row = next(i for i in mp._items(panel.tree_plan) if i.text(0) == 'CD8')
    assert told and row.text(1) == 'CD8+ CD4-'


def test_scatter_gates_have_no_markers_to_change(panel):
    panel.tick(['CD8'])
    panel._update_plan()
    row = next(i for i in mp._items(panel.tree_plan) if i.text(0) == 'Cells')
    assert not row.flags() & Qt.ItemIsEditable


def test_a_population_of_ones_own_goes_below_the_chosen_one(panel):
    panel.tick(['CD8'])
    panel._update_plan()
    panel.cb_parent.setCurrentIndex(next(
        i for i in range(panel.cb_parent.count()) if panel.cb_parent.itemText(i).strip() == 'CD8'))
    panel.ed_name.setText('Va7.2 CD8')
    panel.ed_markers.setText('TCR Va7.2+ PD-1-')
    panel.btn_own.click()
    panel._update_plan()
    made = next(r for r in panel._built['plan'] if r['population'] == 'Va7.2 CD8')
    assert made['path'].endswith('CD8 > Va7.2 CD8') and made['gate']


def test_the_marker_being_typed_is_completed(panel):
    completer = panel.ed_markers.completer()
    assert completer.splitPath('PD-1+ CD4') == ['CD4']
    assert completer.splitPath('TCR V') == ['TCR V']


def test_gates_are_added_only_to_a_model_that_has_some(panel):
    panel.tick(['CD8'])
    panel._update_plan()
    assert panel.btn_add.isHidden() and panel.btn_replace.text() == 'Make the gates'
    panel.gates.append('Cells')
    panel.open()
    panel._update_plan()
    assert not panel.btn_add.isHidden() and panel.btn_replace.text() == 'Replace the gates'


# -- the three ways to get gates ----------------------------------------------

def test_the_page_starts_with_marker_names(page):
    assert page.source() == 'markers'
    assert page.marker_panel.isVisible() and page.marker_panel._offered
    assert not page.btn_flowjo.isVisible() and not page.btn_load_model.isVisible()


def test_only_the_options_of_the_chosen_way_are_shown(page):
    page.source_buttons['import'].click()
    assert page.btn_flowjo.isVisible() and page.btn_import.isVisible()
    assert not page.marker_panel.isVisible() and not page.btn_load_model.isVisible()
    assert not page.flowjo_panel.isVisible() and not page.btn_refresh.isVisible()
    page.source_buttons['model'].click()
    assert page.btn_load_model.isVisible() and not page.model_panel.isVisible()
    assert not page.btn_flowjo.isVisible()


def test_making_gates_opens_their_list(page):
    page.marker_panel.btn_all.click()
    page.marker_panel._update_plan()
    page.marker_panel.btn_replace.click()
    assert page.state.gate_definitions
    assert page.toolbox.currentIndex() == page._page_gates
    assert page.tree.topLevelItemCount() == page.state.n_gates()
    page.source_buttons['import'].click()
    page.show_source()
    assert page.btn_refresh.isVisible()


def test_a_model_with_gates_opens_at_its_gates(page):
    page.marker_panel.tick(['CD8'])
    page.marker_panel._update_plan()
    page.marker_panel.btn_replace.click()
    page.show_source('markers')
    page._opened = False
    page.refresh()
    assert page.toolbox.currentIndex() == page._page_gates


# -- narrow windows -----------------------------------------------------------

def test_a_row_of_buttons_wraps_and_hides_none(qtbot):
    buttons = [QPushButton(f'Button number {i}') for i in range(6)]
    row = WrapRow(*buttons)
    qtbot.addWidget(row)
    wide = row.sizeHint().width()
    assert row.heightForWidth(wide) == row.sizeHint().height()
    narrow = buttons[0].sizeHint().width() * 2 + 10
    row.resize(narrow, row.heightForWidth(narrow))
    row.show()
    assert row.height() > 2 * buttons[0].height()
    assert all(row.rect().contains(b.geometry()) for b in buttons)
    buttons[1].hide()
    buttons[2].hide()
    assert row.heightForWidth(narrow) < row.height()


def test_the_gate_buttons_stay_in_view_in_a_narrow_window(page, qtbot):
    page.toolbox.setCurrentIndex(page._page_gates)
    page.resize(640, 800)
    qtbot.wait(20)
    area = next(p for p in _parents(page.btn_delete) if p.metaObject().className() == 'QScrollArea')
    for b in (page.btn_add, page.btn_advanced, page.btn_rename, page.btn_delete):
        right = b.mapTo(area.viewport(), b.rect().topRight()).x()
        assert right <= area.viewport().width(), b.text()


def _parents(widget):
    while widget is not None:
        yield widget
        widget = widget.parentWidget()
