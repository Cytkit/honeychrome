"""The Import/Setup page of Automated Gating: the choice between making gates
from marker names, importing them and loading a model, and the page that makes
them from marker names."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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


# -- several markers on one channel ---------------------------------------------

def test_choosing_the_sign_between_stacked_markers_offers_their_populations(qtbot):
    markers = [m for m in HUMAN if m not in ('CD4', 'CD8', 'CD14', 'CD20')] + ['CD8-CD14', 'CD4-CD20']
    p = mp.MarkerGatesPanel(lambda: panel_map([]) | {f'Dye {m}': m for m in markers},
                            lambda: [], lambda: [])
    qtbot.addWidget(p)
    p.open()
    assert 'CD8' not in shown(p) and p.lbl_stacked.text() == 'No channel with several markers'
    chosen = []
    p.separatorChanged.connect(chosen.append)
    p.cb_separator.setCurrentIndex(p.cb_separator.findData('-'))
    assert chosen == ['-'] and {'CD4', 'CD8'} <= shown(p)
    assert p.lbl_stacked.text() == '2 channels with several markers'
    assert 'CD4 and CD20' in p.lbl_stacked.toolTip()


def test_the_sign_is_kept_and_used_for_the_panel(page):
    combo = page.marker_panel.cb_separator
    assert combo.currentData() == '_'
    labels = page.controller.experiment.process['spectral_model']
    labels[0]['antigen'] = 'CD4/IgM'
    try:
        combo.setCurrentIndex(combo.findData('/'))
        assert ag_builder.stacked_separator() == '/'
        assert ag_builder._marker_labels(page.controller)[labels[0]['label']] == 'CD4_IgM'
    finally:
        combo.setCurrentIndex(combo.findData('_'))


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


# -- axis transforms of a model made from marker names -----------------------------

def _transform(width):
    from honeychrome.controller_components.transform import Transform
    tr = Transform(scale_t=4194304, logicle_w=width)
    tr.set_transform(id=1, limits=[-1000., 4194304.])
    return tr


def _events(seed, n=4000):
    r = np.random.default_rng(seed)
    x = np.where(r.random(n) < .4, r.normal(9000, 2500, n), r.normal(0, 900, n))
    return np.column_stack([x, x, r.uniform(3000, 9000, n)]).astype(np.float32)


CHANNELS = ['default', 'tuned', 'bright']


@pytest.fixture
def worker(monkeypatch):
    def load(_dir, key, _snap, **_):
        x = _events(int(key))
        return {'unmixed': x, 'n_events_file': len(x), 'n_events_kept': len(x), 'af_profiles': []}

    monkeypatch.setattr(ag_builder, 'load_unmixed', load)
    gate = {'gate_name': 'g', 'gate_type': '1dsep', 'gate_marker_x': 'default', 'gate_marker_y': None,
            'parent_gate': None, 'parent_popul': 'root', 'algorithm': 'mixture', 'gate_param': {},
            'populations': {'g+': {'label': 'g+', 'region': 'above'}}, 'stats_parent': {},
            'origin_gate': None}

    def make(**kwargs):
        transforms = {c: _transform(.9 if c == 'tuned' else .5) for c in CHANNELS}
        return ag_builder._TrainingWorker('', ['1', '2'], None, [gate], CHANNELS, transforms, 0, 0, 1,
                                          **kwargs)
    return make


def test_training_sets_the_widths_nobody_has_set(worker):
    untouched, w = worker(), worker(auto_transform=True)
    assert untouched._execute()['widths'] == {}
    out = w._execute()
    assert list(out['widths']) == ['default'] and out['widths_skipped'] == ['bright']
    width = out['widths']['default']['logicle_w']
    assert .5 < width < 2.25 and w._transforms['default'].logicle_w == width
    assert w._transforms['tuned'].logicle_w == .9
    cut = next(iter(out['boundaries']['g'].values()))['threshold_x']
    raw = w._transforms['default'].xform.inverse(np.array([cut]))[0]
    assert 1500 < raw < 6000


def test_dead_cells_do_not_set_the_widths(monkeypatch):
    """Dead cells and debris throw a marker far below zero; the widths come from
    the viable cells, and the viability axis from the cells before that gate."""
    channels = ['FSC-A', 'SSC-A', 'L-D', 'CD4']

    def load(_dir, key, _snap, **_):
        r = np.random.default_rng(int(key))
        live, dead, debris = 6000, 1500, 1500
        x = np.vstack([
            np.column_stack([r.normal(120e3, 12e3, live), r.normal(60e3, 8e3, live), r.normal(0, 400, live),
                             np.where(r.random(live) < .3, r.normal(3e4, 5e3, live), r.normal(0, 500, live))]),
            np.column_stack([r.normal(110e3, 15e3, dead), r.normal(65e3, 9e3, dead), r.normal(1e5, 2e4, dead),
                             r.normal(-6e4, 1e4, dead)]),
            np.column_stack([r.normal(12e3, 4e3, debris), r.normal(9e3, 3e3, debris), r.normal(0, 400, debris),
                             r.normal(-3e4, 1e4, debris)])]).astype(np.float32)
        return {'unmixed': x, 'n_events_file': len(x), 'n_events_kept': len(x), 'af_profiles': []}

    monkeypatch.setattr(ag_builder, 'load_unmixed', load)

    def gate(name, kind, x, y, parent, pop, region, algorithm):
        return {'gate_name': name, 'gate_type': kind, 'gate_marker_x': x, 'gate_marker_y': y,
                'parent_gate': parent, 'parent_popul': parent or 'root', 'algorithm': algorithm, 'gate_param': {},
                'populations': {pop: {'label': pop, 'region': region}}, 'stats_parent': {}, 'origin_gate': None}

    gates = [gate('Cells', 'free', 'FSC-A', 'SSC-A', None, 'Cells', 'inside', 'cells'),
             gate('Viable cells', '1dsep', 'L-D', None, 'Cells', 'Viable cells', 'below', 'mixture'),
             gate('CD4', '1dsep', 'CD4', None, 'Viable cells', 'CD4', 'above', 'mixture')]
    gates[2]['populations']['CD4']['anchor'] = True

    def scatter():
        from honeychrome.controller_components.transform import Transform
        tr = Transform(scale_t=262144)
        tr.set_transform(id=0, limits=[0., 1.])
        return tr

    def widths(chosen):
        transforms = {'FSC-A': scatter(), 'SSC-A': scatter(), 'L-D': _transform(.5), 'CD4': _transform(.5)}
        w = ag_builder._TrainingWorker('', ['1', '2'], None, chosen, channels, transforms, 0, 0, 1,
                                       auto_transform=True, viability=['L-D'])
        out = w._execute()
        return {ch: p['logicle_w'] for ch, p in out['widths'].items()}, out['widths_from'], out

    gated, (population, share), out = widths(gates)
    assert population == 'Viable cells' and .55 < share < .75
    from honeychrome.controller_components.auto_transform import parks_moore_w
    clean = np.random.default_rng(0).normal(0, 500, 20000)
    assert abs(gated['CD4'] - parks_moore_w([clean], 4194304, 4.5)) < .06
    ungated, source, _ = widths(gates[2:])
    assert source[0] is None and ungated['CD4'] > gated['CD4'] + .7
    assert 'Viable cells (6' in ag_builder.TrainTab._widths_text(out)


def test_the_model_takes_the_widths_of_its_first_training(page, worker):
    page._on_marker_gates_requested([{'gate_name': 'g'}], [], True, 'human')
    assert page.state.auto_transform
    transforms = {c: _transform(.5) for c in CHANNELS}
    train = SimpleNamespace(state=page.state, tf=SimpleNamespace(objects=transforms),
                            _fingerprint=lambda _s, with_gates=True: 'new',
                            transforms_changed=SimpleNamespace(emit=lambda: None))
    page.state.gate_definitions = []
    payload = worker(auto_transform=True)._execute()
    ag_builder.TrainTab._take_widths(train, payload)
    assert transforms['default'].logicle_w == payload['widths']['default']['logicle_w']
    assert page.state.transforms_custom and not page.state.auto_transform
    text = ag_builder.TrainTab._widths_text(payload)
    assert 'set 1 axes' in text and 'bright' in text


def test_transforms_changed_by_hand_are_not_set_again(page):
    page.state.transforms_custom = True
    page._on_marker_gates_requested([{'gate_name': 'g'}], [], True, 'human')
    assert not page.state.auto_transform


# -- the Hierarchy page ---------------------------------------------------------

def test_a_gate_copying_another_is_shown_on_that_gates_channels(page, qtbot):
    r = np.random.default_rng(3)
    events = np.vstack([r.normal((200, 9000, 0), 60, (2000, 3)), r.normal((9000, 200, 9000), 60, (2000, 3))])
    channels = page.controller.experiment.settings['unmixed']['event_channels_pnn'][3:6]
    page.controller.experiment.settings['unmixed']['event_channels_pnn'] = channels
    regions = {'donor': {'label': 'donor', 'region': 'x+y-'}, 'host': {'label': 'host', 'region': 'x-y+'}}

    def gate(name, kind, parent=(None, 'root'), x=None, y=None, populations=None):
        return {'gate_name': name, 'gate_type': kind, 'gate_marker_x': x, 'gate_marker_y': y,
                'parent_gate': parent[0], 'parent_popul': parent[1], 'algorithm': 'mixture',
                'gate_param': {}, 'populations': populations, 'stats_parent': {}, 'origin_gate': None}

    copying = {'gate_name': 'Origin (T)', 'gate_type': 'replicate', 'origin_gate': 'Origin',
               'parent_gate': 'T', 'parent_popul': 'T'}
    state = ag_builder.GatingModelState()
    state.gate_definitions = [
        gate('Origin', '2dsep', x=channels[0], y=channels[1], populations=regions),
        gate('T', '1dsep', x=channels[2], populations={'T': {'label': 'T', 'region': 'above'}}), copying]
    transforms = {c: _transform(.5) for c in channels}
    for transform in transforms.values():
        transform.set_transform(id=1, limits=[0, 1])
    tab = ag_builder.ReviewTab(state, page.bus, page.controller, tf=SimpleNamespace(objects=transforms))
    qtbot.addWidget(tab)
    tab._ensure_sample = lambda: None
    tab._raw, tab._loaded_keys, tab._loaded_dir = events, ('1',), ''
    tab._transform_events()
    tab.chk_edit.setChecked(True)
    tab.refresh()
    tab.combo_pop.setCurrentIndex(tab.combo_pop.findData(ag_builder._pop_key_text('T', 'T')))
    tab._rebuild_plots()
    plots = [p for p in tab._plots if isinstance(p, ag_builder._ReviewPlot)]
    plots += [p for _name, _key, p in tab._references]
    assert len(plots) == 3 and all(list(p.channels) == channels[:2] for p in plots)
    assert all({pop for _g, entries in p._shown for pop in entries} == {'donor', 'host'} for p in plots)
    own, copied = (tab._result.boundaries[n] for n in ('Origin (T)', 'Origin'))
    assert all(own[pop]['boundary'] == copied[pop]['boundary'] for pop in regions)
    assert not tab._feed_forward_button(copying).isEnabled()
