"""Copying gates from a plot or the gating hierarchy and pasting them into
another population, on the real controller, plots and hierarchy."""
from types import SimpleNamespace

import numpy as np
import pytest
from flowkit import gates
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QMenu, QSplitter

from honeychrome.controller import Controller
from honeychrome.controller_components import boolean_gates
from honeychrome.controller_components.functions import (
    define_ellipse_gate, define_polygon_gate, define_quad_gates, define_range_gate, define_rectangle_gate,
)
from honeychrome.controller_components.gate_clipboard import (
    CLIPBOARD_KEY, GateCopyPaste, separate_quadrant_names,
)
from honeychrome.controller_components.gml_functions_mod_from_flowkit import from_gml, to_gml
from honeychrome.view_components import cytometry_plot_widget, gating_hierarchy_widget
from honeychrome.view_components.cytometry_grid_widget import CytometryGridWidget
from honeychrome.view_components.cytometry_toolbar import CytometryToolbar
from honeychrome.view_components.event_bus import EventBus
from honeychrome.view_components.gating_hierarchy_widget import GatingHierarchyWidget

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')

MODE = 'raw'


class App:
    """A controller with two populations, 'Low' and 'High', each on a plot of
    X by Y, and the widgets of the Raw Data tab."""

    def __init__(self, qtbot, folder):
        self.controller = c = Controller()
        c.new_experiment(folder / 'exp')
        c.set_mode('Raw Data')
        self.data = data = c.data_for_cytometry_plots_raw
        self.gating = data['gating']
        self.plots = data['plots']
        for name, _path in [g for g in self.gating.get_gate_ids() if len(g[1]) == 1]:
            self.gating.remove_gate(name)
        self.plots.clear()
        scatter = [ch for ch in data['pnn'] if ch.startswith(('FSC', 'SSC'))]
        self.x, self.y = scatter[:2]
        fluorescence = [data['pnn'][i] for i in data['fluoro_indices']]
        self.split, self.other = fluorescence[:2]

        transforms = data['transformations']
        for name, low, high in (('Low', 0.0, 0.5), ('High', 0.5, 1.0)):
            self.gating.add_gate(gates.RectangleGate(
                name, dimensions=[define_range_gate(low, high, self.split, transforms)]), ('root',))
        self.plots.append({'type': 'hist1d', 'channel_x': self.split, 'source_gate': 'root',
                           'child_gates': ['Low', 'High']})
        for name in ('Low', 'High'):
            self.plots.append({'type': 'hist2d', 'channel_x': self.x, 'channel_y': self.y,
                               'source_gate': name, 'child_gates': []})

        c.calculate_lookup_tables()
        rng = np.random.default_rng(0)
        c.raw_event_data = rng.uniform(-100, 200000, (3000, len(data['pnn'])))
        for channel in (self.x, self.y):
            c.raw_event_data[:, data['pnn'].index(channel)] = rng.uniform(0, transforms[channel].scale_t, 3000)
        c.initialise_data_for_cytometry_plots(force_recalc_histograms=True)

        c.bus = self.bus = EventBus()
        self.bus.changedGatingHierarchy.connect(c.on_gate_change)
        self.bus.plotChangeRequested.connect(c.change_plot)
        self.messages, self.warnings = [], []
        self.bus.statusMessage.connect(self.messages.append)
        self.bus.warningMessage.connect(self.warnings.append)
        self.copy_paste = GateCopyPaste(c, self.bus)

        self.tree = GatingHierarchyWidget(bus=self.bus, mode=MODE)
        self.tree.init_data(data)
        self.grid = CytometryGridWidget(bus=self.bus, mode=MODE, gating_tree=self.tree)
        self.grid.set_toolbar(CytometryToolbar(self.bus, parent=self.grid))
        self.grid.init_plots(data)
        self.window = QSplitter()
        self.window.addWidget(self.grid)
        self.window.addWidget(self.tree)
        self.window.resize(1300, 700)
        qtbot.addWidget(self.window)
        self.window.show()
        self.window.activateWindow()
        qtbot.wait(350)

    def widget(self, source, first_channel=None):
        return next(w for w in self.grid.plot_widgets if w.plot['source_gate'] == source
                    and first_channel in (None, w.plot['channel_x']))

    def names(self):
        return [name for name, _path in self.gating.get_gate_ids()]

    def parent(self, name):
        return self.gating.find_matching_gate_paths(name)[0][-1]

    def count(self, name):
        return self.data['statistics'][name]['n_events_gate']

    def copy(self, *names, below=True):
        self.bus.copyGatesRequested.emit(MODE, list(names), below)

    def paste(self, target, plot_index=-1):
        self.bus.pasteGatesRequested.emit(MODE, target, plot_index)

    def add(self, gate, parent='Low'):
        """Add a gate to the hierarchy and to the plot of *parent*."""
        path = ('root',) if parent == 'root' else self.gating.find_matching_gate_paths(parent)[0] + (parent,)
        self.gating.add_gate(gate, path)
        self.widget(parent).plot['child_gates'].append(gate.gate_name)
        self.bus.updateRois.emit(MODE, self.widget(parent).n_in_plot_sequence)
        self.bus.changedGatingHierarchy.emit(MODE, gate.gate_name)

    def make(self, kind, name):
        args = (self.x, self.y, self.data['transformations'])
        if kind == 'rectangle':
            return gates.RectangleGate(name, dimensions=list(define_rectangle_gate((0.1, 0.3), (0.5, 0.4), *args)))
        if kind == 'polygon':
            vertices, *dims = define_polygon_gate([(0.1, 0.1), (0.9, 0.2), (0.4, 0.8)], *args)
            return gates.PolygonGate(name, dims, vertices)
        if kind == 'ellipse':
            dim_x, dim_y, *shape = define_ellipse_gate((0.3, 0.2), (0.6, 0.3), 30, *args)
            return gates.EllipsoidGate(name, [dim_x, dim_y], *shape)
        return gates.QuadrantGate(name, *define_quad_gates(0.5, 0.7, *args))


@pytest.fixture
def app(qtbot, tmp_path):
    return App(qtbot, tmp_path)


def outline(gate):
    return [(d.id, d.min, d.max) for d in gate.dimensions]


def test_paste_on_a_plot_goes_into_the_population_it_shows(app):
    app.widget('Low').new_rectangle_gate()
    target = app.widget('High')
    app.copy('R1')
    target.paste_gates()

    assert app.parent('R1') == 'Low'
    assert app.parent('R1 (High)') == 'High'
    assert outline(app.gating.get_gate('R1 (High)')) == outline(app.gating.get_gate('R1'))
    assert target.plot['child_gates'] == ['R1 (High)']
    assert [roi.label.gate_name for roi in target.rois] == ['R1 (High)']
    assert len(app.plots) == 3
    assert app.grid.selected_plot is target
    # two halves of uniform events: the same shape holds a similar share of each
    assert app.count('R1') > 0 and app.count('R1 (High)') > 0
    assert app.count('R1') != app.count('R1 (High)')


def test_the_copy_is_independent_of_the_original(app):
    app.widget('Low').new_rectangle_gate()
    app.copy('R1')
    app.widget('High').paste_gates()
    before = outline(app.gating.get_gate('R1'))
    app.widget('High').rois[0].setPos((0.05, 0.05))
    assert outline(app.gating.get_gate('R1')) == before
    assert outline(app.gating.get_gate('R1 (High)')) != before


@pytest.mark.parametrize('kind', ['rectangle', 'polygon', 'ellipse', 'quadrant'])
def test_axes_the_other_way_round_hold_the_same_events(app, kind):
    app.add(app.make(kind, 'G'))
    swapped = {'type': 'hist2d', 'channel_x': app.y, 'channel_y': app.x, 'source_gate': 'Low', 'child_gates': []}
    app.plots.append(swapped)
    app.bus.showNewPlot.emit(MODE)
    app.copy('G')
    app.paste('Low', len(app.plots) - 1)

    assert swapped['child_gates'] == ['G 2']
    assert app.grid.plot_widgets[-1].rois[0] is not None
    populations = ['G'] if kind != 'quadrant' else list(app.gating.get_gate('G').quadrants)
    members = app.data['gate_membership']
    for name in populations:
        assert members[name].any()
        # bins on the boundary are assigned with the axes exchanged
        assert np.mean(members[name] != members[f'{name} 2']) < 0.005


def test_a_branch_keeps_its_arrangement_and_gets_the_plots_it_needs(app):
    app.add(app.make('rectangle', 'Outer'))
    app.widget('Low').new_plot_on_gate('Outer')
    app.add(app.make('polygon', 'Inner'), parent='Outer')
    app.copy('Outer', below=True)
    app.paste('High')

    assert app.parent('Outer (High)') == 'High'
    assert app.parent('Inner (High)') == 'Outer (High)'
    assert app.plots[-1] == {'type': 'hist2d', 'channel_x': app.x, 'channel_y': app.y,
                             'source_gate': 'Outer (High)', 'child_gates': ['Inner (High)'],
                             'label_offsets': {'Inner (High)': None}}
    assert app.widget('High').plot['child_gates'] == ['Outer (High)']
    assert 0 < app.count('Inner (High)') < app.count('Outer (High)')
    assert len(app.data['histograms']) == len(app.plots)
    assert app.data['histograms'][-1].sum() > 0
    assert len(app.grid.plot_widgets[-1].rois) == 1


def test_copying_without_the_gates_below(app):
    app.add(app.make('rectangle', 'Outer'))
    app.widget('Low').new_plot_on_gate('Outer')
    app.add(app.make('polygon', 'Inner'), parent='Outer')
    app.copy('Outer', below=False)
    app.paste('High')
    assert 'Outer (High)' in app.names()
    assert 'Inner (High)' not in app.names()


def test_quadrants_get_names_of_their_own_and_keep_them(app):
    app.add(app.make('quadrant', 'Q'))
    quadrant = f'{app.x}+ {app.y}+'
    app.copy('Q')
    app.widget('High').paste_gates()

    names = app.names()
    assert len(names) == len(set(names))
    assert app.parent(f'{quadrant} (High)') == 'Q (High)'
    low, high = app.count(quadrant), app.count(f'{quadrant} (High)')
    assert low > 0 and high > 0

    # moving the copy must not give its quadrants the names of the original's
    app.widget('High').rois[0].vx.setValue(0.9)
    app.widget('High').update_quad(app.widget('High').rois[0])
    app.bus.changedGatingHierarchy.emit(MODE, 'Q (High)')
    assert set(app.gating.get_gate('Q (High)').quadrants) == {f'{q} (High)' for q in app.gating.get_gate('Q').quadrants}
    assert app.count(quadrant) == low
    assert app.count(f'{quadrant} (High)') < high


def test_quadrants_drawn_on_the_same_channels_keep_their_own_counts(app):
    for population in ('Low', 'High', 'High'):
        app.widget(population).new_quadrant_gate()
    names = app.names()
    assert len(names) == len(set(names))
    quadrant = f'{app.x}+ {app.y}+'
    assert app.parent(quadrant) == 'Q1'     # the first keep the names of their channels
    assert app.parent(f'{quadrant} (High)') == 'Q2'
    assert app.parent(f'{quadrant} (High) 2') == 'Q3'
    for gate, population in (('Q1', 'Low'), ('Q2', 'High'), ('Q3', 'High')):
        quadrants = list(app.gating.get_gate(gate).quadrants)
        assert sum(app.count(q) for q in quadrants) == app.count(population)

    # and after one of them is moved
    app.widget('High').update_quad(app.widget('High').rois[0])
    app.bus.changedGatingHierarchy.emit(MODE, 'Q2')
    assert sum(app.count(q) for q in app.gating.get_gate('Q1').quadrants) == app.count('Low')


def saved_with_shared_quadrant_names(app):
    """The path of an experiment saved with quadrant gates of the same
    quadrant names in 'Low' and 'High', with a version of its own of the
    second one for a sample."""
    for population in ('Low', 'High'):
        app.add(app.make('quadrant', f'Q {population}'), population)
    app.controller.custom_sample_gates['raw'] = {'Raw/a.fcs': {'Q High': app.make('quadrant', 'Q High')}}
    app.controller.save_experiment()
    return app.controller.experiment.experiment_path


def test_an_experiment_saved_with_shared_quadrant_names_gets_its_counts_right(app):
    c = app.controller
    path = saved_with_shared_quadrant_names(app)
    events, high, low = c.raw_event_data.copy(), app.count('High'), app.count('Low')
    c.load_experiment(path)
    gating = c.raw_gating
    plain = {f'{app.x}{a} {app.y}{b}' for a in '+-' for b in '+-'}
    assert set(gating.get_gate('Q Low').quadrants) == plain
    assert set(gating.get_gate('Q High').quadrants) == {f'{name} (High)' for name in plain}
    assert set(c.custom_sample_gates['raw']['Raw/a.fcs']['Q High'].quadrants) == {f'{name} (High)' for name in plain}

    c.raw_event_data = events
    c.set_mode('Raw Data')
    c.initialise_data_for_cytometry_plots(force_recalc_histograms=True)
    counts = {name: int(mask.sum()) for name, mask in c.data_for_cytometry_plots_raw['gate_membership'].items()}
    assert sum(counts[name] for name in plain) == low
    assert sum(counts[f'{name} (High)'] for name in plain) == high

    # one message names the renamed gate, and only that one
    assert len(app.warnings) == 1
    assert '"Q High" in "High"' in app.warnings[0] and '"Q Low"' not in app.warnings[0]

    # once saved with the new names there is nothing to rename
    c.save_experiment()
    c.load_experiment(path)
    assert set(c.raw_gating.get_gate('Q High').quadrants) == {f'{name} (High)' for name in plain}
    assert len(app.warnings) == 1


def test_the_quadrant_gate_with_gates_below_it_keeps_its_names(app):
    for population in ('Low', 'High'):
        app.gating.add_gate(app.make('quadrant', f'Q {population}'), ('root', population))
    quadrant = f'{app.x}+ {app.y}+'
    app.gating.add_gate(app.make('rectangle', 'Inner'), ('root', 'High', 'Q High', quadrant))
    renamed = separate_quadrant_names(app.gating)
    assert [(gate, population) for gate, population, _names in renamed] == [('Q Low', 'Low')]
    assert app.parent('Inner') == quadrant
    assert app.parent(quadrant) == 'Q High'
    assert separate_quadrant_names(app.gating) == []


def test_gates_below_a_quadrant_follow_its_copy(app):
    app.add(app.make('quadrant', 'Q'))
    quadrant = f'{app.x}+ {app.y}-'
    app.widget('Low').new_plot_on_gate(quadrant)
    app.add(app.make('rectangle', 'Inner'), parent=quadrant)
    app.copy('Q')
    app.paste('High')
    assert app.parent('Inner (High)') == f'{quadrant} (High)'
    # and a gate can be pasted into a single quadrant, not into all four at once
    app.copy('Inner')
    app.paste('Q')
    assert app.parent(app.names()[-1]) != 'Q'
    app.paste(f'{app.x}- {app.y}-')
    assert app.parent(f'Inner ({app.x}- {app.y}-)') == f'{app.x}- {app.y}-'


def test_a_gate_that_does_not_fit_the_axes_gets_its_own_plot(app):
    app.copy('Low')
    target = app.widget('High')
    target.paste_gates()
    assert app.parent('Low (High)') == 'High'
    assert target.plot['child_gates'] == []
    assert app.plots[-1]['type'] == 'hist1d'
    assert (app.plots[-1]['source_gate'], app.plots[-1]['child_gates']) == ('High', ['Low (High)'])
    assert app.grid.selected_plot is target
    assert app.messages[-1] == "Pasted 'Low (High)' into 'High', with 1 new plot."


def test_names(app):
    app.add(app.make('rectangle', 'G'))
    app.copy('G')
    app.paste('Low')
    app.paste('High')
    app.paste('High')
    assert {'G', 'G 2', 'G (High)', 'G (High) 2'} <= set(app.names())
    # a copy of a copy does not collect the names of every population it has been in
    app.copy('G (High)')
    app.paste('root')
    assert app.parent('G (root)') == 'root'
    # a name that is free again is used
    app.copy('G')
    app.gating.remove_gate('G')
    app.paste('High')
    assert app.parent('G') == 'High'


def test_sample_versions_are_copied_too(app):
    c = app.controller
    app.add(app.make('rectangle', 'G'))
    c.current_sample_path = app.data['sample_id'] = 'A.fcs'
    c.customise_gate(MODE, 'G')
    dims = list(define_rectangle_gate((0.0, 0.0), (0.2, 0.2), app.x, app.y, app.data['transformations']))
    app.gating.get_gate('G', sample_id='A.fcs').dimensions = dims
    app.copy('G')
    app.paste('High')

    name = 'G (High)'
    assert outline(app.gating.get_gate(name)) == outline(app.gating.get_gate('G'))
    assert outline(app.gating.get_gate(name, sample_id='A.fcs')) == [(d.id, d.min, d.max) for d in dims]
    assert name in c.custom_sample_gates[MODE]['A.fcs']
    assert app.widget('High').rois[0].label.is_customised()


def test_gates_on_missing_channels_are_reported(app):
    app.copy('Low')
    app.data['pnn'] = [ch for ch in app.data['pnn'] if ch != app.split]
    before = app.names()
    app.paste('High')
    assert app.names() == before
    assert len(app.warnings) == 1 and app.warnings[0].startswith('1 copied gate was not pasted.')


def test_a_gate_does_not_go_into_itself(app):
    app.copy('Low')
    before = app.names()
    app.paste('Low')
    assert app.names() == before


def test_pasted_gates_are_saved_and_read_back(app):
    app.add(app.make('quadrant', 'Q'))
    app.copy('Q')
    app.paste('High')
    read = from_gml(to_gml(app.gating))
    assert sorted(read.get_gate_ids()) == sorted(app.gating.get_gate_ids())


def test_keys_on_the_plots_and_in_the_hierarchy(qtbot, app):
    app.widget('Low').new_rectangle_gate()
    app.grid.select_plot(app.widget('Low'))
    app.grid.setFocus()
    qtbot.keyClick(app.grid, Qt.Key_C, Qt.ControlModifier)
    assert app.data[CLIPBOARD_KEY].label == "'R1'"
    app.grid.select_plot(app.widget('High'))
    qtbot.keyClick(app.grid, Qt.Key_V, Qt.ControlModifier)
    assert app.parent('R1 (High)') == 'High'

    def select(name):
        view = app.tree.tree_view
        view.setFocus()
        view.setCurrentIndex(app.tree.model.match(app.tree.model.index(0, 0), Qt.DisplayRole, name, 1,
                                                  Qt.MatchRecursive | Qt.MatchExactly)[0])
        return view

    qtbot.keyClick(select('High'), Qt.Key_C, Qt.ControlModifier)
    assert app.data[CLIPBOARD_KEY].label == "'High' and 1 below"
    qtbot.keyClick(select('R1'), Qt.Key_V, Qt.ControlModifier)
    assert app.parent('High (R1)') == 'R1'
    assert app.parent('R1 (R1)') == 'High (R1)'


def test_right_clicking_below_the_last_gate_does_nothing(app):
    app.tree.show_context_menu(app.tree.tree_view.viewport().rect().bottomLeft())


def test_opening_an_experiment_empties_the_clipboard(app):
    app.copy('Low')
    app.controller.flush_ephemeral_data()
    assert CLIPBOARD_KEY not in app.controller.data_for_cytometry_plots_raw


def boolean(app, name, *chosen):
    """Add a NOT or AND gate as the menus do."""
    boolean_gates.add_boolean_gate(app.gating, name, list(chosen))
    app.bus.changedGatingHierarchy.emit(MODE, name)


def members(app, name):
    return boolean_gates.members(app.gating.get_gate(name))


@pytest.mark.parametrize('kind', ['rectangle', 'quadrant'])
def test_a_boolean_gate_refers_to_the_copies_of_its_gates(app, kind):
    app.add(app.make(kind, 'G'))
    app.add(app.make('ellipse', 'E'))
    part = next(iter(app.gating.get_gate('G').quadrants)) if kind == 'quadrant' else 'G'
    boolean(app, 'Not G', (part, False))
    boolean(app, 'E not G', ('E', True), ('Not G', True))
    app.copy('E not G', 'Not G', 'G', 'E')
    app.paste('High')
    masks = app.data['gate_membership']
    assert not app.warnings
    assert members(app, 'Not G (High)') == [(f'{part} (High)', False)]
    assert members(app, 'E not G (High)') == [('E (High)', True), ('Not G (High)', True)]
    assert app.parent('Not G (High)') == 'High'
    np.testing.assert_array_equal(masks['Not G (High)'], masks['High'] & ~masks[f'{part} (High)'])
    np.testing.assert_array_equal(masks['E not G (High)'], masks['E (High)'] & masks['Not G (High)'])
    assert 0 < app.count('E not G (High)') < app.count('E (High)')
    assert members(app, 'Not G') == [(part, False)]
    assert sorted(from_gml(to_gml(app.gating)).get_gate_ids()) == sorted(app.gating.get_gate_ids())


def test_a_boolean_gate_copied_alone_keeps_its_gates(app):
    app.add(app.make('rectangle', 'G'))
    boolean(app, 'Not G', ('G', False))
    app.copy('Not G')
    app.paste('root')
    masks = app.data['gate_membership']
    assert members(app, 'Not G (root)') == [('G', False)]
    np.testing.assert_array_equal(masks['Not G (root)'], ~masks['G'])


def test_a_boolean_gate_whose_gate_is_gone_is_left_out(app):
    app.add(app.make('rectangle', 'G'))
    boolean(app, 'Not G', ('G', False))
    app.copy('Not G')
    boolean_gates.remove_with_dependents(app.gating, 'G')
    before = app.names()
    app.paste('High')
    assert app.names() == before
    assert len(app.warnings) == 1


def test_a_gate_used_by_a_boolean_gate_cannot_be_deleted(app):
    app.add(app.make('rectangle', 'G'))
    app.add(app.make('ellipse', 'E'))
    boolean(app, 'Not G', ('G', False))
    app.widget('Low').remove_gate_and_roi()
    assert 'G' in app.names() and 'E' not in app.names()
    assert app.widget('Low').plot['child_gates'] == ['G']
    assert len(app.warnings) == 1 and '"G" is used by "Not G"' in app.warnings[0]


def test_a_boolean_gate_follows_an_edit_of_its_gate(app):
    app.add(app.make('rectangle', 'G'))
    boolean(app, 'Not G', ('G', False))
    app.widget('High').plot['source_gate'] = 'Not G'
    before = app.count('Not G')
    app.gating.get_gate('G').dimensions = list(
        define_rectangle_gate((0.1, 0.3), (0.2, 0.2), app.x, app.y, app.data['transformations']))
    app.bus.changedGatingHierarchy.emit(MODE, 'G')
    masks = app.data['gate_membership']
    assert app.count('Not G') == (masks['Low'] & ~masks['G']).sum() > before


def test_plots_of_a_plugin_do_not_offer_it(app, monkeypatch):
    app.tree.mode = app.widget('Low').mode = 'plugin'
    shown = []

    class Menu(QMenu):
        def exec(self, *_args):
            shown.extend(a.text() for a in self.actions())

    monkeypatch.setattr(gating_hierarchy_widget, 'QMenu', Menu)
    monkeypatch.setattr(cytometry_plot_widget, 'QMenu', Menu)
    app.tree.show_context_menu(app.tree.tree_view.visualRect(app.tree.model.index(0, 0)).center())
    app.widget('Low').right_click_menu(SimpleNamespace(screenPos=QPointF))
    assert 'Export Image' in shown and not any('aste' in text or 'Copy all' in text for text in shown)
