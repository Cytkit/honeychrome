"""
test_ag_marker_gates.py
-----------------------
Tests of gates made from marker names and of what trains them: species and
tissue from names, gating plans, thresholds adapted to the shape of a
population, outlines of small populations, backgating and the stability
check.

Usage:
    pytest tests/test_ag_marker_gates.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_PLUGIN_DIR = Path(__file__).resolve().parents[1] / 'src' / 'honeychrome' / 'bundled_plugins'
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

import ag_backgating as backgating  # noqa: E402
import ag_cell_types as cell_types  # noqa: E402
import ag_core as ag  # noqa: E402
import ag_expression as expression  # noqa: E402
import ag_flowjo  # noqa: E402
import ag_gating_plan as gating_plan  # noqa: E402
import ag_outlines  # noqa: E402
import ag_population_shape as shapes  # noqa: E402
import ag_review  # noqa: E402
import ag_training_checks as checks  # noqa: E402

PANEL = {'FSC-A': 'FSC-A', 'FSC-H': 'FSC-H', 'SSC-A': 'SSC-A', 'd1': 'Viability', 'd2': 'CD3',
         'd3': 'CD19', 'd4': 'CD4', 'd5': 'CD8', 'd6': 'CD45RA', 'd7': 'CCR7', 'd8': 'CD38',
         'd9': 'CD27', 'd10': 'CD25', 'd11': 'FoxP3'}
LOGICLE = {'id': 1, 'scale_t': 4194304.0, 'linear_a': 0.0, 'logicle_w': 0.8, 'logicle_m': 4.5,
           'logicle_a': 0.0, 'log_m': 4.5, 'limits': [-1000.0, 4194304.0]}
ZERO = ag.display_zero(LOGICLE)


def _gate(name, x, algorithm, parent=None, populations=None, y=None, gtype='1dsep', **params):
    gate, pop = parent.split('/') if parent else (None, 'root')
    regions = populations or {'pos': 'above', 'neg': 'below'}
    return {'gate_name': name, 'gate_type': gtype, 'gate_marker_x': x, 'gate_marker_y': y,
            'parent_gate': gate, 'parent_popul': pop, 'algorithm': algorithm, 'gate_param': params,
            'populations': {p: {'label': p, 'region': r} for p, r in regions.items()},
            'stats_parent': {}, 'origin_gate': None}


def _threshold(result, name, axis='x'):
    return next(iter(result.boundaries[name].values()))[f'threshold_{axis}']


# -- names ----------------------------------------------------------------------

def test_species_from_the_markers():
    human = {'a': 'HLA-DR', 'b': 'CD3', 'c': 'CD45RA'}
    mouse = {'a': 'Ly6G', 'b': 'CD3', 'c': 'NK1.1'}
    assert cell_types.detect_species(human)['species'] == 'human'
    assert cell_types.detect_species(mouse)['species'] == 'mouse'


def test_stacked_markers_are_divided_at_the_chosen_sign():
    split = cell_types.split_label
    assert split('CD4_IgM') == ['CD4', 'IgM']
    assert split('TCRVa24_TCRVg9_CD24') == ['TCRVa24', 'TCRVg9', 'CD24']
    assert split('LAG3-CD10') == ['LAG3-CD10']
    assert split('LAG3-CD10', '-') == ['LAG3', 'CD10']
    assert split('GATA-3-CD23', '-') == ['GATA-3', 'CD23']
    assert split('T-bet - CD123', '-') == ['T-bet', 'CD123']
    assert split('HLA-DR', '-') == ['HLA-DR']
    assert split('F4/80/CD19', '/') == ['F4/80', 'CD19']
    assert split('') == [] and split(None) == []


def test_every_sign_reads_the_same_panel():
    channels = {'A': 'CD4_IgM', 'B': 'GATA-3_CD23', 'C': 'CD3', 'FSC-A': 'FSC-A'}
    wanted = cell_types.stained_channels(channels)
    assert wanted['IGM'] == 'A' and wanted['CD23'] == 'B'
    for sign in '/+,;|-':
        written = {ch: label.replace('_', sign) for ch, label in channels.items()}
        assert cell_types.stacked_labels(written, sign) == channels
    assert cell_types.stacked_labels(channels) == channels


def test_tissue_from_sample_names():
    assert cell_types.tissue_of_sample('Raw/Group 1/mouseBrain_01.fcs') == 'Brain'
    assert cell_types.tissue_of_sample('Raw/Spleen/M1.fcs') == 'Spleen'
    assert cell_types.tissue_of_sample('Raw/M1.fcs') == ''
    assert cell_types.tissue_of_events(['M1', 'M2'], [2, 1]) is None
    assert cell_types.tissue_of_events(['Brain 1', 'M2'], [2, 1]).tolist() == ['Brain', 'Brain', '']


def test_cells_of_one_tissue_are_offered_and_gated_there_only():
    panel = {'FSC-A': 'FSC-A', 'SSC-A': 'SSC-A', 'a': 'CD45', 'b': 'CD11b', 'c': 'CD3', 'd': 'CD19'}
    names = lambda tissue: {r['cell_type'] for r in  # noqa: E731
                            gating_plan.gateable_populations(panel, 'mouse', tissue)}
    assert 'Microglia' in names('Brain') and 'Microglia' not in names(None)
    assert cell_types.lives_here('Brain', 'Brain;Spleen') and cell_types.lives_here('Brain', '')
    assert not cell_types.lives_here('Brain', 'Spleen')


# -- plans ------------------------------------------------------------------------

def _row(plan, population):
    return next(r for r in plan if r['population'] == population)


def test_only_what_the_panel_can_gate_is_listed():
    can = {r['cell_type'] for r in gating_plan.gateable_populations(PANEL)}
    assert {'T cell', 'CD4 Treg', 'CD8 Tconv EM', 'Plasmablast'} <= can
    assert not {'NK', 'pDC', 'CD14 Monocyte'} & can
    with pytest.raises(gating_plan.PlanError, match='cannot be gated'):
        gating_plan.plan_populations(['pDC'], PANEL)
    with pytest.raises(gating_plan.PlanError, match='Not in the cell type database'):
        gating_plan.plan_populations(['Unicorn cells'], PANEL)


def test_chosen_populations_bring_those_they_are_gated_from():
    plan = gating_plan.plan_populations(['CD8 Tconv EM', 'CD8 Tconv CM'], PANEL)
    paths = [r['path'] for r in plan]
    assert {'Cells', 'Single cells', 'Viable cells', 'T cell', 'CD8'} <= {r['cell_type'] for r in plan}
    assert all(paths.index(gating_plan.parent_path(p)) < i for i, p in enumerate(paths)
               if gating_plan.SEP in p)
    built = gating_plan.build_gates(plan, PANEL)
    gates = {r['cell_type']: r['gate'] for r in built['plan']}
    assert all(gates.values())
    assert gates['CD8 Tconv EM'].split('/')[0] == gates['CD8 Tconv CM'].split('/')[0]
    g = ag.gates_by_name(built['gate_defs'])[gates['CD8 Tconv EM'].split('/')[0]]
    assert g['gate_type'] == '2dsep' and {g['gate_marker_x'], g['gate_marker_y']} == {'d6', 'd7'}


def test_names_of_a_hierarchy_are_understood():
    top = 'Cells > Singlets > T cells'
    plan = gating_plan.plan_hierarchy(
        ['Cells', 'Cells > Singlets', top, f'{top} > CD8+', f'{top} > CD8+ > Tem',
         f'{top} > CD8+ > CD38+', f'{top} > CD8+ > Odd ones', f'{top} > CD8+ > CD56+'], PANEL)
    assert _row(plan, 'Tem')['cell_type'] == 'CD8 Tconv EM'
    assert _row(plan, 'CD38+')['gate_markers'] == 'CD38+'
    assert _row(plan, 'Odd ones')['note'] == 'name not recognised'
    assert 'Singlets > Viable cells > T cells' in _row(plan, 'T cells')['path']
    built = gating_plan.build_gates(plan, PANEL)
    assert [r['population'] for r in built['plan'] if not r['gate']] == ['Odd ones', 'CD56+']


def test_names_from_a_flowjo_tree_with_or_without_its_hierarchy():
    pop = lambda path, *below: ag_flowjo.FJPopulation(  # noqa: E731
        name=path[-1], path=path, children=list(below))
    tem = pop(('T cells', 'CD8+', 'Tem'))
    source = ag_flowjo.FJSource('group', 'All', [pop(('T cells',), pop(('T cells', 'CD8+'), tem))])
    kept = gating_plan.plan_flowjo(source, PANEL)
    assert [r['population'] for r in kept] == ['Viable cells', 'T cells', 'CD8+', 'Tem']
    own = gating_plan.plan_flowjo(source, PANEL, keep_hierarchy=False)
    assert {'Cells', 'Single cells', 'CD8 Tconv EM'} <= {r['population'] for r in own}


def test_own_populations_and_removal():
    plan = gating_plan.plan_populations(['CD8'], PANEL)
    cd8 = _row(plan, 'CD8')['path']
    more = gating_plan.add_own(plan, 'Mine', cd8, 'CD38+;CD27-')
    assert _row(more, 'Mine')['path'] == f'{cd8} > Mine'
    assert all(r['gate'] for r in gating_plan.build_gates(more, PANEL)['plan'])
    for name, markers in (('a/b', 'CD38+'), ('Mine', 'CD38')):
        with pytest.raises(gating_plan.PlanError):
            gating_plan.add_own(plan, name, cd8, markers)
    assert gating_plan.remove_populations(more, [cd8]) == plan[:-1]


def test_the_brighter_part_of_the_positive_cells():
    plan = gating_plan.plan_hierarchy(['B cells', 'B cells > CD38hi'], PANEL)
    built = gating_plan.build_gates(plan, PANEL)
    name = _row(built['plan'], 'CD38hi')['gate'].split('/')[0]
    g = ag.gates_by_name(built['gate_defs'])[name]
    assert (g['algorithm'], g['gate_param']['mixture_components'], g['gate_param']['mixture_cut']) \
        == ('mixture', 3, 'upper')


def test_gates_from_names_train_and_find_the_cells():
    r = np.random.default_rng(1)
    n = 20000
    t = r.random(n) < .6
    cd8 = t & (r.random(n) < .4)
    b = ~t & (r.random(n) < .5)
    stain = lambda on: r.normal(np.where(on, ZERO + .4, ZERO), .04)  # noqa: E731
    dead = r.random(n) < .1
    size = r.normal(.4, .04, n)
    data = np.column_stack([size, size * r.normal(1, .02, n), r.normal(.25, .03, n), stain(dead),
                            stain(t), stain(b), stain(t & ~cd8), stain(cd8)])
    channels = list(PANEL)[:8]
    panel = {c: PANEL[c] for c in channels}
    built = gating_plan.build_gates(gating_plan.plan_populations(['CD4', 'CD8', 'B cell'], panel), panel)
    out = ag.train_boundaries(built['gate_defs'], data, {c: i for i, c in enumerate(channels)},
                              transforms={c: {**LOGICLE, 'id': 0 if 'SC' in c else 1} for c in channels})
    for population, truth in (('CD8', cd8), ('B cell', b)):
        found = out.population_mask(*_row(built['plan'], population)['gate'].split('/'))
        assert checks.overlap(found, truth & ~dead) > .93


# -- thresholds adapted to the shape of a population --------------------------------

def _shape_cells(n=20000):
    r = np.random.default_rng(3)
    stain = lambda share: r.normal(np.where(r.random(n) < share, ZERO + .35, ZERO), .045)  # noqa: E731
    viable = r.random(n) < .6
    t = viable & (r.random(n) < .5)
    channels = ('Live', 'CD3', 'rare', 'both', 'most')
    return channels, np.column_stack([stain(viable), stain(t), stain(.001 * t), stain(.4 * t), stain(.99 * t)])


def _train_shapes(*gates):
    channels, data = _shape_cells()
    above = [_gate('viable', 'Live', 'mixture'), _gate('t', 'CD3', 'mixture', 'viable/pos')]
    return ag.train_boundaries(above + list(gates), data, {c: i for i, c in enumerate(channels)},
                               transforms={c: dict(LOGICLE) for c in channels})


def test_shape_of_a_population():
    r = np.random.default_rng(1)
    negative, positive = r.normal(.25, .04, 5000), r.normal(.6, .05, 5000)
    mixed = np.concatenate([negative, r.normal(.6, .05, 500)])
    assert shapes.population_shape(negative, negative)['shape'] == 'negative'
    assert shapes.population_shape(mixed, negative)['shape'] == 'two'
    assert shapes.population_shape(positive, negative)['shape'] == 'positive'
    found = shapes.population_shape(positive, positive, zero=.25, usual=.04)
    assert found['shape'] == 'positive' and np.mean(positive > found['threshold']) > .95


def test_a_method_that_does_not_fit_the_cells_is_replaced():
    out = _train_shapes(_gate('rare', 'rare', 'mixture', 't/pos', expected_x='mixture'),
                        _gate('both', 'both', 'positive_tail', 't/pos', expected_x='positive_tail'),
                        _gate('most', 'most', 'blend', 't/pos', expected_x='blend'))
    share = lambda n: out.masks[n]['pos'].sum() / out.parent_masks[n].sum()  # noqa: E731
    assert 'nearly all cells are negative' in out.status['rare']['message'] and share('rare') < .005
    assert 'a positive and a negative part' in out.status['both']['message']
    assert share('both') == pytest.approx(.4, abs=.02)
    assert 'most cells are positive' in out.status['most']['message']
    assert share('most') == pytest.approx(.99, abs=.01)


def test_methods_chosen_by_hand_are_kept():
    plain = _train_shapes(_gate('rare', 'rare', 'mixture', 't/pos'))
    other = _train_shapes(_gate('rare', 'rare', 'mixture', 't/pos', expected_x='blend'))
    fixed = _train_shapes(_gate('rare', 'rare', 'mixture', 't/pos', expected_x='mixture',
                                fixed_threshold_x=.7))
    assert _threshold(other, 'rare') == _threshold(plain, 'rare')
    assert _threshold(fixed, 'rare') == .7


# -- outlines -------------------------------------------------------------------------

def _b_cells(bright=60, seed=1):
    r = np.random.default_rng(seed)
    blob = lambda n, x, y, sx, sy: np.column_stack([r.normal(x, sx, n), r.normal(y, sy, n)])  # noqa: E731
    return np.vstack([blob(bright, .72, .8, .05, .05), blob(3000, .2, .45, .06, .08),
                      blob(1500, .55, .38, .07, .07)]), np.arange(bright + 4500) < bright


BRIGHT = [_gate('bright', 'CD27', 'tail', y='CD38', gtype='2dsep', populations={'both': 'x+y+'},
                outline='bright', outline_bright='y', algorithm_x='mixture', algorithm_y='mixture'),
          _gate('brighter', 'CD38', 'mixture', 'bright/both', {'top': 'above'})]
B_INDEX = {'CD27': 0, 'CD38': 1}


def test_a_small_bright_population_gets_an_outline_for_every_sample():
    data, bright = _b_cells()
    out = ag.run_gating(BRIGHT, data, B_INDEX)
    outline, = out.boundaries['bright']['both']['outlines']
    assert outline['tissue'] == ag_outlines.EVERY_TISSUE
    assert np.abs(np.mean(outline['boundary'], axis=0) - (.72, .8)).max() < .04
    assert checks.overlap(out.masks['bright']['both'], bright) > .9
    assert np.array_equal(out.masks['brighter']['top'], out.masks['bright']['both'])
    for tissue in ('Blood', '', None):
        again = ag.run_gating(BRIGHT, data, B_INDEX, reference=out.boundaries, tissue=tissue)
        assert np.array_equal(again.masks['bright']['both'], out.masks['bright']['both'])
    drawn, beside = ag_outlines.drawn_boundary(out.boundaries['bright'])
    assert drawn['both']['boundary'] == outline['boundary'] and beside == []


def test_no_outline_without_a_population_apart():
    data, _bright = _b_cells(0)
    out = ag.run_gating(BRIGHT, data, B_INDEX)
    entry = out.boundaries['bright']['both']
    assert not entry.get('outlines')
    assert np.array_equal(out.masks['bright']['both'],
                          (data[:, 0] >= entry['threshold_x']) & (data[:, 1] >= entry['threshold_y']))


def _two_tissues():
    r = np.random.default_rng(1)

    def tilted(n, x, y):
        u = r.standard_normal(n)
        return np.column_stack([x + .036 * u, y + .033 * (.62 * u + np.sqrt(1 - .62 ** 2) * r.standard_normal(n))])

    data = np.vstack([tilted(600, .69, .46), tilted(600, .75, .7), tilted(800, .25, .68),
                      tilted(400, .65, .41), tilted(600, .75, .66), tilted(800, .25, .64)])
    low = np.zeros(len(data), dtype=bool)
    low[:600] = low[2000:2400] = True
    return data, np.repeat(['Brain', 'Skin'], [2000, 1800]), low


DIM = [_gate('dim', 'CD11b', 'tail', y='CD45', gtype='2dsep', populations={'dim': 'x+y-'},
             fixed_threshold_x=.5, algorithm_y='mixture', mixture_cut_y='separate', within_y='+',
             outline='ellipse')]
DIM_INDEX = {'CD11b': 0, 'CD45': 1}


def test_each_tissue_has_its_own_outline_of_dim_cells():
    data, tissue, low = _two_tissues()
    out = ag.run_gating(DIM, data, DIM_INDEX, tissue=tissue)
    outlines = out.boundaries['dim']['dim']['outlines']
    assert {o['tissue'] for o in outlines} == {'Brain', 'Skin'}
    assert np.mean(out.masks['dim']['dim'][low]) == pytest.approx(ag_outlines.DIM['width'], abs=.02)
    skin = data[tissue == 'Skin']
    mine = ag.run_gating(DIM, skin, DIM_INDEX, reference=out.boundaries, tissue='Skin')
    assert np.array_equal(mine.masks['dim']['dim'], out.masks['dim']['dim'][tissue == 'Skin'])
    drawn, beside = ag_outlines.drawn_boundary(out.boundaries['dim'])
    assert len(beside) == 2 and 'outlined' not in drawn['dim']
    drawn, beside = ag_outlines.drawn_boundary(out.boundaries['dim'], 'Skin')
    assert drawn['dim']['outlined'] and beside == []


def test_blood_and_gates_without_the_setting_keep_their_thresholds():
    data, tissue, _low = _two_tissues()
    blood = ag.run_gating(DIM, data, DIM_INDEX, tissue=np.full(len(data), 'Blood'))
    assert not blood.boundaries['dim']['dim'].get('outlines')
    plain = [{**DIM[0], 'gate_param': {k: v for k, v in DIM[0]['gate_param'].items() if k != 'outline'}}]
    assert not ag.run_gating(plain, data, DIM_INDEX, tissue=tissue).boundaries['dim']['dim'].get('outlines')


def test_outlines_survive_a_model_file_and_reach_an_export(tmp_path):
    data, _bright = _b_cells()
    out = ag.run_gating(BRIGHT, data, B_INDEX)
    ag.write_model(tmp_path / 'm.agmodel', ag.new_model(
        BRIGHT, ag.serialisable_boundaries(out.boundaries), channel_map={c: c for c in B_INDEX},
        transforms={}, training_summary={}, metadata={}))
    model, _warnings = ag.read_model(tmp_path / 'm.agmodel')
    kept = model['trained_boundaries']['bright']['both']['outlines'][0]['boundary']
    assert np.allclose(kept, out.boundaries['bright']['both']['outlines'][0]['boundary'], atol=1e-6)
    pytest.importorskip('flowkit')
    strategy = ag.model_to_gating_strategy(BRIGHT[:1], out.boundaries, {})
    assert len(strategy.get_gate('bright/both').vertices) > 30


def _maturing_cells(adults=3, foetal=2, seed=1):
    """CD24, CD38, CD27 and IgD of B cells: the first two fall together as the cells mature."""
    r = np.random.default_rng(seed)

    def blob(n, x, y):
        return np.column_stack([r.normal(x, .04, n), r.normal(y, .04, n)])

    def along(n, start, sd):
        s = r.normal(start, sd, n)
        return np.column_stack([.35 + .6 * s + r.normal(0, .03, n), .3 + .8 * s + r.normal(0, .03, n)])

    parts, sample, kind = [], [], []
    for i, (naive, early, memory) in enumerate([(1500, 40, 600)] * adults + [(300, 1500, 5)] * foetal):
        parts.append(np.vstack([np.hstack([along(naive, 0, .08), blob(naive, .2, .7)]),
                                np.hstack([along(early, .5, .06), blob(early, .2, .7)]),
                                np.hstack([blob(memory, .5, .25), blob(memory, .65, .2)])]))
        kind += ['naive'] * naive + ['early'] * early + ['memory'] * memory
        sample += [f'{"adult" if i < adults else "foetal"}{i}'] * (naive + early + memory)
    return np.vstack(parts), np.array(sample), np.array(kind)


def _diagonal(**params):
    return [_gate('early', 'CD24', 'blend', y='CD38', gtype='2dsep', populations={'early': 'x+y+'},
                  outline='diagonal', outline_from={'population': 'naive/naive'}, **params),
            _gate('naive', 'CD27', 'blend', y='IgD', gtype='2dsep', populations={'naive': 'x-y+'})]


MATURING = {'CD24': 0, 'CD38': 1, 'CD27': 2, 'IgD': 3}


def test_transitional_b_cells_get_a_diagonal_gate_from_the_adult_samples():
    data, sample, kind = _maturing_cells()
    out = ag.run_gating(_diagonal(), data, MATURING, sample=sample)
    outline, = out.boundaries['early']['early']['outlines']
    inside = out.masks['early']['early']
    assert outline['tissue'] == ag_outlines.EVERY_TISSUE
    assert inside[kind == 'early'].mean() > .95
    assert inside[kind == 'naive'].mean() < .03 and inside[kind == 'memory'].mean() < .01
    adults = np.char.startswith(sample, 'adult')
    alone = ag.run_gating(_diagonal(), data[adults], MATURING, sample=sample[adults])
    assert np.abs(np.subtract(alone.boundaries['early']['early']['outlines'][0]['boundary'],
                              outline['boundary'])).max() < .03
    # A cord blood sample keeps the trained gate.
    cord = ag.run_gating(_diagonal(), data[sample == 'foetal3'], MATURING, reference=out.boundaries,
                         default_mode=ag.MODE_RECALCULATE)
    assert cord.boundaries['early']['early']['outlines'] == [outline]
    assert 'diagonal' not in cord.status['early']['message']


def test_thresholds_hold_without_mature_samples_or_when_set_by_hand():
    data, sample, _kind = _maturing_cells(adults=0)
    out = ag.run_gating(_diagonal(), data, MATURING, sample=sample)
    entry = out.boundaries['early']['early']
    assert not entry.get('outlines')
    assert 'no sample has 2% or more switched memory B cells' in out.status['early']['message']
    assert np.array_equal(out.masks['early']['early'],
                          (data[:, 0] >= entry['threshold_x']) & (data[:, 1] >= entry['threshold_y']))
    data, sample, _kind = _maturing_cells(1, 0)
    assert 'not gated' in ag.run_gating(_diagonal()[:1], data, MATURING).status['early']['message']
    hand = ag.run_gating(_diagonal(fixed_threshold_x=.5, fixed_threshold_y=.5), data, MATURING)
    assert not hand.boundaries['early']['early'].get('outlines')
    assert ag_outlines.outline_transitional(data[:150, :2]) is None


def test_the_diagonal_cut_does_not_tilt_for_a_round_cloud():
    r = np.random.default_rng(4)
    for _ in range(5):
        (ax, ay), *_rest, (bx, by), _end = ag_outlines.outline_transitional(r.normal((.35, .3), .05, (1500, 2)))
        assert (ay - by) / (bx - ax) == pytest.approx(1, abs=.25)


def test_backgating_draws_the_diagonal_gate_last():
    data, sample, _kind = _maturing_cells()
    out = backgating.train_with_backgating(_diagonal(), data, MATURING, sample=sample)
    assert out['result'].boundaries['early']['early']['outlines']
    assert out['gate_defs'][0]['gate_param']['outline'] == 'diagonal'


def test_the_diagonal_gate_follows_the_gate_of_the_naive_cells():
    gates = _diagonal()
    assert ag.gate_dependencies(gates[0]) == {'naive'}
    ag_review.rename_references(gates, 'naive', 'resting')
    assert gates[0]['gate_param']['outline_from'] == {'population': 'resting/naive'}
    left, _removed, broken = ag_review.delete_gates(_diagonal(), ['naive'])
    assert broken == [] and 'outline' not in left[0]['gate_param']


def test_a_plan_asks_for_the_diagonal_gate_where_naive_b_cells_are_gated():
    panel = {**PANEL, 'd12': 'IgD', 'd13': 'CD24'}

    def build(*names):
        built = gating_plan.build_gates(gating_plan.plan_populations(['B cell', *names], panel), panel)
        return ([g for g in built['gate_defs'] if g['gate_param'].get('outline') == 'diagonal'],
                ' '.join(r['note'] for r in built['plan']))

    (gate,), notes = build('Na\u00efve B cell', 'Transitional B cell')
    assert gate['gate_param']['outline_from']['population'].endswith('/Na\u00efve B cell')
    assert 'straight' not in notes
    asked, notes = build('Transitional B cell')
    assert not asked and 'straight thresholds; the diagonal gate needs' in notes


# -- backgating ---------------------------------------------------------------------------

def _live_cells(monocytes):
    r = np.random.default_rng(1)
    kind = r.choice(3, 20000, p=(.8, .12, .08))
    at = lambda values, s=.03: r.normal(np.array(values)[kind], s)  # noqa: E731
    return kind, np.column_stack([at((.2, monocytes, .85), .04), at((.8, .2, .3)), at((.2, .7, .3))])


def _live_gates(**params):
    return [_gate('live', 'V', 'robust_tail', populations={'viable': 'below'}, **params),
            _gate('a', 'A', 'mixture', 'live/viable', {'T': 'above', 'rest': 'below'}),
            _gate('b', 'B', 'mixture', 'live/viable', {'mono': 'above'})]


LIVE_INDEX = {'V': 0, 'A': 1, 'B': 2}


def test_a_threshold_that_cuts_into_a_population_below_is_moved():
    kind, data = _live_cells(.31)
    before = ag.train_boundaries(_live_gates(), data, LIVE_INDEX)
    assert before.masks['b']['mono'][kind == 1].mean() < .9
    out = backgating.train_with_backgating(_live_gates(), data, LIVE_INDEX)
    assert out['result'].masks['b']['mono'][kind == 1].mean() > .97
    assert out['result'].masks['live']['viable'][kind == 2].mean() < .01
    move, = out['moves']
    assert (move['gate'], move['population']) == ('live', 'b/mono')
    assert move['lost_before'] > .1 and move['lost_after'] < .03
    assert 'had cut off' in out['result'].status['live']['message']
    again = ag.train_boundaries(out['gate_defs'], data, LIVE_INDEX)
    assert _threshold(again, 'live') == pytest.approx(_threshold(before, 'live') + move['move'])
    twice = backgating.train_with_backgating(out['gate_defs'], data, LIVE_INDEX)
    assert _threshold(twice['result'], 'live') == _threshold(out['result'], 'live')


def test_thresholds_that_cut_into_nothing_or_are_set_by_hand_stay():
    _kind, data = _live_cells(.21)
    assert backgating.train_with_backgating(_live_gates(), data, LIVE_INDEX)['moves'] == []
    _kind, data = _live_cells(.31)
    out = backgating.train_with_backgating(_live_gates(fixed_threshold_x=.31), data, LIVE_INDEX)
    assert _threshold(out['result'], 'live') == .31
    done = {'live': ag.train_boundaries(_live_gates(), data, LIVE_INDEX).boundaries['live']}
    out = backgating.train_with_backgating(_live_gates(), data, LIVE_INDEX, done=done)
    assert _threshold(out['result'], 'live') == _threshold(
        ag.train_boundaries(_live_gates(), data, LIVE_INDEX), 'live')


def _stand_in_cells(n=20000):
    """CD4 T cells (A+ D+), CD8 T cells (A+ D-), more B cells (A- D-) that are
    S+ like the CD8 T cells, and other cells."""
    r = np.random.default_rng(1)
    kind = r.choice(4, n, p=[.2, .1, .5, .2])
    return np.column_stack([r.normal(np.array(means)[kind], .05) for means in
                            ((.6, .6, .42, .2), (.8, .2, .2, .2), (.2, .8, .8, .2))])


def _stand_in_gates(marked):
    gates = [_gate('t', 'A', 'mixture', populations={'T': 'above'}),
             _gate('d', 'D', 'mixture', 't/T', {'CD4': 'above', 'CD8': 'below'}),
             _gate('s', 'S', 'mixture', 'd/CD8', {'memory': 'above'})]
    if marked:
        gates[1]['populations']['CD8']['stand_in'] = True
    return gates


def test_a_cell_type_told_only_by_a_missing_marker_does_not_move_the_gate_above_it():
    data, index = _stand_in_cells(), {'A': 0, 'D': 1, 'S': 2}
    own = ag.train_boundaries(_stand_in_gates(True), data, index)

    def checked(gates, result, x, at, name):
        return {r['population'] for r in backgating.backgate_checks(gates, result, x, at, [name])}

    assert checked(_stand_in_gates(False), own, data, index, 't') == {'d/CD4', 's/memory'}
    assert checked(_stand_in_gates(True), own, data, index, 't') == {'d/CD4'}
    moved, kept = (backgating.train_with_backgating(_stand_in_gates(m), data, index)
                   for m in (False, True))
    assert 't' in {m['gate'] for m in moved['moves']}
    assert _threshold(kept['result'], 't') == _threshold(own, 't')
    # A gate above one whose marker is positive on the cell type is still checked.
    gates = [_gate('live', 'V', 'robust_tail', populations={'viable': 'below'}),
             *_stand_in_gates(True)]
    gates[1].update(parent_gate='live', parent_popul='viable')
    data = np.column_stack([data, np.random.default_rng(2).normal(.2, .03, len(data))])
    index['V'] = 3
    trained = ag.train_boundaries(gates, data, index)
    assert 's/memory' in checked(gates, trained, data, index, 'live')


def test_a_part_of_a_cell_type_does_not_move_the_gates_above_it():
    """CM and EM cells differ in C alone. The P+ ones are found in both."""
    r = np.random.default_rng(1)
    kind = r.choice(3, 20000, p=[.5, .2, .3])                 # naive, CM, EM
    data = np.column_stack([
        r.normal(np.array((.6, .6, .25))[kind], .05), r.normal(np.array((.7, .2, .2))[kind], .05),
        np.where((kind > 0) & (r.random(len(kind)) < .5), .8, .2) + r.normal(0, .03, len(kind))])
    index = {'C': 0, 'R': 1, 'P': 2}

    def gates(subset):
        memory = _gate('m', 'C', 'mixture', populations={'CM': 'x+y-', 'EM': 'x-y-'})
        memory.update(gate_type='2dsep', gate_marker_y='R')
        part = _gate('p', 'P', 'mixture', 'm/CM', {'P+': 'above'})
        if subset:
            part['populations']['P+']['subset'] = True
        return [memory, part]
    own = ag.train_boundaries(gates(True), data, index)

    def checked(subset):
        return {c['population'] for c in backgating.backgate_checks(gates(subset), own, data, index,
                                                                    ['m'])}
    assert 'p/P+' in checked(False) and 'p/P+' not in checked(True)
    out = backgating.train_with_backgating(gates(True), data, index)
    assert not [m for m in out['moves'] if m['gate'] == 'm']


def test_a_plan_marks_the_parts_of_a_cell_type():
    row = gating_plan.row
    plan = [row(['T cell'], 'CD3+', 'T cell'), row(['T cell', 'CD4'], 'CD4+;CD8-', 'CD4'),
            row(['T cell', 'CD8'], 'CD4-;CD8+', 'CD8'), row(['T cell', 'CD8', 'CD8 PD1+'], 'PD1+'),
            row(['T cell', 'CD8', 'CD8 PD1+', 'CD8 PD1+CCR7+'], 'CCR7+'),
            row(['T cell', 'CD8', 'CD8 CD38+PD1+'], 'CD38+;PD1+')]
    panel = ['FSC-A', 'FSC-H', 'SSC-A', 'Viability', 'CD3', 'CD4', 'CD8', 'CCR7', 'CD38', 'PD1']
    defs = gating_plan.build_gates(plan, {a: a for a in panel}, 'human')['gate_defs']
    marked = {p for g in defs for p, v in g['populations'].items() if v.get('subset')}
    assert marked == {'CD8 PD1+', 'CD8 PD1+CCR7+', 'CD8 CD38+PD1+'}
    plan = [row(['T'], 'CD3+', 'T cell'), row(['T', 'CD8'], 'CD8+', 'CD8'), row(['T', 'own'], 'x')]
    assert not gating_plan.is_part_of_type(plan[2]['path'], 2, plan)


def test_the_tail_beside_double_negative_cells_is_that_of_the_dimmest_group():
    r = np.random.default_rng(1)
    line = np.array([[0, .5], [1, .6]])

    def cut(values, tail):
        other = r.normal(.3, .05, len(values))
        return float(ag.curve_values(ag.lower_beside_negatives(line, values, other, .5, .58,
                                                               tail, 100), .3))
    # A few dimmer cells form a peak of their own below the negatives.
    few = np.r_[r.normal(.28, .04, 3000), r.normal(.05, .015, 150)]
    assert cut(few, .01) < .5 and np.mean(few > cut(few, .01)) < .02
    # CD8 dim T cells of the gut epithelium outnumber the CD4- CD8- ones.
    dim = np.r_[r.normal(.22, .03, 1000), r.normal(.43, .03, 2000)]
    assert .28 < cut(dim, 1e-3) < .36
    assert ag.dimmest_peak(dim) == pytest.approx(.22, abs=.01)
    assert ag.dimmest_peak(dim[:1000]) == ag.kde_mode(dim[:1000])


def test_a_plan_marks_cell_types_told_only_by_a_missing_marker():
    def marked(antigens, cd8):
        plan = [gating_plan.row(['T cell'], 'CD3+', 'T cell'),
                gating_plan.row(['T cell', 'CD4'], 'CD4+', 'CD4'),
                gating_plan.row(['T cell', 'CD8'], cd8, 'CD8')]
        defs = gating_plan.build_gates(plan, {a: a for a in antigens}, 'mouse')['gate_defs']
        return [p for g in defs for p, v in g['populations'].items() if v.get('stand_in')]

    panel = ['FSC-A', 'FSC-H', 'SSC-A', 'Viability', 'CD3', 'CD4', 'CD44', 'CD62L']
    assert marked(panel, 'CD4-') == ['CD8']
    assert marked([*panel, 'CD8'], 'CD8+') == []
    db = cell_types.gating_database('human')
    assert gating_plan.is_stand_in('CD8', [('CD4', '-')], {'CD3': '+'}, db)
    assert not gating_plan.is_stand_in('CD8', [('CD8', '+'), ('CD4', '-')], {'CD3': '+'}, db)
    assert not gating_plan.is_stand_in('CD4 Tconv EM', [('CD45RA', '-'), ('CCR7', '-')],
                                       {'CD3': '+', 'CD4': '+'}, db)
    assert not gating_plan.is_stand_in(None, [('CD4', '-')], {}, db)


def test_follicular_t_cells_are_cut_by_the_blend_on_cd4_tconv_cells():
    channels = {'d1': 'CXCR5', 'd2': 'PD1', 'd3': 'CXCR3'}
    types = {'t/CD4 Tconv': 'CD4 Tconv', 't/Treg': 'CD4 Treg'}
    gate = _gate('g', 'd1', 'replicate', 't/CD4 Tconv', {'both': 'x+y+'}, y='d2', gtype='2dsep',
                 algorithm_x='replicate', algorithm_y='robust_tail', expected_y='robust_tail',
                 replicate_x={'population': 'NK/NK', 'algorithm': 'robust_tail'})

    def rules(g, on, species='human'):
        return expression.apply_marker_rules(g, [(on, types[on])], channels, species=species,
                                             types=types)[0]

    tfh = rules(gate, 't/CD4 Tconv')
    assert [tfh['algorithm'], *(tfh['gate_param'][f'algorithm_{a}'] for a in 'xy')] == ['blend'] * 3
    assert not {'replicate_x', 'expected_y'} & set(tfh['gate_param'])
    # The regulatory ones take both thresholds from the CD4 Tconv cells beside them.
    tfr = rules(gate, 't/Treg')['gate_param']
    assert tfr['replicate_x'] == tfr['replicate_y'] == {'population': 't/CD4 Tconv',
                                                        'algorithm': 'blend'}
    # For the mouse and without the other marker the expected expression decides.
    assert rules(gate, 't/CD4 Tconv', 'mouse')['gate_param'] == gate['gate_param']
    gate['gate_marker_y'] = 'd3'
    assert rules(gate, 't/CD4 Tconv')['gate_param'] == gate['gate_param']


def test_the_cd56_threshold_is_level_below_the_cd16_negative_cells():
    def given(x, y, on):
        gate = _gate('g', 'a', 'mixture', 'NK/NK', {'dim': 'x-y+'}, y='b', gtype='2dsep')
        rule = expression.find_split_rule(gate, on, {'a': x, 'b': y})
        return expression.give_split_boundary(gate, rule)['gate_param'].get('slope_level')

    assert given('CD56', 'CD16', 'NK') is True
    assert given('FOXP3', 'CD127', None) is None
    r = np.random.default_rng(3)
    x = np.column_stack([r.normal(.3, .04, 6000), np.repeat([.45, .8], 3000) + r.normal(0, .04, 6000)])
    above = np.column_stack([r.normal(.2, .02, 6000), x[:, 1]])
    params = {'slope_negatives': 'split', 'slope_zero': .2, 'slope_above': above}
    falling, level = (ag.fit_split_threshold(x[:, 0], x[:, 1], 'mixture', {**params, **more})[0]
                      for more in ({}, {'slope_level': True}))
    assert falling[0][0] == pytest.approx(.2) and falling[0][1] < falling[1][1]
    assert level == pytest.approx(falling[1:])


def test_a_run_stopped_while_checking_keeps_the_last_complete_training():
    _kind, data = _live_cells(.31)
    rounds = []
    out = backgating.train_with_backgating(_live_gates(), data, LIVE_INDEX,
                                           progress=lambda i, _n: rounds.append(i),
                                           stop_check=lambda: len(rounds) > 1)
    assert set(out['result'].boundaries) == {'live', 'a', 'b'}
    assert out['moves'] == [] and 'threshold_shift_x' not in out['gate_defs'][0]['gate_param']


# -- thresholds that the cells contradict ----------------------------------------------------------

def _two_populations(positive=.6, share=.4, n=6000):
    """The first half: B cells with a CD27 group at *positive*; the second
    half: NK cells, whose CD27 threshold lies near 0.7."""
    r = np.random.default_rng(3)
    own = r.normal(np.where(r.random(n) < share, positive, .25), .05)
    nk = r.normal(np.where(r.random(n) < .5, .55, .85), .04)
    return np.column_stack([np.r_[own, nk], np.repeat([.8, .2], n)])


def _borrowing_gates(**params):
    lineage = _gate('lineage', 'L', 'mixture', populations={'B': 'above', 'NK': 'below'})
    return [lineage, _gate('memory', 'CD27', 'replicate', 'lineage/B',
                           replicate_x={'population': 'lineage/NK', 'algorithm': 'kde_min'}, **params)]


def _memory(data, **params):
    result = ag.train_boundaries(_borrowing_gates(**params), data, {'CD27': 0, 'L': 1})
    return _threshold(result, 'memory')


def test_a_borrowed_threshold_above_the_positive_cells_is_not_used():
    data = _two_populations()
    assert .65 < _memory(data) < .75
    assert .35 < _memory(data, borrowed_x='kde_min') < .5


@pytest.mark.parametrize('cells', [{'positive': .85}, {'share': 0.}, {'share': .01}])
def test_a_borrowed_threshold_stays_without_a_group_below_it(cells):
    data = _two_populations(**cells)
    assert _memory(data, borrowed_x='kde_min') == _memory(data)


def test_an_algorithm_changed_by_hand_is_not_checked():
    data = _two_populations()
    assert _memory(data, borrowed_x='mixture') == _memory(data)


def test_the_few_brightest_cells_are_cut_at_the_dip_below_them():
    r = np.random.default_rng(4)
    dim, bright = r.normal(.35, .1, 6000), r.normal(.8, .03, 200)
    index = {'M': 0}
    gate = _gate('cDC1', 'M', 'robust_tail', bright_group_x='robust_tail')
    cut = _threshold(ag.train_boundaries([gate], np.r_[dim, bright][:, None], index), 'cDC1')
    assert .65 < cut < .76
    plain = _gate('cDC1', 'M', 'robust_tail')
    alone = [_threshold(ag.train_boundaries([g], dim[:, None], index), 'cDC1') for g in (gate, plain)]
    assert alone[0] == alone[1]


STACKED = ('Viability', 'CD45', 'CD3', 'CD19', 'CD56', 'CD161', 'CD16', 'CD14', 'HLA-DR', 'CD11c',
           'CD141', 'CD27', 'IgD', 'CD38')


def _made(*markers):
    panel = {m: m for m in ('FSC-A', 'FSC-H', 'SSC-A', *STACKED, *markers)}
    wanted = [r['cell_type'] for r in gating_plan.gateable_populations(panel, 'human', [])]
    gates = gating_plan.build_gates(gating_plan.plan_populations(wanted, panel, 'human'), panel,
                                    'human')['gate_defs']
    return {p: g for g in gates for p in g['populations']}


def test_basophils_come_after_nk_cells_when_they_share_a_channel():
    alone, shared = _made('CD123', 'T-bet')['Basophil'], _made('T-bet_CD123')['Basophil']
    assert alone['parent_popul'] == 'Non-T non-B'
    assert shared['parent_popul'] == 'Neither NK nor ILC'
    assert shared['populations']['Basophil']['stand_in']
    assert shared['gate_param']['replicate_x'] == {'population': 'DC/DC', 'algorithm': 'kde_min'}
    assert shared['gate_param']['bright_group_x'] == 'kde_min'


def test_cdc1_are_the_brightest_for_cd141():
    gate = _made('CD123')['cDC1']
    assert gate['algorithm'] == gate['gate_param']['bright_group_x'] == 'robust_tail'


# -- checks of the trained gates -------------------------------------------------------------

def _donors(n_donors=6, n=2000):
    r = np.random.default_rng(1)
    rows = [np.column_stack([r.normal(np.where(r.random(n) < .3, .7, .25), .04),
                             r.normal(.3 if d % 2 else .6, .05, n)]) for d in range(n_donors)]
    return np.vstack(rows), np.repeat(np.arange(n_donors), n)


def test_a_threshold_that_follows_the_samples_is_unstable():
    data, donors = _donors()
    gates = [_gate('a', 'A', 'mixture'), _gate('b', 'B', 'tail'),
             _gate('below', 'A', 'mixture', 'b/neg', fixed_threshold_x=.5)]
    index = {'A': 0, 'B': 1}
    result = ag.train_boundaries(gates, data, index)
    rows = checks.gate_stability(gates, result, data, index, donors)
    found = {r['gate']: r for r in rows}
    assert rows[0]['gate'] == 'b' and found['b']['flag'] == checks.UNSTABLE
    assert found['a']['flag'] is None and found['a']['overlap_worst'] > .99
    kept = {n: _threshold(result, n) for n in result.boundaries}
    assert checks.note_stability(rows, result.status) == ['b']
    assert checks.flag_dependents(gates, result.status) == ['below']
    assert {n: _threshold(result, n) for n in result.boundaries} == kept


def test_halves_are_distinct_and_one_sample_cannot_be_split():
    assert [len(checks.donor_halves(n)) for n in (1, 4, 5, 6)] == [0, 3, 10, 10]
    big = checks.donor_halves(30)
    assert len({h.tobytes() for h in big}) == 10 and all(h.sum() == 15 for h in big)


def test_a_threshold_beyond_all_cells_is_noted():
    data, _donor = _donors()
    gates = [_gate('a', 'A', 'mixture'), _gate('beyond', 'A', 'mixture')]
    result = ag.train_boundaries(gates, data, {'A': 0, 'B': 1})
    for entry in result.boundaries['beyond'].values():
        entry['threshold_x'] = .99
    assert checks.flag_one_sided(gates, result, data, {'A': 0, 'B': 1}) == ['beyond']
    assert result.status['a']['flag'] is None


# -- cluster ID ---------------------------------------------------------------------------------

def test_cluster_id_leaves_out_cells_of_other_tissues():
    cluster_id = pytest.importorskip('drc_cluster_id')
    db = cluster_id.load_cell_type_database()
    names = lambda tissue: {e['cell_type'] for e in  # noqa: E731
                            cluster_id.filter_cell_type_db_by_tissue(db, tissue)}
    assert cluster_id.filter_cell_type_db_by_tissue(db, None) is db
    assert 'Microglia' in names('Brain') and 'Kupffer cell' not in names('Brain')
    assert not {'Microglia', 'Kupffer cell'} & names('Blood') and 'CD4' in {n[:3] for n in names('Blood')}
    assert 'Brain' in cluster_id.database_tissues()


# -- what is logged about a gate ------------------------------------------------

def test_a_slope_tried_and_not_needed_is_no_warning(caplog):
    r = np.random.default_rng(4)
    # Too few cells for a threshold along the gap.
    data = np.vstack([r.normal(.2, .04, (90, 2)), r.normal(.7, .04, (90, 2))])

    def messages(**params):
        caplog.clear()
        gate = _gate('A', 'a', 'robust_tail', y='b', gtype='2dsep', boundary_shape_x='sloped', **params)
        with caplog.at_level('DEBUG', logger=ag.log.name):
            result = ag.run_gating([gate], data, {'a': 0, 'b': 1})
        assert 'straight threshold was used' in result.status['A']['message']
        return {m.levelname for m in caplog.records if 'straight threshold' in m.message}

    assert messages(slope_negatives='auto') == {'DEBUG'}
    assert messages(slope_negatives='split', slope_min_events=5000) == {'WARNING'}


# -- CD44 between naive and memory T cells, calculated on the CD62L+ cells ------------

def _naive_and_memory(r, naive, memory, n=4000):
    return np.r_[r.normal(.3, .06, round(n * naive)), r.normal(.65, .05, round(n * memory))]


def test_nearly_all_naive_cells_are_cut_at_their_upper_edge():
    r = np.random.default_rng(1)
    other = _naive_and_memory(r, .1, .9)
    t = ag.threshold_naive(_naive_and_memory(r, .98, .02), other)
    assert t == pytest.approx(.3 + 2.326 * .06, abs=.025)
    two = np.r_[r.normal(.3, .05, 1500), r.normal(.45, .04, 2500)]   # two levels on naive cells
    t = ag.threshold_naive(two, other)
    assert np.mean(two > t) < .05 and np.mean(other[other > .55] < t) < .03


def test_naive_and_central_memory_cells_are_cut_where_their_mixture_crosses():
    r = np.random.default_rng(1)
    x = _naive_and_memory(r, .5, .5)
    assert ag.threshold_naive(x, _naive_and_memory(r, .05, .95)) == ag.threshold_mixture(x)
    old = ag.threshold_naive(_naive_and_memory(r, .2, .8), _naive_and_memory(r, .05, .95))
    assert .42 < old < .55


def test_a_few_stray_bright_cells_are_not_taken_for_the_memory_peak():
    r = np.random.default_rng(1)
    other, x = _naive_and_memory(r, .1, .9), r.normal(.3, .06, 200)
    stray = np.r_[x, r.normal(.9, .005, 4)]
    assert ag.threshold_naive(stray, other) == pytest.approx(ag.threshold_naive(x, other), abs=.04)


def test_without_naive_cells_all_cells_of_the_gate_are_used():
    r = np.random.default_rng(1)
    other, few = _naive_and_memory(r, .1, .9), r.normal(.3, .06, 40)
    assert ag.threshold_naive(few, other) is None
    assert ag.threshold_naive(r.normal(.65, .05, 2000), other) is None
    assert ag.threshold_naive(np.full(200, .3), other) is None
    t = ag.compute_threshold(few, 'mixture', {'mixture_cut': 'naive', 'other_cells': other})
    assert t == ag.threshold_blend(np.r_[few, other])
    gate = _gate('memory', 'CD44', 'mixture', y='CD62L', gtype='2dsep', populations={'naive': 'x-y+'},
                 algorithm_x='mixture', mixture_cut_x='naive', within_x='+', algorithm_y='blend',
                 fixed_threshold_y=.5)
    data = np.column_stack([np.r_[few, other], np.r_[np.full(40, .8), np.full(len(other), .1)]])
    calculator = ag.GateCalculator()
    out = calculator._calc_2dsep(data, gate, {'CD44': 0, 'CD62L': 1})
    assert out and any(ag.NO_NAIVE_CELLS in str(n) for n in calculator.notes)


def test_cd4_and_cd8_have_their_own_cd44_threshold_and_tregs_copy_it():
    panel = {m: m for m in ('CD45', 'CD3', 'CD19', 'CD4', 'CD8', 'Foxp3', 'CD25', 'CD44', 'CD62L')}
    wanted = ['CD4 Tconv', 'CD4 Treg', 'Naïve CD4 Tconv', 'Memory CD4 Tconv', 'Naïve CD4 Treg',
              'Memory CD4 Treg', 'Naïve CD8', 'Memory CD8']
    defs = gating_plan.build_gates(gating_plan.plan_populations(wanted, panel, 'mouse'), panel,
                                   'mouse')['gate_defs']
    defs = [g for g in defs if 'CD44' in (g.get('gate_marker_x'), g.get('gate_marker_y'))]
    own = [g for g in defs if ag.has_naive_cut(g)]
    assert len(defs) == 3 and len(own) == 2
    for g in own:
        axis = 'x' if g['gate_marker_x'] == 'CD44' else 'y'
        assert g['gate_param'][f'within_{axis}'] == '+'
        assert g['gate_param'][f'algorithm_{axis}'] == 'mixture'
        assert not backgating._movable(g, axis)
    treg = next(g for g in defs if not ag.has_naive_cut(g))
    source = next(g for g in own if 'CD4 Tconv' in g['gate_name'])
    for axis in ('x', 'y'):
        assert treg['gate_param'][f'algorithm_{axis}'] == 'replicate'
        assert treg['gate_param'][f'replicate_{axis}'] == {'gate': source['gate_name']}
        assert f'mixture_cut_{axis}' not in treg['gate_param']


# -- activation markers on T cells, calculated on naive cells ------------------------

EDGE = .3 + 3.09 * .05
TAIL = .3 + 3.72 * .05        # robust tail at the default tail fraction


def test_the_upper_edge_follows_the_negative_cells():
    r = np.random.default_rng(1)
    naive = r.normal(.3, .05, 5000)
    edge = ag.threshold_upper_edge(naive)
    assert edge == pytest.approx(EDGE, abs=.015)
    assert ag.threshold_upper_edge(np.r_[naive, r.normal(.7, .08, 300)]) == pytest.approx(EDGE, abs=.015)
    assert ag.threshold_upper_edge(np.r_[naive, r.uniform(-.2, .3, 500)]) == pytest.approx(EDGE, abs=.015)
    assert ag.threshold_upper_edge(naive, 1e-2) < edge
    assert ag.threshold_upper_edge(naive, 1e-6) == edge
    assert ag.compute_threshold(naive, 'upper_edge', {'tail_fraction': 1e-4}) == edge
    two = ag.threshold_upper_edge(np.r_[r.normal(.3, .05, 3000), r.normal(.7, .05, 2000)])
    assert .42 < two < .6
    assert ag.threshold_upper_edge(np.full(200, .3)) == pytest.approx(.3)


NAIVE_4 = 'Naïve CD4 Tconv & Memory CD4 Tconv/Naïve CD4 Tconv'
NAIVE_8 = 'Naïve CD8 & Memory CD8/Naïve CD8'


def _model(populations, markers, on, extra, species='mouse'):
    panel = {m: m for m in ('CD45', 'CD3', 'CD19', 'CD4', 'CD8', 'Foxp3', 'CD25', *markers)}
    plan = gating_plan.plan_populations(populations, panel, species)
    paths = [e['path'] for e in plan]
    for p in on:
        above = next(e['path'] for e in plan if e['population'] == p)
        paths += [f'{above} > {m}+' for m in extra]
    defs = gating_plan.build_gates(gating_plan.plan_hierarchy(paths, panel, species), panel,
                                   species)['gate_defs']
    return {g['gate_name']: g for g in defs}


def _mouse_model():
    return _model(['CD4 Tconv', 'CD4 Treg', 'Naïve CD4 Tconv', 'Memory CD4 Tconv', 'Naïve CD8',
                   'Memory CD8'], ['CD44', 'CD62L', 'PD-1', 'CD103', 'CD127'],
                  ['CD4 Treg', 'CD4 Tconv', 'Memory CD4 Tconv', 'CD8 Tconv'],
                  ['PD-1', 'CD103', 'CD127'])


def _source(defs, gate):
    return defs[gate]['gate_param'].get('replicate_x') or {}


def test_the_subsets_of_a_lineage_share_the_threshold_of_its_naive_cells():
    defs = _mouse_model()
    for on in ('CD4 Treg', 'CD4 Tconv', 'Memory CD4 Tconv'):
        src = _source(defs, f'PD-1+ ({on})')
        assert (src['population'], src['algorithm']) == (NAIVE_4, 'robust_tail')
        assert src['beside'] == {'population': NAIVE_8} and src['otherwise']['algorithm']
        assert src['at_least_above'] == expression.NAIVE_ABOVE
        assert not backgating._movable(defs[f'PD-1+ ({on})'], 'x')
    assert _source(defs, 'PD-1+ (CD8 Tconv)')['population'] == NAIVE_8
    assert _source(defs, 'CD127+ (CD4 Tconv)').get('algorithm') != 'robust_tail'   # on naive cells
    assert 'otherwise' not in _source(defs, NAIVE_4.split('/')[0])
    plain = _model(['CD4 Tconv', 'CD4 Treg'], ['PD-1'], ['CD4 Treg', 'CD4 Tconv'], ['PD-1'])
    assert not any('otherwise' in _source(plain, g) for g in plain)


def test_human_panels_use_the_cd45ra_ccr7_cells():
    defs = _model(['CD4 Tconv', 'CD4 Treg', 'CD8 Tconv', 'Naïve CD4 Tconv', 'CD4 Tconv CM',
                   'CD4 Tconv EM', 'Naïve CD8 Tconv', 'CD8 Tconv EM'],
                  ['CD127', 'CD45RA', 'CCR7', 'PD-1', 'CD69', 'CD28'],
                  ['CD4 Treg', 'CD4 Tconv EM', 'CD8 Tconv'], ['PD-1', 'CD69', 'CD28'], 'human')
    for m in ('PD-1', 'CD69'):
        treg = _source(defs, f'{m}+ (CD4 Treg)')['population']
        assert treg.endswith('/Naïve CD4 Tconv')
        assert treg == _source(defs, f'{m}+ (CD4 Tconv EM)')['population']
        assert _source(defs, f'{m}+ (CD8 Tconv)')['population'].endswith('/Naïve CD8 Tconv')
    assert _source(defs, 'CD28+ (CD8 Tconv)').get('algorithm') != 'robust_tail'


def test_a_tail_fraction_of_one_subset_does_not_move_the_shared_threshold():
    g = _mouse_model()['PD-1+ (CD4 Treg)']
    g['gate_param']['tail_fraction'] = .01
    expression._share_naive_tail(g)
    assert 'tail_fraction' not in g['gate_param']
    assert g['gate_param']['replicate_x']['otherwise']['tail'] == .01


def _naive_run(n_naive=3000, naive_8=.3):
    """CD4 and CD8 cells, naive or memory, with a marker on the memory cells."""
    r = np.random.default_rng(1)
    data = np.column_stack([
        np.r_[np.zeros(n_naive), np.ones(2000), np.full(3000, 2.), np.full(2000, 3.)],
        np.r_[r.normal(.3, .05, n_naive), r.normal(.55, .12, 2000), r.normal(naive_8, .05, 3000),
              r.normal(.55, .12, 2000)]])

    def split(name, parent, at, below, above):
        return _gate(name, 'cells', 'mixture', parent, {below: 'below', above: 'above'},
                     fixed_threshold_x=at)

    def marker(name, parent, source, beside):
        return _gate(name, 'PD-1', 'replicate', parent, replicate_x={
            'population': source, 'algorithm': 'robust_tail', 'beside': {'population': beside},
            'otherwise': {'algorithm': 'mixture'}})

    defs = [split('T', None, 1.5, 'CD4', 'CD8'), split('four', 'T/CD4', .5, 'naive', 'memory'),
            split('eight', 'T/CD8', 2.5, 'naive8', 'memory8'),
            marker('a', 'four/memory', 'four/naive', 'eight/naive8'),
            marker('b', 'T/CD4', 'four/naive', 'eight/naive8'),
            marker('c', 'T/CD8', 'eight/naive8', 'four/naive')]
    result = ag.run_gating(defs, data, {'cells': 0, 'PD-1': 1})
    return result, ' '.join(str(s) for s in result.status.values())


def test_trained_subsets_have_one_threshold_from_naive_cells():
    result, _notes = _naive_run()
    assert _threshold(result, 'a') == pytest.approx(TAIL, abs=.02)
    assert _threshold(result, 'a') == _threshold(result, 'b')
    result, notes = _naive_run(naive_8=.5)          # naive CD8 cells carry the marker
    assert _threshold(result, 'c') == _threshold(result, 'a')
    assert 'naive8 carry it; threshold of naive' in notes


def test_some_naive_cells_stay_above_the_threshold():
    """A wide background can place the tail above all naive cells."""
    r = np.random.default_rng(1)

    def thresholds(naive):
        data = np.column_stack([np.r_[np.zeros(len(naive)), np.ones(2000)],
                                np.r_[naive, r.normal(.55, .1, 2000)]])
        split = _gate('T', 'cells', 'mixture', None, {'naive': 'below', 'memory': 'above'},
                      fixed_threshold_x=.5)
        gates = [_gate(name, 'PD-1', 'replicate', 'T/memory', replicate_x={
            'population': 'T/naive', 'algorithm': 'robust_tail', **limit})
            for name, limit in (('free', {}), ('limited', {'at_least_above': .005}))]
        out = ag.run_gating([split, *gates], data, {'cells': 0, 'PD-1': 1})
        return _threshold(out, 'free'), _threshold(out, 'limited')

    wide = r.normal(.3, .05, 3000)
    wide = wide[abs(wide - .3) < .12]          # bounded: the tail lies above every cell
    free, limited = thresholds(wide)
    assert np.mean(wide > free) == 0
    assert .005 <= np.mean(wide > limited) < .008        # the highest events are trimmed first
    # A threshold below the limit stays as it is.
    free, limited = thresholds(np.r_[r.normal(.3, .05, 3000), r.normal(.7, .05, 100)])
    assert free == limited


def test_with_too_few_naive_cells_the_earlier_method_is_used():
    result, notes = _naive_run(n_naive=60)
    assert 'only 60 cells of naive, too few for its threshold' in notes
    assert abs(_threshold(result, 'b') - TAIL) > .02
    assert 'rests on only 300 cells of naive' in _naive_run(n_naive=300)[1]


def test_the_naive_source_follows_renames_copies_and_deletions():
    import ag_review
    defs = list(_mouse_model().values())
    old = NAIVE_8.split('/')[0]
    gate = next(g for g in defs if g['gate_name'] == 'PD-1+ (CD4 Treg)')
    assert old in ag.gate_dependencies(gate, ag.gates_by_name(defs))
    ag_review.rename_references(defs, old, 'eight')
    next(g for g in defs if g['gate_name'] == old)['gate_name'] = 'eight'
    src = gate['gate_param']['replicate_x']
    assert src['beside']['population'] == 'eight/Naïve CD8'
    assert 'PD-1+ (CD4 Treg)' not in ag_review._clear_sources(defs, {'eight'})
    assert 'beside' not in src and src['population'] == NAIVE_4
    assert 'PD-1+ (CD4 Treg)' in ag_review._clear_sources(defs, {NAIVE_4.split('/')[0]})
