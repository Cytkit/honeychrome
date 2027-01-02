"""
test_ag_autogating_engine.py
----------------------------
Tests of the threshold algorithms, sloped boundaries, scatter gates and
borrowed thresholds the Automated Gating engine shares with the AutoGating R
package. Reference values were calculated by the R package on the same
simulated events; those that involve a Gaussian mixture allow for the
different fitting routines of the two.

Usage:
    pytest tests/test_ag_autogating_engine.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_PLUGIN_DIR = Path(__file__).resolve().parents[1] / 'src' / 'honeychrome' / 'bundled_plugins'
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

import ag_core as ag  # noqa: E402
import ag_density_path  # noqa: E402
import ag_expression  # noqa: E402
import ag_landmarks  # noqa: E402
import ag_review  # noqa: E402
import ag_thresholds_above as above  # noqa: E402

AT = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]


def _events():
    """One-marker samples, and two pairs of markers (value, other marker)."""
    r = np.random.default_rng(11)

    def n(m, s, k):
        return r.normal(m, s, k)

    one = {'rare': np.concatenate([n(.25, .05, 3900), n(.6, .05, 100)]),
           'dim': np.concatenate([n(.3, .06, 2800), n(.45, .07, 1200)]),
           'outliers': np.concatenate([n(.3, .05, 4000), r.uniform(-.4, .1, 30)]),
           'positive': np.concatenate([n(.25, .04, 120), n(.7, .07, 3900)])}
    c = np.concatenate([n(.25, .05, 3000), n(.7, .06, 3000)])
    lift = np.clip(c - .3, 0, 1)
    v = r.normal(.25 + .05 * lift, .035 + .05 * lift)
    positive = r.random(6000) < np.where(c < .45, .12, .01)
    v[positive] = n(.65, .05, int(positive.sum()))
    m = np.concatenate([n(.25, .05, 3000), n(.7, .06, 3000)])
    w = n(.25, .04, 6000)
    positive = r.random(6000) < np.where(m < .45, .02, .95)
    w[positive] = n(.65, .05, int(positive.sum()))
    return one, (v, c), (w, m)


ONE, SPLIT, ABOVE = _events()


def _gate(name, gtype, x, y=None, parent=None, algorithm='mixture', populations=None, number=1,
          **params):
    gate, pop = parent.split('/') if parent else (None, 'root')
    return {'gate_number': number, 'gate_name': name, 'gate_type': gtype, 'gate_marker_x': x,
            'gate_marker_y': y, 'parent_gate': gate, 'parent_popul': pop,
            'populations': populations or ag.default_populations_for_type(gtype),
            'algorithm': algorithm, 'gate_param': params, 'stats_parent': {}, 'origin_gate': None}


# ---------------------------------------------------------------------------
# One-marker algorithms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('name, robust, positive, blend, bandwidth, densest', [
    ('rare', .41475, .09136, .41475, .00952, .25893),
    ('dim', .49139, -.07001, .39052, .01581, .30112),
    ('outliers', .45655, .14506, .45655, .01025, .29851),
    ('positive', .95628, .49850, .95628, .01409, .70726)])
def test_one_marker_values_match_autogating(name, robust, positive, blend, bandwidth, densest):
    x = ONE[name]
    assert ag.threshold_robust_tail(x, 1e-3) == pytest.approx(robust, abs=2e-4)
    assert ag.threshold_positive_tail(x, 1e-3) == pytest.approx(positive, abs=2e-4)
    assert ag.threshold_blend(x, 1e-3) == pytest.approx(blend, abs=5e-3)
    assert ag.sheather_jones_bandwidth(x) == pytest.approx(bandwidth, abs=5e-5)
    assert ag.densest_value(x) == pytest.approx(densest, abs=2e-3)


def test_robust_tail_is_hardly_moved_by_outliers():
    clean = ONE['outliers'][:4000]
    moved = {a: abs(ag.compute_threshold(ONE['outliers'], a, {'tail_fraction': 1e-3})
                    - ag.compute_threshold(clean, a, {'tail_fraction': 1e-3}))
             for a in ('tail', 'robust_tail')}
    assert moved['robust_tail'] < 0.01 < moved['tail']


def test_blend_lies_between_tail_and_mixture():
    r = np.random.default_rng(0)
    for gap in (0.05, 0.1, 0.15, 0.2, 0.4):
        x = np.concatenate([r.normal(.25, .05, 3000), r.normal(.25 + gap, .05, 2000)])
        ends = sorted((ag.threshold_robust_tail(x), ag.threshold_mixture(x)))
        assert ends[0] - 1e-9 <= ag.threshold_blend(x) <= ends[1] + 1e-9


@pytest.mark.parametrize('algorithm', ag.THRESHOLD_ALGORITHMS)
@pytest.mark.parametrize('x', [np.array([]), np.array([.3]), np.full(200, .3),
                               np.linspace(0, 1, 15)])
def test_algorithms_accept_small_and_constant_samples(algorithm, x):
    assert np.isfinite(ag.compute_threshold(x, algorithm, {}))


def test_every_offered_algorithm_is_calculated():
    x = np.concatenate([ONE['dim'], np.random.default_rng(1).normal(.8, .04, 900)])
    fallback = ag.threshold_tail(x)
    for algorithm in set(ag.THRESHOLD_ALGORITHMS) - {'tail'}:
        assert ag.compute_threshold(x, algorithm, {}) != fallback
        assert algorithm in ag.ALGORITHM_COLOURS
    for kind in ag.THRESHOLD_TYPES:
        assert set(ag.THRESHOLD_ALGORITHMS) <= set(ag.ALGORITHMS_BY_GATE_TYPE[kind])


def test_default_algorithms_are_unchanged():
    assert ag.default_algorithm_for_type('1dsep') == 'tail'
    assert ag.default_algorithm_for_type('2dsep') == 'tail'
    assert ag.default_algorithm_for_type('free') == 'all'


def test_threshold_without_negatives():
    r = np.random.default_rng(2)
    both_positive = np.concatenate([r.normal(.6, .04, 3000), r.normal(.75, .04, 3000)])
    t = ag.threshold_mixture(both_positive)
    lowered = ag.threshold_without_negatives(both_positive, t, 0.1)
    assert t > .6 and lowered < .55
    with_negatives = np.concatenate([r.normal(.12, .04, 3000), r.normal(.75, .04, 3000)])
    t = ag.threshold_mixture(with_negatives)
    assert ag.threshold_without_negatives(with_negatives, t, 0.1) == t


def test_dim_cells_get_a_lower_threshold_only_where_marked():
    knots = ag.stepped_threshold(*SPLIT, .5, .1)
    assert knots.T.ravel() == pytest.approx([.47856, .47937, .5, .11145], abs=3e-3)
    gate = _gate('g', '1dsep', 'A', 'B', lower_on_positive=True)
    assert ag.gate_channels(gate) == ['A', 'B']
    r = np.random.default_rng(3)
    bright = np.column_stack([r.normal(.7, .04, 4000), r.normal(.2, .04, 4000)])
    dim = np.column_stack([r.normal(.42, .04, 1500), r.normal(.7, .04, 1500)])
    marked = np.column_stack([r.normal(.7, .04, 1500), r.normal(.7, .04, 1500)])
    low = np.column_stack([r.normal(.15, .05, 4000), r.normal(.2, .04, 4000)])
    data = np.vstack([bright, dim, marked, low])
    result = ag.run_gating([gate], data, {'A': 0, 'B': 1})
    positive = result.masks['g']['pos']
    assert positive[4000:5500].mean() > .97 and positive[7000:].mean() < .01


# ---------------------------------------------------------------------------
# Sloped boundaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('negatives', ['split', 'auto'])
def test_split_boundary_matches_autogating(negatives):
    v, c = SPLIT
    knots, note = ag.fit_sloped_threshold(v, c, 'robust_tail', {
        'slope_negatives': negatives, 'tail_fraction': 1e-3, 'slope_zero': .1,
        'slope_above': np.column_stack([v + .01, c]), 'axis_lo': 0.0, 'axis_hi': 1.0})
    assert note == ''
    at = AT if negatives == 'split' else AT[-2:]
    assert ag.curve_values(knots, at) == pytest.approx(
        [.35642, .35642, .36200, .38621, .41042, .42909][-len(at):], abs=2e-3)
    assert np.all(np.diff(knots[:, 1]) >= 0)


def test_each_side_of_the_other_marker_has_a_cut_of_its_own():
    """CD4 and CD8 T cells and a few cells without either. CD4 spreads on
    the CD8 T cells."""
    r = np.random.default_rng(7)
    cd4 = np.concatenate([r.normal(.65, .03, 10000), r.normal(.2, .07, 9000),
                          r.normal(.16, .03, 600)])
    cd8 = np.concatenate([r.normal(.25, .04, 10000), r.normal(.72, .04, 9000),
                          r.normal(.25, .04, 600)])
    params = {'slope_negatives': 'auto', 'tail_fraction': 1e-4}
    knots, _ = ag.fit_sloped_threshold(cd4, cd8, 'mixture', params)
    straight = ag.compute_threshold(cd4, 'mixture', {})
    low, high = ag.curve_values(knots, [.2, .7])
    tail = ag.threshold_robust_tail(cd4[(cd8 < .5) & (cd4 < straight)], 1e-4)
    assert low == pytest.approx(tail, abs=5e-3) and low < straight - .08
    assert high == pytest.approx(float(ag.curve_values(knots[:, [0, 2]], .7)))
    # A move up takes the lower part back before it moves the rest.
    assert ag.curve_values(ag.shift_knots(knots, .05), [.2, .7]) == pytest.approx([low + .05, high])
    lowered = np.max(knots[:, 2] - knots[:, 1])
    assert ag.shift_knots(knots, lowered + .01)[:, 1] == pytest.approx(knots[:, 2] + .01)
    knots, _ = ag.fit_sloped_threshold(cd4, cd8, 'mixture', {**params, 'slope_min_events': 5000})
    assert knots.shape[1] == 2


def test_auto_boundary_follows_the_gap_for_markers_of_the_same_cells():
    r = np.random.default_rng(4)
    positive = r.random(6000) < .5
    c = np.where(positive, r.normal(.7, .05, 6000), r.normal(.25, .05, 6000))
    v = np.where(positive, r.normal(.7, .05, 6000), r.normal(.25, .05, 6000))
    knots, note = ag.fit_sloped_threshold(v, c, 'mixture', {'slope_negatives': 'auto'})
    along, _ = ag_density_path.density_path(v, c, ag.compute_threshold(v, 'mixture', {}))
    at = [.6, .7, .8]
    assert note == '' and ag.curve_values(knots, at) == pytest.approx(
        ag.curve_values(along, at), abs=5e-3)


def _pair_of_populations(n=20000):
    """Two populations that exclude each other, as CD4 and CD8 T cells."""
    r = np.random.default_rng(3)
    a = r.random(n) < .5
    return (np.where(a, r.normal(.58, .04, n), r.normal(.44, .04, n)),
            np.where(a, r.normal(.25, .06, n), r.normal(.65, .06, n)), a)


def test_threshold_bends_along_the_gap_and_keeps_its_height():
    v, c, a = _pair_of_populations()
    knots, note = ag_density_path.density_path(v, c, .51)
    low, high = ag.curve_values(knots, [.25, .65])
    assert note == '' and low < .49 and high > .53
    assert (low + high) / 2 == pytest.approx(.51, abs=.02)
    assert np.mean((v >= .51) == a) < .97
    assert np.mean((v >= ag.curve_values(knots, c)) == a) > .985


def test_threshold_along_the_gap_stays_where_it_is_held():
    v, c, _ = _pair_of_populations()
    knots, _ = ag_density_path.density_path(v, c, .51, hold=lambda x: x >= .45)
    assert np.all(knots[knots[:, 0] >= .45, 1] == .51)


def test_threshold_is_straight_without_a_gap_or_cells():
    r = np.random.default_rng(4)
    knots, _ = ag_density_path.density_path(r.normal(.2, .04, 20000), r.random(20000), .6)
    assert np.ptp(knots[:, 1]) < .02
    knots, note = ag_density_path.density_path(r.random(50), r.random(50), .5)
    assert knots is None and 'straight threshold was used' in note


def test_cd44_bends_only_on_the_side_it_was_not_calculated_on():
    r = np.random.default_rng(6)
    naive = r.random(20000) < .6
    data = np.column_stack([np.where(naive, r.normal(.3, .05, 20000), r.normal(.65, .06, 20000)),
                            np.where(naive, r.normal(.7, .05, 20000), r.normal(.3, .07, 20000))])
    gate = ag_expression.give_slopes({
        'gate_name': 'g', 'gate_type': '2dsep', 'algorithm': 'mixture', 'gate_marker_x': 'a',
        'gate_marker_y': 'b', 'populations': {'naive': {'region': 'x-y+'}},
        'gate_param': {'within_x': '+'}}, {'a': 'CD44', 'b': 'CD62L'})
    assert gate['gate_param']['slope_negatives'] == 'gap'
    entry = ag.GateCalculator({}, {})._calc_2dsep(data, gate, {'a': 0, 'b': 1})['naive']
    x, y = np.asarray(entry['curve_x']), np.asarray(entry['curve_y'])
    assert np.ptp(x[x[:, 0] > y[:, 1].max(), 1]) < 1e-9


@pytest.mark.parametrize('algorithm, expected', [
    ('mixture', [.42955, .42955, .42955, .44689, .44689, .44689]),
    ('blend', [.42978, .42978, .42978, .44712, .44712, .44712]),
    ('robust_tail', [.37484, .37484, .37484, .38541, .38541, .38541])])
def test_threshold_from_above_matches_autogating(algorithm, expected):
    w, m = ABOVE
    pair = np.column_stack([w, m])
    kept = (w > .45) | (np.arange(1, len(w) + 1) % 10 == 0)
    params = {'tail_fraction': 1e-3, 'axis_lo': ag.default_axis_lo(algorithm), 'axis_hi': .99}
    knots = above.threshold_from_above([pair, pair[kept]], 1, algorithm, params)
    assert ag.curve_values(knots, AT) == pytest.approx(expected, abs=5e-3)


@pytest.mark.parametrize('algorithm, expected', [
    ('mixture', [.43415, .43415, .43771, .46193, .47328, .53997]),
    ('robust_tail', [.34160, .34160, .34160, .36961, .38960, .45102])])
def test_traced_threshold_matches_autogating(algorithm, expected):
    params = {'tail_fraction': 1e-3, 'axis_lo': ag.default_axis_lo(algorithm), 'axis_hi': .99}
    knots = above.traced_threshold(*SPLIT, algorithm, params)
    assert ag.curve_values(knots, AT) == pytest.approx(expected, abs=1.5e-2)


def test_marker_most_cells_carry_uses_the_populations_above():
    """The few negatives of the gated population do not set the threshold,
    and the gate definition is left as it was."""
    r = np.random.default_rng(5)
    n = 12000
    lineage = np.concatenate([r.normal(.7, .04, n // 2), r.normal(.25, .04, n // 2)])
    other = np.where(r.random(n) < .5, r.normal(.7, .05, n), r.normal(.25, .05, n))
    carried = np.where(lineage > .5, r.random(n) < .96, r.random(n) < .1)
    marker = np.where(carried, r.normal(.55, .08, n), r.normal(.22, .04, n))
    data = np.column_stack([lineage, other, marker])
    index = {'L': 0, 'O': 1, 'M': 2}
    gates = [_gate('Clean', '1dsep', 'L', algorithm='mixture',
                   populations={'all': {'label': 'all', 'region': 'above'}}, number=1),
             _gate('T', '1dsep', 'L', parent='Clean/all', number=2),
             _gate('M', '2dsep', 'M', 'O', parent='T/pos', number=3, boundary_shape_x='sloped',
                   slope_negatives='auto')]
    gates[0]['gate_param']['fixed_threshold_x'] = 0.0
    gates[1]['gate_param']['fixed_threshold_x'] = 0.5
    before = repr(gates)
    result = ag.run_gating(gates, data, index)
    assert repr(gates) == before
    assert 'taken from the populations above' in result.status['M']['message']
    entry = next(iter(result.boundaries['M'].values()))
    assert .3 < entry['curve_x'][0][1] < .42


# ---------------------------------------------------------------------------
# Gate parameters
# ---------------------------------------------------------------------------

def test_threshold_shift_moves_straight_and_sloped_thresholds():
    v, c = SPLIT
    data, index = np.column_stack([v, c]), {'A': 0, 'B': 1}
    for params in ({}, {'boundary_shape_x': 'sloped'}):
        entries = []
        for shift in (0.0, 0.02):
            gate = _gate('g', '2dsep', 'A', 'B', threshold_shift_x=shift, **params)
            entries.append(next(iter(ag.run_gating([gate], data, index).boundaries['g'].values())))
        assert entries[1]['threshold_x'] - entries[0]['threshold_x'] == pytest.approx(.02)
        assert entries[1]['threshold_y'] == entries[0]['threshold_y']
        if params:
            moved = np.array(entries[1]['curve_x']) - np.array(entries[0]['curve_x'])
            assert moved[:, 1] == pytest.approx(.02) and moved[:, 0] == pytest.approx(0)
    # A threshold placed by hand is drawn where it was put.
    drawn = ag.GateCalculator().threshold_boundaries(gate, 0.4, 0.5)
    assert next(iter(drawn.values()))['threshold_x'] == 0.4


def test_threshold_within_one_side_of_the_other():
    r = np.random.default_rng(6)
    x = np.concatenate([r.normal(.25, .04, 3000), r.normal(.7, .04, 6000)])
    y = np.concatenate([r.normal(.25, .04, 1500), r.normal(.45, .04, 1500), r.normal(.75, .05, 6000)])
    data, index = np.column_stack([x, y]), {'A': 0, 'B': 1}
    gates = {w: _gate('g', '2dsep', 'A', 'B', **({'within_y': w} if w else {})) for w in ('', '-')}
    t = {w: next(iter(ag.run_gating([g], data, index).boundaries['g'].values()))['threshold_y']
         for w, g in gates.items()}
    assert t[''] > .5
    assert t['-'] == pytest.approx(.35, abs=.02)


def test_borrowed_tail_threshold():
    r = np.random.default_rng(7)
    lineage = np.concatenate([r.normal(.25, .04, 20000), r.normal(.7, .04, 300)])
    marker = np.concatenate([r.normal(.25, .04, 20000), r.normal(.3, .1, 300)])
    data, index = np.column_stack([lineage, marker]), {'L': 0, 'M': 1}
    everything = {'all': {'label': 'all', 'region': 'above'}}
    gates = [_gate('All', '1dsep', 'L', populations=everything, number=1, fixed_threshold_x=-1.0),
             _gate('L', '1dsep', 'L', parent='All/all', number=2, fixed_threshold_x=0.5),
             _gate('M', '1dsep', 'M', parent='L/pos', algorithm='tail', number=3)]
    own, borrowed = (ag.run_gating(gates, data, index, borrow_below=b) for b in (0, 1000))
    on_all = ag.run_gating([gates[0], dict(gates[2], parent_gate='All', parent_popul='all')],
                           data, index)

    def threshold(result):
        return next(iter(result.boundaries['M'].values()))['threshold_x']

    assert threshold(borrowed) == pytest.approx(threshold(on_all), abs=1e-9)
    assert threshold(own) > threshold(borrowed) + .05
    assert 'calculated on All/all' in borrowed.status['M']['message']
    assert own.status['M']['message'] == ''
    assert gates[2]['algorithm'] == 'tail' and 'replicate_x' not in gates[2]['gate_param']


# ---------------------------------------------------------------------------
# Scatter gates
# ---------------------------------------------------------------------------

LANDMARKS = {'markers': {'CD3': 'T', 'CD14': 'M'}, 'viability': 'V'}


def _scatter_sample():
    r = np.random.default_rng(8)

    def cells(n, forward, side, **stain):
        out = {k: r.normal(.22, .04, n) for k in 'VTM'}
        out.update({k: r.normal(.7, .05, n) for k in stain})
        return np.column_stack([r.normal(*forward, n), r.normal(*side, n), *(out[k] for k in 'VTM')])

    parts = {'t': cells(4000, (.38, .03), (.12, .02), T=1),
             'dying': cells(900, (.2, .02), (.11, .02), T=1, V=1),
             'small': cells(500, (.2, .02), (.11, .02), T=1),
             'mono': cells(1500, (.52, .05), (.3, .04), M=1),
             'debris': cells(8000, (.08, .03), (.05, .02))}
    names = np.concatenate([[k] * len(p) for k, p in parts.items()])
    return np.vstack(list(parts.values())), names


def test_landmark_gate_keeps_cells_and_leaves_debris_out():
    data, names = _scatter_sample()
    index = {c: i for i, c in enumerate(['F', 'S', 'V', 'T', 'M'])}
    gate = _gate('Cells', 'free', 'F', 'S', algorithm='landmarks', landmarks=LANDMARKS,
                 populations={'cells': {'label': 'cells'},
                              'rest': {'label': 'rest', 'region': 'outside'}})
    assert set(ag.referenced_channels(gate)) == set(index)
    result = ag.run_gating([gate], data, index)
    inside, rest = result.masks['Cells']['cells'], result.masks['Cells']['rest']
    assert np.array_equal(rest, ~inside)
    kept = {k: inside[names == k].mean() for k in np.unique(names)}
    assert kept['t'] > .9 and kept['mono'] > .9
    assert kept['debris'] < .01 and kept['small'] < .05
    renamed = ag.rename_channels([gate], {'T': 'T2', 'V': 'V2'})[0]['gate_param']['landmarks']
    assert renamed == {'markers': {'CD3': 'T2', 'CD14': 'M'}, 'viability': 'V2'}
    assert gate['gate_param']['landmarks'] == LANDMARKS


def test_landmark_gate_of_a_mouse_panel_without_a_myeloid_marker():
    data, names = _scatter_sample()
    index = {c: i for i, c in enumerate(['F', 'S', 'V', 'T', 'M'])}
    gate = _gate('Cells', 'free', 'F', 'S', algorithm='landmarks',
                 landmarks={'lymphoid': {'CD3': 'T'}, 'viability': 'V'})
    data, names = data[names != 'debris'], names[names != 'debris']
    result = ag.run_gating([gate], data, index)
    inside = next(iter(result.masks['Cells'].values()))
    assert len({p[0] for p in next(iter(result.boundaries['Cells'].values()))['boundary']}) > 2
    kept = {k: inside[names == k].mean() for k in np.unique(names)}
    assert kept['t'] > .9 and kept['mono'] > .85


def test_landmark_gate_without_its_markers_is_the_cells_rectangle():
    data, _names = _scatter_sample()
    index = {'F': 0, 'S': 1}
    gates = [_gate('g', 'free', 'F', 'S', algorithm=a, landmarks=LANDMARKS)
             for a in ('landmarks', 'cells')]
    results = [ag.run_gating([g], data[:, :2], index) for g in gates]
    boundaries = [next(iter(r.boundaries['g'].values()))['boundary'] for r in results]
    assert boundaries[0] == boundaries[1]
    assert 'not all measured' in results[0].status['g']['message']


def test_lymphocyte_limit_leaves_large_cells_out():
    r = np.random.default_rng(9)
    side = np.concatenate([r.normal(.12, .02, 4000), r.normal(.5, .1, 800)])
    data = np.column_stack([r.normal(.4, .05, 4800), side])
    gate = _gate('g', 'free', 'F', 'S', algorithm='lymphocytes')
    inside = next(iter(ag.run_gating([gate], data, {'F': 0, 'S': 1}).masks['g'].values()))
    assert inside[:4000].mean() > .99 and inside[4000:].mean() < .05


def test_not_debris_with_debris_as_the_majority():
    r = np.random.default_rng(10)
    debris = 10 ** np.column_stack([r.normal(-1.2, .08, 20000), r.normal(-1.4, .08, 20000)])
    cells = 10 ** np.column_stack([r.normal(-.45, .07, 1200), r.normal(-.8, .1, 1200)])
    gate = _gate('g', 'free', 'F', 'S', algorithm='not_debris', debris_majority=True)
    index = {'F': 0, 'S': 1}
    result = ag.run_gating([gate], np.vstack([debris, cells]), index)
    inside = next(iter(result.masks['g'].values()))
    assert inside[20000:].mean() > .99 and inside[:20000].mean() < .01
    assert ag.run_gating([gate], debris, index).status['g']['flag'] == 'failed'


def test_choosing_landmarks_from_a_panel():
    human = {'FSC-A': 'FSC-A', 'BUV395-A': 'CD3', 'BV421-A': 'CD14', 'PE-A': 'CD16 PE',
             'NIR-A': 'Live/Dead', 'APC-A': 'CD45', 'FITC-A': 'CD45RA'}
    assert ag_landmarks.choose_landmarks(human) == {
        'markers': {'CD3': 'BUV395-A', 'CD14': 'BV421-A', 'CD16': 'PE-A'},
        'viability': 'NIR-A', 'cd45': 'APC-A'}
    mouse = {'A': 'CD4', 'B': 'CD8a', 'C': 'CD11b', 'D': 'Ly6G', 'E': 'NK1.1', 'F': 'Viability'}
    assert ag_landmarks.choose_landmarks(mouse) == {
        'lymphoid': {'CD4': 'A', 'CD8': 'B'}, 'myeloid': {'CD11b': 'C', 'Ly6G': 'D'},
        'viability': 'F'}
    lymphoid = {ch: m for ch, m in mouse.items() if ch not in 'CD'}
    assert ag_landmarks.choose_landmarks(lymphoid) == {
        'lymphoid': {'CD4': 'A', 'CD8': 'B'}, 'viability': 'F'}
    # A human panel without CD3 or CD14 is gated from the markers it has.
    assert ag_landmarks.choose_landmarks({'A': 'CD4', 'B': 'CD8'}) == {
        'markers': {'CD4': 'A', 'CD8': 'B'}}
    assert ag_landmarks.choose_landmarks({'A': 'CD14', 'B': 'CD45'}) is None


def test_outside_population_is_exported_as_a_complement():
    square = [[.2, .2], [.6, .2], [.6, .6], [.2, .6], [.2, .2]]
    gate = _gate('g', 'free', 'F', 'S', algorithm='all',
                 populations={'in': {'label': 'in'}, 'out': {'label': 'out', 'region': 'outside'}})
    entries = {p: {'boundary': square, 'threshold_x': None, 'threshold_y': None, 'region': r}
               for p, r in (('in', 'inside'), ('out', 'outside'))}
    strategy = ag.model_to_gating_strategy([gate], {'g': entries}, {})
    import flowkit as fk
    data = np.random.default_rng(0).random((500, 2))
    sample = fk.Sample(data, sample_id='s', channel_labels=['F', 'S'])
    result = strategy.gate_sample(sample)
    masks = ag.population_masks(gate, entries, data, {'F': 0, 'S': 1})
    assert np.array_equal(result.get_gate_membership('g/out'), masks['out'])
    assert np.array_equal(result.get_gate_membership('g/in'), masks['in'])
    moved = ag_review.with_polygon({**gate, 'template': entries}, 'in',
                                   [(0, 0), (1, 0), (1, 1)])
    assert moved['out']['boundary'] == moved['in']['boundary']


def test_same_named_gates_share_the_new_settings():
    a = _gate('a', '2dsep', 'A', 'B', within_x='-')
    assert ag_review.sync_fingerprint(a) != ag_review.sync_fingerprint(_gate('b', '2dsep', 'A', 'B'))
    shifted = _gate('c', '2dsep', 'A', 'B', within_x='-', threshold_shift_x=.1)
    assert ag_review.sync_fingerprint(a) == ag_review.sync_fingerprint(shifted)


def test_mixture_fit_matches_scikit_learn():
    from sklearn.mixture import GaussianMixture
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(0.2, 0.04, 4000), rng.normal(0.6, 0.08, 1500), [9.0]])
    for events, k in ((x, 2), (x, 3), (x[:30], 2)):
        means, weights, stds = ag._fit_mixture_1d(events, k, 0)
        model = GaussianMixture(k, random_state=0, max_iter=200).fit(events.reshape(-1, 1))
        assert np.allclose(means, model.means_.ravel(), atol=1e-9)
        assert np.allclose(weights, model.weights_, atol=1e-9)
        assert np.allclose(stds, np.sqrt(model.covariances_.ravel()), atol=1e-9)
