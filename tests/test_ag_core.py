"""
test_ag_core.py
---------------
Pure-numpy tests for bundled_plugins/ag_core.py (automated gating engine):
threshold algorithms, open-ended gate masks, nested hierarchies, replicate
gates, fixed/recalculate application, population statistics, the
.agmodel format and transform remapping.

Usage:
    pytest tests/test_ag_core.py -m numpy_only
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_PLUGIN_DIR = Path(__file__).resolve().parents[1] / 'src' / 'honeychrome' / 'bundled_plugins'
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

import ag_core as ag  # noqa: E402


def _bimodal(n=4000, seed=0, lo=0.2, hi=0.7, sd=0.05, frac_hi=0.4):
    rng = np.random.default_rng(seed)
    k = int(n * frac_hi)
    return np.concatenate([rng.normal(lo, sd, n - k), rng.normal(hi, sd, k)])


def _unimodal(n=4000, seed=1, mu=0.3, sd=0.05):
    return np.random.default_rng(seed).normal(mu, sd, n)


def _gate(name, gtype, x, y=None, parent=None, parent_pop='root', algorithm=None,
          number=1, **extra):
    g = {
        'gate_number': number, 'gate_name': name, 'gate_type': gtype,
        'gate_marker_x': x, 'gate_marker_y': y,
        'parent_gate': parent, 'parent_popul': parent_pop if parent else 'root',
        'populations': ag.default_populations_for_type(gtype),
        'algorithm': algorithm or ag.default_algorithm_for_type(gtype),
        'gate_param': {}, 'stats_parent': {}, 'origin_gate': None,
    }
    g.update(extra)
    return g


def _three_channel_data(n=6000, seed=2):
    """A: bimodal, B: bimodal (independent), C: bimodal only within A+."""
    rng = np.random.default_rng(seed)
    a = _bimodal(n, seed=seed)
    b = _bimodal(n, seed=seed + 1, frac_hi=0.5)
    c = np.where(a > 0.45, _bimodal(n, seed=seed + 2, frac_hi=0.3), rng.normal(0.2, 0.05, n))
    return np.column_stack([a, b, c]), {'A': 0, 'B': 1, 'C': 2}


# ---------------------------------------------------------------------------
# Threshold algorithms
# ---------------------------------------------------------------------------

@pytest.mark.numpy_only
def test_valley_methods_split_bimodal_data():
    x = _bimodal()
    for algo in ('kde_min', 'mixture', 'otsu', 'bimodal'):
        t = ag.compute_threshold(x, algo)
        assert 0.3 < t < 0.6, (algo, t)


@pytest.mark.numpy_only
def test_tail_sits_above_negative_population():
    x = _unimodal(mu=0.3, sd=0.05)
    t = ag.compute_threshold(x, 'tail', {'tail_fraction': 0.01})
    assert 0.3 + 2.0 * 0.05 < t < 0.3 + 3.0 * 0.05
    assert np.mean(x >= t) < 0.03
    # A positive population does not move the tail threshold much.
    t_mixed = ag.threshold_tail(_bimodal(lo=0.3, hi=0.8, frac_hi=0.3), 0.01)
    assert abs(t_mixed - t) < 0.05
    # Nor does one larger than the negatives: the tallest peak in the lower
    # half of the range is taken as the negatives.
    t_major = ag.threshold_tail(_bimodal(lo=0.3, hi=0.8, frac_hi=0.7), 0.01)
    assert abs(t_major - t) < 0.05


@pytest.mark.numpy_only
def test_kde_min_falls_back_on_single_peak():
    x = _unimodal()
    assert ag.threshold_kde_min(x) == pytest.approx(
        ag.threshold_tail(x, ag.KDE_MIN_FALLBACK_TAIL), abs=1e-9)


@pytest.mark.numpy_only
def test_otsu_on_two_point_masses():
    x = np.concatenate([np.full(500, 1.0), np.full(500, 3.0)])
    assert 1.0 <= ag.threshold_otsu(x) < 3.0


@pytest.mark.numpy_only
def test_otsu_threshold_puts_whole_lower_class_below():
    # The split bin belongs to the lower class, so the threshold is that
    # bin's upper edge; its centre would leave part of the bin above it.
    rng = np.random.default_rng(3)
    lower = rng.uniform(0.0, 1.0, 3000)
    upper = rng.uniform(9.0, 10.0, 3000)
    t = ag.threshold_otsu(np.concatenate([lower, upper]))
    assert np.all(lower < t)
    assert np.all(upper >= t)


@pytest.mark.numpy_only
def test_bimodality_check():
    assert ag.bimodality_delta_bic(_bimodal()) > 10
    assert ag.bimodality_delta_bic(_unimodal()) < 10
    g = _gate('A', '1dsep', 'A')
    data = _bimodal().reshape(-1, 1)
    assert ag.recommend_algorithm(g, data, {'A': 0}) == 'mixture'
    assert ag.recommend_algorithm(g, _unimodal().reshape(-1, 1), {'A': 0}) == 'tail'
    assert ag.recommend_algorithm(_gate('F', 'free', 'A', 'B'), data, {'A': 0}) == 'all'


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

@pytest.mark.numpy_only
def test_1d_masks_are_open_ended_and_classify_every_event():
    # Events far outside the display range and exactly at y=0 must still
    # be classified.
    g = _gate('A', '1dsep', 'A')
    calc = ag.GateCalculator({'A': (0.0, 1.0)})
    boundary = calc.threshold_boundaries(g, 0.4, None)
    data = np.array([[-5.0], [0.0], [0.39], [0.4], [0.9], [7.0]])
    masks = ag.population_masks(g, boundary, data, {'A': 0})
    np.testing.assert_array_equal(masks['neg'], [True, True, True, False, False, False])
    np.testing.assert_array_equal(masks['pos'], ~masks['neg'])


@pytest.mark.numpy_only
def test_2d_quadrants_are_open_ended():
    g = _gate('Q', '2dsep', 'A', 'B')
    boundary = ag.GateCalculator().threshold_boundaries(g, 0.5, 0.5)
    data = np.array([[-9, -9], [9, -9], [-9, 9], [9, 9], [0.5, 0.5]], dtype=float)
    m = ag.population_masks(g, boundary, data, {'A': 0, 'B': 1})
    assert list(np.flatnonzero(m['DN'])) == [0]
    assert list(np.flatnonzero(m['X+'])) == [1]
    assert list(np.flatnonzero(m['Y+'])) == [2]
    assert list(np.flatnonzero(m['DP'])) == [3, 4]
    assert sum(int(v.sum()) for v in m.values()) == len(data)


@pytest.mark.numpy_only
def test_regions_inferred_for_legacy_population_order():
    g = _gate('A', '1dsep', 'A')
    g['populations'] = {'lo': {}, 'hi': {}}
    boundary = {'lo': {'threshold_x': 0.5}, 'hi': {'threshold_x': 0.5}}
    m = ag.population_masks(g, boundary, np.array([[0.1], [0.9]]), {'A': 0})
    assert m['lo'].tolist() == [True, False] and m['hi'].tolist() == [False, True]


# ---------------------------------------------------------------------------
# Hierarchies
# ---------------------------------------------------------------------------

@pytest.mark.numpy_only
def test_three_level_nesting_restricts_children_to_parent():
    data, idx = _three_channel_data()
    gates = [
        _gate('gA', '1dsep', 'A', number=1, algorithm='kde_min'),
        _gate('gB', '1dsep', 'B', parent='gA', parent_pop='pos', number=2, algorithm='kde_min'),
        _gate('gC', '1dsep', 'C', parent='gB', parent_pop='pos', number=3, algorithm='kde_min'),
    ]
    res = ag.train_boundaries(gates, data, idx)
    assert set(res.boundaries) == {'gA', 'gB', 'gC'}
    a_pos = res.masks['gA']['pos']
    b_pos = res.masks['gB']['pos']
    c_pos = res.masks['gC']['pos']
    assert not np.any(b_pos & ~a_pos)
    assert not np.any(c_pos & ~b_pos)
    assert res.masks['gB']['neg'].sum() + b_pos.sum() == a_pos.sum()
    # Counts are taken on untrimmed parent data and never exceed the parent.
    for name in ('gA', 'gB', 'gC'):
        n_parent = int(res.parent_masks[name].sum())
        total = sum(e['n_events'] for e in res.boundaries[name].values())
        assert total == n_parent
        assert all(0.0 <= e['fraction'] <= 1.0 for e in res.boundaries[name].values())


@pytest.mark.numpy_only
def test_order_follows_parents_not_numbers():
    gates = [
        _gate('child', '1dsep', 'B', parent='parent', parent_pop='pos', number=1),
        _gate('parent', '1dsep', 'A', number=2),
    ]
    assert [g['gate_name'] for g in ag.ordered_gate_defs(gates)] == ['parent', 'child']
    gates[1]['parent_gate'] = 'child'
    gates[1]['parent_popul'] = 'pos'
    with pytest.raises(ValueError, match='cycle'):
        ag.ordered_gate_defs(gates)


@pytest.mark.numpy_only
def test_missing_parent_population_skips_child():
    data, idx = _three_channel_data()
    gates = [
        _gate('gA', '1dsep', 'A', number=1),
        _gate('gB', '1dsep', 'B', parent='gA', parent_pop='nonexistent', number=2),
    ]
    res = ag.train_boundaries(gates, data, idx)
    assert 'gB' not in res.masks
    assert res.status['gB']['flag'] == 'skipped'


@pytest.mark.numpy_only
def test_replicate_uses_origin_from_same_run():
    data, idx = _three_channel_data()
    gates = [
        _gate('gA', '1dsep', 'A', number=1, algorithm='kde_min'),
        _gate('gB', '1dsep', 'B', parent='gA', parent_pop='neg', number=2, algorithm='kde_min'),
        {'gate_number': 3, 'gate_name': 'gB_rep', 'gate_type': 'replicate',
         'gate_marker_x': '', 'gate_marker_y': None, 'parent_gate': 'gA',
         'parent_popul': 'pos', 'populations': {}, 'algorithm': 'replicate',
         'gate_param': {}, 'stats_parent': {}, 'origin_gate': 'gB'},
    ]
    res = ag.train_boundaries(gates, data, idx)
    assert 'gB_rep' in res.boundaries
    t_origin = res.boundaries['gB']['pos']['threshold_x']
    assert res.boundaries['gB_rep']['pos']['threshold_x'] == pytest.approx(t_origin)
    # Applied to its own parent population, not the origin's.
    assert not np.any(res.masks['gB_rep']['pos'] & ~res.masks['gA']['pos'])
    assert res.masks['gB_rep']['pos'].sum() == \
        np.sum(res.masks['gA']['pos'] & (data[:, 1] >= t_origin))


@pytest.mark.numpy_only
def test_polygon_gates_count_events_inside():
    rng = np.random.default_rng(5)
    x = rng.normal(0.5, 0.05, 3000)
    data = np.column_stack([x, x + rng.normal(0, 0.01, 3000)])
    data[:50, 1] += 0.4        # doublets off the diagonal
    gates = [_gate('S', 'singlets', 'A', 'B'), _gate('F', 'free', 'A', 'B', number=2,
                                                        parent='S', parent_pop='in')]
    res = ag.train_boundaries(gates, data, {'A': 0, 'B': 1})
    singlets = res.masks['S']['in']
    assert singlets[:50].sum() == 0
    assert singlets[50:].mean() > 0.95
    assert res.boundaries['S']['in']['n_events'] == int(singlets.sum())
    assert 'F' in res.masks


# ---------------------------------------------------------------------------
# Application modes
# ---------------------------------------------------------------------------

@pytest.mark.numpy_only
def test_fixed_applies_reference_and_recalculate_flags_drift():
    data, idx = _three_channel_data()
    gates = [_gate('gA', '1dsep', 'A', algorithm='kde_min')]
    ref = ag.train_boundaries(gates, data, idx).boundaries

    shifted = data.copy()
    shifted[:, 0] += 0.2
    fixed = ag.run_gating(gates, shifted, idx, reference=ref, default_mode='fixed')
    assert fixed.boundaries['gA']['pos']['threshold_x'] == ref['gA']['pos']['threshold_x']
    assert fixed.status['gA']['source'] == 'fixed'

    recalc = ag.run_gating(gates, shifted, idx, reference=ref,
                           modes={'gA': 'recalculate'}, drift_limit=0.05)
    assert recalc.status['gA']['flag'] == 'drift'
    assert recalc.status['gA']['drift'] == pytest.approx(0.2, abs=0.05)
    assert recalc.boundaries['gA']['pos']['threshold_x'] > ref['gA']['pos']['threshold_x'] + 0.1

    held = ag.run_gating(gates, shifted, idx, reference=ref, modes={'gA': 'recalculate'},
                         drift_limit=0.05, drift_action='reference')
    assert held.boundaries['gA']['pos']['threshold_x'] == ref['gA']['pos']['threshold_x']
    assert held.status['gA']['source'] == 'reference'


@pytest.mark.numpy_only
def test_recalculate_falls_back_to_reference_on_too_few_events():
    data, idx = _three_channel_data()
    gates = [_gate('gA', '1dsep', 'A')]
    ref = ag.train_boundaries(gates, data, idx).boundaries
    res = ag.run_gating(gates, data[:5], idx, reference=ref, default_mode='recalculate')
    assert res.status['gA']['flag'] == 'failed'
    assert res.status['gA']['source'] == 'reference'
    assert 'gA' in res.masks


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

@pytest.mark.numpy_only
def test_population_table_uses_parent_and_stats_parent():
    data, idx = _three_channel_data()
    gates = [
        _gate('gA', '1dsep', 'A', number=1, algorithm='kde_min'),
        _gate('gB', '1dsep', 'B', parent='gA', parent_pop='pos', number=2, algorithm='kde_min',
              stats_parent={'pos': 'root'}),
    ]
    res = ag.train_boundaries(gates, data, idx)
    rows = {r['key']: r for r in ag.population_table(gates, res, n_total=len(data))}
    b_pos = rows['gB/pos']
    assert b_pos['n_parent'] == int(res.masks['gA']['pos'].sum())
    assert b_pos['parent_key'] == 'gA/pos'
    assert b_pos['fraction_of_parent'] == pytest.approx(b_pos['n_events'] / b_pos['n_parent'])
    assert b_pos['n_stats_parent'] == len(data)
    assert 'stats_parent' not in rows['gB/neg']

    med = ag.population_medians(gates, res, data, idx, ['C'])
    assert med[('gA/pos', 'C')] == pytest.approx(np.median(data[res.masks['gA']['pos'], 2]))
    assert ag.ancestor_channels(gates, 'gB') == ['B', 'A']


@pytest.mark.numpy_only
def test_population_table_flags_a_stats_parent_it_cannot_find():
    data, idx = _three_channel_data()
    gates = [
        _gate('gA', '1dsep', 'A', number=1, algorithm='kde_min'),
        _gate('gB', '1dsep', 'B', parent='gA', parent_pop='pos', number=2, algorithm='kde_min',
              stats_parent={'pos': 'gA', 'neg': 'gA/'}),
    ]
    res = ag.train_boundaries(gates, data, idx)
    rows = {r['key']: r for r in ag.population_table(gates, res, n_total=len(data))}
    assert rows['gB/pos']['n_stats_parent'] == len(data)
    assert 'stats_parent_missing' not in rows['gB/pos']
    assert rows['gB/neg']['stats_parent_missing'] is True
    assert rows['gB/neg']['n_stats_parent'] is None


# ---------------------------------------------------------------------------
# Model format
# ---------------------------------------------------------------------------

@pytest.mark.numpy_only
def test_v1_model_upgrades_to_v2(tmp_path):
    v1 = {
        'format_version': 1,
        'metadata': {'experiment_name': 'x'},
        'gate_definitions': [_gate('gA', '1dsep', 'A'), _gate('gB', '1dsep', 'B', parent='gA',
                                                             parent_pop='pos', number=2)],
        'trained_boundaries': {'gA': {'neg': {'threshold_x': 0.4, 'boundary': [[0, 0]]},
                                      'pos': {'threshold_x': 0.4, 'boundary': [[0, 0]]}}},
        'channel_map': {'A': 'CD3'},
        'training_summary': {'training_sample_names': ['a.fcs']},
    }
    path = tmp_path / 'm.agmodel'
    path.write_text(json.dumps(v1))
    model, warnings = ag.read_model(path)
    assert model['format_version'] == 2
    assert model['transforms'] == {}
    assert model['application']['mode_per_gate'] == {'gA': 'fixed', 'gB': 'fixed'}
    assert any('transform' in w for w in warnings)
    assert any('gB' in w for w in warnings)


@pytest.mark.numpy_only
def test_v2_round_trip_with_numpy_values(tmp_path):
    data, idx = _three_channel_data()
    gates = [_gate('gA', '1dsep', 'A')]
    res = ag.train_boundaries(gates, data, idx)
    model = ag.new_model(
        gates, res.boundaries, channel_map={'A': 'CD3'},
        transforms={'A': {'id': 1, 'scale_t': 262144.0}},
        training_summary={'n_events_per_sample': {'s1': np.int64(5)}},
        metadata={'experiment_name': 'e'},
        application={'mode_per_gate': {'gA': 'recalculate'}},
    )
    path = tmp_path / 'm.agmodel'
    ag.write_model(path, model)
    loaded, warnings = ag.read_model(path)
    assert warnings == []
    assert loaded['application']['mode_per_gate']['gA'] == 'recalculate'
    assert loaded['trained_boundaries']['gA']['pos']['threshold_x'] == \
        pytest.approx(res.boundaries['gA']['pos']['threshold_x'])

    with pytest.raises(ValueError):
        ag.normalize_model({'format_version': 9, 'gate_definitions': []})


# ---------------------------------------------------------------------------
# Transform remapping
# ---------------------------------------------------------------------------

class _ArcsinhTransform:
    """Stand-in for a logicle transform: asinh(x / w) / top."""

    def __init__(self, params):
        self.w = float(params['logicle_w'])
        self.top = float(params['scale_t'])

    def apply(self, v):
        return np.arcsinh(np.asarray(v, dtype=float) / self.w) / np.arcsinh(self.top / self.w)

    def inverse(self, v):
        return np.sinh(np.asarray(v, dtype=float) * np.arcsinh(self.top / self.w)) * self.w


def _distance_to_outline(points, outline):
    """Distance from each point to the nearest segment of *outline*."""
    a, b = outline[:-1], outline[1:]
    ab = b - a
    length2 = np.maximum((ab ** 2).sum(1), 1e-30)
    t = np.clip(((points[:, None, :] - a[None]) * ab[None]).sum(2) / length2[None], 0, 1)
    nearest = a[None] + t[..., None] * ab[None]
    return np.sqrt(((points[:, None, :] - nearest) ** 2).sum(2)).min(1)


@pytest.mark.numpy_only
def test_repeated_remaps_keep_polygon_vertices_bounded():
    src = {'A': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 0.5},
           'B': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 0.5}}
    dst = {'A': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 2.0},
           'B': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 1.5}}
    gates = [_gate('F', 'free', 'A', 'B')]
    boundaries = {'F': {'in': {'boundary': [[0.05, 0.05], [0.9, 0.1], [0.8, 0.9],
                                            [0.1, 0.7], [0.05, 0.05]]}}}
    counts = []
    current = boundaries
    for k in range(6):
        current, _ = ag.remap_boundaries(gates, current, src if k % 2 == 0 else dst,
                                         dst if k % 2 == 0 else src,
                                         transform_factory=_ArcsinhTransform)
        counts.append(len(current['F']['in']['boundary']))
    assert counts[0] > 5
    assert max(counts) <= 2 * counts[0]
    back = np.asarray(current['F']['in']['boundary'])
    corners = np.asarray(boundaries['F']['in']['boundary'])
    assert _distance_to_outline(corners, back).max() < 10 * ag.SIMPLIFY_TOLERANCE


@pytest.mark.numpy_only
def test_simplify_templates_drops_vertices_on_straight_edges():
    square = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.5], [0.1, 0.5], [0.1, 0.1]]
    dense = ag.densify_polygon(square, 64)
    wobble = dense.copy()
    wobble[1::2, 1] += 0.5 * ag.SIMPLIFY_TOLERANCE
    gate = _gate('F', 'free', 'A', 'B')
    gate['template'] = {'in': {'boundary': wobble.tolist()}}
    gate['template_original'] = {'in': {'boundary': dense.tolist()}}
    removed = ag.simplify_templates([gate])
    assert removed == 2 * (len(dense) - 5)
    for key in ('template', 'template_original'):
        kept = np.asarray(gate[key]['in']['boundary'])
        assert len(kept) == 5
        assert _distance_to_outline(wobble, kept).max() <= ag.SIMPLIFY_TOLERANCE
    assert ag.simplify_templates([gate]) == 0


@pytest.mark.numpy_only
def test_threshold_remap_round_trip():
    src = {'A': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 0.5},
           'B': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 0.5}}
    dst = {'A': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 2.0},
           'B': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 0.5}}
    gates = [_gate('Q', '2dsep', 'A', 'B'),
             _gate('F', 'free', 'A', 'B', number=2)]
    boundaries = {
        'Q': ag.GateCalculator({'A': (0, 1), 'B': (0, 1)}).threshold_boundaries(gates[0], 0.6, 0.3),
        'F': {'in': {'boundary': [[0.5, 0.2], [0.7, 0.2], [0.7, 0.4], [0.5, 0.2]]}},
    }
    moved, report = ag.remap_boundaries(gates, boundaries, src, dst,
                                        transform_factory=_ArcsinhTransform)
    assert report == {'A': 'remapped', 'B': 'same'}
    tx = moved['Q']['DP']['threshold_x']
    raw = _ArcsinhTransform(src['A']).inverse([0.6])[0]
    assert tx == pytest.approx(_ArcsinhTransform(dst['A']).apply([raw])[0])
    assert moved['Q']['DP']['threshold_y'] == pytest.approx(0.3)
    # Every point of the polygon's edges, converted exactly, lies on the converted outline.
    edge_points = ag.densify_polygon(boundaries['F']['in']['boundary'], 256)
    edge_points[:, 0] = _ArcsinhTransform(dst['A']).apply(
        _ArcsinhTransform(src['A']).inverse(edge_points[:, 0]))
    outline = np.asarray(moved['F']['in']['boundary'])
    assert _distance_to_outline(edge_points, outline).max() <= ag.SIMPLIFY_TOLERANCE + 1e-12

    back, _ = ag.remap_boundaries(gates, moved, dst, src, transform_factory=_ArcsinhTransform)
    assert back['Q']['DP']['threshold_x'] == pytest.approx(0.6)
    pts = np.asarray(back['F']['in']['boundary'])
    np.testing.assert_allclose(pts[0], [0.5, 0.2], atol=1e-9)

    unknown, rep = ag.remap_boundaries(gates, boundaries, {}, dst,
                                       transform_factory=_ArcsinhTransform)
    assert rep['A'] == 'unknown'
    assert unknown['Q']['DP']['threshold_x'] == pytest.approx(0.6)


@pytest.mark.numpy_only
def test_remap_model_converts_and_reports():
    gates = [_gate('Q', '2dsep', 'A', 'B'), _gate('H', '1dsep', 'C', number=2)]
    src = {'A': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 0.5},
           'B': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 0.5}}
    dst = {'A': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 2.0},
           'B': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 0.5},
           'C': {'id': 1, 'scale_t': 262144.0, 'logicle_w': 0.5}}
    calc = ag.GateCalculator({'A': (0, 1), 'B': (0, 1), 'C': (0, 1)})
    model = {
        'gate_definitions': gates,
        'trained_boundaries': {'Q': calc.threshold_boundaries(gates[0], 0.6, 0.3),
                               'H': calc.threshold_boundaries(gates[1], 0.4, None)},
        'transforms': src,
    }
    out, messages = ag.remap_model(model, dst, transform_factory=_ArcsinhTransform)

    raw = _ArcsinhTransform(src['A']).inverse([0.6])[0]
    expected = _ArcsinhTransform(dst['A']).apply([raw])[0]
    assert out['trained_boundaries']['Q']['DP']['threshold_x'] == pytest.approx(expected)
    assert out['trained_boundaries']['H']['pos']['threshold_x'] == pytest.approx(0.4)
    assert out['transforms']['A'] == dst['A']
    assert model['transforms']['A'] == src['A']
    assert any('converted' in m and 'A' in m for m in messages)
    assert any('no stored transform' in m and 'C' in m for m in messages)

    unchanged, none = ag.remap_model(dict(model, transforms={}), dst,
                                     transform_factory=_ArcsinhTransform)
    assert none == []
    assert unchanged['trained_boundaries']['Q']['DP']['threshold_x'] == pytest.approx(0.6)


@pytest.mark.numpy_only
def test_remap_channel_transform_converts_in_place():
    old = {'id': 1, 'scale_t': 262144.0, 'logicle_w': 0.5}
    new = {'id': 1, 'scale_t': 262144.0, 'logicle_w': 2.0}
    gate = _gate('Q', '2dsep', 'A', 'B')
    calc = ag.GateCalculator({'A': (0, 1), 'B': (0, 1)})
    gate['template'] = calc.threshold_boundaries(gate, 0.6, 0.3)
    gate['template_original'] = calc.threshold_boundaries(gate, 0.6, 0.3)
    gates = [gate]
    trained = {'Q': calc.threshold_boundaries(gate, 0.6, 0.3)}

    changed = ag.remap_channel_transform(gates, trained, 'A', old, new,
                                         transform_factory=_ArcsinhTransform)
    raw = _ArcsinhTransform(old).inverse([0.6])[0]
    expected = _ArcsinhTransform(new).apply([raw])[0]
    assert changed
    assert trained['Q']['DP']['threshold_x'] == pytest.approx(expected)
    assert trained['Q']['DP']['threshold_y'] == pytest.approx(0.3)
    assert gates[0]['template']['DP']['threshold_x'] == pytest.approx(expected)
    assert gates[0]['template_original']['DP']['threshold_x'] == pytest.approx(expected)

    poly = _gate('F', 'free', 'A', 'B', number=2)
    square = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8], [0.2, 0.2]]
    poly['template'] = {'in': {'boundary': [list(p) for p in square]}}
    for _ in range(3):
        ag.remap_channel_transform([poly], {}, 'A', old, new, transform_factory=_ArcsinhTransform)
        old, new = new, old
    assert len(poly['template']['in']['boundary']) == len(square)
    np.testing.assert_allclose(poly['template']['in']['boundary'][0][1], 0.2)
    old, new = new, old

    assert not ag.remap_channel_transform(gates, trained, 'A', new, dict(new),
                                          transform_factory=_ArcsinhTransform)
    assert trained['Q']['DP']['threshold_x'] == pytest.approx(expected)


@pytest.mark.numpy_only
def test_write_model_is_atomic(tmp_path):
    path = tmp_path / 'm.agmodel'
    ag.write_model(path, {'format_version': 2, 'x': np.float32(1.5)})
    assert json.loads(path.read_text())['x'] == 1.5
    assert not (tmp_path / 'm.agmodel.tmp').exists()


@pytest.mark.numpy_only
def test_rename_channels_for_alignment():
    gates = [_gate('Q', '2dsep', 'BV421-A', 'PE-A')]
    out = ag.rename_channels(gates, {'BV421-A': 'V1-A'})
    assert out[0]['gate_marker_x'] == 'V1-A' and out[0]['gate_marker_y'] == 'PE-A'
    assert gates[0]['gate_marker_x'] == 'BV421-A'


# ---------------------------------------------------------------------------
# Off-scale events, replicated thresholds, cell gates, retired ellipses
# ---------------------------------------------------------------------------

@pytest.mark.numpy_only
def test_shapes_include_off_scale_events_on_the_axis_edge():
    box = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5], [0.0, 0.0]]
    g = _gate('G', 'free', 'A', 'B')
    boundary = {'in': {'boundary': box, 'region': 'inside'}}
    data = np.array([[-0.2, 0.2], [0.2, -0.3], [0.2, 0.2], [0.7, 0.2]])
    idx = {'A': 0, 'B': 1}
    plain = ag.population_masks(g, boundary, data, idx)['in']
    edge = ag.population_masks(g, boundary, data, idx,
                               axis_limits={'A': (0.0, 1.0), 'B': (0.0, 1.0)})['in']
    assert plain.tolist() == [False, False, True, False]
    assert edge.tolist() == [True, True, True, False]
    shapes = {'in': {'boundary': box, 'shape_channels': ['A', 'B'], 'region': 'inside'}}
    assert ag.population_masks(g, shapes, data, idx,
                               axis_limits={'A': (0.0, 1.0), 'B': (0.0, 1.0)})['in'].tolist() \
        == [True, True, True, False]


@pytest.mark.numpy_only
def test_replicate_copies_threshold_from_gate_on_same_channel():
    data, idx = _three_channel_data()
    src = _gate('src', '1dsep', 'A', number=1)
    rep = _gate('rep', '1dsep', 'A', parent='src', parent_pop='pos', number=2,
                algorithm='replicate')
    rep['gate_param'] = {'replicate_x': {'gate': 'src'}}
    res = ag.train_boundaries([src, rep], data, idx)
    assert res.boundaries['rep']['pos']['threshold_x'] == res.boundaries['src']['pos']['threshold_x']
    assert ag.gate_dependencies(rep) == {'src'}


@pytest.mark.numpy_only
def test_replicate_from_reference_population_needs_no_events_of_its_own():
    data, idx = _three_channel_data()
    ref = _gate('ref', '1dsep', 'A', number=1)
    ref['populations']['neg']['reference'] = True
    rare = _gate('rare', '1dsep', 'C', parent='ref', parent_pop='pos', number=2,
                 algorithm='replicate')
    rare['gate_param'] = {'replicate_x': {'population': 'ref/neg', 'algorithm': 'tail'}}
    res = ag.train_boundaries([ref, rare], data, idx)
    neg = res.masks['ref']['neg']
    expected = ag.compute_threshold(ag.trim_quantiles(data[neg, 2], 0.001), 'tail')
    assert res.boundaries['rare']['pos']['threshold_x'] == pytest.approx(expected, abs=0.02)
    assert ag.reference_populations([ref, rare]) == ['ref/neg']
    # Missing source: the gate fails rather than falling back to another algorithm.
    rare['gate_param'] = {'replicate_x': None}
    res = ag.train_boundaries([ref, rare], data, idx)
    assert 'rare' not in res.boundaries and res.status['rare']['flag'] == 'failed'


@pytest.mark.numpy_only
def test_2dsep_replicates_one_axis_and_calculates_the_other():
    data, idx = _three_channel_data()
    src = _gate('src', '1dsep', 'A', number=1)
    q = _gate('q', '2dsep', 'A', 'B', number=2, algorithm='mixture')
    q['gate_param'] = {'algorithm_x': 'replicate', 'replicate_x': {'gate': 'src'},
                       'algorithm_y': 'mixture'}
    res = ag.train_boundaries([src, q], data, idx)
    first = next(iter(res.boundaries['q'].values()))
    assert first['threshold_x'] == res.boundaries['src']['pos']['threshold_x']
    assert 0.3 < first['threshold_y'] < 0.6


@pytest.mark.numpy_only
def test_cells_gate_cuts_debris_and_bounds_the_cells():
    rng = np.random.default_rng(4)
    debris = np.column_stack([rng.normal(0.1, 0.03, 3000), rng.normal(0.1, 0.05, 3000)])
    cells = np.column_stack([rng.normal(0.5, 0.06, 7000), rng.normal(0.4, 0.1, 7000)])
    data = np.vstack([debris, cells])
    g = _gate('Cells', 'free', 'FSC', 'SSC', algorithm='cells', gate_param={'edge_density': 0.05})
    res = ag.train_boundaries([g], data, {'FSC': 0, 'SSC': 1},
                              axis_limits={'FSC': (0, 1), 'SSC': (0, 1)})
    box = np.asarray(res.boundaries['Cells']['in']['boundary'])
    assert 0.15 < box[:, 0].min() < 0.35 and 0.6 < box[:, 0].max() < 0.75
    assert 0.1 < box[:, 1].min() < 0.25 and 0.55 < box[:, 1].max() < 0.7
    frac = res.boundaries['Cells']['in']['fraction']
    assert 0.65 < frac < 0.72


def _cells_box(data, **gate_param):
    g = _gate('Cells', 'free', 'FSC', 'SSC', algorithm='cells', gate_param=gate_param)
    b = ag.GateCalculator({'FSC': (0, 1), 'SSC': (0, 1)}).calculate(data, g, {'FSC': 0, 'SSC': 1})
    return np.asarray(b['in']['boundary'])


@pytest.mark.numpy_only
def test_cells_fall_off_defaults_to_0_002_and_is_set_per_axis():
    rng = np.random.default_rng(4)
    debris = np.column_stack([rng.normal(0.1, 0.03, 3000), rng.normal(0.1, 0.05, 3000)])
    cells = np.column_stack([rng.normal(0.5, 0.06, 7000), rng.normal(0.4, 0.1, 7000)])
    data = np.vstack([debris, cells])
    default = _cells_box(data)
    wide = _cells_box(data, edge_density=0.05)
    assert ag.DEFAULT_EDGE_DENSITY == 0.002
    assert default[:, 1].max() > wide[:, 1].max() + 0.02
    assert default[:, 1].min() < wide[:, 1].min() - 0.02
    # Only the y axis follows edge_density_y.
    y_only = _cells_box(data, edge_density_x=0.05)
    assert np.isclose(y_only[:, 1].max(), default[:, 1].max())
    assert np.isclose(y_only[:, 0].max(), wide[:, 0].max())


@pytest.mark.numpy_only
def test_cells_debris_cut_is_a_mixture_by_default_and_ignores_a_saturated_pile():
    rng = np.random.default_rng(5)
    debris = np.column_stack([rng.normal(0.15, 0.05, 4000), rng.normal(0.15, 0.05, 4000)])
    cells = np.column_stack([rng.normal(0.55, 0.06, 6000), rng.normal(0.4, 0.08, 6000)])
    pile = np.column_stack([np.ones(800), rng.uniform(0.2, 0.9, 800)])
    clean = np.vstack([debris, cells])
    data = np.vstack([clean, pile])
    assert ag.debris_algorithm({}) == 'mixture'
    lower = _cells_box(data)[:, 0].min()
    assert 0.25 < lower < 0.42
    assert np.isclose(lower, _cells_box(clean)[:, 0].min(), atol=0.01)
    assert np.isclose(lower, ag.debris_cut(data[:, 0], {}))
    kde = _cells_box(data, debris_algorithm='kde_min')[:, 0].min()
    assert np.isclose(kde, ag.debris_cut(data[:, 0], {'debris_algorithm': 'kde_min'}))


@pytest.mark.numpy_only
def test_cells_debris_side_keeps_the_events_below_the_cut():
    rng = np.random.default_rng(4)
    debris = np.column_stack([rng.normal(0.1, 0.03, 3000), rng.normal(0.1, 0.05, 3000)])
    cells = np.column_stack([rng.normal(0.5, 0.06, 7000), rng.normal(0.4, 0.1, 7000)])
    data = np.vstack([debris, cells])
    above = _cells_box(data)
    below = _cells_box(data, cell_side=ag.CELL_SIDE_DEBRIS)
    cut = above[:, 0].min()
    assert np.isclose(below[:, 0].max(), cut)
    assert below[:, 0].min() < 0.05 and below[:, 1].max() < 0.35


@pytest.mark.numpy_only
def test_density_edges_leave_out_sparse_tails_only():
    rng = np.random.default_rng(6)
    main = rng.normal(0.3, 0.05, 9000)
    lo, hi = ag.density_edges(main, 0.05)
    assert 0.15 < lo < 0.22 and 0.38 < hi < 0.45
    second = np.concatenate([main, rng.normal(0.7, 0.05, 2000)])
    assert ag.density_edges(second, 0.05)[1] > 0.75


@pytest.mark.numpy_only
def test_saturated_pile_is_cut():
    rng = np.random.default_rng(5)
    v = np.concatenate([rng.normal(0.4, 0.1, 9900), np.full(100, 1.0)])
    cut = ag.saturation_cut(v)
    assert cut is not None and cut < 1.0 and (v > cut).sum() == 100
    assert ag.saturation_cut(rng.normal(0.4, 0.1, 10000)) is None


@pytest.mark.numpy_only
def test_ellipse_algorithm_is_retired_on_load():
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ellipse = [[0.5 + 0.2 * np.cos(a), 0.5 + 0.1 * np.sin(a)] for a in t] + [[0.7, 0.5]]
    g = _gate('Cells', 'free', 'FSC', 'SSC', algorithm='ellipse')
    model = ag.new_model([g], {'Cells': {'in': {'boundary': ellipse, 'region': 'inside'}}},
                         channel_map={}, transforms={}, training_summary={}, metadata={})
    out, warnings = ag.normalize_model(model)
    assert out['gate_definitions'][0]['algorithm'] == 'cells'
    poly = np.asarray(out['trained_boundaries']['Cells']['in']['boundary'])
    assert len(poly) == ag.ELLIPSE_VERTICES + 1
    area = 0.5 * abs(np.dot(poly[:-1, 0], poly[1:, 1]) - np.dot(poly[1:, 0], poly[:-1, 1]))
    assert area == pytest.approx(np.pi * 0.2 * 0.1, rel=0.03)
    assert any('ellipse' in w for w in warnings)
    assert 'ellipse' not in ag.ALGORITHMS_BY_GATE_TYPE['free']


@pytest.mark.numpy_only
def test_stats_parent_ending_in_slash_is_repaired_on_load():
    g = _gate('gA', '1dsep', 'A', stats_parent={'pos': 'gZ (X)/', 'neg': 'gZ/pos'})
    model = ag.new_model([g], {}, channel_map={}, transforms={}, training_summary={}, metadata={})
    out, warnings = ag.normalize_model(model)
    assert out['gate_definitions'][0]['stats_parent'] == {'pos': 'gZ (X)', 'neg': 'gZ/pos'}
    assert any('gA' in w for w in warnings)


@pytest.mark.numpy_only
def test_singlet_band_runs_between_the_density_edges():
    rng = np.random.default_rng(6)
    x = rng.uniform(0.3, 0.6, 5000)
    data = np.column_stack([x, x + rng.normal(0, 0.01, 5000)])
    g = _gate('S', 'singlets', 'A', 'H')
    res = ag.train_boundaries([g], data, {'A': 0, 'H': 1}, axis_limits={'A': (0, 1), 'H': (0, 1)})
    poly = np.asarray(res.boundaries['S']['in']['boundary'])
    assert poly[:, 0].min() == pytest.approx(0.3, abs=0.01)
    assert poly[:, 0].max() == pytest.approx(0.6, abs=0.01)
    assert res.masks['S']['in'].mean() > 0.97


@pytest.mark.numpy_only
def test_singlet_band_keeps_debris_and_dead_cells_on_the_diagonal():
    rng = np.random.default_rng(9)
    small = rng.lognormal(np.log(0.12), 0.3, 3000)
    cells = rng.normal(0.46, 0.05, 6000)
    x = np.concatenate([small, cells])
    data = np.column_stack([x, x * (0.9 + rng.normal(0, 0.02, len(x)))])
    g = _gate('S', 'singlets', 'A', 'H')
    res = ag.train_boundaries([g], data, {'A': 0, 'H': 1}, axis_limits={'A': (0, 1), 'H': (0, 1)})
    inside = res.masks['S']['in']
    assert inside[:3000].mean() > 0.9
    assert inside[3000:].mean() > 0.97


@pytest.mark.numpy_only
def test_debris_cut_falls_between_dead_and_live_cells_when_debris_is_tallest():
    rng = np.random.default_rng(10)
    debris = rng.lognormal(np.log(0.11), 0.2, 4000)
    dead = rng.lognormal(np.log(0.23), 0.15, 2500)
    live = rng.lognormal(np.log(0.46), 0.08, 3500)
    cut = ag.debris_cut(np.concatenate([debris, dead, live]), {})
    assert 0.28 < cut < 0.38


@pytest.mark.numpy_only
def test_singlet_fit_ignores_saturated_pile_and_ends_the_band_below_it():
    rng = np.random.default_rng(7)
    x = rng.uniform(0.2, 0.8, 9000)
    singlets = np.column_stack([x, x + rng.normal(0, 0.01, 9000)])
    pile = np.column_stack([np.full(600, 1.0), rng.uniform(0.3, 1.0, 600)])
    data = np.vstack([singlets, pile])
    g = _gate('S', 'singlets', 'A', 'H')
    res = ag.train_boundaries([g], data, {'A': 0, 'H': 1}, axis_limits={'A': (0, 1), 'H': (0, 1)})
    poly = np.asarray(res.boundaries['S']['in']['boundary'])
    centre = (poly[[0, 1]] + poly[[3, 2]]) / 2.0
    slope = (centre[1, 1] - centre[0, 1]) / (centre[1, 0] - centre[0, 0])
    assert slope == pytest.approx(1.0, abs=0.02)
    assert poly[:, 0].max() < 1.0
    assert not res.masks['S']['in'][9000:].any()


@pytest.mark.numpy_only
def test_singlet_band_width_is_not_widened_by_a_doublet_shoulder():
    rng = np.random.default_rng(8)
    x = rng.uniform(0.2, 0.8, 8500)
    singlets = np.column_stack([x, x * (1.0 + rng.normal(0, 0.01, 8500))])
    xd = rng.uniform(0.3, 0.9, 1500)
    doublets = np.column_stack([xd, xd * (0.92 + rng.normal(0, 0.01, 1500))])
    g = _gate('S', 'singlets', 'A', 'H')
    res = ag.train_boundaries([g], np.vstack([singlets, doublets]), {'A': 0, 'H': 1},
                              axis_limits={'A': (0, 1), 'H': (0, 1)})
    poly = np.asarray(res.boundaries['S']['in']['boundary'])
    relative_half_width = (poly[3, 1] - poly[0, 1]) / 2.0 / poly[0, 0]
    assert relative_half_width == pytest.approx(0.03, abs=0.006)
    inside = res.masks['S']['in']
    assert inside[:8500].mean() > 0.98
    assert inside[8500:].mean() < 0.2


def test_singlets_mixture_keeps_populations_at_two_ratios_and_drops_doublets():
    rng = np.random.default_rng(11)
    neut = rng.normal(0.25, 0.04, 5000)
    lymph = rng.normal(0.45, 0.05, 4000)
    a = np.concatenate([neut, lymph])
    h = a * np.concatenate([rng.normal(0.68, 0.025, 5000), rng.normal(0.87, 0.02, 4000)])
    ad = rng.normal(0.8, 0.08, 800)
    hd = ad * rng.normal(0.42, 0.03, 800)
    data = np.column_stack([np.concatenate([a, ad]), np.concatenate([h, hd])])
    g = _gate('S', 'singlets', 'A', 'H', algorithm='singlets_mixture')
    res = ag.train_boundaries([g], data, {'A': 0, 'H': 1}, axis_limits={'A': (0, 1), 'H': (0, 1)})
    inside = res.masks['S']['in']
    assert inside[:5000].mean() > 0.97 and inside[5000:9000].mean() > 0.97
    assert inside[9000:].mean() < 0.05
    poly = np.asarray(res.boundaries['S']['in']['boundary'])
    assert poly[:, 0].max() == pytest.approx(1.0)


def test_not_debris_keeps_cells_low_on_forward_scatter_and_drops_the_debris_corner():
    rng = np.random.default_rng(12)
    debris = np.column_stack([rng.lognormal(np.log(0.05), 0.35, 3000),
                              rng.lognormal(np.log(0.012), 0.4, 3000)])
    neut = np.column_stack([rng.lognormal(np.log(0.22), 0.12, 4000),
                            rng.lognormal(np.log(0.18), 0.15, 4000)])
    lymph = np.column_stack([rng.lognormal(np.log(0.45), 0.08, 4000),
                             rng.lognormal(np.log(0.05), 0.12, 4000)])
    data = np.clip(np.vstack([debris, neut, lymph]), 1e-4, 0.99)
    g = _gate('C', 'free', 'FSC', 'SSC', algorithm='not_debris')
    res = ag.train_boundaries([g], data, {'FSC': 0, 'SSC': 1},
                              axis_limits={'FSC': (0, 1), 'SSC': (0, 1)})
    inside = res.masks['C']['in']
    assert inside[:3000].mean() < 0.1
    assert inside[3000:7000].mean() > 0.97 and inside[7000:].mean() > 0.97


def test_not_debris_factor_and_weight_move_and_reshape_the_curve():
    rng = np.random.default_rng(12)
    debris = np.column_stack([rng.lognormal(np.log(0.05), 0.35, 3000),
                              rng.lognormal(np.log(0.012), 0.4, 3000)])
    cells = np.column_stack([rng.lognormal(np.log(0.45), 0.08, 6000),
                             rng.lognormal(np.log(0.05), 0.12, 6000)])
    data = np.clip(np.vstack([debris, cells]), 1e-4, 0.99)
    idx, lims = {'FSC': 0, 'SSC': 1}, {'FSC': (0, 1), 'SSC': (0, 1)}

    def kept(**param):
        g = _gate('C', 'free', 'FSC', 'SSC', algorithm='not_debris', gate_param=param)
        return ag.train_boundaries([g], data, idx, axis_limits=lims).masks['C']['in']

    base, out = kept(), kept(threshold_factor=2.0)
    assert out.sum() < base.sum() and not (out & ~base).any()
    assert kept(debris_fsc_weight=1.5)[:3000].mean() <= base[:3000].mean() + 0.01
    assert kept(debris_fsc_weight=1.5)[3000:].mean() > 0.97


def test_not_debris_without_debris_keeps_everything():
    rng = np.random.default_rng(13)
    cells = np.column_stack([rng.lognormal(np.log(0.45), 0.08, 6000),
                             rng.lognormal(np.log(0.1), 0.2, 6000)])
    assert ag.not_debris_cut(np.log10(cells[:, 0]) + np.log10(cells[:, 1])) is None


@pytest.mark.numpy_only
def test_run_gating_stops_when_asked():
    data, idx = _three_channel_data()
    gates = [_gate('a', '1dsep', 'A', number=1), _gate('b', '1dsep', 'B', number=2)]
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 1

    with pytest.raises(ag.GatingStopped):
        ag.run_gating(gates, data, idx, stop_check=stop)


@pytest.mark.numpy_only
def test_channel_remap_touches_only_gates_on_that_channel():
    gates = [_gate('a', '1dsep', 'A', number=1), _gate('b', '1dsep', 'B', number=2)]
    tb = {'a': {'pos': {'threshold_x': 0.5, 'boundary': [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]}},
          'b': {'pos': {'threshold_x': 0.5, 'boundary': [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]}}}
    b_before = tb['b']

    class Lin:
        def __init__(self, k):
            self.k = k

        def apply(self, v):
            return np.asarray(v, dtype=float) * self.k

        def inverse(self, v):
            return np.asarray(v, dtype=float) / self.k

    changed = ag.remap_channel_transform(gates, tb, 'A', {'id': 0, 'scale_t': 1.0},
                                         {'id': 0, 'scale_t': 2.0},
                                         transform_factory=lambda p: Lin(p['scale_t']))
    assert changed and tb['a']['pos']['threshold_x'] == pytest.approx(1.0)
    assert tb['b'] is b_before and ag.gates_on_channel(gates, tb, 'A') == {'a'}


# ---------------------------------------------------------------------------
# Algorithm order and colours, default axis range, paused training
# ---------------------------------------------------------------------------

@pytest.mark.numpy_only
def test_threshold_algorithms_are_listed_in_display_order():
    for gtype in ('1dsep', '2dsep'):
        algos = ag.ALGORITHMS_BY_GATE_TYPE[gtype]
        assert algos[:6] == ['mixture', 'tail', ag.ALGORITHM_REPLICATE, 'otsu', 'bimodal', 'kde_min']


@pytest.mark.numpy_only
def test_every_algorithm_has_its_own_colour():
    names = list(ag.THRESHOLD_ALGORITHMS) + [ag.ALGORITHM_REPLICATE, ag.ALGORITHM_IMPORTED]
    colours = [tuple(ag.algorithm_colour(a)) for a in names]
    assert len(set(colours)) == len(names)
    assert tuple(ag.algorithm_colour('no such algorithm')) == tuple(ag.DEFAULT_ALGORITHM_COLOUR)


@pytest.mark.numpy_only
def test_tail_uses_the_whole_axis_by_default():
    assert ag.default_axis_lo('tail') == 0.0
    assert ag.default_axis_lo('mixture') == 0.01


@pytest.mark.numpy_only
def test_rekey_prefers_the_renamed_entry():
    out = ag.rekey({'X': 'model X', 'Y': 'model Y', 'Z': 'model Z'}, {'X': 'Y'})
    assert out == {'Y': 'model X', 'Z': 'model Z'}


@pytest.mark.numpy_only
def test_paused_training_keeps_partial_results_and_resumes():
    data, idx = _three_channel_data()
    gates = [_gate('a', '1dsep', 'A', number=1),
             _gate('b', '1dsep', 'B', number=2),
             _gate('c', '1dsep', 'C', parent='a', parent_pop='pos', number=3)]
    calls = []

    def stop_after_first():
        calls.append(1)
        return len(calls) > 1

    partial = ag.train_boundaries(gates, data, idx, stop_check=stop_after_first)
    assert partial.stopped and list(partial.boundaries) == ['a']
    full = ag.train_boundaries(gates, data, idx)
    resumed = ag.train_boundaries(gates, data, idx, done=dict(partial.boundaries))
    assert not resumed.stopped and set(resumed.boundaries) == {'a', 'b', 'c'}
    assert resumed.boundaries['a'] == partial.boundaries['a']
    for name in ('b', 'c'):
        assert resumed.boundaries[name]['pos']['threshold_x'] == pytest.approx(
            full.boundaries[name]['pos']['threshold_x'])
    assert {s.get('source') for s in resumed.status.values()} <= {'trained', None}


# ---------------------------------------------------------------------------
# Joined 2dsep regions
# ---------------------------------------------------------------------------

@pytest.mark.numpy_only
def test_joined_regions_mask_outline_and_sides():
    g = _gate('g', '2dsep', 'A', 'B')
    g['populations'] = {'in': {'region': 'x-y-'}, 'L': {'region': 'x+y-|x-y+|x+y+'}}
    data = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]])
    calc = ag.GateCalculator({'A': (0.0, 1.0), 'B': (0.0, 1.0)})
    b = calc.threshold_boundaries(g, 0.5, 0.5)
    m = ag.population_masks(g, b, data, {'A': 0, 'B': 1})
    assert m['in'].tolist() == [True, False, False, False]
    assert m['L'].tolist() == [False, True, True, True]
    from matplotlib.path import Path as MplPath
    inside = MplPath(np.asarray(b['L']['boundary'])).contains_points(data)
    assert inside.tolist() == [False, True, True, True]
    assert ag.region_sign('x-y-|x-y+', 'x') == '-' and ag.region_sign('x-y-|x-y+', 'y') is None
    assert ag.join_quadrants(['x+y+', 'x-y-']) == 'x-y-|x+y+'
    side = ag.region_polygon('x-y-|x-y+', 0.5, 0.5, 0.0, 1.0, 0.0, 1.0)
    assert np.asarray(side)[:, 0].max() == pytest.approx(0.5)
    assert np.asarray(side)[:, 1].max() == pytest.approx(1.0)
    pair = ag.region_polygon('x-y-|x+y+', 0.5, 0.5, 0.0, 1.0, 0.0, 1.0)
    assert MplPath(np.asarray(pair)).contains_points(data).tolist() == [True, False, False, True]


def test_joined_regions_export_to_flowkit():
    pytest.importorskip('flowkit')
    g = _gate('g', '2dsep', 'A', 'B')
    g['populations'] = {'in': {'region': 'x-y-'}, 'side': {'region': 'x+y-|x+y+'},
                        'top': {'region': 'x-y+'}}
    calc = ag.GateCalculator({'A': (0.0, 1.0), 'B': (0.0, 1.0)})
    gs = ag.model_to_gating_strategy([g], {'g': calc.threshold_boundaries(g, 0.5, 0.5)}, {})
    ids = {gid[0] for gid in gs.get_gate_ids()}
    assert {'g/in', 'g/side', 'g/top'} <= ids


# ---------------------------------------------------------------------------
# Threshold factor
# ---------------------------------------------------------------------------

_LOGICLE = {'id': 1, 'scale_t': 262144, 'logicle_w': 0.5, 'logicle_m': 4.5, 'logicle_a': 0.0}


def _logicle_data(n=6000, seed=3):
    """A on a logicle scale: a negative around 0 and a positive around 20,000."""
    rng = np.random.default_rng(seed)
    k = n // 6
    raw = np.concatenate([rng.normal(0, 300, n - k), rng.normal(20000, 4000, k)])
    tr = ag.make_transform(_LOGICLE)
    return np.asarray(tr.apply(raw), dtype=float).reshape(-1, 1), {'A': 0}, tr


@pytest.mark.numpy_only
def test_threshold_factor_multiplies_in_raw_units():
    tr = ag.make_transform(_LOGICLE)
    t = float(tr.apply(np.array([1000.0]))[0])
    scaled, note = ag.scale_threshold(t, 2.0, _LOGICLE)
    assert note == ''
    assert float(tr.inverse(np.array([scaled]))[0]) == pytest.approx(2000.0, rel=1e-6)
    assert ag.scale_threshold(t, 1.0, _LOGICLE) == (t, '')
    # At or below zero in raw units: unchanged, with a note.
    t0 = float(tr.apply(np.array([-50.0]))[0])
    unchanged, note = ag.scale_threshold(t0, 2.0, _LOGICLE)
    assert unchanged == t0 and 'not applied' in note
    # No transform: the values are raw.
    assert ag.scale_threshold(3.0, 0.5, None) == (1.5, '')


@pytest.mark.numpy_only
def test_threshold_factor_moves_trained_1dsep_and_2dsep_thresholds():
    data, idx, tr = _logicle_data()
    g = _gate('g', '1dsep', 'A', algorithm='mixture')
    base = ag.train_boundaries([g], data, idx, transforms={'A': _LOGICLE})
    t1 = base.boundaries['g']['pos']['threshold_x']
    g['gate_param'] = {'threshold_factor': 3.0}
    res = ag.train_boundaries([g], data, idx, transforms={'A': _LOGICLE})
    t3 = res.boundaries['g']['pos']['threshold_x']
    raw1, raw3 = (float(tr.inverse(np.array([v]))[0]) for v in (t1, t3))
    assert raw3 == pytest.approx(3.0 * raw1, rel=1e-6)

    data2 = np.column_stack([data[:, 0], data[::-1, 0]])
    q = _gate('q', '2dsep', 'A', 'B', algorithm='mixture')
    q['gate_param'] = {'algorithm_x': 'mixture', 'algorithm_y': 'mixture',
                       'threshold_factor_y': 0.5}
    tfs = {'A': _LOGICLE, 'B': _LOGICLE}
    res = ag.train_boundaries([q], data2, {'A': 0, 'B': 1}, transforms=tfs)
    first = next(iter(res.boundaries['q'].values()))
    q['gate_param'].pop('threshold_factor_y')
    plain = next(iter(ag.train_boundaries([q], data2, {'A': 0, 'B': 1},
                                          transforms=tfs).boundaries['q'].values()))
    assert first['threshold_x'] == plain['threshold_x']
    assert float(tr.inverse(np.array([first['threshold_y']]))[0]) == pytest.approx(
        0.5 * float(tr.inverse(np.array([plain['threshold_y']]))[0]), rel=1e-6)


@pytest.mark.numpy_only
def test_threshold_factor_on_reference_population_but_not_on_copies():
    data, idx, tr = _logicle_data()
    shifted = tr.apply(tr.inverse(data[:, 0]) + 5000.0)
    data = np.column_stack([data[:, 0], np.asarray(shifted, dtype=float)])
    idx = {'A': 0, 'C': 1}
    tfs = {'A': _LOGICLE, 'C': _LOGICLE}
    ref = _gate('ref', '1dsep', 'A', number=1, algorithm='mixture')
    ref['gate_param'] = {'threshold_factor': 2.0}
    copy = _gate('copy', '1dsep', 'A', parent='ref', parent_pop='pos', number=2,
                 algorithm='replicate')
    copy['gate_param'] = {'replicate_x': {'gate': 'ref'}, 'threshold_factor': 5.0}
    pop = _gate('pop', '1dsep', 'C', parent='ref', parent_pop='pos', number=3,
                algorithm='replicate')
    pop['gate_param'] = {'replicate_x': {'population': 'ref/neg', 'algorithm': 'tail'},
                         'threshold_factor': 2.0}
    res = ag.train_boundaries([ref, copy, pop], data, idx, transforms=tfs)
    t_ref = res.boundaries['ref']['pos']['threshold_x']
    assert res.boundaries['copy']['pos']['threshold_x'] == t_ref
    neg = res.masks['ref']['neg']
    plain = ag.compute_threshold(
        ag.crop_to_region(ag.trim_quantiles(data[neg, 1], 0.001), 0.0, 0.99), 'tail')
    expected = float(tr.inverse(np.array([plain]))[0]) * 2.0
    got = float(tr.inverse(np.array([res.boundaries['pop']['pos']['threshold_x']]))[0])
    assert got == pytest.approx(expected, rel=1e-6)


@pytest.mark.numpy_only
def test_threshold_factor_not_applied_is_reported():
    rng = np.random.default_rng(4)
    data = np.concatenate([rng.normal(-5.0, 0.5, 3000), rng.normal(-1.0, 0.5, 3000)])
    g = _gate('g', '1dsep', 'A', algorithm='mixture')
    g['gate_param'] = {'threshold_factor': 2.0}
    res = ag.train_boundaries([g], data.reshape(-1, 1), {'A': 0})
    assert res.boundaries['g']['pos']['threshold_x'] < 0
    assert 'not applied' in res.status['g']['message']


@pytest.mark.numpy_only
def test_population_display_names_add_the_gate_only_where_labels_clash():
    gate_defs = [
        {'gate_name': 'Treg', 'populations': {'Treg': {'label': 'Treg'}}},
        {'gate_name': 'CD4 & CD8', 'populations': {'CD4': {'label': 'CD4'}, 'CD8': {}}},
        {'gate_name': 'CD69 in CD4', 'populations': {'pos': {'label': 'Positive'}}},
        {'gate_name': 'CD69 in CD8', 'populations': {'pos': {'label': 'Positive'}}},
    ]
    assert ag.gate_population_names(gate_defs) == {
        'Treg/Treg': 'Treg', 'CD4 & CD8/CD4': 'CD4', 'CD4 & CD8/CD8': 'CD8',
        'CD69 in CD4/pos': 'CD69 in CD4 Positive', 'CD69 in CD8/pos': 'CD69 in CD8 Positive'}
    # One row per sample: a repeated key counts once.
    rows = [('Treg/Treg', 'Treg', 'Treg')] * 3
    assert ag.population_display_names(rows) == {'Treg/Treg': 'Treg'}


def test_population_display_names_qualify_shared_labels_by_the_gate_place():
    gate_defs = [
        {'gate_name': 'CD38+ (CD4 Treg)', 'name_group': 'CD38+',
         'populations': {'CD38+': {'label': 'CD38+'}, 'CD38-': {'label': 'CD38-'}}},
        {'gate_name': 'CD38+ (CD4 Tconv)', 'name_group': 'CD38+',
         'populations': {'CD38+': {'label': 'CD38+'}, 'CD38-': {'label': 'CD38-'}}},
        {'gate_name': 'Ki67 (Tem)', 'name_group': 'Ki67', 'populations': {'pos': {'label': 'Ki67+'}}},
        {'gate_name': 'Ki67 (CD8 › Tem)', 'name_group': 'Ki67',
         'populations': {'pos': {'label': 'Ki67+'}}},
        {'gate_name': 'Ki67 copy', 'name_group': 'Ki67', 'populations': {'pos': {'label': 'Ki67+'}}},
    ]
    assert ag.gate_population_names(gate_defs) == {
        'CD38+ (CD4 Treg)/CD38+': 'CD38+ (CD4 Treg)', 'CD38+ (CD4 Treg)/CD38-': 'CD38- (CD4 Treg)',
        'CD38+ (CD4 Tconv)/CD38+': 'CD38+ (CD4 Tconv)',
        'CD38+ (CD4 Tconv)/CD38-': 'CD38- (CD4 Tconv)',
        'Ki67 (Tem)/pos': 'Ki67+ (Tem)', 'Ki67 (CD8 › Tem)/pos': 'Ki67+ (CD8 › Tem)',
        'Ki67 copy/pos': 'Ki67 copy Ki67+'}
    # A numbered gate drops its number unless the name is taken.
    numbered = [
        {'gate_name': 'BAFFR+ (Plasmablasts) 2', 'name_group': 'BAFFR+',
         'populations': {'BAFFR+': {'label': 'BAFFR+'}}},
        {'gate_name': 'BAFFR+ (B cells)', 'name_group': 'BAFFR+',
         'populations': {'BAFFR+': {'label': 'BAFFR+'}}},
        {'gate_name': 'CD27+ (Tem)', 'name_group': 'CD27+', 'populations': {'p': {'label': 'CD27+'}}},
        {'gate_name': 'CD27+ (Tem) 2', 'name_group': 'CD27+', 'populations': {'p': {'label': 'CD27+'}}},
    ]
    assert ag.gate_population_names(numbered) == {
        'BAFFR+ (Plasmablasts) 2/BAFFR+': 'BAFFR+ (Plasmablasts)',
        'BAFFR+ (B cells)/BAFFR+': 'BAFFR+ (B cells)',
        'CD27+ (Tem)/p': 'CD27+ (Tem)', 'CD27+ (Tem) 2/p': 'CD27+ (Tem) 2'}
    # A qualified name that still repeats falls back to "gate label".
    rows = [('a/p', 'X (Tem)', 'P', 'Tem'), ('b/p', 'Y (Tem)', 'P', 'Tem')]
    assert ag.population_display_names(rows) == {'a/p': 'X (Tem) P', 'b/p': 'Y (Tem) P'}


# ---------------------------------------------------------------------------
# Sloped thresholds
# ---------------------------------------------------------------------------

def _leaning_data(n=30000, seed=5):
    """NSP12 (x) against CD57 (y): the negatives spread wider on NSP12 the
    brighter their CD57 (the trumpet); 2% true positives lie above the
    negatives' edge everywhere (0.45 + 0.3·CD57)."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(0.1, 0.9, n)
    neg = 0.25 + rng.normal(0.0, 1.0, n) * (0.015 + 0.08 * y)
    pos = rng.random(n) < 0.02
    return np.column_stack([np.where(pos, 0.45 + 0.3 * y + rng.normal(0.0, 0.01, n), neg), y]), \
        {'X': 0, 'Y': 1}, pos


def _sloped_1dsep(shape, **param):
    g = _gate('g', '1dsep', 'X', 'Y', algorithm='tail')
    g['gate_param'] = dict(param, boundary_shape=shape)
    return g


@pytest.mark.numpy_only
def test_sloped_1dsep_follows_the_leaning_negatives():
    data, idx, pos = _leaning_data()
    straight = _sloped_1dsep('straight')
    sloped = _sloped_1dsep('sloped')
    calc = ag.GateCalculator({'X': (0.0, 1.5), 'Y': (0.0, 1.0)})
    b_straight = calc.calculate(data, straight, idx)
    b_sloped = calc.calculate(data, sloped, idx)
    assert 'curve_x' not in b_straight['pos']
    assert ag.gate_channels(sloped) == ['X', 'Y']
    m_sloped = ag.population_masks(sloped, b_sloped, data, idx)
    # The straight threshold is set by the widest negatives; the sloped one
    # sits lower where they are narrow and opens as they widen.
    knots = np.asarray(b_sloped['pos']['curve_x'])
    t = b_straight['pos']['threshold_x']
    assert ag.curve_values(knots, 0.2) < t - 0.05
    assert ag.curve_values(knots, 0.85) > ag.curve_values(knots, 0.2) + 0.08
    assert (m_sloped['pos'] & pos).sum() >= 0.99 * pos.sum()
    assert int((m_sloped['pos'] & ~pos).sum()) < 0.005 * int((~pos).sum())
    assert (m_sloped['neg'] == ~m_sloped['pos']).all()


@pytest.mark.numpy_only
def test_sloped_boundary_follows_the_upper_edge_of_the_negatives():
    # Negatives centred at 0.3 whose spread grows along the other channel:
    # the boundary is their upper edge, estimated from the lower half.
    rng = np.random.default_rng(3)
    c = rng.uniform(0.0, 1.0, 40000)
    sd = 0.02 + 0.06 * c
    v = 0.3 + rng.normal(0.0, 1.0, 40000) * sd
    # The other marker narrowing the negatives leaves the line flat.
    fallen = np.asarray(ag.fit_sloped_threshold(v, 1.0 - c, 'tail', {})[0])
    assert np.all(np.diff(fallen[:, 1]) >= 0)
    knots, note = ag.fit_sloped_threshold(v, c, 'tail', {'tail_fraction': 1e-3})
    assert note == ''
    knots = np.asarray(knots)
    assert np.all(np.diff(knots[:, 1]) >= 0)
    z = 3.09  # the tail fraction (0.001) quantile of a normal population
    inner = (knots[:, 0] > 0.1) & (knots[:, 0] < 0.9)
    expected = 0.3 + z * (0.02 + 0.06 * knots[inner, 0])
    assert np.allclose(knots[inner, 1], expected, atol=0.02)
    # Main body 2% to 98%, extended by 5% of its width, flat beyond.
    assert knots[0, 0] == pytest.approx(0.02 - 0.05 * 0.96, abs=0.03)
    assert knots[-1, 0] == pytest.approx(0.98 + 0.05 * 0.96, abs=0.03)
    assert ag.curve_values(knots, 2.0) == pytest.approx(knots[-1, 1])
    # Old names load as the sloped boundary.
    assert ag.boundary_shape(_sloped_1dsep('hinge')) == ag.BOUNDARY_SLOPED


def test_sloped_mixture_boundary_passes_through_the_straight_mixture_threshold():
    # Widening negatives at 0.3 and positives at 0.7: the traced shape is
    # kept but shifted to cross the mixture's cut at the negatives' median.
    rng = np.random.default_rng(4)
    c = rng.uniform(0.0, 1.0, 40000)
    neg = rng.random(40000) < 0.7
    v = np.where(neg, 0.3 + rng.normal(0.0, 1.0, 40000) * (0.02 + 0.04 * c),
                 rng.normal(0.7, 0.04, 40000))
    knots, note = ag.fit_sloped_threshold(v, c, 'mixture', {})
    assert note == ''
    knots = np.asarray(knots)
    calc = ag.crop_to_region(v, ag.default_axis_lo('mixture'), 0.99)
    t0 = float(ag.compute_threshold(calc, 'mixture', {}))
    mid = float(np.median(c[v < t0]))
    assert ag.curve_values(knots, mid) == pytest.approx(t0, abs=1e-3)
    tail_knots = np.asarray(ag.fit_sloped_threshold(v, c, 'tail', {})[0])
    assert knots[-1, 1] - knots[0, 1] > 0.05
    assert ag.curve_values(tail_knots, mid) < t0 - 0.02


def _stream_data(n=20000, seed=11):
    """Spike (x) against CD57 (y): a main population at (0.15, 0.2), a
    diagonal stream of spillover leaving it from CD57-bright cells
    (x = 0.15 + 1.1·(y − 0.2)), and 0.3% true positives at Spike 0.8, low
    CD57."""
    rng = np.random.default_rng(seed)
    main = np.column_stack([rng.normal(0.15, 0.03, int(0.75 * n)),
                            rng.normal(0.2, 0.04, int(0.75 * n))])
    y = rng.uniform(0.2, 0.7, int(0.247 * n))
    stream = np.column_stack([0.15 + 1.1 * (y - 0.2) + rng.normal(0.0, 0.025, len(y)), y])
    n_pos = n - len(main) - len(stream)
    positives = np.column_stack([rng.normal(0.8, 0.03, n_pos), rng.uniform(0.1, 0.4, n_pos)])
    data = np.vstack([main, stream, positives])
    truth = np.r_[np.zeros(len(main) + len(stream), bool), np.ones(n_pos, bool)]
    return data, {'X': 0, 'Y': 1}, truth


@pytest.mark.numpy_only
def test_rare_negatives_follow_a_diagonal_spillover_stream():
    data, idx, truth = _stream_data()
    calc = ag.GateCalculator({'X': (0.0, 1.0), 'Y': (0.0, 1.0)})
    main = _sloped_1dsep('sloped')
    rare = _sloped_1dsep('sloped', slope_negatives=ag.SLOPE_NEGATIVES_RARE)
    k_main = np.asarray(calc.calculate(data, main, idx)['pos']['curve_x'])
    k_rare = np.asarray(calc.calculate(data, rare, idx)['pos']['curve_x'])
    # The main population's trace stays near it and cuts through the stream;
    # the rare-population trace runs beside the stream on its positive side.
    assert ag.curve_values(k_main, 0.5) < 0.4
    assert 0.5 < ag.curve_values(k_rare, 0.5) < 0.7
    assert ag.curve_values(k_rare, 0.6) > ag.curve_values(k_rare, 0.4) + 0.1
    # Closed off horizontally above the top knot: nothing there is positive.
    top = k_rare[-2, 0]
    assert k_rare[-1, 0] == pytest.approx(top, abs=1e-4)
    assert ag.curve_values(k_rare, top + 0.01) > 1.0
    m = ag.population_masks(rare, calc.calculate(data, rare, idx), data, idx)
    assert (m['pos'] & truth).sum() >= 0.95 * truth.sum()
    assert int((m['pos'] & ~truth).sum()) < 0.005 * int((~truth).sum())


@pytest.mark.numpy_only
def test_sloped_threshold_falls_back_to_straight_with_too_few_events():
    data, idx, _pos = _leaning_data(n=150)
    g = _sloped_1dsep('sloped')
    calc = ag.GateCalculator()
    b = calc.calculate(data, g, idx)
    assert 'curve_x' not in b['pos']
    assert any('too few for a sloped threshold' in n for n in calc.notes)


@pytest.mark.numpy_only
def test_sloped_1dsep_drawn_against_the_view_channel_on_y():
    data, idx, _pos = _leaning_data()
    g = _sloped_1dsep('sloped')
    g['sep_axis'] = 'y'
    b = ag.GateCalculator({'X': (0.0, 1.5), 'Y': (0.0, 1.0)}).calculate(data, g, idx)
    shown = ag.display_entries(g, b)['pos']
    assert 'curve_x' not in shown and shown['curve_y'] == b['pos']['curve_x']
    xs, ys = ag.sloped_line_points(g, b['pos'], (0.0, 1.0))
    assert xs.min() == pytest.approx(0.0) and xs.max() == pytest.approx(1.0)
    assert np.allclose(ys, ag.curve_values(np.asarray(b['pos']['curve_x']), xs))


def _tilted_cd4_cd8(n=30000, seed=6, widening=0.35):
    """CD8 (x) against CD4 (y) with spillover spread: DN (k 2), CD4 T cells
    (k 0) and CD8 T cells (k 1), each positive population spreading on the
    other channel more the brighter it is (the trumpet)."""
    rng = np.random.default_rng(seed)
    k = rng.choice(3, n, p=[0.45, 0.35, 0.20])
    own = rng.normal(0.65, 0.05, n)
    spread = 0.02 + widening * np.maximum(own - 0.45, 0.0)
    other = 0.25 + rng.normal(0.0, 1.0, n) * spread
    x = np.select([k == 0, k == 1], [other, own], rng.normal(0.25, 0.02, n))
    y = np.select([k == 0, k == 1], [own, other], rng.normal(0.25, 0.02, n))
    return np.column_stack([x, y]), {'CD8': 0, 'CD4': 1}, k


@pytest.mark.numpy_only
def test_sloped_2dsep_masks_match_outlines_for_every_region():
    shape = 'sloped'
    from matplotlib.path import Path as MplPath
    data, idx, _k = _tilted_cd4_cd8()
    g = _gate('q', '2dsep', 'CD8', 'CD4', algorithm='mixture')
    g['gate_param'] = {'boundary_shape_x': shape, 'boundary_shape_y': shape}
    calc = ag.GateCalculator({'CD8': (0.0, 1.0), 'CD4': (0.0, 1.0)})
    b = calc.calculate(data, g, idx)
    first = next(iter(b.values()))
    assert 'curve_x' in first and 'curve_y' in first
    for axis in 'xy':
        knots = np.asarray(first[f'curve_{axis}'])
        # The trumpet: the boundary opens as the other channel brightens.
        assert knots[0, 1] == pytest.approx(first[f'threshold_{axis}'])
        assert knots[-1, 1] > knots[0, 1] + 0.05
    curves = {a: first[f'curve_{a}'] for a in 'xy'}
    inner = (data[:, 0] > 0.01) & (data[:, 0] < 0.99) & (data[:, 1] > 0.01) & (data[:, 1] < 0.99)
    for region in ('x-y-', 'x+y-', 'x-y+', 'x+y+', 'x-y-|x+y-', 'x-y-|x-y+',
                   'x-y-|x-y+|x+y+', 'x+y-|x-y+'):
        gr = dict(g, populations={'P': {'label': 'P', 'region': region}})
        entries = calc.threshold_boundaries(gr, first['threshold_x'], first['threshold_y'],
                                            data[:, 0], data[:, 1], curves=curves)
        mask = ag.population_masks(gr, entries, data, idx)['P']
        inside = MplPath(np.asarray(entries['P']['boundary'])).contains_points(data)
        agree = float((inside == mask)[inner].mean())
        assert agree > 0.998, (region, agree)


@pytest.mark.numpy_only
def test_sloped_2dsep_separates_leaning_populations_better_than_straight():
    data, idx, k = _tilted_cd4_cd8()
    truth = {'DN': k == 2, 'X+': k == 1, 'Y+': k == 0}
    errors = {}
    for shape in ('straight', 'sloped'):
        g = _gate('q', '2dsep', 'CD8', 'CD4', algorithm='mixture')
        g['gate_param'] = {'boundary_shape_x': shape, 'boundary_shape_y': shape}
        b = ag.GateCalculator({'CD8': (0.0, 1.0), 'CD4': (0.0, 1.0)}).calculate(data, g, idx)
        m = ag.population_masks(g, b, data, idx)
        errors[shape] = sum(int((m[p] != t).sum()) for p, t in truth.items())
    assert errors['sloped'] < errors['straight']


@pytest.mark.numpy_only
def test_sloped_threshold_replicated_from_gate_and_reference_population():
    data, idx, _pos = _leaning_data()
    data = np.column_stack([data, data[:, 0]])
    idx = dict(idx, Z=2)
    src = _sloped_1dsep('sloped')
    src['gate_name'] = 'src'
    copy = _gate('copy', '1dsep', 'X', 'Y', parent='src', parent_pop='neg', number=2,
                 algorithm='replicate')
    copy['gate_param'] = {'replicate_x': {'gate': 'src'}, 'boundary_shape': 'sloped'}
    flat_copy = _gate('flat', '1dsep', 'X', 'Y', parent='src', parent_pop='neg', number=3,
                      algorithm='replicate')
    flat_copy['gate_param'] = {'replicate_x': {'gate': 'src'}}
    ref = _gate('ref', '1dsep', 'Z', 'Y', parent='src', parent_pop='pos', number=4,
                algorithm='replicate')
    ref['gate_param'] = {'replicate_x': {'population': 'src/neg', 'algorithm': 'tail'},
                         'boundary_shape': 'sloped'}
    res = ag.train_boundaries([src, copy, flat_copy, ref], data, idx,
                              axis_limits={'X': (0.0, 1.5), 'Y': (0.0, 1.0), 'Z': (0.0, 1.5)})
    assert res.boundaries['copy']['pos']['curve_x'] == res.boundaries['src']['pos']['curve_x']
    assert 'curve_x' not in res.boundaries['flat']['pos']
    assert res.boundaries['flat']['pos']['threshold_x'] == res.boundaries['src']['pos']['threshold_x']
    assert len(res.boundaries['ref']['pos']['curve_x']) >= 2


@pytest.mark.numpy_only
def test_sloped_threshold_drift_remap_and_model_round_trip(tmp_path):
    data, idx, _pos = _leaning_data()
    g = _sloped_1dsep('sloped')
    b = ag.GateCalculator({'X': (0.0, 1.5), 'Y': (0.0, 1.0)}).calculate(data, g, idx)
    moved = {p: dict(e, curve_x=[[c, t + 0.1] for c, t in e['curve_x']],
                     threshold_x=e['threshold_x'] + 0.1) for p, e in b.items()}
    assert ag.boundary_drift(g, moved, b) == pytest.approx(0.1)
    src = {'X': {'id': 1, 'scale_t': 262144, 'linear_a': 0, 'logicle_w': 0.5,
                 'logicle_m': 4.5, 'logicle_a': 0},
           'Y': {'id': 1, 'scale_t': 262144, 'linear_a': 0, 'logicle_w': 0.5,
                 'logicle_m': 4.5, 'logicle_a': 0}}
    dst = {'X': dict(src['X'], logicle_w=1.0), 'Y': dict(src['Y'], logicle_w=1.0)}
    there, report = ag.remap_boundaries([g], {'g': b}, src, dst)
    back, _r = ag.remap_boundaries([g], there, dst, src)
    assert report == {'X': 'remapped', 'Y': 'remapped'}
    assert np.allclose(back['g']['pos']['curve_x'], b['pos']['curve_x'], atol=1e-6)
    path = tmp_path / 'sloped.agmodel'
    ag.write_model(path, ag.new_model([g], {'g': b}, channel_map={}, transforms=src,
                                      training_summary={}, metadata={}))
    model, _warnings = ag.read_model(path)
    again = model['trained_boundaries']['g']
    m1 = ag.population_masks(g, b, data, idx)
    m2 = ag.population_masks(g, again, data, idx)
    assert (m1['pos'] == m2['pos']).all()


def test_split_population_key_finds_gate_names_with_slashes():
    gates = {'T1/T2 & T3': {'gate_name': 'T1/T2 & T3', 'populations': {'T1/T2': {}, 'T3': {}}},
             'IgM+ (T1/T2)': {'gate_name': 'IgM+ (T1/T2)', 'populations': {'IgM+': {}}}}
    assert ag.split_population_key('IgM+ (T1/T2)/IgM+') == ('IgM+ (T1', 'T2)/IgM+')
    assert ag.split_population_key('IgM+ (T1/T2)/IgM+', gates) == ('IgM+ (T1/T2)', 'IgM+')
    assert ag.split_population_key('T1/T2 & T3/T1/T2', gates) == ('T1/T2 & T3', 'T1/T2')
    assert ag.split_population_key('CD4/pos', gates) == ('CD4', 'pos')


def test_replace_name_slashes_carries_references_and_boundaries():
    defs = [
        {'gate_name': 'T1/T2 & T3', 'parent_gate': None, 'parent_popul': 'root',
         'populations': {'T1/T2': {'label': 'T1/T2'}, 'T3': {}}, 'gate_param': {},
         'stats_parent': {}},
        {'gate_name': 'IgM+ (T1/T2)', 'parent_gate': 'T1/T2 & T3', 'parent_popul': 'T1/T2',
         'populations': {'IgM+': {}}, 'stats_parent': {'IgM+': 'T1/T2 & T3/T1/T2'},
         'gate_param': {'replicate_x': {'population': 'T1/T2 & T3/T1/T2'}}},
    ]
    trained = {'T1/T2 & T3': {'T1/T2': 1, 'T3': 2}, 'IgM+ (T1/T2)': {'IgM+': 3}}
    modes = {'T1/T2 & T3': 'fixed', 'IgM+ (T1/T2)': 'recalculate'}
    changed = ag.replace_name_slashes(defs, trained, keyed=(modes,))
    s = ag.SLASH_SUBSTITUTE
    assert changed == ['T1/T2 & T3', 'IgM+ (T1/T2)']
    first, second = defs
    assert first['gate_name'] == f'T1{s}T2 & T3'
    assert first['populations'] == {f'T1{s}T2': {'label': f'T1{s}T2'}, 'T3': {}}
    assert (second['parent_gate'], second['parent_popul']) == (f'T1{s}T2 & T3', f'T1{s}T2')
    key = ag.population_key(f'T1{s}T2 & T3', f'T1{s}T2')
    assert second['stats_parent'] == {'IgM+': key}
    assert second['gate_param']['replicate_x']['population'] == key
    assert trained == {f'T1{s}T2 & T3': {f'T1{s}T2': 1, 'T3': 2}, f'IgM+ (T1{s}T2)': {'IgM+': 3}}
    assert modes == {f'T1{s}T2 & T3': 'fixed', f'IgM+ (T1{s}T2)': 'recalculate'}
    assert ag.replace_name_slashes(defs, trained) == []


def test_scatter_reference_population_stops_at_the_first_marker_gate():
    defs = [
        {'gate_name': 'Cells', 'gate_type': 'free', 'gate_marker_x': 'FSC-A',
         'gate_marker_y': 'SSC-A', 'parent_gate': None, 'parent_popul': 'root',
         'populations': {'Cells': {}}},
        {'gate_name': 'Singlets', 'gate_type': 'singlets', 'gate_marker_x': 'FSC-A',
         'gate_marker_y': 'FSC-H', 'parent_gate': 'Cells', 'parent_popul': 'Cells',
         'populations': {'Singlets': {}}},
        {'gate_name': 'Live', 'gate_type': '1dsep', 'gate_marker_x': 'Viability',
         'parent_gate': 'Singlets', 'parent_popul': 'Singlets',
         'populations': {'Live': {ag.ANCHOR_FLAG: True}}},
    ]
    assert ag.scatter_reference_population(defs, ['Viability', 'CD3']) == 'Singlets/Singlets'
