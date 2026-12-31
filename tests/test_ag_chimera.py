"""
test_ag_chimera.py
------------------
Donor comparisons within mixed chimeras (ag_chimera) on synthetic mice:
CD45.1/CD45.2 detection, the choice of donors, the within-sample tests
against known effects, uneven engraftment, repeated samples of a mouse, and
the Statistics and Populations pages.

Usage:
    pytest tests/test_ag_chimera.py
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_REPO = Path(__file__).resolve().parents[1]
for folder in (_REPO / 'src' / 'honeychrome' / 'bundled_plugins', Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
if os.environ.get('HONEYCHROME_SHOW_UI', '').lower() not in ('1', 'true', 'yes', 'on'):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import ag_chimera as ch  # noqa: E402
import ag_core as ag  # noqa: E402
import ag_results as ar  # noqa: E402
from honeychrome.controller_components import differential_stats as ds  # noqa: E402
from test_ag_results import _gate  # noqa: E402

CHANNELS = ['V', 'D', 'T', 'A', 'B', 'M']
ANTIGENS = {'V': 'Viability', 'D': 'CD45.1', 'T': 'CD3', 'A': 'CD44', 'B': 'CD25', 'M': 'Helios'}
CELLS = ['Live/neg', 'T/pos', 'T/neg', 'Act/pos', 'Act/neg', 'Reg/pos', 'Reg/neg']
OVER = 'neg over pos'


def _gates():
    gates = [_gate('Live', '1dsep', 'V', number=1),
             _gate('Donor', '1dsep', 'D', parent='Live', parent_pop='neg', number=2),
             _gate('T', '1dsep', 'T', parent='Live', parent_pop='neg', number=3),
             _gate('Act', '1dsep', 'A', parent='T', parent_pop='pos', number=4),
             _gate('Reg', '1dsep', 'B', parent='T', parent_pop='pos', number=5)]
    for i, key in enumerate(CELLS[1:]):
        gate, pop = key.split('/')
        gates.append({'gate_name': f'Donor ({key})', 'gate_type': 'replicate',
                      'gate_number': 6 + i, 'origin_gate': 'Donor', 'parent_gate': gate,
                      'parent_popul': pop})
    return gates


def _mouse(seed, engraft, act, reg, helios, n=6000):
    """Events of one sample. engraft: share of CD45.1- cells; act, reg:
    shares of activated and regulatory cells among the T cells of the
    (CD45.1+, CD45.1-) donor; helios: marker M of the two donors' cells."""
    rng = np.random.default_rng(seed)
    second = (rng.random(n) < engraft).astype(int)
    t = rng.random(n) < 0.5
    on = [rng.random(n) < 0.05, second == 0, t, rng.random(n) < np.take(act, second),
          rng.random(n) < np.take(reg, second)]
    cols = [np.where(o, rng.normal(0.7, 0.03, n), rng.normal(0.2, 0.03, n)) for o in on]
    return np.column_stack([*cols, rng.normal(np.take(helios, second), 0.03, n)])


def study(n_mice=4, tissues=1, mixed=True):
    """KO mice carry CD45.1+ wild-type and CD45.1- knockout cells, WT mice
    two wild-type donors. Only the knockout cells have fewer activated cells
    and less M. In every mouse the CD45.1- cells have fewer regulatory cells,
    a difference between the strains. Engraftment varies widely."""
    gates = _gates()
    calc = ag.GateCalculator({c: (0, 1) for c in CHANNELS})
    ref = {g['gate_name']: calc.threshold_boundaries(g, 0.45, None) for g in gates[:5]}
    ref.update({g['gate_name']: ref['Donor'] for g in gates[5:]})
    idx = {c: k for k, c in enumerate(CHANNELS)}
    summaries, groups, mouse, tissue, display = {}, {}, {}, {}, {}
    for i in range(2 * n_mice):
        ko = i >= n_mice
        rng = np.random.default_rng(100 + i)
        engraft = rng.uniform(0.6, 0.85) if ko else rng.uniform(0.2, 0.5)
        shift = rng.normal(0, 0.04)
        for j in range(tissues):
            act = (0.5 + shift, (0.2 if ko else 0.5) + shift)
            data = _mouse(1000 * i + j, engraft if mixed else 1.0, act, (0.4, 0.2),
                          (0.5, 0.3 if ko else 0.5))
            key = f"Raw/m{i}_{j}.fcs"
            res = ag.run_gating(gates, data, idx, reference=ref)
            summaries[key] = ar.summarise_sample(gates, res, data, idx, CHANNELS, len(data))
            rows = np.arange(0, len(data), 3)
            display[key] = ar.pack_display(gates, res, rows, data[rows], CHANNELS)
            groups[key], mouse[key], tissue[key] = 'KO' if ko else 'WT', f'm{i}', f't{j}'
    return SimpleNamespace(gates=gates, ref=ref, summaries=summaries, groups=groups, mouse=mouse,
                           tissue=tissue, display=display, samples=list(summaries))


@pytest.fixture(scope='module')
def mice():
    return study()


def _run(s, found=None, **kwargs):
    found = found or ch.detect(s.gates, ANTIGENS, s.summaries, s.samples)
    return ch.run_chimera_statistics(s.summaries, s.samples, s.groups, s.gates, found['layout'],
                                     found['donors'], **{'reference': 'WT', **kwargs})


def _table(result, kind, comparison):
    frame = result[kind]
    return frame[frame['comparison'] == comparison].set_index('feature')


BETWEEN = f"KO ({OVER}) vs WT ({OVER})"


def test_detection(mice):
    found = ch.detect(mice.gates, ANTIGENS, mice.summaries, mice.samples)
    assert found['active'] and found['donors'] == ('pos', 'neg')
    assert set(found['layout']['gates']) == set(CELLS)
    assert not ch.detect(mice.gates, ANTIGENS, mice.summaries, mice.samples, 'off')['active']
    other = dict(ANTIGENS, D='CD45')
    assert not ch.detect(mice.gates, other, mice.summaries, mice.samples, 'on')['active']
    pure = study(2, mixed=False)
    assert not ch.detect(pure.gates, ANTIGENS, pure.summaries, pure.samples)['active']
    assert ch.detect(pure.gates, ANTIGENS, pure.summaries, pure.samples, 'on')['active']


@pytest.mark.parametrize('names, expected', [
    (['CD45.1+', 'CD45.1-'], ('CD45.1+', 'CD45.1-')),
    (['CD45.1-', 'CD45.1+'], ('CD45.1+', 'CD45.1-')),
    (['CD45.2+', 'CD45.2-'], ('CD45.2-', 'CD45.2+')),
    (['CD45.1+ CD45.2+', 'CD45.1- CD45.2+', 'CD45.1+ CD45.2-'],
     ('CD45.1+ CD45.2-', 'CD45.1- CD45.2+')),
    (['host', 'donor'], ('host', 'donor')), (['CD45.1+'], None)])
def test_default_donors(names, expected):
    assert ch.default_donors(names) == expected


def test_chosen_donors():
    layout = {'populations': ['CD45.1+', 'CD45.1-']}
    assert ch.chosen_donors(layout, 'CD45.1-', 'CD45.1+') == ('CD45.1-', 'CD45.1+')
    assert ch.chosen_donors(layout, 'CD45.1-') == ('CD45.1-', 'CD45.1+')
    assert ch.chosen_donors(layout, 'gone', 'gone') == ('CD45.1+', 'CD45.1-')


def test_knockout_effect_strain_effect_and_engraftment(mice):
    result = _run(mice, run_counts=True)
    assert result['comparisons'][0] == (f'WT ({OVER})', f'KO ({OVER})')
    between = _table(result, 'freq', BETWEEN)
    assert between.loc['Act/pos', 'significant']
    assert between.loc['Act/pos', 'logFC'] == pytest.approx(-2.0, abs=0.3)
    # The strain difference is in both kinds of mice and cancels.
    assert not between.loc['Reg/pos', 'significant'] and not between.loc['T/pos', 'significant']
    for group in ('KO', 'WT'):
        within = _table(result, 'freq', f'{group} neg vs {group} pos')
        assert within.loc['Reg/pos', 'significant']
        assert within.loc['Reg/pos', 'logFC'] == pytest.approx(-1.42, abs=0.3)
        # Engraftment differs between the donors and is no difference in share.
        assert not within.loc['T/pos', 'significant']
        assert within.loc['Act/pos', 'significant'] == (group == 'KO')
    markers = _table(result, 'markers', BETWEEN)
    assert markers.loc[f'Act/pos{ar.FEATURE_SEP}M', 'logFC'] == pytest.approx(-0.2, abs=0.02)
    assert not any(f.endswith(f'{ar.FEATURE_SEP}D') for f in markers.index)
    assert result['counts_reference'] == 'anchor'


def test_values_match_the_gated_counts(mice):
    result = _run(mice)
    s = mice.samples[0]
    rows = {r['key']: r['n_events'] for r in mice.summaries[s]['populations']}
    share = 100 * rows['Donor (Act/pos)/neg'] / rows['Donor (T/pos)/neg']
    values = dict(ch.population_values(result, 'Act/pos')['WT neg'])
    assert values[s] == pytest.approx(share)
    assert len(result['samples']) == len(result['group_vec']) == 3 * len(mice.samples)
    assert ch.row_samples(result) == mice.samples
    only = ch.donor_rows(result)
    assert len(only['samples']) == len(only['freq_values']) == 2 * len(mice.samples)
    tables = ar.statistics_tables(result)
    assert len(tables['values_frequencies']) == 2 * len(mice.samples)
    assert len(tables['values_frequencies_differences']) == len(mice.samples)


def test_exchanging_the_donors_changes_the_sign(mice):
    found = ch.detect(mice.gates, ANTIGENS, mice.summaries, mice.samples, 'on', 'neg', 'pos')
    a, b = _run(mice), _run(mice, found)
    first = a['freq'][a['freq']['comparison'] == BETWEEN].set_index('feature')
    second = b['freq'][b['freq']['comparison'] == 'KO (pos over neg) vs WT (pos over neg)']
    np.testing.assert_allclose(first['logFC'], -second.set_index('feature')['logFC'], atol=1e-9)


def test_one_group_is_enough(mice):
    groups = {s: g for s, g in mice.groups.items() if g == 'KO'}
    only = SimpleNamespace(**{**vars(mice), 'samples': list(groups), 'groups': groups})
    result = _run(only)
    assert result['comparisons'] == [('pos', 'neg')]
    assert _table(result, 'freq', 'neg vs pos').loc['Act/pos', 'significant']


def test_several_tissues_of_a_mouse_are_a_random_effect():
    s = study(3, tissues=3)
    cov = pd.DataFrame({'Tissue': [s.tissue[k] for k in s.samples]}, index=s.samples)
    paired = _run(s, pairing=s.mouse, covariates=cov, individual='Mouse')
    alone = _run(s, covariates=cov)
    assert paired['pairing_mode'] == 'random' and alone['pairing_mode'] == ''
    assert any('separate mouse' in n for n in alone['notes'])
    assert not any('separate mouse' in n for n in paired['notes'])
    assert _table(paired, 'freq', BETWEEN).loc['Act/pos', 'significant']


def test_the_model_agrees_with_group_means():
    """Without covariates or individuals the effects are the group means and
    their difference, and a feature missing in a sample uses the others."""
    rng = np.random.default_rng(1)
    values = pd.DataFrame(rng.normal(size=(8, 20)), columns=[f'f{i}' for i in range(20)])
    values.iloc[0, 0] = np.nan
    out = ds.run_sample_differences(
        values, ['a'] * 4 + ['b'] * 4, ['a', 'b'], [('a', 'b')],
        between_label=lambda b, o: 'between', within_label=lambda g: g,
        pval_threshold=0.05, fc_threshold=0.0)
    logfc = out.pivot(index='feature', columns='comparison', values='logFC').loc[values.columns]
    a, b = values.iloc[:4].mean(), values.iloc[4:].mean()
    np.testing.assert_allclose(logfc['a'], a)
    np.testing.assert_allclose(logfc['b'], b)
    np.testing.assert_allclose(logfc['between'], b - a)


def test_result_survives_saving(mice):
    result = _run(mice)
    back = ar.stats_from_jsonable(json.loads(json.dumps(ar.stats_to_jsonable(result))))
    assert ch.row_samples(back) == mice.samples
    strict = ar.reapply_thresholds(back, 0.05, 8.0, 0.03, 'global', True)
    assert not strict['freq']['significant'].any() and strict['chimera'] == result['chimera']


@pytest.fixture
def page(qtbot, mice, monkeypatch):
    import automated_gating_tab as agt
    from honeychrome.view_components.event_bus import EventBus
    agt._ensure_qt_imports()
    state = agt.GatingRunState(
        applied_model={'gate_definitions': mice.gates, 'trained_boundaries': mice.ref},
        summaries=mice.summaries, run_samples=mice.samples, group_names=['WT', 'KO'],
        sample_groups=mice.groups, reference_group='WT', display=mice.display)
    controller = SimpleNamespace(
        experiment=SimpleNamespace(settings={'unmixed': {'event_channels_pnn': CHANNELS}},
                                   process={}, samples={}),
        experiment_dir='', unmixed_transformations={})
    monkeypatch.setattr(agt, '_antigen_map', lambda _controller: ANTIGENS)
    tab = agt.ResultsTab(state, EventBus(), controller)
    qtbot.addWidget(tab)
    tab.refresh()
    return tab


def _wait(qtbot, tab):
    qtbot.waitUntil(lambda: tab._pop_worker is None and tab._figure_worker is None, timeout=30000)


def _statistics(qtbot, tab):
    with qtbot.waitSignal(tab.stats_finished, timeout=60000):
        tab._on_run_stats()
    _wait(qtbot, tab)


@pytest.mark.ui
def test_pages(page, qtbot):
    import automated_gating_tab as agt
    assert not page.chimera_box.isHidden() and 'neg cells are compared' in page.lbl_chimera.text()
    _statistics(qtbot, page)
    stats = page.state.stats
    assert stats['chimera']['reference'] == 'pos' and not page.btn_pred.isEnabled()
    assert page.lbl_stats.text().startswith('8 samples')
    data = page._population_data('Act/pos')
    assert [p['group'] for p in data['panels']] == ['WT pos', 'WT neg', 'KO pos', 'KO neg']
    assert data['value_label'] == ch.DIFFERENCE_LABEL and len(data['plot_values'][data['groups'][0]]) == 4
    by_group = {p['group']: p['member'].mean() for p in data['panels']}
    assert by_group['KO neg'] < 0.35 < by_group['KO pos']
    assert data['groups'] == ['WT', 'KO']
    page.cb_comparison.setCurrentIndex(1)
    assert page._population_data('Act/pos')['groups'] == ['pos', 'neg']
    assert [p['group'] for p in page._population_data('Act/pos')['panels']] == list(stats['comparisons'][1])
    assert page._population_data('Donor/pos')['groups'] == [
        stats['chimera']['groups'][stats['comparisons'][1][0]][0]]
    assert page._population_report_figure('Act/pos') is not None
    assert 'neg compared with pos cells' in page._settings_text(page.state.gated_samples())
    page._on_show_pca()
    assert len(page.state.pca['scores']) == 16
    # Every group and donor has its own colour, and each donor its shape.
    groups = list(dict.fromkeys(page.state.pca['groups']))
    colours = agt._group_colours(page.state)
    assert len(groups) == 4 and len({colours[g] for g in groups}) == 4
    markers = ch.group_markers(stats)
    assert list(markers) == ['WT pos', 'WT neg', 'KO pos', 'KO neg']
    assert markers['WT pos'] == markers['KO pos'] != markers['KO neg']
    page._on_move_group(1)
    assert set(page.state.group_colors) <= {'WT', 'KO'}
    _wait(qtbot, page)


@pytest.mark.ui
def test_settings(page, qtbot):
    # Choosing the reference donor as the compared one exchanges them.
    page.cb_chimera_reference.setCurrentIndex(page.cb_chimera_reference.findData('neg'))
    assert (page.state.chimera_reference, page.state.chimera_compared) == ('neg', 'pos')
    page.cb_chimera_reference.setCurrentIndex(page.cb_chimera_reference.findData('pos'))
    assert (page.state.chimera_reference, page.state.chimera_compared) == ('pos', 'neg')
    page.cb_chimera.setCurrentIndex(page.cb_chimera.findData('off'))
    assert page.chk_stats_parent.isEnabled()
    _statistics(qtbot, page)
    assert 'chimera' not in page.state.stats and page.btn_pred.isEnabled()
    assert page.state.stats['comparisons'] == [('WT', 'KO')]


def test_saved_statistics_are_restored(mice, tmp_path):
    import automated_gating_tab as agt
    result = _run(mice)
    summaries = {k: {**v, 'markers': None} for k, v in mice.summaries.items()}
    (tmp_path / 'results.json').write_text(json.dumps(
        ag.to_jsonable({'run_fingerprint': 'run', 'summaries': summaries})))
    (tmp_path / 'stats.json').write_text(json.dumps(
        {'run_fingerprint': 'run', 'stats': ar.stats_to_jsonable(result)}))
    out = {'errors': []}
    agt._StateLoader._read_results(
        {'results_path': tmp_path / 'results.json', 'stats_path': tmp_path / 'stats.json',
         'thresholds': {'pval': 0.05, 'fc': 0.5, 'marker': 0.03, 'fdr_scope': 'global',
                        'treat': True, 'pop_first': True}}, out)
    pd.testing.assert_series_equal(out['stats']['freq']['significant'],
                                   result['freq']['significant'], check_dtype=False)
