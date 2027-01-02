"""
test_ag_fsea_chimera.py
-----------------------
Immune state enrichment of the donor differences in mixed chimeras
(ag_fsea_chimera) on the synthetic mice of test_ag_chimera: the features, the
choice between relabelling and CAMERA, a known knockout effect, a strain
effect that must cancel, and the Enrichment page.

Usage:
    pytest tests/test_ag_fsea_chimera.py
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_ag_chimera import ANTIGENS, CHANNELS, study  # sets the plugin folder on the path

import ag_chimera as ch  # noqa: E402
import ag_fsea as fsea  # noqa: E402
import ag_fsea_chimera as fc  # noqa: E402
import ag_fsea_library as fl  # noqa: E402
import ag_fsea_plots as fp  # noqa: E402
import ag_report  # noqa: E402

BETWEEN = 'KO (neg over pos) vs WT (neg over pos)'
IN_KO, IN_WT = 'KO neg vs KO pos', 'WT neg vs WT pos'
CELL_TYPES = {'T/pos': 'T cell', 'Act/pos': 'CD8 T cell', 'Reg/pos': 'CD4 Treg'}


@pytest.fixture(scope='module')
def mice():
    return study(n_mice=5)


@pytest.fixture(scope='module')
def library(tmp_path_factory):
    """'Activation' is what the knockout cells lose; 'Regulation' differs
    between the strains in every mouse."""
    names = [fl.load_cell_types()['cell_type'].iloc[i] for i in range(3)]
    CELL_TYPES.update(zip(CELL_TYPES, names))
    rows = [('Activation', CELL_TYPES['Act/pos'], 'Abund', '', 'UP'),
            ('Activation', CELL_TYPES['Act/pos'], 'Marker', 'Helios', 'UP'),
            ('Regulation', CELL_TYPES['Reg/pos'], 'Abund', '', 'UP'),
            ('Regulation', CELL_TYPES['T/pos'], 'Abund', '', 'UP')]
    frame = pd.DataFrame(rows, columns=['immune_state', 'cell_type', 'feature_kind', 'marker',
                                        'direction'])
    for column in fl.REQUIRED_COLUMNS:
        if column not in frame:
            frame[column] = 'mouse' if column == 'species' else 'x'
    path = tmp_path_factory.mktemp('library') / 'library.csv'
    frame.to_csv(path, index=False)
    loaded, _sha, messages = fl.load_library(path, species='mouse')
    assert len(loaded) == 4, messages
    return loaded


def _found(s):
    return ch.detect(s.gates, ANTIGENS, s.summaries, s.samples)


def _features(s, library, **kwargs):
    found = _found(s)
    return fc.donor_features(s.summaries, s.samples, s.gates, library, found['layout'],
                             found['donors'], channel_antigens=ANTIGENS,
                             cell_type_overrides=CELL_TYPES, min_set_size=2, **kwargs)


def _run(s, library, **kwargs):
    found = _found(s)
    return fc.run_donor_enrichment(
        s.summaries, s.samples, s.groups, s.gates, library, found['layout'], found['donors'],
        **{'group_order': ['WT', 'KO'], 'reference': 'WT', 'pairing': s.mouse,
           'channel_antigens': ANTIGENS, 'cell_type_overrides': CELL_TYPES, 'min_set_size': 2,
           'n_perm': 150, **kwargs})


def _state(result, comparison, name):
    states = result['states']
    return states[(states['comparison'] == comparison)
                  & (states['immune_state'] == name)].iloc[0]


def test_features_are_donor_differences(mice, library):
    prep = _features(mice, library)
    values, meta = prep['values'], prep['features']
    assert list(values.index) == mice.samples and prep['anchor'] == 'Live/neg'
    assert not (meta['channel'][meta['type'] == 'marker'] == 'D').any()
    s = mice.samples[-1]
    rows = {r['key']: r['n_events'] for r in mice.summaries[s]['populations']}

    def share(population, donor):
        a, n = rows[f'Donor ({population})/{donor}'], rows[f'Donor/{donor}']
        return np.log2(a / (n - a))
    expected = share('Act/pos', 'neg') - share('Act/pos', 'pos')
    assert values.loc[s, 'abundance:Act/pos'] == pytest.approx(expected, abs=0.02)


def test_anchor_without_donors_is_replaced(mice, library):
    prep = _features(mice, library, anchor_key='root')
    assert prep['anchor'] == 'Live/neg' and 'not divided by donor' in prep['notes'][0]


def test_the_number_of_mice_decides_the_test(mice):
    def plan(samples, **kwargs):
        return fc.comparisons(samples, mice.groups, ('pos', 'neg'), group_order=['WT', 'KO'],
                              reference='WT', pairing=mice.mouse, **kwargs)
    plans, blocked, used = plan(mice.samples)
    assert not blocked and used == mice.samples
    assert [(p['comparison'], p['arrangements'], p['relabel']) for p in plans] == [
        (BETWEEN, 252, True), (IN_WT, 32, False), (IN_KO, 32, False)]
    assert all(p['relabel'] for p in plan(mice.samples, min_relabelings=30)[0])
    # The samples of one mouse do not make up for missing mice.
    one = {s: mice.mouse[s] if mice.groups[s] == 'WT' else 'm9' for s in mice.samples}
    plans, blocked, _used = fc.comparisons(mice.samples, mice.groups, ('pos', 'neg'), pairing=one)
    assert [p['comparison'] for p in plans] == [IN_WT] and len(blocked) == 2


def test_sign_changes_keep_a_mouse_together():
    signs = fc.sign_changes(['a', 'a', 'b', 'c'], 100, 0)
    assert signs.shape == (7, 4) and (signs[:, 0] == signs[:, 1]).all()
    assert len({tuple(r) for r in signs}) == 7 and (1, 1, 1, 1) not in {tuple(r) for r in signs}
    assert fc.sign_changes(list('abcdefghij'), 50, 0).shape == (50, 10)


def test_knockout_effect_is_found_and_strain_effect_cancels(mice, library):
    result = _run(mice, library)
    assert fsea.comparison_labels(result) == [BETWEEN, IN_WT, IN_KO]
    assert result['settings']['relabelled'] == {BETWEEN: 150, IN_WT: 0, IN_KO: 0}
    lost = _state(result, BETWEEN, 'Activation')
    assert lost['direction'] == 'lost' and lost['mean_t'] < -10
    assert lost['p_self'] < 0.02 and np.isfinite(lost['NES'])
    strain = _state(result, BETWEEN, 'Regulation')
    assert abs(strain['mean_t']) < 3 and strain['p_self'] > 0.05
    # In the control chimeras only the strains differ.
    assert _state(result, IN_WT, 'Regulation')['mean_t'] < -5
    assert abs(_state(result, IN_WT, 'Activation')['mean_t']) < 3
    camera_only = _state(result, IN_KO, 'Activation')
    assert camera_only['direction'] == 'lost' and np.isfinite(camera_only['p_camera'])
    assert np.isnan([camera_only[c] for c in ('NES', 'p', 'FDR', 'FWER', 'p_self')]).all()


def test_shuffling_the_donors_within_a_group(mice, library):
    result = _run(mice, library, min_relabelings=30)
    assert result['settings']['relabelled'][IN_KO] == 31
    row = _state(result, IN_KO, 'Activation')
    assert row['p_self'] == pytest.approx(2 / 32) and row['direction'] == 'lost'
    assert _state(result, IN_WT, 'Activation')['p_self'] > 0.1


def test_tissues_do_not_add_degrees_of_freedom(library):
    s = study(n_mice=3, tissues=3)
    cov = pd.DataFrame({'Tissue': s.tissue}).loc[s.samples]
    result = _run(s, library, covariates=cov)
    assert result['settings']['relabelled'][BETWEEN] == 0
    row = _state(result, BETWEEN, 'Activation')
    from scipy import stats
    assert row['p_camera'] == pytest.approx(2 * stats.t.sf(abs(row['camera_t']), 6 - 2))
    # Without the mice, the 18 samples can be shuffled in many ways.
    assert _run(s, library, pairing=None)['settings']['relabelled'][BETWEEN] == 150


def test_too_few_mice(library):
    s = study(n_mice=3)
    with pytest.raises(fsea.FseaBlocked, match='at least 3 mice'):
        _run(s, library, pairing={k: s.groups[k] for k in s.samples})


def test_figures_report_and_saving(mice, library):
    result = _run(mice, library)
    # One statistic for the whole dot plot: CAMERA, since not every
    # comparison was shuffled.
    states = result['states']
    assert fsea.reading_columns(states)['score'] == 'camera_t'
    assert fsea.reading_columns(states[states['comparison'] == BETWEEN])['score'] == 'NES'
    figure = fp.make_dot_plot(states, fsea.comparison_labels(result), 0.05)
    assert any('CAMERA' in ax.get_ylabel() for ax in figure.axes)
    items = ag_report.enrichment_report_items(result, 1.1)
    assert len(items) == 1 + 2 * 3
    by_label = {i.label: i.get_figure().axes[0].get_title() for i in items[1:]}
    assert 'NES' in by_label[f'Activation: {BETWEEN}']
    assert 'CAMERA t' in by_label[f'Activation: {IN_KO}']
    back = fsea.result_from_jsonable(json.loads(json.dumps(fsea.result_to_jsonable(result))))
    pd.testing.assert_frame_equal(back['states'], states, check_dtype=False)


@pytest.mark.ui
def test_enrichment_page(qtbot, mice, library):
    import ag_fsea_ui
    import automated_gating_tab as agt
    from honeychrome.view_components.event_bus import EventBus
    agt._ensure_qt_imports()
    state = agt.GatingRunState(
        applied_model={'gate_definitions': mice.gates, 'trained_boundaries': mice.ref},
        summaries=mice.summaries, run_samples=mice.samples, group_names=['WT', 'KO'],
        sample_groups=mice.groups, reference_group='WT', fsea_min_set_size=2, fsea_n_perm=100,
        fsea_overrides=dict(CELL_TYPES))
    controller = SimpleNamespace(
        experiment=SimpleNamespace(settings={'unmixed': {'event_channels_pnn': CHANNELS}},
                                   process={}, samples={}),
        experiment_dir='', unmixed_transformations={})
    page = ag_fsea_ui.EnrichmentTab(
        state, EventBus(), controller, samples_fn=lambda: mice.samples,
        design_fn=lambda s: agt.statistics_design(state, s), antigens_fn=lambda: ANTIGENS,
        experiment_dir_fn=lambda: '',
        chimera_fn=lambda s: ch.detect(mice.gates, ANTIGENS, mice.summaries, s,
                                       state.chimera_mode))
    qtbot.addWidget(page)
    page.refresh()
    assert [page.cb_comparison.itemText(i) for i in range(3)] == [BETWEEN, IN_WT, IN_KO]
    text = page.lbl_gate.text()
    assert 'inside each of 10 samples' in text and 'CAMERA only: ' + IN_WT in text
    assert 'separate mouse' in text and page.btn_run.isEnabled()
    page._library = library
    page._on_check_matching()
    qtbot.waitUntil(lambda: page._preview_worker is None, timeout=30000)
    assert '2 of 2 states testable' in page.lbl_features.text()
    with qtbot.waitSignal(page.enrichment_finished, timeout=60000):
        page._on_run()
    assert state.fsea['settings']['kind'] == fc.KIND
    assert 'by enrichment score' in page.lbl_results.text()
    assert not page.tbl_results.isColumnHidden(2)
    page.cb_comparison.setCurrentIndex(2)
    assert 'CAMERA' in page.lbl_results.text() and page.tbl_results.isColumnHidden(2)
    assert 'have changed since' not in page.lbl_status.text()
    fixed = page.fig_tabs.count()
    page.show_state('Activation')
    assert page.fig_tabs.count() == fixed + 2
    # Switched off, the page goes back to the groups of whole samples.
    state.chimera_mode = 'off'
    page.refresh()
    assert page.cb_comparison.itemText(0) == 'KO vs WT'
    assert '30 samples' in page.lbl_gate.text() and not page.btn_run.isEnabled()
