"""
test_ag_populations_page.py
---------------------------
The Populations page of Automated Gating's results on synthetic samples with
a donor gate copied below a second cell type (a replicate gate, which stores
no populations of its own): the copied gate's populations are listed, named
and counted, the tests behind a star are shown beside the p-value, and
results that change while a population is being drawn are drawn again.

Needs pytest-qt (pip install pytest-qt); without it the module is skipped.

Usage:
    pytest tests/test_ag_populations_page.py -m ui
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('pytestqt', reason='pytest-qt is not installed: pip install pytest-qt')

_REPO = Path(__file__).resolve().parents[1]
for folder in (_REPO / 'src' / 'honeychrome' / 'bundled_plugins', Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
if os.environ.get('HONEYCHROME_SHOW_UI', '').lower() not in ('1', 'true', 'yes', 'on'):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import ag_core as ag  # noqa: E402
import ag_results as ar  # noqa: E402
from test_ag_results import _gate  # noqa: E402

pytestmark = pytest.mark.ui
CHANNELS = ['A', 'B', 'C', 'D']


def _donor_samples():
    """Six samples in two groups. T and B cells split at B; the donor share
    (C) of the T cells differs between the groups, and so does marker D on
    all cells; the B cells' donor share and the T cells' share do not."""
    gates = [_gate('T', '1dsep', 'B', number=1), _gate('Other', '1dsep', 'A', number=2),
             _gate('Donor', '1dsep', 'C', parent='Other', parent_pop='pos', number=3)]
    gates.append({'gate_name': 'Donor (T)', 'gate_type': 'replicate', 'gate_number': 4,
                  'origin_gate': 'Donor', 'parent_gate': 'T', 'parent_popul': 'pos'})
    calc = ag.GateCalculator({c: (0, 1) for c in CHANNELS})
    ref = {g['gate_name']: calc.threshold_boundaries(g, 0.45, None) for g in gates[:3]}
    ref['Donor (T)'] = ref['Donor']
    summaries, groups = {}, {}
    for i in range(8):
        rng = np.random.default_rng(i)
        treated, n = i >= 4, 4000
        t = rng.random(n) < 0.5
        donor = rng.random(n) < np.where(t, 0.75 if treated else 0.3, 0.5)
        cols = [np.where(on, rng.normal(0.7, 0.03, n), rng.normal(0.2, 0.03, n))
                for on in (~t, t, donor)]
        data = np.column_stack([*cols, rng.normal(0.6 if treated else 0.3, 0.02, n)])
        idx = {c: k for k, c in enumerate(CHANNELS)}
        res = ag.run_gating(gates, data, idx, reference=ref)
        summaries[f's{i}'] = ar.summarise_sample(gates, res, data, idx, CHANNELS, n)
        groups[f's{i}'] = 'KO' if treated else 'WT'
    return gates, summaries, groups


@pytest.fixture
def page(qtbot):
    import automated_gating_tab as agt
    from honeychrome.view_components.event_bus import EventBus

    agt._ensure_qt_imports()
    gates, summaries, groups = _donor_samples()
    state = agt.GatingRunState(applied_model={'gate_definitions': gates}, summaries=summaries,
                               run_samples=list(summaries), group_names=['WT', 'KO'],
                               sample_groups=groups, reference_group='WT')
    controller = SimpleNamespace(
        experiment=SimpleNamespace(settings={'unmixed': {'event_channels_pnn': CHANNELS}},
                                   process={}, samples={}),
        experiment_dir='', unmixed_transformations={})
    tab = agt.ResultsTab(state, EventBus(), controller)
    qtbot.addWidget(tab)
    tab.refresh()
    with qtbot.waitSignal(tab.stats_finished, timeout=60000):
        tab._on_run_stats()
    _wait(qtbot, tab)
    return tab


def _wait(qtbot, tab):
    qtbot.waitUntil(lambda: tab._pop_worker is None and tab._figure_worker is None, timeout=30000)


def _listed(tab) -> dict:
    from PySide6.QtCore import Qt
    items = [tab.pop_list.item(i) for i in range(tab.pop_list.count())]
    return {it.data(Qt.UserRole): it.text() for it in items}


def test_copied_gates_are_listed_named_and_counted(page, qtbot):
    significant = page._significant_populations()
    assert 'Donor (T)/pos' in significant
    shown = _listed(page)
    assert set(shown) == set(significant)
    assert shown['Donor (T)/pos'].startswith('★') and shown['Donor (T)/pos'] != shown['Donor/pos']
    page.pop_filter.set_mode('all')
    page._on_pop_filter_changed('', 'all')
    everything = _listed(page)
    assert {'Donor (T)/pos', 'Donor (T)/neg'} & set(everything)
    n = len(everything)
    assert page.lbl_pop_count.text() == f"{n} of {n} populations ({len(significant)} significant)."
    _wait(qtbot, page)


def test_the_test_behind_a_star_is_named(page, qtbot):
    freq = page.state.stats['freq'].set_index('feature')
    assert not freq.loc['T/pos', 'significant']
    page.show_population('T/pos')
    qtbot.waitUntil(lambda: page._pop_worker is None and 'p =' in page.lbl_pop_title.text(),
                    timeout=30000)
    assert '★ Significant: marker medians (' in page.lbl_pop_title.text()


def test_results_changing_while_a_population_is_drawn(page, qtbot):
    page.show_population('Donor (T)/pos')
    _wait(qtbot, page)
    page._draw_population(page.pop_list.currentItem())
    stats = dict(page.state.stats)
    stats['freq'] = stats['freq'].assign(**{'P.Value': 0.5})
    page.state.stats = stats
    page._draw_population(page.pop_list.currentItem())
    qtbot.waitUntil(lambda: page._pop_worker is None and 'p =' in page.lbl_pop_title.text(),
                    timeout=30000)
    assert 'p = 0.5' in page.lbl_pop_title.text()
