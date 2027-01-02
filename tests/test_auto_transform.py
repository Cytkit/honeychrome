"""Which samples set the automatic axis widths, and the width itself."""
from types import SimpleNamespace

import flowkit as fk
import numpy as np

from honeychrome.controller_components.auto_transform import (
    default_population, matched_axes, parks_moore_w, robust_reference, scaling_population, spread_picks,
    stained_sample_keys,
)


def controller_with(all_samples, **samples):
    process = {'spectral_model': [
        {'label': 'PE', 'control_type': 'Single Stained Spectral Control', 'sample_name': 'PE tube'},
        {'label': 'APC', 'control_type': 'Channel Assignment', 'sample_name': 'Spleen 1'},
    ]}
    return SimpleNamespace(experiment=SimpleNamespace(samples={'all_samples': all_samples, **samples},
                                                      process=process))


def test_only_fully_stained_samples_are_used():
    controller = controller_with(
        {'Raw/Controls/BV421.fcs': 'BV421', 'Raw/Spleen/S1.fcs': 'Spleen 1', 'Raw/Spleen/PE tube.fcs': 'PE tube',
         'Raw/Spleen/marked.fcs': 'marked', 'Raw/Spleen/Unstained spleen.fcs': 'Unstained spleen',
         'Raw/Spleen/beads.fcs': 'beads', 'Raw/Spleen/Unstim.fcs': 'Unstim'},
        single_stain_controls=['Raw/Controls/BV421.fcs'], unstained_samples=['Raw/Spleen/marked.fcs'],
        bead_samples=['Raw/Spleen/beads.fcs'])
    assert stained_sample_keys(controller) == ['Raw/Spleen/S1.fcs', 'Raw/Spleen/Unstim.fcs']


def test_picks_are_spread_from_first_to_last():
    assert spread_picks(range(3), 6) == [0, 1, 2]
    picks = spread_picks(range(40), 6)
    assert len(picks) == 6 and picks[0] == 0 and picks[-1] == 39


def test_one_odd_sample_does_not_set_the_width():
    rng = np.random.default_rng(0)
    usual = [rng.normal(0, 300, 3000) for _ in range(5)]
    odd = rng.normal(0, 30000, 3000)
    alone = parks_moore_w(usual, 4194304, 4.5)
    assert abs(parks_moore_w(usual + [odd], 4194304, 4.5) - alone) < 0.05
    assert parks_moore_w([odd], 4194304, 4.5) > alone + 0.5


def test_dead_cells_hardly_change_the_robust_reference():
    rng = np.random.default_rng(5)
    live = [np.r_[rng.normal(50, 100, 6000), rng.normal(8000, 2000, 3000)] for _ in range(3)]
    dead = [np.r_[a, rng.normal(-45000, 8000, 1500)] for a in live]
    clean, negatives = robust_reference(live)
    assert negatives and abs(clean / 166 - 1) < 0.15        # 5th percentile of the live events below zero
    assert abs(np.log10(robust_reference(dead)[0] / clean)) / 2 < 0.15
    assert parks_moore_w(dead, 262144, 4.5) > parks_moore_w(live, 262144, 4.5) + 1


def test_matched_axes_put_zero_at_the_same_place():
    rng = np.random.default_rng(6)
    bright = [rng.normal(50000, 5000, 5000)]
    for top, sd in ((262144, 30), (4194304, 900)):
        axes = matched_axes({'A': [rng.normal(0, sd, 5000)], 'B': [rng.normal(0, 3 * sd, 5000)], 'C': bright}, top)
        assert all(abs(p['logicle_w'] / p['logicle_m'] - 0.2) < 1e-9 for p in axes.values())
        # every cell of C is bright, so the noise of the other channels sets it
        assert axes['A']['logicle_m'] >= axes['C']['logicle_m'] >= axes['B']['logicle_m']


def test_views_open_on_the_viable_cells():
    assert default_population(['Cells', 'Singlets', 'Live cells', 'T cells']) == 'Live cells'
    assert default_population(['Singlets', 'Non-viable', 'Viability+']) == 'Singlets'
    assert default_population(['Cells']) == 'Cells' and default_population([]) == 'root'


def strategy(*gates):
    """A gating strategy of (name, parent path, channel, low, high) ranges."""
    gating = fk.GatingStrategy()
    for name, path, channel, low, high in gates:
        gating.add_gate(fk.gates.RectangleGate(name, [fk.Dimension(channel, range_min=low, range_max=high)]),
                        gate_path=('root',) + path)
    return gating


def test_widths_come_from_viable_single_cells():
    cells, singlets = ('Cells', (), 'FSC-A', .2, .9), ('Singlets', ('Cells',), 'FSC-H', .2, .9)
    above = ('Cells', 'Singlets')
    dead, live = ('Zombie+', above, 'NIR', .6, None), ('Live-Dead-', above, 'NIR', None, .4)
    t_cells = ('T cells', above + ('Live-Dead-',), 'CD3', .5, 1)
    assert scaling_population(strategy(cells, singlets, dead, live, t_cells), {'NIR'}) == ('Live-Dead-', True)
    # without the dye, only a name can tell
    assert scaling_population(strategy(cells, singlets, live)) == ('Singlets', False)
    assert scaling_population(strategy(cells, singlets, ('Viable', above, 'NIR', 0, .4))) == ('Viable', True)
    # singlets gated after the viable cells
    after = strategy(cells, ('Viable', ('Cells',), 'NIR', 0, .4), ('Single Cells', ('Cells', 'Viable'), 'FSC-H', .2, .9))
    assert scaling_population(after, {'NIR'}) == ('Single Cells', True)
    assert scaling_population(strategy(cells, singlets, dead), {'NIR'}) == ('Singlets', False)
    assert scaling_population(strategy()) == ('root', False)
