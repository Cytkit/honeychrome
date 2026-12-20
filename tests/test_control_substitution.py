"""
test_control_substitution.py
----------------------------
Clean Controls replacing a control tube with another single-stain tube of the
same fluorophore: candidates of the control's particle type come first, a
control failing only the cosine QC is switched to a tube that passes it
(beads for cells when no cell tube does), and keeps its own tube, with a
warning, when none does. Cleaning and the reference library are replaced by
fixed spectra and cosines so no FCS files are needed.

Usage:
    pytest tests/test_control_substitution.py
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from honeychrome.controller_components import spectral_controller as scn
from honeychrome.settings import INTERNAL_NEGATIVE_SENTINEL

DETECTORS = ['UV3-A', 'UV16-A']
OWN = 'B12 CD16 BUV805 (Cells)'
CELLS = 'C12 CD16 BUV805 (Cells)'
BEADS = 'BUV805 (Beads)'


def make_samples(names):
    paths = {f'{name}.fcs': name for name in names}
    return {
        'all_samples': paths,
        'single_stain_controls': list(paths),
        'unstained_samples': [],
        'bead_samples': [p for p, n in paths.items() if 'Beads' in n],
    }


class FakeController:
    """The attributes of controller.Controller that SpectralCleaner reads."""

    def __init__(self, names):
        self.experiment_dir = Path('.')
        self.cleaned_events = {}
        self.raw_gating = None
        self.filtered_raw_fluorescence_channel_ids = [0, 1]
        control = {
            'label': 'BUV805', 'control_type': 'Single Stained Spectral Control',
            'particle_type': 'Cells', 'gate_channel': 'UV16-A', 'sample_name': OWN,
            'sample_path': f'{OWN}.fcs', 'universal_negative_name': 'Unstained',
        }
        self.experiment = SimpleNamespace(
            samples=make_samples(names),
            process={'spectral_model': [control], 'profiles': {}},
            settings={'raw': {'event_channels_pnn': DETECTORS, 'magnitude_ceiling': 4e6,
                              'scatter_channel_ids': [], 'cytometer_db_col': 'Aurora'}},
        )

    def filter_raw_fluorescence_channels(self):
        pass


def run_replacement(monkeypatch, names, cosines):
    """Replace the control in OWN, whose cleaned spectrum has the cosine
    cosines[OWN] to the reference, given the cosine of each other tube."""
    spectra = {name: [round(0.01 * i, 2), 1.0] for i, name in enumerate(cosines)}
    by_spectrum = {tuple(spectra[name]): cosine for name, cosine in cosines.items()}

    def clean_trial(self, trial, find_peak, gating=None):
        return {'control': trial,
                'entry': {'spectrum': spectra[trial['sample_name']], 'expected_peak_ch_idx': 1,
                          'background_check': None},
                'pool': None, 'warnings': [], 'low_events': []}

    monkeypatch.setattr(scn.SpectralCleaner, '_clean_trial', clean_trial)
    monkeypatch.setattr(scn, 'cosine_similarity_to_reference',
                        lambda spectrum, channels, label, key: by_spectrum[tuple(spectrum)])
    controller = FakeController(names)
    controller.cleaned_events['BUV805'] = {'spectrum': spectra[OWN], 'expected_peak_ch_idx': 1,
                                           'background_check': None}
    cleaner = scn.SpectralCleaner(None, controller)
    cleaner._replace_unclear_controls(controller.experiment.process['spectral_model'])
    return cleaner


def test_tubes_of_the_same_particle_type_come_first():
    samples = make_samples([OWN, BEADS, CELLS])
    control = {'sample_name': OWN, 'particle_type': 'Cells'}
    assert scn.alternate_control_paths(samples, control, set()) == [f'{CELLS}.fcs', f'{BEADS}.fcs']


def test_wrong_dye_switched_to_passing_bead_tube(monkeypatch):
    cleaner = run_replacement(monkeypatch, [OWN, BEADS], {OWN: 0.30, BEADS: 0.99})
    assert cleaner.unresolved == []
    [substitution] = cleaner.substitutions
    assert substitution['sample_name'] == BEADS
    assert substitution['particle_type'] == 'Beads'
    assert substitution['universal_negative_name'] == INTERNAL_NEGATIVE_SENTINEL
    assert any('beads in place of cells' in warning for warning in cleaner._collected_warnings)


def test_passing_cell_tube_preferred_over_beads(monkeypatch):
    cleaner = run_replacement(monkeypatch, [OWN, BEADS, CELLS], {OWN: 0.30, BEADS: 0.995, CELLS: 0.98})
    [substitution] = cleaner.substitutions
    assert substitution['sample_name'] == CELLS
    assert substitution['particle_type'] == 'Cells'
    assert substitution['universal_negative_name'] == 'Unstained'


def test_no_passing_tube_keeps_own_tube_with_warning(monkeypatch):
    cleaner = run_replacement(monkeypatch, [OWN, BEADS], {OWN: 0.30, BEADS: 0.50})
    assert cleaner.substitutions == []
    assert cleaner.unresolved == []
    [warning] = cleaner._collected_warnings
    assert 'keep their own tube' in warning and BEADS in warning


def test_control_passing_cosine_qc_left_alone(monkeypatch):
    cleaner = run_replacement(monkeypatch, [OWN, BEADS], {OWN: 0.98, BEADS: 0.999})
    assert cleaner.substitutions == []
    assert cleaner._collected_warnings == []
