"""The settled spread kept with the noise model: stored, read back, and dropped when what it depends on changes."""
import numpy as np

from honeychrome.controller_components import spread_model as sm

NAMES = ['A', 'B', 'C']
SPECTRA = np.array([[1.0, 0.2, 0.0, 0.0], [0.1, 1.0, 0.3, 0.0], [0.0, 0.1, 0.4, 1.0]])


def _process() -> dict:
    return {'noise_model': {'fingerprint': 'fit-1'},
            'af_spread': {'fluor_names': list(NAMES), 'fluor_spectra': SPECTRA.tolist(),
                          'spread': (np.ones((3, 3)) - np.eye(3)).tolist()},
            'spectral_model': [{'label': n, 'sample_name': f'{n} (Cells)', 'universal_negative_name': 'Unstained',
                                'particle_type': 'cells'} for n in NAMES],
            'af_profiles': {'P': {'source_fcs': 'Raw/Unstained.fcs', 'spectra': [[0.2, 0.3, 0.4, 0.1]]}}}


def test_stored_spread_is_read_back_until_its_inputs_change(tmp_path):
    process = _process()
    fingerprint = sm.settled_fingerprint(process, NAMES, SPECTRA)
    assert fingerprint is not None
    assert sm.load_settled_spread(process, tmp_path, fingerprint) is None
    matrix = 0.5 * (np.ones((3, 3)) - np.eye(3))
    result = {'spread': matrix, 'settled': True, 'rounds': [{'round': 1, 'rows': 3}, {'round': 2, 'rows': 3}]}
    sm.store_settled_spread(process, tmp_path, result, fingerprint)
    entry = process['noise_model']['spread']
    assert (entry['settled'], entry['rounds'], entry['controls']) == (True, 2, 3)
    assert np.array_equal(sm.load_settled_spread(process, tmp_path, fingerprint), matrix)

    process['af_profiles']['P']['spectra'] = [[0.3, 0.3, 0.3, 0.1]]
    changed = sm.settled_fingerprint(process, NAMES, SPECTRA)
    assert changed != fingerprint
    assert sm.load_settled_spread(process, tmp_path, changed) is None


def test_no_fingerprint_without_a_noise_fit_or_a_current_first_pass_spread():
    process = _process()
    assert sm.settled_fingerprint({**process, 'noise_model': None}, NAMES, SPECTRA) is None
    other = SPECTRA[::-1].copy()
    assert sm.settled_fingerprint(process, NAMES, other) is None
