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


def test_refit_reads_the_same_events_of_a_control_whatever_else_is_fitted():
    rng = np.random.default_rng(3)
    events = {}
    for i, path in enumerate(('a', 'b')):
        own = rng.gamma(2.0, 500.0, 6000)
        other = rng.normal(0.0, np.sqrt(20.0 + 0.5 * own))
        raw = np.zeros((6000, 3))
        raw[:, i], raw[:, 2] = own, other
        events[path] = raw
    records = [{'label': p, 'path': p, 'fluor_idx': i, 'is_cell': True} for i, p in enumerate(('a', 'b'))]
    snapshot = {'experiment_dir': '', 'base_gate': None, 'layout': None, 'gating': None, 'controls': records}
    loader = lambda _dir, path, _gate, _layout, _gating: (events[path], np.zeros((6000, 0)))
    args = dict(progress=lambda _text: None, loader=loader, max_events=500, min_events=100)
    both = sm.refit_spread(snapshot, lambda rec, raw: raw, np.zeros((3, 3)), **args)
    alone = sm.refit_spread({**snapshot, 'controls': records[1:]}, lambda rec, raw: raw, np.zeros((3, 3)), **args)
    assert both[1, 2] > 0 and np.array_equal(both[1], alone[1])
    shifted = sm.refit_spread(snapshot, lambda rec, raw: raw + (0.0 if rec['path'] == 'b' else 1.0),
                              np.zeros((3, 3)), **args)
    assert np.array_equal(shifted[1], both[1])
