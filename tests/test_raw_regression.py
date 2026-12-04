"""
Regression baseline for raw experiments.

Three raw experiments go through the app's own code, from FCS files to
results, and what a user would see is compared with
raw_regression_baseline.json. A change meant to leave raw experiments as
they are (such as adding unmixed experiments) can then be shown to do so.

* new: a new experiment as made for acquisition, with the bundled example
  FCS file loaded as it is: the default channel set-up, gates and plots of
  ExperimentModel.create, and each gate's statistics.
* imported: the same file imported as the Import FCS Files dialog does: the
  channel set-up and default gates of the import, and each gate's statistics.
* synthetic: two samples from af_synthetic, one with an AF profile, a
  three-colour spectral model, a fine-tuning matrix and two unmixed gates,
  saved and opened again: the unmixing set-up, the unmixed events, each raw
  and unmixed gate's statistics, and the exported FCS files.

Counts, names and settings must match exactly; other numbers to a relative
1e-9, as maths libraries may differ in the last digits between machines.
When a change is meant to alter these results, regenerate the file and
review its diff:

    $env:HONEYCHROME_UPDATE_BASELINE='1'; python -m pytest tests/test_raw_regression.py
"""

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import honeychrome
import honeychrome.settings as hc_settings
from honeychrome.controller import Controller
from honeychrome.controller_components.import_fcs_controller import ImportFCSController
from honeychrome.controller_components.unmixed_exporter import UnmixedExporter

import af_synthetic as syn

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')

BASELINE = Path(__file__).with_name('raw_regression_baseline.json')
UPDATE = os.environ.get('HONEYCHROME_UPDATE_BASELINE') == '1'
EXAMPLE_FCS = (Path(honeychrome.__file__).parent / 'instrument_driver_components' / 'data'
               / 'example_for_dummy_acquisition.fcs')
RTOL = ATOL = 1e-9
RAW_KEYS = ('event_channels_pnn', 'whitelisted_pnn', 'scatter_channel_ids', 'time_channel_id',
            'event_id_channel_id', 'fluorescence_channel_ids', 'magnitude_ceiling', 'cytometer')
UNMIXED_KEYS = ('event_channels_pnn', 'scatter_channel_ids', 'time_channel_id', 'event_id_channel_id',
                'fluorescence_channel_ids', 'fluorescence_channels')
STATISTICS = ('n_events_gate', 'p_gate_parent', 'intensity', 'rCV')
SPILLOVER = np.eye(syn.N_FLUOR) + 0.05 * np.eye(syn.N_FLUOR, k=1)
AF_PROFILE = 'AF profile'
# keywords that change with each export, machine or release, not with the data
VOLATILE_KEYWORDS = {'date', 'btim', 'etim', 'last_modified', 'last_modifier', 'fil', 'honeychrome'}


@pytest.fixture(autouse=True)
def _app_configuration_as_shipped(monkeypatch):
    """The histogram resolution decides how gates are rasterised, so a user's App Configuration would change counts."""
    monkeypatch.setattr(hc_settings, 'hist_bins_retrieved', hc_settings.hist_bins)
    monkeypatch.setattr(hc_settings, 'max_display_events', None)
    monkeypatch.setattr(hc_settings, 'auto_clean_controls_retrieved', hc_settings.auto_clean_controls)


def _plain(value):
    """*value* as it reads back from JSON: lists, NaN as text, sample paths with '/' on every system."""
    if isinstance(value, dict):
        return {str(k).replace('\\', '/'): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, str):
        return value.replace('\\', '/')
    return value


def _events(events):
    """An event array as per-channel sums, minima and maxima, and eight rows spread through it."""
    a = np.asarray(events, dtype=np.float64)
    rows = np.linspace(0, len(a) - 1, 8).astype(int)
    return {'shape': list(a.shape), 'sum': a.sum(axis=0), 'min': a.min(axis=0), 'max': a.max(axis=0),
            'rows': a[rows]}


def _statistics(controller):
    return {gate: {k: stats[k] for k in STATISTICS if k in stats}
            for gate, stats in controller.data_for_cytometry_plots['statistics'].items()}


def _imported_experiment(folder, write_samples):
    """A new experiment whose samples are imported as the Import FCS Files dialog does, then opened again."""
    controller = Controller()
    controller.new_experiment(folder)
    write_samples(controller.experiment_dir)
    ImportFCSController(controller.experiment).reconfigure_experiment_from_fcs_files()
    kit = Path(controller.experiment.experiment_path)
    controller.load_experiment(kit)
    return controller, kit


def _example_results(controller):
    """The raw set-up, gates, plots and statistics of an experiment holding only the example file."""
    controller.set_mode('Raw Data')
    [sample] = controller.experiment.samples['all_samples']
    controller.load_sample(sample)
    return {
        'raw_settings': {k: controller.experiment.settings['raw'].get(k) for k in RAW_KEYS},
        'raw_gates': sorted([name, list(path)] for name, path in controller.raw_gating.get_gate_ids()),
        'raw_plots': controller.experiment.cytometry['raw_plots'],
        'samples': controller.experiment.samples['all_samples'],
        'statistics': _statistics(controller),
    }


def _new_experiment_results(folder):
    controller = Controller()
    controller.new_experiment(folder / 'new')
    shutil.copy2(EXAMPLE_FCS, controller.experiment_dir / 'Raw' / 'example.fcs')
    controller.experiment.scan_sample_tree()
    return _example_results(controller)


def _imported_results(folder):
    def write(experiment_dir):
        shutil.copy2(EXAMPLE_FCS, experiment_dir / 'Raw' / 'example.fcs')

    controller, _kit = _imported_experiment(folder / 'imported', write)
    return _example_results(controller)


def _set_up_unmixing(controller):
    """A spectral model, fine-tuning, an AF profile and two unmixed gates, as a user would leave them."""
    raw = controller.experiment.settings['raw']
    fl_pnn = [raw['event_channels_pnn'][i] for i in controller.filtered_raw_fluorescence_channel_ids]
    spectra = syn.fluor_spectra()
    process = controller.experiment.process
    process['spectral_model'] = [
        {'label': label, 'antigen': f'CD{i + 1}', 'gate_channel': fl_pnn[int(np.argmax(spectra[i]))],
         'control_type': 'Single Stained Spectral Control', 'particle_type': 'Cells'}
        for i, label in enumerate(syn.FLUOR_LABELS)]
    process['profiles'] = {label: spectra[i].tolist() for i, label in enumerate(syn.FLUOR_LABELS)}
    controller.refresh_spectral_process()

    process['spillover'] = SPILLOVER.tolist()
    controller.reapply_fine_tuning()

    af_sample = next(k for k in controller.experiment.samples['all_samples'] if _plain(k) == syn.AF_SAMPLE)
    process['af_profiles'] = {AF_PROFILE: {'spectra': syn.af_spectra().tolist()}}
    controller.experiment.samples['sample_af_profiles'] = {af_sample: [AF_PROFILE]}
    controller.cache_all_af_profiles()
    controller.on_af_profiles_changed()

    controller.set_mode('Unmixed Data')
    controller.create_or_update_gate('F1+', 'range', ('root', 'Cells'), {'x1': 0.5, 'x2': 1.0}, 'F1')
    controller.create_or_update_gate('F2+ F3+', 'rectangle', ('root', 'Cells'),
                                     {'pos': (0.5, 0.5), 'size': (0.5, 0.5)}, 'F2', 'F3')
    controller.experiment.cytometry['plots'] += [
        {'type': 'hist1d', 'channel_x': 'F1', 'source_gate': 'Cells', 'child_gates': ['F1+']},
        {'type': 'hist2d', 'channel_x': 'F2', 'channel_y': 'F3', 'source_gate': 'Cells', 'child_gates': ['F2+ F3+']},
    ]
    controller.save_experiment()


def _synthetic_results(folder):
    def write(experiment_dir):
        for key, seed in ((syn.PLAIN_SAMPLE, 2), (syn.AF_SAMPLE, 1)):
            syn.write_raw_fcs(experiment_dir / key, syn.raw_events(2000, seed=seed))

    controller, kit = _imported_experiment(folder / 'synthetic', write)
    _set_up_unmixing(controller)

    reopened = Controller()
    reopened.load_experiment(kit)
    experiment = reopened.experiment
    results = {
        'raw_settings': {k: experiment.settings['raw'].get(k) for k in RAW_KEYS},
        'unmixed_settings': {k: experiment.settings['unmixed'].get(k) for k in UNMIXED_KEYS},
        'unmixed_gates': sorted([name, list(path)] for name, path in reopened.unmixed_gating.get_gate_ids()),
        'unmixing_matrix': experiment.process['unmixing_matrix'],
        'spillover': experiment.process['spillover'],
        'transfer_matrix': reopened.transfer_matrix,
        'samples': {},
        'export': {},
    }
    for sample in sorted(experiment.samples['all_samples'], key=_plain):
        reopened.set_mode('Raw Data')
        reopened.load_sample(sample)
        raw_statistics = _statistics(reopened)
        reopened.set_mode('Unmixed Data')
        results['samples'][sample] = {
            'raw_statistics': raw_statistics,
            'unmixed_statistics': _statistics(reopened),
            'unmixed_events': _events(reopened.unmixed_event_data),
            'af': None if reopened.af_sidecar_data is None else _events(reopened.af_sidecar_data),
        }

    UnmixedExporter('Raw', False, None, reopened).run()
    for sample in experiment.samples['all_samples']:
        pnn, events, text = syn.read_fcs(syn.exported_path(reopened.experiment_dir, _plain(sample)))
        results['export'][sample] = {
            'pnn': pnn,
            'events': _events(events),
            'keywords': {k: v for k, v in sorted(text.items()) if k.lower().lstrip('$') not in VOLATILE_KEYWORDS},
        }
    return results


CASES = {'new': _new_experiment_results, 'imported': _imported_results, 'synthetic': _synthetic_results}


def _differences(expected, actual, path=''):
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = [f'{path}/{k}: missing' for k in expected if k not in actual]
        out += [f'{path}/{k}: not in the baseline' for k in actual if k not in expected]
        for k in expected.keys() & actual.keys():
            out += _differences(expected[k], actual[k], f'{path}/{k}')
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f'{path}: {len(actual)} items, baseline {len(expected)}']
        return [d for i, (e, a) in enumerate(zip(expected, actual)) for d in _differences(e, a, f'{path}/{i}')]
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (expected, actual))
    if numbers and (isinstance(expected, float) or isinstance(actual, float)):
        same = math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL)
    else:
        same = type(expected) is type(actual) and expected == actual
    return [] if same else [f'{path}: {actual!r}, baseline {expected!r}']


@pytest.mark.parametrize('case', sorted(CASES))
def test_raw_experiment_results_match_the_baseline(case, tmp_path):
    actual = json.loads(json.dumps(_plain(CASES[case](tmp_path))))
    baseline = json.loads(BASELINE.read_text(encoding='utf-8')) if BASELINE.exists() else {}

    if UPDATE:
        baseline[case] = actual
        BASELINE.write_text(json.dumps(baseline, indent=1, sort_keys=True) + '\n', encoding='utf-8')
        pytest.skip(f'{BASELINE.name}: {case} written')

    assert case in baseline, f'no {case} results in {BASELINE.name}; run with HONEYCHROME_UPDATE_BASELINE=1'
    differences = _differences(baseline[case], actual)
    assert not differences, (f'{case}: {len(differences)} result(s) differ from {BASELINE.name}:\n'
                             + '\n'.join(sorted(differences)[:40]))
