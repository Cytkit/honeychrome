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
The "new" case uses the instrument configuration as shipped (FSC as the
height and width channel); a machine with another saved configuration gives
other channels. When a change is meant to alter these results, regenerate the
file and review its diff:

    $env:HONEYCHROME_UPDATE_BASELINE='1'; python -m pytest tests/test_raw_regression.py
"""

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

import honeychrome
from honeychrome.controller import Controller
from honeychrome.controller_components.import_fcs_controller import ImportFCSController
from honeychrome.controller_components.unmixed_exporter import UnmixedExporter

import af_synthetic as syn
import experiment_results as results

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')

BASELINE = Path(__file__).with_name('raw_regression_baseline.json')
UPDATE = os.environ.get('HONEYCHROME_UPDATE_BASELINE') == '1'
EXAMPLE_FCS = (Path(honeychrome.__file__).parent / 'instrument_driver_components' / 'data'
               / 'example_for_dummy_acquisition.fcs')
RAW_KEYS = ('event_channels_pnn', 'whitelisted_pnn', 'scatter_channel_ids', 'time_channel_id',
            'event_id_channel_id', 'fluorescence_channel_ids', 'magnitude_ceiling', 'cytometer')
UNMIXED_KEYS = ('event_channels_pnn', 'scatter_channel_ids', 'time_channel_id', 'event_id_channel_id',
                'fluorescence_channel_ids', 'fluorescence_channels')
SPILLOVER = np.eye(syn.N_FLUOR) + 0.05 * np.eye(syn.N_FLUOR, k=1)
AF_PROFILE = 'AF profile'
# Keywords that change with each export, machine or release, not with the data. The data
# offsets change whenever one of them changes length.
VOLATILE_KEYWORDS = {'DATE', 'BTIM', 'ETIM', 'LAST_MODIFIED', 'LAST_MODIFIER', 'FIL', 'HONEYCHROME',
                     'BEGINDATA', 'ENDDATA'}


@pytest.fixture(autouse=True)
def _shipped_configuration(monkeypatch):
    results.use_shipped_configuration(monkeypatch.setattr)
    controllers = results.keep_controllers(monkeypatch.setattr)
    yield
    results.wait_until_idle(controllers)


def _text_keywords(path):
    """The TEXT segment of an FCS file as written: keyword names keep their case and '$'."""
    raw = Path(path).read_bytes()
    text = raw[int(raw[10:18]):int(raw[18:26]) + 1].decode('latin-1')
    delimiter = re.escape(text[0])
    fields = [f.replace(text[0] * 2, text[0])
              for f in re.split(rf'(?<!{delimiter}){delimiter}(?!{delimiter})', text[1:].rstrip(text[0]))]
    return dict(zip(fields[0::2], fields[1::2]))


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
        'statistics': results.gate_statistics(controller),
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


def _synthetic_results(folder):
    def write(experiment_dir):
        for key, seed in ((syn.PLAIN_SAMPLE, 2), (syn.AF_SAMPLE, 1)):
            syn.write_raw_fcs(experiment_dir / key, syn.raw_events(2000, seed=seed))

    controller, kit = _imported_experiment(folder / 'synthetic', write)
    af_sample = next(k for k in controller.experiment.samples['all_samples'] if results.plain(k) == syn.AF_SAMPLE)
    results.set_up_unmixing(controller, syn.FLUOR_LABELS, syn.fluor_spectra(), SPILLOVER,
                            af_profile=(af_sample, AF_PROFILE, syn.af_spectra()))

    reopened = Controller()
    reopened.load_experiment(kit)
    experiment = reopened.experiment
    out = {
        'raw_settings': {k: experiment.settings['raw'].get(k) for k in RAW_KEYS},
        'unmixed_settings': {k: experiment.settings['unmixed'].get(k) for k in UNMIXED_KEYS},
        'unmixed_gates': sorted([name, list(path)] for name, path in reopened.unmixed_gating.get_gate_ids()),
        'unmixing_matrix': experiment.process['unmixing_matrix'],
        'spillover': experiment.process['spillover'],
        'transfer_matrix': reopened.transfer_matrix,
        'samples': {},
        'export': {},
    }
    for sample in sorted(experiment.samples['all_samples'], key=results.plain):
        reopened.set_mode('Raw Data')
        reopened.load_sample(sample)
        raw_statistics = results.gate_statistics(reopened)
        reopened.set_mode('Unmixed Data')
        out['samples'][sample] = {
            'raw_statistics': raw_statistics,
            'unmixed_statistics': results.gate_statistics(reopened),
            'unmixed_events': results.events_summary(reopened.unmixed_event_data),
            'af': None if reopened.af_sidecar_data is None else results.events_summary(reopened.af_sidecar_data),
        }

    UnmixedExporter('Raw', False, None, reopened).run()
    for sample in experiment.samples['all_samples']:
        path = syn.exported_path(reopened.experiment_dir, results.plain(sample),
                                 experiment.settings['unmixed']['unmixed_samples_subdirectory'])
        pnn, events, _text = syn.read_fcs(path)
        out['export'][sample] = {
            'pnn': pnn,
            'events': results.events_summary(events),
            'keywords': {k: v for k, v in sorted(_text_keywords(path).items())
                         if k.upper().lstrip('$') not in VOLATILE_KEYWORDS},
        }
    return out


CASES = {'new': _new_experiment_results, 'imported': _imported_results, 'synthetic': _synthetic_results}


@pytest.mark.parametrize('case', sorted(CASES))
def test_raw_experiment_results_match_the_baseline(case, tmp_path):
    actual = json.loads(json.dumps(results.plain(CASES[case](tmp_path))))
    baseline = json.loads(BASELINE.read_text(encoding='utf-8')) if BASELINE.exists() else {}

    if UPDATE:
        baseline[case] = actual
        BASELINE.write_text(json.dumps(baseline, indent=1, sort_keys=True) + '\n', encoding='utf-8')
        pytest.skip(f'{BASELINE.name}: {case} written')

    assert case in baseline, f'no {case} results in {BASELINE.name}; run with HONEYCHROME_UPDATE_BASELINE=1'
    differences = results.differences(baseline[case], actual)
    assert not differences, (f'{case}: {len(differences)} result(s) differ from {BASELINE.name}:\n'
                             + '\n'.join(sorted(differences)[:40]))
