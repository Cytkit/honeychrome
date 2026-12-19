"""
Experiments made from already-unmixed FCS files (option A0), tested the way a user works:
create an experiment, put FCS files in its folder, import them, open samples, gate and export.

The scenarios use files a user would really have: unmixed FCS files exported by a raw
Honeychrome experiment, and files laid out as other software exports them.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from honeychrome.controller import Controller
from honeychrome.controller_components import functions as fn
from honeychrome.controller_components.import_fcs_controller import ImportFCSController
from honeychrome.controller_components.unmixed_exporter import UnmixedExporter

import af_synthetic as syn
import experiment_results as results
from test_kit_compatibility import OLD_KITS, _copy

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')

SPILLOVER = np.eye(syn.N_FLUOR) + 0.05 * np.eye(syn.N_FLUOR, k=1)


@pytest.fixture(autouse=True)
def _shipped_configuration(monkeypatch):
    results.use_shipped_configuration(monkeypatch.setattr)
    controllers = results.keep_controllers(monkeypatch.setattr)
    yield
    results.wait_until_idle(controllers)


def _raw_experiment(folder):
    """A raw experiment as a user leaves it: two imported samples, a spectral model, fine-tuning, unmixed gates."""
    controller = Controller()
    controller.new_experiment(Path(folder) / 'raw')
    for key, seed in ((syn.PLAIN_SAMPLE, 2), (syn.AF_SAMPLE, 1)):
        syn.write_raw_fcs(controller.experiment_dir / key, syn.raw_events(2000, seed=seed))
    ImportFCSController(controller.experiment).reconfigure_experiment_from_fcs_files()
    controller.load_experiment(Path(controller.experiment.experiment_path))
    results.set_up_unmixing(controller, syn.FLUOR_LABELS, syn.fluor_spectra(), SPILLOVER)
    return controller


def _export_folder(controller):
    return controller.experiment.settings['unmixed']['unmixed_samples_subdirectory']


def _exported_files(controller):
    return sorted(p.relative_to(controller.experiment_dir).as_posix()
                  for p in controller.experiment_dir.rglob('*(Unmixed).fcs'))


# --- Where exported files go -------------------------------------------------------------

def test_new_experiment_exports_to_export_unmixed(tmp_path):
    controller = _raw_experiment(tmp_path)

    UnmixedExporter('Raw', False, None, controller).run()
    assert _exported_files(controller) == ['Export/Unmixed/af_sample (Unmixed).fcs',
                                           'Export/Unmixed/plain_sample (Unmixed).fcs']


def test_experiment_from_1_0_0_keeps_exporting_to_unmixed(tmp_path):
    controller = Controller()
    controller.load_experiment(_copy(OLD_KITS, '1.0.0', tmp_path))

    assert _export_folder(controller) == 'Unmixed'


def test_export_folder_chosen_by_the_user_is_kept_when_the_spectral_model_changes(tmp_path):
    controller = _raw_experiment(tmp_path)
    controller.experiment.settings['unmixed']['unmixed_samples_subdirectory'] = 'My exports'  # Experiment Settings
    process = controller.experiment.process

    removed = process['spectral_model'].pop()  # Delete Selected in the spectral model editor
    process['profiles'].pop(removed['label'])
    controller.refresh_spectral_process()
    assert _export_folder(controller) == 'My exports'

    process['spectral_model'].clear()
    process['profiles'].clear()
    controller.refresh_spectral_process()
    assert _export_folder(controller) == 'My exports'


def test_export_folder_chosen_by_the_user_is_kept_when_files_are_imported_again(tmp_path):
    controller = _raw_experiment(tmp_path)
    controller.experiment.settings['unmixed']['unmixed_samples_subdirectory'] = 'My exports'

    ImportFCSController(controller.experiment).reconfigure_experiment_from_fcs_files()
    assert _export_folder(controller) == 'My exports'


# --- An experiment made from already-unmixed files ---------------------------------------

def _honeychrome_exports(folder, cytometer='Synthetic'):
    """Unmixed FCS files exported by a raw experiment, and the unmixed values it shows for each sample."""
    controller = Controller()
    controller.new_experiment(Path(folder) / f'raw_{cytometer}')
    for key, seed in ((syn.PLAIN_SAMPLE, 2), (syn.AF_SAMPLE, 1)):
        syn.write_raw_fcs(controller.experiment_dir / key, syn.raw_events(2000, seed=seed), cytometer=cytometer)
    ImportFCSController(controller.experiment).reconfigure_experiment_from_fcs_files()
    kit = Path(controller.experiment.experiment_path)
    controller.load_experiment(kit)
    af_sample = next(k for k in controller.experiment.samples['all_samples'] if results.plain(k) == syn.AF_SAMPLE)
    results.set_up_unmixing(controller, syn.FLUOR_LABELS, syn.fluor_spectra(), SPILLOVER,
                            (af_sample, 'AF profile', syn.af_spectra()))

    controller = Controller()
    controller.load_experiment(kit)
    shown = {}
    for key in controller.experiment.samples['all_samples']:
        shown[Path(key).stem] = _unmixed_values(controller, key, syn.FLUOR_LABELS)
    UnmixedExporter('Raw', False, None, controller).run()
    return sorted((controller.experiment_dir / 'Export' / 'Unmixed').glob('*.fcs')), shown


def _unmixed_values(controller, sample, channels):
    controller.set_mode('Unmixed Data')
    controller.load_sample(sample)
    pnn = controller.experiment.settings['unmixed']['event_channels_pnn']
    return {ch: controller.unmixed_event_data[:, pnn.index(ch)].copy() for ch in channels}


def _new_unmixed_experiment(folder):
    controller = Controller()
    controller.new_experiment(Path(folder) / 'unmixed', experiment_type='unmixed')
    return controller


def _import(controller, files):
    """Copy *files* into the experiment's Unmixed folder, import them, and open the experiment again."""
    for path in files:
        shutil.copy2(path, controller.experiment_dir / 'Unmixed' / Path(path).name)
    ImportFCSController(controller.experiment).reconfigure_experiment_from_fcs_files()
    controller.load_experiment(Path(controller.experiment.experiment_path))
    controller.refresh_spectral_process()  # as the main window does after an import (step 4)
    return controller


def _sample(controller, name):
    return next(k for k in controller.experiment.samples['all_samples'] if Path(k).stem.startswith(name))


def _fluorescence(controller):
    raw = controller.experiment.settings['raw']
    return [raw['event_channels_pnn'][i] for i in raw['fluorescence_channel_ids']]


def _vendor_files(folder, cytometer, creator, names, markers, n_files=2, spillover=None):
    """Unmixed FCS files laid out as other software exports them; returns the files and their events."""
    rng = np.random.default_rng(len(names))
    files, events = [], {}
    for n in range(n_files):
        data = np.column_stack([np.sort(rng.uniform(0, 100, 1000))]
                               + [rng.normal(8e4, 1e4, 1000) if ch[:3] in ('FSC', 'SSC')
                                  else rng.gamma(0.8, 2000.0, 1000) for ch in names[1:]])
        keywords = {'$CYT': cytometer, 'CREATOR': creator}
        for i, name in enumerate(names, start=1):
            keywords.update({f'$P{i}N': name, f'$P{i}B': '32', f'$P{i}E': '0,0',
                             f'$P{i}R': '100' if name == 'Time' else '4194304'})
            if name in markers:
                keywords[f'$P{i}S'] = markers[name]
        if spillover is not None:
            keywords['$SPILLOVER'] = spillover
        path = Path(folder) / f'{cytometer.split()[0]}_{n}.fcs'
        path.parent.mkdir(parents=True, exist_ok=True)
        fn.write_fcs(data, keywords, path)
        files.append(path)
        events[path.stem] = dict(zip(names, data.T))
    return files, events


def test_new_unmixed_experiment_reads_unmixed_and_exports_to_export_unmixed(tmp_path):
    controller = _new_unmixed_experiment(tmp_path)

    experiment = controller.experiment
    assert experiment.experiment_type == 'unmixed'
    assert experiment.settings['raw']['raw_samples_subdirectory'] == 'Unmixed'
    assert experiment.settings['raw']['single_stain_controls_subdirectory'] == 'Unmixed/Single stain controls'
    assert _export_folder(controller) == 'Export/Unmixed'
    assert (controller.experiment_dir / 'Unmixed').is_dir()
    assert not controller.experiment_compatible_with_acquisition


@pytest.mark.parametrize('cytometer', ['Synthetic', 'Aurora'])
def test_honeychrome_exports_show_the_values_of_the_experiment_that_exported_them(cytometer, tmp_path):
    files, shown = _honeychrome_exports(tmp_path, cytometer)
    controller = _import(_new_unmixed_experiment(tmp_path), files)

    assert _fluorescence(controller) == syn.FLUOR_LABELS
    np.testing.assert_allclose(controller.experiment.process['spillover'], SPILLOVER, rtol=1e-7)
    labels = controller.data_for_cytometry_plots_unmixed['pnn_labels']
    assert [labels[ch] for ch in syn.FLUOR_LABELS] == ['CD1 F1', 'CD2 F2', 'CD3 F3']
    for name, expected in shown.items():
        found = _unmixed_values(controller, _sample(controller, name), syn.FLUOR_LABELS)
        for ch in syn.FLUOR_LABELS:
            np.testing.assert_allclose(found[ch], expected[ch], rtol=1e-5, atol=1e-2, err_msg=f'{name} {ch}')


def test_unmixed_experiment_gets_the_default_scatter_gates(tmp_path):
    names = ['Time', 'FSC-A', 'FSC-H', 'SSC-A', 'SSC-H', 'BV421-A', 'PE-A', 'APC-A']
    files, _events = _vendor_files(tmp_path / 'spectroflo', 'Aurora', 'SpectroFlo 3.3.0', names, {})
    controller = _import(_new_unmixed_experiment(tmp_path), files)

    assert {name for name, _path in controller.unmixed_gating.get_gate_ids()} >= {'Cells', 'Singlets'}


def test_exports_of_an_unmixed_experiment_are_not_imported_as_samples(tmp_path):
    files, _shown = _honeychrome_exports(tmp_path)
    controller = _import(_new_unmixed_experiment(tmp_path), files)
    samples = sorted(controller.experiment.samples['all_samples'])

    UnmixedExporter('Unmixed', False, None, controller).run()
    controller.experiment.scan_sample_tree()  # Refresh in the sample browser
    assert sorted(controller.experiment.samples['all_samples']) == samples
    assert len(list((controller.experiment_dir / 'Export' / 'Unmixed').glob('*.fcs'))) == len(samples)


def test_spectroflo_style_files_keep_their_values_and_markers(tmp_path):
    names = ['Time', 'FSC-A', 'FSC-H', 'SSC-A', 'SSC-H', 'BV421-A', 'PE-A', 'APC-A']
    markers = {'BV421-A': 'CD3', 'PE-A': 'CD4', 'APC-A': 'CD8'}
    files, events = _vendor_files(tmp_path / 'spectroflo', 'Aurora', 'SpectroFlo 3.3.0', names, markers)
    controller = _import(_new_unmixed_experiment(tmp_path), files)

    assert _fluorescence(controller) == ['BV421-A', 'PE-A', 'APC-A']
    np.testing.assert_array_equal(controller.experiment.process['spillover'], np.eye(3))
    labels = controller.data_for_cytometry_plots_unmixed['pnn_labels']
    assert [labels[ch] for ch in markers] == ['CD3 BV421-A', 'CD4 PE-A', 'CD8 APC-A']
    for name, expected in events.items():
        found = _unmixed_values(controller, _sample(controller, name), list(markers))
        for ch in markers:
            np.testing.assert_allclose(found[ch], expected[ch], rtol=1e-6, err_msg=f'{name} {ch}')


def test_facsdiscover_unmixed_files_can_be_imported(tmp_path):
    names = ['Time', 'FSC-A', 'SSC-A', 'BV421-A', 'PE-A', 'Radial Moment (Imaging)-A']
    files, _events = _vendor_files(tmp_path / 'discover', 'FACSDiscover S8', 'BD FACSChorus', names,
                                   {'BV421-A': 'CD3', 'PE-A': 'CD4'})
    controller = _import(_new_unmixed_experiment(tmp_path), files)

    assert _fluorescence(controller) == ['BV421-A', 'PE-A']


def test_files_with_different_channels_are_refused(tmp_path):
    files, _ = _vendor_files(tmp_path / 'a', 'Aurora', 'SpectroFlo', ['Time', 'FSC-A', 'SSC-A', 'BV421-A', 'PE-A'],
                             {}, n_files=1)
    other, _ = _vendor_files(tmp_path / 'b', 'Aurora', 'SpectroFlo', ['Time', 'FSC-A', 'SSC-A', 'BV421-A', 'APC-A'],
                             {}, n_files=1)
    other = [other[0].rename(other[0].with_name('other.fcs'))]
    controller = _new_unmixed_experiment(tmp_path)
    for path in files + other:
        shutil.copy2(path, controller.experiment_dir / 'Unmixed' / path.name)

    with pytest.warns(UserWarning, match='same channels') as refused:
        ImportFCSController(controller.experiment).reconfigure_experiment_from_fcs_files()
    message = str(next(w.message for w in refused if 'same channels' in str(w.message)))
    assert 'APC-A' in message and 'PE-A' in message
    assert controller.experiment.process['spectral_model'] == []
