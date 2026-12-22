"""
Experiments made from already-unmixed FCS files (option A0), tested the way a user works:
create an experiment, put FCS files in its folder, import them, open samples, gate and export.

The scenarios use files a user would really have: unmixed FCS files exported by a raw
Honeychrome experiment, and files laid out as other software exports them.
"""

import json
import queue
import shutil
from pathlib import Path

import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QAbstractButton, QCommandLinkButton, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QLabel, QPushButton)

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


def _vendor_files(folder, cytometer, creator, names, markers, n_files=2, spillover=None, keywords_by_file=None):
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
        keywords.update((keywords_by_file or {}).get(n, {}))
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


def test_conventional_files_are_compensated_with_their_spillover_as_flowjo_does(tmp_path):
    # FACSDiva writes uncompensated values and the compensation it computed as $SPILLOVER
    fluorescence = ['FITC-A', 'PE-A', 'APC-A', 'BV421-A']
    spillover = np.eye(4)
    spillover[0, 1] = 0.2  # FITC spills 20% into PE
    text = ','.join(['4', *fluorescence, *[f'{v:g}' for v in spillover.ravel()]])
    names = ['Time', 'FSC-A', 'FSC-H', 'FSC-W', 'SSC-A', 'SSC-H', 'SSC-W', *fluorescence]
    markers = {'FITC-A': 'CD3', 'PE-A': 'CD4', 'APC-A': 'CD8', 'BV421-A': 'CD19'}
    files, events = _vendor_files(tmp_path / 'diva', 'LSRFortessa', 'BD FACSDiva Software Version 9.0', names,
                                  markers, spillover=text)
    controller = _import(_new_unmixed_experiment(tmp_path), files)

    assert _fluorescence(controller) == fluorescence
    raw = controller.experiment.settings['raw']
    assert [raw['event_channels_pnn'][i] for i in raw['scatter_channel_ids']] == names[1:7]
    labels = controller.data_for_cytometry_plots_unmixed['pnn_labels']
    assert [labels[ch] for ch in fluorescence] == ['CD3 FITC-A', 'CD4 PE-A', 'CD8 APC-A', 'CD19 BV421-A']
    for name, values in events.items():
        found = _unmixed_values(controller, _sample(controller, name), fluorescence)
        compensated = np.column_stack([values[ch] for ch in fluorescence]) @ np.linalg.inv(spillover)
        for i, ch in enumerate(fluorescence):
            np.testing.assert_allclose(found[ch], compensated[:, i], rtol=1e-5, atol=1e-2, err_msg=f'{name} {ch}')


@pytest.mark.parametrize('experiment_type', ['raw', 'unmixed'])
def test_notes_about_unmixing_with_controls_are_for_raw_experiments_only(experiment_type, tmp_path, recwarn):
    # two instruments, and BV421 detector settings far apart
    files, _ = _vendor_files(tmp_path / 'files', 'Aurora', 'SpectroFlo', ['Time', 'FSC-A', 'SSC-A', 'BV421-A', 'PE-A'],
                             {}, keywords_by_file={0: {'$CYTSN': 'R1001', '$P4V': '400'},
                                                   1: {'$CYTSN': 'R2002', '$P4V': '800'}})
    controller = Controller()
    controller.new_experiment(tmp_path / experiment_type, experiment_type=experiment_type)
    samples_folder = controller.experiment_dir / controller.experiment.settings['raw']['raw_samples_subdirectory']
    for path in files:
        shutil.copy2(path, samples_folder / path.name)
    ImportFCSController(controller.experiment).reconfigure_experiment_from_fcs_files()

    notes = [str(w.message) for w in recwarn]
    about_controls = [n for n in notes if 'different instruments' in n or 'voltage/gain' in n or 'AutoSpectral' in n]
    if experiment_type == 'raw':
        assert any('different instruments' in n for n in about_controls)
    else:
        assert about_controls == []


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
        importer = ImportFCSController(controller.experiment)
        importer.reconfigure_experiment_from_fcs_files()
    message = str(next(w.message for w in refused if 'same channels' in str(w.message)))
    assert 'APC-A' in message and 'PE-A' in message
    assert importer.refusal == message and importer.reload_message is None
    assert controller.experiment.process['spectral_model'] == []


@pytest.mark.parametrize('experiment_type, folder', [('raw', '"Raw"'), ('unmixed', '"Unmixed"')])
def test_an_import_without_files_names_the_folder_to_put_them_in(experiment_type, folder, tmp_path):
    controller = Controller()
    controller.new_experiment(tmp_path / experiment_type, experiment_type=experiment_type)

    importer = ImportFCSController(controller.experiment)
    with pytest.warns(UserWarning, match='No FCS files'):
        importer.reconfigure_experiment_from_fcs_files()
    assert folder in importer.refusal and '<' not in importer.refusal
    assert importer.reload_message is None


def test_unmixed_experiment_shows_a_histogram_of_each_fluorescence_channel(tmp_path):
    files, _shown = _honeychrome_exports(tmp_path)
    controller = _import(_new_unmixed_experiment(tmp_path), files)

    histograms = [p['channel_x'] for p in controller.experiment.cytometry['plots'] if p['type'] == 'hist1d']
    assert set(syn.FLUOR_LABELS) <= set(histograms)


def _nxn_histograms(kit, first_tab):
    """The NxN histograms of the Spectral Process tab, opened after *first_tab*."""
    controller = Controller()
    controller.load_experiment(kit)
    controller.set_mode(first_tab)
    controller.load_sample(_sample(controller, 'plain_sample'))
    controller.set_mode('Spectral Process')
    process = controller.data_for_cytometry_plots_process
    assert len(process['histograms']) == len(process['plots'])
    return [histogram.copy() for histogram in process['histograms']]


@pytest.mark.parametrize('experiment_type', ['raw', 'unmixed'])
def test_nxn_plots_are_the_same_whichever_tab_was_open_before(experiment_type, tmp_path):
    # an unmixed experiment always opens on Unmixed Data before the Spectral Process tab
    if experiment_type == 'raw':
        controller = _raw_experiment(tmp_path)
    else:
        files, _shown = _honeychrome_exports(tmp_path)
        controller = _import(_new_unmixed_experiment(tmp_path), files)
    controller.save_experiment()  # as the autosave does
    kit = Path(controller.experiment.experiment_path)

    expected = _nxn_histograms(kit, 'Spectral Process')
    assert expected and any(histogram.any() for histogram in expected)
    after_unmixed_data = _nxn_histograms(kit, 'Unmixed Data')
    assert len(after_unmixed_data) == len(expected)
    for got, want in zip(after_unmixed_data, expected):
        np.testing.assert_array_equal(got, want)


def _move_source_gate(controller):
    source_gate = controller.data_for_cytometry_plots_process['plots'][0]['source_gate']
    for dimension in controller.unmixed_gating.get_gate(source_gate).dimensions:
        dimension.min, dimension.max = 0.0, 0.05
    controller.on_gate_change('unmixed', source_gate)


def _change_axis(controller):
    controller.unmixed_transformations['F1'].set_transform(limits=[0, 0.5])
    controller.recalc_after_axis_transform('F1')


@pytest.mark.parametrize('change', [_move_source_gate, _change_axis])
def test_nxn_plots_follow_changes_made_on_unmixed_data(change, tmp_path):
    controller = _raw_experiment(tmp_path)
    controller.save_experiment()
    kit = Path(controller.experiment.experiment_path)
    controller = Controller()
    controller.load_experiment(kit)
    controller.set_mode('Spectral Process')
    controller.load_sample(_sample(controller, 'plain_sample'))
    before = [h.copy() for h in controller.data_for_cytometry_plots_process['histograms']]

    controller.set_mode('Unmixed Data')
    change(controller)
    controller.set_mode('Spectral Process')
    shown = [h.copy() for h in controller.data_for_cytometry_plots_process['histograms']]
    controller.reinitialise_data_for_process_plots()
    fresh = controller.data_for_cytometry_plots_process['histograms']
    assert any(not np.array_equal(a, b) for a, b in zip(before, fresh))  # the change does alter the plots
    assert len(shown) == len(fresh)
    for got, want in zip(shown, fresh):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize('values', ['0,0,0,0', '1,1,1,1', '1,nan,0,1'])
def test_an_unusable_spillover_is_left_out_and_reported(values, tmp_path):
    files, events = _vendor_files(tmp_path / 'files', 'Aurora', 'SpectroFlo', ['Time', 'FSC-A', 'SSC-A', 'BV421-A', 'PE-A'],
                                  {}, spillover=f'2,BV421-A,PE-A,{values}')
    controller = _new_unmixed_experiment(tmp_path)
    for path in files:
        shutil.copy2(path, controller.experiment_dir / 'Unmixed' / path.name)
    importer = ImportFCSController(controller.experiment)
    importer.reconfigure_experiment_from_fcs_files()
    text, is_warning = importer.reload_message
    assert is_warning and '$SPILLOVER' in text and 'Aurora_0.fcs' in text and 'none is applied' in text

    controller.load_experiment(Path(controller.experiment.experiment_path))
    controller.refresh_spectral_process()
    found = _unmixed_values(controller, _sample(controller, 'Aurora_0'), ['BV421-A'])['BV421-A']
    np.testing.assert_allclose(found, events['Aurora_0']['BV421-A'], rtol=1e-6)


# --- Discarding a new experiment that was never opened ------------------------------------

def _never_opened_experiment(folder, experiment_type='unmixed'):
    from honeychrome.experiment_model import ExperimentModel

    experiment = ExperimentModel()
    experiment.create(Path(folder) / 'new.kit', experiment_type)
    experiment.save()
    experiment.generate_subdirs()
    return Path(experiment.experiment_path)


def _tree(folder):
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob('*'))


@pytest.mark.parametrize('experiment_type', ['raw', 'unmixed'])
def test_discarding_a_new_experiment_removes_what_honeychrome_made(experiment_type, tmp_path):
    from honeychrome.experiment_model import discard_new_experiment

    kit = _never_opened_experiment(tmp_path, experiment_type)
    assert discard_new_experiment(kit) == []
    assert _tree(tmp_path) == []


def test_discarding_a_new_experiment_keeps_the_files_the_user_put_in(tmp_path):
    from honeychrome.experiment_model import discard_new_experiment

    kit = _never_opened_experiment(tmp_path)
    moved = tmp_path / 'new' / 'Unmixed' / 'Day 1' / 'sample.fcs'  # moved there, maybe the only copy
    moved.parent.mkdir()
    moved.write_bytes(b'FCS3.1')

    assert discard_new_experiment(kit) == [moved]
    assert _tree(tmp_path) == ['new', 'new/Unmixed', 'new/Unmixed/Day 1', 'new/Unmixed/Day 1/sample.fcs']


def test_discarding_a_new_experiment_removes_a_link_but_not_its_folder(tmp_path):
    from honeychrome.experiment_model import discard_new_experiment
    from honeychrome.view_components.configuration_dialogs import create_folder_link

    data = tmp_path / 'data'
    (data / 'Empty').mkdir(parents=True)
    (data / 'sample.fcs').write_bytes(b'FCS3.1')
    (tmp_path / 'experiments').mkdir()
    kit = _never_opened_experiment(tmp_path / 'experiments')
    create_folder_link(tmp_path / 'experiments' / 'new', 'Link_to_raw', data)  # Option B of the Import dialog

    assert discard_new_experiment(kit) == []
    assert _tree(tmp_path) == ['data', 'data/Empty', 'data/sample.fcs', 'experiments']


# --- The main window ---------------------------------------------------------------------

@pytest.fixture
def view(qtbot, monkeypatch):
    """The app's View and Controller, without network, plugins, recent files or saved window layout."""
    from honeychrome import view as view_module
    from honeychrome.controller_components import plugin_loaders
    from honeychrome.view_components import main_window, splash_dialog

    monkeypatch.setattr(view_module, 'add_recent_file', lambda path: None)
    monkeypatch.setattr(splash_dialog, 'check_for_updates', lambda: None)
    monkeypatch.setattr(main_window.MainWindow, 'save_state', lambda self: None)
    monkeypatch.setattr(plugin_loaders, 'load_plugin_modules', lambda: {})
    controller = Controller(oscilloscope_traces_queue=queue.Queue())  # no instrument: the oscilloscope stays empty
    app_view = view_module.View(controller=controller)
    controller.bus = app_view.bus
    qtbot.addWidget(app_view.splash)
    yield app_view
    window = app_view.main_window
    if window is not None and shiboken6.isValid(window):
        qtbot.waitUntil(lambda: not window._plugin_loader.isRunning())
        window.close()


def _choose_new_file(monkeypatch, *paths):
    """Answer the New Experiment file dialogs with *paths*, one per dialog; cancel once they run out."""
    from honeychrome import view as view_module

    answers = list(paths)

    class Dialog:
        def __init__(self, parent):
            self.path = answers.pop(0) if answers else None

        def exec(self):
            return QFileDialog.Accepted if self.path is not None else QFileDialog.Rejected

        def selectedFiles(self):
            return [str(self.path)]

    monkeypatch.setattr(view_module, 'NewFileDialog', Dialog)


def _choose_in_new_experiment_dialog(monkeypatch, choice):
    """Answer the New Experiment dialog by clicking the button titled *choice*, or cancel it when None."""
    from honeychrome import view as view_module
    from honeychrome.view_components.new_file_dialog import NewExperimentDialog

    class Dialog(NewExperimentDialog):
        def exec(self):
            if choice is None:
                self.reject()
            else:
                next(b for b in self.findChildren(QAbstractButton) if b.text() == choice).click()
            return self.result()

    monkeypatch.setattr(view_module, 'NewExperimentDialog', Dialog)


def _answer_import_dialog(monkeypatch, *steps):
    """Answer the Import FCS Files dialog of a new experiment with *steps*; returns the dialogs shown."""
    from honeychrome import view as view_module
    from honeychrome.view_components.import_fcs_files_widget import ImportFCSFilesWidget

    shown = []

    class Dialog(ImportFCSFilesWidget):
        def exec(self):
            shown.append(self)
            self.show()
            for step in steps:
                step(self)
            return self.result()

    monkeypatch.setattr(view_module, 'ImportFCSFilesWidget', Dialog)
    return shown


def _put_in_samples_folder(dialog, files):
    experiment = dialog.experiment
    folder = Path(experiment.experiment_path).with_suffix('') / experiment.settings['raw']['raw_samples_subdirectory']
    for path in files:
        shutil.copy2(path, folder / Path(path).name)


def _submit(qtbot):
    def step(dialog):
        qtbot.mouseClick(dialog.btn_submit, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: dialog.thread is None or not dialog.isVisible(), timeout=20000)
    return step


def _cancel(dialog):
    dialog.btn_cancel.click()


def _files_for(choice, folder):
    """FCS files a user would import with *choice*."""
    if choice == IMPORT_UNMIXED:
        return _vendor_files(Path(folder) / 'files', 'Aurora', 'SpectroFlo 3.3.0',
                             ['Time', 'FSC-A', 'SSC-A', 'BV421-A', 'PE-A'], {'BV421-A': 'CD3', 'PE-A': 'CD4'})[0]
    (Path(folder) / 'files').mkdir()
    path = Path(folder) / 'files' / 'raw_sample.fcs'
    syn.write_raw_fcs(path, syn.raw_events(2000, seed=1))
    return [path]


def _new_experiment(view, qtbot, monkeypatch, path, choice, files=()):
    """New Experiment on the splash screen, answered with the button *choice*, the file *path* and FCS *files*."""
    _choose_in_new_experiment_dialog(monkeypatch, choice)
    _choose_new_file(monkeypatch, path)
    _answer_import_dialog(monkeypatch, lambda dialog: _put_in_samples_folder(dialog, files), _submit(qtbot))
    qtbot.mouseClick(view.splash.btn_new, Qt.MouseButton.LeftButton)
    return view.main_window


ACQUISITION, IMPORT_RAW, IMPORT_UNMIXED = 'Acquisition from an Instrument', 'Import Raw Data', 'Import Unmixed Data'


def _tab(window, title):
    return next(i for i in range(window.tabs.count()) if window.tabs.tabText(i) == title)


def _current_tab(window):
    return window.tabs.tabText(window.tabs.currentIndex())


def test_new_unmixed_experiment_from_the_splash_screen_opens_on_unmixed_data(view, qtbot, monkeypatch, tmp_path):
    window = _new_experiment(view, qtbot, monkeypatch, tmp_path / 'unmixed', IMPORT_UNMIXED,
                             _files_for(IMPORT_UNMIXED, tmp_path))

    assert view.controller.experiment.experiment_type == 'unmixed'
    assert _current_tab(window) == 'Unmixed Data' and view.controller.current_mode == 'unmixed'
    assert not window.tabs.isTabEnabled(_tab(window, 'AutoSpectral'))
    hidden = [window.tabs.tabText(i) for i in range(window.tabs.count()) if not window.tabs.isTabVisible(i)]
    assert hidden == ['Raw Data', 'AutoSpectral']
    assert window.tabs.isTabEnabled(_tab(window, 'Spectral Process'))
    assert 'Compensation' not in [window.tabs.tabText(i) for i in range(window.tabs.count())]  # spectral terms only


@pytest.mark.parametrize('choice, samples_folder', [(IMPORT_RAW, 'Raw'), (IMPORT_UNMIXED, 'Unmixed')])
def test_move_to_keeps_a_sample_inside_the_experiment(choice, samples_folder, view, qtbot, monkeypatch, tmp_path):
    from honeychrome.view_components import sample_widget

    files = _files_for(choice, tmp_path)
    window = _new_experiment(view, qtbot, monkeypatch, tmp_path / 'experiment', choice, files)
    samples = tmp_path / 'experiment' / samples_folder
    (samples / 'Day 1').mkdir()
    (tmp_path / 'elsewhere').mkdir()
    monkeypatch.chdir(tmp_path / 'elsewhere')
    browser, name = window.sample_tree, files[0].name

    def move_to(folder):
        class Menu(sample_widget.QMenu):
            def exec(self, position):
                next(a for a in self.actions() if a.text() == str(folder)).trigger()
        monkeypatch.setattr(sample_widget, 'QMenu', Menu)
        key = next(k for k in view.controller.experiment.samples['all_samples'] if Path(k).name == name)
        index = browser.model.find_index_iterative(2, key)
        browser.show_context_menu(browser.tree_view.visualRect(index).center())

    move_to(Path(samples_folder) / 'Day 1')
    assert (samples / 'Day 1' / name).exists() and not (samples / name).exists()
    move_to(Path(samples_folder))
    assert (samples / name).exists() and list((tmp_path / 'elsewhere').iterdir()) == []


def test_raw_experiment_still_opens_on_raw_data_with_every_tab(view, qtbot, monkeypatch, tmp_path):
    window = _new_experiment(view, qtbot, monkeypatch, tmp_path / 'raw', ACQUISITION)

    assert view.controller.experiment.experiment_type == 'raw'
    assert _current_tab(window) == 'Raw Data' and view.controller.current_mode == 'raw'
    assert all(window.tabs.isTabEnabled(i) for i in range(window.tabs.count()))
    assert all(window.tabs.isTabVisible(i) for i in range(window.tabs.count()))
    assert not window.help_spectral_process.isHidden() and not window.spectral_controls_editor.isHidden()


def _spectral_model_parts(window):
    return (window.help_spectral_process, window.spectral_controls_editor, window.profiles_viewer,
            window.similarity_viewer, window.hotspot_viewer, window.unmixing_viewer)


def test_spectral_process_of_an_unmixed_experiment_shows_only_the_fine_tuning(view, qtbot, monkeypatch, tmp_path):
    (tmp_path / 'exports').mkdir()
    files, _shown = _honeychrome_exports(tmp_path / 'exports')
    window = _new_experiment(view, qtbot, monkeypatch, tmp_path / 'unmixed', IMPORT_UNMIXED, files)
    controller = view.controller
    with qtbot.waitSignal(view.bus.statusMessage, timeout=10000,
                          check_params_cb=lambda message: 'Loaded sample' in message):
        view.bus.loadSampleRequested.emit(_sample(controller, 'plain_sample'))

    window.tabs.setCurrentIndex(_tab(window, 'Spectral Process'))
    assert controller.current_mode == 'process'
    assert controller.data_for_cytometry_plots is controller.data_for_cytometry_plots_process
    view.bus.cleaningActivated.emit(True)  # as the saved "Show AutoSpectral Cleaning" box does
    view.bus.spectralProcessRefreshed.emit()  # refreshes every heatmap, which shows itself
    parts = (*_spectral_model_parts(window), window.cleaning_section, window.compensation_editor, window.nxn_viewer)
    assert [part for part in parts if part.isVisible()] == [window.compensation_editor, window.nxn_viewer]


def test_nxn_plots_are_not_left_empty_by_a_refresh_from_another_tab(view, qtbot, monkeypatch, tmp_path):
    files, _shown = _honeychrome_exports(tmp_path)
    window = _new_experiment(view, qtbot, monkeypatch, tmp_path / 'unmixed', IMPORT_UNMIXED, files)
    controller = view.controller
    with qtbot.waitSignal(view.bus.statusMessage, timeout=10000,
                          check_params_cb=lambda message: 'Loaded sample' in message):
        view.bus.loadSampleRequested.emit(_sample(controller, 'plain_sample'))
    assert _current_tab(window) == 'Unmixed Data'

    controller.refresh_spectral_process()
    window.tabs.setCurrentIndex(_tab(window, 'Spectral Process'))
    tiles = [tile for row in window.nxn_viewer.heatmaps for tile in row if tile is not None]
    assert tiles and any(tile.any() for tile in tiles)


def test_new_experiment_dialog_offers_three_ways_to_start(qtbot):
    from honeychrome.view_components.new_file_dialog import NewExperimentDialog

    dialog = NewExperimentDialog()
    qtbot.addWidget(dialog)
    buttons = {b.text(): b for b in dialog.findChildren(QCommandLinkButton)}
    assert list(buttons) == [ACQUISITION, IMPORT_RAW, IMPORT_UNMIXED]
    assert 'single-stain controls' in buttons[IMPORT_RAW].description()
    assert 'fine-tune' in buttons[IMPORT_UNMIXED].description()


def test_acquisition_opens_the_main_window_without_the_import_dialog(view, qtbot, monkeypatch, tmp_path):
    _choose_in_new_experiment_dialog(monkeypatch, ACQUISITION)
    _choose_new_file(monkeypatch, tmp_path / 'new')
    shown = _answer_import_dialog(monkeypatch, _cancel)
    qtbot.mouseClick(view.splash.btn_new, Qt.MouseButton.LeftButton)

    assert not shown and view.main_window is not None
    assert view.controller.experiment.experiment_type == 'raw'


@pytest.mark.parametrize('choice, experiment_type', [(IMPORT_RAW, 'raw'), (IMPORT_UNMIXED, 'unmixed')])
def test_files_are_imported_before_the_main_window_opens(choice, experiment_type, view, qtbot, monkeypatch, tmp_path):
    files = _files_for(choice, tmp_path)
    windows = []
    _choose_in_new_experiment_dialog(monkeypatch, choice)
    _choose_new_file(monkeypatch, tmp_path / 'new')
    _answer_import_dialog(monkeypatch, lambda dialog: windows.append(view.main_window),
                          lambda dialog: _put_in_samples_folder(dialog, files), _submit(qtbot),
                          lambda dialog: windows.append(view.main_window))
    messages = []
    for signal in (view.bus.popupMessage, view.bus.warningMessage):
        signal.connect(messages.append)
    qtbot.mouseClick(view.splash.btn_new, Qt.MouseButton.LeftButton)

    assert windows == [None, None] and view.main_window is not None
    experiment = view.controller.experiment
    assert experiment.experiment_type == experiment_type
    assert sorted(Path(p).name for p in experiment.samples['all_samples']) == sorted(p.name for p in files)
    assert len(messages) == 1 and 'successfully configured' in messages[0]


@pytest.mark.parametrize('choice, acquisition', [(ACQUISITION, True), (IMPORT_RAW, False), (IMPORT_UNMIXED, False)])
def test_only_acquisition_shows_the_instrument_controls(choice, acquisition, view, qtbot, monkeypatch, tmp_path):
    files = [] if acquisition else _files_for(choice, tmp_path)
    window = _new_experiment(view, qtbot, monkeypatch, tmp_path / 'new', choice, files)

    actions = {a.text(): a for a in window.findChildren(QAction)}
    assert actions['Acquisition Panel'].isEnabled() == acquisition
    assert actions['Gains Panel'].isEnabled() == acquisition
    assert (window.oscilloscope_widget is not None) == acquisition


@pytest.mark.parametrize('choice, folders, button', [
    (IMPORT_RAW, ['"Raw"', '"Single stain controls"'], 'Open Raw Subfolder'),
    (IMPORT_UNMIXED, ['"Unmixed"'], 'Open Unmixed Subfolder'),
])
def test_import_dialog_names_the_folders_of_the_experiment(choice, folders, button, view, qtbot, monkeypatch,
                                                            tmp_path):
    _choose_in_new_experiment_dialog(monkeypatch, choice)
    _choose_new_file(monkeypatch, tmp_path / 'new')
    shown = _answer_import_dialog(monkeypatch, _cancel)
    qtbot.mouseClick(view.splash.btn_new, Qt.MouseButton.LeftButton)

    text = ' '.join(label.text() for label in shown[0].findChildren(QLabel))
    assert all(folder in text for folder in folders)
    if choice == IMPORT_UNMIXED:
        assert 'Raw' not in text and 'Single stain' not in text
    assert button in [b.text() for b in shown[0].findChildren(QPushButton)]


@pytest.mark.parametrize('choice', [IMPORT_RAW, IMPORT_UNMIXED])
def test_cancelling_the_import_discards_the_new_experiment(choice, view, qtbot, monkeypatch, tmp_path):
    from honeychrome import view as view_module

    recent = []
    monkeypatch.setattr(view_module, 'add_recent_file', recent.append)
    _choose_in_new_experiment_dialog(monkeypatch, choice)
    _choose_new_file(monkeypatch, tmp_path / 'new')
    _answer_import_dialog(monkeypatch, _cancel)
    qtbot.mouseClick(view.splash.btn_new, Qt.MouseButton.LeftButton)

    assert _tree(tmp_path) == [] and recent == []
    assert view.main_window is None and view.current_window is view.splash and view.splash.isVisible()


def test_cancelling_the_import_keeps_the_files_put_in_the_folder_and_says_so(view, qtbot, monkeypatch, tmp_path):
    from honeychrome import view as view_module

    files = _files_for(IMPORT_UNMIXED, tmp_path)
    shown = []
    monkeypatch.setattr(view_module.QMessageBox, 'information', lambda *args: shown.append(args[2]))
    _choose_in_new_experiment_dialog(monkeypatch, IMPORT_UNMIXED)
    _choose_new_file(monkeypatch, tmp_path / 'new')
    _answer_import_dialog(monkeypatch, lambda dialog: _put_in_samples_folder(dialog, files), _cancel)
    qtbot.mouseClick(view.splash.btn_new, Qt.MouseButton.LeftButton)

    assert _tree(tmp_path / 'new') == ['Unmixed'] + sorted(f'Unmixed/{p.name}' for p in files)
    assert not (tmp_path / 'new.kit').exists()
    assert len(shown) == 1 and str(tmp_path / 'new') in shown[0]


def test_cancelling_the_import_leaves_the_open_experiment_alone(view, qtbot, monkeypatch, tmp_path):
    window = _new_experiment(view, qtbot, monkeypatch, tmp_path / 'open', ACQUISITION)
    qtbot.waitUntil(lambda: not window._plugin_loader.isRunning())
    experiment, before = view.controller.experiment, _tree(tmp_path)
    _choose_in_new_experiment_dialog(monkeypatch, IMPORT_UNMIXED)
    _choose_new_file(monkeypatch, tmp_path / 'new')
    _answer_import_dialog(monkeypatch, _cancel)

    view.bus.newExpRequested.emit()
    assert view.main_window is window and window.isVisible()
    assert view.controller.experiment is experiment and experiment.experiment_type == 'raw'
    assert Path(experiment.experiment_path) == tmp_path / 'open.kit'
    assert _tree(tmp_path) == before


def test_a_refused_import_says_why_and_can_be_tried_again(view, qtbot, monkeypatch, tmp_path):
    files = _files_for(IMPORT_UNMIXED, tmp_path)
    warned = []
    monkeypatch.setattr(view, 'warning_message', lambda text, parent=None: warned.append((text, parent)))
    after_refusal = []
    _choose_in_new_experiment_dialog(monkeypatch, IMPORT_UNMIXED)
    _choose_new_file(monkeypatch, tmp_path / 'new')
    shown = _answer_import_dialog(
        monkeypatch, _submit(qtbot),  # no files yet
        lambda dialog: after_refusal.append((dialog.isVisible(), dialog.btn_submit.isEnabled(),
                                             dialog.btn_cancel.isEnabled(), view.main_window)),
        lambda dialog: _put_in_samples_folder(dialog, files), _submit(qtbot))
    with pytest.warns(UserWarning, match='No FCS files'):
        qtbot.mouseClick(view.splash.btn_new, Qt.MouseButton.LeftButton)

    assert after_refusal == [(True, True, True, None)]
    assert warned == [('No FCS files found in the experiment "Unmixed" folder.', shown[0])]
    assert view.main_window is not None and len(view.controller.experiment.samples['all_samples']) == len(files)


def test_escape_does_not_discard_an_experiment_while_its_files_are_imported(view, qtbot, monkeypatch, tmp_path):
    files = _files_for(IMPORT_UNMIXED, tmp_path)
    still_open = []

    def submit_then_escape(dialog):
        dialog.btn_submit.click()
        qtbot.keyClick(dialog, Qt.Key.Key_Escape)
        still_open.append(dialog.isVisible())
        qtbot.waitUntil(lambda: not dialog.isVisible(), timeout=20000)

    _choose_in_new_experiment_dialog(monkeypatch, IMPORT_UNMIXED)
    _choose_new_file(monkeypatch, tmp_path / 'new')
    _answer_import_dialog(monkeypatch, lambda dialog: _put_in_samples_folder(dialog, files), submit_then_escape)
    qtbot.mouseClick(view.splash.btn_new, Qt.MouseButton.LeftButton)

    assert still_open == [True]
    assert view.main_window is not None and (tmp_path / 'new.kit').exists()


def test_cancelling_the_new_experiment_dialog_creates_nothing(view, qtbot, monkeypatch, tmp_path):
    assert _new_experiment(view, qtbot, monkeypatch, tmp_path / 'new', None) is None
    assert not list(tmp_path.iterdir())
    assert view.current_window is view.splash


@pytest.mark.parametrize('typed', ['taken.kit', 'taken'])
def test_an_existing_experiment_name_is_refused_and_asked_again(typed, view, qtbot, monkeypatch, tmp_path):
    from honeychrome import view as view_module

    existing = tmp_path / 'taken.kit'
    existing.write_text('{"kept": true}', encoding='utf-8')
    shown = []
    monkeypatch.setattr(view_module.QMessageBox, 'warning', lambda *args: shown.append(args[2]))
    _choose_in_new_experiment_dialog(monkeypatch, IMPORT_RAW)
    _choose_new_file(monkeypatch, tmp_path / typed, tmp_path / 'fresh')
    files = _files_for(IMPORT_RAW, tmp_path)
    _answer_import_dialog(monkeypatch, lambda dialog: _put_in_samples_folder(dialog, files), _submit(qtbot))

    qtbot.mouseClick(view.splash.btn_new, Qt.MouseButton.LeftButton)
    assert len(shown) == 1 and 'already exists' in shown[0]
    assert existing.read_text(encoding='utf-8') == '{"kept": true}'
    assert Path(view.controller.experiment.experiment_path) == tmp_path / 'fresh.kit'


def test_an_existing_name_then_cancel_creates_nothing(view, qtbot, monkeypatch, tmp_path):
    from honeychrome import view as view_module

    (tmp_path / 'taken.kit').write_text('{}', encoding='utf-8')
    monkeypatch.setattr(view_module.QMessageBox, 'warning', lambda *args: None)
    _choose_in_new_experiment_dialog(monkeypatch, IMPORT_RAW)
    _choose_new_file(monkeypatch, tmp_path / 'taken.kit')

    qtbot.mouseClick(view.splash.btn_new, Qt.MouseButton.LeftButton)
    assert view.main_window is None and view.current_window is view.splash
    assert sorted(p.name for p in tmp_path.iterdir()) == ['taken.kit']


@pytest.mark.parametrize('name, problem', [
    ('fine', None), ('taken', 'already exists'), ('taken.kit', 'already exists'), ('bad|name', 'invalid characters'),
])
def test_new_experiment_names_are_checked_with_the_kit_suffix(name, problem, tmp_path):
    from honeychrome.view_components.new_file_dialog import new_experiment_file_problem

    (tmp_path / 'taken.kit').write_text('{}', encoding='utf-8')
    found = new_experiment_file_problem(tmp_path / name)
    assert (found is None) if problem is None else (problem in found)


def test_file_menu_new_experiment_offers_the_same_choices(view, qtbot, monkeypatch, tmp_path):
    _new_experiment(view, qtbot, monkeypatch, tmp_path / 'raw', ACQUISITION)
    qtbot.waitUntil(lambda: not view.main_window._plugin_loader.isRunning())
    _choose_in_new_experiment_dialog(monkeypatch, IMPORT_UNMIXED)
    _choose_new_file(monkeypatch, tmp_path / 'unmixed')
    files = _files_for(IMPORT_UNMIXED, tmp_path)
    _answer_import_dialog(monkeypatch, lambda dialog: _put_in_samples_folder(dialog, files), _submit(qtbot))

    actions = {a.text(): a for a in view.main_window.findChildren(QAction)}
    assert 'New Experiment (unmixed FCS files)' not in actions
    actions['New Experiment (default template)'].trigger()
    assert view.controller.experiment.experiment_type == 'unmixed'
    assert _current_tab(view.main_window) == 'Unmixed Data'


def test_splash_screen_starts_every_new_experiment_from_one_button(view):
    texts = [b.text() for b in view.splash.findChildren(QPushButton)]
    assert 'New Experiment' in texts and 'New Experiment from Unmixed FCS Files' not in texts


def test_unmixed_experiment_shows_its_data_once_the_files_are_imported(view, qtbot, monkeypatch, tmp_path):
    (tmp_path / 'exports').mkdir()
    files, shown = _honeychrome_exports(tmp_path / 'exports')
    window = _new_experiment(view, qtbot, monkeypatch, tmp_path / 'unmixed', IMPORT_UNMIXED, files)
    controller = view.controller
    assert controller.experiment.process['unmixing_matrix'] is not None
    assert _current_tab(window) == 'Unmixed Data'
    assert window.tip_unmixed.isHidden() and not window.cytometry_grid_unmixed.isHidden()
    kit = Path(controller.experiment.experiment_path)
    qtbot.waitUntil(lambda: json.loads(kit.read_text(encoding='utf-8'))['process']['unmixing_matrix'] is not None,
                    timeout=10000)

    sample = _sample(controller, 'plain_sample')
    with qtbot.waitSignal(view.bus.statusMessage, timeout=10000,
                          check_params_cb=lambda message: 'Loaded sample' in message):
        view.bus.loadSampleRequested.emit(sample)
    pnn = controller.experiment.settings['unmixed']['event_channels_pnn']
    np.testing.assert_allclose(controller.unmixed_event_data[:, pnn.index('F1')], shown['plain_sample']['F1'],
                               rtol=1e-5, atol=1e-2)


def test_plots_of_an_unmixed_experiment_are_not_left_hidden(view, qtbot, monkeypatch, tmp_path):
    (tmp_path / 'exports').mkdir()
    files, _shown = _honeychrome_exports(tmp_path / 'exports')
    window = _new_experiment(view, qtbot, monkeypatch, tmp_path / 'unmixed', IMPORT_UNMIXED, files)
    controller = view.controller
    qtbot.wait(600)  # the user looks at Unmixed Data while the grids lay out their plots (300 ms debounce)

    raw_plots = window.cytometry_grid_raw.plot_widgets
    assert raw_plots
    # a hidden plot stays hidden when its tab is shown, unless a resize happens to lay the grid out again
    assert not any(plot.isHidden() for plot in raw_plots)


# --- Experiment Settings -----------------------------------------------------------------

def _experiment_settings(controller, qtbot):
    from honeychrome.view_components.configuration_dialogs import ExperimentSettings

    dialog = ExperimentSettings(controller.experiment, None)
    qtbot.addWidget(dialog)
    return dialog


def _folder_rows(dialog):
    """Label and enabled state of each folder row, as the user sees them."""
    form = dialog.findChild(QFormLayout)
    fields = (dialog.raw_samples_subdirectory_lineedit, dialog.single_stain_controls_subdirectory_lineedit,
              dialog.unmixed_samples_subdirectory_lineedit)
    return [(form.labelForField(field).text(), field.isEnabled()) for field in fields]


def test_experiment_settings_of_a_raw_experiment_name_the_export_folder(tmp_path, qtbot):
    controller = Controller()
    controller.new_experiment(tmp_path / 'raw')

    assert _folder_rows(_experiment_settings(controller, qtbot)) == [
        ('Raw Samples Folder', True), ('Single Stain Controls Folder:', True), ('FCS Export Folder:', True)]


def test_experiment_settings_of_an_unmixed_experiment_do_not_mention_raw_data(tmp_path, qtbot):
    dialog = _experiment_settings(_new_unmixed_experiment(tmp_path), qtbot)

    assert _folder_rows(dialog) == [
        ('Unmixed Samples Folder:', True), ('Single Stain Controls Folder:', False), ('FCS Export Folder:', True)]
    assert 'Raw' not in dialog.findChild(QFormLayout).labelForField(dialog.magnitude_ceiling_combo).text()


@pytest.mark.parametrize('experiment_type, samples, controls', [
    ('raw', 'Raw', 'Raw/Single stain controls'),
    ('unmixed', 'Unmixed', 'Unmixed/Single stain controls'),
])
def test_restore_defaults_gives_the_folders_of_the_experiment_type(experiment_type, samples, controls, tmp_path, qtbot):
    controller = Controller()
    controller.new_experiment(tmp_path / experiment_type, experiment_type=experiment_type)
    dialog = _experiment_settings(controller, qtbot)
    dialog.raw_samples_subdirectory_lineedit.setText('Elsewhere')
    dialog.single_stain_controls_subdirectory_lineedit.setText('Elsewhere/Controls')
    dialog.unmixed_samples_subdirectory_lineedit.setText('Exports')

    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.RestoreDefaults).click()
    dialog.handle_accept()
    raw = controller.experiment.settings['raw']
    assert (raw['raw_samples_subdirectory'], raw['single_stain_controls_subdirectory'], _export_folder(controller)) == (
        samples, controls, 'Export/Unmixed')


@pytest.mark.parametrize('experiment_type, export_folder', [
    ('unmixed', 'Unmixed'),
    ('unmixed', 'Unmixed/Exports'),
    ('raw', 'Raw/Single stain controls/Exports'),
])
def test_export_folder_inside_a_samples_folder_is_refused(experiment_type, export_folder, tmp_path, qtbot, monkeypatch):
    from honeychrome.view_components import configuration_dialogs

    shown = []

    class MessageBox:
        @staticmethod
        def warning(parent, title, text):
            shown.append(text)

    monkeypatch.setattr(configuration_dialogs, 'QMessageBox', MessageBox)
    controller = Controller()
    controller.new_experiment(tmp_path / experiment_type, experiment_type=experiment_type)
    dialog = _experiment_settings(controller, qtbot)

    dialog.unmixed_samples_subdirectory_lineedit.setText(export_folder)
    dialog.handle_accept()
    assert _export_folder(controller) == 'Export/Unmixed'
    assert len(shown) == 1 and 'export' in shown[0].lower()
    assert dialog.result() != QDialog.DialogCode.Accepted


def test_experiment_settings_of_a_1_0_0_experiment_are_accepted_unchanged(tmp_path, qtbot):
    controller = Controller()
    controller.load_experiment(_copy(OLD_KITS, '1.0.0', tmp_path))
    before = json.loads(json.dumps(controller.experiment.settings, default=str))
    dialog = _experiment_settings(controller, qtbot)

    dialog.handle_accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert json.loads(json.dumps(controller.experiment.settings, default=str)) == before
