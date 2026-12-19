"""
Experiments made from already-unmixed FCS files (option A0), tested the way a user works:
create an experiment, put FCS files in its folder, import them, open samples, gate and export.

The scenarios use files a user would really have: unmixed FCS files exported by a raw
Honeychrome experiment, and files laid out as other software exports them.
"""

from pathlib import Path

import numpy as np
import pytest

from honeychrome.controller import Controller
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
