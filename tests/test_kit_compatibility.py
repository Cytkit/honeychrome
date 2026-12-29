"""
Old .kit files open in the current Honeychrome with the results of the release that saved them.

test_data/old_kits holds one experiment per release from 1.0.0, the first
release, saved by that release: honeychrome_<version>.kit, and
honeychrome_<version>_results.json with the results that release showed after
opening it again (version 1.0.0 is written 1_0_0, as a dot would start the file
extension). All of them use the two raw FCS files in test_data/old_kits/Raw.
Each experiment was set up as test_raw_regression's synthetic case: imported
samples, a three-colour spectral model, a fine-tuning matrix, two unmixed gates
and an AF profile on one sample. Sample keys use '/', as a release saves them on
macOS or Linux, so that the files open on every system.

To add a release, check it out next to this repository and run its code on
this file (inputs.json and Raw are made once, by the current code):

    git worktree add <release dir> v<version>
    python tests/test_kit_compatibility.py inputs
    $env:PYTHONPATH='<release dir>/src'; python tests/test_kit_compatibility.py make <version> <work dir>

then copy the .kit and its results from <work dir> into test_data/old_kits.
"""

import json
import re
import shutil
import sys
from pathlib import Path

import pytest
from packaging.version import Version

import honeychrome
from honeychrome.controller import Controller
from honeychrome.controller_components.import_fcs_controller import ImportFCSController
from honeychrome.experiment_model import _UPGRADES, ExperimentModel

import experiment_results as results

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')

OLD_KITS = Path(__file__).with_name('test_data') / 'old_kits'
VERSIONS = sorted(p.stem.removeprefix('honeychrome_').replace('_', '.') for p in OLD_KITS.glob('honeychrome_*.kit'))


@pytest.fixture(autouse=True)
def _shipped_configuration(monkeypatch):
    results.use_shipped_configuration(monkeypatch.setattr)
    controllers = results.keep_controllers(monkeypatch.setattr)
    yield
    results.wait_until_idle(controllers)


def _by_channel(names, columns):
    return {name: [row[i] for row in columns] for i, name in enumerate(names)}


def _unmixed_events(names, events):
    """Each unmixed channel's sum, minimum, maximum and eight values spread through the sample."""
    summary = results.events_summary(events)
    return {name: {k: summary[k][i] for k in ('sum', 'min', 'max')} | {'rows': [r[i] for r in summary['rows']]}
            for i, name in enumerate(names)} | {'n_events': summary['shape'][0]}


def _results(kit):
    """What a user sees after opening *kit*: gates, unmixing, and each sample's statistics and unmixed events."""
    controller = Controller()
    controller.load_experiment(kit)
    experiment = controller.experiment
    unmixed_pnn = experiment.settings['unmixed']['event_channels_pnn']
    raw_pnn = experiment.settings['raw'].get('whitelisted_pnn') or experiment.settings['raw']['event_channels_pnn']
    out = {
        'raw_gates': sorted([name, list(path)] for name, path in controller.raw_gating.get_gate_ids()),
        'unmixed_gates': sorted([name, list(path)] for name, path in controller.unmixed_gating.get_gate_ids()),
        'spectral_model': [[m['label'], m.get('antigen')] for m in experiment.process['spectral_model']],
        'unmixing_matrix': experiment.process['unmixing_matrix'],
        'spillover': experiment.process['spillover'],
        'transfer_matrix': _by_channel(unmixed_pnn, results.plain(controller.transfer_matrix)) | {'raw': raw_pnn},
        'samples': {},
    }
    for sample in sorted(experiment.samples['all_samples'], key=results.plain):
        controller.set_mode('Raw Data')
        controller.load_sample(sample)
        raw_statistics = results.gate_statistics(controller)
        controller.set_mode('Unmixed Data')
        out['samples'][sample] = {
            'raw_statistics': raw_statistics,
            'unmixed_statistics': results.gate_statistics(controller),
            'unmixed_events': _unmixed_events(unmixed_pnn, controller.unmixed_event_data),
            'af': None if controller.af_sidecar_data is None else results.events_summary(controller.af_sidecar_data),
        }
    return json.loads(json.dumps(results.plain(out)))


def _name(version):
    return f"honeychrome_{version.replace('.', '_')}"


def _copy(kits, version, folder):
    """A copy of a release's .kit with its samples, in *folder*."""
    kit = Path(folder) / f'{_name(version)}.kit'
    shutil.copy2(Path(kits) / kit.name, kit)
    shutil.copytree(OLD_KITS / 'Raw', kit.with_suffix('') / 'Raw')
    return kit


def _expected(version):
    return json.loads((OLD_KITS / f'{_name(version)}_results.json').read_text(encoding='utf-8'))


def test_the_kit_format_is_not_newer_than_this_version():
    newest_format = max(Version(introduced_in) for introduced_in, _upgrade in _UPGRADES)
    assert newest_format <= Version(honeychrome.__version__)


@pytest.mark.parametrize('name, pattern', [
    ('pyproject.toml', r'^version = "([\d.]+)"'),
    ('honeychrome.iss', r'^#define MyAppVersion "([\d.]+)"'),
    ('AppxManifest.xml', r'^\s+Version="([\d.]+)\.0"'),
    ('create_dmg_mac.sh', r'^VERSION="([\d.]+)"'),
    ('Makefile', r'^VERSION = ([\d.]+)'),
    ('install_linux.sh', r'^Version=([\d.]+)'),
])
def test_every_package_has_this_version(name, pattern):
    text = (Path(__file__).parents[1] / name).read_text(encoding='utf-8')
    assert re.findall(pattern, text, flags=re.MULTILINE) == [honeychrome.__version__]


def test_there_are_old_kits():
    assert '1.0.0' in VERSIONS


@pytest.mark.parametrize('version', VERSIONS)
def test_old_kit_gives_the_results_of_the_release_that_saved_it(version, tmp_path):
    differences = results.differences(_expected(version), _results(_copy(OLD_KITS, version, tmp_path)))
    assert not differences, (f'{version}: {len(differences)} result(s) differ from the release:\n'
                             + '\n'.join(sorted(differences)[:40]))


@pytest.mark.parametrize('version', VERSIONS)
def test_old_kit_keeps_its_results_when_saved_again(version, tmp_path):
    kit = _copy(OLD_KITS, version, tmp_path)
    before = _results(kit)
    controller = Controller()
    controller.load_experiment(kit)
    controller.save_experiment()

    differences = results.differences(before, _results(kit))
    assert not differences, (f'{version}: {len(differences)} result(s) changed by saving:\n'
                             + '\n'.join(sorted(differences)[:40]))


def _saved(kit):
    return json.loads(Path(kit).read_text(encoding='utf-8'))


def _write(kit, data):
    Path(kit).write_text(json.dumps(data), encoding='utf-8')


@pytest.mark.parametrize('version', VERSIONS)
def test_old_kit_is_saved_again_as_a_raw_experiment_of_this_version(version, tmp_path):
    kit = _copy(OLD_KITS, version, tmp_path)
    assert 'version' not in _saved(kit) and 'experiment_type' not in _saved(kit)['settings']
    controller = Controller()
    controller.load_experiment(kit)
    assert controller.experiment.experiment_type == 'raw'
    controller.save_experiment()

    saved = _saved(kit)
    assert saved['version'] == honeychrome.__version__
    assert saved['settings']['experiment_type'] == 'raw'


def test_new_experiment_is_saved_as_a_raw_experiment_of_this_version(tmp_path):
    Controller().new_experiment(tmp_path / 'new')

    saved = _saved(tmp_path / 'new.kit')
    assert saved['version'] == honeychrome.__version__
    assert saved['settings']['experiment_type'] == 'raw'


def test_kit_saved_again_by_an_older_release_keeps_its_experiment_type(tmp_path):
    """An older release drops 'version' when it saves, so the upgrade runs again on a file that has a type."""
    kit = _copy(OLD_KITS, '1.0.0', tmp_path)
    data = _saved(kit)
    data['settings']['experiment_type'] = 'unmixed'
    _write(kit, data)

    model = ExperimentModel()
    model.load(kit)
    assert model.experiment_type == 'unmixed'


def test_kit_from_a_newer_version_opens_with_a_warning(tmp_path):
    kit = _copy(OLD_KITS, '1.0.0', tmp_path)
    data = _saved(kit)
    data['version'] = '99.0.0'
    _write(kit, data)
    controller = Controller()
    warnings = controller.warning_collector = []

    controller.load_experiment(kit)
    assert any('99.0.0' in w and honeychrome.__version__ in w for w in warnings)


@pytest.mark.parametrize('saved_by', ['this version', 'an older release'])
def test_kit_from_this_or_an_older_version_opens_without_a_version_warning(saved_by, tmp_path):
    kit = _copy(OLD_KITS, '1.0.0', tmp_path)
    if saved_by == 'this version':
        data = _saved(kit)
        data['version'] = honeychrome.__version__
        _write(kit, data)
    controller = Controller()
    warnings = controller.warning_collector = []

    controller.load_experiment(kit)
    assert not [w for w in warnings if 'saved with Honeychrome' in w]


def _forward_slashes(value):
    if isinstance(value, dict):
        return {_forward_slashes(k): _forward_slashes(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_forward_slashes(v) for v in value]
    return value.replace('\\', '/') if isinstance(value, str) else value


@pytest.mark.parametrize('latest, offered', [
    ('v1.0.0', False), ('v1.1.0', False), ('v1.1.1', True), ('v1.10.0', True), ('nightly', False)])
def test_only_a_newer_release_is_offered_as_an_update(monkeypatch, latest, offered):
    from honeychrome.view_components import splash_dialog

    class Response:
        def json(self):
            return {'tag_name': latest}
    monkeypatch.setattr(splash_dialog, '__version__', '1.1.0')
    monkeypatch.setattr(splash_dialog.requests, 'get', lambda url, timeout: Response())
    message = splash_dialog.check_for_updates()
    assert (message is not None) == offered
    if offered:
        assert latest in message


def _make_inputs():
    """The raw FCS files and spectra every release's experiment is made from (current code)."""
    import af_synthetic as syn
    for key, seed in ((syn.PLAIN_SAMPLE, 2), (syn.AF_SAMPLE, 1)):
        syn.write_raw_fcs(OLD_KITS / key, syn.raw_events(1000, seed=seed))
    inputs = {'labels': syn.FLUOR_LABELS, 'spectra': syn.fluor_spectra().tolist(),
              'af_sample': syn.AF_SAMPLE, 'af_spectra': syn.af_spectra().tolist(),
              'spillover': [[1.0, 0.05, 0.0], [0.0, 1.0, 0.05], [0.0, 0.0, 1.0]]}
    (OLD_KITS / 'inputs.json').write_text(json.dumps(inputs, indent=1) + '\n', encoding='utf-8')


def _make_old_kit(version, work):
    """Save an experiment with the release under PYTHONPATH, then record what it shows when opened again."""
    import honeychrome
    assert honeychrome.__version__ == version, f'PYTHONPATH gives Honeychrome {honeychrome.__version__}'
    results.use_shipped_configuration()
    inputs = json.loads((OLD_KITS / 'inputs.json').read_text(encoding='utf-8'))
    work = Path(work)

    (work / 'made').mkdir(parents=True)
    controller = Controller()
    controller.new_experiment(work / 'made' / _name(version))
    shutil.copytree(OLD_KITS / 'Raw', controller.experiment_dir / 'Raw', dirs_exist_ok=True)
    ImportFCSController(controller.experiment).reconfigure_experiment_from_fcs_files()
    made = Path(controller.experiment.experiment_path)
    controller.load_experiment(made)
    af_sample = next(k for k in controller.experiment.samples['all_samples']
                     if results.plain(k) == inputs['af_sample'])
    results.set_up_unmixing(controller, inputs['labels'], inputs['spectra'], inputs['spillover'],
                            (af_sample, 'AF profile', inputs['af_spectra']))

    kit = work / made.name
    kit.write_text(json.dumps(_forward_slashes(json.loads(made.read_text(encoding='utf-8'))), indent=2),
                   encoding='utf-8')
    check = work / 'check'
    check.mkdir()
    found = _results(_copy(work, version, check))
    (work / f'{_name(version)}_results.json').write_text(json.dumps(found, indent=1, sort_keys=True) + '\n',
                                                         encoding='utf-8')


if __name__ == '__main__':
    if sys.argv[1] == 'inputs':
        _make_inputs()
    else:
        _make_old_kit(*sys.argv[2:4])
