"""
What a user sees in an experiment (settings, gates, statistics, unmixed events) as
plain values that can be stored as JSON and compared.

Shared by test_raw_regression.py and test_kit_compatibility.py. It uses only what
every Honeychrome release since 1.0.0 provides, because the old .kit files of
test_kit_compatibility.py are made by running the release that saved them.
"""

import math
import time

import numpy as np
import shiboken6
from PySide6.QtCore import QCoreApplication

import honeychrome.controller as controller_module
import honeychrome.settings as hc_settings

RTOL = ATOL = 1e-9
STATISTICS = ('n_events_gate', 'p_gate_parent', 'intensity', 'rCV')
CONTROLLER_THREADS = ('_envelope_thread', '_method_thread')


def use_shipped_configuration(set_attribute=setattr):
    """Ignore the user's App Configuration and leave their recent files alone.

    The histogram resolution decides how gates are rasterised, so a user's App
    Configuration would change counts. *set_attribute* is setattr, or
    monkeypatch.setattr in a test so that the change is undone afterwards.
    """
    shipped = {'hist_bins_retrieved': hc_settings.hist_bins, 'max_display_events': None,
               'auto_clean_controls_retrieved': hc_settings.auto_clean_controls}
    for name, value in shipped.items():
        set_attribute(hc_settings, name, value)
    set_attribute(controller_module, 'add_recent_file', lambda path: None)


def keep_controllers(set_attribute):
    """Keep every Controller made from now on, for wait_until_idle.

    With a QApplication, as in a full test run, a controller builds AF envelopes and
    runs some unmixing methods in its own QThreads, and Qt aborts the process when a
    QThread is deleted while it runs. A test must not drop a controller before then.
    """
    controllers = []
    init = controller_module.Controller.__init__

    def keep(self, *args, **kwargs):
        init(self, *args, **kwargs)
        controllers.append(self)

    set_attribute(controller_module.Controller, '__init__', keep)
    return controllers


def wait_until_idle(controllers, timeout=120):
    """Let the QThreads of *controllers* finish, delivering their queued signals."""
    app = QCoreApplication.instance()
    if app is None:
        return
    deadline = time.monotonic() + timeout
    seen = []   # held until each has ended: finished is emitted while the thread still runs
    for controller in controllers:
        while True:
            app.processEvents()
            running = [t for t in (getattr(controller, name, None) for name in CONTROLLER_THREADS) if t is not None]
            seen += [t for t in running if not any(t is s for s in seen)]
            if not running:
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f'controller threads still running after {timeout} s')
            for thread in running:
                thread.wait(50)
    for thread in seen:
        if shiboken6.isValid(thread):
            thread.wait()
    controllers.clear()


def plain(value):
    """*value* as it reads back from JSON: lists, NaN as text, sample paths with '/' on every system."""
    if isinstance(value, dict):
        return {str(k).replace('\\', '/'): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, str):
        return value.replace('\\', '/')
    return value


def events_summary(events):
    """An event array as per-channel sums, minima and maxima, and eight rows spread through it."""
    a = np.asarray(events, dtype=np.float64)
    rows = np.linspace(0, len(a) - 1, 8).astype(int)
    return {'shape': list(a.shape), 'sum': a.sum(axis=0), 'min': a.min(axis=0), 'max': a.max(axis=0),
            'rows': a[rows]}


def gate_statistics(controller):
    """The statistics of every gate in the current mode's plots."""
    return {gate: {k: stats[k] for k in STATISTICS if k in stats}
            for gate, stats in controller.data_for_cytometry_plots['statistics'].items()}


def set_up_unmixing(controller, labels, spectra, spillover, af_profile=None):
    """A spectral model, fine-tuning, an optional AF profile and two unmixed gates, as a user would leave them.

    *labels* are three fluorophore names with *spectra* over the raw fluorescence
    channels; *af_profile* is (sample key, profile name, AF spectra) or None.
    """
    raw = controller.experiment.settings['raw']
    fl_pnn = [raw['event_channels_pnn'][i] for i in controller.filtered_raw_fluorescence_channel_ids]
    spectra = np.asarray(spectra)
    process = controller.experiment.process
    process['spectral_model'] = [
        {'label': label, 'antigen': f'CD{i + 1}', 'gate_channel': fl_pnn[int(np.argmax(spectra[i]))],
         'control_type': 'Single Stained Spectral Control', 'particle_type': 'Cells'}
        for i, label in enumerate(labels)]
    process['profiles'] = {label: spectra[i].tolist() for i, label in enumerate(labels)}
    controller.refresh_spectral_process()

    process['spillover'] = np.asarray(spillover).tolist()
    controller.reapply_fine_tuning()

    if af_profile is not None:
        sample, name, af_spectra = af_profile
        process['af_profiles'] = {name: {'spectra': np.asarray(af_spectra).tolist()}}
        controller.experiment.samples['sample_af_profiles'] = {sample: [name]}
        controller.cache_all_af_profiles()
        controller.on_af_profiles_changed()

    first, second, third = labels
    controller.set_mode('Unmixed Data')
    controller.create_or_update_gate(f'{first}+', 'range', ('root', 'Cells'), {'x1': 0.5, 'x2': 1.0}, first)
    controller.create_or_update_gate(f'{second}+ {third}+', 'rectangle', ('root', 'Cells'),
                                     {'pos': (0.5, 0.5), 'size': (0.5, 0.5)}, second, third)
    controller.experiment.cytometry['plots'] += [
        {'type': 'hist1d', 'channel_x': first, 'source_gate': 'Cells', 'child_gates': [f'{first}+']},
        {'type': 'hist2d', 'channel_x': second, 'channel_y': third, 'source_gate': 'Cells',
         'child_gates': [f'{second}+ {third}+']},
    ]
    controller.save_experiment()


def differences(expected, actual, path=''):
    """Where *actual* differs from *expected*: counts, names and settings exactly, other numbers to RTOL."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = [f'{path}/{k}: missing' for k in expected if k not in actual]
        out += [f'{path}/{k}: not expected' for k in actual if k not in expected]
        for k in expected.keys() & actual.keys():
            out += differences(expected[k], actual[k], f'{path}/{k}')
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f'{path}: {len(actual)} items, expected {len(expected)}']
        return [d for i, (e, a) in enumerate(zip(expected, actual)) for d in differences(e, a, f'{path}/{i}')]
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (expected, actual))
    if numbers and (isinstance(expected, float) or isinstance(actual, float)):
        same = math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL)
    else:
        same = type(expected) is type(actual) and expected == actual
    return [] if same else [f'{path}: {actual!r}, expected {expected!r}']
