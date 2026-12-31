"""Synthetic acquisitions, and an experiment made from them, for the time QC tests."""

import numpy as np
from flowio import create_fcs
from flowkit import Dimension, GatingStrategy, gates

from honeychrome.controller import Controller
from honeychrome.controller_components.functions import assign_default_transforms
from honeychrome.controller_components.gml_functions_mod_from_flowkit import to_gml

RAW_PNN = ['Time', 'FSC-A', 'SSC-A', 'B1-A', 'B2-A', 'R1-A']
FL_IDS = [3, 4, 5]
DYES = {'FITC': [1.0, 0.2, 0.02], 'PE': [0.2, 1.0, 0.05], 'APC': [0.02, 0.05, 1.0]}
DISTURBED = 'Raw/clog.fcs'
STEADY = 'Raw/steady.fcs'
LATE_START = 'Raw/start.fcs'
CONTROL = 'Raw/Single stain controls/FITC.fcs'
TICK = 0.0001


def acquisition(n=30000, seed=0, rate=5000.0, clog=None, start=0.0, tick=TICK, distinct=True, jumps=0):
    """Events in RAW_PNN order. *clog*: (first, last) fraction of the events
    during which the flow is six times slower and SSC and B1 are brighter.
    *start*: fraction at the start that is slow and dim.
    *jumps*: number of evenly spaced stretches, together 45 % of the events,
    in which B2 is brighter while the flow stays the same.
    *distinct*: no two events share a clock tick."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / rate, n)
    signal = rng.lognormal(8, 0.6, (n, 5))
    signal[rng.random(n) < 0.45, 2] *= 12
    if clog:
        a, b = (int(f * n) for f in clog)
        gaps[a:b] *= 6
        signal[a:b, 1:3] *= 2.5
    if start:
        a = int(start * n)
        gaps[:a] *= 5
        signal[:a, 0] *= 0.4
    if jumps:
        signal[np.arange(n) * jumps / n % 1 >= 0.55, 3] *= 2
    ticks = np.round(np.cumsum(gaps) / tick)
    if distinct:
        ticks = np.maximum.accumulate(ticks - np.arange(n)) + np.arange(n)
    time = ticks * tick
    return np.column_stack([time, np.minimum(signal, 250000)])


SAMPLES = {
    DISTURBED: dict(seed=1, clog=(0.40, 0.44)),
    STEADY: dict(seed=2),
    LATE_START: dict(seed=3, start=0.05),
    CONTROL: dict(seed=4, clog=(0.6, 0.63)),
}


def write_sample(path, events, order=0):
    """*events* as an Aurora-like FCS file, acquired *order* minutes into the run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = events.copy()
    stored[:, 0] = np.round(stored[:, 0] / TICK)
    with open(path, 'wb') as stream:
        create_fcs(stream, stored.ravel().tolist(), RAW_PNN, metadata_dict={
            'timestep': str(TICK), 'date': '01-Aug-2025', 'btim': f'14:{order:02d}:00.10', 'vol': '      100.5',
            'wellid': f'{chr(65 + order % 8)}{1 + order // 8}', 'platename': 'Plate 1', 'platerows': ' 8',
            'platecols': '12'})


def make_experiment(folder, samples=None, unmixed=True):
    """A saved experiment in *folder* with *samples* ({key: acquisition
    arguments}), a Cells gate with a Bright gate below it, and a spectral model."""
    controller = Controller()
    controller.new_experiment(folder / 'time_qc')
    for order, (key, arguments) in enumerate((samples or SAMPLES).items()):
        write_sample(controller.experiment_dir / key, acquisition(**arguments), order)
    experiment = controller.experiment
    raw = experiment.settings['raw']
    raw.update({
        'event_channels_pnn': RAW_PNN, 'fluorescence_channel_ids': FL_IDS, 'scatter_channel_ids': [1, 2],
        'time_channel_id': 0, 'magnitude_ceiling': 262144.0, 'width_ceiling': 262144.0,
        'area_channels': [c[:-2] for c in RAW_PNN[1:]], 'height_channels': [], 'width_channels': [],
        'scatter_channels': ['FSC-A', 'SSC-A'], 'fluorescence_channels': [RAW_PNN[i] for i in FL_IDS],
    })
    raw['single_stain_controls_subdirectory'] = 'Raw/Single stain controls'
    raw['raw_samples_subdirectory'] = 'Raw'
    experiment.scan_sample_tree()
    experiment.process['fluorescence_channel_filter'] = 'area_only'
    experiment.cytometry['raw_transforms'] = assign_default_transforms(raw)
    gating = GatingStrategy()

    def add(name, channel, low, high, path):
        gating.add_gate(gates.RectangleGate(name, dimensions=[
            Dimension(channel, range_min=low, range_max=high, transformation_ref=channel)]), gate_path=path)
    add('Cells', 'FSC-A', 0.0, 0.9, ('root',))
    add('Singlets', 'SSC-A', 0.0, 0.9, ('root', 'Cells'))
    experiment.cytometry['raw_gating'] = to_gml(gating)
    experiment.cytometry['raw_plots'] = [
        {'type': 'hist1d', 'channel_x': 'Time', 'source_gate': 'root', 'child_gates': []},
        {'type': 'hist1d', 'channel_x': 'FSC-A', 'source_gate': 'root', 'child_gates': ['Cells']},
        {'type': 'hist1d', 'channel_x': 'SSC-A', 'source_gate': 'Cells', 'child_gates': ['Singlets']},
    ]
    controller.initialise_ephemeral_data()
    if unmixed:
        add_spectral_model(controller)
    controller.save_experiment()
    return controller


def add_spectral_model(controller):
    process = controller.experiment.process
    for label, profile in DYES.items():
        process['spectral_model'].append({
            'label': label, 'control_type': 'Channel Assignment', 'particle_type': '', 'sample_name': '',
            'sample_path': '', 'gate_label': '', 'gate_channel': RAW_PNN[FL_IDS[int(np.argmax(profile))]]})
        process['profiles'][label] = profile
    controller.refresh_spectral_process()
