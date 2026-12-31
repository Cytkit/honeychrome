"""
time_qc.py
----------
Time QC: finds the parts of an acquisition where the flow or the signal was
disturbed (a clog, a bubble, a surge) and sets each sample's Time gate to
leave them out.

What it does, in plain terms. The sample is cut into short, consecutive time
slices. In a steady acquisition every slice is a random draw from the same
tube, so every slice should look alike: the same share of dim and bright
events in every detector, and the same number of events per second. Slices
that differ from the rest by far more than the usual slice-to-slice wobble
are left out.

The method in detail:

1. Events are split, in acquisition order, into slices of
   max(min_events_per_bin, ceil(n / max_bins)) events; the remainder joins
   the last slice. A sample with fewer than min_bins slices is left alone.
2. Signal. For each scatter and fluorescence channel, the fraction of the
   slice's events above each of the channel's quartiles over the whole
   sample. A slice is flagged when, on any channel, a fraction lies more than
   ``mad`` scaled median absolute deviations (MADs) from its median over all
   slices, and more than ``min_shift``. Only the ranks of the values matter,
   so the axis scale has no influence.
3. Flow rate. The log of each slice's events per unit time, minus its running
   median over ``rate_window`` slices, flagged beyond ``mad`` MADs and beyond
   what two ticks of the clock explain. A brief change is flagged; a lasting
   one, such as a new flow rate setting, becomes the running median and is
   not.
4. Fewer than ``consecutive_bins`` unflagged slices between two flagged ones
   are left out too.
5. When the signal jumps through much of an acquisition, the jumps widen the
   usual wobble and are kept. Slices that are kept although a fraction in
   step 2 lies more than ``review_shift`` from its median form the proposed
   second cut, with the short gaps between them as in step 4. It is offered
   when it holds at least ``review_events`` of the events, and nothing is
   left out until a person has approved it (``decide_second_cut``).

This is a translation of ``qc.time`` in the AutoGating R package, with the
same defaults. The approach follows the published descriptions of PeacoQC
(Emmaneel et al., Cytometry A 2022) and flowAI (Monaco et al., Bioinformatics
2016), in a simpler form.

An acquisition that was stopped and resumed is checked, and gated, on a clock
that runs on across the interruptions (fcs_time).

The result is an ordinary Time gate directly below root, in the raw and the
unmixed hierarchy. The shared (template) gate keeps every event. A sample with
disturbances gets its own version of the gate, as if customised by hand: the
range leaves out a bad start or end, and ``excluded_ranges`` the bad stretches
in between. It can be dragged, reverted or copied like any other gate.
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from flowkit import GatingStrategy, gates

from honeychrome.controller_components import experiment_paths
from honeychrome.controller_components.functions import define_range_gate
from honeychrome.controller_components.per_sample_gating_functions import (
    SampleGating, install_custom_gate, serialize_custom_sample_gates,
)

logger = logging.getLogger(__name__)

TIME_GATE_NAME = 'Time gate'
MAD_SCALE = 1.4826              # makes the MAD of normal data estimate its standard deviation
SCOPES = ('raw', 'unmixed')
RESULTS_FILE = 'time_qc.npz'

DEFAULT_SETTINGS = {
    'max_bins': 500,
    'min_events_per_bin': 150,
    'min_bins': 20,
    'mad': 6.0,
    'min_shift': 0.0,
    'rate_window': 51,
    'consecutive_bins': 5,
    'flag_removed': 0.2,
    'review_shift': 0.3,
    'review_events': 0.05,
}

BIN_COLUMNS = ('first', 'last', 'start', 'end', 'rate', 'shift', 'signal_flag', 'rate_flag',
               'consecutive_flag', 'removed', 'proposed')
PROPOSED, MADE, DECLINED = 'proposed', 'made', 'declined'     # states of a second cut
_MAX_BLOCK_VALUES = 40_000_000  # values read from a file at once


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

@dataclass
class TimeQCResult:
    """
    Time QC of one sample.

    summary       : n_events, n_removed, fraction_removed, the fraction of
                    events in slices flagged by each check (fraction_signal,
                    fraction_rate, fraction_consecutive; a slice can be
                    flagged by more than one), n_bins, events_per_bin,
                    flagged (more than ``flag_removed`` was removed),
                    interruptions (times the acquisition was stopped and
                    resumed), duration, events_per_second (median over
                    slices), rate_variation (robust coefficient of variation
                    of the events per second), message, second_cut (empty
                    without one, else PROPOSED, MADE or DECLINED),
                    fraction_proposed (share of the events in it) and
                    second_cut_channel (the channel that shifts in most of
                    it).
    bins          : {column: array}, one value per slice (BIN_COLUMNS).
                    ``rate`` is in events per unit of the Time channel;
                    ``proposed`` marks the second cut, whatever its state.
    shift_channel : per slice, the channel with the largest shift.
    medians       : {channel: median over the whole sample}.
    """
    summary: dict
    bins: dict = field(default_factory=dict)
    shift_channel: list = field(default_factory=list)
    medians: dict = field(default_factory=dict)

    def keep(self) -> np.ndarray:
        """One boolean per event, in acquisition order."""
        n = int(self.summary['n_events'])
        if not self.bins:
            return np.ones(n, dtype=bool)
        lengths = (self.bins['last'] - self.bins['first'] + 1).astype(np.int64)
        return np.repeat(~self.bins['removed'].astype(bool), lengths)

    def time_window(self) -> tuple:
        """(low, high, excluded): the Time range kept, None at an end where
        nothing is left out, and the (start, end) stretches left out inside it.
        Events with low <= Time < high outside every start <= Time < end are
        kept. Events recorded at the same clock tick on both sides of a slice
        border stay together."""
        if not self.bins or not self.bins['removed'].any():
            return None, None, ()
        removed = self.bins['removed'].astype(bool)
        start, end = self.bins['start'], self.bins['end']
        edges = np.diff(np.concatenate(([0], removed.astype(int), [0])))
        runs = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))
        low = high = None
        excluded = []
        for first, last in runs:
            if first == 0:
                low = float(end[last])
            elif last == len(removed) - 1:
                high = float(start[first])
            else:
                excluded.append((float(start[first]), float(end[last])))
        return low, high, tuple(excluded)


def _mad(values: np.ndarray) -> float:
    return MAD_SCALE * float(np.median(np.abs(values - np.median(values))))


def _outlying(values: np.ndarray, n_mads: float, floor: float = 0.0) -> np.ndarray:
    """Values more than *n_mads* MADs (and more than *floor*) from the median.
    Nothing is outlying when at least half the values are identical."""
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(len(values), dtype=bool)
    spread = _mad(values[finite])
    if not np.isfinite(spread) or spread == 0:
        return np.zeros(len(values), dtype=bool)
    with np.errstate(invalid='ignore'):
        return ~finite | (np.abs(values - np.median(values[finite])) > max(n_mads * spread, floor))


def running_median(values: np.ndarray, window: int) -> np.ndarray:
    """Running median over *window* (odd) values. Towards the ends the window
    shrinks, and the first and last value follow Tukey's end-point rule: the
    result of R's ``runmed`` with ``endrule = "median"``."""
    x = np.asarray(values, dtype=np.float64)
    n, half = len(x), int(window) // 2
    if half < 1 or n < 3:
        return x.copy()
    middle = x.copy()
    middle[half:n - half] = np.median(np.lib.stride_tricks.sliding_window_view(x, 2 * half + 1), axis=1)
    out = middle.copy()
    for i in range(1, half):
        out[i] = np.median(middle[:2 * i + 1])
        out[n - 1 - i] = np.median(middle[n - 2 * i - 1:])
    out[0] = np.median([middle[0], out[1], out[1] - 2 * (out[2] - out[1])])
    out[-1] = np.median([middle[-1], out[-2], out[-2] - 2 * (out[-3] - out[-2])])
    return out


def _slices(n: int, settings: dict) -> tuple:
    """(events per slice, first event of each slice, last event of each slice)."""
    per_bin = max(int(settings['min_events_per_bin']), int(np.ceil(n / settings['max_bins'])))
    n_bins = n // per_bin
    first = np.arange(n_bins, dtype=np.int64) * per_bin
    last = np.append(first[1:] - 1, n - 1) if n_bins else first
    return per_bin, first, last


def _signal_check(values: np.ndarray, first: np.ndarray, counts: np.ndarray, settings: dict) -> tuple:
    """(flagged, largest shift, median) of one channel, per slice."""
    quartiles = np.quantile(values, (0.25, 0.5, 0.75))
    flagged = np.zeros(len(first), dtype=bool)
    shift = np.zeros(len(first))
    for cut in np.unique(quartiles):
        fraction = np.add.reduceat(values > cut, first, dtype=np.int64) / counts
        shift = np.maximum(shift, np.abs(fraction - np.median(fraction)))
        flagged |= _outlying(fraction, settings['mad'], settings['min_shift'])
    return flagged, shift, float(quartiles[1])


def _rate_check(time: np.ndarray, first: np.ndarray, last: np.ndarray, settings: dict) -> tuple:
    """(flagged, events per unit of Time or NaN where the slice has no duration)."""
    duration = np.append(time[first[1:]], time[-1]) - time[first]
    events = np.append(np.diff(first), last[-1] - first[-1])
    timed = np.isfinite(duration) & (duration > 0)
    rate = np.full(len(first), np.nan)
    rate[timed] = events[timed] / duration[timed]
    if not timed.any():
        return np.zeros(len(first), dtype=bool), rate
    at = np.arange(len(first))
    log_rate = np.interp(at, at[timed], np.log(rate[timed]))
    window = min(int(settings['rate_window']), len(first))
    window -= window % 2 == 0
    # The clock's tick limits how well a slice's duration is known: a difference that
    # two ticks explain is not a change in flow.
    steps = np.diff(time)
    tick = float(steps[steps > 0].min())
    floor = float(np.log1p(2 * tick / np.median(duration[timed])))
    flagged = _outlying(log_rate - running_median(log_rate, window), settings['mad'], floor) & timed
    return flagged, rate


def _short_gaps(flagged: np.ndarray, shortest: int) -> np.ndarray:
    """Runs of fewer than *shortest* unflagged slices between flagged ones."""
    out = np.zeros(len(flagged), dtype=bool)
    at = np.flatnonzero(flagged)
    for left, right in zip(at[:-1], at[1:]):
        if 1 < right - left <= shortest:
            out[left + 1:right] = True
    return out


def time_qc(channel_blocks, time: np.ndarray, settings: dict | None = None) -> TimeQCResult:
    """
    Time QC of one sample (see the module docstring for the method).

    channel_blocks : iterable of (channel names, events) with every event of
                     the sample in acquisition order, one column per channel;
                     split over several blocks so that a large file need not
                     be held in memory at once.
    time           : the Time channel, in the same order.
    settings       : overrides of DEFAULT_SETTINGS.
    """
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    time = np.asarray(time, dtype=np.float64)
    n = len(time)
    per_bin, first, last = _slices(n, settings)
    n_bins = len(first)
    summary = {
        'n_events': n, 'n_removed': 0, 'fraction_removed': 0.0, 'fraction_signal': 0.0,
        'fraction_rate': 0.0, 'fraction_consecutive': 0.0, 'n_bins': n_bins, 'events_per_bin': per_bin,
        'flagged': False, 'checked': False, 'interruptions': 0,
        'duration': float(time.max() - time.min()) if n else 0.0,
        'events_per_second': float('nan'), 'rate_variation': float('nan'), 'message': '',
        'second_cut': '', 'fraction_proposed': 0.0, 'second_cut_channel': '',
    }
    if n_bins < int(settings['min_bins']):
        summary['message'] = f'Too few events to check ({n:,})'
        return TimeQCResult(summary)

    counts = last - first + 1
    signal = np.zeros(n_bins, dtype=bool)
    shift = np.zeros(n_bins)
    shift_channel = np.full(n_bins, '', dtype=object)
    medians = {}
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        for names, events in channel_blocks:
            checks = pool.map(lambda column: _signal_check(events[:, column], first, counts, settings),
                              range(len(names)))
            for name, (flagged, moved, median) in zip(names, checks):
                signal |= flagged
                larger = moved > shift
                shift[larger] = moved[larger]
                shift_channel[larger] = name
                medians[name] = median

    rate_flag, rate = _rate_check(time, first, last, settings)
    consecutive = _short_gaps(signal | rate_flag, int(settings['consecutive_bins']))
    removed = signal | rate_flag | consecutive

    if removed.all():
        summary['message'] = 'Disturbed throughout: nothing stable to keep'
        return TimeQCResult(summary)

    known = rate[np.isfinite(rate)]

    def share(flags):
        return float(counts[flags].sum() / n)

    summary.update({
        'n_removed': int(counts[removed].sum()), 'fraction_removed': share(removed),
        'fraction_signal': share(signal), 'fraction_rate': share(rate_flag),
        'fraction_consecutive': share(consecutive), 'checked': True,
        'flagged': bool(share(removed) > settings['flag_removed']),
        'events_per_second': float(np.median(known)) if len(known) else float('nan'),
        'rate_variation': _mad(known) / float(np.median(known)) if len(known) else float('nan'),
    })
    bins = {
        'first': first, 'last': last, 'start': time[first], 'end': np.append(time[first[1:]], np.inf),
        'rate': rate, 'shift': shift, 'signal_flag': signal, 'rate_flag': rate_flag,
        'consecutive_flag': consecutive, 'removed': removed, 'proposed': np.zeros(n_bins, dtype=bool),
    }
    result = TimeQCResult(summary, bins, [str(c) for c in shift_channel], medians)
    _propose_second_cut(result, settings)
    return result


def _propose_second_cut(result: TimeQCResult, settings: dict):
    """Fill in the second cut of a result that has none yet (step 5)."""
    summary, bins = result.summary, result.bins
    removed = bins['removed'].astype(bool)
    shifted = ~removed & (bins['shift'] > settings['review_shift'])
    cut = removed | shifted
    proposed = (cut | _short_gaps(cut, int(settings['consecutive_bins']))) & ~removed
    counts = bins['last'] - bins['first'] + 1
    share = float(counts[proposed].sum() / summary['n_events'])
    offered = share >= settings['review_events'] and not (removed | proposed).all()
    bins['proposed'] = proposed if offered else np.zeros(len(removed), dtype=bool)
    summary['second_cut'] = PROPOSED if offered else ''
    summary['fraction_proposed'] = share if offered else 0.0
    summary['second_cut_channel'] = ''
    if offered:
        channels, times = np.unique(np.asarray(result.shift_channel)[shifted], return_counts=True)
        summary['second_cut_channel'] = str(channels[times.argmax()])


def decide_second_cut(result: TimeQCResult, state: str, settings: dict | None = None):
    """Leave the proposed second cut out (MADE), keep its events (DECLINED),
    or return to the open proposal (PROPOSED)."""
    summary, bins = result.summary, result.bins
    if not summary['second_cut']:
        raise ValueError('No second cut was proposed for this sample.')
    proposed, removed = bins['proposed'].astype(bool), bins['removed'].astype(bool)
    bins['removed'] = removed | proposed if state == MADE else removed & ~proposed
    counts = bins['last'] - bins['first'] + 1
    summary['n_removed'] = int(counts[bins['removed']].sum())
    summary['fraction_removed'] = summary['n_removed'] / summary['n_events']
    limit = {**DEFAULT_SETTINGS, **(settings or {})}['flag_removed']
    summary['flagged'] = bool(summary['fraction_removed'] > limit)
    summary['second_cut'] = state


def keep_decision(result: TimeQCResult, earlier: TimeQCResult | None, settings: dict | None = None):
    """Repeat the decision made on *earlier*, a previous check of the sample,
    if the second cut proposed is still the same."""
    state = earlier.summary['second_cut'] if earlier is not None else ''
    if state in (MADE, DECLINED) and result.summary['second_cut'] \
            and np.array_equal(earlier.bins['proposed'], result.bins['proposed']):
        decide_second_cut(result, state, settings)


# ---------------------------------------------------------------------------
# Reading a sample
# ---------------------------------------------------------------------------

def _read_columns(path, channels: list) -> np.ndarray:
    """Every event of the file on *channels*, as the application reads them."""
    from honeychrome.controller_components.fcs_preview import read_fcs_rows, read_preview_metadata
    from honeychrome.controller_components.functions import sample_from_fcs

    try:
        metadata = read_preview_metadata(str(path))
        return read_fcs_rows(path, np.arange(int(metadata.event_count)), channels, metadata)
    except Exception as exc:
        logger.debug('time_qc: %s read whole (%s)', path, exc)
        return np.nan_to_num(sample_from_fcs(path).get_events(source='raw', col_order=list(channels)))


def check_file(path, channels: list, time_channel: str, settings: dict | None = None) -> TimeQCResult:
    """Time QC of every event in one FCS file."""
    from honeychrome.controller_components.fcs_preview import file_clock_correction

    time = _read_columns(path, [time_channel])[:, 0]
    width = max(1, _MAX_BLOCK_VALUES // max(len(time), 1))
    blocks = ((channels[i:i + width], _read_columns(path, channels[i:i + width]))
              for i in range(0, len(channels), width))
    result = time_qc(blocks, time, settings)
    correction = file_clock_correction(path)
    if correction is not None:
        count = correction.interruptions()
        result.summary['interruptions'] = count
        if count:
            note = f'Stopped and resumed {"once" if count == 1 else f"{count} times"}'
            result.summary['message'] = '; '.join(filter(None, [result.summary['message'], note]))
    return result


def time_channel_name(experiment) -> str | None:
    """The experiment's Time channel, or None when it has none."""
    raw = experiment.settings['raw']
    index = raw.get('time_channel_id')
    return raw['event_channels_pnn'][index] if index is not None else None


def signal_channels(controller) -> list:
    """The channels whose signal is checked: scatter areas, and the detectors
    used for unmixing."""
    raw = controller.experiment.settings['raw']
    pnn = raw['event_channels_pnn']
    scatter = [pnn[i] for i in raw.get('scatter_channel_ids') or []]
    areas = [c for c in scatter if c.endswith('-A')]
    detectors = controller.filtered_raw_fluorescence_channel_ids or raw.get('fluorescence_channel_ids') or []
    return (areas or scatter) + [pnn[i] for i in detectors]


# ---------------------------------------------------------------------------
# The Time gate
# ---------------------------------------------------------------------------

def _top_level(gating) -> list:
    return [name for name, path in gating.get_gate_ids() if tuple(path) == ('root',)]


def find_time_gate(gating, time_channel: str = 'Time') -> str | None:
    """The Time gate that everything else is gated from: a range on Time
    directly below root, and the only gate there. None without one."""
    if gating is None:
        return None
    names = _top_level(gating)
    if len(names) != 1:
        return None
    gate = gating.get_gate(names[0])
    is_range = gate.gate_type == 'RectangleGate' and gate.get_dimension_ids() == [time_channel]
    return names[0] if is_range else None


def _keeps_everything(gate) -> bool:
    dimension = gate.dimensions[0]
    return (not dimension.min or dimension.min <= 0) and dimension.max is None \
        and not getattr(gate, 'excluded_ranges', ())


def ensure_time_gate(gating, plots: list, transformations: dict, time_channel: str = 'Time') -> tuple:
    """(name of the Time gate, whether it was added). A new one keeps every
    event until a sample is given its own version; the gates and plots that
    hung from root now hang from it, and the Time plot shows it."""
    name = find_time_gate(gating, time_channel)
    if name is not None:
        return name, False
    taken = {g[0] for g in gating.get_gate_ids()}
    name, number = TIME_GATE_NAME, 1
    while name in taken:
        number += 1
        name = f'{TIME_GATE_NAME} {number}'
    below = [gating._get_gate_node(child, ('root',)) for child in _top_level(gating)]
    gate = gates.RectangleGate(name, dimensions=[define_range_gate(0, None, time_channel, transformations)])
    gating.add_gate(gate, gate_path=('root',))
    parent = gating._get_gate_node(name, ('root',))
    for node in below:
        node.parent = parent
    # FlowKit keeps the gate paths in a separate graph
    gating._rebuild_dag()
    gating.clear_cache()

    time_plot = None
    for plot in plots:
        if plot.get('source_gate') != 'root':
            continue
        if plot['type'] == 'hist1d' and plot.get('channel_x') == time_channel:
            time_plot = time_plot or plot
        else:
            plot['source_gate'] = name
    if time_plot is None:
        time_plot = {'type': 'hist1d', 'channel_x': time_channel, 'source_gate': 'root', 'child_gates': []}
        plots.insert(0, time_plot)
    time_plot['child_gates'].append(name)
    return name, True


def sample_time_gate(result: TimeQCResult, name: str, transformations: dict, time_channel: str = 'Time'):
    """The Time gate that keeps what *result* keeps."""
    low, high, excluded = result.time_window()
    gate = gates.RectangleGate(name, dimensions=[
        define_range_gate(0 if low is None else low, high, time_channel, transformations)])
    gate.excluded_ranges = excluded
    return gate


def _scope_parts(controller, scope: str) -> tuple:
    """(gating, plots, transformations) of a hierarchy, or None if the
    experiment does not have it yet."""
    if scope == 'raw':
        parts = (controller.raw_gating, controller.experiment.cytometry.get('raw_plots'),
                 controller.raw_transformations)
    else:
        if not controller.experiment.process.get('unmixing_matrix'):
            return None
        parts = (controller.unmixed_gating, controller.experiment.cytometry.get('plots'),
                 controller.unmixed_transformations)
    return parts if all(p is not None for p in parts) else None


def _set_sample_gate(controller, scope: str, gating, name: str, key: str, gate):
    """Give *key* its own version *gate* of the gate *name*, or with None
    return it to the template."""
    overrides = controller.custom_sample_gates.setdefault(scope, {})
    if gate is not None:
        overrides.setdefault(key, {})[name] = gate
        install_custom_gate(gating, name, gate, key)
        return
    overrides.get(key, {}).pop(name, None)
    if gating.is_custom_gate(key, name):
        gating.remove_gate(name, sample_id=key)


def _refresh(controller, scope: str, layout_changed: bool):
    """Recalculate and redraw a hierarchy after its Time gates have changed."""
    key = 'raw_custom_sample_gates' if scope == 'raw' else 'unmixed_custom_sample_gates'
    controller.experiment.cytometry[key] = serialize_custom_sample_gates(controller.custom_sample_gates[scope])
    controller.apply_custom_sample_gates(scope)
    controller.calculate_lookup_tables(mode=scope)
    data = (controller.data_for_cytometry_plots_raw if scope == 'raw'
            else controller.data_for_cytometry_plots_unmixed)
    data['histograms'].clear()
    if controller.bus is None:
        return
    if layout_changed:
        controller.bus.gatesAndPlotsReplaced.emit(scope)
    controller.bus.changedGatingHierarchy.emit(scope, 'root')
    controller.refresh_custom_gates_on_current_tab_for_current_sample(scope)


def apply_results(controller, results: dict) -> dict:
    """
    Set the Time gate of every sample in *results* ({sample key:
    TimeQCResult}) in the raw and the unmixed hierarchy. Any version of the
    Time gate those samples had is replaced; other samples keep theirs. Main
    thread only. Returns {scope: name of the Time gate}.
    """
    channel = time_channel_name(controller.experiment)
    names = {}
    for scope in SCOPES:
        parts = _scope_parts(controller, scope)
        if parts is None:
            continue
        gating, plots, transformations = parts
        name, added = ensure_time_gate(gating, plots, transformations, channel)
        open_template = _keeps_everything(gating.get_gate(name))
        for key, result in results.items():
            if not result.summary['checked']:
                continue
            own = result.summary['n_removed'] or not open_template
            gate = sample_time_gate(result, name, transformations, channel) if own else None
            _set_sample_gate(controller, scope, gating, name, key, gate)
        names[scope] = name
        _refresh(controller, scope, added)
    record = controller.experiment.cytometry.setdefault('time_qc', {'samples': []})
    record['samples'] = sorted(set(record['samples']) | set(results))
    return names


def remove_time_gates(controller) -> int:
    """Return the Time gate of every sample that time QC has checked to the
    template, which keeps every event unless it was edited. The gate itself
    stays in the hierarchy. Main thread only. Returns the number of samples."""
    record = controller.experiment.cytometry.pop('time_qc', None) or {}
    keys = record.get('samples') or []
    channel = time_channel_name(controller.experiment)
    for scope in SCOPES:
        parts = _scope_parts(controller, scope)
        name = find_time_gate(parts[0], channel) if parts is not None else None
        if name is None:
            continue
        for key in keys:
            _set_sample_gate(controller, scope, parts[0], name, key, None)
        _refresh(controller, scope, False)
    return len(keys)


def copy_raw_time_gates(controller):
    """Give the samples' Time gates of the raw hierarchy to an unmixed
    hierarchy that has just been made from it. Only the stored form is
    changed: the caller reads it back when it rebuilds the hierarchy."""
    if not is_active(controller):
        return
    name = find_time_gate(controller.raw_gating, time_channel_name(controller.experiment))
    if name is None:
        return
    copied = {key: {name: own[name]} for key, own in controller.custom_sample_gates.get('raw', {}).items()
              if name in own}
    controller.experiment.cytometry['unmixed_custom_sample_gates'] = serialize_custom_sample_gates(copied)


# ---------------------------------------------------------------------------
# For analyses that load samples themselves
# ---------------------------------------------------------------------------

def is_active(controller) -> bool:
    """True once time QC has been run on any sample of the experiment."""
    cytometry = getattr(controller.experiment, 'cytometry', None) or {}
    return bool((cytometry.get('time_qc') or {}).get('samples'))


class TimeGateMask:
    """The events of one sample inside its Time gate, worked out from the
    file's Time channel when they are needed (on any thread)."""

    def __init__(self, gating: SampleGating, name: str, key: str, channel: str):
        self._gating, self._name, self._key, self._channel = gating, name, key, channel

    def keep_mask(self, path) -> np.ndarray:
        time = _read_columns(path, [self._channel])
        return self._gating.memberships(self._key, time, [self._channel], [self._name])[self._name]


def _unmixed_time_gating(controller) -> tuple:
    """(name, template gate, {sample key: own gate}) of the unmixed Time gate,
    or None when time QC has not been run or the gate is gone."""
    if not is_active(controller):
        return None
    gating = controller.unmixed_gating
    name = find_time_gate(gating, time_channel_name(controller.experiment))
    if name is None:
        return None
    own = {key: overrides[name] for key, overrides in controller.custom_sample_gates.get('unmixed', {}).items()
           if name in overrides}
    shown = controller.current_sample_path
    if shown and gating.is_custom_gate(shown, name):
        own[shown] = gating.get_gate(name, sample_id=shown)
    return name, gating.get_gate(name), own


def keep_masks(controller, sample_keys) -> dict:
    """{sample key: TimeGateMask} for the samples whose Time gate leaves
    events out. Empty until time QC has been run. Main thread only."""
    found = _unmixed_time_gating(controller)
    if found is None:
        return {}
    name, template, own = found
    channel = time_channel_name(controller.experiment)
    wanted = [str(k) for k in sample_keys if not _keeps_everything(own.get(str(k), template))]
    if not wanted:
        return {}
    strategy = GatingStrategy()
    strategy.add_gate(deepcopy(template), gate_path=('root',))
    gating = SampleGating(strategy, {channel: deepcopy(controller.unmixed_transformations[channel])},
                          {k: {name: deepcopy(own[k])} for k in wanted if k in own})
    return {k: TimeGateMask(gating, name, k, channel) for k in wanted}


def signature(controller, sample_keys) -> dict:
    """The Time gate of each of *sample_keys* that leaves events out, as text:
    changes when what an analysis would load changes. Empty until time QC has
    been run. Main thread only."""
    from honeychrome.controller_components.gml_functions_mod_from_flowkit import gate_to_gml
    found = _unmixed_time_gating(controller)
    if found is None:
        return {}
    _name, template, own = found
    gate_of = {str(k): own.get(str(k), template) for k in sample_keys}
    return {k: gate_to_gml(gate) for k, gate in gate_of.items() if not _keeps_everything(gate)}


# ---------------------------------------------------------------------------
# Saved results
# ---------------------------------------------------------------------------

def _jsonable(value):
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_results(experiment_dir, results: dict, settings: dict):
    """Write *results* and the settings of the last run to the experiment's
    state folder."""
    arrays, index = {}, []
    for number, (key, result) in enumerate(results.items()):
        index.append({'key': key, 'summary': {k: _jsonable(v) for k, v in result.summary.items()},
                      'shift_channel': result.shift_channel, 'medians': result.medians})
        if result.bins:
            arrays[f'bins_{number}'] = np.vstack([np.asarray(result.bins[c], dtype=np.float64)
                                                  for c in BIN_COLUMNS])
    path = experiment_paths.state_dir(experiment_dir, RESULTS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name('time_qc.tmp.npz')
    np.savez_compressed(partial, index=np.array(json.dumps({'samples': index, 'settings': settings})), **arrays)
    os.replace(partial, path)


def load_results(experiment_dir) -> tuple:
    """({sample key: TimeQCResult}, settings) from the state folder; empty
    when there are none or the file cannot be read."""
    path = Path(experiment_paths.state_dir(experiment_dir, RESULTS_FILE))
    if not path.is_file():
        return {}, {}
    try:
        with np.load(path, allow_pickle=False) as stored:
            index = json.loads(str(stored['index']))
            results = {}
            for number, entry in enumerate(index['samples']):
                summary = {k: float('nan') if v is None else v for k, v in entry['summary'].items()}
                bins = {}
                if f'bins_{number}' in stored:
                    bins = dict(zip(BIN_COLUMNS, stored[f'bins_{number}']))
                    for column in ('first', 'last'):
                        bins[column] = bins[column].astype(np.int64)
                    for column in ('signal_flag', 'rate_flag', 'consecutive_flag', 'removed', 'proposed'):
                        if column in bins:
                            bins[column] = bins[column].astype(bool)
                result = TimeQCResult(summary, bins, entry['shift_channel'], entry['medians'])
                if 'second_cut' not in summary:
                    summary.update({'second_cut': '', 'fraction_proposed': 0.0, 'second_cut_channel': ''})
                    if bins:
                        _propose_second_cut(result, {**DEFAULT_SETTINGS, **index['settings']})
                results[entry['key']] = result
            return results, index['settings']
    except Exception as exc:
        logger.warning('time_qc: saved results not read (%s)', exc)
        return {}, {}
