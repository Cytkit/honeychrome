"""
auto_axes.py — "Auto" on the axes of the Unmixed Data plots
===========================================================
AutoAxes sets the logicle width of the axes the user asks for, from the events
of the viable single cells in several fully stained samples (see
auto_transform). It never runs by itself:
a scale is shared by the whole experiment, and moving it moves the events under
gates that are already drawn.

The samples are read in a background thread and their events kept, so the next
axis is immediate until the samples, their gates or the unmixing change. The
previous width stays on each Transform (``width_before_auto``) for one step of
undo; Reset Axes builds a new Transform and so clears it.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QGuiApplication

from honeychrome.controller_components.auto_transform import (
    MAX_POOLED_SAMPLES, parks_moore_w, pool_population_events, scaling_population, split_by_counts,
    spread_picks, stained_sample_keys, viability_channels,
)
from honeychrome.controller_components.functions import gate_channels
from honeychrome.controller_components.job_gate import wait_if_busy
from honeychrome.view_components.busy_cursor import with_busy_cursor

logger = logging.getLogger(__name__)

LOGICLE = 1
RETRY_MS = 100


class _EventLoader(QThread):
    """Pools one population's events over a few samples; loaded(events,
    {sample: n events}) or failed(message)."""

    loaded = Signal(object, object)
    failed = Signal(str)

    def __init__(self, job: dict, parent=None):
        super().__init__(parent)
        self.job = job

    def run(self):
        job = self.job
        try:
            events, counts = pool_population_events(job['experiment_dir'], job['keys'], job['snapshot'],
                                                    job['gating'], job['pnn'], [job['population']])
        except Exception as e:
            logger.warning(f'AutoAxes: samples not read ({e})')
            self.failed.emit(str(e))
            return
        self.loaded.emit(events, counts)


class AutoAxes(QObject):
    """Sets and undoes automatic logicle widths for the unmixed plots of
    *controller*; main thread only."""

    def __init__(self, controller):
        super().__init__(controller)
        self.controller = controller
        self._wanted: list = []       # channels waiting for events, in the order asked for
        self._wanted_all = False      # the waiting request is for every channel
        self._loader = None
        self._pooled = None           # {'signature', 'events', 'counts', 'pnn', 'population', 'viable'}
        self._undo_step = 0

    # -- requests -----------------------------------------------------------

    @Slot(list)
    def request(self, channels):
        """Set the widths of *channels*, or of every fluorescence channel
        on a logicle scale when the list is empty."""
        transformations = self.controller.unmixed_transformations
        if self.controller.current_mode != 'unmixed' or not transformations:
            return
        every = not channels
        logicle = [ch for ch in (channels or self._fluorescence_channels())
                   if ch in transformations and transformations[ch].id == LOGICLE]
        if not logicle:
            self._say('Auto sets the width of logicle axes only.')
            return
        self._wanted += [ch for ch in logicle if ch not in self._wanted]
        self._wanted_all = self._wanted_all or every
        self._proceed()

    @Slot()
    def undo(self):
        """Put back the widths that the last automatic change replaced."""
        transformations = self.controller.unmixed_transformations or {}
        steps = {ch: tr.width_before_auto for ch, tr in transformations.items()
                 if tr.width_before_auto is not None and tr.id == LOGICLE}
        if self.controller.current_mode != 'unmixed' or not steps:
            self._say('No automatic axis scaling to undo.')
            return
        last = max(step for step, _ in steps.values())
        channels = [ch for ch, (step, _) in steps.items() if step == last]
        for ch in channels:
            tr = transformations[ch]
            tr.logicle_w = tr.width_before_auto[1]
            tr.width_before_auto = None
            tr.set_transform()
        self._redraw(channels)
        self._say(f'Automatic axis scaling undone for {self._names(channels)}.')

    @Slot(str)
    def on_mode_change(self, _tab_name):
        """Finish a request whose events arrived while another tab was shown."""
        if self._wanted and self._loader is None:
            self._proceed()

    # -- events -------------------------------------------------------------

    def _data_channels(self) -> list:
        return list(self.controller.experiment.settings['unmixed']['event_channels_pnn'] or [])

    def _fluorescence_channels(self) -> list:
        return list(self.controller.experiment.settings['unmixed']['fluorescence_channels'] or [])

    def _job(self) -> dict | None:
        """What to read for the current state of the experiment, with a
        signature that changes when the pooled events would; None without a
        fully stained sample on disk."""
        from honeychrome.controller_components.per_sample_gating_functions import SampleGating
        from honeychrome.controller_components.sample_loader import unmixing_signature

        controller = self.controller
        experiment_dir = controller.experiment_dir
        keys = [k for k in stained_sample_keys(controller)
                if k != controller.live_sample_path and (Path(experiment_dir) / k).is_file()]
        keys = spread_picks(keys, MAX_POOLED_SAMPLES)
        if not keys:
            return None
        population, viable = scaling_population(controller.unmixed_gating, viability_channels(controller))
        gating = SampleGating.from_controller(controller) if population != 'root' else None
        pnn = self._data_channels()
        signature = json.dumps([
            str(experiment_dir), keys, pnn, population,
            [gating.chain_signature(k, [population]) for k in keys] if gating is not None else [],
            unmixing_signature(controller, keys),
        ], sort_keys=True, default=str)
        return {'experiment_dir': experiment_dir, 'keys': keys, 'population': population, 'viable': viable,
                'gating': gating, 'pnn': pnn, 'signature': signature}

    def _proceed(self):
        """Apply the waiting request, reading the samples first when their
        events are not at hand."""
        if not self._wanted or self._loader is not None or self.controller.current_mode != 'unmixed':
            return
        cursor = QGuiApplication.overrideCursor()
        if self.controller.mode_switch_in_progress or (
                cursor is not None and cursor.shape() == Qt.CursorShape.WaitCursor):
            QTimer.singleShot(RETRY_MS, self._proceed)
            return
        job = self._job()
        if job is None:
            self._drop_request()
            self._say('Auto needs a fully stained sample: unstained samples, single-stain controls and beads '
                      'are not used.')
            return
        if self._pooled is not None and self._pooled['signature'] == job['signature']:
            self._apply()
            return
        if wait_if_busy(self.controller, 'auto axes', self._proceed, self._say):
            return
        self._load(job)

    def _load(self, job: dict):
        from honeychrome.controller_components.sample_loader import snapshot_unmix_state

        job['snapshot'] = snapshot_unmix_state(self.controller, job['keys'])
        self._say(f'Auto axis scaling: reading {self._n_samples(len(job["keys"]))}')
        self._loader = _EventLoader(job, parent=self)
        self._loader.loaded.connect(self._on_loaded)
        self._loader.failed.connect(self._on_failed)
        self._loader.finished.connect(self._on_finished)
        self._loader.start()

    @Slot(object, object)
    def _on_loaded(self, events: np.ndarray, counts: dict):
        job = self._loader.job
        self._pooled = {'signature': job['signature'], 'events': events, 'counts': counts,
                        'pnn': job['pnn'], 'population': job['population'], 'viable': job['viable']}

    @Slot(str)
    def _on_failed(self, message: str):
        self._drop_request()
        self._say(f'Auto axis scaling failed: the samples could not be read ({message}).')

    @Slot()
    def _on_finished(self):
        self._loader.deleteLater()
        self._loader = None
        self._proceed()

    def _drop_request(self):
        self._wanted, self._wanted_all = [], False

    # -- widths ---------------------------------------------------------------

    def _apply(self):
        transformations = self.controller.unmixed_transformations or {}
        channels, every = self._wanted, self._wanted_all
        self._drop_request()
        pooled = self._pooled
        self._undo_step += 1
        done, changed, skipped = [], [], []
        for ch in channels:
            tr = transformations.get(ch)
            if tr is None or tr.id != LOGICLE or ch not in pooled['pnn']:
                continue
            arrays = split_by_counts(pooled['events'][:, pooled['pnn'].index(ch)], pooled['counts'])
            w = parks_moore_w(arrays, tr.scale_t, tr.logicle_m)
            if w is None:
                skipped.append(ch)
                continue
            done.append(ch)
            w = round(w, 3)
            if w != tr.logicle_w:
                tr.width_before_auto = (self._undo_step, tr.logicle_w)
                tr.logicle_w = w
                tr.set_transform()
                changed.append(ch)
        logger.info(f'AutoAxes: widths {({ch: transformations[ch].logicle_w for ch in done})}, '
                    f'from {list(pooled["counts"])}, no negative population in {skipped}')
        if changed:
            self._redraw(changed)
        self._report(done, changed, skipped, every)

    def _redraw(self, channels: list):
        """Recalculate the plots, gates and statistics on *channels*."""
        controller = self.controller
        for ch in channels:
            controller.unmixed_gating.transformations[ch] = controller.unmixed_transformations[ch].xform
        if len(channels) == 1:
            controller.bus.axisTransformed.emit(channels[0])
            return
        self._recalculate_all()
        controller.bus.autoSaveRequested.emit()

    @with_busy_cursor
    def _recalculate_all(self):
        self.controller.initialise_data_for_cytometry_plots(force_recalc_histograms=True)

    # -- messages -------------------------------------------------------------

    def _say(self, text: str):
        if self.controller.bus is not None:
            self.controller.bus.statusMessage.emit(text)

    @staticmethod
    def _n_samples(n: int) -> str:
        return f'{n} fully stained sample{"" if n == 1 else "s"}'

    def _names(self, channels: list) -> str:
        if len(channels) > 2:
            return f'{len(channels)} channels'
        labels = self.controller.data_for_cytometry_plots_unmixed.get('pnn_labels') or {}
        return ' and '.join(labels.get(ch, ch) for ch in channels)

    def _gates_on(self, channels: list) -> list:
        """Names of the gates drawn on any of *channels*."""
        gating = self.controller.unmixed_gating
        return [name for name, path in gating.get_gate_ids()
                if gating._get_gate_node(name, path).gate_type != 'Quadrant'
                and set(gate_channels(gating.get_gate(name, path))) & set(channels)]

    def _report(self, done: list, changed: list, skipped: list, every: bool):
        """Say what was set: in the status bar for single axes, in a dialog
        for every channel."""
        population = 'all events' if self._pooled['population'] == 'root' else self._pooled['population']
        source = f'{self._n_samples(len(self._pooled["counts"]))} ({population})'
        caution = '' if self._pooled['viable'] else \
            'No viability gate was found, so dead cells may have made the scales too wide.'
        gates = self._gates_on(changed)
        if every:
            lines = [f'Set the width around zero of {len(done)} channel{"" if len(done) == 1 else "s"} '
                     f'from {source}.']
            if caution and done:
                lines.append(f'{caution} Gate the viable cells and run this again for a better result.')
            if skipped:
                lines.append(f'{len(skipped)} left as they were, with too few negative cells: '
                             f'{self._short_list(skipped)}.')
            if gates:
                lines.append(f'Check the gates drawn on these channels, as their counts may have changed: '
                             f'{self._short_list(gates)}.')
            if changed:
                lines.append('To go back, right-click a plot and choose Undo Auto-transform.')
            self.controller.bus.popupMessage.emit('\n\n'.join(lines))
            return
        if not done:
            self._say(f'{self._names(skipped)} left as it was: too few negative cells in {source}.')
            return
        text = f'{self._names(done)} scaled from {source}.'
        if caution:
            text += f' {caution}'
        if gates:
            text += f' Check gates: {self._short_list(gates)}.'
        self._say(text)

    @staticmethod
    def _short_list(names: list, n: int = 6) -> str:
        more = f' and {len(names) - n} more' if len(names) > n else ''
        return ', '.join(names[:n]) + more
