
'''
Experiment Control:
-This is the MVC controller
-Creates new experiment
-Loads saved experiment
-Loads sample
-Creates live sample and carries out live analysis
-Sends and receives signals to GUI

Creates new experiment / Loads saved experiment

Loads sample (e.g. first sample as current sample)
-Calculates all histograms
-Applies unmixing
-Applies compensation
-Applies gates
-Calculates masks
-Calculates stats

Creates live sample and carries out live analysis
-Receives start acquisition signal
-Initialises histograms
-Listens for new chunk, updates histogram, updates stats
-Runs spectral model process
-Runs unmixing

Sends and receives signals to GUI
'''

import warnings
import hashlib
from datetime import datetime
from queue import Empty

import numpy as np
from pathlib import Path, PurePosixPath
from PySide6.QtCore import QCoreApplication, QObject, QThread, Qt, Signal, Slot, QTimer
from PySide6.QtGui import QGuiApplication
from flowkit import GatingStrategy, Sample, gates
import threading
from copy import deepcopy
from multiprocessing import shared_memory
import time

from honeychrome.controller_components.boolean_gates import evaluation_order, is_boolean, members, with_dependents
from honeychrome.controller_components.gate_clipboard import separate_quadrant_names
from honeychrome.controller_components.per_sample_gating_functions import install_custom_gate, copy_gate_geometry, serialize_custom_sample_gates
from honeychrome.experiment_model import ExperimentModel, check_fcs_matches_experiment
from honeychrome.controller_components.functions import apply_gates_in_place, gate_lookup_tables, apply_transfer_matrix, build_transfer_matrix, generate_transformations, update_transforms, initialise_hists, calc_hists, calc_stats, initialise_stats, assign_default_transforms, define_quad_gates, define_range_gate, define_polygon_gate, define_rectangle_gate, define_ellipse_gate, add_recent_file, empty_queue_nowait, define_process_plots, get_set_or_initialise_label_offset, sample_from_fcs, build_display_label_map, ensure_af_channels, sync_af_index_transform, resolve_base_gate, gate_channels, prune_gating_to_channels, prune_plots_to_channels
from honeychrome.controller_components.fcs_preview import read_preview_metadata, load_fcs_preview
from honeychrome.controller_components.gml_functions_mod_from_flowkit import from_gml, to_gml, gate_to_gml, gate_from_gml
from honeychrome.controller_components.functions import apply_gates_in_place, apply_transfer_matrix, generate_transformations, update_transforms, initialise_hists, calc_hists, calc_stats, initialise_stats, assign_default_transforms, define_quad_gates, define_range_gate, define_polygon_gate, define_rectangle_gate, define_ellipse_gate, add_recent_file, empty_queue_nowait, define_process_plots, get_set_or_initialise_label_offset, sample_from_fcs, build_display_label_map, empty_queue_until_stable
from honeychrome.controller_components.gml_functions_mod_from_flowkit import from_gml, to_gml
from honeychrome.settings import traces_cache_size, traces_cache_dtype, adc_rate
import honeychrome.settings as settings
from honeychrome.settings import max_events_in_cache, n_channels_per_event, experiments_folder, live_data_process_repeat_time, settings_default, samples_default
from honeychrome.view_components.busy_cursor import with_busy_cursor
from honeychrome.controller_components.autospectral_functions import (
        get_af_spectra,
        precompute_joint_cov_extras,
        combine_af_precomputed,
        apply_af_unmixing,
        af_index_lookup,
        build_af_precomputed,
        build_runtime_envelope,
        refresh_envelope_entry,
     )
from honeychrome.settings import af_index_channel
from honeychrome.controller_components import af_posterior, experiment_paths, unmix_method
from honeychrome.controller_components.auto_axes import AutoAxes
from honeychrome.controller_components.job_gate import JobGate
from honeychrome.controller_components.sample_loader import AFState

base_directory = Path.home() / experiments_folder

import logging
logger = logging.getLogger(__name__)

# ---- cytometry_data_dictionary ----
# This dictionary comprises the ephemeral data for analysing raw or unmixed cytometry
# Copies of this dictionary are made for the processes in the different tabs of the workflow:
# raw, spectral process, unmixed, statistics, etc.
cytometry_data_dictionary = {
    'pnn': None, # list of channel names
    'pnn_labels': None, # antigen dye labels
    'fluoro_indices': None, # list of fluorescence channel indices to the list of channel names
    'lookup_tables': None, # dictionary of boolean lookup tables for each gate on the 1D or 2D plot on which the gate is defined (for fast gating)
    'event_data': None, # event data (which may be raw or unmixed depending on the copy of the dictionary)
    'transformations': None, # set of transformations for all channels
    'statistics': {}, # event statistics for each gate in the hierarchy
    'gating': GatingStrategy(), # flowkit.GatingStrategy object used to define the gating lookup tables
    'plots': [], # set of cytometry plot definitions (1D histograms, 2D histograms, ribbon plots referencing the channel names, source gates and child gates
    'histograms': [], # set of 1D and 2D histograms for plotting on the plots
    'gate_membership': {}, # dictionary of gate membership for each gate, boolean array corresponding to event_data
    'sample_id': None
}

class Controller(QObject):
    # a background unmixing job for the displayed sample (queued to the main thread)
    methodUnmixRequested = Signal(object)
    # negative envelopes to build from AF profiles' source samples (queued to the main thread)
    envelopeBuildRequested = Signal(object)

    def __init__(self,
        events_cache_name=None,
        events_cache_lock=None,
        index_head_events_cache=None,
        index_tail_events_cache=None,
        oscilloscope_traces_queue=None,
        pipe_connection_instrument=None,
        pipe_connection_analyser=None):
        super().__init__()

        # file io
        self.experiment = ExperimentModel()
        self.experiment_dir = None
        self.current_sample = None
        self.current_sample_path = None
        self.live_sample_path = None
        # one heavy job at a time across the application
        self.job_gate = JobGate(self)
        # automatic logicle widths for the unmixed plots, on request
        self.auto_axes = AutoAxes(self)
        # one sample load at a time; a request made during a load waits here
        self._sample_load_lock = threading.Lock()
        self._pending_sample_path = None
        self.raw_event_data = None
        self.unmixed_event_data = None
        self.af_sidecar_data = None   # (n_cells, 2) float64: col 0 = af_scale, col 1 = af_idx; None when OLS
        # progressive display with the experiment's slow unmixing method (unmix_method)
        self.progressive_unmixing = True
        self._unmix_generation = 0
        self._method_thread = None
        self._method_worker = None
        self._method_job_pending = None
        self._save_failure_shown = False
        self.methodUnmixRequested.connect(self._start_method_job, Qt.QueuedConnection)
        # AF profiles whose envelope is built from their source sample (envelope_builder)
        self._envelope_thread = None
        self._envelope_worker = None
        self._envelope_rerun = False
        self._envelope_failed = set()
        self.envelopeBuildRequested.connect(self._start_envelope_job, Qt.QueuedConnection)

        # ephemeral data on top of experiment
        self.filtered_raw_fluorescence_channel_ids = None
        self.raw_lookup_tables = {}
        self.unmixed_lookup_tables = {}
        self.transfer_matrix = None
        self.af_precomputed = None
        self.af_spectra = None
        self.af_index_map = None   # experiment-wide AF Index per row of af_spectra
        self.af_precomputed_cache: dict = {}
        self.raw_transformations = None
        self.unmixed_transformations = None
        self.raw_gating = GatingStrategy()
        self.unmixed_gating = GatingStrategy()
        # per-sample custom gates: {scope: {sample_path: {gate_name: flowkit Gate}}}
        # all samples share one hierarchy; a sample may override a single gate.
        self.custom_sample_gates = {'raw': {}, 'unmixed': {}}
        self.cleaned_events: dict = {}
        self.warning_collector: list[str] | None = None   # when a list, deferred warnings are appended instead of shown
        self.autospectral_variants: dict = {}
        self.autospectral_raw_pos_thresholds = None
        self.autospectral_unmixed_pos_thresholds = None
        # (path, content fingerprint) of the last cleaned / variants archive written,
        # so autosave rewrites an archive only when its arrays have changed
        self._cleaned_npz_saved = None
        self._variants_npz_saved = None
        self.data_for_cytometry_plots = deepcopy(cytometry_data_dictionary)
        self.data_for_cytometry_plots_raw = deepcopy(self.data_for_cytometry_plots)
        self.data_for_cytometry_plots_process = deepcopy(self.data_for_cytometry_plots)
        self.data_for_cytometry_plots_unmixed = deepcopy(self.data_for_cytometry_plots)
        self.current_mode = 'raw'
        self.mode_switch_in_progress = False
        self.sample_flow_rate = settings.sample_flow_rate_retrieved

        # pipe connections to instrument
        self.pipe_connection_instrument = pipe_connection_instrument
        self.pipe_connection_analyser = pipe_connection_analyser
        self.device_name = None

        # Events cache
        self.shm_events = None
        self.events_cache = None
        self.events_cache_name = events_cache_name
        self.events_cache_lock = events_cache_lock
        self.max_events_in_cache = max_events_in_cache
        self.n_channels_per_event = n_channels_per_event
        self.index_head_events_cache = index_head_events_cache
        self.index_tail_events_cache = index_tail_events_cache
        self.adc_rate = adc_rate

        # live data processing stop signal
        self.stop_live_data_processing = threading.Event()
        self.stop_live_data_processing.set()
        self.thread = None

        if self.events_cache_name is not None:
            self.shm_events = shared_memory.SharedMemory(name=self.events_cache_name)
            with self.events_cache_lock:
                self.events_cache = np.ndarray((self.max_events_in_cache, self.n_channels_per_event), dtype=np.int64, buffer=self.shm_events.buf)
        else:
            self.events_cache = None

        self.experiment_compatible_with_acquisition = None

        # Oscilloscope traces queue
        self.oscilloscope_traces_queue = oscilloscope_traces_queue
        self.peak_detection_threshold = None

        # signals: note controller actions are connected in view
        self.bus = None

    def new_experiment(self, experiment_path, template_path=None):
        # get experiment_path from gui
        experiment_path = Path(experiment_path).with_suffix('.kit')
        if template_path is not None:
            self.experiment.load(template_path)
            logger.info(f'Controller: template loaded {template_path}')
            self.experiment.experiment_path = str(experiment_path)
            self.experiment.new_identity()
        else:
            self.experiment.create(experiment_path) # initialises and saves experiment
        self.experiment.settings['auto_clean_controls'] = settings.auto_clean_controls_retrieved  # app default for new experiments
        self.experiment.save()

        add_recent_file(experiment_path)
        self.experiment_dir = self.experiment.generate_subdirs()
        self.current_mode = 'raw'
        self.initialise_ephemeral_data()
        quadrant_warning = self.separate_quadrant_names()
        if quadrant_warning and self.bus is not None:
            self.bus.warningMessage.emit(quadrant_warning)
        logger.info(f'Controller: new experiment created {self.experiment_dir}')

    def _load_cleaned_events(self):
        """Restore cleaned_events from .kit cleaned_meta and .cleaned.npz sidecar."""
        _ARRAY_KEYS = {
            'spectral_sub', 'scatter_pos', 'scatter_neg_matched',
            'cs_vals', 'cosine_selected_idx',
        }
        meta = self.experiment.process.get('cleaned_meta', {})
        arrays = {}
        npz_path = self.cleaned_npz_path
        if not npz_path.exists() and self._legacy_cleaned_npz_path.exists():
            # one-time migration from old alongside-.kit location
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            self._legacy_cleaned_npz_path.replace(npz_path)
            logger.info(f'Controller: migrated cleaned.npz to {npz_path}')
        if npz_path.exists():
            try:
                npz = np.load(str(npz_path), allow_pickle=False)
                arrays = dict(npz)
            except Exception as e:
                logger.warning(f'Controller: failed to load cleaned.npz: {e}')

        self.cleaned_events.clear()
        for label, json_fields in meta.items():
            entry = dict(json_fields)
            safe = label.replace('/', '_').replace(' ', '_')
            for k in _ARRAY_KEYS:
                key = f'{safe}__{k}'
                if key in arrays:
                    entry[k] = arrays[key]
            self.cleaned_events[label] = entry
        if meta:
            logger.info(f'Controller: loaded cleaned_events for {len(meta)} controls.')

    def _load_autospectral_variants(self):
        """Restore autospectral_variants from .kit autospectral_variants_data
        and .autospectral_variants.npz sidecar. Backs the AutoSpectral tab's
        Spectral Variants page (view_components/autospectral_variants_page.py).
        Mirrors _load_cleaned_events
        with one addition: each label is only restored if its saved profile_fingerprint
        still matches the current experiment.process['profiles'][label] — if the reference
        spectrum has changed since Setup was run, the cached variants no
        longer describe it and are skipped (falls back to needing Setup
        re-run for that fluorophore, same as if it had never been computed).
        Note: the *scoring* state (optimize_score/optimize_recommended/active)
        lives separately in experiment.process['autospectral_variants_meta'],
        written directly by the plugin — this method only restores the
        variant/delta arrays themselves plus their small JSON fields
        (n_events_used, profile_fingerprint).

        Also restores the unstained-derived positivity thresholds
        (autospectral_raw_pos_thresholds / autospectral_unmixed_pos_thresholds)
        from the same npz sidecar, gated on a fingerprint of the full
        reference-spectra matrix (see _save_autospectral_variants) — if the
        spectral model has changed since Setup was run, the cached
        thresholds are discarded and Setup must be re-run."""
        self.autospectral_raw_pos_thresholds = None
        self.autospectral_unmixed_pos_thresholds = None
        _ARRAY_KEYS = {'v_mats', 'delta', 'delta_norms'}
        meta = self.experiment.process.get('autospectral_variants_data', {})
        profiles = self.experiment.process.get('profiles', {})
        arrays = {}
        npz_path = self.autospectral_variants_npz_path
        if npz_path.exists():
            try:
                npz = np.load(str(npz_path), allow_pickle=False)
                arrays = dict(npz)
            except Exception as e:
                logger.warning(f'Controller: failed to load autospectral_variants.npz: {e}')

        self.autospectral_variants.clear()
        n_skipped_stale = 0
        for label, json_fields in meta.items():
            profile_vec = profiles.get(label)
            saved_fingerprint = json_fields.get('profile_fingerprint')
            if profile_vec is None or saved_fingerprint is None or self._profile_fingerprint(profile_vec) != saved_fingerprint:
                n_skipped_stale += 1
                continue
            entry = dict(json_fields)
            safe = label.replace('/', '_').replace(' ', '_')
            for k in _ARRAY_KEYS:
                key = f'{safe}__{k}'
                if key in arrays:
                    entry[k] = arrays[key]
            if 'v_mats' not in entry:
                # the sidecar holding this fluorophore's variants is missing
                n_skipped_stale += 1
                continue
            self.autospectral_variants[label] = entry
        if self.autospectral_variants:
            logger.info(f'Controller: loaded autospectral_variants for {len(self.autospectral_variants)} fluorophore(s).')
        if n_skipped_stale:
            logger.info(
                f'Controller: skipped {n_skipped_stale} cached autospectral_variants '
                f'entrie(s) whose profile has changed since Setup was run — re-run Setup for these.'
            )

        thresholds_meta = self.experiment.process.get('autospectral_thresholds_meta', {})
        saved_thresholds_fingerprint = thresholds_meta.get('reference_spectra_fingerprint')
        reference_spectra = self._build_fluor_spectra()
        if (saved_thresholds_fingerprint is not None and reference_spectra is not None
                and self._profile_fingerprint(reference_spectra) == saved_thresholds_fingerprint):
            if 'autospectral_thresholds_raw' in arrays:
                self.autospectral_raw_pos_thresholds = arrays['autospectral_thresholds_raw']
            if 'autospectral_thresholds_unmixed' in arrays:
                self.autospectral_unmixed_pos_thresholds = arrays['autospectral_thresholds_unmixed']
            if self.autospectral_unmixed_pos_thresholds is not None:
                logger.info('Controller: loaded cached unstained-derived AutoSpectral Optimization thresholds.')
        elif saved_thresholds_fingerprint is not None:
            logger.info(
                'Controller: skipped cached AutoSpectral Optimization thresholds — '
                'reference spectra have changed since Setup was run; re-run Setup.'
            )

    @with_busy_cursor
    def load_experiment(self, experiment_path):
        if self.experiment.load(experiment_path):
            # Keep the id just given to an experiment saved before ids existed.
            self.experiment.save()
        self.experiment_dir = self.experiment.generate_subdirs()
        add_recent_file(experiment_path)
        experiment_paths.migrate(self.experiment_dir)
        experiment_paths.prune_cache(self.experiment_dir)

        self.current_mode = 'raw'
        self.initialise_ephemeral_data()
        self._load_cleaned_events()
        self._load_autospectral_variants()
        messages = [m for m in (self.separate_quadrant_names(), self.cache_all_af_profiles()) if m]
        if messages:
            if self.warning_collector is not None:
                self.warning_collector.extend(messages)
            elif self.bus is not None:
                self.bus.warningMessage.emit('\n\n'.join(messages))
        self.initialise_af_matrices()

        logger.info(f'Controller: experiment loaded {self.experiment_dir}')

        # # load first sample in order: #legacy: consider reinstate autoload of first sample
        # if sample_list:
        #     sample_path = self.experiment.samples['single_stain_controls'][0]
        #     self.current_sample_path = sample_path # just set path - view will trigger loading of sample
        #     # self.load_sample(sample_path)
        #     print(f'Controller: set current sample path to {self.current_sample_path}')
        # else:
        #     self.current_sample_path = None

    def _save_cleaned_events(self):
        """Write cleaned_events to JSON meta (.kit) and numpy sidecar (.cleaned.npz)."""
        _JSON_KEYS = {
            'spectrum', 'n_removed_saturation', 'n_surviving_positive',
            'empirical_peak_ch_idx', 'expected_peak_ch_idx',
            'fluor_ch_ids', 'cytometer_key', 'warnings', '_fingerprint',
            'spectrum_initial', 'refine_log', 'crosstalk', 'background_check',
            'unstained_check',
        }
        _ARRAY_KEYS = {
            'spectral_sub', 'scatter_pos', 'scatter_neg_matched',
            'cs_vals', 'cosine_selected_idx',
        }
        meta = {}
        arrays = {}
        for label, entry in self.cleaned_events.items():
            safe = label.replace('/', '_').replace(' ', '_')
            meta[label] = {k: v for k, v in entry.items() if k in _JSON_KEYS}
            for k in _ARRAY_KEYS:
                arr = entry.get(k)
                if arr is not None and isinstance(arr, np.ndarray) and arr.size:
                    arrays[f'{safe}__{k}'] = arr

        self.experiment.process['cleaned_meta'] = meta
        npz_path = self.cleaned_npz_path
        if arrays:
            saved = (str(npz_path), self._arrays_fingerprint(arrays))
            if saved != self._cleaned_npz_saved or not npz_path.exists():
                np.savez_compressed(str(npz_path), **arrays)
                self._cleaned_npz_saved = saved
        else:
            self._cleaned_npz_saved = None
            if npz_path.exists():
                npz_path.unlink()

    @property
    def cleaned_npz_path(self) -> Path:
        state_dir = experiment_paths.state_dir(self.experiment_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir / 'cleaned.npz'

    @property
    def _legacy_cleaned_npz_path(self) -> Path:
        """Pre-migration location, alongside the .kit file."""
        return Path(self.experiment.experiment_path).with_suffix('.cleaned.npz')

    @staticmethod
    def _profile_fingerprint(vec) -> str:
        """Stable fingerprint of a fluorophore profile vector, used to detect
        whether cached autospectral_variants still describe the current
        reference spectrum (see _load_autospectral_variants)."""
        arr = np.round(np.asarray(vec, dtype=np.float64), 8)
        return hashlib.sha1(arr.tobytes()).hexdigest()

    @staticmethod
    def _arrays_fingerprint(arrays: dict) -> str:
        """Fingerprint of the names, types, shapes and contents of the arrays
        written to an npz archive, so an unchanged archive is not rewritten."""
        h = hashlib.sha1()
        for key in sorted(arrays):
            arr = np.ascontiguousarray(arrays[key])
            h.update(f'{key}|{arr.dtype.str}|{arr.shape}'.encode())
            h.update(arr.tobytes())
        return h.hexdigest()

    def _save_autospectral_variants(self):
        """Write autospectral_variants to JSON meta (.kit) and numpy sidecar
        (.autospectral_variants.npz). Mirrors _save_cleaned_events exactly.
        See _load_autospectral_variants() for the counterpart and the note
        on where the scoring state (separate from the arrays saved here)
        lives. Each label's meta is stamped with a fingerprint of the profile
        vector used to compute it, so a later load can tell whether the
        reference spectrum has since changed.

        Also persists the unstained-derived positivity thresholds
        (autospectral_raw_pos_thresholds / autospectral_unmixed_pos_thresholds)
        computed by the Setup section, into the same npz sidecar, stamped
        with a fingerprint of the full reference-spectra matrix so a later
        load can tell whether the spectral model has since changed and
        discard the cache accordingly."""
        _JSON_KEYS = {'n_events_used'}
        _ARRAY_KEYS = {'v_mats', 'delta', 'delta_norms'}
        profiles = self.experiment.process.get('profiles', {})
        meta = {}
        arrays = {}
        for label, entry in self.autospectral_variants.items():
            profile_vec = profiles.get(label)
            if profile_vec is None:
                continue
            safe = label.replace('/', '_').replace(' ', '_')
            meta[label] = {k: v for k, v in entry.items() if k in _JSON_KEYS}
            meta[label]['profile_fingerprint'] = self._profile_fingerprint(profile_vec)
            for k in _ARRAY_KEYS:
                arr = entry.get(k)
                if arr is not None and isinstance(arr, np.ndarray) and arr.size:
                    arrays[f'{safe}__{k}'] = arr

        raw_thresholds = self.autospectral_raw_pos_thresholds
        unmixed_thresholds = self.autospectral_unmixed_pos_thresholds
        if isinstance(raw_thresholds, np.ndarray) and raw_thresholds.size:
            arrays['autospectral_thresholds_raw'] = raw_thresholds
        if isinstance(unmixed_thresholds, np.ndarray) and unmixed_thresholds.size:
            arrays['autospectral_thresholds_unmixed'] = unmixed_thresholds
        if raw_thresholds is not None or unmixed_thresholds is not None:
            reference_spectra = self._build_fluor_spectra()
            if reference_spectra is not None:
                self.experiment.process['autospectral_thresholds_meta'] = {
                    'reference_spectra_fingerprint': self._profile_fingerprint(reference_spectra),
                }
        elif 'autospectral_thresholds_meta' in self.experiment.process:
            del self.experiment.process['autospectral_thresholds_meta']

        self.experiment.process['autospectral_variants_data'] = meta
        npz_path = self.autospectral_variants_npz_path
        if arrays:
            saved = (str(npz_path), self._arrays_fingerprint(arrays))
            if saved != self._variants_npz_saved or not npz_path.exists():
                np.savez_compressed(str(npz_path), **arrays)
                self._variants_npz_saved = saved
        else:
            self._variants_npz_saved = None
            if npz_path.exists():
                npz_path.unlink()

    @property
    def autospectral_variants_npz_path(self) -> Path:
        state_dir = experiment_paths.state_dir(self.experiment_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir / 'autospectral_variants.npz'

    @Slot(str)
    def save_experiment(self, experiment_path=None):
        if self.raw_transformations is None:
            logger.warning('Controller: save_experiment called before transformations initialised, skipping')
            return
        # convert ephemeral gating back to gml
        self.experiment.cytometry['raw_gating'] = to_gml(self.raw_gating)
        update_transforms(self.experiment.cytometry['raw_transforms'], self.raw_transformations)
        if self.experiment.process['unmixing_matrix'] is not None and self.unmixed_gating is not None:
            self.experiment.cytometry['gating'] = to_gml(self.unmixed_gating)
            update_transforms(self.experiment.cytometry['transforms'], self.unmixed_transformations)

        # Persist per-sample custom gates as GML fragments (one per overridden
        # gate) in additive, optional .kit fields — old readers ignore them.
        self.experiment.cytometry['raw_custom_sample_gates'] = serialize_custom_sample_gates(self.custom_sample_gates.get('raw', {}))
        self.experiment.cytometry['unmixed_custom_sample_gates'] = serialize_custom_sample_gates(self.custom_sample_gates.get('unmixed', {}))

        if not experiment_path:
            try:
                self._save_cleaned_events()
                self._save_autospectral_variants()
                saved = self.experiment.save()
            except OSError as e:
                logger.warning(f'Controller: could not save experiment {self.experiment_dir} ({e})')
                if self.bus:
                    self.bus.statusMessage.emit(f'Autosave failed: {e.strerror or e}. '
                                                f'Check that the drive holding this experiment is connected.')
                return
            if not saved:
                self._report_failed_save()
                return
            self._save_failure_shown = False
            logger.info(f'Controller: experiment saved {self.experiment_dir}')
            if self.bus:
                QTimer.singleShot(100, lambda: self.bus.statusMessage.emit(f'Autosaved: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}'))


        else:
            experiment_template = deepcopy(self.experiment)
            experiment_path = Path(experiment_path).with_suffix('.kit')
            experiment_template.experiment_path = str(experiment_path)
            experiment_template.samples = samples_default.copy()
            if not experiment_template.save():
                if self.bus:
                    self.bus.warningMessage.emit(f'The template could not be saved to {experiment_path}. '
                                                 f'Check that you have permission to change files in that folder.')
                return
            add_recent_file(experiment_path)
            logger.info(f'Controller: experiment template saved {experiment_path}')
            if self.bus:
                self.bus.popupMessage.emit(f'Experiment saved as a template: {experiment_path}'
                                           f'\n\n'
                                           f'(The new file has a copy of this experiment\'s settings, spectral process and cytometry; no samples.)')

    def _report_failed_save(self):
        """Tell the user the experiment file could not be written: a dialog the
        first time, then the status bar until a save succeeds again."""
        if self.bus is None:
            return
        self.bus.statusMessage.emit('Autosave failed: the experiment file could not be written.')
        if not self._save_failure_shown:
            self._save_failure_shown = True
            self.bus.warningMessage.emit(
                f'Your latest changes could not be saved to {self.experiment.experiment_path}.\n\n'
                f'The file may be open in another program, or you may not have permission to change files in '
                f'that folder (common on shared network drives). A copy of the experiment with your changes was '
                f'left beside it, with a name ending in .tmp.\n\n'
                f'Honeychrome will keep trying each time it saves. If this continues, move the experiment to a '
                f'folder you can change.')

    @with_busy_cursor
    @Slot(str, str)
    def on_gate_change(self, mode=None, top_gate='root'):
        # lookup tables must stay in sync with the gating strategy even when
        # the change happens on a tab the user isn't currently viewing —
        # otherwise apply_gates_in_place crashes when that tab is later shown.
        self.calculate_lookup_tables(mode=mode, top_gate=top_gate)

        # if the edited gate is customised for the current sample, refresh the
        # stored per-sample copy so the in-place ROI edit survives reloads.
        self._sync_custom_gate_from_strategy(mode, top_gate)

        if mode == self.current_mode:
            if len(self.data_for_cytometry_plots['histograms']) != len(self.data_for_cytometry_plots['plots']):
                # histograms were cleared (e.g. spectral process refreshed): recalculate everything
                self.data_for_cytometry_plots['histograms'] = initialise_hists(self.data_for_cytometry_plots['plots'], self.data_for_cytometry_plots)
                self.data_for_cytometry_plots['statistics'] = initialise_stats(self.data_for_cytometry_plots['gating'])
                self.calc_hists_and_stats()
                return

            # recalculate histograms and stats
            # which gates and plots have changed?
            # but recalculate everything if using dotplots coloured by gate
            gate_ids = self.data_for_cytometry_plots['gating'].get_gate_ids()
            if settings.hist2dtype_retrieved == '2D Histogram':
                gates_to_recalculate = with_dependents(self.data_for_cytometry_plots['gating'], [top_gate])

            else:
                gates_to_recalculate = [g[0] for g in gate_ids]

            indices_plots_to_recalculate = []
            for n, plot in enumerate(self.data_for_cytometry_plots['plots']):
                if plot['source_gate'] in gates_to_recalculate:
                    indices_plots_to_recalculate.append(n)

            plots_to_recalculate = [self.data_for_cytometry_plots['plots'][n] for n in indices_plots_to_recalculate]
            hists = initialise_hists(plots_to_recalculate, self.data_for_cytometry_plots)
            for m, n in enumerate(indices_plots_to_recalculate):
                self.data_for_cytometry_plots['histograms'][n] = hists[m]

            self.data_for_cytometry_plots['statistics'] = initialise_stats(self.data_for_cytometry_plots['gating'])
            self.calc_hists_and_stats(gates_to_calculate=gates_to_recalculate, indices_plots_to_calculate=indices_plots_to_recalculate)

    def calculate_lookup_tables(self, mode=None, top_gate='root'):
        # apply gating strategy to unit images to produce masks
        # called on initialise ephemeral data or if gate added
        if mode is None:
            sets_to_update = [
                (self.raw_transformations, self.raw_gating, self.raw_lookup_tables),
                (self.unmixed_transformations, self.unmixed_gating, self.unmixed_lookup_tables)
            ]
        elif mode == 'raw':
            sets_to_update = [(self.raw_transformations, self.raw_gating, self.raw_lookup_tables)]
        elif mode == 'unmixed':
            sets_to_update = [(self.unmixed_transformations, self.unmixed_gating, self.unmixed_lookup_tables)]
        else:
            return

        for n in range(len(sets_to_update)):
            transformations, gating, lookup_tables = sets_to_update[n]
            if top_gate == 'root':
                lookup_tables.clear()

            if transformations and gating: #not empty
                gate_ids = gating.get_gate_ids()
                for gate_id in gate_ids:
                    if top_gate == gate_id[0] or top_gate in gate_id[1]:

                        if gating._get_gate_node(gate_id[0], gate_id[1]).gate_type != 'Quadrant': # bit of a hack. Can't find a better way of excluding Quadrants
                            # use the current sample's effective gate: FlowKit returns the
                            # custom sample gate if one exists, otherwise the template gate.
                            gate = gating.get_gate(gate_id[0], sample_id=self.current_sample_path)
                            lookup_tables.update(gate_lookup_tables(gate, gate_id[0], transformations))

        if self.bus is None:
            warnings.warn('No events bus connected')


    def _scope_for_mode(self, mode=None):
        # the statistics and process tabs show unmixed data, so they use the unmixed gating
        return 'raw' if (mode or self.current_mode) == 'raw' else 'unmixed'

    def apply_custom_sample_gates(self, scope=None):
        """Install this sample's overrides and refresh every affected lookup table.

        Rebuild lookup tables only for gates that touch a per-sample (default,
        e.g. Time) transform, so they match THIS sample's scale.

        Gates on fixed transforms (fluorescence, FSC/SSC) keep their cached table
        — so a normal sample switch stays fast; only Time-involving gates pay the
        rebuild cost (and the Time transform's bins are capped so it stays cheap).
        """

        if not self.current_sample_path:
            return
        scope = self._scope_for_mode(scope)
        gating = self.raw_gating if scope == 'raw' else self.unmixed_gating
        transforms = self.raw_transformations if scope == 'raw' else self.unmixed_transformations

        all_overrides = self.custom_sample_gates.get(scope, {})
        overrides = all_overrides.get(self.current_sample_path, {})

        if gating is None:
            return
        existing = [g[0] for g in gating.get_gate_ids()]

        for gate_name, gate in overrides.items():
            if gate_name not in existing:
                continue  # template no longer has this gate
            # use FlowKit custom sample gating to add gate to gating hierarchy. it will then be used in calculate lookup tables
            install_custom_gate(gating, gate_name, gate, self.current_sample_path)

        # run calculate lookup tables only once for each relevant top gate
        # it is normally the top gates like the time range and the cells / singlets that are customised, therefore avoid running this repeatedly for every item
        custom_gate_name_set = {name for gates in all_overrides.values() for name in gates}
        top_gates_to_recalculate = custom_gate_name_set.copy()
        for gate_name in custom_gate_name_set:
            if gate_name not in existing:
                top_gates_to_recalculate -= {gate_name}
                continue
            gate_paths = gating.find_matching_gate_paths(gate_name)
            for gate_path in gate_paths:
                if any([ancestor in top_gates_to_recalculate for ancestor in gate_path]):
                    top_gates_to_recalculate -= {gate_name}

        # Full recalculation: rebuild lookup tables for gates that use
        # a per-sample (default, e.g. Time) transform, so they match this
        # sample's scale. Fixed-transform gates (fluorescence, FSC/SSC) keep
        # their cached table — rebuilding everything here was slow (laggy).
        for gate_id, gate_path in gating.get_gate_ids():
            try:
                channels = gating.get_gate(gate_id).get_dimension_ids()
            except Exception:
                continue
            if any(getattr(transforms.get(ch), 'id', None) == 'default' for ch in channels):
                top_gates_to_recalculate |= {gate_id}

        for gate_name in top_gates_to_recalculate:
            self.calculate_lookup_tables(mode=scope, top_gate=gate_name)

    def customise_gate(self, scope, gate_name):
        """Start customising ``gate_name`` for the current sample.

        Copies the template gate's geometry into a per-sample custom gate; later
        ROI edits update this custom gate instead of the template."""
        if not self.current_sample_path:
            logger.warning('customise_gate: no sample loaded')
            return
        gating = self.raw_gating if scope == 'raw' else self.unmixed_gating
        transformations = self.raw_transformations if scope == 'raw' else self.unmixed_transformations
        sample_id = self.current_sample_path
        if gating.is_custom_gate(sample_id, gate_name):
            return
        try:
            template_gate = gating.get_gate(gate_name)
        except Exception as e:
            logger.warning(f'customise_gate: {gate_name!r} not found ({e})')
            return
        if is_boolean(template_gate):
            return  # it follows the gates it refers to, which can be customised
        custom = deepcopy(template_gate)
        self.custom_sample_gates.setdefault(scope, {}).setdefault(sample_id, {})[gate_name] = custom
        install_custom_gate(gating, gate_name, custom, sample_id)

        gate = gating.get_gate(gate_name, sample_id=sample_id)
        channels = gate.get_dimension_ids()
        for n, channel in enumerate(channels):
            if channel == 'Time':
                x1, x2 = transformations['Time'].limits
                x1 = min(0.1 * x2, settings.default_time_gate_ignore_start_seconds)
                dim_x = define_range_gate(x1, x2, channel, transformations)
                gate.dimensions[n] = dim_x

        if self.bus is not None:
            self.bus.changedGatingHierarchy.emit(scope, gate_name)
        self.refresh_custom_gates_on_current_tab_for_current_sample(scope)
        logger.info(f'Controller: customised {scope} gate {gate_name!r} for {sample_id}')

    def revert_gate_to_template(self, scope, gate_name):
        """Drop the current sample's custom gate for ``gate_name`` (back to template)."""
        if not self.current_sample_path:
            return
        gating = self.raw_gating if scope == 'raw' else self.unmixed_gating
        sample_id = self.current_sample_path
        self.custom_sample_gates.get(scope, {}).get(sample_id, {}).pop(gate_name, None)
        try:
            if gating.is_custom_gate(sample_id, gate_name):
                gating.remove_gate(gate_name, sample_id=sample_id)
        except Exception as e:
            logger.warning(f'revert_gate_to_template: {gate_name!r} ({e})')
        if self.bus is not None:
            self.bus.changedGatingHierarchy.emit(scope, gate_name)
        self.refresh_custom_gates_on_current_tab_for_current_sample(scope)
        logger.info(f'Controller: reverted {scope} gate {gate_name!r} to template for {sample_id}')

    def adopt_custom_gate_as_template(self, scope, gate_name):
        """Promote the current sample's custom ``gate_name`` geometry into the
        template gate, so non-customised samples follow it. The sample's own
        override is then cleared (it now matches the template)."""
        if not self.current_sample_path:
            return
        gating = self.raw_gating if scope == 'raw' else self.unmixed_gating
        sample_id = self.current_sample_path
        if not gating.is_custom_gate(sample_id, gate_name):
            return
        custom_gate = gating.get_gate(gate_name, sample_id=sample_id)
        try:
            gating.remove_gate(gate_name, sample_id=sample_id)
        except Exception:
            pass
        template_gate = gating.get_gate(gate_name)
        copy_gate_geometry(custom_gate, template_gate)
        self.custom_sample_gates.get(scope, {}).get(sample_id, {}).pop(gate_name, None)
        if self.bus is not None:
            self.bus.changedGatingHierarchy.emit(scope, gate_name)
        self.refresh_custom_gates_on_current_tab_for_current_sample(scope)
        logger.info(f'Controller: adopted custom {scope} gate {gate_name!r} as template')

    def apply_custom_gate_to_group(self, scope, gate_name):
        """Copy the current sample's custom ``gate_name`` to every other sample
        in the same sample group (the folder the sample sits in), as each
        sample's own custom gate. Samples outside the folder, and the
        template, are unchanged; a sample's earlier customisation of this gate
        is replaced."""
        if not self.current_sample_path:
            return
        gating = self.raw_gating if scope == 'raw' else self.unmixed_gating
        sample_id = self.current_sample_path
        if gating is None or not gating.is_custom_gate(sample_id, gate_name):
            return
        custom_gate = gating.get_gate(gate_name, sample_id=sample_id)
        folder = PurePosixPath(str(sample_id).replace('\\', '/')).parent
        members = [p for p in self.experiment.samples.get('all_samples', {})
                   if p != sample_id and PurePosixPath(str(p).replace('\\', '/')).parent == folder]
        scope_overrides = self.custom_sample_gates.setdefault(scope, {})
        scope_overrides.setdefault(sample_id, {})[gate_name] = deepcopy(custom_gate)
        for path in members:
            scope_overrides.setdefault(path, {})[gate_name] = deepcopy(custom_gate)
        if self.bus is not None:
            self.bus.changedGatingHierarchy.emit(scope, gate_name)
            self.bus.statusMessage.emit(
                f"Custom gate '{gate_name}' applied to {len(members)} other sample"
                f"{'' if len(members) == 1 else 's'} in group '{folder.name or folder}'")
        self.refresh_custom_gates_on_current_tab_for_current_sample(scope)
        logger.info(f'Controller: applied custom {scope} gate {gate_name!r} from {sample_id} '
                    f'to {len(members)} samples in {folder}')

    def refresh_custom_gates_on_current_tab_for_current_sample(self, scope=None):
        """Tell the UI which gates are customised for the current sample in ``scope``."""
        if self.bus is None:
            return
        scope = self._scope_for_mode(scope)
        names = []
        if self.current_sample_path:
            names = list(self.custom_sample_gates.get(scope, {}).get(self.current_sample_path, {}).keys())
        self.bus.customGatesChanged.emit(scope, names)

        ## bad to update here... interferes with plot updates in other signal
        # for n, plot in enumerate(self.data_for_cytometry_plots['plots']):
        #     # if set(names) & set(plot['child_gates']):
        #     self.bus.updateRois.emit(scope, n)
        self.bus.refreshCustomRois.emit(scope)

    def _load_custom_sample_gates(self):
        """Rebuild ``custom_sample_gates`` from the .kit's GML fragments. Missing
        fields (old .kit files) simply yield no custom gates."""
        self.custom_sample_gates = {'raw': {}, 'unmixed': {}}
        for scope, key in (('raw', 'raw_custom_sample_gates'),
                           ('unmixed', 'unmixed_custom_sample_gates')):
            stored = self.experiment.cytometry.get(key) or {}
            for sample_path, gates in stored.items():
                for gate_name, xml in gates.items():
                    try:
                        gate = gate_from_gml(xml, gate_name)
                        self.custom_sample_gates.setdefault(scope, {}).setdefault(
                            sample_path, {})[gate_name] = gate
                    except Exception as e:
                        logger.warning(f'_load_custom_sample_gates: {gate_name!r} for {sample_path} ({e})')

    def separate_quadrant_names(self):
        """Give every quadrant of the opened experiment a name of its own, so
        that each shows its own count, and recalculate the lookup tables of the
        tabs where this changed a name. Returns what was renamed, for the user,
        or '' when there was nothing to rename."""
        lines = []
        for scope, tab, gating in (('raw', 'Raw Data', self.raw_gating),
                                   ('unmixed', 'Unmixed Data', self.unmixed_gating)):
            renamed = separate_quadrant_names(gating, self.custom_sample_gates.get(scope))
            if renamed:
                self.calculate_lookup_tables(mode=scope)
                logger.info(f'Controller: renamed {scope} quadrants {renamed}')
            lines += [f'{tab}, "{gate}" in "{population}": now ' + ', '.join(f'"{name}"' for name in names.values())
                      for gate, population, names in renamed]
        if not lines:
            return ''
        return ('This experiment has quadrant gates on the same two channels in several populations. Their '
                'quadrants had the same names, so they all showed the counts of one gate. These quadrants were '
                'renamed and now show their own counts:\n\n' + '\n'.join(lines) + '\n\n'
                'Plots, NOT and AND gates and statistics that use the old names now refer to the quadrant gate '
                'that kept them. Please check that this is the population you want.')

    def _sync_custom_gate_from_strategy(self, scope, gate_name):
        """Refresh the stored per-sample custom gate for ``gate_name`` from the
        live strategy, so an in-place ROI edit on a customised gate persists
        (the ROI edits the strategy's gate object directly)."""
        if not self.current_sample_path or gate_name in (None, 'root'):
            return
        scope = self._scope_for_mode(scope)
        gating = self.raw_gating if scope == 'raw' else self.unmixed_gating
        if gating is None:
            return
        try:
            if gating.is_custom_gate(self.current_sample_path, gate_name):
                gate = gating.get_gate(gate_name, sample_id=self.current_sample_path)
                self.custom_sample_gates.setdefault(scope, {}).setdefault(
                    self.current_sample_path, {})[gate_name] = deepcopy(gate)
        except Exception:
            pass

    def filter_raw_fluorescence_channels(self):
        if self.experiment.process['fluorescence_channel_filter'] == 'area_only':
            self.filtered_raw_fluorescence_channel_ids = [c for c in self.experiment.settings['raw']['fluorescence_channel_ids']
                                                          if self.experiment.settings['raw']['event_channels_pnn'][c].endswith('-A')]
        else:
            self.filtered_raw_fluorescence_channel_ids = self.experiment.settings['raw']['fluorescence_channel_ids']

    def flush_ephemeral_data(self):
        ###### reinitialise everything, just like in __init__
        self.current_sample = None
        self.current_sample_path = None
        self.live_sample_path = None
        self.raw_event_data = None
        self.unmixed_event_data = None
        self.af_sidecar_data = None

        # ephemeral data on top of experiment
        self.raw_lookup_tables = {}
        self.unmixed_lookup_tables = {}
        self.transfer_matrix = None
        self.af_precomputed_cache = {}
        self.raw_transformations = None
        self.unmixed_transformations = None
        self.raw_gating = GatingStrategy()
        self.unmixed_gating = GatingStrategy()
        self.custom_sample_gates = {'raw': {}, 'unmixed': {}}
        self.cleaned_events: dict = {}
        self.warning_collector: list[str] | None = None   # when a list, deferred warnings are appended instead of shown
        self.autospectral_variants: dict = {}
        self.autospectral_raw_pos_thresholds = None
        self.autospectral_unmixed_pos_thresholds = None
        self.data_for_cytometry_plots = {'pnn': None, 'fluoro_indices': None, 'lookup_tables': None, 'event_data': None, 'transformations': None, 'statistics': {}, 'gating': GatingStrategy(), 'plots': [], 'histograms': [], 'gate_membership': {}}
        self.data_for_cytometry_plots_raw = deepcopy(self.data_for_cytometry_plots)
        self.data_for_cytometry_plots_process = deepcopy(self.data_for_cytometry_plots)
        self.data_for_cytometry_plots_unmixed = deepcopy(self.data_for_cytometry_plots)

    def initialise_ephemeral_data(self, scope=None):
        # called when an experiment is created or loaded (or spectral process is refreshed)
        self.experiment_compatible_with_acquisition = settings.event_channels_pnn == self.experiment.settings['raw']['event_channels_pnn'] #todo should refer to instrument/analyst/acq config rather than defaults
        self.filter_raw_fluorescence_channels()

        if scope is None:
            scope = ['raw', 'unmixed']
            self.flush_ephemeral_data()

        # plots is list of dicts
        # type:
        # ---hist1d: channel_x, source_gate, child_gates
        # ---hist2d: channel_x, channel_y, source_gate, child_gates
        # ---ribbon: source_gate, child_gates
        # e.g.:
        # self.experiment.cytometry['plots'] = [
        #     {'type': 'hist1d', 'channel_x': 'Time', 'source_gate': 'root', 'child_gates': []},
        #     {'type': 'hist2d', 'channel_x': 'FSC-A', 'channel_y': 'SSC-A', 'source_gate': 'root', 'child_gates': ['cells']},
        #     {'type': 'ribbon', 'source_gate': 'cells', 'child_gates': []},
        #     {'type': 'hist2d', 'channel_x': 'PE-Vio770-A', 'channel_y': 'Spark UV 387-A', 'source_gate': 'cells','child_gates': ['activated']},
        # ]

        ###### initialise data for cytometry plots
        if 'raw' in scope:
            self.raw_gating = from_gml(self.experiment.cytometry['raw_gating'])
            self.raw_transformations = generate_transformations(self.experiment.cytometry['raw_transforms'])

            _raw = self.experiment.settings['raw']
            _display_pnn = _raw.get('whitelisted_pnn') or _raw['event_channels_pnn']
            _fl_ids_full = _raw['fluorescence_channel_ids']  # indices into full event_channels_pnn
            _fluoro_indices_display = [
                _display_pnn.index(_raw['event_channels_pnn'][i])
                for i in _fl_ids_full
                if _raw['event_channels_pnn'][i] in _display_pnn
            ]
            self.data_for_cytometry_plots_raw.update(
                {
                    'pnn': _display_pnn,
                    'fluoro_indices': _fluoro_indices_display,
                    'transformations': self.raw_transformations, 'gating': self.raw_gating,
                    'lookup_tables': self.raw_lookup_tables, 'plots': self.experiment.cytometry['raw_plots'],
                    'cytometer_db_col': _raw.get('cytometer_db_col'),
                 }
            )

        # recreate transfer matrix and compensated_unmixing_matrix if unmixing matrix is not None
        if 'unmixed' in scope:
            if self.experiment.process['unmixing_matrix']:
                # Experiments created before the AF channels existed gain them
                # here, before the transfer matrix and transforms are built.
                ensure_af_channels(self.experiment.settings['unmixed'],
                                   self.experiment.cytometry['transforms'],
                                   self.n_af_spectra())
                sync_af_index_transform(self.experiment.cytometry['transforms'], self.n_af_spectra())
                self.unmixed_gating = from_gml(self.experiment.cytometry['gating'])
                self.unmixed_transformations = generate_transformations(self.experiment.cytometry['transforms'])

                # A plot drawn on a channel that is no longer in the unmixed data
                # cannot be shown, so it is removed (in place: the list is shared).
                unmixed_plots = self.experiment.cytometry['plots']
                kept_plots = [plot for plot in unmixed_plots
                              if all(plot[k] in self.unmixed_transformations
                                     for k in ('channel_x', 'channel_y') if k in plot)]
                if len(kept_plots) != len(unmixed_plots):
                    logger.warning(f'Controller: removed unmixed plots on channels no longer present: '
                                   f'{[plot for plot in unmixed_plots if plot not in kept_plots]}')
                    unmixed_plots[:] = kept_plots

                # The NxN keeps the rows and source gate it showed before, where they
                # still exist; a grid that showed every row shows every row again.
                fluorescence_channels = self.experiment.settings['unmixed']['fluorescence_channels']
                previous_plots = self.data_for_cytometry_plots_process.get('plots') or []
                previous_rows, previous_columns = [], []
                for plot in previous_plots:
                    row = plot.get('channel_y', plot['channel_x'])
                    if row not in previous_rows:
                        previous_rows.append(row)
                    if plot['channel_x'] not in previous_columns:
                        previous_columns.append(plot['channel_x'])
                rows = [] if set(previous_rows) == set(previous_columns) else [
                    row for row in previous_rows if row in fluorescence_channels]
                gate_names = {'root'} | {g[0] for g in self.unmixed_gating.get_gate_ids()}
                source_gate = previous_plots[0]['source_gate'] if previous_plots else None
                if source_gate not in gate_names:
                    source_gate, _ = resolve_base_gate(self.unmixed_gating, self.experiment.process['base_gate_priority_order'])
                logger.info(f'Controller: using {source_gate} as source gate for process NxN plots')
                process_plots = define_process_plots(fluorescence_channels, rows or fluorescence_channels, source_gate=source_gate)
            else:
                self.unmixed_gating = GatingStrategy()
                self.unmixed_transformations = None
                self.unmixed_lookup_tables = {}
                process_plots = []

            self._load_custom_sample_gates()

            unmixed_pnn = self.experiment.settings['unmixed']['event_channels_pnn']
            unmixed_pnn_labels = build_display_label_map(
                unmixed_pnn or [], self.experiment.process.get('spectral_model') # guard in case unmixed_pnn is None
            )

            self.data_for_cytometry_plots_process.update(
                {
                    'pnn': self.experiment.settings['unmixed']['event_channels_pnn'],
                    'pnn_labels': unmixed_pnn_labels,
                    'fluoro_indices': self.experiment.settings['unmixed']['fluorescence_channel_ids'],
                    'transformations': self.unmixed_transformations,
                    'gating': self.unmixed_gating,
                    'lookup_tables': self.unmixed_lookup_tables,
                    'plots': process_plots
                }
            )

            self.data_for_cytometry_plots_unmixed.update(
                {
                    'pnn': self.experiment.settings['unmixed']['event_channels_pnn'],
                    'pnn_labels': unmixed_pnn_labels,
                    'fluoro_indices': self.experiment.settings['unmixed']['fluorescence_channel_ids'],
                    'transformations': self.unmixed_transformations,
                    'gating': self.unmixed_gating,
                    'lookup_tables': self.unmixed_lookup_tables,
                    'plots': self.experiment.cytometry['plots']
                }
            )

        # extra lines here for debugging that horrible error caused by raw_transformations not being updated
        try:
            if scope is None:
                self.calculate_lookup_tables()           # full rebuild: raw + unmixed
            else:
                for s in scope:
                    self.calculate_lookup_tables(mode=s) # only the requested scope(s)
        except Exception:
            logger.warning(self.raw_transformations)
            logger.warning(self.raw_gating)
            logger.warning(self.data_for_cytometry_plots_raw['transformations'] is self.raw_transformations)
            logger.warning(self.data_for_cytometry_plots_raw['gating'] is self.raw_gating)

        # Unmix the displayed sample again and recalculate its plots once the plots,
        # gates and lookup tables above are current. Call the plain impl, not
        # reapply_fine_tuning(): this method is itself called from inside the worker
        # thread of @with_busy_cursor methods (load_experiment, refresh_spectral_process).
        # Calling the decorated reapply_fine_tuning() here would re-enter with_busy_cursor
        # from a background thread (QApplication.setOverrideCursor() and a nested
        # QEventLoop off the main thread).
        if 'unmixed' in scope and self.experiment.process['unmixing_matrix']:
            self._reapply_fine_tuning_impl()


    def initialise_transfer_matrix(self):
        # run in intitialisation of ephemeral data or if spillover changed
        # Rows follow whitelisted_pnn (the default pnn_raw): raw_event_data is always
        # loaded with col_order=whitelisted_pnn.
        self.transfer_matrix = build_transfer_matrix(
            self.experiment.settings['raw'], self.experiment.settings['unmixed'],
            self.experiment.process['unmixing_matrix'], self.filtered_raw_fluorescence_channel_ids,
            spillover=self.experiment.process['spillover'])
    
    def initialise_af_matrices(self):
        """
        Set self.af_precomputed and self.af_spectra for the currently loaded sample
        by combining cached per-profile matrices via np.hstack.

        No matrix algebra is performed here — only dict lookups and hstack, which
        are O(n_af * n_channels) and negligible compared to the linalg.solve that
        was previously run per sample.
        """
        af_spectra = self.get_combined_af_spectra_for_sample(self.current_sample_path)

        if af_spectra is None:
            self.af_precomputed = None
            self.af_spectra = None
            self.af_index_map = None
            return

        # Combine per-profile cached precomputed dicts
        profile_names = (
            self.experiment.samples
            .get('sample_af_profiles', {})
            .get(self.current_sample_path, [])
        )
        cached = [
            self.af_precomputed_cache[name]
            for name in profile_names
            if name in self.af_precomputed_cache
        ]

        if not cached:
            logger.warning(
                f'initialise_af_matrices: no cache hit for sample "{self.current_sample_path}". '
                f'profile_names={profile_names}, '
                f'cache_keys={list(self.af_precomputed_cache.keys())}'
            )
            self.af_precomputed = None
            self.af_spectra = None
            self.af_index_map = None
            return
        
        if len(cached) == 1:
            combined = cached[0]
        else:
            combined = combine_af_precomputed(cached)
            # Recompute af_error_weights across the full combined AF spectra
            if af_spectra is not None:
                combined.update(precompute_joint_cov_extras(combined, af_spectra))

        self.af_precomputed = combined
        assert af_spectra is not None
        self.af_spectra = af_spectra
        self.af_index_map = self.get_af_index_map_for_sample(self.current_sample_path)
        logger.info(
        f'Controller: AF matrices set for {self.current_sample_path} '
        f'({af_spectra.shape[0]} AF spectra, '
        f'{len(profile_names)} profile(s)) — from cache.'
    )

    def _build_fluor_names(self) -> list | None:
        """Labels of the rows of _build_fluor_spectra(), in the same order."""
        profiles = self.experiment.process.get('profiles')
        spectral_model = self.experiment.process.get('spectral_model', [])
        if not profiles or not spectral_model:
            return None
        return [c['label'] for c in spectral_model if c['label'] in profiles]

    def _magnitude_ceiling(self) -> float:
        """Detector ceiling of the raw data (the value at which a detector saturates)."""
        raw = self.experiment.settings.get('raw', {})
        return float(raw.get('magnitude_ceiling') or settings.magnitude_ceiling)

    def _precompute_profile(self, entry: dict, fluor_spectra: np.ndarray) -> dict:
        """
        Precomputed AF matrices for one stored AF profile. A profile with a
        negative envelope is scored by it: the null variance is rebuilt from
        the profile's stored unstained subsample when a fluorophore spectrum
        has moved beyond the tolerance, and an envelope stored without one (by
        an earlier version) gains it from that subsample (either way the
        refreshed entry is stored back in the profile), and the spillover
        spread is added while it still matches the current spectra. A profile
        without a usable envelope is scored by joint L2.
        """
        af_spectra = np.array(entry['spectra'])
        fluor_names = self._build_fluor_names()
        envelope = None
        if entry.get('envelope') and fluor_names is not None:
            refreshed, changed = refresh_envelope_entry(
                entry['envelope'], fluor_names, fluor_spectra, af_spectra, self.experiment_dir)
            if changed:
                entry['envelope'] = refreshed
                if self.bus:
                    self.bus.autoSaveRequested.emit()
            if refreshed is not None:
                envelope = build_runtime_envelope(
                    refreshed, self.experiment.process.get('af_spread'), fluor_names,
                    fluor_spectra, self._magnitude_ceiling())
                if envelope is not None and envelope['spread'] is None:
                    logger.warning(
                        'AF negative envelope: no spillover spread matches the current spectra; '
                        'positivity is judged against the unstained variance alone. Extracting an '
                        'AF profile estimates the spread again.')
        return build_af_precomputed(fluor_spectra, af_spectra, envelope)

    def precomputed_for_profile(self, profile_name: str) -> dict | None:
        """Cached precomputed AF matrices for a profile, computing and caching them if absent."""
        if profile_name not in self.af_precomputed_cache:
            self.cache_af_profile(profile_name)
        return self.af_precomputed_cache.get(profile_name)

    def cache_af_profile(self, profile_name: str) -> bool:
        """
        Compute and cache the precomputed AF matrices for a single named profile.

        Call this immediately after storing a new profile in
        experiment.process['af_profiles'], so the cache is always up to date
        without needing to reload the experiment.

        Returns True on success, False if the profile or fluor_spectra are
        unavailable.
        """
        fluor_spectra = self._build_fluor_spectra()
        if fluor_spectra is None:
            logger.warning(
                f'cache_af_profile: cannot cache "{profile_name}" — '
                'fluor_spectra unavailable (spectral model not yet complete?).'
            )
            return False

        af_profiles = self.experiment.process.get('af_profiles', {})
        entry = af_profiles.get(profile_name)
        if entry is None:
            logger.warning(
                f'cache_af_profile: "{profile_name}" not found in af_profiles.'
            )
            return False

        try:
            af_spectra  = np.array(entry['spectra'])
            self.af_precomputed_cache[profile_name] = self._precompute_profile(entry, fluor_spectra)
            logger.info(
                f'Controller: cached AF precomputed matrices for "{profile_name}" '
                f'({af_spectra.shape[0]} AF spectra).'
            )
            return True
        except Exception as e:
            logger.error(f'cache_af_profile: failed for "{profile_name}": {e}')
            return False

    def cache_all_af_profiles(self):
        """
        (Re)compute precomputed matrices for every stored AF profile and replace
        the entire cache.  Called by initialise_transfer_matrix() after a spectral
        process refresh, because P depends on fluor_spectra which may have changed.
        Returns a warning for the user when stored AF profiles were extracted
        with a different set of detectors from the current spectra, else None.
        """
        self.af_precomputed_cache = {}
        af_profiles = self.experiment.process.get('af_profiles', {})
        if not af_profiles:
            logger.debug(f'cache_all_af_profiles: experiment.process has no af_profiles — keys present: {list(self.experiment.process.keys())}')
            return None

        fluor_spectra = self._build_fluor_spectra()
        if fluor_spectra is None:
            logger.warning(
                'cache_all_af_profiles: fluor_spectra unavailable — cache empty.'
            )
            return None

        mismatched = []
        for name, entry in af_profiles.items():
            af_spectra = np.asarray(entry.get('spectra'), dtype=float)
            if af_spectra.ndim != 2 or af_spectra.shape[1] != fluor_spectra.shape[1]:
                mismatched.append(name)
                continue
            try:
                self.af_precomputed_cache[name] = self._precompute_profile(entry, fluor_spectra)
            except Exception as e:
                logger.error(f'cache_all_af_profiles: failed for "{name}": {e}')

        logger.info(
            f'Controller: AF cache rebuilt — '
            f'{len(self.af_precomputed_cache)}/{len(af_profiles)} profiles cached.'
        )
        self._request_missing_envelopes()
        if not mismatched:
            return None
        logger.warning(f'cache_all_af_profiles: {mismatched} do not match the {fluor_spectra.shape[1]} detectors of the current spectra')
        names = ', '.join(f'"{name}"' for name in mismatched)
        return (f'These autofluorescence (AF) profiles were extracted with a different set of detectors '
                f'from the current spectral profiles ({fluor_spectra.shape[1]} detectors), so they are not '
                f'being used: {names}.\n\nThis happens when the fluorescence channels in use change after '
                f'the AF profiles were extracted. Extract them again in the AutoSpectral tab.')

    def _request_missing_envelopes(self):
        """
        Build, from its source sample, the negative envelope of every stored
        AF profile that has none it can keep current (envelope_builder): in a
        background thread when a Qt application runs, else at once. A profile
        whose source cannot be read is not tried again for this experiment.
        """
        from honeychrome.controller_components.autospectral_functions import envelope_needs_source
        from honeychrome.controller_components.spread_model import raw_layout

        af_profiles = self.experiment.process.get('af_profiles') or {}
        fluor_names = self._build_fluor_names()
        fluor_spectra = self._build_fluor_spectra()
        if not af_profiles or fluor_names is None or fluor_spectra is None or self.experiment_dir is None:
            return
        todo = {name: deepcopy(entry) for name, entry in af_profiles.items()
                if (str(self.experiment_dir), name) not in self._envelope_failed
                and envelope_needs_source(entry, fluor_names, fluor_spectra, self.experiment_dir)}
        if not todo:
            return
        try:
            layout = raw_layout(self)
        except Exception as e:
            logger.warning(f'AF envelope: channel layout unavailable ({e})')
            return
        job = {'experiment_dir': self.experiment_dir, 'profiles': todo, 'layout': layout,
               'fluor_names': list(fluor_names), 'fluor_spectra': np.array(fluor_spectra, dtype=np.float64)}
        if QCoreApplication.instance() is None:
            from honeychrome.controller_components.envelope_builder import build_envelopes
            built, failed = build_envelopes(job, lambda _text: None)
            self._on_envelopes_built(job, built, failed)
            return
        self.envelopeBuildRequested.emit(job)

    @Slot(object)
    def _start_envelope_job(self, job: dict):
        """Run an envelope job in a QThread; a request while one runs is repeated after it,
        one while a heavy job holds the gate after the gate is released."""
        if self._envelope_thread is not None:
            self._envelope_rerun = True
            return
        if self.job_gate.is_held():
            self.job_gate.when_free('AF envelopes', self._request_missing_envelopes)
            return
        from honeychrome.controller_components.envelope_builder import EnvelopeBuildWorker

        if self.bus:
            self.bus.statusMessage.emit('Building missing AF negative envelopes from their source samples...')
        self._envelope_thread = QThread()
        self._envelope_worker = EnvelopeBuildWorker(job)
        self._envelope_worker.moveToThread(self._envelope_thread)
        self._envelope_thread.started.connect(self._envelope_worker.run)
        self._envelope_worker.finished.connect(self._on_envelopes_built)
        self._envelope_worker.finished.connect(self._envelope_thread.quit)
        self._envelope_thread.finished.connect(self._envelope_thread.deleteLater)
        self._envelope_thread.finished.connect(self._on_envelope_thread_finished)
        self._envelope_thread.start()

    @Slot(object, object, object)
    def _on_envelopes_built(self, job: dict, built: dict, failed: dict):
        """Store envelopes built from source samples, re-cache those profiles and unmix again."""
        from honeychrome.controller_components.autospectral_functions import save_envelope_sample

        if job['experiment_dir'] != self.experiment_dir:
            return
        fluor_spectra = self._build_fluor_spectra()
        if fluor_spectra is None or not np.array_equal(fluor_spectra, job['fluor_spectra']):
            return
        af_profiles = self.experiment.process.get('af_profiles') or {}
        stored = []
        for name, (entry, sample) in built.items():
            profile = af_profiles.get(name)
            if profile is None or not np.array_equal(np.asarray(profile['spectra']),
                                                     np.asarray(job['profiles'][name]['spectra'])):
                continue
            try:
                save_envelope_sample(sample, self.experiment_dir, entry['unstained_file'])
            except OSError as e:
                logger.warning(f'AF envelope: subsample of {name} not saved ({e})')
                failed[name] = str(e)
                continue
            profile['envelope'] = entry
            self.cache_af_profile(name)
            stored.append(name)
        for name in failed:
            self._envelope_failed.add((str(self.experiment_dir), name))
        if stored:
            self.on_af_profiles_changed()
            if self.bus:
                self.bus.autoSaveRequested.emit()
        message = []
        if stored:
            message.append('AF negative envelope built from the source sample for ' + ', '.join(stored) + '.')
        if failed:
            message.append('No negative envelope for ' + ', '.join(failed) + ' (source sample not readable); '
                           'extract the profile again to add one.')
            logger.warning(' '.join(message[-1:]))
        if message and self.bus:
            self.bus.statusMessage.emit(' '.join(message))

    @Slot()
    def _on_envelope_thread_finished(self):
        self._envelope_thread = None
        self._envelope_worker = None
        if self._envelope_rerun:
            self._envelope_rerun = False
            self._request_missing_envelopes()


    def n_af_spectra(self) -> int | None:
        """Number of AF spectra across all of the experiment's AF profiles
        (the largest possible AF Index), or None when there are none."""
        profiles = self.experiment.process.get('af_profiles') or {}
        n = sum(len(p.get('spectra') or []) for p in profiles.values())
        return n or None

    def get_af_index_map_for_sample(self, sample_path) -> np.ndarray | None:
        """Experiment-wide AF Index of each row of the sample's combined AF
        library (see get_combined_af_spectra_for_sample), or None when the
        sample has no stored profile assigned."""
        if sample_path is None:
            return None
        profile_names = (
            self.experiment.samples
            .get('sample_af_profiles', {})
            .get(sample_path, [])
        )
        return af_index_lookup(self.experiment.process.get('af_profiles', {}), profile_names)

    def on_af_profiles_changed(self):
        """Bring AF-dependent state up to date after AF profiles are added or removed.

        The AF Index numbering spans every profile in the experiment, so the
        AF Index axis is resized to the new total, the current sample's AF
        matrices and unmixed data are rebuilt, and cached histograms are
        cleared so the plots regenerate.
        """
        transforms = self.experiment.cytometry.get('transforms')
        if sync_af_index_transform(transforms, self.n_af_spectra()) and self.unmixed_transformations:
            tr = self.unmixed_transformations.get(af_index_channel)
            if tr is not None:
                tr.scale_t = transforms[af_index_channel]['scale_t']
                tr.set_transform()
                if self.unmixed_gating is not None:
                    self.unmixed_gating.transformations[af_index_channel] = tr.xform
                self.calculate_lookup_tables(mode='unmixed')

        self.initialise_af_matrices()
        if self.raw_event_data is not None and self.transfer_matrix is not None:
            self.unmixed_event_data = self._apply_unmixing(self.raw_event_data)
        self.clear_data_for_cytometry_plots()
        self.initialise_data_for_cytometry_plots()

    def get_combined_af_spectra_for_sample(self, sample_path) -> np.ndarray | None:
        """
        Return the vertically concatenated AF spectra ndarray for sample_path,
        or None if no profiles are assigned or sample_path is None.
        """
        if sample_path is None:
            return None

        profile_names = (
            self.experiment.samples
            .get('sample_af_profiles', {})
            .get(sample_path, [])
        )
        if not profile_names:
            return None

        af_profiles = self.experiment.process.get('af_profiles', {})
        matrices = []
        for name in profile_names:
            entry = af_profiles.get(name)
            if entry is None:
                logger.warning(
                    f'get_combined_af_spectra_for_sample: profile "{name}" '
                    f'assigned to {sample_path} not found in af_profiles — skipping.'
                )
                continue
            matrices.append(np.array(entry['spectra']))

        if not matrices:
            return None

        return np.vstack(matrices)


    def _build_fluor_spectra(self) -> np.ndarray | None:
        """Build (n_fluors, n_channels) fluorophore spectra matrix from stored profiles."""
        profiles = self.experiment.process.get('profiles')
        spectral_model = self.experiment.process.get('spectral_model', [])
        if not profiles or not spectral_model:
            return None
        labels = [c['label'] for c in spectral_model]
        try:
            rows = [profiles[label] for label in labels if label in profiles]
            if not rows:
                return None
            return np.array(rows)
        except Exception as e:
            logger.error(f'_build_fluor_spectra failed: {e}')
            return None


    def _apply_unmixing(self, raw_event_data):
        """Apply unmixing — the experiment's method (unmix_method), else
        AF-corrected if matrices are set, otherwise plain OLS/WLS.

        Always returns the unmixed event array (same shape contract as before).
        As a side-effect, populates self.af_sidecar_data with a (n_cells, 2)
        array [af_scale, af_idx] when AF correction is active, or sets it to
        None when plain OLS is used.  Callers must not rely on af_sidecar_data
        until after this method returns.

        With the noise model or spectral variants as the method, the displayed
        sample is returned unmixed by per-cell AF (or from the display cache)
        and the method's result is swapped in from a background job
        (_start_method_job). Live data stays on per-cell AF; with the
        noise-aware AF abundance it takes the prior of the sample's AF
        reference until it has been recorded.
        """
        self._unmix_generation += 1
        live = self.live_sample_path is not None and self.current_sample_path == self.live_sample_path
        state = None if live else unmix_method.method_state(self)
        if state is not None:
            return self._apply_method_unmixing(raw_event_data, state)
        af = self._current_af_state(live=live)
        result = unmix_method.unmix(raw_event_data, self.transfer_matrix, self.experiment.settings,
                                    self._raw_fl_ids(), self.experiment.process.get('spillover'), af, None)
        self._set_unmixed_sidecar(result, af)
        return result['unmixed']

    def _current_af_state(self, live: bool = False) -> AFState | None:
        """
        The displayed sample's AF library as set by initialise_af_matrices,
        with its noise-aware AF posterior when that setting is in effect
        (``live``: the sample is being acquired, see af_posterior).
        """
        if self.af_precomputed is None or self.af_spectra is None:
            return None
        names = self.experiment.samples.get('sample_af_profiles', {}).get(self.current_sample_path, []) or []
        af = AFState(profile_names=tuple(names), precomputed=self.af_precomputed,
                     spectra=self.af_spectra, index_map=self.af_index_map)
        context = af_posterior.noise_context(self)
        if context is not None and self.current_sample_path is not None:
            af = context.attach(af, self.current_sample_path, live=live)
        return af

    def _log_ssc(self, raw_event_data, af) -> np.ndarray | None:
        """log SSC of the displayed events for a noise-aware AF posterior (None without one)."""
        if af is None or af.posterior is None:
            return None
        _raw = self.experiment.settings['raw']
        return af.posterior.log_ssc(raw_event_data, _raw.get('whitelisted_pnn') or _raw['event_channels_pnn'])

    def _raw_fl_ids(self) -> list:
        """Fluorescence channel positions in the (whitelisted) raw event columns."""
        _raw = self.experiment.settings['raw']
        pnn_raw = _raw.get('whitelisted_pnn') or _raw['event_channels_pnn']
        full_pnn_raw = _raw['event_channels_pnn']
        return [pnn_raw.index(full_pnn_raw[i]) for i in self.filtered_raw_fluorescence_channel_ids]

    def _set_unmixed_sidecar(self, result: dict, af):
        self.af_sidecar_data = None if af is None else np.column_stack(
            [result['af_scale'], np.asarray(result['af_idx'], dtype=np.float64)])

    def _apply_method_unmixing(self, raw_event_data, state):
        """_apply_unmixing with the experiment's method (see its docstring)."""
        af = self._current_af_state()
        key = self.current_sample_path
        fl_ids = self._raw_fl_ids()
        spillover = self.experiment.process.get('spillover')
        settings_ = self.experiment.settings
        method = state.effective_method(af, key)
        if method == unmix_method.R1:
            result = unmix_method.unmix(raw_event_data, self.transfer_matrix, settings_, fl_ids, spillover, af,
                                        state, key)
            self._set_unmixed_sidecar(result, af)
            return result['unmixed']

        sample_file = None if key is None or self.experiment_dir is None else Path(self.experiment_dir) / key
        cache_key = (unmix_method.display_cache_key(state, key, af, raw_event_data, fl_ids, sample_file)
                     if self.experiment_dir is not None else None)
        if cache_key:
            cached = unmix_method.load_display_cache(self.experiment_dir, cache_key, len(raw_event_data),
                                                     len(state.fluor_names))
            if cached is not None:
                result = unmix_method.assemble(raw_event_data, self.transfer_matrix, settings_, cached, spillover, af)
                self._set_unmixed_sidecar(result, af)
                logger.info('Controller: %s from the unmixing cache for %s', method, key)
                return result['unmixed']

        log_ssc = self._log_ssc(raw_event_data, af)
        job = {'generation': self._unmix_generation, 'raw': raw_event_data, 'state': state, 'af': af,
               'sample_key': key, 'fl_ids': fl_ids, 'method': method, 'cache_key': cache_key,
               'experiment_dir': self.experiment_dir, 'log_ssc': log_ssc}
        if not self.progressive_unmixing or QCoreApplication.instance() is None:
            fl = unmix_method.unmix_fluorescence(raw_event_data[:, fl_ids], state, af, key, method, log_ssc=log_ssc)
            if cache_key:
                unmix_method.store_display_cache(self.experiment_dir, cache_key, fl)
            result = unmix_method.assemble(raw_event_data, self.transfer_matrix, settings_, fl, spillover, af)
            self._set_unmixed_sidecar(result, af)
            return result['unmixed']

        result = unmix_method.unmix(raw_event_data, self.transfer_matrix, settings_, fl_ids, spillover, af,
                                    state, key, force_r1=True)
        self._set_unmixed_sidecar(result, af)
        self.methodUnmixRequested.emit(job)
        return result['unmixed']

    @Slot(object)
    def _start_method_job(self, job: dict):
        """Run a display job in a QThread; one at a time, the latest request kept waiting."""
        if job['generation'] != self._unmix_generation:
            return
        if self._method_thread is not None:
            self._method_job_pending = job
            return
        if self.job_gate.is_held():
            self.job_gate.when_free('display unmixing', lambda: self._start_method_job(job))
            if self.bus:
                label = unmix_method.method_label(job['method'], job['state'].prior_lambda)
                self.bus.statusMessage.emit(f'Showing per-cell AF; unmixing with the {label} waits for '
                                            f'{self.job_gate.holder[0]}.')
            return
        from honeychrome.controller_components.method_unmix_worker import MethodUnmixWorker

        if self.bus:
            label = unmix_method.method_label(job['method'], job['state'].prior_lambda)
            self.bus.statusMessage.emit(f'Showing per-cell AF; unmixing with the {label} in the background...')
        self._method_thread = QThread()
        self._method_worker = MethodUnmixWorker(job)
        self._method_worker.moveToThread(self._method_thread)
        self._method_thread.started.connect(self._method_worker.run)
        self._method_worker.finished.connect(self._on_method_job_finished)
        self._method_worker.error.connect(self._on_method_job_error)
        self._method_worker.finished.connect(self._method_thread.quit)
        self._method_worker.error.connect(self._method_thread.quit)
        self._method_thread.finished.connect(self._method_thread.deleteLater)
        self._method_thread.finished.connect(self._on_method_thread_finished)
        self._method_thread.start()

    def _method_job_current(self, job: dict) -> bool:
        return (job['generation'] == self._unmix_generation and self.raw_event_data is job['raw']
                and self.experiment_dir == job['experiment_dir'] and self.transfer_matrix is not None)

    @Slot(object, object)
    def _on_method_job_finished(self, job: dict, fl_result: dict):
        if not self._method_job_current(job):
            return
        if QGuiApplication.overrideCursor() is not None or QGuiApplication.modalWindow() is not None:
            # a busy-cursor operation (e.g. load_sample) is still filling the plots, or a
            # modal dialog is open: a busy-cursor job started inside the dialog's event
            # loop would make it drop behind the main window
            QTimer.singleShot(100, lambda: self._on_method_job_finished(job, fl_result))
            return
        self._show_method_result(job, fl_result)

    @with_busy_cursor
    def _show_method_result(self, job: dict, fl_result: dict):
        """Swap a finished background unmixing into the display and recalculate the
        plots in a worker thread, so the window keeps repainting meanwhile."""
        af = job['af']
        result = unmix_method.assemble(self.raw_event_data, self.transfer_matrix, self.experiment.settings,
                                       fl_result, self.experiment.process.get('spillover'), af)
        self.unmixed_event_data = result['unmixed']
        self._set_unmixed_sidecar(result, af)
        self.clear_data_for_cytometry_plots()
        self.initialise_data_for_cytometry_plots()
        if self.bus:
            label = unmix_method.method_label(job['method'], job['state'].prior_lambda)
            self.bus.statusMessage.emit(f'Showing {self.current_sample_path} unmixed with the {label}.')

    @Slot(object, str)
    def _on_method_job_error(self, job: dict, msg: str):
        if self.bus and self._method_job_current(job):
            self.bus.statusMessage.emit(f'Background unmixing failed ({msg}); showing per-cell AF.')

    @Slot()
    def _on_method_thread_finished(self):
        self._method_thread = None
        self._method_worker = None
        pending, self._method_job_pending = self._method_job_pending, None
        if pending is not None:
            self._start_method_job(pending)

    def refresh_unmixing(self):
        """Unmix the displayed sample again after the unmixing method changed."""
        if self.raw_event_data is not None and self.transfer_matrix is not None:
            self.unmixed_event_data = self._apply_unmixing(self.raw_event_data)
            self.clear_data_for_cytometry_plots()
            self.initialise_data_for_cytometry_plots()

    @Slot(str, str)
    def new_sample(self, sample_name, sample_type):
        if sample_type == 'single_stain_controls':
            directory = self.experiment.settings['raw']['single_stain_controls_subdirectory']
        elif sample_type:
            directory = sample_type
        else:
            directory = self.experiment.settings['raw']['raw_samples_subdirectory']

        sample_rel_path = (Path(directory) / sample_name).with_suffix('.fcs')

        if (self.experiment_dir / sample_rel_path).exists():
            if self.bus:
                self.bus.warningMessage.emit(f'{str(sample_rel_path)} already exists.')
        else:
            self.current_sample_path = str(sample_rel_path)

            (self.experiment_dir / sample_rel_path).parent.mkdir(parents=True, exist_ok=True)

            # define empty sample and save
            self.current_sample = Sample(np.array([]), sample_id=sample_name, channel_labels=self.experiment.settings['raw']['event_channels_pnn'])
            self.current_sample.metadata['tubename'] = sample_name
            self.current_sample.export(self.experiment_dir / self.current_sample_path, source='raw', include_metadata=True)

            # update experiment file samples list
            if sample_type == 'single_stain_controls':
                self.experiment.samples['single_stain_controls'] += [self.current_sample_path]
            self.experiment.samples['all_samples'][self.current_sample_path] = sample_name
            self.experiment.samples['all_sample_nevents'][self.current_sample_path] = 0
            self.experiment.save()

            # initialise histograms and statistics
            self.load_sample(self.current_sample_path)

            if self.bus is not None:
                self.bus.sampleTreeUpdated.emit()
                self.bus.selectSample.emit(self.current_sample_path)
                # self.bus.selectSample.emit(str(Path(self.current_sample_path).relative_to(self.experiment_dir)))

    def batch_new_samples(self, sample_list, n_columns):
        if n_columns == 1:
            sample_dir = None
            for sample in sample_list:
                self.new_sample(sample, sample_dir)

        if n_columns == 2:
            for sample in sample_list:
                if sample[0].lower() in ['single_stain_controls', 'single stain controls']:
                    self.new_sample(sample[1], 'single_stain_controls')
                else:
                    sample_dir = Path(self.experiment.settings['raw']['raw_samples_subdirectory']) / sample[0]
                    (self.experiment_dir / sample_dir).mkdir(parents=True, exist_ok=True)
                    self.new_sample(sample[1], sample_dir)

        if n_columns == 3:
            for sample in sample_list:
                if sample[1].lower() in ['single_stain_controls', 'single stain controls']:
                    self.new_sample(sample[2], 'single_stain_controls')
                else:
                    sample_dir = Path(self.experiment.settings['raw']['raw_samples_subdirectory']) / sample[0] / sample[1]
                    (self.experiment_dir / sample_dir).mkdir(parents=True, exist_ok=True)
                    self.new_sample(sample[2], sample_dir)

    def _load_capped_preview(self, sample_full_path, whitelisted_pnn):
        """Stream a capped random subset of a large FCS file; None means use the full loader.

        Streaming preview based on Joan Escrivà Font's pull request #16.
        """
        cap = settings.max_display_events
        if not cap:
            return None
        try:
            metadata = read_preview_metadata(sample_full_path)
            if metadata.event_count <= cap:
                return None
            return load_fcs_preview(sample_full_path, cap, whitelisted_pnn or None, metadata)
        except Exception as e:
            logger.info('load_sample: streaming preview unavailable (%s); reading full file', e)
            return None

    def load_sample(self, sample_path):
        """Load a sample for display. The busy cursor keeps the window responsive
        during a load, so another sample can be selected meanwhile (for example by
        arrowing through the sample list). Such a request waits, and only the most
        recent one is loaded once the running load finishes, so two loads never
        write to the plot data at the same time."""
        while True:
            if not self._sample_load_lock.acquire(blocking=False):
                self._pending_sample_path = sample_path
                return
            try:
                self._load_sample(sample_path)
            finally:
                self._sample_load_lock.release()
            sample_path, self._pending_sample_path = self._pending_sample_path, None
            if sample_path is None:
                return

    @with_busy_cursor
    def _load_sample(self, sample_path):
        logger.info(f'Controller: loading sample {sample_path}')
        whitelisted_pnn = self.experiment.settings['raw'].get('whitelisted_pnn')
        check_pnn = whitelisted_pnn or self.experiment.settings['raw']['event_channels_pnn']
        try:
            matches = check_fcs_matches_experiment(self.experiment_dir / sample_path, check_pnn, self.experiment.settings['raw']['magnitude_ceiling'])
        except OSError as e:
            logger.warning(f'Controller: could not read sample {sample_path} ({e})')
            if self.bus:
                self.bus.warningMessage.emit(f'Could not read {sample_path}: {e.strerror or e}. '
                                             f'Check that the drive holding this experiment is connected.')
            return
        if matches:
            self.current_sample_path = sample_path
            preview = None
            if self.current_sample_path != self.live_sample_path:
                preview = self._load_capped_preview(self.experiment_dir / sample_path, whitelisted_pnn)
            if preview is not None:
                self.current_sample, self.raw_event_data = preview
                n_events = self.current_sample.event_count
                logger.info('load_sample: streamed display events %d of %d', len(self.raw_event_data), n_events)
            else:
                self.current_sample = sample_from_fcs(self.experiment_dir / self.current_sample_path, self.bus)

            if self.current_sample_path == self.live_sample_path:
                self.raw_event_data, n_events = self.copy_live_data(extent='update')
            elif preview is None:
                try:
                    self.raw_event_data = self.current_sample.get_events(
                        source='raw', col_order=whitelisted_pnn
                    )
                except (KeyError, ValueError) as e:
                    logger.warning(
                        'load_sample: col_order get_events failed (%s) — reading all channels', e
                    )
                    self.raw_event_data = self.current_sample.get_events(source='raw')
                n_events = self.current_sample.event_count
                if np.any(np.isnan(self.raw_event_data)):
                    n_nan = int(np.isnan(self.raw_event_data).sum())
                    logger.warning('load_sample: %d NaN values in raw event data — replacing with 0', n_nan)
                    self.raw_event_data = np.where(np.isnan(self.raw_event_data), 0.0, self.raw_event_data)
                logger.debug('load_sample: raw_event_data shape %s', self.raw_event_data.shape)

                # Display cap — applied before unmixing so both arrays are consistently capped.
                _cap = settings.max_display_events
                if _cap and len(self.raw_event_data) > _cap:
                    _rng = np.random.default_rng(seed=42)
                    _idx = np.sort(_rng.choice(len(self.raw_event_data), _cap, replace=False))
                    self.raw_event_data = self.raw_event_data[_idx]
                    logger.info('load_sample: capped display events %d → %d', n_events, _cap)
                logger.debug('load_sample: raw_event_data shape %s', self.raw_event_data.shape)

            # apply spectral unmixing and compensation if defined
            if self.experiment.process['unmixing_matrix'] is not None and self.raw_event_data is not None and self.raw_event_data.size > 0:
                profiles_assigned = bool(
                    self.experiment.samples
                    .get('sample_af_profiles', {})
                    .get(sample_path)
                )
                self.initialise_af_matrices()
                if profiles_assigned and self.af_precomputed is None:
                    # Cache is still being built on the background thread
                    # (spectral process was just refreshed). AF correction
                    # will be active on the next load — reload once ready.
                    if self.bus:
                        self.bus.statusMessage.emit(
                            'AF matrices not yet cached — loaded with standard OLS. '
                            'Reload sample once caching completes.'
                        )
                self.unmixed_event_data = self._apply_unmixing(self.raw_event_data)

            if self.bus:
                self.bus.statusMessage.emit(f'Loaded sample {self.current_sample_path}: {n_events} events.')
                # self.bus.statusMessage.emit(f'{str(Path(self.current_sample_path).relative_to(self.experiment_dir))}: {n_events} events.')

            self.clear_data_for_cytometry_plots()
            self.initialise_data_for_cytometry_plots()
        else:
            if self.bus:
                self.bus.openImportFCSWidget.emit(True)
                QTimer.singleShot(500, lambda: self.bus.statusMessage.emit(f'Failed to load sample.'))

    @Slot()
    def reset_axes_reload_sample(self):
        logger.info(f"Controller: reloading sample")
        self.reset_axes_transforms_all()
        if self.current_sample_path:
            self.load_sample(self.current_sample_path)
            if self.bus:
                self.bus.statusMessage.emit(f'Axes reset, reloaded sample {self.current_sample_path}')

    def unload_sample(self):
        self.current_sample_path = None
        self.current_sample = None
        self.raw_event_data = None
        self.unmixed_event_data = None
        self.af_sidecar_data = None
        self.clear_data_for_cytometry_plots()
        self.initialise_data_for_cytometry_plots()
        logger.info(f"Controller: unloaded sample")

    def _reapply_fine_tuning_impl(self):
        self.initialise_transfer_matrix()
        if self.raw_event_data is not None:
            self.initialise_af_matrices()
            self.unmixed_event_data = self._apply_unmixing(self.raw_event_data)
            self.clear_data_for_cytometry_plots()
            self.initialise_data_for_cytometry_plots()

    # added with busy cursor since with AF integration this may be noticeable
    # only call this decorated entry point from the main thread (e.g. direct
    # UI callbacks). Anything already running inside another @with_busy_cursor
    # worker thread (e.g. initialise_ephemeral_data) must call
    # _reapply_fine_tuning_impl() directly — see note there.
    @with_busy_cursor
    def reapply_fine_tuning(self):
        self._reapply_fine_tuning_impl()


    @Slot()
    def find_and_connect_instrument(self):
        self.pipe_connection_instrument.send({'command': 'find_and_connect'})
        response = self.pipe_connection_instrument.recv()

        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

    @Slot()
    def get_connected_device_name(self):
        self.pipe_connection_instrument.send({'command': 'get_connected_device_name'})
        response = self.pipe_connection_instrument.recv()
        self.device_name = response['message']['device_name']

        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

        return self.device_name

    @Slot(int)
    def set_sample_pump_flow_rate(self, value):
        # self.pipe_connection_instrument.send({'command': 'set_sample_flow_rate', 'data': {'steps_per_microlitre': value}})
        self.sample_flow_rate = float(value)
        self.pipe_connection_instrument.send({'command': 'set_sample_flow_rate', 'data': {'sample_flow_rate': self.sample_flow_rate, 'steps_per_microlitre': settings.sample_pump_steps_per_microlitre_retrieved}})
        response = self.pipe_connection_instrument.recv()

        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

    @Slot(int)
    def set_sample_pump_steps_per_microlitre(self, value):
        self.pipe_connection_instrument.send({'command': 'set_sample_flow_rate', 'data': {'sample_flow_rate': self.sample_flow_rate, 'steps_per_microlitre': value}})
        response = self.pipe_connection_instrument.recv()

        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

    @Slot(dict)
    def config_peak_detection(self, params):
        # save peak detection channel and threshold
        settings.instrument_settings.value("peak_detection_channel", params['peak_detection_channel'])
        threshold_retrieved = settings.instrument_settings.value("threshold", params['threshold'], type=int)
        self.peak_detection_threshold = threshold_retrieved

        # send to analyser
        self.pipe_connection_analyser.send({'command': 'configure', 'data': params})
        response = self.pipe_connection_analyser.recv()
        logger.info(response)

        # send to instrument
        self.pipe_connection_instrument.send({'command': 'set_instrument_state', 'data': {'trigger': params}})
        response = self.pipe_connection_instrument.recv()
        logger.info(response)

    @Slot()
    def initialise_instrument(self):
        self.pipe_connection_instrument.send({'command': 'initialise'})
        response = self.pipe_connection_instrument.recv()

        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

    @Slot()
    def is_instrument_initialised(self):
        self.pipe_connection_instrument.send({'command': 'is_initialised'})
        response = self.pipe_connection_instrument.recv()

        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

        return response['message']['initialised']


    @Slot()
    def start_acquisition(self):
        # set live sample, switch current sample to live sample, prepare hists and stats
        if not self.current_sample or self.current_sample and self.current_sample.event_count != 0:
            # think of a name
            n = 0
            while True:
                n += 1
                sample_name = f'Sample{n}'
                if sample_name not in self.experiment.samples['all_samples'].values():
                    break
            # create sample in raw samples directory
            self.new_sample(sample_name, '')

        self.stop_live_data_processing.clear()
        self.live_sample_path = self.current_sample_path
        self.load_sample(self.live_sample_path) # this sets off thread for update_hists_and_stats through initialise_data_for_cytometry_plots call

        # start acquisition on instrument
        self.pipe_connection_instrument.send({'command': 'start_acquisition'})
        response = self.pipe_connection_instrument.recv()
        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

        # start analyser (flush cache and start analysing incoming traces and producing events)
        self.pipe_connection_analyser.send({'command': 'start'})
        response = self.pipe_connection_analyser.recv()
        logger.info(response)


    @Slot()
    def stop_acquisition(self):
        # stop instrument
        self.pipe_connection_instrument.send({'command': 'stop_acquisition'})
        response = self.pipe_connection_instrument.recv()
        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

        # stop analyser
        self.pipe_connection_analyser.send({'command': 'stop'})
        response = self.pipe_connection_analyser.recv()
        logger.info(response)

        # stop live update thread
        self.stop_live_data_processing.set()
        logger.info('Controller: waiting until live data processing is complete')
        time.sleep(0.25)
        if self.thread:
            self.thread.join()

        # save sample, load sample
        self.raw_event_data, _ = self.copy_live_data(extent='all')
        if self.raw_event_data is not None:
            self.current_sample_path = self.live_sample_path
            self.live_sample_path = None
            sample_name = Path(self.current_sample_path).stem
            self.current_sample = Sample(self.raw_event_data, sample_id=sample_name, channel_labels=self.experiment.settings['raw']['event_channels_pnn'])
            self.current_sample.metadata['tubename'] = sample_name
            self.current_sample.metadata['flow_rate'] = str(self.sample_flow_rate)
            self.current_sample.export(self.experiment_dir / self.current_sample_path, source='raw', include_metadata=True)
            self.load_sample(self.current_sample_path)
        else:
            if self.bus:
                self.bus.statusMessage.emit(f'No data acquired')

        # empty oscilloscope traces queue
        removed = empty_queue_until_stable(self.oscilloscope_traces_queue)
        logger.info(f"Controller: emptied oscilloscope traces queue ({removed} traces)")

        # update experiment file samples list
        self.experiment.samples['all_sample_nevents'][self.current_sample_path] = self.current_sample.event_count
        self.experiment.save()
        if self.bus is not None:
            self.bus.sampleTreeUpdated.emit()

    @Slot()
    def restart_acquisition(self):
        logger.info('Controller: restarting acquisition')

        # stop analyser
        self.pipe_connection_analyser.send({'command': 'stop'})
        response = self.pipe_connection_analyser.recv()
        logger.info(response)

        # stop live update thread
        self.stop_live_data_processing.set()
        logger.info('Controller: waiting until live data processing is complete')
        time.sleep(0.25)
        if self.thread:
            self.thread.join()
        self.stop_live_data_processing.clear()

        # start analyser
        self.pipe_connection_analyser.send({'command': 'start'})
        response = self.pipe_connection_analyser.recv()
        logger.info(response)

        # copy live data and reinitialise
        self.raw_event_data, n_new_events = self.copy_live_data(extent='all')
        self.clear_data_for_cytometry_plots()
        self.initialise_data_for_cytometry_plots()

    @Slot()
    def flush_sip(self):
        # send flush command and wait for response
        self.pipe_connection_instrument.send({'command': 'flush_sip'})
        response = self.pipe_connection_instrument.recv()
        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

    @Slot()
    def backflush_sip(self):
        # send backflush command and wait for response
        self.pipe_connection_instrument.send({'command': 'backflush_sip'})
        response = self.pipe_connection_instrument.recv()
        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

    @Slot(str, int)
    def on_gain_change(self, ch_name, value):
        # store value in instrument settings
        s = settings.instrument_settings
        s.beginGroup('dac_channels')
        s.beginGroup(ch_name)
        s.setValue("bias", value)
        s.endGroup()
        s.endGroup()

        # send set_gain command and wait for response
        self.pipe_connection_instrument.send({'command': 'set_gain', 'data': {ch_name: value}})
        response = self.pipe_connection_instrument.recv()
        logger.info(response)
        if self.bus:
            self.bus.statusMessage.emit(f'{response['source']} {response['status']}: {response['message']}')

    def quit_instrument_quit_analyser(self):
        self.pipe_connection_analyser.send({'command': 'quit'})  # quit analyser
        response = self.pipe_connection_analyser.recv()
        logger.info(response)

        self.pipe_connection_instrument.send({'command': 'quit'})  # quit instrument
        response = self.pipe_connection_instrument.recv()
        logger.info(response)

    def copy_live_data(self, extent='all'):
        with self.index_head_events_cache.get_lock():
            events_head = self.index_head_events_cache.value
        with self.index_tail_events_cache.get_lock():
            events_tail = self.index_tail_events_cache.value  # read only here - this is updated by trace analyser process

        n_new_events = events_tail - events_head

        if extent == 'all':
            start = 0
        else:  # extent == 'update'
            start = events_head

        if events_tail > start:
            with self.events_cache_lock:
                logger.info(f'Controller: copying live data {[start, events_tail]}')
                data = self.events_cache[start:events_tail, :].astype(np.float64)
                data[:,self.experiment.settings['raw']['time_channel_id']] /= 1000 #convert to seconds

            # update head of traces cache and tail of events cache
            events_head_new = events_tail
            logger.info(f'Controller: processed {n_new_events} events (events cache head:{events_head}, tail:{events_tail})')

            with self.index_head_events_cache.get_lock():
                self.index_head_events_cache.value = events_head_new
        else:
            data = None
            logger.info(f'Controller: awaiting events (events cache head:{events_head}, tail:{events_tail})')

        return data, n_new_events

    @Slot(str)
    def set_mode(self, tab_name):
        """Make a tab current and calculate its plots if they are missing.

        The tab is set here, in the calling thread, and the calculation is given
        that tab's own data. The busy cursor still lets clicks through, so another
        tab can be opened before the calculation ends: the last one opened stays
        current, and the calculation finishes for the tab it was started for.
        """
        # select set of plots: raw, process or unmixed
        logger.info(f"Controller: set mode to {tab_name}")
        outer_switch = self.mode_switch_in_progress
        self.mode_switch_in_progress = True
        try:
            if tab_name == 'Raw Data':
                self.current_mode = 'raw'
                self.data_for_cytometry_plots = self.data_for_cytometry_plots_raw
            elif tab_name == 'Spectral Process':
                self.current_mode = 'process'
                self.data_for_cytometry_plots_process['histograms'] = self.data_for_cytometry_plots_unmixed['histograms']
                self.data_for_cytometry_plots_process['statistics'] = self.data_for_cytometry_plots_unmixed['statistics']
                self.data_for_cytometry_plots = self.data_for_cytometry_plots_process
            elif tab_name == 'Unmixed Data':
                self.current_mode = 'unmixed'
                self.data_for_cytometry_plots = self.data_for_cytometry_plots_unmixed
            elif tab_name == 'Simple Stats':
                self.current_mode = 'statistics'
                self.data_for_cytometry_plots = self.data_for_cytometry_plots_unmixed
            else:
                # catch all for plugin tabs
                self.current_mode = tab_name
                self.data_for_cytometry_plots = None
                return

            self._calculate_mode_data(self.data_for_cytometry_plots, self.current_mode)
        finally:
            self.mode_switch_in_progress = outer_switch

    @with_busy_cursor
    def _calculate_mode_data(self, data, mode):
        self.initialise_data_for_cytometry_plots(data=data, mode=mode)

    def clear_data_for_cytometry_plots(self):
        for data in [self.data_for_cytometry_plots_raw, self.data_for_cytometry_plots_process, self.data_for_cytometry_plots_unmixed]:
            data['histograms'] = []
            data['statistics'] = {}

    def initialise_data_for_cytometry_plots(self, force_recalc_histograms=False, data=None, mode=None):
        # called on tab change (set mode), load sample, reset axes transforms all, refresh spectral process, initalise nxn grid
        # calc all hists and stats if they do not already exist or force not set
        # force only necessary for reset axes transforms all and refresh spectral process

        # the current tab's data unless another is given, and one reference for the
        # whole call (see calc_hists_and_stats)
        if data is None:
            data = self.data_for_cytometry_plots
            mode = self.current_mode
        if data:
            # make sure data for cytometry plots is pointing at correct data
            bead_samples = set(self.experiment.samples.get('bead_samples', []))
            self.data_for_cytometry_plots_raw.update({'event_data': self.raw_event_data, 'sample_id': self.current_sample_path, 'bead_samples': bead_samples})
            self.data_for_cytometry_plots_process.update({'event_data': self.unmixed_event_data, 'sample_id': self.current_sample_path, 'bead_samples': bead_samples})
            self.data_for_cytometry_plots_unmixed.update({'event_data': self.unmixed_event_data, 'sample_id': self.current_sample_path, 'bead_samples': bead_samples})

            # recalculate everything if it isn't already present
            if force_recalc_histograms or not data['statistics'] or not data['histograms']:
                if self.bus:
                    self.bus.statusMessage.emit(f'Initialising plots and gating statistics...')

                # for default transformations, set limits to observed data
                if data['event_data'] is not None and len(data['event_data']):
                    if self.current_sample_path != self.live_sample_path:
                        for label in (data['transformations'] or {}):
                            transformation = data['transformations'][label]
                            if transformation.id == 'default':
                                index = data['pnn'].index(label)
                                upper_limit = max(data['event_data'][:, index]) * 1.05
                                transformation.set_transform(limits=[0, upper_limit])

                # Refresh every gate whose geometry can vary by sample.
                self.apply_custom_sample_gates(scope=mode)

                data['statistics'] = initialise_stats(data['gating'])
                data['histograms'] = initialise_hists(data['plots'], data)

                # initialise plots
                if self.bus and data['plots']:
                    self.bus.statusMessage.emit(f'Calculating {len(data['plots'])} histograms...')
                self.calc_hists_and_stats(status_message_signal=(self.bus.statusMessage if self.bus else None), data=data, mode=mode)

                # refresh custom-gate highlighting on current tabs for this sample
                self.refresh_custom_gates_on_current_tab_for_current_sample(scope=mode)

                logger.info(f'Controller: prepared hists and stats, mode: {mode}')


                if self.bus:
                    self.bus.statusMessage.emit(f'Ready.')

                # then if sample is live, start thread to calc hist and stats on updates... or calc once only
                if not self.stop_live_data_processing.is_set() and self.current_sample_path == self.live_sample_path:
                    # start live update thread
                    self.thread = threading.Thread(target=self.update_hists_and_stats, args=(), daemon=True)
                    self.thread.start()

    @with_busy_cursor
    @Slot()
    def reinitialise_data_for_process_plots(self):
        if self.current_mode == 'process':
            self.data_for_cytometry_plots.update({'event_data': self.unmixed_event_data})
            self.data_for_cytometry_plots['histograms'] = initialise_hists(self.data_for_cytometry_plots['plots'], self.data_for_cytometry_plots)
            self.calc_hists_and_stats()
            logger.info('Controller: prepared hists for process plots')

    @Slot(str, str)
    def create_new_plot(self, channel_x, channel_y):
        pnn = self.data_for_cytometry_plots['pnn']
        plots = self.data_for_cytometry_plots['plots']
        if channel_x in pnn and channel_y in pnn and channel_x != channel_y: # 2d hist
            new_plot = {'type': 'hist2d', 'channel_x': channel_x, 'channel_y': channel_y, 'source_gate': 'root', 'child_gates': []}
        elif channel_x in pnn and (channel_y == 'Count' or channel_y == channel_x or channel_y is None): # 1d hist
            new_plot = {'type': 'hist1d', 'channel_x': channel_x, 'source_gate': 'root', 'child_gates': []}
        else: # ribbon
            new_plot = {'type': 'ribbon', 'source_gate': 'root', 'child_gates': [], 'width': 3}
        plots.append(new_plot)
        if self.bus is not None:
            self.bus.showNewPlot.emit(self.current_mode)
            logger.info(f'Controller: signal emitted showNewPlot for plot={len(plots)-1}')

        self.data_for_cytometry_plots['histograms'] += initialise_hists([new_plot], self.data_for_cytometry_plots)
        indices_plots_to_calculate = [len(plots)-1]
        self.calc_hists_and_stats(indices_plots_to_calculate=indices_plots_to_calculate)

        logger.info(f'Controller: created plot {new_plot}')


    @Slot(str, int)
    def change_plot(self, mode, n_in_plot_sequence):
        if mode == self.current_mode:
            if n_in_plot_sequence >= len(self.data_for_cytometry_plots['plots']):
                logger.warning(f'Controller: change_plot ignored for plot {n_in_plot_sequence}; '
                               f'{len(self.data_for_cytometry_plots["plots"])} plots in {mode}')
                return
            plots_to_recalculate = [self.data_for_cytometry_plots['plots'][n_in_plot_sequence]]
            hist = initialise_hists(plots_to_recalculate, self.data_for_cytometry_plots)[0]
            self.data_for_cytometry_plots['statistics'] = initialise_stats(self.data_for_cytometry_plots['gating'])
            if n_in_plot_sequence < len(self.data_for_cytometry_plots['histograms']):
                self.data_for_cytometry_plots['histograms'][n_in_plot_sequence] = hist
            else:
                self.data_for_cytometry_plots['histograms'].append(hist)

            self.calc_hists_and_stats(indices_plots_to_calculate=[n_in_plot_sequence])
            logger.info(f'Controller: changed plot {n_in_plot_sequence}')

    @Slot(str)
    def recalc_after_axis_transform(self, channel):
        # recalculate histograms, gates and stats
        # which plots have changed?
        indices_plots_to_recalculate = []
        child_gates = []
        for n, plot in enumerate(self.data_for_cytometry_plots['plots']):
            if plot['type'] == 'hist1d':
                if channel == plot['channel_x']:
                    indices_plots_to_recalculate.append(n)
                    child_gates += plot['child_gates']
            elif plot['type'] == 'hist2d':
                if channel == plot['channel_x'] or channel == plot['channel_y']:
                    indices_plots_to_recalculate.append(n)
                    child_gates += plot['child_gates']
            else:  # 'ribbon' # only recalculate if we are actually adjusting the ribbon transform
                if channel == 'ribbon':
                    indices_plots_to_recalculate.append(n)
        gates_to_recalculate = with_dependents(self.data_for_cytometry_plots['gating'], child_gates)

        plots_to_recalculate = [self.data_for_cytometry_plots['plots'][n] for n in indices_plots_to_recalculate]
        hists = initialise_hists(plots_to_recalculate, self.data_for_cytometry_plots)
        for m, n in enumerate(indices_plots_to_recalculate):
            self.data_for_cytometry_plots['histograms'][n] = hists[m]

        if gates_to_recalculate:
            self.data_for_cytometry_plots['statistics'] = initialise_stats(self.data_for_cytometry_plots['gating'])
        self.calc_hists_and_stats(gates_to_calculate=gates_to_recalculate, indices_plots_to_calculate=indices_plots_to_recalculate)
        logger.info(f'Controller: plots recalculated {indices_plots_to_recalculate}')
        logger.info(f'Controller: gates recalculated {gates_to_recalculate}')
        # todo update all child gates too, perhaps within cytometryplotwidget

    @Slot(list)
    def reset_axes_transforms(self, channels):
        if self.current_mode in ('raw',):
            settings = self.experiment.settings['raw']
        elif self.current_mode in ('process', 'unmixed', 'statistics'):
            settings = self.experiment.settings['unmixed']
        else:
            settings = None
        if not settings or not settings.get('event_channels_pnn'):
            return

        transforms = assign_default_transforms(settings, channels=channels,
                                               n_af_spectra=self.n_af_spectra())
        transformations = generate_transformations(transforms)

        for channel in channels:
            # for default transformations, set limits to observed data
            if self.current_sample_path != self.live_sample_path:
                if transformations[channel].id == 'default':
                    if self.data_for_cytometry_plots['event_data'] is not None:
                        index = self.data_for_cytometry_plots['pnn'].index(channel)
                        if len(self.data_for_cytometry_plots['event_data'][:, index]) > 0:
                            upper_limit = max(self.data_for_cytometry_plots['event_data'][:, index]) * 1.05
                        else:
                            upper_limit = settings['default_ceiling']
                        transformations[channel].set_transform(limits=[0, upper_limit])

            self.data_for_cytometry_plots['transformations'][channel] = transformations[channel]
            self.recalc_after_axis_transform(channel)
        logger.info(f'Controller: channels reset {channels}')

    def reset_axes_transforms_all(self):
        # currently used only for changing default range in experiment settings
        settings = self.experiment.settings['raw']
        raw_channels = settings.get('whitelisted_pnn') or settings['event_channels_pnn']
        transforms = assign_default_transforms(settings, channels=raw_channels)
        transformations = generate_transformations(transforms)
        self.raw_transformations.update(transformations)

        if self.experiment.process['unmixing_matrix']:
            settings = self.experiment.settings['unmixed']
            transforms = assign_default_transforms(settings, n_af_spectra=self.n_af_spectra())
            transformations = generate_transformations(transforms)
            self.unmixed_transformations.update(transformations)

        self.initialise_data_for_cytometry_plots(force_recalc_histograms=True) #todo check: does this reset all axes in all plots?

    def update_hists_and_stats(self):
        # update thread, calculate hists and stats
        logger.info('Controller: live update hists and stats started')
        last_update_time = time.perf_counter()
        while True:
            if self.stop_live_data_processing.is_set() or self.current_sample_path != self.live_sample_path:
                logger.info('Controller: live update hists and stats stopped')
                break

            # copy live data
            self.raw_event_data, n_new_events = self.copy_live_data(extent='update')
            if self.current_mode == 'raw':
                self.data_for_cytometry_plots['event_data'] = self.raw_event_data

            # apply spectral unmixing and compensation if defined
            elif self.current_mode != 'raw' and self.experiment.process['unmixing_matrix'] is not None:
                self.unmixed_event_data = apply_transfer_matrix(self.transfer_matrix, self.raw_event_data)
                self.data_for_cytometry_plots['event_data'] = self.unmixed_event_data

            # for Time transformation, set limits to observed data
            if self.data_for_cytometry_plots and self.data_for_cytometry_plots['event_data'] is not None and len(self.data_for_cytometry_plots['event_data']):
                transformation = self.data_for_cytometry_plots['transformations']['Time']
                index = self.data_for_cytometry_plots['pnn'].index('Time')
                upper_limit = self.data_for_cytometry_plots['event_data'][-1, index]
                if upper_limit > transformation.limits[1]:
                    transformation.set_transform(limits=[0, upper_limit * 2])

                    # copy live data - this time everything, in order to be able to replot
                    self.raw_event_data, n_new_events = self.copy_live_data(extent='all')
                    if self.current_mode == 'raw':
                        self.data_for_cytometry_plots['event_data'] = self.raw_event_data
                    elif self.current_mode != 'raw' and self.experiment.process['unmixing_matrix'] is not None:
                        self.unmixed_event_data = apply_transfer_matrix(self.transfer_matrix, self.raw_event_data)
                        self.data_for_cytometry_plots['event_data'] = self.unmixed_event_data

                    self.data_for_cytometry_plots['histograms'] = initialise_hists(self.data_for_cytometry_plots['plots'], self.data_for_cytometry_plots)

            self.calc_hists_and_stats()

            # Calculate elapsed time and sleep precisely
            new_update_time = time.perf_counter()
            elapsed = new_update_time - last_update_time
            last_update_time = new_update_time

            live_events_per_second = int(n_new_events / elapsed)
            if self.bus:
                self.bus.statusMessage.emit(f'Live acquisition rate {live_events_per_second} events/s')
            time.sleep(live_data_process_repeat_time)

    def calc_hists_and_stats(self, gates_to_calculate=None, indices_plots_to_calculate=None, status_message_signal=None,
                             data=None, mode=None):
        # guard first against this being reached by wrong path
        # take one reference: a tab switch on the main thread (set_mode -> None for plugin tabs)
        # can rebind self.data_for_cytometry_plots while this runs on a busy-cursor worker thread
        # a caller that started for one tab gives that tab's data and mode
        if data is None:
            data = self.data_for_cytometry_plots
            mode = self.current_mode
        if data is None:
            return
        histograms = data['histograms']
        # one reference to the events too: live acquisition replaces them while this runs
        events = data['event_data']
        if events is not None:
            # apply gates to event data
            # if gates_to_calculate is none, then initialise gates_membership dict, otherwise reference it from data_for_cytometry_plots
            gate_membership = data.get('gate_membership') or {}
            if len(gate_membership.get('root', ())) != len(events):
                gates_to_calculate = None  # the stored masks belong to other events
            recalc_all = gates_to_calculate is None
            if recalc_all:
                gating = data['gating']
                if gating is None:
                    return

                gate_membership = {'root': np.ones(len(events), dtype=np.bool_)}
                data.update({'gate_membership': gate_membership})
                gates_to_calculate = [g[0] for g in data['gating'].get_gate_ids()]
            snapshot = {**data, 'event_data': events, 'gate_membership': gate_membership}
            apply_gates_in_place(snapshot, gates_to_calculate=gates_to_calculate)
            if recalc_all or gates_to_calculate:
                statistics = calc_stats(snapshot)
                data['statistics'] = statistics

            hists = calc_hists(snapshot,
                               indices_plots_to_calculate=indices_plots_to_calculate,
                               status_message_signal=status_message_signal,
                               density_cutoff=settings.density_cutoff_retrieved,
                               dot_plot_by_gate=settings.hist2dtype_retrieved=='Dot plot coloured by gate')
            if indices_plots_to_calculate is None:
                indices_plots_to_calculate = list(range(len(data['plots'])))

            # calc_hists skips plots whose source_gate is missing from
            # gate_membership, so hists may be shorter than indices_plots_to_calculate.
            # Zip stops at the shorter sequence, preventing an IndexError.
            # calc_hists returns None for plots whose source gate could not be evaluated
            for n, hist in zip(indices_plots_to_calculate, hists):
                if hist is None or n >= len(histograms):
                    continue
                if histograms[n].shape == hist.shape:
                    histograms[n] += hist
                else:
                    logger.warning(f'Controller: calc_hists_and_stats: histogram shape mismatch for plot {n} — discarding stale result')

            if self.bus is not None:
                self.bus.histsStatsRecalculated.emit(mode, indices_plots_to_calculate)
                logger.info(f'Controller: signal emitted histStatsRecalculated for plots={indices_plots_to_calculate}')

    def create_or_update_gate(self, gate_name=None, gate_type=None, gate_path=None, gate_data=None, channel_x=None, channel_y=None):
        '''
        creates or updates a gate (name, type, path, data, channel x, channel y)
        no longer used by gui - only for testing
        '''
        gating = self.data_for_cytometry_plots['gating']
        transformations = self.data_for_cytometry_plots['transformations']
        gate_paths = gating.find_matching_gate_paths(gate_name)
        if len(gate_paths) == 0:
            create = True
        else:
            create = False


        if gate_type == 'quad':
            x = gate_data['pos'][0]
            y = gate_data['pos'][1]

            quad_divs, quadrants = define_quad_gates(x, y, channel_x, channel_y, transformations)
            if create:
                gate = gates.QuadrantGate(gate_name, dividers=quad_divs, quadrants=quadrants)
                gating.add_gate(gate, gate_path=gate_path)
            else:
                gate = gating.get_gate(gate_name)
                gate.quadrants = {q.id: q for q in quadrants}

            logger.info(f'Quad gate dividers: {[q[1]._divider_ranges for q in gate.quadrants.items()]}')

        elif gate_type == 'range':
            x1 = gate_data['x1']
            x2 = gate_data['x2']

            dim_x = define_range_gate(x1, x2, channel_x, transformations)
            if create:
                gate = gates.RectangleGate(gate_name, dimensions=[dim_x])
                gating.add_gate(gate, gate_path=gate_path)
            else:
                gate = gating.get_gate(gate_name)
                gate.dimensions = [dim_x]

            logger.info(str([gate, gate.dimensions, gate.dimensions[0].min, gate.dimensions[0].max]))

        elif gate_type == 'polygon':
            origin = gate_data['origin']
            points = gate_data['points']
            points = [(p[0]+origin[0], p[1]+origin[1]) for p in points]

            vertices, dim_x, dim_y = define_polygon_gate(points, channel_x, channel_y, transformations)

            if create:
                gate = gates.PolygonGate(gate_name, [dim_x, dim_y], vertices, use_complement=False)
                gating.add_gate(gate, gate_path=gate_path)
            else:
                gate = gating.get_gate(gate_name)
                gate.vertices = vertices

            logger.info(str([gate, gate.vertices]))

        elif gate_type == 'rectangle':
            pos = np.array(gate_data['pos'])
            size = np.array(gate_data['size'])

            dim_x, dim_y = define_rectangle_gate(pos, size, channel_x, channel_y, transformations)

            if create:
                gate = gates.RectangleGate(gate_name, dimensions=[dim_x, dim_y])
                gating.add_gate(gate, gate_path=gate_path)
            else:
                gate = gating.get_gate(gate_name)
                gate.dimensions = [dim_x, dim_y]

            logger.info(str([gate, gate.dimensions, gate.dimensions[0].min, gate.dimensions[0].max, gate.dimensions[1].min,
                   gate.dimensions[1].max]))


        elif gate_type == 'ellipse':
            pos = gate_data['pos']
            size = gate_data['size']
            angle = gate_data['angle']

            dim_x, dim_y, coordinates, covariance_matrix, distance_square = define_ellipse_gate(pos, size, angle, channel_x, channel_y, transformations)

            if create:
                gate = gates.EllipsoidGate(gate_name, [dim_x, dim_y], coordinates, covariance_matrix, distance_square)
                gating.add_gate(gate, gate_path=gate_path)
            else:
                gate = gating.get_gate(gate_name)
                gate.coordinates = coordinates
                gate.covariance_matrix = covariance_matrix
                gate.distance_square = distance_square

            logger.info(str([gate, gate.coordinates, gate.covariance_matrix, gate.distance_square]))

        logger.info(gating.get_gate_ids())

    @Slot(str, tuple)
    def update_child_gate_label_offset(self, gate_name, label_offset):
        for plot in self.data_for_cytometry_plots['plots']:
            if gate_name in plot['child_gates']:
                get_set_or_initialise_label_offset(plot, gate_name, label_offset)

    def regenerate_spectral_model(self):
        from honeychrome.controller_components.spectral_controller import SpectralAutoGenerator
        spectral_auto_generator = SpectralAutoGenerator(self.bus, self)
        spectral_auto_generator.run()

    @with_busy_cursor
    @Slot()
    def refresh_spectral_process(self):
        from honeychrome.controller_components.spectral_functions import calculate_spectral_process, UnmixableProfilesError

        # first build unmixed part of experiment: settings, process and cytometry
        raw_settings = self.experiment.settings['raw']
        spectral_model = self.experiment.process['spectral_model']
        profiles = self.experiment.process['profiles']
        conditioning_warnings = []

        # Sort spectral model by major-channel position so fluorescence_channels
        # and all downstream structures (NxN grid, heatmaps) use the correct order.
        if spectral_model:
            event_channels_pnn = raw_settings['event_channels_pnn']
            self.filter_raw_fluorescence_channels()
            fluor_pnn = [event_channels_pnn[i] for i in self.filtered_raw_fluorescence_channel_ids]
            channel_order = {ch: i for i, ch in enumerate(fluor_pnn)}
            spectral_model.sort(
                key=lambda c: channel_order.get(c.get('gate_channel') or '', len(channel_order))
            )

        spectral_model_valid = (
                set(profiles.keys()) == set([control['label'] for control in spectral_model])
                and len(profiles.keys()) == len(spectral_model)
                and all(profiles.keys())
        )
        # profiles that cannot be unmixed leave the experiment as it was; the reason is
        # reported with the other profile-QC warnings below
        spectral_process = None
        if spectral_model and spectral_model_valid:
            if self.bus:
                self.bus.statusMessage.emit(f'Refreshing spectral process...')
            existing_spillover = self.experiment.process.get('spillover')
            unmixing_method = self.experiment.settings.get('unmixing_method', 'OLS')
            try:
                unmixed_settings, spectral_process, conditioning_warnings = calculate_spectral_process(
                    raw_settings, spectral_model, profiles,
                    existing_spillover=existing_spillover,
                    unmixing_method=unmixing_method,
                    experiment_dir=self.experiment_dir,
                    experiment_samples=self.experiment.samples,
                    filtered_fluorescence_channel_ids=self.filtered_raw_fluorescence_channel_ids,
                )
            except UnmixableProfilesError as e:
                logger.warning(f'Controller: spectral process not refreshed ({len(spectral_model)} profiles): {e}')
                conditioning_warnings = [str(e)]

        if spectral_process is not None:
            self.experiment.process.update(spectral_process)

            # An experiment whose channel list predates the AF channels gains
            # them first, so their addition alone does not reset the unmixed
            # transforms, gates and plots below.
            ensure_af_channels(self.experiment.settings['unmixed'],
                               self.experiment.cytometry.get('transforms'),
                               self.n_af_spectra())

            # update cytometry only if channels have changed
            if self.experiment.settings['unmixed']['event_channels_pnn'] != unmixed_settings['event_channels_pnn']:
                previous_unmixed = self._unmixed_cytometry_snapshot()
                self.experiment.settings['unmixed'].update(unmixed_settings)

                # set up unmixed channels with default transforms, copy raw transformation if it does not belong to a fl channel
                self.experiment.cytometry['transforms'] = assign_default_transforms(
                    unmixed_settings, n_af_spectra=self.n_af_spectra())
                fl_pnn = [self.experiment.settings['raw']['event_channels_pnn'][n] for n in self.experiment.settings['raw']['fluorescence_channel_ids']]
                update_transforms(self.experiment.cytometry['raw_transforms'], self.raw_transformations)
                for label in self.experiment.cytometry['raw_transforms']:
                    if label not in fl_pnn and label in self.experiment.cytometry['transforms']:
                        self.experiment.cytometry['transforms'][label].update(self.experiment.cytometry['raw_transforms'][label])

                # copy all non-fl gates from raw
                unmixed_gating = GatingStrategy()
                unmixed_transformations = generate_transformations(self.experiment.cytometry['transforms'])
                for label in self.experiment.settings['unmixed']['event_channels_pnn']:
                    unmixed_gating.transformations[label] = unmixed_transformations[label].xform

                gate_ids = evaluation_order(self.raw_gating)
                for gate_id in gate_ids:
                    if self.raw_gating._get_gate_node(gate_id[0], gate_id[1]).gate_type != 'Quadrant':  # bit of a hack. Can't find a better way of excluding Quadrant
                        gate = self.raw_gating.get_gate(gate_id[0])
                        if is_boolean(gate):
                            # a NOT or AND gate comes along when every gate it depends on did
                            if all(unmixed_gating.find_matching_gate_paths(name) for name in
                                   [*(member for member, _ in members(gate)), *gate_id[1][1:]]):
                                unmixed_gating.add_gate(gate, gate_path=gate_id[1])
                            continue
                        dimension_ids = gate.get_dimension_ids()
                        if all([dim in self.data_for_cytometry_plots_raw['pnn'] for dim in dimension_ids]):
                            if not any([self.data_for_cytometry_plots_raw['pnn'].index(dim) in self.data_for_cytometry_plots_raw['fluoro_indices'] for dim in dimension_ids]) and gate.gate_name not in ['Pos Unstained', 'Neg Unstained']:
                                unmixed_gate_names = ['root'] + [g[0] for g in unmixed_gating.get_gate_ids()]
                                if gate_id[1][-1] in unmixed_gate_names:
                                    unmixed_gating.add_gate(gate, gate_path=gate_id[1])
                self.experiment.cytometry['gating'] = to_gml(unmixed_gating)
                unmixed_gate_names = [g[0] for g in unmixed_gating.get_gate_ids()]

                # copy all non-fl plots from raw
                self.experiment.cytometry['plots'] = []
                for plot in self.data_for_cytometry_plots_raw['plots']:
                    if plot['type'] == 'hist1d':
                        if self.data_for_cytometry_plots_raw['pnn'].index(plot['channel_x']) in self.data_for_cytometry_plots_raw['fluoro_indices']:
                            continue
                    elif plot['type'] == 'hist2d':
                        if (self.data_for_cytometry_plots_raw['pnn'].index(plot['channel_x']) in self.data_for_cytometry_plots_raw['fluoro_indices']
                        or self.data_for_cytometry_plots_raw['pnn'].index(plot['channel_y']) in self.data_for_cytometry_plots_raw['fluoro_indices']):
                            continue
                    elif plot['type'] == 'ribbon':
                        continue

                    new_plot = deepcopy(plot)
                    if new_plot['source_gate'] not in unmixed_gate_names:
                        new_plot['source_gate'] = 'root'
                    EXCLUDED_GATES = {'Pos Unstained', 'Neg Unstained'}
                    new_plot_child_gates = []
                    for gate in new_plot['child_gates']:
                        if gate in unmixed_gate_names and gate not in EXCLUDED_GATES:
                            new_plot_child_gates.append(gate)
                    new_plot['child_gates'] = new_plot_child_gates
                    self.experiment.cytometry['plots'].append(new_plot)

                # keep the existing unmixed gating strategy where its channels still exist
                if previous_unmixed is not None:
                    self._carry_over_unmixed_cytometry(previous_unmixed)
        elif not (spectral_model and spectral_model_valid):
            unmixed_settings = settings_default['unmixed'].copy()
            self.experiment.settings['unmixed'].update(unmixed_settings)

            self.experiment.process.update({'condition_number': None, 'similarity_matrix': None, 'hotspot_matrix': None, 'unmixing_matrix': None, 'spillover': None})
            self.experiment.cytometry['plots'] = []
            self.experiment.cytometry['transforms'] = None
            self.experiment.cytometry['gating'] = None
            self.unmixed_event_data = None
            self.af_sidecar_data = None

        # Rebuild AF cache synchronously before reinitialising ephemeral data.
        af_warning = self.cache_all_af_profiles()
        if af_warning:
            conditioning_warnings.append(af_warning)
        # then reinitialise ephemeral data for process and unmixed tabs; with a sample
        # loaded this unmixes it again and recalculates the current tab's plots
        self.initialise_ephemeral_data(scope=['unmixed'])
        if self.raw_event_data is None or not self.experiment.process['unmixing_matrix']:
            # nothing was recalculated: drop unmixed plots made with the previous unmixing
            self.data_for_cytometry_plots_unmixed['histograms'].clear()
            self.data_for_cytometry_plots_unmixed['statistics'].clear()
        if self.bus is not None:
            # Single consolidated dialog for both profile-QC checks — piped through
            # the bus rather than shown directly, since this method can be entered
            # via a queued connection from a worker-thread emit (SpectralAutoGenerator,
            # SpectralCleaner) and must never pop a QMessageBox from that thread.
            # The text is collected before spectralProcessRefreshed is emitted, so a
            # listener on that signal can rely on the collector being complete.
            if conditioning_warnings:
                qc_text = 'Spectral Profile QC:\n\n' + '\n\n'.join(conditioning_warnings)
                if self.warning_collector is not None:
                    self.warning_collector.append(qc_text)
                else:
                    self.bus.warningMessage.emit(qc_text)
            self.bus.spectralProcessRefreshed.emit()
            # self.bus.changedGatingHierarchy.emit('unmixed', 'root')
            if spectral_process is None and spectral_model and spectral_model_valid:
                self.bus.statusMessage.emit(f'Spectral process not refreshed.')
            else:
                self.bus.statusMessage.emit(f'Spectral process refreshed.')

        logger.info(f'Controller: refreshed spectral process, unmixed settings, unmixed cytometry')

    def _unmixed_cytometry_snapshot(self):
        """The unmixed gating, plots, axis transforms and per-sample gate overrides
        as they stand, read from the live state so edits not yet autosaved are
        included. None when there is no unmixed gating strategy to carry over."""
        if not self.experiment.settings['unmixed'].get('event_channels_pnn') or not self.experiment.cytometry.get('gating'):
            return None
        try:
            gating_gml = self.experiment.cytometry['gating']
            if self.unmixed_gating is not None and self.unmixed_gating.get_gate_ids():
                gating_gml = to_gml(self.unmixed_gating)
            transforms = deepcopy(self.experiment.cytometry.get('transforms') or {})
            if self.unmixed_transformations:
                update_transforms(transforms, {label: t for label, t in self.unmixed_transformations.items()
                                               if label in transforms})
            return {
                'pnn': list(self.experiment.settings['unmixed']['event_channels_pnn']),
                'gating': gating_gml,
                'transforms': transforms,
                'plots': deepcopy(self.experiment.cytometry.get('plots') or []),
                'custom_sample_gates': deepcopy(self.custom_sample_gates.get('unmixed', {})),
            }
        except Exception as e:
            logger.warning(f'Controller: could not read the unmixed gating to carry over ({e})')
            return None

    def _carry_over_unmixed_cytometry(self, previous):
        """Apply a snapshot from _unmixed_cytometry_snapshot to the new unmixed
        channels. Gates drawn on a channel that is no longer in the spectral model
        are removed with their descendants, and so are the plots of those channels
        or populations; axis settings are kept for every channel still present.
        If the snapshot cannot be applied, the gating copied from raw stands."""
        pnn = self.experiment.settings['unmixed']['event_channels_pnn']
        try:
            gating = from_gml(previous['gating'])
            removed = prune_gating_to_channels(gating, pnn)
            transforms = deepcopy(self.experiment.cytometry['transforms'])
            transforms.update({label: t for label, t in previous['transforms'].items() if label in transforms})
            transformations = generate_transformations(transforms)
            gating.transformations.clear()
            for label in pnn:
                gating.transformations[label] = transformations[label].xform
            gate_names = [name for name, _ in gating.get_gate_ids()]
            plots = prune_plots_to_channels(previous['plots'], pnn, gate_names)
            custom_sample_gates = {}
            for sample_path, overrides in previous['custom_sample_gates'].items():
                kept = {name: gate for name, gate in overrides.items()
                        if name in gate_names and set(gate_channels(gate)) <= set(pnn)}
                if kept:
                    custom_sample_gates[sample_path] = kept
            gating_gml = to_gml(gating)
        except Exception as e:
            logger.warning(f'Controller: could not carry the unmixed gating over to the new channels ({e}); '
                           f'unmixed gating rebuilt from the raw scatter gates')
            return

        self.experiment.cytometry['gating'] = gating_gml
        self.experiment.cytometry['transforms'] = transforms
        self.experiment.cytometry['plots'] = plots
        self.experiment.cytometry['unmixed_custom_sample_gates'] = serialize_custom_sample_gates(custom_sample_gates)

        added = [c for c in pnn if c not in previous['pnn']]
        dropped = [c for c in previous['pnn'] if c not in pnn]
        logger.info(f'Controller: unmixed channels changed (added {added}, removed {dropped}); '
                    f'kept {len(gate_names)} unmixed gates, removed {removed}')
        if removed:
            text = (f'These unmixed gates used channels that are no longer in the spectral model '
                    f'({", ".join(dropped) or "none listed"}) and were removed, along with the gates '
                    f'below them: {", ".join(removed)}.')
            if self.warning_collector is not None:
                self.warning_collector.append(text)
            elif self.bus is not None:
                self.bus.warningMessage.emit(text)



if __name__ == '__main__':
    import multiprocessing as mp
    mp.set_start_method("spawn")
    from multiprocessing import Lock

    '''
    1.
    open saved experiment
    open a sample
    view a sample
    calculate statistics
    save statistics

    -Calculates all histograms
    -Applies unmixing
    -Applies compensation
    -Applies gates
    -Calculates masks
    -Calculates stats
    '''

    kc = Controller()
    base_directory = Path.home() / 'spectral_cytometry'
    experiment_name = base_directory / '20240620 Spectral Symposium-poor cell unmixed'
    experiment_path = experiment_name.with_suffix('.kit')
    kc.load_experiment(experiment_path)

    # # Auto generate spectral model on loaded experiment, unmix, add plots
    kc.regenerate_spectral_model()
    kc.refresh_spectral_process()

    # note every time tab is changed (or every time plots or transforms changed), calculate all histograms and statistics
    kc.set_mode('Unmixed Data')
    kc.initialise_data_for_cytometry_plots()

    # add gates
    kc.create_or_update_gate(gate_name='activated', gate_type='rectangle', gate_path=('root', 'Cells', 'Singlets'), gate_data={'pos':[0.2, 0.2], 'size':[0.5, 0.5]}, channel_x='A2 Spark UV 387', channel_y='SSC-A')
    kc.create_or_update_gate(gate_name='quaddy', gate_type='quad', gate_path=('root', 'Cells', 'Singlets'), gate_data={'pos':[0.2, 0.2], 'size':[0.5, 0.5]}, channel_x='A2 Spark UV 387', channel_y='A10 BUV805')
    kc.create_or_update_gate(gate_name='sub++', gate_type='ellipse', gate_path=('root', 'Cells', 'Singlets', 'quaddy', 'A2 Spark UV 387+ A10 BUV805+'), gate_data={'pos':[0.2, 0.2], 'size':[0.2, 0.2], 'angle':30}, channel_x='A12 eFluor 450', channel_y='A10 BUV805')

    kc.calculate_lookup_tables()  # (re)create all lookup tabels

    print('Test gating unmixed', kc.unmixed_gating.get_gate_ids())
    print('Test gating unmixed', kc.unmixed_gating.get_gate_hierarchy())

    # add plots
    kc.data_for_cytometry_plots['plots'] += [
        {'type': 'hist2d', 'channel_x': 'A2 Spark UV 387', 'channel_y': 'SSC-A', 'source_gate': 'Singlets', 'child_gates': ['activated']},
        {'type': 'hist2d', 'channel_x': 'A2 Spark UV 387', 'channel_y': 'A10 BUV805', 'source_gate': 'Singlets', 'child_gates': ['quaddy']},
        {'type': 'hist2d', 'channel_x': 'A12 eFluor 450', 'channel_y': 'A10 BUV805', 'source_gate': 'A2 Spark UV 387+ A10 BUV805+', 'child_gates': ['sub++']}
    ]

    kc.set_mode('Raw Data')
    kc.load_sample(list(kc.experiment.samples['all_samples'])[0])

    print('Test statistics raw', kc.data_for_cytometry_plots_raw['statistics'])
    kc.set_mode('Unmixed Data')
    print('Test statistics unmixed', kc.data_for_cytometry_plots_unmixed['statistics'])

    # note every time tab is changed (or every time plots or transforms changed), calculate all histograms and statistics
    kc.set_mode('Raw Data')
    kc.new_sample('test', 'single_stain_controls')

    experiment_name = base_directory / '20240620 Spectral Symposium-poor cell unmixed'
    experiment_path = experiment_name.with_suffix('.kit')
    kc.save_experiment(experiment_path) # this saves as template (without samples)

    print('Test 1: pass')

    #1b. test whether loaded experiment is the same as current experiment
    test_experiment = ExperimentModel()
    test_experiment.load(experiment_path)
    test_experiment.scan_sample_tree() # this reloads samples

    from deepdiff import DeepDiff
    diff = DeepDiff(kc.experiment,test_experiment,ignore_order=True, exclude_paths='root.progress_indicator')
    if diff == {}:
        print('Test 1b: success')
    else:
        print('Test 1b: failure')
        print(diff)

    test_experiment.save()

    pass

    '''
    2. 
    new experiment
    create sample
    receive live data
    update thread, calculate hists and stats
    save sample

    Creates live sample and carries out live analysis
    -Receives start acquisition signal
    -Initialises histograms
    -Listens for new chunk, updates histogram, updates stats
    -Runs spectral model process
    -Runs unmixing
    '''

    # Allocate shared memory block, plus head and tail indices
    traces_cache_shm = shared_memory.SharedMemory(create=True, size=traces_cache_size * np.dtype(traces_cache_dtype).itemsize)
    traces_cache_lock = Lock()
    index_head_traces_cache = mp.Value('i', 0)
    index_tail_traces_cache = mp.Value('i', 0)

    events_cache_shm = shared_memory.SharedMemory(create=True,
                                                  size=max_events_in_cache * n_channels_per_event * np.dtype(np.int64).itemsize)
    events_cache_lock = Lock()
    index_head_events_cache = mp.Value('i', 0)
    index_tail_events_cache = mp.Value('i', 0)

    # oscilloscope traces
    oscilloscope_traces_queue = mp.Queue()
    # command pipes
    pipe_experiment_instrument_e, pipe_experiment_instrument_i = mp.Pipe()
    pipe_experiment_analyser_e, pipe_experiment_analyser_a = mp.Pipe()

    '''
    Firstly, set up experiment controller
    '''
    kc = Controller(
            events_cache_name=events_cache_shm.name,
            events_cache_lock=events_cache_lock,
            index_head_events_cache=index_head_events_cache,
            index_tail_events_cache=index_tail_events_cache,
            oscilloscope_traces_queue=oscilloscope_traces_queue,
            pipe_connection_instrument=pipe_experiment_instrument_e,
            pipe_connection_analyser=pipe_experiment_analyser_e)

    base_directory = Path.home() / experiments_folder
    experiment_name = base_directory / 'Test experiment from new'
    experiment_path = experiment_name.with_suffix('.kit')
    kc.new_experiment(experiment_path) # this autosaves the experiment
    kc.set_mode('Raw Data')

    '''
    Then, set up instrument
    '''
    # start instrument dummy
    from honeychrome.instrument_communicator import Instrument

    instrument = Instrument(use_dummy_instrument=True, traces_cache_name=traces_cache_shm.name,
        traces_cache_lock=traces_cache_lock, index_head_traces_cache=index_head_traces_cache,
        index_tail_traces_cache=index_tail_traces_cache, pipe_connection=pipe_experiment_instrument_i)
    instrument.start()

    '''
    Then, set up analyst
    '''
    from honeychrome.trace_analyst import TraceAnalyser

    trace_analyser = TraceAnalyser(traces_cache_name=traces_cache_shm.name, traces_cache_lock=traces_cache_lock,
        index_head_traces_cache=index_head_traces_cache, index_tail_traces_cache=index_tail_traces_cache,
        events_cache_name=events_cache_shm.name, events_cache_lock=events_cache_lock,
        index_head_events_cache=index_head_events_cache, index_tail_events_cache=index_tail_events_cache,
        oscilloscope_traces_queue=oscilloscope_traces_queue,
        pipe_connection=pipe_experiment_analyser_a)
    trace_analyser.start()

    '''
    Then, send commands and read data

    connect instrument
    start instrument
    start analyser
    stop analyser
    set channels
    start analyser again
    stop instrument
    stop analyser
    quit analyser
    quit instrument
    '''
    # connect instrument
    kc.find_and_connect_instrument()

    # create blank sample
    kc.new_sample('A0 Label (Cells)', 'single_stain_controls') # this autosaves the empty sample and experiment again

    # acquire data
    kc.start_acquisition()
    # wait for a bit
    time.sleep(2)
    kc.stop_acquisition()

    # end processes, free memory
    kc.quit_instrument_quit_analyser()
    trace_analyser.join()
    instrument.join()
    traces_cache_shm.close()
    events_cache_shm.close()
    traces_cache_shm.unlink()
    events_cache_shm.unlink()
