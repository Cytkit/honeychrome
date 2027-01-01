import json
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot, QTimer
# from PySide6.QtWidgets import QApplication
from flowkit import Dimension, gates

from honeychrome.controller_components.functions import timer, sample_from_fcs, resolve_base_gate, gate_channels
from honeychrome.controller_components.spectral_functions import get_profile, get_raw_events
from honeychrome.controller_components.spread_model import raw_layout
from honeychrome.controller_components.per_sample_gating_functions import SampleGating
from honeychrome.controller_components.label_matching import match_fluorophore, match_marker, get_fluorophore_db, get_marker_db
from honeychrome.controller_components.particle_type import is_bead_sample, match_bead_unstained, control_tube_path
from honeychrome.controller_components.unstained_selection import (
    default_cell_unstained, is_unstained_name, select_cell_unstained,
)
from honeychrome.controller_components.spectral_reference_library import (
    profile_id_from_description, cosine_similarity_to_reference, cosine_qc_warning_threshold,
    SpectralReferenceLibrary, compute_config_key,
)
from honeychrome.controller_components.spectral_cleaning import (
    find_empirical_peak, cosine_filter, knn_scatter_match, exclude_saturated, CleanResult,
    background_check, BACKGROUND_CHECK_VERSION, BACKGROUND_RATIO_MAX,
)
from honeychrome.controller_components.stain_detection import (
    UNSTAINED_Z_MAX, excess_z, largest_rectangle_z, rectangle_scores,
)
from honeychrome.controller_components.spectral_refinement import (
    RefineSettings, refine_row, subsample_negative, make_check_pool, crosstalk_check,
    UnmixedRefinementSettings, refine_row_unmixed,
)
from honeychrome.controller_components.functions import sample_from_fcs
from honeychrome.experiment_model import check_fcs_matches_experiment
import honeychrome.settings as settings
from honeychrome.settings import INTERNAL_NEGATIVE_SENTINEL        

import logging
logger = logging.getLogger(__name__)

MIN_CONTROL_GATE_EVENTS = 500   # fewer gated events than this gives a noisy control spectrum


def control_gating(controller) -> SampleGating:
    """Raw gating of each sample as the main window applies it when that
    sample is displayed: its per-sample gate overrides and its own Time
    range. It reads the live gating, so build it where the gates are used
    (gates added or moved earlier in a run are then included)."""
    return SampleGating.from_controller(controller, scope='raw', copy=False)


def low_event_warning_text(entries) -> str | None:
    """One warning for (name, gate, n_events) entries of control gates with
    fewer than MIN_CONTROL_GATE_EVENTS events; None when there are none."""
    rows = list(dict.fromkeys(tuple(e) for e in entries))
    if not rows:
        return None
    listed = '; '.join(f'"{name}": {n:,} event(s) in "{gate}"' for name, gate, n in rows)
    return (f'These spectral controls have fewer than {MIN_CONTROL_GATE_EVENTS} events in a gate used '
            f'for their spectrum, so the spectrum may be unreliable: {listed}.\n\n'
            f'Check these gates (including any customised for the control sample), or acquire more events.')


def background_check_summary(label: str, check: dict | None) -> str | None:
    """One line for a control whose background check found no clear stain
    above its unstained; None when it passed or was not checked."""
    verdict = (check or {}).get('verdict')
    if not verdict:
        return None
    ratio = check.get('ratio')
    if ratio is not None:
        brightness = f'{ratio:.1f}× the unstained in {check.get("peak_channel")}'
    else:
        brightness = (f'{100 * check.get("positive_fraction", 0):.1f}% of events above the '
                      f'unstained 99.5th percentile in {check.get("peak_channel")}')
    if verdict == 'background':
        return (f'{label}: looks like background ({brightness}, shape within '
                f'{check["angle_deg"]:.0f}° of the unstained autofluorescence)')
    return (f'{label}: weak signal ({brightness}, shape '
            f'{check["angle_deg"]:.0f}° from the unstained autofluorescence)')


def background_warning_text(cleaned_events, labels) -> str | None:
    """One warning for the controls among *labels* whose stored background
    check found no clear stain above their unstained; None when there are none."""
    rows = [summary for label in labels
            if (summary := background_check_summary(
                label, (cleaned_events.get(label) or {}).get('background_check')))]
    if not rows:
        return None
    return (f'These controls show no clear stain: after cleaning, their peak-channel signal is under '
            f'{BACKGROUND_RATIO_MAX:g}× that of their unstained under the same event selection.\n'
            + '\n'.join(f'  • {row}' for row in rows)
            + '\n\nCheck that these controls are stained and that the right file is assigned. '
              'They are marked ⚠ in the spectral model table.')


def unstained_check_summary(label: str, check: dict | None) -> str | None:
    """One line for a control that shows no stain above its unstained in any
    detector or any part of the FSC/SSC plot; None otherwise."""
    if (check or {}).get('verdict') != 'unstained':
        return None
    return (f'{label}: looks unstained (no detector shows more bright cells than "{check["negative_name"]}" '
            f'in any part of the FSC/SSC plot; largest excess {check["z_search"]:.0f} standard deviations, '
            f'in {check["channel_search"]}, below {UNSTAINED_Z_MAX:g})')


def unstained_warning_text(cleaned_events, labels) -> str | None:
    """One warning for the controls among *labels* that look unstained; None when there are none."""
    rows = [summary for label in labels
            if (summary := unstained_check_summary(
                label, (cleaned_events.get(label) or {}).get('unstained_check')))]
    if not rows:
        return None
    return ('These controls look like unstained samples: in no detector do they have more bright cells '
            'than their unstained negative, even within parts of the FSC/SSC plot.\n'
            + '\n'.join(f'  \u2022 {row}' for row in rows)
            + '\n\nAn unstained sample used as a control adds an autofluorescence profile to the spectral '
              'model and degrades the unmixing. If one is unstained, mark it as unstained (right-click it in '
              'the Sample panel and choose "Mark as Unstained") and run Auto generate again. These controls are '
              'marked \u26a0 in yellow in the spectral model table.')


class LowEventLog:
    """Collects control gates with too few events. With *collect* the
    entries are held for one combined warning (``text()``); otherwise each is
    reported at once, through the controller's warning collector when one is
    active."""

    def __init__(self, controller, bus, collect: bool):
        self.controller = controller
        self.bus = bus
        self.entries: list | None = [] if collect else None

    def note(self, name: str, gate_label: str, n_events: int):
        if n_events >= MIN_CONTROL_GATE_EVENTS:
            return
        entry = (str(name), str(gate_label), int(n_events))
        logger.warning(f'Spectral control "{name}": only {n_events} event(s) in gate "{gate_label}"')
        if self.entries is not None:
            if entry not in self.entries:
                self.entries.append(entry)
            return
        self.report(low_event_warning_text([entry]))

    def report(self, text: str | None):
        """Show *text* now, or hold it in the controller's warning collector when one is active."""
        if not text:
            return
        collector = self.controller.warning_collector
        if collector is not None:
            collector.append(text)
        elif self.bus:
            self.bus.warningMessage.emit(text)

    def text(self) -> str | None:
        return low_event_warning_text(self.entries or [])


# Control fields a cleaned result depends on; a change to any of them makes it stale.
CLEANED_RESULT_KEYS = ('sample_name', 'particle_type', 'universal_negative_name', 'gate_channel')


def file_records(experiment_dir, rel_paths) -> list:
    """[relative path, size, modification time] of each file in *rel_paths*
    that exists, so a file replaced under the same name can be told apart."""
    recorded = []
    for rel_path in rel_paths:
        try:
            stat = (Path(experiment_dir) / rel_path).stat()
        except OSError:
            continue
        recorded.append([rel_path, stat.st_size, stat.st_mtime_ns])
    return recorded


def files_unchanged(recorded, experiment_dir) -> bool:
    """Whether every [relative path, size, modification time] in *recorded*
    still describes the file on disk (a file replaced under the same name
    fails)."""
    for rel_path, size, mtime_ns in recorded:
        try:
            stat = (Path(experiment_dir) / rel_path).stat()
        except OSError:
            return False
        if stat.st_size != size or stat.st_mtime_ns != mtime_ns:
            return False
    return True


def cleaned_result_matches(control: dict, cleaned: dict, experiment_dir=None) -> bool:
    """Whether *cleaned* (a controller.cleaned_events entry) was made from the
    control's current sample, particle type, negative and major channel, and,
    given *experiment_dir*, from the files now on disk.

    The cleaner picks the brightest events on the major channel, so a result
    made on another channel does not describe the control. The major channel
    matches when it is the one the events were picked on or the peak of the
    cleaned spectrum (profile generation moves the major channel there).
    Entries without a stored fingerprint are accepted, as are the major
    channel and files of entries stored before those were recorded."""
    fingerprint = cleaned.get('_fingerprint')
    if not fingerprint:
        return True
    if any((fingerprint.get(k) or None) != (control.get(k) or None)
           for k in CLEANED_RESULT_KEYS if k != 'gate_channel'):
        return False
    accepted = fingerprint.get('gate_channels')
    if accepted is not None and (control.get('gate_channel') or None) not in accepted:
        return False
    return experiment_dir is None or files_unchanged(fingerprint.get('files') or [], experiment_dir)


_UNSTAINED_TUBE = re.compile(r'(unstained|negative)', re.IGNORECASE)


def control_label_from_tubename(tubename: str) -> tuple[str, str]:
    """Control label and antigen auto-generate reads from a tube name: the text
    before any bracket or trailing "cells"/"beads", without a plate-position
    prefix such as "A1 ", as the canonical fluorophore when one is recognised
    (else that text) and the canonical marker (else ''). Names whose parts are
    joined by hyphens ("AU1-A647") are matched when the stricter match finds
    nothing."""
    match = re.findall(r'^(.*?)(?=\s*[\(\[]|\s+(?:cells?|beads?)\s*$)', tubename, re.IGNORECASE)
    raw_label = match[0].strip() if match else tubename
    raw_label = re.sub(r'^[A-H]\d{1,2}\s+', '', raw_label).strip()
    fluorophore_db, marker_db = get_fluorophore_db(), get_marker_db()
    label = (match_fluorophore(raw_label, fluorophore_db)
             or match_fluorophore(raw_label, fluorophore_db, hyphen_separated=True)
             or raw_label)
    antigen = (match_marker(raw_label, marker_db)
               or match_marker(raw_label, marker_db, hyphen_separated=True)
               or '')
    return label, antigen


def alternate_control_paths(samples: dict, control: dict, exclude_names) -> list[str]:
    """Other single-stain control tubes for the fluorophore of *control*:
    tubes whose name gives the same label as the control's own tube, that are
    not unstained and not named in *exclude_names* (tubes already used by a
    row of the spectral model). Tubes of the control's particle type come
    first, then those of the other type (beads for a cell control, cells for
    a bead control), each in sample order."""
    own_name = control.get('sample_name') or ''
    if not own_name:
        return []
    label = control_label_from_tubename(own_name)[0]
    want_beads = control.get('particle_type') == 'Beads'
    unstained = set(samples.get('unstained_samples', []))
    same, other = [], []
    for path in samples.get('single_stain_controls', []):
        name = samples['all_samples'].get(path)
        if (not name or name == own_name or name in exclude_names or path in unstained
                or _UNSTAINED_TUBE.search(name) or _UNSTAINED_TUBE.search(path)):
            continue
        if control_label_from_tubename(name)[0] != label:
            continue
        (same if is_bead_sample(samples, path, name) == want_beads else other).append(path)
    return same + other


def restore_user_labels(spectral_model, profiles, previous_controls):
    """Give each regenerated control the label and antigen it had in the previous
    model, matched by control tube (sample path, else a unique sample name), so
    the unmixed channel names and the gates drawn on them carry over. A label is
    left as generated where restoring it would duplicate another control's.
    Renames the profiles to match. Returns {generated label: restored label}."""
    by_path, by_name = {}, {}
    for previous in previous_controls or []:
        for index, key in ((by_path, previous.get('sample_path')), (by_name, previous.get('sample_name'))):
            if key:
                index[key] = None if key in index else previous  # None: ambiguous
    matches = [by_path.get(control.get('sample_path')) or by_name.get(control.get('sample_name'))
               for control in spectral_model]
    targets = [(previous.get('label') or control['label']) if previous else control['label']
               for control, previous in zip(spectral_model, matches)]
    counts = Counter(targets)
    renamed = {}
    for control, previous, target in zip(spectral_model, matches, targets):
        if previous is None:
            continue
        if target != control['label'] and counts[target] == 1:
            renamed[control['label']] = target
            control['label'] = target
        control['antigen'] = previous.get('antigen') or ''
    if renamed:
        restored = {renamed.get(label, label): profile for label, profile in profiles.items()}
        profiles.clear()
        profiles.update(restored)
    return renamed

class ProfileUpdater:
    def __init__(self, controller, bus):
        self.controller = controller
        self.bus = bus
        self.experiment_dir = controller.experiment_dir
        self.samples = controller.experiment.samples
        self.spectral_model = controller.experiment.process['spectral_model']
        self.profiles = controller.experiment.process['profiles']
        self.event_channels_pnn = controller.experiment.settings['raw']['event_channels_pnn']
        self.raw_gating = controller.raw_gating
        self.n_fluorophore_channels = None
        self.fluorescence_channels_pnn = []
        self.unstained_negative = None          # legacy mean-vector cache — kept for existing generate() path
        self._negative_events_cache: dict[str, np.ndarray] = {}
        # Labels of controls with a negative profile. When a list, generate()
        # appends to it for the caller to report; when None, it warns at once.
        self.negative_profile_warnings: list[str] | None = None
        # Control gates with too few events; replace with a collecting log
        # around a batch of generate() calls to report them together.
        self.low_events = LowEventLog(controller, bus, collect=False)
        # Gating each stored profile was computed with (see gating_signature).
        self.profile_gating: dict[str, str] = {}
        self.refresh()

    def refresh(self):
        self.controller.filter_raw_fluorescence_channels()
        self.n_fluorophore_channels = len(self.controller.filtered_raw_fluorescence_channel_ids)
        self.fluorescence_channels_pnn.clear()
        self.fluorescence_channels_pnn.extend([self.event_channels_pnn[i] for i in self.controller.filtered_raw_fluorescence_channel_ids])

    def flush(self):
        self.unstained_negative = None
        self._negative_events_cache.clear()
        self.refresh()
        controls = [control['label'] for control in self.spectral_model]
        labels = list(self.profiles.keys())
        for label in labels:
            if label not in controls:
                self.profiles.pop(label)

        # n_fluorophore_channels_changed = False
        # labels = list(self.profiles.keys())
        # for label in labels:
        #     if len(self.profiles[label]) != self.n_fluorophore_channels:
        #         self.profiles.pop(label)
        #         n_fluorophore_channels_changed = True
        #
        # if n_fluorophore_channels_changed:
        #     warnings.warn('Selected number of fluorophores has changed. Previous controls have been flushed.')
        #     if self.bus:
        #         self.bus.warningMessage.emit('Selected number of fluorophores has changed. Previous controls have been flushed.')

    def _unstained_sample_path(self) -> str | None:
        """The sample the global (cell) unstained negative is taken from: the
        default unstained cell sample (default_cell_unstained), else the first
        non-bead sample named negative."""
        default_name = default_cell_unstained(self.samples, self.controller.experiment.process)
        if default_name is not None:
            return next(path for path, name in self.samples['all_samples'].items() if name == default_name)
        for path in self.samples['all_samples']:
            if is_bead_sample(self.samples, path):
                continue
            if is_unstained_name(self.samples['all_samples'][path], path, negative=True):
                return path
        return None

    def gating_signature(self, control) -> str | None:
        """Identifies the gates a single-stain control's profile is computed
        from, as applied to each sample they gate (per-sample overrides
        included): the positive and internal negative gates on the control
        sample and the "Neg Unstained" gate on its unstained negative, with
        the size and modification time of both files, so a file replaced
        under the same name changes it. None for other control types."""
        if (control.get('control_type') != 'Single Stained Spectral Control'
                or not control.get('sample_name') or not control.get('gate_label')):
            return None
        all_samples_rev = {v: k for k, v in self.samples['all_samples'].items()}
        sample_path = control_tube_path(self.samples, control)
        if sample_path is None:
            return None
        gating = control_gating(self.controller)
        strategy = gating.gating
        own_gates = [g for g in (control['gate_label'], control.get('neg_gate_label') or f'Neg {control["label"]}')
                     if strategy.find_matching_gate_paths(g)]
        parts = [gating.chain_signature(sample_path, own_gates)]
        neg_name = control.get('universal_negative_name') or ''
        if neg_name == INTERNAL_NEGATIVE_SENTINEL:
            neg_path = None
        elif neg_name:
            neg_path = all_samples_rev.get(neg_name)
        else:
            neg_path = self._unstained_sample_path()
        if neg_path is not None and strategy.find_matching_gate_paths('Neg Unstained'):
            parts.append(gating.chain_signature(neg_path, ['Neg Unstained']))
        parts.append(json.dumps(file_records(
            self.experiment_dir, [sample_path] + ([neg_path] if neg_path is not None else []))))
        parts.append(str(self.controller.experiment.process.get('negative_type')))
        parts.append(str(control.get('use_cleaned')))
        return '|'.join(parts)

    def get_unstained_negative(self):
        try:
            sample_path = self._unstained_sample_path()
            if sample_path:
                full_sample_path = str(self.experiment_dir / sample_path)
                sample = sample_from_fcs(full_sample_path)

                positive_gate_label = 'Pos Unstained'
                negative_gate_label = 'Neg Unstained'
                # Use the persistent cytometry store, not the ephemeral runtime view —
                # data_for_cytometry_plots_raw['plots'] may be None if no sample is loaded.
                raw_plots = self.controller.experiment.cytometry['raw_plots']

                for target_gate_label in [positive_gate_label, negative_gate_label]:
                    if not self.raw_gating.find_matching_gate_paths(target_gate_label):
                        # Use the actual scatter channels from the morph plot, not hardcoded FSC-A/SSC-A
                        morph_plot = next(
                            (p for p in raw_plots if p['type'] == 'hist2d' and p.get('source_gate') == 'root'
                             and p['channel_x'] in self.controller.experiment.settings['raw']['event_channels_pnn']
                             and p['channel_y'] in self.controller.experiment.settings['raw']['event_channels_pnn']),
                            None
                        )
                        _sp = self.controller.experiment.settings['raw'].get('scatter_param', ['FSC-A', 'SSC-A'])
                        channel_x = morph_plot['channel_x'] if morph_plot else _sp[0]
                        channel_y = morph_plot['channel_y'] if morph_plot else _sp[1]
                        dim_x = Dimension(channel_x, range_min=0.2, range_max=0.8, transformation_ref=channel_x)
                        dim_y = Dimension(channel_y, range_min=(0.1 if target_gate_label == positive_gate_label else 0.3),
                                                    range_max=(0.7 if target_gate_label == positive_gate_label else 0.9),
                                                    transformation_ref=channel_y)
                        target_gate = gates.RectangleGate(target_gate_label, dimensions=[dim_x, dim_y])
                        base_gate_label, base_path = resolve_base_gate(self.raw_gating, self.controller.experiment.process.get('base_gate_priority_order', []))
                        self.raw_gating.add_gate(target_gate, gate_path=base_path)

                        target_plot = None
                        for plot in raw_plots:
                            if (plot['type'] == 'hist2d'
                                    and plot['channel_x'] == channel_x
                                    and plot['channel_y'] == channel_y
                                    and plot['source_gate'] == 'root'
                                    and not set(plot['child_gates']) - {positive_gate_label, negative_gate_label}):
                                target_plot = plot
                        if not target_plot:
                            target_plot = {'type': 'hist2d', 'channel_x': channel_x, 'channel_y': channel_y,
                                        'source_gate': 'root', 'child_gates': [positive_gate_label, negative_gate_label]}
                            raw_plots.append(target_plot)
                            if self.bus:
                                self.bus.showNewPlot.emit('raw')
                        if target_gate_label not in target_plot['child_gates']:
                            target_plot['child_gates'].append(target_gate_label)

                        if self.bus:
                            self.bus.changedGatingHierarchy.emit('raw', target_gate_label)

                _col_order = self.controller.experiment.settings['raw'].get('whitelisted_pnn')
                _ecpnn = self.controller.experiment.settings['raw']['event_channels_pnn']
                try:
                    _all_events = sample.get_events('raw', col_order=_col_order)
                except (KeyError, ValueError):
                    _all_events = sample.get_events('raw')
                    _col_order = None
                _pnn = _col_order if _col_order is not None else sample.pnn_labels
                self.unstained_negative, n_neg = get_profile(
                    sample, negative_gate_label, control_gating(self.controller),
                    self.controller.filtered_raw_fluorescence_channel_ids,
                    preloaded_events=_all_events, preloaded_pnn=_pnn,
                    event_channels_pnn=_ecpnn, sample_key=sample_path, return_n_events=True,
                )
                self.low_events.note(self.samples['all_samples'][sample_path], negative_gate_label, n_neg)
                return True
            else:
                raise Exception(
                    'No unstained sample found. Name a control "Unstained", or right-click '
                    'any sample in the sample panel and choose "Mark as Unstained".'
                )
        except Exception as e:
            text = f'Failed to generate profile of unstained negative. {e}.'
            warnings.warn(text)
            self.low_events.report(text)
            return False


    def _get_negative_events(self, control) -> np.ndarray | None:
        """
        Resolve and return raw fluorescence event array for the negative of *control*.

        Priority order:
          1. control["universal_negative_name"] — per-control assignment
          2. Global unstained fallback (negative_type == "unstained")
          3. None — caller falls back to existing gate-mean path

        Results are cached by tube name so each FCS file is loaded at most once.
        """
        tube_name = control.get('universal_negative_name') or ''

        # Explicit per-control opt-out: use the internal (same-sample) negative
        if tube_name == INTERNAL_NEGATIVE_SENTINEL:
            return None

        # Fallback to global unstained if no per-control assignment
        if not tube_name:
            if self.controller.experiment.process.get('negative_type') == 'unstained':
                tube_name = default_cell_unstained(self.samples, self.controller.experiment.process) or ''
            if not tube_name:
                return None

        if tube_name in self._negative_events_cache:
            return self._negative_events_cache[tube_name]

        # Resolve path from tube name
        all_samples_reverse = {v: k for k, v in self.samples['all_samples'].items()}
        rel_path = all_samples_reverse.get(tube_name)
        if rel_path is None:
            warnings.warn(f'_get_negative_events: tube "{tube_name}" not found in samples.')
            return None

        full_path = str(self.experiment_dir / rel_path)
        try:
            sample = sample_from_fcs(full_path)
            gate_label = 'Neg Unstained' if self.raw_gating.find_matching_gate_paths('Neg Unstained') else None
            layout = raw_layout(self.controller)
            events = get_raw_events(sample, layout['fl_ids'],
                                    gate_label=gate_label, gating_strategy=control_gating(self.controller),
                                    col_order=layout['col_order'], sample_key=rel_path)
            self._negative_events_cache[tube_name] = events
            return events
        except Exception as e:
            warnings.warn(f'_get_negative_events: failed to load "{tube_name}": {e}')
            return None
    

    def generate(self, control, search_results):
        """Compute and store the profile of *control*; False when it cannot be made.
        Gates with too few events are reported in one warning per call unless
        a collecting low_events log is set for a batch."""
        if self.low_events.entries is not None:
            return self._generate(control, search_results)
        self.low_events.entries = []
        try:
            return self._generate(control, search_results)
        finally:
            text = self.low_events.text()
            self.low_events.entries = None
            self.low_events.report(text)

    def _generate(self, control, search_results):
        if control['control_type'] == 'Single Stained Spectral Control':
            try:
                if control['sample_name'] and control['gate_label']:
                    gating_signature = self.gating_signature(control)
                    tubename = control['sample_name']
                    sample_path = control_tube_path(self.samples, control)
                    if sample_path is None:
                        raise ValueError(f'"{tubename}" does not identify one sample of the experiment '
                                         f'(no sample has that name, or several do and none is the stored file).')
                    nevents = self.samples['all_sample_nevents'][sample_path]
                    if nevents > 0:
                        full_sample_path = str(self.experiment_dir / sample_path)
                        control['sample_path'] = full_sample_path

                        positive_gate_label = control['gate_label']
                        
                        # use cleaned event pool when available and opted in
                        cleaned_store = self.controller.cleaned_events
                        cleaned = cleaned_store.get(control['label']) if control.get('use_cleaned') is not False else None
                        if (cleaned is not None and cleaned.get('spectrum')
                                and cleaned_result_matches(control, cleaned, self.experiment_dir)):
                            profile = np.array(cleaned['spectrum'], dtype=float)
                            if profile.max() <= 0:
                                raise Exception(f'Cleaned spectrum for "{control["label"]}" is zero — re-run Clean Controls.')
                            profile = profile / profile.max()
                            if not control.get('gate_channel_locked'):
                                control['gate_channel'] = self.fluorescence_channels_pnn[int(np.argmax(profile))]
                            self.profiles[control['label']] = profile.tolist()
                            self.profile_gating[control['label']] = gating_signature
                            return True

                        # FCS load only needed for non-cleaned path
                        if not self.raw_gating.find_matching_gate_paths(positive_gate_label):
                            raise Exception(f'Positive gate label {positive_gate_label} not present in Raw Data. ')
                        sample = sample_from_fcs(full_sample_path)
                        _col_order = self.controller.experiment.settings['raw'].get('whitelisted_pnn')
                        _ecpnn = self.controller.experiment.settings['raw']['event_channels_pnn']
                        try:
                            _all_events = sample.get_events('raw', col_order=_col_order)
                        except (KeyError, ValueError):
                            _all_events = sample.get_events('raw')
                            _col_order = None
                        _pnn = _col_order if _col_order is not None else sample.pnn_labels

                        positive_profile, n_pos = get_profile(
                            sample, positive_gate_label, control_gating(self.controller),
                            self.controller.filtered_raw_fluorescence_channel_ids,
                            preloaded_events=_all_events, preloaded_pnn=_pnn,
                            event_channels_pnn=_ecpnn, sample_key=sample_path, return_n_events=True,
                        )
                        self.low_events.note(control['label'], positive_gate_label, n_pos)

                        universal_neg_name = control.get('universal_negative_name') or ''
                        explicit_internal = (universal_neg_name == INTERNAL_NEGATIVE_SENTINEL)
                        use_unstained = (
                            self.controller.experiment.process['negative_type'] == 'unstained'
                            and not explicit_internal
                        )

                        if use_unstained:
                            # Resolve the specific unstained FCS for this control:
                            # (1) per-control universal_negative_name, (2) global Unstained sample.
                            # If neither is available, fall back to internal negative with a warning.
                            resolved_unstained = None

                            if universal_neg_name and not explicit_internal:
                                # Per-control assignment — load it directly.
                                # Ensure Neg Unstained gate exists first (get_unstained_negative
                                # creates it if absent; it is idempotent if already present).
                                if self.unstained_negative is None:
                                    self.get_unstained_negative()
                                all_samples_rev = {v: k for k, v in self.samples['all_samples'].items()}
                                neg_rel_path = all_samples_rev.get(universal_neg_name)
                                if neg_rel_path:
                                    neg_full_path = str(self.experiment_dir / neg_rel_path)
                                    neg_sample = sample_from_fcs(neg_full_path)
                                    neg_gate_label = 'Neg Unstained'
                                    if self.raw_gating.find_matching_gate_paths(neg_gate_label):
                                        # neg_sample is a different file — load its own event block.
                                        try:
                                            _neg_events = neg_sample.get_events('raw', col_order=_col_order)
                                        except (KeyError, ValueError):
                                            _neg_events = neg_sample.get_events('raw')
                                        _neg_pnn = _col_order if _col_order is not None else neg_sample.pnn_labels
                                        resolved_unstained, n_neg = get_profile(
                                            neg_sample, neg_gate_label, control_gating(self.controller),
                                            self.controller.filtered_raw_fluorescence_channel_ids,
                                            preloaded_events=_neg_events, preloaded_pnn=_neg_pnn,
                                            event_channels_pnn=_ecpnn, sample_key=neg_rel_path,
                                            return_n_events=True,
                                        )
                                        self.low_events.note(universal_neg_name, neg_gate_label, n_neg)
                                    else:
                                        warnings.warn(f'{control["label"]}: unstained negative "{universal_neg_name}" has no "Neg Unstained" gate — using internal negative.')
                                else:
                                    warnings.warn(f'{control["label"]}: unstained negative "{universal_neg_name}" not found in samples — using internal negative.')
                            else:
                                # Global unstained fallback
                                if self.unstained_negative is None:
                                    self.get_unstained_negative()
                                resolved_unstained = self.unstained_negative

                            if resolved_unstained is not None:
                                negative_profile = resolved_unstained
                            else:
                                # No unstained available for this control — fall back gracefully
                                warnings.warn(f'{control["label"]}: no unstained negative available — using internal negative.')
                                self.low_events.report(f'{control["label"]}: no unstained negative available, using internal negative.')
                                use_unstained = False  # drop through to internal path below

                        if not use_unstained:
                            if 'unstained' in control['label'].lower():
                                negative_gate_label = positive_gate_label
                            else:
                                # Prefer an explicitly set neg_gate_label; fall back to
                                # the auto-constructed name for backwards compatibility
                                # with experiments generated before this field existed.
                                negative_gate_label = (
                                    control.get('neg_gate_label')
                                    or f'Neg {control["label"]}'
                                )

                            if not self.raw_gating.find_matching_gate_paths(negative_gate_label):
                                raise Exception(f'Internal negative gate "{negative_gate_label}" not present in Raw Data. '
                                                f'Please run Auto-Generate to recreate spectral gates, '
                                                f'or select the correct Negative Gate in the Spectral Model Editor.')

                            negative_profile, n_neg = get_profile(
                                sample, negative_gate_label, control_gating(self.controller),
                                self.controller.filtered_raw_fluorescence_channel_ids,
                                preloaded_events=_all_events, preloaded_pnn=_pnn,
                                event_channels_pnn=_ecpnn, sample_key=sample_path, return_n_events=True,
                            )
                            self.low_events.note(control['label'], negative_gate_label, n_neg)

                        profile = positive_profile - negative_profile
                        if profile.sum() == 0:
                            profile = positive_profile

                        profile_warning = None
                        if profile.sum() > 0:
                            profile = profile / profile.max()  # max normalisation
                        else:
                            profile_warning = (
                                f'"{control["label"]}" has a negative profile — the negative '
                                f'gate has higher mean fluorescence than the positive. '
                                f'Run Control Cleaning to fix this.'
                            )
                            warnings.warn(profile_warning)
                            if self.negative_profile_warnings is not None:
                                self.negative_profile_warnings.append(control['label'])
                            elif self.bus:
                                self.bus.warningMessage.emit(profile_warning)
                            abs_max = np.abs(profile).max()
                            profile = np.abs(profile) / abs_max if abs_max > 0 else positive_profile

                        control['profile_warning'] = profile_warning
                        if not control.get('gate_channel_locked'):
                            # Orthogonalised peak search
                            layout = raw_layout(self.controller)
                            pos_events_raw = get_raw_events(
                                sample, layout['fl_ids'],
                                gate_label=positive_gate_label, gating_strategy=control_gating(self.controller),
                                col_order=layout['col_order'], sample_key=sample_path,
                            )
                            neg_events_raw = self._get_negative_events(control)
                            if (pos_events_raw is not None and len(pos_events_raw) > 1
                                    and neg_events_raw is not None and len(neg_events_raw) > 1):
                                af_mean = neg_events_raw.mean(axis=0)
                                peak_idx = find_empirical_peak(pos_events_raw, af_mean)
                            else:
                                peak_idx = int(np.argmax(profile))
                            control['gate_channel'] = self.fluorescence_channels_pnn[peak_idx]
                        profile = profile.tolist()
                        self.profiles[control['label']] = profile
                        self.profile_gating[control['label']] = gating_signature
                        return True

            except Exception as e:
                text = f'Failed to generate profile. {e}'
                warnings.warn(text)
                self.low_events.report(text)
                return False

        elif control['control_type'] == 'Single Stained Spectral Control from Library':
            # search_results maps reference library profile id -> {channel: value}
            profile_id = profile_id_from_description(control['sample_name'])
            by_channel = search_results.get(profile_id) if search_results else None
            if by_channel and all(ch in by_channel for ch in self.fluorescence_channels_pnn):
                self.profiles[control['label']] = [float(by_channel[ch]) for ch in self.fluorescence_channels_pnn]
                return True

        elif control['control_type'] == 'Channel Assignment':
            if control['gate_channel']:
                n = self.fluorescence_channels_pnn.index(control['gate_channel'])
                profile = np.zeros(self.n_fluorophore_channels)
                profile[n] = 1
                self.profiles[control['label']] = profile.tolist()
                return True

        # remove control from profiles dict if not set correctly
        self.profiles[control['label']] = None
        self.profiles.pop(control['label'])
        return False

    def pop_control(self, label):
        self.profiles[label] = None
        self.profiles.pop(label)

class SpectralAutoGenerator(QObject):
    generationFinished = Signal()

    def __init__(self, bus, controller, preferred_unstained: str | None = None,
                 previous_controls: list[dict] | None = None, defer_model_update: bool = False):
        super().__init__()

        # connect
        self.controller = controller
        self.bus = bus

        self.event_channels_pnn = self.controller.experiment.settings['raw']['event_channels_pnn']

        self.controller.filter_raw_fluorescence_channels()
        self.fluorescence_channel_ids = self.controller.filtered_raw_fluorescence_channel_ids
        self.fluorescence_channels_pnn = [self.event_channels_pnn[i] for i in self.fluorescence_channel_ids]

        self.raw_gating = self.controller.raw_gating
        self.raw_plots = self.controller.data_for_cytometry_plots_raw['plots']
        self.spectral_model = self.controller.experiment.process['spectral_model']
        self.profiles = self.controller.experiment.process['profiles']
        self.samples = self.controller.experiment.samples
        self.experiment_dir = self.controller.experiment_dir
        self.preferred_unstained = preferred_unstained  # tube name hint from editor
        self.previous_controls = previous_controls or []  # model being replaced, for label restore
        # caller cleans the controls next and emits spectralModelUpdated itself
        self.defer_model_update = defer_model_update

        self.spectral_model.clear()
        self.profiles.clear()
        self.unstained_negative = None
        self.unstained_negative_events = None          # cells unstained raw events
        self.bead_unstained_events = {}                # bead unstained raw events by path
        self.negative_profile_warnings = []            # labels; shown once at end of run()
        self.insufficient_events_warnings = []         # tubenames; shown once at end of run()
        self.mismatched_controls = []                  # tubenames lacking the experiment's channels; shown once at end of run()
        self.missing_controls = []                     # control files no longer on disk; shown once at end of run()
        self.unscaled_controls = []                    # (tubename, channel) whose peak channel has no fluorescence scale
        self.low_events = LowEventLog(controller, bus, collect=True)   # shown once at end of run()

        self.progress_target = len(self.samples['single_stain_controls'])
        # self.progress_target = len(self.samples['single_stain_controls'][:5]) # quick test

        # (sample name, label, sample path, particle_type (cells/beads), control_type (positive only, positive and negative, autofluorescence), gate channel
        self.base_gate_label, _ = resolve_base_gate(self.controller.raw_gating, self.controller.experiment.process['base_gate_priority_order'])

    @Slot()
    def run(self):
        """Generate the spectral model; always ends with generationFinished."""
        try:
            self._generate()
        except Exception as e:
            logger.exception('SpectralAutoGenerator: auto-generation failed')
            self._report_warning(f'Auto-generate spectral controls failed: {e}')
        finally:
            self.generationFinished.emit()

    def _generate(self):
        if not self.fluorescence_channel_ids:
            self._report_warning(
                'No fluorescence channels are in use, so spectral controls could not be made.\n\n'
                'By default only area channels (names ending in -A) are used. If your files hold height channels '
                'only, choose "Using all fluorescence channels" above the spectral model and try again.')
            return
        self.get_unstained_negative(particle_type='Cells')
        self.get_unstained_negative(particle_type='Beads')
        if self.unstained_negative is None:
            if self.bus:
                QTimer.singleShot(100, lambda: self.bus.statusMessage.emit(
                    'No unstained sample found — using internal negatives for profile extraction.'))
        for n in range(self.progress_target):
            if self.bus:
                self.bus.progress.emit(n, self.progress_target)
            try:
                success = self.generate_spectral_control(n)
            except FileNotFoundError:
                self.missing_controls.append(self.samples['single_stain_controls'][n])
                success = False
            if not success:
                if self.bus:
                    QTimer.singleShot(100, lambda: self.bus.statusMessage.emit(
                        f'Failed to generate profile of spectral control {n}.'))
                continue
            if self.bus:
                self.bus.spectralControlAdded.emit()

        renamed = restore_user_labels(self.spectral_model, self.profiles, self.previous_controls)
        if renamed:
            logger.info(f'SpectralAutoGenerator: restored previous labels {renamed}')
            self.negative_profile_warnings = [renamed.get(label, label) for label in self.negative_profile_warnings]
            self.low_events.entries = [(renamed.get(name, name), gate, n) for name, gate, n in self.low_events.entries]

        for index, plot in enumerate(self.raw_plots):
            if self.bus:
                self.bus.updateRois.emit('raw', index)

        logger.info('SpectralAutoGenerator: regenerated spectral model and raw gating hierarchy:')
        logger.info(self.raw_gating.get_gate_hierarchy(output='ascii'))

        # with deferred update, profiles and gate counts are rechecked after cleaning
        if self.bus and self.negative_profile_warnings and not self.defer_model_update:
            labels = ', '.join(f'"{label}"' for label in self.negative_profile_warnings)
            combined_warning = (
                f'The following control(s) have a negative profile — the negative gate '
                f'has higher mean fluorescence than the positive: {labels}.\n\n'
                f'These controls have been added but will not unmix correctly. '
                f'Run Control Cleaning to fix this.'
            )
            self._report_warning(combined_warning)

        if self.bus and self.insufficient_events_warnings:
            tubenames = ', '.join(f'"{name}"' for name in self.insufficient_events_warnings)
            combined_insufficient = (
                f'The following sample(s) have fewer than two events in the '
                f'"{self.base_gate_label}" base gate, so a spectral control could not be '
                f'defined for them: {tubenames}.\n\n'
                f'Adjust the "{self.base_gate_label}" gate to make sure the relevant events '
                f'for all your single stain control samples are within it.'
            )
            self._report_warning(combined_insufficient)

        if self.bus and self.mismatched_controls:
            tubenames = ', '.join(f'"{name}"' for name in self.mismatched_controls)
            self._report_warning(
                f'The following control(s) do not contain the experiment\'s channels, so no '
                f'spectral control was made for them: {tubenames}.\n\n'
                f'If they were acquired on the same instrument and settings as your samples, '
                f'run Import FCS Files (File menu) to update the experiment configuration. '
                f'Otherwise, these controls cannot be used.'
            )

        if self.bus and self.missing_controls:
            paths = ', '.join(f'"{path}"' for path in self.missing_controls)
            self._report_warning(
                f'The following control file(s) are no longer in the experiment folder, so no '
                f'spectral control was made for them: {paths}.\n\n'
                f'Refresh the sample list, or put the files back.'
            )

        if self.bus and self.unscaled_controls:
            names = ', '.join(f'"{name}" ({channel})' for name, channel in self.unscaled_controls)
            self._report_warning(
                f'The brightest channel of the following control(s) has no fluorescence scale, so no spectral '
                f'control was made for them: {names}.\n\n'
                f'On the Raw Data tab, right-click a plot of that channel and choose "Reset Axes", then try again.'
            )

        low_event_text = self.low_events.text()
        if self.bus and low_event_text and not self.defer_model_update:
            self._report_warning(low_event_text)

        if self.bus:
            self.bus.progress.emit(self.progress_target, self.progress_target)
            if not self.defer_model_update:
                self.bus.spectralModelUpdated.emit()
                self.bus.showSelectedProfiles.emit([])

    def _report_warning(self, text: str):
        """Hold the warning in the controller's collector when one is active, so the
        caller can show everything in one dialog after the run; otherwise show it at once."""
        collector = self.controller.warning_collector
        if collector is not None:
            collector.append(text)
        elif self.bus:
            self.bus.warningMessage.emit(text)

    def get_unstained_negative(self, particle_type: str = 'Cells') -> bool:
        """
        Locate the unstained sample for *particle_type*, create the 'Neg Unstained'
        gate if absent, then cache the profile and raw events.

        particle_type='Cells': prefer a sample that is not a bead sample.
        particle_type='Beads': every unstained bead sample (see particle_type.is_bead_sample);
        each bead control uses the one matching its scatter (match_bead_unstained).

        Stores results in:
            self.unstained_negative          (profile vector, Cells only)
            self.unstained_negative_events   (raw array, Cells)
            self.bead_unstained_events       (raw arrays by path, Beads)

        Returns True if an unstained was found and loaded, False otherwise.
        Does NOT modify negative_type on failure.
        """
        try:
            manually_unstained = set(self.samples.get('unstained_samples', []))

            def _is_unstained(path: str, name: str) -> bool:
                return path in manually_unstained or is_unstained_name(name, path, negative=True)

            def _is_bead(path: str, name: str) -> bool:
                return is_bead_sample(self.samples, path, name)

            sample_path = None
            # Search: manually tagged first, then regex, filtered by particle type
            candidates = [
                path for path, name in self.samples['all_samples'].items()
                if _is_unstained(path, name)
            ]
            bead_candidates = [p for p in candidates if _is_bead(p, self.samples['all_samples'][p])]
            if particle_type == 'Beads':
                sample_path = (bead_candidates or [None])[0]
            else:
                # Honour editor hint for Cells unstained when available.
                if self.preferred_unstained:
                    all_samples_rev = {v: k for k, v in self.samples['all_samples'].items()}
                    sample_path = all_samples_rev.get(self.preferred_unstained)
                if not sample_path:
                    sample_path, _ = select_cell_unstained(
                        self.controller, control_gating(self.controller), self.base_gate_label)
                if not sample_path:
                    cell_candidates = [p for p in candidates if not _is_bead(p, self.samples['all_samples'][p])]
                    sample_path = (cell_candidates or candidates or [None])[0]
                if sample_path:
                    # the other places a default cell unstained is needed read it from here
                    self.controller.experiment.process['default_cell_unstained'] = self.samples['all_samples'][sample_path]

            if not sample_path:
                logger.info(f'get_unstained_negative: no unstained found for particle_type={particle_type!r}.')
                return False

            full_sample_path = str(self.experiment_dir / sample_path)
            sample = sample_from_fcs(full_sample_path)

            # Create 'Neg Unstained' gate anchored under base gate
            negative_gate_label = 'Neg Unstained'
            if self.base_gate_label != 'root' and self.raw_gating.find_matching_gate_paths(self.base_gate_label):
                base_path = tuple(list(self.raw_gating.find_matching_gate_paths(self.base_gate_label)[0]) + [self.base_gate_label])
            else:
                base_path = ('root',)

            if not self.raw_gating.find_matching_gate_paths(negative_gate_label):
                channel_x = self.fluorescence_channels_pnn[0]
                dim_x = Dimension(channel_x, range_min=0.0, range_max=1.0, transformation_ref=channel_x)
                neg_gate = gates.RectangleGate(negative_gate_label, dimensions=[dim_x])
                self.raw_gating.add_gate(neg_gate, gate_path=base_path)
                if self.bus:
                    self.bus.changedGatingHierarchy.emit('raw', negative_gate_label)
                target_plot = None
                for plot in self.raw_plots:
                    if (plot['type'] == 'hist1d'
                            and plot['channel_x'] == channel_x
                            and plot['source_gate'] == self.base_gate_label
                            and not set(plot['child_gates']) - {negative_gate_label}):
                        target_plot = plot
                if not target_plot:
                    target_plot = {'type': 'hist1d', 'channel_x': channel_x,
                                   'source_gate': self.base_gate_label, 'child_gates': []}
                    self.raw_plots.append(target_plot)
                    if self.bus:
                        self.bus.showNewPlot.emit('raw')
                if negative_gate_label not in target_plot['child_gates']:
                    target_plot['child_gates'].append(negative_gate_label)

            layout = raw_layout(self.controller)
            raw_events = get_raw_events(
                sample, layout['fl_ids'],
                gate_label=self.base_gate_label,
                gating_strategy=control_gating(self.controller),
                col_order=layout['col_order'],
                sample_key=sample_path,
            )
            self.low_events.note(self.samples['all_samples'][sample_path], self.base_gate_label, len(raw_events))

            if particle_type == 'Beads':
                self.bead_unstained_events[sample_path] = raw_events
                for path in bead_candidates[1:]:
                    other = sample_from_fcs(str(self.experiment_dir / path))
                    self.bead_unstained_events[path] = get_raw_events(
                        other, layout['fl_ids'],
                        gate_label=self.base_gate_label,
                        gating_strategy=control_gating(self.controller),
                        col_order=layout['col_order'],
                        sample_key=path,
                    )
                    self.low_events.note(self.samples['all_samples'][path], self.base_gate_label,
                                         len(self.bead_unstained_events[path]))
            else:
                _col_order = self.controller.experiment.settings['raw'].get('whitelisted_pnn')
                _ecpnn = self.controller.experiment.settings['raw']['event_channels_pnn']
                try:
                    _all_events = sample.get_events('raw', col_order=_col_order)
                except (KeyError, ValueError):
                    _all_events = sample.get_events('raw')
                    _col_order = None
                _pnn = _col_order if _col_order is not None else sample.pnn_labels
                self.unstained_negative = get_profile(
                    sample, self.base_gate_label,
                    control_gating(self.controller), self.fluorescence_channel_ids,
                    preloaded_events=_all_events, preloaded_pnn=_pnn,
                    event_channels_pnn=_ecpnn, sample_key=sample_path,
                )
                self.unstained_negative_events = raw_events

            logger.info(
                f'get_unstained_negative: {len(raw_events)} events '
                f'from "{self.samples["all_samples"][sample_path]}" for particle_type={particle_type!r}.'
            )
            return True

        except Exception as e:
            logger.warning(f'get_unstained_negative: failed for particle_type={particle_type!r}: {e}')
            return False

    @timer
    def generate_spectral_control(self, n):
        sample_path = self.samples['single_stain_controls'][n]

        if (self.base_gate_label != 'root'
                and not self.raw_gating.find_matching_gate_paths(self.base_gate_label)):
            warnings.warn(
                f'Autogenerate: base gate "{self.base_gate_label}" not found in the '
                f'shared raw gating hierarchy.'
            )
            return False

        nevents = self.samples['all_sample_nevents'][sample_path]
        tubename = self.samples['all_samples'][sample_path]
        if nevents > 0:
            # Skip samples named as unstained or "Negative", or that have been
            # manually marked as unstained by the user.
            # Users can still add them manually via the +Add Control button.
            manually_unstained = set(self.samples.get('unstained_samples', []))
            if is_unstained_name(tubename, sample_path, negative=True) or sample_path in manually_unstained:
                logger.info(f'generate_spectral_control: skipping "{tubename}" (matches unstained/negative pattern or manually marked as unstained)')
                return True

            # bead list (name, scatter or user), else the name
            match = re.findall('([Cc]ells|[Bb]eads)', tubename)
            if sample_path in self.samples.get('bead_checked_samples', []):
                particle_type = 'Beads' if sample_path in self.samples.get('bead_samples', []) else 'Cells'
            elif match:
                particle_type = 'Cells' if 'cells' in match[0].lower() else 'Beads'
            else:
                particle_type = 'Cells'
                warnings.warn(f'Particle type of "{tubename}" not known from the bead list or name, assigning as Cells')
            # bead controls: the unstained bead sample matching their scatter, if any
            bead_match = match_bead_unstained(self.samples, sample_path) if particle_type == 'Beads' else None

            label, antigen = control_label_from_tubename(tubename)

            # discard if label is already in spectral model
            if label in [control['label'] for control in self.spectral_model]:
                pass
            else:
                full_sample_path = str(self.experiment_dir / sample_path)
                raw_settings = self.controller.experiment.settings['raw']
                check_pnn = raw_settings.get('whitelisted_pnn') or raw_settings['event_channels_pnn']
                if check_fcs_matches_experiment(full_sample_path, check_pnn, raw_settings['magnitude_ceiling']):
                    sample = sample_from_fcs(full_sample_path)

                    match = re.findall('([Uu]nstained)', label)
                    if match:
                        ...
                    else:
                        layout = raw_layout(self.controller)
                        pos_events_all = get_raw_events(
                            sample, layout['fl_ids'],
                            gate_label=self.base_gate_label,
                            gating_strategy=control_gating(self.controller),
                            col_order=layout['col_order'],
                            sample_key=sample_path,
                        )

                        if len(pos_events_all) < 2:
                            warnings.warn(f'Control sample has less than two events in base gate {self.base_gate_label}: cannot define spectral control')
                            self.insufficient_events_warnings.append(tubename)
                            return False

                        # Determine AF reference for orthogonalisation:
                        # use particle-type-matched unstained events if available,
                        # otherwise fall back to the bottom 25 % of this sample.
                        unstained_ref = (
                            self.bead_unstained_events.get(bead_match)
                            if particle_type == 'Beads'
                            else self.unstained_negative_events
                        )
                        if unstained_ref is not None and len(unstained_ref) > 1:
                            af_mean = unstained_ref.mean(axis=0)
                            af_ref_source = f'unstained ({particle_type})'
                        else:
                            n_bottom = max(2, len(pos_events_all) // 4)
                            order = np.argsort(pos_events_all.max(axis=1))
                            af_mean = pos_events_all[order[:n_bottom]].mean(axis=0)
                            af_ref_source = 'internal bottom-25%'

                        # find_empirical_peak returns an index into fluorescence_channel_ids
                        fluor_peak_idx = find_empirical_peak(pos_events_all, af_mean)
                        channel_id_best_match = self.fluorescence_channel_ids[fluor_peak_idx]
                        channel_x = self.event_channels_pnn[channel_id_best_match]
                        gate_channel = channel_x

                        logger.info(
                            f'generate_spectral_control: "{label}" empirical peak = {channel_x} '
                            f'(af_ref={af_ref_source}, fluor_peak_idx={fluor_peak_idx})'
                        )

                        channel_scale = self.raw_gating.transformations.get(channel_x)
                        if channel_scale is None:
                            axis = (self.controller.raw_transformations or {}).get(channel_x)
                            logger.error(f'generate_spectral_control: no fluorescence scale for peak channel '
                                         f'{channel_x} (axis type {getattr(axis, "id", None)}, '
                                         f'known to gating: {channel_x in self.raw_gating.transformations})')
                            self.unscaled_controls.append((tubename, channel_x))
                            return False

                        # Derive gate ranges from the peak channel distribution.
                        # fl_top / fl_bottom mirror the percentile approach in get_best_channel.
                        peak_vals = pos_events_all[:, fluor_peak_idx]
                        if len(peak_vals) > 100:
                            pos_percentile = settings.spectral_positive_gate_percent_retrieved
                            neg_percentile = settings.spectral_negative_gate_percent_retrieved
                        else:
                            pos_percentile = 50
                            neg_percentile = 50
                        fl_top    = np.percentile(peak_vals, [100 - pos_percentile, 100])
                        fl_bottom = np.percentile(peak_vals, [0, neg_percentile])

                        # Clamp positive gate upper edge to on-scale.
                        sat_value = self.controller.experiment.settings['raw']['magnitude_ceiling']
                        sat_threshold = sat_value * 0.99
                        fl_top[1] = min(fl_top[1], sat_threshold)
                        fl_top[0] = min(fl_top[0], fl_top[1] * 0.95)  # keep lower edge below upper

                        pos_range_min = channel_scale.apply(np.array([fl_top[0]]))[0]
                        pos_range_max = channel_scale.apply(np.array([fl_top[1]]))[0]
                        pos_dim_x = Dimension(channel_x, range_min=pos_range_min, range_max=pos_range_max, transformation_ref=channel_x)
                        positive_gate_label = 'Pos ' + label
                        positive_gate = gates.RectangleGate(positive_gate_label, dimensions=[pos_dim_x])

                        neg_range_min = channel_scale.apply(np.array([fl_bottom[0]]))[0]
                        neg_range_max = channel_scale.apply(np.array([fl_bottom[1]]))[0]
                        neg_dim_x = Dimension(channel_x, range_min=neg_range_min, range_max=neg_range_max, transformation_ref=channel_x)
                        negative_gate_label = 'Neg ' + label
                        negative_gate = gates.RectangleGate(negative_gate_label, dimensions=[neg_dim_x])

                        if self.raw_gating.find_matching_gate_paths(positive_gate_label):
                            self.raw_gating.remove_gate(positive_gate_label)
                        if self.raw_gating.find_matching_gate_paths(negative_gate_label):
                            self.raw_gating.remove_gate(negative_gate_label)
                        _, base_path = resolve_base_gate(self.raw_gating, [self.base_gate_label])
                        self.raw_gating.add_gate(positive_gate, gate_path=base_path)
                        self.raw_gating.add_gate(negative_gate, gate_path=base_path)
                        target_plot = None
                        for n, plot in enumerate(self.raw_plots):
                            if plot['type'] == 'hist1d' and plot['channel_x'] == channel_x:
                                target_plot = plot
                        if not target_plot:
                            target_plot = {
                                'type': 'hist1d',
                                'channel_x': channel_x,
                                'source_gate': self.base_gate_label,
                                'child_gates': [positive_gate_label, negative_gate_label]
                            }
                            self.raw_plots.append(target_plot)
                            if self.bus:
                                self.bus.showNewPlot.emit('raw')
                        if positive_gate_label not in target_plot['child_gates']:
                            target_plot['child_gates'].append(positive_gate_label)
                            target_plot['child_gates'].append(negative_gate_label)

                    if self.bus is not None:
                        self.bus.changedGatingHierarchy.emit('raw', negative_gate_label)
                        self.bus.changedGatingHierarchy.emit('raw', positive_gate_label)

                    ##### uncomment this to get more info to console. consider adding to gui
                    # report = self.raw_gating.gate_sample(sample).report.set_index('gate_name')  # Note this is slow
                    # print(f'{label}: explained variance {int(explained_variance * 100)}, best channel {self.event_channels_pnn[channel_id_best_match]}, brightest events {int(best_match)}/100, gate {report.loc[positive_gate_label]['count']}/100')

                    default_unstained = (
                        self.preferred_unstained
                        or default_cell_unstained(self.samples, self.controller.experiment.process)
                    )
                    assigned_negative = default_unstained or ''  # default; overridden for Beads below
                    # For bead controls, only use an unstained negative if available
                    if particle_type == 'Beads':
                        # No matching bead unstained: explicitly opt out of the
                        # global-unstained fallback (which is cell-only in ProfileUpdater)
                        # rather than leaving this blank. A blank value reads to
                        # ProfileUpdater.generate() as "no per-control override, use the
                        # global default" — silently pulling in the cell AF vector.
                        assigned_negative = (self.samples['all_samples'][bead_match] if bead_match
                                             else INTERNAL_NEGATIVE_SENTINEL)
                    control = {
                        'label': label,
                        'antigen': antigen,
                        'control_type': 'Single Stained Spectral Control', 
                        'particle_type': particle_type,
                        'gate_channel': gate_channel, 
                        'sample_name': tubename,
                        'sample_path': full_sample_path, 
                        'gate_label': positive_gate_label,
                        'neg_gate_label': negative_gate_label,
                        'universal_negative_name': assigned_negative,
                    }

                    _col_order = self.controller.experiment.settings['raw'].get('whitelisted_pnn')
                    _ecpnn = self.controller.experiment.settings['raw']['event_channels_pnn']
                    try:
                        _all_events = sample.get_events('raw', col_order=_col_order)
                    except (KeyError, ValueError):
                        _all_events = sample.get_events('raw')
                        _col_order = None
                    _pnn = _col_order if _col_order is not None else sample.pnn_labels

                    positive_profile, n_pos = get_profile(
                        sample, control['gate_label'], control_gating(self.controller),
                        self.fluorescence_channel_ids,
                        preloaded_events=_all_events, preloaded_pnn=_pnn,
                        event_channels_pnn=_ecpnn, sample_key=sample_path, return_n_events=True,
                    )
                    self.low_events.note(label, control['gate_label'], n_pos)
                    if (self.controller.experiment.process['negative_type'] == 'unstained'
                            and self.unstained_negative is not None):
                        negative_profile = self.unstained_negative
                    else:
                        negative_profile, n_neg = get_profile(
                            sample, negative_gate_label, control_gating(self.controller),
                            self.fluorescence_channel_ids,
                            preloaded_events=_all_events, preloaded_pnn=_pnn,
                            event_channels_pnn=_ecpnn, sample_key=sample_path, return_n_events=True,
                        )
                        self.low_events.note(label, negative_gate_label, n_neg)
                    profile = positive_profile - negative_profile
                    if profile.sum() == 0:
                        profile = positive_profile

                    profile_warning = None
                    if profile.sum() > 0:
                        profile = profile / profile.max()  # max normalisation
                    else:
                        # Negative profile: recover shape via abs() so the control
                        # still appears in the Profiles Viewer and can be cleaned.
                        profile_warning = (
                            f'"{control["label"]}" has a negative profile — the negative '
                            f'gate has higher mean fluorescence than the positive. '
                            f'The control has been added but will not unmix correctly. '
                            f'Run Control Cleaning to fix this.'
                        )
                        warnings.warn(profile_warning)
                        self.negative_profile_warnings.append(control['label'])
                        abs_max = np.abs(profile).max()
                        profile = np.abs(profile) / abs_max if abs_max > 0 else positive_profile

                    control['profile_warning'] = profile_warning  # None if clean
                    self.spectral_model.append(control)

                    profile = profile.tolist()
                    self.profiles[control['label']] = profile
                    return True
                else:
                    warnings.warn(f'Control sample "{tubename}" does not match experiment')
                    self.mismatched_controls.append(tubename)
                    return False

        else:
            warnings.warn('Invalid spectral control, no events')
            return True



# ---------------------------------------------------------------------------
# SpectralCleaner
# Runs saturation exclusion + brightest-event selection for all cell controls
# that have a universal_negative_name.  Stores CleanResult in
# controller.cleaned_events[label].
# ---------------------------------------------------------------------------

TARGET_N  = 50   # minimum events needed for a reliable profile
GATE_RESCUE_MIN_GAIN = 0.01   # cosine gain over the Cells gate needed to keep a narrowed scatter gate
NO_SHIPPED_RESCUE_REFERENCE = {'ID7000'}   # shipped profiles too far from these instruments' spectra to judge a gate rescue
MIN_EVENTS_FOR_CLEANING = 20   # below this, skip cleaning entirely — too few events for cosine/kNN selection to be meaningful

class SpectralCleaner(QObject):
    """
    Runs the AutoSpectral cleaning pipeline (saturation exclusion +
    brightest-event selection) for every eligible cell control.

    With refinement enabled (settings.spectral_cleaning_refine), each cleaned
    spectrum is then re-measured on the control's whole gated population
    (spectral_refinement.refine_row), and once every control is done the full
    panel is checked for residual spillover from each refined control, before
    and after refinement (spectral_refinement.crosstalk_check). The check
    reuses events kept from the cleaning pass, so files are only re-read for
    controls whose cleaning was already current.

    Instantiate, optionally move to a QThread, then call run().
    The caller is responsible for emitting bus.spectralModelUpdated after run()
    completes (e.g. via a QThread.finished signal), and for showing
    self.warnings, which run() never emits itself.
    """
    cleaningFinished = Signal()

    def __init__(self, bus, controller):
        super().__init__()
        self.bus = bus
        self.controller = controller
        self.experiment_dir  = controller.experiment_dir
        self.samples         = controller.experiment.samples
        self.spectral_model  = controller.experiment.process['spectral_model']
        self.cleaned_events  = controller.cleaned_events
        self.raw_gating      = controller.raw_gating
        self.event_channels_pnn = controller.experiment.settings['raw']['event_channels_pnn']
        controller.filter_raw_fluorescence_channels()
        self.fluor_ch_ids    = controller.filtered_raw_fluorescence_channel_ids
        self.ceiling         = controller.experiment.settings['raw']['magnitude_ceiling']
        self._cytometer_key: str | None = controller.experiment.settings['raw'].get('cytometer_db_col')
        self._collected_warnings: list[str] = []   # gathered across run()
        self.warnings: list[str] = []              # final list for the caller, read after cleaningFinished
        self.refine = settings.spectral_cleaning_refine_retrieved
        self.refine_settings = RefineSettings()
        self.unmixed_refinement = settings.spectral_cleaning_unmixed_refinement_retrieved
        self.unmixed_refinement_settings = UnmixedRefinementSettings()
        self._check_pools: dict = {}         # label -> CheckPool, for this run only
        self._negative_refs: dict = {}       # unstained tube -> (float32 subsample, mean spectrum)
        self._rng = np.random.default_rng(0)
        self._refine_seconds = 0.0
        self._low_events = LowEventLog(controller, bus, collect=True)
        # Read by the caller after cleaningFinished. substitutions: one dict per
        # control switched to another tube of its fluorophore (the fields to set
        # on the control); unresolved: labels still showing no clear stain;
        # tried: per unresolved label, the other tubes assessed and what each showed.
        self.substitutions: list[dict] = []
        self.unresolved: list[str] = []
        self.tried: dict[str, list[tuple[str, str]]] = {}
        # gate_rescues: one dict per control given a narrowed per-sample scatter
        # gate (_rescue_by_gate), with the gate and negative for the caller to set.
        self.gate_rescues: list[dict] = []

    @Slot()
    def run(self):
        """Clean the controls; always ends with cleaningFinished, a failure reported in self.warnings."""
        try:
            self._clean_all()
        except Exception as e:
            logger.exception('SpectralCleaner: cleaning failed')
            self.warnings = list(self._collected_warnings) + [f'Clean Controls failed: {e}']
            self._collected_warnings = []
        finally:
            self.cleaningFinished.emit()

    def _clean_all(self):
        self._collected_warnings = []
        self._low_events = LowEventLog(self.controller, self.bus, collect=True)
        self._check_pools = {}
        self._negative_refs = {}
        self._refine_seconds = 0.0
        self.substitutions = []
        self.unresolved = []
        self.tried = {}
        self.gate_rescues = []
        t_start = time.perf_counter()

        model_controls = []
        seen_labels = set()
        for c in self.spectral_model:
            if c.get('label') and c['label'] not in seen_labels:
                seen_labels.add(c['label'])
                model_controls.append(c)

        eligible_external = [
            c for c in model_controls
            if c.get('control_type') == 'Single Stained Spectral Control'
            and c.get('sample_name')
            and c.get('particle_type') == 'Cells'
            and c.get('universal_negative_name')
            and c.get('universal_negative_name') != INTERNAL_NEGATIVE_SENTINEL
        ]

        eligible_internal = [
            c for c in model_controls
            if c.get('control_type') == 'Single Stained Spectral Control'
            and c.get('sample_name')
            and (
                c.get('particle_type') == 'Beads'
                or c.get('universal_negative_name') == INTERNAL_NEGATIVE_SENTINEL
            )
        ]

        all_eligible = eligible_external + eligible_internal
        total = len(all_eligible) * (2 if self.refine else 1)
        if self.unmixed_refinement:
            total += len(eligible_external)

        for n, control in enumerate(eligible_external):
            if self.bus:
                self.bus.progress.emit(n, total)
            if not self._is_cleaning_current(control):
                self._clean_one(control)
            else:
                logger.info(f'SpectralCleaner: skipping "{control["label"]}" — result already current.')

        for n, control in enumerate(eligible_internal):
            if self.bus:
                self.bus.progress.emit(len(eligible_external) + n, total)
            if not self._is_cleaning_current(control):
                self._clean_one(control)
            else:
                logger.info(f'SpectralCleaner: skipping "{control["label"]}" — result already current.')

        self._rescue_by_gate(eligible_external)
        self._replace_unclear_controls(all_eligible)
        self._check_unstained_lookalikes(eligible_external)
        t_unmixed = time.perf_counter()
        self._refine_unmixed(eligible_external, progress_offset=len(all_eligible), progress_total=total)
        n_unmixed = len(eligible_external) if self.unmixed_refinement else 0

        t_cleaned = time.perf_counter()
        if self.refine:
            self._check_panel(progress_offset=len(all_eligible) + n_unmixed, progress_total=total)
        t_checked = time.perf_counter()

        if self.bus:
            self.bus.progress.emit(total, total)

        logger.info(f'SpectralCleaner: cleaned {len(eligible_external)} cell controls '
                    f'and {len(eligible_internal)} internal/bead controls.')
        logger.info(
            f'SpectralCleaner: timing — cleaning {t_cleaned - t_start:.1f} s '
            f'(of which row refinement {self._refine_seconds:.1f} s, '
            f'unmixed-space refinement {t_cleaned - t_unmixed:.1f} s), '
            f'residual spillover check {t_checked - t_cleaned:.1f} s.'
        )
        self._check_pools = {}
        self._negative_refs = {}

        # Warnings are handed to the caller, which shows them in one dialog
        # together with the profile QC warnings once recalculation is done.
        unstained_text = unstained_warning_text(self.cleaned_events, [c['label'] for c in eligible_external])
        if unstained_text:
            self._collected_warnings.append(unstained_text)
        background_text = background_warning_text(self.cleaned_events, [c['label'] for c in all_eligible])
        if background_text:
            self._collected_warnings.append(background_text)
        low_event_text = self._low_events.text()
        if low_event_text:
            self._collected_warnings.append(low_event_text)
        self.warnings = list(self._collected_warnings)
        self._collected_warnings = []

    def _cleaning_fingerprint(self, control: dict) -> dict:
        """Return a dict of all inputs that determine what _clean_one will produce.
        If this matches what is stored in cleaned_events, the result is still current."""
        return {
            'sample_name': control.get('sample_name'),
            'gate_label': control.get('gate_label'),
            'universal_negative_name': control.get('universal_negative_name'),
            'particle_type': control.get('particle_type'),
            'fluor_ch_ids': list(self.fluor_ch_ids),
            'refine': bool(self.refine),
            'gating': self._gating_fingerprint(control),
            'files': self._files_fingerprint(control),
            'background_check': BACKGROUND_CHECK_VERSION,
        }

    def _files_fingerprint(self, control: dict) -> list:
        """[relative path, size, modification time] of the control's file and
        its negative's, so a file replaced under the same name is cleaned again."""
        all_samples_rev = {v: k for k, v in self.samples['all_samples'].items()}
        rel_paths = [control_tube_path(self.samples, control),
                     all_samples_rev.get(control.get('universal_negative_name') or '')]
        return file_records(self.experiment_dir, [path for path in rel_paths if path is not None])

    def _gating_fingerprint(self, control: dict, gating=None) -> str:
        """The gates _load_events applies, as applied to the control sample and
        to its negative (per-sample overrides included), with *gating* in place
        of the experiment's own when given."""
        gating = self._control_gating(control, gating)
        base_gate_label, _ = resolve_base_gate(self.raw_gating, self.controller.experiment.process.get('base_gate_priority_order', []))
        all_samples_rev = {v: k for k, v in self.samples['all_samples'].items()}
        parts = []
        rel_path = control_tube_path(self.samples, control)
        if rel_path is not None:
            parts.append(gating.chain_signature(rel_path, [base_gate_label]))
        neg_path = all_samples_rev.get(control.get('universal_negative_name') or '')
        if neg_path is not None:
            parts.append(gating.chain_signature(neg_path, [base_gate_label]))
        return '|'.join(parts)

    def _is_cleaning_current(self, control: dict) -> bool:
        """Return True if a valid cleaned result already exists for this control
        and its fingerprint matches the current control configuration."""
        label = control.get('label') or ''
        existing = self.cleaned_events.get(label)
        if not existing:
            return False
        stored_fp = existing.get('_fingerprint')
        if stored_fp is None:
            return False
        stored = {k: v for k, v in stored_fp.items() if k != 'gate_channels'}
        return stored == self._cleaning_fingerprint(control) and cleaned_result_matches(control, existing)
    
    def _load_events(self, control: dict, find_peak: bool = False, gating=None) -> dict | None:
        """Base-gated, saturation-excluded events of a control and its negative.

        *gating* (a SampleGating) gates both tubes in place of the
        experiment's own gating (control_gating); either way the negative of a
        cell control is cut to the control tube's own scatter gate when the
        tube has one (_control_gating).

        The expected peak is the control's major channel, or with *find_peak*
        the empirical peak of its events after removing the negative's mean
        (the dimmest quarter of the control without one), as auto-generate
        finds it.

        Returns None, with a collected warning, when the control cannot be
        cleaned: no negative assigned or found, or too few events. Raises on
        a missing sample file.
        """
        label = control['label']
        # --- load base-gate fluorescence + scatter events ---
        # Use the base gate (same pool as the autogenerator), not the narrow per-control positive gate.
        # The cleaner selects its own positives via  cosine filter.
        rel_path = control_tube_path(self.samples, control)
        if rel_path is None:
            raise FileNotFoundError(f'Sample "{control["sample_name"]}" not found in the experiment.')
        gating = self._control_gating(control, gating)
        full_path = str(self.experiment_dir / rel_path)
        sample = sample_from_fcs(full_path)

        base_gate_label, _ = resolve_base_gate(self.raw_gating, self.controller.experiment.process.get('base_gate_priority_order', []))

        layout = raw_layout(self.controller)  # column selectors for get_raw_events
        scatter_ch_ids = layout['sc_ids']
        scatter_ch_pnn = layout['col_order'] or self.event_channels_pnn

        pos_events, pos_scatter_all = get_raw_events(
            sample, layout['fl_ids'],
            gate_label=base_gate_label,
            gating_strategy=gating,
            extra_channel_ids=scatter_ch_ids,
            col_order=layout['col_order'],
            sample_key=rel_path,
        )
        self._low_events.note(label, base_gate_label, len(pos_events))

        # Reduce scatter to the canonical morphology pair (scatter_param[0], scatter_param[1]).
        scatter_param = self.controller.experiment.settings['raw'].get('scatter_param', ['FSC-A', 'SSC-A'])
        morph_x_name, morph_y_name = scatter_param[0], scatter_param[1]

        def _fsc_ssc_cols(all_scatter: np.ndarray) -> np.ndarray:
            col_x = next((col for col, ch_id in enumerate(scatter_ch_ids)
                        if scatter_ch_pnn[ch_id] == morph_x_name), None)
            col_y = next((col for col, ch_id in enumerate(scatter_ch_ids)
                        if scatter_ch_pnn[ch_id] == morph_y_name), None)
            if col_x is None:
                col_x = next((col for col, ch_id in enumerate(scatter_ch_ids)
                            if 'FSC' in scatter_ch_pnn[ch_id]), 0)
            if col_y is None:
                col_y = next((col for col, ch_id in enumerate(scatter_ch_ids)
                            if 'SSC' in scatter_ch_pnn[ch_id]), 1)
            return all_scatter[:, [col_x, col_y]]
            
        pos_scatter = _fsc_ssc_cols(pos_scatter_all) if pos_scatter_all.shape[1] > 2 else pos_scatter_all

        # --- load negative events ---
        neg_name = control.get('universal_negative_name')
        has_external_neg = (
            neg_name
            and neg_name != INTERNAL_NEGATIVE_SENTINEL
            and self.controller.experiment.process.get('negative_type') != 'internal'
        )
        use_internal = not has_external_neg

        logger.info(
            f'SpectralCleaner: loading "{label}" particle_type={control.get("particle_type")!r} '
            f'universal_negative_name={control.get("universal_negative_name")!r} '
            f'use_internal={use_internal}'
        )

        if use_internal:
            # internal negative: bottom 10 % of pos_events, taken in _clean_one
            neg_events = np.empty((0, pos_events.shape[1]))
            neg_scatter = np.empty((0, 2))     # no scatter matching for internal
        else:
            tube_name = control.get('universal_negative_name') or ''
            if not tube_name:
                msg = f'"{label}": no negative assigned — skipping cleaning.'
                logger.warning(f'SpectralCleaner: {msg}')
                self._collected_warnings.append(msg)
                return None
            all_samples_rev2 = {v: k for k, v in self.samples['all_samples'].items()}
            neg_rel_path = all_samples_rev2.get(tube_name)
            if not neg_rel_path:
                msg = f'"{label}": negative tube "{tube_name}" not found — skipping cleaning.'
                logger.warning(f'SpectralCleaner: {msg}')
                self._collected_warnings.append(msg)
                return None
            neg_full_path = str(self.experiment_dir / neg_rel_path)
            neg_sample = sample_from_fcs(neg_full_path)
            neg_events, neg_scatter_all = get_raw_events(
                neg_sample, layout['fl_ids'],
                gate_label=base_gate_label,
                gating_strategy=gating,
                extra_channel_ids=scatter_ch_ids,
                col_order=layout['col_order'],
                sample_key=neg_rel_path,
            )
            self._low_events.note(tube_name, base_gate_label, len(neg_events))
            if len(neg_events) < MIN_EVENTS_FOR_CLEANING:
                msg = (f'"{label}": only {len(neg_events)} negative event(s) — '
                       f'skipping cleaning, need at least {MIN_EVENTS_FOR_CLEANING}.')
                logger.warning(f'SpectralCleaner: {msg}')
                self._collected_warnings.append(msg)
                return None
            neg_scatter = _fsc_ssc_cols(neg_scatter_all) if neg_scatter_all.shape[1] > 2 else neg_scatter_all

        # Expected peak from spectral model table (fallback / QC only)
        peak_ch_name = control.get('gate_channel', '')
        if find_peak and len(pos_events) > 1:
            if not use_internal and len(neg_events) > 1:
                af_mean = neg_events.mean(axis=0)
            else:
                order = np.argsort(pos_events.max(axis=1))
                af_mean = pos_events[order[:max(2, len(pos_events) // 4)]].mean(axis=0)
            expected_peak_ch_idx = int(find_empirical_peak(pos_events, af_mean))
        else:
            try:
                expected_peak_ch_idx = self.fluor_ch_ids.index(
                    self.event_channels_pnn.index(peak_ch_name)
                )
            except (ValueError, IndexError):
                expected_peak_ch_idx = int(np.argmax(pos_events.mean(axis=0)))

        # --- Saturation exclusion ---
        pos_events, n_sat_pos, sat_mask_pos = exclude_saturated(pos_events, self.ceiling)
        pos_scatter = pos_scatter[~sat_mask_pos]
        if not use_internal:
            neg_events, n_sat_neg, sat_mask_neg = exclude_saturated(neg_events, self.ceiling)
            neg_scatter = neg_scatter[~sat_mask_neg]
        else:
            n_sat_neg = 0

        if len(pos_events) < MIN_EVENTS_FOR_CLEANING:
            msg = (f'"{label}": only {len(pos_events)} positive event(s) after saturation '
                   f'exclusion — skipping cleaning (need at least {MIN_EVENTS_FOR_CLEANING}). '
                   f'Existing profile, if any, is unaffected.')
            logger.warning(f'SpectralCleaner: {msg}')
            self._collected_warnings.append(msg)
            return None

        return {
            'pos_events': pos_events,
            'pos_scatter': pos_scatter,
            'neg_events': neg_events,
            'neg_scatter': neg_scatter,
            'use_internal': use_internal,
            'negative_name': None if use_internal else tube_name,
            'n_removed_saturation': n_sat_pos + n_sat_neg,
            'expected_peak_ch_idx': expected_peak_ch_idx,
        }

    def _clean_one(self, control: dict, find_peak: bool = False, gating=None):
        label = control['label']
        try:
            loaded = self._load_events(control, find_peak=find_peak, gating=gating)
            if loaded is None:
                return  # leave cleaned_events untouched; profiles[label] is the fallback
            pos_events           = loaded['pos_events']
            pos_scatter          = loaded['pos_scatter']
            neg_events           = loaded['neg_events']
            neg_scatter          = loaded['neg_scatter']
            use_internal         = loaded['use_internal']
            expected_peak_ch_idx = loaded['expected_peak_ch_idx']

            if use_internal:
                # --- Internal-negative path: top-100 minus bottom-10% mean ---
                n_pos       = len(pos_events)
                n_int_neg   = max(2, n_pos // 10)
                order_peak  = np.argsort(pos_events[:, expected_peak_ch_idx])
                int_neg_idx = order_peak[:n_int_neg]
                remaining   = order_peak[n_int_neg:]                      # exclude neg-selection events from signal pool
                top_idx     = remaining[-min(100, len(remaining)):]

                neg_mean     = pos_events[int_neg_idx].mean(axis=0)
                spectral_sub = pos_events[top_idx] - neg_mean

                pos_sel             = pos_events[top_idx]
                pos_scatter_sel     = (pos_scatter[top_idx]
                                       if len(pos_scatter) == len(pos_events)
                                       else np.empty((0, 2)))
                matched_neg_scatter = np.empty((0, 2))
                sel_idx             = top_idx
                cs_vals             = None
                peak_ch_idx         = expected_peak_ch_idx

                # --- Mean -> clip negatives -> normalise [0, 1] ---
                raw_spectrum = spectral_sub.mean(axis=0).clip(0, None)
            else:
                # --- External-negative path: cosine filter + kNN scatter subtraction ---
                af_median   = np.median(neg_events, axis=0)
                peak_ch_idx = expected_peak_ch_idx
                
                sel_idx, cs_vals = cosine_filter(
                    pos_events, af_median, peak_ch_idx=peak_ch_idx,
                    n_candidates=settings.spectral_cleaning_n_candidates_retrieved,
                    n_spectral=settings.spectral_cleaning_n_spectral_retrieved,
                )
                pos_sel         = pos_events[sel_idx]
                pos_scatter_sel = (pos_scatter[sel_idx]
                                   if len(pos_scatter) == len(pos_events)
                                   else np.empty((0, 2)))

                spectral_sub, matched_neg_scatter = knn_scatter_match(
                    pos_sel, pos_scatter_sel, neg_events, neg_scatter
                )

                # --- Column median -> clip negatives -> normalise [0, 1] ---
                raw_spectrum = np.median(spectral_sub, axis=0).clip(0, None)
            max_val      = raw_spectrum.max()
            spectrum     = (raw_spectrum / max_val) if max_val > 0 else raw_spectrum

            n_surviving = len(pos_sel)
            if n_surviving < TARGET_N:
                msg = f'"{label}": only {n_surviving} events after cleaning; profile may be unreliable.'
                logger.warning(f'SpectralCleaner: {msg}')
                self._collected_warnings.append(msg)

            spectrum_initial = spectrum
            refine_log = []
            if self.refine and spectrum.max() > 0:
                t0 = time.perf_counter()
                try:
                    refined = refine_row(pos_events, spectrum, settings=self.refine_settings)
                    refined_spectrum = refined.row
                    refine_log = refined.log
                    pool = self._make_check_pool(loaded, refined_spectrum, control)
                except Exception as e:
                    logger.warning(f'SpectralCleaner: "{label}" refinement failed ({e}) — kept cleaned spectrum.')
                    refined = None
                else:
                    spectrum = refined_spectrum
                    self._check_pools[label] = pool
                self._refine_seconds += time.perf_counter() - t0
                if refined is not None:
                    last = refine_log[-1] if refine_log else {}
                    logger.info(
                        f'SpectralCleaner: "{label}" refined on {len(pos_events)} events — '
                        f'{"accepted" if refined.accepted else "kept cleaned spectrum"}'
                        f'{"" if last.get("reject") is None else " (rejected: " + last["reject"] + ")"}, '
                        f'{len(refine_log)} pass(es).'
                    )

            bg_check = None
            # A spectrum passing the reference cosine QC is not background.
            cosine = cosine_similarity_to_reference(
                spectrum, [self.event_channels_pnn[i] for i in self.fluor_ch_ids],
                label, self._cytometer_key,
            ) if self._cytometer_key else None
            cosine_ok = cosine is not None and cosine >= cosine_qc_warning_threshold(self._cytometer_key)
            if not use_internal and spectrum.max() > 0 and not cosine_ok:
                bg_check = background_check(
                    pos_events, neg_events, neg_scatter, spectral_sub, spectrum, peak_ch_idx,
                    n_candidates=settings.spectral_cleaning_n_candidates_retrieved,
                    n_spectral=settings.spectral_cleaning_n_spectral_retrieved,
                )
                bg_check['peak_channel'] = self.event_channels_pnn[self.fluor_ch_ids[peak_ch_idx]]
                bg_check['negative_name'] = loaded['negative_name']
                logger.info(f'SpectralCleaner: "{label}" background check {bg_check}')

            unstained_check = None
            if not use_internal and control.get('particle_type') == 'Cells':
                z = excess_z(pos_events, neg_events)
                j = int(np.argmax(z))
                unstained_check = {
                    'negative_name': loaded['negative_name'],
                    'z_template': float(z[j]),
                    'channel_template': self.event_channels_pnn[self.fluor_ch_ids[j]],
                    'z_search': None, 'channel_search': None, 'verdict': None,
                }

            result = CleanResult(
                spectral_sub          = spectral_sub,
                scatter_pos           = pos_scatter_sel,
                scatter_neg_matched   = matched_neg_scatter,
                n_removed_saturation  = loaded['n_removed_saturation'],
                n_surviving_positive  = n_surviving,
                empirical_peak_ch_idx = peak_ch_idx,
                expected_peak_ch_idx  = expected_peak_ch_idx,
                cs_vals               = cs_vals,
                cosine_selected_idx   = sel_idx,
            )

            # --- store result ---
            # Major channels this result stands for: the control's, the one the
            # events were picked on, and the peak of the cleaned spectrum.
            gate_channels = [
                control.get('gate_channel') or None,
                self.event_channels_pnn[self.fluor_ch_ids[peak_ch_idx]],
                self.event_channels_pnn[self.fluor_ch_ids[int(np.argmax(spectrum))]],
            ]
            self.cleaned_events[label] = {
                'spectrum':              spectrum.tolist(),
                'spectrum_initial':      spectrum_initial.tolist(),
                'refine_log':            refine_log,
                'n_removed_saturation':  result.n_removed_saturation,
                'n_surviving_positive':  result.n_surviving_positive,
                'empirical_peak_ch_idx': result.empirical_peak_ch_idx,
                'expected_peak_ch_idx':  result.expected_peak_ch_idx,
                'fluor_ch_ids':          list(self.fluor_ch_ids),
                'cytometer_key':         self._cytometer_key,
                'warnings':              result.warnings,
                'background_check':      bg_check,
                'unstained_check':       unstained_check,
                '_fingerprint':          dict(self._cleaning_fingerprint(control), gate_channels=gate_channels,
                                              gating=self._gating_fingerprint(control, gating)),
                'spectral_sub':          result.spectral_sub,
                'scatter_pos':           result.scatter_pos,
                'scatter_neg_matched':   result.scatter_neg_matched,
                'cs_vals':               result.cs_vals,
                'cosine_selected_idx':   result.cosine_selected_idx,
            }

            logger.info(
                f'SpectralCleaner: "{label}" — '
                f'{result.n_surviving_positive} cosine-selected events, '
                f'{result.n_removed_saturation} removed for saturation.'
            )

        except Exception as e:
            msg = f'"{label}": failed to clean: {e}'
            if isinstance(e, OSError):
                logger.warning(f'SpectralCleaner: {msg}')
            else:
                logger.error(f'SpectralCleaner: {msg}', exc_info=True)
            self._collected_warnings.append(msg)

    def _check_unstained_lookalikes(self, controls: list[dict]):
        """Mark the cell controls that look like unstained samples (see stain_detection).

        The largest excess z over detectors with the experiment's gates is
        stored with each cleaned result. A control at UNSTAINED_Z_MAX or above
        is stained. Below it, the excess is measured again over rectangles of
        the FSC/SSC plot, with the control and its unstained gated to the whole
        plot (_whole_plot_gating); a largest rectangle z still below
        UNSTAINED_Z_MAX sets the unstained_check verdict to 'unstained'. A
        search already made for the same cleaned result is kept.
        """
        for control in controls:
            label = control['label']
            entry = self.cleaned_events.get(label)
            if not entry or control.get('particle_type') != 'Cells':
                continue
            check = entry.get('unstained_check')
            if check is None:
                loaded = self._load_events(control)
                if loaded is None or loaded['use_internal']:
                    continue
                z = excess_z(loaded['pos_events'], loaded['neg_events'])
                j = int(np.argmax(z))
                check = {
                    'negative_name': loaded['negative_name'],
                    'z_template': float(z[j]),
                    'channel_template': self.event_channels_pnn[self.fluor_ch_ids[j]],
                    'z_search': None, 'channel_search': None, 'verdict': None,
                }
                entry['unstained_check'] = check
            if check['z_template'] >= UNSTAINED_Z_MAX or check['z_search'] is not None:
                continue
            gating = self._whole_plot_gating(control)
            loaded = self._load_events(control, gating=gating) if gating is not None else None
            if loaded is None or loaded['use_internal'] or loaded['pos_scatter'].shape[1] != 2:
                continue
            best = largest_rectangle_z(loaded['pos_scatter'], loaded['pos_events'],
                                       loaded['neg_scatter'], loaded['neg_events'])
            if best is None:
                continue
            z, j = best
            check.update(z_search=float(z), channel_search=self.event_channels_pnn[self.fluor_ch_ids[j]],
                         verdict='unstained' if z < UNSTAINED_Z_MAX else None)
            logger.info(f'SpectralCleaner: "{label}" stain check {check}')

    def _scatter_gate(self) -> tuple[str | None, list[str]]:
        """The name of the scatter gate above the base gate (the gate drawn on
        the FSC/SSC pair of scatter_param, e.g. Cells), None when there is
        none, and that pair."""
        pair = list(self.controller.experiment.settings['raw'].get('scatter_param', ['FSC-A', 'SSC-A'])[:2])
        transforms = getattr(self.controller, 'raw_transformations', None) or {}
        if self.raw_gating is None or any(ch not in transforms for ch in pair):
            return None, pair
        _, base_path = resolve_base_gate(self.raw_gating,
                                         self.controller.experiment.process.get('base_gate_priority_order', []))
        for i in range(1, len(base_path)):
            gate = self.raw_gating.get_gate(base_path[i], gate_path=tuple(base_path[:i]))
            if sorted(gate_channels(gate)) == sorted(pair):
                return base_path[i], pair
        return None, pair

    @staticmethod
    def _scatter_rectangle(name: str, pair: list[str], box: tuple) -> gates.RectangleGate:
        """A rectangle gate *name* on the scatter *pair*, box = (x0, x1, y0, y1) in displayed units."""
        x0, x1, y0, y1 = (float(v) for v in box)
        return gates.RectangleGate(name, dimensions=[
            Dimension(pair[0], range_min=x0, range_max=x1, transformation_ref=pair[0]),
            Dimension(pair[1], range_min=y0, range_max=y1, transformation_ref=pair[1]),
        ])

    def _control_gating(self, control: dict, gating=None):
        """*gating* (default: the experiment's, control_gating) with the
        negative of a cell control cut to the control tube's own per-sample
        scatter gate when the tube has one, so the negative covers the same
        cells (the background check compares like with like). The experiment's
        gates are not changed."""
        gating = gating if gating is not None else control_gating(self.controller)
        if control.get('particle_type') != 'Cells':
            return gating
        name, _ = self._scatter_gate()
        rev = {v: k for k, v in self.samples['all_samples'].items()}
        tube = control_tube_path(self.samples, control)
        negative = rev.get(control.get('universal_negative_name') or '')
        own = gating.overrides.get(str(tube), {}) if tube is not None else {}
        if name is None or negative is None or name not in own:
            return gating
        gating.overrides[str(negative)] = dict(gating.overrides.get(str(negative), {}), **{name: own[name]})
        return gating

    def _rescue_reference(self, label: str) -> np.ndarray | None:
        """The reference spectrum a control is judged against for a gate
        rescue, over the fluorescence channels: the user's own stored profile
        for this channel configuration, else the one shipped with Honeychrome,
        except on instruments whose shipped profiles are poor references
        (NO_SHIPPED_RESCUE_REFERENCE). None when there is no reference."""
        channels = [self.event_channels_pnn[i] for i in self.fluor_ch_ids]
        try:
            library = SpectralReferenceLibrary()
            matches = library.find_matches(label, compute_config_key(self._cytometer_key or '', channels))
        except Exception as e:
            logger.warning(f'SpectralCleaner: reference library lookup for "{label}" failed: {e}')
            return None
        chosen = next((p for p in matches if p.origin == 'user'), None)
        if chosen is None and self._cytometer_key not in NO_SHIPPED_RESCUE_REFERENCE:
            chosen = next((p for p in matches if p.origin == 'honeychrome'), None)
        if chosen is None:
            return None
        reference = np.array([float(chosen.profile.get(ch, 0.0)) for ch in channels])
        return reference if reference.max() > 0 else None

    def _rescue_by_gate(self, controls: list[dict]):
        """Narrow the scatter gate of cell controls whose spectrum misses its reference.

        In plain terms: a broad Cells gate can let in cells whose own
        autofluorescence is brighter, in the dye's detectors, than a dim stain
        on a minority of other cells (high-SSC myeloid cells against a stain on
        some lymphocytes, for example). The cleaner, which picks the brightest
        cells, then returns autofluorescence. Narrowing the Cells gate of that
        control tube to where the stain stands out recovers the dye.

        Each cell control with an unstained negative whose cleaned spectrum is
        below the cosine QC threshold against its reference (_rescue_reference)
        is tried, unless its tube already has a per-sample scatter gate. For
        each unstained cell sample in the experiment, the FSC/SSC rectangle
        with the largest excess z in the reference's peak detector, the
        unstained cut to the same rectangle (stain_detection.rectangle_scores),
        is set as the tube's scatter gate and the control is cleaned again,
        with that negative cut to the same rectangle (_control_gating). The
        trial closest to the reference replaces the control's cleaned result
        when it raises the cosine by more than GATE_RESCUE_MIN_GAIN; the gate,
        negative and cosines are added to self.gate_rescues for the caller to
        set on the control and the experiment's gates.
        """
        name, pair = self._scatter_gate()
        if name is None:
            return
        names = self.samples['all_samples']
        negatives = [names[p] for p in self.samples.get('unstained_samples', [])
                     if p in names and not is_bead_sample(self.samples, p, names[p])]
        threshold = cosine_qc_warning_threshold(self._cytometer_key)
        transforms = self.raw_gating.transformations
        existing = control_gating(self.controller).overrides

        def to_display(scatter):
            return np.column_stack([transforms[pair[0]].apply(scatter[:, 0]),
                                    transforms[pair[1]].apply(scatter[:, 1])])

        def cosine(a, b):
            a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

        for control in controls:
            label = control['label']
            entry = self.cleaned_events.get(label)
            tube = control_tube_path(self.samples, control)
            if (not entry or tube is None or control.get('particle_type') != 'Cells'
                    or name in existing.get(str(tube), {})):
                continue
            reference = self._rescue_reference(label)
            if reference is None:
                continue
            before = cosine(entry['spectrum'], reference)
            if before >= threshold:
                continue
            peak = int(np.argmax(reference))
            best = None
            for negative in negatives:
                trial = dict(control, universal_negative_name=negative)
                loaded = self._load_events(trial, gating=self._whole_plot_gating(trial))
                if loaded is None or loaded['use_internal'] or loaded['pos_scatter'].shape[1] != 2:
                    continue
                rows = rectangle_scores(to_display(loaded['pos_scatter']), loaded['pos_events'][:, peak],
                                        to_display(loaded['neg_scatter']), loaded['neg_events'][:, peak])
                if not rows:
                    continue
                top = max(rows, key=lambda r: r['z'])
                box = (top['x0'], top['x1'], top['y0'], top['y1'])
                gate = self._scatter_rectangle(name, pair, box)
                gating = control_gating(self.controller)
                gating.overrides[str(tube)] = dict(gating.overrides.get(str(tube), {}), **{name: gate})
                result = self._clean_trial(trial, find_peak=False, gating=gating)
                if result is None:
                    continue
                after = cosine(result['entry']['spectrum'], reference)
                logger.info(f'SpectralCleaner: "{label}" scatter gate {box} with "{negative}": '
                            f'excess z {top["z"]:.0f}, cosine {before:.3f} -> {after:.3f}')
                if best is None or after > best['cosine']:
                    best = dict(result, cosine=after, gate=gate, negative=negative, z=top['z'],
                                n_events=top['n_control'])
            if best is None or best['cosine'] - before <= GATE_RESCUE_MIN_GAIN:
                continue
            self.cleaned_events[label] = best['entry']
            if best['pool'] is not None:
                self._check_pools[label] = best['pool']
            self._collected_warnings.extend(best['warnings'])
            for low in best['low_events']:
                if low not in self._low_events.entries:
                    self._low_events.entries.append(low)
            self.gate_rescues.append({
                'label': label, 'sample_key': str(tube), 'gate_name': name, 'gate': best['gate'],
                'universal_negative_name': best['negative'], 'cosine_before': before,
                'cosine_after': best['cosine'], 'z': best['z'], 'n_events': best['n_events'],
            })

    def _whole_plot_gating(self, control: dict):
        """The experiment's gating with the control's tube and its unstained
        given, in place of the scatter gate above the base gate (_scatter_gate),
        a rectangle covering the whole plot. None when there is no such gate."""
        name, pair = self._scatter_gate()
        if name is None:
            return None
        limits = [self.controller.raw_transformations[ch].limits for ch in pair]
        whole = self._scatter_rectangle(name, pair, (limits[0][0], limits[0][1], limits[1][0], limits[1][1]))
        gating = control_gating(self.controller)
        rev = {v: k for k, v in self.samples['all_samples'].items()}
        for key in (control_tube_path(self.samples, control), rev.get(control.get('universal_negative_name') or '')):
            if key is not None:
                gating.overrides[str(key)] = dict(gating.overrides.get(str(key), {}), **{name: whole})
        return gating

    def _replace_unclear_controls(self, controls: list[dict]):
        """Rescue each control whose cleaned result shows no clear stain or
        fails the cosine QC against its reference spectrum.

        In plain terms: a tube can hold no usable stain (a dim or failed
        stain), or a clear stain of the wrong dye (a tube mislabelled or
        stained with another fluorophore). Either way, another single-stain
        tube of the same fluorophore in the experiment may be good, including
        one of the other particle type (a bead control for a cell control).

        A wrong major channel makes a good control look unstained: the
        cleaner then picks the brightest events on a channel the dye barely
        reaches, which are mostly the most autofluorescent cells. So the
        control's own tube is cleaned again first with its major channel found
        on its own events, unless the major channel was set by hand
        (gate_channel_locked). If that finds another channel and a clear
        stain, the control keeps its tube on the new channel.

        Otherwise the best other single-stain tube of the same fluorophore in
        the experiment (alternate_control_paths) is used, when one shows a
        clear stain. Each candidate tube is cleaned as the control would be
        (_clean_alternate). A candidate passes when its spectrum meets the
        cosine QC threshold against the reference library
        (cosine_qc_warning_threshold); for a control showing no clear stain,
        a candidate whose background check finds no problem passes too.
        Candidates of the control's particle type come first, then those
        passing the cosine QC, then the highest cosine similarity (or, among
        the rest, signal over the unstained).

        The chosen cleaned result replaces the control's and the fields to set
        on the control are added to self.substitutions. Controls showing no
        clear stain and left without one are listed in self.unresolved for
        the caller's library fallback, with the other tubes assessed for them
        and the outcome of each in self.tried. Controls failing only the
        cosine QC and left without one keep their tube, with a warning naming
        the tubes tried.
        Controls whose tube was chosen by hand (sample_locked) are left as
        they are.
        """
        used = {c.get('sample_name') for c in self.spectral_model if c.get('sample_name')}
        threshold = cosine_qc_warning_threshold(self._cytometer_key)
        swapped = []
        swapped_cosine = []
        redetected = []
        kept = []
        for control in controls:
            label = control['label']
            original = self.cleaned_events.get(label)
            if control.get('sample_locked') or not original:
                continue
            unclear = bool((original.get('background_check') or {}).get('verdict'))
            before = None if unclear else self._reference_cosine(label, original.get('spectrum'))
            if not unclear and (before is None or before >= threshold):
                continue

            def assess(trial):
                cosine = self._reference_cosine(label, trial['entry'].get('spectrum'))
                passed = cosine is not None and cosine >= threshold
                check = trial['entry'].get('background_check')
                clear = passed or (unclear and check is not None and not check.get('verdict'))
                return clear, passed, cosine, check

            best = None
            tried = []
            own_path = None if control.get('gate_channel_locked') else control_tube_path(self.samples, control)
            own = self._clean_alternate(control, own_path) if own_path else None
            if (own is not None
                    and own['entry']['expected_peak_ch_idx'] != original.get('expected_peak_ch_idx')
                    and assess(own)[0]):
                best = own
            else:
                for path in alternate_control_paths(self.samples, control, used):
                    tube = self.samples['all_samples'][path]
                    trial = self._clean_alternate(control, path)
                    if trial is None:
                        tried.append((tube, 'could not be cleaned'))
                        continue
                    clear, passed, cosine, check = assess(trial)
                    if not clear:
                        tried.append((tube, 'no clear stain' if (check or {}).get('verdict')
                                      else f'cosine similarity {cosine:.3f}' if cosine is not None
                                      else 'no reference spectrum to check it against'))
                        continue
                    score = (cosine or 0.0) if passed else ((check or {}).get('ratio') or 0.0)
                    rank = (trial['control']['particle_type'] != control.get('particle_type'), not passed, -score)
                    if best is None or rank < best['rank']:
                        best = dict(trial, rank=rank, cosine=cosine)
            if best is None:
                if unclear:
                    self.unresolved.append(label)
                    self.tried[label] = tried
                elif tried:
                    kept.append((label, control['sample_name'], before, tried))
                continue
            self.cleaned_events[label] = best['entry']
            if best['pool'] is not None:
                self._check_pools[label] = best['pool']
            self._collected_warnings.extend(best['warnings'])
            for entry in best['low_events']:
                if entry not in self._low_events.entries:
                    self._low_events.entries.append(entry)
            new = best['control']
            used.add(new['sample_name'])
            # the substitute was cleaned without any narrowed scatter gate found for the old result
            self.gate_rescues = [rescue for rescue in self.gate_rescues if rescue['label'] != label]
            new_channel = self.event_channels_pnn[self.fluor_ch_ids[best['entry']['expected_peak_ch_idx']]]
            self.substitutions.append({
                'label': label,
                'sample_name': new['sample_name'],
                'sample_path': new['sample_path'],
                'particle_type': new['particle_type'],
                'universal_negative_name': new['universal_negative_name'],
                'gate_channel': new_channel,
            })
            if best is own:
                redetected.append((label, control.get('gate_channel') or '', new_channel))
                logger.info(f'SpectralCleaner: "{label}" shows no clear stain on '
                            f'"{control.get("gate_channel")}"; using its major channel "{new_channel}" instead.')
                continue
            note = ''
            if new['particle_type'] != control.get('particle_type'):
                note = f' ({new["particle_type"].lower()} in place of {str(control.get("particle_type")).lower()})'
            if unclear:
                swapped.append(f'  \u2022 {label}: "{control["sample_name"]}" \u2192 "{new["sample_name"]}"{note}')
            else:
                swapped_cosine.append(
                    f'  \u2022 {label}: "{control["sample_name"]}" (cosine {before:.3f}) \u2192 '
                    f'"{new["sample_name"]}" (cosine {best["cosine"]:.3f}){note}')
            logger.info(f'SpectralCleaner: "{label}" \u2014 "{control["sample_name"]}" '
                        f'{"shows no clear stain" if unclear else f"has cosine {before:.3f} to the reference"}; '
                        f'using "{new["sample_name"]}" instead.')
        if redetected:
            self._collected_warnings.append(
                'These controls showed no clear stain on their major channel, so the major channel '
                'was found again on their own events and used instead:\n'
                + '\n'.join(f'  \u2022 {label}: {old} \u2192 {new}' for label, old, new in redetected))
        if swapped:
            self._collected_warnings.append(
                'These controls showed no clear stain, so another single-stain control for the same '
                'fluorophore in this experiment is used instead:\n' + '\n'.join(swapped))
        if swapped_cosine:
            self._collected_warnings.append(
                f'These controls were below the cosine QC threshold ({threshold}) against their reference '
                'spectrum, so another single-stain control for the same fluorophore in this experiment that '
                'passes it is used instead:\n' + '\n'.join(swapped_cosine))
        if kept:
            self._collected_warnings.append(
                f'These controls are below the cosine QC threshold ({threshold}) against their reference '
                'spectrum, and no other single-stain control for the same fluorophore in this experiment '
                'passes it, so they keep their own tube:\n'
                + '\n'.join(f'  \u2022 {label}: "{tube}" (cosine {cosine:.3f}); tried '
                             + '; '.join(f'"{name}" ({outcome})' for name, outcome in tried)
                             for label, tube, cosine, tried in kept))

    def _reference_cosine(self, label: str, spectrum) -> float | None:
        """Cosine similarity of *spectrum* to the reference library spectrum
        of *label* on this instrument, as the cosine QC measures it; None
        when there is no reference."""
        if not self._cytometer_key or not spectrum:
            return None
        return cosine_similarity_to_reference(
            np.asarray(spectrum, dtype=float), [self.event_channels_pnn[i] for i in self.fluor_ch_ids],
            label, self._cytometer_key)

    def _cell_negative(self) -> str:
        """The unstained negative most cell controls in the spectral model
        use, else the internal negative."""
        names = Counter(c.get('universal_negative_name') for c in self.spectral_model
                        if c.get('particle_type') == 'Cells'
                        and c.get('universal_negative_name') not in (None, '', INTERNAL_NEGATIVE_SENTINEL))
        return names.most_common(1)[0][0] if names else INTERNAL_NEGATIVE_SENTINEL

    def _clean_alternate(self, control: dict, path: str) -> dict | None:
        """Clean tube *path* in place of the control's own, leaving the
        control's cleaned result, check pool and collected warnings as they
        were. The trial takes the particle type of the tube: a bead tube is
        cleaned with the bead unstained matching it, else its internal
        negative; a cell tube standing in for a bead control with the
        unstained most cell controls use (_cell_negative); otherwise with the
        control's negative. Returns the trial control, its cleaned entry and
        check pool, and the warnings and low-event entries it raised; None
        when it could not be cleaned."""
        name = self.samples['all_samples'][path]
        beads = (control.get('particle_type') == 'Beads' if name == control.get('sample_name')
                 else is_bead_sample(self.samples, path, name))
        trial = dict(control, sample_name=name, sample_path=str(self.experiment_dir / path), gate_channel='',
                     particle_type='Beads' if beads else 'Cells')
        if beads:
            match = match_bead_unstained(self.samples, path)
            trial['universal_negative_name'] = (self.samples['all_samples'][match] if match
                                                else INTERNAL_NEGATIVE_SENTINEL)
        elif control.get('particle_type') == 'Beads':
            trial['universal_negative_name'] = self._cell_negative()
        if not trial.get('universal_negative_name'):
            return None
        return self._clean_trial(trial, find_peak=True)

    def _clean_trial(self, trial: dict, find_peak: bool, gating=None) -> dict | None:
        """Clean *trial* (a variant of a control, under the same label) with
        *gating* when given, leaving the control's cleaned result, check pool
        and collected warnings as they were. Returns the trial control, its
        cleaned entry and check pool, and the warnings and low-event entries
        it raised; None when it could not be cleaned."""
        label = trial['label']
        original = self.cleaned_events.get(label)
        original_pool = self._check_pools.get(label)
        n_warnings = len(self._collected_warnings)
        low_events = self._low_events
        self._low_events = LowEventLog(self.controller, None, collect=True)
        try:
            self._clean_one(trial, find_peak=find_peak, gating=gating)
            entry = self.cleaned_events.get(label)
            result = None
            if entry is not None and entry is not original:
                result = {
                    'control': trial,
                    'entry': entry,
                    'pool': self._check_pools.get(label) if self._check_pools.get(label) is not original_pool else None,
                    'warnings': self._collected_warnings[n_warnings:],
                    'low_events': list(self._low_events.entries),
                }
        finally:
            self.cleaned_events[label] = original
            if original_pool is None:
                self._check_pools.pop(label, None)
            else:
                self._check_pools[label] = original_pool
            del self._collected_warnings[n_warnings:]
            self._low_events = low_events
        return result

    def _make_check_pool(self, loaded: dict, row: np.ndarray, control: dict):
        """Events kept from a loaded control for the full-panel check. Cell
        controls with an unstained tube carry its subsample and mean
        spectrum, shared between controls using the same tube."""
        negative = af_basis = None
        tube = loaded.get('negative_name')
        if tube and control.get('particle_type') == 'Cells' and len(loaded['neg_events']):
            if tube not in self._negative_refs:
                self._negative_refs[tube] = (
                    subsample_negative(loaded['neg_events'], self.refine_settings, self._rng),
                    loaded['neg_events'].mean(axis=0),
                )
            negative, af_basis = self._negative_refs[tube]
        return make_check_pool(loaded['pos_events'], row, negative, af_basis,
                               self.refine_settings, self._rng)

    def _refine_unmixed(self, controls: list[dict], progress_offset: int = 0, progress_total: int = 0):
        """Unmixed-space refinement of each single-stained cell control's
        cleaned row (spectral_refinement.refine_row_unmixed), with the
        setting on.

        In plain terms: once every control has a row, each single-stained
        control is unmixed against the whole panel and its row is adjusted
        until its positive events read in every other fluorophore what its
        dim events of matching FSC/SSC read. Each row is refined with the
        other rows held at their cleaned values, so the order of the controls
        does not matter.

        The row before this refinement is kept as
        'spectrum_before_unmixed_refinement' in the cleaned result and is the
        starting row every time the refinement runs, so a control whose
        cleaning was current is refined from its cleaned row, not twice. With
        the setting off, a row refined in an earlier run is put back to its
        cleaned row. Controls that opt out of their cleaned spectrum, or have
        an internal negative, are left as they are. Needs a profile for every
        control in the spectral model; without one the refinement is skipped.
        """
        if not self.unmixed_refinement:
            for control in controls:
                entry = self.cleaned_events.get(control.get('label') or '')
                if entry and entry.get('spectrum_before_unmixed_refinement') is not None:
                    entry['spectrum'] = entry.pop('spectrum_before_unmixed_refinement')
                    entry.pop('unmixed_refinement', None)
            return

        profiles = self.controller.experiment.process.get('profiles', {})
        n_det = len(self.fluor_ch_ids)
        labels, rows = [], []
        for control in self.spectral_model:
            label = control.get('label') or ''
            if label in labels:
                continue
            entry = self.cleaned_events.get(label)
            if entry and entry.get('spectrum') and control.get('use_cleaned') is not False:
                row = entry.get('spectrum_before_unmixed_refinement') or entry['spectrum']
            else:
                row = profiles.get(label)
            if row is None or len(row) != n_det:
                logger.info(f'SpectralCleaner: no profile for "{label}" yet — unmixed-space refinement skipped.')
                return
            labels.append(label)
            rows.append(row)
        if not labels:
            return
        spectra = np.asarray(rows, dtype=float)
        spectra /= np.maximum(spectra.max(axis=1, keepdims=True), np.finfo(float).eps)
        if np.linalg.matrix_rank(spectra) < len(labels):
            logger.warning('SpectralCleaner: spectral profiles are rank-deficient — unmixed-space refinement skipped.')
            return

        for n, control in enumerate(controls):
            if self.bus:
                self.bus.progress.emit(progress_offset + n, progress_total)
            label = control['label']
            entry = self.cleaned_events.get(label)
            if not entry or not entry.get('spectrum') or control.get('use_cleaned') is False or label not in labels:
                continue
            try:
                loaded = self._load_events(control)
                if loaded is None or loaded['use_internal'] or len(loaded['pos_scatter']) != len(loaded['pos_events']):
                    continue
                index = labels.index(label)
                result = refine_row_unmixed(spectra, index, loaded['pos_events'], loaded['pos_scatter'],
                                                  loaded['neg_events'], loaded['neg_scatter'], self.unmixed_refinement_settings)
            except Exception as e:
                logger.warning(f'SpectralCleaner: unmixed-space refinement failed for "{label}": {e}')
                continue
            last = result.log[-1] if result.log else {}
            start = spectra[index]
            cos = float(result.row @ start / (np.linalg.norm(result.row) * np.linalg.norm(start) + np.finfo(float).eps))
            moved = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
            if result.accepted:
                entry['spectrum_before_unmixed_refinement'] = start.tolist()
                entry['spectrum'] = result.row.tolist()
            else:
                entry.pop('spectrum_before_unmixed_refinement', None)
                entry['spectrum'] = start.tolist()
            entry['unmixed_refinement'] = {'log': result.log, 'angle': moved}
            logger.info(
                f'SpectralCleaner: "{label}" unmixed-space refinement — '
                f'{"moved " + format(moved, ".2f") + " deg" if result.accepted else "left as cleaned"}, '
                f'{len(result.log)} pass(es), {result.log[0]["n_events"] if result.log else 0} positive event(s), '
                f'dim pool {last.get("dim_pool")}'
                f'{", stopped: " + last["stop"] if last.get("stop") else ""}.'
            )

    def _check_panel(self, progress_offset: int = 0, progress_total: int = 0):
        """Residual spillover from every refined control into the rest of the
        panel, before and after refinement, stored as
        cleaned_events[label]['crosstalk']. Needs a profile for every control
        in the spectral model; cleaned rows use their cleaned spectrum unless
        the control opts out of it, exactly as the profile recalculation will."""
        profiles = self.controller.experiment.process.get('profiles', {})
        n_det = len(self.fluor_ch_ids)
        labels, before, after, checked = [], [], [], []
        for control in self.spectral_model:
            label = control.get('label') or ''
            cleaned = self.cleaned_events.get(label)
            if cleaned and cleaned.get('spectrum') and control.get('use_cleaned') is not False:
                row_after = cleaned['spectrum']
                row_before = cleaned.get('spectrum_initial') or row_after
                checked.append(control)
            else:
                row_after = row_before = profiles.get(label)
            if row_after is None or len(row_after) != n_det or len(row_before) != n_det:
                logger.info(f'SpectralCleaner: no profile for "{label}" yet — '
                            f'residual spillover check skipped.')
                return
            labels.append(label)
            before.append(row_before)
            after.append(row_after)
        if not labels:
            logger.info('SpectralCleaner: spectral model is empty — residual spillover check skipped.')
            return

        spectra_before = np.asarray(before, dtype=float)
        spectra_after = np.asarray(after, dtype=float)
        spectra_before /= np.maximum(spectra_before.max(axis=1, keepdims=True), np.finfo(float).eps)
        spectra_after /= np.maximum(spectra_after.max(axis=1, keepdims=True), np.finfo(float).eps)
        changed = not np.allclose(spectra_before, spectra_after)
        if np.linalg.matrix_rank(spectra_after) < len(labels):
            logger.warning('SpectralCleaner: spectral profiles are rank-deficient — '
                           'residual spillover check skipped.')
            return

        for n, control in enumerate(checked):
            if self.bus:
                self.bus.progress.emit(progress_offset + n, progress_total)
            label = control['label']
            try:
                pool = self._check_pools.get(label)
                if pool is None:
                    loaded = self._load_events(control)
                    if loaded is None:
                        continue
                    pool = self._make_check_pool(
                        loaded, np.asarray(self.cleaned_events[label]['spectrum'], dtype=float), control)
                rows_after = crosstalk_check(pool, spectra_after, labels, label,
                                             self.refine_settings, self._rng)
                rows_before = (crosstalk_check(pool, spectra_before, labels, label,
                                               self.refine_settings, self._rng)
                               if changed else rows_after)
            except Exception as e:
                logger.warning(f'SpectralCleaner: residual spillover check failed for "{label}": {e}')
                continue

            slope_before = {r['target']: r['slope'] for r in rows_before}
            self.cleaned_events[label]['crosstalk'] = [{
                'target': r['target'],
                'slope_before': slope_before.get(r['target']),
                'slope_after': r['slope'],
                'converged': r['converged'],
                'flagged': r['flagged'],
            } for r in rows_after]

            flagged = sorted((r for r in rows_after if r['flagged']), key=lambda r: -abs(r['slope']))
            if flagged:
                listing = ', '.join(f'{r["target"]} ({r["slope"]:+.3f})' for r in flagged[:4])
                more = f' and {len(flagged) - 4} more' if len(flagged) > 4 else ''
                msg = (f'"{label}": residual spillover after refinement into {listing}{more} '
                       f'(robust slope above {self.refine_settings.max_crosstalk}).')
                logger.info(f'SpectralCleaner: {msg}')