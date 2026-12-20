import warnings
from copy import deepcopy
import re

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot, QTimer
from flowkit import GatingStrategy, Dimension, gates
from flowio import FlowData

from honeychrome.controller_components.functions import timer, apply_gates_in_place, apply_transfer_matrix, calc_stats, all_same, assign_default_transforms, generate_transformations, parse_spillover
from honeychrome.controller_components.gml_functions_mod_from_flowkit import to_gml
from honeychrome.settings import settings_default, process_default, cytometry_default, af_channels
from honeychrome.controller_components.cytometer_whitelist import resolve_cytometer_params
from honeychrome.controller_components.landmark_gates import landmark_scatter_gates, bead_scatter_gates
from honeychrome.controller_components.per_sample_gating_functions import serialize_custom_sample_gates

import logging
logger = logging.getLogger(__name__)

# $PnV (detector voltage) on most instruments; Cytek Mosaic stores the
# equivalent per-channel setting under $PnG (gain) instead. Either is
# accepted as "the detector setting for channel n".
_PNV_PATTERN = re.compile(r'^p(\d+)[vg]$', re.IGNORECASE)


# Scatter, time and width channels by name, for cytometers not in the database.
_NON_FLUOR_PATTERN = re.compile(r'FSC|SSC|Time|Width', re.IGNORECASE)
# Channels Honeychrome writes into its unmixed FCS exports; never detectors.
_HONEYCHROME_DERIVED_CHANNELS = frozenset({'event_id', *af_channels})


def unrecognised_fluorescence_ids(pnn, whitelisted):
    """Positions in pnn of the fluorescence detectors of an unrecognised cytometer.

    flowio's own classification only excludes literal "FSC"/"SSC", so
    detectors like SSC_1-4 or VSSC1-Width would count as fluorescence.
    Channels are taken as detectors when they are whitelisted, are not
    scatter, time or width by name, and are not event_id or AF Abundance /
    AF Index (present when a Honeychrome unmixed export is imported).
    """
    whitelisted = set(whitelisted)
    return [
        i for i, ch in enumerate(pnn)
        if ch in whitelisted
        and ch not in _HONEYCHROME_DERIVED_CHANNELS
        and not _NON_FLUOR_PATTERN.search(ch)
    ]


def unmixed_spectral_process(fl_pnn, pns_by_pnn, spillover_texts):
    """(spectral model, profiles, spillover, note) for files that are already unmixed.

    Each fluorescence channel is assigned to itself, as Channel Assignment in the
    spectral model editor does, so the unmixing matrix is the identity; its $PnS
    becomes the antigen. The files' $SPILLOVER is used when every file carries
    the same one, as their values are taken to be not yet compensated.
    """
    model = []
    for ch in fl_pnn:
        antigen = (pns_by_pnn.get(ch) or '').strip()
        model.append({'label': ch, 'antigen': antigen if antigen != ch else '',
                      'control_type': 'Channel Assignment', 'particle_type': '', 'gate_channel': ch,
                      'sample_name': '', 'sample_path': '', 'gate_label': ''})
    profiles = {ch: np.eye(len(fl_pnn))[i].tolist() for i, ch in enumerate(fl_pnn)}

    note = None
    matrices = []
    for path, text in spillover_texts.items():
        try:
            matrices.append(None if text is None else parse_spillover(text, fl_pnn))
        except ValueError as e:
            note = f'The compensation matrix ($SPILLOVER) of {path} could not be read ({e}); none is applied.'
            matrices = []
            break
    spillover = np.eye(len(fl_pnn))
    if matrices and matrices[0] is not None and all(m is not None and np.array_equal(m, matrices[0]) for m in matrices):
        spillover = matrices[0]
    elif any(m is not None for m in matrices):
        note = ('The files do not all carry the same compensation matrix ($SPILLOVER); none is applied. '
                'Set the compensation in the Spectral Process tab.')
    return model, profiles, spillover.tolist(), note


def _extract_pnv_values(text_dict, n_channels):
    """Per-channel $PnV/$PnG (detector voltage/gain) values, 1-indexed to match PnN order."""
    pnv = [None] * n_channels
    for key, value in text_dict.items():
        match = _PNV_PATTERN.match(str(key).lstrip('$'))
        if not match:
            continue
        idx = int(match.group(1)) - 1
        if 0 <= idx < n_channels:
            try:
                pnv[idx] = float(value)
            except (TypeError, ValueError):
                pnv[idx] = None
    return pnv


def _instrument_identity(text_dict):
    """Instrument model ($CYT), serial number ($CYTSN) and acquisition date ($DATE) from FCS text keywords."""
    by_key = {str(k).lstrip('$').upper(): v for k, v in text_dict.items()}

    def _get(name):
        value = by_key.get(name)
        value = str(value).strip() if value is not None else ''
        return value if value and value != '0' else None

    return _get('CYT'), _get('CYTSN'), _get('DATE')


def summarise_channels_not_in_all_files(channels_by_file, n_files):
    """Short end-of-import note for channels left out because some files lack them.

    *channels_by_file* maps each file that has extra channels to those channels.
    Channels are grouped by -A/-H/-W suffix; a group is named in full only when
    it has at most five channels, otherwise it is counted. The full per-file
    listing goes to the debug log, so the dialog stays readable however many
    files and channels are involved.
    """
    logger.debug('Channels not present in every imported file: %s', channels_by_file)
    dropped = sorted({ch for chs in channels_by_file.values() for ch in chs})
    kinds = {'-A': 'area', '-H': 'height', '-W': 'width'}
    groups = {}
    for ch in dropped:
        groups.setdefault(kinds.get(ch[-2:], 'other'), []).append(ch)
    parts = [
        f'{len(chs)} {kind} ({", ".join(chs)})' if len(chs) <= 5 else f'{len(chs)} {kind}'
        for kind, chs in groups.items()
    ]
    return (
        f'{len(dropped)} channel(s) present in only {len(channels_by_file)} of {n_files} '
        f'files were left out of the experiment: {"; ".join(parts)}. '
        f'Only channels found in every file are used.'
    )


def summarise_channel_layouts(channels_by_file, max_examples=3):
    """Dialog text describing the distinct channel layouts among the imported files.

    Shown when the files share no fluorescence detector channels, which usually
    means raw files (detector channels such as UV1-A) and unmixed exports
    (fluorophore channels such as BUV395-A) are in the same experiment. Each
    layout is listed with its file count, a few of its fluorescence channels and
    up to *max_examples* example files, largest layout first.
    """
    layouts = {}
    for path, pnn in channels_by_file.items():
        layouts.setdefault(frozenset(pnn), (list(pnn), []))[1].append(str(path))
    lines = []
    for pnn, paths in sorted(layouts.values(), key=lambda layout: -len(layout[1])):
        fluor = [ch for ch in pnn if not _NON_FLUOR_PATTERN.search(ch)]
        shown = ', '.join(fluor[:4]) if fluor else 'none'
        if len(fluor) > 4:
            shown += f' and {len(fluor) - 4} more'
        examples = ', '.join(paths[:max_examples])
        if len(paths) > max_examples:
            examples += f' and {len(paths) - max_examples} more'
        lines.append(
            f'  {len(paths)} file(s) with {len(pnn)} channels '
            f'(fluorescence: {shown}), e.g. {examples}'
        )
    return '\n'.join(lines)


class ImportFCSController(QObject):
    finished = Signal()

    def __init__(self, experiment, bus=None):
        super().__init__()

        # connect
        self.experiment = experiment
        self.bus = bus
        # (message, is_warning) once the experiment has been reconfigured: the
        # import dialog asks for the reload after this thread has ended, then shows it
        self.reload_message = None

    def reconfigure_experiment_from_fcs_files(self):
        """Reconfigure on the calling thread (scripts). The app runs
        `_reconfigure_experiment_from_fcs_files_impl` on its own QThread
        (`import_fcs_files_widget.py`), with the busy cursor set on the GUI side.
        """
        self._reconfigure_experiment_from_fcs_files_impl()

    @Slot()
    def _reconfigure_experiment_from_fcs_files_impl(self):
        """Reconfigure the experiment from its FCS files; always ends with finished."""
        try:
            self._reconfigure()
        except Exception as e:
            logger.exception('ImportFCSController: reconfiguration failed')
            if self.bus:
                self.bus.warningMessage.emit(f'Cannot set up the experiment file:\n{e}')
        finally:
            self.finished.emit()

    def _reconfigure(self):
        self.experiment.scan_sample_tree()
        experiment_dir = self.experiment.generate_subdirs()
        # single_stain_controls = self.experiment.samples['single_stain_controls']
        all_samples = self.experiment.samples['all_samples']
        raw_samples = all_samples.keys()

        if len(raw_samples) > 0:
            try:
                unmixed = self.experiment.experiment_type == 'unmixed'
                # load samples one by one, print name, datetime, number of events, file location
                # all_sample_meta = {}
                # all_sample_channels = {}
                all_sample_pnn = {}
                all_sample_pnr = {}
                all_sample_pnv = {}
                all_sample_spillover = {}
                all_sample_instrument = {}
                first_sample_metadata = None
                for n, sample_path in enumerate(raw_samples):
                    # Replace NA keyword values before any numeric conversion.
                    _fd = FlowData(experiment_dir / sample_path, only_text=True, use_header_offsets=True)
                    for _k in list(_fd.text.keys()):
                        if str(_fd.text[_k]).strip().upper() == 'NA':
                            _fd.text[_k] = '0'
                    all_sample_pnn[sample_path] = _fd.pnn_labels
                    all_sample_pnr[sample_path] = _fd.pnr_values
                    all_sample_pnv[sample_path] = _extract_pnv_values(_fd.text, len(_fd.pnn_labels))
                    all_sample_spillover[sample_path] = next(
                        (v for k, v in _fd.text.items() if k.lower().lstrip('$') in ('spillover', 'spill')), None)
                    all_sample_instrument[sample_path] = _instrument_identity(_fd.text)
                    if first_sample_metadata is None:
                        first_sample_metadata = _fd

                    if self.bus:
                        self.bus.progress.emit(n, len(raw_samples))

                sample_metadata = first_sample_metadata  # keep name for downstream compat

                # Resolve cytometer and whitelisted channels from the first file.
                # This must happen before the consistency check so we can compare
                # only the whitelisted subset across files.
                representative_pnn = list(all_sample_pnn[list(raw_samples)[0]])
                cyt_info = resolve_cytometer_params(
                    all_pnn=representative_pnn,
                    text_keywords=sample_metadata.text,
                    unmixed=unmixed,
                )
                channel_mismatch_note = None  # set below if files differ; folded into the single end-of-import dialog
                time_missing_note = None  # set below if no Time channel; folded into the same dialog
                voltage_mismatch_note = None  # set below if PnV/PnG differs across files; folded into the same dialog
                voltage_unavailable_note = None  # set below for ID7000, which reports no PnV/PnG at all
                instrument_mismatch_note = None  # set below if $CYT or $CYTSN differs across files
                landmark_note = None  # set below when Cells/Singlets are placed from the controls

                # Only channels present in every file (not just the first one
                # scanned) are whitelisted, so files with extra parameters (e.g.
                # single stain controls exported with -H and -W channels that the
                # samples lack) can all be loaded with one channel layout.
                _common_pnn = set(representative_pnn)
                for sp in raw_samples:
                    _common_pnn &= set(all_sample_pnn[sp])
                _per_file_drops = {
                    sp: sorted(set(all_sample_pnn[sp]) - _common_pnn)
                    for sp in raw_samples
                    if set(all_sample_pnn[sp]) - _common_pnn
                }

                if cyt_info is not None:
                    _fl_ids = [
                        i for i in cyt_info.fluorescence_channel_ids
                        if representative_pnn[i] in _common_pnn
                        and representative_pnn[i] not in _HONEYCHROME_DERIVED_CHANNELS
                    ]
                    _sc_base = [ch.rsplit('-', 1)[0] for ch in cyt_info.scatter_param]
                    _sc_extra_pat = (
                        re.compile('|'.join(cyt_info.scatter_extra_pat))
                        if cyt_info.scatter_extra_pat else None
                    )
                    _sc_ids = [
                        i for i, ch in enumerate(representative_pnn)
                        if ch in _common_pnn
                        and (ch.rsplit('-', 1)[0] in _sc_base
                             or (_sc_extra_pat and re.search(_sc_extra_pat, ch)))
                    ]
                    _time_id = next(
                        (i for i, ch in enumerate(representative_pnn) if ch.lower() == 'time'), None
                    )
                    whitelisted_pnn = (
                        ([representative_pnn[_time_id]] if _time_id is not None else [])
                        + [representative_pnn[i] for i in _sc_ids]
                        + [representative_pnn[i] for i in _fl_ids]
                    )
                else:
                    whitelisted_pnn = [ch for ch in representative_pnn if ch in _common_pnn]

                # Honeychrome exports carry the AF channels only for samples with an AF profile
                unmixed_drops = {sp: [ch for ch in chs if ch not in _HONEYCHROME_DERIVED_CHANNELS]
                                 for sp, chs in _per_file_drops.items()}
                unmixed_drops = {sp: chs for sp, chs in unmixed_drops.items() if chs}
                if unmixed and unmixed_drops:
                    listed = '\n'.join(f'  {sp}: ' + ', '.join(chs) for sp, chs in unmixed_drops.items())
                    text = ('Cannot set up the experiment file:\n'
                            'All the files of an unmixed experiment must have the same channels. '
                            'These channels are not in every file:\n' + listed)
                    warnings.warn(text)
                    if self.bus:
                        self.bus.warningMessage.emit(text)
                    return

                if _per_file_drops:
                    # Stash rather than emit immediately — combined into the single
                    # end-of-import dialog below so only one QMessageBox is shown.
                    channel_mismatch_note = summarise_channels_not_in_all_files(
                        _per_file_drops, len(raw_samples),
                    )
                    if cyt_info is None:
                        channel_mismatch_note = 'Cytometer not recognised. ' + channel_mismatch_note
                    warnings.warn(channel_mismatch_note)

                logger.debug('Whitelisted PNN (%d channels): %s', len(whitelisted_pnn), whitelisted_pnn)

                # Validate: every file must contain all whitelisted channels.
                # Extra channels (e.g. BD Chorus derived params) are ignored.
                files_missing = {
                    sp: sorted(set(whitelisted_pnn) - set(all_sample_pnn[sp]))
                    for sp in raw_samples
                    if set(whitelisted_pnn) - set(all_sample_pnn[sp])
                }
                if files_missing:
                    text = (
                        'Cannot set up the experiment file:\n'
                        'Some FCS files are missing required whitelisted channels:\n'
                        + '\n'.join(f'  {sp}: {m}' for sp, m in files_missing.items())
                    )
                    warnings.warn(text)
                    if self.bus:
                        self.bus.warningMessage.emit(text)
                    return

                # Without fluorescence channels common to every file there is
                # nothing to unmix or plot, so stop before the experiment is
                # changed and let the user fix the files.
                if cyt_info is not None:
                    shared_fluorescence_ids = _fl_ids
                else:
                    shared_fluorescence_ids = unrecognised_fluorescence_ids(representative_pnn, whitelisted_pnn)
                if not shared_fluorescence_ids:
                    text = (
                        'Cannot set up the experiment file:\n'
                        'The FCS files have no fluorescence channels in common.\n'
                        + summarise_channel_layouts(all_sample_pnn) + '\n'
                        'This usually means unmixed exports (channels named after '
                        'fluorophores) are mixed with raw files (channels named after '
                        'detectors). Replace them with the raw versions, '
                        'then import again.'
                    )
                    warnings.warn(text)
                    if self.bus:
                        self.bus.warningMessage.emit(text)
                    return

                # Channel consistency: check only the whitelisted subset.
                all_sample_pnn_whitelisted = [
                    [ch for ch in all_sample_pnn[sp] if ch in set(whitelisted_pnn)]
                    for sp in raw_samples
                ]
                all_sample_pnr = [list(all_sample_pnr[sample_path]) for sample_path in raw_samples]

                if True:  # always proceed — consistency guaranteed by subset check above
                    # other bits of experiment reset to default, except the user's export folder
                    export_folder = self.experiment.settings['unmixed'].get('unmixed_samples_subdirectory')
                    self.experiment.settings['unmixed'] = deepcopy(settings_default['unmixed'])
                    if export_folder:
                        self.experiment.settings['unmixed']['unmixed_samples_subdirectory'] = export_folder
                    self.experiment.process = deepcopy(process_default)
                    # the AF profiles went with the process; their assignments go too
                    self.experiment.samples['sample_af_profiles'] = {}
                    self.experiment.cytometry = deepcopy(cytometry_default)

                    # set up all raw settings
                    time_channel_id = sample_metadata.time_index
                    if time_channel_id is None:
                        time_missing_note = "No Time channel found. The FCS file does not conform to standard."
                        warnings.warn(time_missing_note)
                        # Stash rather than emit immediately — combined into the single
                        # end-of-import dialog below so only one QMessageBox is shown.

                    scatter_channel_ids = sample_metadata.scatter_indices
                    event_channels_pnn = representative_pnn  # full list from first file

                    # cyt_info already resolved above; apply its derived values here.

                    if cyt_info is not None:
                        fluorescence_channel_ids = _fl_ids
                        scatter_channel_ids = _sc_ids
                        logger.info(
                            'Cytometer identified as "%s". '
                            'Using whitelisted fluorescence channels (%d channels).',
                            cyt_info.cyt_label,
                            len(fluorescence_channel_ids),
                        )
                        self.experiment.settings['raw']['cytometer'] = cyt_info.cyt_label
                        self.experiment.settings['raw']['cytometer_db_col'] = cyt_info.db_col
                        self.experiment.settings['raw']['scatter_param'] = cyt_info.scatter_param
                    else:
                        _whitelisted_set = set(whitelisted_pnn)
                        fluorescence_channel_ids = unrecognised_fluorescence_ids(
                            representative_pnn, _whitelisted_set,
                        )
                        scatter_channel_ids = [
                            i for i in scatter_channel_ids
                            if representative_pnn[i] in _whitelisted_set
                        ]
                        cyt_kw = next(
                            (v for k, v in sample_metadata.text.items() if k.upper() in ('$CYT', 'CYT') and v),
                            ''
                        )
                        logger.warning(
                            'Cytometer not recognised ($CYT="%s"). '
                            'Falling back to flowio fluorescence channel classification. '
                            'If this file is from a FACSDiscover or Xenith, '
                            'pre-unmixed channels may be included.',
                            cyt_kw,
                        )
                        self.experiment.settings['raw']['cytometer'] = cyt_kw or 'Unknown'
                        self.experiment.settings['raw']['cytometer_db_col'] = None
                    
                    event_channels_pnn_stripped = event_channels_pnn.copy()
                    for suffix in ['-A', '-H', '-W']:
                        event_channels_pnn_stripped = [c.removesuffix(suffix) if c.endswith(suffix) else c for c in event_channels_pnn_stripped]

                    if 'event_id' in event_channels_pnn:
                        event_id_channel_id = event_channels_pnn.index('event_id')
                    else:
                        event_id_channel_id = None

                    area_channels = [s.removesuffix('-A') for s in event_channels_pnn if s.endswith("-A")]
                    height_channels = [s.removesuffix('-H') for s in event_channels_pnn if s.endswith("-H")]
                    width_channels = [s.removesuffix('-W') for s in event_channels_pnn if s.endswith("-W")]
                    pnr = all_sample_pnr[0]
                    magnitude_ceiling = self.experiment.settings['raw']['magnitude_ceiling']
                    width_ceiling = self.experiment.settings['raw']['width_ceiling']
                    default_ceiling = self.experiment.settings['raw']['default_ceiling']
                    if cyt_info is not None:
                        # Use only whitelisted fluorescence channels for the ceiling
                        magnitude_ceiling = float(cyt_info.sat_value)
                    else:
                        if len(area_channels) > 0:
                            magnitude_ceiling = float(np.max([pnr[event_channels_pnn_stripped.index(c)] for c in area_channels]))
                        if len(height_channels) > 0:
                            magnitude_ceiling = float(np.max([pnr[event_channels_pnn_stripped.index(c)] for c in height_channels]))
                    if len(width_channels) > 0:
                        width_ceiling = float(np.max([pnr[event_channels_pnn_stripped.index(c)] for c in width_channels]))
                    n_scatter_channels = len(scatter_channel_ids)
                    n_fluorophore_channels = len(fluorescence_channel_ids)

                    # Instrument identity check. Controls and samples from
                    # different instruments (or models) cannot share one
                    # unmixing matrix reliably. Already-unmixed files are not
                    # unmixed again, so this and the settings checks below are
                    # for raw experiments only.
                    check_unmixing_inputs = not unmixed
                    _models = sorted({all_sample_instrument[sp][0] for sp in raw_samples} - {None})
                    _serials = sorted({all_sample_instrument[sp][1] for sp in raw_samples} - {None})
                    if check_unmixing_inputs and (len(_models) > 1 or len(_serials) > 1):
                        _parts = []
                        if len(_models) > 1:
                            _parts.append(f'models {", ".join(_models)}')
                        if len(_serials) > 1:
                            _parts.append(f'serial numbers {", ".join(_serials)}')
                        instrument_mismatch_note = (
                            f'The imported files were acquired on different instruments '
                            f'({"; ".join(_parts)}).\n'
                            'Unmixing samples with controls from another instrument '
                            'may be inaccurate.'
                        )
                        warnings.warn(instrument_mismatch_note)

                    # Voltage/gain consistency check — fluorescence channels only.
                    # Honeychrome does not adjust for detector-setting
                    # differences between controls and samples. Daily instrument
                    # QC nudges each detector's setting by a few percent to keep
                    # the signal constant, so each file is compared with the
                    # median setting of the single-stain controls and only
                    # differences beyond the cytometer's tolerance are flagged
                    # (10% for Cytek gains, 2% for PMT voltages and others).
                    fluor_names = [event_channels_pnn[i] for i in fluorescence_channel_ids] if check_unmixing_inputs else []
                    voltage_by_file = {
                        sp: dict(zip(all_sample_pnn[sp], all_sample_pnv[sp]))
                        for sp in raw_samples
                    }
                    voltage_tolerance = cyt_info.voltage_tolerance if cyt_info is not None else 0.02
                    _control_set = set(self.experiment.samples.get('single_stain_controls', []))
                    _controls = [sp for sp in raw_samples if sp in _control_set]
                    _reference_files = _controls or list(raw_samples)
                    mismatched_voltages = {}
                    largest_voltage_change = 0.0
                    for ch in fluor_names:
                        _ref_values = [
                            voltage_by_file[sp][ch] for sp in _reference_files
                            if voltage_by_file[sp].get(ch) is not None
                        ]
                        if not _ref_values:
                            continue
                        _ref = float(np.median(_ref_values))
                        if _ref == 0:
                            continue
                        _changes = {
                            sp: (voltage_by_file[sp][ch] - _ref) / _ref
                            for sp in raw_samples
                            if voltage_by_file[sp].get(ch) is not None
                        }
                        for _change in _changes.values():
                            if abs(_change) > abs(largest_voltage_change):
                                largest_voltage_change = _change
                        _flagged = {sp: c for sp, c in _changes.items() if abs(c) > voltage_tolerance}
                        if _flagged:
                            mismatched_voltages[ch] = _flagged
                    if mismatched_voltages:
                        logger.debug(
                            'Voltage/gain mismatch detail beyond %.0f%% (%d of %d whitelisted '
                            'fluorescence channels; relative change per file): %s',
                            voltage_tolerance * 100, len(mismatched_voltages), len(fluor_names),
                            mismatched_voltages,
                        )
                        _flagged_files = sorted({sp for f in mismatched_voltages.values() for sp in f})
                        _reference_label = 'the single-stain controls' if _controls else 'the median of all files'
                        _ref_dates = sorted({all_sample_instrument[sp][2] for sp in _reference_files} - {None})
                        _flagged_dates = sorted({all_sample_instrument[sp][2] for sp in _flagged_files} - {None})
                        _date_line = (
                            f'Reference acquired {", ".join(_ref_dates)}; differing files acquired '
                            f'{", ".join(_flagged_dates)}.\n'
                            if _ref_dates and _flagged_dates else ''
                        )
                        voltage_mismatch_note = (
                            f'Detector voltage/gain differs from {_reference_label} by more than '
                            f'{voltage_tolerance:.0%} in {len(mismatched_voltages)} of '
                            f'{len(fluor_names)} fluorescence channel(s) across '
                            f'{len(_flagged_files)} file(s) (largest change '
                            f'{largest_voltage_change:+.1%}).\n'
                            f'{_date_line}'
                            'Smaller differences from daily QC are expected and ignored, but '
                            'Honeychrome does not adjust for settings changes between controls '
                            'and samples — unmixing accuracy may be affected. If the unmixing '
                            'looks wrong, use the Spectral Correction page on the AutoSpectral '
                            'tab to refine the spectra from the samples themselves.'
                        )
                        warnings.warn(voltage_mismatch_note)
                    elif largest_voltage_change:
                        logger.info(
                            'Detector voltage/gain differences across files are within the '
                            '%.0f%% daily QC tolerance (largest %+.1f%%).',
                            voltage_tolerance * 100, largest_voltage_change * 100,
                        )

                    # ID7000 files carry no $PnV/$PnG keywords at all, so a
                    # mismatch can never be detected either way — warn
                    # unconditionally instead.
                    if check_unmixing_inputs and cyt_info is not None and cyt_info.db_col == 'ID7000':
                        voltage_unavailable_note = (
                            'Unmixing in Honeychrome assumes identical settings '
                            'between controls and samples. ID7000 files run on '
                            'One-Max or All-Max may exhibit inaccurate unmixing. '
                            'If the unmixing looks wrong, use the Spectral Correction '
                            'page on the AutoSpectral tab to refine the spectra from '
                            'the samples themselves.'
                        )
                        warnings.warn(voltage_unavailable_note)

                    self.experiment.settings['raw']['area_channels'] = area_channels
                    self.experiment.settings['raw']['height_channels'] = height_channels
                    self.experiment.settings['raw']['width_channels'] = width_channels
                    self.experiment.settings['raw']['scatter_channels'] = list(set([event_channels_pnn_stripped[i] for i in scatter_channel_ids]))
                    self.experiment.settings['raw']['fluorescence_channels'] = list(set([event_channels_pnn_stripped[i] for i in fluorescence_channel_ids]))
                    self.experiment.settings['raw']['event_channels_pnn'] = event_channels_pnn
                    self.experiment.settings['raw']['whitelisted_pnn'] = whitelisted_pnn
                    self.experiment.settings['raw']['width_ceiling'] = width_ceiling
                    self.experiment.settings['raw']['magnitude_ceiling'] = magnitude_ceiling
                    self.experiment.settings['raw']['default_ceiling'] = default_ceiling
                    self.experiment.settings['raw']['time_channel_id'] = time_channel_id
                    self.experiment.settings['raw']['event_id_channel_id'] = event_id_channel_id
                    self.experiment.settings['raw']['scatter_channel_ids'] = scatter_channel_ids
                    self.experiment.settings['raw']['n_scatter_channels'] = n_scatter_channels
                    self.experiment.settings['raw']['fluorescence_channel_ids'] = fluorescence_channel_ids
                    self.experiment.settings['raw']['n_fluorophore_channels'] = n_fluorophore_channels
                    self.experiment.settings['raw']['channel_pnr'] = [float(v) for v in pnr]
                    self.experiment.settings['raw']['scatter_display_ceiling'] = (
                        cyt_info.scatter_display_ceiling if cyt_info is not None else {}
                    )

                    spillover_note = None
                    if unmixed:
                        fl_pnn = [event_channels_pnn[i] for i in fluorescence_channel_ids]
                        model, profiles, spillover, spillover_note = unmixed_spectral_process(
                            fl_pnn, dict(zip(sample_metadata.pnn_labels, sample_metadata.pns_labels)),
                            all_sample_spillover)
                        self.experiment.process.update({'fluorescence_channel_filter': 'all_fluorescence',
                                                        'spectral_model': model, 'profiles': profiles,
                                                        'spillover': spillover})

                    # set up raw transforms — restrict to whitelisted channels to avoid
                    # building hundreds of transforms for FACSDiscover derived parameters
                    self.experiment.cytometry['raw_transforms'] = assign_default_transforms(
                        self.experiment.settings['raw'],
                        channels=whitelisted_pnn,
                    )
                    raw_transformations = generate_transformations(self.experiment.cytometry['raw_transforms'])

                    # set up raw gating — register only whitelisted channel transforms
                    raw_gating = GatingStrategy()
                    for label in whitelisted_pnn:
                        if label in raw_transformations:
                            raw_gating.transformations[label] = raw_transformations[label].xform

                    if cyt_info is not None and len(cyt_info.scatter_param) >= 2:
                        # Use cytometer-specific canonical scatter channel names
                        morph_x = cyt_info.scatter_param[0] if cyt_info.scatter_param[0] in event_channels_pnn else None
                        morph_y = cyt_info.scatter_param[1] if cyt_info.scatter_param[1] in event_channels_pnn else None
                    else:
                        # Fallback: original hardcoded FSC/SSC detection
                        if 'FSC' in area_channels:
                            morph_x = 'FSC-A'
                        elif 'FSC' in height_channels:
                            morph_x = 'FSC-H'
                        else:
                            morph_x = None

                        if morph_x is not None:
                            if 'SSC' in area_channels:
                                morph_y = 'SSC-A'
                            elif 'SSC' in height_channels:
                                morph_y = 'SSC-H'
                            else:
                                morph_y = None

                    # default gates need a raw transform, which exists only for whitelisted channels
                    if morph_x not in whitelisted_pnn or morph_y not in whitelisted_pnn:
                        morph_x = morph_y = None

                    if (morph_x is not None) and (morph_y is not None):
                        sing_x = morph_x
                        sing_y = None
                        preferred = cyt_info.singlet_y_preference if cyt_info is not None else 'FSC-W'
                        if preferred in event_channels_pnn:
                            sing_y = preferred
                        elif preferred == 'FSC-H' and 'FSC' in width_channels:
                            sing_y = 'FSC-H'
                        elif preferred == 'FSC-W' and 'FSC' in width_channels:
                            sing_y = 'FSC-W'
                        elif 'FSC' in width_channels:
                            sing_y = 'FSC-W'
                        elif 'FSC' in height_channels and 'FSC-H' in event_channels_pnn:
                            sing_y = 'FSC-H'
                        else:
                            sing_y = None
                        if sing_y not in whitelisted_pnn:
                            sing_y = None

                    # Place Cells and Singlets on the single-stain controls' brightest
                    # events; the fixed fractions below are kept when that is not possible.
                    # Bead samples share one Cells and Singlets, installed as per-sample gates.
                    landmark_gates = None
                    bead_gates = None
                    if (morph_x is not None) and (morph_y is not None):
                        try:
                            self.experiment.check_bead_samples()
                            landmark_gates = landmark_scatter_gates(
                                experiment_dir, self.experiment.samples, self.experiment.settings['raw'],
                                raw_transformations, morph_x, morph_y, sing_x, sing_y)
                            bead_gates = bead_scatter_gates(
                                experiment_dir, self.experiment.samples.get('bead_samples', []),
                                self.experiment.settings['raw'], raw_transformations,
                                morph_x, morph_y, sing_x, sing_y)
                        except Exception:
                            logger.exception('ImportFCSController: landmark gates not placed')
                    if landmark_gates is not None:
                        landmark_note = landmark_gates.summary()
                    if bead_gates is not None:
                        landmark_note = ((landmark_note + '\n') if landmark_note else '') + bead_gates.summary()

                    time_plot = None
                    morph_plot = None
                    singlet_plot = None
                    label = 'root'
                    # Resolve per-channel display ceilings for gate placement.
                    # Gates are positioned as fractions of the display ceiling (not the
                    # full PNR), so they land on-screen when a scatter_display_ceiling
                    # override is active (e.g. FACSDiscover FSC-A).
                    scatter_display_ceiling = self.experiment.settings['raw'].get('scatter_display_ceiling', {})

                    def _display_ceil(channel):
                        """Raw value at the top of the initial display viewport for channel."""
                        return scatter_display_ceiling.get(channel, pnr[event_channels_pnn.index(channel)])

                    if (morph_x is not None) and (morph_y is not None):
                        label = 'Cells'
                        morph_x_ceil = _display_ceil(morph_x)
                        morph_y_ceil = _display_ceil(morph_y)
                        morph_x_pnr  = pnr[event_channels_pnn.index(morph_x)]
                        morph_y_pnr  = pnr[event_channels_pnn.index(morph_y)]
                        if landmark_gates is not None:
                            x_min, x_max, y_min, y_max = landmark_gates.cells
                        else:
                            x_min, x_max = 0.2 * morph_x_ceil / morph_x_pnr, 0.8 * morph_x_ceil / morph_x_pnr
                            y_min, y_max = 0.2 * morph_y_ceil / morph_y_pnr, 0.8 * morph_y_ceil / morph_y_pnr
                        dim_x = Dimension(morph_x, range_min=x_min, range_max=x_max, transformation_ref=morph_x)
                        dim_y = Dimension(morph_y, range_min=y_min, range_max=y_max, transformation_ref=morph_y)
                        gate = gates.RectangleGate(label, dimensions=[dim_x, dim_y])
                        raw_gating.add_gate(gate, gate_path=('root',))
                        morph_plot = [{'type': 'hist2d', 'channel_x': morph_x, 'channel_y': morph_y, 'source_gate': 'root', 'child_gates': ['Cells']}]

                        if (sing_x is not None) and (sing_y is not None):
                            label = 'Singlets'
                            sing_x_pnr = pnr[event_channels_pnn.index(sing_x)]
                            sing_y_pnr = pnr[event_channels_pnn.index(sing_y)]
                            sing_x_ceil = _display_ceil(sing_x)
                            sing_y_ceil = _display_ceil(sing_y)
                            
                            landmark_singlets = landmark_gates.singlets if landmark_gates is not None else None
                            if sing_y == 'FSC-W':
                                if landmark_singlets is not None:
                                    x_min, x_max = landmark_gates.cells[0], landmark_gates.cells[1]
                                    y_min, y_max = landmark_singlets
                                else:
                                    x_min, x_max = 0.2 * sing_x_ceil / sing_x_pnr, 0.8 * sing_x_ceil / sing_x_pnr
                                    y_min, y_max = 0.2 * sing_y_ceil / sing_y_pnr, 0.8 * sing_y_ceil / sing_y_pnr
                                dim_x = Dimension(sing_x, range_min=x_min, range_max=x_max, transformation_ref=sing_x)
                                dim_y = Dimension(sing_y, range_min=y_min, range_max=y_max, transformation_ref=sing_y)
                                gate = gates.RectangleGate(label, dimensions=[dim_x, dim_y])
                            elif landmark_singlets is not None:  # FSC-H: vertices in display space
                                dim_x = Dimension(sing_x, range_min=0, range_max=1, transformation_ref=sing_x)
                                dim_y = Dimension(sing_y, range_min=0, range_max=1, transformation_ref=sing_y)
                                gate = gates.PolygonGate(label, dimensions=[dim_x, dim_y],
                                                         vertices=[tuple(v) for v in landmark_singlets])
                            else:  # FSC-H — vertices in display space (post-transform)
                                tr_x = raw_transformations[sing_x]
                                tr_y = raw_transformations[sing_y]
                                def _tx(v): return float(tr_x.xform.apply(np.array([v]))[0])
                                def _ty(v): return float(tr_y.xform.apply(np.array([v]))[0])
                                dim_x = Dimension(sing_x, range_min=0, range_max=1, transformation_ref=sing_x)
                                dim_y = Dimension(sing_y, range_min=0, range_max=1, transformation_ref=sing_y)
                                vertices = [
                                    (_tx(0.2 * sing_x_ceil), _ty(0.1 * sing_y_ceil)),
                                    (_tx(0.8 * sing_x_ceil), _ty(0.7 * sing_y_ceil)),
                                    (_tx(0.8 * sing_x_ceil), _ty(0.9 * sing_y_ceil)),
                                    (_tx(0.2 * sing_x_ceil), _ty(0.3 * sing_y_ceil)),
                                ]
                                gate = gates.PolygonGate(label, dimensions=[dim_x, dim_y], vertices=vertices)
                            raw_gating.add_gate(gate, gate_path=('root', 'Cells'))
                            singlet_plot = [{'type': 'hist2d', 'channel_x': sing_x, 'channel_y': sing_y, 'source_gate': 'Cells', 'child_gates': ['Singlets']}]

                    # set up raw plots
                    # plots is list of dicts
                    # type:
                    # ---hist1d: channel_x, source_gate, child_gates
                    # ---hist2d: channel_x, channel_y, source_gate, child_gates
                    # ---ribbon: source_gate, child_gates
                    if time_channel_id is not None:
                        time_plot = [{'type': 'hist1d', 'channel_x': event_channels_pnn[time_channel_id], 'source_gate': 'root', 'child_gates': []}]
                    ribbon_plot = [{'type': 'ribbon', 'source_gate': label, 'child_gates': []}]
                    fluorescence_plots = [{'type': 'hist1d', 'channel_x': event_channels_pnn[i], 'source_gate': label, 'child_gates': []} for i in fluorescence_channel_ids]

                    raw_plots = []
                    if time_plot:
                        raw_plots += time_plot
                    if morph_plot:
                        raw_plots += morph_plot
                    if singlet_plot:
                        raw_plots += singlet_plot
                    raw_plots += ribbon_plot
                    raw_plots += fluorescence_plots

                    # the shared bead Cells and Singlets as per-sample gates on every bead sample,
                    # same gate types as the template
                    bead_custom_gates = {}
                    if bead_gates is not None:
                        x_min, x_max, y_min, y_max = bead_gates.cells
                        bead_custom = {'Cells': gates.RectangleGate('Cells', dimensions=[
                            Dimension(morph_x, range_min=x_min, range_max=x_max, transformation_ref=morph_x),
                            Dimension(morph_y, range_min=y_min, range_max=y_max, transformation_ref=morph_y)])}
                        if singlet_plot and bead_gates.singlets is not None:
                            if sing_y == 'FSC-W':
                                bead_custom['Singlets'] = gates.RectangleGate('Singlets', dimensions=[
                                    Dimension(sing_x, range_min=x_min, range_max=x_max, transformation_ref=sing_x),
                                    Dimension(sing_y, range_min=bead_gates.singlets[0],
                                              range_max=bead_gates.singlets[1], transformation_ref=sing_y)])
                            else:
                                bead_custom['Singlets'] = gates.PolygonGate('Singlets', dimensions=[
                                    Dimension(sing_x, range_min=0, range_max=1, transformation_ref=sing_x),
                                    Dimension(sing_y, range_min=0, range_max=1, transformation_ref=sing_y)],
                                    vertices=[tuple(v) for v in bead_gates.singlets])
                        for bead_path in self.experiment.samples.get('bead_samples', []):
                            bead_custom_gates[bead_path] = deepcopy(bead_custom)

                    self.experiment.cytometry['raw_gating'] = to_gml(raw_gating)
                    self.experiment.cytometry['raw_plots'] = raw_plots
                    self.experiment.cytometry['raw_custom_sample_gates'] = serialize_custom_sample_gates(bead_custom_gates)
                    self.experiment.cytometry['gating'] = None
                    self.experiment.save()
                    # otb: suggest not listing all the channels, as this can be too long
                    text = (f'Experiment successfully configured for imported FCS files.\n\n'
                            f'Number of FCS files imported: {len(raw_samples)}\n'
                            f'Cytometer: {self.experiment.settings['raw']['cytometer']}\n'
                            f'Number of scatter channels: {n_scatter_channels}\n'
                            f'Number of fluorescence channels: {n_fluorophore_channels}\n'
                            #f'Area channels: {self.experiment.settings['raw']['area_channels']}\n'
                            #f'Height channels: {self.experiment.settings['raw']['height_channels']}\n'
                            #f'Width channels: {self.experiment.settings['raw']['width_channels']}\n'
                            f'Scatter channels: {self.experiment.settings['raw']['scatter_channels']}\n'
                            #f'Fluorescence channels: {self.experiment.settings['raw']['fluorescence_channels']}\n'
                            f'Magnitude ceiling: {self.experiment.settings['raw']['magnitude_ceiling']}\n'
                            f'Time channel ID: {self.experiment.settings['raw']['time_channel_id']}\n'
                            f'Event ID channel ID: {self.experiment.settings['raw']['event_id_channel_id']}\n'
                            )
                    # Fold any collected notes (channel mismatch, missing Time channel,
                    # instrument mismatch, voltage mismatch, ID7000 voltage-unavailable)
                    # into this single
                    # dialog instead of emitting separately
                    notes = [
                        n for n in (
                            channel_mismatch_note,
                            time_missing_note,
                            instrument_mismatch_note,
                            voltage_mismatch_note,
                            voltage_unavailable_note,
                            spillover_note,
                        ) if n
                    ]
                    if landmark_note:
                        text += '\n' + landmark_note + '\n'
                    if notes:
                        text = '\n\n'.join(notes) + '\n\n' + text
                    logger.info(text)
                    self.reload_message = (text, bool(notes))
                else:
                    text = ('Cannot set up the experiment file: \n'
                            'the FCS files supplied do not have a consistent set of channels (channel names and ranges). \n'
                            'Please make sure the FCS files are all from a single experiment on a single instrument.')
                    warnings.warn(text)
                    if self.bus:
                        self.bus.warningMessage.emit(text)

            except Exception as e:
                text = (f'Cannot set up the experiment file: \n'
                        f'the FCS files supplied do not have a consistent set of channels (channel names and ranges). \n'
                        f'Please make sure the FCS files are all from a single experiment on a single instrument.\n'
                        f'Exception:\n'
                        f'{e}')
                warnings.warn(text)
                if self.bus:
                    self.bus.warningMessage.emit(text)

        else:
            text = 'No FCS files found in the experiment <tt>Raw</tt> folder.'
            warnings.warn(text)
            if self.bus:
                self.bus.warningMessage.emit(text)



if __name__ == "__main__":
    from pathlib import Path
    from honeychrome.controller import Controller

    kc = Controller()
    base_directory = Path.home() / 'spectral_cytometry'
    experiment_name = base_directory / '20240620 Spectral Symposium-poor cell unmixed'
    experiment_path = experiment_name.with_suffix('.kit')
    kc.load_experiment(experiment_path) # note this loads first sample too and runs calculate all histograms and statistics
    import_fcs_controller = ImportFCSController(kc.experiment, None)
    import_fcs_controller.reconfigure_experiment_from_fcs_files()

