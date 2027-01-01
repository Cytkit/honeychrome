import os
import numpy as np
import struct
from copy import deepcopy
from flowio.exceptions import FCSParsingError
from flowkit import GatingStrategy, Sample, QuadrantDivider, Dimension, gates
from PySide6.QtCore import QSettings
from queue import Empty
from time import perf_counter, sleep
from functools import wraps
from pathlib import Path
from honeychrome.controller_components.fcs_time import clock_correction
from honeychrome.controller_components.transform import Transform
from honeychrome.settings import linear_a, logicle_w, logicle_m, logicle_a, log_m
from honeychrome.settings import (
    af_abundance_channel, af_index_channel, af_channels, default_af_index_range,
)

q_settings = QSettings("honeychrome", "ExperimentSelector")

import logging
logger = logging.getLogger(__name__)

def _parse_fcs_keywords(txt, delim):
    """Split FCS TEXT segment on delim, return keyword dict."""
    kv = txt.split(delim)
    if kv and kv[0] == '':
        kv = kv[1:]
    if len(kv) % 2 != 0:
        kv.append('')
    return dict(zip(kv[0::2], kv[1::2]))


def _detect_fcs_inner_delim(txt):
    """Return the most-frequent punctuation char in the first 500 chars of txt."""
    probe = txt[:500]
    counts = {}
    for ch in probe:
        if not (ch.isalnum() or ch in ' $.,;:_\\-+()[]'):
            counts[ch] = counts.get(ch, 0) + 1
    return max(counts, key=counts.get) if counts else None


def _load_fcs_with_repaired_delimiter(path):
    """
    Last-resort loader for FCS files whose TEXT delimiter byte is wrong
    (e.g. FACSDiscover files that write space 0x20 but use pipe | internally).
    Reads the TEXT segment, detects the true delimiter, parses keywords,
    then reads the data segment manually and wraps it as an fk.Sample.
    Returns an fk.Sample or raises ValueError if repair fails.
    """
    path = str(path)
    with open(path, 'rb') as f:
        header = f.read(58).decode('latin-1')
        txt_st = int(header[10:18].strip())
        txt_en = int(header[18:26].strip())

        f.seek(txt_st)
        raw = f.read(txt_en - txt_st + 1)
        txt = raw.replace(b'\x00', b'').decode('latin-1')

        stated_delim = txt[0]
        keywords = _parse_fcs_keywords(txt, stated_delim)

        # If critical keys missing, try detected inner delimiter
        if '$TOT' not in keywords or '$PAR' not in keywords:
            inner = _detect_fcs_inner_delim(txt)
            if inner and inner != stated_delim:
                keywords = _parse_fcs_keywords(txt, inner)

        if '$TOT' not in keywords or '$PAR' not in keywords:
            raise ValueError(f'Cannot repair FCS TEXT segment in {path}: '
                             f'$TOT/$PAR missing after delimiter detection')

        total_events = int(keywords['$TOT'])
        n_par        = int(keywords['$PAR'])
        data_st      = int(keywords['$BEGINDATA'])
        byteord      = keywords.get('$BYTEORD', '1,2,3,4')
        endian       = '<' if byteord == '1,2,3,4' else '>'

        f.seek(data_st)
        n_vals = total_events * n_par
        raw_data = f.read(n_vals * 4)

    fmt = f'{endian}{n_vals}f'
    flat = struct.unpack(fmt, raw_data)
    # FCS data is row-major (event, channel)
    arr = np.array(flat, dtype=np.float64).reshape(total_events, n_par)

    col_names = []
    for i in range(1, n_par + 1):
        col_names.append(keywords.get(f'$P{i}N', f'Channel_{i}'))

    sample = Sample(arr, channel_labels=col_names, sample_id=str(Path(path).name))
    # Attach keywords so get_metadata() callers see them (FlowIO key convention)
    sample.metadata.update({k.lstrip('$').lower(): v for k, v in keywords.items()})
    return sample


def sample_from_fcs(path, bus=None):
    """The file as a FlowKit Sample. Its clock runs on where it restarts within
    the file (fcs_time); the correction is kept as ``clock_correction``."""
    try:
        if bus:
            bus.statusMessage.emit(f'Loading sample {path}...')
        sample = Sample(path)

    except KeyError as e:
        logging.warning(
            f'Controller: FlowIO reports FCS file does not conform to standards. '
            f'Missing {e}. Attempting to load with use_header_offsets and ignore_offset_error set')
        try:
            sample = Sample(path, use_header_offsets=True, ignore_offset_error=True)
        except Exception:
            logging.warning(f'Controller: use_header_offsets fallback also failed for {path}. '
                            f'Attempting delimiter repair.')
            sample = _load_fcs_with_repaired_delimiter(path)

    except FCSParsingError as e:
        logging.warning(
            f'Controller: FlowIO reports a data offset that is off by 1. '
            f'{e}. Attempting to load with ignore_offset_error=True')
        try:
            # TEXT offsets first: a file over 99,999,999 bytes has 0 data
            # offsets in its HEADER, so use_header_offsets reads 0 events
            # (Bio-Rad ZE5 files, $CYT YETI or EVEREST, write an off-by-1
            # $ENDDATA and are often that large).
            try:
                sample = Sample(path, ignore_offset_error=True)
            except Exception:
                sample = None
            if sample is None or sample.event_count == 0:
                sample = Sample(path, use_header_offsets=True, ignore_offset_error=True)
        except Exception:
            logging.warning(f'Controller: use_header_offsets fallback also failed for {path}. '
                            f'Attempting delimiter repair.')
            sample = _load_fcs_with_repaired_delimiter(path)

    except Exception as e:
        logging.warning(f'Controller: Unexpected error loading {path}: {e}. '
                        f'Attempting delimiter repair.')
        sample = _load_fcs_with_repaired_delimiter(path)

    _blank_na_keywords(sample.get_metadata(), path)
    sample.clock_correction = None
    if sample.time_index is not None and sample.event_count:
        time = sample._raw_events[:, sample.time_index]
        sample.clock_correction = clock_correction(time)
        if sample.clock_correction is not None:
            time[:] = sample.clock_correction.apply(time)
    return sample


def _blank_na_keywords(meta, path):
    """Replace literal 'NA' keyword values (some FACSDiscover files write these)."""
    if meta:
        na_keys = [k for k, v in meta.items() if str(v).strip().upper() == 'NA']
        for k in na_keys:
            meta[k] = ''
        if na_keys:
            logger.debug('sample_from_fcs: NA keywords zeroed in %s: %s', path, na_keys)


# Events per block when reading, unmixing and writing large files.
FCS_CHUNK_EVENTS = 2_000_000
# Rows FcsEventReader converts at a time, so each slice stays in cache.
READ_ROWS = 16_384


class FcsEventReader:
    """
    Raw events of one FCS file in a fixed channel order, read a block of
    events at a time so a large file is never held in memory whole.

    List-mode 32-bit float files (``$DATATYPE`` F, as spectral cytometers
    write) are memory-mapped and pre-processed exactly as FlowKit's 'raw'
    events are (via FlowIO): Time scaled by ``$TIMESTEP``, then PnE log
    decades, then PnG gain (never on Time). Any other file, or one that FlowIO
    reads only with offset corrections, is loaded whole through
    sample_from_fcs() and served from memory in the same blocks.

    Blocks are float64, with NaN replaced by 0; channels absent from the file
    are 0.

    path     : FCS file path.
    channels : PnN names, in output column order.

    Attributes: ``n_events``, ``keywords`` (TEXT keywords as
    sample.get_metadata() returns them) and ``streamed`` (False when the file
    was loaded whole).
    """

    def __init__(self, path, channels, bus=None):
        self.path = Path(path)
        self.channels = list(channels)
        self.n_events = 0
        self.keywords = {}
        self._events = None       # memmap (n_events, n_par) or the loaded raw events
        self._columns = None      # file column of each output channel, -1 if absent
        self._scaling = []        # (output column, timestep, decades, pnr, log0, gain)
        self.streamed = self._open_memmap()
        if not self.streamed:
            self._load_whole(bus)

    def _open_memmap(self) -> bool:
        import flowio
        try:
            fd = flowio.FlowData(str(self.path), only_text=True)
            text = fd.text
            n_par = int(text['par'])
            n_tot = int(text['tot'])
            byte_order = {'1,2,3,4': '<', '4,3,2,1': '>'}.get(text.get('byteord', ''))
            if (text.get('mode', '').lower() != 'l' or text.get('datatype', '').lower() != 'f'
                    or byte_order is None
                    or any(int(text.get(f'p{i}b', 0)) != 32 for i in range(1, n_par + 1))):
                return False
            if fd.version == '2.0':
                data_start, data_stop = int(fd.header['data_start']), int(fd.header['data_stop'])
            else:
                data_start, data_stop = int(text['begindata']), int(text['enddata'])
            if data_start <= 0 or data_stop - data_start + 1 != n_tot * n_par * 4:
                return False

            time_step = None
            if 'timestep' in text and fd.time_index is not None:
                try:
                    time_step = float(text['timestep'])
                except ValueError:
                    if text['timestep'].strip() != '':
                        return False
                    time_step = 1.0
        except Exception as exc:
            logger.debug(f'FcsEventReader: {self.path} will be loaded whole ({exc})')
            return False

        file_column = {label: i for i, label in enumerate(fd.pnn_labels)}
        self._columns = np.array([file_column.get(ch, -1) for ch in self.channels], dtype=np.int64)
        for j, c in enumerate(self._columns):
            if c < 0:
                continue
            meta = fd.channels[int(c) + 1]
            decades, log0 = meta['pne']
            self._scaling.append((j, time_step if c == fd.time_index else None,
                                  decades, meta['pnr'], log0, meta['png']))
        self._events = np.memmap(str(self.path), dtype=np.dtype(f'{byte_order}f4'), mode='r',
                                 offset=data_start, shape=(n_tot, n_par))
        self.n_events = n_tot
        self.keywords = fd.text
        _blank_na_keywords(self.keywords, self.path)
        return True

    def _load_whole(self, bus):
        sample = sample_from_fcs(self.path, bus)
        self._events = sample.get_events(source='raw')
        file_column = {label: i for i, label in enumerate(sample.pnn_labels)}
        self._columns = np.array([file_column.get(ch, -1) for ch in self.channels], dtype=np.int64)
        self.n_events = int(self._events.shape[0])
        self.keywords = sample.get_metadata()

    def read(self, start: int, stop: int) -> np.ndarray:
        """Events start:stop as an (n, len(channels)) float64 array."""
        block = self._events[start:stop]
        n = len(block)
        out = np.empty((n, len(self.channels)), dtype=np.float64)
        present = self._columns >= 0
        all_present = bool(present.all())
        if not all_present:
            out[:, ~present] = 0.0
        cols = self._columns[present]
        dest = np.flatnonzero(present)
        in_order = all_present and np.array_equal(cols, np.arange(block.shape[1]))
        scaled = [sc for sc in self._scaling
                  if sc[1] is not None or sc[2] > 0 or (sc[5] != 1.0 and sc[5] != 0)]
        # in slices of rows that stay in cache: gather, scale, then replace NaN (0) and infinities
        for lo in range(0, n, READ_ROWS):
            hi = min(lo + READ_ROWS, n)
            part = out[lo:hi]
            if in_order:
                part[...] = block[lo:hi]
            else:
                rows = np.asarray(block[lo:hi], dtype=np.float64)
                if all_present:
                    np.take(rows, cols, axis=1, out=part)
                else:
                    part[:, dest] = rows[:, cols]
            for j, time_step, decades, pnr, log0, gain in scaled:
                col = part[:, j]
                if time_step is not None:
                    col = col * time_step
                if decades > 0:
                    col = (10 ** (decades * col / pnr)) * log0
                if gain != 1.0 and gain != 0:
                    col = col / gain
                part[:, j] = col
            if not np.isfinite(part).all():
                np.nan_to_num(part, copy=False, nan=0.0)
        return out

    def close(self):
        """Release the file mapping or the loaded events."""
        self._events = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def subsample_event_rows(n_events: int, subsample: 'int | None') -> 'np.ndarray | None':
    """Sorted random event indices for a subsampled export, or None to keep every event."""
    if subsample is None or subsample >= n_events:
        return None
    return np.sort(np.random.choice(n_events, subsample, replace=False))


def iter_event_blocks(n_events: int, rows: 'np.ndarray | None' = None,
                      chunk_events: int = FCS_CHUNK_EVENTS):
    """
    Yield (start, stop, local_rows) for consecutive blocks of a file's events.
    local_rows indexes the events of *rows* (sorted, as from
    subsample_event_rows) that fall in the block, or is None when every event
    is kept. Blocks without a selected event are skipped.
    """
    for start in range(0, n_events, chunk_events):
        stop = min(start + chunk_events, n_events)
        if rows is None:
            yield start, stop, None
            continue
        lo, hi = np.searchsorted(rows, [start, stop])
        if hi > lo:
            yield start, stop, rows[lo:hi] - start

def define_process_plots(fluorescence_channels_x, fluorescence_channels_y, source_gate):
    process_plots = [{'type': 'hist2d', 'channel_x': x, 'channel_y': y, 'source_gate': source_gate, 'child_gates': []} if x != y
                     else {'type': 'hist1d', 'channel_x': x, 'source_gate': source_gate, 'child_gates': []}
                     for x in fluorescence_channels_x for y in fluorescence_channels_y]
    return process_plots

def all_same(lst):
    if not lst:  # Handle empty list
        return True  # or False, depending on your needs
    return all(x == lst[0] for x in lst)

def empty_queue_nowait(q):
    """Empty queue using get_nowait()"""
    items_removed = 0
    while True:
        try:
            q.get_nowait()
            items_removed += 1
        except Empty:
            break
    return items_removed

def empty_queue_until_stable(q, quiet_rounds=3, settle=0.05, max_rounds=100, log=None):
    total = 0
    quiet = 0
    rounds = 0
    while quiet < quiet_rounds and rounds < max_rounds:
        rounds += 1
        n = empty_queue_nowait(q)
        total += n
        if log:
            log.debug(f"drain round {rounds}: removed {n}, quiet={quiet}")
        if n == 0:
            quiet += 1
            sleep(settle)
        else:
            quiet = 0
    return total

def add_recent_file(path):
    path = str(path)
    recent = q_settings.value("recent_files", [])
    if isinstance(recent, str):
        recent = [recent]
    if path in recent:
        recent.remove(path)
    recent.insert(0, path)
    q_settings.setValue("recent_files", recent)  # store full history

def export_unmixed_sample(
    sample_name: str,
    unmixed_folder: 'Path | str',
    export_event_data: np.ndarray,
    export_pnn: list,
    spillover: np.ndarray,
    raw_keywords: 'dict[str, str]',
    spectral_model: list,
    unmixed_settings: dict,
    raw_settings: dict,
    af_spectra: 'np.ndarray | None',
    unmixing_spectra: 'np.ndarray | None',
    version: str,
    subsample: 'int | None' = None,
    extra_null_channels: 'list | None' = None,
    unmixing_method: str = 'OLS',
    unmixing_weights: 'np.ndarray | None' = None,
    extra_whitelist: 'frozenset | set' = frozenset(),
    af_index_map: 'np.ndarray | None' = None,
    n_af_index: 'int | None' = None,
    extra_keywords: 'dict | None' = None,
) -> None:
    """
    Write an unmixed FCS file with full FCS 3.1 compliant metadata.

    Parameters
    ----------
    sample_name       : base name without extension (used for $FIL and filename).
    unmixed_folder    : destination directory (must exist).
    export_event_data : (n_events, n_channels) float array in output column order.
    export_pnn        : ordered list of output channel names, matching export_event_data columns.
    spillover         : (n_fluor x n_fluor) fine-tuning spillover; written to $SPILLOVER.
    raw_keywords      : TEXT keywords from the source FCS (sample.get_metadata()['text']).
    spectral_model    : controller.experiment.process['spectral_model'].
    unmixed_settings  : controller.experiment.settings['unmixed'].
    raw_settings      : controller.experiment.settings['raw'].
    af_spectra        : stacked AF spectra (n_profiles x n_detectors) or None.
    unmixing_spectra  : fluorophore spectra matrix (n_fluor x n_raw_detectors) or None.
                        Pass controller._build_fluor_spectra() output.
    version           : honeychrome.__version__.
    subsample         : if set, randomly subsample to this many events before writing.
    extra_null_channels: channel names (e.g. 'AF Index') whose values should be zeroed.
    unmixing_method   : written to UNMIXINGMETHOD keyword.
    extra_whitelist   : additional channel names to carry through from the raw file
                        verbatim. Pass imaging_carry_through_set for FACSDiscover.
    af_index_map      : experiment-wide AF Index of each af_spectra row
                        (af_index_lookup); labels the AUTOFLUORESCENCE rows.
    n_af_index        : largest experiment-wide AF Index (the total number of
                        AF spectra in the experiment); sets the AF Index range.
    extra_keywords    : additional TEXT keywords (name -> value), written after
                        the standard ones; a name matching a standard keyword
                        replaces it.
    """
    rows = subsample_event_rows(export_event_data.shape[0], subsample)
    if rows is not None:
        export_event_data = export_event_data[rows]

    export_unmixed_sample_stream(
        sample_name=sample_name,
        unmixed_folder=unmixed_folder,
        chunks=[export_event_data],
        n_events=export_event_data.shape[0],
        export_pnn=export_pnn,
        spillover=spillover,
        raw_keywords=raw_keywords,
        spectral_model=spectral_model,
        unmixed_settings=unmixed_settings,
        raw_settings=raw_settings,
        af_spectra=af_spectra,
        unmixing_spectra=unmixing_spectra,
        version=version,
        extra_null_channels=extra_null_channels,
        unmixing_method=unmixing_method,
        unmixing_weights=unmixing_weights,
        extra_whitelist=extra_whitelist,
        af_index_map=af_index_map,
        n_af_index=n_af_index,
        extra_keywords=extra_keywords,
    )


def export_unmixed_sample_stream(
    sample_name: str,
    unmixed_folder: 'Path | str',
    chunks,
    n_events: int,
    export_pnn: list,
    spillover: np.ndarray,
    raw_keywords: 'dict[str, str]',
    spectral_model: list,
    unmixed_settings: dict,
    raw_settings: dict,
    af_spectra: 'np.ndarray | None',
    unmixing_spectra: 'np.ndarray | None',
    version: str,
    extra_null_channels: 'list | None' = None,
    unmixing_method: str = 'OLS',
    unmixing_weights: 'np.ndarray | None' = None,
    extra_whitelist: 'frozenset | set' = frozenset(),
    af_index_map: 'np.ndarray | None' = None,
    n_af_index: 'int | None' = None,
    extra_keywords: 'dict | None' = None,
) -> None:
    """
    Write an unmixed FCS file from blocks of events, so the whole file is
    never held in memory. Same output as export_unmixed_sample().

    chunks   : iterable of (n_i, len(export_pnn)) float arrays in event order,
               consumed as the file is written (typically a generator that
               reads and unmixes one block at a time).
    n_events : total number of events across chunks; written to $TOT.

    The other parameters are as for export_unmixed_sample().
    """
    null_columns = [export_pnn.index(name) for name in {'event_id'} | set(extra_null_channels or [])
                    if name in export_pnn]

    def zeroed(blocks):
        for block in blocks:
            if null_columns:
                block = block.copy()
                block[:, null_columns] = 0.0
            yield block

    file_name = sample_name + ' (Unmixed).fcs'
    file_path = Path(unmixed_folder) / file_name

    keywords = define_fcs_keywords(
        raw_keywords=raw_keywords,
        pnn=export_pnn,
        event_data=None,
        n_events=n_events,
        spectral_model=spectral_model,
        unmixed_settings=unmixed_settings,
        raw_settings=raw_settings,
        spillover=spillover,
        af_spectra=af_spectra,
        unmixing_spectra=unmixing_spectra,
        file_name=file_name,
        version=version,
        unmixing_method=unmixing_method,
        unmixing_weights=unmixing_weights,
        extra_whitelist=extra_whitelist,
        af_index_map=af_index_map,
        n_af_index=n_af_index,
    )
    if extra_keywords:
        keywords.update({str(k): str(v) for k, v in extra_keywords.items()})

    write_fcs_stream(zeroed(chunks), n_events, len(export_pnn), keywords, file_path)

def define_fcs_keywords(
    raw_keywords: 'dict[str, str]',
    pnn: list,
    event_data: 'np.ndarray | None',
    spectral_model: list,
    unmixed_settings: dict,
    raw_settings: dict,
    spillover: np.ndarray,
    af_spectra: 'np.ndarray | None',
    unmixing_spectra: 'np.ndarray | None',
    file_name: str,
    version: str,
    unmixing_method: str = 'OLS',
    unmixing_weights: 'np.ndarray | None' = None,
    extra_whitelist: 'frozenset | set' = frozenset(),
    af_index_map: 'np.ndarray | None' = None,
    n_af_index: 'int | None' = None,
    n_events: 'int | None' = None,
) -> dict:
    """
    Build a complete FCS 3.1 TEXT keyword dict for an unmixed export file.
    Mirrors AutoSpectral define.keywords().

    Parameters
    ----------
    raw_keywords      : dict returned by sample.get_metadata()['text'] on the raw FCS.
    pnn               : ordered list of output channel names (the export column order).
    event_data        : (n_events, n_channels) array — used only for $TOT; may be
                        None when n_events is given.
    spectral_model    : controller.experiment.process['spectral_model'] list of dicts.
    unmixed_settings  : controller.experiment.settings['unmixed'].
    raw_settings      : controller.experiment.settings['raw'].
    spillover         : (n_fluor x n_fluor) fine-tuning spillover matrix.
    af_spectra        : (n_profiles x n_detectors) AF spectra, or None.
    unmixing_spectra  : (n_fluor x n_detectors) fluorophore spectra used for unmixing,
                        or None. Pass controller._build_fluor_spectra() output.
    file_name         : output filename string (written to $FIL).
    version           : honeychrome.__version__ string.
    unmixing_method   : written to custom keyword UNMIXINGMETHOD.
    extra_whitelist   : additional channel names to carry through from the raw file
                        verbatim (same treatment as scatter/time). Used for FACSDiscover
                        imaging channels: pass imaging_carry_through_set from the caller.
    af_index_map      : experiment-wide AF Index of each af_spectra row, or None
                        to number the rows 1..n in stored order.
    n_af_index        : largest AF Index value the AF Index channel can hold;
                        defaults to the number of af_spectra rows.
    n_events          : event count for $TOT, in place of event_data.shape[0].
    """
    import re
    from datetime import datetime, timezone

    # ---- 1. Carry-through non-parameter keywords from raw file ----
    # FlowIO splits a '|'-delimited TEXT segment correctly but leaves escaped
    # delimiters doubled inside values. Restore them to a single '|' so values
    # are literal; write_fcs escapes them again on output.
    raw_keywords = {k: str(v).replace('||', '|') for k, v in raw_keywords.items()}

    # Carry over only keywords that stay true for the new file: standard FCS 3.1
    # keywords describing the acquisition and the sample, plus vendor
    # sample-identifier keywords used for grouping in analysis software.
    # Everything else describes the original file (byte offsets into it, raw
    # channel settings, raw spillover, vendor unmixing setup), and vendor
    # software can refuse to open a file whose own keywords contradict it.
    # FlowIO returns names lowercased and without '$', so standard keywords
    # are matched on the bare name and written back as '$NAME'.
    carry_standard = {
        'ABRT', 'BTIM', 'CELLS', 'COM', 'CYT', 'CYTSN', 'DATE', 'ETIM', 'EXP',
        'INST', 'LOST', 'OP', 'PLATEID', 'PLATENAME', 'PROJ', 'SMNO', 'SRC', 'SYS',
        'TIMESTEP', 'TR', 'VOL', 'WELLID',
    }
    carry_vendor = {'TUBE NAME', 'TUBENAME', 'EXPERIMENT NAME', 'GROUPNAME'}
    non_param_keys = {}
    for k, v in raw_keywords.items():
        name = k.lstrip('$').upper()
        if name in carry_standard:
            non_param_keys['$' + name] = v
        elif name in carry_vendor:
            non_param_keys[name] = v

    # ---- 2. Whitelist for raw param carry-through ----
    sc_ids = set(raw_settings.get('scatter_channel_ids', []))
    time_id = raw_settings.get('time_channel_id')
    raw_pnn = raw_settings.get('event_channels_pnn', [])

    whitelist = set()
    if time_id is not None and time_id < len(raw_pnn):
        whitelist.add(raw_pnn[time_id])
    for i in sc_ids:
        if i < len(raw_pnn):
            whitelist.add(raw_pnn[i])
    whitelist |= set(extra_whitelist)   # imaging channels (or empty on non-FACSDiscover)

    raw_param_lookup = _build_raw_param_lookup(raw_keywords, whitelist)

    # ---- 3. Antigen lookup from spectral model ----
    label_to_antigen = {
        c['label']: (c.get('antigen') or '')
        for c in (spectral_model or [])
    }

    # ---- 4. Channel-type index sets for the *output* pnn ----
    fl_ids_out = set(unmixed_settings.get('fluorescence_channel_ids', []))
    magnitude_ceiling = unmixed_settings.get('magnitude_ceiling', 262144)

    BIT_DEPTH = '32'
    param_keywords = {}

    for i, ch in enumerate(pnn, start=1):
        prefix = f'$P{i}'
        # PnDISPLAY and PnTYPE are not FCS 3.1 keywords, so they are written as
        # custom keywords without '$' (Cytek instruments write PnDISPLAY this way).
        custom_prefix = f'P{i}'
        ch_safe = ch.replace(',', '_')   # FCS 3.1 §3.2.23

        if ch == 'AF Abundance':
            param_keywords.update({
                f'{prefix}N': 'AF Abundance',
                f'{prefix}S': 'Autofluorescence Abundance',
                f'{prefix}B': BIT_DEPTH,
                f'{prefix}E': '0,0',
                f'{prefix}R': str(magnitude_ceiling),
                f'{prefix}G': '1',
                f'{custom_prefix}DISPLAY': 'LOG',
            })

        elif ch == 'AF Index':
            if n_af_index:
                n_index = int(n_af_index)
            else:
                n_index = af_spectra.shape[0] if af_spectra is not None else 1
            param_keywords.update({
                f'{prefix}N': 'AF Index',
                f'{prefix}S': 'Autofluorescence Index',
                f'{prefix}B': BIT_DEPTH,
                f'{prefix}E': '0,0',
                f'{prefix}R': str(n_index + 1),  # indices run 1..n_index
                f'{prefix}G': '1',
                f'{custom_prefix}DISPLAY': 'LIN',
            })

        elif ch in raw_param_lookup:
            # Scatter / Time: carry selected fields from raw file
            old = raw_param_lookup[ch]
            for field in ('N', 'S', 'B', 'E', 'R', 'G', 'V', 'DISPLAY', 'TYPE'):
                old_key = next(
                    (k for k in old if re.sub(r'^\$?P\d+', '', k, flags=re.IGNORECASE).upper() == field),
                    None
                )
                if old_key:
                    out_prefix = custom_prefix if field in ('DISPLAY', 'TYPE') else prefix
                    param_keywords[f'{out_prefix}{field}'] = old[old_key]
            # Guarantee mandatory fields
            param_keywords.setdefault(f'{prefix}N', ch_safe)
            param_keywords.setdefault(f'{prefix}E', '0,0')
            param_keywords.setdefault(f'{prefix}R', str(magnitude_ceiling))
            param_keywords.setdefault(f'{custom_prefix}DISPLAY', 'LIN')
            param_keywords.setdefault(f'{prefix}B', BIT_DEPTH)

        else:
            # Unmixed fluorophore (or imaging channel not in raw_param_lookup)
            antigen = label_to_antigen.get(ch) or label_to_antigen.get(ch.removesuffix('-A'), '')
            is_fl = (i - 1) in fl_ids_out
            param_keywords.update({
                f'{prefix}N': ch_safe,
                f'{prefix}S': antigen if antigen else ch_safe,
                f'{prefix}B': BIT_DEPTH,
                f'{prefix}E': '0,0',
                f'{prefix}R': str(magnitude_ceiling),
                f'{prefix}G': '1',
                f'{custom_prefix}DISPLAY': 'LOG' if is_fl else 'LIN',
            })

    # ---- 5. Spillover keyword ----
    fl_pnn_out = [pnn[i] for i in sorted(fl_ids_out) if i < len(pnn)]
    spillover_str = _format_spillover(fl_pnn_out, spillover)

    # ---- 6. Spectra matrix keywords ----
    def _fmt_matrix(m, row_names, col_names):
        vals = ','.join(f'{v:.8g}' for v in m.flatten())
        return f'{m.shape[0]},{m.shape[1]},{",".join(row_names)},{",".join(col_names)},{vals}'

    spectra_kw = {}
    # Use the channels actually in the unmixing matrix, not the raw unfiltered
    # list — keeps SPECTRA/AUTOFLUORESCENCE/WEIGHTS shape checks correct
    # regardless of fluorescence_channel_filter.
    det_names = unmixed_settings.get('fluorescence_channels') or [
        raw_pnn[i] for i in raw_settings.get('fluorescence_channel_ids', [])
    ]

    if unmixing_spectra is not None and unmixing_spectra.ndim == 2:
        fluor_names_short = [pnn[i].removesuffix('-A') for i in sorted(fl_ids_out) if i < len(pnn)]
        if unmixing_spectra.shape == (len(fluor_names_short), len(det_names)):
            spectra_kw['SPECTRA'] = _fmt_matrix(unmixing_spectra, fluor_names_short, det_names)
            spectra_kw['FLUOROCHROMES'] = ','.join(fluor_names_short)

    if af_spectra is not None and af_spectra.ndim == 2:
        # Rows are named by the value the AF Index channel holds for them,
        # and written in AF Index order.
        if af_index_map is not None and len(af_index_map) == af_spectra.shape[0]:
            af_row_index = np.asarray(af_index_map, dtype=np.int64)
        else:
            af_row_index = np.arange(1, af_spectra.shape[0] + 1)
        row_order = np.argsort(af_row_index, kind='stable')
        af_row_names = [f'AF{int(i)}' for i in af_row_index[row_order]]
        if af_spectra.shape[1] == len(det_names):
            spectra_kw['AUTOFLUORESCENCE'] = _fmt_matrix(af_spectra[row_order], af_row_names, det_names)

    if unmixing_weights is not None and unmixing_weights.ndim == 1:
        if len(unmixing_weights) == len(det_names):
            vals = ','.join(f'{v:.8g}' for v in unmixing_weights)
            spectra_kw['WEIGHTS'] = f'{len(det_names)},{",".join(det_names)},{vals}'

    # ---- 7. Provenance keywords ----
    # English month abbreviations whatever the locale (FCS 3.1: dd-mmm-yyyy hh:mm:ss)
    now = datetime.now(timezone.utc)
    month = ('JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN',
             'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC')[now.month - 1]
    now_str = f'{now.day:02d}-{month}-{now.year:04d} {now:%H:%M:%S}'
    provenance = {
        '$FIL':           file_name,
        '$PAR':           str(len(pnn)),
        '$TOT':           str(n_events if n_events is not None else event_data.shape[0]),
        '$DATATYPE':      'F',
        '$BYTEORD':       '1,2,3,4',
        '$MODE':          'L',
        '$NEXTDATA':      '0',
        '$BEGINANALYSIS': '0',
        '$ENDANALYSIS':   '0',
        '$BEGINSTEXT':    '0',
        '$ENDSTEXT':      '0',
        '$ORIGINALITY':   'DataModified',
        '$LAST_MODIFIED': now_str,
        '$LAST_MODIFIER': f'Honeychrome_{version}',
        'HONEYCHROME':    version,
        'UNMIXINGMETHOD': unmixing_method,
    }
    if spillover_str:
        provenance['$SPILLOVER'] = spillover_str

    # ---- 8. Merge: raw non-param ← param ← provenance ← spectra ----
    keywords = {**non_param_keys, **param_keywords, **provenance, **spectra_kw}
    return keywords


def _build_raw_param_lookup(raw_keywords: dict, whitelist: set[str]) -> dict:
    """
    Extract per-parameter keywords from raw FCS TEXT for whitelisted channels.
    Returns {channel_name: {original_keyword: value, ...}}.
    """
    import re
    pN_keys = [k for k in raw_keywords if re.match(r'^\$?P\d+N$', k, re.IGNORECASE)]
    lookup = {}
    for key in pN_keys:
        ch_name = raw_keywords[key]
        if ch_name not in whitelist:
            continue
        idx = re.sub(r'^\$?P(\d+)N$', r'\1', key, flags=re.IGNORECASE)
        matches = {k: raw_keywords[k]
                   for k in raw_keywords
                   if re.match(rf'^\$?P{idx}[A-Z]+$', k, re.IGNORECASE)}
        lookup[ch_name] = matches
    return lookup


def _format_spillover(fl_pnn: list[str], spillover: np.ndarray) -> str:
    """
    Serialise the fine-tuning spillover matrix as an FCS 3.1 $SPILLOVER string.
    fl_pnn: ordered list of fluorophore $PnN names (must match spillover shape).
    spillover: square (n_fluor x n_fluor) matrix.
    Written row-major, untransposed: spillover[i][j] (row i spills into column j)
    matches FlowJo's own row/column convention directly now that Changes 1 and 2
    apply the same convention internally without an extra transpose.
    """
    n = len(fl_pnn)
    if spillover is None or spillover.shape != (n, n):
        return ''
    vals = ','.join(f'{v:.8g}' for v in spillover.flatten())
    names = ','.join(fl_pnn)
    return f'{n},{names},{vals}'

def write_fcs(
    event_data: np.ndarray,  # (n_events, n_channels), float32 written row-major
    keywords: dict[str, str],
    file_path: Path | str,
    chunk_rows: int = 131_072,
) -> None:
    """
    Write a minimal FCS 3.1 file (HEADER + TEXT + DATA).
    Data written as little-endian float32, row-major (one event per row).
    Mirrors writeFCS.R from AutoSpectral.
    """
    n_events = event_data.shape[0]
    blocks = (event_data[start:start + chunk_rows] for start in range(0, n_events, chunk_rows))
    write_fcs_stream(blocks, n_events, event_data.shape[1], keywords, file_path, write_rows=chunk_rows)


def write_fcs_stream(
    chunks,
    n_events: int,
    n_channels: int,
    keywords: dict[str, str],
    file_path: Path | str,
    write_rows: int = 131_072,
) -> None:
    """
    Write a minimal FCS 3.1 file from blocks of events, as write_fcs() does
    for a whole array. The event count must be known before the first block,
    because $TOT and the DATA offsets precede the data.

    chunks     : iterable of (n_i, n_channels) arrays in event order; each is
                 written as little-endian float32, row-major.
    n_events   : total number of events across chunks.
    n_channels : number of channels ($PAR).

    The file is written next to file_path with a '.part' suffix and renamed
    once complete, so an interrupted export leaves no truncated FCS file.
    """
    file_path = Path(file_path)
    head = _fcs_header_and_text(keywords, n_events, n_channels, file_path)
    part_path = file_path.with_name(file_path.name + '.part')
    written = 0
    try:
        with open(part_path, 'wb') as fh:
            fh.write(head)
            for chunk in chunks:
                if chunk.ndim != 2 or chunk.shape[1] != n_channels:
                    raise ValueError(f'write_fcs_stream: block of shape {chunk.shape} '
                                     f'does not have {n_channels} channels')
                for start in range(0, chunk.shape[0], write_rows):
                    fh.write(chunk[start:start + write_rows].astype('<f4').tobytes())  # little-endian float32
                written += chunk.shape[0]
            if written != n_events:
                raise ValueError(f'write_fcs_stream: {written} events written, {n_events} declared '
                                 f'for {file_path}')
            fh.write(b'00000000')  # CRC placeholder
        os.replace(part_path, file_path)
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise


def _fcs_header_and_text(keywords: dict[str, str], n_events: int, n_channels: int,
                         file_path: Path) -> bytes:
    """HEADER and TEXT segments of an FCS 3.1 file whose float32 DATA segment
    holds n_events x n_channels values and follows the TEXT directly."""
    # Mandatory field overrides (ensure consistency). Keywords with a blank
    # name or value are dropped: FCS 3.1 forbids empty values, and '||' would
    # read as an escaped delimiter, shifting every following key/value pair.
    kw = {str(k): str(v) for k, v in keywords.items()
          if str(k).strip() and str(v).strip()}
    kw['$TOT']           = str(n_events)
    kw['$PAR']           = str(n_channels)
    kw['$DATATYPE']      = 'F'
    kw['$BYTEORD']       = '1,2,3,4'
    kw['$NEXTDATA']      = '0'
    kw['$MODE']          = 'L'
    kw['$BEGINDATA']     = '0'   # placeholder; updated below
    kw['$ENDDATA']       = '0'
    kw['$BEGINSTEXT']    = '0'
    kw['$ENDSTEXT']      = '0'
    kw['$BEGINANALYSIS'] = '0'
    kw['$ENDANALYSIS']   = '0'

    # The DATA segment is always 32-bit float, so every parameter is 32 bits
    # wide and, for float data, linear: $PnE must be 0,0 (FCS 3.1).
    for i in range(1, n_channels + 1):
        kw[f'$P{i}B'] = '32'
        kw[f'$P{i}E'] = '0,0'

    # Use a delimiter that occurs in no keyword name or value, so nothing needs
    # escaping: readers disagree on doubled delimiters (flowCore reads them as
    # empty values by default). If every candidate occurs, values are escaped
    # by doubling in _build_text.
    all_text = ''.join(kw) + ''.join(kw.values())
    DELIM = next((c for c in ('|', '\f', '~', '^', '!') if c not in all_text), '|')

    TEXT_START = 58  # HEADER is always 58 bytes

    def _build_text(kw_dict):
        # A delimiter inside a value is escaped by doubling it (FCS 3.1 3.2.4).
        return DELIM + ''.join(
            f'{k.replace(DELIM, DELIM * 2)}{DELIM}{v.replace(DELIM, DELIM * 2)}{DELIM}'
            for k, v in kw_dict.items()
        )

    text = _build_text(kw)
    text_bytes = text.encode('utf-8')
    TEXT_END = TEXT_START + len(text_bytes) - 1
    data_bytes = n_events * n_channels * 4  # float32

    # Iterative layout: grow TEXT_END until $BEGINDATA/$ENDDATA digit-lengths stabilise.
    # Seed with the actual encoded lengths of the placeholder values already in kw.
    kw_len_old = len(kw['$BEGINDATA']) + len(kw['$ENDDATA'])
    while True:
        DATA_START = TEXT_END + 1
        DATA_END   = DATA_START + data_bytes - 1
        kw_len_new = len(str(DATA_START)) + len(str(DATA_END))
        if kw_len_new > kw_len_old:
            TEXT_END  += kw_len_new - kw_len_old
            kw_len_old = kw_len_new
        else:
            break

    # Patch offsets and iterate until the encoded text length stops changing.
    # Each rebuild may change $BEGINDATA/$ENDDATA digit counts, which shifts
    # DATA_START and therefore DATA_END, which may change digit counts again.
    for _ in range(8):  # converges in ≤3 iterations in practice
        kw['$BEGINDATA'] = str(DATA_START)
        kw['$ENDDATA']   = str(DATA_END)
        text = _build_text(kw)
        text_bytes = text.encode('utf-8')
        new_TEXT_END = TEXT_START + len(text_bytes) - 1
        new_DATA_START = new_TEXT_END + 1
        new_DATA_END   = new_DATA_START + data_bytes - 1
        if new_DATA_START == DATA_START and new_DATA_END == DATA_END:
            TEXT_END = new_TEXT_END
            break
        TEXT_END = new_TEXT_END
        DATA_START = new_DATA_START
        DATA_END   = new_DATA_END
    else:
        raise RuntimeError(f'write_fcs: offset layout did not converge for {file_path}')

    # Header offsets are 8 characters each. When any part of a segment lies
    # beyond byte 99,999,999, both its offsets are written as 0 and readers use
    # the TEXT keywords instead (FCS 3.1 section 3.1).
    def _pair(start, end):
        return f'{start:>8d}{end:>8d}' if end < 100_000_000 else '       0       0'
    header = (
        f'{"FCS3.1":<10}'
        + _pair(TEXT_START, TEXT_END)
        + _pair(DATA_START, DATA_END)
        + '       0       0'   # no ANALYSIS segment
    )
    return header.encode('ascii') + text_bytes


# All subfolders recursively
def get_all_subfolders_recursive(path, experiment_dir):
    """Get all subfolders recursively using pathlib"""
    p = Path(path)
    return [p.relative_to(experiment_dir)] + [folder.relative_to(experiment_dir) for folder in p.rglob('*') if folder.is_dir()]

def timer(func):
    """Decorator to report execution time of a function."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = perf_counter()
        result = func(*args, **kwargs)
        end_time = perf_counter()
        execution_time = end_time - start_time
        logging.info(f"Function '{func.__name__}' executed in {execution_time:0.6f} seconds")
        return result
    return wrapper

def af_channel_transform(label, magnitude_ceiling, n_af_spectra=None):
    """Default transform for an AF channel.

    AF Abundance: logicle with the fluorescence channels' parameters.
    AF Index: linear from 0 to the number of AF spectra (n_af_spectra, or
    default_af_index_range when unknown), so each library variant has its
    own position on the axis.
    """
    if label == af_index_channel:
        n = int(n_af_spectra) if n_af_spectra else default_af_index_range
        return {'scale_t': max(n, 1), 'linear_a': 0, 'logicle_w': logicle_w, 'logicle_m': logicle_m,
                'logicle_a': logicle_a, 'log_m': log_m, 'id': 0, 'limits': [0, 1]}
    return {'scale_t': magnitude_ceiling, 'linear_a': linear_a, 'logicle_w': logicle_w,
            'logicle_m': logicle_m, 'logicle_a': logicle_a, 'log_m': log_m, 'id': 1,
            'limits': [0, 1]}


def ensure_af_channels(unmixed_settings, transforms=None, n_af_spectra=None):
    """Add the AF channels to an unmixed channel list that lacks them.

    Appends AF Abundance and AF Index to ``event_channels_pnn`` (after every
    existing channel, so no existing channel index changes), records their
    positions in ``af_channel_ids``, and adds default transforms for them to
    *transforms* when given. Idempotent. Returns True when anything changed.
    """
    pnn = unmixed_settings.get('event_channels_pnn')
    if not pnn:
        return False
    changed = False
    for label in af_channels:
        if label not in pnn:
            pnn.append(label)
            changed = True
    ids = [pnn.index(label) for label in af_channels]
    if unmixed_settings.get('af_channel_ids') != ids:
        unmixed_settings['af_channel_ids'] = ids
        changed = True
    if transforms is not None:
        for label in af_channels:
            if label not in transforms:
                transforms[label] = af_channel_transform(
                    label, unmixed_settings.get('magnitude_ceiling'), n_af_spectra)
                changed = True
    return changed


def sync_af_index_transform(transforms, n_af_spectra=None):
    """Size the stored AF Index axis to the experiment-wide AF Index range.

    Sets the AF Index transform's scale_t to n_af_spectra (the total number
    of AF spectra across the experiment's profiles), or to
    default_af_index_range when there are none. Other settings of the
    transform are kept. Returns True when anything changed.
    """
    if not transforms or af_index_channel not in transforms:
        return False
    n = max(int(n_af_spectra), 1) if n_af_spectra else default_af_index_range
    entry = transforms[af_index_channel]
    if entry.get('scale_t') == n:
        return False
    entry['scale_t'] = n
    return True


def assign_default_transforms(settings, channels=None, n_af_spectra=None):
    if channels is None:
        channels = settings['event_channels_pnn']
    transforms = {}

    ceiling = settings['magnitude_ceiling']
    transforms['ribbon'] = {'scale_t': ceiling, 'linear_a': linear_a, 'logicle_w': logicle_w, 'logicle_m': logicle_m,
                            'logicle_a': logicle_a, 'log_m': log_m, 'id': 1, 'limits': [0, 1]}

    for label in channels:
        if label in af_channels:
            transforms[label] = af_channel_transform(label, settings['magnitude_ceiling'], n_af_spectra)
            continue
        index = settings['event_channels_pnn'].index(label)
        channel_pnr = settings.get('channel_pnr')
        if index in settings['scatter_channel_ids']:
            if label[-2:] == '-W' or label in settings['width_channels']:
                ceiling = settings['width_ceiling']
            elif channel_pnr:
                ceiling = float(channel_pnr[index])
            else:
                ceiling = settings['magnitude_ceiling']
        elif index in settings['fluorescence_channel_ids']:
            ceiling = settings['magnitude_ceiling']
        else:
            ceiling = settings['default_ceiling']
            if label[-2:] == '-W' or label in settings['width_channels']:
                ceiling = settings['width_ceiling']

        if index in settings['scatter_channel_ids']:
            id = 0  # linear
            display_ceiling_overrides = settings.get('scatter_display_ceiling', {})
            if label in display_ceiling_overrides and ceiling > 0:
                # Clamp the initial viewport to the override value in display space,
                # leaving scale_t (and therefore the transform) covering the full PNR.
                # The user can still zoom out beyond this limit.
                display_limit = min(display_ceiling_overrides[label] / ceiling, 1.0)
            else:
                display_limit = 1.0
            limits = [0, display_limit]
        elif index in settings['fluorescence_channel_ids']:
            id = 1  # logicle
            limits = [0, 1]
        else:
            id = 'default'
            limits = [0, 100]

        transforms[label] = {'scale_t': ceiling, 'linear_a': linear_a, 'logicle_w': logicle_w, 'logicle_m': logicle_m,
                             'logicle_a': logicle_a, 'log_m': log_m, 'id': id, 'limits': limits}

    return transforms


def update_transforms(transforms, transformations):
    for label in transformations:
        if label not in transforms:
            logger.warning(f'update_transforms: no stored transform for "{label}" - not saved')
            continue

        transformation = transformations[label]
        linear_a = transformation.linear_a
        logicle_w = transformation.logicle_w
        logicle_m = transformation.logicle_m
        logicle_a = transformation.logicle_a
        scale_t = transformation.scale_t
        log_m = transformation.log_m
        id = transformation.id
        limits = transformation.limits
        if scale_t is not None:
            transforms[label]['scale_t'] = scale_t
        if linear_a is not None:
            transforms[label]['linear_a'] = linear_a
        if logicle_w is not None:
            transforms[label]['logicle_w'] = logicle_w
        if logicle_m is not None:
            transforms[label]['logicle_m'] = logicle_m
        if logicle_a is not None:
            transforms[label]['logicle_a'] = logicle_a
        if log_m is not None:
            transforms[label]['log_m'] = log_m
        if id is not None:
            transforms[label]['id'] = id
        if limits is not None:
            transforms[label]['limits'] = limits


def generate_transformations(transforms):
    transformations = {}
    for label in transforms:
        transform = transforms[label]
        transformations[label] = Transform(scale_t=transform['scale_t'], linear_a=transform['linear_a'],
                                           logicle_w=transform['logicle_w'], logicle_m=transform['logicle_m'],
                                           logicle_a=transform['logicle_a'], log_m=transform['log_m'])
        transformations[label].set_transform(id=transform['id'], limits=transform['limits'])

    return transformations


def build_transfer_matrix(raw_settings, unmixed_settings, unmixing_matrix, fl_ids_raw, spillover=None, pnn_raw=None):
    '''
    Transfer matrix T, with unmixed event data = raw event data @ T.

    fl_ids_raw: raw fluorescence channels to unmix, as indices into raw_settings['event_channels_pnn']
    spillover: fine-tuning applied after unmixing; None leaves it out (the exporter writes it to $SPILLOVER)
    pnn_raw: the raw columns T applies to; defaults to the whitelisted channels, the columns of the
        controller's raw_event_data

    Scatter, Time and event_id are copied from raw. Without a raw Time channel, or with event_id not
    among pnn_raw, that unmixed column stays zero.
    '''
    full_pnn_raw = raw_settings['event_channels_pnn']
    if pnn_raw is None:
        pnn_raw = raw_settings.get('whitelisted_pnn') or full_pnn_raw

    # stored raw channel indices reference full_pnn_raw; map them to their position in pnn_raw
    def _remap(ids):
        return np.array([pnn_raw.index(full_pnn_raw[i]) for i in ids], dtype=int)

    fluorescence_block = np.array(unmixing_matrix)
    if spillover is not None:
        from honeychrome.controller_components.unmix_method import compensation_matrix
        fluorescence_block = compensation_matrix(spillover) @ fluorescence_block

    fl_ids_unmixed = np.array(unmixed_settings['fluorescence_channel_ids'], dtype=int)
    sc_ids_unmixed = np.array(unmixed_settings['scatter_channel_ids'], dtype=int)
    transfer_matrix = np.zeros((len(unmixed_settings['event_channels_pnn']), len(pnn_raw)))
    transfer_matrix[np.ix_(fl_ids_unmixed, _remap(fl_ids_raw))] = fluorescence_block
    transfer_matrix[np.ix_(sc_ids_unmixed, _remap(raw_settings['scatter_channel_ids']))] = np.eye(
        unmixed_settings['n_scatter_channels'])

    if raw_settings['time_channel_id'] is not None:
        transfer_matrix[unmixed_settings['time_channel_id'], _remap([raw_settings['time_channel_id']])[0]] = 1

    event_id = raw_settings['event_id_channel_id']
    if event_id is not None and full_pnn_raw[event_id] in pnn_raw:
        transfer_matrix[unmixed_settings['event_id_channel_id'], _remap([event_id])[0]] = 1

    # note transfer_matrix is transposed - multiply raw event data @ transfer_matrix to get unmixed event data in same form as raw
    return transfer_matrix.T


def apply_transfer_matrix(transfer_matrix, raw_event_data):
    '''
    called when:
        sample loaded
        fine-tuning matrix changes
        live data updated
        calculate stats
        export unmixed FCS
    '''
    return raw_event_data @ transfer_matrix


def define_quad_gates(x, y, channel_x, channel_y, transformations):
    # QuadrantDivider instances are similar to a Dimension, they take compensation_ref and tranformation_ref
    transformation_ref_x = channel_x if transformations[channel_x].xform else None
    transformation_ref_y = channel_y if transformations[channel_y].xform else None
    quad_div_x = QuadrantDivider('xdiv', channel_x, compensation_ref='uncompensated', transformation_ref=transformation_ref_x, values=[x])
    quad_div_y = QuadrantDivider('ydiv', channel_y, compensation_ref='uncompensated', transformation_ref=transformation_ref_y, values=[y])

    quad_divs = [quad_div_x, quad_div_y]

    # the 2 dividers above will be used to divide the space into 4 quadrants
    quad_pp = gates.Quadrant(quadrant_id=f'{channel_x}+ {channel_y}+', divider_refs=['xdiv', 'ydiv'],
        divider_ranges=[(x, None), (y, None)])
    quad_pn = gates.Quadrant(quadrant_id=f'{channel_x}+ {channel_y}-', divider_refs=['xdiv', 'ydiv'],
        divider_ranges=[(x, None), (None, y)])
    quad_np = gates.Quadrant(quadrant_id=f'{channel_x}- {channel_y}+', divider_refs=['xdiv', 'ydiv'],
        divider_ranges=[(None, x), (y, None)])
    quad_nn = gates.Quadrant(quadrant_id=f'{channel_x}- {channel_y}-', divider_refs=['xdiv', 'ydiv'],
        divider_ranges=[(None, x), (None, y)])
    quadrants = [quad_pp, quad_pn, quad_np, quad_nn]

    return quad_divs, quadrants

def define_range_gate(x1, x2, channel_x, transformations):
    transformation_ref = channel_x if transformations[channel_x].xform else None
    dim_x = Dimension(channel_x, compensation_ref='uncompensated', transformation_ref=transformation_ref, range_min=x1,
                         range_max=x2)
    return dim_x

def define_polygon_gate(points, channel_x, channel_y, transformations):
    # print(points)
    transformation_ref_x = channel_x if transformations[channel_x].xform else None
    transformation_ref_y = channel_y if transformations[channel_y].xform else None
    dim_x = Dimension(channel_x, compensation_ref='uncompensated', transformation_ref=transformation_ref_x, range_min=0, range_max=1)
    dim_y = Dimension(channel_y, compensation_ref='uncompensated', transformation_ref=transformation_ref_y, range_min=0, range_max=1)
    return points, dim_x, dim_y

def define_rectangle_gate(pos, size, channel_x, channel_y, transformations):
    x0, y0 = pos
    Dx, Dy = size
    # x0, y0 = np.array(pos)
    # Dx, Dy = np.array(size) / 2

    transformation_ref_x = channel_x if transformations[channel_x].xform else None
    transformation_ref_y = channel_y if transformations[channel_y].xform else None
    dim_x = Dimension(channel_x, compensation_ref='uncompensated', transformation_ref=transformation_ref_x, range_min=x0,
                         range_max=x0 + Dx)
    dim_y = Dimension(channel_y, compensation_ref='uncompensated', transformation_ref=transformation_ref_y, range_min=y0,
                         range_max=y0 + Dy)

    return dim_x, dim_y

def define_ellipse_gate(pos, size, angle, channel_x, channel_y, transformations):
    theta = np.deg2rad(angle)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    coordinates = np.array(pos) + 0.5 * R @ np.array(size)

    w, h = np.array(size)

    # Covariance matrix
    D = np.diag([w, h])
    covariance_matrix = R @ D @ R.T
    distance_square = w * h

    transformation_ref_x = channel_x if transformations[channel_x].xform else None
    transformation_ref_y = channel_y if transformations[channel_y].xform else None

    dim_x = Dimension(channel_x, compensation_ref='uncompensated', transformation_ref=transformation_ref_x, range_min=0,
                         range_max=1)
    dim_y = Dimension(channel_y, compensation_ref='uncompensated', transformation_ref=transformation_ref_y, range_min=0,
                         range_max=1)

    # print(pos, size, angle)
    # print(coordinates)
    # print(w, h)
    # print(covariance_matrix)
    # print(distance_square)
    # print(transformations[channel_x].limits)
    # print(transformations[channel_y].limits)

    return dim_x, dim_y, coordinates, covariance_matrix, distance_square


def _exact_window(gate):
    """(low, high, excluded ranges) of a range gate that lists the stretches it
    leaves out (``excluded_ranges``); None for any other gate."""
    excluded = getattr(gate, 'excluded_ranges', None)
    if excluded is None or gate.gate_type != 'RectangleGate' or len(gate.dimensions) != 1:
        return None
    dimension = gate.dimensions[0]
    return dimension.min, dimension.max, tuple(excluded)


def _in_window(values: np.ndarray, window: tuple) -> np.ndarray:
    """Which *values* lie in low <= value < high and outside every excluded
    start <= value < end. A limit of None is open."""
    low, high, excluded = window
    inside = np.ones(len(values), dtype=np.bool_)
    if low is not None:
        inside &= values >= low
    if high is not None:
        inside &= values < high
    for start, end in excluded:
        inside &= ~((values >= start) & (values < end))
    return inside


def gate_lookup_tables(gate, gate_name: str, transformations: dict) -> dict:
    """
    Rasterise one gate's boundary onto the bin grid of its channels'
    transforms: ``{name: bool array}``, one entry for an ordinary gate and
    one per quadrant for a quadrant gate. Each array is the gate membership
    of the bin centres of ``transform.scale`` (row-major over x then y for
    two channels), which ``apply_gates_in_place`` indexes with each event's
    bin. The table depends only on the gate geometry and the transforms, not
    on any events, so it can be applied to any data in the same channels.

    ``gate`` is the effective gate to rasterise (a sample's custom gate or
    the template); ``transformations`` maps channel names to Honeychrome
    ``Transform`` objects.

    A gate on one channel also has the entry ``(name, 'window')``: None, or
    for a gate that lists the stretches it leaves out its exact limits, which
    ``apply_gates_in_place`` then uses instead of the table. The bins of a
    short acquisition's Time axis are about a second wide, coarser than the
    stretches time QC leaves out.
    """
    import honeychrome.settings as hc_settings

    channels = gate.get_dimension_ids()
    temp_gating_strategy = GatingStrategy()

    if gate.gate_type == 'QuadrantGate':
        xchan = gate.dimensions[0].dimension_ref
        ychan = gate.dimensions[1].dimension_ref
        channels = [xchan, ychan]
        transform_x = transformations[xchan]
        transform_y = transformations[ychan]
        unit_2d = np.ones((hc_settings.hist_bins_retrieved + 1, hc_settings.hist_bins_retrieved + 1), dtype=np.bool_)
        mask_ones_2d = np.nonzero(unit_2d)
        mask_coords = np.column_stack((transform_x.scale[mask_ones_2d[0] + 1], transform_y.scale[mask_ones_2d[1] + 1]))
        temp_gating_strategy.add_gate(gate, gate_path=('root',))
        temp_gating_strategy.transformations[xchan] = transform_x.xform
        temp_gating_strategy.transformations[ychan] = transform_y.xform
        for divider in gate.dimensions:
            # stale transformation_ref values point at the divider's own channel transform
            if divider.transformation_ref and divider.transformation_ref not in (xchan, ychan):
                temp_gating_strategy.transformations[divider.transformation_ref] = \
                    transformations[divider.dimension_ref].xform
    else:
        if len(channels) == 1:
            transform_x = transformations[channels[0]]
            unit_1d = np.ones(transform_x.scale_bins + 1, dtype=np.bool_)
            mask_coords = transform_x.scale[np.nonzero(unit_1d)[0] + 1]
        else:
            transform_x = transformations[channels[0]]
            transform_y = transformations[channels[1]]
            unit_2d = np.ones((transform_x.scale_bins + 1, transform_y.scale_bins + 1), dtype=np.bool_)
            mask_ones_2d = np.nonzero(unit_2d)
            mask_coords = np.column_stack((transform_x.scale[mask_ones_2d[0] + 1],
                                           transform_y.scale[mask_ones_2d[1] + 1]))
        temp_gating_strategy.add_gate(gate, gate_path=('root',))
        for channel in gate.dimensions:
            xform = transformations[channel.id].xform
            temp_gating_strategy.transformations[channel.id] = xform
            # stale transformation_ref values point at the channel's own transform
            if channel.transformation_ref and channel.transformation_ref != channel.id:
                temp_gating_strategy.transformations[channel.transformation_ref] = xform

    mask_as_fksample = Sample(mask_coords, channel_labels=channels, sample_id='mask_as_fksample')
    results = temp_gating_strategy.gate_sample(mask_as_fksample, verbose=True)
    if gate.gate_type == 'QuadrantGate':
        return {name: results.get_gate_membership(name) for name in gate.quadrants.keys()}
    tables = {gate_name: results.get_gate_membership(gate_name)}
    if len(channels) == 1:
        tables[(gate_name, 'window')] = _exact_window(gate)
    return tables


def apply_gates_in_place(data_for_cytometry_plots, gates_to_calculate=None):
    # calculate only gates in gates_to_calculate
    # gates_to_calculate should be in order of ancestry (parent to child)

    events = data_for_cytometry_plots['event_data']
    pnn = data_for_cytometry_plots['pnn']
    transforms = data_for_cytometry_plots['transformations']
    lookup_tables = data_for_cytometry_plots['lookup_tables']
    gating = data_for_cytometry_plots['gating']
    gate_membership = data_for_cytometry_plots['gate_membership']

    # loop through gates, produce gate_membership mask for each
    # ignore quadrants but loop through them in parent quadrantgate
    gate_ids = gating.get_gate_ids()
    for gate_id in gate_ids:
        if gate_id[0] in gates_to_calculate:
            if gating._get_gate_node(gate_id[0], gate_id[1]).gate_type != 'Quadrant': # bit of a hack. Can't find a better way of excluding Quadrant
                gate = gating.get_gate(gate_id[0])
                parent_id = gating.get_parent_gate_id(gate_id[0])
                if parent_id is None:
                    parent_id = ('root',)

                channels = gate.get_dimension_ids()
                # guard against skipped parents, missing channels and stale masks
                if gate.gate_type == 'QuadrantGate':
                    gate_channels = [dim.dimension_ref for dim in gate.dimensions]
                else:
                    gate_channels = channels
                missing_channels = [ch for ch in gate_channels if ch not in pnn]
                if parent_id[0] not in gate_membership or missing_channels:
                    if missing_channels:
                        logger.warning(f'apply_gates_in_place: gate "{gate_id[0]}" uses channels {missing_channels} not in this data - skipped')
                    # an unevaluable gate must not keep a mask from a previous sample
                    gate_membership.pop(gate_id[0], None)
                    if gate.gate_type == 'QuadrantGate':
                        for name in gate.quadrants:
                            gate_membership.pop(name, None)
                    continue

                # the table is absent while a gate change is still rebuilding the tables
                if gate.gate_type != 'QuadrantGate' and gate_id[0] not in lookup_tables:
                    logger.warning(f'apply_gates_in_place: gate "{gate_id[0]}" has no lookup table yet - skipped')
                    gate_membership.pop(gate_id[0], None)
                    continue

                if len(channels) == 1:
                    xchan = channels[0]
                    ix = pnn.index(xchan)
                    x = events[:, ix]
                    transform_x = transforms[xchan]
                    scale_x = transform_x.scale
                    indices_x_data_searchsorted = np.searchsorted(scale_x, x) - 2
                    if len(scale_x) > len(lookup_tables[gate_id[0]]):
                        # `scale` includes two infinity sentinels around the bins.
                        indices_x_data_searchsorted[indices_x_data_searchsorted >= len(lookup_tables[gate_id[0]])] = len(lookup_tables[gate_id[0]]) - 1
                    indices_data_digitized_flattened = indices_x_data_searchsorted

                else:#len(channels) == 2:
                    if gate.gate_type != 'QuadrantGate':  # 2 channels
                        xchan = channels[0]
                        ychan = channels[1]
                    else:  # quad gate
                        xchan = gate.dimensions[0].dimension_ref
                        ychan = gate.dimensions[1].dimension_ref
                    ix = pnn.index(xchan)
                    iy = pnn.index(ychan)
                    x = events[:, ix]
                    y = events[:, iy]
                    transform_x = transforms[xchan]
                    transform_y = transforms[ychan]
                    scale_x = transform_x.scale
                    scale_y = transform_y.scale
                    indices_x_data_searchsorted = np.searchsorted(scale_x, x) - 2
                    indices_y_data_searchsorted = np.searchsorted(scale_y, y) - 2
                    # The lookup table is a row-major flatten of shape
                    # (x_bins+1, y_bins+1): element (i, j) lives at i*(y_bins+1)+j.
                    # So the row stride is the NUMBER OF Y BINS, not x. This only
                    # matters when x and y have different bin counts (e.g. a
                    # Time x fluorescence gate — Time has far more bins); for equal
                    # bin counts (the usual case) it's the same either way.
                    row_stride = transform_y.scale_bins + 1
                    indices_data_digitized_flattened = indices_x_data_searchsorted * row_stride + indices_y_data_searchsorted

                if gate.gate_type == 'QuadrantGate':
                    quadrant_names = gate.quadrants.keys()
                    for name in quadrant_names:
                        if name not in lookup_tables: # guard: lookup table may not exist yet if called before calculate_lookup_tables
                            gate_membership.pop(name, None)
                            continue
                        table = lookup_tables[name]
                        idx = indices_data_digitized_flattened
                        # A transient transform-scale mismatch can exceed the table.
                        if idx.size and (idx.max() >= len(table) or idx.min() < 0):
                            idx = np.clip(idx, 0, len(table) - 1)
                        mask = table[idx]
                        gate_membership[name] = mask * gate_membership[parent_id[0]]
                else:
                    window = lookup_tables.get((gate_id[0], 'window')) if len(channels) == 1 else None
                    if window is not None:
                        mask = _in_window(x, window)
                    else:
                        table = lookup_tables[gate_id[0]]
                        idx = indices_data_digitized_flattened
                        if idx.size and (idx.max() >= len(table) or idx.min() < 0):
                            idx = np.clip(idx, 0, len(table) - 1)
                        mask = table[idx]
                    gate_membership[gate_id[0]] = mask * gate_membership[parent_id[0]]

    # return gate_membership

def initialise_hists(plots, data_for_cytometry_plots):
    # loop over plots, produce set of histograms, default stats
    fluoro_indices = data_for_cytometry_plots['fluoro_indices']
    transformations = data_for_cytometry_plots['transformations']
    hists = []
    if plots:
        for n, plot in enumerate(plots):
            missing = [plot[k] for k in ('channel_x', 'channel_y') if k in plot and plot[k] not in (transformations or {})]
            if missing:
                pnn = data_for_cytometry_plots.get('pnn') or []
                logger.error(f'initialise_hists: plot {n} {plot} has no transform for {missing} '
                             f'(in pnn: {[ch in pnn for ch in missing]}; {len(transformations or {})} transforms, {len(plots)} plots)')

            if plot['type'] == 'hist1d':
                bins = transformations[plot['channel_x']].scale_bins
                histogram = np.zeros(bins+1)
            elif plot['type'] == 'hist2d':
                bins_x = transformations[plot['channel_x']].scale_bins
                bins_y = transformations[plot['channel_y']].scale_bins
                histogram = np.zeros((bins_x+1, bins_y+1))
            else:  # 'ribbon'
                bins = transformations['ribbon'].scale_bins
                histogram = np.zeros((bins+1, len(fluoro_indices)))
            hists.append(histogram)
    return hists

def robust_cv(data):
    if len(data)>0:
        return (np.quantile(data, 0.75) - np.quantile(data, 0.25)) / np.quantile(data, 0.5) / 2 * 100
    else:
        return np.nan

def initialise_stats(gating):
    statistics = {'root': {'n_events_gate': 0, 'p_gate_total': 1., 'p_gate_parent': 1., 'event_conc': np.nan}}
    if gating:
        for gate_id in gating.get_gate_ids():
            if gating._get_gate_node(gate_id[0], gate_id[1]).gate_type != 'QuadrantGate': # bit of a hack. Can't find a better way of excluding Quadrants
                statistics[gate_id[0]] = {'n_events_gate': 0, 'p_gate_total': 0, 'p_gate_parent': 0, 'event_conc': np.nan}
    return statistics


def calc_hists(data_for_cytometry_plots, indices_plots_to_calculate=None, status_message_signal=None, density_cutoff=None, dot_plot_by_gate=False):
    plots = data_for_cytometry_plots['plots']
    gate_membership = data_for_cytometry_plots['gate_membership']

    if indices_plots_to_calculate is not None:
        plots = [plots[n] for n in indices_plots_to_calculate]
    pnn = data_for_cytometry_plots['pnn']
    transformations = data_for_cytometry_plots['transformations']
    event_data = data_for_cytometry_plots['event_data']
    fluoro_indices = data_for_cytometry_plots['fluoro_indices']

    # Each channel's events in a source gate are binned once, and a 2D plot whose
    # mirror image (x and y swapped, same source gate) is already done is that
    # histogram transposed: the counts and the scaling in scale_hist2d are symmetric.
    bin_positions = {}
    done_2d = {}

    def channel_bins(source_gate, mask, channel, id_channel, edges):
        key = (source_gate, channel)
        if key not in bin_positions:
            bin_positions[key] = hist_bin_positions(event_data[mask, id_channel], edges)
        return bin_positions[key]

    hists = []
    for n, plot in enumerate(plots):
        if status_message_signal:
            status_message_signal.emit(f'Calculating {n}/{len(plots)} histograms...')

        source_gate = plot['source_gate']
        mask = gate_membership.get(source_gate)
        if mask is None:
            logger.warning(f"calc_hists: gate '{source_gate}' not in gate_membership — skipping plot {n}] - is this due to _reinitialise_process_plots_worker from a background thread and gate_membership is only partially built when calc_hists is called concurrently?")
            hists.append(None)  # keep results aligned with plots
            continue

        if plot['type'] == 'hist1d':
            id_channel = pnn.index(plot['channel_x'])
            transform = transformations[plot['channel_x']]
            histogram = calc_hist1d(event_data, mask, id_channel, transform)
        elif plot['type'] == 'hist2d':
            id_channel_x = pnn.index(plot['channel_x'])
            id_channel_y = pnn.index(plot['channel_y'])
            transform_x = transformations[plot['channel_x']]
            transform_y = transformations[plot['channel_y']]
            if dot_plot_by_gate:
                gating = data_for_cytometry_plots['gating']
                gate_ids = [g for g in gating.get_gate_ids() if gating._get_gate_node(g[0], g[1]).gate_type != 'QuadrantGate']
                source_and_child_gates = [source_gate] + [g[0] for g in gate_ids if source_gate in g[1]]
                histogram = calc_dotplot2d(event_data, source_and_child_gates, gate_membership, id_channel_x, id_channel_y, transform_x, transform_y, density_cutoff)
            else:
                mirror = done_2d.get((source_gate, plot['channel_y'], plot['channel_x']))
                if mirror is not None:
                    histogram = mirror.T.copy()
                else:
                    edges_x = np.asarray(transform_x.scale)
                    edges_y = np.asarray(transform_y.scale)
                    counts = hist2d_from_bins(
                        channel_bins(source_gate, mask, plot['channel_x'], id_channel_x, edges_x),
                        channel_bins(source_gate, mask, plot['channel_y'], id_channel_y, edges_y),
                        len(edges_x), len(edges_y))
                    histogram = scale_hist2d(counts, density_cutoff)
                done_2d[(source_gate, plot['channel_x'], plot['channel_y'])] = histogram
        else: # 'ribbon'
            histogram = calc_ribbon_plot(event_data, mask, fluoro_indices, transformations['ribbon'], density_cutoff)

        # add to existing array
        hists.append(histogram)
    return hists

def calc_stats(data_for_cytometry_plots, initialise=True):
    statistics = {}
    # gate_ids = data_for_cytometry_plots['lookup_tables'].keys()
    pnn = data_for_cytometry_plots['pnn']
    gating = data_for_cytometry_plots['gating']
    gate_membership = data_for_cytometry_plots['gate_membership']
    event_data = data_for_cytometry_plots['event_data']

    if event_data is not None:
        if initialise:
            statistics_old = initialise_stats(gating)
        else:
            statistics_old = data_for_cytometry_plots['statistics']

        ###### first version does total stats
        # n_events_total = len(data_for_cytometry_plots['event_data'])
        # statistics['root'] = {'n_events_gate': n_events_total, 'p_gate_total': 1., 'p_gate_parent': 1.}
        # for gate_id in gate_ids:
        #     n_events_gate = gate_membership[gate_id[0]].sum()
        #     p_gate_total = n_events_gate / n_events_total
        #     if gate_ids[0][1]==('root',):
        #         p_gate_parent = p_gate_total
        #     else:
        #         n_events_parent = gate_membership[gate_id[0][1][-1]].sum()
        #         p_gate_parent = n_events_gate / n_events_parent
        #     statistics[gate_id[0]] = {'n_events_gate':n_events_gate, 'p_gate_total':p_gate_total, 'p_gate_parent':p_gate_parent}

        ###### second version adds to previous stats
        n_events_total_old = statistics_old['root']['n_events_gate']
        n_events_total_new = len(event_data)
        n_events_total = n_events_total_old + n_events_total_new
        statistics['root'] = {'n_events_gate': n_events_total, 'p_gate_total': 1., 'p_gate_parent': 1., 'event_conc': np.nan}
        for gate_id_full in gating.get_gate_ids():
            gate_node = gating._get_gate_node(gate_id_full[0], gate_id_full[1])
            if gate_node.gate_type != 'QuadrantGate':  # bit of a hack. Can't find a better way of excluding Quadrants
                gate_id = gate_id_full[0]
                gate_path = gate_id_full[1]
                # parent_id = gate_id[0][1][-1]
                parent_id = data_for_cytometry_plots['gating'].get_parent_gate_id(gate_id, gate_path=gate_path)
                if parent_id is None:
                    parent_id = 'root'
                else:
                    parent_id = gating.get_parent_gate_id(gate_id, gate_path=gate_path)
                    if gating._get_gate_node(parent_id[0], parent_id[1]).gate_type != 'QuadrantGate':
                        parent_id = parent_id[0]
                    else:
                        parent_id = parent_id[1][-1]

                n_events_gate_old = statistics_old[gate_id]['n_events_gate']
                if gate_id not in gate_membership:
                    logger.warning(f'calc_stats: gate "{gate_id}" not in gate_membership — skipping.')
                    statistics[gate_id] = {'n_events_gate': 0, 'p_gate_total': 0, 'p_gate_parent': 0, 'event_conc': np.nan}
                    continue
                n_events_gate_new = gate_membership[gate_id].sum()
                n_events_gate = int(n_events_gate_old + n_events_gate_new)
                p_gate_total = n_events_gate / n_events_total if n_events_total != 0 else 0

                if parent_id == 'root':
                    p_gate_parent = p_gate_total
                else:
                    n_events_parent_old = statistics_old[parent_id]['n_events_gate']
                    n_events_parent_new = gate_membership[parent_id].sum()
                    n_events_parent = n_events_parent_old + n_events_parent_new
                    p_gate_parent = n_events_gate / n_events_parent if n_events_parent != 0 else 0

                # print(gate_id, parent_id)

                # if gate has dimensions, calculate MFI and rCV for each channel
                if hasattr(gate_node.gate, 'dimensions'):
                    channels = [dim.id for dim in gate_node.gate.dimensions]
                    intensity = {}
                    rCV = {}
                    if gate_membership[gate_id].sum() > 0:
                        intensity = {channel: event_data[gate_membership[gate_id], pnn.index(channel)].mean() for channel in channels}
                        rCV = {channel: robust_cv(event_data[gate_membership[gate_id], pnn.index(channel)]) for channel in channels}

                    statistics[gate_id] = {'n_events_gate': n_events_gate, 'p_gate_total': p_gate_total, 'p_gate_parent': p_gate_parent, 'event_conc': np.nan, 'intensity': intensity, 'rCV': rCV}
                else:
                    statistics[gate_id] = {'n_events_gate': n_events_gate, 'p_gate_total': p_gate_total, 'p_gate_parent': p_gate_parent, 'event_conc': np.nan}


    return statistics

def calc_ribbon_plot(event_data, mask, fluoro_indices, transform, density_cutoff):
    if len(fluoro_indices) == 0:
        return np.zeros((len(transform.scale) - 1, 0))

    heatmap = np.apply_along_axis(lambda x: np.histogram(x, bins=transform.scale)[0], axis=0, arr=event_data[mask][:, fluoro_indices])

    # make sure all unit bins get lowest LUT
    if density_cutoff > 0:
        max_value = heatmap.max()
        mask_1 = (heatmap > 1)
        heatmap[mask_1] += max_value//255+1  # Maps to LUT[1]

    return heatmap


def calc_dotplot2d(event_data, source_and_child_gates, gate_membership, id_channel_x, id_channel_y, transform_x, transform_y, density_cutoff):
    dotmap = np.zeros([len(transform_x.scale)-1, len(transform_y.scale)-1])
    gate_list_ordered = list(gate_membership.keys())
    for gate in source_and_child_gates:
        if gate not in gate_membership:
            continue
        mask = gate_membership[gate]
        gate_key = gate_list_ordered.index(gate)

        x = event_data[mask, id_channel_x]
        y = event_data[mask, id_channel_y]

        # Calculate 2D histogram (density)
        heatmap, xedges, yedges = np.histogram2d(x, y, bins=[transform_x.scale, transform_y.scale])

        mask_1 = (heatmap > density_cutoff)
        dotmap[mask_1] = gate_key

    return dotmap


def calc_hist2d(event_data, mask, id_channel_x, id_channel_y, transform_x, transform_y, density_cutoff):
    x = event_data[mask, id_channel_x]
    y = event_data[mask, id_channel_y]

    # Calculate 2D histogram (density)
    heatmap, xedges, yedges = np.histogram2d(x, y, bins=[transform_x.scale, transform_y.scale])
    return scale_hist2d(heatmap, density_cutoff)


def hist_bin_positions(values, edges):
    """Bin of each value as np.histogramdd numbers them: 0 below the first edge,
    len(edges) above the last edge or NaN, and a value equal to the last edge in
    the last bin."""
    positions = np.searchsorted(edges, values, side='right')
    positions[values == edges[-1]] -= 1
    return positions.astype(np.int32)


def hist2d_from_bins(bins_x, bins_y, n_edges_x, n_edges_y):
    """The 2D histogram (float counts, x along rows) of events already binned by
    hist_bin_positions; identical to np.histogram2d on the same values and edges."""
    n_x, n_y = n_edges_x + 1, n_edges_y + 1
    flat = bins_x.astype(np.intp) * n_y + bins_y
    counts = np.bincount(flat, minlength=n_x * n_y).reshape(n_x, n_y)
    return counts[1:-1, 1:-1].astype(float)


def scale_hist2d(heatmap, density_cutoff):
    """Display scaling of 2D histogram counts, in place: edge bins brought down to
    the interior maximum, and with a density cutoff every bin at or above it lifted
    to the first colour and the top clipped at the 99.9th percentile."""
    # make sure all unit bins get lowest LUT
    global_max_value = heatmap.max()
    inside_max_value = heatmap[1:-1,1:-1].max()

    if inside_max_value and inside_max_value < global_max_value:
        # heatmap[0,:] *= inside_max_value
        # heatmap[-1,:] *= inside_max_value
        # heatmap[1:-1,0] *= inside_max_value
        # heatmap[1:-1,-1] *= inside_max_value
        # heatmap[0,:] /= global_max_value
        # heatmap[-1,:] /= global_max_value
        # heatmap[1:-1,0] /= global_max_value
        # heatmap[1:-1,-1] /= global_max_value
        heatmap[0,:] *= inside_max_value/global_max_value
        heatmap[-1,:] *= inside_max_value/global_max_value
        heatmap[1:-1,0] *= inside_max_value/global_max_value
        heatmap[1:-1,-1] *= inside_max_value/global_max_value

    if density_cutoff > 0:
        if inside_max_value > 0:
            mask_1 = (heatmap >= density_cutoff)
            heatmap[mask_1] += inside_max_value//255+1  # Maps to LUT[1]

            if mask_1.any():
                global_max_value = np.percentile(heatmap[mask_1], 99.9)
                np.clip(heatmap, 0, global_max_value, out=heatmap)

    return heatmap


def calc_hist1d(event_data, mask, id_channel, transform):
    x = event_data[mask, id_channel]

    # Calculate 1D histogram
    count, xedges = np.histogram(x, bins=transform.scale)
    return count  # note need to pad length + 1 at end

def raw_gates_list(gating):
    gate_ids = gating.get_gate_ids()
    gate_list = [g[0] for g in gate_ids]
    return gate_list

def resolve_base_gate(gating, priority_order):
    """
    Return (gate_name, gate_path) for the first gate in priority_order present in gating.

    Matching is case-insensitive, but the returned name is the gate's actual name, so it
    can be passed to FlowKit lookups. gate_path is the full path to use as the parent
    path when adding a child gate. Falls back to ('root', ('root',)).
    """
    if gating is not None:
        actual_names = {g[0].lower(): g[0] for g in gating.get_gate_ids()}
        for candidate in priority_order or []:
            name = actual_names.get(candidate.lower())
            if name is not None:
                paths = gating.find_matching_gate_paths(name)
                if paths:
                    return name, tuple(paths[0]) + (name,)
    return 'root', ('root',)

def gate_channels(gate):
    """Channels a gate is drawn on (for a quadrant gate, its dividers' channels)."""
    return [getattr(dim, 'dimension_ref', None) or dim.id for dim in getattr(gate, 'dimensions', None) or []]

def prune_gating_to_channels(gating, channels):
    """Remove from ``gating`` every gate drawn on a channel not in ``channels``,
    together with its descendants. Returns the names of all removed gates."""
    available = set(channels)
    removed = []
    for gate_name, gate_path in gating.get_gate_ids():
        if gate_name in removed:
            continue
        gate = gating._get_gate_node(gate_name, gate_path).gate
        if isinstance(gate, gates.Quadrant) or set(gate_channels(gate)) <= available:
            continue
        branch = gate_path + (gate_name,)
        removed.append(gate_name)
        removed += [name for name, path in gating.get_gate_ids() if path[:len(branch)] == branch]
        gating.remove_gate(gate_name, gate_path=gate_path)
    return removed

def prune_plots_to_channels(plots, channels, gate_names):
    """Copies of the plots whose axes are all in ``channels`` and whose source
    gate is in ``gate_names``, keeping only child gates in ``gate_names``."""
    available = set(channels)
    valid_gates = set(gate_names) | {'root'}
    kept = []
    for plot in plots:
        axes = [plot[key] for key in ('channel_x', 'channel_y', 'channel_z') if plot.get(key)]
        if not set(axes) <= available or plot.get('source_gate', 'root') not in valid_gates:
            continue
        new_plot = deepcopy(plot)
        new_plot['child_gates'] = [g for g in new_plot.get('child_gates', []) if g in valid_gates]
        kept.append(new_plot)
    return kept

def get_set_or_initialise_label_offset(plot, gate_name, label_offset=None):
    if 'label_offsets' not in plot:
        plot['label_offsets'] = {gate_name: label_offset} #initialise
    else:
        if label_offset is None:
            if gate_name in plot['label_offsets']:
                label_offset = plot['label_offsets'][gate_name] #get
        else:
            plot['label_offsets'][gate_name] = label_offset #set

    return label_offset

def rename_label_offset(plot, old_gate_name, gate_name):
    if 'label_offsets' in plot:
        if old_gate_name in plot['label_offsets']:
            plot['label_offsets'][gate_name] = plot['label_offsets'][old_gate_name]
            plot['label_offsets'].pop(old_gate_name)

def build_display_label_map(pnn, spectral_model):
    """
    Returns a dict {pnn_name: display_label} for all channels.
    Fluorophore channels with a non-empty antigen get "Antigen Label";
    all other channels map to themselves.
    """
    label_to_antigen = {
        control['label']: control.get('antigen', '')
        for control in (spectral_model or [])
    }
    result = {}
    for name in (pnn or []): # guard against None
        antigen = label_to_antigen.get(name, '')
        result[name] = f'{antigen} {name}'.strip() if antigen else name
    return result


def build_antigen_map(pnn, spectral_model):
    """
    Returns a dict {pnn_name: antigen} for all channels, from the spectral
    model's controls. Channels without an antigen (scatter, time, AF
    channels, unlabelled fluorophores) map to ''.
    """
    label_to_antigen = {
        control['label']: (control.get('antigen') or '').strip()
        for control in (spectral_model or [])
    }
    return {name: label_to_antigen.get(name, '') for name in (pnn or [])}


# from scipy import signal
# sos_butter = signal.butter(8, 0.5, fs=2.5, output='sos')
# def smoothing_filter(trace):
#     trace = signal.sosfiltfilt(sos_butter, trace, axis=-1)
#     return trace

# sos_ellip = signal.ellip(8, 1, 40, 0.5, fs=2.5, output='sos')
# w, h = signal.sosfreqz(sos_ellip, worN=[0], fs=2.5)
# scale = 1/abs(h[0])**2
# def smoothing_filter(trace):
#     trace = signal.sosfiltfilt(sos_ellip, trace, axis=-1)) * scale
#     return trace

from scipy.ndimage import gaussian_filter1d
# sigma controls the width of the Gaussian kernel
# truncate (default 4.0) controls kernel size; lower = faster but less accurate
def smoothing_filter(trace):
    return gaussian_filter1d(trace, sigma=2.0, axis=-1, truncate=4.0)