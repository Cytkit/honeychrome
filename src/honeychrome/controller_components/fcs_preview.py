"""Read a uniform random preview of an FCS file without loading the whole DATA segment.

The bounded-read approach (metadata first, then only the sampled events) originates
from Joan Escrivà Font's pull request #16 (Cytkit/honeychrome).
"""
from pathlib import Path

from flowio import FlowData
import numpy as np

from honeychrome.controller_components.fcs_time import clock_correction

PREVIEW_SEED = 42
_BLOCK_ROWS = 16384
_corrections = {}   # (path, size, time modified): fcs_time.ClockCorrection or None
_BYTE_ORDER_PREFIX = {
    '1,2,3,4': '<', '1,2,3,4,5,6,7,8': '<',
    '4,3,2,1': '>', '8,7,6,5,4,3,2,1': '>',
}


class PreviewSample:
    """Display-only stand-in for a flowkit Sample, holding the preview events and the file metadata."""

    def __init__(self, path, metadata, events, labels):
        self.sample_id = Path(path).name
        self.pnn_labels = list(labels)
        self.event_count = metadata.event_count
        self.preview_event_count = len(events)
        self.is_display_subset = len(events) < self.event_count
        self.metadata = dict(metadata.text)
        self._events = events

    def get_metadata(self):
        return self.metadata

    def get_events(self, source='raw', col_order=None):
        if source != 'raw':
            raise ValueError('PreviewSample stores only raw display events.')
        if col_order is None:
            return self._events
        return self._events[:, [self.pnn_labels.index(name) for name in col_order]]


def read_preview_metadata(path):
    """Parse only the HEADER and TEXT segments."""
    return FlowData(path, only_text=True, use_header_offsets=True)


def preview_indices(n_events, max_events, seed=PREVIEW_SEED):
    """Sorted random event rows; every row when the file is within the limit."""
    if max_events >= n_events:
        return np.arange(n_events)
    return np.sort(np.random.default_rng(seed).choice(n_events, int(max_events), replace=False))


def load_fcs_preview(path, max_events, col_order=None, metadata=None, seed=PREVIEW_SEED):
    """Return (PreviewSample, events) for at most max_events randomly chosen events.

    Events carry the same gain, log and time scaling as FlowIO's as_array().
    Only list-mode float32/float64 files are supported; anything else raises
    ValueError so the caller can fall back to a full load.
    """
    if max_events <= 0:
        raise ValueError('A positive preview event limit is required.')
    meta = metadata if metadata is not None else read_preview_metadata(path)
    labels = meta.pnn_labels if col_order is None else list(col_order)
    indices = preview_indices(meta.event_count, max_events, seed)
    events = read_fcs_rows(path, indices, labels, meta)
    return PreviewSample(path, meta, events, labels), events


def _scale(values, file_column, meta):
    """FlowIO's gain, log and time scaling of one channel, in place."""
    channel = meta.channels[file_column + 1]
    if file_column == meta.time_index:
        values *= float(meta.text.get('timestep', '1').strip() or '1')
    decades, log_zero = channel['pne']
    if decades > 0:
        values[:] = 10 ** (decades * values / channel['pnr']) * log_zero
    gain = channel['png']
    if gain not in (0, 1):
        values /= gain


def _data_layout(path, meta):
    """(dtype, byte offset) of the DATA segment; ValueError for a file that
    cannot be read row by row."""
    text = meta.text
    kind = text.get('datatype', '').upper()
    if text.get('mode', 'L').upper() != 'L' or kind not in ('F', 'D'):
        raise ValueError('Streaming preview supports list-mode float32/float64 FCS files.')
    byteorder = text.get('byteord', '').replace(' ', '')
    if byteorder not in _BYTE_ORDER_PREFIX:
        raise ValueError(f'Unsupported FCS byte order: {byteorder!r}')
    dtype = np.dtype(_BYTE_ORDER_PREFIX[byteorder] + ('f4' if kind == 'F' else 'f8'))
    expected_bits = dtype.itemsize * 8
    if any(int(text.get(f'p{i}b', expected_bits)) != expected_bits
           for i in range(1, meta.channel_count + 1)):
        raise ValueError('FCS parameter bit widths disagree with the DATA type.')
    offset = int(text.get('begindata', 0) or 0) or meta.header['data_start']
    row_bytes = meta.channel_count * dtype.itemsize
    if offset <= 0 or path.stat().st_size < offset + meta.event_count * row_bytes:
        raise ValueError('Invalid offset or truncated FCS DATA segment.')
    return dtype, offset


def file_clock_correction(path, metadata=None):
    """fcs_time.clock_correction of a file. The whole Time channel has to be
    read for it, so it is remembered until the file changes."""
    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key in _corrections:
        return _corrections[key]
    meta = metadata if metadata is not None else read_preview_metadata(path)
    try:
        dtype, offset = _data_layout(path, meta)
    except ValueError:
        from honeychrome.controller_components.functions import sample_from_fcs
        correction = sample_from_fcs(path).clock_correction
    else:
        correction = None
        if meta.time_index is not None and meta.event_count:
            data = np.memmap(path, dtype=dtype, mode='r', offset=offset,
                             shape=(meta.event_count, meta.channel_count))
            try:
                time = np.array(data[:, meta.time_index], dtype=np.float64)
            finally:
                del data
            _scale(time, meta.time_index, meta)
            correction = clock_correction(time)
    _corrections[key] = correction
    return correction


def read_fcs_rows(path, rows, col_order=None, metadata=None):
    """Raw events at the sorted row positions *rows*, as a float64 array.

    Reads only the pages of the DATA segment holding those rows. Values
    carry the same gain, log and time scaling as FlowIO's as_array(), with
    NaN replaced by 0 and the clock running on where it restarts within the
    file (fcs_time). Only list-mode float32/float64 files are supported;
    anything else raises ValueError so the caller can fall back to a full
    load. A channel of *col_order* missing from the file also raises
    ValueError.
    """
    path = Path(path)
    meta = metadata if metadata is not None else read_preview_metadata(path)
    dtype, offset = _data_layout(path, meta)

    labels = meta.pnn_labels if col_order is None else list(col_order)
    columns = [meta.pnn_labels.index(name) for name in labels]
    indices = np.asarray(rows, dtype=np.int64)
    if len(indices) and (indices[0] < 0 or indices[-1] >= meta.event_count):
        raise ValueError('Row positions outside the FCS DATA segment.')
    events = np.empty((len(indices), len(columns)), dtype=np.float64)

    # Gather rows block by block; the OS pages in only what is touched
    data = np.memmap(path, dtype=dtype, mode='r', offset=offset,
                     shape=(meta.event_count, meta.channel_count))
    try:
        for start in range(0, len(indices), _BLOCK_ROWS):
            block = indices[start:start + _BLOCK_ROWS]
            events[start:start + len(block)] = data[block][:, columns]
    finally:
        del data

    for output_column, file_column in enumerate(columns):
        values = events[:, output_column]
        _scale(values, file_column, meta)
        if file_column == meta.time_index:
            correction = file_clock_correction(path, meta)
            if correction is not None:
                values[:] = correction.apply(values, indices)
    np.nan_to_num(events, copy=False, nan=0.0, posinf=np.inf, neginf=-np.inf)
    return events
