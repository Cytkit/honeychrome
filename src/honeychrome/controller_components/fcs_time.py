"""
The Time channel of a file whose clock did not run evenly.

When an acquisition is stopped and resumed into the same file, for example to
clear a clog, the cytometer's clock starts again from zero: the same Time then
belongs to several parts of the file, and no gate on Time can tell them apart.
``clock_correction`` finds these places and lets the clock run on instead:
each part continues where the one before it ended. A few events can also carry
an impossible time stamp (about 1e14, or none); they get the time of the event
before them.

Both functions that read FCS files for the application
(``functions.sample_from_fcs`` and ``fcs_preview.read_fcs_rows``) apply it, so
an event has the same Time wherever it is read. Files with an ordinary clock
are left exactly as they are.
"""

from dataclasses import dataclass

import numpy as np

_IMPOSSIBLE = 1e10      # no acquisition lasts this long, in seconds or in clock ticks
_LOOK_AHEAD = 100       # events after which a clock that only stepped out of order has caught up
_BLOCK = 100_000


@dataclass(frozen=True)
class ClockCorrection:
    """
    What to change in the Time of one file.

    invalid      : positions of the events with an impossible time stamp.
    replacements : the time each of them gets, before the offsets.
    restarts     : first event after each restart of the clock.
    offsets      : added from each restart on (running total).
    """
    invalid: np.ndarray
    replacements: np.ndarray
    restarts: np.ndarray
    offsets: np.ndarray

    def apply(self, time: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        """*time* corrected; *rows* are the positions of its events in the
        file, in increasing order (default: every event)."""
        out = np.array(time, dtype=np.float64)
        rows = np.arange(len(out)) if rows is None else np.asarray(rows)
        if len(self.invalid):
            at = np.minimum(np.searchsorted(self.invalid, rows), len(self.invalid) - 1)
            hit = self.invalid[at] == rows
            out[hit] = self.replacements[at[hit]]
        if len(self.restarts):
            out += np.append(0.0, self.offsets)[np.searchsorted(self.restarts, rows, side='right')]
        return out

    def interruptions(self, seconds: float = 1.0) -> int:
        """How often the clock fell back by more than *seconds* (in the units
        of Time): the acquisition was stopped and resumed. Smaller steps are
        packets of events written out of order."""
        return int((np.diff(np.append(0.0, self.offsets)) > seconds).sum())


def clock_correction(time: np.ndarray) -> ClockCorrection | None:
    """The correction for the Time of every event of a file, in acquisition
    order; None when its clock needs none."""
    time = np.asarray(time, dtype=np.float64)
    n = len(time)
    valid = np.abs(time) < _IMPOSSIBLE      # False for NaN too
    if not valid.any():
        return None
    invalid = np.flatnonzero(~valid)
    replacements = np.empty(0)
    if len(invalid):
        source = np.maximum.accumulate(np.where(valid, np.arange(n), -1))
        source[source < 0] = np.flatnonzero(valid)[0]
        time = time[source]
        replacements = time[invalid]

    restarts, offsets, total = [], [], 0.0
    falls = np.flatnonzero(np.diff(time) < 0) + 1
    padded = np.append(time, np.full(_LOOK_AHEAD - 1, -np.inf)) if len(falls) else time
    for start in range(0, len(falls), _BLOCK):
        block = falls[start:start + _BLOCK]
        caught_up = padded[block[:, None] + np.arange(_LOOK_AHEAD)].max(axis=1) >= time[block - 1]
        for at in block[~caught_up]:
            total += time[at - 1] - time[at]
            restarts.append(at)
            offsets.append(total)
    if not len(invalid) and not restarts:
        return None
    return ClockCorrection(invalid, replacements, np.array(restarts, dtype=np.int64), np.array(offsets))
