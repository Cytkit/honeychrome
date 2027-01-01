"""
run_qc.py
---------
Follows the instrument over a run: one row per sample with when and where on
the plate it was acquired and how the acquisition went, so that a clog that
builds up, a drifting signal or a bad column of a plate can be seen.

The acquisition figures come from time QC (time_qc.TimeQCResult), the start
time, well and volume from the FCS keywords (plate_layout.read_well_info).
Whatever a file does not record is left empty; without start times the samples
are put in the order given.

A sample stands out when its events per second, or the unevenness of its
flow, is more than OUTLIER_MADS scaled median absolute deviations from the
median over the run's samples, with at least MIN_SAMPLES of them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from honeychrome.controller_components.time_qc import DECLINED, MAD_SCALE, MADE, PROPOSED

OUTLIER_MADS = 3.0
SECOND_CUT_NOTES = {PROPOSED: 'To review: the signal still shifts', MADE: 'Second cut made',
                    DECLINED: 'Reviewed: second cut not made'}
MIN_SAMPLES = 5
MEDIAN_PREFIX = 'Median signal: '

# Columns of the run table that can be plotted, and their axis titles.
METRICS = {
    'Flow rate': 'Events per second (median)',
    'Removed': 'Events removed (%)',
    'Flow unevenness': 'Variation of the flow rate (%)',
    'Events': 'Events',
    'Duration': 'Acquisition time (s)',
    'Volume': 'Volume acquired (µL)',
    'Concentration': 'Events per µL',
}


def run_table(results: dict, layout: dict, names: dict) -> pd.DataFrame:
    """
    One row per sample of *results* ({sample key: TimeQCResult}), in
    acquisition order.

    layout : {sample key: plate_layout.WellInfo}.
    names  : {sample key: sample name}.
    """
    rows = []
    for key, result in results.items():
        summary, well = result.summary, layout.get(key)
        volume = well.volume if well is not None else None
        rows.append({
            'key': key,
            'Sample': names.get(key, key),
            'Plate': (well.plate or '') if well is not None else '',
            'Well': (well.well or '') if well is not None else '',
            'Start': well.start if well is not None else None,
            'Events': summary['n_events'],
            'Removed': 100.0 * summary['fraction_removed'],
            'Flow rate': summary['events_per_second'],
            'Flow unevenness': 100.0 * summary['rate_variation'],
            'Duration': summary['duration'],
            'Volume': volume if volume is not None else np.nan,
            'Concentration': summary['n_events'] / volume if volume else np.nan,
            **{MEDIAN_PREFIX + channel: median for channel, median in result.medians.items()},
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table['Start'] = pd.to_datetime(table['Start'])
    table = table.sort_values('Start', kind='stable', na_position='last').reset_index(drop=True)
    table.insert(1, 'Order', np.arange(1, len(table) + 1))
    table['Notes'] = _notes(table, results)
    return table


def usual_range(values) -> tuple | None:
    """(low, median, high) outside which a sample stands out, or None with too
    few samples or no spread."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < MIN_SAMPLES:
        return None
    median = float(np.median(values))
    spread = MAD_SCALE * float(np.median(np.abs(values - median)))
    if spread == 0:
        return None
    return median - OUTLIER_MADS * spread, median, median + OUTLIER_MADS * spread


def _notes(table: pd.DataFrame, results: dict) -> list:
    rate, uneven = usual_range(table['Flow rate']), usual_range(table['Flow unevenness'])
    notes = []
    for key, flow, variation in zip(table['key'], table['Flow rate'], table['Flow unevenness']):
        summary = results[key].summary
        found = [note for note in (SECOND_CUT_NOTES.get(summary['second_cut']), summary['message']) if note]
        if summary['flagged']:
            found.append('Much of the sample was removed')
        if rate is not None and flow < rate[0]:
            found.append('Slower flow than the rest of the run')
        elif rate is not None and flow > rate[2]:
            found.append('Faster flow than the rest of the run')
        if uneven is not None and variation > uneven[2]:
            found.append('Uneven flow')
        notes.append('; '.join(found))
    return notes


def metric_label(metric: str) -> str:
    """The axis title of a column of the run table."""
    return METRICS.get(metric, metric)


def plottable(table: pd.DataFrame) -> list:
    """The columns of the run table that hold a value for some sample: the
    acquisition figures first, then the median signal of each channel."""
    columns = [m for m in METRICS if m in table] + [c for c in table if c.startswith(MEDIAN_PREFIX)]
    return [c for c in columns if np.isfinite(pd.to_numeric(table[c], errors='coerce')).any()]
