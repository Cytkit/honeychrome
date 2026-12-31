"""
Figures of the Time QC window.

* ``make_run_order_figure``: one measure of every sample against the time it
  was acquired, coloured by plate.
* ``make_plate_figure``: the same measure laid out as the plates.
* ``make_sample_figure``: the flow rate and the largest signal shift over one
  acquisition, with the stretches left out shaded.

The first two carry a hover handler in ``fig._hover_handler``, which the
caller connects once the figure has a canvas.
"""

from __future__ import annotations

from functools import wraps

import numpy as np
import pandas as pd

from honeychrome.controller_components.run_qc import metric_label, usual_range
from honeychrome.view_components.differential_plots import make_scatter_hover_handler
from honeychrome.view_components.exportable_plot_widget import apply_plot_theme

PLATE_COLOURS = ('#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377')
REMOVED_COLOUR = '#CC3311'
PROPOSED_COLOUR = '#DDAA33'
LINE_COLOUR = '#4477AA'
NO_PLATE = 'No plate'
_LARGE_PLATE = (16, 24)
_PLATE = (8, 12)
_SCREEN_DPI = 100
_STYLE = {
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'figure.titlesize': 10, 'legend.fontsize': 9,
    'axes.grid': False, 'axes.edgecolor': 'black', 'axes.linewidth': 0.8, 'axes.facecolor': 'white',
    'figure.facecolor': 'white', 'figure.dpi': _SCREEN_DPI,
}


def _styled(make):
    """Run *make* with the text sizes and frame shared by these figures."""
    @wraps(make)
    def styled(*args):
        import matplotlib
        apply_plot_theme()
        with matplotlib.rc_context(_STYLE):
            return make(*args)
    return styled


def _ticks(*axes):
    """Tick marks are made when the figure is drawn, after _STYLE is gone, so
    their look is set on the axes."""
    for ax in axes:
        ax.tick_params(labelsize=8, length=3, width=0.8, color='black', bottom=True, left=True)


def _hover_labels(table: pd.DataFrame, metric: str) -> list:
    labels = []
    for sample, plate, well, value, note in zip(table['Sample'], table['Plate'], table['Well'], table[metric],
                                                table['Notes']):
        place = ' '.join(part for part in (plate, well) if part)
        lines = [str(sample), place, f'{metric_label(metric)}: {value:,.4g}', note]
        labels.append('\n'.join(line for line in lines if line))
    return labels


@_styled
def make_run_order_figure(table: pd.DataFrame, metric: str):
    """*metric* of every sample in acquisition order. The dashed lines enclose
    the usual range (run_qc.usual_range); samples outside it are ringed."""
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure

    values = pd.to_numeric(table[metric], errors='coerce').to_numpy(float)
    timed = table['Start'].notna().all()
    x = table['Start'].to_numpy() if timed else table['Order'].to_numpy()
    plates = [p or NO_PLATE for p in table['Plate']]
    shown = list(dict.fromkeys(plates))
    colours = {p: PLATE_COLOURS[i % len(PLATE_COLOURS)] for i, p in enumerate(shown)}

    fig = Figure(figsize=(9, 4), layout='constrained')
    ax = fig.add_subplot(111)
    points = ax.scatter(x, values, s=34, c=[colours[p] for p in plates], linewidths=0, zorder=3)
    usual = usual_range(values)
    if usual is not None:
        low, median, high = usual
        ax.axhline(median, color='grey', linewidth=0.8)
        for limit in (low, high):
            if limit > 0 or np.nanmin(values) < 0:
                ax.axhline(limit, color='grey', linestyle='--', linewidth=0.8)
        out = (values < low) | (values > high)
        ax.scatter(x[out], values[out], s=110, facecolors='none', edgecolors=REMOVED_COLOUR, linewidths=1.4, zorder=4)
    if timed:
        locator = AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        ax.xaxis.get_offset_text().set_fontsize(8)
        ax.set_xlabel('Acquisition start')
    else:
        ax.set_xlabel('Sample (start time not recorded in every file)')
    ax.set_ylabel(metric_label(metric))
    _ticks(ax)
    if shown != [NO_PLATE]:
        for plate in shown:
            ax.scatter([], [], s=34, color=colours[plate], label=plate)
        fig.legend(loc='outside upper center', ncols=min(len(shown), 4), frameon=False)
    fig._hover_handler = make_scatter_hover_handler(fig, ax, points, _hover_labels(table, metric), False)
    return fig


def _row_col(well: str) -> tuple | None:
    if not well or not well[0].isalpha() or not well[1:].isdigit():
        return None
    return ord(well[0].upper()) - 65, int(well[1:]) - 1


def has_plates(table: pd.DataFrame) -> bool:
    """True when some sample's well is known."""
    return any(_row_col(w) is not None for w in table['Well'])


@_styled
def make_plate_figure(table: pd.DataFrame, metric: str):
    """*metric* on a map of each plate, all on one colour scale. Wells
    without a sample are empty circles; a well acquired more than once shows
    the last acquisition."""
    from matplotlib.figure import Figure

    wells = [_row_col(w) for w in table['Well']]
    on_plate = table[[w is not None for w in wells]]
    positions = np.array([w for w in wells if w is not None])
    plates = [p or NO_PLATE for p in on_plate['Plate']]
    shown = list(dict.fromkeys(plates))
    values = pd.to_numeric(on_plate[metric], errors='coerce').to_numpy(float)
    finite = values[np.isfinite(values)]
    limits = (finite.min(), finite.max()) if len(finite) else (0.0, 1.0)

    columns = min(len(shown), 2)
    rows = int(np.ceil(len(shown) / columns))
    fig = Figure(figsize=(5.4 * columns + 0.9, 3.9 * rows), layout='constrained')
    axes = np.atleast_1d(fig.subplots(rows, columns)).ravel()
    handlers, points = [], None
    for ax, plate in zip(axes, shown):
        here = np.array([p == plate for p in plates])
        n_rows, n_cols = _PLATE if (positions[here] < _PLATE).all() else _LARGE_PLATE
        size = 230 * (_PLATE[1] / n_cols) ** 2
        grid = np.array([(c, r) for r in range(n_rows) for c in range(n_cols)])
        ax.scatter(grid[:, 0], grid[:, 1], s=size, facecolors='none', edgecolors='#cccccc', linewidths=0.8)
        points = ax.scatter(positions[here, 1], positions[here, 0], s=size, c=values[here], cmap='viridis',
                            vmin=limits[0], vmax=limits[1], plotnonfinite=False, zorder=3)
        handlers.append(make_scatter_hover_handler(fig, ax, points, _hover_labels(on_plate[here], metric), False))
        ax.set_title(plate)
        ax.set_xticks(range(n_cols), [str(c + 1) for c in range(n_cols)])
        ax.set_yticks(range(n_rows), [chr(65 + r) for r in range(n_rows)])
        ax.tick_params(length=0, labelsize=8)
        ax.set_xlim(-0.6, n_cols - 0.4)
        ax.set_ylim(n_rows - 0.4, -0.6)
        ax.set_aspect('equal')
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in axes[len(shown):]:
        ax.set_axis_off()
    bar = fig.colorbar(points, ax=list(axes), label=metric_label(metric), shrink=0.8)
    bar.ax.tick_params(labelsize=8, length=3, width=0.8)
    bar.outline.set_visible(False)

    def hover(event):
        for handler in handlers:
            handler(event)
    fig._hover_handler = hover
    return fig


@_styled
def make_sample_figure(result, name: str):
    """How one acquisition went: the flow rate, and the largest shift of any
    channel's signal, in each time slice. Stretches that are left out are
    shaded red, and those of a second cut that has not been made amber."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 4), layout='constrained')
    flow, signal = fig.subplots(2, 1, sharex=True)
    bins = result.bins
    ends = np.where(np.isfinite(bins['end']), bins['end'], bins['start'][0] + result.summary['duration'])
    middle = (bins['start'] + ends) / 2
    flow.plot(middle, bins['rate'], color=LINE_COLOUR, linewidth=1)
    flow.set_ylabel('Events/s')
    flow.set_ylim(bottom=0)
    signal.plot(middle, 100 * bins['shift'], color=LINE_COLOUR, linewidth=1)
    signal.set_ylabel('Signal shift (%)')
    signal.set_ylim(bottom=0)
    signal.set_xlabel('Time (s)')
    removed = bins['removed'].astype(bool)
    for shaded, colour, alpha in ((removed, REMOVED_COLOUR, 0.25),
                                  (bins['proposed'].astype(bool) & ~removed, PROPOSED_COLOUR, 0.35)):
        edges = np.diff(np.concatenate(([0], shaded.astype(int), [0])))
        for first, last in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1):
            for ax in (flow, signal):
                ax.axvspan(bins['start'][first], ends[last], color=colour, alpha=alpha, linewidth=0)
    fig.suptitle(f'{name}: {100 * result.summary["fraction_removed"]:.1f}% of events removed')
    _ticks(flow, signal)
    return fig
