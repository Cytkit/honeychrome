"""
transforms_panel.py — axis transform inspector shared by the analysis plugins
============================================================================
A plugin's own set of axis transforms, shown and adjusted as in the main
window's plots:

  • TransformInspector  — a channel list, a 1-D histogram of the selected
                          channel and square biplots against it. Dragging an
                          axis adjusts the transform exactly as on the main
                          cytometry plots (lower half of a logicle axis: the
                          width basis W; upper half: the displayed range).
                          Auto-transform sets W per channel from the events
                          (Parks, Roederer & Moore 2006, made robust to
                          channels with almost no negative events), and the
                          parameters can be saved to and loaded from CSV.
                          Subclasses provide the events and what happens
                          when a transform changes.
  • PopulationTransformsPanel
                        — the inspector for the gating plugins: the events
                          are one population of the experiment's gating
                          hierarchy, pooled over the samples chosen with a
                          SampleSelector, loaded and unmixed in the
                          background.
  • SampleSelector      — a button that opens a ticked tree of the
                          experiment's samples, grouped by folder (all,
                          none, invert, filter by name).
  • TransformSet        — a plugin's transforms as Honeychrome Transform
                          objects, built from and saved as parameter dicts.

The Honeycluster plugin's Transforms tab is a TransformInspector too. The 
file name does not end in ``_tab.py``, so the plugin loader does not treat
it as a tab.
"""

from __future__ import annotations

import csv
import math
from copy import deepcopy

import numpy as np

from PySide6.QtCore import QEvent, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QTreeWidget, QTreeWidgetItem, QTreeWidgetItemIterator,
    QVBoxLayout, QWidget,
)

import honeychrome.settings as hc_settings
from honeychrome.controller_components.job_gate import wait_if_busy

__all__ = ['TransformInspector', 'PopulationTransformsPanel', 'TransformSet', 'BiplotTile',
           'SampleSelector', 'split_by_counts',
           'transform_params', 'transform_from_params', 'parks_moore_w',
           'antigen_dash_labels', 'default_population', 'pool_population_events',
           'SKIP_CHANNELS', 'TRANSFORM_TARGET_EVENTS']

SKIP_CHANNELS = frozenset({'ribbon', 'Time', 'event_id'})
TRANSFORM_KEYS = ('id', 'scale_t', 'linear_a', 'logicle_w', 'logicle_m', 'logicle_a',
                  'log_m', 'limits')
_ZOOM_RATE = 1.04
# Events of the chosen population pooled over the samples for display and
# Auto-transform: ample for the 5th percentile of the negative events.
TRANSFORM_TARGET_EVENTS = 30_000
# Auto-transform headroom: W is chosen so the axis reaches about this many
# times the 5th-percentile negative value (W rises by log10(k) / 2), keeping
# the negative tail on scale rather than piled up at the axis edge.
AUTO_W_HEADROOM = 2
# A sample's negative events count towards Auto-transform only when they are
# a population: at least this fraction of its events and (for an estimate of
# its own) at least this many events. Below that, the negatives are mostly
# outliers and their 5th percentile says nothing about the spread at zero.
AUTO_W_MIN_NEGATIVE_FRACTION = 0.01
AUTO_W_MIN_NEGATIVE_EVENTS = 50
# Fewest events read from each sample when many samples share the target.
MIN_EVENTS_PER_SAMPLE = 2_000
# Most events read from one sample while topping up a rare population.
MAX_EVENTS_READ_PER_SAMPLE = 2_000_000

# ---------------------------------------------------------------------------
# Deferred Qt imports: pyqtgraph and the cytometry plot components create Qt
# objects on import, so they are imported on the main thread by
# ensure_qt_imports() (called from each widget's constructor).
# ---------------------------------------------------------------------------
cc = None
pg = None
ZoomAxis = None
NoPanViewBox = None
TransparentGraphicsLayoutWidget = None
InteractiveLabel = None
HelpToggleWidget = None
_qt_imports_done = False


def ensure_qt_imports():
    """Import pyqtgraph, colorcet and the plot components (main thread only)."""
    global cc, pg, ZoomAxis, NoPanViewBox, TransparentGraphicsLayoutWidget, InteractiveLabel
    global HelpToggleWidget, _qt_imports_done
    if _qt_imports_done:
        return
    import colorcet as _cc
    import pyqtgraph as _pg
    from honeychrome.view_components.cytometry_plot_components import (
        ZoomAxis as _ZA, NoPanViewBox as _NPV,
        TransparentGraphicsLayoutWidget as _TGLW, InteractiveLabel as _IL,
    )
    from honeychrome.view_components.help_toggle_widget import HelpToggleWidget as _HTW
    cc, pg = _cc, _pg
    ZoomAxis, NoPanViewBox, TransparentGraphicsLayoutWidget, InteractiveLabel = _ZA, _NPV, _TGLW, _IL
    HelpToggleWidget = _HTW
    _qt_imports_done = True


# ---------------------------------------------------------------------------
# Transform helpers (no Qt)
# ---------------------------------------------------------------------------

def transform_params(transform) -> dict:
    """JSON-safe parameters of a Honeychrome Transform object."""
    out = {}
    for key in TRANSFORM_KEYS:
        value = getattr(transform, key, None)
        if isinstance(value, np.generic):
            value = value.item()
        if key == 'limits' and value is not None:
            value = [float(v) for v in value]
        out[key] = value
    return out


def transform_from_params(params: dict, template=None):
    """A Honeychrome Transform with *params*. *template*, when given, is
    copied first, so anything the parameters do not cover is kept."""
    from honeychrome.controller_components.transform import Transform
    tr = deepcopy(template) if template is not None else Transform()
    for key in ('scale_t', 'linear_a', 'logicle_w', 'logicle_m', 'logicle_a', 'log_m'):
        if params.get(key) is not None:
            setattr(tr, key, params[key])
    limits = params.get('limits')
    tr.set_transform(id=params.get('id', getattr(tr, 'id', None)),
                     limits=list(limits) if limits is not None else list(tr.limits))
    return tr


def negative_reference(arrays) -> float | None:
    """The negative value r of Parks, Roederer & Moore 2006 for one channel,
    with *arrays* one array per sample.

    A sample counts only when its negative events are a population (at
    least AUTO_W_MIN_NEGATIVE_FRACTION of its events): in a channel where
    nearly every event is positive, the few negative events are outliers
    whose 5th percentile can lie a hundred times further out than the
    spread at zero. r is the median over the samples with at least
    AUTO_W_MIN_NEGATIVE_EVENTS negative events of each one's 5th percentile
    of the negative events, so one sample cannot set it; when no sample has
    that many, the 5th percentile of the counted samples' negative events
    pooled, if they reach AUTO_W_MIN_NEGATIVE_EVENTS together. None when
    no sample counts."""
    own, counted = [], []
    for a in arrays:
        a = np.asarray(a, dtype=float)
        a = a[np.isfinite(a)]
        if not len(a):
            continue
        neg = a[a < 0]
        if not len(neg) or len(neg) < AUTO_W_MIN_NEGATIVE_FRACTION * len(a):
            continue
        counted.append(neg)
        if len(neg) >= AUTO_W_MIN_NEGATIVE_EVENTS:
            own.append(float(np.percentile(neg, 5)))
    if own:
        return float(np.median(own))
    if counted and sum(len(n) for n in counted) >= AUTO_W_MIN_NEGATIVE_EVENTS:
        return float(np.percentile(np.concatenate(counted), 5))
    return None


def parks_moore_w(arrays, top: float, decades: float) -> float | None:
    """Logicle width basis for one channel, after Parks, Roederer & Moore
    2006 (Eq. 6): W = (M − log10(T / (k·|r|))) / 2, with r from
    negative_reference(*arrays*) (one array per sample), k =
    AUTO_W_HEADROOM, T the channel's top of scale and M the channel's own
    logicle M (decades). Clamped to [0, M/2]. None when the channel has no
    negative population to set W from."""
    r = negative_reference(arrays)
    if r is None:
        return None
    try:
        w = (decades - math.log10(top / (AUTO_W_HEADROOM * abs(r)))) / 2.0
    except (ValueError, ZeroDivisionError):
        return None
    return max(0.0, min(decades / 2.0, w))


def auto_width_changes(events, counts, channels, transforms: dict) -> tuple[dict, list]:
    """Logicle widths for the channels nobody has set a width for.

    *events* (pooled, untransformed, one column per channel of *channels*)
    and *counts* ({sample: n events}, in pooling order) give the width of
    parks_moore_w for every logicle channel of *transforms* ({channel:
    Transform}) that still has the default width; a width of the user's own
    is left alone. Returns ({channel: transform parameters}, channels
    without a negative population to set the width from)."""
    found, skipped = {}, []
    for i, ch in enumerate(channels):
        tr = transforms.get(ch)
        if tr is None or tr.id != 1 or tr.logicle_w != hc_settings.logicle_w:
            continue
        w = parks_moore_w(split_by_counts(events[:, i], counts), tr.scale_t, tr.logicle_m)
        if w is None:
            skipped.append(ch)
        elif round(w, 3) != tr.logicle_w:
            found[ch] = {**transform_params(tr), 'logicle_w': round(w, 3)}
    return found, skipped


def split_by_counts(events, counts) -> list:
    """Pooled *events* (one column, or rows) split back into one array per
    sample; *counts* is {key: n events} in pooling order."""
    sizes = [int(n) for n in (counts or {}).values()]
    if not sizes or sum(sizes) != len(events):
        return [events]
    return [part for part in np.split(events, np.cumsum(sizes)[:-1]) if len(part)]


def skipped_channels_note(skipped) -> str:
    """Message text naming the channels Auto-transform left unchanged."""
    skipped = list(skipped or [])
    if not skipped:
        return ''
    return ("\n\nLeft unchanged, with no negative population in any sample "
            f"(under {AUTO_W_MIN_NEGATIVE_FRACTION:.0%} of the events below zero): "
            + ", ".join(skipped) + ".")


def antigen_dash_labels(controller) -> dict:
    """{channel: 'Antigen - Channel'}, or the channel name without an antigen."""
    try:
        pnn = controller.experiment.settings.get('unmixed', {}).get('event_channels_pnn') or []
        spectral_model = controller.experiment.process.get('spectral_model') or []
    except (AttributeError, KeyError):
        return {}
    antigen_of = {c.get('label'): (c.get('antigen') or '') for c in spectral_model}
    return {ch: (f"{antigen_of[ch]} - {ch}" if antigen_of.get(ch) else ch) for ch in pnn}


def default_population(gate_names) -> str:
    """The population a transform view opens on: Singlets, else Cells, else
    the root (names matched without regard to case)."""
    names = list(gate_names or [])
    lower = {n.lower(): n for n in names}
    for wanted in ('singlets', 'single cells'):
        if wanted in lower:
            return lower[wanted]
    for n in names:
        if 'singlet' in n.lower():
            return n
    if 'cells' in lower:
        return lower['cells']
    for n in names:
        if 'cells' in n.lower():
            return n
    return 'root'


class TransformSet:
    """A plugin's own axis transforms: {channel: Honeychrome Transform}.

    The objects are edited in place by the views that show them; ``params``
    and ``load`` convert to and from JSON-safe parameter dicts.
    """

    def __init__(self):
        self.objects: dict = {}

    def params(self) -> dict:
        return {ch: transform_params(tr) for ch, tr in self.objects.items()}

    def load(self, params: dict | None, fallback: dict):
        """Rebuild from *params* ({channel: parameter dict}); channels without
        parameters are copied from *fallback* ({channel: Transform}, e.g. the
        experiment's transforms)."""
        params = params or {}
        out = {}
        for ch, tr in (fallback or {}).items():
            if ch in params and params[ch]:
                try:
                    out[ch] = transform_from_params(params[ch], template=tr)
                    continue
                except Exception:
                    pass
            out[ch] = deepcopy(tr)
        for ch, p in params.items():
            if ch not in out and p:
                try:
                    out[ch] = transform_from_params(p)
                except Exception:
                    continue
        self.objects = out

    def set_channel(self, channel: str, params: dict):
        """Replace one channel's transform by *params*, in place."""
        tr = self.objects.get(channel)
        if tr is None:
            self.objects[channel] = transform_from_params(params)
            return
        for key in ('scale_t', 'linear_a', 'logicle_w', 'logicle_m', 'logicle_a', 'log_m'):
            if params.get(key) is not None:
                setattr(tr, key, params[key])
        limits = params.get('limits')
        tr.set_transform(id=params.get('id', tr.id),
                         limits=list(limits) if limits is not None else list(tr.limits))


def _lookup_table():
    """RGBA lookup table of the app's density colour map, zero transparent."""
    try:
        colors = cc.palette[hc_settings.colourmap_name_retrieved]
    except Exception:
        colors = cc.palette['bjy']
    cmap = pg.ColorMap(pos=0.9 * np.linspace(0, 1, len(colors)) ** 2
                       + 0.1 * np.linspace(0, 1, len(colors)), color=colors)
    lut = cmap.getLookupTable(alpha=True)
    lut[0, 3] = 0
    return lut


# ---------------------------------------------------------------------------
# Biplot tile
# ---------------------------------------------------------------------------

class BiplotTile(QWidget):
    """
    A single square biplot tile — heatmap of x_channel vs y_channel.
    x_channel is always the inspector's active channel (set externally).
    y_channel is chosen by clicking the y-axis InteractiveLabel (same
    mechanism as CytometryPlotWidget). Drag the axes to adjust W / zoom,
    exactly as in CytometryPlotWidget.
    """

    # InteractiveLabel.mousePressEvent calls parent_plot.select_plot_on_parent_grid().
    def select_plot_on_parent_grid(self):
        pass

    def __init__(self, rgba_lut, parent_tab, y_channel: str = '', parent=None):
        super().__init__(parent)
        self._parent_tab = parent_tab
        self._y_channel = y_channel
        self._rgba_lut = rgba_lut

        size = hc_settings.cytometry_plot_width_target_retrieved
        self.setMinimumSize(size, size)
        self.setMaximumSize(size, size)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)

        # The y-channel store, driven by the InteractiveLabel click menu.
        self._y_combo = QComboBox()
        self._y_combo.setMaximumHeight(22)
        self._y_combo.setVisible(False)
        self._y_combo.currentTextChanged.connect(self._on_y_changed)
        outer.addWidget(self._y_combo)

        self._gw = TransparentGraphicsLayoutWidget()
        self._gw.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        gl = self._gw.ci.layout
        gl.setHorizontalSpacing(0)
        gl.setVerticalSpacing(0)

        self._label_y = InteractiveLabel('', parent_plot=self, angle=-90, size='9pt')
        self._label_y.leftClickMenuFunction = self._set_y_from_label
        self._gw.addItem(self._label_y, row=0, col=0)

        self._vb = NoPanViewBox()
        self._gw.addItem(self._vb, row=0, col=2)

        self._axis_x = ZoomAxis('bottom', self._vb)
        self._axis_y = ZoomAxis('left', self._vb)
        self._gw.addItem(self._axis_x, row=1, col=2)
        self._gw.addItem(self._axis_y, row=0, col=1)
        self._axis_x.linkToView(self._vb)
        self._axis_y.linkToView(self._vb)

        # x is shared by every tile; the menu routes through the inspector.
        self._label_x = InteractiveLabel('', parent_plot=self, size='9pt')
        self._label_x.leftClickMenuFunction = self._set_x_from_label
        self._gw.addItem(self._label_x, row=2, col=2)

        self._vb.setMouseEnabled(x=False, y=False)
        self._vb.raiseContextMenu = lambda ev: None

        self._img = pg.ImageItem()
        self._img.setLookupTable(rgba_lut)
        self._vb.addItem(self._img)

        self._axis_x.zoom_timer.timeout.connect(lambda: self._parent_tab._apply_tile_zoom(self, 'x'))
        self._axis_y.zoom_timer.timeout.connect(lambda: self._parent_tab._apply_tile_zoom(self, 'y'))

        outer.addWidget(self._gw)

    def _set_y_from_label(self, item_index, _parent):
        channels = [self._y_combo.itemText(i) for i in range(self._y_combo.count())]
        if 0 <= item_index < len(channels):
            self._label_y.leftItemSelected = item_index
            self._y_combo.setCurrentText(channels[item_index])

    def _set_x_from_label(self, item_index, _parent):
        channels = [self._y_combo.itemText(i) for i in range(self._y_combo.count())]
        if 0 <= item_index < len(channels):
            self._parent_tab._set_active_channel_from_tile(channels[item_index])

    def set_channels(self, available: list[str], y_channel: str = ''):
        self._y_combo.blockSignals(True)
        current = y_channel or self._y_combo.currentText()
        self._y_combo.clear()
        self._y_combo.addItems(available)
        if current in available:
            self._y_combo.setCurrentText(current)
        self._y_combo.blockSignals(False)
        self._y_channel = self._y_combo.currentText()

        # Menus show antigen labels; the selection is by index.
        labels = self._parent_tab.channel_labels()
        self._label_y.leftClickMenuItems = [labels.get(ch, ch) for ch in available]
        ch = self._y_combo.currentText()
        self._label_y.leftItemSelected = available.index(ch) if ch in available else 0
        self._label_x.leftClickMenuItems = [labels.get(ch, ch) for ch in available]
        x_ch = self._parent_tab._active_channel
        self._label_x.leftItemSelected = available.index(x_ch) if x_ch in available else 0

    def y_channel(self) -> str:
        return self._y_combo.currentText()

    def set_x_selected(self, x_ch: str):
        """Highlight the inspector's active channel in the x-axis menu."""
        channels = [self._y_combo.itemText(i) for i in range(self._y_combo.count())]
        if x_ch in channels:
            self._label_x.leftItemSelected = channels.index(x_ch)

    def _on_y_changed(self, ch: str):
        self._y_channel = ch
        labels = self._parent_tab.channel_labels()
        self._label_y.setText(labels.get(ch, ch))
        channels = [self._y_combo.itemText(i) for i in range(self._y_combo.count())]
        if ch in channels:
            self._label_y.leftItemSelected = channels.index(ch)
        self._parent_tab._configure_tile_axes(self)
        self._parent_tab._draw_tile(self)

    def configure_axes(self, tr_x, tr_y, x_label: str = '', y_label: str = ''):
        """Apply transform ticks/limits and axis labels (ticks before ranges,
        so real-value labels appear at once)."""
        if x_label:
            self._label_x.setText(x_label)
        if y_label:
            self._label_y.setText(y_label)
            self._y_channel = y_label

        if tr_x.ticks:
            self._axis_x.setTicks(tr_x.ticks())
        self._axis_x.zoomZero = tr_x.zero
        self._axis_x.fullRange = (0, 1.1)
        self._axis_x.limits = tuple(tr_x.limits)
        self._vb.setXRange(tr_x.limits[0], tr_x.limits[1], padding=0)

        if tr_y.ticks:
            self._axis_y.setTicks(tr_y.ticks())
        self._axis_y.zoomZero = tr_y.zero
        self._axis_y.fullRange = (0, 1.1)
        self._axis_y.limits = tuple(tr_y.limits)
        self._vb.setYRange(tr_y.limits[0], tr_y.limits[1], padding=0)

    def draw(self, heatmap, tr_x, tr_y):
        from PySide6.QtCore import QRectF
        self._img.setImage(heatmap)
        self._img.setRect(QRectF(tr_x.limits[0], tr_y.limits[0],
                                 tr_x.limits[1] - tr_x.limits[0],
                                 tr_y.limits[1] - tr_y.limits[0]))

    def clear(self):
        self._img.clear()


# ---------------------------------------------------------------------------
# Inspector
# ---------------------------------------------------------------------------

class TransformInspector(QWidget):
    """
    Channel list, 1-D histogram and biplots of a set of transforms.

    The transforms (``self._transforms``, {channel: Transform}) are edited
    in place. Subclasses supply the events (``self._raw_data``, {channel:
    array}), widgets above the toolbar (``_build_selection``), extra toolbar
    buttons (``_extend_toolbar``), the events used by Auto-transform
    (``auto_transform_data``) and what follows a change
    (``_on_transform_edited``, which by default emits
    ``transformsChanged(channel, parameters before)``).
    """

    transformsChanged = Signal(str, object)

    _XFORM_LABELS = {0: 'Linear', 1: 'Logicle', 2: 'Log', 'default': 'Default'}

    # True where the panel fills its page with no scroll area around it, so
    # its help text needs its own scroll area (HelpToggleWidget scrolling).
    _HELP_SCROLLS = False

    def __init__(self, controller, help_text: str = '', parent=None):
        super().__init__(parent)
        ensure_qt_imports()
        self.controller = controller
        self._help_text = help_text
        self._active_channel: str | None = None
        self._transforms: dict = {}
        self._raw_data: dict = {}
        self._pnn: list[str] = []

        # Redraws 200 ms after the last change.
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(200)
        self._redraw_timer.timeout.connect(self._redraw_plots)

        self._rgba_lut = _lookup_table()
        self._build_ui()

    # -- hooks ------------------------------------------------------------

    def _build_selection(self, layout: QVBoxLayout):
        """Add widgets above the toolbar (e.g. the population or gates shown)."""

    def _extend_toolbar(self, toolbar: QHBoxLayout):
        """Add buttons at the start of the toolbar."""

    def channel_labels(self) -> dict:
        return antigen_dash_labels(self.controller)

    def auto_transform_data(self):
        """({channel: [arrays]}, description of their source) for
        Auto-transform, or (None, '') when there is nothing to use."""
        if not self._raw_data:
            return None, ''
        return {ch: [arr] for ch, arr in self._raw_data.items()}, "the events shown"

    def _on_transform_edited(self, channel: str, tr, before: dict):
        """A channel's transform changed (axis drag, Auto-transform, CSV)."""
        self.transformsChanged.emit(channel, before)

    def _after_auto_transform(self, n_updated: int, source_note: str, skipped=()):
        QMessageBox.information(
            self, "Auto-Transform",
            f"W set for {n_updated} logicle channel(s) from {source_note} "
            "(Parks, Roederer & Moore: from the 5th percentile of the negative events)."
            + skipped_channels_note(skipped))

    def _available_channels(self) -> list[str]:
        """Channels offered in the biplot menus, in the channel list's order."""
        return self._channel_order()

    def _default_channels(self) -> list[str]:
        """Channels to show first, in order: the first is selected in the
        channel list and the first biplot plots the first two. Empty keeps the
        channel list's own order."""
        return []

    # -- UI ---------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)
        if self._help_text:
            self.help_widget = HelpToggleWidget(text=self._help_text, scrolling=self._HELP_SCROLLS)
            outer.addWidget(self.help_widget)

        # Selection, controls and plots flow down the left; the channel list
        # sits at full height on the right.
        body = QHBoxLayout()
        body.setSpacing(8)
        outer.addLayout(body, stretch=1)
        main_col = QVBoxLayout()
        main_col.setSpacing(6)
        body.addLayout(main_col, stretch=1)

        self._build_selection(main_col)

        toolbar = QHBoxLayout()
        self._extend_toolbar(toolbar)
        self.auto_btn = QPushButton("✦ Auto-transform (all channels)")
        self.auto_btn.setToolTip(
            "Set the logicle width basis W of every logicle channel from the events "
            "(Parks, Roederer & Moore 2006).")
        self.auto_btn.clicked.connect(self._auto_transform_all)
        toolbar.addWidget(self.auto_btn)
        self.save_csv_btn = QPushButton("⬇ Save CSV")
        self.save_csv_btn.setToolTip("Export the transform parameters to a CSV file.\n"
                                     "Columns: channel, id, T, W, M, A")
        self.save_csv_btn.clicked.connect(self._save_transforms_csv)
        toolbar.addWidget(self.save_csv_btn)
        self.load_csv_btn = QPushButton("⬆ Load CSV")
        self.load_csv_btn.setToolTip(
            "Import transform parameters from a CSV file.\n"
            "Channel names are validated against the current experiment.\n"
            "Unrecognised channels are skipped; missing channels keep their\n"
            "current parameters.")
        self.load_csv_btn.clicked.connect(self._load_transforms_csv)
        toolbar.addWidget(self.load_csv_btn)
        toolbar.addStretch()
        main_col.addLayout(toolbar)

        plots_scroll = QScrollArea()
        plots_scroll.setWidgetResizable(True)
        plots_scroll.setFrameShape(QFrame.NoFrame)
        plots_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.plots_widget = QWidget()
        self.plots_layout = QVBoxLayout(self.plots_widget)
        self.plots_layout.setContentsMargins(0, 0, 0, 0)
        self.plots_layout.setSpacing(8)
        plots_scroll.setWidget(self.plots_widget)
        main_col.addWidget(plots_scroll, stretch=1)

        channels_col = QVBoxLayout()
        channels_col.setContentsMargins(0, 0, 0, 0)
        channels_col.addWidget(QLabel("Channels"))
        self.channel_list = QListWidget()
        self.channel_list.setWhatsThis('The channels. Click one to see its histogram and adjust its scale.')
        self.channel_list.setFixedWidth(180)
        self.channel_list.currentItemChanged.connect(self._on_channel_item_changed)
        channels_col.addWidget(self.channel_list, stretch=1)
        self.xform_type_label = QLabel("—")
        self.xform_type_label.setStyleSheet("font-style: italic; color: grey; padding: 4px;")
        channels_col.addWidget(self.xform_type_label)
        body.addLayout(channels_col)

        # 1-D histogram, built once and updated in place.
        self.plots_layout.addWidget(QLabel("1-D Histogram  (drag axis to adjust transform)"))
        self._hist_gw = TransparentGraphicsLayoutWidget()
        self._hist_gw.setWhatsThis(
            'Histogram of the selected channel. Drag the lower part of the axis to change the width of the region'
            ' around zero, and the upper part to change the range. The negative population should be one even '
            'peak around zero.')
        self._hist_gw.setMinimumHeight(180)
        self._hist_gw.setMaximumHeight(280)
        self._hist_gw.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        gl = self._hist_gw.ci.layout
        gl.setHorizontalSpacing(0)
        gl.setVerticalSpacing(0)
        self._hist_vb = NoPanViewBox()
        self._hist_vb.enableAutoRange(axis=self._hist_vb.YAxis, enable=True)
        self._hist_gw.addItem(self._hist_vb, row=0, col=1)
        self._hist_axis_x = ZoomAxis('bottom', self._hist_vb)
        self._hist_axis_y = ZoomAxis('left', self._hist_vb)
        self._hist_gw.addItem(self._hist_axis_x, row=1, col=1)
        self._hist_gw.addItem(self._hist_axis_y, row=0, col=0)
        self._hist_axis_x.linkToView(self._hist_vb)
        self._hist_axis_y.linkToView(self._hist_vb)
        self._hist_vb.setMouseEnabled(x=False, y=False)
        self._hist_vb.raiseContextMenu = lambda ev: None
        self._hist_curve = pg.PlotDataItem(stepMode='center', fillLevel=0,
                                           brush=(100, 100, 250, 150))
        self._hist_vb.addItem(self._hist_curve)
        self._hist_axis_x.zoom_timer.timeout.connect(self._apply_hist_zoom)
        self._hist_axis_y.zoom_timer.timeout.connect(lambda: None)  # y auto-ranges
        self.plots_layout.addWidget(self._hist_gw)

        # Biplots: x is the active channel; y is chosen per tile.
        biplot_header = QHBoxLayout()
        biplot_header.addWidget(QLabel("Biplots  (drag axes to adjust transforms)"))
        biplot_header.addStretch()
        add_btn = QPushButton("＋ Add biplot")
        add_btn.setToolTip('Add a plot of this channel against another one.')
        add_btn.setFixedHeight(24)
        add_btn.clicked.connect(self._add_biplot)
        biplot_header.addWidget(add_btn)
        remove_btn = QPushButton("－ Remove last")
        remove_btn.setToolTip('Remove the last plot.')
        remove_btn.setFixedHeight(24)
        remove_btn.clicked.connect(self._remove_biplot)
        biplot_header.addWidget(remove_btn)
        self.plots_layout.addLayout(biplot_header)

        self._biplot_scroll = QScrollArea()
        self._biplot_scroll.setWidgetResizable(True)
        self._biplot_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._biplot_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._biplot_scroll.setMinimumHeight(hc_settings.cytometry_plot_width_target_retrieved + 40)
        self._biplot_scroll.setMaximumHeight(2 * hc_settings.cytometry_plot_width_target_retrieved + 50)
        self._biplot_container = QWidget()
        self._biplot_grid = QGridLayout(self._biplot_container)
        self._biplot_grid.setContentsMargins(0, 0, 0, 0)
        self._biplot_grid.setSpacing(4)
        self._biplot_scroll.setWidget(self._biplot_container)
        self.plots_layout.addWidget(self._biplot_scroll)

        # Tiles reflow when the viewport width changes (debounced).
        self._tile_relayout_timer = QTimer(self)
        self._tile_relayout_timer.setSingleShot(True)
        self._tile_relayout_timer.setInterval(150)
        self._tile_relayout_timer.timeout.connect(self._relayout_tiles)
        self._biplot_scroll.viewport().installEventFilter(self)

        self._biplot_tiles: list[BiplotTile] = []
        self.plots_layout.addStretch()

    # -- channels ---------------------------------------------------------

    def _channel_order(self) -> list[str]:
        """Channels in the cytometer's PNN order, then any others."""
        pnn_order = [ch for ch in self._pnn if ch in self._transforms and ch not in SKIP_CHANNELS]
        rest = [ch for ch in self._transforms if ch not in SKIP_CHANNELS and ch not in pnn_order]
        return pnn_order + rest

    def show_channels(self):
        """Fill the channel list and the tiles' menus, keeping the selection."""
        channels = self._channel_order()
        self.channel_list.blockSignals(True)
        prev = self.channel_list.currentItem()
        prev_channel = prev.data(Qt.UserRole) if prev else None
        self.channel_list.clear()
        labels = self.channel_labels()
        for ch in channels:
            item = QListWidgetItem(labels.get(ch, ch))
            item.setData(Qt.UserRole, ch)
            self.channel_list.addItem(item)
        self.channel_list.blockSignals(False)
        if not self._biplot_tiles:
            self._add_biplot()
        for tile in self._biplot_tiles:
            tile.set_channels(channels)
        restored = False
        if prev_channel and prev_channel in channels:
            for i in range(self.channel_list.count()):
                if self.channel_list.item(i).data(Qt.UserRole) == prev_channel:
                    self.channel_list.setCurrentRow(i)
                    restored = True
                    break
        if not restored and channels:
            first = next((ch for ch in self._default_channels() if ch in channels), channels[0])
            self.channel_list.setCurrentRow(channels.index(first))

    def _on_channel_item_changed(self, current, previous):
        channel = current.data(Qt.UserRole) if current else None
        self._on_channel_selected(channel)

    def _on_channel_selected(self, channel: str):
        if not channel or channel not in self._transforms:
            return
        self._active_channel = channel
        tr = self._transforms[channel]
        self.xform_type_label.setText(self._XFORM_LABELS.get(tr.id, str(tr.id)))
        self._configure_hist_axes()
        self._configure_tile_axes_all()
        self._schedule_redraw()

    def _set_active_channel_from_tile(self, channel: str):
        """A tile's x-axis label was clicked: select that channel in the list."""
        for i in range(self.channel_list.count()):
            if self.channel_list.item(i).data(Qt.UserRole) == channel:
                self.channel_list.setCurrentRow(i)
                return

    # -- tiles -----------------------------------------------------------

    def eventFilter(self, obj, event):
        if obj is self._biplot_scroll.viewport() and event.type() == QEvent.Resize:
            if event.oldSize().width() != event.size().width():
                self._tile_relayout_timer.start()
        return super().eventFilter(obj, event)

    def _relayout_tiles(self):
        """Place the tiles in the grid, wrapping to the available width."""
        for i in range(self._biplot_grid.count()):
            item = self._biplot_grid.itemAt(i)
            if item and item.widget():
                self._biplot_grid.removeWidget(item.widget())
        tile_size = hc_settings.cytometry_plot_width_target_retrieved
        available_w = self._biplot_scroll.viewport().width() or (tile_size + 4)
        cols = max(1, available_w // (tile_size + 4))
        for n, tile in enumerate(self._biplot_tiles):
            row, col = divmod(n, cols)
            self._biplot_grid.addWidget(tile, row, col)
        n_rows = max(1, (len(self._biplot_tiles) + cols - 1) // cols) if self._biplot_tiles else 1
        self._biplot_scroll.setMinimumHeight(min(n_rows, 2) * (tile_size + 30) + 10)

    def _add_biplot(self):
        available = self._available_channels()
        preferred = [ch for ch in self._default_channels() if ch in available]
        channels = preferred + [ch for ch in available if ch not in preferred]
        used_y = {t.y_channel() for t in self._biplot_tiles}
        x_ch = self._active_channel or (channels[0] if channels else '')
        candidates = [ch for ch in channels if ch != x_ch and ch not in used_y]
        default_y = candidates[0] if candidates else (
            channels[1] if len(channels) > 1 else (channels[0] if channels else ''))
        tile = BiplotTile(self._rgba_lut, parent_tab=self)
        tile.set_channels(available, y_channel=default_y)
        self._biplot_tiles.append(tile)
        self._relayout_tiles()
        self._configure_tile_axes(tile)
        self._draw_tile(tile)

    def _remove_biplot(self):
        if not self._biplot_tiles:
            return
        tile = self._biplot_tiles.pop()
        self._biplot_grid.removeWidget(tile)
        tile.deleteLater()
        self._relayout_tiles()

    def _configure_tile_axes(self, tile: BiplotTile):
        x_ch = self._active_channel
        y_ch = tile.y_channel()
        if not x_ch or not y_ch or x_ch not in self._transforms or y_ch not in self._transforms:
            return
        labels = self.channel_labels()
        tile.configure_axes(self._transforms[x_ch], self._transforms[y_ch],
                            x_label=labels.get(x_ch, x_ch), y_label=labels.get(y_ch, y_ch))
        tile.set_x_selected(x_ch)

    def _configure_tile_axes_all(self):
        for tile in self._biplot_tiles:
            self._configure_tile_axes(tile)

    def _configure_hist_axes(self):
        """Ticks and limits of the histogram's x-axis (ticks before range)."""
        ch = self._active_channel
        if not ch or ch not in self._transforms:
            return
        tr = self._transforms[ch]
        if tr.ticks is None:
            return
        ticks = tr.ticks()
        if ticks:
            self._hist_axis_x.setTicks(ticks)
        self._hist_axis_x.zoomZero = tr.zero
        self._hist_axis_x.fullRange = (0, 1.1)
        self._hist_axis_x.limits = tuple(tr.limits)
        self._hist_vb.setXRange(tr.limits[0], tr.limits[1], padding=0)

    def _draw_tile(self, tile: BiplotTile):
        x_ch = self._active_channel
        y_ch = tile.y_channel()
        if (not x_ch or not y_ch or x_ch == y_ch
                or x_ch not in self._transforms or y_ch not in self._transforms
                or x_ch not in self._raw_data or y_ch not in self._raw_data):
            tile.clear()
            return
        tr_x, tr_y = self._transforms[x_ch], self._transforms[y_ch]
        try:
            heatmap, _, _ = np.histogram2d(self._raw_data[x_ch], self._raw_data[y_ch],
                                           bins=[tr_x.scale, tr_y.scale])
        except Exception:
            tile.clear()
            return
        try:
            cutoff = hc_settings.density_cutoff_retrieved
        except Exception:
            cutoff = 1
        heatmap[heatmap < cutoff] = 0
        tile.draw(heatmap, tr_x, tr_y)

    # -- axis drags -------------------------------------------------------

    def _zoom(self, axis, vb, tr, axis_name: str, set_range) -> bool:
        """Apply a pending axis drag to *tr*; True when it was applied."""
        if axis._pending_delta == 0:
            return False
        step = axis._pending_delta
        axis._pending_delta = 0
        if abs(step) < 1:
            return False
        factor = (1 / _ZOOM_RATE) if step > 0 else _ZOOM_RATE
        if axis_name == 'y':
            factor = 1 / factor
        idx = 0 if axis_name == 'x' else 1
        vmin, vmax = vb.viewRange()[idx]
        if axis.initial_pos:
            mapped = vb.mapToView(axis.initial_pos)
            map_pos = mapped.x() if axis_name == 'x' else mapped.y()
        else:
            map_pos = 0.5
        if tr.id == 1 and map_pos < 0.5 * vmax:
            w_step = hc_settings.logicle_w_drag_step if factor < 1 else -hc_settings.logicle_w_drag_step
            tr.logicle_w = min(tr.logicle_m / 2.0, max(0.0, tr.logicle_w + w_step))
            tr.set_transform()
        else:
            new_max = (vmax - axis.zoomZero) * factor + axis.zoomZero
            new_min = (vmin - axis.zoomZero) * factor + axis.zoomZero
            if new_max < axis.fullRange[1] * 1.01:
                set_range(new_min, new_max, padding=0)
            axis.limits = (new_min, new_max)
            tr.set_transform(limits=list(axis.limits))
        axis.zoomZero = tr.zero
        if tr.ticks:
            axis.setTicks(tr.ticks())
        return True

    def _apply_tile_zoom(self, tile: BiplotTile, axis_name: str):
        """Axis drag on a tile — as CytometryPlotWidget.apply_zoom."""
        if axis_name == 'x':
            axis, channel, set_range = tile._axis_x, self._active_channel, tile._vb.setXRange
        else:
            axis, channel, set_range = tile._axis_y, tile.y_channel(), tile._vb.setYRange
        if not channel or channel not in self._transforms:
            axis._pending_delta = 0
            return
        tr = self._transforms[channel]
        before = transform_params(tr)
        if not self._zoom(axis, tile._vb, tr, axis_name, set_range):
            return
        for other in self._biplot_tiles:
            if other is not tile:
                self._configure_tile_axes(other)
        if channel == self._active_channel:
            self._configure_hist_axes()
        self._on_transform_edited(channel, tr, before)
        self._schedule_redraw()

    def _apply_hist_zoom(self):
        ch = self._active_channel
        if not ch or ch not in self._transforms:
            self._hist_axis_x._pending_delta = 0
            return
        tr = self._transforms[ch]
        before = transform_params(tr)
        if not self._zoom(self._hist_axis_x, self._hist_vb, tr, 'x', self._hist_vb.setXRange):
            return
        self._on_transform_edited(ch, tr, before)
        self._configure_tile_axes_all()
        self._schedule_redraw()

    # -- drawing ----------------------------------------------------------

    def _schedule_redraw(self):
        self._redraw_timer.start()

    def _redraw_plots(self):
        self._draw_histogram()
        for tile in self._biplot_tiles:
            self._draw_tile(tile)

    def _draw_histogram(self):
        ch = self._active_channel
        if not ch or ch not in self._transforms or ch not in self._raw_data:
            self._hist_curve.setData([], [])
            return
        tr = self._transforms[ch]
        try:
            count, _ = np.histogram(self._raw_data[ch], bins=tr.scale)
        except Exception:
            self._hist_curve.setData([], [])
            return
        self._hist_curve.setData(tr.step_scale, count)
        self._configure_hist_axes()

    def redraw_all(self):
        """Axes, histogram and tiles after the transforms were replaced."""
        if self._active_channel in self._transforms:
            tr = self._transforms[self._active_channel]
            self.xform_type_label.setText(self._XFORM_LABELS.get(tr.id, str(tr.id)))
        self._configure_hist_axes()
        self._configure_tile_axes_all()
        self._schedule_redraw()

    # -- CSV --------------------------------------------------------------

    def _save_transforms_csv(self):
        """Write channel, id, T, W, M, A for every channel (id: 0 linear,
        1 logicle, 2 log)."""
        if not self._transforms:
            QMessageBox.information(self, "Save Transforms", "No transforms loaded yet.")
            return
        default_dir = str(getattr(self.controller, 'experiment_dir', ''))
        path, _ = QFileDialog.getSaveFileName(self, "Save Transforms CSV", default_dir,
                                              "CSV files (*.csv);;All files (*)")
        if not path:
            return
        if not path.lower().endswith('.csv'):
            path += '.csv'
        rows = [{'channel': ch, 'id': tr.id, 'T': tr.scale_t, 'W': round(tr.logicle_w, 6),
                 'M': round(tr.logicle_m, 6), 'A': round(tr.logicle_a, 6)}
                for ch, tr in self._transforms.items() if ch not in SKIP_CHANNELS]
        try:
            with open(path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['channel', 'id', 'T', 'W', 'M', 'A'])
                writer.writeheader()
                writer.writerows(rows)
            QMessageBox.information(self, "Save Transforms", f"Saved {len(rows)} channels to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def _load_transforms_csv(self):
        """Read transform parameters from a CSV file (columns channel and W
        required; T, M, A and id optional). Unknown channels are reported
        and skipped; W is clamped to [0, M/2]."""
        default_dir = str(getattr(self.controller, 'experiment_dir', ''))
        path, _ = QFileDialog.getOpenFileName(self, "Load Transforms CSV", default_dir,
                                              "CSV files (*.csv);;All files (*)")
        if not path:
            return
        try:
            with open(path, newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Could not read CSV:\n{e}")
            return
        if not rows:
            QMessageBox.warning(self, "Load Transforms", "CSV file is empty.")
            return
        required = {'channel', 'W'}
        if not required.issubset(set(rows[0].keys())):
            QMessageBox.critical(self, "Load Transforms",
                                 f"CSV must contain at least columns: {sorted(required)}\n"
                                 f"Found: {sorted(rows[0].keys())}")
            return
        updated, skipped_unknown, skipped_invalid = [], [], []
        for row in rows:
            ch = (row.get('channel') or '').strip()
            if not ch:
                continue
            if ch not in self._transforms:
                skipped_unknown.append(ch)
                continue
            tr = self._transforms[ch]
            before = transform_params(tr)
            try:
                w = float(row['W'])
            except (ValueError, KeyError):
                skipped_invalid.append(f"{ch} (W invalid)")
                continue
            if (row.get('T') or '').strip():
                try:
                    t = float(row['T'])
                    if t > 0:
                        tr.scale_t = t
                except ValueError:
                    pass
            if (row.get('M') or '').strip():
                try:
                    m = float(row['M'])
                    if m > 0:
                        tr.logicle_m = m
                except ValueError:
                    pass
            if (row.get('A') or '').strip():
                try:
                    tr.logicle_a = float(row['A'])
                except ValueError:
                    pass
            if (row.get('id') or '').strip():
                try:
                    tr.id = int(row['id'])
                except ValueError:
                    pass
            tr.logicle_w = round(max(0.0, min(tr.logicle_m / 2.0, w)), 6)
            try:
                tr.set_transform()
            except Exception as e:
                skipped_invalid.append(f"{ch} (set_transform failed: {e})")
                continue
            self._on_transform_edited(ch, tr, before)
            updated.append(ch)
        parts = [f"Updated {len(updated)} channel(s)."]
        if skipped_unknown:
            parts.append(f"\nSkipped {len(skipped_unknown)} unrecognised channel(s):\n"
                         + ", ".join(skipped_unknown[:10]) + (" …" if len(skipped_unknown) > 10 else ""))
        if skipped_invalid:
            parts.append(f"\nSkipped {len(skipped_invalid)} invalid row(s):\n"
                         + ", ".join(skipped_invalid[:10]))
        QMessageBox.information(self, "Load Transforms", "".join(parts))
        if updated:
            self.redraw_all()

    # -- Auto-transform ---------------------------------------------------

    def _auto_transform_all(self):
        """Set W of every logicle channel from auto_transform_data()."""
        data, source_note = self.auto_transform_data()
        if data is None:
            return
        n_updated = 0
        skipped = []
        QApplication.setOverrideCursor(Qt.BusyCursor)
        QApplication.processEvents()
        try:
            for ch, tr in self._transforms.items():
                if tr.id != 1:
                    continue
                arrays = data.get(ch) or []
                if not arrays:
                    continue
                w = parks_moore_w(arrays, tr.scale_t, tr.logicle_m)
                if w is None:
                    skipped.append(ch)
                    continue
                before = transform_params(tr)
                tr.logicle_w = round(w, 3)
                tr.set_transform()
                self._on_transform_edited(ch, tr, before)
                n_updated += 1
            self.redraw_all()
        finally:
            QApplication.restoreOverrideCursor()
        self._after_auto_transform(n_updated, source_note, skipped)


# ---------------------------------------------------------------------------
# Sample selection
# ---------------------------------------------------------------------------

def _sample_display_names(controller) -> dict:
    """{sample key: display name} of every sample in the experiment."""
    try:
        return dict(controller.experiment.samples.get('all_samples') or {})
    except AttributeError:
        return {}


class SampleSelectorDialog(QDialog):
    """The experiment's samples as a ticked tree grouped by folder.

    Ticking a folder ticks every sample in it. All, None and Invert act on
    the samples shown (after the name filter). Use the default returns an
    empty selection, which the host reads as its own default samples."""

    def __init__(self, keys, names: dict, selected, default_label: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Samples")
        self.resize(560, 640)
        self._use_default = False
        selected = set(selected or [])
        layout = QVBoxLayout(self)

        self.filter_edit = QLineEdit()
        self.filter_edit.setToolTip('Show only the samples whose name or folder contains this text.')
        self.filter_edit.setPlaceholderText("Filter by name or folder")
        self.filter_edit.textChanged.connect(self._apply_filter)
        layout.addWidget(self.filter_edit)

        buttons = QHBoxLayout()
        for text, fn in (("All", lambda: self._set_shown(True)),
                         ("None", lambda: self._set_shown(False)),
                         ("Invert", self._invert_shown)):
            b = QPushButton(text)
            b.setToolTip({'All': 'Tick every sample shown.', 'None': 'Untick every sample shown.',
                          'Invert': 'Swap ticked and unticked among the samples shown.'}[text])
            b.clicked.connect(fn)
            buttons.addWidget(b)
        buttons.addStretch()
        layout.addLayout(buttons)

        self.tree = QTreeWidget()
        self.tree.setWhatsThis('Tick the samples to use. Ticking a folder ticks all its samples.')
        self.tree.setHeaderHidden(True)
        self.tree.itemChanged.connect(self._update_count)
        layout.addWidget(self.tree, stretch=1)
        self._fill(list(keys), names, selected)

        self.lbl_count = QLabel()
        layout.addWidget(self.lbl_count)
        self._update_count()

        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        default_btn = box.addButton(f"Use the default ({default_label})",
                                    QDialogButtonBox.ResetRole)
        default_btn.clicked.connect(self._on_default)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout.addWidget(box)

    def _fill(self, keys, names, selected):
        parts = [str(k).replace('\\', '/').split('/') for k in keys]
        # Folders shared by every sample (e.g. Raw/) add nothing.
        common = 0
        while parts and all(len(p) > common + 1 for p in parts) and \
                len({p[common] for p in parts}) == 1:
            common += 1
        self.tree.blockSignals(True)
        folders = {}
        for key, p in zip(keys, parts):
            parent = self.tree.invisibleRootItem()
            path = ()
            for part in p[common:-1]:
                path += (part,)
                if path not in folders:
                    item = QTreeWidgetItem(parent, [part])
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
                    item.setCheckState(0, Qt.Unchecked)
                    folders[path] = item
                parent = folders[path]
            leaf = QTreeWidgetItem(parent, [names.get(key) or p[-1].rsplit('.', 1)[0]])
            leaf.setData(0, Qt.UserRole, key)
            leaf.setFlags((leaf.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsAutoTristate)
            leaf.setCheckState(0, Qt.Checked if key in selected else Qt.Unchecked)
        self.tree.expandAll()
        self.tree.blockSignals(False)

    def _leaves(self):
        it = QTreeWidgetItemIterator(self.tree)
        while it.value():
            item = it.value()
            if item.data(0, Qt.UserRole) is not None:
                yield item
            it += 1

    def _apply_filter(self, text: str):
        text = text.strip().lower()
        for leaf in self._leaves():
            path = []
            item = leaf
            while item is not None:
                path.append(item.text(0).lower())
                item = item.parent()
            leaf.setHidden(bool(text) and not any(text in p for p in path))
        # Folders with nothing shown are hidden too.
        it = QTreeWidgetItemIterator(self.tree)
        folders = []
        while it.value():
            if it.value().data(0, Qt.UserRole) is None:
                folders.append(it.value())
            it += 1
        for folder in reversed(folders):
            folder.setHidden(all(folder.child(i).isHidden()
                                 for i in range(folder.childCount())))

    def _set_shown(self, on: bool):
        state = Qt.Checked if on else Qt.Unchecked
        for leaf in self._leaves():
            if not leaf.isHidden():
                leaf.setCheckState(0, state)

    def _invert_shown(self):
        for leaf in self._leaves():
            if not leaf.isHidden():
                leaf.setCheckState(0, Qt.Unchecked if leaf.checkState(0) == Qt.Checked
                                   else Qt.Checked)

    def _update_count(self, *_args):
        leaves = list(self._leaves())
        n = sum(1 for leaf in leaves if leaf.checkState(0) == Qt.Checked)
        self.lbl_count.setText(f"{n} of {len(leaves)} sample(s) ticked")

    def _on_default(self):
        self._use_default = True
        self.accept()

    def selected(self) -> list:
        """Ticked sample keys in experiment order; [] for the default."""
        if self._use_default:
            return []
        return [leaf.data(0, Qt.UserRole) for leaf in self._leaves()
                if leaf.checkState(0) == Qt.Checked]


class SampleSelector(QWidget):
    """A button naming the samples in use, which opens SampleSelectorDialog.

    An empty selection means the host's default samples (*default_label*
    describes them). changed(list) is emitted with the new selection."""

    changed = Signal(list)

    def __init__(self, controller, default_label: str, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._default_label = default_label
        self._keys: list = []
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.button = QPushButton()
        self.button.setToolTip(
            "Choose the samples whose events are pooled: tick samples or whole "
            "folders, or use the default.")
        self.button.clicked.connect(self._open)
        row.addWidget(self.button)
        self._update_label()

    def available(self) -> list:
        """Every sample key of the experiment, controls included."""
        from honeychrome.controller_components.sample_loader import analysis_sample_keys
        try:
            return list(analysis_sample_keys(self.controller, include_controls=True))
        except AttributeError:
            return []

    def keys(self) -> list:
        """The ticked samples still in the experiment; [] for the default."""
        available = set(self.available())
        return [k for k in self._keys if k in available]

    def set_default_label(self, label: str):
        self._default_label = label
        self._update_label()

    def set_keys(self, keys, emit: bool = False):
        self._keys = [str(k) for k in (keys or [])]
        self._update_label()
        if emit:
            self.changed.emit(list(self._keys))

    def _update_label(self):
        keys = self.keys()
        if not keys:
            self.button.setText(f"Samples: default ({self._default_label}) ▾")
        else:
            self.button.setText(f"Samples: {len(keys)} of {len(self.available())} ▾")

    def _open(self):
        dialog = SampleSelectorDialog(self.available(), _sample_display_names(self.controller),
                                      self.keys(), self._default_label, parent=self)
        if dialog.exec() == QDialog.Accepted:
            new = dialog.selected()
            if new != self.keys():
                self.set_keys(new, emit=True)


# ---------------------------------------------------------------------------
# Population view for the gating plugins
# ---------------------------------------------------------------------------

def pool_population_events(experiment_dir, keys, snap, gating, pnn, gates,
                           target: int = TRANSFORM_TARGET_EVENTS, seed: int = 42,
                           max_read: int = MAX_EVENTS_READ_PER_SAMPLE,
                           min_share: int = MIN_EVENTS_PER_SAMPLE):
    """About *target* events of a population, pooled evenly over samples.

    Each sample is read with an equal share of *target* (at least
    *min_share*, so many samples still give each one enough events) as its
    event cap
    (only those events are read from the file; see
    ``sample_loader.load_unmixed``), unmixed and gated with its own gates.
    A sample whose share of the population falls short is read again with
    a cap raised from the fraction it showed (at most *max_read* events),
    so a small population still reaches its share where the file holds
    enough events. Worker-safe.

    keys   : sample keys (paths relative to *experiment_dir*).
    snap   : unmixing snapshot (``sample_loader.snapshot_unmix_state``).
    gating : ``SampleGating``, or None to keep every event.
    pnn    : unmixed channel names, in column order.
    gates  : gate names whose union is kept; None, [] or ['root'] keeps all.

    Returns (events, {key: n_events}) with the events as float32.
    """
    from honeychrome.controller_components.sample_loader import load_unmixed

    keys = [str(k) for k in keys]
    gates = [g for g in (gates or []) if g != 'root']
    share = max(1, int(min_share), int(math.ceil(target / max(len(keys), 1))))

    def _load(key, cap):
        out = load_unmixed(experiment_dir, key, snap, max_events=cap, seed=seed)
        events = np.asarray(out['unmixed'], dtype=np.float32)
        n_read = len(events)
        if gates and gating is not None:
            events = events[gating.population_mask(key, events, list(pnn), list(gates))]
        return events, n_read, int(out['n_events_kept'])

    chunks, counts = {}, {}
    for key in keys:
        events, n_read, n_kept = _load(key, share)
        if len(events) < share and n_read < n_kept:
            fraction = len(events) / max(n_read, 1)
            wanted = int(math.ceil(1.2 * share / fraction)) if fraction > 0 else max_read
            cap = min(max(wanted, n_read + 1), max_read, n_kept)
            if cap > n_read:
                events, _n_read, _n_kept = _load(key, cap)
                if len(events) > share:
                    keep = (np.arange(share, dtype=np.int64) * len(events)) // share
                    events = events[keep]
        chunks[key] = events
        counts[key] = int(len(events))
    pooled = (np.concatenate(list(chunks.values()), axis=0) if chunks
              else np.empty((0, len(pnn)), dtype=np.float32))
    return pooled, counts


class _PopulationLoader(QThread):
    """Load, unmix and gate a few samples; emits finished(ok, message,
    (events, n_per_sample)) with the events of one population pooled
    (see pool_population_events)."""

    finished = Signal(bool, str, object)

    def __init__(self, experiment_dir, keys, snapshot, gating, pnn, population, target,
                 seed: int = 42, parent=None):
        super().__init__(parent)
        self._dir = experiment_dir
        self._keys = list(keys)
        self._snap = snapshot
        self._gating = gating
        self._pnn = list(pnn)
        self._population = population
        self._target = int(target)
        self._seed = int(seed)

    def run(self):
        try:
            gates = [self._population] if self._population else []
            out = pool_population_events(self._dir, self._keys, self._snap, self._gating,
                                         self._pnn, gates, target=self._target, seed=self._seed)
            self.finished.emit(True, '', out)
        except Exception as exc:
            self.finished.emit(False, str(exc), None)


class PopulationTransformsPanel(TransformInspector):
    """Transforms of a gating plugin, shown on one population.

    The population is a gate of the experiment's own gating hierarchy (the
    .kit gates of the Unmixed Data tab); its events are pooled from the
    samples ticked in the Samples selector (all of them), or by default from
    up to MAX_SAMPLES of the host's samples, each loaded with its own
    unmixing and gated with its own gates (per-sample overrides included).
    Auto-transform reads each sample's events separately (see
    negative_reference). The transforms are the plugin's TransformSet,
    edited in place.

    sample_keys       : callable returning the host's default samples (up
                        to MAX_SAMPLES, spread over the list, are used).
    default_samples_label : how the Samples button describes that default.
    reset_label/reset : text of the button that restores the default
                        transforms, and the callable that does it (the host
                        replaces the TransformSet's objects and calls
                        set_transforms).
    apply_label/apply : text and callable of an optional second button that
                        sets other transforms (e.g. a loaded model's); the
                        host enables it with set_apply_available().
    populationChanged(name) is emitted when the user picks a population, and
    samplesChanged(keys) when the Samples selection changes ([] for the
    default); the host saves it and gives it back with set_sample_selection.
    The channels shown default to the first fluorescence channels; the
    host saves view() and gives it back with set_view().
    """

    populationChanged = Signal(str)
    samplesChanged = Signal(list)

    MAX_SAMPLES = 6
    TARGET_EVENTS = TRANSFORM_TARGET_EVENTS
    _HELP_SCROLLS = True

    def __init__(self, controller, transform_set: TransformSet, sample_keys, help_text: str = '',
                 reset_label: str = '', reset=None, apply_label: str = '', apply=None,
                 default_samples_label: str = "the plugin's samples", parent=None):
        super().__init__(controller, help_text=help_text, parent=parent)
        self.sample_selector.set_default_label(default_samples_label)
        self._set = transform_set
        self._sample_keys = sample_keys
        self._reset = reset
        self._apply = apply
        self._population = 'root'
        self._loader = None
        self._wanted = None
        self._loaded = None
        self._pending_view = None
        self._loaded_counts: dict = {}
        self.reset_btn.setText(f"↺ {reset_label}")
        self.reset_btn.setVisible(reset is not None)
        self.apply_btn.setText(apply_label)
        self.apply_btn.setVisible(apply is not None)

    def _build_selection(self, layout: QVBoxLayout):
        row = QHBoxLayout()
        row.addWidget(QLabel("Population:"))
        self.combo_population = QComboBox()
        self.combo_population.setMinimumWidth(200)
        self.combo_population.setToolTip(
            "Population of the experiment's gating hierarchy (the gates drawn on the "
            "Unmixed Data tab) whose events are shown and used by Auto-transform.")
        self.combo_population.currentIndexChanged.connect(self._on_population_picked)
        row.addWidget(self.combo_population)
        self.sample_selector = SampleSelector(self.controller, "the plugin's samples")
        self.sample_selector.changed.connect(self._on_samples_picked)
        row.addWidget(self.sample_selector)
        self.lbl_samples = QLabel("")
        self.lbl_samples.setStyleSheet("color: #555; font-style: italic;")
        self.lbl_samples.setWordWrap(True)
        row.addWidget(self.lbl_samples, stretch=1)
        self.btn_reload = QPushButton("Reload events")
        self.btn_reload.setToolTip("Load the samples' events again (after a change of samples "
                                   "or gates).")
        self.btn_reload.clicked.connect(lambda: self.load_events(force=True))
        row.addWidget(self.btn_reload)
        layout.addLayout(row)

    def _extend_toolbar(self, toolbar: QHBoxLayout):
        self.reset_btn = QPushButton("↺ Reset")
        self.reset_btn.setToolTip('Put the scales back to those of the Unmixed Data tab.')
        self.reset_btn.clicked.connect(self._on_reset)
        toolbar.addWidget(self.reset_btn)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setToolTip('Use the scales saved with the gating model.')
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self._on_apply)
        toolbar.addWidget(self.apply_btn)

    def _on_reset(self):
        if self._reset is not None:
            self._reset()

    def _on_apply(self):
        if self._apply is not None:
            self._apply()

    def set_apply_available(self, on: bool, tooltip: str = ''):
        """Enable the apply button (see apply_label/apply)."""
        self.apply_btn.setEnabled(bool(on))
        self.apply_btn.setToolTip(tooltip)

    def _default_channels(self) -> list[str]:
        """Fluorescence channels in the cytometer's channel order."""
        settings = self.controller.experiment.settings.get('unmixed', {})
        pnn = settings.get('event_channels_pnn') or []
        ids = sorted(set(settings.get('fluorescence_channel_ids') or []))
        named = [pnn[i] for i in ids if 0 <= i < len(pnn)]
        return named or list(settings.get('fluorescence_channels') or [])

    # -- host API ---------------------------------------------------------

    def set_transforms(self):
        """Show the TransformSet's current objects (after the host replaced them)."""
        self._transforms = self._set.objects
        self._pnn = list(self.controller.experiment.settings.get('unmixed', {})
                         .get('event_channels_pnn') or [])
        self.show_channels()
        self._apply_view()
        self.redraw_all()

    def view(self) -> dict | None:
        """{'x': channel selected in the list, 'y': [each biplot's y
        channel]}; None before anything has been shown."""
        if self._pending_view is not None:
            return dict(self._pending_view)
        if not self._active_channel and not self._biplot_tiles:
            return None
        return {'x': self._active_channel or '',
                'y': [t.y_channel() for t in self._biplot_tiles]}

    def set_view(self, view: dict | None):
        """Channels to show the next time the transforms are shown (see view())."""
        self._pending_view = dict(view) if isinstance(view, dict) and view else None

    def _apply_view(self):
        """Select the channels given to set_view, where they still exist."""
        view, self._pending_view = self._pending_view, None
        if not view:
            return
        channels = self._channel_order()
        if view.get('x') in channels:
            self.channel_list.setCurrentRow(channels.index(view['x']))
        available = self._available_channels()
        ys = [y for y in (view.get('y') or []) if y in available]
        if not ys:
            return
        while self._biplot_tiles:
            self._remove_biplot()
        for y in ys:
            self._add_biplot()
            self._biplot_tiles[-1].set_channels(available, y_channel=y)

    def population(self) -> str:
        return self._population

    def sample_selection(self) -> list:
        """Ticked sample keys; [] for the default samples."""
        return self.sample_selector.keys()

    def set_sample_selection(self, keys):
        """Samples to pool ([] for the default), without reloading."""
        self.sample_selector.set_keys(keys)

    def _on_samples_picked(self, keys: list):
        self.samplesChanged.emit(list(keys))
        self.load_events(force=True)

    def refresh(self, population: str | None = None):
        """Fill the population list (selecting *population*, else the
        default), show the transforms and load the events when needed."""
        names = self._gate_names()
        wanted = population if population in names or population == 'root' else None
        if wanted is None:
            wanted = self._population if self._population in names else default_population(names)
        self.combo_population.blockSignals(True)
        self.combo_population.clear()
        self.combo_population.addItem("All events (root)", 'root')
        for name, depth in self._gate_names(with_depth=True):
            self.combo_population.addItem(("   " * depth) + name, name)
        i = self.combo_population.findData(wanted)
        self.combo_population.setCurrentIndex(max(i, 0))
        self.combo_population.blockSignals(False)
        self._population = self.combo_population.currentData() or 'root'
        self.set_transforms()
        self.load_events()

    def _gate_names(self, with_depth: bool = False):
        gating = getattr(self.controller, 'unmixed_gating', None)
        if gating is None:
            return []
        out = []
        try:
            for gid, path in gating.get_gate_ids():
                out.append((gid, max(0, len(path) - 1)))
        except Exception:
            return []
        return out if with_depth else [n for n, _d in out]

    def _on_population_picked(self, _index):
        self._population = self.combo_population.currentData() or 'root'
        self.populationChanged.emit(self._population)
        self.load_events(force=True)

    def load_events(self, force: bool = False):
        """Load the population's events from the samples in the background."""
        from honeychrome.controller_components.sample_loader import (
            analysis_sample_keys, snapshot_unmix_state,
        )
        from honeychrome.controller_components.per_sample_gating_functions import SampleGating
        keys = self.sample_selector.keys()
        if not keys:
            keys = list(self._sample_keys() or [])
            if not keys:
                current = getattr(self.controller, 'current_sample_path', None)
                available = analysis_sample_keys(self.controller)
                keys = [k for k in available if current and str(current).endswith(str(k))][:1] \
                    or available[:1]
            if len(keys) > self.MAX_SAMPLES:
                picks = np.linspace(0, len(keys) - 1, self.MAX_SAMPLES).round().astype(int)
                keys = [keys[i] for i in sorted(set(picks.tolist()))]
        request = (tuple(keys), self._population)
        if not keys:
            self.lbl_samples.setText("No samples to show.")
            return
        if not force and request == self._loaded:
            return
        self._wanted = request
        if self._loader is not None:
            return
        if wait_if_busy(self.controller, ('transforms population', id(self)),
                        lambda: self.load_events(force=True), self.lbl_samples.setText):
            return
        try:
            snap = snapshot_unmix_state(self.controller, keys)
            gating = SampleGating.from_controller(self.controller) \
                if self._population != 'root' else None
        except Exception as exc:
            self.lbl_samples.setText(f"Cannot load the samples: {exc}")
            return
        pnn = list(self.controller.experiment.settings.get('unmixed', {})
                   .get('event_channels_pnn') or [])
        self.lbl_samples.setText(f"Loading {len(keys)} sample(s) …")
        loader = _PopulationLoader(self.controller.experiment_dir, keys, snap, gating, pnn,
                                   self._population, self.TARGET_EVENTS, parent=self)
        loader.finished.connect(lambda ok, msg, out, r=request: self._on_loaded(ok, msg, out, r))
        self._loader = loader
        loader.start()

    def _on_loaded(self, ok: bool, message: str, out, request):
        self._loader = None
        if self._wanted is not None and self._wanted != request:
            self.load_events(force=True)
            return
        if not ok:
            self.lbl_samples.setText(f"Could not load the samples: {message}")
            return
        events, counts = out
        self._loaded = request
        self._loaded_counts = dict(counts)
        pnn = list(self.controller.experiment.settings.get('unmixed', {})
                   .get('event_channels_pnn') or [])
        self._raw_data = {ch: events[:, i] for i, ch in enumerate(pnn) if i < events.shape[1]}
        names = [str(k).replace('\\', '/').rsplit('/', 1)[-1].rsplit('.', 1)[0]
                 for k in counts]
        shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
        self.lbl_samples.setText(f"{len(events):,} events of {request[1]} pooled from "
                                 f"{len(counts)} sample(s): {shown}")
        self._schedule_redraw()

    def auto_transform_data(self):
        if not self._raw_data:
            QMessageBox.information(self, "Auto-Transform", "The events are still loading.")
            return None, ''
        return ({ch: split_by_counts(arr, self._loaded_counts)
                 for ch, arr in self._raw_data.items()},
                f"{self._population} ({self.lbl_samples.text().split(':')[0]})")
