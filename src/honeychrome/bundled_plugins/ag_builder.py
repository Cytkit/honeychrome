"""
ag_builder.py — model-building pages of the Automated Gating plugin
===================================================================
Builds the gating model that the Automated Gating plugin
(``automated_gating_tab.py``) applies:

  • Transforms — the axis transforms the model is trained and applied in
                (they start as the experiment's and are saved with the
                model; a loaded model's own transforms can be applied).
  • Import/Setup — import the gate hierarchy from the unmixed gating
                strategy or a FlowJo workspace, or load a saved model and
                match its channels to this experiment; choose each gate's
                type, algorithm and parameters.
  • Hierarchy — compare imported gates with their trainable form on review
                samples, convert, edit and flag them.
  • Train     — pick training samples; each gate's boundary is calculated
                from its parent population in a pooled, equal-sized sample
                of every training file (background worker, which can be
                paused and resumed), then inspected and adjusted gate by gate.
  • Export    — review the model and save it as an ``.agmodel`` file.

``BuilderPages`` owns these pages, their shared ``GatingModelState`` and
transforms, and their persistence; the plugin widget adds the first four
before its Run, Results and Enrichment pages and Export after them. Samples are unmixed with their own
autofluorescence profile assignments, exactly as the main window does, and
time-QC keep-masks are applied when that module is installed. Gate
calculation and application live in ``ag_core.py``.

Not a ``*_tab.py`` file, so plugin_loaders.py does not load it as a tab.
"""

import hashlib
import json
import os as _os
import sys
from copy import deepcopy
from dataclasses import dataclass, field, fields as dataclass_fields
from datetime import datetime
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt, QObject, QTimer, Signal, QSettings, QThread, QItemSelectionModel
from PySide6.QtGui import QBrush, QColor, QAction, QPalette
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QScrollArea,
    QPushButton, QLabel, QComboBox, QGroupBox,
    QCheckBox, QSpinBox, QDoubleSpinBox, QSizePolicy,
    QSplitter, QLineEdit, QFileDialog, QMessageBox, QFormLayout,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QTreeWidget, QTreeWidgetItem,
    QAbstractItemView, QMenu,
    QDialog, QDialogButtonBox, QGridLayout, QTextEdit, QGroupBox,
    QRadioButton, QButtonGroup,
)

import honeychrome
from honeychrome.controller_components.job_gate import acquire_job, guard_while_busy, wait_if_busy
from honeychrome.controller_components import experiment_paths, experiment_state
from honeychrome.controller_components.functions import (
    build_antigen_map,
    build_display_label_map,
    calc_hist1d,
    calc_hist2d,
)
from honeychrome.controller_components.cytometer_whitelist import singlet_channels
from honeychrome.controller_components.sample_loader import (
    analysis_sample_keys,
    control_sample_keys,
    load_unmixed,
    snapshot_unmix_state,
)
from honeychrome.view_components.help_notes import set_column_help

# Sibling modules in this directory (not *_tab.py, so not loaded as tabs).
_PLUGIN_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

import ag_backgating  # noqa: E402
import ag_core  # noqa: E402
import ag_flowjo  # noqa: E402
import ag_landmarks  # noqa: E402
import ag_outlines  # noqa: E402
import ag_results  # noqa: E402
import ag_review  # noqa: E402
import ag_scaling  # noqa: E402
import ag_training_checks  # noqa: E402
from ag_core import (  # noqa: E402
    ALGORITHMS_BY_GATE_TYPE,
    ALWAYS_EXCLUDED_CHANNELS,
    GATE_TYPES,
    default_algorithm_for_type as _default_algorithm_for_type,
    default_populations_for_type as _default_populations_for_type,
)
import ag_help_texts  # noqa: E402
from ag_marker_panel import MarkerGatesPanel  # noqa: E402
from ag_cell_types import (  # noqa: E402
    STACKED_SEPARATOR, VIABILITY, stacked_labels, stained_channels, tissue_of_events, tissue_of_sample,
)
import transforms_panel as tp  # noqa: E402
from ag_widgets import (  # noqa: E402
    DecadeSpinBox,
    FilterBar,
    PopulationTree,
    SquareHolder,
    WrapRow,
    add_concertina_page,
    algorithm_combo,
    block_wheel,
    colour_algorithm_items,
    make_concertina,
    text_matches,
    zoom_axis_transform,
)

log = ag_core.get_logger(__name__)


# ---------------------------------------------------------------------------
# Deferred Qt imports: pyqtgraph and the cytometry plot components create Qt
# objects on import, so they are imported on the main thread from
# BuilderPages.__init__ rather than at module scope (module import runs on
# the plugin loader's background thread).
# ---------------------------------------------------------------------------
pg = None
ZoomAxis = None
NoPanViewBox = None
TransparentGraphicsLayoutWidget = None
InteractiveLabel = None
OrderedMultiSamplePicker = None
CopyableTableWidget = None
HelpToggleWidget = None

_qt_imports_done = False


def _ensure_qt_imports():
    """Import pyqtgraph and Honeychrome view components (main thread only)."""
    global pg, ZoomAxis, NoPanViewBox, TransparentGraphicsLayoutWidget
    global InteractiveLabel, OrderedMultiSamplePicker, CopyableTableWidget
    global HelpToggleWidget, _qt_imports_done
    if _qt_imports_done:
        return
    import pyqtgraph as _pg
    pg = _pg
    from honeychrome.view_components.cytometry_plot_components import (
        ZoomAxis as _ZA, NoPanViewBox as _NPV,
        TransparentGraphicsLayoutWidget as _TGLW, InteractiveLabel as _IL,
    )
    ZoomAxis = _ZA
    NoPanViewBox = _NPV
    TransparentGraphicsLayoutWidget = _TGLW
    InteractiveLabel = _IL
    from honeychrome.view_components.ordered_multi_sample_picker import (
        OrderedMultiSamplePicker as _OMSP,
    )
    OrderedMultiSamplePicker = _OMSP
    from honeychrome.view_components.copyable_table_widget import (
        CopyableTableWidget as _CTW,
    )
    CopyableTableWidget = _CTW
    from honeychrome.view_components.help_toggle_widget import (
        HelpToggleWidget as _HTW,
    )
    HelpToggleWidget = _HTW
    _qt_imports_done = True


# ---------------------------------------------------------------------------
# Plugin identity
# ---------------------------------------------------------------------------
DEFAULT_EVENTS_PER_SAMPLE = 50_000
TRAINING_SEED = 42
# Tail strictness offered on the Train page (tail fraction, text).
TAIL_STRICTNESS_CHOICES = ((1e-4, "0.01% (default, strictest)"), (1e-3, "0.1%"), (1e-2, "1%"),
                           (5e-2, "5% (loosest)"))
SESSION_FILE = Path(experiment_paths.STATE_FOLDER) / 'gating_model_builder' / 'session.agmodel'

# Gate definition keys a trained boundary does not depend on, or that name
# other gates (those are fingerprinted by what they point at instead).
_FINGERPRINT_SKIP_KEYS = ('gate_name', 'gate_number', 'name_group', 'stats_parent',
                          'parent_gate', 'parent_popul', 'origin_gate')


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _antigen_map(controller) -> dict:
    """{channel: antigen} for the experiment's unmixed channels, from the
    spectral model; channels without an antigen map to ''."""
    try:
        return build_antigen_map(
            controller.experiment.settings.get('unmixed', {}).get('event_channels_pnn') or [],
            controller.experiment.process.get('spectral_model') or [],
        )
    except Exception:
        return {}


def stacked_separator() -> str:
    """The sign the user writes between the markers of a channel that
    carries several, for all experiments."""
    return str(QSettings('honeychrome', 'plugin_gating_model_builder').value(
        'stacked_separator', STACKED_SEPARATOR) or STACKED_SEPARATOR)


def _marker_labels(controller) -> dict:
    """{channel: marker label, or the channel's own name without one}, with
    the markers of one label joined as ag_cell_types.stacked_labels does."""
    named = _antigen_map(controller)
    return stacked_labels({ch: named.get(ch) or ch for ch in _experiment_channels(controller)},
                          stacked_separator())


def _channel_to_antigen(controller, channel: str) -> str:
    """The antigen of *channel* from the spectral model, or the channel name
    itself when it has none, so the caller always has something printable."""
    return _antigen_map(controller).get(channel) or channel


# Text of each choice of ag_core's mixture cuts and of the events a sloped
# threshold takes as negative.
MIXTURE_CUT_CHOICES = (('outer', 'lowest | highest'), ('lower', 'lowest two'),
                       ('upper', 'highest two'), (ag_core.MIXTURE_CUT_SEPARATE, 'dim | bright'),
                       (ag_core.MIXTURE_CUT_NAIVE, 'naive | memory'))
MIXTURE_CUT_TOOLTIP = (
    "Which two Gaussian components, ordered by mean, cross at the threshold; the first three "
    "differ only with three or more components. 'dim | bright' uses two: it cuts between dim and "
    "bright cells where they are clearly separate, and otherwise at the lower edge of the gate's "
    "other cells (CD45 of tissue macrophages, say). 'naive | memory' is for CD44 on the CD62L+ "
    "cells: the upper edge of the naive cells where nearly all are naive, and the crossing of "
    "two components where many are central memory cells.")
SLOPE_NEGATIVES_CHOICES = (
    (ag_core.SLOPE_NEGATIVES_MAIN, 'Main population'),
    (ag_core.SLOPE_NEGATIVES_RARE, 'Rare population'),
    (ag_core.SLOPE_NEGATIVES_SPLIT, 'Each side of the other marker'),
    (ag_core.SLOPE_NEGATIVES_AUTO, 'Each side, or the gap where one side lacks the negatives'),
    (ag_core.SLOPE_NEGATIVES_GAP, 'Along the gap between the populations'))


def _set_landmarks(gate_def: dict, controller, species: str | None = None) -> bool:
    """Give a scatter gate placed from landmark cells the panel's landmark
    markers (ag_landmarks.choose_landmarks), for *species* or the one the
    panel's markers suggest; without *species*, markers already set stay.
    False when the panel lacks them."""
    if gate_def.get('algorithm') not in ('landmarks', 'lymphocytes'):
        return True
    gp = gate_def.setdefault('gate_param', {})
    if gp.get('landmarks') and species is None:
        return True
    labels = _marker_labels(controller)
    found = ag_landmarks.choose_landmarks(labels, species)
    if found:
        gp['landmarks'] = found
    elif not gp.get('landmarks'):
        gp.pop('landmarks', None)
    return bool(found)


def _experiment_channels(controller) -> list[str]:
    """Return the list of channel names (`$PnN`) for the current experiment.

    Returns an empty list if the experiment is not configured or if the
    settings dict lacks the expected key.  Order is preserved — it
    matches the column order in unmixed event arrays.
    """
    try:
        return list(
            controller.experiment.settings.get('unmixed', {})
            .get('event_channels_pnn') or []
        )
    except Exception:
        return []


def _fluorescence_channels(controller) -> list[str]:
    """Return the channel names that are flagged as fluorescence channels.

    Uses ``settings['unmixed']['fluorescence_channel_ids']`` (a list of
    integer indices into ``event_channels_pnn``) to filter the full
    channel list.  Scatter, time, ribbon, and event_id channels are
    excluded.  Used to pre-populate axis combo boxes in
    `GateEditDialog`.
    """
    pnn = _experiment_channels(controller)
    try:
        ids = controller.experiment.settings.get('unmixed', {}).get(
            'fluorescence_channel_ids'
        ) or []
        return [pnn[i] for i in ids if 0 <= i < len(pnn)]
    except Exception:
        return []


def _gateable_channels(controller, include_scatter: bool = True) -> list[str]:
    """Return channels that may be offered as a gate axis.

    - Always excludes `Time`, `ribbon`, `event_id`.
    - With ``include_scatter=True`` (default) returns all remaining
      channels — fluorescence and scatter — so the user can build
      FSC/SSC gates as well as marker gates.  With ``include_scatter=False``
      returns only fluorescence channels.

    Order is preserved.
    """
    pnn = _experiment_channels(controller)
    if include_scatter:
        return [ch for ch in pnn if ch not in ALWAYS_EXCLUDED_CHANNELS]
    fluoro = set(_fluorescence_channels(controller))
    return [ch for ch in pnn if ch in fluoro]


def _plot_channel_order(controller) -> list[str]:
    """Channels in the order the Hierarchy page lists a population's gates:
    the scatter channels, then the fluorophores in the spectral model's
    order, then any other channel of the experiment."""
    pnn = _experiment_channels(controller)
    try:
        scatter = list(controller.experiment.settings.get('unmixed', {})
                       .get('scatter_channels') or [])
        model = [str(c.get('label', '')) for c in
                 controller.experiment.process.get('spectral_model') or []
                 if isinstance(c, dict)]
    except Exception:
        scatter, model = [], []
    return list(dict.fromkeys(scatter + [ch for ch in model if ch] + pnn))


def _axis_limits(transforms: dict) -> dict:
    """{channel: (lo, hi)} display limits from a transforms dict."""
    out = {}
    for ch, tr in (transforms or {}).items():
        lim = getattr(tr, 'limits', None)
        if lim is not None and len(lim) >= 2:
            out[ch] = (float(lim[0]), float(lim[1]))
    return out


THRESHOLD_FACTOR_TIP = (
    "Threshold factor: the calculated threshold is multiplied by this in raw "
    "(untransformed) intensity units. 2 places it at twice the calculated "
    "intensity (stricter), 0.5 at half. 1 leaves it as calculated. Not "
    "applied to a threshold at or below zero in raw units.")


def _threshold_factor_spin(value: float) -> QDoubleSpinBox:
    """Spin box for a threshold factor (ag_core.scale_threshold)."""
    spin = block_wheel(QDoubleSpinBox())
    spin.setRange(*ag_core.THRESHOLD_FACTOR_RANGE)
    spin.setDecimals(2)
    spin.setSingleStep(0.1)
    spin.setSuffix(" ×")
    spin.setValue(float(value))
    spin.setToolTip(THRESHOLD_FACTOR_TIP)
    return spin


def _set_threshold_factor(params: dict, key: str, value: float):
    """Store a threshold factor; the default is left out of gate_param."""
    if float(value) == ag_core.DEFAULT_THRESHOLD_FACTOR:
        params.pop(key, None)
    else:
        params[key] = float(value)


def _axis_cells(g: dict, antigens: dict | None = None) -> tuple[str, str]:
    """Text of a gate's X and Y axis columns: each channel's marker (its
    antigen), or the channel name when it has none. A 1dsep gate's channels
    are marked as the separation (sep) and view parameters, on the plot
    axes they are drawn on; a view of None is a histogram."""
    antigens = antigens or {}

    def name(ch):
        return (antigens.get(ch) or ch) if ch else ''

    if g.get('gate_type') != '1dsep':
        return name(g.get('gate_marker_x')), name(g.get('gate_marker_y'))
    sep = f"{name(g.get('gate_marker_x'))} (sep)"
    view = f"{name(g['gate_marker_y'])} (view)" if g.get('gate_marker_y') else "Histogram (view)"
    return (view, sep) if ag_core.separation_axis(g) == 'y' else (sep, view)


def _boundary_axes(gate_def: dict, boundary: dict | None) -> tuple[str, str]:
    """(x, y) channels to draw *boundary* of *gate_def* on ('' for a
    histogram's y); see ag_core.boundary_plot_channels."""
    x, y = ag_core.boundary_plot_channels(gate_def, boundary)
    return x or '', y or ''


def _preview_axes(g: dict) -> tuple[str, str]:
    """(x, y) channels a gate is previewed on: the plot its shapes were
    drawn on while it applies them, else the plot its type is drawn on
    ('' for a histogram's y)."""
    template = g.get('template') if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED else None
    return _boundary_axes(g, template)


def _sample_label(key: str) -> str:
    """Short display name for a sample key."""
    return Path(str(key)).stem


# Item data role holding a populations-table row's name as loaded.
_ORIGINAL_NAME_ROLE = int(Qt.UserRole) + 1

# Filters of the gate lists (Import/Setup table, Hierarchy tree).
GATE_FILTERS = (('all', 'All gates'), ('unconverted', 'Unconverted'),
                ('conflicting', 'Conflicting algorithms'), ('flagged', 'Flagged conversions'),
                ('overlapping', 'Overlapping gates'))


def filtered_gate_names(state, mode: str) -> set | None:
    """Names of the gates a filter keeps (None: every gate)."""
    defs = state.gate_definitions
    if mode == 'unconverted':
        return {g['gate_name'] for g in defs if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED}
    if mode == 'conflicting':
        return ag_review.conflicting_gate_names(defs)
    if mode == 'flagged':
        names = {g['gate_name'] for g in defs}
        return {n for n in state.conversion_flags if n in names}
    if mode == 'overlapping':
        names = {g['gate_name'] for g in defs}
        return {n for n in state.overlap_flags if n in names}
    return None


def filter_counts(state) -> dict:
    """{filter key: number of gates it keeps}."""
    return {key: len(filtered_gate_names(state, key) or ()) for key, _l in GATE_FILTERS[1:]}


# Gate status colours (Import/Setup table, Hierarchy tree).
STATUS_COLOURS = {'Unconverted': (192, 57, 43), 'Untrained': (148, 97, 0),
                  'Trained': (10, 122, 35)}


def gate_status(state, g: dict) -> str:
    """'Unconverted' (applies its shapes as drawn), 'Untrained' or 'Trained'."""
    if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
        return 'Unconverted'
    return 'Trained' if state.is_trained(g.get('gate_name', '')) else 'Untrained'


# ---------------------------------------------------------------------------
# GatingModelState — single source of truth for the plugin session.
# Owned by PluginWidget and passed by reference to each inner tab; it only
# stores. Everything on it is JSON-serialisable.
# ---------------------------------------------------------------------------

@dataclass
class GatingModelState:
    """Builder session state.

    Attributes
    ----------
    gate_definitions
        Gate definition dicts (see ag_core's module docstring), edited on
        the Import/Setup tab and consumed by training.
    trained_boundaries
        {gate_name: {population_name: entry}} from the last training run
        (plus any manual adjustments); written to the .agmodel.
    training_samples
        Training sample keys (``all_samples`` keys, experiment-relative).
    events_per_sample
        Events drawn from each training sample (seeded random subsample),
        so every sample contributes equally; 0 uses every event.
    include_controls
        Offer single-stain controls and unstained samples in the picker.
    training_summary
        Per-run record: sample keys, events used per sample, cap, seed,
        and the AF/QC state of the training samples. ``run_fingerprint``
        digests the run's samples, events per sample, seed and transforms;
        ``gate_fingerprints`` holds each trained gate's fingerprint
        (gate_fingerprints) when it was trained, so that gates whose
        definitions have not changed since can be kept (stale_gates).
    backgating
        Move thresholds that cut into the populations below them while
        training (ag_backgating).
    check_stability
        Train every gate on halves of the training samples too, and note
        those that differ (ag_training_checks).
    tail_fraction
        Tail strictness: the tail fraction of every gate without one of its
        own (ag_core.run_gating). ``training_summary['tail_fraction']`` is
        the one the boundaries were trained with.
    species
        'human' or 'mouse' for gates made from marker names, else ''.
    model_metadata
        Free-form dict written into the .agmodel ``metadata`` block.
    algorithm_recommendations
        {gate_name: algorithm} from the bimodality check.
    default_sep_axis
        Plot axis ('x' or 'y') given to the separation channel of 1dsep
        gates that are added or split here.
    conversion_flags
        {gate_name: {'shift', 'fraction', 'message'}} for imported gates
        whose trainable form lands far from the imported boundary on the
        review sample (see ReviewTab's Flag conversions).
    overlap_flags
        {gate_name: {'pairs', 'message'}} for gates with a population that
        holds largely the same events as a population elsewhere in the
        hierarchy (see ReviewTab's Flag overlaps, ag_review.overlap_flags).
    training_progress
        Set while a training run is paused: {'fingerprint', 'done'} with
        the gates trained so far (their boundaries are kept).
    transform_population
        Population of the experiment's gating hierarchy shown on the
        Transforms tab.
    transform_view
        Channels shown on the Transforms tab (PopulationTransformsPanel.view).
    transform_samples
        Samples ticked on the Transforms tab; empty for the default (the
        training samples, else the samples ticked to gate).
    model_transforms
        {channel: transform parameters} of the last saved model loaded, on
        this experiment's channels (the transforms it was trained in);
        empty when the gates came from elsewhere.
    transforms_custom
        True once the transforms were changed by hand (Auto-transform, axis
        drag, CSV load) since they were last reset or set to a model's.
    auto_transform
        True for a model made from marker names until it is first trained,
        when the axes still at the default width are auto-transformed on the
        training events.
    """

    gate_definitions: list = field(default_factory=list)
    trained_boundaries: dict = field(default_factory=dict)
    training_samples: list = field(default_factory=list)
    events_per_sample: int = DEFAULT_EVENTS_PER_SAMPLE
    include_controls: bool = False
    backgating: bool = False
    check_stability: bool = False
    tail_fraction: float = ag_core.DEFAULT_TAIL_FRACTION
    species: str = ''
    training_summary: dict = field(default_factory=dict)
    model_metadata: dict = field(default_factory=dict)
    algorithm_recommendations: dict = field(default_factory=dict)
    default_sep_axis: str = 'x'
    conversion_flags: dict = field(default_factory=dict)
    overlap_flags: dict = field(default_factory=dict)
    training_progress: dict = field(default_factory=dict)
    transform_population: str = ''
    transform_view: dict = field(default_factory=dict)
    transform_samples: list = field(default_factory=list)
    model_transforms: dict = field(default_factory=dict)
    transforms_custom: bool = False
    auto_transform: bool = False

    def is_trained(self, gate_name: str) -> bool:
        """Return True if a non-empty boundary exists for *gate_name*."""
        entry = self.trained_boundaries.get(gate_name)
        return bool(entry) and any(
            pop.get('boundary') or pop.get('threshold_x') is not None
            for pop in entry.values()
        )

    def gate_fingerprints(self) -> dict:
        """{gate_name: fingerprint} of what each gate's trained boundary
        depends on: its own definition (without its name, number,
        statistics parent or population labels) and, in place of the names
        of the gates and populations it depends on (its parent population,
        a replicate gate's origin, replicated thresholds' sources), the
        fingerprints of those gates and the positions of those populations.
        A gate that follows a tail strictness other than the default also
        depends on that. A change to a gate therefore changes the fingerprint of every gate
        that depends on it, while renaming gates or populations changes
        none. Empty when the hierarchy has a cycle."""
        try:
            ordered = ag_core.ordered_gate_defs(self.gate_definitions)
        except ValueError:
            return {}
        positions = {g['gate_name']: {pop: i for i, pop in enumerate(g.get('populations') or {})}
                     for g in self.gate_definitions}
        out = {}

        def ref(gate, pop=None):
            return [out.get(gate), positions.get(gate, {}).get(pop)]

        for g in ordered:
            own = {k: v for k, v in g.items() if k not in _FINGERPRINT_SKIP_KEYS}
            own['populations'] = [
                {k: v for k, v in (meta or {}).items() if k not in ('label', 'label_pos')}
                for meta in (g.get('populations') or {}).values()]
            own['parent'] = ref(g.get('parent_gate'), g.get('parent_popul'))
            own['origin'] = out.get(g.get('origin_gate'))
            gp = dict(own.get('gate_param') or {})
            for axis in ('x', 'y'):
                src = gp.get(f'replicate_{axis}')
                if not isinstance(src, dict):
                    continue
                unnamed = deepcopy(src)
                for part in ag_core.source_parts(unnamed):
                    if part.get('gate'):
                        part['gate'] = out.get(part['gate'])
                    if part.get('population'):
                        part['population'] = ref(*ag_core.split_population_key(
                            part['population'], positions))
                gp[f'replicate_{axis}'] = unnamed
            naive = (gp.get('outline_from') or {}).get('population')
            if naive:
                gp['outline_from'] = ref(*ag_core.split_population_key(naive, positions))
            own['gate_param'] = gp
            if self.tail_fraction != ag_core.DEFAULT_TAIL_FRACTION \
                    and ag_core.follows_model_tail(g):
                own['model_tail_fraction'] = float(self.tail_fraction)
            out[g['gate_name']] = hashlib.sha256(json.dumps(
                ag_core.to_jsonable(own), sort_keys=True, default=str).encode('utf-8')).hexdigest()
        return out

    def stale_gates(self) -> list[str]:
        """Gates to calculate for the boundaries to match the gate
        definitions, in hierarchy order: gates without a trained boundary,
        gates whose fingerprint differs from the one recorded when they were
        trained (or has none recorded), and every gate depending on one of
        these. Every gate when the hierarchy has a cycle."""
        current = self.gate_fingerprints()
        if not current:
            return [g['gate_name'] for g in self.gate_definitions]
        recorded = self.training_summary.get('gate_fingerprints') or {}
        stale = set()
        out = []
        for g in ag_core.ordered_gate_defs(self.gate_definitions):
            name = g['gate_name']
            if (not self.is_trained(name) or recorded.get(name) != current[name]
                    or ag_core.gate_dependencies(g, current) & stale):
                stale.add(name)
                out.append(name)
        return out

    def set_tail_fraction(self, fraction: float) -> None:
        """Set the tail strictness. On leaving the default, gates that merely
        repeat it (the gate editor used to write it into every gate) follow
        the model from then on; their training still counts as current."""
        fraction = ag_core.checked_tail_fraction(fraction)
        if fraction == self.tail_fraction:
            return
        if self.tail_fraction == ag_core.DEFAULT_TAIL_FRACTION:
            before = self.gate_fingerprints()
            for g in self.gate_definitions:
                gp = g.get('gate_param') or {}
                for key in ('tail_fraction', 'tail_fraction_x', 'tail_fraction_y'):
                    # A shared value may lie below one of an axis's own.
                    if gp.get(key) == ag_core.DEFAULT_TAIL_FRACTION and (
                            key == 'tail_fraction' or gp.get('tail_fraction') is None):
                        del gp[key]
            after = self.gate_fingerprints()
            recorded = self.training_summary.get('gate_fingerprints') or {}
            for name, print_ in before.items():
                if recorded.get(name) == print_:
                    recorded[name] = after[name]
        self.tail_fraction = fraction

    def tail_changed_since_training(self) -> bool:
        """Whether trained gates follow a tail strictness that has been
        changed since they were trained."""
        trained = self.training_summary.get('tail_fraction', ag_core.DEFAULT_TAIL_FRACTION)
        return trained != self.tail_fraction and any(
            ag_core.follows_model_tail(g) and self.is_trained(g['gate_name'])
            for g in self.gate_definitions)

    def own_tail_gates(self) -> list[str]:
        """Names of the gates with a tail fraction of their own that their
        thresholds use, which the tail strictness leaves alone."""
        return [g['gate_name'] for g in ag_core.ordered_gate_defs(self.gate_definitions)
                if any(ag_core.own_tail_fraction(
                    g.get('gate_param'), f'_{a}' if g.get('gate_type') == '2dsep' else '') is not None
                    for a in ag_core.axes_with_tail(g))]

    def n_gates(self) -> int:
        return len(self.gate_definitions)

    def n_populations(self) -> int:
        return sum(len(g.get('populations', {})) for g in self.gate_definitions)

    def gate_by_name(self, name: str) -> dict | None:
        for g in self.gate_definitions:
            if g.get('gate_name') == name:
                return g
        return None


# ---------------------------------------------------------------------------
# Inner tab widgets. Each exposes refresh(), called by PluginWidget when the
# tab becomes active or after a bus event.
# ---------------------------------------------------------------------------


class GateParamDialog(QDialog):
    """Per-gate "Advanced…" parameter editor.

    Edits the ``gate_param`` sub-dict of a GateDefinition.  These values
    are read by ag_core.GateCalculator and override the global
    defaults that come from `get_autogating_param_aurora` /
    `get_autogating_param_fortessa` style cytometer profiles in the R
    package.  Only a handful of parameters are exposed here — the rest
    are sensible enough as defaults that surfacing them would clutter
    the dialog.

    Parameters surfaced
    -------------------
    quantile_trim
        Symmetric trim applied before any boundary calculation.  Default
        ``0.001`` (= 0.1% from each tail) matches R's
        ``trim.quantiles()``.  Critical for singlet and scatter gates.
    axis_lo / axis_hi
        Crop window for the boundary *calculation*, as fractions
        (0.0-1.0) of that axis's own [min, max] data range -- NOT
        percentiles of the distribution.  Mirrors R's
        ``region.min``/``region.max`` (1dsep) and
        ``region.xmin``/``region.xmax``/``region.ymin``/``region.ymax``
        (2dsep) in ``calculate_gate.r``, default ``0.01``/``0.99`` there.
        Before the threshold algorithm runs, the (quantile-trimmed) data
        is restricted to
        ``[(1-axis_lo)*min + axis_lo*max, (1-axis_hi)*min + axis_hi*max]``;
        the algorithm never sees data outside that window, so the
        resulting threshold is always inside it too.
    tail_fraction
        Symmetric-tail probability for the tail algorithms. Stored only when
        it differs from *tail_fraction*, the model's tail strictness, which
        the gate otherwise follows.
    mixture_components
        Component count for the ``mixture`` algorithm.  Default ``2``.
    mixture_cut
        Which two components, ordered by mean, cross at the threshold:
        ``outer`` (lowest and highest, default), ``lower`` or ``upper``; or
        ``separate`` or ``naive`` (ag_core.threshold_separate, threshold_naive).
    threshold_factor
        Multiplies the calculated threshold in raw units (default ``1``).
    width_sd
        Half-width of the singlet trapezoid in SDs of the residuals relative
        to the area value (the band widens with scatter), the SD estimated
        from the median absolute deviation.  Default ``3``.
    edge_density_x, edge_density_y
        Density fall-off of a ``cells`` gate's sides on each scatter
        channel, as a fraction of the peak.  Default ``0.002``.
    debris_algorithm
        Threshold algorithm of a ``cells`` gate's debris cut (its lower
        side on forward scatter).  Default ``mixture``; it uses the
        tail fraction, mixture and threshold factor settings above.
    slope_body, slope_slices, slope_min_events
        Sloped thresholds (threshold gates on two channels): the main
        body of the negatives on the other channel the lower edge is
        traced over (from this quantile to 1 minus it), the number of
        equal-width slices, and the fewest negative events a slice needs.
        The edge traced is the tail fraction quantile. Defaults from
        ``ag_core`` (DEFAULT_SLOPE_BODY, DEFAULT_SLOPE_SLICES,
        DEFAULT_SLOPE_MIN_EVENTS).
    slope_negatives
        Which events a sloped threshold traces as negative: ``main``, the
        population below the straight threshold (default), or ``rare``,
        every population with a density peak, for positives too rare to
        form a population of their own (see ag_core.SLOPE_NEGATIVES_RARE);
        ``split`` or ``auto``, a threshold for each side of the other
        marker, joined (see ag_core.fit_split_threshold); or ``gap``, along
        the gap between the populations (see ag_density_path).
    threshold_shift_x, threshold_shift_y
        Added to the calculated threshold on the display scale (AutoGating's
        backgating sets it).
    within_x, within_y
        2dsep: calculate this axis's threshold on the events on one side of
        the other axis's threshold only ('+' or '-').
    lower_on_positive, negatives_may_lack
        1dsep: a lower threshold for the cells positive for the view
        channel (ag_core.stepped_threshold), and a lower one when hardly any
        cell is negative (ag_core.threshold_without_negatives).

    The quantile trim and calculation window are stored only when they were
    set before or are changed here, so they otherwise follow the defaults of
    the algorithm and boundary chosen.
    """

    def __init__(self, gate_def: dict, parent=None,
                 tail_fraction: float = ag_core.DEFAULT_TAIL_FRACTION):
        super().__init__(parent)
        self.gate_def = gate_def
        # The strictness of the model is for threshold gates.
        self._model_tail = float(tail_fraction) if gate_def.get('gate_type') \
            in ag_core.THRESHOLD_TYPES else ag_core.DEFAULT_TAIL_FRACTION
        self._is_2dsep = gate_def.get('gate_type') == '2dsep'
        self.setWindowTitle(
            f"Advanced parameters — {gate_def.get('gate_name', '(unnamed)')}"
        )
        self.setModal(True)

        params = gate_def.setdefault('gate_param', {})
        self._shown_defaults: dict = {}
        outer = QVBoxLayout(self)

        if self._is_2dsep:
            self._build_2dsep_ui(params, outer, gate_def)
        else:
            self._build_standard_ui(params, outer)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    # ------------------------------------------------------------------
    # UI builders
    # ------------------------------------------------------------------

    def _show_default(self, spin, params: dict, key: str, default: float):
        """Show *key*'s stored value, or its *default*."""
        spin.setValue(float(params.get(key, default)))
        if key not in params:
            self._shown_defaults[key] = spin.value()

    def _store(self, params: dict, key: str, spin):
        """Store *spin*'s value unless it still shows the default."""
        if self._shown_defaults.get(key) != spin.value():
            params[key] = float(spin.value())

    def _show_tail(self, spin, params: dict, suffix: str = ''):
        own = ag_core.own_tail_fraction(params, suffix)
        spin.setValue(self._model_tail if own is None else own)
        spin.setToolTip(
            "The share of the negative population allowed above the threshold (0.0001 = 0.01%). "
            "Smaller puts the threshold further from the negatives. Used by the tail algorithms, "
            "'blend' and sloped thresholds. The gate follows the tail strictness of the Train page "
            f"(now {ag_core.tail_fraction_text(self._model_tail)}) until another value is set "
            "here. The arrows step by factors of ten; type any other value.")
        self._shown_defaults[f'tail{suffix}'] = spin.value()

    def _store_tail(self, params: dict, spin, suffix: str = ''):
        """Store a tail fraction that was changed; the model's value is not
        stored, so the gate follows it."""
        value = float(spin.value())
        if value != self._shown_defaults[f'tail{suffix}']:
            ag_core.set_own_tail_fraction(params, suffix,
                                          None if value == self._model_tail else value)

    def _shift_spin(self, params: dict, axis: str):
        spin = block_wheel(QDoubleSpinBox())
        spin.setRange(-1.0, 1.0)
        spin.setDecimals(4)
        spin.setSingleStep(0.005)
        spin.setValue(ag_core.threshold_shift(params, axis))
        spin.setToolTip(
            "Added to the calculated threshold, in units of the transformed axis (which spans "
            "about 0 to 1), whenever the gate is calculated. Models trained with backgating in "
            "the AutoGating R package store the moves it made here. 0: no shift.")
        return spin

    @staticmethod
    def _set_or_drop(params: dict, key: str, value):
        if value:
            params[key] = value
        else:
            params.pop(key, None)

    def _build_standard_ui(self, params: dict, outer: QVBoxLayout):
        """Single-axis form for non-2dsep gates (unchanged layout)."""
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)

        self.sb_quantile_trim = block_wheel(QDoubleSpinBox())
        self.sb_quantile_trim.setRange(0.0, 0.1)
        self.sb_quantile_trim.setDecimals(4)
        self.sb_quantile_trim.setSingleStep(0.0005)
        self._show_default(self.sb_quantile_trim, params, 'quantile_trim',
                           ag_core.trim_quantile(params))
        self.sb_quantile_trim.setToolTip(
            "Symmetric tail trim applied before boundary calculation."
        )
        form.addRow("Quantile trim", self.sb_quantile_trim)

        self.sb_axis_lo = block_wheel(QDoubleSpinBox())
        self.sb_axis_lo.setRange(0.0, 1.0)
        self.sb_axis_lo.setDecimals(3)
        self.sb_axis_lo.setSingleStep(0.01)
        algo = self.gate_def.get('algorithm')
        if algo == 'cells':
            algo = ag_core.debris_algorithm(params)
        self._show_default(self.sb_axis_lo, params, 'axis_lo', ag_core.default_axis_lo(algo))
        self.sb_axis_lo.setToolTip(
            "Crops the data fed into the threshold calculation to this "
            "fraction of the axis's own min-max range (not a percentile). "
            "Matches R's region.min. Default 0 for 'tail', 'robust_tail' and "
            "'blend' (they measure the low side of the negative population), else 0.01."
        )
        form.addRow("Axis lo (calc crop)", self.sb_axis_lo)

        self.sb_axis_hi = block_wheel(QDoubleSpinBox())
        self.sb_axis_hi.setRange(0.0, 1.0)
        self.sb_axis_hi.setDecimals(3)
        self.sb_axis_hi.setSingleStep(0.01)
        self._show_default(self.sb_axis_hi, params, 'axis_hi', 0.99)
        self.sb_axis_hi.setToolTip(
            "Crops the data fed into the threshold calculation to this "
            "fraction of the axis's own min-max range (not a percentile). "
            "Matches R's region.max. Default 0.99."
        )
        form.addRow("Axis hi (calc crop)", self.sb_axis_hi)

        self.sb_tail_fraction = block_wheel(DecadeSpinBox())
        self._show_tail(self.sb_tail_fraction, params)
        form.addRow("Tail fraction", self.sb_tail_fraction)

        self.sb_mixture_components = block_wheel(QSpinBox())
        self.sb_mixture_components.setRange(2, 6)
        self.sb_mixture_components.setValue(int(params.get('mixture_components', 2)))
        self.sb_mixture_components.setToolTip(
            "Gaussian components for the 'mixture' algorithm."
        )
        form.addRow("Mixture components", self.sb_mixture_components)

        self.cb_mixture_cut = self._cut_combo(params.get('mixture_cut', 'outer'))
        form.addRow("Mixture cut", self.cb_mixture_cut)

        self.sb_threshold_factor = _threshold_factor_spin(ag_core.threshold_factor(params))
        form.addRow("Threshold factor", self.sb_threshold_factor)

        self.sb_width_sd = block_wheel(QDoubleSpinBox())
        self.sb_width_sd.setRange(0.5, 10.0)
        self.sb_width_sd.setDecimals(2)
        self.sb_width_sd.setSingleStep(0.1)
        self.sb_width_sd.setValue(float(params.get('width_sd', 3.0)))
        self.sb_width_sd.setToolTip(
            "Half-width of the singlet trapezoid, in SDs of the residuals relative "
            "to the area value, so the band widens with scatter. The SD is "
            "estimated from the median absolute deviation, so doublets beside the "
            "diagonal do not widen it."
        )
        form.addRow("Singlet width (SDs)", self.sb_width_sd)

        self._is_free = self.gate_def.get('gate_type') == 'free'
        if self._is_free:
            self.cb_debris_algorithm = QComboBox()
            self.cb_debris_algorithm.addItems(list(ag_core.THRESHOLD_ALGORITHMS))
            self.cb_debris_algorithm.setCurrentText(ag_core.debris_algorithm(params))
            self.cb_debris_algorithm.setToolTip(
                "Cells gate: algorithm placing the debris cut, the lower side on forward "
                "scatter, between the debris and dead cells and the cells. It uses the "
                "tail fraction, mixture and threshold factor settings above.")
            colour_algorithm_items(self.cb_debris_algorithm, ag_core.algorithm_colour)
            block_wheel(self.cb_debris_algorithm)
            form.addRow("Cells debris cut", self.cb_debris_algorithm)
            self.sb_edge = {}
            for axis in ('x', 'y'):
                ch = self.gate_def.get(f'gate_marker_{axis}') or axis.upper()
                sb = block_wheel(DecadeSpinBox())
                sb.setValue(float(params.get(f'edge_density_{axis}',
                                             params.get('edge_density',
                                                        ag_core.DEFAULT_EDGE_DENSITY))))
                sb.setToolTip(
                    "Cells gate: its sides on this channel (other than the debris cut) are "
                    "the outermost points where the density is still this fraction of its "
                    f"peak (default {ag_core.DEFAULT_EDGE_DENSITY:g}). Smaller reaches "
                    "further out."
                )
                self.sb_edge[axis] = sb
                form.addRow(f"Cells fall-off, {ch}", sb)

        self._has_slope = self.gate_def.get('gate_type') == '1dsep' \
            and bool(self.gate_def.get('gate_marker_y'))
        if self._has_slope:
            self._add_slope_rows(params, form.addRow)
        self._is_1dsep = self.gate_def.get('gate_type') == '1dsep'
        if self._is_1dsep:
            self.sb_shift = self._shift_spin(params, 'x')
            form.addRow("Threshold shift", self.sb_shift)
            self.chk_negatives_may_lack = QCheckBox("Hardly any cell may be negative")
            self.chk_negatives_may_lack.setChecked(bool(params.get('negatives_may_lack')))
            self.chk_negatives_may_lack.setToolTip(
                "For a marker that nearly all cells may carry (CD45 on spleen or blood cells). "
                "Negative cells lie around zero; when no population does, the threshold is set "
                "halfway between zero and the positive cells instead of through them.")
            form.addRow("", self.chk_negatives_may_lack)
            view = self.gate_def.get('gate_marker_y')
            self.chk_lower = QCheckBox(f"Lower for cells positive for {view}")
            self.chk_lower.setEnabled(bool(view))
            self.chk_lower.setChecked(bool(view) and bool(params.get('lower_on_positive')))
            self.chk_lower.setToolTip(
                "Straight threshold: for the cells positive for the view parameter, lower it to "
                "the lower edge of those cells. Keeps dim cells that this marker shows (tissue "
                "macrophages: little CD45, positive for CD11b) without letting other dim cells "
                "in.")
            if view:
                form.addRow("", self.chk_lower)

        outer.addLayout(form)

    def _add_slope_rows(self, params: dict, add_row):
        """Negatives, main body, slices and events per slice of a sloped
        threshold."""
        self.cb_slope_negatives = block_wheel(QComboBox())
        for value, text in SLOPE_NEGATIVES_CHOICES:
            self.cb_slope_negatives.addItem(text, value)
        current = params.get('slope_negatives', ag_core.DEFAULT_SLOPE_NEGATIVES)
        self.cb_slope_negatives.setCurrentIndex(max(self.cb_slope_negatives.findData(current), 0))
        self.cb_slope_negatives.setToolTip(
            "Sloped threshold: which events are traced as negative.\n"
            "Main population: the population below the straight threshold; for positives "
            "that form a population of their own (CD4 against CD8). The line only rises towards "
            "higher values of the other channel.\n"
            "Rare population: for positives too few to form a population (antigen-specific "
            "cells, say). In each slice every population with a density peak counts as "
            "negative, and the one furthest up this channel is traced, so a spillover stream "
            "leaning beside the main population stays on the negative side.\n"
            "Each side of the other marker: one threshold for the cells negative and one for the "
            "cells positive for the other channel's marker, joined by a line (FOXP3 against "
            "CD127).\n"
            "Each side, or the gap: the same, but the threshold follows the gap between the "
            "populations where the cells positive for the other marker do not show the negatives "
            "(CD4 and CD8 on different cells), and is lower beside the cells negative for both "
            "markers. Where most cells carry the marker, the threshold is taken "
            "from the populations above, which have more negatives.\n"
            "Along the gap: the threshold is calculated straight and then bent along the line "
            "where there are fewest cells (CD44 against CD62L).")
        add_row("Sloped: negatives", self.cb_slope_negatives)
        self.sb_slope_body = block_wheel(QDoubleSpinBox())
        self.sb_slope_body.setRange(0.0, 0.2)
        self.sb_slope_body.setDecimals(3)
        self.sb_slope_body.setSingleStep(0.005)
        self.sb_slope_body.setValue(float(params.get('slope_body', ag_core.DEFAULT_SLOPE_BODY)))
        self.sb_slope_body.setToolTip(
            "Sloped threshold: the edge is traced over the negatives' main body on the "
            "other channel, from this quantile to 1 minus it (0.02: 2% to 98%).")
        add_row("Sloped: main body", self.sb_slope_body)
        self.sb_slope_slices = block_wheel(QSpinBox())
        self.sb_slope_slices.setRange(ag_core.SLOPE_MIN_SLICES, 100)
        self.sb_slope_slices.setValue(int(params.get('slope_slices', ag_core.DEFAULT_SLOPE_SLICES)))
        self.sb_slope_slices.setToolTip(
            "Sloped threshold: the number of slices of equal width the main body is cut into.")
        add_row("Sloped: slices", self.sb_slope_slices)
        self.sb_slope_min = block_wheel(QSpinBox())
        self.sb_slope_min.setRange(ag_core.MIN_EVENTS, 100000)
        self.sb_slope_min.setSingleStep(50)
        self.sb_slope_min.setValue(int(params.get('slope_min_events',
                                                  ag_core.DEFAULT_SLOPE_MIN_EVENTS)))
        self.sb_slope_min.setToolTip(
            "Sloped threshold: the fewest negative events a slice needs; smaller slices are "
            f"left out. With fewer than {ag_core.SLOPE_MIN_SLICES} slices left, a straight "
            "threshold is used.")
        add_row("Sloped: events per slice", self.sb_slope_min)

    def _build_2dsep_ui(self, params: dict, outer: QVBoxLayout, gate_def: dict):
        """Two-column form for 2dsep gates (X axis | Y axis)."""
        default_algo = gate_def.get('algorithm', 'tail')

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(6)

        ch_x = gate_def.get('gate_marker_x', 'X')
        ch_y = gate_def.get('gate_marker_y', 'Y') or 'Y'

        # Header row
        grid.addWidget(QLabel(f"<b>{ch_x} axis</b>"), 0, 1)
        grid.addWidget(QLabel(f"<b>{ch_y} axis</b>"), 0, 2)

        # Algorithm combos
        grid.addWidget(QLabel("Algorithm"), 1, 0)
        self.cb_algo_x = block_wheel(QComboBox())
        self.cb_algo_y = block_wheel(QComboBox())
        axis_algos = [a for a in ag_core.ALGORITHMS_BY_GATE_TYPE['2dsep']
                      if a != ag_core.ALGORITHM_IMPORTED]
        for cb, key in ((self.cb_algo_x, 'algorithm_x'),
                        (self.cb_algo_y, 'algorithm_y')):
            cb.addItems(axis_algos)
            cb.setToolTip("'replicate' takes this axis's threshold from another gate or a "
                          "reference population; choose the source on the Hierarchy tab.")
            val = params.get(key, '') or default_algo
            if val in axis_algos:
                cb.setCurrentText(val)
            block_wheel(cb)
            colour_algorithm_items(cb, ag_core.algorithm_colour)
        grid.addWidget(self.cb_algo_x, 1, 1)
        grid.addWidget(self.cb_algo_y, 1, 2)

        # Tail fraction
        grid.addWidget(QLabel("Tail fraction"), 2, 0)
        self.sb_tail_x = block_wheel(DecadeSpinBox())
        self.sb_tail_y = block_wheel(DecadeSpinBox())
        self._show_tail(self.sb_tail_x, params, '_x')
        self._show_tail(self.sb_tail_y, params, '_y')
        grid.addWidget(self.sb_tail_x, 2, 1)
        grid.addWidget(self.sb_tail_y, 2, 2)

        # Mixture components
        grid.addWidget(QLabel("Mixture components"), 3, 0)
        self.sb_mix_x = block_wheel(QSpinBox())
        self.sb_mix_x.setToolTip(
            'Number of groups of cells expected on this axis, for example 2 for negative and positive. Used by '
            'the mixture algorithms.')
        self.sb_mix_y = block_wheel(QSpinBox())
        self.sb_mix_y.setToolTip(
            'Number of groups of cells expected on this axis, for example 2 for negative and positive. Used by '
            'the mixture algorithms.')
        for sb, key in ((self.sb_mix_x, 'mixture_components_x'),
                        (self.sb_mix_y, 'mixture_components_y')):
            sb.setRange(2, 6)
            sb.setValue(int(params.get(key, 2)))
        grid.addWidget(self.sb_mix_x, 3, 1)
        grid.addWidget(self.sb_mix_y, 3, 2)

        self.cb_cut_x = self._cut_combo(params.get('mixture_cut_x', params.get('mixture_cut', 'outer')))
        self.cb_cut_y = self._cut_combo(params.get('mixture_cut_y', params.get('mixture_cut', 'outer')))
        grid.addWidget(self.cb_cut_x, 7, 1)
        grid.addWidget(self.cb_cut_y, 7, 2)
        grid.addWidget(QLabel("Mixture cut"), 7, 0)

        grid.addWidget(QLabel("Threshold factor"), 8, 0)
        self.sb_factor_x = _threshold_factor_spin(ag_core.threshold_factor(params, '_x'))
        self.sb_factor_y = _threshold_factor_spin(ag_core.threshold_factor(params, '_y'))
        grid.addWidget(self.sb_factor_x, 8, 1)
        grid.addWidget(self.sb_factor_y, 8, 2)

        # Quantile trim (shared — one row)
        grid.addWidget(QLabel("Quantile trim"), 4, 0)
        self.sb_quantile_trim = block_wheel(QDoubleSpinBox())
        self.sb_quantile_trim.setRange(0.0, 0.1)
        self.sb_quantile_trim.setDecimals(4)
        self.sb_quantile_trim.setSingleStep(0.0005)
        self._show_default(self.sb_quantile_trim, params, 'quantile_trim',
                           ag_core.trim_quantile(params))
        self.sb_quantile_trim.setToolTip("Applied to both axes before threshold calculation.")
        grid.addWidget(self.sb_quantile_trim, 4, 1, 1, 2)  # span both columns

        # Axis crop window for the calculation (R region.xmin/xmax/ymin/ymax)
        grid.addWidget(QLabel("Axis lo (calc crop)"), 5, 0)
        self.sb_axis_lo_x = block_wheel(QDoubleSpinBox())
        self.sb_axis_lo_y = block_wheel(QDoubleSpinBox())
        for sb, key, axis in ((self.sb_axis_lo_x, 'axis_lo_x', 'x'),
                              (self.sb_axis_lo_y, 'axis_lo_y', 'y')):
            sb.setRange(0.0, 1.0)
            sb.setDecimals(3)
            sb.setSingleStep(0.01)
            axis_algo = params.get(f'algorithm_{axis}') or default_algo
            self._show_default(sb, params, key,
                               ag_core.axis_window(gate_def, axis, axis_algo)[0])
            sb.setToolTip(
                "Crops the data fed into the threshold calculation to "
                "this fraction of the axis's own min-max range. Default 0 for "
                "'tail', 'robust_tail' and 'blend', else 0.01."
            )
        grid.addWidget(self.sb_axis_lo_x, 5, 1)
        grid.addWidget(self.sb_axis_lo_y, 5, 2)

        grid.addWidget(QLabel("Axis hi (calc crop)"), 6, 0)
        self.sb_axis_hi_x = block_wheel(QDoubleSpinBox())
        self.sb_axis_hi_y = block_wheel(QDoubleSpinBox())
        for sb, key, axis in ((self.sb_axis_hi_x, 'axis_hi_x', 'x'),
                              (self.sb_axis_hi_y, 'axis_hi_y', 'y')):
            sb.setRange(0.0, 1.0)
            sb.setDecimals(3)
            sb.setSingleStep(0.01)
            self._show_default(sb, params, key, ag_core.axis_window(gate_def, axis, None)[1])
            sb.setToolTip(
                "Crops the data fed into the threshold calculation to "
                "this fraction of the axis's own min-max range. Default 0.99."
            )
        grid.addWidget(self.sb_axis_hi_x, 6, 1)
        grid.addWidget(self.sb_axis_hi_y, 6, 2)

        # Sloped thresholds (shared by both axes)
        self._has_slope = True
        rows = iter((9, 10, 11, 12))

        def add_row(text, widget):
            r = next(rows)
            grid.addWidget(QLabel(text), r, 0)
            grid.addWidget(widget, r, 1, 1, 2)

        self._add_slope_rows(params, add_row)

        grid.addWidget(QLabel("Threshold shift"), 13, 0)
        self.sb_shift_x = self._shift_spin(params, 'x')
        self.sb_shift_y = self._shift_spin(params, 'y')
        grid.addWidget(self.sb_shift_x, 13, 1)
        grid.addWidget(self.sb_shift_y, 13, 2)
        grid.addWidget(QLabel("Calculated on"), 14, 0)
        self.cb_within_x = self._within_combo(params.get('within_x'), ch_y)
        self.cb_within_y = self._within_combo(params.get('within_y'), ch_x)
        self.cb_within_x.activated.connect(
            lambda _i: self.cb_within_x.currentData() and self.cb_within_y.setCurrentIndex(0))
        self.cb_within_y.activated.connect(
            lambda _i: self.cb_within_y.currentData() and self.cb_within_x.setCurrentIndex(0))
        grid.addWidget(self.cb_within_x, 14, 1)
        grid.addWidget(self.cb_within_y, 14, 2)

        outer.addLayout(grid)

    @staticmethod
    def _within_combo(current, other: str) -> QComboBox:
        """Events an axis's threshold is calculated on: all, or one side of
        the *other* channel's threshold."""
        cb = block_wheel(QComboBox())
        for value, text in (('', 'all cells'), ('-', f'{other} negative cells'),
                            ('+', f'{other} positive cells')):
            cb.addItem(text, value)
        cb.setCurrentIndex(max(cb.findData(current or ''), 0))
        cb.setToolTip(
            f"Cells this threshold is calculated on. On one side of {other} only, the threshold "
            f"of {other} is calculated first (CCR7 on the CD45RA negative T cells, say, where its "
            "two populations are clearest). It can be set for one of the two axes.")
        return cb

    @staticmethod
    def _cut_combo(current: str) -> QComboBox:
        """Which two mixture components, ordered by mean, cross at the
        threshold."""
        cb = QComboBox()
        for value, text in MIXTURE_CUT_CHOICES:
            cb.addItem(text, value)
        cb.setCurrentIndex(max(cb.findData(current), 0))
        cb.setToolTip(MIXTURE_CUT_TOOLTIP)
        block_wheel(cb)
        return cb

    def accept(self):
        params = self.gate_def.setdefault('gate_param', {})
        self._store(params, 'quantile_trim', self.sb_quantile_trim)
        if self._is_2dsep:
            params['algorithm_x']          = self.cb_algo_x.currentText()
            params['algorithm_y']          = self.cb_algo_y.currentText()
            self._store_tail(params, self.sb_tail_x, '_x')
            self._store_tail(params, self.sb_tail_y, '_y')
            params['mixture_components_x'] = int(self.sb_mix_x.value())
            params['mixture_components_y'] = int(self.sb_mix_y.value())
            params['mixture_cut_x']        = self.cb_cut_x.currentData()
            params['mixture_cut_y']        = self.cb_cut_y.currentData()
            self._store(params, 'axis_lo_x', self.sb_axis_lo_x)
            self._store(params, 'axis_hi_x', self.sb_axis_hi_x)
            self._store(params, 'axis_lo_y', self.sb_axis_lo_y)
            self._store(params, 'axis_hi_y', self.sb_axis_hi_y)
            params.pop('threshold_factor', None)
            _set_threshold_factor(params, 'threshold_factor_x', self.sb_factor_x.value())
            _set_threshold_factor(params, 'threshold_factor_y', self.sb_factor_y.value())
            self._set_or_drop(params, 'threshold_shift_x', float(self.sb_shift_x.value()))
            self._set_or_drop(params, 'threshold_shift_y', float(self.sb_shift_y.value()))
            self._set_or_drop(params, 'within_x', self.cb_within_x.currentData())
            self._set_or_drop(params, 'within_y', self.cb_within_y.currentData())
        else:
            self._store(params, 'axis_lo', self.sb_axis_lo)
            self._store(params, 'axis_hi', self.sb_axis_hi)
            self._store_tail(params, self.sb_tail_fraction)
            params['mixture_components'] = int(self.sb_mixture_components.value())
            params['mixture_cut']        = self.cb_mixture_cut.currentData()
            params['width_sd']           = float(self.sb_width_sd.value())
            _set_threshold_factor(params, 'threshold_factor', self.sb_threshold_factor.value())
            if self._is_free:
                params['debris_algorithm'] = self.cb_debris_algorithm.currentText()
                for axis, sb in self.sb_edge.items():
                    params[f'edge_density_{axis}'] = float(sb.value())
            if self._is_1dsep:
                self._set_or_drop(params, 'threshold_shift_x', float(self.sb_shift.value()))
                self._set_or_drop(params, 'negatives_may_lack',
                                  self.chk_negatives_may_lack.isChecked())
                self._set_or_drop(params, 'lower_on_positive', self.chk_lower.isChecked())
        if self._has_slope:
            params['slope_negatives'] = self.cb_slope_negatives.currentData()
            params['slope_body'] = float(self.sb_slope_body.value())
            params['slope_slices'] = int(self.sb_slope_slices.value())
            params['slope_min_events'] = int(self.sb_slope_min.value())
        super().accept()


class _QuadrantPicker(QWidget):
    """Tick boxes for the quadrants a 2dsep population covers, laid out as
    on the plot (X+ on the right, Y+ at the top). ``touched`` is set once
    the user ticks or unticks one."""

    _LAYOUT = (('x-y+', 0, 0), ('x+y+', 0, 1), ('x-y-', 1, 0), ('x+y-', 1, 1))

    def __init__(self, region: str | None = None, parent=None):
        super().__init__(parent)
        self.touched = False
        grid = QGridLayout(self)
        grid.setContentsMargins(4, 0, 4, 0)
        grid.setSpacing(2)
        self._boxes = {}
        for quadrant, row, col in self._LAYOUT:
            box = QCheckBox(quadrant.upper().replace('-', '\u2212'))
            box.setToolTip('Tick to include this quadrant of the plot in the population.')
            box.clicked.connect(self._on_clicked)
            grid.addWidget(box, row, col)
            self._boxes[quadrant] = box
        self.setToolTip(
            "Quadrants of the plot this population covers. X+ is at or above the "
            "X threshold, Y+ at or above the Y threshold. Two quadrants on one side "
            "make a population of that whole side.")
        self.set_region(region)

    def _on_clicked(self, _checked=False):
        self.touched = True

    def set_region(self, region: str | None):
        chosen = set(ag_core.region_quadrants(region))
        for quadrant, box in self._boxes.items():
            box.setChecked(quadrant in chosen)

    def region(self) -> str:
        return ag_core.join_quadrants(q for q, box in self._boxes.items() if box.isChecked())


class _SidePicker(QComboBox):
    """Side of the separation threshold a 1dsep population takes.
    ``touched`` is set once the user picks one."""

    def __init__(self, region: str | None = None, parent=None):
        super().__init__(parent)
        self.touched = False
        self.addItem("Below", ag_core.REGION_BELOW)
        self.addItem("Above", ag_core.REGION_ABOVE)
        self.setToolTip(
            "Side of the separation parameter's threshold this population takes: "
            "Below (events under the threshold) or Above (events at or above it).")
        self.activated.connect(self._on_activated)
        self.set_region(region)

    def _on_activated(self, _index=0):
        self.touched = True

    def set_region(self, region: str | None):
        self.setCurrentIndex(self.findData(region))

    def region(self) -> str | None:
        return self.currentData()


class GateEditDialog(QDialog):
    """Create-or-edit dialog for a single GateDefinition.

    The dialog operates on a deep copy of the supplied gate dict and
    writes back into the original on Accept; this lets the caller skip
    rollback handling on Cancel.  All combos pre-populate from the
    current experiment's channel and gate lists; Time, ribbon and
    event_id are never offered as axes.

    Parameters
    ----------
    gate_def
        The dict to edit.  Must at minimum carry the GateDefinition
        keys; missing keys are filled with defaults.  Modified in
        place on Accept.
    state
        The shared GatingModelState — used to populate the parent-gate
        combo from existing gates.
    controller
        The Honeychrome controller — used to populate axis channel
        combos from the current experiment.
    is_new
        ``True`` if this gate has not yet been added to
        ``state.gate_definitions`` — affects the dialog title only.
    """

    def __init__(self, gate_def: dict, state: GatingModelState,
                 controller, is_new: bool = False, parent=None):
        super().__init__(parent)
        self.gate_def = gate_def
        self.state = state
        self.controller = controller
        self.is_new = is_new

        self.setWindowTitle(
            ("Add gate" if is_new else "Edit gate") +
            f" — {gate_def.get('gate_name', '(unnamed)')}"
        )
        self.setModal(True)
        self.resize(640, 560)

        # Working copies of mutable substructures.  These get written
        # back into self.gate_def on accept().
        self._working_populations: dict = deepcopy(
            gate_def.get('populations') or {}
        )
        # Tracks the gate type as of the last _on_type_changed call so we
        # only reset populations on an actual change, not on the initial
        # combo population during _build_ui().
        self._last_seen_type: str = gate_def.get('gate_type', 'free')

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)

        # --- Basic identity ---
        self.le_name = QLineEdit(self.gate_def.get('gate_name', ''))
        self.le_name.setToolTip("Unique gate name (used as a key in trained_boundaries).")
        form.addRow("Gate name", self.le_name)

        # --- Gate type ---
        self.cb_type = block_wheel(QComboBox())
        self.cb_type.setToolTip(
            'What kind of gate this is.\nsinglets: a band around single cells on two size channels.\n1dsep: one '
            'threshold on one marker.\n2dsep: a threshold on each of two markers, giving quadrants.\nfree: a shape '
            'drawn on two markers.\nreplicate: the thresholds of another gate, used again here.')
        self.cb_type.addItems(list(GATE_TYPES))
        current_type = self.gate_def.get('gate_type', 'free')
        idx = self.cb_type.findText(current_type)
        if idx >= 0:
            self.cb_type.setCurrentIndex(idx)
        self.cb_type.currentTextChanged.connect(self._on_type_changed)
        form.addRow("Gate type", self.cb_type)

        self.lbl_type_change_notice = QLabel("")
        self.lbl_type_change_notice.setStyleSheet("color: #b06000; font-style: italic;")
        self.lbl_type_change_notice.setWordWrap(True)
        form.addRow("", self.lbl_type_change_notice)

        # --- Axis channels ---
        # Channel pool: by default fluorescence + scatter (so FSC/SSC
        # gates work), but the user can include all channels via the
        # checkbox below.
        self.cb_include_all_channels = QCheckBox("Show all channels (including scatter)")
        self.cb_include_all_channels.setToolTip(
            'List forward and side scatter and the other channels as well as the fluorescence channels.')
        self.cb_include_all_channels.setChecked(True)
        self.cb_include_all_channels.toggled.connect(self._populate_axis_combos)

        self.cb_marker_x = block_wheel(QComboBox())
        self.cb_marker_x.setToolTip('The channel on the x axis of the gate.')
        self.cb_marker_y = block_wheel(QComboBox())
        self.cb_marker_y.setToolTip('The channel on the y axis of the gate.')
        self._populate_axis_combos()

        self.lbl_marker_x = QLabel("X-axis channel")
        self.lbl_marker_y = QLabel("Y-axis channel")
        form.addRow(self.lbl_marker_x, self.cb_marker_x)
        form.addRow(self.lbl_marker_y, self.cb_marker_y)

        # 1dsep only: which plot axis carries the separation parameter.
        self.lbl_sep_axis = QLabel("Separation drawn on")
        self.cb_sep_axis = block_wheel(QComboBox())
        self.cb_sep_axis.addItem("X axis", 'x')
        self.cb_sep_axis.addItem("Y axis", 'y')
        sep_axis = self.gate_def.get('sep_axis') or (
            self.state.default_sep_axis if self.is_new else 'x')
        self._select_combo_by_data(self.cb_sep_axis, sep_axis)
        self.cb_sep_axis.setToolTip(
            "Plot axis the separation parameter is drawn on; the view parameter "
            "takes the other axis. A histogram view always draws the separation "
            "parameter on the x axis.")
        form.addRow(self.lbl_sep_axis, self.cb_sep_axis)
        form.addRow("", self.cb_include_all_channels)
        self.cb_marker_y.currentIndexChanged.connect(self._update_axis_labels)
        self.cb_marker_x.currentIndexChanged.connect(self._sync_quadrant_pickers)
        self.cb_marker_y.currentIndexChanged.connect(self._sync_quadrant_pickers)
        self.cb_marker_x.currentIndexChanged.connect(self._sync_side_pickers)

        # --- Parent gate and population ---
        self.cb_parent_gate = block_wheel(QComboBox())
        self.cb_parent_gate.setToolTip(
            'The gate above this one in the hierarchy. "(root)" means the gate is drawn on all events.')
        self.cb_parent_gate.addItem("(root)")
        for g in self.state.gate_definitions:
            name = g.get('gate_name')
            if name and name != self.gate_def.get('gate_name'):
                self.cb_parent_gate.addItem(name)
        parent_name = self.gate_def.get('parent_gate')
        if parent_name:
            idx = self.cb_parent_gate.findText(parent_name)
            if idx >= 0:
                self.cb_parent_gate.setCurrentIndex(idx)
        self.cb_parent_gate.currentTextChanged.connect(self._populate_parent_popul_combo)
        form.addRow("Parent gate", self.cb_parent_gate)

        self.cb_parent_popul = block_wheel(QComboBox())
        self.cb_parent_popul.setToolTip('The population of the parent gate that this gate is drawn on.')
        self._populate_parent_popul_combo()
        form.addRow("Parent population", self.cb_parent_popul)

        # --- Algorithm ---
        self.cb_algorithm = block_wheel(QComboBox())
        self.cb_algorithm.setToolTip(
            'How the boundary is found from the training data. "imported" keeps the boundary as it was drawn. The'
            ' help of this page describes each one.')
        self._populate_algorithm_combo()
        self.cb_type.currentTextChanged.connect(self._populate_algorithm_combo)
        form.addRow("Algorithm", self.cb_algorithm)

        # --- Origin gate (only meaningful for replicate type) ---
        self.cb_origin_gate = block_wheel(QComboBox())
        self.cb_origin_gate.setToolTip('For a replicate gate: the gate whose thresholds are used.')
        self.cb_origin_gate.addItem("(none)")
        for g in self.state.gate_definitions:
            name = g.get('gate_name')
            if name and name != self.gate_def.get('gate_name'):
                self.cb_origin_gate.addItem(name)
        origin = self.gate_def.get('origin_gate')
        if origin:
            idx = self.cb_origin_gate.findText(origin)
            if idx >= 0:
                self.cb_origin_gate.setCurrentIndex(idx)
        self.cb_origin_gate.setEnabled(self.cb_type.currentText() == 'replicate')
        self.cb_type.currentTextChanged.connect(
            lambda t: self.cb_origin_gate.setEnabled(t == 'replicate')
        )
        form.addRow("Origin gate (replicate)", self.cb_origin_gate)

        outer.addLayout(form)

        # --- Populations editor ---
        pop_box = QGroupBox("Populations")
        pop_layout = QVBoxLayout(pop_box)

        self.tbl_populations = QTableWidget(0, 5)
        self.tbl_populations.setHorizontalHeaderLabels(["Name", "Label", "Position",
                                                        "Quadrants", "Side"])
        set_column_help(self.tbl_populations, {
            'Name': 'Name of the population. It must be unique within the gate.',
            'Label': 'Name shown on plots and in results.',
            'Position': 'Which part of the gate the population is.',
            'Quadrants': 'For gates with two thresholds: the quadrants that make up the population.',
            'Side': 'For gates with one threshold: whether the population is above or below it.',
        })
        self.tbl_populations.horizontalHeader().setStretchLastSection(False)
        self.tbl_populations.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch
        )
        self.tbl_populations.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.Stretch
        )
        self.tbl_populations.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeToContents
        )
        self.tbl_populations.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeToContents
        )
        self.tbl_populations.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.ResizeToContents
        )
        pop_layout.addWidget(self.tbl_populations)

        pop_btn_row = QHBoxLayout()
        self.btn_pop_add    = QPushButton("Add row")
        self.btn_pop_add.setToolTip('Add a population to this gate.')
        self.btn_pop_remove = QPushButton("Remove selected")
        self.btn_pop_remove.setToolTip('Remove the selected population.')
        self.btn_pop_reset  = QPushButton("Reset to type default")
        self.btn_pop_reset.setToolTip('Replace the populations with the usual ones for this type of gate.')
        self.btn_pop_add.clicked.connect(self._add_population_row)
        self.btn_pop_remove.clicked.connect(self._remove_selected_population_row)
        self.btn_pop_reset.clicked.connect(self._reset_populations_to_default)
        pop_btn_row.addWidget(self.btn_pop_add)
        pop_btn_row.addWidget(self.btn_pop_remove)
        pop_btn_row.addWidget(self.btn_pop_reset)
        pop_btn_row.addStretch()
        pop_layout.addLayout(pop_btn_row)

        outer.addWidget(pop_box)

        # --- OK / Cancel ---
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

        # Initial population of the table.
        self._refresh_population_table()
        # Apply enable/disable rules that depend on the initial gate type
        # (e.g. greying out the Y combo for 1dsep / replicate).
        self._on_type_changed(self.cb_type.currentText())

    # ------------------------------------------------------------------
    # Helpers for populating combos / the populations table
    # ------------------------------------------------------------------

    def _populate_axis_combos(self):
        """Re-populate X and Y axis combos based on the current filter.

        Each combo stores the bare channel name as ``itemData`` and
        shows "channel — antigen" as the visible text.  When repopulating
        we must compare against ``currentData`` (the channel) — not
        ``currentText`` (the display string) — or selections are lost
        whenever the scatter-channel filter is toggled.
        """
        include_scatter = self.cb_include_all_channels.isChecked()
        channels = _gateable_channels(self.controller, include_scatter=include_scatter)

        prev_x = self.cb_marker_x.currentData() or self.gate_def.get('gate_marker_x', '')
        prev_y = self.cb_marker_y.currentData() or self.gate_def.get('gate_marker_y') or ''

        self.cb_marker_x.blockSignals(True)
        self.cb_marker_y.blockSignals(True)
        try:
            self.cb_marker_x.clear()
            self.cb_marker_y.clear()
            # First Y-axis entry is the "(none)" sentinel for 1D gates.
            self.cb_marker_y.addItem("(none)", None)
            for ch in channels:
                antigen = _channel_to_antigen(self.controller, ch)
                display = ch if antigen == ch else f"{ch} — {antigen}"
                self.cb_marker_x.addItem(display, ch)
                self.cb_marker_y.addItem(display, ch)
            self._select_combo_by_data(self.cb_marker_x, prev_x)
            if prev_y:
                self._select_combo_by_data(self.cb_marker_y, prev_y)
        finally:
            self.cb_marker_x.blockSignals(False)
            self.cb_marker_y.blockSignals(False)
        self._update_axis_labels()

    def _update_axis_labels(self, *_args):
        """Name the axis fields after their role: a 1dsep gate has a
        separation parameter and a view parameter (or a histogram)."""
        if not hasattr(self, 'lbl_sep_axis'):
            return
        one_d = self.cb_type.currentText() == '1dsep'
        self.lbl_marker_x.setText("Separation parameter (sep)" if one_d else "X-axis channel")
        self.lbl_marker_y.setText("View parameter (view)" if one_d else "Y-axis channel")
        self.cb_marker_y.setItemText(0, "Histogram" if one_d else "(none)")
        has_view = self.cb_marker_y.currentData() is not None
        self.cb_sep_axis.setEnabled(one_d and has_view)
        self.lbl_sep_axis.setEnabled(one_d and has_view)

    @staticmethod
    def _select_combo_by_data(combo: QComboBox, value: str):
        """Set a combo's current index to the row whose itemData equals *value*."""
        for i in range(combo.count()):
            if combo.itemData(i) == value:
                combo.setCurrentIndex(i)
                return

    def _populate_parent_popul_combo(self):
        """Populate the parent-population combo from the selected parent gate."""
        self.cb_parent_popul.clear()
        parent_name = self.cb_parent_gate.currentText()
        if parent_name == "(root)":
            self.cb_parent_popul.addItem("root")
            return
        parent = self.state.gate_by_name(parent_name)
        if parent is None:
            self.cb_parent_popul.addItem("(none)")
            return
        pops = list((parent.get('populations') or {}).keys())
        if not pops:
            self.cb_parent_popul.addItem("(none)")
            return
        self.cb_parent_popul.addItems(pops)
        # Restore the persisted parent_popul if it still exists.
        existing = self.gate_def.get('parent_popul')
        if existing:
            idx = self.cb_parent_popul.findText(existing)
            if idx >= 0:
                self.cb_parent_popul.setCurrentIndex(idx)

    def _populate_algorithm_combo(self):
        """Populate the algorithm combo from the current gate type."""
        gate_type = self.cb_type.currentText()
        algos = list(ALGORITHMS_BY_GATE_TYPE.get(gate_type, []))
        # 'imported' applies the stored boundary, so it needs a boundary of this gate type.
        if not self.gate_def.get('template') or self.gate_def.get('gate_type') != gate_type:
            algos = [a for a in algos if a != ag_core.ALGORITHM_IMPORTED]
        prev = self.cb_algorithm.currentText() or self.gate_def.get('algorithm', '')
        self.cb_algorithm.blockSignals(True)
        try:
            self.cb_algorithm.clear()
            self.cb_algorithm.addItems(algos)
            if prev in algos:
                self.cb_algorithm.setCurrentText(prev)
            else:
                # Pick the type's default if the previous choice isn't valid.
                default = _default_algorithm_for_type(gate_type)
                if default in algos:
                    self.cb_algorithm.setCurrentText(default)
        finally:
            self.cb_algorithm.blockSignals(False)
        colour_algorithm_items(self.cb_algorithm, ag_core.algorithm_colour)

    def _on_type_changed(self, new_type: str):
        """Adjust dependent fields when the gate type changes.

        Between 1dsep and 2dsep the population names are kept, so gates
        drawn on them stay attached; their regions are converted on accept
        (ag_review.convert_threshold_regions). Any other change resets the
        populations table to the new type's defaults; accept refuses a
        change that leaves gates below without their parent population.
        """
        # Y-axis combo is disabled only for replicate gates (no display axes).
        # 1dsep gates can carry a display Y channel so the tile shows a biplot
        # background rather than a histogram-only view.
        is_2d_like = new_type in ('1dsep', '2dsep', 'free', 'singlets')
        self.cb_marker_y.setEnabled(is_2d_like)
        self._update_axis_labels()
        self._sync_quadrant_pickers()
        self._sync_side_pickers()

        if new_type == self._last_seen_type:
            return
        previous, self._last_seen_type = self._last_seen_type, new_type

        if {previous, new_type} <= set(ag_core.THRESHOLD_TYPES):
            if new_type == '2dsep':
                notice = ("Population names are kept, so the gates below stay attached. Each "
                          "side becomes two quadrants; untick one in the Quadrants column to "
                          "keep only part of that side.")
            else:
                notice = ("Population names are kept, so the gates below stay attached; each "
                          "takes its side of the separation parameter when you press OK.")
            if not self.is_new:
                notice += " Mixture components return to 2."
            self.lbl_type_change_notice.setText(notice)
            return
        default_pops = _default_populations_for_type(new_type)
        current_pops = self._read_populations_from_table()
        if set(current_pops.keys()) != set(default_pops.keys()):
            self._working_populations = default_pops
            self._refresh_population_table()
            pop_list = ', '.join(default_pops.keys()) or '(none)'
            self.lbl_type_change_notice.setText(
                f"Populations reset to default for '{new_type}': {pop_list}. "
                f"Re-apply any custom labels if needed."
            )
        else:
            self.lbl_type_change_notice.setText("")

    # ------------------------------------------------------------------
    # Populations table helpers
    # ------------------------------------------------------------------

    def _refresh_population_table(self):
        """Repopulate the populations table from `self._working_populations`."""
        self.tbl_populations.setRowCount(0)
        for name, meta in self._working_populations.items():
            self._add_population_row(name=name,
                                     label=meta.get('label', name),
                                     pos=meta.get('label_pos', 1),
                                     region=meta.get('region'))
        self._sync_quadrant_pickers()

    def _sync_quadrant_pickers(self, *_args):
        """Show the Quadrants column for 2dsep gates only. A row still on a
        side of the 1dsep separation parameter, and not ticked by hand, shows
        that side as the two quadrants on the axis now carrying the
        parameter (none ticked when neither axis does)."""
        if not hasattr(self, 'tbl_populations'):
            return
        two_d = self.cb_type.currentText() == '2dsep'
        self.tbl_populations.setColumnHidden(3, not two_d)
        if not two_d:
            return
        sep = self.gate_def.get('gate_marker_x')
        x, y = self.cb_marker_x.currentData(), self.cb_marker_y.currentData()
        for row in range(self.tbl_populations.rowCount()):
            picker = self.tbl_populations.cellWidget(row, 3)
            item = self.tbl_populations.item(row, 0)
            region = item.data(Qt.UserRole) if item else None
            if not isinstance(picker, _QuadrantPicker) or picker.touched \
                    or region not in (ag_core.REGION_ABOVE, ag_core.REGION_BELOW):
                continue
            pops, _reason = ag_review.convert_threshold_regions(
                {'side': {'region': region}}, '1dsep', sep, None, '2dsep', x, y)
            picker.set_region(pops['side']['region'] if pops else None)
        self.tbl_populations.resizeRowsToContents()

    def _sync_side_pickers(self, *_args):
        """Show the Side column for 1dsep gates only. A row not set by hand
        shows the side it is saved with: its own side, the side of the 2dsep
        population it converts from, or else the side
        ag_core.population_regions gives it beside the other rows."""
        if not hasattr(self, 'tbl_populations'):
            return
        one_d = self.cb_type.currentText() == '1dsep'
        self.tbl_populations.setColumnHidden(4, not one_d)
        if not one_d:
            return
        pickers: dict = {}
        known: dict = {}
        for row in range(self.tbl_populations.rowCount()):
            picker = self.tbl_populations.cellWidget(row, 4)
            item = self.tbl_populations.item(row, 0)
            if not isinstance(picker, _SidePicker):
                continue
            region = item.data(Qt.UserRole) if item else None
            pickers[row] = picker
            if picker.touched:
                known[row] = picker.region()
            elif region in (ag_core.REGION_BELOW, ag_core.REGION_ABOVE):
                known[row] = region
            elif ag_core.region_quadrants(region):
                pops, _reason = ag_review.convert_threshold_regions(
                    {'side': {'region': region}}, '2dsep', self.gate_def.get('gate_marker_x'),
                    self.gate_def.get('gate_marker_y'), '1dsep',
                    self.cb_marker_x.currentData(), None)
                known[row] = pops['side']['region'] if pops else None
            else:
                known[row] = None
        inferred = ag_core.population_regions(
            {'gate_type': '1dsep',
             'populations': {row: ({'region': side} if side else {})
                             for row, side in known.items()}})
        for row, picker in pickers.items():
            if not picker.touched:
                picker.set_region(inferred.get(row))

    def _on_side_chosen(self, name_item: QTableWidgetItem, picker: _SidePicker):
        """Keep a side picked by hand on the row and re-infer the others."""
        name_item.setData(Qt.UserRole, picker.region())
        self._sync_side_pickers()

    def _add_population_row(self, name: str | None = None,
                            label: str | None = None,
                            pos: int = 1, region: str | None = None):
        """Append one row to the populations table.

        When called from the button the arguments default to a blank
        row that the user fills in.  When called from
        `_refresh_population_table` they carry the existing values.
        Qt connects the QPushButton clicked signal with a bool argument,
        which we deliberately ignore by accepting `name=None`.

        *region* (which side of the thresholds the population is on) is
        kept on the row, so renaming a population keeps its region. A 1dsep
        row added without one shows the side the other rows leave free.
        """
        # Treat the bool-from-clicked case as "no name supplied".
        if isinstance(name, bool) or name is None:
            name = ""
        if label is None:
            label = ""

        row = self.tbl_populations.rowCount()
        self.tbl_populations.insertRow(row)
        name_item = QTableWidgetItem(str(name))
        name_item.setData(Qt.UserRole, region)
        name_item.setData(_ORIGINAL_NAME_ROLE, str(name))
        self.tbl_populations.setItem(row, 0, name_item)
        self.tbl_populations.setItem(row, 1, QTableWidgetItem(str(label)))
        sb = block_wheel(QSpinBox())
        sb.setToolTip('Which part of the gate the population is.')
        sb.setRange(1, 8)
        sb.setValue(int(pos))
        self.tbl_populations.setCellWidget(row, 2, sb)
        self.tbl_populations.setCellWidget(row, 3, _QuadrantPicker(region))
        side = _SidePicker(region if region in (ag_core.REGION_BELOW,
                                                ag_core.REGION_ABOVE) else None)
        side.activated.connect(
            lambda _index, item=name_item, picker=side: self._on_side_chosen(item, picker))
        self.tbl_populations.setCellWidget(row, 4, side)
        self._sync_side_pickers()

    def _remove_selected_population_row(self):
        """Remove the highlighted row(s) from the populations table."""
        rows = sorted(
            {idx.row() for idx in self.tbl_populations.selectedIndexes()},
            reverse=True,
        )
        for r in rows:
            self.tbl_populations.removeRow(r)
        self._sync_side_pickers()

    def _reset_populations_to_default(self):
        """Reset the table to the default populations for the current type."""
        gate_type = self.cb_type.currentText()
        self._working_populations = _default_populations_for_type(gate_type)
        self._refresh_population_table()

    def _population_renames(self) -> dict:
        """{name the row was loaded with: name now} for renamed rows."""
        out = {}
        for row in range(self.tbl_populations.rowCount()):
            item = self.tbl_populations.item(row, 0)
            if item is None:
                continue
            original = item.data(_ORIGINAL_NAME_ROLE)
            name = ag_core.safe_name(item.text()).strip()
            if original and name and original != name:
                out[str(original)] = name
        return out

    def _read_populations_from_table(self) -> dict:
        """Read the populations table back into a dict (rejecting empty names)."""
        out: dict = {}
        for row in range(self.tbl_populations.rowCount()):
            name_item  = self.tbl_populations.item(row, 0)
            label_item = self.tbl_populations.item(row, 1)
            pos_widget = self.tbl_populations.cellWidget(row, 2)
            name  = ag_core.safe_name(name_item.text() if name_item else "").strip()
            label = ag_core.safe_name(label_item.text() if label_item else "").strip() or name
            pos   = int(pos_widget.value()) if isinstance(pos_widget, QSpinBox) else 1
            if not name:
                continue
            out[name] = {'label': label, 'label_pos': pos}
            region = name_item.data(Qt.UserRole) if name_item else None
            picker = self.tbl_populations.cellWidget(row, 3)
            if self.cb_type.currentText() == '2dsep' and isinstance(picker, _QuadrantPicker):
                region = picker.region()
            # 1dsep: the side shown, except for an untouched row still holding
            # its 2dsep quadrants, which accept converts.
            side = self.tbl_populations.cellWidget(row, 4)
            if self.cb_type.currentText() == '1dsep' and isinstance(side, _SidePicker) \
                    and (side.touched or self.is_new or not ag_core.region_quadrants(region)):
                region = side.region()
            if region:
                out[name]['region'] = region
        return out

    # ------------------------------------------------------------------
    # Accept — validate, then write everything back into self.gate_def
    # ------------------------------------------------------------------

    def accept(self):
        """Validate the form, write back into ``self.gate_def``, then close."""
        name = ag_core.safe_name(self.le_name.text()).strip()
        if not name:
            QMessageBox.warning(self, "Validation", "Gate name is required.")
            return

        # No name collisions with other gates.
        for g in self.state.gate_definitions:
            if g is self.gate_def:
                continue
            if g.get('gate_name') == name:
                QMessageBox.warning(
                    self, "Validation",
                    f"Another gate is already named '{name}'."
                )
                return

        gate_type = self.cb_type.currentText()
        marker_x = self.cb_marker_x.currentData() or ''
        # The "(none)" sentinel in the Y combo has itemData=None, so
        # currentData() returns None directly when no Y channel is set.
        marker_y = self.cb_marker_y.currentData() or None

        if gate_type != 'replicate' and not marker_x:
            QMessageBox.warning(self, "Validation",
                                "Separation parameter is required." if gate_type == '1dsep'
                                else "X-axis channel is required.")
            return
        if gate_type in ('2dsep', 'free', 'singlets') and not marker_y:
            QMessageBox.warning(
                self, "Validation",
                f"{gate_type} gates require a Y-axis channel."
            )
            return

        parent_text = self.cb_parent_gate.currentText()
        parent_gate = None if parent_text == "(root)" else parent_text

        parent_popul = self.cb_parent_popul.currentText() or 'root'
        if parent_popul in ("(none)",):
            parent_popul = 'root'

        # Validate parent_popul against the parent's *current* populations.
        # The combo is repopulated whenever parent_gate changes
        # (_populate_parent_popul_combo), but if the parent's populations
        # were edited or reset (e.g. via the type-change reset in
        # _on_type_changed) after this combo was last populated, a stale
        # selection can persist. A silent fallback to the full parent
        # array — rather than an explicit validation error — is what
        # produced the bogus CD45- counts in 'live T cells' against
        # 'CD3+', which no longer existed once CD3's populations were
        # named 'X+'/'X-'. Re-check here, at save time, against the
        # live parent definition rather than trusting the combo.
        if parent_gate is not None:
            parent_def = self.state.gate_by_name(parent_gate)
            valid_pops = set((parent_def.get('populations') or {}).keys()) if parent_def else set()
            if valid_pops and parent_popul not in valid_pops:
                QMessageBox.warning(
                    self, "Validation",
                    f"Parent population '{parent_popul}' does not exist on "
                    f"gate '{parent_gate}'. Available populations: "
                    f"{', '.join(sorted(valid_pops))}. Please reselect."
                )
                return

        algorithm = self.cb_algorithm.currentText() or _default_algorithm_for_type(gate_type)

        populations = self._read_populations_from_table()
        if gate_type != 'replicate' and not populations:
            QMessageBox.warning(
                self, "Validation",
                "Define at least one population (use 'Reset to type default' if unsure)."
            )
            return
        if gate_type == '2dsep':
            unticked = [p for p, m in populations.items()
                        if not ag_core.region_quadrants(m.get('region'))]
            if unticked:
                QMessageBox.warning(
                    self, "Validation",
                    "Tick at least one quadrant for "
                    + ", ".join(f"'{p}'" for p in unticked) + ".")
                return
        renames = {}
        if not self.is_new:
            populations, problem = ag_review.convert_threshold_regions(
                populations, self.gate_def.get('gate_type'), self.gate_def.get('gate_marker_x'),
                self.gate_def.get('gate_marker_y'), gate_type, marker_x, marker_y)
            if populations is None:
                QMessageBox.warning(self, "Validation", problem)
                return
            renames = {o: n for o, n in self._population_renames().items() if n in populations}
            removed = (set(self.gate_def.get('populations') or {}) - set(populations)
                       - set(renames))
            orphans = ag_review.orphaned_by_populations(
                self.state.gate_definitions, self.gate_def.get('gate_name'), removed)
            if orphans:
                QMessageBox.warning(
                    self, "Validation",
                    "These gates are drawn on populations this change removes: "
                    + ", ".join(f"'{o}'" for o in orphans)
                    + ". Keep those population names, or move or delete those gates first.")
                return

        origin_text = self.cb_origin_gate.currentText()
        origin_gate = None if origin_text in ("(none)", "") else origin_text
        if gate_type == 'replicate' and not origin_gate:
            QMessageBox.warning(
                self, "Validation",
                "Replicate gates require an origin gate."
            )
            return

        if renames:
            ag_review.rename_populations(self.state.gate_definitions,
                                         self.gate_def.get('gate_name'), renames,
                                         self.state.trained_boundaries)
        # A gate whose type changes starts from the default number of
        # mixture components (2) on every axis.
        if not self.is_new and gate_type != self.gate_def.get('gate_type'):
            gp = self.gate_def.get('gate_param') or {}
            for key in ('mixture_components', 'mixture_components_x', 'mixture_components_y'):
                gp.pop(key, None)

        # Write back into the supplied dict.  Caller takes ownership.
        self.gate_def['gate_name']     = name
        self.gate_def['gate_type']     = gate_type
        self.gate_def['gate_marker_x'] = marker_x
        self.gate_def['gate_marker_y'] = marker_y
        self.gate_def['sep_axis']      = (self.cb_sep_axis.currentData()
                                          if gate_type == '1dsep' and marker_y else 'x')
        self.gate_def['parent_gate']   = parent_gate
        self.gate_def['parent_popul']  = parent_popul
        self.gate_def['algorithm']     = algorithm
        self.gate_def['populations']   = populations
        self.gate_def['origin_gate']   = origin_gate
        # Initialise the substructure dicts if missing (they may be
        # filled later by `GateParamDialog` and the train worker).
        self.gate_def.setdefault('gate_param', {})
        self.gate_def.setdefault('stats_parent', {})
        _set_landmarks(self.gate_def, self.controller)

        super().accept()

class ReuseThresholdDialog(QDialog):
    """Choose the gates that copy a gate's threshold.

    One row per candidate (ag_review.threshold_reuse_candidates): the gate,
    the population it is drawn on, the channel it would copy and a note.
    Gates of the same name and gates copying the threshold already start
    ticked. ``selected()`` gives {gate: axes} of the ticked rows.
    """

    def __init__(self, gate_def: dict, candidates: list[dict], axis_label, parent=None):
        super().__init__(parent)
        name = gate_def['gate_name']
        self._items = []
        self.setWindowTitle(f"Re-use the threshold of '{name}'")
        self.resize(720, 560)
        outer = QVBoxLayout(self)
        chans = ', '.join(axis_label(ag_core.axis_channel(gate_def, a))
                          for a in ag_core.threshold_axes(gate_def))
        intro = QLabel(
            f"The gates ticked below copy the threshold of '{name}' on {chans} instead of "
            "calculating their own. With Fixed application they use its trained threshold; with "
            "Recalculate, the threshold it gets on each sample. Their training is cleared, and "
            "gates still as drawn become trainable. Unticking a gate that copies it already "
            "leaves that gate as it is.")
        intro.setWordWrap(True)
        outer.addWidget(intro)

        self.le_filter = QLineEdit()
        self.le_filter.setToolTip('Show only gates whose name or populations contain this text.')
        self.le_filter.setPlaceholderText("Filter by gate or population")
        self.le_filter.textChanged.connect(self._apply_filter)
        outer.addWidget(self.le_filter)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(4)
        self.tree.setHeaderLabels(["Gate", "Drawn on", "Copies", "Note"])
        set_column_help(self.tree, {
            'Gate': 'Tick the gates that should use this threshold.',
            'Drawn on': 'The population the gate is drawn on.',
            'Copies': 'The markers whose threshold it would use.',
            'Note': 'Anything to know before ticking the gate.',
        })
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setToolTip("Shift- or Ctrl-click to select several rows; ticking or unticking "
                             "one of them does the same to all.")
        self._spreading = False
        for c in candidates:
            notes = [text for flag, text in ((c['same_name'], "same name"),
                                             (c['copies'], "copies it already"),
                                             (c['imported'], "still as drawn")) if flag]
            item = QTreeWidgetItem([c['gate'], c['population'],
                                    ', '.join(axis_label(ch) for ch in c['axes'].values()),
                                    ', '.join(notes)])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked if c['same_name'] or c['copies'] else Qt.Unchecked)
            self.tree.addTopLevelItem(item)
            self._items.append((item, c))
        for col in range(4):
            self.tree.resizeColumnToContents(col)
        outer.addWidget(self.tree, 1)

        row = QHBoxLayout()
        for text, how, tip in (("Same name", 'same', "Tick the gates of the same name only."),
                               ("All shown", 'all', "Tick every gate the filter shows."),
                               ("None shown", 'none', "Untick every gate the filter shows.")):
            btn = QPushButton(text)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _c=False, h=how: self._tick(h))
            row.addWidget(btn)
        row.addStretch()
        self.lbl_count = QLabel()
        row.addWidget(self.lbl_count)
        outer.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Copy threshold")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        self.tree.itemChanged.connect(self._on_item_changed)
        self._update_count()

    def _on_item_changed(self, item, column: int):
        """A tick on a selected row applies to every selected row shown; the
        selection is kept so the rows can be toggled together again."""
        if self._spreading:
            return
        selected = [i for i in self.tree.selectedItems() if not i.isHidden()]
        if column == 0 and item in selected and len(selected) > 1:
            self._spreading = True
            try:
                for other in selected:
                    other.setCheckState(0, item.checkState(0))
            finally:
                self._spreading = False
            QTimer.singleShot(0, lambda rows=selected: [r.setSelected(True) for r in rows])
        self._update_count()

    def _apply_filter(self, text: str):
        needle = text.strip().lower()
        for item, c in self._items:
            item.setHidden(bool(needle) and needle not in c['gate'].lower()
                           and needle not in c['population'].lower())

    def _tick(self, how: str):
        for item, c in self._items:
            if how == 'same':
                item.setCheckState(0, Qt.Checked if c['same_name'] else Qt.Unchecked)
            elif not item.isHidden():
                item.setCheckState(0, Qt.Checked if how == 'all' else Qt.Unchecked)

    def _update_count(self, *_args):
        ticked = sum(1 for item, _c in self._items if item.checkState(0) == Qt.Checked)
        self.lbl_count.setText(f"{ticked} of {len(self._items)} ticked")

    def selected(self) -> dict:
        """{gate: axes} of the ticked rows."""
        return {c['gate']: dict(c['axes']) for item, c in self._items
                if item.checkState(0) == Qt.Checked}


class RenameGatesDialog(QDialog):
    """Find and replace text in the names of several gates at once.

    Typical use: a drop-in channel carries a different marker in this panel,
    so every 'CD40+ (population)' gate becomes 'CD159a+ (population)'. The
    part in brackets is kept because only the text found is replaced. The
    populations inside the gates (here 'CD40+') and the name the gates share
    with their replicates are renamed the same way, with the gates below
    them, their statistics parents and their trained boundaries following
    (see ag_review.plan_text_rename). The table previews every change.
    """

    def __init__(self, state: GatingModelState, names, parent=None):
        super().__init__(parent)
        self.state = state
        self._names = list(names)
        self._changes: list[dict] = []
        n = len(self._names)
        self.setWindowTitle(f"Rename {n} gate{'s' if n != 1 else ''}")
        self.resize(760, 560)
        outer = QVBoxLayout(self)

        intro = QLabel(
            "Replace text in the names of the selected gates. Only the text found changes, so "
            "'CD40+' → 'CD159a+' turns 'CD40+ (Naive B cells)' into 'CD159a+ (Naive B cells)'. "
            "Populations named with the same text are renamed too, and the gates below them "
            "stay attached. Trained boundaries are kept.")
        intro.setWordWrap(True)
        outer.addWidget(intro)

        form = QFormLayout()
        self.le_find = QLineEdit(self._shared_group())
        self.le_find.setToolTip('The text to look for in the gate names.')
        self.le_replace = QLineEdit()
        self.le_replace.setToolTip('The text to put in its place. Leave it empty to remove the text found.')
        form.addRow("Find:", self.le_find)
        form.addRow("Replace with:", self.le_replace)
        outer.addLayout(form)

        opts = QHBoxLayout()
        self.cb_case = QCheckBox("Match case")
        self.cb_case.setToolTip('Ticked: "cd4" does not find "CD4".')
        self.cb_case.setChecked(True)
        self.cb_pops = QCheckBox("Rename populations too")
        self.cb_pops.setChecked(True)
        self.cb_pops.setToolTip(
            "Apply the same replacement to the population names and labels inside the gates, "
            "so the statistics read 'CD159a+' rather than 'CD40+'.")
        self.cb_regex = QCheckBox("Regular expression")
        self.cb_regex.setToolTip(
            "Treat Find as a pattern rather than plain text. For example "
            "^(CD40|Perforin)\\+ finds 'CD40+' or 'Perforin+' at the start of a name, "
            "so both can be replaced in one go.")
        for cb in (self.cb_case, self.cb_pops, self.cb_regex):
            opts.addWidget(cb)
        opts.addStretch()
        outer.addLayout(opts)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Gate", "New name", "Populations"])
        set_column_help(self.tree, {
            'Gate': 'The name now.',
            'New name': 'The name after the change.',
            'Populations': 'The populations that are renamed with it.',
        })
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        outer.addWidget(self.tree, 1)

        self.lbl_count = QLabel()
        outer.addWidget(self.lbl_count)
        self.lbl_problems = QLabel()
        self.lbl_problems.setWordWrap(True)
        self.lbl_problems.setStyleSheet("color: #a00000;")
        self.lbl_problems.setVisible(False)
        outer.addWidget(self.lbl_problems)

        self._buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._buttons.button(QDialogButtonBox.Ok).setText("Rename")
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        outer.addWidget(self._buttons)

        for le in (self.le_find, self.le_replace):
            le.textChanged.connect(self._update)
        for cb in (self.cb_case, self.cb_pops, self.cb_regex):
            cb.toggled.connect(self._update)
        self._update()

    def _shared_group(self) -> str:
        """The name the selected gates share with their replicates, when
        they all share one (a sensible starting point for Find)."""
        groups = {ag_review.name_group(g) for g in self.state.gate_definitions
                  if g.get('gate_name') in set(self._names) and g.get('name_group')}
        return groups.pop() if len(groups) == 1 else ''

    def _update(self, *_args):
        try:
            changes, problems = ag_review.plan_text_rename(
                self.state.gate_definitions, self._names, self.le_find.text(),
                self.le_replace.text(), regex=self.cb_regex.isChecked(),
                match_case=self.cb_case.isChecked(), populations=self.cb_pops.isChecked())
        except ValueError as exc:
            changes, problems = [], [str(exc)]
        self._changes = changes
        self.tree.setUpdatesEnabled(False)
        try:
            self.tree.clear()
            self.tree.addTopLevelItems([
                QTreeWidgetItem([
                    c['gate'],
                    c['new_gate'] if c['new_gate'] != c['gate'] else '(unchanged)',
                    ", ".join(f"{o} → {n}" for o, n in c['populations'].items()),
                ]) for c in changes])
        finally:
            self.tree.setUpdatesEnabled(True)
        for col in range(3):
            self.tree.resizeColumnToContents(col)
        n = len(self._names)
        self.lbl_count.setText(f"{len(changes)} of {n} selected gate{'s' if n != 1 else ''} change.")
        self.lbl_problems.setText("\n".join(problems[:10])
                                  + (f"\nand {len(problems) - 10} more." if len(problems) > 10 else ''))
        self.lbl_problems.setVisible(bool(problems))
        self._buttons.button(QDialogButtonBox.Ok).setEnabled(bool(changes) and not problems)

    def changes(self) -> list[dict]:
        """The changes of ag_review.plan_text_rename for the accepted text."""
        return self._changes


class SplitGateDialog(QDialog):
    """Choose how a 2dsep gate is split into sequential 1dsep gates.

    One row per step, first step first: the separation parameter, its
    algorithm, its view parameter (the other channel, or a histogram) and
    the plot axis the separation is drawn on. "Swap order" separates on
    the other channel first. ``steps()`` gives the choices in order for
    ``ag_review.split_2dsep``.
    """

    _COLUMNS = ["Step", "Separation parameter", "Algorithm", "View parameter", "Separation drawn on"]

    def __init__(self, gate_def: dict, controller, default_algorithm: str, parent=None):
        super().__init__(parent)
        self.gate_def = gate_def
        self.controller = controller
        self.setWindowTitle(f"Split into 1D gates — {gate_def.get('gate_name', '')}")
        self.setModal(True)
        self.resize(720, 280)
        x, y = gate_def.get('gate_marker_x'), gate_def.get('gate_marker_y')
        params = gate_def.get('gate_param') or {}
        algos = list(ag_core.THRESHOLD_ALGORITHMS)
        self._algorithms = algos
        self._order = [x, y]
        self._choices = {}
        for ch, axis in ((x, 'x'), (y, 'y')):
            algo = params.get(f'algorithm_{axis}') or default_algorithm
            self._choices[ch] = {
                'algorithm': algo if algo in algos else 'tail',
                'view': y if ch == x else x,
                'sep_axis': axis,
            }

        outer = QVBoxLayout(self)
        intro = QLabel(
            "The first step separates the parent population on its parameter; on each "
            "side that holds a population of this gate, the second step separates on the "
            "other parameter. Populations keep their names, so the gates below them stay "
            "attached. The new gates use the algorithms chosen here and must be trained.")
        intro.setWordWrap(True)
        outer.addWidget(intro)
        self.tbl = QTableWidget(2, len(self._COLUMNS))
        self.tbl.setHorizontalHeaderLabels(self._COLUMNS)
        set_column_help(self.tbl, {
            'Step': 'The order of the two new gates.',
            'Separation parameter': 'The marker this step sets a threshold on.',
            'Algorithm': 'How the threshold is found from the training data.',
            'View parameter': (
                'The marker on the other axis of the plot, or a histogram. It does not change the gate.'),
            'Separation drawn on': 'The plot axis that shows the separation parameter.',
        })
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setSelectionMode(QAbstractItemView.NoSelection)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        for col, width in enumerate((40, 190, 110, 190)):
            self.tbl.setColumnWidth(col, width)
        outer.addWidget(self.tbl)
        row = QHBoxLayout()
        self.btn_swap = QPushButton("Swap order")
        self.btn_swap.setToolTip("Separate on the other parameter first.")
        self.btn_swap.clicked.connect(self._swap)
        row.addWidget(self.btn_swap)
        row.addStretch()
        outer.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        self._fill()

    def _label(self, ch: str) -> str:
        antigen = _channel_to_antigen(self.controller, ch)
        return ch if antigen == ch else f"{ch} — {antigen}"

    def _read(self):
        for r, ch in enumerate(self._order):
            algo = self.tbl.cellWidget(r, 2)
            view = self.tbl.cellWidget(r, 3)
            axis = self.tbl.cellWidget(r, 4)
            if algo is None:
                continue
            self._choices[ch] = {'algorithm': algo.currentText(), 'view': view.currentData(),
                                 'sep_axis': axis.currentData()}

    def _swap(self):
        self._read()
        self._order.reverse()
        self._fill()

    def _fill(self):
        for r, ch in enumerate(self._order):
            choice = self._choices[ch]
            other = self._order[1 - r]
            self.tbl.setItem(r, 0, QTableWidgetItem(str(r + 1)))
            self.tbl.setItem(r, 1, QTableWidgetItem(f"{self._label(ch)} (sep)"))
            algo = algorithm_combo(self._algorithms, choice['algorithm'], ag_core.algorithm_colour)
            view = block_wheel(QComboBox())
            view.addItem(f"{self._label(other)} (view)", other)
            view.addItem("Histogram", None)
            view.setCurrentIndex(0 if choice['view'] else 1)
            axis = block_wheel(QComboBox())
            axis.addItem("X axis", 'x')
            axis.addItem("Y axis", 'y')
            axis.setCurrentIndex(1 if choice['sep_axis'] == 'y' else 0)
            view.currentIndexChanged.connect(
                lambda _i, v=view, a=axis: a.setEnabled(v.currentData() is not None))
            axis.setEnabled(view.currentData() is not None)
            self.tbl.setCellWidget(r, 2, algo)
            self.tbl.setCellWidget(r, 3, view)
            self.tbl.setCellWidget(r, 4, axis)

    def steps(self) -> list[dict]:
        """[{channel, algorithm, view, sep_axis}] in gating order."""
        self._read()
        out = []
        for ch in self._order:
            c = self._choices[ch]
            out.append({'channel': ch, 'algorithm': c['algorithm'], 'view': c['view'],
                        'sep_axis': c['sep_axis'] if c['view'] else 'x'})
        return out


# ---------------------------------------------------------------------------
# Import/Setup tab
# ---------------------------------------------------------------------------

class _RecommendWorker(QThread):
    """Load one sample and recommend an algorithm per gate (see
    HierarchyTab._recommend_algorithms)."""

    finished = Signal(bool, str, object)   # ok, message, {gate_name: algorithm}

    def __init__(self, experiment_dir, sample_key, snapshot, gate_defs, channels,
                 transforms, tail_fraction: float | None = None, parent=None):
        super().__init__(parent)
        self._tail_fraction = tail_fraction
        self._experiment_dir = experiment_dir
        self._key = sample_key
        self._snap = snapshot
        self._gate_defs = gate_defs
        self._channels = channels
        self._transforms = transforms

    def run(self):
        try:
            out = load_unmixed(self._experiment_dir, self._key, self._snap,
                               max_events=DEFAULT_EVENTS_PER_SAMPLE, seed=TRAINING_SEED)
            data = ag_core.transform_columns(out['unmixed'], self._channels, self._transforms)
            idx = {ch: i for i, ch in enumerate(self._channels)}
            trained = ag_core.train_boundaries(self._gate_defs, data, idx,
                                               transforms=self._transforms,
                                               tissue=tissue_of_sample(self._key),
                                               tail_fraction=self._tail_fraction)
            recs = {}
            for g in self._gate_defs:
                parent = trained.parent_masks.get(g['gate_name'])
                sub = data[parent] if parent is not None else data
                recs[g['gate_name']] = ag_core.recommend_algorithm(g, sub, idx)
            self.finished.emit(True, '', recs)
        except Exception as exc:
            log.exception("algorithm recommendation failed")
            self.finished.emit(False, str(exc), {})


def _flowjo_experiment_channels(controller, transforms: dict | None = None) -> 'ag_flowjo.ExperimentChannels':
    """The experiment's unmixed channels in the form ag_flowjo aligns against;
    gate coordinates are converted to *transforms* ({channel: Transform},
    the experiment's display transforms when None)."""
    import honeychrome.settings as hc_settings
    channels = _experiment_channels(controller)
    fluorescence = _fluorescence_channels(controller)
    excluded = set(ALWAYS_EXCLUDED_CHANNELS) | set(getattr(hc_settings, 'af_channels', ()) or ())
    scatter = [c for c in channels if c not in fluorescence and c not in excluded]
    cytometer = ''
    try:
        cytometer = controller.experiment.settings.get('raw', {}).get('cytometer', '')
    except Exception:
        pass
    params = {}
    source = transforms if transforms is not None else (controller.unmixed_transformations or {})
    for ch, tr in source.items():
        try:
            params[ch] = ag_core.transform_params(tr)
        except Exception:
            continue
    return ag_flowjo.ExperimentChannels(
        channels=channels,
        fluorescence=fluorescence,
        scatter=scatter,
        antigens=_antigen_map(controller),
        transforms=params,
        singlet_pair=singlet_channels(cytometer),
    )


def _flowjo_matchers():
    """(fluorophore matcher, marker matcher) from the label databases."""
    from honeychrome.controller_components.label_matching import (
        get_fluorophore_db, get_marker_db, match_fluorophore, match_marker,
    )
    try:
        fluor_db, marker_db = get_fluorophore_db(), get_marker_db()
    except Exception:
        return None, None
    return (lambda n: match_fluorophore(n, fluor_db),
            lambda n: match_marker(n, marker_db))


class UnmixedGatePickerDialog(QDialog):
    """Choose gates of the Unmixed Data hierarchy to add to the model.

    *build(merge_siblings)* converts the hierarchy as Import from Unmixed
    Data does (``(gate_defs, report)``, names already unique against the
    model). The converted gates are shown as a tree to tick; sibling gates
    drawn on the same parameters become one gate while "Combine sibling
    gates" is ticked (the default), else separate gates. Gates already in the model are marked: every
    population of the gate matches a model population converted from the
    same hierarchy population, or one with the same path of population
    names.

    A ticked gate whose parent gate is not ticked is attached to a model
    population chosen in its "Attach to" column. The proposal is the model
    population matching its parent population in the hierarchy, as above,
    or else the only model population with that name. ``selected_gate_defs()``
    gives the ticked gates in hierarchy order, attached accordingly.
    """

    _COLUMNS = ["Gate", "Populations", "Parameters", "In model", "Attach to"]
    _ROOT = (None, 'root')

    def __init__(self, build, model_gate_defs: list, parent=None):
        super().__init__(parent)
        self._build = build
        self._model = list(model_gate_defs)
        self._candidates: list = []
        self._error = ''
        self._items: dict = {}
        self._combos: dict = {}
        self._model_paths = self._population_paths(self._model)
        self._choices = [self._ROOT] + sorted(self._model_paths,
                                              key=lambda gp: self._model_paths[gp])
        self.setWindowTitle("Import selected gates from Unmixed Data")
        self.setModal(True)
        self.resize(900, 560)

        outer = QVBoxLayout(self)
        intro = QLabel(
            "Tick the gates to add. The model's gates are kept as they are. A ticked gate "
            "whose parent gate is not ticked is attached to the model population chosen "
            "under Attach to. The new gates keep their shapes as drawn until converted on "
            "the Hierarchy tab, and need training.")
        intro.setWordWrap(True)
        outer.addWidget(intro)
        self.chk_merge = QCheckBox("Combine sibling gates drawn on the same parameters")
        self.chk_merge.setChecked(True)
        self.chk_merge.setToolTip(
            "Sibling gates drawn on the same pair of parameters (CD4 and CD8, quadrants) "
            "become one gate with one population each. Off, each drawn gate is a gate of "
            "its own.")
        outer.addWidget(self.chk_merge)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(len(self._COLUMNS))
        self.tree.setHeaderLabels(self._COLUMNS)
        set_column_help(self.tree, {
            'Gate': 'Tick the gates to add to the model.',
            'Populations': 'The populations the gate gives.',
            'Parameters': 'The channels the gate is drawn on.',
            'In model': 'Whether the model already has this gate.',
            'Attach to': 'The population of the model the gate is drawn on.',
        })
        for col, width in enumerate((220, 190, 170, 70)):
            self.tree.setColumnWidth(col, width)
        outer.addWidget(self.tree, stretch=1)
        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        outer.addWidget(self.lbl_status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Add gates")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        outer.addWidget(self.buttons)

        self.chk_merge.toggled.connect(self._fill)
        self.tree.itemChanged.connect(lambda _item, col: col == 0 and self._update())
        self._fill()

    # -- model populations ------------------------------------------------

    @staticmethod
    def _population_paths(gate_defs: list) -> dict:
        """{(gate, pop): population names from the top of the hierarchy}."""
        by_name = ag_core.gates_by_name(gate_defs)
        out: dict = {}

        def path(gate, pop, seen=()):
            if (gate, pop) in out:
                return out[(gate, pop)]
            g = by_name.get(gate)
            if g is None or gate in seen:
                return (pop,)
            parent = g.get('parent_gate')
            above = path(parent, g.get('parent_popul'), seen + (gate,)) if parent else ()
            out[(gate, pop)] = above + (pop,)
            return out[(gate, pop)]

        for g in gate_defs:
            for pop in g.get('populations') or {}:
                path(g['gate_name'], pop)
        return out

    def _exact_match(self, key: str):
        """Model (gate, pop) converted from hierarchy population *key*
        ('A/B/C'), or with the same path of names; None if there is none."""
        for g in self._model:
            src = g.get('source') or {}
            if src.get('origin') != 'Experiment hierarchy':
                continue
            for pop, k in (src.get('populations') or {}).items():
                if k == key and pop in (g.get('populations') or {}):
                    return (g['gate_name'], pop)
        names = tuple(key.split('/'))
        hits = [gp for gp, path in self._model_paths.items() if path == names]
        return hits[0] if len(hits) == 1 else None

    def _proposal(self, key: str):
        if not key:
            return self._ROOT
        hit = self._exact_match(key)
        if hit is not None:
            return hit
        leaf = key.split('/')[-1]
        hits = [gp for gp in self._model_paths if gp[1] == leaf]
        return hits[0] if len(hits) == 1 else None

    # -- tree -------------------------------------------------------------

    def _fill(self):
        self._error = ''
        try:
            gate_defs, _report = self._build(self.chk_merge.isChecked())
            self._candidates = ag_core.ordered_gate_defs(gate_defs)
        except Exception as exc:
            self._candidates = []
            self._error = f"Could not read the Unmixed Data gates: {exc}"
        by_name = ag_core.gates_by_name(self._candidates)
        self.tree.blockSignals(True)
        self.tree.clear()
        self._items, self._combos = {}, {}
        for g in self._candidates:
            name = g['gate_name']
            keys = list(((g.get('source') or {}).get('populations') or {}).values())
            in_model = bool(keys) and all(self._exact_match(k) is not None for k in keys)
            axes = [a for a in (g.get('gate_marker_x'), g.get('gate_marker_y')) if a]
            item = QTreeWidgetItem([name, ', '.join(g.get('populations') or {}),
                                    ' × '.join(axes), 'yes' if in_model else '', ''])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Unchecked)
            item.setData(0, Qt.UserRole, name)
            parent_item = self._items.get(g.get('parent_gate')) if g.get('parent_gate') in by_name else None
            if parent_item is not None:
                parent_item.addChild(item)
            else:
                self.tree.addTopLevelItem(item)
            self._items[name] = item
        self.tree.expandAll()
        self.tree.blockSignals(False)
        self._update()

    def _parent_key(self, g: dict) -> str:
        """Hierarchy key of the population *g* is drawn on ('' at the top)."""
        parent = ag_core.gates_by_name(self._candidates).get(g.get('parent_gate'))
        if parent is None:
            return ''
        return ((parent.get('source') or {}).get('populations') or {}).get(g.get('parent_popul'), '')

    def _checked(self) -> set:
        return {n for n, item in self._items.items() if item.checkState(0) == Qt.Checked}

    def _attach_combo(self, g: dict) -> QComboBox:
        combo = block_wheel(QComboBox())
        proposal = self._proposal(self._parent_key(g))
        if proposal is None:
            combo.addItem("— choose a population —", -1)
        for i, choice in enumerate(self._choices):
            text = ("All events (top of the hierarchy)" if choice == self._ROOT
                    else ' › '.join(self._model_paths[choice]) + f"  [{choice[0]}]")
            combo.addItem(text, i)
        if proposal is not None:
            combo.setCurrentIndex(self._choices.index(proposal))
        combo.currentIndexChanged.connect(lambda _i: self._update_status())
        return combo

    def _update(self):
        """Show an Attach to choice for each ticked gate whose parent gate
        is not ticked."""
        checked = self._checked()
        for g in self._candidates:
            name, item = g['gate_name'], self._items[g['gate_name']]
            needs = name in checked and g.get('parent_gate') not in checked
            if needs and name not in self._combos:
                self._combos[name] = self._attach_combo(g)
                self.tree.setItemWidget(item, 4, self._combos[name])
            elif not needs and name in self._combos:
                self.tree.removeItemWidget(item, 4)
                del self._combos[name]
            item.setText(4, '' if needs or name not in checked else 'below its ticked parent')
        self._update_status()

    def _update_status(self):
        checked = self._checked()
        unset = [n for n, c in self._combos.items() if c.currentData() == -1]
        if self._error:
            text = self._error
        elif unset:
            text = "Choose where to attach: " + ', '.join(f"'{n}'" for n in unset[:5])
        elif checked:
            text = f"{len(checked)} gate(s) will be added."
        else:
            text = "Tick the gates to add."
        self.lbl_status.setText(text)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(bool(checked) and not unset)

    def selected_gate_defs(self) -> list[dict]:
        """The ticked gates in hierarchy order, each attached to its ticked
        parent gate or to the model population chosen for it."""
        checked = self._checked()
        out = []
        for g in self._candidates:
            if g['gate_name'] not in checked:
                continue
            g = deepcopy(g)
            combo = self._combos.get(g['gate_name'])
            if combo is not None:
                g['parent_gate'], g['parent_popul'] = self._choices[combo.currentData()]
            out.append(g)
        return out


class FlowJoImportPanel(QWidget):
    """Page of the Import/Setup tab for importing a FlowJo workspace.

    Opened when a workspace is chosen. It shows the gating source, the
    proposed channel for every FlowJo parameter the gates use (row text in
    the default colour: confident, amber: check, bold red: unmatched and
    not yet resolved, grey italic: dropped), and inline messages about
    populations that cannot be imported and conversions that change a
    gate. Unmatched parameters must be assigned a channel or dropped before
    the import buttons enable. Populations using a dropped parameter, and
    those below them, are not imported. The model changes only when an import button is pressed,
    which emits ``importRequested(gate_defs, report, replace, name)``.
    ``titleChanged(text)`` gives the heading for the page, and
    ``closeRequested`` asks the host to leave the page. The parameter table
    and the messages can be searched, and the table narrowed to the rows
    that need a decision (amber and red).
    """

    importRequested = Signal(object, object, bool, str)
    titleChanged = Signal(str)
    closeRequested = Signal()

    _DROP = "(drop)"
    _DROPPED = "__dropped__"
    _UNSET = "__unset__"
    _COLUMNS = ["FlowJo parameter", "Label", "Experiment channel", "Match", "Note"]
    _RED = {False: QColor('#c00000'), True: QColor('#ff6b6b')}    # by is_dark
    _AMBER = {False: QColor('#b06000'), True: QColor('#f0a030')}
    _GREY = QColor(128, 128, 128)

    def __init__(self, controller, existing_names, transforms=None, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._existing_names = existing_names
        self._transforms = transforms
        self._notes: list = []
        self.workspace = None
        self.exp = None
        self._fluor_match = self._marker_match = None
        self._combos: dict = {}
        self._matches: dict = {}
        self._params: list = []
        self._name = ''

        body = QVBoxLayout(self)
        body.setContentsMargins(6, 6, 6, 6)

        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setTextFormat(Qt.RichText)
        body.addWidget(self.lbl_status)

        form = QFormLayout()
        self.combo_source = block_wheel(QComboBox())
        self.combo_source.setToolTip('Which gates of the workspace to import: those of a group, or of one sample.')
        form.addRow("Gating source:", self.combo_source)
        body.addLayout(form)

        self.filter_bar = FilterBar([('all', 'All parameters'), ('check', 'Flagged or unmatched')],
                                    placeholder="Search parameters, labels, channels and messages…")
        self.filter_bar.changed.connect(lambda _t, _m: self._apply_filter())
        body.addWidget(self.filter_bar)

        self.tbl = QTableWidget(0, len(self._COLUMNS))
        self.tbl.setHorizontalHeaderLabels(self._COLUMNS)
        set_column_help(self.tbl, {
            'FlowJo parameter': 'The channel as named in the workspace.',
            'Label': 'The marker name in the workspace.',
            'Experiment channel': (
                'The channel of this experiment it stands for. Choose one, or drop the parameter and the gates '
                'that use it.'),
            'Match': 'How the channel was matched: by its name, fluorophore or marker, or chosen by hand.',
            'Note': 'Anything to check about the match.',
        })
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setSelectionMode(QAbstractItemView.NoSelection)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        for col, width in enumerate((160, 110, 190, 90)):
            self.tbl.setColumnWidth(col, width)
        self.tbl.setMinimumHeight(480)
        body.addWidget(self.tbl, stretch=3)

        self.btn_drop_unmatched = QPushButton("Drop all unmatched")
        self.btn_drop_unmatched.setToolTip(
            "Drop every unmatched parameter, and with it the populations that use it.")
        self.chk_merge = QCheckBox("Combine sibling gates drawn on the same parameters")
        self.chk_merge.setChecked(True)
        self.chk_merge.setToolTip(
            "Sibling gates drawn on the same pair of parameters (CD4 and CD8, "
            "quadrants) become one gate with one population each, trained "
            "as one 2dsep gate. Each gate keeps its shape as drawn until it "
            "is converted to trainable.")
        body.addWidget(WrapRow(self.btn_drop_unmatched, self.chk_merge))

        self.txt_notes = QTextEdit()
        self.txt_notes.setWhatsThis(
            'What each gate becomes in the model, and any population that cannot be imported and why.')
        self.txt_notes.setReadOnly(True)
        self.txt_notes.setMinimumHeight(260)
        self.txt_notes.setPlaceholderText("Populations that cannot be imported and what each gate converts to are listed here.")
        body.addWidget(self.txt_notes, stretch=2)

        buttons = QHBoxLayout()
        self.btn_add = QPushButton("Import all — add")
        self.btn_replace = QPushButton("Import all — replace")
        self.btn_cancel = QPushButton("Close")
        self.btn_cancel.setToolTip('Close without importing.')
        self.btn_add.setToolTip("Add the imported gates to the model's existing gates.")
        self.btn_replace.setToolTip("Replace the model's gates with the imported ones.")
        buttons.addStretch()
        for b in (self.btn_add, self.btn_replace, self.btn_cancel):
            buttons.addWidget(b)
        body.addLayout(buttons)

        self.combo_source.currentIndexChanged.connect(self._load_source)
        self.chk_merge.toggled.connect(self._refresh)
        self.btn_drop_unmatched.clicked.connect(self._drop_unmatched)
        self.btn_add.clicked.connect(lambda: self._import(replace=False))
        self.btn_replace.clicked.connect(lambda: self._import(replace=True))
        self.btn_cancel.clicked.connect(self.close_section)

    # -- opening and closing ------------------------------------------------

    def open_workspace(self, path: str):
        """Read *path* and show its alignment for review."""
        self._name = Path(path).name
        self.titleChanged.emit(f"FlowJo import — {self._name}")
        self.workspace = None
        self.combo_source.blockSignals(True)
        self.combo_source.clear()
        self.combo_source.blockSignals(False)
        self.tbl.setRowCount(0)
        self.txt_notes.clear()
        try:
            workspace = ag_flowjo.read_workspace(path)
        except Exception as exc:
            self._fail(f"Could not read the workspace: {exc}")
            return
        default = workspace.default_source()
        if default is None:
            self._fail("The workspace contains no gated populations.")
            return
        self.workspace = workspace
        self.exp = _flowjo_experiment_channels(
            self.controller, self._transforms() if self._transforms is not None else None)
        self._fluor_match, self._marker_match = _flowjo_matchers()
        self.combo_source.blockSignals(True)
        for s in workspace.sources:
            if s.n_populations:
                self.combo_source.addItem(s.title, s)
        for i in range(self.combo_source.count()):
            if self.combo_source.itemData(i) is default:
                self.combo_source.setCurrentIndex(i)
        self.combo_source.blockSignals(False)
        self._load_source()

    def close_section(self):
        self.closeRequested.emit()

    def collapse(self, summary: str):
        """Leave the page with a one-line summary in its heading after an import."""
        self.titleChanged.emit(f"FlowJo import — {self._name}: {summary}")
        self.closeRequested.emit()

    def _fail(self, message: str):
        self.lbl_status.setText(f"<span style='color:#a00000'>{message}</span>")
        for w in (self.btn_add, self.btn_replace, self.btn_drop_unmatched):
            w.setEnabled(False)

    # -- mapping table ------------------------------------------------------

    def _source(self):
        return self.combo_source.currentData()

    def _load_source(self):
        """Propose a mapping for the selected source and fill the table."""
        source = self._source()
        self.tbl.setRowCount(0)
        self._combos, self._matches, self._params = {}, {}, []
        if source is None or self.workspace is None:
            return
        self._params = ag_flowjo.gated_parameters(source)
        proposal = ag_flowjo.align_parameters(
            self._params, source.labels, self.exp, affixes=self.workspace.affixes,
            fluor_match=self._fluor_match, marker_match=self._marker_match)
        self.tbl.setRowCount(len(self._params))
        for row, param in enumerate(self._params):
            hit = proposal.get(param, {})
            channel = hit.get('channel')
            self._matches[param] = hit.get('method') if channel else None
            self.tbl.setItem(row, 0, QTableWidgetItem(param))
            self.tbl.setItem(row, 1, QTableWidgetItem(hit.get('label') or source.labels.get(param, '') or ''))
            combo = block_wheel(QComboBox())
            if not channel:
                combo.addItem("— choose a channel or drop —", self._UNSET)
            combo.addItem(self._DROP, self._DROPPED)
            for ch in self.exp.channels:
                if ch not in ALWAYS_EXCLUDED_CHANNELS or ch == channel:
                    combo.addItem(ch, ch)
            combo.setCurrentIndex(max(combo.findData(channel), 0) if channel else 0)
            combo.currentIndexChanged.connect(lambda _i, p=param: self._on_edited(p))
            self.tbl.setCellWidget(row, 2, combo)
            self._combos[param] = combo
            self.tbl.setItem(row, 3, QTableWidgetItem(hit.get('method') or 'unmatched'))
            self.tbl.setItem(row, 4, QTableWidgetItem(hit.get('note') or ''))
        for param in self._params:
            self._colour_row(param)
        self._refresh()
        self._apply_filter()

    def _needs_check(self, param: str) -> bool:
        """Amber or red: unresolved, or matched without confidence."""
        value = self._combos[param].currentData()
        if value == self._UNSET:
            return True
        if value == self._DROPPED:
            return False
        return self._matches.get(param) not in ag_flowjo.CONFIDENT_MATCHES

    def _apply_filter(self):
        """Show the rows and messages matching the search and the "show"
        choice."""
        text, mode = self.filter_bar.text(), self.filter_bar.mode()
        n_check = 0
        for row, param in enumerate(self._params):
            check = self._needs_check(param)
            n_check += int(check)
            cells = [self.tbl.item(row, c).text() for c in (0, 1, 3, 4) if self.tbl.item(row, c)]
            combo = self._combos.get(param)
            shown = text_matches(text, param, combo.currentText() if combo else '', *cells)
            if mode == 'check':
                shown = shown and check
            self.tbl.setRowHidden(row, not shown)
        self.filter_bar.set_mode_label('check', f"Flagged or unmatched ({n_check})")
        lines = [m for m in self._notes if text_matches(text, m)] if text else list(self._notes)
        self.txt_notes.setPlainText("\n".join(lines))

    def _on_edited(self, param: str):
        row = self._params.index(param)
        value = self._combos[param].currentData()
        if value not in (self._UNSET, self._DROPPED):
            self._matches[param] = ag_flowjo.MATCH_MANUAL
            self.tbl.item(row, 3).setText(ag_flowjo.MATCH_MANUAL)
        self._colour_row(param)
        self._refresh()
        self._apply_filter()

    def _colour_row(self, param: str):
        row = self._params.index(param)
        value = self._combos[param].currentData()
        is_dark = self.palette().color(QPalette.ColorRole.Base).value() < 128
        bold = italic = False
        if value == self._UNSET:
            colour, bold = self._RED[is_dark], True
        elif value == self._DROPPED:
            colour, italic = self._GREY, True
        elif self._matches.get(param) in ag_flowjo.CONFIDENT_MATCHES:
            colour = None
        else:
            colour = self._AMBER[is_dark]
        for col in (0, 1, 3, 4):
            item = self.tbl.item(row, col)
            item.setData(Qt.ForegroundRole, None if colour is None else QBrush(colour))
            font = item.font()
            font.setBold(bold)
            font.setItalic(italic)
            item.setFont(font)

    def _drop_unmatched(self):
        for param, combo in self._combos.items():
            if combo.currentData() == self._UNSET:
                combo.setCurrentIndex(combo.findData(self._DROPPED))

    def mapping(self) -> dict:
        """{FlowJo parameter: experiment channel, or None when dropped or unresolved}."""
        return {p: (None if c.currentData() in (self._UNSET, self._DROPPED) else c.currentData())
                for p, c in self._combos.items()}

    def _unresolved(self) -> list:
        return [p for p, c in self._combos.items() if c.currentData() == self._UNSET]

    # -- summary and messages ----------------------------------------------

    def _build(self, replace: bool = True):
        source = self._source()
        return ag_flowjo.build_gate_definitions(
            source, self.mapping(), self.exp,
            merge_siblings=self.chk_merge.isChecked(),
            existing_names=set() if replace else set(self._existing_names()),
            workspace_name=self._name)

    def _refresh(self):
        source = self._source()
        if source is None or self.workspace is None:
            return
        unresolved = self._unresolved()
        problems = ag_flowjo.mapping_problems(self.mapping())
        plan = ag_flowjo.plan_import(source, self.mapping())
        lines = [f"{len(plan.keep)} of {source.n_populations} populations will be imported."]
        if unresolved:
            lines.append(f"<span style='color:#a00000'>{len(unresolved)} parameter(s) unmatched: "
                         "choose a channel or drop them to continue.</span>")
        lines += [f"<span style='color:#a00000'>{p}</span>" for p in problems]
        self.lbl_status.setText("<br>".join(lines))
        messages = list(plan.messages())
        if not unresolved and not problems and plan.keep:
            try:
                _gate_defs, report = self._build()
                for gate, notes in report['notes'].items():
                    messages += [f"{gate}: {note}" for note in notes]
            except Exception as exc:
                messages.append(f"Conversion failed: {exc}")
        self._notes = messages
        self.txt_notes.setPlainText("\n".join(messages))
        ready = bool(plan.keep) and not unresolved and not problems
        self.btn_add.setEnabled(ready)
        self.btn_replace.setEnabled(ready)
        self.btn_drop_unmatched.setEnabled(bool(unresolved))

    def _import(self, replace: bool):
        try:
            gate_defs, report = self._build(replace)
        except Exception as exc:
            self._fail(f"Import failed: {exc}")
            return
        if not gate_defs:
            self.lbl_status.setText("No populations could be converted to gates.")
            return
        self.importRequested.emit(gate_defs, report, replace, self._name)


_ALIGN_COLOURS = {
    ag_results.ALIGN_EXACT: '#d4edda',
    ag_results.ALIGN_ANTIGEN: '#d4edda',
    ag_results.ALIGN_CHANNEL: '#fff3cd',
    ag_results.ALIGN_FUZZY: '#fff3cd',
    ag_results.ALIGN_AMBIGUOUS: '#fff3cd',
    None: '#f8d7da',
}
_ALIGN_TEXT = {
    ag_results.ALIGN_EXACT: 'same channel and antigen',
    ag_results.ALIGN_ANTIGEN: 'antigen on another channel',
    ag_results.ALIGN_CHANNEL: 'same channel, different antigen — check',
    ag_results.ALIGN_FUZZY: 'closest name only — check',
    ag_results.ALIGN_AMBIGUOUS: 'antigen on several channels — check',
    None: 'no match — choose a channel',
    'manual': 'chosen by hand',
}


def time_qc_available() -> bool:
    """True when the time-QC module is installed."""
    try:
        from honeychrome.controller_components import time_qc  # noqa: F401
    except ImportError:
        return False
    return True


class ModelImportPanel(QWidget):
    """Page of the Import/Setup tab for loading a saved model (``.agmodel``).

    Opened when a model file is chosen. It shows where and how the model was
    trained, and matches every channel its gates use to this experiment by
    antigen (green rows: matched by antigen; amber: check; red: choose a
    channel). The model changes only when Import is pressed, which emits
    ``importRequested(model, path, alignment, messages)`` with the
    alignment of the gated channels ({model channel: experiment channel})
    and the messages from reading the file. ``titleChanged(text)`` gives the
    heading for the page, and ``closeRequested`` asks the host to leave it.
    """

    importRequested = Signal(object, str, object, object)
    titleChanged = Signal(str)
    closeRequested = Signal()

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.model: dict = {}
        self.path = ''
        self.alignment: dict = {}
        self.methods: dict = {}
        self._rows: list[str] = []
        self._read_warnings: list[str] = []

        body = QVBoxLayout(self)
        body.setContentsMargins(6, 6, 6, 6)

        self.lbl_messages = QLabel("")
        self.lbl_messages.setWordWrap(True)
        self.lbl_messages.setStyleSheet("color: #856404;")
        body.addWidget(self.lbl_messages)
        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        body.addWidget(self.lbl_summary)

        note = QLabel("Each channel the model's gates use is matched to this experiment by "
                      "antigen. Green rows matched by antigen; amber rows need checking; red "
                      "rows need a channel.")
        note.setWordWrap(True)
        body.addWidget(note)
        self.filter_bar = FilterBar([('all', 'All channels'), ('check', 'Rows to check')],
                                    placeholder="Search channels or antigens…")
        self.filter_bar.changed.connect(lambda _t, _m: self._apply_filter())
        body.addWidget(self.filter_bar)
        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(
            ["Model channel", "Model antigen", "Experiment channel", "Match"])
        set_column_help(self.tbl, {
            'Model channel': 'The channel the model was made with.',
            'Model antigen': 'The marker on that channel in the model.',
            'Experiment channel': (
                'The channel of this experiment that carries the same marker. Choose one where it is missing or '
                'wrong.'),
            'Match': 'How the channel was matched.',
        })
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl.setMinimumHeight(240)
        body.addWidget(self.tbl, stretch=1)

        row = QHBoxLayout()
        self.lbl_state = QLabel("")
        self.lbl_state.setWordWrap(True)
        row.addWidget(self.lbl_state, stretch=1)
        self.btn_import = QPushButton("Import model — replace")
        self.btn_import.setToolTip(
            "Replace the gates with the saved model's (renamed to the channels chosen "
            "here), keeping its trained boundaries.")
        self.btn_import.setEnabled(False)
        self.btn_import.clicked.connect(self._import)
        self.btn_close = QPushButton("Close")
        self.btn_close.setToolTip('Close without loading the model.')
        self.btn_close.clicked.connect(self.closeRequested.emit)
        row.addWidget(self.btn_import)
        row.addWidget(self.btn_close)
        body.addLayout(row)

    # -- opening and closing ------------------------------------------------

    def open_model(self, path: str) -> bool:
        """Read *path* and show its channel alignment for review."""
        from PySide6.QtWidgets import QApplication
        self.path = str(path)
        self.titleChanged.emit(f"Saved model import — {Path(path).name}")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            model, warnings_list = ag_core.read_model(path)
        except Exception as exc:
            self.model = {}
            self.tbl.setRowCount(0)
            self.lbl_summary.setText("")
            self.lbl_messages.setText(f"<span style='color:#a00000'>Could not read the "
                                      f"model: {exc}</span>")
            self.btn_import.setEnabled(False)
            return False
        finally:
            QApplication.restoreOverrideCursor()
        self.model = model
        self._read_warnings = list(warnings_list)
        self.alignment, self.methods = propose_alignment(self.controller, model)
        self._populate_summary()
        self._populate_table()
        self._show_messages()
        self._update_state()
        return True

    def collapse(self, summary: str):
        """Leave the page with a one-line summary in its heading after an import."""
        self.titleChanged.emit(f"Saved model import — {Path(self.path).name}: {summary}")
        self.closeRequested.emit()

    def _import(self):
        if self.model and not ag_results.alignment_problems(self.gated_alignment()):
            self.importRequested.emit(self.model, self.path, self.gated_alignment(),
                                      list(self._read_warnings))

    # -- summary and alignment ----------------------------------------------

    def gated_alignment(self) -> dict:
        return {mc: self.alignment.get(mc)
                for mc in ag_results.gated_channels(self.model.get('gate_definitions') or [])}

    def _populate_summary(self):
        m = self.model
        meta = m.get('metadata') or {}
        ts = m.get('training_summary') or {}
        names = ts.get('training_sample_names') or []
        gates = m.get('gate_definitions') or []
        n_pops = sum(len(g.get('populations') or {}) for g in gates)
        af = (m.get('af') or {}).get('sample_af_profiles') or {}
        af_sets = sorted({', '.join(v) if v else 'none' for v in af.values()})
        lines = [
            f"<b>Experiment:</b> {meta.get('experiment_name', '—')} &nbsp; "
            f"<b>Created:</b> {meta.get('created', '—')} &nbsp; "
            f"<b>Honeychrome:</b> {meta.get('honeychrome_version', '—')}",
            f"<b>Cytometer:</b> {meta.get('cytometer_hint', '—') or '—'} &nbsp; "
            f"<b>Gates:</b> {len(gates)} &nbsp; <b>Populations:</b> {n_pops}",
            f"<b>Trained on:</b> {len(names)} sample(s)"
            + (f" — {', '.join(_sample_label(n) for n in names[:8])}"
               + (" …" if len(names) > 8 else "") if names else ""),
            f"<b>Training AF profiles:</b> {'; '.join(af_sets) if af_sets else '—'}",
        ]
        self.lbl_summary.setText("<br>".join(lines))

    @staticmethod
    def _item(text: str, colour: str) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        item.setBackground(QColor(colour))
        item.setForeground(QColor('#000000'))
        return item

    def _populate_table(self):
        exp_pnn = _experiment_channels(self.controller)
        antigens = _antigen_map(self.controller)
        channel_map = self.model.get('channel_map') or {}
        self._rows = list(self.gated_alignment())
        self.tbl.setRowCount(0)
        for r, mc in enumerate(self._rows):
            self.tbl.insertRow(r)
            method = self.methods.get(mc)
            colour = _ALIGN_COLOURS.get(method, _ALIGN_COLOURS[None]) if method != 'manual' \
                else _ALIGN_COLOURS[ag_results.ALIGN_EXACT]
            self.tbl.setItem(r, 0, self._item(mc, colour))
            self.tbl.setItem(r, 1, self._item(channel_map.get(mc, ''), colour))
            combo = block_wheel(QComboBox())
            combo.addItem("— choose —", None)
            for ch in exp_pnn:
                if ch in ALWAYS_EXCLUDED_CHANNELS:
                    continue
                label = antigens.get(ch) or ch
                combo.addItem(ch if label == ch else f"{ch} — {label}", ch)
            current = self.alignment.get(mc)
            i = combo.findData(current) if current else 0
            combo.setCurrentIndex(max(i, 0))
            combo.currentIndexChanged.connect(
                lambda _i, row=r, name=mc: self._on_edited(row, name))
            self.tbl.setCellWidget(r, 2, combo)
            self.tbl.setItem(r, 3, self._item(_ALIGN_TEXT.get(method, ''), colour))
        self._apply_filter()

    def _needs_check(self, mc: str) -> bool:
        return (not self.alignment.get(mc)
                or self.methods.get(mc) not in
                (ag_results.ALIGN_EXACT, ag_results.ALIGN_ANTIGEN, 'manual'))

    def _apply_filter(self):
        """Hide the rows outside the search and the "show" choice."""
        text, mode = self.filter_bar.text(), self.filter_bar.mode()
        channel_map = self.model.get('channel_map') or {}
        n_check = 0
        for r, mc in enumerate(self._rows):
            check = self._needs_check(mc)
            n_check += int(check)
            shown = text_matches(text, mc, channel_map.get(mc, ''), self.alignment.get(mc) or '')
            if mode == 'check':
                shown = shown and check
            self.tbl.setRowHidden(r, not shown)
        self.filter_bar.set_mode_label('check', f"Rows to check ({n_check})")

    def _on_edited(self, row: int, model_ch: str):
        combo = self.tbl.cellWidget(row, 2)
        if combo is None:
            return
        self.alignment[model_ch] = combo.currentData()
        self.methods[model_ch] = 'manual' if combo.currentData() else None
        colour = _ALIGN_COLOURS[ag_results.ALIGN_EXACT] if combo.currentData() else _ALIGN_COLOURS[None]
        for col in (0, 1, 3):
            item = self.tbl.item(row, col)
            if item is not None:
                item.setBackground(QColor(colour))
        self.tbl.item(row, 3).setText(_ALIGN_TEXT['manual' if combo.currentData() else None])
        self._update_state()
        self._apply_filter()

    def _update_state(self):
        problems = ag_results.alignment_problems(self.gated_alignment())
        needs_check = [mc for mc in self._rows if self._needs_check(mc) and self.alignment.get(mc)]
        if problems:
            text = "<b>Before importing:</b> " + "; ".join(problems)
        elif needs_check:
            text = "Check the amber rows, then import: " + ", ".join(needs_check)
        else:
            text = "All gated channels matched by antigen."
        self.lbl_state.setText(text)
        self.btn_import.setEnabled(bool(self.model) and not problems)

    def _show_messages(self):
        msgs = list(self._read_warnings)
        qc = self.model.get('qc') or {}
        if qc.get('enabled') and not time_qc_available():
            msgs.append("The model was trained on time-QC-filtered events, but time QC is "
                        "not available in this installation; samples are gated unfiltered.")
        self.lbl_messages.setText("<br>".join(msgs))


def propose_alignment(controller, model: dict) -> tuple[dict, dict]:
    """({model channel: experiment channel or None}, {model channel: match
    method}) for the channels a saved model's gates use, matched to this
    experiment by antigen (synonyms recognised when the marker database
    loads)."""
    from honeychrome.controller_components.label_matching import get_marker_db, match_marker
    try:
        marker_db = get_marker_db()
        canonical = lambda name: match_marker(name, marker_db)  # noqa: E731
    except Exception:
        canonical = None
    pnn = _experiment_channels(controller)
    antigens = _antigen_map(controller)
    proposal = ag_results.align_channels(
        ag_results.gated_channels(model.get('gate_definitions') or []),
        model.get('channel_map') or {}, pnn, [antigens.get(ch, '') for ch in pnn],
        canonical=canonical,
    )
    return ({mc: p['channel'] for mc, p in proposal.items()},
            {mc: p['method'] for mc, p in proposal.items()})


class HierarchyTab(QWidget):
    """Tab 0 — Gate Hierarchy.

    Layout
    ------
    Horizontal QSplitter:
      • Left  — two sections. "Make or load gates" offers one of three ways
                to get gates (from marker names, import, saved model) and
                shows only the options of the one chosen. "Gate hierarchy"
                has the editing buttons (convert / add / advanced / rename /
                delete) above a QTreeWidget of every gate definition.
                Several rows can be selected (Shift/Ctrl-click) to delete
                or rename them together.
      • Right — preview of the selected gate: the displayed sample's
                density with the source gate or trained boundary on top.

    Tree columns:
        #, Gate name, Type, X axis, Y axis, Parent gate, Parent population,
        Algorithm, Status

    Status badges
    -------------
        - "Unconverted" — red   — the gate applies its shapes as drawn
        - "Trained"   — green   — a trained boundary exists
        - "Untrained" — amber   — converted, not trained yet
        - "Stale"     — red     — the gate uses a channel that is not in
                                  the current experiment
    """

    # Tree column indices.  Defining them as class constants keeps the
    # methods that read/write the tree readable.
    COL_NUMBER     = 0
    COL_NAME       = 1
    COL_TYPE       = 2
    COL_X          = 3
    COL_Y          = 4
    COL_PARENT     = 5
    COL_PARENT_POP = 6
    COL_ALGORITHM  = 7
    COL_STATUS     = 8
    COL_CONVERT    = 9

    _COLUMN_LABELS = [
        "#", "Gate name", "Type", "X axis", "Y axis",
        "Parent gate", "Parent population", "Algorithm", "Status", "Conversion",
    ]

    # Emitted after gates are imported, so the plugin can open the Hierarchy tab.
    gatesImported = Signal()
    # Emitted after a 2dsep gate was split into 1dsep gates.
    gatesSplit = Signal()
    # Emitted when an axis drag changed a channel's transform: (channel, parameters before).
    transformChanged = Signal(str, object)
    # Emitted after a saved model replaced the gates: {'application', 'transforms_applied', 'messages'}.
    modelImported = Signal(object)
    # Emitted after a gate was renamed: (old name, new name).
    gateRenamed = Signal(str, str)

    def __init__(self, state: GatingModelState, bus, controller, tf=None, parent=None):
        super().__init__(parent)
        self.state = state
        self.bus = bus
        self.controller = controller
        self.tf = tf

        self._recommend_worker: _RecommendWorker | None = None

        # Whether the tree's itemChanged signal should be acted on.
        # We block it during programmatic repopulation so editing
        # state doesn't trigger a feedback loop.
        self._suppress_item_changed = False

        # Parent-population events of the previewed gate: (gate name, events, note).
        # Kept while an axis is dragged so the data is not gated again for every step.
        self._preview_cache = None
        self._preview_channels = ('', '')

        # Whether the page has been shown with the model's gates.
        self._opened = False
        self._page_source = 0

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        # Horizontal splitter: concertina on left, preview on right.
        splitter = QSplitter(Qt.Horizontal)

        # ----- Left side -----
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(HelpToggleWidget(text=ag_help_texts.BUILDER_HIERARCHY, scrolling=True))

        # One section open at a time; each page scrolls on its own.
        self.toolbox = make_concertina()
        left_layout.addWidget(self.toolbox, stretch=1)

        # Gate hierarchy page: control bar above the gate list.
        gates_page = QWidget()
        page_layout = QVBoxLayout(gates_page)
        page_layout.setContentsMargins(0, 0, 0, 0)

        # Default plot axis of the separation parameter of 1dsep gates.
        axis_label = QLabel("1dsep separation axis:")
        self.rb_sep_x = QRadioButton("X axis")
        self.rb_sep_y = QRadioButton("Y axis")
        self._sep_group = QButtonGroup(self)
        self._sep_group.addButton(self.rb_sep_x)
        self._sep_group.addButton(self.rb_sep_y)
        (self.rb_sep_y if self.state.default_sep_axis == 'y' else self.rb_sep_x).setChecked(True)
        tip = ("Plot axis that carries the separation parameter of 1dsep gates you "
               "add or split; the other axis is the view parameter (or a "
               "histogram). Imported gates take it from the shape as drawn, and "
               "each gate can be changed in its Edit dialog.")
        for w in (axis_label, self.rb_sep_x, self.rb_sep_y):
            w.setToolTip(tip)
        page_layout.addWidget(WrapRow(axis_label, self.rb_sep_x, self.rb_sep_y))
        self.rb_sep_y.toggled.connect(self._on_default_sep_axis_toggled)

        self.btn_import   = QPushButton("All gates from Unmixed Data")
        self.btn_import_some = QPushButton("Choose gates from Unmixed Data…")
        self.btn_import_some.setToolTip(
            "Choose gates drawn on the main plots to add to the model, each attached to a "
            "population of the model. The model's existing gates are kept.")
        self.btn_flowjo   = QPushButton("FlowJo workspace…")
        self.btn_load_model = QPushButton("Choose a model file…")
        self.btn_load_model.setToolTip(
            "Load a .agmodel file, match its channels to this experiment and use it as "
            "the model, with its trained boundaries. Replaces any existing gates.")
        self.btn_convert_all = QPushButton("Convert all to trainable")
        self.btn_convert_all.setToolTip(
            "Switch every gate that uses its imported boundary to its proposed learning "
            "algorithm, so Train calculates it from the training samples. Gates sharing "
            "a name with a gate you converted yourself follow your choice."
        )
        self.btn_refresh  = QPushButton("Add new gates from Unmixed Data")
        self.btn_add      = QPushButton("Add gate manually")
        self.btn_add.setToolTip('Define a new gate: its channels, parent, algorithm and populations.')
        self.btn_advanced = QPushButton("Advanced…")
        self.btn_advanced.setToolTip('Fine settings of how the boundary of the selected gate is calculated.')
        self.btn_rename   = QPushButton("Rename…")
        self.btn_delete   = QPushButton("Delete")
        self.btn_rename.setToolTip(
            "Find and replace text in the names of the selected gates and their populations, "
            "e.g. 'CD40+' → 'CD159a+' keeps '(Naive B cells)'. Shift- or Ctrl-click to select "
            "several gates; the search box and Ctrl+A select every gate shown.")
        self.btn_delete.setToolTip(
            "Delete the selected gates. Shift- or Ctrl-click to select several.")

        self.btn_import.setToolTip(
            "Copy the gates drawn on the main plots into the model, as drawn "
            "(algorithm 'imported'). Replaces any existing gates in the model."
        )
        self.btn_refresh.setToolTip(
            "Add the gates drawn on the main plots since the last import. The gates already in "
            "the model, and their settings, are kept."
        )

        self.btn_flowjo.setToolTip(
            "Import the gating strategy of a FlowJo workspace (.wsp) or "
            "template (.wspt), matching its parameters to this experiment's "
            "channels. Gates keep their FlowJo boundaries (algorithm 'imported')."
        )
        self.btn_import.clicked.connect(self._on_import_clicked)
        self.btn_import_some.clicked.connect(self._on_import_selected_clicked)
        self.btn_flowjo.clicked.connect(self._on_import_flowjo_clicked)
        self.btn_load_model.clicked.connect(self._on_load_model_clicked)
        self.btn_convert_all.clicked.connect(self._convert_all_gates)
        self.btn_refresh.clicked.connect(self._on_refresh_clicked)
        self.btn_add.clicked.connect(self._on_add_clicked)
        self.btn_advanced.clicked.connect(self._on_advanced_clicked)
        self.btn_rename.clicked.connect(self._on_rename_clicked)
        self.btn_delete.clicked.connect(self._on_delete_clicked)

        page_layout.addWidget(WrapRow(self.btn_convert_all, self.btn_add, self.btn_advanced,
                                      self.btn_rename, self.btn_delete))

        self.flowjo_panel = FlowJoImportPanel(
            self.controller,
            lambda: {g.get('gate_name') for g in self.state.gate_definitions},
            transforms=lambda: self.tf.objects,
            parent=self)
        self.flowjo_panel.importRequested.connect(self._on_flowjo_import_requested)
        self.marker_panel = MarkerGatesPanel(
            channel_map=lambda: {ch: antigen or ch for ch, antigen in {
                **{ch: '' for ch in _experiment_channels(self.controller)},
                **_antigen_map(self.controller)}.items()},
            sample_keys=lambda: analysis_sample_keys(self.controller),
            gate_names=lambda: [g.get('gate_name') for g in self.state.gate_definitions],
            start_dir=lambda: getattr(self.controller, 'experiment_dir', None) or '',
            parent=self, separator=stacked_separator())
        self.marker_panel.separatorChanged.connect(
            lambda sign: QSettings('honeychrome', 'plugin_gating_model_builder').setValue(
                'stacked_separator', sign))
        self.marker_panel.gatesRequested.connect(self._on_marker_gates_requested)
        self.model_panel = ModelImportPanel(self.controller, parent=self)
        self.model_panel.importRequested.connect(self._on_model_import_requested)

        # Search and filter.
        self.filter_bar = FilterBar(GATE_FILTERS, placeholder="Search gates, markers or algorithms…")
        self.filter_bar.setToolTip(
            "Unconverted: gates still applying their imported boundary. Conflicting: gates "
            "sharing a name whose algorithms were set differently by hand. Flagged: gates whose "
            "trainable form lands far from the imported boundary (Hierarchy → Flag conversions).")
        self.filter_bar.changed.connect(lambda _t, _m: self._apply_filter())
        page_layout.addWidget(self.filter_bar)

        # Tree widget.
        self.tree = QTreeWidget()
        self.tree.setColumnCount(len(self._COLUMN_LABELS))
        self.tree.setHeaderLabels(self._COLUMN_LABELS)
        set_column_help(self.tree, {
            '#': 'The order in which the gates are applied.',
            'Gate name': 'Name of the gate. The colour shows its status.',
            'Type': (
                'Kind of gate: singlets, one threshold (1dsep), two thresholds (2dsep), a drawn shape (free) or a'
                ' copy of another gate (replicate).'),
            'X axis': 'Channel on the x axis.',
            'Y axis': 'Channel on the y axis.',
            'Parent gate': 'The gate above this one.',
            'Parent population': 'The population this gate is drawn on.',
            'Algorithm': 'How the boundary is found from the training data.',
            'Status': (
                'Unconverted: still the shape as drawn, and applied as it is. Untrained: ready to be trained. '
                'Trained: its boundary has been calculated.'),
            'Conversion': (
                'How a drawn gate was turned into one that can be trained, and anything to check about it.'),
        })
        self.tree.setRootIsDecorated(False)            # flat list, not nested
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tree.setAlternatingRowColors(True)
        # Inline editing is opt-in: F2 starts an inline editor on the
        # current cell, double-click is reserved for opening the rich
        # GateEditDialog instead.  Without this, Qt would auto-edit on
        # double-click and our itemDoubleClicked signal would race
        # against the inline editor.
        self.tree.setEditTriggers(QAbstractItemView.EditKeyPressed)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._on_context_menu)
        self.tree.itemSelectionChanged.connect(self._on_selection_changed)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.itemChanged.connect(self._on_item_changed)

        # Sensible default column widths.
        self.tree.header().setSectionResizeMode(QHeaderView.Interactive)
        self.tree.setColumnWidth(self.COL_NUMBER,     32)
        self.tree.setColumnWidth(self.COL_NAME,       140)
        self.tree.setColumnWidth(self.COL_TYPE,       80)
        self.tree.setColumnWidth(self.COL_X,          110)
        self.tree.setColumnWidth(self.COL_Y,          110)
        self.tree.setColumnWidth(self.COL_PARENT,     110)
        self.tree.setColumnWidth(self.COL_PARENT_POP, 110)
        self.tree.setColumnWidth(self.COL_ALGORITHM,  100)
        self.tree.setColumnWidth(self.COL_STATUS,     90)
        self.tree.setColumnWidth(self.COL_CONVERT,    130)
        self.tree.setMinimumHeight(240)
        page_layout.addWidget(self.tree)

        # Help / status text just under the tree.
        self.lbl_summary = QLabel("No gates loaded.")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setStyleSheet("color: #555; font-style: italic;")
        page_layout.addWidget(self.lbl_summary)

        # A loaded model's own transforms.
        self.lbl_model_transforms = QLabel("")
        self.lbl_model_transforms.setWordWrap(True)
        self.lbl_model_transforms.setStyleSheet(
            "QLabel { color: #0c5460; background: #d1ecf1; "
            "border: 1px solid #bee5eb; border-radius: 4px; padding: 6px; }")
        self.lbl_model_transforms.setVisible(False)
        page_layout.addWidget(self.lbl_model_transforms)

        self._page_source = add_concertina_page(self.toolbox, self._build_source_page(),
                                                "Make or load gates")
        self._page_gates = add_concertina_page(self.toolbox, gates_page, "Gate hierarchy")
        self.toolbox.currentChanged.connect(self._on_page_changed)

        splitter.addWidget(left)

        # ----- Right side: preview plot -----
        right = QWidget()
        self._preview_panel = right
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 4, 4, 4)

        self.lbl_preview_title = QLabel("<i>Select a gate to preview its geometry.</i>")
        self.lbl_preview_title.setWordWrap(True)
        right_layout.addWidget(self.lbl_preview_title)

        # Proper Honeychrome plot widget: TransparentGraphicsLayoutWidget +
        # NoPanViewBox + ZoomAxis — matches CytometryPlotWidget and BiplotTile.
        self._preview_gw = TransparentGraphicsLayoutWidget()
        self._preview_gw.setMinimumSize(280, 280)
        gl = self._preview_gw.ci.layout
        gl.setHorizontalSpacing(0)
        gl.setVerticalSpacing(0)

        self._preview_vb = NoPanViewBox()
        self._preview_vb.setMouseEnabled(x=False, y=False)
        self._preview_vb.raiseContextMenu = lambda ev: None
        # CytometryPlotWidget layout: vb at (1,2), axis_left at (1,1), axis_bottom at (2,2)
        self._preview_gw.addItem(self._preview_vb,     row=1, col=2)

        self._preview_axis_x = ZoomAxis('bottom', self._preview_vb)
        self._preview_axis_y = ZoomAxis('left',   self._preview_vb)
        self._preview_gw.addItem(self._preview_axis_y, row=1, col=1)
        self._preview_gw.addItem(self._preview_axis_x, row=2, col=2)
        self._preview_axis_x.linkToView(self._preview_vb)
        self._preview_axis_y.linkToView(self._preview_vb)
        self._preview_axis_x.zoom_timer.timeout.connect(lambda: self._on_preview_zoom('x'))
        self._preview_axis_y.zoom_timer.timeout.connect(lambda: self._on_preview_zoom('y'))
        # No separate LabelItems — labels set via axis.setLabel() in _update_preview.

        # ImageItem for 2D density heatmap (colourmap set in _update_preview)
        self._preview_img = pg.ImageItem()
        self._preview_vb.addItem(self._preview_img)

        # PlotDataItem for 1D histogram
        self._preview_hist = pg.PlotDataItem(
            stepMode='center', fillLevel=0,
            brush=(100, 100, 250, 150),
        )
        self._preview_vb.addItem(self._preview_hist)

        right_layout.addWidget(SquareHolder(self._preview_gw, minimum=280), stretch=1)

        # Per-gate "Advanced…" shortcut also lives on the right pane.
        right_btn_row = QHBoxLayout()
        self.btn_edit_selected = QPushButton("Edit selected gate…")
        self.btn_edit_selected.setToolTip(
            'Change the name, channels, parent, algorithm or populations of the selected gate.')
        self.btn_edit_selected.clicked.connect(self._on_edit_selected_clicked)
        right_btn_row.addWidget(self.btn_edit_selected)
        right_btn_row.addStretch()
        right_layout.addLayout(right_btn_row)

        splitter.addWidget(right)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(splitter)

        # Initial population (if state already has gates from QSettings).
        self._repopulate_tree()
        self._on_page_changed(self.toolbox.currentIndex())

    # Ways to get gates: (key, name, explanation), the default first.
    SOURCES = (
        ('markers', "From marker names",
         "Gate every population the panel allows, without drawing any gate."),
        ('import', "Import gates",
         "Use gates that were drawn in FlowJo or on the Unmixed Data plots."),
        ('model', "Load saved model",
         "Use a gating model saved before, in this experiment or another."))

    def _build_source_page(self) -> QWidget:
        """The section that makes or loads gates: the choice between the ways
        to do it, above the options of the one chosen."""
        page = QWidget()
        body = QVBoxLayout(page)
        body.setContentsMargins(4, 4, 4, 4)
        self._source_group = QButtonGroup(self)
        self.source_buttons, self._source_panels = {}, {}
        for key, name, explanation in self.SOURCES:
            button = QRadioButton(name)
            font = button.font()
            font.setBold(True)
            button.setFont(font)
            button.setToolTip(explanation)
            self._source_group.addButton(button)
            self.source_buttons[key] = button
        body.addWidget(WrapRow(*self.source_buttons.values()))

        self._source_panels['markers'] = self.marker_panel

        imports = QWidget()
        box = QVBoxLayout(imports)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self._explanation('import'))
        box.addWidget(WrapRow(self.btn_flowjo, self.btn_import, self.btn_import_some,
                              self.btn_refresh))
        self._add_file_panel(box, self.flowjo_panel)
        self._source_panels['import'] = imports

        saved = QWidget()
        box = QVBoxLayout(saved)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self._explanation('model'))
        box.addWidget(WrapRow(self.btn_load_model))
        self._add_file_panel(box, self.model_panel)
        self._source_panels['model'] = saved

        for panel in self._source_panels.values():
            body.addWidget(panel, stretch=1)
        self.source_buttons['markers'].setChecked(True)
        self._show_source()
        for button in self.source_buttons.values():
            button.toggled.connect(lambda on: self._show_source() if on else None)
        return page

    def _explanation(self, key: str) -> QLabel:
        label = QLabel(next(text for k, _name, text in self.SOURCES if k == key))
        label.setWordWrap(True)
        return label

    @staticmethod
    def _add_file_panel(box, panel):
        """Add *panel*, which reviews a chosen file, to the layout *box* below
        its heading. Both are hidden until a file is chosen."""
        heading = QLabel()
        heading.setTextFormat(Qt.PlainText)
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        box.addWidget(heading)
        box.addWidget(panel, stretch=1)
        box.addStretch()
        heading.hide()
        panel.hide()
        panel.titleChanged.connect(lambda text: (heading.setText(text), heading.show()))
        panel.closeRequested.connect(panel.hide)

    def source(self) -> str:
        """The way to get gates that is chosen: 'markers', 'import' or 'model'."""
        return next(key for key, button in self.source_buttons.items() if button.isChecked())

    def _show_source(self):
        """Show the options of the chosen way to get gates."""
        chosen = self.source()
        for key, panel in self._source_panels.items():
            panel.setVisible(key == chosen)
        self._open_marker_panel()

    def _open_marker_panel(self):
        """Offer the populations of the current panel, if they are in view."""
        if self.source() == 'markers' and self.toolbox.currentIndex() == self._page_source:
            self.marker_panel.open()

    def show_source(self, key: str | None = None):
        """Open the section that makes or loads gates, at the way *key*."""
        self.toolbox.setCurrentIndex(self._page_source)
        if key is not None:
            self.source_buttons[key].setChecked(True)

    # ------------------------------------------------------------------
    # Public refresh hook — called by PluginWidget on tab activation.
    # ------------------------------------------------------------------

    def refresh_preview(self):
        """Redraw the preview for the selected gate."""
        self._update_preview()

    def _on_page_changed(self, index: int):
        """The gate preview follows the gate list, so it is hidden while
        gates are being made or loaded."""
        self._preview_panel.setVisible(index == self._page_gates)
        self._open_marker_panel()

    def _on_default_sep_axis_toggled(self, _checked: bool = False):
        self.state.default_sep_axis = 'y' if self.rb_sep_y.isChecked() else 'x'

    def sync_default_sep_axis(self):
        """Show the state's default separation axis (after loading state)."""
        self.rb_sep_x.blockSignals(True)
        self.rb_sep_y.blockSignals(True)
        try:
            (self.rb_sep_y if self.state.default_sep_axis == 'y' else self.rb_sep_x).setChecked(True)
        finally:
            self.rb_sep_x.blockSignals(False)
            self.rb_sep_y.blockSignals(False)

    def refresh(self):
        """Re-evaluate channel alignment and repopulate the tree.

        Called by BuilderPages whenever the Import/Setup tab becomes
        active.  This is a cheap operation; it does not load any sample
        data. The first time, a model that has gates opens at its gate
        list, and one without at the section that makes them.
        """
        self._repopulate_tree()
        self.update_model_transforms_note()
        if not self._opened:
            self._opened = True
            self.toolbox.setCurrentIndex(
                self._page_gates if self.state.gate_definitions else self._page_source)
        self._open_marker_panel()

    # ------------------------------------------------------------------
    # Tree population and serialisation
    # ------------------------------------------------------------------

    def _repopulate_tree(self):
        """Rebuild every row of the tree from `state.gate_definitions`.

        The tree's signals and repaints are off while it is cleared and
        refilled: clearing a tree with a selected row otherwise moves the
        selection through every other row, redrawing the preview each time.
        The rows are added in one call before their buttons are attached,
        and the gate that was selected is selected again; the preview is
        drawn once at the end.
        """
        selected = [item.data(0, Qt.UserRole) for item in self.tree.selectedItems()]
        current = self._selected_gate_name()
        self._suppress_item_changed = True
        self.tree.setUpdatesEnabled(False)
        self.tree.blockSignals(True)
        try:
            self.tree.clear()
            experiment_channels = set(_experiment_channels(self.controller))
            gate_defs = self._sorted_gate_defs()
            items = [self._build_tree_item(g, experiment_channels) for g in gate_defs]
            self.tree.addTopLevelItems(items)
            for g, item in zip(gate_defs, items):
                actions = self._conversion_buttons(g)
                if actions is not None:
                    self.tree.setItemWidget(item, self.COL_CONVERT, actions)
            if selected:
                self._select_gates_by_name(selected, current)
        finally:
            self.tree.blockSignals(False)
            self.tree.setUpdatesEnabled(True)
            self._suppress_item_changed = False

        self.btn_convert_all.setVisible(any(
            g.get('algorithm') == ag_core.ALGORITHM_IMPORTED for g in self.state.gate_definitions))
        self.btn_refresh.setVisible(bool(self.state.gate_definitions))
        self._apply_filter()
        n = self.state.n_gates()
        if n == 0:
            self.lbl_summary.setText("No gates yet. Make or load them in the section above, or add one by hand.")
        else:
            trained = sum(1 for g in self.state.gate_definitions
                          if self.state.is_trained(g.get('gate_name', '')))
            self.lbl_summary.setText(
                f"{n} gate{'s' if n != 1 else ''} in model; "
                f"{trained} trained, {n - trained} untrained."
                + (" Next: calculate them on the Train page." if any(
                    g.get('algorithm') != ag_core.ALGORITHM_IMPORTED
                    and not self.state.is_trained(g.get('gate_name', ''))
                    for g in self.state.gate_definitions) else "")
            )

        self._update_preview()

    def _apply_filter(self):
        """Hide the rows outside the search and the "show" choice."""
        text, mode = self.filter_bar.text(), self.filter_bar.mode()
        wanted = filtered_gate_names(self.state, mode)
        counts = filter_counts(self.state)
        for key, label in GATE_FILTERS[1:]:
            self.filter_bar.set_mode_label(key, f"{label} ({counts.get(key, 0)})")
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            name = item.data(0, Qt.UserRole)
            shown = (wanted is None or name in wanted) and text_matches(
                text, *(item.text(c) for c in range(self.tree.columnCount())))
            item.setHidden(not shown)

    def _conversion_buttons(self, g: dict):
        """'Convert to trainable' for a gate using its imported shapes and
        'Split…' for a 2dsep gate, or None when neither applies."""
        name = g.get('gate_name', '')
        buttons = []
        if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
            target, _note = ag_review.convert_target(g, self.state.algorithm_recommendations.get(name))
            button = QPushButton("Convert to trainable")
            button.setToolTip(
                f"Train this gate with '{target}' instead of applying the shapes "
                "it was imported with. Compare the two on the Hierarchy tab first.")
            button.clicked.connect(lambda _checked=False, n=name: self._convert_gate(n))
            buttons.append(button)
        if g.get('gate_type') == '2dsep':
            button = QPushButton("Split…")
            button.setToolTip("Replace this 2dsep gate with sequential 1dsep gates.")
            button.clicked.connect(lambda _checked=False, n=name: self._split_2dsep_gate(n))
            buttons.append(button)
        if not buttons:
            return None
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        for button in buttons:
            row.addWidget(button)
        return holder

    def _sorted_gate_defs(self) -> list[dict]:
        """Return `gate_definitions` sorted by `gate_number`, then by name."""
        return sorted(
            self.state.gate_definitions,
            key=lambda g: (int(g.get('gate_number', 999)), g.get('gate_name', '')),
        )

    def _build_tree_item(self, g: dict, experiment_channels: set) -> QTreeWidgetItem:
        """Construct one QTreeWidgetItem from a GateDefinition."""
        gate_name_for_item = g.get('gate_name', '')
        rec = self.state.algorithm_recommendations.get(gate_name_for_item, '')
        algo_display = g.get('algorithm', '') or ''
        if algo_display == ag_core.ALGORITHM_IMPORTED:
            target, _note = ag_review.convert_target(g, rec)
            if target:
                algo_display = f"imported → {target}"
                rec = ''
        if rec and rec != algo_display:
            algo_display = f"{algo_display} [rec: {rec}]" if algo_display else f"[rec: {rec}]"

        x_text, y_text = _axis_cells(g, _antigen_map(self.controller))
        item = QTreeWidgetItem([
            str(g.get('gate_number', '')),
            str(gate_name_for_item),
            str(g.get('gate_type', '')),
            x_text,
            y_text,
            str(g.get('parent_gate') or 'root'),
            str(g.get('parent_popul', '') or ''),
            algo_display,
            '',  # Status — filled by _status_for()
        ])

        # Make the name / number columns editable inline.  Other
        # columns require richer pickers and are routed through the
        # dialog on double-click.
        item.setFlags(item.flags() | Qt.ItemIsEditable)

        # Determine status — Stale if any axis channel is missing
        # from the current experiment.
        x = g.get('gate_marker_x') or ''
        y = g.get('gate_marker_y') or ''
        is_stale = bool(experiment_channels) and (
            (x and x not in experiment_channels) or
            (y and y not in experiment_channels)
        )
        status_text, status_brush, row_tint = self._status_for(g, is_stale)
        item.setText(self.COL_STATUS, status_text)
        flag = self.state.conversion_flags.get(gate_name_for_item)
        overlap = self.state.overlap_flags.get(gate_name_for_item)
        tips = [f.get('message', '') for f in (flag, overlap) if f]
        if tips:
            item.setToolTip(self.COL_STATUS, "\n".join(tips))
        item.setForeground(self.COL_STATUS, status_brush)
        if row_tint is not None:
            for col in range(self.tree.columnCount()):
                item.setBackground(col, row_tint)
                if col != self.COL_STATUS:
                    item.setForeground(col, QBrush(QColor('#000000')))

        # Stash the gate_name on the item so context-menu / double-click
        # handlers can find the matching dict without a string compare
        # against a mutable column.
        item.setData(0, Qt.UserRole, g.get('gate_name', ''))
        return item

    def _status_for(self, g: dict, is_stale: bool):
        """Return (text, foreground brush, optional background tint) for status column."""
        if is_stale:
            return ("Stale", QBrush(QColor('#a00000')), QColor(255, 235, 235))
        flag = self.state.conversion_flags.get(g.get('gate_name', ''))
        if flag and g.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
            return ("⚠ Flagged", QBrush(QColor('#c0392b')), None)
        if self.state.overlap_flags.get(g.get('gate_name', '')):
            return ("⚠ Overlap", QBrush(QColor('#d35400')), None)
        status = gate_status(self.state, g)
        return (status, QBrush(QColor(*STATUS_COLOURS[status])), None)

    # ------------------------------------------------------------------
    # Selection / inline edit / double-click handlers
    # ------------------------------------------------------------------

    def _selected_gate_name(self) -> str | None:
        """The gate in focus: the current row when it is selected, else the
        first selected row."""
        item = self.tree.currentItem()
        if item is not None and item.isSelected():
            return item.data(0, Qt.UserRole)
        items = self.tree.selectedItems()
        if not items:
            return None
        return items[0].data(0, Qt.UserRole)

    def _selected_gate_names(self) -> list[str]:
        """Names of the selected rows the filter shows, in list order. Rows
        hidden by the search are left out, so Ctrl+A after a search acts
        only on the gates found."""
        out = []
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            if item.isSelected() and not item.isHidden():
                out.append(item.data(0, Qt.UserRole))
        return out

    def _selected_gate(self) -> dict | None:
        name = self._selected_gate_name()
        if not name:
            return None
        return self.state.gate_by_name(name)

    def _on_selection_changed(self):
        """Update the preview pane to reflect the new selection."""
        self._update_preview()

    def _on_item_changed(self, item: QTreeWidgetItem, column: int):
        """Apply an inline edit to the underlying GateDefinition.

        Only the # (gate_number) and Gate name columns accept inline
        edits; everything else requires the dialog because the valid
        values are constrained (combos).
        """
        if self._suppress_item_changed:
            return

        gate_name_key = item.data(0, Qt.UserRole)
        g = self.state.gate_by_name(gate_name_key) if gate_name_key else None
        if g is None:
            return

        new_value = item.text(column).strip()

        if column == self.COL_NUMBER:
            try:
                g['gate_number'] = int(new_value)
            except ValueError:
                # Revert the cell text.
                self._suppress_item_changed = True
                try:
                    item.setText(self.COL_NUMBER, str(g.get('gate_number', 0)))
                finally:
                    self._suppress_item_changed = False
            else:
                # Re-sort the tree by gate_number.
                self._repopulate_tree()
        elif column == self.COL_NAME:
            new_value = ag_core.safe_name(new_value)
            if not new_value:
                self._suppress_item_changed = True
                try:
                    item.setText(self.COL_NAME, str(g.get('gate_name', '')))
                finally:
                    self._suppress_item_changed = False
                return
            # Reject duplicates.
            if any(other is not g and other.get('gate_name') == new_value
                   for other in self.state.gate_definitions):
                QMessageBox.warning(
                    self, "Rename gate",
                    f"Another gate is already named '{new_value}'."
                )
                self._suppress_item_changed = True
                try:
                    item.setText(self.COL_NAME, str(g.get('gate_name', '')))
                finally:
                    self._suppress_item_changed = False
                return
            old_name = g.get('gate_name', '')
            g['gate_name'] = new_value
            # Update any references in other gates and in trained_boundaries.
            self._rename_gate_references(old_name, new_value)
            item.setData(0, Qt.UserRole, new_value)
        else:
            # Other columns are not editable inline — revert.  The
            # double-click handler routes the user to GateEditDialog
            # instead, where every column can be edited under combo
            # control.
            self._suppress_item_changed = True
            try:
                item.setText(column, self._cell_value_for(g, column))
            finally:
                self._suppress_item_changed = False

    def _cell_value_for(self, g: dict, column: int) -> str:
        if column == self.COL_TYPE:        return str(g.get('gate_type', ''))
        if column == self.COL_X:           return _axis_cells(g, _antigen_map(self.controller))[0]
        if column == self.COL_Y:           return _axis_cells(g, _antigen_map(self.controller))[1]
        if column == self.COL_PARENT:      return str(g.get('parent_gate') or 'root')
        if column == self.COL_PARENT_POP:  return str(g.get('parent_popul', '') or '')
        if column == self.COL_ALGORITHM:   return str(g.get('algorithm', '') or '')
        return ""

    def _rename_gate_references(self, old: str, new: str):
        """Update every reference to a renamed gate, its trained boundaries,
        their recorded fingerprint and its recommendation."""
        ag_review.rename_references(self.state.gate_definitions, old, new)
        if old in self.state.trained_boundaries:
            self.state.trained_boundaries[new] = self.state.trained_boundaries.pop(old)
        fingerprints = self.state.training_summary.get('gate_fingerprints') or {}
        if old in fingerprints:
            fingerprints[new] = fingerprints.pop(old)
        if old in self.state.algorithm_recommendations:
            self.state.algorithm_recommendations[new] = (
                self.state.algorithm_recommendations.pop(old)
            )
        self.gateRenamed.emit(old, new)

    def _on_item_double_clicked(self, item: QTreeWidgetItem, column: int):
        """Open the full edit dialog when any cell is double-clicked.

        Inline editing of the # and Gate name columns is reachable via
        F2 (see `setEditTriggers` in `_build_ui`).  Double-click always
        opens the rich dialog so the user can change combos and the
        populations table in one place.
        """
        self._edit_gate(item.data(0, Qt.UserRole))

    # ------------------------------------------------------------------
    # Context menu
    # ------------------------------------------------------------------

    def _on_context_menu(self, pos):
        """Show the right-click menu over the tree."""
        item = self.tree.itemAt(pos)
        menu = QMenu(self.tree)

        act_edit  = QAction("Edit…", menu)
        act_dup   = QAction("Duplicate", menu)
        act_rename = QAction("Rename…", menu)
        act_del   = QAction("Delete", menu)
        act_child = QAction("Add child gate…", menu)
        act_param = QAction("Advanced parameters…", menu)
        act_split = QAction("Split into 1D gates…", menu)
        act_convert = QAction("Convert to trainable", menu)
        act_keep = QAction("Keep imported boundary", menu)

        for a in (act_edit, act_dup, act_rename, act_del, act_child, act_param, act_split,
                  act_convert, act_keep):
            a.setEnabled(item is not None)

        if item is not None:
            gate_name = item.data(0, Qt.UserRole)
            g = self.state.gate_by_name(gate_name)
            act_split.setEnabled(g is not None and g.get('gate_type') == '2dsep')
            is_imported = g is not None and g.get('algorithm') == ag_core.ALGORITHM_IMPORTED
            act_convert.setEnabled(is_imported)
            act_keep.setEnabled(g is not None and not is_imported and bool(g.get('template'))
                                and g.get('gate_type') in ag_core.ALGORITHMS_BY_GATE_TYPE
                                and ag_core.ALGORITHM_IMPORTED in ag_core.ALGORITHMS_BY_GATE_TYPE[g['gate_type']])
            act_convert.triggered.connect(lambda: self._convert_gate(gate_name))
            act_keep.triggered.connect(lambda: self._keep_imported(gate_name))

            act_edit.triggered.connect(lambda: self._edit_gate(gate_name))
            act_dup.triggered.connect(lambda: self._duplicate_gate(gate_name))
            # Rename and Delete act on every selected gate when the row
            # clicked is one of them.
            targets = self._selected_gate_names() if item.isSelected() else [gate_name]
            targets = targets or [gate_name]
            if len(targets) > 1:
                act_rename.setText(f"Rename {len(targets)} gates…")
                act_del.setText(f"Delete {len(targets)} gates")
            act_rename.triggered.connect(lambda: self._rename_gates_by_text(targets))
            act_del.triggered.connect(lambda: self._delete_gates(targets))
            act_child.triggered.connect(lambda: self._add_child_gate(gate_name))
            act_param.triggered.connect(lambda: self._open_param_dialog(gate_name))
            act_split.triggered.connect(lambda: self._split_2dsep_gate(gate_name))

        for a in (act_edit, act_dup, act_rename, act_del, act_child, act_param):
            menu.addAction(a)
        menu.addSeparator()
        menu.addAction(act_split)
        menu.addSeparator()
        menu.addAction(act_convert)
        menu.addAction(act_keep)

        menu.exec(self.tree.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def _on_import_clicked(self):
        """Snapshot `controller.unmixed_gating` into the model.

        Confirms with the user if there are existing gates to avoid
        destroying user edits accidentally.
        """
        if self.state.gate_definitions:
            ans = QMessageBox.question(
                self, "Import from Unmixed Data",
                f"This will replace the current {self.state.n_gates()} gate(s), and their "
                "training, with the gates drawn on the Unmixed Data plots.\n\n"
                "To keep them, use 'Add new gates from Unmixed Data' instead.\n\nContinue?",
            )
            if ans != QMessageBox.Yes:
                return
        n = self._import_from_unmixed_gating(replace=True)
        self._repopulate_tree()
        if n == 0:
            self.bus.statusMessage.emit(
                "[Automated Gating] There are no gates on the Unmixed Data plots."
            )
        else:
            self.toolbox.setCurrentIndex(self._page_gates)
            self.bus.statusMessage.emit(
                f"[Automated Gating] Imported {n} gate{'s' if n != 1 else ''} "
                "from Unmixed Data."
            )
        self._recommend_algorithms()

    def _on_import_selected_clicked(self):
        """Add gates chosen from `controller.unmixed_gating` to the model,
        keeping its gates (UnmixedGatePickerDialog)."""
        if getattr(self.controller, 'unmixed_gating', None) is None:
            QMessageBox.information(self, "Import selected gates",
                                    "There is no Unmixed Data gating to import from.")
            return
        taken = {g.get('gate_name') for g in self.state.gate_definitions}
        dlg = UnmixedGatePickerDialog(
            lambda merge: self._unmixed_gate_defs(merge_siblings=merge, existing_names=taken),
            self.state.gate_definitions, parent=self)
        if dlg.exec() != QDialog.Accepted:
            return
        added = dlg.selected_gate_defs()
        if not added:
            return
        offset = max((int(g.get('gate_number', 0)) for g in self.state.gate_definitions), default=0)
        for i, gate_def in enumerate(added, start=1):
            gate_def['gate_number'] = offset + i
            self.state.gate_definitions.append(gate_def)
        self._repopulate_tree()
        self._select_gate_by_name(added[0]['gate_name'])
        self.toolbox.setCurrentIndex(self._page_gates)
        self.bus.statusMessage.emit(
            f"[Automated Gating] Added {len(added)} gate(s) from Unmixed Data: "
            + ", ".join(f"'{g['gate_name']}'" for g in added[:5])
            + (" …" if len(added) > 5 else "") + ".")
        self._recommend_algorithms()

    def _on_import_flowjo_clicked(self):
        """Choose a FlowJo workspace and expand the import section."""
        start_dir = ''
        try:
            start_dir = str(self.controller.experiment_dir)
        except Exception:
            pass
        path, _ = QFileDialog.getOpenFileName(
            self, "Import FlowJo workspace", start_dir,
            "FlowJo workspaces (*.wsp *.wspt);;All files (*)",
        )
        if path:
            self.show_source('import')
            self.flowjo_panel.show()
            self.flowjo_panel.open_workspace(path)

    def _on_flowjo_import_requested(self, gate_defs, report, replace: bool, name: str):
        """Add or replace the model's gates with the imported ones."""
        if replace:
            self.state.gate_definitions = []
            self.state.trained_boundaries = {}
            self.state.algorithm_recommendations = {}
            self.state.model_transforms = {}
            self.state.backgating = False
            self.state.auto_transform = False
            self.state.species = ''
            self.update_model_transforms_note()
        offset = max((int(g.get('gate_number', 0)) for g in self.state.gate_definitions), default=0)
        for i, gate_def in enumerate(gate_defs, start=1):
            gate_def['gate_number'] = offset + i
            self.state.gate_definitions.append(gate_def)
        self._repopulate_tree()
        n_dropped = len(report['plan'].dropped)
        tail = f", {n_dropped} population(s) not imported" if n_dropped else ''
        self.toolbox.setCurrentIndex(self._page_gates)
        self.flowjo_panel.collapse(f"{len(gate_defs)} gate(s) {'replaced' if replace else 'added'}{tail}")
        self.bus.statusMessage.emit(
            f"[Automated Gating] Imported {len(gate_defs)} gate(s) from {name}{tail}. "
            "Review them on the Hierarchy tab before training."
        )
        self.gatesImported.emit()

    def _on_marker_gates_requested(self, gate_defs, plan, replace: bool, species: str):
        """Add the gates made from marker names, or make them the model."""
        st = self.state
        if replace or not st.gate_definitions:
            st.gate_definitions = []
            st.trained_boundaries = {}
            st.training_summary = {}
            st.training_progress = {}
            st.algorithm_recommendations = {}
            st.model_transforms = {}
            st.backgating = True
            st.auto_transform = not st.transforms_custom
            st.species = species
            self.update_model_transforms_note()
        offset = max((int(g.get('gate_number', 0)) for g in st.gate_definitions), default=0)
        for i, gate_def in enumerate(gate_defs, start=1):
            gate_def['gate_number'] = offset + i
            st.gate_definitions.append(gate_def)
        self._repopulate_tree()
        self.toolbox.setCurrentIndex(self._page_gates)
        left_out = [r['population'] for r in plan if not r.get('gate')]
        tail = f" Not gated: {', '.join(left_out[:8])}." if left_out else ''
        self.bus.statusMessage.emit(
            f"[Automated Gating] Made {len(gate_defs)} gate(s) from marker names.{tail} "
            "Calculate them on the Train page.")

    def _on_load_model_clicked(self):
        """Choose a saved model and open its import section."""
        start_dir = ''
        try:
            start_dir = str(self.controller.experiment_dir)
        except Exception:
            pass
        path, _ = QFileDialog.getOpenFileName(self, "Load saved model", start_dir,
                                              "Gating model (*.agmodel)")
        if path:
            self.show_source('model')
            self.model_panel.show()
            self.model_panel.open_model(path)

    def _on_model_import_requested(self, model, path: str, alignment, messages):
        """Replace the model's gates with the saved model's, after confirming."""
        if self.state.gate_definitions:
            ans = QMessageBox.question(
                self, "Load saved model",
                f"This will replace the current {self.state.n_gates()} gate(s), and their "
                "training, with the saved model's.\n\nContinue?")
            if ans != QMessageBox.Yes:
                return
        if self.import_saved_model(model, path, alignment, messages):
            self.model_panel.collapse(f"{self.state.n_gates()} gate(s) imported")
            self.toolbox.setCurrentIndex(self._page_gates)

    def import_saved_model(self, model: dict, path: str, alignment: dict, messages=()) -> bool:
        """Replace the gates with a saved model's, renamed to this experiment's
        channels by *alignment* and converted to the builder's transforms.

        The model's own transforms (on this experiment's channels) are kept
        in ``state.model_transforms`` for the Transforms page. They become
        the builder's transforms straight away when the builder's are still
        untouched (no Auto-transform, axis drag or CSV load since the last
        reset). Emits modelImported.
        """
        st = self.state
        live = self.controller.unmixed_transformations or {}
        try:
            aligned = ag_results.apply_alignment(model, alignment)
            model_tf = {ch: dict(p) for ch, p in (aligned.get('transforms') or {}).items()
                        if p and ch in self.tf.objects}
            applied = bool(model_tf) and not st.transforms_custom
            target = self.tf.params()
            if applied:
                target.update(model_tf)
            converted, notes = ag_core.remap_model(aligned, target)
        except Exception as exc:
            log.exception("could not import the model %s", path)
            QMessageBox.critical(self, "Load saved model", f"Could not use the model:\n{exc}")
            return False
        if applied:
            self.tf.load(target, live)
        apply_model_to_state(converted, st)
        try:
            available = set(analysis_sample_keys(self.controller, True))
        except Exception:
            available = set()
        st.training_samples = [k for k in st.training_samples if k in available]
        st.algorithm_recommendations = {}
        st.conversion_flags = {}
        st.overlap_flags = {}
        st.training_progress = {}
        st.model_transforms = model_tf
        st.model_metadata['last_model_path'] = str(path)
        self._repopulate_tree()
        self.update_model_transforms_note()
        self.bus.statusMessage.emit(
            f"[Automated Gating] Loaded {Path(path).name}: {st.n_gates()} gate(s), "
            f"{sum(1 for g in st.gate_definitions if st.is_trained(g['gate_name']))} trained.")
        self.modelImported.emit({'application': dict(converted.get('application') or {}),
                                 'transforms_applied': applied,
                                 'messages': list(messages) + list(notes)})
        return True

    def update_model_transforms_note(self):
        """Show whether a loaded model's own transforms are in use or available."""
        model_tf = self.state.model_transforms
        if not model_tf or self.tf is None:
            self.lbl_model_transforms.setVisible(False)
            return
        current = self.tf.params()
        in_use = all(ag_core.same_transform(current.get(ch), p) for ch, p in model_tf.items())
        if in_use:
            text = ("The loaded model's own transforms are in use (Transforms page).")
        else:
            text = ("The loaded model's own transforms are available: <b>Apply the model's "
                    "transforms</b> on the Transforms page. Its boundaries were converted to "
                    "the current transforms.")
        self.lbl_model_transforms.setText(text)
        self.lbl_model_transforms.setVisible(True)

    def _descendant_names(self, gate_name: str) -> set:
        out, frontier = set(), {gate_name}
        while frontier:
            frontier = {g['gate_name'] for g in self.state.gate_definitions
                        if g.get('parent_gate') in frontier} - out
            out |= frontier
        return out

    def _set_algorithm(self, gate_def: dict, algorithm: str):
        """Change a gate's algorithm; its training and that of the gates
        below it no longer applies."""
        gate_def['algorithm'] = algorithm
        for name in {gate_def['gate_name']} | self._descendant_names(gate_def['gate_name']):
            self.state.trained_boundaries.pop(name, None)

    def _sync(self, gate_name: str) -> list[str]:
        """Bring the gates sharing *gate_name*'s imported name in line (see
        ag_review.apply_name_sync); returns the names changed."""
        changed, conflict = ag_review.apply_name_sync(self.state.gate_definitions, gate_name)
        for name in changed:
            for n in {name} | self._descendant_names(name):
                self.state.trained_boundaries.pop(n, None)
        if conflict:
            self.bus.statusMessage.emit(
                "[Automated Gating] Conflicting algorithms chosen — identically named gates "
                f"will not be auto-updated ('{conflict}').")
        return changed

    def _convert_gate(self, gate_name: str):
        """Switch one imported gate to a learning algorithm; same-named gates
        still as drawn follow it."""
        gate_def = self.state.gate_by_name(gate_name)
        if gate_def is None:
            return
        algorithm, note = ag_review.convert_target(
            gate_def, self.state.algorithm_recommendations.get(gate_name))
        if algorithm is None:
            return
        if gate_def.get('gate_type') == '2dsep':
            gate_def.setdefault('gate_param', {}).setdefault('algorithm_x', algorithm)
        self._set_algorithm(gate_def, algorithm)
        gate_def['sync_origin'] = ag_review.SYNC_USER
        changed = self._sync(gate_name)
        self._repopulate_tree()
        tail = f" {len(changed)} gate(s) with the same name follow it." if changed else ''
        self.bus.statusMessage.emit(
            f"[Automated Gating] '{gate_name}' now uses '{algorithm}'; train to calculate "
            f"it.{tail} {note}".strip())

    def _convert_all_gates(self):
        """Switch every imported gate to its proposed learning algorithm.
        Same-named gates you converted yourself bring theirs in line."""
        converted = 0
        for gate_def in self.state.gate_definitions:
            if gate_def.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
                continue
            algorithm, _note = ag_review.convert_target(
                gate_def, self.state.algorithm_recommendations.get(gate_def['gate_name']))
            if algorithm is not None:
                if gate_def.get('gate_type') == '2dsep':
                    gate_def.setdefault('gate_param', {}).setdefault('algorithm_x', algorithm)
                self._set_algorithm(gate_def, algorithm)
                gate_def['sync_origin'] = ag_review.SYNC_AUTO
                converted += 1
        followed = 0
        for gate_def in self.state.gate_definitions:
            if gate_def.get('sync_origin') not in (ag_review.SYNC_AUTO, ag_review.SYNC_DRAWN) \
                    and gate_def.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
                followed += len(self._sync(gate_def['gate_name']))
        self._repopulate_tree()
        tail = f" {followed} follow a same-named gate you set." if followed else ''
        self.bus.statusMessage.emit(
            f"[Automated Gating] Converted {converted} gate(s) to learning algorithms; "
            f"train to calculate them.{tail}")

    def _keep_imported(self, gate_name: str):
        """Return a converted gate to its imported boundary."""
        gate_def = self.state.gate_by_name(gate_name)
        if gate_def is None or not gate_def.get('template'):
            return
        self._set_algorithm(gate_def, ag_core.ALGORITHM_IMPORTED)
        gate_def['sync_origin'] = ag_review.SYNC_DRAWN
        self._repopulate_tree()

    def _on_refresh_clicked(self):
        added, stale = self._merge_from_unmixed_gating()
        self._repopulate_tree()
        self.toolbox.setCurrentIndex(self._page_gates)
        msg = (
            f"[Automated Gating] Refresh: added {added}, "
            f"stale {stale}."
        )
        self.bus.statusMessage.emit(msg)
        self._recommend_algorithms()

    def _on_add_clicked(self):
        """Create a fresh GateDefinition and open the edit dialog on it."""
        # Default new gate placeholder.
        new_def = self._make_blank_gate_def()
        dlg = GateEditDialog(new_def, self.state, self.controller,
                             is_new=True, parent=self)
        if dlg.exec() == QDialog.Accepted:
            self.state.gate_definitions.append(new_def)
            self._repopulate_tree()
            self._select_gate_by_name(new_def['gate_name'])

    def _on_advanced_clicked(self):
        name = self._selected_gate_name()
        if not name:
            QMessageBox.information(self, "Advanced parameters",
                                    "Select a gate first.")
            return
        self._open_param_dialog(name)

    def _on_delete_clicked(self):
        self._delete_gates(self._selected_gate_names())

    def _on_rename_clicked(self):
        self._rename_gates_by_text(self._selected_gate_names())

    def _on_edit_selected_clicked(self):
        name = self._selected_gate_name()
        if not name:
            QMessageBox.information(self, "Edit gate", "Select a gate first.")
            return
        self._edit_gate(name)

    # ------------------------------------------------------------------
    # Mutating helpers — edit / duplicate / delete / add child
    # ------------------------------------------------------------------

    def _edit_gate(self, gate_name: str) -> str | None:
        """Edit a gate in GateEditDialog; returns its name when accepted."""
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return None
        old_name = g.get('gate_name', '')
        old_layout = (g.get('gate_type'), g.get('gate_marker_x'), g.get('gate_marker_y'),
                      {p: m.get('region') for p, m in (g.get('populations') or {}).items()})
        dlg = GateEditDialog(g, self.state, self.controller,
                             is_new=False, parent=self)
        if dlg.exec() == QDialog.Accepted:
            new_layout = (g.get('gate_type'), g.get('gate_marker_x'), g.get('gate_marker_y'),
                          {p: m.get('region') for p, m in (g.get('populations') or {}).items()})
            if new_layout != old_layout:
                self.state.trained_boundaries.pop(old_name, None)
            new_name = g.get('gate_name', '')
            if new_name and new_name != old_name:
                # The dialog only writes self.gate_def['gate_name']; it has
                # no visibility into sibling gates' parent_gate/origin_gate
                # references or trained_boundaries/algorithm_recommendations
                # keys, so the rename must be cascaded here exactly as the
                # tree's inline F2-rename path already does.
                self._rename_gate_references(old_name, new_name)
            self._repopulate_tree()
            self._select_gate_by_name(g['gate_name'])
            return g['gate_name']
        return None

    def _duplicate_gate(self, gate_name: str):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        copy = deepcopy(g)
        # Choose a non-clashing new name.
        base = (g.get('gate_name') or 'gate') + '_copy'
        candidate = base
        i = 2
        while any(o.get('gate_name') == candidate
                  for o in self.state.gate_definitions):
            candidate = f"{base}{i}"
            i += 1
        copy['gate_name'] = candidate
        copy['gate_number'] = max(
            (int(o.get('gate_number', 0)) for o in self.state.gate_definitions),
            default=0,
        ) + 1
        # Don't carry a stale trained_boundary reference into the copy;
        # the new gate is untrained until the user runs Train.
        self.state.gate_definitions.append(copy)
        self._repopulate_tree()
        self._select_gate_by_name(candidate)

    def _delete_gates(self, names: list[str]):
        """Delete the gates *names* after confirming. Refused while a gate
        that is not being deleted has one of them as parent or origin."""
        names = [n for n in names if self.state.gate_by_name(n) is not None]
        if not names:
            return
        chosen = set(names)
        dependents = [
            o.get('gate_name')
            for o in self.state.gate_definitions
            if o.get('gate_name') not in chosen and (
                o.get('parent_gate') in chosen
                or o.get('origin_gate') in chosen
            )
        ]
        label = f"'{names[0]}'" if len(names) == 1 else f"{len(names)} gates"
        if dependents:
            shown = ', '.join(dependents[:20])
            if len(dependents) > 20:
                shown += f" and {len(dependents) - 20} more"
            QMessageBox.warning(
                self, "Cannot delete",
                f"Other gates depend on {label}:\n  " + shown
                + "\n\nRetarget or delete them first, or select them too."
            )
            return
        ans = QMessageBox.question(
            self, "Delete gate" if len(names) == 1 else "Delete gates",
            f"Delete {label}? This cannot be undone.",
        )
        if ans != QMessageBox.Yes:
            return
        defs, removed, orphaned = ag_review.delete_gates(self.state.gate_definitions, names)
        self.state.gate_definitions = defs
        for name in removed:
            self.state.trained_boundaries.pop(name, None)
            self.state.algorithm_recommendations.pop(name, None)
        if orphaned:
            self.bus.statusMessage.emit(
                "[Automated Gating] These gates replicated the deleted gate and need a new "
                "source: " + ", ".join(f"'{n}'" for n in orphaned) + ".")
        self._repopulate_tree()

    def _rename_gates_by_text(self, names: list[str]):
        """Find and replace text in the names of the gates *names* and their
        populations (RenameGatesDialog), carrying every reference along."""
        if not names:
            QMessageBox.information(self, "Rename gates", "Select one or more gates first.")
            return
        dlg = RenameGatesDialog(self.state, names, parent=self)
        if dlg.exec() != QDialog.Accepted:
            return
        changes = dlg.changes()
        for c in changes:
            old, new = c['gate'], c['new_gate']
            g = self.state.gate_by_name(old)
            if g is None:
                continue
            pops, labels = c['populations'], c['labels']
            if pops:
                ag_review.rename_populations(self.state.gate_definitions, old, pops,
                                             self.state.trained_boundaries)
            if pops or labels:
                g['populations'] = {
                    pops.get(p, p): dict(info or {}, label=labels[p]) if p in labels else info
                    for p, info in (g.get('populations') or {}).items()}
            if c['name_group']:
                g['name_group'] = c['name_group']
            if new != old:
                g['gate_name'] = new
                self._rename_gate_references(old, new)
        self._repopulate_tree()
        self._select_gates_by_name([c['new_gate'] for c in changes])
        self.bus.statusMessage.emit(
            f"[Automated Gating] Renamed {len(changes)} gate{'s' if len(changes) != 1 else ''}.")

    def _add_child_gate(self, parent_gate_name: str):
        """Add a new gate whose parent is *parent_gate_name*."""
        parent = self.state.gate_by_name(parent_gate_name)
        new_def = self._make_blank_gate_def()
        new_def['parent_gate'] = parent_gate_name
        # Default the parent population to the first one in the parent gate.
        if parent and parent.get('populations'):
            new_def['parent_popul'] = next(iter(parent['populations']))
        dlg = GateEditDialog(new_def, self.state, self.controller,
                             is_new=True, parent=self)
        if dlg.exec() == QDialog.Accepted:
            self.state.gate_definitions.append(new_def)
            self._repopulate_tree()
            self._select_gate_by_name(new_def['gate_name'])

    def _open_param_dialog(self, gate_name: str):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        dlg = GateParamDialog(g, parent=self, tail_fraction=self.state.tail_fraction)
        dlg.exec()

    def _make_blank_gate_def(self) -> dict:
        """Construct an empty GateDefinition with sensible default fields."""
        next_num = max(
            (int(o.get('gate_number', 0)) for o in self.state.gate_definitions),
            default=0,
        ) + 1
        return {
            'gate_number':   next_num,
            'gate_name':     f"gate_{next_num}",
            'gate_type':     'free',
            'gate_marker_x': '',
            'gate_marker_y': None,
            'sep_axis':      self.state.default_sep_axis,
            'parent_gate':   None,
            'parent_popul':  'root',
            'populations':   _default_populations_for_type('free'),
            'algorithm':     _default_algorithm_for_type('free'),
            'gate_param':    {},
            'stats_parent':  {},
            'origin_gate':   None,
        }

    def _select_gate_by_name(self, name: str):
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            if it.data(0, Qt.UserRole) == name:
                self.tree.setCurrentItem(it)
                return

    def _select_gates_by_name(self, names, current: str | None = None):
        """Select the rows of *names*; *current* (else the first of them)
        becomes the row in focus."""
        wanted = set(names)
        self.tree.clearSelection()
        focus = None
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            name = it.data(0, Qt.UserRole)
            if name in wanted:
                it.setSelected(True)
                if focus is None or name == current:
                    focus = it
        if focus is not None:
            self.tree.setCurrentItem(focus, 0, QItemSelectionModel.NoUpdate)

    def _split_2dsep_gate(self, gate_name: str):
        """Replace a 2dsep gate with sequential 1dsep gates chosen in
        SplitGateDialog (see ag_review.split_2dsep). The gate's training,
        and that of the gates below it, no longer applies."""
        g = self.state.gate_by_name(gate_name)
        if g is None or g.get('gate_type') != '2dsep':
            return
        if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
            default_algo, _note = ag_review.convert_target(
                g, self.state.algorithm_recommendations.get(gate_name))
        else:
            default_algo = g.get('algorithm') or 'tail'
        dlg = SplitGateDialog(g, self.controller, default_algo or 'tail', parent=self)
        if dlg.exec() != QDialog.Accepted:
            return
        stale = {gate_name} | self._descendant_names(gate_name)
        try:
            new_defs, new_names = ag_review.split_2dsep(
                self.state.gate_definitions, gate_name, dlg.steps())
        except ValueError as exc:
            QMessageBox.warning(self, "Split gate", str(exc))
            return
        self.state.gate_definitions = new_defs
        moved, cleared = ag_review.repoint_split_sources(new_defs, gate_name, new_names)
        for name in set(moved) | set(cleared):
            stale |= {name} | self._descendant_names(name)
        for name in stale:
            self.state.trained_boundaries.pop(name, None)
        self.state.algorithm_recommendations.pop(gate_name, None)
        self._repopulate_tree()
        self._select_gate_by_name(new_names[0])
        self.gatesSplit.emit()
        note = f" {len(moved)} gate(s) copying it now copy the new gates." if moved else ''
        if cleared:
            note += (" Choose a new replicate source for "
                     + ", ".join(f"'{n}'" for n in cleared) + ".")
        self.bus.statusMessage.emit(
            f"[Automated Gating] Replaced '{gate_name}' with "
            + ", ".join(f"'{n}'" for n in new_names) + ". Train to calculate them." + note)

    # ------------------------------------------------------------------
    # Importing the live GatingStrategy
    # ------------------------------------------------------------------

    def _import_from_unmixed_gating(self, replace: bool = True) -> int:
        """Copy ``controller.unmixed_gating`` into ``state.gate_definitions``.

        The hierarchy is converted the same way as a FlowJo workspace (see
        ag_flowjo): each drawn gate keeps its shape as an ``imported``
        boundary and its population names. Rectangles on fluorescence
        channels become threshold gates, quadrants become one threshold gate
        with a population per quadrant, other shapes stay as drawn, and a
        gate's parent is the population it was drawn on.

        Parameters
        ----------
        replace
            If True, clear the existing list first.  If False, append
            only those gates that do not yet exist by name (used by
            `_merge_from_unmixed_gating`).

        Returns
        -------
        int
            Number of gates imported.
        """
        if getattr(self.controller, 'unmixed_gating', None) is None:
            return 0
        try:
            gate_defs, report = self._unmixed_gate_defs()
        except Exception as exc:
            self.bus.statusMessage.emit(
                f"[Automated Gating] Could not read unmixed_gating: {exc}"
            )
            return 0

        if replace:
            self.state.gate_definitions = []
            # Trained boundaries belong to the previous set of gates.
            self.state.trained_boundaries = {}
            self.state.algorithm_recommendations = {}
            self.state.model_transforms = {}
            self.update_model_transforms_note()

        existing = {g.get('gate_name') for g in self.state.gate_definitions}
        next_number = max(
            (int(g.get('gate_number', 0)) for g in self.state.gate_definitions),
            default=0,
        )
        imported = 0
        for gate_def in gate_defs:
            if gate_def['gate_name'] in existing:
                continue
            next_number += 1
            gate_def['gate_number'] = next_number
            self.state.gate_definitions.append(gate_def)
            imported += 1

        dropped = report['plan'].messages()
        if dropped:
            self.bus.statusMessage.emit(
                f"[Automated Gating] {len(dropped)} branch(es) of the hierarchy not "
                f"imported. First: {dropped[0]}"
            )
        return imported

    def _unmixed_gate_defs(self, merge_siblings: bool = True,
                           existing_names: set | None = None) -> tuple[list[dict], dict]:
        """``controller.unmixed_gating`` converted to gate definitions in the
        builder's transforms (ag_flowjo.build_gate_definitions), named
        apart from *existing_names*. Returns (gate_defs, report)."""
        source = ag_flowjo.source_from_gating(self.controller.unmixed_gating)
        exp = _flowjo_experiment_channels(self.controller)
        mapping = {p: (p if p in exp.channels else None)
                   for p in ag_flowjo.gated_parameters(source)}
        gate_defs, report = ag_flowjo.build_gate_definitions(
            source, mapping, exp, merge_siblings=merge_siblings, existing_names=existing_names,
            native_display=True, origin='Experiment hierarchy')
        # The hierarchy's gates are drawn in the experiment's transforms.
        live = _live_transform_params(self.controller)
        own = self.tf.params()
        for ch, params in own.items():
            if ch in live and not ag_core.same_transform(live[ch], params):
                ag_core.remap_channel_transform(gate_defs, {}, ch, live[ch], params,
                                                points_per_edge=16)
        return gate_defs, report

    def _merge_from_unmixed_gating(self) -> tuple[int, int]:
        """Add new gates from the live hierarchy; mark removed ones Stale.

        Returns ``(added, marked_stale)``.  Existing ``gate_param``
        overrides on retained gates are preserved.  Gates whose names
        no longer appear in the live hierarchy are not deleted — the
        user may have authored them manually.  They simply pick up a
        Stale badge during repopulate because their axis channels
        won't match the current experiment.  Their actual `gate_param`
        is untouched.
        """
        added = self._import_from_unmixed_gating(replace=False)

        # Count gates that are about to render Stale because their axis
        # channels are not in the current experiment.  This is the same
        # check the tree uses; we expose the count here so the status
        # message is honest about what happened.
        experiment_channels = set(_experiment_channels(self.controller))
        stale = 0
        for g in self.state.gate_definitions:
            x = g.get('gate_marker_x') or ''
            y = g.get('gate_marker_y') or ''
            if experiment_channels and (
                (x and x not in experiment_channels) or
                (y and y not in experiment_channels)
            ):
                stale += 1
        return added, stale

    # ------------------------------------------------------------------
    # Algorithm recommendation
    # ------------------------------------------------------------------

    def _recommend_algorithms(self):
        """Suggest an algorithm for each gate from one representative sample.

        Uses the first training sample, or the first non-control sample.
        A background worker loads it (with its AF assignment), runs the
        hierarchy with the current algorithms to find each gate's parent
        population, and checks each threshold gate's axes for bimodality
        (GMM ΔBIC): bimodal → 'mixture', otherwise 'tail'.
        """
        if self._recommend_worker is not None:
            return
        if wait_if_busy(self.controller, ('Automated Gating recommendation', id(self)),
                        self._recommend_algorithms):
            return
        keys = list(self.state.training_samples) or analysis_sample_keys(self.controller)
        if not keys or not self.state.gate_definitions:
            self.bus.statusMessage.emit(
                "[Automated Gating] Cannot recommend algorithms: no samples "
                "or gates available."
            )
            return
        key = keys[0]
        try:
            snap = snapshot_unmix_state(self.controller, [key])
        except Exception as exc:
            self.bus.statusMessage.emit(f"[Automated Gating] {exc}")
            return
        worker = _RecommendWorker(
            self.controller.experiment_dir, key, snap,
            deepcopy(self.state.gate_definitions),
            _experiment_channels(self.controller),
            deepcopy(self.tf.objects),
            tail_fraction=self.state.tail_fraction, parent=self,
        )
        worker.finished.connect(self._on_recommendations_ready)
        self._recommend_worker = worker
        self.bus.statusMessage.emit(
            f"[Automated Gating] Checking bimodality on {_sample_label(key)} …"
        )
        worker.start()

    def _on_recommendations_ready(self, ok: bool, message: str, recommendations: object):
        self._recommend_worker = None
        if not ok:
            self.bus.statusMessage.emit(
                f"[Automated Gating] Algorithm recommendation failed: {message}"
            )
            return
        self.state.algorithm_recommendations.update(recommendations or {})
        self._repopulate_tree()
        self.bus.statusMessage.emit(
            f"[Automated Gating] Algorithm recommendations computed for "
            f"{len(recommendations or {})} gate(s)."
        )

    # ------------------------------------------------------------------
    # Right-hand preview pane
    # ------------------------------------------------------------------

    def _update_preview(self, keep_events: bool = False):
        """Refresh the right-pane preview plot for the selected gate.

        With *keep_events* the parent-population events found by the last
        full refresh are drawn again (used while an axis is being dragged).
        """
        import honeychrome.settings as hc_settings
        import colorcet as cc

        # Clear previous overlays (geometry lines, text items).
        # ImageItem and PlotDataItem are reused in-place.
        for item in list(self._preview_vb.addedItems):
            if item not in (self._preview_img, self._preview_hist):
                self._preview_vb.removeItem(item)
        self._preview_img.clear()
        self._preview_hist.setData([], [])

        g = self._selected_gate()
        if g is None:
            self._preview_cache = None
            self._preview_channels = ('', '')
            self.lbl_preview_title.setText(
                "<i>Select a gate to preview its geometry.</i>"
            )
            return

        ch_x, ch_y = _preview_axes(g)
        self._preview_channels = (ch_x, ch_y)

        # Display labels via build_display_label_map
        pnn = _experiment_channels(self.controller)
        spectral_model = self.controller.experiment.process.get('spectral_model') or []
        pnn_labels = build_display_label_map(pnn, spectral_model)
        x_label = pnn_labels.get(ch_x, ch_x)
        y_label = pnn_labels.get(ch_y, ch_y) if ch_y else 'Count'

        self._preview_axis_x.setLabel(x_label)
        self._preview_axis_y.setLabel(y_label)

        title_bits = [f"<b>{g.get('gate_name', '')}</b>",
                      f"type={g.get('gate_type', '')}",
                      f"algo={g.get('algorithm', '')}"]

        transforms = self.tf.objects
        tr_x = transforms.get(ch_x)
        tr_y = transforms.get(ch_y) if ch_y else None

        # --- Colourmap (matches CytometryPlotWidget) ---
        try:
            colors = cc.palette[hc_settings.colourmap_name_retrieved]
        except Exception:
            colors = cc.palette['rainbow4']
        cmap = pg.ColorMap(
            pos=0.9 * np.linspace(0, 1, len(colors)) ** 2
                + 0.1 * np.linspace(0, 1, len(colors)),
            color=colors,
        )
        rgba_lut = cmap.getLookupTable(alpha=True)
        rgba_lut[0, 3] = 0
        self._preview_img.setLookupTable(rgba_lut)

        # --- Load raw unmixed events ---
        cache = self._preview_cache
        if keep_events and cache is not None and cache[0] == g.get('gate_name'):
            _name, raw_data, parent_note = cache
        else:
            raw_data, parent_note = self._preview_events(g)
            self._preview_cache = (g.get('gate_name'), raw_data, parent_note)
        if parent_note:
            title_bits.append(parent_note)
        self.lbl_preview_title.setText(" — ".join(title_bits))

        # --- Histogram / heatmap background ---
        if raw_data is not None and tr_x is not None and ch_x in pnn:
            ix = pnn.index(ch_x)
            mask = np.ones(len(raw_data), dtype=bool)
            if tr_y is not None and ch_y in pnn:
                iy = pnn.index(ch_y)
                heatmap = calc_hist2d(
                    raw_data, mask, ix, iy, tr_x, tr_y,
                    density_cutoff=hc_settings.density_cutoff_retrieved,
                )
                self._preview_img.setImage(heatmap)
                from PySide6.QtCore import QRectF
                self._preview_img.setRect(QRectF(
                    tr_x.limits[0], tr_y.limits[0],
                    tr_x.limits[1] - tr_x.limits[0],
                    tr_y.limits[1] - tr_y.limits[0],
                ))
                # Configure axes — ticks BEFORE range
                if tr_x.ticks:
                    self._preview_axis_x.setTicks(tr_x.ticks())
                self._preview_axis_x.zoomZero  = tr_x.zero
                self._preview_axis_x.fullRange = (0, 1.1)
                self._preview_axis_x.limits    = tuple(tr_x.limits)
                self._preview_vb.setXRange(tr_x.limits[0], tr_x.limits[1], padding=0)

                if tr_y.ticks:
                    self._preview_axis_y.setTicks(tr_y.ticks())
                self._preview_axis_y.zoomZero  = tr_y.zero
                self._preview_axis_y.fullRange = (0, 1.1)
                self._preview_axis_y.limits    = tuple(tr_y.limits)
                self._preview_vb.setYRange(tr_y.limits[0], tr_y.limits[1], padding=0)
            else:
                # 1-D histogram
                count = calc_hist1d(raw_data, mask, ix, tr_x)
                self._preview_hist.setData(tr_x.step_scale, count)
                if tr_x.ticks:
                    self._preview_axis_x.setTicks(tr_x.ticks())
                self._preview_axis_x.zoomZero  = tr_x.zero
                self._preview_axis_x.fullRange = (0, 1.1)
                self._preview_axis_x.limits    = tuple(tr_x.limits)
                self._preview_vb.setXRange(tr_x.limits[0], tr_x.limits[1], padding=0)
                self._preview_vb.enableAutoRange(axis=self._preview_vb.YAxis, enable=True)

        # --- Gate geometry overlay ---
        drew_geometry = self._draw_trained_boundary(g)

        if not drew_geometry and raw_data is None:
            txt = pg.TextItem(
                "No geometry to preview yet.\n"
                "Run Train to compute boundaries.",
                color=(120, 120, 120),
                anchor=(0.5, 0.5),
            )
            self._preview_vb.addItem(txt)

    def _on_preview_zoom(self, axis_name: str):
        """Apply an axis drag on the preview to that channel's transform.

        A change of the logicle width is announced with ``transformChanged``
        so the model's boundaries are converted before the plot is redrawn.
        """
        channel = self._preview_channels[0 if axis_name == 'x' else 1]
        axis = self._preview_axis_x if axis_name == 'x' else self._preview_axis_y
        tr = self.tf.objects.get(channel) if channel else None
        if tr is None:
            axis._pending_delta = 0
            return
        before = ag_core.transform_params(tr)
        changed = zoom_axis_transform(axis, self._preview_vb, axis_name, tr)
        if changed is None:
            return
        if changed:
            self.transformChanged.emit(channel, before)
        self._update_preview(keep_events=True)

    def _preview_events(self, gate_def: dict) -> tuple:
        """Events of the gate's parent population, and a note for the title.

        Returns ``(events, note)``. *events* is the displayed sample's
        unmixed array restricted to the parent population (subsampled to
        the display cap), or None when there is nothing to plot. The note
        gives the parent and its event count, or says why the parent could
        not be evaluated and all events are shown instead.
        """
        import honeychrome.settings as hc_settings

        data = getattr(self.controller, 'unmixed_event_data', None)
        if data is None or len(data) == 0:
            return None, ''

        cap = int(getattr(hc_settings, 'max_display_events', 500_000))
        if len(data) > cap:
            rng = np.random.default_rng(0)
            data = data[np.sort(rng.choice(len(data), cap, replace=False))]

        parent_gate = gate_def.get('parent_gate')
        parent_popul = gate_def.get('parent_popul') or 'root'
        label = f"{parent_gate}/{parent_popul}" if parent_gate else 'root'
        mask = self._parent_event_mask(gate_def, data)
        if mask is None:
            note = f"parent {label} could not be evaluated; showing all {len(data):,} events"
        else:
            data = data[mask]
            note = f"parent {label}: {len(data):,} events"
            if len(data) == 0:
                return None, note + " (empty)"
        return data, note

    def _parent_event_mask(self, gate_def: dict, data: np.ndarray):
        """Boolean mask over *data* of the events in the gate's parent
        population, or None when the parent cannot be evaluated."""
        if not gate_def.get('parent_gate'):
            return np.ones(len(data), dtype=bool)
        try:
            return self._model_parent_mask(gate_def, data)
        except Exception as exc:
            log.warning("preview: parent population of %s not evaluated: %s",
                        gate_def.get('gate_name'), exc)
            return None

    def _model_parent_mask(self, gate_def: dict, data: np.ndarray):
        """Parent membership from the model's own boundaries: trained ones,
        else the shapes imported with a gate that still applies them; other
        untrained gates are calculated on the displayed events."""
        chain = []
        name, seen = gate_def.get('parent_gate'), set()
        while name and name not in seen:
            seen.add(name)
            ancestor = self.state.gate_by_name(name)
            if ancestor is None:
                return None
            chain.append(ancestor)
            name = ancestor.get('parent_gate')
        chain.reverse()
        reference, modes = {}, {}
        for ancestor in chain:
            name = ancestor['gate_name']
            boundary = self.state.trained_boundaries.get(name)
            if not boundary and ancestor.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
                boundary = ancestor.get('template')
            if boundary:
                reference[name] = boundary
            else:
                modes[name] = ag_core.MODE_RECALCULATE
        pnn = _experiment_channels(self.controller)
        transforms = self.tf.objects
        transformed = ag_core.transform_columns(data, pnn, transforms)
        result = ag_core.run_gating(
            chain, transformed, {ch: i for i, ch in enumerate(pnn)},
            reference=reference, modes=modes, default_mode=ag_core.MODE_FIXED,
            axis_limits=_axis_limits(transforms), transforms=transforms,
            tissue=tissue_of_sample(getattr(self.controller, 'current_sample_path', None) or ''),
            tail_fraction=self.state.tail_fraction,
        )
        return result.population_mask(gate_def['parent_gate'], gate_def.get('parent_popul'))

    def _draw_trained_boundary(self, gate_def: dict) -> bool:
        """Draw any TrainedBoundary entries for *gate_def*.

        Returns True if anything was drawn.
        """
        gate_name = gate_def.get('gate_name', '')
        trained = self.state.trained_boundaries.get(gate_name)
        if trained and gate_def.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
            entry = trained
        else:
            entry = gate_def.get('template') or trained
        if not entry:
            return False
        entry, beside = ag_outlines.drawn_boundary(ag_core.display_entries(gate_def, entry))
        _draw_outlines(self._preview_vb, beside, (30, 160, 50))
        drew = False
        for pop_name, pop_data in entry.items():
            boundary = pop_data.get('boundary')
            if not boundary or (pop_data.get('region') == ag_core.REGION_OUTSIDE
                                and len(entry) > 1):
                continue
            coords = np.asarray(boundary)
            if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 2:
                continue
            xs = coords[:, 0].tolist()
            ys = coords[:, 1].tolist()
            if xs[0] != xs[-1] or ys[0] != ys[-1]:
                xs.append(xs[0])
                ys.append(ys[0])
            line_item = pg.PlotDataItem(xs, ys,
                                        pen=pg.mkPen(color=(30, 160, 50), width=2))
            self._preview_vb.addItem(line_item)
            # Percentage label at centroid of boundary
            frac = pop_data.get('fraction')
            if frac is not None:
                cx = float(np.mean(xs))
                cy = float(np.mean(ys))
                pct_txt = pg.TextItem(
                    f"{pop_name}\n{frac * 100:.1f}%",
                    color=(30, 160, 50),
                    anchor=(0.5, 0.5),
                )
                pct_txt.setPos(cx, cy)
                self._preview_vb.addItem(pct_txt)
            drew = True
        return drew


def _outline_items(outlines, colour) -> list:
    """Plot items of *outlines*, a list of (tissue, polygon); an outline that
    is not for every sample carries the name of its tissue."""
    items = []
    for tissue, polygon in outlines:
        at = np.asarray(polygon, dtype=float)
        items.append(pg.PlotDataItem(at[:, 0], at[:, 1], pen=pg.mkPen(color=colour, width=1.5)))
        if tissue and tissue != ag_outlines.EVERY_TISSUE:
            label = pg.TextItem(tissue.replace(';', ', '), color=colour, anchor=(0.5, 1.0))
            label.setPos(float(at[:, 0].mean()), float(at[:, 1].max()))
            items.append(label)
    return items


def _draw_outlines(vb, outlines, colour):
    for item in _outline_items(outlines, colour):
        vb.addItem(item)


class GateDetailWidget(QDialog):
    """Full-size gate plot with interactive threshold adjustment.

    Opened when the user clicks a tile in the TrainTab gate-plot grid.
    For 1D gates a QDoubleSpinBox lets the user nudge the threshold and
    see the boundary move in real time.  For 2D gates two movable
    pg.InfiniteLines serve the same purpose.  Accept stores the
    adjusted boundary back into state.trained_boundaries.

    Parameters
    ----------
    gate_def
        The GateDefinition dict for this gate.
    state
        Shared GatingModelState — read and written on Accept.
    channel_list
        Ordered channel name list (event_channels_pnn).
    event_data
        Untransformed unmixed display events (may be None — the plot is
        then empty but the threshold controls still work).
    parent_mask
        Rows of event_data in the gate's parent population.
    """

    def __init__(self, gate_def: dict, state: GatingModelState,
                 channel_list: list[str], event_data,
                 parent=None, parent_mask: 'np.ndarray | None' = None):
        super().__init__(parent)
        self.gate_def = gate_def
        self.state = state
        self.channel_list = channel_list
        self.event_data = event_data
        self._parent_mask = parent_mask

        gate_name = gate_def.get('gate_name', '')
        # Shapes as drawn and sloped thresholds are shown, not adjusted here
        # (a sloped threshold's knots are moved on the Hierarchy page).
        stored = state.trained_boundaries.get(gate_name)
        first = next(iter((stored or {}).values()), None)
        self._sloped = any(ag_core.entry_curve(first, a) is not None for a in ('x', 'y'))
        self._shapes = ag_core.is_shape_boundary(stored) or self._sloped
        self.setWindowTitle(f"Gate detail — {gate_name}")
        self.setModal(False)
        self.resize(640, 540)

        outer = QVBoxLayout(self)

        # Proper Honeychrome plot widget
        import honeychrome.settings as hc_settings
        import colorcet as cc

        self._gw = TransparentGraphicsLayoutWidget()
        self._gw.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        gl = self._gw.ci.layout
        gl.setHorizontalSpacing(0)
        gl.setVerticalSpacing(0)

        self._vb = NoPanViewBox()
        self._vb.setMouseEnabled(x=False, y=False)
        self._vb.raiseContextMenu = lambda ev: None
        self._gw.addItem(self._vb, row=0, col=1)

        self._axis_x = ZoomAxis('bottom', self._vb)
        self._axis_y = ZoomAxis('left',   self._vb)
        self._gw.addItem(self._axis_x, row=1, col=1)
        self._gw.addItem(self._axis_y, row=0, col=0)
        self._axis_x.linkToView(self._vb)
        self._axis_y.linkToView(self._vb)

        try:
            colors = cc.palette[hc_settings.colourmap_name_retrieved]
        except Exception:
            colors = cc.palette['rainbow4']
        cmap = pg.ColorMap(
            pos=0.9 * np.linspace(0, 1, len(colors)) ** 2
                + 0.1 * np.linspace(0, 1, len(colors)),
            color=colors,
        )
        rgba_lut = cmap.getLookupTable(alpha=True)
        rgba_lut[0, 3] = 0

        self._img = pg.ImageItem()
        self._img.setLookupTable(rgba_lut)
        self._vb.addItem(self._img)

        self._hist_curve = pg.PlotDataItem(
            stepMode='center', fillLevel=0,
            brush=(100, 100, 250, 150),
        )
        self._vb.addItem(self._hist_curve)

        outer.addWidget(self._gw, stretch=1)

        # Threshold controls (1D only)
        self._x_line: object = None
        self._y_line: object = None
        self._ctrl_row = QHBoxLayout()
        self._build_controls()
        outer.addLayout(self._ctrl_row)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        outer.addWidget(btns)

        self._draw_plot()

    def _build_controls(self):
        gt = self.gate_def.get('gate_type', '')
        if self._sloped:
            self._ctrl_row.addWidget(QLabel(
                "Sloped threshold: move its points on the Hierarchy page in edit mode."))
            self._ctrl_row.addStretch()
        if gt == '1dsep' and not self._shapes:
            entry = self._current_boundary_entry()
            tx = (entry.get('threshold_x') if entry else None) or 0.0
            lbl = QLabel("Threshold:")
            self._sb_threshold = block_wheel(QDoubleSpinBox())
            self._sb_threshold.setToolTip(
                'Position of the threshold on the transformed axis, which runs from about 0 to 1.')
            self._sb_threshold.setRange(-1e6, 1e6)
            self._sb_threshold.setDecimals(4)
            self._sb_threshold.setSingleStep(0.01)
            self._sb_threshold.setValue(float(tx))
            self._sb_threshold.valueChanged.connect(self._on_threshold_changed)
            self._ctrl_row.addWidget(lbl)
            self._ctrl_row.addWidget(self._sb_threshold)
            self._ctrl_row.addStretch()

    def _builder_transforms(self) -> dict:
        """The builder's transforms (from the TrainTab that opened this)."""
        tf = getattr(self.parent(), 'tf', None)
        return tf.objects if tf is not None else {}

    def _current_boundary_entry(self):
        """Return the first population entry for this gate, or None."""
        gate_name = self.gate_def.get('gate_name', '')
        tb = self.state.trained_boundaries.get(gate_name, {})
        if not tb:
            return None
        return next(iter(tb.values()))

    def _draw_plot(self):
        import honeychrome.settings as hc_settings
        from PySide6.QtCore import QRectF

        # Clear overlays (keep ImageItem and PlotDataItem in the vb)
        for item in list(self._vb.addedItems):
            if item not in (self._img, self._hist_curve):
                self._vb.removeItem(item)
        self._img.clear()
        self._hist_curve.setData([], [])

        gate_name = self.gate_def.get('gate_name', '')
        gt = self.gate_def.get('gate_type', '')
        ch_x, ch_y = _boundary_axes(self.gate_def, self.state.trained_boundaries.get(gate_name))
        sep_y = ag_core.separation_axis(self.gate_def) == 'y'

        transforms = self._builder_transforms()
        tr_x = transforms.get(ch_x)
        tr_y = transforms.get(ch_y) if ch_y else None

        raw_data = self.event_data  # raw unmixed, no logicle applied
        if raw_data is not None and tr_x is not None and ch_x in self.channel_list:
            ix = self.channel_list.index(ch_x)
            mask = (self._parent_mask
                    if self._parent_mask is not None
                    else np.ones(len(raw_data), dtype=bool))
            if tr_y is not None and ch_y in self.channel_list:
                iy = self.channel_list.index(ch_y)
                heatmap = calc_hist2d(
                    raw_data, mask, ix, iy, tr_x, tr_y,
                    density_cutoff=hc_settings.density_cutoff_retrieved,
                )
                self._img.setImage(heatmap)
                self._img.setRect(QRectF(
                    tr_x.limits[0], tr_y.limits[0],
                    tr_x.limits[1] - tr_x.limits[0],
                    tr_y.limits[1] - tr_y.limits[0],
                ))
                if tr_x.ticks:
                    self._axis_x.setTicks(tr_x.ticks())
                self._axis_x.zoomZero  = tr_x.zero
                self._axis_x.fullRange = (0, 1.1)
                self._axis_x.limits    = tuple(tr_x.limits)
                self._vb.setXRange(tr_x.limits[0], tr_x.limits[1], padding=0)

                if tr_y.ticks:
                    self._axis_y.setTicks(tr_y.ticks())
                self._axis_y.zoomZero  = tr_y.zero
                self._axis_y.fullRange = (0, 1.1)
                self._axis_y.limits    = tuple(tr_y.limits)
                self._vb.setYRange(tr_y.limits[0], tr_y.limits[1], padding=0)
            else:
                count = calc_hist1d(raw_data, mask, ix, tr_x)
                self._hist_curve.setData(tr_x.step_scale, count)
                if tr_x.ticks:
                    self._axis_x.setTicks(tr_x.ticks())
                self._axis_x.zoomZero  = tr_x.zero
                self._axis_x.fullRange = (0, 1.1)
                self._axis_x.limits    = tuple(tr_x.limits)
                self._vb.setXRange(tr_x.limits[0], tr_x.limits[1], padding=0)
                self._vb.enableAutoRange(axis=self._vb.YAxis, enable=True)

        # Overlay boundary
        tb = self.state.trained_boundaries.get(gate_name, {})
        if gt == '1dsep' and not self._shapes:
            entry = self._current_boundary_entry()
            tx = (entry.get('threshold_x') if entry else None) or 0.0
            self._x_line = pg.InfiniteLine(
                pos=float(tx), angle=0 if sep_y else 90, movable=True,
                pen=pg.mkPen(color=(30, 160, 50), width=2)
            )
            self._x_line.sigPositionChanged.connect(
                lambda ln: self._sb_threshold.setValue(ln.value())
                if hasattr(self, '_sb_threshold') else None
            )
            self._vb.addItem(self._x_line)
        elif gt == '2dsep' and not self._shapes:
            entry = self._current_boundary_entry()
            tx = (entry.get('threshold_x') if entry else None) or 0.0
            ty = (entry.get('threshold_y') if entry else None) or 0.0
            self._x_line = pg.InfiniteLine(
                pos=float(tx), angle=90, movable=True,
                pen=pg.mkPen(color=(30, 160, 50), width=2)
            )
            self._y_line = pg.InfiniteLine(
                pos=float(ty), angle=0, movable=True,
                pen=pg.mkPen(color=(30, 160, 50), width=2)
            )
            self._vb.addItem(self._x_line)
            self._vb.addItem(self._y_line)
            _draw_outlines(self._vb, ag_outlines.all_outlines(tb), (30, 160, 50))
        else:
            entries, beside = ag_outlines.drawn_boundary(ag_core.display_entries(self.gate_def, tb))
            _draw_outlines(self._vb, beside, (30, 160, 50))
            for pop_name, pop_data in entries.items():
                boundary = pop_data.get('boundary')
                if not boundary:
                    continue
                coords = np.asarray(boundary)
                if coords.ndim == 2 and coords.shape[1] == 2:
                    line_item = pg.PlotDataItem(
                        coords[:, 0].tolist(), coords[:, 1].tolist(),
                        pen=pg.mkPen(color=(30, 160, 50), width=2)
                    )
                    self._vb.addItem(line_item)

    def _on_threshold_changed(self, value: float):
        """Move the InfiniteLine to match the spinbox."""
        if self._x_line is not None:
            self._x_line.setPos(float(value))

    def _on_accept(self):
        """Write the adjusted thresholds back into state.trained_boundaries.

        The population rectangles are redrawn from the new thresholds; event
        counts are refreshed by the Train tab afterwards.
        """
        gate_name = self.gate_def.get('gate_name', '')
        gt = self.gate_def.get('gate_type', '')
        tb = self.state.trained_boundaries.get(gate_name, {})
        calc = ag_core.GateCalculator(_axis_limits(self._builder_transforms()))

        new_entries = None
        if self._shapes:
            pass
        elif gt == '1dsep' and hasattr(self, '_sb_threshold') and tb:
            new_entries = calc.threshold_boundaries(self.gate_def, float(self._sb_threshold.value()), None)
        elif gt == '2dsep' and self._x_line and self._y_line and tb:
            new_entries = calc.threshold_boundaries(self.gate_def, float(self._x_line.value()),
                                                    float(self._y_line.value()))
        if new_entries:
            first, before = next(iter(new_entries.values())), next(iter(tb.values()))
            moved = any(abs((first.get(k) or 0.0) - (before.get(k) or 0.0)) > 1e-4
                        for k in ('threshold_x', 'threshold_y'))
            if not moved:
                self.accept()
                return
            for pop_name, entry in new_entries.items():
                entry['label'] = (tb.get(pop_name) or {}).get('label', pop_name)
                entry['adjusted'] = True
            self.state.trained_boundaries[gate_name] = new_entries

        self.accept()


def _take_transforms(new: dict, transforms: dict, gate_defs: list, boundaries: dict) -> None:
    """Set the channels of *new* ({channel: transform parameters}) in
    *transforms* ({channel: Transform}), in place, and keep the shapes of
    *gate_defs* and *boundaries* where they are in the data."""
    for ch, params in new.items():
        before = ag_core.transform_params(transforms[ch])
        transforms[ch].logicle_w = params['logicle_w']
        transforms[ch].set_transform()
        ag_core.remap_channel_transform(gate_defs, boundaries, ch, before,
                                        ag_core.transform_params(transforms[ch]), points_per_edge=16)


def _viability_channels(controller) -> list:
    """Channels labelled as the viability stain in the experiment."""
    antigens = {**{ch: '' for ch in _experiment_channels(controller)}, **_antigen_map(controller)}
    channel = stained_channels({ch: antigen or ch for ch, antigen in antigens.items()}).get(VIABILITY)
    return [channel] if channel else []


class _TrainingWorker(QThread):
    """Load training samples, pool them and calculate every gate.

    Each sample contributes a seeded random subsample of at most
    ``events_per_sample`` events (0 = all), unmixed with its own AF
    assignment and restricted to its time-QC keep-mask when present. The
    pooled events are transformed and passed to ag_core.train_boundaries.

    Emits finished(ok, error, payload); payload holds the boundaries, the
    per-gate status, per-sample event counts, and a display subsample of
    the pooled (untransformed) events with each gate's parent mask.

    pause() stops before the next gate and reports the gates trained so far
    (payload['stopped'] True, payload['done'] their names); abort() stops
    and reports nothing. *done* ({gate: boundary}) resumes a paused run:
    those gates are applied as they are and only the others calculated.

    With *backgating*, thresholds that cut into a population below them are
    moved (ag_backgating; payload['gate_defs'] carries the moves). With
    *stability*, the gates are calculated again on halves of the samples and
    those that change are flagged (ag_training_checks). *tail_fraction* is
    the tail strictness (ag_core.run_gating).

    With *auto_transform*, the logicle channels still at the default width
    first get the width that suits the viable cells of the training events
    (ag_scaling.gated_widths, transforms_panel.auto_width_changes).
    payload['widths'] holds their new parameters, payload['widths_skipped']
    the channels left as they were and payload['widths_from'] the population
    used and its share of the events. *viability* names the channels labelled
    as a viability stain.
    """

    progress = Signal(str)
    finished = Signal(bool, str, object)

    def __init__(self, experiment_dir, sample_keys, snapshot, gate_defs, channels,
                 transforms, events_per_sample: int, display_cap: int, seed: int,
                 done: dict | None = None, backgating: bool = False, stability: bool = False,
                 tail_fraction: float | None = None, auto_transform: bool = False, viability=(), parent=None):
        super().__init__(parent)
        self._auto_transform = auto_transform
        self._viability = tuple(viability)
        self._tail_fraction = tail_fraction
        self._done = dict(done or {})
        self._backgating = backgating
        self._stability = stability
        self._pause = False
        self._experiment_dir = experiment_dir
        self._keys = list(sample_keys)
        self._snap = snapshot
        self._gate_defs = gate_defs
        self._channels = channels
        self._transforms = transforms
        self._cap = int(events_per_sample) or None
        self._display_cap = int(display_cap)
        self._seed = int(seed)
        self._abort = False

    def abort(self):
        self._abort = True

    def pause(self):
        self._pause = True

    def _stopping(self) -> bool:
        return self._abort or self._pause

    def run(self):
        try:
            payload = self._execute()
        except Exception as exc:
            log.exception("training failed")
            self.finished.emit(False, str(exc), None)
            return
        if payload is None:
            self.finished.emit(False, "Cancelled.", None)
        else:
            self.finished.emit(True, "", payload)

    def _execute(self):
        chunks = []
        per_sample = {}
        for i, key in enumerate(self._keys, 1):
            if self._stopping():
                return None
            self.progress.emit(f"Loading {_sample_label(key)} ({i}/{len(self._keys)}) …")
            try:
                out = load_unmixed(self._experiment_dir, key, self._snap,
                                   max_events=self._cap, seed=self._seed, use_cache=True)
            except Exception as exc:
                log.warning("could not load %s: %s", key, exc)
                self.progress.emit(f"Could not load {_sample_label(key)}: {exc}")
                continue
            chunks.append(np.asarray(out['unmixed'], dtype=np.float32))
            per_sample[key] = {
                'n_events_used': int(len(out['unmixed'])),
                'n_events_file': int(out['n_events_file']),
                'n_events_kept': int(out['n_events_kept']),
                'af_profiles': list(out['af_profiles']),
            }
        if not chunks:
            raise RuntimeError("No training samples could be loaded.")
        if self._stopping():
            return None

        pooled = np.concatenate(chunks, axis=0)
        counts = [len(c) for c in chunks]
        del chunks
        tissue = tissue_of_events(per_sample, [v['n_events_used'] for v in per_sample.values()])
        samples = np.repeat(np.arange(len(counts)), counts)
        widths, skipped, widths_from = {}, [], (None, 1.0)
        if self._auto_transform:
            self.progress.emit("Setting the axis transforms from the viable cells")

            def fit(events, sizes, channels):
                found, without = tp.auto_width_changes(events, dict(enumerate(sizes)), channels, self._transforms)
                _take_transforms(found, self._transforms, self._gate_defs, {})
                widths.update(found)
                skipped.extend(without)

            widths_from = ag_scaling.gated_widths(
                pooled, counts, self._channels, self._transforms, self._gate_defs, fit,
                viability=self._viability, tissue=tissue, stop_check=self._stopping,
                tail_fraction=self._tail_fraction)
        n_left = len(self._gate_defs) - len(self._done)
        self.progress.emit(f"Calculating {n_left} gate(s) on {len(pooled):,} pooled events …")
        data = ag_core.transform_columns(pooled, self._channels, self._transforms)
        index = {ch: i for i, ch in enumerate(self._channels)}
        gate_defs = self._gate_defs
        limits = _axis_limits(self._transforms)
        training = {'axis_limits': limits, 'stop_check': self._stopping,
                    'transforms': self._transforms, 'tail_fraction': self._tail_fraction,
                    'sample': samples}
        moves = []
        if self._backgating:
            out = ag_backgating.train_with_backgating(
                gate_defs, data, index, done=self._done, tissue=tissue,
                progress=lambda i, n: self.progress.emit(
                    f"Calculating {n_left} gate(s) on {len(pooled):,} pooled events" if i == 0 else
                    f"Checking the thresholds with the populations below them, round {i}"),
                **training)
            gate_defs, result, moves = out['gate_defs'], out['result'], out['moves']
        else:
            result = ag_core.train_boundaries(gate_defs, data, index, done=self._done,
                                              tissue=tissue, **training)
        if self._abort:
            return None
        one_sided = ag_training_checks.flag_one_sided(gate_defs, result, data, index)
        unstable, untested = [], ''
        if self._stability and not result.stopped:
            if len(counts) < 2:
                untested = "Stability was not checked: it needs at least two training samples."
            else:
                try:
                    rows = ag_training_checks.gate_stability(
                        gate_defs, result, data, index, samples, seed=self._seed,
                        axis_limits=limits, transforms=self._transforms, stop_check=self._stopping,
                        tail_fraction=self._tail_fraction,
                        progress=lambda i, n: self.progress.emit(
                            f"Checking stability on halves of the samples ({i + 1}/{n})"))
                    unstable = ag_training_checks.note_stability(rows, result.status)
                    ag_training_checks.flag_dependents(gate_defs, result.status)
                except ag_core.GatingStopped:
                    if self._abort:
                        return None
                    untested = "The stability check was stopped."
        del data

        n = len(pooled)
        if self._display_cap and n > self._display_cap:
            rng = np.random.default_rng(self._seed)
            rows = np.sort(rng.choice(n, self._display_cap, replace=False))
        else:
            rows = np.arange(n)
        return {
            'boundaries': result.boundaries,
            'status': result.status,
            'per_sample': per_sample,
            'n_pooled': int(n),
            'display_events': pooled[rows],
            'display_tissue': None if tissue is None else tissue[rows],
            'display_parent_masks': {g: m[rows] for g, m in result.parent_masks.items()},
            'stopped': bool(result.stopped),
            'done': list(result.status),
            'gate_defs': gate_defs,
            'moves': moves,
            'one_sided': one_sided,
            'unstable': unstable,
            'untested': untested,
            'widths': widths,
            'widths_skipped': skipped,
            'widths_from': widths_from,
        }


class TrainTab(QWidget):
    """Tab — Train.

    Two sections: the training samples, events per sample and Calculate /
    Pause / Abort; and the gate boundaries, where the gating hierarchy runs
    down the left beside one tile per gate showing the trained boundary
    over a display subsample of the pooled training events (parent
    population only). Hierarchy nodes are coloured by training status.
    Tiles are made only for the gates drawn on populations open in the
    tree: the first three levels to start with, and more as nodes are
    expanded, so large hierarchies open quickly. "Pop Out" on a tile opens
    the gate in its own window (GateDetailWidget) to adjust thresholds.

    Pause keeps every gate trained so far; Calculate Gates then offers to
    resume (train only the remaining gates on the same pooled events) or to
    overwrite (train every gate again). Without a paused run, when some
    gates are trained, Calculate Gates offers to train only the gates that
    need it (GatingModelState.stale_gates), keeping the others with any
    adjustments by hand, provided the training samples, events per sample
    and transforms are those of the run that trained them.
    """

    _EXPAND_DEPTH = 3
    _STATUS_COLOURS = {'trained': (10, 122, 35), 'adjusted': (30, 100, 220),
                       'failed': (192, 57, 43), 'untrained': (148, 97, 0)}

    trained = Signal()              # training finished successfully (or paused)
    boundaries_changed = Signal()   # a boundary was adjusted by hand
    transforms_changed = Signal()   # a run set the axis transforms
    tail_changed = Signal()         # another tail strictness was chosen

    def __init__(self, state: GatingModelState, bus, controller, tf=None, blocked_reason=None,
                 parent=None):
        super().__init__(parent)
        self.state = state
        self.bus = bus
        self.controller = controller
        self.tf = tf
        # callable -> '' or why training cannot start now (e.g. gating is running)
        self._blocked_reason = blocked_reason or (lambda: '')

        self._worker: _TrainingWorker | None = None
        self._tile_widgets: dict[str, QWidget] = {}
        self._layout_pending = False
        self._last_event_data: np.ndarray | None = None      # untransformed display events
        self._last_event_tissue: np.ndarray | None = None    # their tissues, when samples name any
        self._last_gate_masks: dict[str, np.ndarray] = {}    # gate -> parent mask over display rows
        self._run_fingerprint = ''
        self._run_inputs_fingerprint = ''
        self._run_gate_fingerprints: dict = {}
        self._run_backgated = False
        self._run_tail_fraction = self.state.tail_fraction
        self._previous_boundaries: dict = {}

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(HelpToggleWidget(text=ag_help_texts.BUILDER_TRAIN, scrolling=True))

        # The hierarchy sits in the Gate boundaries section, beside the tiles.
        tree_panel = QWidget()
        tree_layout = QVBoxLayout(tree_panel)
        tree_layout.setContentsMargins(0, 0, 0, 0)
        tree_header = QHBoxLayout()
        tree_header.addWidget(QLabel("<b>Gating hierarchy</b>"))
        tree_header.addStretch()
        self.btn_expand = QPushButton("Expand")
        self.btn_collapse = QPushButton("Collapse")
        self.btn_expand.setToolTip("Expand every node: shows a tile for every gate, which can "
                                   "be slow for large hierarchies.")
        self.btn_collapse.setToolTip("Collapse the hierarchy to the root.")
        tree_header.addWidget(self.btn_expand)
        tree_header.addWidget(self.btn_collapse)
        tree_layout.addLayout(tree_header)
        self.tree_filter = FilterBar(placeholder="Search populations…")
        self.tree_filter.changed.connect(lambda _t, _m: self._filter_tree())
        tree_layout.addWidget(self.tree_filter)
        self.pop_tree = PopulationTree()
        self.pop_tree.setToolTip("Select a population to show the gates drawn on it. Colours: "
                                 "green trained, blue adjusted by hand, amber untrained, red "
                                 "failed to train.")
        tree_layout.addWidget(self.pop_tree, stretch=1)
        self.lbl_tree_status = QLabel("")
        self.lbl_tree_status.setWordWrap(True)
        self.lbl_tree_status.setStyleSheet("color: #555; font-style: italic;")
        tree_layout.addWidget(self.lbl_tree_status)
        self.btn_expand.clicked.connect(self.pop_tree.expandAll)
        self.btn_collapse.clicked.connect(self.pop_tree.collapseAll)
        self.pop_tree.expansionChanged.connect(self._schedule_layout)
        self.pop_tree.populationSelected.connect(self._on_tree_selected)

        # One section open at a time; each page scrolls on its own.
        self.toolbox = make_concertina()

        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(4, 4, 4, 4)
        top_layout.addWidget(QLabel("<b>Training samples</b>"))

        self.picker = OrderedMultiSamplePicker()
        top_layout.addWidget(self.picker)

        opts_row = WrapRow(QLabel("Events per sample:"))
        self.sb_events = block_wheel(QSpinBox())
        self.sb_events.setRange(0, 10_000_000)
        self.sb_events.setSingleStep(10_000)
        self.sb_events.setSpecialValueText("All")
        self.sb_events.setValue(int(self.state.events_per_sample))
        self.sb_events.setToolTip(
            "Seeded random subsample drawn from each training sample, so every "
            "sample contributes equally to the pooled thresholds. 0 = all events."
        )
        self.sb_events.valueChanged.connect(
            lambda v: setattr(self.state, 'events_per_sample', int(v)))
        opts_row.addWidget(self.sb_events)
        self.chk_controls = QCheckBox("Show controls")
        self.chk_controls.setToolTip("Also offer single-stain controls and unstained samples.")
        self.chk_controls.setChecked(bool(self.state.include_controls))
        self.chk_controls.toggled.connect(self._on_controls_toggled)
        opts_row.addWidget(self.chk_controls)
        self.chk_backgating = QCheckBox("Backgate thresholds")
        self.chk_backgating.setToolTip(
            "Check every threshold with the populations found below it, and move it where it cuts "
            "one of them off, e.g. a viability threshold that loses monocytes. The gates are "
            "calculated up to five times. It replaces threshold shifts set by hand.")
        self.chk_backgating.setChecked(bool(self.state.backgating))
        self.chk_backgating.toggled.connect(lambda on: setattr(self.state, 'backgating', bool(on)))
        opts_row.addWidget(self.chk_backgating)
        self.chk_stability = QCheckBox("Check stability")
        self.chk_stability.setToolTip(
            "Calculate every gate again on halves of the training samples and mark the gates that "
            "change with the samples used. Needs at least two training samples, changes no gate, "
            "and takes several times as long as the training.")
        self.chk_stability.setChecked(bool(self.state.check_stability))
        self.chk_stability.toggled.connect(
            lambda on: setattr(self.state, 'check_stability', bool(on)))
        opts_row.addWidget(self.chk_stability)
        top_layout.addWidget(opts_row)

        tail_row = WrapRow(QLabel("Tail strictness:"))
        self.cb_tail = block_wheel(QComboBox())
        self.cb_tail.setToolTip(
            "How many negative cells a tail threshold leaves above it, for all gates at once. "
            "0.01% puts every threshold far from the negative cells; 1% or 5% moves it closer, "
            "which keeps more dim positive cells and lets more negative cells in. It applies to "
            "tail, robust_tail, positive_tail, blend and sloped thresholds. Gates with a tail "
            "fraction of their own keep it. After a change, calculate the gates again.")
        self._show_tail_fraction()
        self.cb_tail.currentIndexChanged.connect(self._on_tail_strictness)
        tail_row.addWidget(self.cb_tail)
        self.lbl_tail = QLabel("")
        self.lbl_tail.setStyleSheet("color: #555;")
        tail_row.addWidget(self.lbl_tail)
        top_layout.addWidget(tail_row)

        run_row = QHBoxLayout()
        self.btn_run = QPushButton("Calculate Gates")
        self.btn_run.setToolTip("Calculate every gate's boundary from the selected training samples.")
        guard_while_busy(self.controller, self.btn_run)
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setEnabled(False)
        self.btn_pause.setToolTip("Stop before the next gate, keeping every gate trained so far; "
                                  "Calculate Gates then offers to resume or overwrite.")
        self.btn_abort = QPushButton("Abort")
        self.btn_abort.setEnabled(False)
        self.btn_abort.setToolTip("Stop and discard this run, keeping the boundaries from before it.")
        self.btn_run.clicked.connect(self._on_run_clicked)
        self.btn_pause.clicked.connect(self._on_pause_clicked)
        self.btn_abort.clicked.connect(self._on_abort_clicked)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: #555;")
        self.lbl_status.setWordWrap(True)
        run_row.addWidget(self.btn_run)
        run_row.addWidget(self.btn_pause)
        run_row.addWidget(self.btn_abort)
        run_row.addWidget(self.lbl_status, stretch=1)
        top_layout.addLayout(run_row)
        top_layout.addStretch()

        self.grid_scroll = QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.grid_container = QWidget()
        self.grid_layout = QGridLayout(self.grid_container)
        self.grid_layout.setSpacing(4)
        self.grid_layout.setContentsMargins(4, 4, 4, 4)
        self.grid_scroll.setWidget(self.grid_container)

        tiles_panel = QWidget()
        tiles_layout = QVBoxLayout(tiles_panel)
        tiles_layout.setContentsMargins(0, 0, 0, 0)
        self.lbl_tiles = QLabel("")
        self.lbl_tiles.setStyleSheet("color: #555; font-style: italic;")
        tiles_layout.addWidget(self.lbl_tiles)
        tiles_layout.addWidget(self.grid_scroll, stretch=1)

        tiles_page = QSplitter(Qt.Horizontal)
        tiles_page.addWidget(tree_panel)
        tiles_page.addWidget(tiles_panel)
        tiles_page.setStretchFactor(0, 1)
        tiles_page.setStretchFactor(1, 4)
        tiles_page.setSizes([260, 760])

        add_concertina_page(self.toolbox, top, "Training")
        self._page_tiles = self.toolbox.addItem(tiles_page, "Gate boundaries")
        outer.addWidget(self.toolbox, stretch=1)

    # ------------------------------------------------------------------
    # Public refresh hook
    # ------------------------------------------------------------------

    def refresh(self):
        """Repopulate the sample picker and the hierarchy from the state."""
        self.sb_events.blockSignals(True)
        self.sb_events.setValue(int(self.state.events_per_sample))
        self.sb_events.blockSignals(False)
        self.chk_controls.blockSignals(True)
        self.chk_controls.setChecked(bool(self.state.include_controls))
        self.chk_controls.blockSignals(False)
        for box, on in ((self.chk_backgating, self.state.backgating),
                        (self.chk_stability, self.state.check_stability)):
            box.blockSignals(True)
            box.setChecked(bool(on))
            box.blockSignals(False)
        self._show_tail_fraction()
        self._mark_tail()
        self._populate_picker()
        self._rebuild_grid()
        if self.state.training_progress and self._worker is None:
            done = len(self.state.training_progress.get('done') or [])
            self.lbl_status.setText(f"Paused: {done} of {self.state.n_gates()} gate(s) trained. "
                                    "Calculate Gates to resume or overwrite.")

    def _populate_picker(self):
        try:
            available = analysis_sample_keys(self.controller, self.state.include_controls)
        except Exception:
            available = []
        current = self.picker.get_ordered_list() or list(self.state.training_samples)
        selected = [s for s in current if s in available]
        self.picker.set_items(available, selected=selected)

    def _on_controls_toggled(self, checked: bool):
        self.state.include_controls = bool(checked)
        self._populate_picker()

    def _show_tail_fraction(self):
        """List the tail strictness choices, with the model's own value when it
        is another, and select the model's."""
        choices = dict(TAIL_STRICTNESS_CHOICES)
        choices.setdefault(self.state.tail_fraction,
                           ag_core.tail_fraction_text(self.state.tail_fraction))
        self.cb_tail.blockSignals(True)
        self.cb_tail.clear()
        for value in sorted(choices):
            self.cb_tail.addItem(choices[value], value)
        self.cb_tail.setCurrentIndex(self.cb_tail.findData(self.state.tail_fraction))
        self.cb_tail.blockSignals(False)

    def _on_tail_strictness(self, _index: int):
        self.state.set_tail_fraction(self.cb_tail.currentData())
        self._mark_tail()
        self._rebuild_grid()
        self.tail_changed.emit()

    def _mark_tail(self):
        """Say beside the tail strictness which gates keep their own value and
        whether the gates need calculating again."""
        try:
            own = self.state.own_tail_gates()
        except ValueError:          # the hierarchy has a cycle
            own = []
        parts = []
        if self.state.tail_changed_since_training():
            parts.append("Changed since training: calculate the gates again.")
        if own:
            parts.append(f"{len(own)} gate{'s keep their' if len(own) > 1 else ' keeps its'} own.")
        self.lbl_tail.setText(' '.join(parts))
        self.lbl_tail.setToolTip(
            "Gates with a tail fraction of their own: " + ", ".join(own)
            + ". Change it on the Hierarchy page (Tail fraction)." if own else "")

    # ------------------------------------------------------------------
    # Hierarchy status
    # ------------------------------------------------------------------

    def _gate_status(self, gate_name: str) -> str:
        """'trained', 'adjusted', 'failed' or 'untrained'."""
        entries = self.state.trained_boundaries.get(gate_name)
        if self.state.is_trained(gate_name):
            if any((e or {}).get('adjusted') for e in (entries or {}).values()):
                return 'adjusted'
            return 'trained'
        status = (self.state.training_summary.get('gate_status') or {}).get(gate_name) or {}
        return 'failed' if status.get('flag') in ('failed', 'skipped') else 'untrained'

    def _mark_tree(self):
        """Colour each population by the training status of its gate."""
        marks, counts = {}, {}
        for g in self.state.gate_definitions:
            status = self._gate_status(g['gate_name'])
            counts[status] = counts.get(status, 0) + 1
            for pop in (g.get('populations') or {}):
                marks[(g['gate_name'], pop)] = (self._STATUS_COLOURS[status], status)
        self.pop_tree.mark(marks)
        parts = [f"{counts[k]} {k}" for k in ('trained', 'adjusted', 'untrained', 'failed')
                 if counts.get(k)]
        self.lbl_tree_status.setText(", ".join(parts))

    def _filter_tree(self):
        text = self.tree_filter.text()
        if not text:
            self.pop_tree.set_filter(None)
            return
        hits = set()
        for g in self.state.gate_definitions:
            for pop, info in (g.get('populations') or {}).items():
                if text_matches(text, g['gate_name'], (info or {}).get('label', pop), pop):
                    hits.add((g['gate_name'], pop))
        self.pop_tree.set_filter(hits)

    # ------------------------------------------------------------------
    # Tile grid
    # ------------------------------------------------------------------

    def _rebuild_grid(self):
        """Refill the hierarchy tree and redraw the tiles of the gates in
        view from state.trained_boundaries."""
        while self.grid_layout.count():
            self.grid_layout.takeAt(0)
        for tile in self._tile_widgets.values():
            tile.setParent(None)
            tile.deleteLater()
        self._tile_widgets.clear()
        self.pop_tree.set_nodes(ag_review.population_tree(self.state.gate_definitions),
                                expand_depth=self._EXPAND_DEPTH)
        self._mark_tree()
        self._filter_tree()
        self._layout_tiles()

    def _schedule_layout(self):
        """Lay the tiles out once the tree has finished expanding or
        collapsing (Expand all sends one signal per node)."""
        if self._layout_pending:
            return
        self._layout_pending = True
        QTimer.singleShot(0, self._layout_tiles)

    def _shown_gates(self) -> list[dict]:
        """Gates drawn on populations open in the tree, in hierarchy order."""
        out = []
        for g in ag_core.ordered_gate_defs(self.state.gate_definitions):
            parent = (g.get('parent_gate') or '',
                      (g.get('parent_popul') or 'root') if g.get('parent_gate') else 'root')
            if self.pop_tree.is_open(parent):
                out.append(g)
        return out

    def _layout_tiles(self):
        """Show a tile for each gate in view, making tiles only when first
        needed; tiles of gates out of view are hidden and kept."""
        self._layout_pending = False
        while self.grid_layout.count():
            self.grid_layout.takeAt(0)
        shown = self._shown_gates()
        names = {g.get('gate_name', '') for g in shown}
        for name, tile in self._tile_widgets.items():
            if name not in names:
                tile.hide()
        cols = 4
        for i, g in enumerate(shown):
            name = g.get('gate_name', '')
            tile = self._tile_widgets.get(name)
            if tile is None:
                tile = self._make_tile(g)
                self._tile_widgets[name] = tile
            row, col = divmod(i, cols)
            self.grid_layout.addWidget(tile, row, col)
            tile.show()
        total = len(self.state.gate_definitions)
        if total and len(shown) < total:
            self.lbl_tiles.setText(f"Showing {len(shown)} of {total} gates. Expand populations "
                                   "in the hierarchy to show the gates drawn on them.")
        else:
            self.lbl_tiles.setText(f"Showing all {total} gates." if total else "")

    def _on_tree_selected(self, gate: str, pop: str):
        """Open the selected population and scroll to the first of its gates."""
        key = (gate or '', pop)
        if self.toolbox.currentIndex() != self._page_tiles:
            self.toolbox.setCurrentIndex(self._page_tiles)
        if not self.pop_tree.is_open(key):
            self.pop_tree.expand_population(gate, pop)
            self._layout_tiles()
        for g in self._shown_gates():
            parent = (g.get('parent_gate') or '',
                      (g.get('parent_popul') or 'root') if g.get('parent_gate') else 'root')
            if parent == key and g.get('gate_name') in self._tile_widgets:
                self.grid_scroll.ensureWidgetVisible(self._tile_widgets[g['gate_name']])
                break

    def _make_tile(self, gate_def: dict) -> QWidget:
        """Create one plot tile for a gate."""
        import honeychrome.settings as hc_settings
        import colorcet as cc
        from PySide6.QtCore import QRectF

        gate_name = gate_def.get('gate_name', '')
        eff = ag_core.effective_gate_def(
            gate_def, ag_core.gates_by_name(self.state.gate_definitions))
        gt = eff.get('gate_type', '')
        tb = self.state.trained_boundaries.get(gate_name, {})
        shapes = ag_core.is_shape_boundary(tb)
        ch_x, ch_y = _boundary_axes(eff, tb)

        pnn = list(
            self.controller.experiment.settings.get('unmixed', {})
            .get('event_channels_pnn') or []
        )
        spectral_model = self.controller.experiment.process.get('spectral_model') or []
        pnn_labels = build_display_label_map(pnn, spectral_model)
        x_label = pnn_labels.get(ch_x, ch_x)
        y_label = pnn_labels.get(ch_y, ch_y) if ch_y else 'Count'
        transforms = self.tf.objects
        tr_x = transforms.get(ch_x)
        tr_y = transforms.get(ch_y) if ch_y else None
        line_colour = ag_core.algorithm_colour(gate_def.get('algorithm'))

        # Tile size from settings
        tile_size = hc_settings.cytometry_plot_width_target_retrieved

        container = QWidget()
        container.setFixedSize(tile_size + 20, tile_size + 40)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        # Title label
        status = "Trained" if tb else "Untrained"
        noted = (self.state.training_summary.get('gate_status') or {}).get(gate_name) or {}
        mark = " ⚠" if tb and noted.get('flag') else ""
        lbl = QLabel(f"<b>{gate_name}</b>{mark} <small>[{status}]</small>")
        note = str(noted.get('message') or '')
        for ch in sorted(ag_core.gate_channels(eff), key=len, reverse=True):
            note = note.replace(ch, pnn_labels.get(ch, ch))
        summary = self.state.training_summary
        tail = ag_core.gate_tail_text(
            eff, summary.get('tail_fraction') if tb else self.state.tail_fraction, tb,
            noted.get('tail_axes') if tb else None)
        if tail:
            tail = f"Tail fraction {tail}" + (' (x / y)' if eff.get('gate_type') == '2dsep' else '')
        lbl.setToolTip('\n'.join(t for t in (tail, note) if t))
        lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(lbl)

        # Honeychrome plot widget
        gw = TransparentGraphicsLayoutWidget()
        gw.setFixedSize(tile_size, tile_size)
        gl = gw.ci.layout
        gl.setHorizontalSpacing(0)
        gl.setVerticalSpacing(0)

        vb = NoPanViewBox()
        vb.setMouseEnabled(x=False, y=False)
        vb.raiseContextMenu = lambda ev: None
        gw.addItem(vb,     row=1, col=2)

        axis_x = ZoomAxis('bottom', vb)
        axis_y = ZoomAxis('left',   vb)
        gw.addItem(axis_y, row=1, col=1)
        gw.addItem(axis_x, row=2, col=2)
        axis_x.linkToView(vb)
        axis_y.linkToView(vb)
        axis_x.setLabel(x_label)
        axis_y.setLabel(y_label)

        # Colourmap
        try:
            colors = cc.palette[hc_settings.colourmap_name_retrieved]
        except Exception:
            colors = cc.palette['rainbow4']
        cmap = pg.ColorMap(
            pos=0.9 * np.linspace(0, 1, len(colors)) ** 2
                + 0.1 * np.linspace(0, 1, len(colors)),
            color=colors,
        )
        rgba_lut = cmap.getLookupTable(alpha=True)
        rgba_lut[0, 3] = 0

        img = pg.ImageItem()
        img.setLookupTable(rgba_lut)
        vb.addItem(img)

        hist_curve = pg.PlotDataItem(
            stepMode='center', fillLevel=0,
            brush=(100, 100, 250, 150),
        )
        vb.addItem(hist_curve)

        layout.addWidget(gw, stretch=1)

        # --- Histogram / heatmap background from pooled raw event data ---
        raw_data = self._last_event_data
        if raw_data is not None and tr_x is not None and ch_x in pnn:
            ix = pnn.index(ch_x)
            stored_mask = self._last_gate_masks.get(gate_name)
            if stored_mask is not None and len(stored_mask) == len(raw_data):
                mask = stored_mask
            else:
                mask = np.ones(len(raw_data), dtype=bool)
            if tr_y is not None and ch_y in pnn:
                iy = pnn.index(ch_y)
                heatmap = calc_hist2d(
                    raw_data, mask, ix, iy, tr_x, tr_y,
                    density_cutoff=hc_settings.density_cutoff_retrieved,
                )
                img.setImage(heatmap)
                img.setRect(QRectF(
                    tr_x.limits[0], tr_y.limits[0],
                    tr_x.limits[1] - tr_x.limits[0],
                    tr_y.limits[1] - tr_y.limits[0],
                ))
                # Axes — ticks BEFORE range
                if tr_x.ticks:
                    axis_x.setTicks(tr_x.ticks())
                axis_x.zoomZero  = tr_x.zero
                axis_x.fullRange = (0, 1.1)
                axis_x.limits    = tuple(tr_x.limits)
                vb.setXRange(tr_x.limits[0], tr_x.limits[1], padding=0)

                if tr_y.ticks:
                    axis_y.setTicks(tr_y.ticks())
                axis_y.zoomZero  = tr_y.zero
                axis_y.fullRange = (0, 1.1)
                axis_y.limits    = tuple(tr_y.limits)
                vb.setYRange(tr_y.limits[0], tr_y.limits[1], padding=0)
            else:
                count = calc_hist1d(raw_data, mask, ix, tr_x)
                hist_curve.setData(tr_x.step_scale, count)
                if tr_x.ticks:
                    axis_x.setTicks(tr_x.ticks())
                axis_x.zoomZero  = tr_x.zero
                axis_x.fullRange = (0, 1.1)
                axis_x.limits    = tuple(tr_x.limits)
                vb.setXRange(tr_x.limits[0], tr_x.limits[1], padding=0)
                vb.enableAutoRange(axis=vb.YAxis, enable=True)

        # --- Gate boundary overlay (green) + percentage labels ---
        if tb:
            if gt == '1dsep' and not shapes:
                sep_y = ag_core.separation_axis(eff) == 'y'
                entry = next(iter(tb.values()))
                tx = entry.get('threshold_x') or 0.0
                view_tr = tr_x if sep_y else tr_y
                sloped = ag_core.sloped_line_points(
                    eff, entry, view_tr.limits if view_tr is not None else None)
                if sloped is not None:
                    line = pg.PlotDataItem(*sloped, pen=pg.mkPen(color=line_colour, width=1.5))
                else:
                    line = pg.InfiniteLine(
                        pos=float(tx), angle=0 if sep_y else 90,
                        pen=pg.mkPen(color=line_colour, width=1.5)
                    )
                vb.addItem(line)
                for pop_name, pop_data in tb.items():
                    frac = pop_data.get('fraction')
                    if frac is not None:
                        bd = pop_data.get('boundary', [])
                        along = [p[0] for p in bd]
                        at = float(np.mean(along)) if along else float(tx)
                        lim = view_tr.limits if view_tr is not None else (
                            tr_x.limits if tr_x is not None else [0, 1])
                        across = (lim[0] + lim[1]) * 0.5
                        pop_label = pop_data.get('label', pop_name)
                        pct_txt = pg.TextItem(
                            f"{pop_label}\n{frac * 100:.1f}%",
                            color=line_colour, anchor=(0.5, 0.5),
                        )
                        if sep_y:
                            pct_txt.setPos(across, at)
                        else:
                            pct_txt.setPos(at, across)
                        vb.addItem(pct_txt)
            else:
                drawn, beside = ag_outlines.drawn_boundary(tb)
                _draw_outlines(vb, beside, line_colour)
                for pop_name, pop_data in drawn.items():
                    boundary = pop_data.get('boundary')
                    if not boundary:
                        continue
                    coords = np.asarray(boundary)
                    if coords.ndim != 2 or coords.shape[1] != 2:
                        continue
                    xs_b = coords[:, 0].tolist()
                    ys_b = coords[:, 1].tolist()
                    if xs_b[0] != xs_b[-1] or ys_b[0] != ys_b[-1]:
                        xs_b.append(xs_b[0])
                        ys_b.append(ys_b[0])
                    line_item = pg.PlotDataItem(
                        xs_b, ys_b,
                        pen=pg.mkPen(color=line_colour, width=1.5)
                    )
                    vb.addItem(line_item)
                    frac = pop_data.get('fraction')
                    if frac is not None:
                        cx = float(np.mean(xs_b))
                        cy = float(np.mean(ys_b))
                        pop_label = pop_data.get('label', pop_name)
                        pct_txt = pg.TextItem(
                            f"{pop_label}\n{frac * 100:.1f}%",
                            color=line_colour, anchor=(0.5, 0.5),
                        )
                        pct_txt.setPos(cx, cy)
                        vb.addItem(pct_txt)

        # Click → GateDetailWidget
        def _open_detail(_checked=False, _gd=eff, _gn=gate_name):
            dlg = GateDetailWidget(
                _gd, self.state, pnn,
                self._last_event_data, parent=self,
                parent_mask=self._last_gate_masks.get(_gn),
            )
            if dlg.exec() == QDialog.Accepted:
                self._refresh_display_counts()
                self.boundaries_changed.emit()
            self._rebuild_grid()

        btn_detail = QPushButton("⤢ Pop Out")
        btn_detail.setFixedHeight(22)
        btn_detail.setToolTip("Open this gate in its own window to adjust its boundary.")
        btn_detail.clicked.connect(_open_detail)
        layout.addWidget(btn_detail)

        return container

    def _refresh_display_counts(self):
        """Re-apply the current boundaries to the display events, updating
        each gate's parent masks and population fractions (after a manual
        adjustment, children of the adjusted gate change too)."""
        if self._last_event_data is None or not self.state.trained_boundaries:
            return
        channels = _experiment_channels(self.controller)
        transforms = self.tf.objects
        data = ag_core.transform_columns(self._last_event_data, channels, transforms)
        index = {ch: i for i, ch in enumerate(channels)}
        result = ag_core.run_gating(self.state.gate_definitions, data, index,
                                    reference=self.state.trained_boundaries,
                                    default_mode=ag_core.MODE_FIXED,
                                    axis_limits=_axis_limits(transforms), transforms=transforms,
                                    tissue=self._last_event_tissue,
                                    tail_fraction=self.state.tail_fraction)
        for gate_name, entries in result.boundaries.items():
            stored = self.state.trained_boundaries.get(gate_name, {})
            for pop, entry in entries.items():
                if pop in stored:
                    stored[pop]['fraction'] = entry.get('fraction')
        self._last_gate_masks = dict(result.parent_masks)

    # ------------------------------------------------------------------
    # Run / abort handlers
    # ------------------------------------------------------------------

    def _fingerprint(self, selected: list[str], with_gates: bool = True) -> str:
        """What a training run's result depends on: samples, events per
        sample, seed, the transforms and, with *with_gates*, the gate
        definitions."""
        payload = {'samples': list(selected), 'events': int(self.state.events_per_sample),
                   'seed': TRAINING_SEED,
                   'transforms': {ch: {k: v for k, v in p.items() if k != 'limits'}
                                  for ch, p in self.tf.params().items()}}
        if self.state.backgating:
            payload['backgating'] = True
        if with_gates:
            payload['gates'] = self.state.gate_definitions
            if self.state.tail_fraction != ag_core.DEFAULT_TAIL_FRACTION:
                payload['tail_fraction'] = self.state.tail_fraction
        return hashlib.sha256(json.dumps(ag_core.to_jsonable(payload), sort_keys=True,
                                         default=str).encode('utf-8')).hexdigest()

    def _ask_resume(self, n_done: int, compatible: bool) -> str | None:
        """'resume', 'overwrite' or None for a paused training run."""
        box = QMessageBox(self)
        box.setWindowTitle("Paused training")
        total = self.state.n_gates()
        if compatible:
            box.setText(f"Training was paused with {n_done} of {total} gate(s) trained.\n\n"
                        "Resume keeps them and trains the remaining gates; Overwrite trains "
                        "every gate again.")
            resume = box.addButton("Resume", QMessageBox.AcceptRole)
        else:
            box.setText(f"Training was paused with {n_done} of {total} gate(s) trained, but the "
                        "training samples, events per sample, tail strictness, gates or transforms "
                        "have changed since, so it cannot be resumed.\n\nOverwrite trains every gate again.")
            resume = None
        overwrite = box.addButton("Overwrite", QMessageBox.DestructiveRole)
        box.addButton(QMessageBox.Cancel)
        box.exec()
        clicked = box.clickedButton()
        if resume is not None and clicked is resume:
            return 'resume'
        if clicked is overwrite:
            return 'overwrite'
        return None

    def _ask_which_gates(self, selected: list[str]) -> dict | None:
        """With gates trained already and no paused run: the trained gates
        to keep ({gate: boundary}; empty trains every gate), or None when
        cancelled. Gates are kept only when the training samples, events
        per sample and transforms are those of the run that trained them."""
        st = self.state
        total = st.n_gates()
        stale = st.stale_gates()
        keep = [g['gate_name'] for g in st.gate_definitions if g['gate_name'] not in set(stale)]
        if not keep:
            return {}
        same_run = (st.training_summary.get('run_fingerprint')
                    == self._fingerprint(selected, with_gates=False))
        box = QMessageBox(self)
        box.setWindowTitle("Calculate Gates")
        partial = None
        if not same_run:
            box.setText(f"{len(keep)} of {total} gate(s) are trained and unchanged, but the "
                        "training samples, events per sample or transforms have changed since "
                        "they were trained, so every gate will be trained again.")
            retrain = box.addButton("Retrain all", QMessageBox.AcceptRole)
        elif not stale:
            box.setText(f"All {total} gate(s) are trained and unchanged since.\n\nRetrain all "
                        "calculates every gate again, replacing any boundaries adjusted by hand.")
            retrain = box.addButton("Retrain all", QMessageBox.DestructiveRole)
        else:
            n_new = sum(1 for n in stale if not st.is_trained(n))
            box.setText(f"{len(stale)} of {total} gate(s) need training: {n_new} not trained, "
                        f"{len(stale) - n_new} changed since training or depending on a gate "
                        f"that needs training.\n\nTrain {len(stale)} gate(s) keeps the other "
                        f"{len(keep)} as they are, including boundaries adjusted by hand. "
                        "Retrain all calculates every gate again.")
            partial = box.addButton(f"Train {len(stale)} gate(s)", QMessageBox.AcceptRole)
            retrain = box.addButton("Retrain all", QMessageBox.DestructiveRole)
        box.addButton(QMessageBox.Cancel)
        box.exec()
        clicked = box.clickedButton()
        if partial is not None and clicked is partial:
            return {n: deepcopy(st.trained_boundaries[n]) for n in keep}
        if clicked is retrain:
            return {}
        return None

    def is_running(self) -> bool:
        return self._worker is not None

    def _on_run_clicked(self):
        blocked = self._blocked_reason()
        if blocked:
            QMessageBox.information(self, "Cannot train now", blocked)
            return
        selected = self.picker.get_ordered_list()
        if not selected:
            QMessageBox.information(self, "No samples", "Select at least one training sample.")
            return
        if not self.state.gate_definitions:
            QMessageBox.information(self, "No gates",
                                    "Import or add gates on the Import/Setup tab first.")
            return
        token = acquire_job(self.controller, 'Automated Gating: training')
        if token is None:
            self.lbl_status.setText(self.controller.job_gate.busy_text())
            return
        try:
            ag_core.ordered_gate_defs(self.state.gate_definitions)
            snap = snapshot_unmix_state(self.controller, selected)
        except Exception as exc:
            token.release()
            QMessageBox.warning(self, "Cannot train", str(exc))
            return
        fingerprint = self._fingerprint(selected)
        done = {}
        progress = self.state.training_progress
        if progress:
            names = [n for n in progress.get('done') or [] if self.state.is_trained(n)]
            choice = self._ask_resume(len(names), progress.get('fingerprint') == fingerprint)
            if choice is None:
                token.release()
                return
            if choice == 'resume':
                done = {n: deepcopy(self.state.trained_boundaries[n]) for n in names}
        elif self.state.trained_boundaries:
            done = self._ask_which_gates(selected)
            if done is None:
                token.release()
                return
        self.state.training_samples = list(selected)
        self._run_fingerprint = fingerprint
        self._run_inputs_fingerprint = self._fingerprint(selected, with_gates=False)
        self._run_gate_fingerprints = self.state.gate_fingerprints()
        self._run_backgated = bool(self.state.backgating)
        self._run_tail_fraction = self.state.tail_fraction
        self._previous_boundaries = dict(self.state.trained_boundaries)

        import honeychrome.settings as hc_settings
        display_cap = int(getattr(hc_settings, 'max_display_events', 500_000) or 500_000)

        self.btn_run.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_abort.setEnabled(True)
        self.lbl_status.setText("Resuming …" if progress and done else "Running …")

        self._worker = _TrainingWorker(
            self.controller.experiment_dir, selected, snap,
            deepcopy(self.state.gate_definitions),
            _experiment_channels(self.controller),
            deepcopy(self.tf.objects),
            events_per_sample=self.state.events_per_sample,
            display_cap=display_cap, seed=TRAINING_SEED, done=done,
            backgating=self.state.backgating, stability=self.state.check_stability,
            tail_fraction=self.state.tail_fraction,
            auto_transform=self.state.auto_transform and not done,
            viability=_viability_channels(self.controller), parent=self,
        )
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished.connect(lambda *_: token.release())
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()

    def _on_pause_clicked(self):
        if self._worker is not None:
            self._worker.pause()
            self.btn_pause.setEnabled(False)
            self.lbl_status.setText("Pausing …")

    def _on_abort_clicked(self):
        if self._worker is not None:
            self._worker.abort()
            self.btn_pause.setEnabled(False)
            self.btn_abort.setEnabled(False)
            self.lbl_status.setText("Aborting …")

    def _on_worker_progress(self, msg: str):
        self.lbl_status.setText(msg)
        ts = datetime.now().strftime('%H:%M:%S')
        self.bus.statusMessage.emit(f"[Automated Gating {ts}] {msg}")

    def _take_widths(self, payload: dict):
        """Keep the axis transforms that the run set from its events."""
        self.state.auto_transform = False
        widths = payload.get('widths')
        if not widths:
            return
        _take_transforms(widths, self.tf.objects, self.state.gate_definitions, {})
        self.state.transforms_custom = True
        samples = self.state.training_samples
        self._run_fingerprint = self._fingerprint(samples)
        self._run_inputs_fingerprint = self._fingerprint(samples, with_gates=False)
        self._run_gate_fingerprints = self.state.gate_fingerprints()
        self.transforms_changed.emit()

    @staticmethod
    def _widths_text(payload: dict) -> str:
        """Which axes were auto-transformed, in short."""
        widths, skipped = payload.get('widths') or {}, payload.get('widths_skipped') or []
        population, share = payload.get('widths_from') or (None, 1.0)
        source = f"{population} ({share:.0%} of these events)" if population else \
            "all of these events, because they could not be gated on scatter and viability first"
        text = f"\n\nAuto-transform set {len(widths)} axes from {source} (Transforms page)." \
            if widths else ''
        if skipped:
            text += ("\n\nPlease check these axes on the Transforms page. They have too few cells "
                     "below zero for Auto-transform: " + ', '.join(skipped[:6])
                     + (f" and {len(skipped) - 6} more" if len(skipped) > 6 else '') + '.')
        return text

    def _take_shifts(self, gate_defs: list[dict]):
        """Keep the threshold shifts found by backgating in the model's gates."""
        trained = ag_core.gates_by_name(gate_defs)
        for g in self.state.gate_definitions:
            found = (trained.get(g['gate_name']) or {}).get('gate_param')
            if found is None:
                continue
            gp = g.setdefault('gate_param', {})
            for key in ('threshold_shift_x', 'threshold_shift_y', 'threshold_shift_ratio'):
                if key in found:
                    gp[key] = found[key]
                else:
                    gp.pop(key, None)

    @staticmethod
    def _checks_text(payload: dict) -> str:
        """What backgating moved and which gates are worth a look, in short."""
        def names(gates):
            return ', '.join(gates[:6]) + (f" and {len(gates) - 6} more" if len(gates) > 6 else '')

        lines = []
        moved = list(dict.fromkeys(m['gate'] for m in payload.get('moves') or []))
        if moved:
            lines.append(f"Moved by backgating, as they cut into a population below: {names(moved)}.")
        if payload.get('unstable'):
            lines.append("Changes with the training samples used: " + names(payload['unstable']) + ".")
        one_sided = [n for n in payload.get('one_sided') or [] if n not in (payload.get('unstable') or [])]
        if one_sided:
            lines.append("Nearly all cells on one side of the threshold: " + names(one_sided) + ".")
        if payload.get('untested'):
            lines.append(payload['untested'])
        if not lines:
            return ''
        return "\n\n" + "\n".join(lines) + "\n\nHover over a ⚠ on the gate boundaries for details."

    def _on_worker_finished(self, success: bool, error: str, payload: object):
        self.btn_run.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_abort.setEnabled(False)
        self._worker = None
        if not success:
            text = ("Stopped before any gate was trained; the boundaries from before are kept."
                    if error == "Cancelled." else f"Error: {error}")
            self.lbl_status.setText(text)
            ts = datetime.now().strftime('%H:%M:%S')
            self.bus.statusMessage.emit(f"[Automated Gating {ts}] Training: {text}")
            return

        stopped = bool(payload.get('stopped'))
        self._take_widths(payload)
        if self._run_backgated:
            self._take_shifts(payload['gate_defs'])
            self._run_gate_fingerprints = GatingModelState(
                gate_definitions=payload['gate_defs'],
                tail_fraction=self._run_tail_fraction).gate_fingerprints()
            if stopped:
                self._run_fingerprint = self._fingerprint(self.state.training_samples)
        # Gates kept from an earlier run keep the record of what they depend on.
        before = self.state.training_summary.get('gate_status') or {}
        for name, status in payload['status'].items():
            if 'tail_axes' not in status and 'tail_axes' in (before.get(name) or {}):
                status['tail_axes'] = before[name]['tail_axes']
        self.state.trained_boundaries = payload['boundaries']
        self.state.training_summary = {
            'tail_fraction': self._run_tail_fraction,
            'training_sample_names': list(payload['per_sample'].keys()),
            'n_events_per_sample': {k: v['n_events_used'] for k, v in payload['per_sample'].items()},
            'events_cap_per_sample': int(self.state.events_per_sample),
            'seed': TRAINING_SEED,
            'n_events_pooled': payload['n_pooled'],
            'per_sample': payload['per_sample'],
            'gate_status': payload['status'],
            'complete': not stopped,
            'run_fingerprint': self._run_inputs_fingerprint,
            'gate_fingerprints': {n: f for n, f in self._run_gate_fingerprints.items()
                                  if n in payload['boundaries']},
        }
        self.state.training_progress = ({'fingerprint': self._run_fingerprint,
                                         'done': list(payload.get('done') or [])}
                                        if stopped else {})
        self._last_event_data = payload['display_events']
        self._last_event_tissue = payload.get('display_tissue')
        self._last_gate_masks = payload['display_parent_masks']
        self._mark_tail()
        self._rebuild_grid()
        self.toolbox.setCurrentIndex(self._page_tiles)

        n_trained = len(payload['boundaries'])
        self.trained.emit()
        if stopped:
            left = self.state.n_gates() - n_trained
            self.lbl_status.setText(f"Paused — {n_trained} gate(s) trained, {left} to go. "
                                    "Calculate Gates to resume or overwrite.")
            return
        problems = [
            f"{name}: {st.get('message') or st.get('flag')}"
            for name, st in payload['status'].items()
            if st.get('flag') and name not in payload['boundaries']
        ]
        self.lbl_status.setText(f"Done — {n_trained} gate(s) trained.")
        text = (f"{n_trained} gate(s) trained on {payload['n_pooled']:,} events from "
                f"{len(payload['per_sample'])} sample(s).")
        if problems:
            text += "\n\nNot trained:\n" + "\n".join(problems[:15])
        text += self._widths_text(payload) + self._checks_text(payload)
        QMessageBox.information(self, "Training Complete", text)


class _ReviewWorker(QThread):
    """Load and unmix the review samples for the Hierarchy tab, each capped
    at the same number of events, pool them and, given *channels* and
    *transforms* ({channel: Transform}), transform them for display."""

    finished = Signal(bool, str, object)   # ok, message, (unmixed, transformed or None,
                                           # tissue and sample of each event)

    def __init__(self, experiment_dir, sample_keys, snapshot, max_events, channels=None,
                 transforms=None, parent=None):
        super().__init__(parent)
        self._experiment_dir = experiment_dir
        self._keys = list(sample_keys)
        self._snap = snapshot
        self._max_events = max_events
        self._channels = channels
        self._transforms = transforms

    def run(self):
        try:
            chunks = []
            for key in self._keys:
                out = load_unmixed(self._experiment_dir, key, self._snap,
                                   max_events=self._max_events, seed=TRAINING_SEED, use_cache=True)
                chunks.append(np.asarray(out['unmixed'], dtype=np.float32))
            raw = np.concatenate(chunks, axis=0)
            data_t = None
            if self._channels is not None and self._transforms is not None:
                data_t = ag_core.transform_columns(raw, self._channels, self._transforms)
            tissue = tissue_of_events(self._keys, [len(c) for c in chunks])
            sample = np.repeat(np.arange(len(chunks)), [len(c) for c in chunks])
            self.finished.emit(True, '', (raw, data_t, tissue, sample))
        except Exception as exc:
            log.exception("review sample load failed")
            self.finished.emit(False, str(exc), None)


_REVIEW_COLOURS = [(30, 160, 50), (210, 100, 20), (40, 100, 210), (170, 50, 170), (0, 150, 150)]
_REVIEW_ALERT = (200, 30, 30)
_TITLE_NAMES_CHARS = 70


def _pop_key_text(gate, pop) -> str:
    """A population as combo-box data (PySide6 returns stored tuples as lists)."""
    return f"{gate or ''}\x1f{pop}"


def _pop_key_tuple(text):
    if text is None:
        return None, 'root'
    gate, _, pop = str(text).partition('\x1f')
    return (gate or None), (pop or 'root')


class _ReviewPlot(QWidget):
    """One biplot (or histogram) of a parent population with the daughter
    gates that use its parameters drawn on it.

    ``gateEdited(gate_name, entries)`` is emitted after a threshold line,
    range limit or polygon is moved in edit mode. Right-clicking a gated
    population offers to open it (``populationRequested(gate, pop)``);
    ``can_open(gate, pop)``, when set, says whether it has gates below.
    """

    gateEdited = Signal(str, object)
    populationRequested = Signal(str, str)
    # (channel, transform parameters before the drag, or None when only the range moved)
    axisZoomed = Signal(str, object)

    def __init__(self, channels, gates, controller, tile_size, parent=None, caption: str = '',
                 transforms: dict | None = None):
        super().__init__(parent)
        self.channels = tuple(channels)
        self.gates = list(gates)
        self.controller = controller
        self.caption = caption
        self._overlay: list = []
        self._lines: dict = {}
        self._rois: dict = {}
        self._shown: list = []
        self.can_open = None
        self._transforms = transforms if transforms is not None else (
            controller.unmixed_transformations or {})
        self._pnn = _experiment_channels(controller)
        labels = build_display_label_map(
            self._pnn, controller.experiment.process.get('spectral_model') or [])
        self._labels = [labels.get(c, c) for c in self.channels]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        self.lbl_title = QLabel()
        self.lbl_title.setAlignment(Qt.AlignCenter)
        # Two lines, always: plots side by side stay level.
        self.lbl_title.setFixedHeight(2 * self.lbl_title.fontMetrics().lineSpacing() + 6)
        layout.addWidget(self.lbl_title)

        self.gw = TransparentGraphicsLayoutWidget()
        self.gw.setFixedSize(tile_size, tile_size)
        gl = self.gw.ci.layout
        gl.setHorizontalSpacing(0)
        gl.setVerticalSpacing(0)
        self.vb = NoPanViewBox()
        self.vb.setMouseEnabled(x=False, y=False)
        self.vb.raiseContextMenu = self._context_menu
        self.gw.addItem(self.vb, row=1, col=2)
        self.axis_x = ZoomAxis('bottom', self.vb)
        self.axis_y = ZoomAxis('left', self.vb)
        self.gw.addItem(self.axis_y, row=1, col=1)
        self.gw.addItem(self.axis_x, row=2, col=2)
        self.axis_x.linkToView(self.vb)
        self.axis_y.linkToView(self.vb)
        self.axis_x.zoom_timer.timeout.connect(lambda: self._on_zoom('x'))
        self.axis_y.zoom_timer.timeout.connect(lambda: self._on_zoom('y'))
        self.axis_x.setLabel(self._labels[0] if self._labels else '')
        self.axis_y.setLabel(self._labels[1] if len(self._labels) > 1 else 'Count')
        self.img = pg.ImageItem()
        self.vb.addItem(self.img)
        self.hist = pg.PlotDataItem(stepMode='center', fillLevel=0, brush=(100, 100, 250, 150))
        self.vb.addItem(self.hist)
        layout.addWidget(self.gw, alignment=Qt.AlignCenter)

    def _tr(self, i):
        return self._transforms.get(self.channels[i]) if i < len(self.channels) else None

    def _on_zoom(self, axis_name: str):
        """Apply an axis drag to that channel's transform and announce it."""
        i = 0 if axis_name == 'x' else 1
        axis = self.axis_x if axis_name == 'x' else self.axis_y
        tr = self._tr(i)
        if tr is None:
            axis._pending_delta = 0
            return
        before = ag_core.transform_params(tr)
        changed = zoom_axis_transform(axis, self.vb, axis_name, tr)
        if changed is not None:
            self.axisZoomed.emit(self.channels[i], before if changed else None)

    def set_events(self, raw, mask):
        """Draw the density of the parent population (rows of *raw* in *mask*)."""
        import honeychrome.settings as hc_settings
        import colorcet as cc
        from PySide6.QtCore import QRectF

        self.img.clear()
        self.hist.setData([], [])
        tr_x, tr_y = self._tr(0), self._tr(1)
        if raw is None or tr_x is None or self.channels[0] not in self._pnn:
            return
        ix = self._pnn.index(self.channels[0])
        if len(self.channels) > 1 and tr_y is not None and self.channels[1] in self._pnn:
            try:
                colors = cc.palette[hc_settings.colourmap_name_retrieved]
            except Exception:
                colors = cc.palette['rainbow4']
            cmap = pg.ColorMap(pos=0.9 * np.linspace(0, 1, len(colors)) ** 2
                               + 0.1 * np.linspace(0, 1, len(colors)), color=colors)
            lut = cmap.getLookupTable(alpha=True)
            lut[0, 3] = 0
            self.img.setLookupTable(lut)
            iy = self._pnn.index(self.channels[1])
            self.img.setImage(calc_hist2d(raw, mask, ix, iy, tr_x, tr_y,
                                          density_cutoff=hc_settings.density_cutoff_retrieved))
            self.img.setRect(QRectF(tr_x.limits[0], tr_y.limits[0],
                                    tr_x.limits[1] - tr_x.limits[0],
                                    tr_y.limits[1] - tr_y.limits[0]))
            self._set_axis(self.axis_x, tr_x, x=True)
            self._set_axis(self.axis_y, tr_y, x=False)
        else:
            self.hist.setData(tr_x.step_scale, calc_hist1d(raw, mask, ix, tr_x))
            self._set_axis(self.axis_x, tr_x, x=True)
            self.vb.enableAutoRange(axis=self.vb.YAxis, enable=True)

    def _set_axis(self, axis, tr, x: bool):
        if tr.ticks:
            axis.setTicks(tr.ticks())
        axis.zoomZero = tr.zero
        axis.fullRange = (0, 1.1)
        axis.limits = tuple(tr.limits)
        (self.vb.setXRange if x else self.vb.setYRange)(tr.limits[0], tr.limits[1], padding=0)

    # -- overlays -----------------------------------------------------------

    def clear_overlays(self):
        for item in self._overlay:
            try:
                self.vb.removeItem(item)
            except Exception:
                pass
        self._overlay, self._lines, self._rois, self._shown = [], {}, {}, []

    def _add(self, item):
        self.vb.addItem(item)
        self._overlay.append(item)
        return item

    def draw_overlays(self, boundaries: dict, texts: dict, editable: set,
                      colours: dict | None = None):
        """Draw every daughter gate.

        boundaries : {gate: {pop: entry}} to draw.
        texts      : {(gate, pop): (text, alert)} label for each population.
        editable   : names of the gates whose boundaries can be moved.
        colours    : optional {gate: RGB, or {'x': RGB, 'y': RGB} for a
                     threshold gate's two lines}; default one colour per
                     gate in turn.
        """
        self.clear_overlays()
        names = ", ".join(g['gate_name'] for g in self.gates)
        short = names if len(names) <= _TITLE_NAMES_CHARS else names[:_TITLE_NAMES_CHARS - 1] + '…'
        axes = ' vs '.join(self._labels[:2]) or 'No channel'
        head = f"{self.caption} — {axes}" if self.caption else axes
        self.lbl_title.setText(f"<b>{head}</b><br><small>{short}</small>")
        self.lbl_title.setToolTip(names)
        for k, gate in enumerate(self.gates):
            colour = (colours or {}).get(gate['gate_name']) or _REVIEW_COLOURS[k % len(_REVIEW_COLOURS)]
            entries = boundaries.get(gate['gate_name']) or {}
            if not entries:
                continue
            movable = gate['gate_name'] in editable
            gtype = gate.get('gate_type')
            if gtype in ag_core.THRESHOLD_TYPES and not ag_core.is_shape_boundary(entries):
                entries = ag_core.display_entries(gate, entries)
                self._draw_thresholds(gate, entries, colour, movable)
                for item in _outline_items(ag_outlines.all_outlines(entries),
                                           colour.get('x') if isinstance(colour, dict) else colour):
                    self._add(item)
            else:
                for pop, entry in entries.items():
                    if entry.get('range') is not None and len(self.channels) == 1:
                        self._draw_range(gate, pop, entry, colour, movable)
                    else:
                        self._draw_polygon(gate, pop, entry, colour, movable)
            self._shown.append((gate, entries))
            for pop, entry in entries.items():
                text = texts.get((gate['gate_name'], pop))
                if text is None:
                    continue
                pos = self._label_position(entry)
                if pos is None:
                    continue
                text_colour = colour.get('x') if isinstance(colour, dict) else colour
                label = pg.TextItem(text[0], color=_REVIEW_ALERT if text[1] else text_colour,
                                    anchor=(0.5, 0.5))
                label.setPos(*pos)
                self._add(label)

    def populations_at(self, x: float, y: float) -> list[tuple[str, str]]:
        """(gate, population) of every drawn population containing the plot
        point (x, y); on a histogram only x counts."""
        from matplotlib.path import Path as MplPath
        hits = []
        for gate, entries in self._shown:
            for pop, entry in entries.items():
                rng = entry.get('range')
                coords = np.asarray(entry.get('boundary') or [], dtype=float)
                if len(self.channels) == 1:
                    tx = entry.get('threshold_x')
                    if tx is not None and entry.get('region') in (ag_core.REGION_ABOVE,
                                                                  ag_core.REGION_BELOW):
                        inside = (x >= float(tx)) == (entry['region'] == ag_core.REGION_ABOVE)
                    elif rng is not None:
                        inside = float(rng[0]) <= x <= float(rng[1])
                    elif coords.ndim == 2 and len(coords):
                        inside = float(coords[:, 0].min()) <= x <= float(coords[:, 0].max())
                    else:
                        inside = False
                elif coords.ndim == 2 and coords.shape[0] >= 3:
                    inside = (bool(MplPath(coords).contains_point((x, y)))
                              != (entry.get('region') == ag_core.REGION_OUTSIDE))
                else:
                    inside = False
                if inside:
                    hits.append((gate['gate_name'], pop))
        return hits

    def _context_menu(self, ev):
        """Right-click on a gated population: offer to open it."""
        try:
            point = self.vb.mapSceneToView(ev.scenePos())
            hits = self.populations_at(float(point.x()), float(point.y()))
        except Exception:
            log.exception("population lookup failed")
            return
        if not hits:
            return
        menu = QMenu(self)
        for gate_name, pop in hits:
            if self.can_open is not None and not self.can_open(gate_name, pop):
                action = menu.addAction(f"'{pop}' has no gates below it")
                action.setEnabled(False)
                continue
            # Opening a population rebuilds the page, deleting this plot, so it
            # waits until the click that raised the menu has been handled.
            menu.addAction(f"Open '{pop}'",
                           lambda g=gate_name, p=pop: QTimer.singleShot(
                               0, self, lambda: self.populationRequested.emit(g, p)))
        menu.exec(ev.screenPos().toPoint())

    def _label_position(self, entry):
        coords = np.asarray(entry.get('boundary') or [], dtype=float)
        if coords.ndim != 2 or coords.shape[0] < 2:
            return None
        if entry.get('region') == ag_core.REGION_OUTSIDE:
            (x_lo, x_hi), (y_lo, y_hi) = self.vb.viewRange()
            return float(x_lo + 0.85 * (x_hi - x_lo)), float(y_lo + 0.92 * (y_hi - y_lo))
        if entry.get('curve_x') or entry.get('curve_y'):
            # A slope runs on past the plot: the middle of the part in view.
            seen = [np.clip(coords[:, k], *view) for k, view in enumerate(self.vb.viewRange())]
            return tuple(float((v.min() + v.max()) / 2) for v in seen)
        x = float(np.mean(coords[:, 0]))
        if len(self.channels) == 1:
            return x, self._y_top()
        return x, float(np.mean(coords[:, 1]))

    def _y_top(self) -> float:
        yr = self.vb.viewRange()[1]
        return float(yr[0] + 0.9 * (yr[1] - yr[0]))

    def _pen(self, colour, width=2):
        return pg.mkPen(color=colour, width=width)

    def _draw_thresholds(self, gate, entries, colour, movable):
        """Threshold lines in plot coordinates (*entries* as display_entries
        gives them): straight thresholds as lines across the plot, sloped
        ones along their knots. In edit mode straight lines can be dragged
        and a sloped threshold's knots moved."""
        first = next(iter(entries.values()))
        tx, ty = first.get('threshold_x'), first.get('threshold_y')
        curves = {a: ag_core.entry_curve(first, a) for a in ('x', 'y')}
        cx = colour.get('x') if isinstance(colour, dict) else colour
        cy = colour.get('y', cx) if isinstance(colour, dict) else colour
        lines = {}
        two_d = len(self.channels) > 1
        if not movable and tx is not None and ty is not None and two_d \
                and gate.get('gate_type') == '2dsep':
            # A joined region: draw each threshold only where it separates.
            sides = {a: ag_core.threshold_sides(gate, a) for a in ('x', 'y')}
            if any(len(v) == 1 for v in sides.values()):
                xr, yr = self._channel_limits(0), self._channel_limits(1)
                fx = ag_core.threshold_function(curves['x'], float(tx))
                fy = ag_core.threshold_function(curves['y'], float(ty))
                cross_x, cross_y = ag_core.threshold_crossing(fx, fy, *xr, *yr)
                for axis, colour_ in (('x', cx), ('y', cy)):
                    for side in sides[axis]:
                        if axis == 'x':
                            ys = ag_core.threshold_steps(
                                fx, *((yr[0], cross_y) if side == '-' else (cross_y, yr[1])))
                            item = pg.PlotDataItem(fx(ys), ys, pen=self._pen(colour_))
                        else:
                            xs = ag_core.threshold_steps(
                                fy, *((xr[0], cross_x) if side == '-' else (cross_x, xr[1])))
                            item = pg.PlotDataItem(xs, fy(xs), pen=self._pen(colour_))
                        self._add(item)
                self._lines[gate['gate_name']] = {}
                return
        for axis, value, colour_ in (('x', tx, cx), ('y', ty, cy)):
            if value is None or (axis == 'y' and not two_d):
                continue
            knots = curves[axis] if two_d else None
            if knots is None:
                lines[axis] = self._add(pg.InfiniteLine(
                    pos=float(value), angle=90 if axis == 'x' else 0, movable=movable,
                    pen=self._pen(colour_, 3 if movable else 2)))
                continue
            lim = self._channel_limits(1 if axis == 'x' else 0)
            c, t = ag_core.curve_points(knots, *lim)
            xs, ys = (t, c) if axis == 'x' else (c, t)
            if not movable:
                self._add(pg.PlotDataItem(xs, ys, pen=self._pen(colour_, 2)))
                continue
            inside = knots[(knots[:, 0] >= lim[0]) & (knots[:, 0] <= lim[1])]
            if len(inside) < 2:
                inside = np.column_stack([lim, ag_core.curve_values(knots, lim)])
            pts = [[float(b), float(a)] if axis == 'x' else [float(a), float(b)] for a, b in inside]
            roi = pg.PolyLineROI(pts, closed=False, pen=self._pen(colour_, 3), movable=True)
            lines[f'curve_{axis}'] = self._add(roi)
        self._lines[gate['gate_name']] = lines
        if movable:
            for key, line in lines.items():
                if key.startswith('curve_'):
                    line.sigRegionChangeFinished.connect(
                        lambda _r=None, g=gate: self._on_thresholds_moved(g))
                    continue
                line.setHoverPen(self._pen(_REVIEW_ALERT, 3))
                line.sigPositionChangeFinished.connect(
                    lambda _l=None, g=gate: self._on_thresholds_moved(g))

    def _channel_limits(self, k: int) -> tuple[float, float]:
        """Display limits of the plot's channel *k* (0: x, 1: y): its
        transform's limits, else the view range."""
        ch = self.channels[k] if k < len(self.channels) else None
        lim = getattr(self._transforms.get(ch), 'limits', None) if ch else None
        if lim is not None and len(lim) >= 2:
            return float(lim[0]), float(lim[1])
        rng = self.vb.viewRange()[k]
        return float(rng[0]), float(rng[1])

    def _on_thresholds_moved(self, gate):
        try:
            lines = self._lines.get(gate['gate_name']) or {}
            curves = {}
            for axis in ('x', 'y'):
                roi = lines.get(f'curve_{axis}')
                if roi is None:
                    continue
                pts = []
                for _name, local in roi.getLocalHandlePositions():
                    mapped = roi.mapToParent(local)
                    px, py = float(mapped.x()), float(mapped.y())
                    pts.append([py, px] if axis == 'x' else [px, py])
                knots = ag_core.clean_knots(pts)
                if len(knots) >= 2:
                    curves[axis] = knots
            tx = lines['x'].value() if 'x' in lines else (
                curves['x'][0][1] if 'x' in curves else None)
            ty = lines['y'].value() if 'y' in lines else (
                curves['y'][0][1] if 'y' in curves else None)
            if ag_core.separation_axis(gate) == 'y':
                tx, ty = ty, None
                curves = {'x': curves['y']} if 'y' in curves else {}
            limits = {c: tuple(self._transforms[c].limits) for c in self.channels
                      if c in self._transforms}
            self.gateEdited.emit(gate['gate_name'],
                                 ag_review.with_thresholds(gate, tx, ty, limits, curves=curves))
        except Exception:
            log.exception("threshold edit failed")

    def _draw_range(self, gate, pop, entry, colour, movable):
        colour = colour.get('x') if isinstance(colour, dict) else colour
        lo, hi = entry['range']
        pair = [self._add(pg.InfiniteLine(pos=float(v), angle=90, movable=movable,
                                          pen=self._pen(colour, 3 if movable else 2)))
                for v in (lo, hi)]
        self._lines[(gate['gate_name'], pop)] = pair
        if movable:
            for line in pair:
                line.setHoverPen(self._pen(_REVIEW_ALERT, 3))
                line.sigPositionChangeFinished.connect(
                    lambda _l=None, g=gate, p=pop, pr=pair: self.gateEdited.emit(
                        g['gate_name'],
                        ag_review.with_range(g, p, pr[0].value(), pr[1].value())))

    def _draw_polygon(self, gate, pop, entry, colour, movable):
        colour = colour.get('x') if isinstance(colour, dict) else colour
        coords = np.asarray(entry.get('boundary') or [], dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3:
            return
        if not movable or entry.get('region') == ag_core.REGION_OUTSIDE:
            closed = coords if np.allclose(coords[0], coords[-1]) else np.vstack([coords, coords[:1]])
            self._add(pg.PlotDataItem(closed[:, 0], closed[:, 1], pen=self._pen(colour)))
            return
        roi = pg.PolyLineROI(ag_review.polygon_vertices(coords), closed=True,
                             pen=self._pen(colour, 3), movable=True)
        self._add(roi)
        self._rois[(gate['gate_name'], pop)] = roi
        roi.sigRegionChangeFinished.connect(
            lambda _r=None, g=gate, p=pop, r=roi: self._on_polygon_moved(g, p, r))

    def _on_polygon_moved(self, gate, pop, roi):
        try:
            pts = []
            for _name, local in roi.getLocalHandlePositions():
                mapped = roi.mapToParent(local)
                pts.append((float(mapped.x()), float(mapped.y())))
            self.gateEdited.emit(gate['gate_name'], ag_review.with_polygon(gate, pop, pts))
        except Exception:
            log.exception("polygon edit failed")


def _review_gating(defs, trained, data, index, limits, stop_check, transforms=None,
                   tail_fraction=None):
    """Gate the review events with the hierarchy as reviewed: trained
    boundaries, shapes as drawn for gates still using them, and the
    trainable form of converted gates not yet trained."""
    reference = ag_review.reference_boundaries(defs, trained)
    modes = {}
    for g in defs:
        name = g['gate_name']
        if name in trained or g.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
            continue
        if not g.get('template'):
            reference.pop(name, None)
        modes[name] = ag_core.MODE_RECALCULATE
    return ag_core.run_gating(defs, data, index, reference=reference, modes=modes,
                              default_mode=ag_core.MODE_FIXED, axis_limits=limits,
                              stop_check=stop_check, keep_partial=True, transforms=transforms,
                              tail_fraction=tail_fraction)


class _OverlapWorker(QThread):
    """Find populations defined twice in the hierarchy on the review
    events (see ag_review.overlapping_populations); finished(ok, message,
    {gate: flag})."""

    finished = Signal(bool, str, object)

    MAX_EVENTS = 50_000

    def __init__(self, gate_defs, trained, data, pnn, limits, limit, transforms=None,
                 tail_fraction: float | None = None, parent=None):
        super().__init__(parent)
        self._tail_fraction = tail_fraction
        self._defs = gate_defs
        self._trained = trained
        self._data = data
        self._pnn = list(pnn)
        self._limits = limits
        self._transforms = transforms
        self._limit = float(limit)
        self._abort = False

    def abort(self):
        self._abort = True

    def run(self):
        try:
            index = {c: i for i, c in enumerate(self._pnn)}
            result = _review_gating(self._defs, self._trained, self._data, index, self._limits,
                                    lambda: self._abort, transforms=self._transforms,
                                    tail_fraction=self._tail_fraction)
            if self._abort:
                self.finished.emit(False, "Cancelled.", {})
                return
            n = len(self._data)
            keep = slice(None)
            if n > self.MAX_EVENTS:
                rng = np.random.default_rng(TRAINING_SEED)
                keep = np.sort(rng.choice(n, self.MAX_EVENTS, replace=False))
            masks = {(gate, pop): m[keep] for gate, pops in result.masks.items()
                     for pop, m in pops.items()}
            pairs = ag_review.overlapping_populations(self._defs, masks, limit=self._limit)
            self.finished.emit(True, '', ag_review.overlap_flags(pairs))
        except Exception as exc:
            log.exception("overlap check failed")
            self.finished.emit(False, str(exc), {})


_NO_ANCHOR = object()     # ReviewTab._anchor not looked up yet


class _EvidenceWorker(QThread):
    """What the review events say about converting imported gates (*evidence*,
    an ag_review.ConversionEvidence); finished(ok, message, found) with
    everything it found. progress(done, total) reports as it goes."""

    progress = Signal(int, int)
    finished = Signal(bool, str, object)

    def __init__(self, gate_defs, evidence, parent=None):
        super().__init__(parent)
        self._gates = gate_defs
        self._evidence = evidence
        self._abort = False

    def abort(self):
        self._abort = True

    def run(self):
        for k, g in enumerate(self._gates):
            if self._abort:
                self.finished.emit(False, "Cancelled.", {})
                return
            self.progress.emit(k, len(self._gates))
            self._evidence.agreements(g)
        self.finished.emit(True, '', self._evidence.found)


class _FlagWorker(QThread):
    """Compare every imported gate's boundary with its trained boundary, or
    its trainable form until it is trained, on the review events (see
    ag_review.conversion_check); finished(ok, message, {gate: flag}).
    progress(done, total) reports as it goes."""

    progress = Signal(int, int)
    finished = Signal(bool, str, object)

    MAX_EVENTS = 10_000

    def __init__(self, gate_defs, trained, data, pnn, limits, recommendations,
                 shift_limit: float, fraction_limit: float, zeros: dict | None = None,
                 transforms=None, antigens: dict | None = None, species: str | None = None,
                 found: dict | None = None, tail_fraction: float | None = None, parent=None):
        super().__init__(parent)
        self._tail_fraction = tail_fraction
        self._antigens = antigens
        self._species = species
        self._found = found             # evidence gathered on these events before
        self._zeros = dict(zeros or {})
        self._transforms = transforms
        self._defs = gate_defs
        self._trained = trained
        self._data = data
        self._pnn = list(pnn)
        self._limits = limits
        self._recs = recommendations
        self._shift = float(shift_limit)
        self._fraction = float(fraction_limit)
        self._abort = False

    def abort(self):
        self._abort = True

    def run(self):
        try:
            with ag_core.model_tail_fraction(self._tail_fraction):
                flags = self._execute()
        except Exception as exc:
            log.exception("conversion check failed")
            self.finished.emit(False, str(exc), {})
            return
        if flags is None:
            self.finished.emit(False, "Cancelled.", {})
        else:
            self.finished.emit(True, '', flags)

    def _execute(self):
        defs = self._defs
        index = {c: i for i, c in enumerate(self._pnn)}
        by_name = ag_core.gates_by_name(defs)
        result = _review_gating(defs, self._trained, self._data, index, self._limits,
                                lambda: self._abort, transforms=self._transforms)
        if self._abort:
            return None
        gathered = ag_review.ConversionEvidence(
            defs, self._data, index, result, self._limits, self._zeros, self._transforms,
            self._antigens, self._species, found=self._found,
            tail_fraction=self._tail_fraction)
        candidates = [g for g in ag_core.ordered_gate_defs(defs)
                      if g.get('template') and not (
                          g['gate_name'] in self._trained
                          and g.get('algorithm') == ag_core.ALGORITHM_IMPORTED)]
        calc = ag_core.GateCalculator(self._limits, self._transforms)
        rng = np.random.default_rng(TRAINING_SEED)
        flags = {}
        for k, g in enumerate(candidates, 1):
            if self._abort:
                return None
            self.progress.emit(k - 1, len(candidates))
            name = g['gate_name']
            parent = result.parent_masks.get(name)
            if parent is None or not parent.any():
                continue
            events = self._data[parent]
            if len(events) > self.MAX_EVENTS:
                events = events[np.sort(rng.choice(len(events), self.MAX_EVENTS, replace=False))]
            drawn = g['template']
            try:
                drawn_masks = ag_core.population_masks(g, drawn, events, index,
                                                       axis_limits=self._limits)
            except Exception as exc:
                log.info("conversion check of %s skipped: %s", name, exc)
                continue
            fractions = ag_review.positive_fractions(
                g, {p: float(m.mean()) for p, m in drawn_masks.items()})
            imported = g.get('algorithm') == ag_core.ALGORITHM_IMPORTED
            evidence = gathered.of(g) if imported else {}
            algo = (ag_review.convert_target(g, self._recs.get(name), fractions, evidence)[0]
                    if imported else g.get('algorithm'))
            if not algo:
                continue
            proposed_def = ag_review.proposed_definition(g, self._recs.get(name), fractions,
                                                         evidence)
            try:
                proposed = self._trained.get(name)
                if proposed:
                    proposed_masks = ag_core.population_masks(
                        ag_core.effective_gate_def(proposed_def, by_name), proposed, events, index,
                        axis_limits=self._limits)
                else:
                    proposed, proposed_masks = ag_review.calculated_masks(
                        proposed_def, events, self._data, index, result, by_name, calc,
                        self._limits, self._transforms)
                if not proposed:
                    continue
            except Exception as exc:
                log.info("conversion check of %s skipped: %s", name, exc)
                continue
            flag = ag_review.conversion_check(
                g, drawn, proposed, {p: float(m.mean()) for p, m in drawn_masks.items()},
                {p: float(m.mean()) for p, m in proposed_masks.items()},
                shift_limit=self._shift, fraction_limit=self._fraction,
                agreements=ag_review.population_agreements(drawn_masks, proposed_masks))
            if flag is not None:
                flag['algorithm'] = algo
                flags[name] = flag
        self.progress.emit(len(candidates), len(candidates))
        return flags


class ReviewTab(QWidget):
    """Review imported gates on the sample selected in the main window, convert them to
    trainable and edit them.

    Pick a population in the gating hierarchy; for each distinct plot among
    the population's daughter gates the tab shows the gates as drawn (left)
    and, beside them, each gate's trainable form (right), calculated on the
    review sample's parent population with the algorithm chosen above it
    (or the trained boundary once the gate is trained). Each population is
    labelled with its fraction of parent, next to the fraction recorded at
    import when the review sample is the sample the counts came from; a
    difference is shown in red.

    Per gate: the algorithm of each separating axis (a 2dsep gate has two),
    with a source to copy from when an axis replicates a threshold, Convert
    to trainable (or Use shapes as drawn), Split… for 2dsep gates and a red
    − to delete the gate and the gates below it. Converting a gate brings
    the gates that share its imported name into line (see
    ag_review.apply_name_sync); ⇊ gives a converted gate's configuration to
    the same-named gates below its population, ⇉ to every same-named gate.
    A gate with replicated thresholds has a row below it showing each
    population a threshold is calculated on, with the gate drawn on it.
    Convert all converts every gate still as drawn; Update calculates the
    shown gates again on the review sample.
    With Edit gates on, the shapes as drawn of gates that apply them, and
    the boundaries of converted gates, can be moved; Reset restores the
    shapes as imported.

    The hierarchy tree colours each population by its gate's status (see
    gate_status) and takes several selected populations (Ctrl/Shift-click)
    for its right-click menu: edit a gate or its advanced parameters, copy
    gates or whole branches and paste them on other populations, delete
    gates or populations, and mark a population as a reference for
    replicated thresholds.

    Only the gates the shown plots depend on are gated, so a large
    hierarchy stays responsive. A gate's row (controls, plots, buttons and
    reference plots) is built when it comes within a screen of the visible
    part of the page; until then it is a placeholder of about its size, so
    the cost of showing a population with many gates follows what is on
    screen.

    The hierarchy can be searched and narrowed to unconverted gates, gates
    whose same-named partners were set to different algorithms, or flagged
    gates. Flag conversions compares, for every gate with an imported
    boundary, that boundary with its trained boundary (its trainable form
    before training) on the review sample and flags the gates where a
    threshold moves, or a population changes, by more than the limits set
    beside it, or a population shares less than half its cells. Each gate's arrow button gives
    the gates of the same name below its population its configuration.
    """

    templatesChanged = Signal()
    # A gate's algorithm or conversion changed: the hierarchy must be redrawn.
    gatesChanged = Signal()
    # Split of a 2dsep gate requested: (gate name).
    splitRequested = Signal(str)
    # Edit of a gate in the gate editor requested: (gate name).
    editRequested = Signal(str)
    # Emitted when an axis drag changed a channel's transform: (channel, parameters before).
    transformChanged = Signal(str, object)
    _MAX_EVENTS = 150_000
    _MIN_EVENTS_PER_SAMPLE = 20_000
    _PROPOSAL_EVENTS = 50_000
    _REGATE_DELAY_MS = 400
    # Rows are built this long after a scroll or resize settles.
    _ROW_BUILD_DELAY_MS = 30
    # Height of a gate's controls before one has been built.
    _CONTROLS_HEIGHT = 60
    # Page height assumed for the rows built while the page is not on screen.
    _HIDDEN_VIEW_HEIGHT = 800

    def __init__(self, state: GatingModelState, bus, controller, tf=None, parent=None):
        super().__init__(parent)
        self.state = state
        self.bus = bus
        self.controller = controller
        self.tf = tf
        self._flag_worker = None
        self._overlap_worker = None
        self._evidence_worker = None
        self._fallbacks: set = set()
        self._raw = None
        self._data_t = None
        self._tissue = None             # tissue of each loaded event, when samples name any
        self._sample = None             # sample of each loaded event
        self._loaded_keys = None
        self._loaded_dir = None
        self._wanted_keys = None
        self._sample_keys: list = []
        self._result = None
        self._gated: set = set()
        self._worker = None
        self._plots: list = []
        self._trainable: list = []
        self._references: list = []
        self._building = False
        self._mask = None
        self._data_signature = None
        self._tree_views: dict = {}
        self._tree_parents: dict = {}
        self._tree_labels: dict = {}
        self._proposals: dict = {}
        self._evidence: dict = {}
        self._anchor = _NO_ANCHOR       # anchor population, found when first needed
        self._clipboard: list = []
        self._clipboard_branch = False
        self._regate_timer = QTimer(self)
        self._regate_timer.setSingleShot(True)
        self._regate_timer.setInterval(self._REGATE_DELAY_MS)
        self._regate_timer.timeout.connect(self._on_regate_timer)
        # Gate rows of the shown population ({'gate', 'group', 'row', 'tile',
        # 'built', 'placeholders'}), built when scrolled near (see _build_visible_rows).
        self._rows: list = []
        self._row_heights = {'controls': self._CONTROLS_HEIGHT, 'plot': None}
        self._row_timer = QTimer(self)
        self._row_timer.setSingleShot(True)
        self._row_timer.setInterval(self._ROW_BUILD_DELAY_MS)
        self._row_timer.timeout.connect(self._build_visible_rows)
        # Where the next rebuild of the plots scrolls to: None keeps the
        # position, '' goes to the top, a gate name to that gate's row.
        self._scroll_request = None
        # Gate whose row the page is held at while the rows around it are
        # built (their heights change as they are); cleared when the user scrolls.
        self._scroll_target = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(HelpToggleWidget(text=ag_help_texts.BUILDER_REVIEW, scrolling=True))
        row = QHBoxLayout()
        self.combo_pop = block_wheel(QComboBox())
        self.combo_pop.setToolTip('The population whose gates are shown, from the first gate down to this one.')
        self.combo_pop.setMinimumWidth(220)
        self.lbl_sample = QLabel("")
        self.lbl_sample.setToolTip("The sample the gates are reviewed on: the one selected in "
                                   "the sample panel. Select another there to review on it.")
        self.chk_edit = QCheckBox("Edit gates")
        self.chk_edit.setToolTip(
            "Drag the boundaries: on the left, the shapes as drawn of gates that still "
            "apply them; on the right, the boundaries of converted gates (kept as a "
            "manual adjustment until the gate is trained again).")
        self.btn_reset = QPushButton("Reset to import")
        self.btn_reset.setToolTip("Restore the shapes shown to their shapes as imported.")
        self.btn_update = QPushButton("Update")
        self.btn_update.setToolTip("Calculate the shown gates again on the review sample "
                                   "with their current algorithms.")
        self.btn_convert_all = QPushButton("Convert all to trainable")
        self.btn_convert_all.setToolTip(
            "Convert every gate that still applies its shapes as drawn to its proposed "
            "algorithm. A gate stays as drawn, and is flagged, when any of its populations "
            "would share less than half its cells with the shape as drawn. Gates sharing a "
            "name with a gate you converted yourself follow your choice.")
        row.addWidget(QLabel("Population:"))
        row.addWidget(self.combo_pop)
        row.addWidget(QLabel("Review sample:"))
        row.addWidget(self.lbl_sample)
        row.addWidget(self.chk_edit)
        row.addWidget(self.btn_reset)
        row.addWidget(self.btn_update)
        row.addWidget(self.btn_convert_all)
        row.addStretch()
        layout.addLayout(row)

        flag_row = QHBoxLayout()
        self.btn_flag = QPushButton("Flag conversions")
        self.btn_flag.setToolTip(
            "Compare every gate's imported boundary with its trained boundary (or its "
            "trainable form, before training) on the review sample, and flag the gates that "
            "land far from it or share less than half of a population's cells with it. Flagged "
            "gates are red in the hierarchy and listed by Show: Flagged conversions.")
        self.btn_flag.clicked.connect(self._on_flag_clicked)
        flag_row.addWidget(self.btn_flag)
        flag_row.addWidget(QLabel("when a threshold moves more than"))
        self.sb_flag_shift = block_wheel(QDoubleSpinBox())
        self.sb_flag_shift.setRange(0.01, 1.0)
        self.sb_flag_shift.setDecimals(2)
        self.sb_flag_shift.setSingleStep(0.01)
        self.sb_flag_shift.setValue(0.10)
        self.sb_flag_shift.setToolTip("In transformed axis units (the display axis spans about 0 to 1).")
        flag_row.addWidget(self.sb_flag_shift)
        flag_row.addWidget(QLabel("or a population changes by more than"))
        self.sb_flag_fraction = block_wheel(QDoubleSpinBox())
        self.sb_flag_fraction.setRange(1.0, 100.0)
        self.sb_flag_fraction.setDecimals(0)
        self.sb_flag_fraction.setSuffix(" pp")
        self.sb_flag_fraction.setValue(10.0)
        self.sb_flag_fraction.setToolTip("Percentage points of its parent.")
        flag_row.addWidget(self.sb_flag_fraction)
        self.lbl_flag = QLabel("")
        self.lbl_flag.setStyleSheet("color: #555; font-style: italic;")
        flag_row.addWidget(self.lbl_flag, stretch=1)
        layout.addLayout(flag_row)

        overlap_row = QHBoxLayout()
        self.btn_overlap = QPushButton("Flag overlaps")
        self.btn_overlap.setToolTip(
            "Find populations defined twice: two populations, neither below the other, that "
            "hold largely the same events on the review sample. Only populations with gates "
            "drawn on them are compared, and one that is nearly the same as a population above "
            "it counts as that population. Flagged gates are orange in the hierarchy and listed "
            "by Show: Overlapping gates.")
        self.btn_overlap.clicked.connect(self._on_overlap_clicked)
        overlap_row.addWidget(self.btn_overlap)
        overlap_row.addWidget(QLabel("when two populations share at least"))
        self.sb_overlap = block_wheel(QDoubleSpinBox())
        self.sb_overlap.setRange(10.0, 100.0)
        self.sb_overlap.setDecimals(0)
        self.sb_overlap.setSuffix(" %")
        self.sb_overlap.setValue(100.0 * ag_review.OVERLAP_LIMIT)
        self.sb_overlap.setToolTip("Events in both, as a share of the events in either "
                                   "(intersection over union).")
        overlap_row.addWidget(self.sb_overlap)
        overlap_row.addWidget(QLabel("of their events"))
        self.lbl_overlap = QLabel("")
        self.lbl_overlap.setStyleSheet("color: #555; font-style: italic;")
        overlap_row.addWidget(self.lbl_overlap, stretch=1)
        layout.addLayout(overlap_row)
        self.lbl_status = QLabel("Import a gating strategy to review it here.")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color: #555; font-style: italic;")
        layout.addWidget(self.lbl_status)

        self._host = QWidget()
        self._grid = QGridLayout(self._host)
        self._grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        # Spare column: wide controls overflow into it, not the plot column.
        self._grid.setColumnStretch(6, 1)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setWidget(self._host)
        bar = self._scroll.verticalScrollBar()
        bar.valueChanged.connect(lambda _v: self._row_timer.start())
        bar.rangeChanged.connect(lambda _lo, _hi: self._row_timer.start())
        bar.actionTriggered.connect(self._on_user_scroll)

        # Gating hierarchy on the left, inspection plots on the right.
        tree_panel = QWidget()
        tree_layout = QVBoxLayout(tree_panel)
        tree_layout.setContentsMargins(0, 0, 0, 0)
        tree_header = QHBoxLayout()
        tree_header.addWidget(QLabel("<b>Gating hierarchy</b>"))
        tree_header.addStretch()
        self.btn_expand = QPushButton("Expand")
        self.btn_collapse = QPushButton("Collapse")
        self.btn_expand.setToolTip("Expand every node of the hierarchy.")
        self.btn_collapse.setToolTip("Collapse the hierarchy to the root.")
        tree_header.addWidget(self.btn_expand)
        tree_header.addWidget(self.btn_collapse)
        tree_layout.addLayout(tree_header)
        self.tree_filter = FilterBar(GATE_FILTERS, placeholder="Search populations and gates…",
                                     vertical=True)
        self.tree_filter.changed.connect(lambda _t, _m: self._apply_tree_filter())
        tree_layout.addWidget(self.tree_filter)
        self.pop_tree = PopulationTree(multi_select=True)
        self.pop_tree.setToolTip(
            "Click a population to see the gate that makes it, on the plot it is gated "
            "on. Double-click to see the gates drawn on it. Right-click to edit, copy, "
            "paste or delete gates, or to mark a reference population; Ctrl/Shift-click "
            "selects several. Red: unconverted; amber: untrained; green: trained; "
            "⚠: flagged.")
        self.pop_tree.setExpandsOnDoubleClick(False)
        # The column is as wide as its longest label rather than the panel, so
        # deep or long population names scroll sideways instead of being cut short.
        pop_header = self.pop_tree.header()
        pop_header.setStretchLastSection(False)
        pop_header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.pop_tree.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.pop_tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.pop_tree.customContextMenuRequested.connect(self._on_tree_menu)
        tree_layout.addWidget(self.pop_tree, stretch=1)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(tree_panel)
        splitter.addWidget(self._scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 4)
        splitter.setSizes([240, 760])
        layout.addWidget(splitter, stretch=1)

        self.lbl_sync = QLabel()
        self.lbl_sync.setWordWrap(True)
        self.lbl_sync.setStyleSheet("color: #b06000; font-weight: bold;")
        self.lbl_sync.setVisible(False)
        layout.addWidget(self.lbl_sync)

        self.pop_tree.populationSelected.connect(self._on_tree_selected)
        self.pop_tree.populationActivated.connect(self._on_tree_activated)
        self.gatesChanged.connect(self._mark_flags)
        self.btn_expand.clicked.connect(self.pop_tree.expandAll)
        self.btn_collapse.clicked.connect(self.pop_tree.collapseAll)
        self.combo_pop.currentIndexChanged.connect(self._on_population_changed)
        self.chk_edit.toggled.connect(self._on_edit_toggled)
        self.btn_reset.clicked.connect(self._on_reset)
        self.btn_update.clicked.connect(self._on_update)
        self.btn_convert_all.clicked.connect(self._on_convert_all)

    # -- population and sample pickers --------------------------------------

    def refresh(self):
        """Rebuild the pickers from the model; reload the samples if needed."""
        self._anchor = _NO_ANCHOR
        self._building = True
        try:
            previous = self.combo_pop.currentData()
            self.combo_pop.clear()
            for choice in ag_review.population_choices(self.state.gate_definitions):
                self.combo_pop.addItem(f"{choice['label']}  ({choice['n_gates']} gate"
                                       f"{'s' if choice['n_gates'] != 1 else ''})",
                                       _pop_key_text(choice['gate'], choice['pop']))
            if previous is not None:
                i = self.combo_pop.findData(previous)
                if i >= 0:
                    self.combo_pop.setCurrentIndex(i)
            self._fill_tree()
            self._fill_samples()
        finally:
            self._building = False
        self._update_sync_banner()
        self.btn_convert_all.setEnabled(any(
            g.get('algorithm') == ag_core.ALGORITHM_IMPORTED for g in self.state.gate_definitions))
        if self.combo_pop.count() == 0:
            self._clear_plots()
            self.lbl_status.setText("The model has no gates to review.")
            return
        self._ensure_sample()

    def _fill_tree(self):
        """Rebuild the hierarchy tree and select the population shown."""
        nodes = ag_review.population_tree(self.state.gate_definitions,
                                          _plot_channel_order(self.controller))
        self._tree_views = {(n['gate'], n['pop']): n['view'] for n in nodes}
        self._tree_parents = {(n['gate'], n['pop']): n['parent'] for n in nodes}
        self._tree_labels = {(n['gate'], n['pop']): n['label'] for n in nodes}
        self.pop_tree.set_nodes(nodes)
        self._mark_flags()
        self._apply_tree_filter()
        self._select_in_tree()

    def _mark_flags(self):
        """Colour each population by its gate's status (see gate_status);
        populations of flagged conversions or overlapping gates start with
        ⚠ and have the flag as tooltip."""
        flags = {}
        for name, flag in self.state.overlap_flags.items():
            for pop, _other_gate, _other_pop, _share in flag.get('pairs') or []:
                flags.setdefault((name, pop), []).append(flag.get('message', ''))
        for name, flag in self.state.conversion_flags.items():
            g = self.state.gate_by_name(name)
            if g is None:
                continue
            for pop in (g.get('populations') or {}):
                flags.setdefault((name, pop), []).append(flag.get('message', ''))
        marks = {}
        for g in self.state.gate_definitions:
            colour = STATUS_COLOURS[gate_status(self.state, g)]
            for pop in (g.get('populations') or {}):
                key = (g['gate_name'], pop)
                tips = flags.get(key)
                marks[key] = (colour, "\n".join(t for t in tips if t), True) if tips else (colour, '')
        self.pop_tree.mark(marks)

    def _apply_tree_filter(self):
        """Show the populations whose gates match the search and the
        "show" choice (with the populations above them)."""
        text, mode = self.tree_filter.text(), self.tree_filter.mode()
        counts = filter_counts(self.state)
        for key, label in GATE_FILTERS[1:]:
            self.tree_filter.set_mode_label(key, f"{label} ({counts.get(key, 0)})")
        wanted = filtered_gate_names(self.state, mode)
        if wanted is None and not text:
            self.pop_tree.set_filter(None)
            return
        shown = set()
        for g in self.state.gate_definitions:
            name = g['gate_name']
            if wanted is not None and name not in wanted:
                continue
            pops = g.get('populations') or {}
            labels = [(pops.get(p) or {}).get('label', p) for p in pops]
            if not text_matches(text, name, *labels):
                continue
            parent = (g.get('parent_gate') or '',
                      (g.get('parent_popul') or 'root') if g.get('parent_gate') else 'root')
            shown.add(parent)
            shown |= {(name, p) for p in pops}
        self.pop_tree.set_filter(shown)

    def _select_in_tree(self):
        """Select the shown population in the tree, unless the node selected
        there is one whose gate is on the shown plots."""
        gate, pop = self._selected()
        shown = (gate or '', pop)
        current = self.pop_tree.current_population()
        if current is not None and (current == shown or self._tree_parents.get(current) == shown):
            return
        self.pop_tree.select_population(gate, pop)

    def _on_tree_selected(self, gate: str, pop: str):
        """A node was clicked in the tree: show the gate that makes the
        population, at its row among the plots of the population it is
        gated on (the root shows the gates drawn on all events)."""
        key = (gate, pop)
        if key not in self._tree_views:
            return
        self._show_tree_view(gate, self._tree_parents.get(key) or key)

    def _on_tree_activated(self, gate: str, pop: str):
        """A node was double-clicked: show the gates drawn on the population,
        from the top, or, when it has none, the gate that makes it."""
        view = self._tree_views.get((gate, pop))
        if view is None:
            return
        self._show_tree_view(gate if view != (gate, pop) else '', view)

    def _show_tree_view(self, gate: str, view: tuple):
        """Show the plots of the gates drawn on population *view*, scrolled
        to the row of *gate* ('' for the top)."""
        i = self.combo_pop.findData(_pop_key_text(view[0], view[1]))
        if i < 0:
            return
        self._building = True
        try:
            self.combo_pop.setCurrentIndex(i)
        finally:
            self._building = False
        self._scroll_request = gate
        self._rebuild_plots()

    def _import_sample_key(self):
        """The experiment sample the imported counts were recorded on, if any."""
        keys = analysis_sample_keys(self.controller, include_controls=True)
        for g in self.state.gate_definitions:
            for key in keys:
                if ag_review.matches_import_sample(g, key):
                    return key
        return None

    def _fill_samples(self):
        """The review sample: the one selected in the main window's sample
        panel; with none selected, the sample the import's counts came
        from, else the first analysis sample."""
        key = self._main_sample_key()
        if key is None:
            key = self._import_sample_key()
        if key is None:
            keys = analysis_sample_keys(self.controller)
            key = keys[0] if keys else None
        self._sample_keys = [key] if key is not None else []
        self.lbl_sample.setText(f"<b>{_sample_label(key)}</b>" if key is not None
                                else "(no sample)")

    def _main_sample_key(self):
        """The experiment's key of the sample selected in the main window, if any."""
        current = getattr(self.controller, 'current_sample_path', None)
        if not current:
            return None
        current = str(current).replace('\\', '/')
        samples = (getattr(self.controller.experiment, 'samples', None) or {}).get(
            'all_samples') or {}
        for key in samples:
            if str(key).replace('\\', '/') == current:
                return key
        return None

    def main_sample_changed(self):
        """The main window selected another sample: review the gates on it."""
        if self._building:
            return
        before = list(self._sample_keys)
        self._fill_samples()
        if self._sample_keys != before:
            self._ensure_sample()

    def _on_population_changed(self, _index=None):
        if not self._building:
            self._select_in_tree()
            self._scroll_request = ''
            self._rebuild_plots()

    def _samples_text(self) -> str:
        keys = self._loaded_keys or ()
        if len(keys) == 1:
            return _sample_label(keys[0])
        return f"{len(keys)} pooled samples"

    def _single_review_key(self):
        """The review sample when exactly one is loaded, else None."""
        keys = self._loaded_keys or ()
        return keys[0] if len(keys) == 1 else None

    # -- loading and gating -------------------------------------------------

    def _ensure_sample(self):
        keys = tuple(self._sample_keys)
        if not keys:
            self.lbl_status.setText("No sample available for review.")
            return
        experiment_dir = getattr(self.controller, 'experiment_dir', None)
        if experiment_dir != self._loaded_dir:
            self._raw = self._data_t = self._result = self._loaded_keys = None
            self._gated = set()
            self._loaded_dir = experiment_dir
        if keys == self._loaded_keys and self._raw is not None:
            if self._data_signature != self._transform_signature():
                self._transform_events()
            self._regate()
            self._rebuild_plots()
            return
        if self._worker is not None:
            self._wanted_keys = keys
            return
        if wait_if_busy(self.controller, ('Automated Gating review sample', id(self)), self._ensure_sample,
                        self.lbl_status.setText):
            return
        try:
            snap = snapshot_unmix_state(self.controller, list(keys))
        except Exception as exc:
            self.lbl_status.setText(f"Cannot load the review sample: {exc}")
            return
        label = _sample_label(keys[0]) if len(keys) == 1 else f"{len(keys)} samples"
        self.lbl_status.setText(f"Loading {label} …")
        self._wanted_keys = keys
        per_sample = max(self._MAX_EVENTS // len(keys), self._MIN_EVENTS_PER_SAMPLE)
        signature = self._transform_signature()
        worker = _ReviewWorker(self.controller.experiment_dir, keys, snap, per_sample,
                               channels=_experiment_channels(self.controller),
                               transforms=dict(self.tf.objects), parent=self)
        worker.finished.connect(lambda ok, msg, data, k=keys, sig=signature:
                                self._on_loaded(ok, msg, data, k, sig))
        self._worker = worker
        worker.start()

    def _on_loaded(self, ok, message, data, keys, signature=None):
        """The review events arrived: keep them, with the loader's transformed
        copy when the transforms have not changed since the load started."""
        self._worker = None
        if not ok:
            self.lbl_status.setText(f"Could not load the review sample: {message}")
            return
        raw, data_t, self._tissue, self._sample = data
        self._raw = raw
        self._loaded_keys = tuple(keys)
        if data_t is not None and signature is not None \
                and signature == self._transform_signature():
            self._data_t = data_t
            self._data_signature = signature
        else:
            self._transform_events()
        if self._wanted_keys not in (None, tuple(keys)):
            self._ensure_sample()
            return
        self._regate()
        self._rebuild_plots()

    def _tissue_of(self, mask):
        """Tissues of the loaded events in *mask* (None: all of them)."""
        return self._tissue if self._tissue is None or mask is None else self._tissue[mask]

    def _transform_signature(self):
        """The transforms the events are shown in, as comparable values."""
        live = self.tf.objects
        return tuple(sorted(
            (ch, tuple(sorted((k, str(v)) for k, v in ag_core.transform_params(tr).items()
                              if k != 'limits')))
            for ch, tr in live.items()))

    def _transform_events(self):
        """Transform every column of the loaded events with the live transforms."""
        pnn = _experiment_channels(self.controller)
        self._data_t = ag_core.transform_columns(self._raw, pnn, self.tf.objects)
        self._data_signature = self._transform_signature()

    def _retransform_channel(self, channel: str):
        """Transform one column again after its transform changed."""
        pnn = _experiment_channels(self.controller)
        tr = self.tf.objects.get(channel)
        xform = getattr(tr, 'xform', None)
        if self._raw is None or self._data_t is None or xform is None or channel not in pnn:
            return
        col = pnn.index(channel)
        self._data_t[:, col] = np.asarray(
            xform.apply(self._raw[:, col].astype(np.float64)), dtype=np.float32)
        self._data_signature = self._transform_signature()

    def _axis_limits(self) -> dict:
        return _axis_limits(self.tf.objects)

    def _needed_gates(self) -> set:
        """The gates the shown population's plots depend on: its ancestors,
        its daughter gates and everything their calculation needs (replicate
        sources and reference populations, with their own ancestors, and the
        gates drawn at the same place, which share a reference population)."""
        by_name = ag_core.gates_by_name(self.state.gate_definitions)
        gate, pop = self._selected()
        start = {g['gate_name'] for g in self.state.gate_definitions
                 if (g.get('parent_gate') or None) == (gate or None)
                 and (gate is None or (g.get('parent_popul') or 'root') == pop)}
        if gate:
            start.add(gate)
        needed, stack = set(), list(start)
        while stack:
            name = stack.pop()
            if name in needed or name not in by_name:
                continue
            needed.add(name)
            g = by_name[name]
            deps = ag_core.gate_dependencies(g, by_name)
            if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
                deps |= ag_core.gate_dependencies(ag_review.trainable_definition(g), by_name)
                deps |= {o['gate_name'] for o in ag_review.gates_drawn_alike(
                    g, self.state.gate_definitions)}
            stack.extend(d for d in deps if d not in needed)
        return needed

    def _regate(self, names: set | None = None, keep: set | None = None):
        """Gate the review events for the gates in *names* (default: those
        the shown plots need): trained gates and gates applying their shapes
        as drawn use those boundaries; gates converted to a learning
        algorithm but not yet trained are calculated on these events.

        Gates in *keep* were gated on these events already and nothing they
        depend on has changed: they are applied again with the boundaries
        they got, keeping their status, so only the other gates are
        calculated and the cached proposals and evidence stay valid. Without
        *keep* the caches are cleared.
        """
        previous = self._result if keep is not None else None
        if previous is None:
            self._proposals = {}
            self._evidence = {}
            self._anchor = _NO_ANCHOR
        if self._data_t is None:
            return
        names = self._needed_gates() if names is None else set(names)
        subset = [g for g in self.state.gate_definitions if g['gate_name'] in names]
        pnn = _experiment_channels(self.controller)
        reference = ag_review.reference_boundaries(subset, self.state.trained_boundaries)
        modes = {}
        for g in subset:
            name = g['gate_name']
            if self.state.is_trained(name) or g.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
                continue
            # The imported boundary stands in while the gate cannot be
            # calculated (e.g. a replicate source not yet chosen), so the
            # gates below it keep their events.
            if not g.get('template'):
                reference.pop(name, None)
            modes[name] = ag_core.MODE_RECALCULATE
        kept = set()
        if previous is not None:
            for name in keep:
                if previous.boundaries.get(name) and name in previous.status:
                    reference[name] = deepcopy(previous.boundaries[name])
                    modes.pop(name, None)
                    kept.add(name)
        self._result = ag_core.run_gating(
            subset, self._data_t, {c: i for i, c in enumerate(pnn)},
            reference=reference, modes=modes, default_mode=ag_core.MODE_FIXED,
            axis_limits=self._axis_limits(), transforms=self.tf.objects, tissue=self._tissue,
            tail_fraction=self.state.tail_fraction, sample=self._sample)
        for name in kept:
            self._result.status[name] = previous.status[name]
        self._gated = names

    def _ensure_gated(self):
        """Gate what the shown population needs. Only those gates are run;
        the ones gated already are applied with the boundaries they got (see
        _regate), and the results of gates gated earlier but not needed now
        are carried over, so moving between populations calculates only the
        gates not seen yet."""
        if self._data_t is None:
            return
        needed = self._needed_gates()
        if needed <= self._gated:
            return
        if self._result is None or not self._gated:
            self._regate(needed)
            return
        previous, gated = self._result, set(self._gated)
        self._regate(needed, keep=needed & gated)
        for name in gated - needed:
            for part in ('boundaries', 'masks', 'parent_masks', 'status'):
                table = getattr(previous, part)
                if name in table:
                    getattr(self._result, part)[name] = table[name]
        self._gated = gated | needed

    def _on_regate_timer(self):
        """Gate again once an axis drag has stopped."""
        self._regate()
        self._redraw_overlays()

    def has_events(self) -> bool:
        """True once the review sample's events are loaded."""
        return self._data_t is not None

    # -- plots --------------------------------------------------------------

    def _clear_plots(self):
        self._row_timer.stop()
        for plot in self._plots:
            plot.setParent(None)
            plot.deleteLater()
        self._plots = []
        self._trainable = []
        self._references = []
        self._rows = []

    def _selected(self):
        return _pop_key_tuple(self.combo_pop.currentData())

    def _rebuild_plots(self):
        """Lay out the shown population's plots: per parameter set, the gates
        as drawn on the left and each gate's controls above its trainable
        form on the right, so the two plots of a gate sit level. Each gate's
        row starts as a placeholder and is built when it is scrolled near
        (_build_visible_rows). The scroll position is kept, unless a new
        population or gate was picked (see _scroll_request)."""
        import honeychrome.settings as hc_settings
        from PySide6.QtWidgets import QApplication
        bar = self._scroll.verticalScrollBar()
        scroll_to = bar.value()
        # Hiding the focused widget (the button just clicked) passes focus to
        # the next one, and the scroll area scrolls to show it: clear the
        # focus first so the view stays where it is.
        focused = QApplication.focusWidget()
        if focused is not None and self._host.isAncestorOf(focused):
            focused.clearFocus()
        self._clear_plots()
        if self._raw is None:
            return
        self._ensure_gated()
        if self._result is None:
            return
        request, self._scroll_request = self._scroll_request, None
        self._scroll_target = request or None
        gate, pop = self._selected()
        groups = ag_review.daughter_groups(self.state.gate_definitions, gate, pop,
                                           _plot_channel_order(self.controller))
        if gate is None:
            mask = np.ones(len(self._raw), dtype=bool)
        else:
            mask = self._result.population_mask(gate, pop)
        if mask is None:
            self.lbl_status.setText(
                f"The parent population {gate}/{pop} could not be gated on these samples "
                "(its gate has no boundary or its channels are missing).")
            return
        self._mask = mask
        tile = hc_settings.cytometry_plot_width_target_retrieved
        self._trainable = []
        # Three grid rows per gate: controls, plots and buttons, reference
        # plots (an empty grid row takes no space).
        r = 0
        for group in groups:
            for k, g in enumerate(group['gates']):
                unit = {'gate': g, 'group': group if k == 0 else None, 'row': r,
                        'tile': tile, 'built': False, 'placeholders': []}
                self._add_placeholders(unit)
                self._rows.append(unit)
                r += 3
        # The rows on screen now; the others as the page is scrolled.
        self._build_visible_rows()
        self._row_timer.start()
        label = 'All events' if gate is None else f"{pop}"
        text = (f"{label}: {int(mask.sum()):,} of {len(self._raw):,} events on "
                f"{self._samples_text()}; {len(groups)} parameter set"
                f"{'s' if len(groups) != 1 else ''}. Left: gates as drawn; right: their "
                "trainable form.")
        node = self.pop_tree.current_population()
        if node is not None and node != (gate or '', pop) \
                and self._tree_parents.get(node) == (gate or '', pop):
            text = f"{self._tree_labels.get(node, node[1])} is gated on this plot. " + text
        if self.chk_edit.isChecked():
            text += " " + self._edit_hint(groups)
        self.lbl_status.setText(text)
        if request is None:
            QTimer.singleShot(0, lambda v=scroll_to: bar.setValue(v))
        elif not request:
            QTimer.singleShot(0, lambda: bar.setValue(0))

    def _add_placeholders(self, unit: dict):
        """Placeholders of about the size of a gate's row, in its grid cells:
        its controls, its trainable plot and, for the first gate of a
        parameter set, the plot of the gates as drawn."""
        r, tile = unit['row'], unit['tile']
        plot_h = self._row_heights['plot'] or tile + 2 * self.fontMetrics().lineSpacing() + 12
        specs = [((r, 1, 1, 6), 1, self._row_heights['controls'], Qt.AlignLeft | Qt.AlignBottom),
                 ((r + 1, 1, 1, 1), tile, plot_h, Qt.AlignTop)]
        if unit['group'] is not None:
            specs.append(((r + 1, 0, 1, 1), tile, plot_h, Qt.AlignTop))
        for (row, col, rows, cols), width, height, align in specs:
            holder = QWidget()
            holder.setFixedSize(width, height)
            self._grid.addWidget(holder, row, col, rows, cols, align)
            self._plots.append(holder)
            unit['placeholders'].append(holder)

    def _build_row(self, unit: dict) -> list:
        """Build a gate's row in place of its placeholders: the plot of its
        parameter set's gates as drawn (first gate of the set), its controls,
        trainable plot, buttons and reference plots. Returns the new plots."""
        for holder in unit['placeholders']:
            self._grid.removeWidget(holder)
            self._plots.remove(holder)
            holder.setParent(None)
            holder.deleteLater()
        unit['placeholders'] = []
        unit['built'] = True
        g, r, tile, group = unit['gate'], unit['row'], unit['tile'], unit['group']
        new = []
        if group is not None:
            drawn = any(ag_review.has_drawn_shape(x) for x in group['gates'])
            left = _ReviewPlot(group['channels'], [self._with_origin(x) for x in group['gates']],
                               self.controller, tile, self,
                               caption="As drawn" if drawn else "Current",
                               transforms=self.tf.objects)
            left.gateEdited.connect(self._on_gate_edited)
            left.axisZoomed.connect(self._on_axis_zoomed)
            self._connect_open(left)
            left.set_events(self._raw, self._mask)
            new.append(left)
        controls = self._controls(g)
        self._grid.addWidget(controls, r, 1, 1, 6, Qt.AlignLeft | Qt.AlignBottom)
        self._plots.append(controls)
        plot = self._trainable_plot(g, tile)
        self._grid.addWidget(plot, r + 1, 1, Qt.AlignTop)
        self._plots.append(plot)
        new.append(plot)
        for col, button in ((2, self._delete_button(g)), (3, self._feed_forward_button(g)),
                            (4, self._apply_named_button(g)), (5, self._reuse_threshold_button(g))):
            self._grid.addWidget(button, r + 1, col, Qt.AlignTop)
            self._plots.append(button)
        if group is not None:
            self._grid.addWidget(new[0], r + 1, 0, Qt.AlignTop)
            self._plots.append(new[0])
        n_refs = len(self._references)
        refs = self._reference_plots(g, tile)
        if refs is not None:
            self._grid.addWidget(refs, r + 2, 1, 1, 6, Qt.AlignLeft | Qt.AlignTop)
            self._plots.append(refs)
        new += [p for _name, _key, p in self._references[n_refs:]]
        self._row_heights['controls'] = controls.sizeHint().height()
        self._row_heights['plot'] = plot.sizeHint().height()
        return new

    def _build_visible_rows(self):
        """Build the gate rows within a screen above or below the visible
        part of the page and draw their boundaries; the rows further away
        stay placeholders. While the page is not on screen, the rows that
        would fill its first screens are built, from estimated heights.
        Runs again after building, as the rows built may be shorter than
        their placeholders. While a gate is the scroll target, the page is
        first moved to its row."""
        if self._scroll_target is not None and self._scroll.isVisible():
            self._grid.activate()
            self._scroll_to_target()
        pending = [u for u in self._rows if not u['built']]
        if not pending or self._result is None or self._raw is None:
            return
        if self._scroll.isVisible():
            self._grid.activate()
            probe = pending[-1]
            if probe is not self._rows[0] and probe['placeholders'][0].y() <= 0:
                return    # not laid out yet; the scroll range changes once it is
            bar = self._scroll.verticalScrollBar()
            view = max(self._scroll.viewport().height(), 1)
            top, bottom = bar.value() - view, bar.value() + 2 * view
            wanted = [u for u in pending
                      if u['placeholders'][1].geometry().bottom() >= top
                      and u['placeholders'][0].y() <= bottom]
        else:
            view = max(self._scroll.viewport().height(), self._HIDDEN_VIEW_HEIGHT)
            wanted, y = [], 0
            for unit in self._rows:
                if y > 2 * view:
                    break
                if not unit['built']:
                    wanted.append(unit)
                y += self._row_heights['controls'] + (
                    self._row_heights['plot']
                    or unit['tile'] + 2 * self.fontMetrics().lineSpacing() + 12)
        new = []
        for unit in wanted:
            new += self._build_row(unit)
        if not new:
            return
        plot_h = self._row_heights['plot']
        for unit in self._rows:
            for k, holder in enumerate(unit['placeholders']):
                holder.setFixedHeight(self._row_heights['controls'] if k == 0 else plot_h)
        self._redraw_overlays(only={id(p) for p in new})
        self._row_timer.start()

    def _scroll_to_target(self):
        """Scroll so the target gate's row (its name and controls) is at the
        top of the page."""
        unit = next((u for u in self._rows
                     if u['gate'].get('gate_name') == self._scroll_target), None)
        if unit is None:
            self._scroll_target = None
            return
        rect = self._grid.cellRect(unit['row'], 1)
        if not rect.isValid():
            return
        spacing = max(self._grid.verticalSpacing(), 0)
        self._scroll.verticalScrollBar().setValue(max(0, rect.top() - spacing))

    def _on_user_scroll(self, _action):
        """The user moved the page: stop holding it at the target gate."""
        self._scroll_target = None

    def showEvent(self, event):
        super().showEvent(event)
        if self._rows:
            self._row_timer.start()

    def _connect_open(self, plot):
        """Let a plot's right-click open the population clicked."""
        plot.can_open = lambda gate, pop: self._tree_views.get((gate, pop)) == (gate, pop)
        plot.populationRequested.connect(self._open_population)

    def _open_population(self, gate: str, pop: str):
        """Show a population's daughter gates, as double-clicking it in the
        tree does."""
        if self._tree_views.get((gate, pop)) != (gate, pop):
            return
        self.pop_tree.select_population(gate, pop)
        self._on_tree_activated(gate, pop)

    def _edit_hint(self, groups) -> str:
        left = sum(1 for grp in groups for g in grp['gates']
                   if g.get('template') and g.get('algorithm') == ag_core.ALGORITHM_IMPORTED)
        right = sum(1 for grp in groups for g in grp['gates']
                    if g.get('gate_type') != 'replicate'
                    and g.get('algorithm') != ag_core.ALGORITHM_IMPORTED)
        return (f"Editing: {left} gate(s) movable as drawn (left), {right} converted gate(s) "
                "movable on the right.")

    def _with_origin(self, g: dict) -> dict:
        """The gate with its own type, channels and populations: those of the
        gate it copies for a replicate gate, which stores none
        (ag_core.effective_gate_def)."""
        return ag_core.effective_gate_def(g, ag_core.gates_by_name(self.state.gate_definitions))

    def _trainable_algorithm(self, g: dict) -> str | None:
        """The learning algorithm a gate uses, or converts to while imported."""
        if g.get('gate_type') == 'replicate':
            return ag_core.ALGORITHM_REPLICATE
        if g.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
            return g.get('algorithm')
        return ag_review.convert_target(
            g, self.state.algorithm_recommendations.get(g['gate_name']),
            positive_fraction=self._positive_fractions(g),
            evidence=self._gate_evidence(g))[0]

    def _trainable_axes(self, g: dict) -> dict:
        """{axis: algorithm} of a threshold gate, or what it converts to
        while imported (see ag_review.proposed_axis_algorithms)."""
        return ag_review.proposed_axis_algorithms(
            g, self.state.algorithm_recommendations.get(g['gate_name']),
            positive_fraction=self._positive_fractions(g), evidence=self._gate_evidence(g))

    def _proposed_def(self, g: dict) -> dict:
        """The trainable gate *g* is, or converts to while imported (see
        ag_review.proposed_definition)."""
        if g.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
            return self._with_origin(g)
        return ag_review.proposed_definition(
            g, self.state.algorithm_recommendations.get(g['gate_name']),
            positive_fraction=self._positive_fractions(g), evidence=self._gate_evidence(g))

    def _zeros(self) -> dict:
        """{channel: raw zero in the builder's display units}."""
        out = {}
        for ch, tr in (self.tf.objects if self.tf is not None else {}).items():
            xform = getattr(tr, 'xform', None)
            if xform is None:
                continue
            try:
                out[ch] = float(np.asarray(xform.apply(np.array([0.0])))[0])
            except Exception:
                continue
        return out

    def _antigens(self) -> dict:
        """{channel: marker label, or the channel's own name without one}."""
        return _marker_labels(self.controller)

    def _evidence_gatherer(self, gate_defs: list[dict]) -> 'ag_review.ConversionEvidence':
        """Gathers the evidence of *gate_defs* on the gated review events,
        sharing what was found before."""
        return ag_review.ConversionEvidence(
            gate_defs, self._data_t,
            {c: i for i, c in enumerate(_experiment_channels(self.controller))}, self._result,
            self._axis_limits(), self._zeros(), dict(self.tf.objects), self._antigens(),
            self.state.species or None, found=self._evidence,
            tail_fraction=self.state.tail_fraction)

    def _gate_evidence(self, g: dict) -> dict:
        """What the review events say about converting an imported gate
        (ag_review.conversion_evidence), cached until the events are gated
        again; {} without review events or for converted gates."""
        if g.get('algorithm') != ag_core.ALGORITHM_IMPORTED or self._result is None \
                or self._data_t is None or g['gate_name'] not in self._result.parent_masks:
            return {}
        key = ag_review.evidence_key(g)
        if key not in self._evidence:
            from PySide6.QtWidgets import QApplication
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._evidence_gatherer(self.state.gate_definitions).of(g)
            finally:
                QApplication.restoreOverrideCursor()
        return self._evidence[key]

    def _positive_fractions(self, g: dict) -> dict | None:
        """{axis: fraction of the parent on the positive side} of a gate's
        shapes as drawn on the review events, for a gate whose proposal
        follows the import's rule; None otherwise."""
        if g.get('proposal_rule') not in (ag_review.RULE_HISTOGRAM, ag_review.RULE_FRACTION) \
                or self._result is None or self._data_t is None:
            return None
        if g['gate_name'] not in self._result.parent_masks:
            return None
        boundary = self._drawn_boundary(g)
        fractions = {p: e.get('fraction') for p, e in boundary.items()}
        return ag_review.positive_fractions(g, fractions) or None

    def _axis_label(self, channel) -> str:
        return _channel_to_antigen(self.controller, channel) if channel else ''

    def _controls(self, g: dict) -> QWidget:
        """The gate's name and type, then its controls, above one gate's
        trainable form."""
        name = g['gate_name']
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        imported = g.get('algorithm') == ag_core.ALGORITHM_IMPORTED
        pd = self._proposed_def(g)
        evidence = self._gate_evidence(g) if imported else {}
        title_row = QHBoxLayout()
        column.addLayout(title_row)
        title_row.addWidget(QLabel(f"<b>{name}</b> → {pd.get('gate_type', '')}"))
        if imported:
            btn = QPushButton("Convert to trainable")
            btn.setToolTip("Train this gate with the chosen algorithm instead of applying the "
                           "shapes as drawn. Gates with the same imported name that are still "
                           "as drawn are converted the same way.")
            btn.clicked.connect(lambda _c=False, n=name: self._convert(n))
            title_row.addWidget(btn)
        elif ag_review.has_drawn_shape(g):
            btn = QPushButton("Use shapes as drawn")
            btn.setToolTip("Apply the imported shapes again instead of training this gate.")
            btn.clicked.connect(lambda _c=False, n=name: self._use_drawn(n))
            title_row.addWidget(btn)
        title_row.addStretch()
        if g.get('gate_type') == 'replicate':
            origin = pd.get('replicate_of')
            lbl = QLabel(f"Copies the gate '{origin}'" if origin else
                         "The gate it copies is not in the model")
            lbl.setToolTip("This gate has the boundary of the gate it copies. To move it, move or "
                           "retrain that gate. To give it a boundary of its own, right-click its "
                           "population in the hierarchy and choose Edit gate.")
            column.addWidget(lbl)
            return holder
        for note in self._conversion_notes(g, pd, evidence):
            lbl = QLabel(f"<small>{note}</small>")
            lbl.setWordWrap(True)
            column.addWidget(lbl)
        warning = self._reference_warning(g, pd, evidence)
        if warning is not None:
            column.addWidget(warning)
        algos = ag_review.trainable_algorithms(pd)
        trainable = self._trainable_algorithm(g)
        axes = ag_core.threshold_axes(pd) if pd.get('gate_type') in ag_core.THRESHOLD_TYPES else ('x',)
        per_axis = self._trainable_axes(g)
        reasons = (ag_review.evidence_axes(evidence)
                   if evidence and (g.get('proposal_rule') or evidence.get('scatter_threshold'))
                   else {})
        # One line of controls per separating axis (two for a 2dsep gate).
        row = None
        for axis in axes:
            if row is not None:
                row.addStretch()
            row = QHBoxLayout()
            column.addLayout(row)
            if len(axes) > 1:
                row.addWidget(QLabel(f"{self._axis_label(ag_core.axis_channel(pd, axis))}:"))
            current = per_axis.get(axis) or trainable
            combo = algorithm_combo(algos, current, ag_core.algorithm_colour)
            combo.setToolTip("Algorithm that calculates this axis from the training samples; "
                             "'replicate' takes the threshold from another gate or a reference "
                             "population. The plot below shows it on the review sample, its "
                             "threshold drawn in the algorithm's colour.")
            if axis in reasons and reasons[axis][0] == current:
                combo.setToolTip(f"Proposed from the review sample: {reasons[axis][1]}.\n\n"
                                 + combo.toolTip())
            combo.currentTextChanged.connect(
                lambda algo, n=name, a=axis: self._on_axis_algorithm(n, a, algo))
            row.addWidget(combo)
            if current in ag_core.TAIL_ALGORITHMS or (ag_core.boundary_shape(pd, axis) in ag_core.SLOPED_SHAPES
                                     and current != ag_core.ALGORITHM_REPLICATE):
                self._add_tail_fraction(row, pd, axis)
            if current == 'mixture':
                self._add_mixture_controls(row, pd, axis)
            if current == ag_core.ALGORITHM_REPLICATE:
                self._add_source_controls(row, pd, axis)
            if current == 'not_debris':
                self._add_threshold_factor(row, pd, axis)
                self._add_debris_fsc_weight(row, pd)
                self._add_debris_majority(row, pd)
            if current in ('landmarks', 'lymphocytes'):
                self._add_landmark_controls(row, pd, current)
            if current == 'cells':
                self._add_debris_controls(row, pd)
                row.addStretch()
                row = QHBoxLayout()
                column.addLayout(row)
                self._add_edge_density(row, pd)
            if current in ag_core.THRESHOLD_ALGORITHMS:
                self._add_threshold_factor(row, pd, axis)
            if current in ag_core.THRESHOLD_ALGORITHMS or current == ag_core.ALGORITHM_REPLICATE:
                self._add_boundary_shape(row, pd, axis)
        row.addStretch()
        # Gate-wide actions and notes follow the name, before its stretch.
        if g.get('gate_type') == '2dsep':
            btn = QPushButton("Split…")
            btn.setToolTip("Replace this gate with sequential 1dsep gates.")
            btn.clicked.connect(lambda _c=False, n=name: self.splitRequested.emit(n))
            title_row.insertWidget(title_row.count() - 1, btn)
        members = ag_review.sync_members(self.state.gate_definitions, name)
        if members:
            tag = QLabel(f"<small>{len(members)} gates named "
                         f"'{ag_review.name_group(g)}'</small>")
            tag.setToolTip("Gates sharing this imported name follow the algorithm you choose "
                           "for any of them, unless you set them differently.")
            title_row.insertWidget(title_row.count() - 1, tag)
        return holder

    def _conversion_notes(self, g: dict, pd: dict, evidence: dict) -> list[str]:
        """Lines under a gate's title saying how the review sample changed
        what an imported gate converts to."""
        notes = []
        if g.get('algorithm') != ag_core.ALGORITHM_IMPORTED or not evidence:
            return notes
        drop = evidence.get('drop_axis')
        if drop:
            ch = self._axis_label(ag_core.axis_channel(g, drop))
            keep = self._axis_label(pd.get('gate_marker_x'))
            if (evidence.get('split_rule') or {}).get('alone'):
                notes.append(f"Converts to 1dsep on {keep}, with a threshold that slopes along "
                             f"{ch}.")
            else:
                notes.append(f"Converts to 1dsep on {keep}: the drawn {ch} edges leave out at "
                             f"most {100 * ag_review.SEPARATES_MIN:.0f}% of the events in each "
                             f"shape's {keep} band.")
        for axis, by_label in (evidence.get('upstream') or {}).items():
            src = (pd.get('gate_param') or {}).get(f'replicate_{axis}') or {}
            found = next((u for u in by_label.values() if u['population'] == src.get('population')),
                         None)
            if found is not None and not src.get('default'):
                ref = ag_core.split_population_key(
                    found['population'], ag_core.gates_by_name(self.state.gate_definitions))[1]
                notes.append(f"{self._axis_label(ag_core.axis_channel(pd, axis))} threshold from "
                             f"'{ref}' ({100 * found['share_above']:.0f}% positive): "
                             f"{100 * found['share']:.0f}% of this gate's parent is positive, "
                             "which can hide its negative cells.")
        if evidence.get('split'):
            first, second = evidence['split']
            notes.append(f"Convert splits this gate into sequential 1dsep gates: "
                         f"{self._axis_label(first['channel'])}, then "
                         f"{self._axis_label(second['channel'])} on one side.")
        side = (pd.get('gate_param') or {}).get('cell_side')
        if side == ag_core.CELL_SIDE_DEBRIS:
            notes.append("Keeps the events below the debris cut: the shape as drawn lies there.")
        if evidence.get('scatter_threshold'):
            notes.append("Converts to a threshold gate: the shape as drawn cuts no debris, so its "
                         "edges that leave out events become thresholds.")
        if evidence.get('repeats'):
            notes.append(f"Repeats '{evidence['repeats']}': drawn on the same channels with the "
                         "same edges, it only splits its parent again on the thresholds that "
                         "defined it.")
        return notes

    def _reference_warning(self, g: dict, pd: dict, evidence: dict):
        """Red line asking for a reference population when a replicated
        threshold uses the default one (the parent population's parent), with
        a button to keep it; None otherwise."""
        axes = ag_review.default_source_axes(pd)
        if not axes:
            return None
        src = (pd.get('gate_param') or {}).get(f'replicate_{axes[0]}') or {}
        ref_gate, ref_pop = ag_core.split_population_key(
            src.get('population') or '', ag_core.gates_by_name(self.state.gate_definitions))
        parent = g.get('parent_popul') or 'root'
        why = ''
        b0 = (evidence.get('below_zero') or {}).get('x')
        pos = (evidence.get('positive') or {}).get('x')
        if b0 is not None and pos is not None:
            why = (f" {100 * pos:.0f}% of '{parent}' is drawn positive and {100 * b0:.1f}% lies "
                   "below zero, so its own events cannot place the threshold.")
        box = QWidget()
        line = QHBoxLayout(box)
        line.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(f"<span style='color:#c00000'>Set the reference population: the threshold "
                     f"is calculated on '{ref_pop}', the anchor population.{why}</span>")
        lbl.setWordWrap(True)
        line.addWidget(lbl, 1)
        btn = QPushButton(f"Keep '{ref_pop}'")
        btn.setToolTip("Use this population and remove the warning.")
        btn.clicked.connect(lambda _c=False, n=g['gate_name']: self._confirm_reference(n))
        line.addWidget(btn)
        return box

    def _confirm_reference(self, gate_name: str):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        self._adopt_proposal_sources(g)
        for axis in ('x', 'y'):
            src = (g.get('gate_param') or {}).get(f'replicate_{axis}')
            if isinstance(src, dict):
                src.pop('default', None)
        self._after_config_change(g)

    def _adopt_layout(self, g: dict):
        """Give an imported gate the layout it converts to (a 1dsep gate when
        the review sample drops an axis), so per-axis settings land on the
        right axis. Its shapes as drawn still apply."""
        if g.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
            return
        base = self._gate_evidence(g).get('definition')
        if not base or base.get('gate_type') == g.get('gate_type'):
            return
        for key in ('gate_type', 'gate_marker_x', 'gate_marker_y', 'sep_axis', 'populations',
                    'gate_param'):
            g[key] = deepcopy(base.get(key))
        self._evidence = {}
        self._proposals = {}

    def _adopt_proposal_sources(self, g: dict):
        """Store the default reference population an imported gate's
        proposal uses, so it can be confirmed or changed."""
        self._adopt_layout(g)
        pd = self._proposed_def(g)
        gp = g.setdefault('gate_param', {})
        for axis in ('x', 'y'):
            src = (pd.get('gate_param') or {}).get(f'replicate_{axis}')
            if isinstance(src, dict) and not isinstance(gp.get(f'replicate_{axis}'), dict):
                gp[f'replicate_{axis}'] = deepcopy(src)

    def _add_debris_controls(self, row, g: dict):
        """Debris cut of a 'cells' gate: its lower side on the forward-scatter
        axis, placed by a threshold algorithm with that algorithm's own
        settings and a threshold factor."""
        gp = g.get('gate_param') or {}
        axis = 'y' if gp.get('debris_axis') == 'y' else 'x'
        ch = g.get(f'gate_marker_{axis}')
        algo = ag_core.debris_algorithm(gp)
        combo = algorithm_combo(list(ag_core.THRESHOLD_ALGORITHMS), algo, ag_core.algorithm_colour)
        combo.setToolTip(
            f"Algorithm placing the lower side of the gate on {self._axis_label(ch)}, between the "
            "debris and dead cells and the cells. mixture (default): one Gaussian for the debris "
            "and one for the cells, cut where they are equally dense. kde_min / bimodal: the "
            "density valley between the two highest peaks. otsu: the split that best separates "
            "two classes. tail: the upper edge of the tallest peak in the lower half of the "
            "range, so only when that is the debris peak. robust_tail: the same, less moved by "
            "outliers. blend: between the two, nearer the mixture the better its populations "
            "separate.")
        combo.currentTextChanged.connect(
            lambda a, n=g['gate_name']: self._on_debris_algorithm(n, a))
        row.addWidget(QLabel(f"Debris cut {self._axis_label(ch)}:"))
        row.addWidget(combo)
        if algo in ag_core.TAIL_ALGORITHMS:
            self._add_tail_fraction(row, g, axis)
        if algo == 'mixture':
            self._add_mixture_controls(row, g, axis)
        self._add_threshold_factor(row, g, axis)

    def _on_debris_algorithm(self, gate_name: str, algorithm: str):
        g = self.state.gate_by_name(gate_name)
        if g is None or not algorithm:
            return
        self._adopt_layout(g)
        g.setdefault('gate_param', {})['debris_algorithm'] = algorithm
        self._after_config_change(g)

    def _add_debris_fsc_weight(self, row, g: dict):
        """Shape of a 'not_debris' gate's curve: the weight of forward
        scatter against side scatter."""
        gp = g.get('gate_param') or {}
        spin = block_wheel(QDoubleSpinBox())
        spin.setRange(*ag_core.DEBRIS_FSC_WEIGHT_RANGE)
        spin.setDecimals(2)
        spin.setSingleStep(0.05)
        spin.setKeyboardTracking(False)
        spin.setValue(float(gp.get('debris_fsc_weight', ag_core.DEFAULT_DEBRIS_FSC_WEIGHT)))
        x_label = self._axis_label(g.get('gate_marker_x'))
        y_label = self._axis_label(g.get('gate_marker_y'))
        spin.setToolTip(
            f"Shape of the debris curve, {x_label}^w x {y_label}^(2-w) = constant. 1 (default): "
            f"both count equally. Above 1 the curve turns towards a cut on {x_label}, keeping "
            f"fewer events low on {x_label}; below 1 towards a cut on {y_label}, keeping more "
            f"events low on {x_label} but higher on {y_label}. The factor moves the curve out "
            "from the corner (above 1) or in towards it (below 1).")
        spin.valueChanged.connect(
            lambda v, n=g['gate_name']: self._on_debris_fsc_weight(n, v))
        row.addWidget(QLabel(f"{x_label} weight:"))
        row.addWidget(spin)

    def _on_debris_fsc_weight(self, gate_name: str, value: float):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        gp = g.setdefault('gate_param', {})
        if float(value) == ag_core.DEFAULT_DEBRIS_FSC_WEIGHT:
            gp.pop('debris_fsc_weight', None)
        else:
            gp['debris_fsc_weight'] = float(value)
        self._after_config_change(g)

    def _add_debris_majority(self, row, g: dict):
        """Whether the corner population of a 'not_debris' gate is the large
        majority of the events."""
        box = QCheckBox("Mostly debris")
        box.setChecked(bool((g.get('gate_param') or {}).get('debris_majority')))
        box.setToolTip(
            "For samples in which the corner population (debris, erythrocytes) is the large "
            "majority and the cells are a small population above it. The gate then keeps the "
            "populations clearly above the largest one, and fails when there are none.")
        box.toggled.connect(
            lambda on, n=g['gate_name']: self._on_scatter_param(n, 'debris_majority', on))
        row.addWidget(box)

    def _add_landmark_controls(self, row, g: dict, algorithm: str):
        """Species, markers and sample type of a scatter gate placed from
        cells found by their markers."""
        gp = g.get('gate_param') or {}
        landmarks = gp.get('landmarks')
        species = block_wheel(QComboBox())
        for value, text in ((ag_landmarks.HUMAN, 'Human'), (ag_landmarks.MOUSE, 'Mouse')):
            species.addItem(text, value)
        labels = _marker_labels(self.controller)
        current = (ag_landmarks.landmarks_species(landmarks) if landmarks
                   else ag_landmarks.guess_species(labels))
        species.setCurrentIndex(max(species.findData(current), 0))
        species.setToolTip(
            "Human: CD3, CD4, CD14, CD16 and CD56, of which CD3 and CD14 are needed. Mouse: a "
            "marker of lymphocytes (CD4, else CD3, CD19, B220 or CD8) and one of myeloid cells "
            "(CD11b, else Gr-1, Ly6G, Ly6C or F4/80; without one, the viable cells that carry "
            "no lymphocyte marker). Viability and CD45 are used where they are "
            "stained.")
        species.activated.connect(
            lambda _i, n=g['gate_name'], c=species: self._on_landmark_species(n, c.currentData()))
        row.addWidget(species)
        if landmarks:
            text = QLabel(f"<small>{ag_landmarks.describe_landmarks(landmarks)}</small>")
            text.setToolTip("Markers the cells are found by, before the gate is drawn round them.")
        else:
            text = QLabel("<span style='color:#c00000'>The panel lacks the markers needed; "
                          + ("a rectangle is" if algorithm == 'landmarks' else "all events are")
                          + " used</span>")
        row.addWidget(text)
        if landmarks and algorithm == 'landmarks' and current == ag_landmarks.HUMAN:
            blood = QCheckBox("Whole blood")
            blood.setChecked(gp.get('sample') == ag_landmarks.WHOLE_BLOOD)
            blood.setToolTip(
                "Take the granulocytes of whole blood in: CD16+ cells are kept even when smaller "
                "than T cells, and cells high on side scatter without a marker get an outline of "
                "their own.")
            blood.toggled.connect(
                lambda on, n=g['gate_name']: self._on_scatter_param(
                    n, 'sample', ag_landmarks.WHOLE_BLOOD if on else None))
            row.addWidget(blood)

    def _on_landmark_species(self, gate_name: str, species: str):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        if not _set_landmarks(g, self.controller, species):
            g.setdefault('gate_param', {}).pop('landmarks', None)
        self._after_config_change(g)

    def _on_scatter_param(self, gate_name: str, key: str, value):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        gp = g.setdefault('gate_param', {})
        if value:
            gp[key] = value
        else:
            gp.pop(key, None)
        self._after_config_change(g)

    def _add_edge_density(self, row, g: dict):
        """Density fall-off of a 'cells' gate on each axis: a side is placed
        where the density falls below this fraction of the peak."""
        gp = g.get('gate_param') or {}
        for axis in ('x', 'y'):
            ch = g.get('gate_marker_x' if axis == 'x' else 'gate_marker_y')
            spin = block_wheel(DecadeSpinBox())
            spin.setKeyboardTracking(False)
            spin.setValue(float(gp.get(f'edge_density_{axis}',
                                       gp.get('edge_density', ag_core.DEFAULT_EDGE_DENSITY))))
            spin.setToolTip(f"Density fall-off on {ch}: the rectangle's {ch} sides (other than the "
                            "debris cut) are the outermost points where the density is still this "
                            f"fraction of its peak (default {ag_core.DEFAULT_EDGE_DENSITY:g} = "
                            f"{100 * ag_core.DEFAULT_EDGE_DENSITY:g}%). Smaller reaches further "
                            "out. The arrows step by factors of ten; type any other value.")
            spin.valueChanged.connect(
                lambda v, n=g['gate_name'], a=axis: self._on_edge_density(n, a, v))
            row.addWidget(QLabel(f"Fall-off {self._axis_label(ch)}:"))
            row.addWidget(spin)

    def _on_edge_density(self, gate_name: str, axis: str, value: float):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        g.setdefault('gate_param', {})[f'edge_density_{axis}'] = float(value)
        self._after_config_change(g)

    def _add_source_controls(self, row, g: dict, axis: str):
        """Source combo (and, for a reference population, its algorithm) of a
        replicated axis."""
        name = g['gate_name']
        gp = g.get('gate_param') or {}
        current = gp.get(f'replicate_{axis}') if isinstance(gp.get(f'replicate_{axis}'), dict) else None
        if self._anchor is _NO_ANCHOR:
            self._anchor = ag_core.anchor_population(self.state.gate_definitions)
        choices = ag_review.replicate_choices(self.state.gate_definitions, name, axis, self._anchor, g)
        source = block_wheel(QComboBox())
        source.setMinimumWidth(200)
        if not choices:
            source.addItem("(no gate on this channel or reference population)", None)
        else:
            source.addItem("— choose a source —", None)
        selected = 0
        for k, (label, src) in enumerate(choices, start=1):
            source.addItem(label, json.dumps(src, sort_keys=True))
            if current and (src.get('gate') == current.get('gate')
                            and src.get('population') == current.get('population')):
                selected = k
        source.setCurrentIndex(selected)
        source.setToolTip("Copy the threshold another gate has on this channel, or calculate "
                          "it on a reference population (mark one in the tree's right-click "
                          "menu).")
        source.currentIndexChanged.connect(
            lambda _i, n=name, a=axis, c=source: self._on_source(n, a, c.currentData()))
        row.addWidget(source)
        if current and current.get('population'):
            algo = algorithm_combo(list(ag_core.THRESHOLD_ALGORITHMS),
                                   current.get('algorithm') or 'tail', ag_core.algorithm_colour)
            algo.setToolTip("Algorithm that calculates the threshold on the reference population.")
            algo.currentTextChanged.connect(
                lambda a, n=name, ax=axis: self._on_source_algorithm(n, ax, a))
            row.addWidget(algo)
            if (current.get('algorithm') or 'tail') in ag_core.TAIL_ALGORITHMS:
                self._add_tail_fraction(row, g, axis)
            self._add_threshold_factor(row, g, axis)

    def _add_mixture_controls(self, row, g: dict, axis: str):
        """Components and cut of a 'mixture' axis: the threshold is where two
        of the Gaussian components cross, ordered by mean: the lowest and
        highest, the lowest two, or the highest two."""
        gp = g.get('gate_param') or {}
        suffix = f'_{axis}' if g.get('gate_type') == '2dsep' else ''
        spin = block_wheel(QSpinBox())
        spin.setRange(2, 6)
        spin.setKeyboardTracking(False)
        spin.setValue(int(gp.get(f'mixture_components{suffix}', gp.get('mixture_components', 2))))
        spin.setToolTip("Gaussian components fitted on this axis. With three, the cut chooses "
                        "which two cross at the threshold (e.g. a dim and a bright positive "
                        "population above the negative one).")
        cut = block_wheel(QComboBox())
        for value, text in MIXTURE_CUT_CHOICES:
            cut.addItem(text, value)
        cut.setCurrentIndex(max(cut.findData(gp.get(f'mixture_cut{suffix}',
                                                     gp.get('mixture_cut', 'outer'))), 0))
        cut.setToolTip(MIXTURE_CUT_TOOLTIP)
        name = g['gate_name']
        spin.valueChanged.connect(
            lambda v, n=name, k=f'mixture_components{suffix}': self._on_mixture_param(n, k, int(v)))
        cut.currentIndexChanged.connect(
            lambda _i, n=name, k=f'mixture_cut{suffix}', c=cut: self._on_mixture_param(
                n, k, c.currentData()))
        row.addWidget(QLabel("Components:"))
        row.addWidget(spin)
        row.addWidget(QLabel("Cut:"))
        row.addWidget(cut)

    def _on_mixture_param(self, gate_name: str, key: str, value):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        self._adopt_layout(g)
        gp = g.setdefault('gate_param', {})
        gp[key] = value
        # Components and cut are set together once either is chosen.
        pd = self._proposed_def(g)
        partner = key.replace('mixture_components', 'mixture_cut') if 'components' in key \
            else key.replace('mixture_cut', 'mixture_components')
        if partner not in gp and partner in (pd.get('gate_param') or {}):
            gp[partner] = pd['gate_param'][partner]
        self._after_config_change(g)

    def _add_tail_fraction(self, row, g: dict, axis: str):
        """Tail fraction of a 'tail' axis: the share of the mirrored negative
        population left above the threshold (smaller is stricter)."""
        suffix = f'_{axis}' if g.get('gate_type') == '2dsep' else ''
        own = ag_core.own_tail_fraction(g.get('gate_param'), suffix)
        spin = block_wheel(DecadeSpinBox())
        spin.setKeyboardTracking(False)
        spin.setValue(self._model_tail(g) if own is None else own)
        spin.setToolTip("Tail fraction: the share of the negative population left above the "
                        "threshold (0.0001 = 0.01%), taking that population as symmetric about "
                        "its peak; for positive_tail, the share of the positive population left "
                        "below it. Smaller is stricter. A sloped boundary traces this quantile of the negatives in "
                        "each slice, whatever the algorithm. A threshold follows the tail "
                        "strictness of the Train page until another value is set here. The arrows "
                        "step by factors of ten; type any other value.")
        spin.valueChanged.connect(
            lambda v, n=g['gate_name'], s=suffix: self._on_tail_fraction(n, s, v))
        row.addWidget(QLabel("Tail fraction:"))
        row.addWidget(spin)

    def _model_tail(self, g: dict) -> float:
        """The tail fraction of *g* without one of its own: the tail strictness
        for threshold gates, the default for the debris cut of a cells gate."""
        return self.state.tail_fraction if g.get('gate_type') in ag_core.THRESHOLD_TYPES \
            else ag_core.DEFAULT_TAIL_FRACTION

    def _on_tail_fraction(self, gate_name: str, suffix: str, value: float):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        self._adopt_layout(g)
        ag_core.set_own_tail_fraction(g.setdefault('gate_param', {}), suffix,
                                      None if value == self._model_tail(g) else float(value))
        self._after_config_change(g)

    def _add_threshold_factor(self, row, g: dict, axis: str):
        """Factor multiplying an axis's calculated threshold in raw units."""
        suffix = f'_{axis}' if g.get('gate_type') == '2dsep' else ''
        spin = block_wheel(_threshold_factor_spin(
            ag_core.threshold_factor(g.get('gate_param'), suffix)))
        spin.setKeyboardTracking(False)
        spin.valueChanged.connect(
            lambda v, n=g['gate_name'], k=f'threshold_factor{suffix}':
            self._on_threshold_factor(n, k, v))
        row.addWidget(QLabel("Factor:"))
        row.addWidget(spin)

    def _on_threshold_factor(self, gate_name: str, key: str, value: float):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        self._adopt_layout(g)
        gp = g.setdefault('gate_param', {})
        if key != 'threshold_factor' and 'threshold_factor' in gp:
            other = 'threshold_factor_y' if key.endswith('_x') else 'threshold_factor_x'
            gp.setdefault(other, gp.pop('threshold_factor'))
        _set_threshold_factor(gp, key, value)
        self._after_config_change(g)

    def _add_boundary_shape(self, row, g: dict, axis: str):
        """Shape of an axis's threshold: straight, or a tail curve along the
        other plot channel."""
        if g.get('gate_type') not in ag_core.THRESHOLD_TYPES:
            return
        other = ag_core.condition_channel(g, axis)
        if not other:
            return
        combo = block_wheel(QComboBox())
        for value, text in ((ag_core.BOUNDARY_STRAIGHT, 'Straight'),
                            (ag_core.BOUNDARY_SLOPED, 'Sloped')):
            combo.addItem(text, value)
        combo.setCurrentIndex(max(combo.findData(ag_core.boundary_shape(g, axis)), 0))
        combo.setToolTip(
            f"Straight: one threshold for every event. Sloped: a line along "
            f"{self._axis_label(other)} that follows the upper edge of the negatives, estimated in "
            "slices from the peak and lower half of each (the tail fraction sets how far out). It "
            "opens where spillover spread widens the negatives (the trumpet) and never falls "
            f"towards higher {self._axis_label(other)}. Except with tail, otsu, bimodal and "
            "kde_min it passes through the algorithm's straight threshold. Factor nudges the whole "
            "line. Negatives, main body, slices and events per slice are under Advanced "
            "parameters.")
        combo.currentIndexChanged.connect(
            lambda _i, n=g['gate_name'], k=ag_core.boundary_shape_key(g, axis), c=combo:
            self._on_boundary_shape(n, k, c.currentData()))
        row.addWidget(QLabel("Boundary:"))
        row.addWidget(combo)

    def _on_boundary_shape(self, gate_name: str, key: str, value: str):
        g = self.state.gate_by_name(gate_name)
        if g is None or not value:
            return
        self._adopt_layout(g)
        g.setdefault('gate_param', {})[key] = value
        self._after_config_change(g)

    _COPIES_TIP = "This gate copies another gate and has no settings of its own to hand on."

    def _feed_forward_button(self, g: dict) -> QWidget:
        """Give the same-named gates below this gate's population its
        configuration (see ag_review.feed_forward)."""
        btn = QPushButton("⇊")
        btn.setFixedWidth(28)
        btn.setStyleSheet("QPushButton { font-weight: bold; font-size: 14pt; }")
        btn.setFocusPolicy(Qt.NoFocus)
        copies = g.get('gate_type') == 'replicate'
        converted = not copies and g.get('algorithm') != ag_core.ALGORITHM_IMPORTED
        btn.setEnabled(converted)
        btn.setToolTip(
            f"Apply '{g['gate_name']}''s algorithm and settings to every gate of the same name "
            "below the population it is drawn on." if converted else
            self._COPIES_TIP if copies else
            "Convert this gate to trainable first; its settings can then be applied to the gates "
            "of the same name below its population.")
        btn.clicked.connect(lambda _c=False, n=g['gate_name']: self._feed_forward(n))
        return btn

    def _apply_named_button(self, g: dict) -> QWidget:
        """Give every gate of the same name, type and channels in the model
        this gate's configuration (see ag_review.feed_forward)."""
        btn = QPushButton("⇉")
        btn.setFixedWidth(28)
        btn.setStyleSheet("QPushButton { font-weight: bold; font-size: 14pt; }")
        btn.setFocusPolicy(Qt.NoFocus)
        copies = g.get('gate_type') == 'replicate'
        converted = not copies and g.get('algorithm') != ag_core.ALGORITHM_IMPORTED
        others = len(ag_review.sync_members(self.state.gate_definitions, g['gate_name'])) - 1
        btn.setEnabled(converted and others > 0)
        if copies:
            tip = self._COPIES_TIP
        elif not converted:
            tip = ("Convert this gate to trainable first; its settings can then be applied to "
                   "every gate of the same name.")
        elif others <= 0:
            tip = f"No other gate is named '{ag_review.name_group(g)}' on the same channels."
        else:
            tip = (f"Apply '{g['gate_name']}''s algorithm and settings to the {others} other "
                   f"gate(s) named '{ag_review.name_group(g)}' on the same channels, anywhere "
                   "in the model.")
        btn.setToolTip(tip)
        btn.clicked.connect(
            lambda _c=False, n=g['gate_name']: self._feed_forward(n, everywhere=True))
        return btn

    def _reuse_threshold_button(self, g: dict) -> QWidget:
        """Let gates chosen in a popup copy this gate's threshold (see
        _reuse_threshold)."""
        btn = QPushButton("⇶")
        btn.setFixedWidth(28)
        btn.setStyleSheet("QPushButton { font-weight: bold; font-size: 14pt; }")
        btn.setFocusPolicy(Qt.NoFocus)
        usable = (g.get('algorithm') != ag_core.ALGORITHM_IMPORTED
                  and g.get('gate_type') in ag_core.THRESHOLD_TYPES)
        btn.setEnabled(usable)
        btn.setToolTip(
            f"Choose gates that copy '{g['gate_name']}''s threshold instead of calculating their "
            "own: gates of the same name on other populations, or any gate on the same channel."
            if usable else self._COPIES_TIP if g.get('gate_type') == 'replicate' else
            "Only a converted threshold gate's threshold can be copied; convert this gate first.")
        btn.clicked.connect(lambda _c=False, n=g['gate_name']: self._reuse_threshold(n))
        return btn

    def _reuse_threshold(self, gate_name: str):
        """Let the gates chosen in ReuseThresholdDialog copy this gate's
        threshold (ag_review.reuse_threshold); their training is cleared."""
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        title = "Re-use threshold"
        candidates = ag_review.threshold_reuse_candidates(self.state.gate_definitions, gate_name)
        if not candidates:
            QMessageBox.information(self, title, f"No other threshold gate separates on the "
                                                 f"channel of '{gate_name}'.")
            return
        dlg = ReuseThresholdDialog(g, candidates, self._axis_label, self)
        if dlg.exec() != QDialog.Accepted:
            return
        targets = dlg.selected()
        if not targets:
            return
        saved = deepcopy(self.state.gate_definitions)
        changed = ag_review.reuse_threshold(self.state.gate_definitions, gate_name, targets)
        try:
            ag_core.ordered_gate_defs(self.state.gate_definitions)
        except ValueError:
            self.state.gate_definitions[:] = saved
            QMessageBox.warning(self, title, "Copying this threshold would make the gates depend "
                                             "on each other, so nothing was changed.")
            return
        self._untrain(changed)
        self.bus.statusMessage.emit(
            f"[Automated Gating] {len(changed)} gate(s) now copy '{gate_name}''s threshold."
            if changed else
            f"[Automated Gating] The ticked gates copy '{gate_name}''s threshold already.")
        self._update_sync_banner()
        self._after_change()

    def _feed_forward(self, gate_name: str, everywhere: bool = False):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        if everywhere:
            scope = {o['gate_name'] for o in self.state.gate_definitions}
            title, where = "Apply to all of this name", "in the model"
        else:
            scope = ag_review.gates_below_population(
                self.state.gate_definitions, g.get('parent_gate'), g.get('parent_popul') or 'root')
            title, where = "Apply downstream", f"below '{g.get('parent_popul') or 'root'}'"
        key = (ag_review.name_group(g), g.get('gate_type'), g.get('gate_marker_x'),
               g.get('gate_marker_y'))
        targets = [o['gate_name'] for o in self.state.gate_definitions
                   if o['gate_name'] in scope and o['gate_name'] != gate_name
                   and (ag_review.name_group(o), o.get('gate_type'), o.get('gate_marker_x'),
                        o.get('gate_marker_y')) == key]
        if not targets:
            QMessageBox.information(self, title,
                                    f"No other gate named '{ag_review.name_group(g)}' lies {where}.")
            return
        if not self._confirm(title,
                             f"Give {len(targets)} gate(s) named '{ag_review.name_group(g)}' {where} "
                             f"the algorithm and settings of '{gate_name}'? Their training is "
                             "cleared."):
            return
        saved = deepcopy(self.state.gate_definitions)
        changed, skipped = ag_review.feed_forward(self.state.gate_definitions, gate_name,
                                                  everywhere=everywhere)
        try:
            ag_core.ordered_gate_defs(self.state.gate_definitions)
        except ValueError:
            self.state.gate_definitions[:] = saved
            QMessageBox.warning(self, title, "These settings would make the gates' replicate "
                                             "sources depend on each other, so nothing was "
                                             "changed.")
            return
        self._untrain(changed)
        msg = f"[Automated Gating] Applied '{gate_name}''s settings to {len(changed)} gate(s) {where}."
        if skipped:
            msg += (f" {len(skipped)} were left alone because they would replicate from "
                    "themselves or a gate below them.")
        self.bus.statusMessage.emit(msg)
        self._update_sync_banner()
        self._after_change()

    def _delete_button(self, g: dict) -> QWidget:
        btn = QPushButton("−")
        btn.setFixedWidth(28)
        btn.setStyleSheet("QPushButton { color: #c00000; font-weight: bold; font-size: 16pt; }")
        btn.setToolTip(f"Delete '{g['gate_name']}' and the gates below it.")
        btn.setFocusPolicy(Qt.NoFocus)
        btn.clicked.connect(lambda _c=False, n=g['gate_name']: self._delete_gates([n]))
        return btn

    def _trainable_plot(self, g: dict, tile: int) -> QWidget:
        """Plot of one gate's trainable form."""
        name = g['gate_name']
        imported = g.get('algorithm') == ag_core.ALGORITHM_IMPORTED
        shown = self._with_origin(g)
        chans = [c for c in ag_core.plot_channels(shown) if c]
        trained = (not imported) and self.state.is_trained(name)
        adjusted = trained and any((e or {}).get('adjusted') for e in
                                   (self.state.trained_boundaries.get(name) or {}).values())
        caption = ("Adjusted" if adjusted else "Trained") if trained else (
            f"Calculated on {self._samples_text()}")
        plot = _ReviewPlot(chans, [shown], self.controller, tile, self, caption=caption,
                           transforms=self.tf.objects)
        plot._base_caption = caption
        plot.axisZoomed.connect(self._on_axis_zoomed)
        plot.gateEdited.connect(self._on_trainable_edited)
        self._connect_open(plot)
        plot.set_events(self._raw, self._mask)
        self._trainable.append((name, plot))
        return plot

    def _reference_sources(self, g: dict) -> list[tuple]:
        """[(source key, label)] of the populations a gate's replicated
        thresholds are calculated on: a reference population, or the parent
        of the gate whose threshold is copied; one per distinct source."""
        out = []
        pd = self._proposed_def(g)
        copied = pd.get('replicate_of')
        for src in [{'gate': copied}] if copied else ag_core.replicate_sources(pd).values():
            if not src:
                continue
            if src.get('gate'):
                key = ('gate', src['gate'])
                origin = self.state.gate_by_name(src['gate']) or {}
                label = origin.get('parent_popul') or 'root'
                if not copied:
                    label += f" (threshold of '{src['gate']}')"
            else:
                key = ('population', src['population'])
                gate, pop = ag_core.split_population_key(
                    src['population'], ag_core.gates_by_name(self.state.gate_definitions))
                meta = ((self.state.gate_by_name(gate) or {}).get('populations') or {}).get(pop)
                label = (meta or {}).get('label') or pop
            if key not in [k for k, _l in out]:
                out.append((key, label))
        return out

    def _reference_mask(self, key):
        """Rows of the review events in a replicate source's population, or None."""
        if self._result is None:
            return None
        kind, name = key
        if kind == 'gate':
            return self._result.parent_masks.get(name)
        return self._result.population_mask(*ag_core.split_population_key(name, self._result.masks))

    def _reference_plots(self, g: dict, tile: int) -> QWidget | None:
        """Below a replicating gate's trainable form: each population its
        replicated thresholds are calculated on, with the gate drawn on it.
        None when the gate replicates nothing or no source is gated."""
        refs = [(key, label, self._reference_mask(key))
                for key, label in self._reference_sources(g)]
        refs = [r for r in refs if r[2] is not None]
        if not refs:
            return None
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        shown = self._with_origin(g)
        chans = [c for c in ag_core.plot_channels(shown) if c]
        for key, label, mask in refs:
            plot = _ReviewPlot(chans, [shown], self.controller, tile, self,
                               caption=f"Reference: {label}", transforms=self.tf.objects)
            plot.axisZoomed.connect(self._on_axis_zoomed)
            self._connect_open(plot)
            plot.set_events(self._raw, mask)
            row.addWidget(plot)
            self._references.append((g['gate_name'], key, plot))
        return holder

    def _proposal(self, g: dict) -> dict:
        """The gate's trainable boundary on the review events' parent
        population: the trained boundary once trained, else calculated with
        its algorithm (cached until the events are gated again)."""
        name = g['gate_name']
        algo = self._trainable_algorithm(g)
        pd = self._proposed_def(g)
        if g.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
            # Trained, or calculated on these events when they were gated.
            boundary = deepcopy(self.state.trained_boundaries.get(name)
                                or self._result.boundaries.get(name)) or None
            key = (name, 'applied')
        else:
            key = (name, pd.get('gate_type'), pd.get('gate_marker_x'),
                   ag_review.sync_fingerprint(pd))
            boundary = None
        if key in self._proposals:
            return self._proposals[key]
        pnn = _experiment_channels(self.controller)
        index = {c: i for i, c in enumerate(pnn)}
        by_name = ag_core.gates_by_name(self.state.gate_definitions)
        eff = ag_core.effective_gate_def(pd, by_name)
        parent = self._data_t[self._mask] if self._mask is not None else self._data_t
        limits = self._axis_limits()
        if boundary is None:
            sample = parent
            if len(sample) > self._PROPOSAL_EVENTS:
                rng = np.random.default_rng(TRAINING_SEED)
                sample = sample[np.sort(rng.choice(len(sample), self._PROPOSAL_EVENTS, replace=False))]
            calc = ag_core.GateCalculator(limits, self.tf.objects)
            try:
                with ag_core.model_tail_fraction(self.state.tail_fraction):
                    resolved, reason = ag_core.resolve_replicates(
                        eff, self._data_t, index, self._result, by_name,
                        transforms=self.tf.objects, axis_limits=limits)
                    boundary = {} if resolved is None else calc.calculate(
                        sample, resolved, index, trained=self._result.boundaries, by_name=by_name)
                if resolved is None:
                    log.info("review: %s not calculated: %s", name, reason)
                else:
                    if calc.notes:
                        log.info("review: %s: %s", name, '; '.join(calc.notes))
            except Exception as exc:
                log.warning("review: %s could not be calculated with %s: %s", name, algo, exc)
                boundary = {}
        self._fallbacks.discard(name)
        status = (self._result.status.get(name) or {}) if self._result is not None else {}
        if (not boundary or status.get('source') == 'reference') and g.get('template'):
            # Not calculable yet (e.g. no replicate source): show the imported boundary.
            boundary = deepcopy(g['template'])
            eff = g
            self._fallbacks.add(name)
        if boundary and len(parent):
            tissue = self._tissue_of(self._mask)
            if algo not in (None, ag_core.ALGORITHM_IMPORTED) and name not in self._fallbacks:
                boundary = ag_outlines.add_outlines(eff, boundary, parent, index, tissue)
                if self._result is not None:
                    boundary, _note = ag_outlines.add_transitional(
                        eff, boundary, self._data_t, index, self._result, by_name, self._sample)
            masks = ag_core.population_masks(eff, boundary, parent, index, axis_limits=limits,
                                             tissue=tissue)
            for pop, m in masks.items():
                if pop in boundary:
                    boundary[pop]['fraction'] = float(m.mean())
        self._proposals[key] = boundary
        return boundary

    # -- changing gates ---------------------------------------------------------

    def _descendants(self, gate_name: str) -> set:
        return ag_review.descendants(self.state.gate_definitions, gate_name)

    def _untrain(self, names):
        """Training of the named gates, and of the gates below them, no
        longer applies."""
        for name in list(names):
            for n in {name} | self._descendants(name):
                self.state.trained_boundaries.pop(n, None)

    def _set_algorithm(self, g: dict, algorithm: str):
        """Change a gate's algorithm; its training and that of the gates
        below it no longer applies."""
        g['algorithm'] = algorithm
        self._untrain([g['gate_name']])

    def _sync(self, gate_name: str, quiet: bool = False) -> list[str]:
        """Bring the gates sharing *gate_name*'s imported name in line (see
        ag_review.apply_name_sync); returns the names changed."""
        changed, conflict = ag_review.apply_name_sync(self.state.gate_definitions, gate_name)
        self._untrain(changed)
        if changed and not quiet:
            self.bus.statusMessage.emit(
                f"[Automated Gating] {len(changed)} gate(s) named "
                f"'{ag_review.name_group(self.state.gate_by_name(gate_name))}' now use the same "
                "algorithm.")
        if conflict:
            self.bus.statusMessage.emit(
                "[Automated Gating] Conflicting algorithms chosen — identically named gates "
                f"will not be auto-updated ('{conflict}').")
        self._update_sync_banner()
        return changed

    def _update_sync_banner(self):
        conflicts = ag_review.sync_conflicts(self.state.gate_definitions)
        if conflicts:
            shown = ", ".join(f"'{c}'" for c in conflicts[:8])
            more = f" and {len(conflicts) - 8} more" if len(conflicts) > 8 else ''
            self.lbl_sync.setText("Conflicting algorithms chosen — identically named gates will "
                                  f"not be auto-updated: {shown}{more}.")
        self.lbl_sync.setVisible(bool(conflicts))

    def _on_axis_algorithm(self, gate_name: str, axis: str, algorithm: str):
        """An axis algorithm was chosen in a gate's controls."""
        g = self.state.gate_by_name(gate_name)
        if g is None or not algorithm:
            return
        self._adopt_layout(g)
        gp = g.setdefault('gate_param', {})
        imported = g.get('algorithm') == ag_core.ALGORITHM_IMPORTED
        two_d = g.get('gate_type') == '2dsep'
        if algorithm == 'mixture' and self._trainable_axes(g).get(axis) != 'mixture':
            # Choosing mixture starts from the default two components and
            # cut; settings left from an earlier mixture are dropped.
            suffix = f'_{axis}' if two_d else ''
            for key in ('mixture_components', 'mixture_cut'):
                gp.pop(f'{key}{suffix}', None)
        if two_d:
            # Each axis keeps its own algorithm when the other one changes;
            # while imported, choosing y leaves x to the proposal (fitted
            # with the y chosen).
            current = self._trainable_axes(g)
            for a in ('x', 'y') if not imported or axis == 'x' else ():
                gp.setdefault(f'algorithm_{a}', current.get(a))
        if axis == 'x':
            if imported:
                g['proposed_algorithm'] = algorithm
                g.pop('proposal_rule', None)
            else:
                g['algorithm'] = algorithm
            if two_d:
                gp['algorithm_x'] = algorithm
            if algorithm in ('landmarks', 'lymphocytes'):
                chosen = {'algorithm': algorithm, 'gate_param': gp}
                _set_landmarks(chosen, self.controller)
        else:
            gp['algorithm_y'] = algorithm
        if algorithm == ag_core.ALGORITHM_REPLICATE and not isinstance(gp.get(f'replicate_{axis}'), dict):
            gp[f'replicate_{axis}'] = None
        self._after_config_change(g)

    def _on_source(self, gate_name: str, axis: str, data):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        src = json.loads(data) if data else None
        self._adopt_proposal_sources(g)
        gp = g.setdefault('gate_param', {})
        old = gp.get(f'replicate_{axis}')
        if isinstance(old, dict) and src and src.get('population') and old.get('population') == src.get('population'):
            src = dict(old)
        gp[f'replicate_{axis}'] = src
        try:
            ag_core.ordered_gate_defs(self.state.gate_definitions)
        except ValueError:
            gp[f'replicate_{axis}'] = old
            QMessageBox.warning(self, "Replicate source",
                                "That source depends on this gate, so it cannot be used.")
            QTimer.singleShot(0, self._rebuild_plots)
            return
        origin = self.state.gate_by_name((src or {}).get('gate') or '')
        if origin is not None and origin.get('algorithm') == ag_core.ALGORITHM_IMPORTED \
                and self._confirm("Replicate source",
                                  f"'{origin['gate_name']}' still applies its shapes as drawn, so "
                                  "it has no threshold to copy. Convert it to its trainable form "
                                  "now?"):
            self._convert(origin['gate_name'])
            # A split replaces every gate definition with a copy.
            g = self.state.gate_by_name(gate_name) or g
        self._after_config_change(g)

    def _on_source_algorithm(self, gate_name: str, axis: str, algorithm: str):
        g = self.state.gate_by_name(gate_name)
        if g is not None:
            self._adopt_proposal_sources(g)
        src = ((g or {}).get('gate_param') or {}).get(f'replicate_{axis}')
        if g is None or not isinstance(src, dict):
            return
        src['algorithm'] = algorithm
        self._after_config_change(g)

    def _after_config_change(self, g: dict):
        """A gate's trainable configuration changed. A converted gate becomes
        the user's choice, is calculated again and brings its same-named
        gates along; an imported gate only shows the new proposal."""
        if g.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
            g['sync_origin'] = ag_review.SYNC_USER
            self._untrain([g['gate_name']])
            self._sync(g['gate_name'])
            self._regate()
        # The combo that sent this is rebuilt, so wait until it has returned.
        QTimer.singleShot(0, self._rebuild_plots)
        self.gatesChanged.emit()
        self.templatesChanged.emit()

    def _convert(self, gate_name: str):
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        if self._gate_evidence(g).get('split'):
            made = self._split_imported([gate_name])
            if not made:
                return
            self._regate(self._needed_gates() | set(made))
            for name in made:
                new = self.state.gate_by_name(name)
                if new is not None and self._convert_one(new):
                    new['sync_origin'] = ag_review.SYNC_USER
            self.bus.statusMessage.emit(
                f"[Automated Gating] Split '{gate_name}' into "
                + ", ".join(f"'{n}'" for n in made) + "; train to calculate them.")
            self._structure_changed()
            return
        algorithm = self._convert_one(g)
        if not algorithm:
            return
        g['sync_origin'] = ag_review.SYNC_USER
        changed = self._sync(gate_name, quiet=True)
        tail = f" {len(changed)} gate(s) with the same name follow it." if changed else ''
        self.bus.statusMessage.emit(
            f"[Automated Gating] '{gate_name}' now uses '{algorithm}'; train to calculate "
            f"it.{tail}")
        self._after_change()

    def _convert_one(self, g: dict) -> str | None:
        """Make an imported gate the trainable gate it converts to (see
        ag_review.proposed_definition); returns its algorithm, or None when
        it has none."""
        if not self._trainable_algorithm(g):
            return None
        ag_review.apply_conversion(g, self._proposed_def(g))
        self._untrain([g['gate_name']])
        return g.get('algorithm')

    def _split_imported(self, names) -> list[str]:
        """Split the named imported 2dsep gates into sequential 1dsep gates
        as the review sample proposes (ag_review.split_steps), keeping their
        shapes as drawn; returns the names of the new gates."""
        made = []
        for name in names:
            g = self.state.gate_by_name(name)
            steps = self._gate_evidence(g).get('split') if g is not None else None
            if not steps:
                continue
            labels = {st['channel']: self._axis_label(st['channel']) for st in steps}
            stale = {name} | self._descendants(name)
            try:
                defs, new = ag_review.split_2dsep(self.state.gate_definitions, name, steps,
                                                  names=labels, keep_drawn=True)
            except ValueError as exc:
                self.bus.statusMessage.emit(f"[Automated Gating] '{name}' was not split: {exc}")
                continue
            self.state.gate_definitions = defs
            moved, cleared = ag_review.repoint_split_sources(defs, name, new)
            for n in stale:
                self.state.trained_boundaries.pop(n, None)
            self._untrain(set(moved) | set(cleared))
            self.state.algorithm_recommendations.pop(name, None)
            if cleared:
                self.bus.statusMessage.emit(
                    f"[Automated Gating] '{name}' was split; choose a new replicate source for "
                    + ", ".join(f"'{n}'" for n in cleared) + ".")
            made += new
        return made

    def _on_convert_all(self):
        """Convert every gate still as drawn to its proposed form (splitting
        the 2dsep gates the review sample proposes to split first), except
        those whose trainable form holds other cells (_poor_conversions),
        which stay as drawn and are flagged. The review events' evidence for every gate is gathered in a worker
        first. Bulk conversions are not the user's choice for a gate, so
        same-named gates the user did set bring them in line."""
        if self._evidence_worker is not None:
            self._evidence_worker.abort()
            return
        pending = [g for g in self.state.gate_definitions
                   if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED]
        if not pending:
            return
        ans = QMessageBox.question(
            self, "Convert all to trainable",
            f"Convert {len(pending)} gate(s) that still apply their shapes as drawn to their "
            "proposed algorithms?")
        if ans != QMessageBox.Yes:
            return
        if self._data_t is None:
            self._finish_convert_all()
            return
        everything = {g['gate_name'] for g in self.state.gate_definitions}
        if not everything <= self._gated:
            # The proposals need every gate gated on the review events.
            from PySide6.QtWidgets import QApplication
            # Gating the rest leaves the evidence gathered so far valid.
            kept = dict(self._evidence)
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._regate(everything)
            finally:
                QApplication.restoreOverrideCursor()
            self._evidence.update(kept)
        jobs = [deepcopy(g) for g in pending if g['gate_name'] in self._result.parent_masks
                and 'agreements' not in self._evidence.get(ag_review.evidence_key(g), {})]
        if not jobs:
            self._finish_convert_all()
            return
        worker = _EvidenceWorker(
            jobs, self._evidence_gatherer(deepcopy(self.state.gate_definitions)), parent=self)
        worker.progress.connect(lambda done, total: self.lbl_status.setText(
            f"Convert all: checking {done} of {total} gate(s) on {self._samples_text()} … "
            "(click Convert all again to stop)"))
        worker.finished.connect(self._on_evidence_ready)
        self._evidence_worker = worker
        self.lbl_status.setText(f"Convert all: checking {len(jobs)} gate(s) on "
                                f"{self._samples_text()} …")
        worker.start()

    def _on_evidence_ready(self, ok: bool, message: str, evidence: object):
        self._evidence_worker = None
        if not ok:
            self.lbl_status.setText(f"Convert all stopped: {message}")
            return
        self._evidence.update(evidence or {})
        self._finish_convert_all()

    def _poor_conversions(self, gates: list[dict]) -> dict:
        """{gate: flag} of the imported *gates* whose trainable form shares too
        few cells with the shapes as drawn (ag_review.worst_agreement)."""
        if self._data_t is None:
            return {}
        gathered = self._evidence_gatherer(self.state.gate_definitions)
        flags = {}
        for g in gates:
            pop, share = ag_review.worst_agreement(gathered.agreements(g))
            if pop is not None:
                flags[g['gate_name']] = {
                    'shift': None, 'fraction': None, 'agreement': share,
                    'message': f"Kept as drawn: the trainable form shares only {100 * share:.0f}% "
                               f"of '{pop}'."}
        return flags

    def _finish_convert_all(self):
        pending = [g for g in self.state.gate_definitions
                   if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED]
        kept_drawn = self._poor_conversions(pending)
        for g in pending:
            self.state.conversion_flags.pop(g['gate_name'], None)
        self.state.conversion_flags.update(kept_drawn)
        pending = [g for g in pending if g['gate_name'] not in kept_drawn]
        made = self._split_imported([g['gate_name'] for g in pending
                                     if self._gate_evidence(g).get('split')])
        if made and self._data_t is not None:
            # Gating again only adds the new gates; the others' evidence holds.
            kept = dict(self._evidence)
            self._regate({g['gate_name'] for g in self.state.gate_definitions})
            self._evidence.update(kept)
        converted = 0
        for g in [g for g in self.state.gate_definitions
                  if g.get('algorithm') == ag_core.ALGORITHM_IMPORTED
                  and g['gate_name'] not in kept_drawn]:
            if not self._convert_one(g):
                continue
            g['sync_origin'] = ag_review.SYNC_AUTO
            converted += 1
        followed = 0
        for g in self.state.gate_definitions:
            if g.get('sync_origin') not in (ag_review.SYNC_AUTO, ag_review.SYNC_DRAWN) \
                    and g.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
                followed += len(self._sync(g['gate_name'], quiet=True))
        tail = f" {followed} follow a same-named gate you set." if followed else ''
        split = f" Split {len(made)} new gate(s) from 2dsep gates." if made else ''
        self.bus.statusMessage.emit(
            f"[Automated Gating] Converted {converted} gate(s) to their proposed "
            f"algorithms; train to calculate them.{split}{tail}")
        self.btn_convert_all.setEnabled(bool(kept_drawn))
        self.lbl_flag.setText(
            f"{len(kept_drawn)} gate(s) kept as drawn because the converted gate held other "
            "cells. Show: Flagged conversions lists them." if kept_drawn else '')
        if made:
            self._structure_changed()
        else:
            self._after_change()

    def _use_drawn(self, gate_name: str):
        g = self.state.gate_by_name(gate_name)
        if g is None or not ag_review.has_drawn_shape(g):
            return
        if g.get('algorithm') in ag_review.trainable_algorithms(g):
            g['proposed_algorithm'] = g['algorithm']
        self._set_algorithm(g, ag_core.ALGORITHM_IMPORTED)
        g['sync_origin'] = ag_review.SYNC_DRAWN
        self._update_sync_banner()
        self._after_change()

    def _after_change(self):
        self._regate()
        # The button that sent this is rebuilt, so wait until it has returned.
        QTimer.singleShot(0, self._rebuild_plots)
        self.gatesChanged.emit()
        self.templatesChanged.emit()

    def _on_update(self):
        """Calculate the shown gates again on the review sample."""
        if self._data_t is None:
            self._ensure_sample()
            return
        if self._data_signature != self._transform_signature():
            self._transform_events()
        self._regate()
        self._rebuild_plots()

    def _on_axis_zoomed(self, channel: str, before):
        """An axis of a review plot was dragged.

        A change of the transform itself (*before* holds its earlier
        parameters) converts the model's boundaries (through
        ``transformChanged``) and the boundaries on show, transforms that
        channel's events again and gates again once the drag has stopped.
        The plots using the channel are redrawn at once.
        """
        if before is not None:
            tr = self.tf.objects.get(channel)
            after = ag_core.transform_params(tr) if tr is not None else None
            self.transformChanged.emit(channel, before)
            self._remap_shown(channel, before, after)
            self._retransform_channel(channel)
            self._regate_timer.start()
        for plot in self._plots + [p for _n, p in self._trainable]:
            if isinstance(plot, _ReviewPlot) and channel in plot.channels:
                plot.set_events(self._raw, self._mask)
        for _name, key, plot in self._references:
            mask = self._reference_mask(key)
            if channel in plot.channels and mask is not None:
                plot.set_events(self._raw, mask)
        self._redraw_overlays(channel)

    def _remap_shown(self, channel: str, before: dict, after: dict | None):
        """Convert the applied and proposed boundaries on *channel* to its new
        transform, so they are drawn in place until the events are gated again."""
        if not after or self._result is None:
            return
        defs = self.state.gate_definitions
        names = ag_core.gates_on_channel(defs, self._result.boundaries, channel)
        src, dst = {channel: before}, {channel: after}
        applied = {n: self._result.boundaries[n] for n in names if n in self._result.boundaries}
        if applied:
            converted, _ = ag_core.remap_boundaries(defs, applied, src, dst, points_per_edge=1)
            self._result.boundaries.update(converted)
        for key, boundary in list(self._proposals.items()):
            if key[0] in names and boundary:
                converted, _ = ag_core.remap_boundaries(defs, {key[0]: boundary}, src, dst,
                                                        points_per_edge=1)
                self._proposals[key] = converted[key[0]]

    def _label_texts(self, gate_def: dict, boundary: dict, compare: bool = True) -> dict:
        """{(gate, pop): (text, alert)} for the populations worth labelling;
        *compare* False leaves out the fractions recorded at import."""
        src = gate_def.get('source') or {}
        shown = set((src.get('populations') or {}).keys()) or set(boundary)
        single = self._single_review_key()
        compare = compare and single is not None and ag_review.matches_import_sample(gate_def, single)
        out = {}
        for pop, entry in boundary.items():
            if pop not in shown:
                continue
            frac = entry.get('fraction')
            if frac is None:
                continue
            label = entry.get('label', pop)
            text = f"{label}\n{frac * 100:.1f}%"
            alert = False
            ref = ag_review.imported_fraction(gate_def, pop) if compare else None
            if ref is not None:
                alert = ag_review.fraction_discrepancy(frac, ref)
                text = f"{label}\n{frac * 100:.1f}% (import {ref * 100:.1f}%)"
            out[(gate_def['gate_name'], pop)] = (text, alert)
        return out

    def _drawn_boundary(self, g: dict) -> dict:
        """A gate's boundary for the left-hand plot: its shapes as drawn, with
        their fractions of the parent on these events, else its boundary as
        applied."""
        name = g['gate_name']
        applied = self._result.boundaries.get(name) or {}
        template = g.get('template') or {}
        if not ag_core.is_shape_boundary(template):
            return applied or template
        if ag_core.is_shape_boundary(applied):
            return applied
        out = deepcopy(template)
        pnn = _experiment_channels(self.controller)
        mask = self._result.parent_masks.get(name)
        if mask is None:
            mask = self._mask
        parent = self._data_t[mask] if mask is not None else self._data_t
        if len(parent):
            masks = ag_core.population_masks(g, out, parent, {c: i for i, c in enumerate(pnn)},
                                             axis_limits=self._axis_limits(),
                                             tissue=self._tissue_of(mask))
            for pop, m in masks.items():
                out[pop]['fraction'] = float(m.mean())
        return out

    def _redraw_overlays(self, channel: str | None = None, only: set | None = None):
        """Draw the boundaries on the plots (only those using *channel* when
        one is given, and only the plots whose ids are in *only* when that
        is given)."""
        if self._result is None:
            return
        editing = self.chk_edit.isChecked()
        by_plot = {id(plot) for _name, plot in self._trainable}
        for plot in self._plots:
            if not isinstance(plot, _ReviewPlot) or id(plot) in by_plot:
                continue
            if only is not None and id(plot) not in only:
                continue
            if channel is not None and channel not in plot.channels:
                continue
            boundaries, texts, editable = {}, {}, set()
            for g in plot.gates:
                name = g['gate_name']
                boundary = self._drawn_boundary(g)
                boundaries[name] = boundary
                texts.update(self._label_texts(g, boundary))
                if editing and g.get('template') and not g.get('replicate_of') \
                        and g.get('algorithm') == ag_core.ALGORITHM_IMPORTED:
                    editable.add(name)
            plot.draw_overlays(boundaries, texts, editable)
        for name, plot in self._trainable:
            if only is not None and id(plot) not in only:
                continue
            if channel is not None and channel not in plot.channels:
                continue
            g = self.state.gate_by_name(name)
            if g is None:
                continue
            boundary = self._proposal(g)
            shown = g if name in self._fallbacks else self._proposed_def(g)
            # The plot edits a copy whose shapes are the boundary shown.
            plot.gates = [dict(shown, template=deepcopy(boundary or {}))]
            fallback = name in self._fallbacks
            editable = {name} if editing and boundary and not fallback and \
                g.get('gate_type') != 'replicate' and \
                g.get('algorithm') != ag_core.ALGORITHM_IMPORTED else set()
            plot.caption = ("Not calculated (choose a replicate source): imported boundary"
                            if fallback else getattr(plot, '_base_caption', plot.caption))
            colour = _REVIEW_ALERT if fallback else self._algorithm_colours(g)
            plot.draw_overlays({name: boundary}, self._label_texts(g, boundary), editable,
                               colours={name: colour})
        self._redraw_references(channel, only)

    def _redraw_references(self, channel: str | None = None, only: set | None = None):
        """Draw each replicating gate on its reference populations, labelled
        with their fractions there (only the plots whose ids are in *only*
        when that is given)."""
        if not self._references:
            return
        pnn = _experiment_channels(self.controller)
        index = {c: i for i, c in enumerate(pnn)}
        by_name = ag_core.gates_by_name(self.state.gate_definitions)
        for name, key, plot in self._references:
            if only is not None and id(plot) not in only:
                continue
            if channel is not None and channel not in plot.channels:
                continue
            g = by_name.get(name)
            mask = self._reference_mask(key)
            boundary = deepcopy(self._proposal(g) or {}) if g is not None else {}
            if g is None or mask is None or name in self._fallbacks or not boundary:
                plot.draw_overlays({}, {}, set())
                continue
            shown = self._proposed_def(g)
            events = self._data_t[mask]
            for entry in boundary.values():
                entry.pop('fraction', None)
            if len(events):
                eff = ag_core.effective_gate_def(shown, by_name)
                masks = ag_core.population_masks(eff, boundary, events, index,
                                                 axis_limits=self._axis_limits(),
                                                 tissue=self._tissue_of(mask))
                for pop, m in masks.items():
                    if pop in boundary:
                        boundary[pop]['fraction'] = float(m.mean())
            plot.gates = [dict(shown, template=deepcopy(boundary))]
            plot.draw_overlays({name: boundary}, self._label_texts(g, boundary, compare=False),
                               set(), colours={name: self._algorithm_colours(g)})

    def _algorithm_colours(self, g: dict):
        """Colour of a gate's trainable boundary: its algorithm's, per axis
        for a 2dsep gate."""
        algo = self._trainable_algorithm(g)
        if self._proposed_def(g).get('gate_type') == '2dsep':
            axes = self._trainable_axes(g)
            return {'x': ag_core.algorithm_colour(axes.get('x') or algo),
                    'y': ag_core.algorithm_colour(axes.get('y') or algo)}
        return ag_core.algorithm_colour(algo)

    # -- conversion flags ----------------------------------------------------

    def _on_flag_clicked(self):
        if self._flag_worker is not None:
            self._flag_worker.abort()
            return
        if self._data_t is None:
            self.lbl_flag.setText("Load the review sample first.")
            return
        worker = _FlagWorker(deepcopy(self.state.gate_definitions),
                             deepcopy(self.state.trained_boundaries), np.array(self._data_t),
                             _experiment_channels(self.controller), self._axis_limits(),
                             dict(self.state.algorithm_recommendations),
                             self.sb_flag_shift.value(), self.sb_flag_fraction.value() / 100.0,
                             zeros=self._zeros(), transforms=dict(self.tf.objects),
                             antigens=self._antigens(), species=self.state.species or None,
                             found=self._evidence, tail_fraction=self.state.tail_fraction,
                             parent=self)
        worker.progress.connect(lambda done, total: self.lbl_flag.setText(
            f"Checking {done} of {total} gate(s) … (click again to stop)"))
        worker.finished.connect(self._on_flags_ready)
        self._flag_worker = worker
        self.btn_flag.setText("Stop checking")
        self.lbl_flag.setText("Checking …")
        worker.start()

    def _on_flags_ready(self, ok: bool, message: str, flags: object):
        self._flag_worker = None
        self.btn_flag.setText("Flag conversions")
        if not ok:
            self.lbl_flag.setText(message)
            return
        self.state.conversion_flags = dict(flags or {})
        n = len(self.state.conversion_flags)
        self.lbl_flag.setText(f"{n} gate(s) flagged on {self._samples_text()}."
                              + (" Show: Flagged conversions lists them." if n else ''))
        self._mark_flags()
        self._apply_tree_filter()
        self.gatesChanged.emit()
        self.templatesChanged.emit()

    def _on_overlap_clicked(self):
        if self._overlap_worker is not None:
            self._overlap_worker.abort()
            return
        if self._data_t is None:
            self.lbl_overlap.setText("Load the review sample first.")
            return
        worker = _OverlapWorker(deepcopy(self.state.gate_definitions),
                                deepcopy(self.state.trained_boundaries), np.array(self._data_t),
                                _experiment_channels(self.controller), self._axis_limits(),
                                self.sb_overlap.value() / 100.0,
                                transforms=dict(self.tf.objects),
                                tail_fraction=self.state.tail_fraction, parent=self)
        worker.finished.connect(self._on_overlaps_ready)
        self._overlap_worker = worker
        self.btn_overlap.setText("Stop checking")
        self.lbl_overlap.setText("Checking …")
        worker.start()

    def _on_overlaps_ready(self, ok: bool, message: str, flags: object):
        self._overlap_worker = None
        self.btn_overlap.setText("Flag overlaps")
        if not ok:
            self.lbl_overlap.setText(message)
            return
        self.state.overlap_flags = dict(flags or {})
        n = len(self.state.overlap_flags)
        self.lbl_overlap.setText(f"{n} gate(s) flagged on {self._samples_text()}."
                                 + (" Show: Overlapping gates lists them." if n else ''))
        self._mark_flags()
        self._apply_tree_filter()
        self.gatesChanged.emit()
        self.templatesChanged.emit()

    def _on_edit_toggled(self, on: bool):
        self._redraw_overlays()
        if on and self._result is not None:
            gate, pop = self._selected()
            groups = ag_review.daughter_groups(self.state.gate_definitions, gate, pop)
            self.bus.statusMessage.emit(f"[Automated Gating] {self._edit_hint(groups)}")

    # -- editing ------------------------------------------------------------

    def _apply_template(self, gate_name: str, entries: dict):
        gate = self.state.gate_by_name(gate_name)
        if gate is None:
            return
        gate['template'] = entries
        self._untrain([gate_name])

    def _on_gate_edited(self, gate_name: str, entries: dict):
        self._apply_template(gate_name, entries)
        QTimer.singleShot(0, self._after_edit)
        self.bus.statusMessage.emit(
            f"[Automated Gating] Adjusted '{gate_name}'. Train again to apply it to the training samples.")

    def _on_trainable_edited(self, gate_name: str, entries: dict):
        """A converted gate's boundary was moved: keep it as the gate's
        boundary, marked as adjusted, until the gate is trained again."""
        g = self.state.gate_by_name(gate_name)
        if g is None or not entries:
            return
        clean = {}
        for pop, entry in entries.items():
            e = {k: v for k, v in entry.items() if k not in ('fraction', 'n_events')}
            e['adjusted'] = True
            clean[pop] = e
        for name in self._descendants(gate_name):
            self.state.trained_boundaries.pop(name, None)
        self.state.trained_boundaries[gate_name] = clean
        QTimer.singleShot(0, self._after_edit)
        self.bus.statusMessage.emit(
            f"[Automated Gating] Adjusted '{gate_name}' by hand; training it again "
            "replaces the adjustment.")

    def _after_edit(self):
        self._regate()
        self._redraw_overlays()
        self._mark_flags()
        self.templatesChanged.emit()

    def _on_reset(self):
        gate, pop = self._selected()
        changed = False
        for group in ag_review.daughter_groups(self.state.gate_definitions, gate, pop):
            for g in group['gates']:
                original = ag_review.reset_template(g)
                if original:
                    self._apply_template(g['gate_name'], original)
                    changed = True
        if changed:
            self._after_edit()

    # -- hierarchy tree menu ---------------------------------------------------

    def _node_gates(self, nodes) -> list[str]:
        """The gates that make the given populations (the root has none)."""
        out = []
        for gate, _pop in nodes:
            if gate and gate not in out and self.state.gate_by_name(gate) is not None:
                out.append(gate)
        return out

    def _on_tree_menu(self, pos):
        clicked = self.pop_tree.population_at(pos)
        nodes = self.pop_tree.selected_populations()
        if clicked is not None and clicked not in nodes:
            self.pop_tree.select_population(*clicked)
            nodes = [clicked]
        gates = self._node_gates(nodes)
        menu = QMenu(self.pop_tree)
        one = gates[0] if len(gates) == 1 else None
        act_edit = menu.addAction(f"Edit gate '{one}'…" if one else "Edit gate…")
        act_params = menu.addAction(f"Advanced parameters of '{one}'…" if one
                                    else "Advanced parameters…")
        act_edit.setEnabled(one is not None)
        act_params.setEnabled(one is not None)
        menu.addSeparator()
        act_copy = menu.addAction("Copy gate")
        act_branch = menu.addAction("Copy gating branch")
        act_paste = menu.addAction(
            f"Paste ({len(self._clipboard)} gate{'s' if len(self._clipboard) != 1 else ''})"
            if self._clipboard else "Paste")
        menu.addSeparator()
        act_del_gate = menu.addAction("Delete gate…")
        act_del_pop = menu.addAction("Delete population…")
        menu.addSeparator()
        act_ref = menu.addAction("Use as reference population")
        act_ref.setCheckable(True)
        act_anchor = menu.addAction("Use as anchor population")
        act_anchor.setCheckable(True)
        for a in (act_copy, act_branch, act_del_gate):
            a.setEnabled(bool(gates))
        act_paste.setEnabled(bool(self._clipboard) and bool(nodes))
        single = nodes[0] if len(nodes) == 1 and nodes[0][0] else None
        act_del_pop.setEnabled(bool(nodes) and all(n[0] for n in nodes))
        act_ref.setEnabled(single is not None)
        act_anchor.setEnabled(single is not None)
        if single is not None:
            meta = ((self.state.gate_by_name(single[0]) or {}).get('populations') or {}).get(single[1]) or {}
            act_ref.setChecked(bool(meta.get('reference')))
            act_anchor.setChecked(bool(meta.get(ag_core.ANCHOR_FLAG)))
        if one is not None:
            act_edit.triggered.connect(lambda: self.editRequested.emit(one))
            act_params.triggered.connect(lambda: self._edit_params(one))
        act_copy.triggered.connect(lambda: self._copy(gates, branch=False))
        act_branch.triggered.connect(lambda: self._copy(gates, branch=True))
        act_paste.triggered.connect(lambda: self._paste(nodes))
        act_del_gate.triggered.connect(lambda: self._delete_gates(gates))
        act_del_pop.triggered.connect(lambda: self._delete_populations(nodes))
        if single is not None:
            act_ref.triggered.connect(lambda on: self._set_reference(single, on))
            act_anchor.triggered.connect(lambda on: self._set_anchor(single, on))
        menu.exec(self.pop_tree.viewport().mapToGlobal(pos))

    def _edit_params(self, gate_name: str):
        """Edit a gate's advanced parameters; a change counts as a change of
        its configuration."""
        g = self.state.gate_by_name(gate_name)
        if g is None:
            return
        # What OK writes with nothing changed (the dialog fills in defaults).
        probe = deepcopy(g)
        GateParamDialog(probe, tail_fraction=self.state.tail_fraction).accept()
        before = json.dumps(probe.get('gate_param') or {}, sort_keys=True, default=str)
        dialog = GateParamDialog(g, parent=self, tail_fraction=self.state.tail_fraction)
        if dialog.exec() != QDialog.Accepted:
            return
        if json.dumps(g.get('gate_param') or {}, sort_keys=True, default=str) == before:
            return
        self._proposals = {}
        self._evidence = {}
        self._after_config_change(g)

    def gate_edited(self, old_name: str, new_name: str):
        """A gate was edited in the gate editor from the tree's menu: keep
        the population on show (under the gate's new name) and refresh."""
        gate, pop = self._selected()
        if old_name != new_name and gate == old_name:
            self.combo_pop.setItemData(self.combo_pop.currentIndex(),
                                       _pop_key_text(new_name, pop))
        self._structure_changed()

    def _copy(self, gates: list[str], branch: bool):
        self._clipboard = ag_review.copy_gates(self.state.gate_definitions, gates, branch=branch)
        self._clipboard_branch = branch
        what = "branch(es)" if branch else "gate(s)"
        self.bus.statusMessage.emit(
            f"[Automated Gating] Copied {len(gates)} {what} ({len(self._clipboard)} gates). "
            "Right-click a population and Paste to add them there.")

    def _paste(self, nodes):
        if not self._clipboard:
            return
        defs = self.state.gate_definitions
        added = []
        try:
            for gate, pop in nodes:
                defs, names = ag_review.paste_gates(defs, self._clipboard, gate or None, pop)
                added += names
        except ValueError as exc:
            QMessageBox.warning(self, "Paste", f"The gates could not be pasted: {exc}")
            return
        self.state.gate_definitions = defs
        for name in added:
            g = self.state.gate_by_name(name)
            if g is not None and g.get('algorithm') != ag_core.ALGORITHM_IMPORTED:
                g['sync_origin'] = ag_review.SYNC_AUTO
            self._sync(name, quiet=True)
        self.bus.statusMessage.emit(
            f"[Automated Gating] Pasted {len(added)} gate(s) onto {len(nodes)} "
            "population(s); train to calculate them.")
        self._structure_changed()

    def _confirm(self, title: str, text: str) -> bool:
        return QMessageBox.question(self, title, text) == QMessageBox.Yes

    def _delete_gates(self, gates: list[str]):
        if not gates:
            return
        below = set()
        for name in gates:
            below |= self._descendants(name)
        below -= set(gates)
        names = ", ".join(f"'{n}'" for n in gates[:5]) + (" …" if len(gates) > 5 else '')
        extra = f" and the {len(below)} gate(s) below" if below else ''
        if not self._confirm("Delete gate", f"Delete {names}{extra}? This cannot be undone."):
            return
        defs, removed, orphaned = ag_review.delete_gates(self.state.gate_definitions, gates)
        self._finish_delete(defs, removed, orphaned)

    def _delete_populations(self, nodes):
        nodes = [n for n in nodes if n[0]]
        if not nodes:
            return
        labels = ", ".join(f"'{p}' of '{g}'" for g, p in nodes[:4]) + (" …" if len(nodes) > 4 else '')
        if not self._confirm("Delete population",
                             f"Delete {labels} and the gates drawn on "
                             f"{'it' if len(nodes) == 1 else 'them'}? This cannot be undone."):
            return
        defs, removed, orphaned = self.state.gate_definitions, [], []
        for gate, pop in nodes:
            defs, gone, lost = ag_review.delete_population(defs, gate, pop)
            removed += gone
            orphaned += [n for n in lost if n not in orphaned]
        self._finish_delete(defs, removed, orphaned)

    def _finish_delete(self, defs, removed, orphaned):
        self.state.gate_definitions = defs
        for name in removed:
            self.state.trained_boundaries.pop(name, None)
            self.state.algorithm_recommendations.pop(name, None)
        msg = f"[Automated Gating] Deleted {len(removed)} gate(s)."
        if orphaned:
            msg += (" These replicated a deleted gate and need a new source: "
                    + ", ".join(f"'{n}'" for n in orphaned[:6]) + ".")
        self.bus.statusMessage.emit(msg)
        self._structure_changed()

    def _set_reference(self, node, on: bool):
        g = self.state.gate_by_name(node[0])
        if g is None or node[1] not in (g.get('populations') or {}):
            return
        meta = g['populations'][node[1]]
        if on:
            meta['reference'] = True
        else:
            meta.pop('reference', None)
        self.bus.statusMessage.emit(
            f"[Automated Gating] '{node[1]}' is {'now' if on else 'no longer'} a reference "
            "population for replicated thresholds.")
        self._structure_changed()

    def _set_anchor(self, node, on: bool):
        """Mark a population as the anchor (the default reference of
        replicated thresholds; one at a time), or return to the automatic
        anchor (ag_core.anchor_population)."""
        g = self.state.gate_by_name(node[0])
        if g is None or node[1] not in (g.get('populations') or {}):
            return
        for other in self.state.gate_definitions:
            for meta in (other.get('populations') or {}).values():
                if isinstance(meta, dict):
                    meta.pop(ag_core.ANCHOR_FLAG, None)
        if on:
            g['populations'][node[1]][ag_core.ANCHOR_FLAG] = True
        anchor = ag_core.anchor_population(self.state.gate_definitions)
        shown = (ag_core.split_population_key(
            anchor, ag_core.gates_by_name(self.state.gate_definitions))[1] if anchor else 'none')
        self.bus.statusMessage.emit(
            f"[Automated Gating] Anchor population: '{shown}'"
            + ("" if on else " (automatic)") + ".")
        self._evidence = {}
        self._proposals = {}
        self._anchor = _NO_ANCHOR
        self._structure_changed()

    def _structure_changed(self):
        """The hierarchy changed: renumber, refresh the pickers and plots."""
        for k, d in enumerate(ag_core.ordered_gate_defs(self.state.gate_definitions), start=1):
            d['gate_number'] = k
        self._gated = set()
        self._anchor = _NO_ANCHOR
        self.refresh()
        self.gatesChanged.emit()
        self.templatesChanged.emit()


_SUMMARY_COLUMN_HELP = {
    'Gate name': 'Name of the gate.',
    'Type': 'Kind of gate: singlets, one threshold (1dsep), two thresholds (2dsep), a drawn shape (free) or a copy of '
            'another gate (replicate).',
    'Algorithm': 'How the boundary was found from the training data.',
    'Populations': 'The populations the gate gives.',
    'Status': 'Trained: its boundary has been calculated and is saved with the model. Untrained: it cannot be applied '
              'to samples yet.',
}


class ExportTab(QWidget):
    """Export tab.

    Gate summary, model metadata, and Save of ``.agmodel`` files (format 2:
    gates, trained boundaries, the builder's transforms, training samples
    with their AF assignments and QC state, and how each gate is applied).
    Saved models are loaded on the Import/Setup tab.

    application : callable -> the model's ``application`` block (per-gate
                  fixed/recalculate modes and drift settings, set on the Run
                  page).
    """

    def __init__(self, state: GatingModelState, bus, controller, tf=None, application=None,
                 parent=None):
        super().__init__(parent)
        self.state = state
        self.bus = bus
        self.controller = controller
        self.tf = tf if tf is not None else tp.TransformSet()
        self._application = application or (lambda: None)
        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)

        # Heading
        heading = QLabel("<b>Export Model</b>")
        heading.setStyleSheet("font-size: 13pt;")
        outer.addWidget(heading)

        blurb = QLabel(
            "Review the gate summary below, then save the model as a "
            "portable <b>.agmodel</b> file.  Saved models are loaded on "
            "the Import/Setup page."
        )
        blurb.setWordWrap(True)
        outer.addWidget(blurb)
        outer.addWidget(HelpToggleWidget(text=ag_help_texts.BUILDER_EXPORT, scrolling=True))

        # Summary table — CopyableTableWidget takes (list_of_dicts, headers) at
        # construction and cannot be mutated in place; refresh() replaces the
        # widget by removing the old one and inserting a new one.
        summary_lbl = QLabel("<b>Gate summary</b>")
        outer.addWidget(summary_lbl)

        self._summary_headers = ["Gate name", "Type", "Algorithm", "Populations", "Status"]
        self.summary_table = CopyableTableWidget([], self._summary_headers)
        set_column_help(self.summary_table, _SUMMARY_COLUMN_HELP)
        # Wrap in a container widget so we can swap the table on refresh.
        self._table_container = QWidget()
        self._table_layout = QVBoxLayout(self._table_container)
        self._table_layout.setContentsMargins(0, 0, 0, 0)
        self._table_layout.addWidget(self.summary_table)
        outer.addWidget(self._table_container, stretch=1)

        # Metadata card
        self.lbl_meta = QLabel("")
        self.lbl_meta.setWordWrap(True)
        self.lbl_meta.setStyleSheet(
            "QLabel { border: 1px solid palette(mid); border-radius: 4px; padding: 6px; }"
        )
        outer.addWidget(self.lbl_meta)

        # Buttons
        btn_row = QHBoxLayout()
        self.btn_save = QPushButton("Save Model…")
        self.btn_save.setToolTip("Save the current model to a .agmodel file.")
        self.btn_save.clicked.connect(self._on_save_clicked)
        btn_row.addWidget(self.btn_save)
        btn_row.addStretch()
        outer.addLayout(btn_row)

    # ------------------------------------------------------------------
    # Public refresh hook
    # ------------------------------------------------------------------

    def refresh(self):
        """Repopulate the summary table and metadata card."""
        self._repopulate_table()
        self._update_meta_card()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _repopulate_table(self):
        """Rebuild the CopyableTableWidget from state.gate_definitions.

        CopyableTableWidget is immutable after construction, so we remove
        the old widget and insert a fresh one into _table_layout.
        """
        rows = []
        for g in sorted(
            self.state.gate_definitions,
            key=lambda g: (int(g.get('gate_number', 999)), g.get('gate_name', ''))
        ):
            gate_name = g.get('gate_name', '')
            pops = ', '.join(g.get('populations', {}).keys())
            trained = self.state.is_trained(gate_name)
            rows.append({
                "Gate name":   gate_name,
                "Type":        g.get('gate_type', ''),
                "Algorithm":   g.get('algorithm', ''),
                "Populations": pops,
                "Status":      "Trained" if trained else "Untrained",
            })

        # Remove the old table widget.
        old = self._table_layout.takeAt(0)
        if old and old.widget():
            old.widget().deleteLater()

        # Build a fresh one.
        new_table = CopyableTableWidget(rows, self._summary_headers)
        set_column_help(new_table, _SUMMARY_COLUMN_HELP)
        self._table_layout.addWidget(new_table)
        self.summary_table = new_table

    def _update_meta_card(self):
        n_gates = self.state.n_gates()
        n_pop   = self.state.n_populations()
        n_trained = sum(
            1 for g in self.state.gate_definitions
            if self.state.is_trained(g.get('gate_name', ''))
        )
        n_samples = len(self.state.training_samples)
        try:
            exp_name = str(self.controller.experiment_dir.name)
        except Exception:
            exp_name = '—'
        last_path = self.state.model_metadata.get('last_model_path', '') or '—'
        self.lbl_meta.setText(
            f"<b>Experiment:</b> {exp_name}&nbsp;&nbsp; "
            f"<b>Gates:</b> {n_gates} ({n_trained} trained)&nbsp;&nbsp; "
            f"<b>Populations:</b> {n_pop}&nbsp;&nbsp; "
            f"<b>Training samples:</b> {n_samples}<br>"
            f"<b>Last saved/loaded:</b> {last_path}"
        )

    def _on_save_clicked(self):
        default_dir = ''
        try:
            default_dir = str(self.controller.experiment_dir)
        except Exception:
            pass
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Gating Model", default_dir, "Gating model (*.agmodel)"
        )
        if not path:
            return
        if not path.endswith('.agmodel'):
            path += '.agmodel'
        try:
            ag_core.write_model(path, build_model_from_state(self.state, self.controller,
                                                             self.tf.params(),
                                                             application=self._application()))
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        self.state.model_metadata['last_model_path'] = path
        self._update_meta_card()
        ts = datetime.now().strftime('%H:%M:%S')
        self.bus.statusMessage.emit(f"[Automated Gating {ts}] Model saved: {path}")


def build_model_from_state(state: GatingModelState, controller,
                           transform_params: dict | None = None,
                           application: dict | None = None) -> dict:
    """Assemble a format-2 .agmodel dict from the builder state.

    *transform_params* ({channel: parameter dict}) are the transforms the
    boundaries are in: the builder's own, stored for every channel so that
    the model is applied in the transforms it was trained in. Channels
    without one take the experiment's display transform. *application* is
    the model's ``application`` block (per-gate modes and drift settings),
    which also gets the tail strictness.

    Main thread: reads the experiment's channel names, its display
    transforms and the training samples' AF assignments.
    """
    antigens = _antigen_map(controller)
    channel_map = {ch: (antigen or ch) for ch, antigen in antigens.items()}

    transforms = _live_transform_params(controller)
    transforms.update({ch: dict(p) for ch, p in (transform_params or {}).items() if p})

    samples = controller.experiment.samples
    af_assign = samples.get('sample_af_profiles', {}) or {}
    training = list(state.training_summary.get('training_sample_names') or state.training_samples)
    summary = dict(state.training_summary)
    summary.setdefault('training_sample_names', training)
    per_sample = summary.get('per_sample') or {}
    qc_fingerprints = {
        k: {'n_events_file': v.get('n_events_file'), 'n_events_kept': v.get('n_events_kept')}
        for k, v in per_sample.items()
        if v.get('n_events_kept') is not None and v.get('n_events_kept') != v.get('n_events_file')
    }
    try:
        exp_name = str(controller.experiment_dir.name)
    except Exception:
        exp_name = ''
    application = {**(application or {}), 'tail_fraction': state.tail_fraction}
    metadata = {
        'created': datetime.now().isoformat(),
        'honeychrome_version': getattr(honeychrome, '__version__', ''),
        'experiment_name': exp_name,
        'cytometer_hint': controller.experiment.settings.get('raw', {}).get('cytometer', ''),
        'backgating': bool(state.backgating),
    }
    if state.species:
        metadata['species'] = state.species
    return ag_core.new_model(
        state.gate_definitions,
        ag_core.serialisable_boundaries(state.trained_boundaries),
        channel_map=channel_map,
        transforms=transforms,
        training_summary=summary,
        metadata=metadata,
        af={'sample_af_profiles': {k: list(af_assign.get(k, [])) for k in training}},
        qc={'enabled': bool(qc_fingerprints), 'settings': {}, 'fingerprints': qc_fingerprints},
        application=application,
    )


def apply_model_to_state(model: dict, state: GatingModelState):
    """Load a normalised model's gates, boundaries and training record."""
    state.gate_definitions = list(model.get('gate_definitions', []))
    state.trained_boundaries = dict(model.get('trained_boundaries', {}))
    ag_flowjo.upgrade_gate_definitions(state.gate_definitions)
    summary = dict(model.get('training_summary', {}))
    state.tail_fraction = float((model.get('application') or {}).get(
        'tail_fraction', ag_core.DEFAULT_TAIL_FRACTION))
    if state.trained_boundaries:
        # A model of the R package is trained with the strictness it has.
        summary.setdefault('tail_fraction', state.tail_fraction)
    state.training_summary = summary
    state.training_samples = list(summary.get('training_sample_names', []))
    cap = summary.get('events_cap_per_sample')
    if isinstance(cap, int):
        state.events_per_sample = cap
    metadata = model.get('metadata') or {}
    state.model_metadata.update(metadata)
    state.backgating = metadata.get('backgating') is True
    state.auto_transform = False
    state.species = str(metadata.get('species') or '')


def view_context(controller) -> str:
    """Digest of what the plugin's pages show from outside their own state:
    the experiment and its samples (with their AF profile assignments and
    control lists), the sample on show in the main window, the spectral
    model's labels and antigens, and the experiment's gating hierarchy."""
    exp = getattr(controller, 'experiment', None)
    gating = getattr(controller, 'unmixed_gating', None)
    try:
        gate_ids = list(gating.get_gate_ids()) if gating is not None else []
    except Exception:
        gate_ids = []
    spectral = (getattr(exp, 'process', None) or {}).get('spectral_model') or []
    return ag_core.content_digest([
        str(getattr(controller, 'experiment_dir', '')),
        getattr(exp, 'samples', None) or {},
        str(getattr(controller, 'current_sample_path', '') or ''),
        [[str(c.get('label', '')), str(c.get('antigen', ''))] for c in spectral
         if isinstance(c, dict)],
        gate_ids,
    ])


# ---------------------------------------------------------------------------
# BuilderPages — the model-building pages of the Automated Gating plugin.
# Owns the GatingModelState, the transforms and the five pages; the plugin
# widget (automated_gating_tab.PluginWidget) adds its own pages after them.
# ---------------------------------------------------------------------------


class BuilderPages(QObject):
    """The Transforms, Import/Setup, Hierarchy, Train and Export pages, with
    their shared GatingModelState, transforms and persistence.

    The first four are added to *inner_tabs* (the plugin's side navigation)
    in that order; the plugin widget adds Export after its own pages, last.
    The transforms (``tf``) start as the experiment's, are saved
    with the model and are the transforms the plugin gates samples in; axis
    drags on any page change them, never the main window's plots.

    application   : callable -> the model's ``application`` block (per-gate
                    modes and drift settings, kept by the Run page).
    extra_samples : callable -> samples pooled on the Transforms page when
                    no training samples are chosen.
    train_blocked : callable -> '' or why training cannot start now.

    modelImported(info) is emitted after a saved model replaced the gates
    (see HierarchyTab.import_saved_model), gateRenamed(old, new) after a
    gate was renamed, and modelTrained() after training finished, was
    paused or a boundary was adjusted.
    """

    modelImported = Signal(object)
    gateRenamed = Signal(str, str)
    modelTrained = Signal()

    def __init__(self, bus, controller, inner_tabs, application=None, extra_samples=None,
                 train_blocked=None, parent=None):
        super().__init__(parent)
        self.bus = bus
        self.controller = controller
        _ensure_qt_imports()
        self._application = application or (lambda: None)
        self._extra_samples = extra_samples or (lambda: [])

        # Shared state and transforms — passed by reference to every page.
        self.state = GatingModelState()
        self.tf = tp.TransformSet()

        # QSettings holds only the application-wide default separation axis;
        # the experiment's settings are in its folder (self._store, opened by
        # load_state; see experiment_state).
        self._qsettings = QSettings('honeychrome', 'plugin_gating_model_builder')
        self._store = None

        # The experiment whose persisted state is held in self.state; set by
        # switch_experiment(). save_state() writes there even after the
        # controller has moved to another experiment.
        self.experiment_key = None
        self.experiment_dir = None
        # Signature of the state save_state last wrote, and, per page, the
        # signature and view context the page last showed (see page_left).
        self._saved_signature = None
        self._shown_for: dict = {}
        # True when reading the state removed redundant template vertices.
        self._changed_on_load = False

        self.transforms_tab = tp.PopulationTransformsPanel(
            controller, self.tf, self._transform_samples,
            help_text=ag_help_texts.BUILDER_TRANSFORMS,
            reset_label="Reset to the experiment's transforms", reset=self._reset_transforms,
            apply_label="Apply the model's transforms", apply=self._apply_model_transforms,
            default_samples_label="training samples, else those ticked to gate")
        self.hierarchy_tab = HierarchyTab(self.state, bus, controller, tf=self.tf)
        self.review_tab    = ReviewTab(self.state, bus, controller, tf=self.tf)
        self.train_tab     = TrainTab(self.state, bus, controller, tf=self.tf,
                                      blocked_reason=train_blocked)
        self.export_tab    = ExportTab(self.state, bus, controller, tf=self.tf,
                                       application=self._application)

        self.inner_tabs = inner_tabs
        inner_tabs.addTab(self.transforms_tab, "Transforms", 'wave-sine')
        inner_tabs.addTab(self.hierarchy_tab, "Import/Setup", 'binary-tree')
        inner_tabs.addTab(self.review_tab,    "Hierarchy", 'adjustments')
        inner_tabs.addTab(self.train_tab,     "Train", 'repeat')

        self.hierarchy_tab.gatesImported.connect(
            lambda: self.inner_tabs.setCurrentWidget(self.review_tab))
        self.hierarchy_tab.modelImported.connect(self._on_model_imported)
        self.hierarchy_tab.gateRenamed.connect(self.gateRenamed)
        self.review_tab.templatesChanged.connect(self._write_session)
        self.review_tab.splitRequested.connect(self.hierarchy_tab._split_2dsep_gate)
        self.review_tab.editRequested.connect(self._edit_from_review)
        self.hierarchy_tab.gatesSplit.connect(self._write_session)
        self.hierarchy_tab.gatesSplit.connect(
            lambda: self.refresh_page(self.inner_tabs.currentWidget()))
        self.hierarchy_tab.transformChanged.connect(self._on_axis_transformed)
        self.review_tab.transformChanged.connect(self._on_axis_transformed)
        self.transforms_tab.transformsChanged.connect(self._on_axis_transformed)
        self.transforms_tab.populationChanged.connect(
            lambda name: setattr(self.state, 'transform_population', name))
        self.transforms_tab.samplesChanged.connect(
            lambda keys: setattr(self.state, 'transform_samples', list(keys)))
        self.train_tab.transforms_changed.connect(self.transforms_tab.set_transforms)
        self.train_tab.transforms_changed.connect(self.hierarchy_tab.update_model_transforms_note)
        self.train_tab.trained.connect(self._write_session)
        self.train_tab.boundaries_changed.connect(self._write_session)
        self.train_tab.trained.connect(self.modelTrained)
        self.train_tab.tail_changed.connect(self.modelTrained)
        self.train_tab.boundaries_changed.connect(self.modelTrained)
        # Training ends in the background, possibly while another page is
        # shown: every page is refreshed when next shown.
        self.train_tab.trained.connect(lambda: self._shown_for.clear())
        self.train_tab.boundaries_changed.connect(lambda: self._shown_for.clear())

    # ----------------------------------------------------------------------
    # Pages
    # ----------------------------------------------------------------------

    def owns(self, widget) -> bool:
        """True when *widget* is one of these pages."""
        return any(widget is page for page in (self.transforms_tab, self.hierarchy_tab,
                                               self.review_tab, self.train_tab, self.export_tab))

    def signature(self) -> str:
        """Digest of the pages' state, the transforms and the Transforms
        page's channel view: the same digest means nothing has changed."""
        st = self.state
        view = self.transforms_tab.view()
        return ag_core.content_digest({
            'state': {f.name: getattr(st, f.name) for f in dataclass_fields(st)
                      if f.name != 'transform_view'},
            'transforms': self.tf.params(),
            'view': st.transform_view if view is None else view,
        })

    def page_left(self, widget, signature: str | None = None):
        """*widget* is no longer shown. A page keeps itself up to date while
        it is shown (training, which ends in the background, clears these
        records), so it is not refreshed again until the state or its
        context changes; the state is saved if it has changed."""
        signature = signature or self.signature()
        if self.owns(widget) and widget is not self.transforms_tab:
            self._shown_for[widget] = (signature, view_context(self.controller))
        self.save_state(signature)

    def refresh_page(self, widget, signature: str | None = None) -> bool:
        """Refresh *widget* if it is one of these pages; False otherwise.

        A page that already shows the current state and context (and, for
        the Hierarchy page, has its review events) is left as it is.
        """
        if widget is self.transforms_tab:
            self.transforms_tab.refresh(self.state.transform_population or None)
            self._update_apply_button()
            return True
        if not self.owns(widget):
            return False
        key = (signature or self.signature(), view_context(self.controller))
        current = widget is not self.review_tab or self.review_tab.has_events()
        if current and self._shown_for.get(widget) == key:
            return True
        widget.refresh()
        self._shown_for[widget] = (self.signature(), key[1])
        return True

    def on_sample_loaded(self):
        """The main window loaded another sample: the Import/Setup page's
        preview, the Hierarchy page's review sample and the Transforms page's
        events (when they come from the main window's sample) follow it."""
        current = self.inner_tabs.currentWidget()
        if current is self.hierarchy_tab:
            self.hierarchy_tab.refresh_preview()
        elif current is self.review_tab:
            self.review_tab.main_sample_changed()
        elif current is self.transforms_tab:
            self.transforms_tab.load_events()

    def _edit_from_review(self, gate_name: str):
        """Edit a gate from the Hierarchy page's tree with the Import/Setup
        gate editor (which carries a rename through the model)."""
        new_name = self.hierarchy_tab._edit_gate(gate_name)
        if new_name is not None:
            self.review_tab.gate_edited(gate_name, new_name)

    def model(self) -> dict:
        """The current model, as it would be saved."""
        return build_model_from_state(self.state, self.controller, self.tf.params(),
                                      application=self._application())

    def progress_message(self, msg: str):
        """Emit a timestamped status message on the bus."""
        ts = datetime.now().strftime('%H:%M:%S')
        self.bus.statusMessage.emit(f"[Automated Gating {ts}] {msg}")

    # ----------------------------------------------------------------------
    # Transforms
    # ----------------------------------------------------------------------

    def _on_axis_transformed(self, channel: str, before: dict):
        """A page changed one of the transforms: keep the model's boundaries
        in the same place in the data."""
        tr = self.tf.objects.get(channel)
        if tr is None:
            return
        ag_core.remap_channel_transform(
            self.state.gate_definitions, self.state.trained_boundaries,
            channel, before, ag_core.transform_params(tr))
        self.state.transforms_custom = True
        self.hierarchy_tab.update_model_transforms_note()

    def _transform_samples(self) -> list[str]:
        """Samples pooled on the Transforms page: the training samples, else
        the plugin's (the samples ticked to gate)."""
        return (self.train_tab.picker.get_ordered_list() or list(self.state.training_samples)
                or list(self._extra_samples()))

    def _reset_transforms(self):
        """Back to the experiment's display transforms, converting the
        model's boundaries so they stay in place in the data."""
        old = self.tf.params()
        self.tf.load(None, self.controller.unmixed_transformations or {})
        for ch, params in self.tf.params().items():
            if ch in old:
                ag_core.remap_channel_transform(
                    self.state.gate_definitions, self.state.trained_boundaries,
                    ch, old[ch], params, points_per_edge=16)
        self.state.transforms_custom = False
        self.transforms_tab.set_transforms()
        self.hierarchy_tab.update_model_transforms_note()
        self._write_session()
        self.progress_message("Transforms reset to the experiment's.")

    def _apply_model_transforms(self):
        """Use the loaded model's own transforms, converting the boundaries
        so they stay in place in the data."""
        st = self.state
        if not st.model_transforms:
            return
        old = self.tf.params()
        new = dict(old)
        new.update(st.model_transforms)
        self.tf.load(new, self.controller.unmixed_transformations or {})
        for ch, params in self.tf.params().items():
            if ch in old and not ag_core.same_transform(old[ch], params):
                ag_core.remap_channel_transform(
                    st.gate_definitions, st.trained_boundaries,
                    ch, old[ch], params, points_per_edge=16)
        st.transforms_custom = False
        self.transforms_tab.set_transforms()
        self.hierarchy_tab.update_model_transforms_note()
        self._write_session()
        self.progress_message("Transforms set to the loaded model's.")

    def _update_apply_button(self):
        """'Apply the model's transforms' only when a loaded model has them."""
        self.transforms_tab.set_apply_available(
            bool(self.state.model_transforms),
            "Use the transforms the loaded model was trained in." if self.state.model_transforms
            else "Available after loading a saved model that stores its transforms "
                 "(Import/Setup → Load saved model).")

    def _on_model_imported(self, info: dict):
        """A saved model replaced the gates on the Import/Setup page."""
        self.transforms_tab.set_transforms()
        self._update_apply_button()
        self.modelImported.emit(info)
        self._write_session()
        for msg in info.get('messages') or []:
            self.progress_message(msg)
        if info.get('transforms_applied'):
            self.progress_message("The model's own transforms were applied (Transforms page).")
        elif self.state.model_transforms:
            self.progress_message("The model's own transforms are available on the Transforms "
                                  "page (Apply the model's transforms).")

    # ----------------------------------------------------------------------
    # State persistence
    #
    # The experiment's state/gating_model_builder/state.json (see
    # experiment_state) holds the training-sample selection, events per
    # sample, the controls toggle, the last model path, the gate hierarchy,
    # the conversion flags, a paused run's progress, the population shown on
    # the Transforms page and a loaded model's own transforms, as JSON
    # strings or scalars (as they were kept in QSettings, from which older
    # experiments are moved once). The trained boundaries are kept in a session model
    # in the experiment's state folder (SESSION_FILE), in the same .agmodel
    # format as an export, together with the transforms they are in, so
    # training and the transforms survive a restart.
    # ----------------------------------------------------------------------

    def switch_experiment(self, key: str, experiment_dir):
        """Save the held experiment's state, then load *key*'s."""
        if self.experiment_key is not None:
            self.save_state()
        # The pages share self.state by reference, so it is reset in place.
        fresh = GatingModelState()
        for f in dataclass_fields(GatingModelState):
            setattr(self.state, f.name, getattr(fresh, f.name))
        # Claim the experiment before restoring, so a failed restore still
        # saves to the right place afterwards.
        self.experiment_key = key
        self.experiment_dir = Path(experiment_dir)
        self._saved_signature = None
        self._shown_for.clear()
        self.load_state()
        # What was just read is what is saved: the first page switch after
        # opening need not write the settings and session file again, unless
        # reading simplified the templates, which are then saved slimmer, or
        # replaced '/' in names.
        self._saved_signature = None if self._changed_on_load else self.signature()

    def _controller_shows_loaded_experiment(self) -> bool:
        if self.experiment_dir is None:
            return False
        try:
            return Path(self.controller.experiment_dir) == self.experiment_dir
        except Exception:
            return False

    def _write_session(self):
        """Write the gate hierarchy and trained boundaries to the session file.

        Skipped while the controller shows a different experiment, because
        the session records the transforms of the experiment it belongs to.
        """
        if not self._controller_shows_loaded_experiment():
            return
        path = self.experiment_dir / SESSION_FILE
        if not self.state.gate_definitions and not path.exists():
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            ag_core.write_model(path, self.model())
        except Exception:
            log.exception("could not write the session model %s", path)

    def save_state(self, signature: str | None = None):
        """Persist the pages' state for the experiment it was loaded from,
        when it has changed since it was last saved (*signature*: the
        current signature, when the caller has it).

        Does nothing before any experiment has been loaded, so default
        state never overwrites a saved session.
        """
        if self.experiment_key is None:
            return
        signature = signature or self.signature()
        if signature == self._saved_signature:
            return
        self._qsettings.setValue('default_sep_axis', self.state.default_sep_axis)
        s = self._store
        if s is None:
            return
        try:
            s.setValue('training_samples_json', json.dumps(list(self.state.training_samples)))
            s.setValue('events_per_sample', int(self.state.events_per_sample))
            s.setValue('include_controls', bool(self.state.include_controls))
            s.setValue('backgating', bool(self.state.backgating))
            s.setValue('auto_transform', bool(self.state.auto_transform))
            s.setValue('check_stability', bool(self.state.check_stability))
            s.setValue('tail_fraction', float(self.state.tail_fraction))
            s.setValue('species', self.state.species)
            s.setValue('last_model_path',
                       str(self.state.model_metadata.get('last_model_path', '') or ''))
            s.setValue('gate_definitions_json',
                       json.dumps(ag_core.to_jsonable(self.state.gate_definitions)))
            s.setValue('conversion_flags_json',
                       json.dumps(ag_core.to_jsonable(self.state.conversion_flags)))
            s.setValue('overlap_flags_json',
                       json.dumps(ag_core.to_jsonable(self.state.overlap_flags)))
            s.setValue('training_progress_json',
                       json.dumps(ag_core.to_jsonable(self.state.training_progress)))
            s.setValue('transform_population', str(self.state.transform_population or ''))
            view = self.transforms_tab.view()
            if view is not None:
                self.state.transform_view = view
            s.setValue('transform_view_json', json.dumps(self.state.transform_view))
            s.setValue('transform_samples_json', json.dumps(list(self.state.transform_samples)))
            s.setValue('model_transforms_json',
                       json.dumps(ag_core.to_jsonable(self.state.model_transforms)))
            s.setValue('transforms_custom', bool(self.state.transforms_custom))
            s.remove('training_samples')
        finally:
            s.sync()
        self._write_session()
        self._saved_signature = signature

    def load_state(self):
        """Restore persisted state for the held experiment."""
        gate_defs = None
        custom = None
        axis = str(self._qsettings.value('default_sep_axis', 'x'))
        if axis in ('x', 'y'):
            self.state.default_sep_axis = axis
        self.hierarchy_tab.sync_default_sep_axis()
        self._store = experiment_state.open_store(
            self.controller, 'gating_model_builder',
            legacy_app_key='plugin_gating_model_builder', experiment_dir=self.experiment_dir)
        s = self._store
        training = _settings_json(s.value('training_samples_json', ''), None)
        if not isinstance(training, list):
            training = _settings_str_list(s.value('training_samples', []))
        self.state.training_samples = [str(t) for t in training]

        events = _settings_int(s.value('events_per_sample', None))
        if events is not None and events >= 0:
            self.state.events_per_sample = events
        self.state.include_controls = _settings_bool(
            s.value('include_controls', None), self.state.include_controls)
        self.state.backgating = _settings_bool(s.value('backgating', None), False)
        self.state.auto_transform = _settings_bool(s.value('auto_transform', None), False)
        self.state.check_stability = _settings_bool(s.value('check_stability', None), False)
        self.state.species = str(s.value('species', '') or '')
        try:
            self.state.tail_fraction = ag_core.checked_tail_fraction(s.value('tail_fraction', None))
        except ValueError:
            self.state.tail_fraction = ag_core.DEFAULT_TAIL_FRACTION

        last_path = s.value('last_model_path', '')
        if last_path:
            self.state.model_metadata['last_model_path'] = str(last_path)

        gate_defs = _settings_json(s.value('gate_definitions_json', ''), None)
        if isinstance(gate_defs, list):
            self.state.gate_definitions = gate_defs

        flags = _settings_json(s.value('conversion_flags_json', ''), None)
        if isinstance(flags, dict):
            self.state.conversion_flags = flags
        overlaps = _settings_json(s.value('overlap_flags_json', ''), None)
        if isinstance(overlaps, dict):
            self.state.overlap_flags = overlaps
        progress = _settings_json(s.value('training_progress_json', ''), None)
        if isinstance(progress, dict):
            self.state.training_progress = progress
        self.state.transform_population = str(s.value('transform_population', '') or '')
        view = _settings_json(s.value('transform_view_json', ''), None)
        self.state.transform_view = view if isinstance(view, dict) else {}
        samples = _settings_json(s.value('transform_samples_json', ''), None)
        self.state.transform_samples = ([str(k) for k in samples]
                                        if isinstance(samples, list) else [])
        model_tf = _settings_json(s.value('model_transforms_json', ''), None)
        self.state.model_transforms = model_tf if isinstance(model_tf, dict) else {}
        if s.value('transforms_custom', None) not in (None, ''):
            custom = _settings_bool(s.value('transforms_custom', None), False)
        self.transforms_tab.set_view(self.state.transform_view)
        self.transforms_tab.set_sample_selection(self.state.transform_samples)
        self._load_session(have_gates=isinstance(gate_defs, list))
        ag_flowjo.upgrade_gate_definitions(self.state.gate_definitions)
        ag_core.migrate_retired_algorithms(self.state.gate_definitions,
                                           self.state.trained_boundaries)
        renamed = ag_core.replace_name_slashes(
            self.state.gate_definitions, self.state.trained_boundaries,
            keyed=(self.state.training_summary.get('gate_fingerprints'),
                   self.state.algorithm_recommendations, self.state.conversion_flags,
                   self.state.overlap_flags))
        if renamed:
            self.bus.statusMessage.emit(
                f"[Automated Gating] '/' in the names of {len(renamed)} gate(s) is now "
                "'\u2215' (division slash); gated results need gating again.")
        simplified = ag_core.simplify_templates(self.state.gate_definitions) > 0
        self._changed_on_load = simplified or bool(renamed)
        if custom is None:
            # Saved before this was recorded: custom when they differ from the experiment's.
            live = _live_transform_params(self.controller)
            custom = any(ch in live and not ag_core.same_transform(live[ch], p)
                         for ch, p in self.tf.params().items())
        self.state.transforms_custom = custom
        self._update_apply_button()

    def _load_session(self, have_gates: bool):
        """Restore the transforms, the trained boundaries (and, when the
        settings have none, the gate hierarchy) from the session file.

        The boundaries are kept in the transforms they were saved in, which
        become the builder's; channels the session has no transform for
        take the experiment's.
        """
        live = self.controller.unmixed_transformations or {}
        self.tf.load(None, live)
        if self.experiment_dir is None:
            return
        path = self.experiment_dir / SESSION_FILE
        if not path.exists():
            return
        try:
            model, _ = ag_core.read_model(path, simplify=False)
        except Exception:
            log.exception("could not read the session model %s", path)
            return
        self.tf.load(model.get('transforms'), live)
        if not have_gates:
            self.state.gate_definitions = list(model.get('gate_definitions', []))
        # The session file's gate names are read with '/' replaced (see
        # ag_core.replace_name_slashes); the gates are renamed after this.
        names = {ag_core.safe_name(g['gate_name']) for g in self.state.gate_definitions}
        self.state.trained_boundaries = {
            k: v for k, v in (model.get('trained_boundaries') or {}).items() if k in names
        }
        self.state.training_summary = dict(model.get('training_summary') or {})


# ---------------------------------------------------------------------------
# QSettings value helpers
#
# The INI backend (Linux) returns every value as a string, an empty list as
# None and a single-element list as a bare string, so values are stored as
# JSON or scalars and read back through these helpers.
# ---------------------------------------------------------------------------

def _settings_json(value, default):
    """Decode a JSON string stored in QSettings, or return *default*."""
    if value is None or value == '':
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _settings_str_list(value) -> list:
    """A list stored directly in QSettings, as a list of strings."""
    if value is None or value == '':
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _settings_int(value):
    """An integer stored in QSettings, or None."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _settings_bool(value, default: bool) -> bool:
    """A boolean stored in QSettings (the INI backend returns 'true'/'false')."""
    if value is None or value == '':
        return default
    if isinstance(value, str):
        return value.strip().lower() in ('true', '1', 'yes')
    return bool(value)


def _live_transform_params(controller) -> dict:
    """{channel: transform parameter dict} for the experiment's current
    display transforms. Main thread only."""
    live = getattr(controller, 'unmixed_transformations', None) or {}
    return {ch: ag_core.transform_params(tr) for ch, tr in live.items()}
