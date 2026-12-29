"""
autospectral_variants_page.py
-----------------------------
AutoSpectral tab page: Spectral Variants, the noise model's spectral variant
terms.

In plain terms. In cells that are bright for a dye, small cell-to-cell
differences in that dye's spectrum are reported as signal in other
fluorophores. Each dye's term describes how its spectrum varies from cell to
cell, learnt from the single-stained control assigned to it; the noise model
(M2pg) then gives less weight to what such a difference could explain in a
bright cell. See variant_terms.py for the method.

Sections
--------
1  Learn Variant Terms: learn every fluorophore's term
   (``variant_terms.learn_terms``; stored in ``process['noise_variant_terms']``)
   and whether the experiment's unmixing uses them (Use spectral variants;
   only with the noise model in use, ``process['unmixing']['variants']``).
2  Plot, two panels as AutoSpectral's spectral.mismatch.plot(): the
   fluorophore's reference spectrum (upper, laid out as the Profiles
   Viewer), and per detector (lower) the SD of the detector noise the noise
   model predicts (yellow, wide bar) with the SD of the learnt term (red,
   narrow bar in front), both at the brightness the term is judged at (the
   99th percentile of the dye's positives in its control) and in the
   spectrum's units (fraction of its peak). Per detector d: noise
   sqrt(V_d(a s)) / a and term sqrt(diag(E' T E))_d, with a that abundance,
   s the reference spectrum, V the noise model's variance and E, T the
   term's shapes and variances per unit abundance squared.
3  Comparison of the current sample, the noise model without (left) and with
   (right) the terms, on two pairs of channels picked from the result (the
   fluorophore on x, the dye on y): the dye and the fluorophore whose spread
   the terms reduce most (top), and the
   pair they widen most, when one is more than TRADEOFF_RATIO wider
   (bottom). Spread: robust SD of the fluorophore among the events where the
   dye's term acts (above its threshold and ramp start), at least
   MIN_PAIR_EVENTS of them. A pair counts only when two random halves of
   those events agree: it is ranked by the half less favourable to it (the
   larger ratio for an improvement, the smaller for a trade-off), so a ratio
   driven by a few events is not picked.
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QObject, QSettings, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QSizePolicy, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from honeychrome.controller_components import af_posterior
from honeychrome.controller_components import gls_unmix as gu
from honeychrome.controller_components import unmix_method
from honeychrome.controller_components import variant_terms as vt
from honeychrome.controller_components.job_gate import acquire_job, guard_while_busy, wait_if_busy
from honeychrome.controller_components.cytometer_whitelist import (
    get_detector_laser_map, LASER_LABEL_COLORS,
)
from honeychrome.controller_components.plugin_loaders import bundled_plugins_path
from honeychrome.controller_components.spread_model import raw_layout
from honeychrome.view_components.autospectral_tab import TAB_NAME, AfComparisonPlotWidget
from honeychrome.view_components.autospectral_noise_page import NoiseComparisonWorker, noise_comparison_job
from honeychrome.view_components.help_toggle_widget import HelpToggleWidget, WheelBlocker
from honeychrome.view_components.help_texts import autospectral_variants_help_text
from honeychrome.view_components.profiles_viewer import BottomAxisVerticalTickLabels, FlowLayout, LegendEntry

logger = logging.getLogger(__name__)

if str(bundled_plugins_path) not in sys.path:
    sys.path.insert(0, str(bundled_plugins_path))

from autospectral_optimization_functions import fluorescence_channel_names  # noqa: E402

SHOW_ADVANCED_SETTING = 'autospectral_variants_show_advanced'
NOISE_AWARE_NOTE = ('The variant terms need the noise-aware AF abundance (tick Noise-aware on the '
                    'Autofluorescence page); without it they are not applied to samples with an AF profile.')
TITLES = ('Noise Model (+Per-cell AF)', 'Noise Model (+Per-cell AF + spectral variants)')
TITLES_NO_AF = ('Noise Model (no AF)', 'Noise Model + spectral variants (no AF)')
TRADEOFF_RATIO = 1.05
MIN_PAIR_EVENTS = 200
PAIR_SPLIT_SEED = 0
REFERENCE_COLOR = '#1e90ff'
NOISE_COLOR = '#ffc800'
TERM_COLOR = '#dc2828'
NOISE_BAR_WIDTH = 0.7
TERM_BAR_WIDTH = 0.35
LABEL_DENSITY_TARGET = 80


# ---------------------------------------------------------------------------
# Workers and helpers
# ---------------------------------------------------------------------------

class LearnTermsWorker(QObject):
    """Runs variant_terms.learn_terms in a QThread."""
    finished = Signal(object)
    error = Signal(str)
    progress = Signal(str)

    def __init__(self, snap: dict):
        super().__init__()
        self.snap = snap

    def run(self):
        try:
            self.finished.emit(vt.learn_terms(self.snap, self.progress.emit))
        except Exception as e:
            logger.exception('AutoSpectral Spectral Variants: learning the variant terms failed')
            self.error.emit(str(e) or type(e).__name__)


def _spin(widget):
    """Wheel events and tab focus off, as for the tab's other spin boxes and combos."""
    widget.installEventFilter(WheelBlocker(widget))
    widget.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
    return widget


def term_pairs(left: np.ndarray, right: np.ndarray, fl_cols: list, terms: vt.VariantTerms) -> list:
    """
    (ratio, first half's ratio, second half's ratio, dye index, fluorophore
    index, events) for every dye with a term and every other fluorophore:
    the fluorophore's robust SD with the terms over without, among the
    events where the dye's term acts (above its threshold and ramp start,
    without the terms), with at least MIN_PAIR_EVENTS events; the same in
    two random halves of those events.
    """
    rng = np.random.default_rng(PAIR_SPLIT_SEED)
    out = []
    for f, thr, (lo, _hi) in zip(terms.fluor_idx, terms.threshold, terms.ramp):
        a = left[:, fl_cols[f]]
        on = np.flatnonzero((a > thr) & (a > lo))
        if len(on) < MIN_PAIR_EVENTS:
            continue
        on = on[rng.permutation(len(on))]
        ratios = []
        for idx in (on, on[0::2], on[1::2]):
            before = gu.robust_sd(left[idx][:, fl_cols])
            after = gu.robust_sd(right[idx][:, fl_cols])
            ratios.append(np.where(before > 0, after / np.maximum(before, 1e-300), np.nan))
        for t in range(len(fl_cols)):
            if t != f and np.all(np.isfinite([r[t] for r in ratios])):
                out.append((float(ratios[0][t]), float(ratios[1][t]), float(ratios[2][t]), f, t, len(on)))
    return out


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

class SpectralVariantsPage(QWidget):
    """AutoSpectral tab page: learn, plot and compare the noise model's spectral variant terms."""

    def __init__(self, bus=None, controller=None, active_fn=None, parent=None):
        super().__init__(parent)
        self.bus = bus
        self.controller = controller
        # active_fn(page) -> bool: whether the page is on screen.
        self._active_fn = active_fn
        self._qsettings = QSettings('honeychrome', 'app_configuration')

        self._terms_thread = None
        self._terms_token = None
        self._terms_worker = None

        self._cmp_thread = None
        self._cmp_worker = None
        self._cmp_running = False
        self._last_cmp_state = None
        self._pending_cmp_state = None
        self._left = None
        self._right = None
        self._cmp_note = ''
        # (experiment dir, fingerprint, fit time) of the cached NoiseState
        self._noise_key = None
        self._noise = None
        # (experiment dir, terms fingerprint, learning time) of the cached VariantTerms
        self._terms_key = None
        self._terms = None

        self._build_ui()

        if self.bus:
            self.bus.modeChangeRequested.connect(self._on_mode_change)
            self.bus.loadSampleRequested.connect(self._on_sample_loaded)
            self.bus.spectralProcessRefreshed.connect(self._on_process_refreshed)
            self.bus.unmixingMethodChanged.connect(self._refresh_all_guards)

        self._refresh_all_guards()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._label_disabled = QLabel(
            'Spectral Variants: calculate the unmixing matrix (Spectral Process tab) '
            'before using this page.'
        )
        self._label_disabled.setWordWrap(True)
        self._label_disabled.setContentsMargins(8, 8, 8, 8)
        outer.addWidget(self._label_disabled)

        self._content = QWidget()
        content_layout = QVBoxLayout(self._content)
        content_layout.setAlignment(Qt.AlignTop)
        content_layout.setSpacing(10)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._content)
        outer.addWidget(self._scroll)

        content_layout.addWidget(HelpToggleWidget(text=autospectral_variants_help_text))
        self._build_advanced_settings(content_layout)
        self._build_learn_section(content_layout)
        self._build_plot_section(content_layout)
        self._build_compare_section(content_layout)
        content_layout.addStretch()

    def _build_advanced_settings(self, parent_layout):
        self._adv_toggle = QCheckBox('Show Advanced Settings')
        self._adv_toggle.setToolTip('Show settings that rarely need changing.')
        saved = self._qsettings.value(SHOW_ADVANCED_SETTING, 'false') == 'true'
        self._adv_toggle.setChecked(saved)
        parent_layout.addWidget(self._adv_toggle)

        adv_content = QWidget()
        adv_layout = QHBoxLayout(adv_content)
        adv_content.setVisible(saved)
        self._adv_toggle.toggled.connect(adv_content.setVisible)
        self._adv_toggle.toggled.connect(
            lambda c: self._qsettings.setValue(SHOW_ADVANCED_SETTING, 'true' if c else 'false')
        )
        comparison_grp = QGroupBox('Comparison')
        comparison_form = QFormLayout(comparison_grp)
        self._comparison_max_events_spin = _spin(QSpinBox())
        self._comparison_max_events_spin.setToolTip(
            'Most events of the current sample unmixed for the comparison plots. More events make the plots '
            'fuller, and slower to update.')
        self._comparison_max_events_spin.setRange(1_000, 2_000_000)
        self._comparison_max_events_spin.setSingleStep(5_000)
        self._comparison_max_events_spin.setValue(30_000)
        comparison_form.addRow('comparison.max_events:', self._comparison_max_events_spin)
        adv_layout.addWidget(comparison_grp)
        adv_layout.addStretch()
        parent_layout.addWidget(adv_content)

    def _build_learn_section(self, parent_layout):
        grp = QGroupBox('Learn Variant Terms')
        layout = QFormLayout(grp)

        self._terms_btn = QPushButton('Learn Variant Terms')
        self._terms_btn.setToolTip(
            'Learns how each fluorophore\'s spectrum varies from cell to cell in its assigned single-stained '
            'control, for the noise model. Needs a noise model (Noise page); learn again after modelling the '
            'noise again or changing the controls.')
        self._terms_btn.clicked.connect(self._run_learn_terms)
        layout.addRow(self._terms_btn)
        self._terms_status = QLabel('')
        self._terms_status.setWordWrap(True)
        layout.addRow(self._terms_status)

        self._use_check = QCheckBox('Use spectral variants for the experiment\'s unmixing')
        self._use_check.setToolTip(
            'The noise model uses the learnt variant terms in the main window, exports, Honeycluster, the '
            'gating plugins and Statistics. Needs the noise model in use (Noise page).')
        self._use_check.toggled.connect(self._on_use_toggled)
        layout.addRow(self._use_check)
        self._use_note = QLabel('')
        self._use_note.setWordWrap(True)
        self._use_note.setStyleSheet('color: #cc6600;')
        layout.addRow(self._use_note)
        # the terms and their use decide the unmixing: not changed under a running job
        guard_while_busy(self.controller, self._terms_btn, self._use_check)
        if getattr(self.controller, 'job_gate', None) is not None:
            self.controller.job_gate.changed.connect(self._on_job_gate_changed)

        parent_layout.addWidget(grp)

    def _build_plot_section(self, parent_layout):
        grp = QGroupBox('Plot Variant Terms')
        layout = QVBoxLayout(grp)

        row = QHBoxLayout()
        row.addWidget(QLabel('Fluorophore:'))
        self._plot_combo = _spin(QComboBox())
        self._plot_combo.setToolTip('The fluorophore whose learnt variation is plotted.')
        self._plot_combo.setMinimumWidth(220)
        self._plot_combo.currentTextChanged.connect(self._draw_selected_term)
        row.addWidget(self._plot_combo)
        row.addStretch()
        layout.addLayout(row)
        self._plot_status = QLabel('')
        self._plot_status.setWordWrap(True)
        layout.addWidget(self._plot_status)

        # legend above the plots, as in the Profiles Viewer
        self._legend_container = QWidget()
        self._legend_layout = FlowLayout(self._legend_container)
        layout.addWidget(self._legend_container)

        # two panels as AutoSpectral's spectral.mismatch.plot(): spectrum above, per-detector SDs below
        self._term_plot = pg.GraphicsLayoutWidget()
        self._term_plot.setWhatsThis(
            'Top: the spectrum of the chosen fluorophore. Bottom: how much it varies from cell to cell in each '
            'detector.')
        self._term_plot.setMinimumHeight(560)
        self._term_plot.setMaximumHeight(640)
        self._term_plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._spectrum_axis = BottomAxisVerticalTickLabels(angle=45)
        self._spectrum_panel = self._term_plot.addPlot(row=0, col=0, axisItems={'bottom': self._spectrum_axis})
        self._term_plot_axis = BottomAxisVerticalTickLabels(angle=45)
        self._sd_panel = self._term_plot.addPlot(row=1, col=0, axisItems={'bottom': self._term_plot_axis})
        self._term_plot.ci.layout.setRowStretchFactor(0, 2)
        self._term_plot.ci.layout.setRowStretchFactor(1, 1)
        self._sd_panel.setXLink(self._spectrum_panel)
        self._spectrum_panel.setLabel('left', 'Intensity')
        self._sd_panel.setLabel('left', 'SD (fraction of peak)')
        self._sd_panel.setLabel('bottom', 'All Fluorescence')
        for panel in (self._spectrum_panel, self._sd_panel):
            panel.showGrid(x=True, y=True, alpha=0.3)
            panel.setMouseEnabled(x=False, y=False)
            panel.getViewBox().setMenuEnabled(False)
            panel.getAxis('left').setWidth(60)
        self._wheel_blocker = WheelBlocker(self)
        self._term_plot.viewport().installEventFilter(self._wheel_blocker)
        layout.addWidget(self._term_plot)

        parent_layout.addWidget(grp)

    def _build_compare_section(self, parent_layout):
        grp = QGroupBox('Comparison (Current Sample)')
        layout = QVBoxLayout(grp)

        row = QHBoxLayout()
        self._cmp_run_btn = QPushButton('Update Plots')
        self._cmp_run_btn.setToolTip('Unmix the current sample with and without the spectral variants and draw both.')
        self._cmp_run_btn.clicked.connect(self._run_comparison)
        row.addWidget(self._cmp_run_btn)
        self._cmp_status = QLabel('')
        self._cmp_status.setWordWrap(True)
        row.addWidget(self._cmp_status, stretch=1)
        layout.addLayout(row)

        self._rows = []
        for _ in range(2):
            label = QLabel('')
            label.setWordWrap(True)
            layout.addWidget(label)
            splitter = QSplitter(Qt.Horizontal)
            left = AfComparisonPlotWidget(TITLES[0], self.controller, parent=self)
            right = AfComparisonPlotWidget(TITLES[1], self.controller, parent=self)
            splitter.addWidget(left)
            splitter.addWidget(right)
            splitter.setSizes([500, 500])
            layout.addWidget(splitter)
            self._rows.append({'label': label, 'splitter': splitter, 'plots': (left, right), 'pair': None})

        # the gate is shared by the four plots; channels and scaling within a row
        plots = [p for r in self._rows for p in r['plots']]
        for plot in plots:
            others = [o for o in plots if o is not plot]
            plot.sourceGateChanged.connect(lambda g, os_=others: [self._mirror(o, 'set_source_gate', g) for o in os_])
        for r in self._rows:
            a, b = r['plots']
            for plot, other in ((a, b), (b, a)):
                plot.channelChanged.connect(lambda x, y, o=other: self._mirror(o, 'set_channels', x, y))
                plot.scalingChanged.connect(lambda ax, tr, o=other: self._mirror(o, 'set_scaling', ax, tr))

        parent_layout.addWidget(grp)

    @staticmethod
    def _mirror(plot, method: str, *args):
        """Apply a sibling's change without echoing it back."""
        plot.blockSignals(True)
        getattr(plot, method)(*args)
        plot.blockSignals(False)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def is_active(self) -> bool:
        """True while the page is on screen."""
        if self._active_fn is None:
            return self.controller is not None and self.controller.current_mode == TAB_NAME
        return self._active_fn(self)

    def _available(self) -> bool:
        return bool(self.controller and self.controller.experiment
                    and self.controller.experiment.process.get('unmixing_matrix') is not None)

    def _noise_state(self) -> gu.NoiseState | None:
        """The stored noise model for the current detectors, read once per fit."""
        c = self.controller
        entry = c.experiment.process.get(gu.PROCESS_KEY)
        if not entry:
            self._noise_key, self._noise = None, None
            return None
        key = (str(c.experiment_dir), entry.get('fingerprint'), entry.get('fitted'))
        if key != self._noise_key:
            self._noise_key = key
            self._noise = gu.load_noise_state(c.experiment.process, c.experiment_dir, raw_layout(c)['detectors'])
        return self._noise

    def _current_terms(self) -> vt.VariantTerms | None:
        """The learnt variant terms when they match the current noise fit, spectra and controls."""
        c = self.controller
        names, spectra = gu.fluor_names_and_spectra(c)
        if spectra is None:
            return None
        fp = vt.terms_fingerprint(c)
        key = (str(c.experiment_dir), fp, (c.experiment.process.get(vt.PROCESS_KEY) or {}).get('learnt'))
        if key != self._terms_key:
            self._terms_key = key
            self._terms = vt.load_terms(c.experiment.process, c.experiment_dir, list(names), spectra.shape[1], fp)
        return self._terms

    def _noise_aware(self) -> bool:
        """The experiment's AF abundance is noise-aware: the variant terms act on samples with an AF profile."""
        return af_posterior.af_abundance_mode(self.controller.experiment.process) == af_posterior.NOISE_AWARE

    def _sample_has_af(self) -> bool:
        path = getattr(self.controller, 'current_sample_path', None)
        return bool(self.controller.experiment.samples.get('sample_af_profiles', {}).get(path))

    def _refresh_all_guards(self):
        available = self._available()
        self._label_disabled.setVisible(not available)
        self._content.setVisible(available)
        self._scroll.setVisible(available)
        if not available:
            return
        self._refresh_use_check()
        self._refresh_terms_status()
        self._refresh_plot_combo()
        self._refresh_comparison_controls()

    def _on_job_gate_changed(self):
        """Availability of the Use tick again once the job gate is free."""
        if not self.controller.job_gate.is_held():
            self._refresh_use_check()

    def _refresh_use_check(self):
        """The Use tick: enabled while the noise model is the experiment's unmixing."""
        if not self._available():
            return
        process = self.controller.experiment.process
        noise_on = unmix_method.requested_method(process) == unmix_method.M2PG
        self._use_check.blockSignals(True)
        self._use_check.setEnabled(noise_on)
        self._use_check.setChecked(bool(unmix_method.unmixing_settings(process)['variants']))
        self._use_check.blockSignals(False)
        if not noise_on:
            self._use_note.setText('Spectral variants act through the noise model: tick it on the Noise page.')
        elif self._use_check.isChecked() and self._current_terms() is None:
            self._use_note.setText('Learn the variant terms (above) for the noise model to use them.')
        elif self._use_check.isChecked() and not self._noise_aware():
            self._use_note.setText(NOISE_AWARE_NOTE)
        else:
            self._use_note.setText('')

    def _method_changed(self):
        """The experiment's unmixing changed: unmix the displayed sample again and tell the other pages."""
        if self.bus:
            self.bus.autoSaveRequested.emit()
        if self.controller is not None:
            self.controller.refresh_unmixing()
        if self.bus:
            self.bus.unmixingMethodChanged.emit()

    def _on_use_toggled(self, checked: bool):
        unmix_method.set_unmixing(self.controller.experiment.process, variants=bool(checked))
        self._method_changed()

    # ------------------------------------------------------------------
    # Learn Variant Terms
    # ------------------------------------------------------------------

    def _refresh_terms_status(self):
        """The Learn button and a line on the stored terms, with each fluorophore's outcome in the tooltip."""
        if not self._available():
            return
        process = self.controller.experiment.process
        has_noise = self._noise_state() is not None
        if self._terms_thread is None:
            self._terms_btn.setEnabled(has_noise)
        entry = process.get(vt.PROCESS_KEY)
        if not has_noise:
            self._terms_status.setText('Model the noise first (Noise page) to learn variant terms for it.')
            self._terms_status.setToolTip('')
            return
        if not entry:
            self._terms_status.setText('No variant terms learnt yet.')
            self._terms_status.setToolTip('')
            return
        dyes = entry.get('dyes') or {}
        kept = [label for label, d in dyes.items() if d.get('term')]
        text = (f'{len(kept)} of {len(dyes)} fluorophores have a variant term (rho_q99 at or above '
                f'{entry.get("rho_min", vt.RHO_MIN):g}), learnt {entry.get("learnt", "")}.')
        if not vt.terms_are_current(self.controller):
            text += (' Out of date: the noise model, the spectra or the controls have changed since; '
                     'learn them again.')
        if not self._noise_aware():
            text += ' ' + NOISE_AWARE_NOTE
        self._terms_status.setText(text)
        lines = []
        for label, d in dyes.items():
            outcome = f'term, {d.get("shapes", 0)} shape(s)' if d.get('term') else (d.get('reason') or 'no term')
            lines.append(f'{label}: {d.get("control", "")} ({d.get("particle", "")}), rho_q99 '
                         f'{float(d.get("rho_q99", 0.0)):.1f}, {outcome}')
        self._terms_status.setToolTip('\n'.join(lines))

    def _run_learn_terms(self):
        if self._terms_thread is not None:
            self._terms_status.setText('Already learning — please wait.')
            return
        snap = vt.terms_snapshot(self.controller)
        if snap is None:
            self._terms_status.setText('No noise model readable for the current detectors: model the noise first.')
            return
        token = acquire_job(self.controller, 'AutoSpectral: Learn Variant Terms')
        if token is None:
            self._terms_status.setText(self.controller.job_gate.busy_text())
            return
        self._terms_token = token
        self._terms_btn.setEnabled(False)
        self._terms_status.setText('Learning variant terms...')
        self._terms_thread = QThread()
        self._terms_worker = LearnTermsWorker(snap)
        self._terms_worker.moveToThread(self._terms_thread)
        self._terms_thread.started.connect(self._terms_worker.run)
        self._terms_worker.finished.connect(self._on_terms_finished)
        self._terms_worker.error.connect(self._on_terms_error)
        self._terms_worker.progress.connect(self._terms_status.setText)
        self._terms_worker.finished.connect(self._terms_thread.quit)
        self._terms_worker.error.connect(self._terms_thread.quit)
        self._terms_thread.finished.connect(self._terms_thread.deleteLater)
        self._terms_thread.finished.connect(self._on_terms_thread_finished)
        self._terms_thread.start()

    def _on_terms_finished(self, learnt: dict):
        self._terms_token.release()
        vt.store_terms(self.controller.experiment.process, self.controller.experiment_dir, learnt)
        self._last_cmp_state = None
        self._terms_key = None
        process = self.controller.experiment.process
        if (unmix_method.requested_method(process) == unmix_method.M2PG
                and unmix_method.unmixing_settings(process)['variants']):
            self._method_changed()
        elif self.bus:
            self.bus.autoSaveRequested.emit()
        self._refresh_all_guards()
        if self.is_active() and self._cmp_run_btn.isEnabled():
            self._run_comparison()

    def _on_terms_error(self, msg: str):
        self._terms_token.release()
        self._terms_status.setText(f'Error: {msg}')

    def _on_terms_thread_finished(self):
        self._terms_token.release()
        self._terms_thread = None
        self._terms_worker = None
        self._terms_btn.setEnabled(self._noise_state() is not None)

    # ------------------------------------------------------------------
    # Plot Variant Terms
    # ------------------------------------------------------------------

    def _refresh_plot_combo(self):
        self._plot_combo.blockSignals(True)
        current = self._plot_combo.currentText()
        self._plot_combo.clear()
        dyes = (self.controller.experiment.process.get(vt.PROCESS_KEY) or {}).get('dyes') or {}
        for label in self._labels_in_major_channel_order(dyes.keys()):
            self._plot_combo.addItem(label)
        idx = self._plot_combo.findText(current)
        if idx >= 0:
            self._plot_combo.setCurrentIndex(idx)
        self._plot_combo.setEnabled(bool(dyes))
        self._plot_combo.blockSignals(False)
        self._draw_selected_term()

    def _labels_in_major_channel_order(self, labels) -> list:
        """
        Fluorophore labels ordered by their Major Channel's position in the
        detector list (the Spectral Process tab's order); labels with no
        resolvable gate_channel sort last.
        """
        channel_order = {ch: i for i, ch in enumerate(fluorescence_channel_names(self.controller))}
        gate_channel_by_label = {
            c['label']: c.get('gate_channel')
            for c in self.controller.experiment.process.get('spectral_model', [])
        }
        return sorted(
            labels,
            key=lambda lbl: channel_order.get(gate_channel_by_label.get(lbl) or '', len(channel_order))
        )

    def _set_detector_ticks(self, n_ch: int):
        """Detector labels under both panels, as the Profiles Viewer: at m + 0.5, thinned to about 80, laser colours."""
        channel_names = fluorescence_channel_names(self.controller)
        ticks, tick_colors = None, {}
        if channel_names and len(channel_names) == n_ch:
            stride = max(1, round(n_ch / LABEL_DENSITY_TARGET))
            all_pairs = [(m + 0.5, name.removesuffix('-A')) for m, name in enumerate(channel_names)]
            ticks = [[(m, label) for m, label in all_pairs if round(m - 0.5) % stride == 0], []]
            db_col = self.controller.experiment.settings['raw'].get('cytometer_db_col')
            if db_col:
                detector_laser_map = get_detector_laser_map(db_col)
                tick_colors = {
                    label: LASER_LABEL_COLORS[laser]
                    for _, label in all_pairs
                    if (laser := detector_laser_map.get(label + '-A')) in LASER_LABEL_COLORS
                }
        for axis in (self._spectrum_axis, self._term_plot_axis):
            axis.tick_colors = tick_colors
            axis.setTicks(ticks)

    def _draw_selected_term(self):
        """
        The selected dye's reference spectrum (upper panel) and, per detector,
        the noise model's SD (yellow) with the learnt term's SD (red) at the
        99th percentile of the positives in the dye's control (lower panel).
        Detector m is drawn at m + 0.5, as in the Profiles Viewer.
        """
        for panel in (self._spectrum_panel, self._sd_panel):
            panel.clear()
        self._legend_layout.clear()
        self._plot_status.setText('')
        label = self._plot_combo.currentText()
        c = self.controller
        entry = c.experiment.process.get(vt.PROCESS_KEY) or {}
        desc = (entry.get('dyes') or {}).get(label)
        names, spectra = gu.fluor_names_and_spectra(c)
        if desc is None or spectra is None or label not in list(names):
            return
        s = np.asarray(spectra, dtype=np.float64)[list(names).index(label)]
        n = len(s)
        x = np.arange(n) + 0.5
        self._set_detector_ticks(n)
        self._spectrum_panel.plot(x, s, pen=pg.mkPen(color=REFERENCE_COLOR, width=2))
        self._legend_layout.addWidget(LegendEntry(REFERENCE_COLOR, f'{label} reference spectrum'))

        notes = []
        a = float(desc.get('dye_q99') or 0.0)
        state = self._noise_state()
        if state is not None and a > 0:
            model = state.model_for(desc.get('particle') == 'beads')
            sd = np.sqrt(model.variance((a * s)[np.newaxis, :])[0]) / a
            self._sd_panel.addItem(pg.BarGraphItem(x=x, height=sd, width=NOISE_BAR_WIDTH,
                                                   brush=pg.mkBrush(NOISE_COLOR), pen=pg.mkPen('k', width=0.5)))
            self._legend_layout.addWidget(LegendEntry(NOISE_COLOR, 'Detector noise SD'))
            notes.append(f'SDs at the 99th percentile of the positives in {desc.get("control", "")} '
                         f'({a:,.0f}).')
        elif state is None:
            notes.append('No noise model: the detector noise is not drawn.')
        else:
            notes.append('Learn the variant terms again to draw the detector noise.')

        terms = vt.load_terms(c.experiment.process, c.experiment_dir, list(names), n, entry.get('fingerprint'))
        f = list(names).index(label)
        if terms is not None and f in terms.fluor_idx:
            i = terms.fluor_idx.index(f)
            shapes, var = terms.shapes[i], terms.var[i]
            term_sd = np.sqrt(np.einsum('ld,l,ld->d', shapes, var, shapes))
            self._sd_panel.addItem(pg.BarGraphItem(x=x, height=term_sd, width=TERM_BAR_WIDTH,
                                                   brush=pg.mkBrush(TERM_COLOR), pen=pg.mkPen('k', width=0.5)))
            self._legend_layout.addWidget(LegendEntry(TERM_COLOR, 'Learnt term SD'))
            notes.append(f'Term: {len(var)} shape(s), rho_q99 {float(desc.get("rho_q99", 0.0)):.1f}.')
        else:
            notes.append(f'No term: {desc.get("reason") or "none learnt"}.')
        self._spectrum_panel.setXRange(-0.5, n - 0.5, padding=0.02)
        self._spectrum_panel.setYRange(0, 1)
        self._plot_status.setText(' '.join(notes))

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    def _comparison_ready(self) -> bool:
        return (self._noise_state() is not None and self._current_terms() is not None
                and (self._noise_aware() or not self._sample_has_af()))

    def _refresh_comparison_controls(self):
        self._cmp_run_btn.setEnabled(self._comparison_ready())
        if self._noise_state() is None:
            self._cmp_status.setText('Model the noise first (Noise page).')
        elif self._current_terms() is None:
            self._cmp_status.setText('Learn the variant terms first.')
        elif not self._comparison_ready():
            self._cmp_status.setText(NOISE_AWARE_NOTE)
        elif self._left is None:
            self._cmp_status.setText('')
        titles = TITLES if self._sample_has_af() else TITLES_NO_AF
        for r in self._rows:
            for plot, title in zip(r['plots'], titles):
                plot._has_af_channels = self._sample_has_af()
                if plot._title_text != title:
                    plot._title_text = title
                    plot._configure_title()

    def _clear_comparison_plots(self):
        for r in self._rows:
            for plot in r['plots']:
                plot.clear()
            r['label'].setText('')
            r['pair'] = None
        self._left = None
        self._right = None
        self._last_cmp_state = None
        self._pending_cmp_state = None

    def _run_comparison(self):
        if self._cmp_running:
            self._cmp_status.setText('Comparison already running — please wait.')
            return
        if wait_if_busy(self.controller, ('AutoSpectral comparison', id(self)),
                        lambda: self.is_active() and self._run_comparison(), self._cmp_status.setText):
            return
        c = self.controller
        if c.raw_event_data is None:
            self._cmp_status.setText('No sample loaded.')
            return
        if c.transfer_matrix is None:
            self._cmp_status.setText('No unmixing matrix — run spectral process first.')
            return
        state = self._noise_state()
        terms = self._current_terms()
        if state is None or terms is None or not self._comparison_ready():
            self._refresh_comparison_controls()
            return
        profiles = list(c.experiment.samples.get('sample_af_profiles', {}).get(c.current_sample_path, []) or [])
        try:
            job, note, key = noise_comparison_job(c, state, profiles, self._comparison_max_events_spin.value())
        except ValueError as exc:
            self._cmp_status.setText(str(exc))
            return
        af = job['af']
        job['variant_terms'] = terms
        job['af_bend'] = None if af is None or af.posterior is None else getattr(af.posterior, 'bend', None)
        state_key = (self._noise_key, key, terms.fingerprint)
        if state_key == self._last_cmp_state and self._left is not None:
            self._cmp_status.setText(f'No change — redrawing from cached result ({self._left.shape[0]:,} '
                                     f'events).{note}')
            self._initialise_comparison_plots(pick=False)
            return
        for r in self._rows:
            for plot in r['plots']:
                plot.set_status('Computing...')
        self._cmp_status.setText('Running the noise model on the current sample...')
        self._cmp_note = note
        self._pending_cmp_state = state_key
        self._cmp_running = True
        self._cmp_thread = QThread()
        self._cmp_worker = NoiseComparisonWorker(job)
        self._cmp_worker.moveToThread(self._cmp_thread)
        self._cmp_thread.started.connect(self._cmp_worker.run)
        self._cmp_worker.finished.connect(self._on_comparison_finished)
        self._cmp_worker.error.connect(self._on_comparison_error)
        self._cmp_worker.finished.connect(self._cmp_thread.quit)
        self._cmp_worker.error.connect(self._cmp_thread.quit)
        self._cmp_thread.finished.connect(self._cmp_thread.deleteLater)
        self._cmp_thread.finished.connect(self._on_cmp_thread_finished)
        self._cmp_thread.start()

    def _on_comparison_finished(self, left, right):
        self._left = left
        self._right = right
        self._last_cmp_state = self._pending_cmp_state
        self._cmp_status.setText(f'Done. {left.shape[0]:,} events.{self._cmp_note}')
        for r in self._rows:
            for plot in r['plots']:
                plot.set_status('')
        self._initialise_comparison_plots(pick=True)

    def _on_comparison_error(self, msg: str):
        for r in self._rows:
            for plot in r['plots']:
                plot.set_status('Error')
        self._cmp_status.setText(f'Error: {msg}')
        logger.error(f'Spectral Variants comparison error: {msg}')

    def _on_cmp_thread_finished(self):
        self._cmp_running = False
        self._cmp_thread = None
        self._cmp_worker = None

    def _pick_pairs(self) -> None:
        """The improvement and trade-off pairs of the current result, with their row captions."""
        c = self.controller
        names, _spectra = gu.fluor_names_and_spectra(c)
        names = list(names)
        fl_cols = list(c.experiment.settings['unmixed']['fluorescence_channel_ids'])
        terms = self._current_terms()
        pairs = [] if terms is None else term_pairs(self._left, self._right, fl_cols, terms)
        improved = [p for p in pairs if max(p[1], p[2]) < 1.0]
        widened = [p for p in pairs if min(p[1], p[2]) > TRADEOFF_RATIO]
        best = min(improved, key=lambda p: max(p[1], p[2]), default=None)
        worst = max(widened, key=lambda p: min(p[1], p[2]), default=None)
        captions = (
            ('Largest improvement: {d} → {t}, spread ×{r:.2f} (halves ×{h1:.2f}, ×{h2:.2f}) in {n:,} events '
             'where {d}\'s term acts.',
             f'No improvement that both halves of the events agree on (at least {MIN_PAIR_EVENTS} events where '
             'a term acts).'),
            ('Largest trade-off: {d} → {t}, spread ×{r:.2f} (halves ×{h1:.2f}, ×{h2:.2f}) in {n:,} events '
             'where {d}\'s term acts.',
             f'No trade-off: no fluorophore is more than {TRADEOFF_RATIO - 1:.0%} wider in both halves of the '
             'events where a term acts.'),
        )
        for r, pick, (found, none) in zip(self._rows, (best, worst), captions):
            if pick is None:
                r['pair'] = None
                r['label'].setText(none)
            else:
                ratio, h1, h2, f, t, n = pick
                r['pair'] = (fl_cols[f], fl_cols[t])
                r['label'].setText(found.format(d=names[f], t=names[t], r=ratio, h1=h1, h2=h2, n=n))
            r['splitter'].setVisible(r['pair'] is not None)

    def _initialise_comparison_plots(self, pick: bool):
        """
        Feed each row's plots: the fluorophore on x and the dye on y of the
        row's pair. A new result picks the pairs again; a redraw keeps the
        channel, scaling and gate choices.
        """
        if self._left is None or self._right is None:
            return
        if pick:
            self._pick_pairs()
        pnn = self.controller.experiment.settings['unmixed'].get('event_channels_pnn', [])
        for r in self._rows:
            if r['pair'] is None:
                continue
            ch_x, ch_y = pnn[r['pair'][1]], pnn[r['pair'][0]]
            left_plot = r['plots'][0]
            if not pick and left_plot._channel_x in pnn and left_plot._channel_y in pnn:
                ch_x, ch_y = left_plot._channel_x, left_plot._channel_y
            for plot, data in zip(r['plots'], (self._left, self._right)):
                kept = {}
                for ch in (plot._channel_x, plot._channel_y):
                    if ch and ch in plot._transformations:
                        tr = plot._transformations[ch]
                        kept[ch] = (tr.id, tr.limits, tr.logicle_w, tr.logicle_a)
                plot.set_event_data(data)
                plot.initialise_from_controller(ch_x, ch_y)
                for ch, (tid, limits, lw, la) in kept.items():
                    if ch in plot._transformations:
                        tr = plot._transformations[ch]
                        tr.logicle_w = lw
                        tr.logicle_a = la
                        tr.set_transform(tid, limits)
                plot._configure_axes()
                plot.redraw()

    # ------------------------------------------------------------------
    # Bus slots
    # ------------------------------------------------------------------

    def on_activated(self):
        """The page came on screen: refresh it and bring the comparison up to date."""
        self._refresh_all_guards()
        if self._cmp_run_btn.isEnabled():
            QTimer.singleShot(0, self._run_comparison)

    def _on_mode_change(self, mode):
        if mode == TAB_NAME and self.is_active():
            self.on_activated()

    def _on_sample_loaded(self, _path):
        QTimer.singleShot(0, self._on_sample_loaded_deferred)

    def _on_sample_loaded_deferred(self):
        if not self._available():
            return
        self._refresh_comparison_controls()
        if not self.is_active():
            self._clear_comparison_plots()
            return
        if self._cmp_run_btn.isEnabled():
            self._run_comparison()

    def _on_process_refreshed(self):
        self._refresh_all_guards()
