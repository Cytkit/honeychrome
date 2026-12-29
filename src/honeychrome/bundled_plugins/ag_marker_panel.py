"""
Automated Gating: page of the Import/Setup tab that makes gates from marker
names (see ag_gating_plan).

The user picks populations from those that the panel can gate, or takes the
population names of a FlowJo workspace. The gates that this needs are listed
as they will be made, with the reason where one cannot be, and enter the
model when Add or Replace is pressed.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QSplitter,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import ag_core
import ag_flowjo
import ag_gating_plan as gating_plan
import ag_review
from ag_cell_types import (HUMAN, MOUSE, TISSUE_WORDS, detect_species,
                           tissue_of_sample)
from ag_widgets import FilterBar, block_wheel, text_matches
from honeychrome.view_components.help_notes import set_column_help

log = ag_core.get_logger(__name__)

PATH_ROLE = int(Qt.UserRole) + 1
_ALERT = '#a00000'
_SCATTER_TEXT = {'scatter:cells': 'FSC and SSC', 'scatter:singlets': 'area against height',
                 'scatter:lymphocytes': 'FSC and SSC of lymphocytes', 'same': 'as the population above'}


def markers_text(gate_markers: str | None) -> str:
    """A row's gate markers in words: 'CD3+ CD19-'."""
    if not gate_markers:
        return ''
    if gate_markers in _SCATTER_TEXT:
        return _SCATTER_TEXT[gate_markers]
    if gate_markers.startswith('clean '):
        return f"{gate_markers[6:].replace(';', ' ')} (second cut)"
    if gate_markers.startswith('any '):
        return ' or '.join(gate_markers[4:].split(';'))
    return gate_markers.replace(';', ' ')


def unique_gate_names(gate_defs: list[dict], taken) -> list[dict]:
    """*gate_defs* with the names that are in *taken* numbered: 'Cells (2)'."""
    used = set(taken) | {g['gate_name'] for g in gate_defs}
    for g in gate_defs:
        name = g['gate_name']
        if name not in taken:
            continue
        n = 2
        while f'{name} ({n})' in used:
            n += 1
        used.add(f'{name} ({n})')
        g['gate_name'] = f'{name} ({n})'
        ag_review.rename_references(gate_defs, name, g['gate_name'])
    return gate_defs


class MarkerGatesPanel(QWidget):
    """Page that makes gates from marker names.

    channel_map  : callable -> {channel: marker or channel name}.
    sample_keys  : callable -> keys of the samples, whose names tell tissues.
    gate_names   : callable -> names of the gates in the model.

    ``gatesRequested(gate_defs, plan, replace, species)`` is emitted when Add
    or Replace is pressed, and ``closeRequested`` to leave the page.
    """

    gatesRequested = Signal(object, object, bool, str)
    closeRequested = Signal()

    def __init__(self, channel_map, sample_keys, gate_names, start_dir=None, parent=None):
        super().__init__(parent)
        self._channel_map = channel_map
        self._sample_keys = sample_keys
        self._gate_names = gate_names
        self._start_dir = start_dir or (lambda: '')
        self._map: dict = {}
        self._ticked: list[str] = []        # cell types, in the order they were ticked
        self._own: list[tuple] = []         # (name, parent path, markers)
        self._removed: list[str] = []       # paths taken out of the plan
        self._flowjo = None                 # source of population names
        self._built: dict | None = None
        self._offered: list[dict] = []
        self._timer = QTimer(self, singleShot=True, interval=150)
        self._timer.timeout.connect(self._update_plan)
        self._build_ui()

    # -- construction ---------------------------------------------------------

    def _build_ui(self):
        body = QVBoxLayout(self)
        body.setContentsMargins(6, 6, 6, 6)
        intro = QLabel("Tick the populations you want. The gates that lead to them are made from "
                       "the markers of this panel, ready to train; nothing needs to be drawn.")
        intro.setWordWrap(True)
        body.addWidget(intro)

        row = QHBoxLayout()
        row.addWidget(QLabel("Species:"))
        self.cb_species = block_wheel(QComboBox())
        self.cb_species.addItem("Human", HUMAN)
        self.cb_species.addItem("Mouse", MOUSE)
        self.cb_species.setToolTip(
            "Species of the cells, which decides the cell types offered and the expression "
            "expected of them. It is first set from the markers of the panel.")
        row.addWidget(self.cb_species)
        self.lbl_sample = QLabel("Sample:")
        row.addWidget(self.lbl_sample)
        self.cb_sample = block_wheel(QComboBox())
        self.cb_sample.addItem("PBMC or tissue cells", gating_plan.SAMPLE_DEFAULT)
        self.cb_sample.addItem("Whole blood", gating_plan.WHOLE_BLOOD)
        self.cb_sample.setToolTip(
            "Whole blood keeps the granulocytes in the first scatter gate. Choose it for lysed "
            "or fixed whole blood.")
        row.addWidget(self.cb_sample)
        row.addWidget(QLabel("Tissue:"))
        self.cb_tissue = block_wheel(QComboBox())
        self.cb_tissue.setToolTip(
            "Offers the cell types that live in one tissue only, such as microglia. They are "
            "gated only in samples whose names mention that tissue, or no tissue at all.")
        row.addWidget(self.cb_tissue)
        row.addStretch()
        body.addLayout(row)

        names_row = QHBoxLayout()
        self.btn_flowjo = QPushButton("Take names from FlowJo")
        self.btn_flowjo.setToolTip(
            "Use the population names of a FlowJo workspace (.wsp, .wspt) as the hierarchy. "
            "Its drawn gates are not used: every gate is calculated from the names.")
        self.btn_flowjo.clicked.connect(self._choose_flowjo)
        names_row.addWidget(self.btn_flowjo)
        self.chk_keep = QCheckBox("Keep its hierarchy")
        self.chk_keep.setChecked(True)
        self.chk_keep.setToolTip(
            "Ticked: the populations stay in the order of the FlowJo workspace. Unticked: only "
            "the cell types it names are taken, and gated by their usual markers.")
        self.chk_keep.setVisible(False)
        names_row.addWidget(self.chk_keep)
        self.btn_forget = QPushButton("Clear names")
        self.btn_forget.setToolTip("Stop using the FlowJo population names.")
        self.btn_forget.setVisible(False)
        self.btn_forget.clicked.connect(lambda: self.set_flowjo_source(None))
        names_row.addWidget(self.btn_forget)
        self.lbl_flowjo = QLabel("")
        names_row.addWidget(self.lbl_flowjo, stretch=1)
        body.addLayout(names_row)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        left = QWidget()
        box = QVBoxLayout(left)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(QLabel("<b>Populations this panel can gate</b>"))
        self.filter_bar = FilterBar([('all', 'All'), ('ticked', 'Ticked')],
                                    placeholder="Search populations or markers")
        self.filter_bar.changed.connect(lambda _t, _m: self._apply_filter())
        box.addWidget(self.filter_bar)
        self.tree_types = QTreeWidget()
        self.tree_types.setHeaderLabels(["Population", "Markers", "Below"])
        set_column_help(self.tree_types, {
            'Population': 'Cell type of the cell type database. Tick it to gate it.',
            'Markers': 'The markers that define it among the population above.',
            'Below': 'The population it is gated from, which is added by itself.'})
        self.tree_types.setRootIsDecorated(False)
        self.tree_types.setUniformRowHeights(True)
        self.tree_types.setMinimumHeight(260)
        self.tree_types.itemChanged.connect(self._on_ticked)
        box.addWidget(self.tree_types, stretch=1)
        split.addWidget(left)

        right = QWidget()
        box = QVBoxLayout(right)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(QLabel("<b>Gates that will be made</b>"))
        self.tree_plan = QTreeWidget()
        self.tree_plan.setHeaderLabels(["Population", "Markers", "Note"])
        set_column_help(self.tree_plan, {
            'Population': 'The populations of the new gates, each below the one it is gated from.',
            'Markers': 'The markers it is gated on.',
            'Note': 'What was assumed, or, in red, why the population cannot be gated.'})
        self.tree_plan.setUniformRowHeights(True)
        self.tree_plan.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree_plan.itemSelectionChanged.connect(self._show_own_parent)
        box.addWidget(self.tree_plan, stretch=1)

        own = QHBoxLayout()
        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("Own population, e.g. PD-1+ CD8")
        self.ed_name.setToolTip("Name of a population of your own.")
        self.ed_markers = QLineEdit()
        self.ed_markers.setPlaceholderText("Markers, e.g. PD-1+ CD39-")
        self.ed_markers.setToolTip(
            "Markers that define it, each followed by +, -, hi or dim, with a space between "
            "them. It goes below the population selected in the list above.")
        self.btn_own = QPushButton("Add below selected")
        self.btn_own.setToolTip("Add your own population below the selected one.")
        self.btn_own.clicked.connect(self._add_own)
        self.btn_remove = QPushButton("Remove")
        self.btn_remove.setToolTip("Leave out the selected populations and those below them.")
        self.btn_remove.clicked.connect(self._remove_selected)
        for w in (self.ed_name, self.ed_markers, self.btn_own, self.btn_remove):
            own.addWidget(w)
        box.addLayout(own)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setSizes([700, 700])
        body.addWidget(split, stretch=1)

        row = QHBoxLayout()
        self.lbl_state = QLabel("")
        self.lbl_state.setWordWrap(True)
        row.addWidget(self.lbl_state, stretch=1)
        self.btn_add = QPushButton("Add to the gates")
        self.btn_add.setToolTip(
            "Add these gates beside those of the model. A gate whose name is taken gets a number.")
        self.btn_replace = QPushButton("Replace the gates")
        self.btn_replace.setToolTip(
            "Use these gates as the model, in place of its gates and their training.")
        self.btn_close = QPushButton("Close")
        self.btn_close.setToolTip("Leave this page without changing the gates.")
        self.btn_add.clicked.connect(lambda: self._request(False))
        self.btn_replace.clicked.connect(lambda: self._request(True))
        self.btn_close.clicked.connect(self.closeRequested.emit)
        for b in (self.btn_add, self.btn_replace, self.btn_close):
            row.addWidget(b)
        body.addLayout(row)

        self.cb_species.currentIndexChanged.connect(lambda _i: self._on_species())
        self.cb_sample.currentIndexChanged.connect(lambda _i: self._schedule())
        self.cb_tissue.currentIndexChanged.connect(lambda _i: self._fill_types())
        self.chk_keep.toggled.connect(lambda _on: self._schedule())

    # -- state ------------------------------------------------------------------

    def species(self) -> str:
        return self.cb_species.currentData() or HUMAN

    def open(self):
        """Read the panel of the experiment and offer its populations. What
        was ticked before stays when the panel is the same."""
        channel_map = dict(self._channel_map() or {})
        tissues = sorted({t for k in self._sample_keys() or () for t in tissue_of_sample(k).split(';')
                          if t and t != 'Blood'})
        if channel_map != self._map:
            self._map = channel_map
            self._ticked, self._own, self._removed = [], [], []
            found = detect_species(channel_map)['species']
            self.cb_species.blockSignals(True)
            self.cb_species.setCurrentIndex(max(self.cb_species.findData(found or HUMAN), 0))
            self.cb_species.blockSignals(False)
        before = self.cb_tissue.currentText()
        self.cb_tissue.blockSignals(True)
        self.cb_tissue.clear()
        if tissues:
            self.cb_tissue.addItem(f"From sample names: {', '.join(tissues)}", ';'.join(tissues))
        self.cb_tissue.addItem("None in particular", '')
        for t in TISSUE_WORDS:
            self.cb_tissue.addItem(t, t)
        self.cb_tissue.setCurrentIndex(max(self.cb_tissue.findText(before), 0))
        self.cb_tissue.blockSignals(False)
        self._on_species()

    def _on_species(self):
        human = self.species() == HUMAN
        self.cb_sample.setVisible(human)
        self.lbl_sample.setVisible(human)
        self._fill_types()

    def _fill_types(self):
        tissues = [t for t in str(self.cb_tissue.currentData() or '').split(';') if t]
        try:
            self._offered = gating_plan.gateable_populations(self._map, self.species(), tissues)
        except Exception:
            log.exception("the populations of the panel could not be listed")
            self._offered = []
        names = {r['cell_type'] for r in self._offered}
        self._ticked = [t for t in self._ticked if t in names]
        self.tree_types.blockSignals(True)
        self.tree_types.clear()
        for r in self._offered:
            item = QTreeWidgetItem([r['cell_type'], markers_text(r['gate_markers']), r['parent']])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked if r['cell_type'] in self._ticked else Qt.Unchecked)
            self.tree_types.addTopLevelItem(item)
        self.tree_types.blockSignals(False)
        for c in (0, 1):
            self.tree_types.resizeColumnToContents(c)
        self._apply_filter()
        self._schedule()

    def _apply_filter(self):
        text, ticked = self.filter_bar.text(), self.filter_bar.mode() == 'ticked'
        for i in range(self.tree_types.topLevelItemCount()):
            item = self.tree_types.topLevelItem(i)
            shown = text_matches(text, *(item.text(c) for c in range(3))) if text else True
            item.setHidden(not shown or (ticked and item.checkState(0) != Qt.Checked))

    def _on_ticked(self, item, column):
        if column != 0:
            return
        name = item.text(0)
        if item.checkState(0) == Qt.Checked:
            if name not in self._ticked:
                self._ticked.append(name)
                self._removed = []
        elif name in self._ticked:
            self._ticked.remove(name)
        self._schedule()

    def tick(self, names):
        """Tick the cell types *names*, as a user would."""
        for i in range(self.tree_types.topLevelItemCount()):
            item = self.tree_types.topLevelItem(i)
            if item.text(0) in names:
                item.setCheckState(0, Qt.Checked)

    # -- FlowJo names -------------------------------------------------------------

    def _choose_flowjo(self):
        path, _ = QFileDialog.getOpenFileName(self, "Take population names from FlowJo",
                                              str(self._start_dir() or ''),
                                              "FlowJo workspaces (*.wsp *.wspt);;All files (*)")
        if not path:
            return
        try:
            source = ag_flowjo.read_workspace(path).default_source()
        except Exception as exc:
            log.exception("could not read %s", path)
            QMessageBox.warning(self, "FlowJo workspace", f"Could not read the workspace:\n{exc}")
            return
        if source is None:
            QMessageBox.information(self, "FlowJo workspace", "This workspace has no populations.")
            return
        self.set_flowjo_source(source, Path(path).name)

    def set_flowjo_source(self, source, name: str = ''):
        """Use the population names of *source* (ag_flowjo.FJSource), or none."""
        self._flowjo = source
        self._own, self._removed = [], []
        self.chk_keep.setVisible(source is not None)
        self.btn_forget.setVisible(source is not None)
        self.lbl_flowjo.setText("" if source is None else f"Names of {source.name or name} in {name}")
        self._schedule()

    # -- the plan -------------------------------------------------------------------

    def _schedule(self):
        self._built = None
        self.btn_add.setEnabled(False)
        self.btn_replace.setEnabled(False)
        self._timer.start()

    def plan(self) -> list[dict]:
        """The rows of the gates to make; raises PlanError."""
        species = self.species()
        rows = []
        if self._flowjo is not None:
            rows = gating_plan.plan_flowjo(self._flowjo, self._map, species,
                                           self.chk_keep.isChecked())
        rows = gating_plan.add_populations(rows, self._ticked, self._map, species)
        for name, parent, markers in self._own:
            if not parent or parent in {r['path'] for r in rows}:
                rows = gating_plan.add_own(rows, name, parent, markers)
        return gating_plan.tree_order(gating_plan.remove_populations(rows, self._removed))

    def _update_plan(self):
        """Make the gates of the current choice and show them."""
        self._timer.stop()
        self._built, rows, problem = None, [], ''
        try:
            rows = self.plan()
            if rows:
                sample = (self.cb_sample.currentData() if self.species() == HUMAN
                          else gating_plan.SAMPLE_DEFAULT)
                self._built = gating_plan.build_gates(rows, self._map, self.species(), sample)
                rows = gating_plan.tree_order(self._built['plan'])
        except gating_plan.PlanError as exc:
            problem = str(exc)
        except Exception as exc:
            log.exception("the gates could not be made")
            problem = f"The gates could not be made: {exc}"
        self._show_plan(rows)
        ready = self._built is not None
        self.btn_add.setEnabled(ready and bool(self._gate_names()))
        self.btn_replace.setEnabled(ready)
        self.btn_replace.setText("Replace the gates" if self._gate_names() else "Make the gates")
        if problem:
            self.lbl_state.setText(f"<span style='color:{_ALERT}'>{problem}</span>")
        elif ready:
            left_out = sum(1 for r in rows if not r.get('gate'))
            self.lbl_state.setText(
                f"{len(self._built['gate_defs'])} gates for {len(rows) - left_out} populations"
                + (f"; {left_out} cannot be gated (red)." if left_out else "."))
        else:
            self.lbl_state.setText(
                "Tick a population, or take the names from FlowJo." if self._offered else
                "This panel has no markers that define a cell type of this species. Check the "
                "antigens in the Spectral Model.")

    def _show_plan(self, rows):
        chosen = {i.data(0, PATH_ROLE) for i in self.tree_plan.selectedItems()}
        self.tree_plan.blockSignals(True)
        self.tree_plan.clear()
        items = {}
        for r in rows:
            item = QTreeWidgetItem([r['population'], markers_text(r['gate_markers']),
                                    r.get('note') or ''])
            item.setData(0, PATH_ROLE, r['path'])
            item.setToolTip(2, r.get('note') or '')
            if self._built is not None and not r.get('gate'):
                for c in range(3):
                    item.setForeground(c, Qt.red)
            up = items.get(gating_plan.parent_path(r['path']))
            (up.addChild if up is not None else self.tree_plan.addTopLevelItem)(item)
            items[r['path']] = item
            item.setSelected(r['path'] in chosen)
        self.tree_plan.expandAll()
        self.tree_plan.header().setSectionResizeMode(QHeaderView.Interactive)
        for c in (0, 1):
            self.tree_plan.resizeColumnToContents(c)
        self.tree_plan.blockSignals(False)
        self._show_own_parent()

    def _selected_paths(self) -> list[str]:
        return [i.data(0, PATH_ROLE) for i in self.tree_plan.selectedItems()]

    def _show_own_parent(self):
        n = len(self._selected_paths())
        self.btn_own.setEnabled(n == 1)
        self.btn_remove.setEnabled(n > 0)

    def _add_own(self):
        """Add the population of the two text boxes below the selected one."""
        selected = self._selected_paths()
        if len(selected) != 1:
            return
        markers = ';'.join(self.ed_markers.text().replace(',', ' ').replace(';', ' ').split())
        new = (self.ed_name.text().strip(), selected[0], markers)
        try:
            gating_plan.add_own(self.plan(), *new)
        except gating_plan.PlanError as exc:
            QMessageBox.information(self, "Own population", str(exc))
            return
        self._own.append(new)
        self._removed = [p for p in self._removed if p != gating_plan.SEP.join([new[1], new[0]])]
        self.ed_name.clear()
        self.ed_markers.clear()
        self._schedule()

    def _remove_selected(self):
        paths = self._selected_paths()
        gone = {(n, p, m) for n, p, m in self._own if gating_plan.SEP.join([p, n]) in paths}
        self._own = [o for o in self._own if o not in gone]
        self._removed = list(dict.fromkeys(self._removed + paths))
        names = {p: p.rpartition(gating_plan.SEP)[2] for p in paths}
        below = [t for t in self._ticked if any(t == n for n in names.values())]
        if below:
            self._ticked = [t for t in self._ticked if t not in below]
            self.tree_types.blockSignals(True)
            for i in range(self.tree_types.topLevelItemCount()):
                item = self.tree_types.topLevelItem(i)
                if item.text(0) in below:
                    item.setCheckState(0, Qt.Unchecked)
            self.tree_types.blockSignals(False)
        self._schedule()

    # -- handing over -------------------------------------------------------------------

    def _request(self, replace: bool):
        if self._timer.isActive():
            self._update_plan()
        if self._built is None:
            return
        taken = set(self._gate_names())
        if replace and taken and QMessageBox.question(
                self, "Replace the gates",
                f"This will replace the current {len(taken)} gate(s), and their training, with "
                f"{len(self._built['gate_defs'])} new gate(s).\n\nContinue?") != QMessageBox.Yes:
            return
        gate_defs = deepcopy(self._built['gate_defs'])
        if not replace:
            gate_defs = unique_gate_names(gate_defs, taken)
        plan, species = self._built['plan'], self.species()
        if not replace:
            # The next gates to add start from an empty selection.
            self._ticked = []
            self.set_flowjo_source(None)
            self._fill_types()
        self.gatesRequested.emit(gate_defs, plan, replace, species)
