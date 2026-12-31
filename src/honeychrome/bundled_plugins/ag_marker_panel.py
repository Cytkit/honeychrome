"""
Automated Gating: page of the Import/Setup tab that makes gates from marker
names (see ag_gating_plan).

The user ticks populations in the tree of those that the panel can gate, or
takes the population names of a FlowJo workspace. The gates that this needs
are listed as they will be made, with the reason where one cannot be, and
enter the model when Make the gates is pressed.
"""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QCompleter, QFileDialog,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSplitter, QTreeWidget, QTreeWidgetItem,
                               QTreeWidgetItemIterator, QVBoxLayout, QWidget)

import ag_core
import ag_flowjo
import ag_gating_plan as gating_plan
import ag_review
from ag_cell_types import (HUMAN, MOUSE, STACKED_SEPARATOR, TISSUE_WORDS, detect_species,
                           split_label, stacked_labels, tissue_of_sample)
from ag_widgets import FilterBar, WrapRow, block_wheel, text_matches
from honeychrome.view_components.help_notes import set_column_help

log = ag_core.get_logger(__name__)

# Signs offered between the markers of a channel that carries several.
SEPARATORS = ('_', '/', '+', ',', ';', '|', '-')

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


def signs_from_text(text: str) -> str:
    """Gate markers from what was typed: 'CD3+ CD19-, TCR Va7.2+' becomes
    'CD3+;CD19-;TCR Va7.2+'. A marker ends at its sign, so that its name may
    hold spaces."""
    parts = re.split(r'[,;]+|(?<=[+-])\s+|(?<=[^\s]hi)\s+|(?<=[^\s]dim)\s+', text or '')
    return ';'.join(p.strip() for p in parts if p.strip())


def _items(tree):
    """Every item of *tree*, parents before their children."""
    it = QTreeWidgetItemIterator(tree)
    while it.value():
        yield it.value()
        it += 1


class _MarkerCompleter(QCompleter):
    """Completes the marker being typed at the end of a list of markers."""

    def splitPath(self, path):
        return [path[self._start(path):]]

    def pathFromIndex(self, index):
        text = self.widget().text()
        return text[:self._start(text)] + super().pathFromIndex(index)

    @staticmethod
    def _start(text):
        ends = [m.end() for m in re.finditer(r'(?:[+-]|hi|dim)\s+|[,;]\s*', text)]
        return ends[-1] if ends else 0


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
    separator    : sign between the markers of a channel that carries several.

    Ticking a population ticks those it is gated from; unticking one unticks
    those below it. Each species keeps a selection of its own.
    ``gatesRequested(gate_defs, plan, replace, species)`` is emitted when the
    gates are to be made, ``separatorChanged(sign)`` when another sign is chosen
    for channels with several markers.
    """

    gatesRequested = Signal(object, object, bool, str)
    separatorChanged = Signal(str)

    def __init__(self, channel_map, sample_keys, gate_names, start_dir=None, parent=None,
                 separator: str = STACKED_SEPARATOR):
        super().__init__(parent)
        self._channel_map = channel_map
        self._sample_keys = sample_keys
        self._gate_names = gate_names
        self._start_dir = start_dir or (lambda: '')
        self._map: dict = {}
        self._ticked: list[str] = []        # cell types, in the order they were ticked
        self._own: list[tuple] = []         # (name, parent path, markers)
        self._removed: list[str] = []       # paths taken out of the plan
        self._markers: dict[str, str] = {}  # path -> gate markers typed by the user
        self._kept: dict[str, tuple] = {}   # the four above, by species
        self._shown_species = ''
        self._flowjo = None                 # source of population names
        self._built: dict | None = None
        self._offered: list[dict] = []
        self._found: list[str] = []         # cell types the search shows
        self._tissues: list[str] = []
        self._timer = QTimer(self, singleShot=True, interval=150)
        self._timer.timeout.connect(self._update_plan)
        self._build_ui()
        self.cb_separator.setCurrentIndex(max(self.cb_separator.findData(separator), 0))
        self.cb_separator.currentIndexChanged.connect(lambda _i: self._on_separator())

    # -- construction ---------------------------------------------------------

    def _build_ui(self):
        body = QVBoxLayout(self)
        body.setContentsMargins(6, 6, 6, 6)
        intro = QLabel("Tick the populations you want. The gates that lead to them are made from "
                       "the markers of this panel, ready to train; nothing needs to be drawn.")
        intro.setWordWrap(True)
        body.addWidget(intro)

        self.cb_species = block_wheel(QComboBox())
        self.cb_species.addItem("Human", HUMAN)
        self.cb_species.addItem("Mouse", MOUSE)
        self.cb_species.setToolTip(
            "Species of the cells, which decides the cell types offered and the expression "
            "expected of them. It is first set from the markers of the panel. Each species "
            "keeps its own selection.")
        self.lbl_sample = QLabel("Sample:")
        self.cb_sample = block_wheel(QComboBox())
        self.cb_sample.addItem("PBMC or tissue cells", gating_plan.SAMPLE_DEFAULT)
        self.cb_sample.addItem("Whole blood", gating_plan.WHOLE_BLOOD)
        self.cb_sample.setToolTip(
            "Whole blood keeps the granulocytes in the first scatter gate. Choose it for lysed "
            "or fixed whole blood.")
        self.cb_tissue = block_wheel(QComboBox())
        self.cb_tissue.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.cb_tissue.setToolTip(
            "Offers the cell types that live in one tissue only, such as microglia. They are "
            "gated only in samples whose names mention that tissue, or no tissue at all.")
        self.lbl_species = QLabel("")
        self.lbl_species.setStyleSheet("color: #777;")
        body.addWidget(WrapRow(QLabel("Species:"), self.cb_species, self.lbl_sample, self.cb_sample,
                               QLabel("Tissue:"), self.cb_tissue, self.lbl_species))
        self.cb_separator = block_wheel(QComboBox())
        for sign in SEPARATORS:
            self.cb_separator.addItem(f"{sign}   (CD4{sign}IgM)", sign)
        self.cb_separator.setToolTip(
            "For panels with two or more markers on one fluorophore, told apart by the cells they "
            "are on. Choose the sign you write between them in the antigen names of the Spectral "
            "Model, e.g. CD4_IgM. Names such as PD-1 and F4/80 stay whole. The choice is kept "
            "for all experiments.")
        self.lbl_stacked = QLabel("")
        self.lbl_stacked.setStyleSheet("color: #777;")
        body.addWidget(WrapRow(QLabel("Stacked markers written with:"), self.cb_separator,
                               self.lbl_stacked))

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        left = QWidget()
        box = QVBoxLayout(left)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(QLabel("<b>Populations this panel can gate</b>"))
        self.filter_bar = FilterBar([('all', 'All'), ('ticked', 'Ticked')],
                                    placeholder="Search populations or markers")
        self.filter_bar.changed.connect(lambda _t, _m: self._apply_filter())
        self.btn_all = QPushButton("Select all")
        self.btn_all.setToolTip(
            "Tick every population of the list. After a search, only those found, with the "
            "populations they are gated from.")
        self.btn_all.clicked.connect(lambda: self._tick_shown(True))
        self.btn_none = QPushButton("Clear")
        self.btn_none.setToolTip("Untick every population of the list, or those a search found.")
        self.btn_none.clicked.connect(lambda: self._tick_shown(False))
        self.btn_flowjo = QPushButton("Take names from FlowJo…")
        self.btn_flowjo.setToolTip(
            "Use the population names of a FlowJo workspace (.wsp, .wspt) as the hierarchy. "
            "Its drawn gates are not used: every gate is calculated from the names.")
        self.btn_flowjo.clicked.connect(self._choose_flowjo)
        self.lbl_flowjo = QLabel("")
        self.chk_keep = QCheckBox("Keep its hierarchy")
        self.chk_keep.setChecked(True)
        self.chk_keep.setToolTip(
            "Ticked: the populations stay in the order of the FlowJo workspace. Unticked: only "
            "the cell types it names are taken, and gated by their usual markers.")
        self.chk_keep.setVisible(False)
        self.btn_forget = QPushButton("Clear names")
        self.btn_forget.setToolTip("Stop using the FlowJo population names.")
        self.btn_forget.setVisible(False)
        self.btn_forget.clicked.connect(lambda: self.set_flowjo_source(None))
        box.addWidget(WrapRow(self.btn_all, self.btn_none, self.btn_flowjo, self.lbl_flowjo,
                              self.chk_keep, self.btn_forget))
        box.addWidget(self.filter_bar)
        self.tree_types = QTreeWidget()
        self.tree_types.setHeaderLabels(["Population", "Markers"])
        set_column_help(self.tree_types, {
            'Population': (
                'Cell type of the cell type database, below the population it is gated from. Tick it to gate '
                'it; the populations above it are ticked with it.'),
            'Markers': 'The markers that define it among the population above.'})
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
            'Markers': 'The markers it is gated on. Double-click to change them.',
            'Note': 'What was assumed, or, in red, why the population cannot be gated.'})
        self.tree_plan.setUniformRowHeights(True)
        self.tree_plan.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree_plan.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tree_plan.itemSelectionChanged.connect(self._show_own_parent)
        self.tree_plan.itemDoubleClicked.connect(self._edit_markers)
        self.tree_plan.itemChanged.connect(self._on_markers_edited)
        box.addWidget(self.tree_plan, stretch=1)

        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("Name, e.g. PD-1+ CD8")
        self.ed_name.setToolTip("Name of a population of your own.")
        self.cb_parent = block_wheel(QComboBox())
        self.cb_parent.setMinimumContentsLength(14)
        self.cb_parent.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_parent.setToolTip(
            "The population it is gated from. Selecting a population in the list above chooses it.")
        self.ed_markers = QLineEdit()
        self.ed_markers.setPlaceholderText("Markers, e.g. PD-1+ CD39-")
        self.ed_markers.setToolTip(
            "Markers that define it, each followed by +, -, hi or dim, with a space between "
            "them.")
        self.btn_own = QPushButton("Add population")
        self.btn_own.setToolTip("Add your own population to the gates that will be made.")
        self.btn_own.clicked.connect(self._add_own)
        self.ed_markers.returnPressed.connect(self._add_own)
        self.btn_remove = QPushButton("Remove selected")
        self.btn_remove.setToolTip("Leave out the selected populations and those below them.")
        self.btn_remove.clicked.connect(self._remove_selected)
        for w in (self.ed_name, self.ed_markers):
            w.setMinimumWidth(170)
        box.addWidget(WrapRow(QLabel("Your own:"), self.ed_name, QLabel("below"), self.cb_parent,
                              self.ed_markers, self.btn_own, self.btn_remove))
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
            "Use these gates as the model, in place of any gates it has and their training.")
        font = self.btn_replace.font()
        font.setBold(True)
        self.btn_replace.setFont(font)
        self.btn_add.clicked.connect(lambda: self._request(False))
        self.btn_replace.clicked.connect(lambda: self._request(True))
        for b in (self.btn_add, self.btn_replace):
            row.addWidget(b)
        body.addLayout(row)

        self.cb_species.currentIndexChanged.connect(lambda _i: self._on_species())
        self.cb_sample.currentIndexChanged.connect(lambda _i: self._schedule())
        self.cb_tissue.currentIndexChanged.connect(lambda _i: self._fill_types())
        self.chk_keep.toggled.connect(lambda _on: self._schedule())

    # -- state ------------------------------------------------------------------

    def species(self) -> str:
        return self.cb_species.currentData() or HUMAN

    def separator(self) -> str:
        """The sign between the markers of a channel that carries several."""
        return self.cb_separator.currentData() or STACKED_SEPARATOR

    def _on_separator(self):
        self.separatorChanged.emit(self.separator())
        self.open()

    def _show_stacked(self, channel_map: dict):
        """Say which channels were read as carrying several markers."""
        stacked = [" and ".join(split_label(label)) for channel, label in channel_map.items()
                   if label != channel and len(split_label(label)) > 1]
        self.lbl_stacked.setText(
            f"{len(stacked)} channel{'s' if len(stacked) != 1 else ''} with several markers"
            if stacked else "No channel with several markers")
        self.lbl_stacked.setToolTip("\n".join(stacked))

    def open(self):
        """Read the panel of the experiment and offer its populations. What
        was ticked before stays when the panel is the same."""
        channel_map = stacked_labels(self._channel_map() or {}, self.separator())
        self._show_stacked(channel_map)
        tissues = sorted({t for k in self._sample_keys() or () for t in tissue_of_sample(k).split(';')
                          if t and t != 'Blood'})
        if (channel_map, tissues) == (self._map, self._tissues) and self._offered:
            self._schedule()        # the gates of the model may have changed
            return
        if channel_map != self._map:
            self._map = channel_map
            self._kept = {}
            self._take_selection('')
            found = detect_species(channel_map)
            markers = found[found['species']] if found['species'] else []
            self.lbl_species.setText(
                f"The markers look {found['species']}: {', '.join(markers[:4])}." if markers else "")
            self.cb_species.blockSignals(True)
            self.cb_species.setCurrentIndex(max(self.cb_species.findData(found['species'] or HUMAN), 0))
            self.cb_species.blockSignals(False)
            self._shown_species = self.species()
            stained = sorted({m for label in channel_map.values() for m in split_label(label)},
                             key=str.casefold)
            completer = _MarkerCompleter(stained, self.ed_markers)
            completer.setCaseSensitivity(Qt.CaseInsensitive)
            self.ed_markers.setCompleter(completer)
        self._tissues = tissues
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

    def _take_selection(self, species: str):
        """Use the selection kept for *species*, or an empty one."""
        self._ticked, self._own, self._removed, self._markers = \
            self._kept.get(species) or ([], [], [], {})

    def _on_species(self):
        if self.species() != self._shown_species:
            self._kept[self._shown_species] = (self._ticked, self._own, self._removed, self._markers)
            self._shown_species = self.species()
            self._take_selection(self._shown_species)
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
        items = {}
        for r in self._offered:
            item = QTreeWidgetItem([r['cell_type'], markers_text(r['gate_markers'])])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            items[r['cell_type']] = item
        for r in self._offered:
            up = items.get(r['parent'])
            (up.addChild if up is not None else self.tree_types.addTopLevelItem)(
                items[r['cell_type']])
        self.tree_types.expandAll()
        self.tree_types.blockSignals(False)
        self._show_ticks()
        for c in (0, 1):
            self.tree_types.resizeColumnToContents(c)
        self._schedule()

    def _apply_filter(self):
        """Show the populations of the search and "show" choice, below those
        they are gated from."""
        text, ticked = self.filter_bar.text(), self.filter_bar.mode() == 'ticked'
        self._found = []
        items = list(_items(self.tree_types))
        for item in items:
            item.setHidden(True)
        for item in items:
            if (not text or text_matches(text, item.text(0), item.text(1))) and (
                    not ticked or item.checkState(0) == Qt.Checked):
                self._found.append(item.text(0))
                while item is not None:
                    item.setHidden(False)
                    item = item.parent()

    def _show_ticks(self):
        self.tree_types.blockSignals(True)
        for item in _items(self.tree_types):
            item.setCheckState(0, Qt.Checked if item.text(0) in self._ticked else Qt.Unchecked)
        self.tree_types.blockSignals(False)
        self._apply_filter()

    def _on_ticked(self, item, column):
        if column == 0:
            self.tick([item.text(0)], item.checkState(0) == Qt.Checked)

    def _tick_shown(self, on: bool):
        self.tick(self._found, on)

    def tick(self, names, on: bool = True):
        """Tick the cell types *names* and those they are gated from, or
        untick them and those below."""
        up = {r['cell_type']: r['parent'] for r in self._offered}
        names, ticked = {n for n in names if n in up}, set(self._ticked)
        if on:
            for name in names:
                while name in up and name not in ticked:
                    ticked.add(name)
                    name = up[name]
            self._removed = []
        else:
            for name in up:
                above = name
                while above in up and above not in names:
                    above = up[above]
                if above in names:
                    ticked.discard(name)
        self._ticked = [n for n in up if n in ticked]
        self._show_ticks()
        self._schedule()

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
        self._own, self._removed, self._markers = [], [], {}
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
        for r in rows:
            if r['path'] in self._markers:
                r.update(gate_markers=self._markers[r['path']], note='')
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
        self.btn_add.setEnabled(ready)
        self.btn_add.setVisible(bool(self._gate_names()))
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
                "Tick populations, press Select all, or take the names from FlowJo."
                if any(not (r['gate_markers'] or '').startswith('scatter:') for r in self._offered)
                else
                "No populations to offer yet: the Spectral Model has no antigens that define a cell "
                "type of this species. Enter them there, then come back to this page.")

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
            if self._can_edit(r['gate_markers']):
                item.setFlags(item.flags() | Qt.ItemIsEditable)
            up = items.get(gating_plan.parent_path(r['path']))
            (up.addChild if up is not None else self.tree_plan.addTopLevelItem)(item)
            items[r['path']] = item
            item.setSelected(r['path'] in chosen)
        self.tree_plan.expandAll()
        self.tree_plan.header().setSectionResizeMode(QHeaderView.Interactive)
        for c in (0, 1):
            self.tree_plan.resizeColumnToContents(c)
        self.tree_plan.blockSignals(False)
        before = self.cb_parent.currentData()
        self.cb_parent.clear()
        for r in rows:
            depth = len(gating_plan.path_names(r['path'])) - 1
            self.cb_parent.addItem('  ' * depth + r['population'], r['path'])
        at = self.cb_parent.findData(before)
        self.cb_parent.setCurrentIndex(at if at >= 0 else self.cb_parent.count() - 1)
        self._show_own_parent()

    @staticmethod
    def _can_edit(gate_markers) -> bool:
        """Whether the gate markers are a plain list of markers and signs."""
        try:
            gating_plan.parse_signs(gate_markers or '')
        except gating_plan.PlanError:
            return False
        return not gate_markers.startswith(('any ', 'clean ', 'not '))

    def _edit_markers(self, item, column):
        if column == 1 and item.flags() & Qt.ItemIsEditable:
            self.tree_plan.editItem(item, 1)

    def _on_markers_edited(self, item, column):
        """Use the markers typed in the list, or put back those it had."""
        if column != 1:
            return
        markers = signs_from_text(item.text(1))
        if self._can_edit(markers):
            self._markers[item.data(0, PATH_ROLE)] = markers
        else:
            QMessageBox.information(self, "Markers", "Write each marker followed by +, -, hi or dim, "
                                                     "with a space between them, e.g. CD3+ CD19-.")
        self._schedule()

    def _selected_paths(self) -> list[str]:
        return [i.data(0, PATH_ROLE) for i in self.tree_plan.selectedItems()]

    def _show_own_parent(self):
        paths = self._selected_paths()
        if len(paths) == 1:
            self.cb_parent.setCurrentIndex(self.cb_parent.findData(paths[0]))
        self.btn_own.setEnabled(self.cb_parent.count() > 0)
        self.btn_remove.setEnabled(bool(paths))

    def _add_own(self):
        """Add the population that was typed below the chosen one."""
        parent = self.cb_parent.currentData()
        if not parent:
            return
        new = (self.ed_name.text().strip(), parent, signs_from_text(self.ed_markers.text()))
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
        self.tick([p.rpartition(gating_plan.SEP)[2] for p in paths], False)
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
