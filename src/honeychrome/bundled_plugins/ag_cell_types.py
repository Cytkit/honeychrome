"""
Automated Gating: marker names, species, tissues and the cell type database.

Lay summary
-----------
Automated Gating and Honeycluster name cells from the same table of cell
types. This module reads that table and the names around it: which stained
channel carries a marker however the marker was typed ("PD-1", "CD279",
"CD279 (PD-1)"), whether a panel looks human or mouse, and which tissue a
sample comes from.

Files
-----
drc_cell_type_database.csv
    cell types with their markers, shared with Honeycluster. The gating
    columns are ``gate_parent``; ``gate_markers``, with alternatives
    separated by '|', the first of which is used whose markers are stained;
    and ``gate_optional`` ('yes': left out when its markers are not stained).
ag_tissue_cell_types.csv
    gating definitions of cells that live in one tissue.
ag_cell_type_aliases.csv
    other names of the cell types.
ag_species_markers.csv
    markers stained in panels of one species, with a weight: 3 for antigens
    of one species only (NK1.1, CD45RA), 2 for markers seldom stained in the
    other species, 1 for markers more usual in one.
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path, PurePath

import numpy as np

HUMAN, MOUSE = 'human', 'mouse'
SPECIES = (HUMAN, MOUSE)
# Written between the markers of a channel that carries several, as in
# 'CD4_IgM'. The user can choose another sign (stacked_labels).
STACKED_SEPARATOR = '_'
HERE = Path(__file__).resolve().parent
DATABASE_PATH = HERE / 'drc_cell_type_database.csv'

# Other names of markers, as compared by plain_marker().
MARKER_SYNONYMS = {
    'NKP46': 'CD335', 'OX40': 'CD134', 'CD152': 'CTLA4', 'CD183': 'CXCR3', 'CD184': 'CXCR4',
    'CD185': 'CXCR5', 'CD194': 'CCR4', 'CD195': 'CCR5', 'CD196': 'CCR6', 'CD197': 'CCR7',
    'CD223': 'LAG3', 'CD278': 'ICOS', 'CD279': 'PD1', 'CD303': 'BDCA2', 'CD366': 'TIM3',
    'LSELECTIN': 'CD62L', 'HLADRDPDQ': 'HLADR', 'CD45R': 'B220', 'CD161C': 'NK11',
    'IAIE': 'MHCII', 'MHCCLASSII': 'MHCII', 'TCRB': 'TCRBETA', 'THY12': 'CD902',
    'CD317': 'PDCA1', 'BST2': 'PDCA1', 'CD304': 'NEUROPILIN', 'NRP1': 'NEUROPILIN',
    'NEUROPILIN1': 'NEUROPILIN', 'CD8A': 'CD8', 'THY11': 'CD901', 'LY51': 'CD451',
    'LY52': 'CD452', 'INJECTEDCD45': 'IVCD45', 'INJCD45': 'IVCD45', 'INTRAVENOUSCD45': 'IVCD45',
    'CD45IV': 'IVCD45', 'TNFRII': 'CD120B', 'TNFR2': 'CD120B', 'IL7R': 'CD127', 'IL7RA': 'CD127',
    'IL7RALPHA': 'CD127'}
VIABILITY = 'VIABILITY'
_VIABILITY_NAMES = frozenset({'LIVEDEAD', 'VIABILITYDYE', 'VIABLE', 'DEAD'})
_BRACKETS_AT_END = re.compile(r'(?<=\S)\s*\([^()]*\)\s*$')


def read_csv(name) -> list[dict]:
    with open(HERE / name, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def plain_marker(name) -> str:
    """Marker name for comparison: upper-case letters and digits, without a
    name in brackets at the end, and with synonyms replaced."""
    text = re.sub('[^A-Z0-9]', '', _BRACKETS_AT_END.sub('', str(name), count=1).upper())
    if text in _VIABILITY_NAMES:
        return VIABILITY
    if text == 'TCRVA24JA18':
        return 'TCRVA24'
    return MARKER_SYNONYMS.get(text, text)


@lru_cache(maxsize=None)
def _names_with_punctuation() -> tuple:
    """Marker names with a sign inside them, such as GATA-3, F4/80 or
    TCR Va7.2, the longest first."""
    names = {r['marker'] for f in ('ag_marker_expression.csv', 'ag_species_markers.csv')
             for r in read_csv(f)}
    return tuple(sorted((n for n in names if re.search('[^A-Za-z0-9]', n)),
                        key=lambda n: (-len(n), n)))


def split_label(label, separator: str = STACKED_SEPARATOR) -> list[str]:
    """The markers of a channel label with several antigens on one dye,
    divided at *separator*. A known marker name that holds the separator
    stays whole: with '-', 'GATA-3-CD23' is GATA-3 and CD23."""
    label = str(label or '')
    if not separator or separator not in label:
        return [label.strip()] if label.strip() else []
    names = [re.escape(n) for n in _names_with_punctuation() if separator in n]
    if not names:
        return [p.strip() for p in label.split(separator) if p.strip()]
    edge = re.escape(separator)
    whole = re.compile(f"(?:(?<=^)|(?<={edge}))\\s*({'|'.join(names)})\\s*(?={edge}|$)",
                       re.IGNORECASE)
    kept: list[str] = []

    def keep(match):
        kept.append(match.group(1))
        return f'\0{len(kept) - 1}\0'

    parts = [p.strip() for p in whole.sub(keep, label).split(separator)]
    return [re.sub('\0(\\d+)\0', lambda m: kept[int(m.group(1))], p) for p in parts if p]


def stacked_labels(channel_map: dict, separator: str = STACKED_SEPARATOR) -> dict:
    """*channel_map* ({channel: marker label}) with the markers of each label
    joined by STACKED_SEPARATOR, whichever *separator* the user writes
    between them. Everything that reads labels expects this form."""
    if separator == STACKED_SEPARATOR:
        return dict(channel_map)
    out = {}
    for channel, label in channel_map.items():
        parts = split_label(label, separator)
        out[channel] = label if channel == label or len(parts) < 2 else \
            STACKED_SEPARATOR.join(p.replace(STACKED_SEPARATOR, ' ') for p in parts)
    return out


def carried_markers(label) -> list[str]:
    """The markers of one channel label: the label itself, then the parts of
    a label such as 'CD3_CD19' (two antigens on one dye)."""
    label = str(label)
    return list(dict.fromkeys([label] + label.split(STACKED_SEPARATOR)))


def stained_channels(channel_map: dict) -> dict:
    """{plain marker name: channel} of a panel ({channel: marker label}).
    Without a channel labelled as the viability stain, the first channel
    whose fluorophore is a viability dye stands for it."""
    import ag_core
    out: dict[str, str] = {}
    for channel, label in channel_map.items():
        for name in carried_markers(label or channel):
            out.setdefault(plain_marker(name), channel)
    out.pop('', None)
    if VIABILITY not in out:
        dyes = ag_core.viability_channels(channel_map)
        first = next((ch for ch in channel_map if ch in dyes), None)
        if first is not None:
            out[VIABILITY] = first
    return out


# ---------------------------------------------------------------------------
# Species
# ---------------------------------------------------------------------------

def of_species(value, species: str) -> bool:
    """Whether a species column ('human', 'human;mouse', or empty for all)
    includes *species*."""
    if species not in SPECIES:
        raise ValueError(f"species must be one of: {', '.join(SPECIES)}.")
    names = [v.strip() for v in str(value or '').split(';') if v.strip()]
    return not names or species in names


def detect_species(channel_map: dict) -> dict:
    """Species of a panel from its markers.

    The score is the difference between the summed weights of the human and
    the mouse markers over their sum: 1 when every weight is for human, -1
    when every weight is for mouse. The spelling Foxp3 (mouse) or FOXP3
    (human) decides when no other marker does. Returns {'species' (None when
    undecided), 'score', 'human': markers, 'mouse': markers}."""
    stained = stained_channels(channel_map)
    found: dict[str, dict] = {}
    for row in read_csv('ag_species_markers.csv'):
        name = plain_marker(row['marker'])
        if name in stained:
            found.setdefault(name, {**row, 'weight': float(row['weight'])})
    rows = sorted(found.values(), key=lambda r: -r['weight'])
    if not rows:
        names = [n for label in channel_map.values() for n in carried_markers(label)]
        mouse = any(re.match(r'Foxp3\b', n) for n in names)
        human = any(re.match(r'(FOX|Fox)P3\b', n) for n in names)
        if mouse != human:
            rows = [{'marker': 'Foxp3' if mouse else 'FOXP3', 'species': MOUSE if mouse else HUMAN,
                     'weight': 1.0}]
    markers = {s: [r['marker'] for r in rows if r['species'] == s] for s in SPECIES}
    difference = sum(r['weight'] if r['species'] == HUMAN else -r['weight'] for r in rows)
    species = None if abs(difference) < 1 else HUMAN if difference > 0 else MOUSE
    return {'species': species, **markers,
            'score': difference / sum(r['weight'] for r in rows) if rows else None}


# ---------------------------------------------------------------------------
# Tissues
# ---------------------------------------------------------------------------

# Words that name a tissue in a file name. A word counts when it stands alone
# between characters other than letters ('Brain_mouse_001.fcs').
TISSUE_WORDS = {
    'Adipose': ('adipose', 'fat', 'wat', 'bat', 'vat', 'ewat', 'iwat'),
    'Blood': ('blood', 'pbmc', 'pbmcs'),
    'Bone marrow': ('bone marrow', 'marrow', 'bm'),
    'Brain': ('brain', 'cns', 'cortex', 'ctx', 'hippocampus', 'cerebellum', 'midbrain',
              'forebrain', 'hindbrain', 'striatum'),
    'Gut': ('gut', 'colon', 'ileum', 'jejunum', 'duodenum', 'caecum', 'cecum', 'intestine', 'si',
            'lpl', 'iel', 'iels', 'jejlpl', 'jejiel'),
    'Heart': ('heart', 'cardiac'),
    'Kidney': ('kidney', 'kidneys'),
    'Liver': ('liver',),
    'Lung': ('lung', 'lungs', 'bal', 'balf'),
    'Lymph node': ('lymph node', 'lymph nodes', 'ln', 'lns', 'mln', 'dln', 'iln', 'pln', 'ingln',
                   'medln'),
    'Muscle': ('muscle',),
    'Pancreas': ('pancreas', 'islets'),
    'Peritoneum': ('peritoneum', 'peritoneal', 'pec', 'perc'),
    'Skin': ('skin', 'ear', 'epidermis', 'dermis'),
    'Spleen': ('spleen', 'spl', 'splenocytes'),
    'Thymus': ('thymus', 'thymocytes'),
    'Tonsil': ('tonsil', 'tonsils'),
    'Tumour': ('tumour', 'tumor', 'tumours', 'tumors', 'til', 'tils'),
}
ANY_TISSUE = 'Tissue'       # cells of every tissue but blood
_RESIDENT = re.compile(r'^([A-Za-z ]+)-resident$')


def detect_tissues(names) -> dict[str, list[str]]:
    """{tissue: the names that mention it} for sample or file names. Words
    also part at a capital after small letters ('mouseBrain')."""
    out: dict[str, list[str]] = {}
    names = list(dict.fromkeys(str(n) for n in names if n))
    plain = {}
    for name in names:
        apart = re.sub('([a-z])([A-Z][a-z])', r'\1 \2', name)
        plain[name] = [' ' + re.sub('[^A-Za-z]+', ' ', t).lower() + ' ' for t in (apart, name)]
    for tissue, words in TISSUE_WORDS.items():
        hits = [n for n in names if any(f' {w} ' in t for w in words for t in plain[n])]
        if hits:
            out[tissue] = hits
    return out


def sample_tissue(*names) -> str:
    """Tissues that the names of one sample mention, joined by ';'."""
    return ';'.join(detect_tissues(names))


def tissue_of_sample(key) -> str:
    """Tissue of a sample from its file name, or from the name of the folder
    it is in when the file name mentions none; '' when neither does."""
    path = PurePath(str(key).replace('\\', '/'))
    return sample_tissue(path.stem) or sample_tissue(path.parent.name)


def tissue_of_events(keys, counts) -> np.ndarray | None:
    """Tissue of every event of samples *keys* with *counts* events each,
    pooled in that order; None when no sample names a tissue."""
    names = [tissue_of_sample(k) for k in keys]
    return np.repeat(np.array(names, dtype=str), list(counts)) if any(names) else None


def tissue_of_notes(notes) -> str:
    """Tissue of a cell type from its database notes ('Brain-resident')."""
    m = _RESIDENT.match(str(notes or ''))
    return m.group(1) if m else ''


def offered_in(lives_in: str, tissues=None) -> bool:
    """Whether a cell type that lives in *lives_in* ('' for everywhere)
    belongs to samples of *tissues* (one name or several)."""
    if not lives_in:
        return True
    tissues = [tissues] if isinstance(tissues, str) else list(tissues or ())
    tissues = [t.lower() for t in tissues if t]
    return lives_in.lower() in tissues or \
        (lives_in == ANY_TISSUE and any(t != 'blood' for t in tissues))


def lives_here(lives_in, sample_tissues: str | None) -> bool:
    """Whether a population of the tissue *lives_in* can be in a sample whose
    name mentions *sample_tissues* (joined by ';'). True for a sample whose
    name mentions none."""
    if not lives_in or not sample_tissues:
        return True
    return offered_in(lives_in, sample_tissues.split(';'))


# ---------------------------------------------------------------------------
# Cell types
# ---------------------------------------------------------------------------

def plain_name(name) -> str:
    """Population name for comparison: lower-case letters, digits and signs,
    without 'cells' or a plural s at the end."""
    text = re.sub(r'[^a-z0-9+-]', '', str(name).replace('\u00ef', 'i').lower())
    return re.sub(r'(cells?|s)$', '', text, count=1)


@lru_cache(maxsize=None)
def cell_type_aliases(species: str) -> tuple:
    """Pairs (other name, cell type) of one species."""
    return tuple((r['alias'], r['cell_type']) for r in read_csv('ag_cell_type_aliases.csv')
                 if of_species(r['species'], species))


class GatingDatabase(dict):
    """{cell type: {'gate_parent', 'gate_markers', 'gate_optional' (bool),
    'tissue'}} of one species, in the order of the database."""

    def __init__(self, species: str):
        super().__init__()
        self.species = species
        self.aliases = cell_type_aliases(species)
        self.gating_only = set()
        for row in read_csv(DATABASE_PATH.name):
            if not of_species(row['species'], species):
                continue
            if row['notes'].startswith('gating only'):
                self.gating_only.add(row['cell_type'])
            if row['gate_markers']:
                self._add(row, tissue_of_notes(row['notes']))
        for row in read_csv('ag_tissue_cell_types.csv'):
            if row['gate_markers'] and of_species(row['species'], species) \
                    and row['cell_type'] not in self:
                self._add(row, row['tissue'])

    def _add(self, row, tissue):
        self[row['cell_type']] = {'gate_parent': row['gate_parent'],
                                  'gate_markers': row['gate_markers'],
                                  'gate_optional': row.get('gate_optional') == 'yes',
                                  'tissue': tissue}

    def line(self, cell_type: str) -> list[str]:
        """*cell_type* with the cell types it is gated from, topmost first."""
        out = []
        while cell_type:
            out.insert(0, cell_type)
            cell_type = self[cell_type]['gate_parent']
        return out


@lru_cache(maxsize=None)
def gating_database(species: str = HUMAN) -> GatingDatabase:
    return GatingDatabase(species)
