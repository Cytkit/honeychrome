"""
marker_table.py: read a panel (fluorophores and their markers) from a spreadsheet
================================================================================

Reads a CSV, tab-separated or Excel (.xlsx) file, finds the columns that hold
the fluorophores and the markers, and works out which marker belongs to each
control of the spectral model.

Fluorophores are compared by their canonical name in
``fluorophore_database.csv``, as auto-generate does for tube names, so
"Brilliant Violet 421", "BV 421" and "BV421" are the same dye. Spreadsheets
also hold the spellings of vendor catalogues, which tube names rarely do
("PE/Cyanine7", "APC/Fire™ 750"); these are put in the form of the database
first, because the slash would otherwise read as a separator and the tandem as
its parent dye.

Markers are given their canonical name in ``marker_database.csv`` when asked
("CD279" becomes "PD-1"), or kept as written.
"""

from __future__ import annotations

import csv
import io
import posixpath
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

from honeychrome.controller_components.label_matching import get_fluorophore_db, get_marker_db, match_span

EXCEL_SUFFIXES = ('.xlsx', '.xlsm')
TEXT_SUFFIXES = ('.csv', '.tsv', '.txt')

# Words that name a column, the most specific first.
FLUOROPHORE_HEADERS = ('fluorophore', 'fluorochrome', 'fluor', 'fluoro', 'dye', 'conjugate', 'colour', 'color',
                       'label', 'tag', 'channel', 'detector', 'parameter')
MARKER_HEADERS = ('marker', 'antigen', 'target', 'specificity', 'antibody', 'epitope', 'protein', 'reagent',
                  'description', 'desc')

_MAX_ROWS = 5000
_HEADER_SEARCH_ROWS = 30
# A column is taken as the marker column without a telling header only when at
# least this fraction of its cells are known markers.
_MIN_MARKER_FRACTION = 0.3
_CHANNEL_SUFFIX = re.compile(r'\s*-[AHW]\s*$')
_NOT_A_DYE = re.compile(r'(?:time|[FS]SC)(?![A-Za-z])', re.IGNORECASE)
_MARKER_SEPARATORS = re.compile(r'\s*[_/+&,;|]\s*')
_GREEK = str.maketrans({'α': 'a', 'β': 'b', 'γ': 'g', 'δ': 'd', 'ε': 'e', 'ζ': 'z', 'κ': 'k', 'λ': 'l'})


class MarkerTableError(ValueError):
    """The file cannot be used; the message says why, for the user."""


# ---- Reading the file ----

def _decode(data: bytes) -> str:
    if data.startswith((b'\xff\xfe', b'\xfe\xff')):
        return data.decode('utf-16')
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError:
        return data.decode('cp1252', errors='replace')


def _read_text(data: bytes) -> list[list[str]]:
    text = _decode(data)
    sample = text.splitlines()[:_HEADER_SEARCH_ROWS]
    separator = max((',', '\t', ';'), key=lambda s: sum(line.count(s) for line in sample))
    rows = []
    for row in csv.reader(io.StringIO(text, newline=''), delimiter=separator):
        rows.append([cell.strip() for cell in row])
        if len(rows) >= _MAX_ROWS:
            break
    return rows


def _local(element) -> str:
    return etree.QName(element).localname if isinstance(element.tag, str) else ''


def _parse_xml(archive: zipfile.ZipFile, name: str):
    return etree.fromstring(archive.read(name), etree.XMLParser(resolve_entities=False, no_network=True))


def _plain_text(element) -> str:
    """Text of a string item, without the phonetic guides some files carry."""
    return ''.join(t.text or '' for t in element.iter()
                   if _local(t) == 't' and _local(t.getparent()) != 'rPh')


def _column_index(reference: str) -> int:
    index = 0
    for letter in re.match(r'[A-Z]*', reference.upper()).group():
        index = index * 26 + ord(letter) - ord('A') + 1
    return index - 1


def _sheet_rows(root, shared: list[str]) -> list[list[str]]:
    rows = []
    for row in (e for e in root.iter() if _local(e) == 'row'):
        cells: dict[int, str] = {}
        for cell in (c for c in row if _local(c) == 'c'):
            reference = cell.get('r')
            index = _column_index(reference) if reference else max(cells, default=-1) + 1
            kind = cell.get('t')
            if kind == 'inlineStr':
                text = _plain_text(cell)
            else:
                text = next((v.text or '' for v in cell if _local(v) == 'v'), '')
                if kind == 's' and text:
                    text = shared[int(text)]
                elif kind == 'e':
                    text = ''
            cells[index] = text.strip()
        rows.append([cells.get(i, '') for i in range(max(cells, default=-1) + 1)])
        if len(rows) >= _MAX_ROWS:
            break
    return rows


def _read_excel(data: bytes) -> dict[str, list[list[str]]]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        shared = []
        if 'xl/sharedStrings.xml' in names:
            shared = [_plain_text(item) for item in _parse_xml(archive, 'xl/sharedStrings.xml')
                      if _local(item) == 'si']
        targets = {r.get('Id'): r.get('Target') for r in _parse_xml(archive, 'xl/_rels/workbook.xml.rels')}
        sheets = {}
        for sheet in _parse_xml(archive, 'xl/workbook.xml').iter():
            if _local(sheet) != 'sheet':
                continue
            relation = next((v for k, v in sheet.attrib.items() if k.endswith('}id')), None)
            path = posixpath.normpath(posixpath.join('/xl', targets.get(relation) or '')).lstrip('/')
            if path in names and 'worksheets/' in path:
                sheets[sheet.get('name')] = _sheet_rows(_parse_xml(archive, path), shared)
    return sheets


def read_sheets(path) -> dict[str, list[list[str]]]:
    """Rows of text cells per sheet; a text file is one sheet. Rows with no
    value are dropped. Raises MarkerTableError when the file cannot be read."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in EXCEL_SUFFIXES + TEXT_SUFFIXES:
        raise MarkerTableError(f'{path.name} is not a CSV or .xlsx file. Save the table as one of these '
                               f'in your spreadsheet program, then import it again.')
    try:
        data = path.read_bytes()
        sheets = _read_excel(data) if suffix in EXCEL_SUFFIXES else {path.stem: _read_text(data)}
    except OSError as error:
        raise MarkerTableError(f'{path.name} could not be opened: {error.strerror or error}.') from error
    except (zipfile.BadZipFile, etree.XMLSyntaxError, KeyError, IndexError, ValueError, csv.Error) as error:
        raise MarkerTableError(f'{path.name} could not be read. It may be damaged or protected by a password. '
                               f'Saving it again as .xlsx or CSV usually helps.') from error
    sheets = {name: [row for row in rows if any(row)] for name, rows in sheets.items()}
    sheets = {name: rows for name, rows in sheets.items() if rows}
    if not sheets:
        raise MarkerTableError(f'{path.name} holds no table.')
    return sheets


# ---- Names ----

def _spellings(text: str) -> tuple[str, str, str]:
    """A dye name in the form the fluorophore database uses, the same with eF
    written out as eFluor, and as given; to be tried in this order."""
    given = text
    text = re.sub(r'[®™©]|\((?:r|tm)\)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'cyanine\s*(?=\d)', 'Cy', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*/\s*', '-', text)
    return text, re.sub(r'(?<![A-Za-z])eF\s*(?=\d)', 'eFluor ', text), given


def _find_fluorophore(text: str) -> tuple[str, str] | None:
    """(canonical fluorophore, *text* without the dye name), or None."""
    database = get_fluorophore_db()
    candidates = []
    for spelling in _spellings(text):
        for form in dict.fromkeys((_CHANNEL_SUFFIX.sub('', spelling), spelling)):
            span = match_span(form, database, 'fluorophore')
            # A dye name running on after a slash is a tandem that the database lacks.
            if span and form[span[2]:span[2] + 1] != '/':
                candidates.append((form, *span))
    if not candidates:
        return None
    # Names that hold a slash in the database (LIVE/DEAD) are found only as written.
    form, canonical, start, end = next((c for c in candidates if '/' in c[0][c[2]:c[3]]), candidates[0])
    return canonical, f'{form[:start]} {form[end:]}'.strip(' -_/:;,|()[]')


def canonical_fluorophore(text: str) -> str | None:
    """Database name of the fluorophore in *text*, or None."""
    found = _find_fluorophore(text)
    return found[0] if found else None


def _find_marker(text: str) -> tuple[str, bool] | None:
    """(canonical marker, whether it is the whole of *text*), or None."""
    database = get_marker_db()
    spans = [(form, match_span(form, database, 'marker'))
             for form in dict.fromkeys((text, text.translate(_GREEK)))]
    spans = [(form, span) for form, span in spans if span]
    if not spans:
        return None
    form, (canonical, start, end) = max(spans, key=lambda s: s[1][2] - s[1][1])
    whole = end - start == len(form)
    # One-letter tags (C, S) also appear as the last letter of other names, as in HLA-C.
    return None if end - start == 1 and not whole else (canonical, whole)


def standard_marker(text: str) -> str | None:
    """Database name of the marker in *text*, or None when it is not known.

    Several markers on one fluorophore ("CD3/CD19", "CTLA-4_BAFFR") are
    standardized one by one and joined with an underscore; those the database
    lacks stay as written. A shortened list ("CD66a/c/e") is not taken apart."""
    found = _find_marker(text)
    if found and found[1]:
        return found[0]
    # Brackets hold an alternative name, the clone or the isotype.
    outside_brackets = re.sub(r'\([^)]*\)|\[[^]]*\]', '', text).strip()
    parts = [part for part in _MARKER_SEPARATORS.split(outside_brackets) if part]
    known = [_find_marker(part) if len(part) > 1 else None for part in parts]
    if len(parts) > 1 and any(known):
        if any(len(part) < 3 for k, part in zip(known, parts) if k is None):
            return None
        return '_'.join(dict.fromkeys(k[0] if k else part for k, part in zip(known, parts)))
    found = _find_marker(outside_brackets) or found
    return found[0] if found else None


# ---- Finding the columns ----

@dataclass
class TableLayout:
    """Where the panel is in a sheet. ``header_row`` is None when no row names
    the columns. ``fluorophore_column`` and ``marker_column`` are equal when
    each cell holds both ("CD4 BV421")."""
    header_row: int | None
    fluorophore_column: int
    marker_column: int


def _header_rank(cell: str, words: tuple) -> int | None:
    """Position in *words* of the word that *cell* holds (singular or plural),
    or None. A cell that names a dye or a marker is data, not a header."""
    found = set(re.findall(r'[a-z]+', cell.lower()))
    rank = next((i for i, word in enumerate(words) if word in found or f'{word}s' in found), None)
    if rank is None or canonical_fluorophore(cell) or _find_marker(cell):
        return None
    return rank


def find_layout(rows: list[list[str]]) -> TableLayout:
    """The likely header row and columns of a sheet, from the column names and
    from how many cells of each column are known fluorophores or markers."""
    width = max(len(row) for row in rows)
    best_header, best_hits = None, 0
    for i, row in enumerate(rows[:_HEADER_SEARCH_ROWS]):
        hits = sum(any(_header_rank(cell, words) is not None for cell in row if cell)
                   for words in (FLUOROPHORE_HEADERS, MARKER_HEADERS))
        if hits > best_hits:
            best_header, best_hits = i, hits
    header = rows[best_header] if best_header is not None else []
    body = rows[best_header + 1:] if best_header is not None else rows

    def score(column: int, words: tuple, known) -> tuple[float, float]:
        cells = [row[column] for row in body if column < len(row) and row[column]]
        fraction = sum(bool(known(cell)) for cell in cells) / len(cells) if cells else 0.0
        rank = _header_rank(header[column], words) if column < len(header) and header[column] else None
        return fraction + (1 - 0.05 * rank if rank is not None else 0.0), fraction

    dyes = [score(c, FLUOROPHORE_HEADERS, canonical_fluorophore) for c in range(width)]
    markers = [score(c, MARKER_HEADERS, _find_marker) for c in range(width)]
    dye_column = max(range(width), key=lambda c: dyes[c][0])
    others = [c for c in range(width) if c != dye_column and markers[c][0] >= _MIN_MARKER_FRACTION]
    marker_column = max(others, key=lambda c: markers[c][0]) if others else dye_column
    # A "CD4 BV421" column beside one that only looks like a marker column by its name.
    if (marker_column != dye_column and markers[marker_column][1] < _MIN_MARKER_FRACTION
            and min(dyes[dye_column][1], markers[dye_column][1]) >= 0.5):
        marker_column = dye_column
    return TableLayout(best_header, dye_column, marker_column)


def best_sheet(sheets: dict[str, list[list[str]]]) -> str:
    """The sheet with the most rows that name a known fluorophore."""
    def n_dyes(rows):
        column = find_layout(rows).fluorophore_column
        return sum(bool(canonical_fluorophore(row[column])) for row in rows if column < len(row) and row[column])
    return max(sheets, key=lambda name: n_dyes(sheets[name]))


def column_names(rows: list[list[str]], header_row: int | None) -> list[str]:
    """A name for every column: its header, else its spreadsheet letter."""
    header = rows[header_row] if header_row is not None else []
    names = []
    for c in range(max(len(row) for row in rows)):
        letter, n = '', c + 1
        while n:
            n, remainder = divmod(n - 1, 26)
            letter = chr(ord('A') + remainder) + letter
        names.append(header[c] if c < len(header) and header[c] else f'Column {letter}')
    return names


# ---- Matching to the controls ----

@dataclass
class MarkerAssignment:
    """The marker the table gives to one control of the spectral model."""
    label: str
    fluorophores: list[str] = field(default_factory=list)  # as written in the table
    written: list[str] = field(default_factory=list)       # markers as written in the table

    def marker(self, standardize: bool) -> str:
        """The marker to fill in. Several are joined with an underscore."""
        names = [(standard_marker(name) or name) if standardize else name for name in self.written]
        return '_'.join(dict.fromkeys(names))

    @property
    def unknown(self) -> list[str]:
        """Markers that are not in the marker database."""
        return [name for name in self.written if standard_marker(name) is None]


@dataclass
class MarkerTableMatch:
    """``assignments`` in table order; ``unmatched`` the fluorophores of the
    table without a control (scatter and time channels are not listed); ``ambiguous`` those that fit several controls;
    ``labels_without_marker`` the controls the table gives no marker."""
    assignments: list[MarkerAssignment] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    ambiguous: dict[str, list[str]] = field(default_factory=dict)
    labels_without_marker: list[str] = field(default_factory=list)


def match_markers(rows: list[list[str]], layout: TableLayout, labels: list[str]) -> MarkerTableMatch:
    """Match the rows of a sheet to the control *labels* of the spectral model.

    A fluorophore goes to the control with the same label (ignoring case), else
    to the only control with the same canonical fluorophore. Rows with no
    fluorophore or no marker are left out."""
    by_label = {label.casefold(): label for label in labels}
    by_dye: dict[str, list[str]] = {}
    for label in labels:
        dye = canonical_fluorophore(label)
        if dye:
            by_dye.setdefault(dye, []).append(label)

    result = MarkerTableMatch()
    assignments: dict[str, MarkerAssignment] = {}
    first = layout.header_row + 1 if layout.header_row is not None else 0
    combined = layout.fluorophore_column == layout.marker_column
    for row in rows[first:]:
        dye_text, marker_text = (row[c] if c < len(row) else ''
                                 for c in (layout.fluorophore_column, layout.marker_column))
        found = _find_fluorophore(dye_text) if dye_text else None
        if combined:
            marker_text = found[1] if found else ''
        if not dye_text or (not marker_text and not (combined and found is None)):
            continue
        if (not combined and found and not _find_marker(marker_text)
                and _find_fluorophore(marker_text) == (found[0], '')):
            continue   # lists of controls may repeat the dye name as the marker
        fits = [by_label[dye_text.casefold()]] if dye_text.casefold() in by_label else (
            by_dye.get(found[0], []) if found else [])
        if len(fits) > 1:
            result.ambiguous[dye_text] = fits
        elif not fits:
            if not _NOT_A_DYE.match(dye_text):
                result.unmatched.append(dye_text)
        else:
            assignment = assignments.setdefault(fits[0], MarkerAssignment(fits[0]))
            assignment.fluorophores.append(dye_text)
            assignment.written.append(marker_text)
    result.assignments = list(assignments.values())
    result.unmatched = list(dict.fromkeys(result.unmatched))
    result.labels_without_marker = [label for label in labels if label not in assignments]
    return result
