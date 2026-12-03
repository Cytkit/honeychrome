"""
The experiment's audit trail: who changed what, when, with old and new values.

``AuditLog`` keeps ``<experiment>/audit/``:

``audit_log.jsonl``
    One entry per line, appended and never rewritten. Each entry carries the
    SHA-256 of the previous entry (``prev_hash``) and its own (``hash``), so
    editing, deleting or reordering any earlier line breaks the chain from
    there on. ``verify()`` walks the chain. This makes tampering evident, not
    impossible: the folder is as writable as the rest of the experiment.

``blobs/<sha256>.json``
    Values too large for a line (whole gate sets, spectra). The entry holds
    ``{"$blob": "<sha256>"}``; the file name is the hash of its contents.

``snapshots/kit.json``, ``snapshots/state/<folder>.json``
    The last recorded version of each document, which the next write is
    compared with. A snapshot is used only when its hash is the ``version``
    of the document's last entry; otherwise a new baseline is recorded.

``AuditService`` records the open experiment: ``ExperimentModel.save`` and
``ExperimentStateStore.sync`` pass every write to ``kit_written`` and
``state_written``, which queue it and return. One writer thread per
experiment parses the GatingML (``project_kit``), compares with the last
recorded version (``diff``) and writes one entry per difference
(``describe``), so the old values of any version can be rebuilt from the
baseline and the entries after it.

An entry (schema 1)::

    {"schema": 1, "seq": 42, "time": "2026-12-03T10:15:02.123Z", "utc_offset": "+11:00",
     "action": "gate.geometry_changed", "target": "unmixed/Cells/CD4+",
     "old": {...}, "new": {...}, "reason": null, "signature": null, ...,
     "prev_hash": "...", "hash": "..."}

``reason`` and ``signature`` are reserved for Tier 2 (regulated mode). The
hash is taken over the entry without ``hash``, as ``canonical_json``.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import json
import logging
import math
import os
import queue
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from lxml import etree

from honeychrome import __version__
from honeychrome.controller_components import experiment_paths, provenance

logger = logging.getLogger(__name__)

SCHEMA = 1
LOG_FILE = 'audit_log.jsonl'
BLOB_FOLDER = 'blobs'
SNAPSHOT_FOLDER = 'snapshots'
BLOB_KEY = '$blob'
GML_KEY = '$gml'               # GatingML that could not be parsed, kept as text
KIT_DOCUMENT = 'kit'
BLOB_THRESHOLD = 4096          # bytes of canonical JSON above which a value goes to blobs/
GENESIS = '0' * 64             # prev_hash of the first entry
_BLOBBABLE = ('old', 'new', 'details')


def _plain(value):
    """*value* as plain JSON: string keys, lists, finite floats; NaN, infinities and unknown objects as text."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    for method in ('tolist', 'item'):
        convert = getattr(value, method, None)
        if callable(convert):
            try:
                return _plain(convert())
            except Exception:
                pass
    return str(value)


def canonical_json(value) -> str:
    """The one serialisation that hashes and lines are made from: plain values, sorted keys, no spaces."""
    return json.dumps(_plain(value), sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _utc_offset(now: datetime) -> str:
    offset = now.astimezone().strftime('%z')
    return f'{offset[:3]}:{offset[3:]}'


@dataclass(frozen=True)
class VerifyProblem:
    line: int                   # 1-based line in audit_log.jsonl
    seq: int | None             # None when the line is not a readable entry
    message: str


@dataclass(frozen=True)
class VerifyResult:
    entries: int
    head: str
    problems: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


class AuditLog:
    """Append-only, hash-chained log in *folder* (``<experiment>/audit``). Safe to append from any thread."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.path = self.folder / LOG_FILE
        self._lock = threading.Lock()
        self._seq, self._head, self._needs_newline, self._size = 0, GENESIS, False, 0
        self._load_tail()

    @property
    def head(self) -> str:
        return self._head

    def _load_tail(self):
        """The last complete entry's seq and hash, so appends continue the chain."""
        self._seq, self._head, self._needs_newline, self._size = 0, GENESIS, False, 0
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        self._size = len(data)
        self._needs_newline = bool(data) and not data.endswith(b'\n')
        for line in reversed(data.split(b'\n')):
            entry = _parse(line)
            if entry is not None:
                self._seq, self._head = entry['seq'], entry['hash']
                return

    def append(self, entry: dict) -> dict:
        """Write *entry* (needs ``action`` and ``target``) and return it as stored."""
        if not entry.get('action') or entry.get('target') is None:
            raise ValueError('an audit entry needs an action and a target')
        now = datetime.now(timezone.utc)
        record = {'schema': SCHEMA, 'time': now.isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
                  'utc_offset': _utc_offset(now), 'reason': None, 'signature': None}
        record.update(entry)
        record = json.loads(canonical_json(record))
        for key in _BLOBBABLE:
            if key in record and len(canonical_json(record[key]).encode('utf-8')) > BLOB_THRESHOLD:
                record[key] = {BLOB_KEY: self._put_blob(record[key])}
        with self._lock:
            if self._size_on_disk() != self._size:
                self._load_tail()       # another writer (a second app instance) appended
            record['seq'] = self._seq + 1
            record['prev_hash'] = self._head
            record.pop('hash', None)
            record['hash'] = _sha256(canonical_json(record))
            self.folder.mkdir(parents=True, exist_ok=True)
            with open(self.path, 'ab') as f:
                if self._needs_newline:
                    f.write(b'\n')
                f.write(canonical_json(record).encode('utf-8') + b'\n')
                f.flush()
                os.fsync(f.fileno())
                self._size = f.tell()
            self._seq, self._head, self._needs_newline = record['seq'], record['hash'], False
        return record

    def _size_on_disk(self) -> int:
        try:
            return self.path.stat().st_size
        except FileNotFoundError:
            return 0

    def entries(self):
        """Every complete entry, in file order."""
        data = self.path.read_bytes() if self.path.exists() else b''
        for line in data.split(b'\n'):
            entry = _parse(line)
            if entry is not None:
                yield entry

    def _put_blob(self, value) -> str:
        text = canonical_json(value)
        digest = _sha256(text)
        path = self.folder / BLOB_FOLDER / f'{digest}.json'
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f'{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
            tmp.write_text(text, encoding='utf-8')
            os.replace(tmp, path)
        return digest

    def get_blob(self, ref: dict):
        """The value a ``{"$blob": ...}`` reference stands for."""
        path = self.folder / BLOB_FOLDER / f'{ref[BLOB_KEY]}.json'
        return json.loads(path.read_text(encoding='utf-8'))

    def verify(self) -> VerifyResult:
        """Walk the chain: each line a complete entry, seq in order, prev_hash and hash matching, blobs intact."""
        problems, entries = [], 0
        expected_seq, expected_prev = 1, GENESIS
        data = self.path.read_bytes() if self.path.exists() else b''
        for number, line in enumerate(data.split(b'\n'), start=1):
            if not line:
                continue
            entry = _parse(line)
            if entry is None:
                problems.append(VerifyProblem(number, None, 'not a complete entry'))
                continue
            entries += 1
            seq = entry.get('seq')
            if seq != expected_seq:
                problems.append(VerifyProblem(number, seq, f'expected entry {expected_seq}, found {seq}'))
            if entry.get('prev_hash') != expected_prev:
                problems.append(VerifyProblem(number, seq, 'does not follow the entry before it'))
            unhashed = {k: v for k, v in entry.items() if k != 'hash'}
            if _sha256(canonical_json(unhashed)) != entry.get('hash'):
                problems.append(VerifyProblem(number, seq, 'changed after it was written'))
            for key in _BLOBBABLE:
                problem = self._check_blob(entry.get(key))
                if problem:
                    problems.append(VerifyProblem(number, seq, f'{key}: {problem}'))
            expected_seq = (seq + 1) if isinstance(seq, int) else expected_seq + 1
            expected_prev = entry.get('hash')
        return VerifyResult(entries=entries, head=expected_prev, problems=problems)

    def _check_blob(self, value) -> str | None:
        if not (isinstance(value, dict) and set(value) == {BLOB_KEY}):
            return None
        path = self.folder / BLOB_FOLDER / f'{value[BLOB_KEY]}.json'
        if not path.exists():
            return 'blob missing'
        if _sha256(path.read_text(encoding='utf-8')) != value[BLOB_KEY]:
            return 'blob changed'
        return None


def _parse(line: bytes) -> dict | None:
    """A log line as an entry, or None when it is not a complete one (e.g. torn by a crash)."""
    if not line.strip():
        return None
    try:
        entry = json.loads(line)
    except ValueError:
        return None
    if not isinstance(entry, dict) or 'hash' not in entry or 'seq' not in entry:
        return None
    return entry


# ---------------------------------------------------------------------------
# Projection: a .kit as the audit trail compares it
# ---------------------------------------------------------------------------

def _local(name) -> str:
    return etree.QName(name).localname


def _attrs(el) -> dict:
    return {_local(k): v for k, v in el.attrib.items()}


def _children(el, name) -> list:
    return [c for c in el if isinstance(c.tag, str) and _local(c) == name]


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return text


def _values(el, child) -> list:
    return [_number(_attrs(c).get('value')) for c in _children(el, child)]


def _dimension(el) -> dict:
    out = {'channel': next((_attrs(c).get('name') for c in _children(el, 'fcs-dimension')), None)}
    for key, value in _attrs(el).items():
        out[key] = _number(value) if key in ('min', 'max') else value
    return out


def _element(el, skip=()) -> dict:
    """Any GatingML element as a dict: attributes, text as 'value', children grouped by name."""
    out = {k: v for k, v in _attrs(el).items() if k not in skip}
    if el.text and el.text.strip():
        out['value'] = el.text.strip()
    for child in el:
        if isinstance(child.tag, str):
            out.setdefault(_local(child), []).append(_element(child))
    return out


def _gate(el, kind) -> dict:
    gate = {'type': kind}
    if kind in ('RectangleGate', 'PolygonGate', 'EllipsoidGate'):
        gate['dimensions'] = [_dimension(d) for d in _children(el, 'dimension')]
    if kind == 'PolygonGate':
        gate['vertices'] = [_values(v, 'coordinate') for v in _children(el, 'vertex')]
    elif kind == 'EllipsoidGate':
        gate['mean'] = [x for m in _children(el, 'mean') for x in _values(m, 'coordinate')]
        gate['covariance'] = [_values(r, 'entry') for c in _children(el, 'covarianceMatrix') for r in _children(c, 'row')]
        gate['distance_square'] = next((_number(_attrs(d).get('value')) for d in _children(el, 'distanceSquare')), None)
    elif kind == 'QuadrantGate':
        gate['dividers'] = [{**_dimension(d), 'values': [_number(v.text) for v in _children(d, 'value')]}
                            for d in _children(el, 'divider')]
        gate['quadrants'] = {_attrs(q).get('id'): {_attrs(p).get('divider_ref'): _number(_attrs(p).get('location'))
                                                   for p in _children(q, 'position')}
                             for q in _children(el, 'Quadrant')}
    elif kind != 'RectangleGate':
        gate.update(_element(el, skip=('id', 'parent_id')))
    return gate


def _gate_path(gate_id, parents, quadrant_owners) -> str:
    parts, node = [], gate_id
    while node is not None and node not in parts:
        parts.append(node)
        # a quadrant's parent is the QuadrantGate that owns it
        node = quadrant_owners[node] if node in quadrant_owners else parents.get(node)
    return '/'.join(reversed(parts))


@functools.lru_cache(maxsize=32)
def project_gml(text: str) -> dict:
    """The gates in a GatingML document keyed by path ('Cells/Singlets'), or ``{'$gml': text}`` when unreadable.
    The result is cached and shared: do not change it."""
    if not text:
        return {}
    try:
        root = etree.fromstring(text.encode('utf-8'))
    except Exception:
        return {GML_KEY: text}
    gates, parents, quadrant_owners = {}, {}, {}
    for el in root:
        if not isinstance(el.tag, str) or not _local(el).endswith('Gate'):
            continue
        kind, attrs = _local(el), _attrs(el)
        gates[attrs.get('id')] = _gate(el, kind)
        parents[attrs.get('id')] = attrs.get('parent_id')
        if kind == 'QuadrantGate':
            for q in _children(el, 'Quadrant'):
                quadrant_owners[_attrs(q).get('id')] = attrs.get('id')
    return {_gate_path(gate_id, parents, quadrant_owners): gate for gate_id, gate in gates.items()}


def _custom_gate(text):
    gates = project_gml(text)
    return next(iter(gates.values())) if len(gates) == 1 else gates


_GATING_KEYS = (('raw', 'raw_gating'), ('unmixed', 'gating'))
_CUSTOM_GATE_KEYS = (('raw', 'raw_custom_sample_gates'), ('unmixed', 'unmixed_custom_sample_gates'))


def project_kit(file_data: dict) -> dict:
    """A .kit's contents as the audit trail compares them: the gates parsed out of their GatingML into
    ``gates`` and ``custom_gates``, everything else as saved. *file_data* is not changed."""
    projection = {k: v for k, v in file_data.items() if k != 'cytometry'}
    cytometry = dict(file_data.get('cytometry') or {})
    projection['gates'] = {scope: project_gml(cytometry.pop(key, None) or '') for scope, key in _GATING_KEYS}
    projection['custom_gates'] = {
        scope: {sample: {name: _custom_gate(text) for name, text in (gates or {}).items()}
                for sample, gates in (cytometry.pop(key, None) or {}).items()}
        for scope, key in _CUSTOM_GATE_KEYS}
    projection['cytometry'] = cytometry
    return projection


# ---------------------------------------------------------------------------
# Diff and description
# ---------------------------------------------------------------------------

class _Missing:
    def __repr__(self):
        return 'MISSING'


MISSING = _Missing()    # the old value of something added, the new value of something removed


def _atomic(path) -> bool:
    """A gate is compared whole: its entry shows the gate before and after."""
    return (len(path) == 3 and path[0] == 'gates') or (len(path) == 4 and path[0] == 'custom_gates')


def diff(old, new) -> list:
    """``(path, old, new)`` for every difference between two plain-JSON documents, in key order. Dicts are
    followed key by key and lists of dicts item by item while their length is unchanged; any other value
    (a matrix, a list that grew) is one difference."""
    return [] if old == new else _diff(old, new, ())


def _diff(old, new, path) -> list:
    if _atomic(path) or type(old) is not type(new):
        return [(path, old, new)]
    rows = []
    if isinstance(old, dict):
        for key in sorted(old.keys() | new.keys(), key=str):
            a, b = old.get(key, MISSING), new.get(key, MISSING)
            if a is MISSING or b is MISSING:
                rows.append((path + (key,), a, b))
            elif a != b:
                rows.extend(_diff(a, b, path + (key,)))
        return rows
    if isinstance(old, list) and len(old) == len(new) and all(isinstance(x, dict) for x in old + new):
        for i, (a, b) in enumerate(zip(old, new)):
            if a != b:
                rows.extend(_diff(a, b, path + (i,)))
        return rows
    return [(path, old, new)]


_SAMPLE_ACTIONS = {'added': 'sample.appeared', 'removed': 'sample.disappeared', 'changed': 'sample.name_changed'}
_SCOPED = {'raw_plots': ('plot', 'raw'), 'plots': ('plot', 'unmixed'),
           'raw_transforms': ('transform', 'raw'), 'transforms': ('transform', 'unmixed')}
_SECTIONS = {'settings': 'setting', 'process': 'spectral_process', 'samples': 'samples', 'statistics': 'statistics'}


def _name(document, path, change) -> tuple[str, str]:
    """The action and target of one difference."""
    parts = [str(p) for p in path]
    if document != KIT_DOCUMENT:
        values = parts[1:] if parts[:1] == ['values'] else parts
        return f'plugin_state.{change}', '/'.join([document.removeprefix('state/')] + values)
    head = parts[0]
    if head == 'gates' and len(parts) == 3:
        return f'gate.{change}', '/'.join(parts[1:])
    if head == 'custom_gates' and len(parts) == 4:
        return f'custom_gate.{change}', '/'.join(parts[1:])
    if parts[:2] == ['samples', 'all_samples'] and len(parts) == 3:
        return _SAMPLE_ACTIONS[change], parts[2]
    if head == 'cytometry' and len(parts) > 1 and parts[1] in _SCOPED:
        kind, scope = _SCOPED[parts[1]]
        return f'{kind}.{change}', '/'.join([scope] + parts[2:])
    if head in _SECTIONS:
        return f'{_SECTIONS[head]}.{change}', '/'.join(parts[1:]) or head
    return f'kit.{change}', '/'.join(parts)


def describe(document, rows) -> list[dict]:
    """One entry per difference: action, target, path, and the old and new value (absent when there was none)."""
    entries = []
    for path, old, new in rows:
        change = 'added' if old is MISSING else 'removed' if new is MISSING else 'changed'
        action, target = _name(document, path, change)
        entry = {'action': action, 'target': target, 'path': list(path)}
        if old is not MISSING:
            entry['old'] = old
        if new is not MISSING:
            entry['new'] = new
        entries.append(entry)
    return entries


# ---------------------------------------------------------------------------
# AuditService: the open experiment's writes, recorded
# ---------------------------------------------------------------------------

class AuditService:
    """Records the writes of one open experiment. Calls queue work and return at once; one writer thread
    does the parsing, comparing and writing, in the order the writes happened."""

    def __init__(self, experiment_dir, kit_path, created=False):
        self.experiment_dir = Path(experiment_dir)
        self.kit_path = Path(kit_path)
        self.log: AuditLog | None = None
        self._identity = {'user': provenance.current_user(), 'machine': provenance.machine_name(), 'app': __version__}
        self._current: dict = {}     # document -> its projection as last recorded in this session
        self._versions: dict = {}    # document -> the version in its last entry in the log
        self._queue = queue.SimpleQueue()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=f'audit {self.experiment_dir.name}', daemon=True)
        self._thread.start()
        self._submit(self._open, created)

    def record(self, action, target, **fields):
        self._submit(self._append, {'action': action, 'target': target, **fields})

    def kit_written(self, text, saved=True):
        if saved:
            self._submit(self._written, KIT_DOCUMENT, text, 'save')
        else:
            self.record('kit.save_failed', KIT_DOCUMENT, document=KIT_DOCUMENT, outcome='failed')

    def state_written(self, path, text, saved=True):
        document = self._state_document(path)
        if saved:
            self._submit(self._written, document, text, 'save')
        else:
            self.record('state.save_failed', document, document=document, outcome='failed')

    def flush(self, timeout=10.0) -> bool:
        """Wait until everything queued so far is written; False on timeout."""
        if self._closed:
            self._thread.join(timeout)
            return not self._thread.is_alive()
        done = threading.Event()
        self._queue.put((done.set, ()))
        return done.wait(timeout)

    def close(self, timeout=10.0):
        """Record the closing, write what is queued and stop."""
        if self._closed:
            return
        _unregister(self)
        self.record('experiment.closed', self.kit_path.stem)
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout)

    def _submit(self, fn, *args):
        if not self._closed:
            self._queue.put((fn, args))

    def _run(self):
        while True:
            job = self._queue.get()
            if job is None:
                return
            fn, args = job
            try:
                fn(*args)
            except Exception as exc:
                logger.exception('audit: could not record in %s', self.experiment_dir)
                self._gap('audit', exc)

    def _append(self, entry: dict) -> dict:
        return self.log.append({**self._identity, **entry})

    def _gap(self, target, exc, **fields):
        try:
            self._append({'action': 'audit.gap', 'target': target, 'details': {'error': repr(exc)}, **fields})
        except Exception:
            logger.exception('audit: could not record a gap in %s', self.experiment_dir)

    def _open(self, created):
        self.log = AuditLog(experiment_paths.audit_dir(self.experiment_dir))
        for entry in self.log.entries():
            if entry.get('document') and entry.get('version'):
                self._versions[entry['document']] = entry['version']
        data = self.kit_path.read_bytes()
        self._append({'action': 'experiment.created' if created else 'experiment.opened',
                      'target': self.kit_path.stem,
                      'details': {'kit': str(self.kit_path), 'kit_sha256': hashlib.sha256(data).hexdigest(),
                                  'environment': provenance.environment()}})
        self._written(KIT_DOCUMENT, data.decode('utf-8'), 'open')

    def _written(self, document, text, source):
        """Record how *document* differs from its last recorded version, then keep it as that version."""
        try:
            data = json.loads(text)
            new_text = canonical_json(project_kit(data) if document == KIT_DOCUMENT else data)
            new, version = json.loads(new_text), _sha256(new_text)
            previous, why, from_disk = self._previous(document)
            # the first comparison in a session finds what changed while the experiment was not open here
            stamp = {'document': document, 'version': version, 'source': 'open' if from_disk else source}
            if previous is None or previous.get('experiment_id') != new.get('experiment_id'):
                self._append({'action': 'audit.baseline', 'target': document, **stamp, 'new': new,
                              'details': {'why': why or 'other_experiment'}})
            else:
                rows = diff(previous, new)
                if not rows:
                    self._current[document] = new
                    return
                for entry in describe(document, rows):
                    self._append({**entry, **stamp})
            self._write_snapshot(document, new_text)
            self._current[document] = new
            self._versions[document] = version
        except Exception as exc:
            logger.exception('audit: could not record a write of %s in %s', document, self.experiment_dir)
            self._gap(document, exc, document=document)

    def _previous(self, document):
        """The document as last recorded, or None with the reason; and whether it was read from disk."""
        if document in self._current:
            return self._current[document], None, False
        path = self._snapshot_path(document)
        if not path.exists():
            return None, ('snapshot_missing' if document in self._versions else 'first'), True
        text = path.read_bytes().decode('utf-8')
        if _sha256(text) != self._versions.get(document):
            return None, 'snapshot_mismatch', True
        return json.loads(text), None, True

    def _snapshot_path(self, document) -> Path:
        return experiment_paths.audit_dir(self.experiment_dir, SNAPSHOT_FOLDER, *f'{document}.json'.split('/'))

    def _write_snapshot(self, document, text):
        path = self._snapshot_path(document)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        tmp.write_bytes(text.encode('utf-8'))
        os.replace(tmp, path)

    def _state_document(self, path) -> str:
        """'state/<folder>' for a plugin's state file."""
        folder = Path(path).parent
        base = _key(experiment_paths.state_dir(self.experiment_dir))
        depth = len(Path(_key(folder)).parts) - len(Path(base).parts)
        if depth > 0 and _key(folder).startswith(base + os.sep):
            return 'state/' + '/'.join(folder.parts[-depth:])
        return f'state/{folder.name}'


# ---------------------------------------------------------------------------
# One service per open experiment, found by path
# ---------------------------------------------------------------------------

_services: dict[str, AuditService] = {}
_services_lock = threading.Lock()


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(path))


def open_service(experiment_dir, kit_path, created=False) -> AuditService | None:
    """Start recording the experiment in *experiment_dir*, whose .kit is *kit_path*. Never raises."""
    try:
        previous = service_for(experiment_dir)
        if previous is not None:
            previous.close()
        service = AuditService(experiment_dir, kit_path, created)
        with _services_lock:
            _services[_key(experiment_dir)] = service
        return service
    except Exception:
        logger.exception('audit: could not start the audit trail for %s', experiment_dir)
        return None


def service_for(path) -> AuditService | None:
    """The service recording the experiment *path* belongs to: its .kit, its folder or anything in it."""
    key = _key(path)
    with _services_lock:
        if key.endswith('.kit') and key[:-4] in _services:
            return _services[key[:-4]]
        for folder, service in _services.items():
            if key == folder or key.startswith(folder + os.sep):
                return service
    return None


def _unregister(service):
    with _services_lock:
        for key in [k for k, v in _services.items() if v is service]:
            del _services[key]


def close_all():
    """Close every open service: at exit, so nothing queued is lost."""
    with _services_lock:
        services = list(_services.values())
    for service in services:
        service.close()


atexit.register(close_all)


def kit_written(kit_path, text, saved=True):
    """Called by ExperimentModel.save after every .kit write, with the text written. Never raises."""
    try:
        service = service_for(kit_path)
        if service is not None:
            service.kit_written(text, saved)
    except Exception:
        logger.exception('audit: a write of %s was not recorded', kit_path)


def state_written(state_path, text, saved=True):
    """Called by ExperimentStateStore.sync after every plugin state write. Never raises."""
    try:
        service = service_for(state_path)
        if service is not None:
            service.state_written(state_path, text, saved)
    except Exception:
        logger.exception('audit: a write of %s was not recorded', state_path)
