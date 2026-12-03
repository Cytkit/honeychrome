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

An entry (schema 1)::

    {"schema": 1, "seq": 42, "time": "2026-12-03T10:15:02.123Z", "utc_offset": "+11:00",
     "action": "gate.geometry_changed", "target": "unmixed/Cells/CD4+",
     "old": {...}, "new": {...}, "reason": null, "signature": null, ...,
     "prev_hash": "...", "hash": "..."}

``reason`` and ``signature`` are reserved for Tier 2 (regulated mode). The
hash is taken over the entry without ``hash``, as ``canonical_json``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = 1
LOG_FILE = 'audit_log.jsonl'
BLOB_FOLDER = 'blobs'
BLOB_KEY = '$blob'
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
        self._seq, self._head, self._needs_newline = 0, GENESIS, False
        self._load_tail()

    @property
    def head(self) -> str:
        return self._head

    def _load_tail(self):
        """The last complete entry's seq and hash, so appends continue the chain."""
        if not self.path.exists():
            return
        data = self.path.read_bytes()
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
            self._seq, self._head, self._needs_newline = record['seq'], record['hash'], False
        return record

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
