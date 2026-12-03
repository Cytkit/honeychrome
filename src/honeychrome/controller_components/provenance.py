"""
Who, where and with what software a record was made, and the identity of files.

Used by the audit trail (``audit.py``) and, later, by run records and exported
FCS keywords. Identity here is the operating-system login: attributable for
honest users, not authenticated (authentication is Tier 2 of the audit plan).
"""

from __future__ import annotations

import getpass
import hashlib
import logging
import os
import platform
import sys
import threading
from importlib import metadata
from pathlib import Path

from honeychrome import __version__

logger = logging.getLogger(__name__)

KEY_PACKAGES = ('numpy', 'scipy', 'PySide6', 'flowkit', 'flowio', 'deepdiff')
_CHUNK = 1024 * 1024


def current_user() -> str:
    """The operating-system login name, or 'unknown'."""
    for get in (getpass.getuser, os.getlogin):
        try:
            name = get()
        except Exception:
            continue
        if name:
            return name
    return 'unknown'


def machine_name() -> str:
    return platform.node() or 'unknown'


def environment() -> dict:
    """Versions of Honeychrome, Python and the packages that shape results, and the platform."""
    packages = {}
    for name in KEY_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        'honeychrome': __version__,
        'git_commit': _git_commit(),
        'frozen': bool(getattr(sys, 'frozen', False)),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'packages': packages,
    }


def _git_commit() -> str | None:
    """The checked-out commit when running from a git checkout, read without running git."""
    try:
        for folder in Path(__file__).resolve().parents:
            dot_git = folder / '.git'
            if dot_git.exists():
                break
        else:
            return None
        if dot_git.is_file():
            # a worktree: .git holds 'gitdir: <path>'
            dot_git = (folder / dot_git.read_text().split(':', 1)[1].strip()).resolve()
        head = (dot_git / 'HEAD').read_text().strip()
        if not head.startswith('ref:'):
            return head
        ref = head.split(':', 1)[1].strip()
        common = dot_git
        if (dot_git / 'commondir').exists():
            common = (dot_git / (dot_git / 'commondir').read_text().strip()).resolve()
        for base in (dot_git, common):
            if (base / ref).is_file():
                return (base / ref).read_text().strip()
        packed = common / 'packed-refs'
        if packed.is_file():
            for line in packed.read_text().splitlines():
                if line.endswith(' ' + ref):
                    return line.split(' ', 1)[0]
    except Exception:
        logger.exception('provenance: could not read the git commit')
    return None


def file_sha256(path) -> str:
    """SHA-256 of a file's contents, read in chunks."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(_CHUNK), b''):
            digest.update(chunk)
    return digest.hexdigest()


class FileHashes:
    """file_sha256 with a cache keyed by path, size and modification time."""

    def __init__(self):
        self._cache: dict[tuple, str] = {}
        self._lock = threading.Lock()

    def sha256(self, path) -> str:
        path = Path(path).resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        digest = file_sha256(path)
        with self._lock:
            self._cache[key] = digest
        return digest
