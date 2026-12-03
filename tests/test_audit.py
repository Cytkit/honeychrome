"""
Audit trail core (Tier 1): provenance (user, machine, environment, file
hashes) and AuditLog, the append-only, hash-chained JSON Lines log in
<experiment>/audit/. No hooks into the app yet.
"""

import hashlib
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

from honeychrome import __version__
from honeychrome.controller_components import audit, experiment_paths, provenance

pytestmark = pytest.mark.numpy_only


def _lines(log):
    return log.path.read_bytes().split(b'\n')


def _write_lines(log, lines):
    log.path.write_bytes(b'\n'.join(lines))


def _gate_entry(n=0):
    return {'action': 'gate.geometry_changed', 'target': 'unmixed/Cells/CD4+',
            'old': {'points': 6 + n}, 'new': {'points': 7 + n}}


# ---------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------

def test_file_sha256_matches_hashlib(tmp_path):
    path = tmp_path / 'sample.fcs'
    path.write_bytes(os.urandom(3 * 1024 * 1024 + 17))

    assert provenance.file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_file_hashes_reuses_a_hash_until_the_file_changes(tmp_path, monkeypatch):
    path = tmp_path / 'sample.fcs'
    path.write_bytes(b'first')
    reads = []
    real = provenance.file_sha256
    monkeypatch.setattr(provenance, 'file_sha256', lambda p: reads.append(p) or real(p))
    hashes = provenance.FileHashes()

    first, again = hashes.sha256(path), hashes.sha256(path)
    path.write_bytes(b'second, longer')
    changed = hashes.sha256(path)

    assert first == again == hashlib.sha256(b'first').hexdigest()
    assert changed == hashlib.sha256(b'second, longer').hexdigest()
    assert len(reads) == 2


def test_environment_names_the_versions_and_is_json():
    env = provenance.environment()

    assert env['honeychrome'] == __version__
    assert env['python'] and env['platform']
    assert env['packages']['numpy'] == np.__version__
    assert set(provenance.KEY_PACKAGES) <= set(env['packages'])
    json.dumps(env)


@pytest.mark.skipif(shutil.which('git') is None, reason='git not installed')
def test_git_commit_is_the_checked_out_commit_when_run_from_source():
    repo = Path(provenance.__file__).resolve().parents[3]
    if not (repo / '.git').exists():
        pytest.skip('not running from a git checkout')
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True).stdout.strip()

    assert provenance.environment()['git_commit'] == head


def test_user_and_machine_fall_back_to_unknown(monkeypatch):
    def fail():
        raise OSError('no login name')

    monkeypatch.setattr(provenance.getpass, 'getuser', fail)
    monkeypatch.setattr(provenance.os, 'getlogin', fail)
    monkeypatch.setattr(provenance.platform, 'node', lambda: '')

    assert provenance.current_user() == 'unknown'
    assert provenance.machine_name() == 'unknown'


# ---------------------------------------------------------------------------
# AuditLog
# ---------------------------------------------------------------------------

def test_audit_folder_sits_next_to_cache_and_state(tmp_path):
    assert experiment_paths.audit_dir(tmp_path) == tmp_path / 'audit'
    assert experiment_paths.audit_dir(tmp_path, 'blobs') == tmp_path / 'audit' / 'blobs'


def test_entries_are_numbered_timestamped_and_chained(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')

    written = [log.append(_gate_entry(n)) for n in range(3)]

    stored = [json.loads(line) for line in _lines(log) if line]
    assert stored == written
    assert [e['seq'] for e in stored] == [1, 2, 3]
    assert stored[0]['prev_hash'] == audit.GENESIS
    assert [e['prev_hash'] for e in stored[1:]] == [e['hash'] for e in stored[:-1]]
    for e in stored:
        assert e['schema'] == audit.SCHEMA
        assert e['time'].endswith('Z') and 'T' in e['time']
        assert e['reason'] is None and e['signature'] is None
        unhashed = {k: v for k, v in e.items() if k != 'hash'}
        assert e['hash'] == hashlib.sha256(audit.canonical_json(unhashed).encode()).hexdigest()
    assert log.head == stored[-1]['hash']


def test_a_reopened_log_continues_the_chain(tmp_path):
    first = audit.AuditLog(tmp_path / 'audit')
    last = first.append(_gate_entry())

    reopened = audit.AuditLog(tmp_path / 'audit')
    entry = reopened.append(_gate_entry(1))

    assert entry['seq'] == 2 and entry['prev_hash'] == last['hash']
    assert reopened.verify().ok


def test_an_entry_needs_an_action_and_a_target(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')

    with pytest.raises(ValueError):
        log.append({'target': 'kit'})
    with pytest.raises(ValueError):
        log.append({'action': 'kit.changed'})


def test_verify_accepts_an_untouched_log(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')
    for n in range(4):
        log.append(_gate_entry(n))

    result = log.verify()

    assert result.ok and result.entries == 4 and result.head == log.head and not result.problems


def test_verify_finds_an_edited_entry(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')
    for n in range(4):
        log.append(_gate_entry(n))
    lines = _lines(log)
    lines[1] = lines[1].replace(b'"points":8', b'"points":80')
    _write_lines(log, lines)

    result = log.verify()

    assert not result.ok
    assert [(p.line, p.seq) for p in result.problems] == [(2, 2)]


def test_verify_finds_a_deleted_entry(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')
    for n in range(4):
        log.append(_gate_entry(n))
    lines = _lines(log)
    del lines[1]
    _write_lines(log, lines)

    result = log.verify()

    assert not result.ok
    assert {p.seq for p in result.problems} == {3}


def test_verify_finds_swapped_entries(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')
    for n in range(4):
        log.append(_gate_entry(n))
    lines = _lines(log)
    lines[1], lines[2] = lines[2], lines[1]
    _write_lines(log, lines)

    assert not log.verify().ok


def test_large_values_are_kept_as_blobs(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')
    big = {'gates': {f'G{i}': {'vertices': [[i, i + 0.5]] * 20} for i in range(40)}}

    entry = log.append({'action': 'kit.changed', 'target': 'cytometry/gating', 'old': big, 'new': {'gates': {}}})

    assert set(entry['old']) == {audit.BLOB_KEY}
    assert entry['new'] == {'gates': {}}
    assert log.get_blob(entry['old']) == json.loads(json.dumps(big))
    assert log.verify().ok


def test_verify_finds_an_edited_blob(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')
    big = {'vertices': [[i, i] for i in range(1000)]}
    entry = log.append({'action': 'kit.changed', 'target': 'g', 'old': big})
    blob = tmp_path / 'audit' / audit.BLOB_FOLDER / f"{entry['old'][audit.BLOB_KEY]}.json"
    blob.write_text(blob.read_text().replace('[0,0]', '[9,9]'))

    result = log.verify()

    assert not result.ok and [p.seq for p in result.problems] == [1]


def test_a_torn_last_line_is_reported_and_the_chain_goes_on(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')
    good = log.append(_gate_entry())
    with open(log.path, 'ab') as f:
        f.write(b'{"schema": 1, "seq": 2, "act')

    reopened = audit.AuditLog(tmp_path / 'audit')
    entry = reopened.append(_gate_entry(1))
    result = reopened.verify()

    assert entry['seq'] == 2 and entry['prev_hash'] == good['hash']
    assert result.entries == 2 and result.head == entry['hash']
    assert [p.line for p in result.problems] == [2]


def test_appends_from_several_threads_keep_one_chain(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')

    def work(k):
        for n in range(25):
            log.append({'action': 'job.started', 'target': f'thread {k}', 'details': {'n': n}})

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    result = log.verify()
    assert result.ok and result.entries == 100


def test_numpy_values_are_recorded_as_plain_json(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')

    entry = log.append({'action': 'spillover.changed', 'target': 'process/spillover',
                        'old': np.eye(2), 'new': np.array([[1.0, 0.1], [0.0, 1.0]]),
                        'details': {'n': np.int64(3), 'scale': np.float32(0.5)}})

    assert entry['old'] == [[1.0, 0.0], [0.0, 1.0]]
    assert entry['details'] == {'n': 3, 'scale': 0.5}
    assert log.verify().ok


def test_values_json_cannot_hold_are_recorded_as_text(tmp_path):
    log = audit.AuditLog(tmp_path / 'audit')

    entry = log.append({'action': 'kit.changed', 'target': 'process/thresholds',
                        'old': {'a': float('nan'), 1: float('inf'), 'arr': np.array([np.nan, 1.0])},
                        'new': {'a': -np.inf}})

    assert entry['old'] == {'a': 'nan', '1': 'inf', 'arr': ['nan', 1.0]}
    assert entry['new'] == {'a': '-inf'}
    assert log.verify().ok
