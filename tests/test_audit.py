"""
Audit trail (Tier 1): provenance (user, machine, environment, file hashes);
AuditLog, the append-only, hash-chained JSON Lines log in <experiment>/audit/;
and AuditService, which records every .kit and plugin-state write of the open
experiment as entries with old and new values.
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

from honeychrome import __version__, experiment_model
from honeychrome.controller_components import audit, experiment_paths, experiment_state, provenance
from honeychrome.controller_components.gml_functions_mod_from_flowkit import from_gml, to_gml

pytestmark = pytest.mark.numpy_only


@pytest.fixture(autouse=True)
def _close_audit_services():
    yield
    audit.close_all()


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


def test_a_second_writer_on_the_same_log_does_not_break_the_chain(tmp_path):
    first = audit.AuditLog(tmp_path / 'audit')
    second = audit.AuditLog(tmp_path / 'audit')

    first.append(_gate_entry(0))
    second.append(_gate_entry(1))
    last = first.append(_gate_entry(2))

    result = audit.AuditLog(tmp_path / 'audit').verify()
    assert result.ok and result.entries == 3 and last['seq'] == 3


# ---------------------------------------------------------------------------
# safe_save reports whether the file was replaced
# ---------------------------------------------------------------------------

def test_safe_save_returns_true_when_the_file_is_replaced(tmp_path):
    target = tmp_path / 'exp.kit'

    assert experiment_model.safe_save('{"a": 1}', str(target)) is True
    assert target.read_text() == '{"a": 1}'


@pytest.mark.parametrize('error', [PermissionError('in use'), OSError('disk gone')])
def test_safe_save_returns_false_when_the_file_cannot_be_replaced(tmp_path, monkeypatch, error):
    target = tmp_path / 'exp.kit'
    target.write_text('old')

    def fail(_src, _dst):
        raise error

    monkeypatch.setattr(experiment_model.os, 'replace', fail)
    monkeypatch.setattr(experiment_model.time, 'sleep', lambda _s: None)

    assert experiment_model.safe_save('new', str(target)) is False
    assert target.read_text() == 'old'


# ---------------------------------------------------------------------------
# Projection: a .kit as the audit trail compares it
# ---------------------------------------------------------------------------

_NS = ('xmlns:gating="http://www.isac-net.org/std/Gating-ML/v2.0/gating" '
       'xmlns:data-type="http://www.isac-net.org/std/Gating-ML/v2.0/datatypes" '
       'xmlns:transforms="http://www.isac-net.org/std/Gating-ML/v2.0/transformations"')


def _gml(*gates):
    xform = ('<transforms:transformation transforms:id="FSC-A"><transforms:logicle transforms:T="4194304.0" '
             'transforms:W="0.5" transforms:M="4.5" transforms:A="0"/></transforms:transformation>')
    return f'<gating:Gating-ML {_NS}>{xform}{"".join(gates)}</gating:Gating-ML>\n'


def _parent(parent):
    return f' gating:parent_id="{parent}"' if parent else ''


def _dimension(channel, lo, hi):
    return (f'<gating:dimension gating:compensation-ref="uncompensated" gating:transformation-ref="{channel}" '
            f'gating:min="{lo}" gating:max="{hi}"><data-type:fcs-dimension data-type:name="{channel}"/></gating:dimension>')


def _rect(name, lo, hi, parent=None):
    return (f'<gating:RectangleGate gating:id="{name}"{_parent(parent)}>'
            f'{_dimension("FSC-A", lo, hi)}{_dimension("SSC-A", 0.0, 1.0)}</gating:RectangleGate>')


def _polygon(name, vertices, parent=None):
    points = ''.join('<gating:vertex>' + ''.join(f'<gating:coordinate data-type:value="{c}"/>' for c in v)
                     + '</gating:vertex>' for v in vertices)
    return (f'<gating:PolygonGate gating:id="{name}"{_parent(parent)}>'
            f'{_dimension("FSC-A", 0.0, 1.0)}{_dimension("FSC-H", 0.0, 1.0)}{points}</gating:PolygonGate>')


_ELLIPSE = ('<gating:EllipsoidGate gating:id="E1">' + _dimension('FSC-A', 0.0, 1.0) + _dimension('SSC-A', 0.0, 1.0)
            + '<gating:mean><gating:coordinate data-type:value="0.3"/><gating:coordinate data-type:value="0.2"/>'
            '</gating:mean><gating:covarianceMatrix><gating:row><gating:entry data-type:value="0.3"/>'
            '<gating:entry data-type:value="0.0"/></gating:row><gating:row><gating:entry data-type:value="0.0"/>'
            '<gating:entry data-type:value="0.2"/></gating:row></gating:covarianceMatrix>'
            '<gating:distanceSquare data-type:value="0.06"/></gating:EllipsoidGate>')

_BOOLEAN = ('<gating:BooleanGate gating:id="Both"><gating:and><gating:gateReference gating:ref="Cells"/>'
            '<gating:gateReference gating:ref="E1" gating:use-as-complement="true"/></gating:and></gating:BooleanGate>')


def _quadrant(name, parent=None):
    dividers = ''.join(
        f'<gating:divider gating:id="{d}" gating:compensation-ref="uncompensated" gating:transformation-ref="{c}">'
        f'<data-type:fcs-dimension data-type:name="{c}"/><gating:value>0.5</gating:value></gating:divider>'
        for d, c in (('xdiv', 'FSC-A'), ('ydiv', 'SSC-A')))
    quadrants = ''.join(
        f'<gating:Quadrant gating:id="{q}"><gating:position gating:divider_ref="xdiv" gating:location="{x}"/>'
        f'<gating:position gating:divider_ref="ydiv" gating:location="{y}"/></gating:Quadrant>'
        for q, x, y in (('FSC-A+ SSC-A+', 1.0, 1.0), ('FSC-A- SSC-A-', 0.25, 0.25)))
    return f'<gating:QuadrantGate gating:id="{name}"{_parent(parent)}>{dividers}{quadrants}</gating:QuadrantGate>'


_TRIANGLE = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8]]


def _kit_data(experiment_id='abc', cells=(0.2, 0.8)):
    return {
        'settings': {'raw': {'magnitude_ceiling': 100}},
        'samples': {'all_samples': {'Raw/A.fcs': 'A'}, 'single_stain_controls': []},
        'process': {'unmixing_matrix': None, 'spillover': [[1.0, 0.0], [0.0, 1.0]]},
        'cytometry': {
            'raw_gating': _gml(_rect('Cells', *cells), _polygon('Singlets', _TRIANGLE, parent='Cells')),
            'gating': None,
            'raw_plots': [{'type': 'hist2d', 'channel_x': 'FSC-A', 'channel_y': 'SSC-A',
                           'source_gate': 'root', 'child_gates': ['Cells']}],
            'plots': [],
            'raw_transforms': {}, 'transforms': {},
            'raw_custom_sample_gates': {}, 'unmixed_custom_sample_gates': {},
        },
        'statistics': [],
        'experiment_id': experiment_id,
    }


def _dims(lo, hi):
    return [{'channel': 'FSC-A', 'compensation-ref': 'uncompensated', 'transformation-ref': 'FSC-A', 'min': lo, 'max': hi},
            {'channel': 'SSC-A', 'compensation-ref': 'uncompensated', 'transformation-ref': 'SSC-A', 'min': 0.0, 'max': 1.0}]


def test_gatingml_becomes_one_entry_per_gate_keyed_by_its_path():
    gml = _gml(_rect('Cells', 0.2, 0.8), _polygon('Singlets', _TRIANGLE, parent='Cells'), _ELLIPSE,
               _quadrant('Q1', parent='Singlets'), _rect('Late', 0.1, 0.4, parent='FSC-A+ SSC-A+'), _BOOLEAN)

    gates = audit.project_gml(gml)

    assert set(gates) == {'Cells', 'Cells/Singlets', 'E1', 'Cells/Singlets/Q1',
                          'Cells/Singlets/Q1/FSC-A+ SSC-A+/Late', 'Both'}
    assert gates['Cells'] == {'type': 'RectangleGate', 'dimensions': _dims(0.2, 0.8)}
    assert gates['Cells/Singlets']['type'] == 'PolygonGate'
    assert gates['Cells/Singlets']['vertices'] == _TRIANGLE
    assert gates['E1']['mean'] == [0.3, 0.2]
    assert gates['E1']['covariance'] == [[0.3, 0.0], [0.0, 0.2]]
    assert gates['E1']['distance_square'] == 0.06
    quadrant = gates['Cells/Singlets/Q1']
    assert [(d['id'], d['channel'], d['values']) for d in quadrant['dividers']] == [('xdiv', 'FSC-A', [0.5]),
                                                                                     ('ydiv', 'SSC-A', [0.5])]
    assert quadrant['quadrants'] == {'FSC-A+ SSC-A+': {'xdiv': 1.0, 'ydiv': 1.0},
                                     'FSC-A- SSC-A-': {'xdiv': 0.25, 'ydiv': 0.25}}
    assert gates['Both'] == {'type': 'BooleanGate',
                             'and': [{'gateReference': [{'ref': 'Cells'}, {'ref': 'E1', 'use-as-complement': 'true'}]}]}


def test_gatingml_that_cannot_be_read_is_kept_as_text():
    assert audit.project_gml('') == {}
    assert audit.project_gml('<not gating') == {'$gml': '<not gating'}


def test_a_kit_is_compared_with_its_gates_parsed_and_everything_else_as_saved():
    data = _kit_data()
    data['cytometry']['raw_custom_sample_gates'] = {'Raw/A.fcs': {'Cells': _gml(_rect('Cells', 0.3, 0.9))}}
    original = json.dumps(data)

    projection = audit.project_kit(data)

    assert projection['gates'] == {'raw': audit.project_gml(data['cytometry']['raw_gating']), 'unmixed': {}}
    assert set(projection['gates']['raw']) == {'Cells', 'Cells/Singlets'}
    assert projection['custom_gates'] == {
        'raw': {'Raw/A.fcs': {'Cells': {'type': 'RectangleGate', 'dimensions': _dims(0.3, 0.9)}}}, 'unmixed': {}}
    assert not {'raw_gating', 'gating', 'raw_custom_sample_gates', 'unmixed_custom_sample_gates'} & set(projection['cytometry'])
    assert projection['cytometry']['raw_plots'] == data['cytometry']['raw_plots']
    for key in ('settings', 'samples', 'process', 'statistics', 'experiment_id'):
        assert projection[key] == data[key]
    assert json.dumps(data) == original


# ---------------------------------------------------------------------------
# Diff and description
# ---------------------------------------------------------------------------

def test_diff_names_each_changed_value_by_its_path():
    old = {'settings': {'raw': {'ceiling': 100, 'name': 'a'}}, 'plots': [{'x': 'A'}, {'x': 'B'}], 'm': [[1, 0], [0, 1]]}
    new = {'settings': {'raw': {'ceiling': 200, 'extra': True}}, 'plots': [{'x': 'A'}, {'x': 'C'}], 'm': [[1, 0.1], [0, 1]]}

    assert audit.diff(old, new) == [
        (('m',), [[1, 0], [0, 1]], [[1, 0.1], [0, 1]]),
        (('plots', 1, 'x'), 'B', 'C'),
        (('settings', 'raw', 'ceiling'), 100, 200),
        (('settings', 'raw', 'extra'), audit.MISSING, True),
        (('settings', 'raw', 'name'), 'a', audit.MISSING),
    ]
    assert audit.diff(old, json.loads(json.dumps(old))) == []


def test_diff_takes_a_list_whose_length_changed_as_one_value():
    assert audit.diff({'plots': [{'x': 'A'}]}, {'plots': [{'x': 'A'}, {'x': 'B'}]}) == [
        (('plots',), [{'x': 'A'}], [{'x': 'A'}, {'x': 'B'}])]


def test_diff_takes_each_gate_as_one_value():
    old = {'gates': {'raw': {'Cells': {'type': 'RectangleGate', 'dimensions': _dims(0.2, 0.8)}}},
           'custom_gates': {'raw': {'Raw/A.fcs': {'Cells': {'dimensions': _dims(0.2, 0.8)}}}}}
    new = {'gates': {'raw': {'Cells': {'type': 'RectangleGate', 'dimensions': _dims(0.3, 0.8)}}},
           'custom_gates': {'raw': {'Raw/A.fcs': {'Cells': {'dimensions': _dims(0.4, 0.8)}}}}}

    assert audit.diff(old, new) == [
        (('custom_gates', 'raw', 'Raw/A.fcs', 'Cells'), old['custom_gates']['raw']['Raw/A.fcs']['Cells'],
         new['custom_gates']['raw']['Raw/A.fcs']['Cells']),
        (('gates', 'raw', 'Cells'), old['gates']['raw']['Cells'], new['gates']['raw']['Cells']),
    ]


_M = audit.MISSING


@pytest.mark.parametrize('document, path, old, new, action, target', [
    ('kit', ('gates', 'raw', 'Cells/Singlets'), {'a': 1}, {'a': 2}, 'gate.changed', 'raw/Cells/Singlets'),
    ('kit', ('gates', 'unmixed', 'CD4+'), _M, {'a': 1}, 'gate.added', 'unmixed/CD4+'),
    ('kit', ('gates', 'unmixed', 'CD4+'), {'a': 1}, _M, 'gate.removed', 'unmixed/CD4+'),
    ('kit', ('custom_gates', 'raw', 'Raw/A.fcs', 'Cells'), _M, {'a': 1}, 'custom_gate.added', 'raw/Raw/A.fcs/Cells'),
    ('kit', ('samples', 'all_samples', 'Raw/B.fcs'), _M, 'B', 'sample.appeared', 'Raw/B.fcs'),
    ('kit', ('samples', 'all_samples', 'Raw/B.fcs'), 'B', _M, 'sample.disappeared', 'Raw/B.fcs'),
    ('kit', ('samples', 'all_samples', 'Raw/B.fcs'), 'B', 'B2', 'sample.name_changed', 'Raw/B.fcs'),
    ('kit', ('samples', 'unstained_samples'), [], ['Raw/B.fcs'], 'samples.changed', 'unstained_samples'),
    ('kit', ('cytometry', 'raw_plots', 0, 'child_gates'), ['Cells'], [], 'plot.changed', 'raw/0/child_gates'),
    ('kit', ('cytometry', 'plots'), [], [{}], 'plot.changed', 'unmixed'),
    ('kit', ('cytometry', 'raw_transforms', 'FSC-A', 'limits'), [0, 1], [0, 2], 'transform.changed', 'raw/FSC-A/limits'),
    ('kit', ('settings', 'raw', 'magnitude_ceiling'), 100, 200, 'setting.changed', 'raw/magnitude_ceiling'),
    ('kit', ('process', 'spillover'), [[1]], [[2]], 'spectral_process.changed', 'spillover'),
    ('kit', ('statistics',), [], [{}], 'statistics.changed', 'statistics'),
    ('kit', ('legacy_plugin_state',), True, _M, 'kit.removed', 'legacy_plugin_state'),
    ('state/ag', ('values', 'threshold'), 0.5, 0.7, 'plugin_state.changed', 'ag/threshold'),
    ('state/ag', ('values', 'mode'), _M, 'fast', 'plugin_state.added', 'ag/mode'),
])
def test_each_difference_becomes_a_named_entry_with_its_old_and_new_value(document, path, old, new, action, target):
    [entry] = audit.describe(document, [(path, old, new)])

    assert (entry['action'], entry['target'], entry['path']) == (action, target, list(path))
    assert entry.get('old', _M) == old and entry.get('new', _M) == new


# ---------------------------------------------------------------------------
# AuditService: the open experiment's writes, recorded
# ---------------------------------------------------------------------------

def _experiment(tmp_path, data=None, name='exp'):
    kit = tmp_path / f'{name}.kit'
    kit.write_text(json.dumps(data or _kit_data(), indent=2))
    folder = tmp_path / name
    folder.mkdir(exist_ok=True)
    return folder, kit


def _open(folder, kit, created=False):
    service = audit.open_service(folder, kit, created=created)
    assert service.flush()
    return service


def _save(service, kit, data, ok=True):
    text = json.dumps(data, indent=2)
    if ok:
        kit.write_text(text)
    audit.kit_written(kit, text, ok)
    assert service.flush()


def _log(folder):
    return audit.AuditLog(experiment_paths.audit_dir(folder))


def _entries(folder):
    return list(_log(folder).entries())


def _value(folder, value):
    if isinstance(value, dict) and set(value) == {audit.BLOB_KEY}:
        return _log(folder).get_blob(value)
    return value


def _snapshot(folder, document='kit'):
    return experiment_paths.audit_dir(folder, audit.SNAPSHOT_FOLDER, f'{document}.json')


def _canonical(value):
    return json.loads(audit.canonical_json(value))


def test_opening_records_who_where_and_with_what_then_a_baseline(tmp_path):
    folder, kit = _experiment(tmp_path)

    _open(folder, kit)

    opened, baseline = _entries(folder)
    assert (opened['action'], opened['target']) == ('experiment.opened', 'exp')
    assert opened['details']['kit'] == str(kit)
    assert opened['details']['kit_sha256'] == hashlib.sha256(kit.read_bytes()).hexdigest()
    assert opened['details']['environment']['honeychrome'] == __version__
    for entry in (opened, baseline):
        assert entry['user'] == provenance.current_user()
        assert entry['machine'] == provenance.machine_name()
        assert entry['app'] == __version__
    assert (baseline['action'], baseline['target'], baseline['document']) == ('audit.baseline', 'kit', 'kit')
    assert baseline['details'] == {'why': 'first'}
    assert _value(folder, baseline['new']) == _canonical(audit.project_kit(_kit_data()))
    assert baseline['version'] == hashlib.sha256(_snapshot(folder).read_bytes()).hexdigest()
    assert _log(folder).verify().ok


def test_a_new_experiment_is_recorded_as_created(tmp_path):
    folder, kit = _experiment(tmp_path)

    _open(folder, kit, created=True)

    assert [e['action'] for e in _entries(folder)] == ['experiment.created', 'audit.baseline']


def test_a_saved_change_is_recorded_with_its_old_and_new_values(tmp_path):
    folder, kit = _experiment(tmp_path)
    service = _open(folder, kit)

    _save(service, kit, _kit_data(cells=(0.3, 0.8)))

    entry = _entries(folder)[-1]
    assert (entry['action'], entry['target'], entry['source']) == ('gate.changed', 'raw/Cells', 'save')
    assert entry['path'] == ['gates', 'raw', 'Cells'] and entry['document'] == 'kit'
    assert entry['old'] == {'type': 'RectangleGate', 'dimensions': _dims(0.2, 0.8)}
    assert entry['new'] == {'type': 'RectangleGate', 'dimensions': _dims(0.3, 0.8)}
    assert entry['version'] == hashlib.sha256(_snapshot(folder).read_bytes()).hexdigest()
    assert json.loads(_snapshot(folder).read_text(encoding='utf-8')) == _canonical(audit.project_kit(_kit_data(cells=(0.3, 0.8))))
    assert _log(folder).verify().ok


def test_saving_without_a_change_records_nothing(tmp_path):
    folder, kit = _experiment(tmp_path)
    service = _open(folder, kit)
    before = _entries(folder)

    _save(service, kit, _kit_data())

    assert _entries(folder) == before


def test_a_failed_save_is_recorded_as_failed_and_the_change_when_it_is_saved(tmp_path):
    folder, kit = _experiment(tmp_path)
    service = _open(folder, kit)
    snapshot = _snapshot(folder).read_bytes()

    _save(service, kit, _kit_data(cells=(0.3, 0.8)), ok=False)
    failed = _entries(folder)[-1]
    _save(service, kit, _kit_data(cells=(0.3, 0.8)))

    assert (failed['action'], failed['target'], failed['outcome']) == ('kit.save_failed', 'kit', 'failed')
    entry = _entries(folder)[-1]
    assert entry['action'] == 'gate.changed' and entry['old']['dimensions'] == _dims(0.2, 0.8)
    assert snapshot != _snapshot(folder).read_bytes()


def test_reopening_an_unchanged_experiment_records_only_the_opening(tmp_path):
    folder, kit = _experiment(tmp_path)
    _open(folder, kit).close()

    _open(folder, kit)

    assert [e['action'] for e in _entries(folder)] == ['experiment.opened', 'audit.baseline',
                                                       'experiment.closed', 'experiment.opened']
    assert _log(folder).verify().ok


def test_changes_made_while_the_experiment_was_closed_are_found_on_opening(tmp_path):
    folder, kit = _experiment(tmp_path)
    _open(folder, kit).close()
    kit.write_text(json.dumps(_kit_data(cells=(0.3, 0.8))))

    _open(folder, kit)

    opened, changed = _entries(folder)[-2:]
    assert opened['action'] == 'experiment.opened'
    assert (changed['action'], changed['target'], changed['source']) == ('gate.changed', 'raw/Cells', 'open')


@pytest.mark.parametrize('tamper, why', [
    (lambda path: path.write_text(path.read_text(encoding='utf-8').replace('0.8', '0.9'), encoding='utf-8'),
     'snapshot_mismatch'),
    (lambda path: path.unlink(), 'snapshot_missing'),
])
def test_a_snapshot_that_does_not_match_the_log_is_not_trusted(tmp_path, tamper, why):
    folder, kit = _experiment(tmp_path)
    _open(folder, kit).close()
    tamper(_snapshot(folder))

    _open(folder, kit)

    baseline = _entries(folder)[-1]
    assert baseline['action'] == 'audit.baseline' and baseline['details'] == {'why': why}


def test_another_experiment_in_the_same_folder_gets_its_own_baseline(tmp_path):
    folder, kit = _experiment(tmp_path)
    _open(folder, kit).close()
    kit.write_text(json.dumps(_kit_data(experiment_id='other')))

    _open(folder, kit)

    baseline = _entries(folder)[-1]
    assert baseline['action'] == 'audit.baseline' and baseline['details'] == {'why': 'other_experiment'}


def test_plugin_state_writes_are_recorded(tmp_path):
    folder, kit = _experiment(tmp_path)
    service = _open(folder, kit)
    path = experiment_paths.state_dir(folder, 'ag', experiment_state.STATE_FILE)

    for values in ({'threshold': 0.5}, {'threshold': 0.7, 'mode': 'fast'}):
        audit.state_written(path, json.dumps({'experiment_id': 'abc', 'values': values}), True)
    assert service.flush()

    baseline, added, changed = _entries(folder)[-3:]
    assert (baseline['action'], baseline['document'], baseline['details']) == ('audit.baseline', 'state/ag', {'why': 'first'})
    assert (added['action'], added['target'], added['new']) == ('plugin_state.added', 'ag/mode', 'fast')
    assert (changed['action'], changed['target'], changed['old'], changed['new']) == (
        'plugin_state.changed', 'ag/threshold', 0.5, 0.7)
    assert _snapshot(folder, 'state/ag').exists()


def test_closing_records_it_and_later_writes_are_not_recorded(tmp_path):
    folder, kit = _experiment(tmp_path)
    service = _open(folder, kit)

    service.close()
    audit.kit_written(kit, json.dumps(_kit_data(cells=(0.3, 0.8))), True)

    assert [e['action'] for e in _entries(folder)] == ['experiment.opened', 'audit.baseline', 'experiment.closed']
    assert audit.service_for(kit) is None


def test_an_error_while_recording_leaves_a_gap_and_the_next_save_catches_up(tmp_path, monkeypatch):
    folder, kit = _experiment(tmp_path)
    service = _open(folder, kit)
    real = audit.project_kit

    def broken(_data):
        raise RuntimeError('boom')

    monkeypatch.setattr(audit, 'project_kit', broken)
    _save(service, kit, _kit_data(cells=(0.3, 0.8)))
    gap = _entries(folder)[-1]
    monkeypatch.setattr(audit, 'project_kit', real)
    _save(service, kit, _kit_data(cells=(0.3, 0.8)))

    assert (gap['action'], gap['target']) == ('audit.gap', 'kit') and 'boom' in gap['details']['error']
    entry = _entries(folder)[-1]
    assert entry['action'] == 'gate.changed' and entry['old']['dimensions'] == _dims(0.2, 0.8)
    assert _log(folder).verify().ok


def test_the_hooks_never_raise(tmp_path, monkeypatch):
    def broken(_path):
        raise RuntimeError('boom')

    monkeypatch.setattr(audit, 'service_for', broken)

    audit.kit_written(tmp_path / 'exp.kit', '{}', True)
    audit.state_written(tmp_path / 'exp' / 'state' / 'ag' / 'state.json', '{}', True)


def test_without_an_open_experiment_the_hooks_do_nothing(tmp_path):
    folder, kit = _experiment(tmp_path)

    audit.kit_written(kit, kit.read_text(), True)

    assert not experiment_paths.audit_dir(folder).exists()


# ---------------------------------------------------------------------------
# The app's writes reach the audit trail
# ---------------------------------------------------------------------------

def test_saving_an_experiment_model_records_the_gate_that_moved(tmp_path):
    model = experiment_model.ExperimentModel()
    kit = tmp_path / 'exp.kit'
    model.create(kit)
    service = _open(model.generate_subdirs(), kit)
    gating = from_gml(model.cytometry['raw_gating'])
    gating.get_gate('Cells').dimensions[0].min = 0.3
    model.cytometry['raw_gating'] = to_gml(gating)

    model.save()
    assert service.flush()

    entry = _entries(tmp_path / 'exp')[-1]
    assert (entry['action'], entry['target']) == ('gate.changed', 'raw/Cells')
    assert entry['old']['dimensions'][0]['min'] == 0.2 and entry['new']['dimensions'][0]['min'] == 0.3


def test_syncing_a_plugin_state_store_records_the_new_value(tmp_path):
    folder, kit = _experiment(tmp_path)
    service = _open(folder, kit)
    store = experiment_state.ExperimentStateStore(
        experiment_paths.state_dir(folder, 'ag', experiment_state.STATE_FILE), 'abc', {})

    for value in (1, 2):
        store.setValue('k', value)
        store.sync()
    assert service.flush()

    entry = _entries(folder)[-1]
    assert (entry['action'], entry['target'], entry['old'], entry['new']) == ('plugin_state.changed', 'ag/k', 1, 2)


def test_the_controller_opens_an_audit_trail_per_experiment_and_closes_the_last(tmp_path):
    from honeychrome.controller import Controller
    controller = Controller()

    controller.new_experiment(tmp_path / 'first')
    first = controller.experiment_dir
    controller.new_experiment(tmp_path / 'second')
    controller.load_experiment(tmp_path / 'first.kit')
    assert controller.audit_service.flush()

    actions = [e['action'] for e in _entries(first)]
    assert actions[:2] == ['experiment.created', 'audit.baseline']
    assert actions[-2:] == ['experiment.closed', 'experiment.opened']
    second = [e['action'] for e in _entries(tmp_path / 'second')]
    assert second[:2] == ['experiment.created', 'audit.baseline'] and second[-1] == 'experiment.closed'
    assert _log(first).verify().ok and _log(tmp_path / 'second').verify().ok
