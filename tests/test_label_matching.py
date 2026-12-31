"""
test_label_matching.py
----------------------
Marker and fluorophore name matching (controller_components/label_matching):
matches remembered per database, and each database served its own patterns.

Usage:
    pytest tests/test_label_matching.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from honeychrome.controller_components import label_matching as lm  # noqa: E402


def _db(*markers):
    return [{'marker': m, **{f'synonym{i}': '' for i in range(1, 10)}} for m in markers]


def test_remembered_matches_equal_a_fresh_scan():
    db = lm.get_marker_db()
    names = ['CD4 BUV395', 'anti-CD8a', 'Live Dead Blue', 'FSC-A', 'CD45RA', 'nothing']
    first = [lm.match_marker(n, db) for n in names]
    again = [lm.match_marker(n, db) for n in names]
    fresh = []
    for n in names:
        hit = None
        for pattern, _val, canonical in lm._build_patterns(db, 'marker',
                                                           [f'synonym{i}' for i in range(1, 10)]):
            if pattern.search(n):
                hit = canonical
                break
        fresh.append(hit)
    assert first == again == fresh


def test_each_database_gets_its_own_patterns():
    cd4, cd8 = _db('CD4'), _db('CD8')
    assert lm.match_marker('CD4', cd4) == 'CD4'
    assert lm.match_marker('CD4', cd8) is None
    assert lm.match_marker('CD8', cd8) == 'CD8'


def test_hyphen_separated_names():
    fluor, marker = lm.get_fluorophore_db(), lm.get_marker_db()
    assert lm.match_fluorophore('AU1-A647', fluor) is None
    assert lm.match_fluorophore('AU1-A647', fluor, hyphen_separated=True) == 'Alexa Fluor 647'
    assert lm.match_marker('transfer-AU1-A647', marker, hyphen_separated=True) == 'AU1'
    assert lm.match_fluorophore('CD3-PE-XYZ', fluor, hyphen_separated=True) is None
    assert lm.match_fluorophore('CD8-PE-Cy7', fluor, hyphen_separated=True) == 'PE-Cy7'


def test_injected_cd45_is_not_total_cd45():
    marker = lm.get_marker_db()
    for name in ('injected CD45', 'Injected CD45', 'injectedCD45', 'inj CD45', 'injCD45', 'ivCD45', 'iv CD45',
                 'i.v. CD45', 'intravenous CD45', 'CD45 iv', 'CD45 i.v.'):
        assert lm.match_marker(name, marker) == 'ivCD45', name
    assert lm.match_fcs_channel_label('PE injected CD45-A', lm.get_fluorophore_db(), marker) == ('PE', 'ivCD45')
    assert lm.match_marker('CD45', marker) == 'CD45'
    assert lm.match_marker('CD45.1', marker) == 'CD45.1'
