"""
test_drc_expected_expression.py
-------------------------------
Cluster ID scored against expected expression: the percentages of positive
cells, the expected profile of a cell type, and the suggestions.

Usage:
    pytest tests/test_drc_expected_expression.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PLUGIN_DIR = Path(__file__).resolve().parents[1] / 'src' / 'honeychrome' / 'bundled_plugins'
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

import drc_cluster_id as cid  # noqa: E402
import drc_expected_expression as dx  # noqa: E402
from ag_expression import marker_expression  # noqa: E402

PANEL = ['CD3', 'CD4', 'CD8', 'CD19', 'CD14', 'CD16', 'CD56', 'CD45RA', 'CCR7', 'CD27', 'CD25', 'CD127', 'HLA-DR']


def _database(species='human'):
    return cid.filter_cell_type_db_by_tissue(
        cid.filter_cell_type_db_by_species(cid.load_cell_type_database(), species), 'Blood')


def _suggest(rows, database=None, **kwargs):
    fractions = pd.DataFrame(rows, columns=PANEL, dtype=float)
    return dx.score_expected_expression(fractions, {m: m for m in PANEL}, database or _database(),
                                        'human', **kwargs)


def test_fraction_of_positive_cells_ignores_missing_values():
    pooled = {'A': {0: np.array([0.0, 1.0, 1.0, np.nan]), 1: np.array([])}, 'B': {1: np.array([0.2, 0.9])}}
    f = dx.cluster_positive_fractions(pooled, {'A': 0.5, 'B': 0.5})
    assert f.loc[0, 'A'] == pytest.approx(2 / 3)
    assert np.isnan(f.loc[1, 'A']) and np.isnan(f.loc[0, 'B'])
    assert f.loc[1, 'B'] == 0.5


def test_expected_fraction_comes_from_table_definition_and_broader_cell_type():
    database = _database()
    names = [e['cell_type'] for e in database]
    table = marker_expression('human')
    expected, weight = dx.expected_fractions(database, ['CD45RA', 'CD3', 'CD27', 'No such marker'], 'human')
    cd4 = names.index('CD4')
    assert expected[cd4, 0] == pytest.approx(table['CD4']['cd45ra']['percent'] / 100)
    assert weight[cd4, 0] == 1.0
    assert expected[cd4, 1] == pytest.approx((table['CD4']['cd3']['percent'] / 100 + dx.DEFINED_POSITIVE) / 2)
    assert weight[cd4, 1] == dx.DEFINITION_WEIGHT
    assert 'CD4 Treg CM' not in table
    assert expected[names.index('CD4 Treg CM'), 2] == pytest.approx(table['CD4 Treg']['cd27']['percent'] / 100)
    assert np.isnan(expected[:, 3]).all() and (weight[:, 3] == 0).all()


def test_typical_cells_are_named():
    naive_cd8 = [1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, .9, 0]
    b_cell = [0, 0, 0, 1, 0, 0, 0, 1, .8, .3, .1, 0, 1]
    classical = [0, .1, 0, 0, 1, .05, 0, 0, 0, 0, 0, 0, 1]
    result = _suggest([naive_cd8, b_cell, classical])
    assert result.loc[0, 'suggested_type'] == 'Naïve CD8 Tconv'
    assert 'B cell' in result.loc[1, 'suggested_type']
    assert 'CD14 Monocyte' in result.loc[2, 'suggested_type']
    assert list(result.columns) == ['suggested_type', 'score', 'low_confidence', 'separated_by']
    assert result['score'].between(0, 1).all()


def test_cells_without_any_marker_get_no_suggestion():
    result = _suggest([[0.02] * len(PANEL)])
    assert result.loc[0, 'suggested_type'] == '' and np.isnan(result.loc[0, 'score'])


def test_minimum_agreement_and_empty_database():
    row = [1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, .9, 0]
    assert _suggest([row], min_agreement=1.01).loc[0, 'suggested_type'] == ''
    empty = dx.score_expected_expression(pd.DataFrame([row], columns=PANEL), {m: m for m in PANEL}, [], 'human')
    assert empty.loc[0, 'suggested_type'] == ''


def test_cell_types_with_the_same_profile_are_suggested_together():
    database = [{'cell_type': name, 'species': 'human', 'positive': ['CD3', 'CD4', extra], 'negative': ['CD8'],
                 'gate_parent': ''} for name, extra in (('First', 'IL-4'), ('Second', 'IL-17'))]
    result = _suggest([[1, 1, 0, 0, 0, 0, 0, .5, .8, .9, .1, .5, 0]], database)
    assert result.loc[0, 'suggested_type'] == 'CD3+ CD4+ CD8-: First / Second'
    assert set(result.loc[0, 'separated_by'].split(', ')) == {'IL-4', 'IL-17'}


def test_a_marker_without_data_in_one_cluster_is_left_out_there():
    full = [1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, .9, 0]
    gap = list(full)
    gap[PANEL.index('HLA-DR')] = np.nan
    result = _suggest([full, gap])
    assert result.loc[0, 'suggested_type'] == result.loc[1, 'suggested_type'] == 'Naïve CD8 Tconv'


def test_mouse_uses_the_mouse_table():
    database = _database('mouse')
    expected, _weight = dx.expected_fractions(database, ['CD44'], 'mouse')
    i = [e['cell_type'] for e in database].index('CD8')
    assert expected[i, 0] == pytest.approx(marker_expression('mouse')['CD8']['cd44']['percent'] / 100)


def test_threshold_for_counting_positive_cells():
    rng = np.random.default_rng(0)
    split = {0: rng.normal(.2, .03, 500), 1: rng.normal(.8, .03, 500)}
    everywhere = {0: rng.normal(.6, .03, 500), 1: rng.normal(.8, .03, 500)}
    pooled = {'split': split, 'everywhere': everywhere, 'absent': {0: split[0]}, 'no control': split}
    unstained = {'split': .2, 'everywhere': .3, 'absent': .4}
    otsu = {'split': .5, 'everywhere': .7, 'absent': .2, 'no control': .5}
    assert dx.positivity_thresholds(pooled, unstained, otsu) == {
        'split': .5, 'everywhere': .3, 'absent': .4, 'no control': .5}
