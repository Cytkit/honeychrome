"""Reading fluorophore and marker lists from spreadsheets, and matching them to controls."""
import zipfile

import pytest

from honeychrome.controller_components import marker_table as mt

LABELS = ['BV421', 'PE', 'PE-Cy7', 'APC', 'APC-Fire 750', 'PE-Dazzle 594', 'PerCP-Cy5.5', 'FITC', 'LIVE DEAD Blue']


def write_xlsx(path, sheets):
    """A minimal workbook: shared strings on the first sheet, inline strings on the others."""
    main = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    relations = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    shared = []
    with zipfile.ZipFile(path, 'w') as archive:
        for n, rows in enumerate(sheets.values(), 1):
            body = ''
            for r, row in enumerate(rows, 1):
                cells = ''
                for c, value in enumerate(row):
                    if value is None:
                        continue   # spreadsheets leave empty cells out of the file
                    reference = f'{chr(65 + c)}{r}'
                    if n == 1:
                        shared.append(value)
                        cells += f'<c r="{reference}" t="s"><v>{len(shared) - 1}</v></c>'
                    else:
                        cells += f'<c r="{reference}" t="inlineStr"><is><t>{value}</t></is></c>'
                body += f'<row r="{r}">{cells}</row>'
            archive.writestr(f'xl/worksheets/sheet{n}.xml', f'<worksheet {main}><sheetData>{body}</sheetData></worksheet>')
        items = ''.join(f'<si><r><t>{s[:1]}</t></r><r><t>{s[1:]}</t></r></si>' for s in shared)
        archive.writestr('xl/sharedStrings.xml', f'<sst {main}>{items}</sst>')
        entries = ''.join(f'<sheet name="{name}" sheetId="{n}" r:id="rId{n}"/>' for n, name in enumerate(sheets, 1))
        archive.writestr('xl/workbook.xml', f'<workbook {main} xmlns:r="{relations}"><sheets>{entries}</sheets></workbook>')
        targets = ''.join(f'<Relationship Id="rId{n}" Target="worksheets/sheet{n}.xml"/>'
                          for n in range(1, len(sheets) + 1))
        archive.writestr('xl/_rels/workbook.xml.rels', f'<Relationships>{targets}</Relationships>')


def markers(rows, labels=LABELS, standardize=True):
    match = mt.match_markers(rows, mt.find_layout(rows), labels)
    return {a.label: a.marker(standardize) for a in match.assignments}


@pytest.mark.parametrize('written, dye', [
    ('Brilliant Violet 421™', 'BV421'), ('BV 421', 'BV421'), ('BV421-A', 'BV421'),
    ('PE/Cyanine7', 'PE-Cy7'), ('PE-Cyanine7', 'PE-Cy7'), ('PE/Cy7', 'PE-Cy7'), ('PE', 'PE'),
    ('PerCP/Cyanine5.5', 'PerCP-Cy5.5'), ('PE/Dazzle™ 594', 'PE-Dazzle 594'), ('APC/Fire 750', 'APC-Fire 750'),
    ('Alexa Fluor® 700', 'Alexa Fluor 700'), ('eF780', 'eFluor 780'), ('LIVE/DEAD Blue', 'LIVE DEAD Blue'),
    ('CD4/PE', 'PE'), ('CD45-PE-Cy7', 'PE-Cy7'),
    ('PE/XYZ', None), ('PE-XYZ', None), ('CD4', None),
])
def test_fluorophore_spellings(written, dye):
    assert mt.canonical_fluorophore(written) == dye


@pytest.mark.parametrize('written, marker', [
    ('CD279', 'PD-1'), ('CD127 (IL-7Ra)', 'CD127'), ('anti-human CD4', 'CD4'), ('TCRγδ', 'TCRgd'),
    ('CD3/CD19', 'CD3_CD19'), ('CTLA-4_BAFFR', 'CTLA-4_BAFFR'), ('CD16/32', 'CD16/32'), ('I-A/I-E', 'MHCII'),
    ('CD3_Foo_CD19', 'CD3_Foo_CD19'), ('TCRVa72_CD1c', 'TCRVa72_CD1c'),
    ('CD66a/c/e', None), ('CD4 (IgG2a/k)', 'CD4'), ('HLA-C', None), ('HLA-A,B,C', None), ('Foo', None),
])
def test_marker_names(written, marker):
    assert mt.standard_marker(written) == marker


def test_csv_with_a_title_and_other_columns(tmp_path):
    path = tmp_path / 'panel.csv'
    path.write_bytes('Panel 3;;;\nAntigen;Clone;Fluorochrome;Detector\nCD279;EH12;BV421;V1-A\n'
                     'CD4;RPA-T4;PE/Cyanine7;YG9-A\nFoo;x;PE;YG1-A\n;;APC;R1-A\nCD8;SK1;BUV395;UV2-A\n'
                     .encode('utf-8-sig'))
    rows = mt.read_sheets(path)['panel']
    layout = mt.find_layout(rows)
    assert (layout.header_row, layout.fluorophore_column, layout.marker_column) == (1, 2, 0)
    assert markers(rows) == {'BV421': 'PD-1', 'PE-Cy7': 'CD4', 'PE': 'Foo'}
    assert markers(rows, standardize=False)['BV421'] == 'CD279'
    match = mt.match_markers(rows, layout, LABELS)
    assert match.unmatched == ['BUV395']
    assert 'APC' in match.labels_without_marker


def test_no_header_row():
    assert markers([['CD4', 'PE'], ['CD8a', 'APC']]) == {'PE': 'CD4', 'APC': 'CD8'}


def test_marker_and_fluorophore_in_one_cell():
    rows = [['Antibody', 'Clone'], ['CD4 BV421', 'RPA-T4'], ['CD8-PE-Cy7', 'SK1'], ['PE anti-human CD279', 'EH12']]
    assert markers(rows) == {'BV421': 'CD4', 'PE-Cy7': 'CD8', 'PE': 'PD-1'}
    assert markers(rows, standardize=False) == {'BV421': 'CD4', 'PE-Cy7': 'CD8', 'PE': 'anti-human CD279'}


def test_two_markers_on_one_fluorophore():
    rows = [['Fluorophore', 'Marker'], ['PE', 'CD3'], ['R-PE', 'CD152'], ['PE', 'CD268'], ['PE', 'CD3']]
    assert markers(rows) == {'PE': 'CD3_CTLA-4_BAFFR'}


def test_labels_changed_by_hand():
    rows = [['Fluorophore', 'Marker'], ['My Dye', 'CD3'], ['PE', 'CD4'], ['APC', 'CD8']]
    labels = ['my dye', 'PE', 'PE beads', 'APC cells', 'APC beads']
    match = mt.match_markers(rows, mt.find_layout(rows), labels)
    assert {a.label: a.marker(True) for a in match.assignments} == {'my dye': 'CD3', 'PE': 'CD4'}
    assert match.ambiguous == {'APC': ['APC cells', 'APC beads']}


def test_dye_name_repeated_as_marker():
    rows = [['fluorophore', 'marker'], ['PE', 'PE'], ['BV421', 'Brilliant Violet 421'], ['APC', 'CD8']]
    assert markers(rows) == {'APC': 'CD8'}


def test_detector_channels_as_labels():
    rows = [['Channel', 'Marker'], ['FSC-A', 'FSC-A'], ['Time', 'Time'], ['B1-A', 'CD3'], ['B1-H', 'CD4']]
    match = mt.match_markers(rows, mt.find_layout(rows), ['B1-A', 'B2-A'])
    assert {a.label: a.marker(True) for a in match.assignments} == {'B1-A': 'CD3'}
    assert match.unmatched == ['B1-H']


def test_xlsx_sheets(tmp_path):
    path = tmp_path / 'panel.xlsx'
    write_xlsx(path, {'Notes': [['Panel for the spleen'], ['Lot', None, '7']],
                      'Panel': [[None, 'Target', 'Fluorophore'], [None, 'CD4', 'FITC'], ['x', 'CD8', 'PE']]})
    sheets = mt.read_sheets(path)
    assert sheets['Notes'] == [['Panel for the spleen'], ['Lot', '', '7']]
    assert mt.best_sheet(sheets) == 'Panel'
    assert markers(sheets['Panel']) == {'FITC': 'CD4', 'PE': 'CD8'}


@pytest.mark.parametrize('name, content', [('panel.xls', b'x'), ('panel.xlsx', b'not a zip'), ('panel.csv', b'\n,,\n')])
def test_unusable_files_say_why(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(mt.MarkerTableError, match=name):
        mt.read_sheets(path)
