"""Import Markers in the Spectral Model Editor."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

from honeychrome.controller import Controller
from honeychrome.view_components import marker_import_dialog as mid
from honeychrome.view_components.event_bus import EventBus
from honeychrome.view_components.spectral_model_editor import COLUMNS, SpectralControlsEditor

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')


@pytest.fixture
def editor(qtbot, tmp_path):
    controller = Controller()
    bus = EventBus()
    controller.bus = bus
    controller.new_experiment(tmp_path / 'exp')
    controller.experiment.process['spectral_model'].extend(
        {'label': label, 'antigen': antigen, 'control_type': 'Channel Assignment', 'gate_channel': channel}
        for label, antigen, channel in (('PE', '', 'B1-A'), ('APC', 'CD19', 'B2-A'), ('BV421', 'CD3', 'B3-A')))
    editor = SpectralControlsEditor(bus, controller)
    qtbot.addWidget(editor)
    return editor


@pytest.fixture
def panel(tmp_path, monkeypatch):
    path = tmp_path / 'panel.csv'
    path.write_text('Marker,Fluorophore\nCD279,PE\nCD8a,APC\nFoo,BUV395\n')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: (str(path), ''))
    return path


def antigens(editor):
    return {c['label']: c['antigen'] for c in editor.controller.experiment.process['spectral_model']}


def review(monkeypatch, action, answer=QDialog.Accepted):
    def run(dialog):
        action(dialog)
        return answer
    monkeypatch.setattr(mid.MarkerImportDialog, 'exec', run)


def test_markers_are_filled_in_standardized_by_default(editor, panel, monkeypatch, qtbot):
    review(monkeypatch, lambda d: None)
    pnn_labels = {'PE': 'PE', 'APC': 'CD19 APC', 'BV421': 'CD3 BV421', 'FSC-A': 'FSC-A'}
    editor.controller.data_for_cytometry_plots_unmixed['pnn_labels'] = pnn_labels
    with qtbot.waitSignals([editor.bus.channelLabelsChanged, editor.bus.autoSaveRequested]):
        editor.import_markers_btn.click()
    assert antigens(editor) == {'PE': 'PD-1', 'APC': 'CD8', 'BV421': 'CD3'}
    assert pnn_labels == {'PE': 'PD-1 PE', 'APC': 'CD8 APC', 'BV421': 'CD3 BV421', 'FSC-A': 'FSC-A'}
    assert editor.model.index(0, COLUMNS.index('antigen')).data() == 'PD-1'


def test_names_as_written_edited_and_left_out(editor, panel, monkeypatch):
    def action(dialog):
        dialog.table.item(1, mid.NEW_MARKER).setText('My CD8')
        dialog.standardize_checkbox.setChecked(False)
        assert dialog.markers() == {'PE': 'CD279', 'APC': 'My CD8'}
        dialog.table.item(0, mid.CONTROL).setCheckState(Qt.Unchecked)
        assert 'BUV395' in dialog.notes.text()
    review(monkeypatch, action)
    editor.import_markers()
    assert antigens(editor) == {'PE': '', 'APC': 'My CD8', 'BV421': 'CD3'}


def test_cancel_changes_nothing(editor, panel, monkeypatch):
    review(monkeypatch, lambda d: None, QDialog.Rejected)
    editor.import_markers()
    assert antigens(editor) == {'PE': '', 'APC': 'CD19', 'BV421': 'CD3'}


def test_wrong_column_can_be_corrected(editor, panel, monkeypatch):
    def action(dialog):
        dialog.fluorophore_combo.setCurrentIndex(0)
        assert not dialog.ok_button.isEnabled()
        dialog.fluorophore_combo.setCurrentIndex(1)
        assert dialog.ok_button.isEnabled()
    review(monkeypatch, action)
    editor.import_markers()
    assert antigens(editor)['PE'] == 'PD-1'


def test_without_controls_or_with_an_unusable_file(editor, panel, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **k: shown.append(a[2]))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **k: shown.append(a[2]))
    panel.write_text('')
    editor.import_markers()
    editor.controller.experiment.process['spectral_model'].clear()
    editor.import_markers()
    assert 'holds no table' in shown[0] and 'no controls' in shown[1]
