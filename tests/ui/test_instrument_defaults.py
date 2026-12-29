"""Instrument Configuration offers the default height channel when none has been saved."""
from PySide6.QtCore import QSettings

from honeychrome.view_components import configuration_dialogs


def test_default_height_channel_is_selected_and_saved(qtbot, tmp_path, monkeypatch):
    saved = QSettings(str(tmp_path / 'instrument.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr(configuration_dialogs, 'QSettings', lambda *_args: saved)
    monkeypatch.setattr(configuration_dialogs, 'height_channels', ['FSC'])
    dialog = configuration_dialogs.InstrumentConfigDialog()
    qtbot.addWidget(dialog)
    assert dialog.height_channel_combo.currentText() == 'FSC'
    dialog.save_settings()
    assert saved.value('height_channel') == 'FSC'
