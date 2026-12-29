"""Settings worked out when the app starts, on a machine with no saved configuration."""

import importlib.util

import PySide6.QtCore
import pytest

import honeychrome.settings


class _NothingSaved:
    """A QSettings with nothing in it, as after a fresh installation."""

    def __init__(self, *args):
        pass

    def value(self, key, default=None, type=None):
        return default

    def beginGroup(self, name):
        pass

    def endGroup(self):
        pass


@pytest.fixture
def fresh_installation(monkeypatch):
    """A separate copy of honeychrome.settings, read from an empty configuration."""
    monkeypatch.setattr(PySide6.QtCore, 'QSettings', _NothingSaved)
    spec = importlib.util.spec_from_file_location('fresh_installation_settings', honeychrome.settings.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_height_and_width_channels_default_to_fsc(fresh_installation):
    assert fresh_installation.height_channels == ['FSC']
    assert fresh_installation.width_channels == ['FSC']
    assert fresh_installation.event_channels_pnn[-2:] == ['FSC-H', 'FSC-W']
