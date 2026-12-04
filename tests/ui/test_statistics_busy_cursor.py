"""Simple Stats calculates on its own thread; the window, on the main thread, shows the busy cursor meanwhile."""
import threading

import pytest
from PySide6.QtWidgets import QApplication

from honeychrome.controller import Controller
from honeychrome.controller_components.job_gate import acquire_job
from honeychrome.controller_components.statistical_controller import StatisticsCalculator
from honeychrome.view_components.event_bus import EventBus
from honeychrome.view_components.statistical_plotter import StatisticalComparisonWidget

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')


def _on_main_thread():
    return threading.current_thread() is threading.main_thread()


def test_simple_stats_change_the_cursor_on_the_main_thread_only(qtbot, tmp_path, monkeypatch):
    cursor_calls, calculated = [], []
    for name in ('setOverrideCursor', 'restoreOverrideCursor'):
        def record(*args, _name=name, _original=getattr(QApplication, name)):
            cursor_calls.append((_name, _on_main_thread()))
            return _original(*args)
        monkeypatch.setattr(QApplication, name, record)

    def calculate(self):
        calculated.append((_on_main_thread(), QApplication.overrideCursor() is not None))
        self.finished.emit()

    monkeypatch.setattr(StatisticsCalculator, '_calculate', calculate)
    controller = Controller()
    controller.new_experiment(tmp_path / 'exp')
    widget = StatisticalComparisonWidget(EventBus(), controller)
    qtbot.addWidget(widget)

    widget._start_statistics(acquire_job(controller, 'Simple Stats'))
    qtbot.waitUntil(widget.isEnabled, timeout=5000)

    assert calculated == [(False, True)]
    assert cursor_calls == [('setOverrideCursor', True), ('restoreOverrideCursor', True)]
    assert QApplication.overrideCursor() is None
