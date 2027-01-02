"""Simple Stats gives the window back when its calculation cannot be set up."""
import pytest

from honeychrome.controller import Controller
from honeychrome.controller_components.job_gate import acquire_job
from honeychrome.view_components import statistical_plotter
from honeychrome.view_components.event_bus import EventBus
from honeychrome.view_components.statistical_plotter import StatisticalComparisonWidget

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')


@pytest.fixture
def widget(qtbot, tmp_path, monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError('cannot set up the calculation')

    monkeypatch.setattr(statistical_plotter, 'StatisticsCalculator', fail)
    controller = Controller()
    controller.new_experiment(tmp_path / 'exp')
    widget = StatisticalComparisonWidget(EventBus(), controller)
    qtbot.addWidget(widget)
    return widget


def _assert_free(widget):
    assert widget.isEnabled()
    token = acquire_job(widget.controller, 'Another job')
    assert token is not None
    token.release()


def test_refresh_leaves_the_page_enabled_and_other_jobs_free(widget):
    messages = []
    widget.bus.statusMessage.connect(messages.append)
    with pytest.raises(RuntimeError):
        widget.refresh_statistical_comparisons()
    _assert_free(widget)
    assert messages == ['Statistics failed: cannot set up the calculation']


def test_a_comparison_that_could_not_start_is_not_kept(widget):
    widget.folders = ['Raw']
    widget.sample_set_combo.clear()
    widget.sample_set_combo.addItems(['Select Sample Set:', 'All Samples'])
    widget.sample_set_combo.setCurrentIndex(1)
    before = list(widget.controller.experiment.statistics)
    with pytest.raises(RuntimeError):
        widget.create_statistical_comparison()
    assert widget.controller.experiment.statistics == before
    _assert_free(widget)
