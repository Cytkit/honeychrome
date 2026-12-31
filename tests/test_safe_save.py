"""Saving an experiment where its file cannot be replaced, or not written at all."""
import json
import os

import pytest

from honeychrome import experiment_model
from honeychrome.controller import Controller
from honeychrome.experiment_model import safe_save
from honeychrome.view_components.event_bus import EventBus

pytestmark = pytest.mark.filterwarnings('ignore:No events bus connected')


@pytest.fixture
def no_replace(monkeypatch):
    """A network folder that allows writing to a file but not replacing it."""
    def refuse(_src, _dst):
        raise PermissionError(13, 'Access is denied')
    monkeypatch.setattr(experiment_model.os, 'replace', refuse)
    monkeypatch.setattr(experiment_model.time, 'sleep', lambda _s: None)


def refuse_writing_to(monkeypatch, path):
    def guarded_open(file, *args, **kwargs):
        if str(file) == str(path):
            raise PermissionError(13, 'Access is denied')
        return open(file, *args, **kwargs)
    monkeypatch.setattr(experiment_model, 'open', guarded_open, raising=False)


def test_a_file_that_cannot_be_replaced_is_written_directly(tmp_path, no_replace):
    path = tmp_path / 'a.kit'
    path.write_text('old and longer content')
    assert safe_save('new', str(path))
    assert path.read_text() == 'new'
    assert os.listdir(tmp_path) == ['a.kit']


def test_a_file_that_cannot_be_written_keeps_the_new_content_beside_it(tmp_path, no_replace, monkeypatch):
    path = tmp_path / 'a.kit'
    path.write_text('old')
    refuse_writing_to(monkeypatch, path)
    assert not safe_save('new', str(path))
    assert path.read_text() == 'old'
    assert [p.read_text() for p in tmp_path.glob('a.kit.*.tmp')] == ['new']


def test_a_failed_autosave_is_reported_once_until_a_save_succeeds(qtbot, tmp_path, no_replace, monkeypatch):
    controller = Controller()
    controller.new_experiment(tmp_path / 'exp')
    controller.bus = EventBus()
    warnings, statuses = [], []
    controller.bus.warningMessage.connect(warnings.append)
    controller.bus.statusMessage.connect(statuses.append)
    with monkeypatch.context() as m:
        refuse_writing_to(m, tmp_path / 'exp.kit')
        controller.save_experiment()
        controller.save_experiment()
    qtbot.wait(150)
    assert len(warnings) == 1 and 'exp.kit' in warnings[0]
    assert not any(s.startswith('Autosaved') for s in statuses)

    controller.save_experiment()
    qtbot.waitUntil(lambda: any(s.startswith('Autosaved') for s in statuses))
    assert json.loads((tmp_path / 'exp.kit').read_text())['experiment_id'] == controller.experiment.experiment_id
