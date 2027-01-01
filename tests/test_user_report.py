"""Problem reports: what is put in them, and how sending succeeds or fails."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from honeychrome.controller_components import user_report as ur


@pytest.fixture
def server(monkeypatch):
    """A local stand-in for Sentry that records what it receives."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        status = 200

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            received.append((self.path, dict(self.headers), body))
            self.send_response(self.status)
            self.end_headers()
            self.wfile.write(b'{}')

        def log_message(self, *args):
            pass

    httpd = HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv('NO_PROXY', '127.0.0.1')
    monkeypatch.setattr(ur, 'SENTRY_DSN', f'http://key@127.0.0.1:{httpd.server_port}/7')
    yield Handler, received
    httpd.shutdown()
    httpd.server_close()


def _event(body: bytes) -> dict:
    return json.loads(body.split(b'\n')[2])


def test_report_is_received_as_written(server):
    _, received = server
    ur.send_report(ur.UserReport(kind=ur.PROBLEM, description='The plot is blank', where='Raw Data › plot',
                                 log_text='line 1\nline 2', email='a@b.org', screenshot_png=b'\x89PNG data'))
    path, headers, body = received[0]
    assert path == '/api/7/envelope/'
    assert 'sentry_key=key' in headers['X-Sentry-Auth']
    event = _event(body)
    assert event['message']['formatted'] == 'Problem report: The plot is blank'
    assert event['extra']['where'] == 'Raw Data › plot'
    assert event['extra']['recent_warnings'] == ['line 1', 'line 2']
    assert event['user'] == {'email': 'a@b.org'}
    assert b'\x89PNG data' in body and b'screenshot.png' in body


def test_report_without_email_names_nobody(server):
    _, received = server
    ur.send_report(ur.UserReport(kind=ur.CHANGE_REQUEST, description='Bigger buttons'))
    event = _event(received[0][2])
    assert 'user' not in event and 'server_name' not in event
    assert event['tags']['report_type'] == 'change request'
    assert b'screenshot' not in received[0][2]


@pytest.mark.parametrize('status, words', [(429, 'busy'), (400, 'code 400')])
def test_refused_report_raises(server, status, words):
    handler, _ = server
    handler.status = status
    with pytest.raises(ur.ReportError, match=words):
        ur.send_report(ur.UserReport(kind=ur.PROBLEM, description='x'))


def test_no_connection_raises(monkeypatch):
    monkeypatch.setenv('NO_PROXY', '127.0.0.1')
    monkeypatch.setattr(ur, 'SENTRY_DSN', 'http://key@127.0.0.1:9/7')
    with pytest.raises(ur.ReportError, match='internet connection'):
        ur.send_report(ur.UserReport(kind=ur.PROBLEM, description='x'))


def test_recent_warnings_keeps_only_this_sessions_warnings(tmp_path):
    stamp = '2026-01-01 10:00:00,000'
    log = tmp_path / 'honeychrome.log'
    log.write_text('\n'.join([
        f'{stamp} - ERROR - from an earlier session',
        f'{stamp} - INFO - ***** Started Honeychrome *****',
        f'{stamp} - INFO - Loading sample Patient07',
        f'{stamp} - ERROR - Could not open /Users/anna/Experiments/Patient07.fcs',
        'Traceback (most recent call last):',
        'ValueError: bad file',
        f'{stamp} - INFO - Loading sample Patient08']), encoding='utf-8')
    text = ur.recent_warnings(log)
    assert text.splitlines() == [f'{stamp} - ERROR - Could not open /Users/~/Experiments/<file>.fcs',
                                 'Traceback (most recent call last):', 'ValueError: bad file']


def test_missing_log_gives_no_text(tmp_path):
    assert ur.recent_warnings(tmp_path / 'none.log') == ''
