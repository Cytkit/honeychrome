"""
Problem reports and change requests written by users, sent to the developers
through Sentry.

A report is sent only when the user presses Send, so it does not depend on the
"Send debug data" setting and does not use the global Sentry client. It carries
no installation identifier, so an email address given for a reply cannot be
linked to that installation's automatic error reports.
"""
import logging
import platform
import re
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests
from sentry_sdk.attachments import Attachment
from sentry_sdk.consts import EndpointType
from sentry_sdk.envelope import Envelope
from sentry_sdk.utils import Dsn

from honeychrome import __version__

logger = logging.getLogger(__name__)

SENTRY_DSN = ("https://c99858ad29b86e3c551978e9b72c7724@o4511334133334016.ingest.de.sentry.io/"
              "4511334139887696")
SEND_TIMEOUT_S = 20

PROBLEM = 'problem'
CHANGE_REQUEST = 'change request'

# Sentry cuts a message at 8192 characters
MAX_DESCRIPTION_CHARS = 6000

LOG_TAIL_BYTES = 256 * 1024
LOG_MAX_LINES = 40
LOG_MAX_LINE_CHARS = 300
SESSION_START_TEXT = '***** Started Honeychrome *****'
_LOG_RECORD = re.compile(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - (\w+) - ')

_HOME_PATH_PATTERN = re.compile(r'(?i)([A-Z]:\\{1,2}Users\\{1,2}|/Users/|/home/)[^\\/\'"\s]+')
_DATA_FILE_PATTERN = re.compile(r'(?i)[^\\/\'"\s:]+\.(fcs|kc|csv|tsv|xlsx|xls|wsp|xml|json|h5|hdf5|parquet)\b')


def scrub_paths(value):
    """Replace the user name in home-folder paths and the names of data files, anywhere in *value*."""
    if isinstance(value, str):
        value = _HOME_PATH_PATTERN.sub(r'\1~', value)
        return _DATA_FILE_PATTERN.sub(r'<file>.\1', value)
    if isinstance(value, dict):
        return {k: scrub_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_paths(v) for v in value]
    return value


class ReportError(Exception):
    """The report was not received; the message says why, in words for the user."""


@dataclass
class UserReport:
    """One report, holding exactly what the form showed the user."""
    kind: str
    description: str
    where: str = ''
    running_job: str = ''
    log_text: str = ''
    email: str = ''
    screenshot_png: bytes | None = None


def system_details() -> dict:
    """The version and platform details sent with every report."""
    return {
        'version': __version__,
        'system': f'{platform.system()} {platform.release()} ({platform.machine()})',
        'install': 'packaged app' if getattr(sys, 'frozen', False) else f'Python {platform.python_version()}',
    }


def recent_warnings(log_file: Path) -> str:
    """The latest warnings and errors of this session in *log_file*, with paths and file names removed.

    Routine lines are left out because they often name samples."""
    try:
        with open(log_file, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - LOG_TAIL_BYTES))
            text = f.read().decode('utf-8', errors='replace')
    except OSError:
        return ''
    kept = []
    keep = False
    for line in text.rpartition(SESSION_START_TEXT)[2].splitlines():
        record = _LOG_RECORD.match(line)
        if record:
            keep = record.group(1) in ('WARNING', 'ERROR', 'CRITICAL')
        if keep:
            kept.append(line[:LOG_MAX_LINE_CHARS])
    return scrub_paths('\n'.join(kept[-LOG_MAX_LINES:]))


def build_envelope(report: UserReport) -> Envelope:
    """The Sentry envelope for *report*: one event, plus the screenshot if there is one."""
    event_id = uuid.uuid4().hex
    details = system_details()
    title = 'Problem report' if report.kind == PROBLEM else 'Change request'
    event = {
        'event_id': event_id,
        'timestamp': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ'),
        'platform': 'python',
        'level': 'info',
        'logger': 'honeychrome.user_report',
        'message': {'formatted': f'{title}: {report.description[:MAX_DESCRIPTION_CHARS]}'},
        'release': f'honeychrome@{__version__}',
        'environment': 'production' if getattr(sys, 'frozen', False) else 'development',
        'tags': {'report_type': report.kind, 'os_name': platform.system()},
        # each report is its own issue, never merged with a similar one
        'fingerprint': [event_id],
        'extra': {
            'where': report.where,
            'system': details['system'],
            'install': details['install'],
            'running_job': report.running_job,
            'recent_warnings': report.log_text.splitlines(),
        },
    }
    if report.email:
        event['user'] = {'email': report.email}
    envelope = Envelope(headers={'event_id': event_id, 'dsn': SENTRY_DSN})
    envelope.add_event(event)
    if report.screenshot_png:
        envelope.add_item(Attachment(bytes=report.screenshot_png, filename='screenshot.png',
                                     content_type='image/png').to_envelope_item())
    return envelope


def send_report(report: UserReport) -> None:
    """Send *report* and return once Sentry has accepted it. Raises ReportError otherwise.

    Blocks on the network, so call it from a background thread."""
    auth = Dsn(SENTRY_DSN).to_auth('honeychrome.user_report')
    try:
        response = requests.post(
            auth.get_api_url(EndpointType.ENVELOPE),
            data=build_envelope(report).serialize(),
            headers={'Content-Type': 'application/x-sentry-envelope', 'X-Sentry-Auth': auth.to_header()},
            timeout=SEND_TIMEOUT_S)
    except requests.RequestException as e:
        logger.warning(f'User report not sent: {type(e).__name__}')
        raise ReportError('Honeychrome could not reach the reporting service. '
                          'Check the internet connection and try again.') from e
    if response.status_code == 429:
        raise ReportError('The reporting service is busy. Please try again later.')
    if not response.ok:
        logger.warning(f'User report not accepted: HTTP {response.status_code}')
        raise ReportError(f'The reporting service did not accept the report (code {response.status_code}).')
