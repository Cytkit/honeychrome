'''
Honeychrome - open source cytometry data acquisition and analysis software
'''

# from honeychrome.tools import DepthFinder # debug module imports here

import faulthandler
import os
import sys
import threading
from pathlib import Path
import platform
import shutil

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication
import multiprocessing as mp
from multiprocessing import shared_memory, Lock
import numpy as np

from honeychrome import __version__
from honeychrome.settings import experiments_folder, send_debug_data, detailed_log
from honeychrome.settings import q_settings as q_settings_app_config
from honeychrome.settings import appearance as appearance_default

current_file_path = Path(__file__).resolve()

'''
Instrument Communicator:
-Connects to instrument
-Configures instrument
-Listens for start event
-Listens for stop event
'''
from honeychrome.instrument_communicator import Instrument

'''
Trace Analyser:
-Listens for start event
-Consumes cached traces
-Calculates peak height, area, width (according to settings) and adds to events cache 
-Copies latest trace with peak measurements
-Signals when new events chunk is ready
'''
from honeychrome.trace_analyst import TraceAnalyser


'''
Controller:
-Initialises Experiment Model
-Creates new experiment
-Loads saved experiment
-Loads sample
-Creates live sample and carries out live analysis
-Sends and receives signals to GUI
'''
from honeychrome.controller import Controller

'''
View:
-Creates GUI widgets
-Serves and updates data from controller
--sample list
--settings
--plots
--histograms
--gates
--spectral model
--instrument control
--oscilloscope
'''
from honeychrome.view import View, logo_icon

import logging
import logging.handlers
import re
import warnings
import uuid
import sentry_sdk
from sentry_sdk.integrations.logging import LoggingIntegration

LOG_MAX_BYTES = 10 * 1024 ** 2   # honeychrome.log is rotated at this size
LOG_BACKUPS = 3                   # honeychrome.log.1 to .3 are kept
CRASH_LOG_MAX_BYTES = 1024 ** 2   # crash.log is started afresh beyond this size


def setup_logging(log_file, detailed=False):
    """Set up logging to the console and to *log_file*, and capture all output.

    The file is rotated at LOG_MAX_BYTES with LOG_BACKUPS older copies, so
    the log never takes more than about 40 MB. It records INFO and above, and
    DEBUG as well when *detailed* (App Configuration, "Detailed log")."""

    # Create logger
    logger = logging.getLogger()
    # logger = logging.getLogger(__name__)  # Only logs from this file
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # Console handler. A Windows console's code page (cp1252) cannot encode
    # every character a message holds (Δ, µ, ±); write those as escapes
    # rather than failing the record. The log file is UTF-8.
    if sys.stdout is not None and hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(errors='backslashreplace')
        except (ValueError, OSError):
            pass
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # File handler
    file_handler = logging.handlers.RotatingFileHandler(log_file, maxBytes=LOG_MAX_BYTES,
                                                        backupCount=LOG_BACKUPS, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG if detailed else logging.INFO)
    file_handler.setFormatter(formatter)

    # Add handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    # Silence specific libraries
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('numba').setLevel(logging.WARNING)
    logging.getLogger('openTSNE').setLevel(logging.WARNING)
    logging.getLogger('honeychrome.controller_components.label_matching').setLevel(logging.INFO)
    # logging.getLogger('PIL').setLevel(logging.WARNING)  # Often useful to block PIL too

    # Redirect warnings module to logging
    logging.captureWarnings(True)
    warnings.simplefilter("default")  # ensure warnings fire

    # Capture uncaught exceptions
    def handle_exception(exc_type, exc_value, exc_traceback):
        logger.error("Uncaught exception",
                     exc_info=(exc_type, exc_value, exc_traceback))
    sys.excepthook = handle_exception

    return logger


def open_crash_log(path):
    """crash.log for appending (started afresh beyond CRASH_LOG_MAX_BYTES), or None.

    It is kept apart from honeychrome.log, which is rotated: on Windows a file
    held open by a second handle cannot be renamed."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = 'w' if path.exists() and path.stat().st_size > CRASH_LOG_MAX_BYTES else 'a'
        return open(path, mode, encoding='utf-8', buffering=1)
    except OSError:
        return None


def redirect_missing_std_streams(crash_log):
    """In the packaged Windows app there is no console, so sys.stdout and sys.stderr are None.
    Child processes then fail while reporting an error and the real error is lost. Send
    stderr to *crash_log* and stdout to the null device so errors are recorded."""
    if sys.stderr is None:
        sys.stderr = crash_log if crash_log is not None else open(os.devnull, 'w')
    if sys.stdout is None:
        sys.stdout = open(os.devnull, 'w')


def configure_multiprocessing():
    # Running as PyInstaller executable
    mp.freeze_support()  # Required for Windows
    # On Unix systems, also need:
    if os.name == 'posix':
        mp.set_start_method('spawn', force=True)
    # if getattr(sys, 'frozen', False):
    #     # Running as PyInstaller executable
    #     mp.freeze_support()  # Required for Windows
    #     # On Unix systems, also need:
    #     if os.name == 'posix':
    #         mp.set_start_method('spawn', force=True)

_HOME_PATH_PATTERN = re.compile(r'(?i)([A-Z]:\\{1,2}Users\\{1,2}|/Users/|/home/)[^\\/\'"\s]+')
_DATA_FILE_PATTERN = re.compile(r'(?i)[^\\/\'"\s:]+\.(fcs|kc|csv|tsv|xlsx|xls|wsp|xml|json|h5|hdf5|parquet)\b')

def _scrub_paths(value):
    # replace the user-name part of home-folder paths and the names of data files anywhere in the event
    if isinstance(value, str):
        value = _HOME_PATH_PATTERN.sub(r'\1~', value)
        return _DATA_FILE_PATTERN.sub(r'<file>.\1', value)
    if isinstance(value, dict):
        return {k: _scrub_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_paths(v) for v in value]
    return value

def _sentry_before_send(event, hint):
    exc_info = hint.get('exc_info')
    if exc_info and issubclass(exc_info[0], KeyboardInterrupt):
        return None
    event.pop('server_name', None)
    return _scrub_paths(event)

def get_install_id():
    """Return a random identifier for this installation, created on first launch and stored in the app settings.

    It contains no information about the user or the computer and is used only to count launches per installation.
    """
    install_id = q_settings_app_config.value("install_id", "", type=str)
    if not install_id:
        install_id = uuid.uuid4().hex
        q_settings_app_config.setValue("install_id", install_id)
    return install_id

def init_sentry(install_id):
    try:

        sentry_logging = LoggingIntegration(
            level=logging.WARNING,  # Send WARNING and above as breadcrumbs (context)
            event_level=logging.ERROR  # Actually send ERROR and above as alerts
        )
        # Anonymous reporting: no default personal data, no machine name, and no local variable values in stack frames
        sentry_sdk.init(dsn="https://c99858ad29b86e3c551978e9b72c7724@o4511334133334016.ingest.de.sentry.io/4511334139887696",
                        shutdown_timeout=1,
                        integrations=[sentry_logging],
                        release=f"honeychrome@{__version__}",
                        environment='production' if getattr(sys, 'frozen', False) else 'development',
                        before_send=_sentry_before_send,
                        send_default_pii=False,
                        include_local_variables=False,
                        server_name='')
        sentry_sdk.set_user({"id": install_id})
        sentry_sdk.set_tag("os_name", platform.system())
        sentry_sdk.set_tag("os_release", platform.release())
        sentry_sdk.set_tag("os_version", platform.version())


        sentry_sdk.metrics.count("honeychrome.launch", 1,
            attributes={"version": __version__, "platform": sys.platform, "install_id": install_id})
    except Exception:
        pass  # Sentry must never crash or stall the app


def main():
    crash_log = open_crash_log(Path.home() / experiments_folder / 'crash.log')
    redirect_missing_std_streams(crash_log)

    # A crash in compiled code (Qt, numpy or a compiled kernel) ends the process without a
    # Python traceback. faulthandler writes the stack of every thread to crash.log instead.
    try:
        if crash_log is not None:
            faulthandler.enable(file=crash_log, all_threads=True)
    except (OSError, ValueError):
        pass

    traces_cache_shm = None
    events_cache_shm = None
    instrument = None
    trace_analyser = None
    listener = None

    try:
        # configure_multiprocessing()

        # create experiments directory and plugins directory
        experiment_path = Path.home() / experiments_folder
        experiment_path.mkdir(parents=True, exist_ok=True)
        plugins_path = experiment_path / 'plugins'
        plugins_path.mkdir(parents=True, exist_ok=True)

        # copy plugin templates if they do not already exist in experiments/plugins folder
        meipass = getattr(sys, '_MEIPASS', None)
        if not meipass:
            template_plugins_path = current_file_path.parent / "plugin_templates"
            for template in template_plugins_path.glob("*_tab.py"):
                destination = plugins_path / template.name
                if not destination.exists():
                    shutil.copy2(template, destination)

        logger = setup_logging(Path.home() / experiments_folder / 'honeychrome.log',
                           q_settings_app_config.value("detailed_log", detailed_log, type=bool))

        # # Log messages at different levels
        # logger.debug("Debug message")  # Only to file
        # logger.info("Info message")  # To both console and file
        # logger.warning("Warning message")
        # logger.error("Error message")

        # send debug data if setting is on
        if q_settings_app_config.value("send_debug_data", send_debug_data, type=bool):
            threading.Thread(target=init_sentry, args=(get_install_id(),), daemon=True).start()

            # # Test sentry
            # try:
            #     division_by_zero = 1 / 0
            # except Exception as e:
            #     # Manually send the caught exception to Sentry
            #     sentry_sdk.capture_exception(e)

        '''
        define objects for communication between processes
        '''
        from honeychrome.settings import traces_cache_size, traces_cache_dtype
        from honeychrome.settings import max_events_in_cache, n_channels_per_event
        import honeychrome.settings as settings

        # Allocate shared memory block, plus head and tail indices
        traces_cache_shm = shared_memory.SharedMemory(create=True, size=traces_cache_size * np.dtype(traces_cache_dtype).itemsize)
        traces_cache_lock = Lock()
        index_head_traces_cache = mp.Value('i', 0)
        index_tail_traces_cache = mp.Value('i', 0)

        events_cache_shm = shared_memory.SharedMemory(create=True,
                                                      size=max_events_in_cache * n_channels_per_event * np.dtype(np.int64).itemsize)
        events_cache_lock = Lock()
        index_head_events_cache = mp.Value('i', 0)
        index_tail_events_cache = mp.Value('i', 0)

        # oscilloscope traces
        oscilloscope_traces_queue = mp.Queue()
        # command pipes
        pipe_experiment_instrument_e, pipe_experiment_instrument_i = mp.Pipe()
        pipe_experiment_analyser_e, pipe_experiment_analyser_a = mp.Pipe()
        # logging queue
        logging_queue = mp.Queue()
        # Set up listener in the main process
        listener = logging.handlers.QueueListener(logging_queue, logging.StreamHandler(), respect_handler_level=True)
        listener.start()

        '''
        start instrument driver
        '''
        instrument = Instrument(
            use_dummy_instrument=settings.use_dummy_instrument_retrieved,
            traces_cache_name=traces_cache_shm.name,
            traces_cache_lock=traces_cache_lock,
            index_head_traces_cache=index_head_traces_cache,
            index_tail_traces_cache=index_tail_traces_cache,
            pipe_connection=pipe_experiment_instrument_i,
            logging_queue=logging_queue
        )
        instrument.start()

        '''
        start trace analyser
        '''
        trace_analyser = TraceAnalyser(
            traces_cache_name=traces_cache_shm.name,
            traces_cache_lock=traces_cache_lock,
            index_head_traces_cache=index_head_traces_cache,
            index_tail_traces_cache=index_tail_traces_cache,
            events_cache_name=events_cache_shm.name,
            events_cache_lock=events_cache_lock,
            index_head_events_cache=index_head_events_cache,
            index_tail_events_cache=index_tail_events_cache,
            oscilloscope_traces_queue=oscilloscope_traces_queue,
            pipe_connection=pipe_experiment_analyser_a,
            logging_queue=logging_queue
        )
        trace_analyser.start()

        '''
        start controller
        '''
        controller = Controller(
                events_cache_name=events_cache_shm.name,
                events_cache_lock=events_cache_lock,
                index_head_events_cache=index_head_events_cache,
                index_tail_events_cache=index_tail_events_cache,
                oscilloscope_traces_queue=oscilloscope_traces_queue,
                pipe_connection_instrument=pipe_experiment_instrument_e,
                pipe_connection_analyser=pipe_experiment_analyser_e)

        '''
        start application and view
        '''
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
        app = QApplication(sys.argv)

        if sys.platform == 'win32':
            import ctypes
            myappid = f'honeychrome.cytometry.v{__version__}'
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)

        # Use Fusion style (works consistently across platforms)
        app.setStyle("Fusion")
        # Light, dark or the system's appearance (App Configuration), before any
        # window or plot reads the palette.
        from honeychrome.view_components.appearance import apply_appearance
        apply_appearance(app, str(q_settings_app_config.value("appearance", appearance_default)))
        # In dark mode on Windows, Qt gives check boxes and radio buttons their
        # own palette that fills the box with the system accent colour, ticked or
        # not. Give them the application palette instead, so the box matches the
        # background behind it and looks the same on every platform.
        for widget_class in ("QCheckBox", "QRadioButton"):
            app.setPalette(app.palette(), widget_class)
        # Ensure consistent rounding of fractional scaling factors
        os.environ["QT_SCALE_FACTOR_ROUNDING_POLICY"] = "PassThrough"

        # app.setWindowIcon(QIcon(str(Path(__file__).resolve().parent / 'view_components' / 'assets' / 'cytkit_web_logo.ico')))
        app.setWindowIcon(QIcon(logo_icon))
        app.setDesktopFileName("honeychrome")

        # # debug space usage by highlighting
        # app.setStyleSheet("""
        #     QMainWindow {
        #         background-color: Maroon;
        #     }
        #     QWidget {
        #             /* This background covers the Padding and Content area */
        #             background-color: Indigo;
        #     }
        #     QWidget {
        #         border: 1px solid green;
        #     }
        #     QFrame, QGroupBox {
        #         background-color: Goldenrod;
        #         border: 1px solid blue;
        #     }
        #     QScrollBar {
        #         background: DarkOliveGreen; border: 1px solid red;
        #     }
        # """)

        view = View(
            controller=controller
        )
        controller.bus = view.bus # connect signals coming from controller

        '''
        start QT application
        '''
        logger.info('***** Started Honeychrome *****')
        exit_code = app.exec()

        # end processes, free memory
        logger.info('***** Quitting Honeychrome *****')

        controller.quit_instrument_quit_analyser()
        trace_analyser.join()
        instrument.join()
    finally:
        if instrument is not None:
            instrument.join(timeout=5)
            if instrument.is_alive():
                instrument.terminate();
                instrument.join()
        if trace_analyser is not None:
            trace_analyser.join(timeout=5)
            if trace_analyser.is_alive():
                trace_analyser.terminate();
                trace_analyser.join()
        if traces_cache_shm is not None:
            traces_cache_shm.close()
            try:
                traces_cache_shm.unlink()
            except FileNotFoundError:
                pass
        if events_cache_shm is not None:
            events_cache_shm.close()
            try:
                events_cache_shm.unlink()
            except FileNotFoundError:
                pass
        listener.stop()

    sys.exit(exit_code)

if __name__ == '__main__':
    main()