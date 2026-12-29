from PySide6.QtWidgets import (QApplication, QCommandLinkButton, QDialog, QDialogButtonBox, QFileDialog, QLabel,
                               QVBoxLayout)
from pathlib import Path
import sys

from honeychrome.settings import experiments_folder, file_extension
base_directory = str(Path.home() / experiments_folder)


class NewExperimentDialog(QDialog):
    """Asks how a new experiment starts; the choice sets experiment_type and import_files."""

    CHOICES = (  # title, description, experiment type, open the Import FCS Files dialog
        ('Acquisition from an Instrument',
         'Acquire samples on a compatible instrument.',
         'raw', False),
        ('Import Raw Data',
         'Import FCS files from a conventional or spectral cytometer. You will unmix or compensate them '
         'with single-stain controls in Honeychrome.',
         'raw', True),
        ('Import Unmixed Data',
         'Import FCS files of unmixed spectral data, or conventional data whose channels are labelled with '
         'your fluorophores. You can still fine-tune the compensation, but single-stain controls are not used.',
         'unmixed', True),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('New Experiment')
        self.setMinimumWidth(560)
        self.experiment_type = None
        self.import_files = False

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('How will this experiment start?'))
        for title, description, experiment_type, import_files in self.CHOICES:
            button = QCommandLinkButton(title, description)
            button.clicked.connect(lambda _checked=False, t=experiment_type, i=import_files: self._choose(t, i))
            layout.addWidget(button)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _choose(self, experiment_type, import_files):
        self.experiment_type = experiment_type
        self.import_files = import_files
        self.accept()


class NewFileDialog(QFileDialog):
    def __init__(self, parent=None):
        super().__init__(parent, "New Experiment Name", base_directory, "Experiment File (*.kit);;All Files (*)")
        self.setAcceptMode(QFileDialog.AcceptSave)
        self.setFileMode(QFileDialog.AnyFile)
        self.setOption(QFileDialog.DontConfirmOverwrite, True)  # checked by new_experiment_file_problem


def new_experiment_file_problem(path):
    """Why *path*, with the .kit suffix the experiment file gets, cannot be a new experiment; None if it can.

    Checked after the save panel has closed: a native panel kept open from accept() blocks the app.
    """
    path = Path(path).expanduser().with_suffix('.kit')
    if not path.stem.strip():
        return 'Filename cannot be empty.'
    invalid_chars = set(r'\/:*?"<>|')
    if any(c in invalid_chars for c in path.name):
        return f'Filename contains invalid characters: {invalid_chars}'
    if path.exists():
        return f"The file '{path.name}' already exists.\nPlease choose another name."
    return None


if __name__ == "__main__":
    app = QApplication(sys.argv)

    dlg = NewFileDialog()

    if dlg.exec():
        result_path = Path(dlg.selectedFiles()[0])
        print("Approved path:", result_path)

    sys.exit(0)
