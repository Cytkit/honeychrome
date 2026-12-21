from PySide6.QtWidgets import (QApplication, QCommandLinkButton, QDialog, QDialogButtonBox, QFileDialog, QLabel,
                               QMessageBox, QVBoxLayout)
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
        self.setOption(QFileDialog.DontConfirmOverwrite, True)  # we handle overwrite ourselves

    def accept(self):
        selected = self.selectedFiles()
        if not selected:
            return

        path = Path(selected[0]).expanduser()

        # Basic empty-string guard
        if not path.name.strip():
            QMessageBox.warning(self, "Invalid Name", "Filename cannot be empty.")
            return

        # Check for invalid characters (example for Windows + common restrictions)
        invalid_chars = set(r'\/:*?"<>|')
        if any(c in invalid_chars for c in path.name):
            QMessageBox.warning(self, "Invalid Name", f"Filename contains invalid characters: {invalid_chars}")
            return

        # Reject filenames that already exist
        if path.exists():
            QMessageBox.warning(self, "File Exists", f"The file '{path.name}' already exists.\nPlease choose another name.")
            return

        # If all checks pass, accept the dialog
        super().accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)

    dlg = NewFileDialog()

    if dlg.exec():
        result_path = Path(dlg.selectedFiles()[0])
        print("Approved path:", result_path)

    sys.exit(0)
