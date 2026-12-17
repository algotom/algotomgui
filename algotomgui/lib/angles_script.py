"""
Angles input set manually: a Python script (edited in the GUI) setting
'angles', run in a separate process; the angles are saved to a JSON file
used as the Angles input.
"""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QLabel,
                               QPlainTextEdit, QSplitter, QVBoxLayout)

import algotomgui.lib.utilities as util
from algotomgui.lib.script_editor import CodeEditor

RUN_TIMEOUT_S = 60
ANGLES_KEY = "angles"
ANGLES_FOLDER = "custom_angles"

# Runs the user's code, then saves its 'angles' (np.save): the output of
# print is truncated by numpy for long arrays
RUNNER = """import sys, runpy
import numpy as np
names = runpy.run_path(sys.argv[1], run_name="__main__")
if "angles" not in names:
    sys.exit("The script must set 'angles' (e.g. angles = np.linspace(...))")
np.save(sys.argv[2], np.asarray(names["angles"], dtype=np.float64))
"""


def default_script(num_projection, total=180.0):
    return (f"import numpy as np\n\n"
            f"# Rotation angles in degrees, one per projection. The script "
            f"must set 'angles'.\n"
            f"num_projection = {num_projection}\n"
            f"angles = np.linspace(0.0, {total:g}, num_projection)\n"
            f"print(angles)\n")


def run_angles_script(code, python=None, timeout=RUN_TIMEOUT_S):
    """(angles, printed output) of a script setting 'angles', run in a
    separate Python process; ValueError with its error output if it
    fails."""
    with tempfile.TemporaryDirectory() as folder:
        script = os.path.join(folder, "angles_script.py")
        runner = os.path.join(folder, "runner.py")
        result = os.path.join(folder, "angles.npy")
        with open(script, "w", encoding="utf-8") as stream:
            stream.write(code)
        with open(runner, "w", encoding="utf-8") as stream:
            stream.write(RUNNER)
        try:
            done = subprocess.run(
                [python or sys.executable, runner, script, result],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=timeout, cwd=folder,
                env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        except subprocess.TimeoutExpired:
            raise ValueError(f"The script didn't finish in {timeout} s.")
        output = (done.stdout + done.stderr).strip()
        if done.returncode != 0 or not os.path.isfile(result):
            raise ValueError(output or "The script failed.")
        angles = np.load(result)
    angles = np.ravel(angles)
    if angles.size < 2:
        raise ValueError("'angles' must have at least 2 values!")
    if not np.all(np.isfinite(angles)):
        raise ValueError("'angles' has values that aren't finite numbers!")
    return angles, output


def check_count(angles, counts):
    """Error if the number of angles matches none of counts (the
    projections used, or all the images)."""
    counts = sorted({int(c) for c in counts if c})
    if counts and len(angles) not in counts:
        raise ValueError(f"{len(angles)} angles, but the data has "
                         f"{' or '.join(map(str, counts))} projections "
                         f"(images)!")


def save_angles(angles, code, base_folder, name):
    """<base>/custom_angles/<name>_###/angles.json (key 'angles') and the
    script beside it. Returns the JSON path."""
    import algotomgui.lib.recon_core as core
    folder = core.new_run_folder(base_folder, ANGLES_FOLDER, f"{name}_")
    path = os.path.join(folder, "angles.json")
    with open(path, "w", encoding="utf-8") as stream:
        json.dump({ANGLES_KEY: [float(a) for a in angles]}, stream)
    with open(os.path.join(folder, "angles_script.py"), "w",
              encoding="utf-8") as stream:
        stream.write(code)
    return path


class AnglesDialog(QDialog):
    """Edit and run the angles script; Add accepts once the angles are
    computed (self.angles)."""

    def __init__(self, parent, code, counts, python=None):
        super().__init__(parent)
        self.setWindowTitle("Angles: add manually")
        self.resize(820, 560)
        self.counts = counts
        self.python = python
        self.angles = None
        self.code = code
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        layout.setSpacing(util.UI_SPACING_ML)
        note = QLabel("Set 'angles' (degrees, one per projection), e.g. with "
                      "numpy. Add runs the script and uses its angles.")
        note.setStyleSheet("color: gray;")
        layout.addWidget(note)
        splitter = QSplitter(Qt.Vertical)
        self.editor = CodeEditor()
        self.editor.setPlainText(code)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("Output of the script")
        splitter.addWidget(self.editor)
        splitter.addWidget(self.output)
        splitter.setSizes([400, 120])
        layout.addWidget(splitter, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok |
                                   QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Add")
        for button in buttons.buttons():
            button.setMinimumWidth(90)
            button.setAutoDefault(False)
        buttons.accepted.connect(self.add)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def add(self):
        self.code = self.editor.toPlainText()
        self.output.setPlainText("Running...")
        self.output.repaint()
        try:
            angles, output = run_angles_script(self.code, self.python)
            check_count(angles, self.counts)
        except ValueError as error:
            self.output.setPlainText(f"Error:\n{error}")
            return
        self.output.setPlainText(output)
        self.angles = angles
        self.accept()
