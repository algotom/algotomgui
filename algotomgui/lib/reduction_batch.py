"""
Batch add window of the Data reduction tab: the latest full reconstruction
of each scan, by scan number, in an input base folder (e.g.
<proposal>/tomography/processed).
"""

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox,
                               QFileDialog, QGridLayout, QHeaderView, QLabel,
                               QLineEdit, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

import algotomgui.lib.utilities as util
import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.job_core as jcore

# Shared with the data reduction Batch add of the Workflow manager
FOLDER_KEY = "job_recon_base"
COLUMNS = ("Scan", "Full reconstruction")


def default_base_folder():
    """The last input base folder used, else <base>/tomography/processed of
    the Data browser's base folder, else the output base."""
    last = (util.load_config() or {}).get(FOLDER_KEY, "")
    if last and os.path.isdir(last):
        return last
    base = util.APP_BASE_FOLDER or util.default_folder()
    processed = os.path.join(base, "tomography", "processed")
    if os.path.isdir(processed):
        return processed
    return rutil.SETTINGS.get("output_base", "").strip() or base


class ReductionBatchDialog(QDialog):
    """Datasets of a data reduction by scan number: the latest
    full_reconstruction_### (HDF file, else its tif folder) of each scan;
    the scans without one are skipped and reported."""

    def __init__(self, parent, existing=()):
        super().__init__(parent)
        self.setWindowTitle("Batch add datasets")
        self.setMinimumWidth(820)
        # Paths already in the Data reduction tab: not added again
        self.existing = {os.path.abspath(p) for p in existing}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        layout.setSpacing(util.UI_SPACING_L)
        grid = QGridLayout()
        grid.setHorizontalSpacing(util.UI_SPACING_L)
        grid.setVerticalSpacing(util.UI_SPACING_ML)
        grid.setColumnStretch(1, 1)
        self.edit_folder = QLineEdit(default_base_folder())
        self.edit_folder.setCursorPosition(0)
        self.edit_folder.setToolTip(
            "Base folder of the reconstructions, e.g. <proposal>/tomography/"
            "processed: <base>/scan_#####/full_reconstruction_###/"
            "full_reconstruction.hdf (or rec_#####.tif files).")
        self.edit_folder.editingFinished.connect(self.on_folder_edited)
        grid.addWidget(QLabel("Input base folder"), 0, 0)
        grid.addWidget(self.edit_folder, 0, 1)
        grid.addWidget(self.make_button(
            "Browse...", "Select the input base folder.",
            self.browse_folder), 0, 2)
        self.edit_scans = QLineEdit()
        self.edit_scans.setToolTip(
            "Tomography scan numbers: numbers and ranges, e.g. 74-80, 85, "
            "90-100:2 (start-stop, included; start-stop:step). The latest "
            "full reconstruction of each scan is added (the highest "
            "full_reconstruction_### not being written: a run still "
            "running is skipped). Enter adds them.")
        self.edit_scans.returnPressed.connect(self.add_scans)
        grid.addWidget(QLabel("Tomography scans"), 1, 0)
        grid.addWidget(self.edit_scans, 1, 1)
        self.btn_scans = self.make_button(
            "Add scans", "Find the latest full reconstruction of each scan "
            "in the input base folder and add it to the list.",
            self.add_scans)
        grid.addWidget(self.btn_scans, 1, 2)
        layout.addLayout(grid)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setToolTip("Datasets added to the Data reduction tab "
                              "on OK.")
        table_row = QGridLayout()
        table_row.setHorizontalSpacing(util.UI_SPACING_L)
        table_row.addWidget(self.table, 0, 0, 3, 1)
        table_row.setColumnStretch(0, 1)
        table_row.addWidget(self.make_button(
            "Remove", "Remove the selected rows.", self.remove_rows), 0, 1)
        table_row.addWidget(self.make_button(
            "Clear", "Remove all the rows.",
            lambda: self.table.setRowCount(0)), 1, 1)
        layout.addLayout(table_row, 1)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.lbl_status)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok |
                                   QDialogButtonBox.Cancel)
        for button in buttons.buttons():
            button.setMinimumWidth(90)
            button.setAutoDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def make_button(text, tip, callback):
        button = QPushButton(text)
        button.setToolTip(tip)
        button.setFixedWidth(92)
        button.setAutoDefault(False)
        button.clicked.connect(lambda _c=False: callback())
        return button

    # Input base folder
    def base_folder(self):
        text = self.edit_folder.text().strip()
        return os.path.abspath(text) if text else ""

    def on_folder_edited(self):
        folder = self.base_folder()
        if folder and os.path.isdir(folder):
            util.update_config(**{FOLDER_KEY: folder})

    def browse_folder(self):
        path = QFileDialog.getExistingDirectory(
            self, "Input base folder (the scans' reconstructions)",
            self.base_folder() or default_base_folder())
        if path:
            self.edit_folder.setText(path)
            self.edit_folder.setCursorPosition(0)
            self.on_folder_edited()

    # Scans
    def set_status(self, text, error=False):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(
            f"color: {util.COLORS['red']};" if error else "")

    def add_scans(self):
        """Add the latest full reconstruction of each scan; the scans
        without one, or already listed, are reported."""
        folder = self.base_folder()
        try:
            if not folder or not os.path.isdir(folder):
                raise ValueError(f"No such input base folder: "
                                 f"{folder or '(empty)'}")
            numbers = jcore.parse_scan_numbers(self.edit_scans.text())
        except ValueError as error:
            self.set_status(str(error), error=True)
            return
        self.on_folder_edited()
        listed = set(self.paths()) | self.existing
        added, missing, duplicates, notes = [], [], [], []
        for number in numbers:
            skipped = []
            path = jcore.find_full_reconstruction(folder, number, skipped)
            # Later runs still being written: not opened, skipped
            used = ""
            if path:
                run = path if os.path.isdir(path) else os.path.dirname(path)
                used = f", {os.path.basename(run)} used"
            for run in skipped:
                notes.append(f"{number}: {os.path.basename(run)}{used}")
            if path is None:
                missing.append(number)
            elif os.path.abspath(path) in listed:
                duplicates.append(number)
            else:
                listed.add(os.path.abspath(path))
                self.add_row(number, path)
                added.append(number)
        parts = [f"{len(added)} scan(s) added"
                 + (f": {self.numbers_text(added)}" if added else "") + "."]
        if missing:
            parts.append(f"No full reconstruction "
                         f"({core.FULL_PREFIX}###) in {folder}, skipped: "
                         f"{self.numbers_text(missing)}.")
        if notes:
            parts.append("Still being written, skipped: "
                         + "; ".join(notes) + ".")
        if duplicates:
            parts.append(f"Already listed: {self.numbers_text(duplicates)}.")
        self.set_status(" ".join(parts), error=bool(missing or notes))

    @staticmethod
    def numbers_text(numbers):
        return ", ".join(str(n) for n in numbers)

    def add_row(self, number, path):
        row = self.table.rowCount()
        self.table.insertRow(row)
        item = QTableWidgetItem(str(number))
        item.setData(Qt.UserRole, path)
        self.table.setItem(row, 0, item)
        cell = QTableWidgetItem(path)
        cell.setToolTip(path)
        self.table.setItem(row, 1, cell)

    def remove_rows(self):
        for row in sorted({i.row() for i in self.table.selectedIndexes()},
                          reverse=True):
            self.table.removeRow(row)

    def paths(self):
        return [os.path.abspath(self.table.item(r, 0).data(Qt.UserRole))
                for r in range(self.table.rowCount())]
