"""
Interactions of the Workflow manager tab: workflows applied to datasets as
jobs, run locally or on a Slurm cluster.
"""

import contextlib
import copy
import os
import queue
import sys
import threading
import time

from PySide6.QtCore import QItemSelectionModel, QTimer, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QInputDialog,
                               QLabel, QLineEdit, QMenu, QMessageBox,
                               QPlainTextEdit, QComboBox, QCheckBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QHeaderView, QProgressBar, QAbstractItemView,
                               QPushButton, QSizePolicy, QGridLayout,
                               QFrame, QWidget, QListWidgetItem)

import algotomgui.lib.rendering as ren
import algotomgui.lib.utilities as util
import algotomgui.lib.job_core as jcore
import algotomgui.lib.job_cluster as jcluster
import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.custom_scripts as cscripts
import algotomgui.lib.script_editor as editor
from algotomgui.lib.base_logic import BaseLogic
from algotomgui.lib.job_rendering import (
    JobManagerUI, ParamTable, LeftElideDelegate, STATUS_COLORS, STATUS_SYMBOLS, COL_ID,
    COL_NAME, COL_WORKFLOW, COL_DATA, COL_OUTPUT, COL_TARGET, COL_STATUS,
    COL_PROGRESS, COL_ELAPSED, COL_JOB_ID)

RESOURCES_MS = 3000
PROGRESS_S = 2.0
WORKFLOW_KEYS = tuple(jcore.WORKFLOWS)


def dialog_buttons(dialog, layout):
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    for button in buttons.buttons():
        button.setMinimumWidth(90)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)


def optional_number(text, name, dtype=float):
    text = text.strip()
    return None if not text else util.to_number(text, name, dtype)


class GridTable(QTableWidget):
    """Table whose grid lines also fill the empty space below its rows."""

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.showGrid():
            return
        viewport = self.viewport()
        height = self.verticalHeader().defaultSectionSize()
        count = self.rowCount()
        top = (self.rowViewportPosition(count - 1) +
               self.rowHeight(count - 1)) if count else 0
        if top >= viewport.height():
            return
        painter = QPainter(viewport)
        painter.setPen(QPen(QColor(ren.sel_theme.get("BORDER", "#c8c8c8")),
                            1))
        width = viewport.width()
        y = top + height - 1
        while y < viewport.height():
            painter.drawLine(0, y, width, y)
            y += height
        for col in range(self.columnCount() - 1):
            x = self.columnViewportPosition(col) + self.columnWidth(col) - 1
            painter.drawLine(x, top, x, viewport.height())
        painter.end()


def rule_refs():
    """The read rule's HDF paths of the flat and dark fields, as text."""
    rule = util.read_rule()
    return f"{rule['flat']}, {rule['dark']}"


class AddJobsDialog(QDialog):
    """Jobs of a workflow (its processing parameters) applied to inputs:
    one job (Add job: a tomography scan and its dark-flat scan, or the
    metadata, data, flat and dark field) or several (Batch add: scans by
    number, scan lists)."""

    COLUMNS = ("Dataset", "Dark-flat", "Center", "Crop left")
    # The default scan template: <base>/scan_#####/scan_#####.nxs
    SCAN_TEMPLATE = os.path.join("scan_00000", "scan_00000.nxs")

    def __init__(self, parent, workflows, current, batch, rows=(),
                 params_func=None):
        super().__init__(parent)
        self.tab = parent
        self.batch = batch
        # Kept for callers; the workflows have no inputs
        self.params_func = params_func
        self.setWindowTitle("Batch add jobs" if batch else "Add a job")
        self.setMinimumWidth(860)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        layout.setSpacing(util.UI_SPACING_L)
        # One grid: labels | fields (their right edges aligned) | two
        # columns of buttons of equal width
        grid = QGridLayout()
        grid.setHorizontalSpacing(util.UI_SPACING_L)
        grid.setVerticalSpacing(util.UI_SPACING_ML)
        grid.setColumnStretch(1, 1)
        self.grid = grid
        self.input_rows = {}
        self.combo_workflow = QComboBox()
        for text, key in workflows:
            self.combo_workflow.addItem(text, key)
        self.combo_workflow.setCurrentIndex(
            max(self.combo_workflow.findData(current), 0))
        self.combo_workflow.setToolTip(
            "Workflow: the processing parameters of a tab (Get parameters "
            "from tab; taken from the tab now if it has none yet).")
        self.add_label("Workflow", 0)
        grid.addWidget(self.combo_workflow, 0, 1)
        # Where the scans' metadata files are looked for
        self.edit_folder = QLineEdit()
        self.edit_folder.setToolTip(
            "Base folder of the scans' metadata files "
            "(<base>/scan_#####/scan_#####.nxs), e.g. <proposal>/"
            "tomography/metadata. Scan numbers not in it are not found. "
            "Type a folder and press Enter, or select it.")
        self.edit_folder.editingFinished.connect(self.on_folder_edited)
        self.lbl_folder = self.add_label("Scan base folder", 1)
        grid.addWidget(self.edit_folder, 1, 1, 1, 2)
        grid.addWidget(self.side_button(
            "Browse...", "Select the base folder of the scans.",
            self.browse_folder), 1, 3)
        self.btn_reset = self.side_button(
            "Reset", "Empty the scan numbers and the inputs filled from "
            "them (the scan base folder is kept).", self.reset_inputs)
        self.edit_scans = QLineEdit()
        self.edit_dark_flat = QLineEdit()
        if batch:
            self.edit_scans.setToolTip(
                "Tomography scan numbers: numbers and ranges, e.g. 74-80, "
                "85, 90-100:2 (start-stop, included; start-stop:step). Each "
                "scan's metadata file gives the data, the rotation angles "
                "and, if linked, the flat and dark fields (the HDF paths of "
                "the read rule: Data browser, Set rule); "
                "linked, the flat and dark fields. Enter adds them.")
            self.edit_dark_flat.setToolTip(
                "Dark-flat scan numbers: one for all the tomography scans "
                "(e.g. 73), or one per tomography scan, in the same order "
                "(e.g. 73, 81); alone: set for the scans in the table. "
                "They take priority over the flat and dark fields linked by "
                "the tomography scans' metadata.")
            scan_label, df_label, action = ("Tomography scans",
                                            "Dark-flat scans", "Add scans")
        else:
            self.edit_scans.setToolTip(
                "Tomography scan number, e.g. 74: its metadata file fills "
                "the metadata, data and, if linked, the flat and dark "
                "fields. Enter finds it.")
            self.edit_dark_flat.setToolTip(
                "Dark-flat scan number, e.g. 73: its metadata file fills "
                "the flat and dark fields (priority over those linked by "
                "the tomography scan). Enter finds it.")
            scan_label, df_label, action = ("Tomography scan",
                                            "Dark-flat scan", "Find scans")
        for edit in (self.edit_scans, self.edit_dark_flat):
            edit.returnPressed.connect(self.add_scans)
        self.btn_scans = self.side_button(
            action, "Find the scans by number in the scan base folder and "
            "fill the inputs.", self.add_scans)
        self.add_label(scan_label, 2)
        if batch:
            grid.addWidget(self.edit_scans, 2, 1, 1, 2)
            grid.addWidget(self.btn_reset, 2, 3)
            self.add_label(df_label, 3)
            grid.addWidget(self.edit_dark_flat, 3, 1, 1, 2)
            grid.addWidget(self.btn_scans, 3, 3)
            row = 4
        else:
            # One row: both scans and the button, then a separator above
            # the inputs they fill
            pair = QHBoxLayout()
            pair.setSpacing(util.UI_SPACING_L)
            pair.addWidget(self.edit_scans, 1)
            pair.addWidget(QLabel(df_label))
            pair.addWidget(self.edit_dark_flat, 1)
            grid.addLayout(pair, 2, 1, 1, 2)
            grid.addWidget(self.btn_scans, 2, 3)
            line = QFrame()
            line.setObjectName("PanelSeparator")
            line.setFrameShape(QFrame.HLine)
            line.setFixedHeight(1)
            grid.addWidget(line, 3, 0, 1, 4)
            row = 4
        self.scan_rows = [1, 2, 3]
        if not batch:
            # The inputs of the job, as in the processing tabs
            self.path_edits = {}
            specs = (
                ("metadata", "Angles", "Rotation angles: the metadata file "
                 "of a tomography scan (HDF/nxs); its links also give the "
                 "data, flat and dark fields (if linked)."),
                ("data", "Data", "Tomography data (HDF/nxs file or folder "
                 "of tif files), or the volume of a data reduction."),
                ("flat", "Flat", "Flat field: an HDF/nxs file (e.g. a "
                 "dark-flat scan's metadata) or a folder of tif files."),
                ("dark", "Dark", "Dark field: an HDF/nxs file (e.g. a "
                 "dark-flat scan's metadata) or a folder of tif files."))
            for kind, text, tip in specs:
                edit = QLineEdit()
                edit.setToolTip(tip)
                self.path_edits[kind] = edit
                self.add_label(text, row)
                grid.addWidget(edit, row, 1)
                grid.addWidget(self.side_button(
                    "File...", f"Select the {text.lower()} file.",
                    lambda k=kind: self.browse_input(k, False)), row, 2)
                if kind != "metadata":
                    grid.addWidget(self.side_button(
                        "Folder...", f"Select a folder of tif files.",
                        lambda k=kind: self.browse_input(k, True)), row, 3)
                else:
                    grid.addWidget(self.btn_reset, row, 3)
                self.input_rows[kind] = row
                row += 1
            self.path_edits["metadata"].editingFinished.connect(
                lambda: self.fill_from_metadata(
                    self.path_edits["metadata"].text().strip()))
            self.path_edits["data"].editingFinished.connect(
                lambda: self.fill_from_data(
                    self.path_edits["data"].text().strip()))
            self.edit_center = QLineEdit()
            self.edit_center.setToolTip("Center of rotation (empty: the "
                                        "workflow's).")
            self.edit_crop = QLineEdit()
            self.edit_crop.setToolTip("Crop left (empty: the workflow's).")
            pair = QHBoxLayout()
            pair.setSpacing(util.UI_SPACING_L)
            pair.addWidget(self.edit_center, 1)
            pair.addWidget(QLabel("Crop left"))
            pair.addWidget(self.edit_crop, 1)
            self.add_label("Center", row)
            grid.addLayout(pair, row, 1)
            self.input_rows["center"] = row
            row += 1
        self.lbl_scans = QLabel("")
        self.lbl_scans.setWordWrap(True)
        self.lbl_scans.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_scans.setStyleSheet("color: gray;")
        grid.addWidget(self.lbl_scans, row, 1, 1, 3)
        self.lbl_scans.hide()
        layout.addLayout(grid)
        if batch:
            self.build_table(layout)
        else:
            layout.addStretch(1)
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        layout.addWidget(line)
        dialog_buttons(self, layout)
        self.reset_folder(show=False)
        self.combo_workflow.currentIndexChanged.connect(
            lambda _i: self.update_workflow())
        self.update_workflow()
        for item in rows:
            if batch:
                self.add_row(item.get("path", ""), item.get("dark_flat"),
                             item.get("center"), item.get("crop_left"))
            else:
                self.set_input_path(item.get("path", ""))
        if batch:
            self.resize(900, 560)

    # Layout helpers
    def add_label(self, text, row):
        label = QLabel(text)
        label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.grid.addWidget(label, row, 0)
        return label

    @staticmethod
    def side_button(text, tip, callback):
        button = QPushButton(text)
        button.setToolTip(tip)
        button.setFixedWidth(92)
        button.setAutoDefault(False)
        button.clicked.connect(lambda _c=False: callback())
        return button

    def build_table(self, layout):
        self.table = GridTable(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(util.BTN_H)
        self.table.setShowGrid(True)
        self.table.setGridStyle(Qt.SolidLine)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setToolTip(
            "Datasets (or scan metadata files): one job each, with their "
            "dark-flat scan (empty: the flat and dark fields linked by the "
            "metadata, or found next to the data). The dark-flat scan, "
            "center and crop left (empty: the workflow's) can be edited.")
        header = self.table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        header.setHighlightSections(False)
        for col in (0, 1):
            header.setSectionResizeMode(col, QHeaderView.Stretch)
        for col in (2, 3):
            header.setSectionResizeMode(col, QHeaderView.Fixed)
            self.table.setColumnWidth(col, 90)
        # One line per row; long paths elided on the left (the scan's
        # folder and file name stay visible)
        self.table.setWordWrap(False)
        self.path_delegate = LeftElideDelegate(self.table)
        for col in (0, 1):
            self.table.setItemDelegateForColumn(col, self.path_delegate)
        buttons = QHBoxLayout()
        buttons.setSpacing(util.UI_SPACING_L)
        for text, callback in (("Import scan list...", self.import_list),
                               ("Remove", self.remove_rows)):
            button = QPushButton(text)
            button.setFixedWidth(140)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _c=False, f=callback: f())
            buttons.addWidget(button)
        buttons.addStretch(1)
        self.check_crop = QCheckBox("Use the crop left of the list")
        self.check_crop.setChecked(True)
        self.check_crop.setToolTip("Jobs imported from a list of centers "
                                   "also use its crop left.")
        buttons.addWidget(self.check_crop)
        layout.addWidget(self.table, 1)
        layout.addLayout(buttons)

    # Workflow and scan base folder
    def is_reduction(self):
        return self.combo_workflow.currentData() == "data_reduction"

    def update_workflow(self):
        """Data reduction: one input, the latest full reconstruction of
        each scan, found in the reconstruction folder (no metadata nor
        dark-flat scans)."""
        reduction = self.is_reduction()
        self.edit_dark_flat.setEnabled(not reduction)
        if reduction:
            self.edit_dark_flat.clear()
        self.lbl_folder.setText("Reconstruction folder" if reduction
                                else "Scan base folder")
        self.edit_folder.setToolTip(
            "Folder of the full reconstructions (<folder>/<scan folder>/"
            "full_reconstruction_###/full_reconstruction.hdf; the latest "
            "### of each scan not being written is used): by default the output base "
            "(Data browser), or the last one used. Type a folder and press "
            "Enter, or select it." if reduction else
            "Base folder of the scans' metadata files "
            "(<base>/scan_#####/scan_#####.nxs), e.g. <proposal>/"
            "tomography/metadata. Scan numbers not in it are not found. "
            "Type a folder and press Enter, or select it.")
        self.edit_scans.setToolTip(
            "Scan numbers, e.g. 74-80, 85, 90-100:2: the latest full "
            "reconstruction of each scan is reduced." if reduction else
            self.edit_scans.property("scan_tip") or self.edit_scans.toolTip())
        if self.edit_scans.property("scan_tip") is None and not reduction:
            self.edit_scans.setProperty("scan_tip", self.edit_scans.toolTip())
        self.reset_folder(show=False)
        hidden = set()
        if not self.batch:
            hidden |= {self.input_rows[k] for k in
                       ("metadata", "flat", "dark", "center")}
        for row in hidden:
            for col in range(4):
                item = self.grid.itemAtPosition(row, col)
                if item is None:
                    continue
                widgets = [item.widget()] if item.widget() else [
                    item.layout().itemAt(i).widget()
                    for i in range(item.layout().count())]
                for widget in widgets:
                    if widget is not None:
                        widget.setVisible(not reduction)
        self.lbl_scans.hide()

    def folder_key(self):
        """Config key of the last folder used (scans or reconstructions)."""
        return "job_recon_base" if self.is_reduction() else "job_scan_base"

    def default_folder(self):
        """The scans' base folder: the last one used, else the Data
        browser's base folder (its tomography/metadata folder if any); for
        a data reduction, the last reconstruction folder used, else the
        output base."""
        last = (util.load_config() or {}).get(self.folder_key(), "")
        if last and os.path.isdir(last):
            return last
        if self.is_reduction():
            return rutil.SETTINGS.get("output_base", "").strip() or \
                util.APP_BASE_FOLDER or util.default_folder()
        base = util.APP_BASE_FOLDER or util.default_folder()
        meta = os.path.join(base, "tomography", "metadata")
        return meta if os.path.isdir(meta) else base

    def scan_folder(self):
        text = self.edit_folder.text().strip()
        return os.path.abspath(text) if text else ""

    def scan_templates(self):
        """(tomography, dark-flat) template paths of the scans: in the
        scan base folder."""
        base = self.scan_folder()
        path = os.path.join(base, self.SCAN_TEMPLATE) if base else ""
        return path, path

    def reset_inputs(self):
        """Empty the scan numbers and the inputs filled from them (batch:
        the table); the scan base folder is kept."""
        self.edit_scans.clear()
        self.edit_dark_flat.clear()
        if self.batch:
            self.table.setRowCount(0)
        else:
            for edit in self.path_edits.values():
                edit.clear()
        self.show_note("")

    def reset_folder(self, show=True):
        last = (util.load_config() or {}).get(self.folder_key(), "")
        if show and last:
            util.update_config(**{self.folder_key(): ""})
        self.edit_folder.setText(self.default_folder())
        self.edit_folder.setCursorPosition(0)

    def on_folder_edited(self):
        folder = self.edit_folder.text().strip()
        if folder and not os.path.isdir(folder):
            QMessageBox.warning(self, "Scan base folder",
                                f"No such folder: {folder}")
            return
        if folder:
            util.update_config(**{self.folder_key(): os.path.abspath(
                folder)})

    def browse_folder(self):
        path = QFileDialog.getExistingDirectory(
            self, "Base folder of the scans (their metadata files)",
            self.edit_folder.text().strip() or self.default_folder())
        if path:
            self.edit_folder.setText(path)
            self.edit_folder.setCursorPosition(0)
            self.on_folder_edited()

    def show_note(self, text, notes=()):
        # The problems are shown in a dialog only, not repeated below
        self.lbl_scans.setText(text.strip())
        self.lbl_scans.setVisible(bool(self.lbl_scans.text()))
        if notes:
            QMessageBox.warning(self, "Scans to check", "\n\n".join(notes))

    # Scans by number
    def find_scans(self, numbers):
        """{number: (path, exists)} of scans in the scan base folder (data
        reduction: their latest full reconstruction)."""
        tomo, _ = self.scan_templates()
        if not tomo:
            raise ValueError("Please select the scan base folder!")
        if self.is_reduction():
            base = self.scan_folder()
            out = {}
            # Runs still being written: skipped (reported in the notes)
            self.skipped_runs = []
            for number in set(numbers):
                skipped = []
                path = jcore.find_full_reconstruction(base, number, skipped)
                self.skipped_runs += [f"{number}: {os.path.basename(r)}"
                                      for r in skipped]
                out[number] = (path or os.path.join(
                    base, f"scan_{number:05d}",
                    f"{jcore.core.FULL_PREFIX}###"), path is not None)
            return out
        return {n: (p, exists) for n, p, exists in
                jcore.scan_paths(tomo, sorted(set(numbers)))}

    def add_scans(self):
        if self.batch:
            self.add_batch_scans()
        else:
            self.find_job_scans()

    def find_job_scans(self):
        """Add job: the inputs of a tomography scan and of its dark-flat
        scan, by number."""
        notes = []
        try:
            numbers = jcore.parse_scan_numbers(self.edit_scans.text()) \
                if self.edit_scans.text().strip() else []
            df_numbers = jcore.parse_scan_numbers(
                self.edit_dark_flat.text()) \
                if self.edit_dark_flat.text().strip() else []
            if len(numbers) > 1 or len(df_numbers) > 1:
                raise ValueError("One tomography scan and one dark-flat "
                                 "scan (Batch add for several).")
            if not numbers and not df_numbers:
                raise ValueError("Please give a tomography scan number (and "
                                 "a dark-flat scan number)!")
            found = self.find_scans(numbers + df_numbers)
        except ValueError as error:
            QMessageBox.critical(self, "Error", str(error))
            return
        if numbers and self.is_reduction():
            path, exists = found[numbers[0]]
            notes = self.skipped_notes()
            if exists:
                self.path_edits["data"].setText(path)
                self.show_note(f"Latest full reconstruction of scan "
                               f"{numbers[0]}.", notes)
            else:
                self.show_note("", [f"No full reconstruction of scan "
                                    f"{numbers[0]} in {self.scan_folder()}."]
                               + notes)
            return
        if numbers:
            path, exists = found[numbers[0]]
            if exists:
                self.fill_from_metadata(path, warn=False)
            else:
                notes.append(f"Tomography scan {numbers[0]} not found: "
                             f"{path}.")
        if df_numbers:
            path, exists = found[df_numbers[0]]
            if not exists:
                notes.append(f"Dark-flat scan {df_numbers[0]} not found: "
                             f"{path}.")
            elif not jcore.has_dark_flat(path):
                notes.append(f"Dark-flat scan {df_numbers[0]}: no flat and "
                             f"dark fields in {path}.")
            else:
                for kind in ("flat", "dark"):
                    self.path_edits[kind].setText(
                        jcore.reference_entry(path, kind)["path"])
        if not notes:
            notes = self.missing_references()
        self.show_note("Inputs filled from the scans." if not notes else "",
                       notes)

    def missing_references(self):
        missing = [k for k in ("flat", "dark")
                   if not self.path_edits[k].text().strip()]
        if not missing or self.is_reduction() or rutil.find_image_key(
                self.path_edits["metadata"].text().strip(),
                self.path_edits["data"].text().strip()):
            return []
        return [f"No {' and '.join(missing)} field: the metadata don't link "
                f"to them ({rule_refs()}). Please add "
                f"the dark-flat scan (or the Flat and Dark fields)."]

    def fill_from_metadata(self, path, warn=True):
        """Metadata of a scan: its links give the data, flat and dark
        fields."""
        if not path:
            return
        self.path_edits["metadata"].setText(path)
        linked, _key = rutil.find_linked_data(path)
        if linked:
            self.path_edits["data"].setText(linked)
        if rutil.find_image_key(path, linked):
            # Flat and dark in the data (image key): not the previous ones
            for kind in ("flat", "dark"):
                self.path_edits[kind].clear()
        refs = rutil.find_linked_references(path)
        for kind in ("flat", "dark"):
            if kind in refs:
                self.path_edits[kind].setText(refs[kind][0])
        if warn:
            notes = self.missing_references()
            self.show_note("" if notes else "Inputs filled from the "
                           "metadata.", notes)

    def fill_from_data(self, path):
        """Data: its angles, flat and dark fields at the read rule's paths
        (datasets or links), else the flat and dark fields next to it, if
        not given."""
        if not path:
            return
        if rutil.has_rule_angles(path):
            self.path_edits["metadata"].setText(path)
        if rutil.find_image_key(path, self.path_edits["metadata"].text()):
            # Flat and dark in the data (image key): not the previous ones
            for kind in ("flat", "dark"):
                self.path_edits[kind].clear()
            return
        refs = rutil.find_linked_references(path)
        for kind, (ref_path, _key) in refs.items():
            self.path_edits[kind].setText(ref_path)
        for kind in ("flat", "dark"):
            if kind not in refs and not self.path_edits[kind].text().strip():
                found = util.find_reference_path(path, kind)
                if found:
                    self.path_edits[kind].setText(found)

    def browse_input(self, kind, folder):
        start = self.path_edits[kind].text().strip() or \
            self.tab.last_folder("data")
        if os.path.isfile(start):
            start = os.path.dirname(start)
        if folder:
            path = QFileDialog.getExistingDirectory(
                self, "Folder of tif files", start)
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select a file", start, util.TOMO_FILE_FILTER)
        if not path:
            return
        self.tab.remember_folder("data", path)
        self.set_input_path(path, kind)

    def set_input_path(self, path, kind=None):
        """A path given for an input (a scan's metadata file: the
        metadata)."""
        if not path:
            return
        if kind in (None, "data", "metadata") and \
                jcore.is_scan_metadata(path) and not self.is_reduction():
            self.fill_from_metadata(path)
            return
        kind = kind or "data"
        self.path_edits[kind].setText(path)
        if kind == "data":
            self.fill_from_data(path)
        elif kind in ("flat", "dark"):
            # A file with both (read rule): both filled
            for ref, (ref_path, _key) in \
                    rutil.find_linked_references(path).items():
                self.path_edits[ref].setText(ref_path)

    def add_batch_scans(self):
        """Add the tomography scans found to the table, each with its dark-flat
        scan (one for all, or one each). Dark-flat scans alone apply to all
        the scans of the table."""
        try:
            numbers = jcore.parse_scan_numbers(self.edit_scans.text()) \
                if self.edit_scans.text().strip() else []
            text = self.edit_dark_flat.text().strip()
            df_numbers = jcore.parse_scan_numbers(text) if text else []
            if not numbers and not df_numbers:
                raise ValueError("Please give tomography scan numbers (and "
                                 "dark-flat scan numbers)!")
            found = self.find_scans(numbers + df_numbers)
            if numbers:
                tomo_rows = [(n,) + found[n] for n in numbers]
                pairs = jcore.pair_dark_flat(numbers, df_numbers)
            else:
                # Dark-flat scans for the scans already in the table
                paths = [p for p in self.table_paths() if p]
                if not paths:
                    raise ValueError("Add tomography scans first (or give "
                                     "both).")
                tomo_rows = [(jcore.scan_number_of(p)[0]
                              if jcore.SCAN_PATTERN.search(p) else n,
                              p, True) for n, p in enumerate(paths)]
                pairs = jcore.pair_dark_flat(paths, df_numbers)
        except ValueError as error:
            QMessageBox.critical(self, "Error", str(error))
            return
        bad_df = {}
        for number in set(df_numbers):
            path, exists = found[number]
            if not exists:
                bad_df[number] = f"{number} (not found: {path})"
            elif not jcore.has_dark_flat(path):
                bad_df[number] = (f"{number} (no flat and dark fields in "
                                  f"{path})")
        rows = {p: r for r, p in enumerate(self.table_paths())}
        added = updated = 0
        missing, no_refs = [], []
        for (number, path, exists), df_number in zip(tomo_rows, pairs):
            if not exists:
                missing.append(str(number))
                continue
            dark_flat = None
            if df_number is not None:
                if df_number in bad_df:
                    continue
                dark_flat = found[df_number][0]
            elif not self.is_reduction() and \
                    not jcore.links_dark_flat(path):
                no_refs.append(str(number))
            if path in rows:
                if dark_flat:
                    self.set_dark_flat(rows[path], dark_flat)
                    updated += 1
            else:
                self.add_row(path, dark_flat)
                rows[path] = self.table.rowCount() - 1
                added += 1
        text = f"{added} scan(s) added" + (
            f", dark-flat scan of {updated} set" if updated else "") + "."
        notes = []
        if missing:
            what = "No full reconstruction of scan(s)" if \
                self.is_reduction() else "Tomography scan(s) not found"
            notes.append(f"{what} in {self.scan_folder()}: "
                         f"{', '.join(missing)}.")
        notes += self.skipped_notes()
        if bad_df:
            notes.append("Dark-flat scan(s) not usable (not used): " +
                         "; ".join(bad_df[n] for n in sorted(bad_df)) + ".")
        if no_refs:
            notes.append(f"Tomography scan(s) {', '.join(no_refs)}: their "
                         f"metadata don't link to flat and dark fields "
                         f"({rule_refs()}). Please add "
                         f"their dark-flat scan (Dark-flat scans, then Add "
                         f"scans).")
        self.show_note(text, notes)

    def skipped_notes(self):
        """Data reduction: the reconstructions skipped by the last search,
        still being written."""
        runs = getattr(self, "skipped_runs", [])
        return [f"Full reconstruction(s) still being written, skipped (an "
                f"earlier one is used if any): {'; '.join(runs)}."] \
            if runs else []

    # Batch table
    def table_paths(self):
        return [(self.table.item(r, 0) or QTableWidgetItem()).text().strip()
                for r in range(self.table.rowCount())]

    def set_dark_flat(self, row, path):
        self.table.setItem(row, 1, QTableWidgetItem(path or ""))

    def scans_without_dark_flat(self, rows):
        """Scan metadata files of rows without a dark-flat scan whose
        metadata don't link to flat and dark fields."""
        if self.is_reduction():
            return []
        return [r["path"] for r in rows if not r["dark_flat"] and
                jcore.is_scan_metadata(r["path"]) and
                not jcore.links_dark_flat(r["path"])]

    def add_row(self, path, dark_flat=None, center=None, crop_left=None):
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, value in enumerate((path, dark_flat, center, crop_left)):
            text = "" if value is None else (
                f"{value:.2f}" if col == 2 else str(value))
            self.table.setItem(row, col, QTableWidgetItem(text))

    def import_list(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Scan list (CSV of centers or text list)",
            self.tab.last_folder("scan_list", "output"),
            "Lists (*.csv *.txt);;All files (*.*)")
        if not path:
            return
        self.tab.remember_folder("scan_list", path)
        try:
            rows = jcore.read_scan_list(path)
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, "Error", str(error))
            return
        for row in rows:
            self.add_row(row["path"], row.get("dark_flat"), row["center"],
                         row["crop_left"] if self.check_crop.isChecked()
                         else None)

    def remove_rows(self):
        for row in sorted({i.row() for i in self.table.selectedIndexes()},
                          reverse=True):
            self.table.removeRow(row)

    def values(self):
        """(workflow, [{"path", "dark_flat", "metadata", "flat", "dark",
        "center", "crop_left"}])."""
        if self.combo_workflow.currentIndex() < 0:
            raise ValueError("Please select a workflow!")
        workflow = self.combo_workflow.currentData()
        if not self.batch:
            return workflow, [self.job_values()]
        rows = []
        for row in range(self.table.rowCount()):
            texts = [(self.table.item(row, col) or QTableWidgetItem()).text()
                     for col in range(len(self.COLUMNS))]
            if not texts[0].strip():
                continue
            rows.append({"path": texts[0].strip(),
                         "dark_flat": texts[1].strip() or None,
                         "center": optional_number(texts[2], "Center"),
                         "crop_left": optional_number(texts[3], "Crop left",
                                                      int)})
        if not rows:
            raise ValueError("Please add datasets!")
        lacking = self.scans_without_dark_flat(rows)
        if lacking:
            raise ValueError(
                f"{len(lacking)} scan(s) have no dark-flat scan and their "
                f"metadata don't link to flat and dark fields "
                f"({rule_refs()}), e.g. {lacking[0]}. "
                f"Please add their dark-flat scan (Dark-flat scans, then "
                f"Add scans, or the Dark-flat column).")
        return workflow, rows

    def job_values(self):
        paths = {k: e.text().strip() for k, e in self.path_edits.items()}
        reduction = self.is_reduction()
        path = paths["data"] if reduction else \
            (paths["metadata"] if jcore.is_scan_metadata(paths["metadata"])
             else paths["data"])
        if not path:
            raise ValueError("Please give the data (or a tomography scan, "
                             "or its metadata)!")
        for kind, value in paths.items():
            if value and not os.path.exists(value):
                raise ValueError(f"{kind.capitalize()}: no such file or "
                                 f"folder: {value}")
        if reduction:
            return {"path": path}
        notes = self.missing_references()
        if notes:
            raise ValueError(notes[0])
        return {"path": path,
                "metadata": paths["metadata"] or None,
                "flat": paths["flat"], "dark": paths["dark"],
                "center": optional_number(self.edit_center.text(), "Center"),
                "crop_left": optional_number(self.edit_crop.text(),
                                             "Crop left", int)}


class JobManager(BaseLogic, JobManagerUI):
    """The processing workflows applied to many datasets, run on this
    computer or on a Slurm cluster."""

    def __init__(self):
        super().__init__()
        self.job_list = jcore.new_job_list()
        self.list_path = ""
        # Set by the controller: {workflow: processing tab}
        self.template_tabs = {}
        self.local_procs = {}
        self.stop_times = {}
        self.client = None
        self.client_host = self.client_user = ""
        self.polling = False
        self.last_poll = 0.0
        self.last_progress = 0.0
        self.last_preview = 0.0
        self.prompt_answers = None
        self.updating = False
        self.details_job = None
        self.preview = None
        self.preview_job = None
        self.resources_busy = False
        self.cluster_busy = False
        # The last state of the cluster (shown again if the Device changes)
        self.last_cluster = None
        self.this_host = jcore.hostname()
        rutil.register_runner(self, "Workflow manager (local jobs)")
        # (callback, value) of the worker threads, called in the GUI thread
        # (no Qt call in the threads)
        self.results = queue.Queue()
        self.results_timer = QTimer(self)
        self.results_timer.setInterval(100)
        self.results_timer.timeout.connect(self.handle_results)
        self.results_timer.start()
        self.output_start_func = None
        self.load_settings(util.load_config() or {})
        self.custom_scripts = [p for p in (util.load_config() or {}).get(
            "job_custom_scripts", []) if isinstance(p, str)]
        self.fill_custom_scripts()
        self.script_list.itemDoubleClicked.connect(
            lambda _item: self.add_script_jobs(False))
        self.script_list.customContextMenuRequested.connect(
            self.script_menu)
        self.combo_device.currentIndexChanged.connect(
            lambda _i: self.last_cluster is not None and
            self.show_cluster(self.last_cluster))
        self.build_menus()
        self.table.itemSelectionChanged.connect(self.on_job_selected)
        self.table.cellDoubleClicked.connect(
            lambda row, _col: self.edit_job_params(row))
        self.param_table.edited.connect(self.on_param_edited)
        self.param_table.failed.connect(
            lambda text: self.set_status(f"Not changed: {text}"))
        self.slider_preview.valueChanged.connect(
            lambda _v: self.show_preview_image())
        self.detail_tabs.currentChanged.connect(self.on_detail_tab)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.tick)
        self.resources_timer = QTimer(self)
        self.resources_timer.setInterval(RESOURCES_MS)
        self.resources_timer.timeout.connect(self.refresh_resources)
        path = (util.load_config() or {}).get("job_list", "")
        if path and os.path.isfile(path):
            try:
                self.open_list_file(path)
            except Exception as error:
                self.set_status(f"Can't reopen the job list {path}: "
                                f"{error}")
        self.workflow_list.setCurrentRow(0)
        self.workflow_list.itemDoubleClicked.connect(
            lambda _item: self.edit_workflow())
        self.workflow_list.customContextMenuRequested.connect(
            self.on_workflow_menu)
        self.show_resources_page(0)
        self.fill_workflows()
        self.fill_table()
        self.timer.start()
        self.resources_timer.start()

    def build_menus(self):
        menu = QMenu(self)
        menu.addAction("New job list", self.new_job_list)
        menu.addAction("Open...", self.open_job_list)
        menu.addAction("Save as...", self.save_job_list_as)
        self.btn_job_list.setMenu(menu)

    # Threads
    def handle_results(self):
        while True:
            try:
                callback, value = self.results.get_nowait()
            except queue.Empty:
                return
            callback(value)

    def in_thread(self, task, on_done, on_error=None):
        """Run task() in a thread; on_done(result) or on_error(error) in
        the GUI thread."""
        def target():
            try:
                result = task()
            except Exception as error:
                callback, value = on_error, error
            else:
                callback, value = on_done, result
            if callback is None:
                return
            self.results.put((callback, value))

        threading.Thread(target=target, daemon=True).start()

    # Settings: output base, Python, Slurm (user configuration)
    def load_settings(self, config):
        self.edit_python.setText(config.get("job_python", ""))
        self.edit_local_python.setText(config.get("job_local_python", ""))
        self.edit_output.setText(config.get("job_output", ""))
        folder = self.edit_output.text().strip()
        # Output base of the open job list (changing it switches the list)
        self.output_folder = os.path.abspath(folder) if folder else ""
        self.apply_shared_settings()
        slurm = config.get("job_slurm") or {}
        self.edit_host.setText(slurm.get("host", ""))
        self.edit_user.setText(slurm.get("user", ""))
        for combo, key in ((self.combo_device, "device"),
                           (self.combo_cores, "cpus"),
                           (self.combo_memory, "memory_gb"),
                           (self.combo_hours, "hours"),
                           (self.combo_minutes, "minutes")):
            index = combo.findData(slurm.get(key))
            if index >= 0:
                combo.setCurrentIndex(index)
        self.check_auto_refresh.setChecked(bool(config.get(
            "job_auto_refresh", True)))
        self.spin_refresh.setValue(int(config.get("job_refresh_s", 20)))
        self.edit_output.editingFinished.connect(self.on_output_entered)
        for edit in (self.edit_host, self.edit_user):
            edit.editingFinished.connect(self.save_settings)
        self.edit_python.editingFinished.connect(self.on_python_entered)
        self.edit_local_python.editingFinished.connect(
            self.on_local_python_entered)
        for combo in (self.combo_device, self.combo_cores, self.combo_memory,
                      self.combo_hours, self.combo_minutes):
            combo.currentIndexChanged.connect(
                lambda _i: self.save_settings())
        self.check_auto_refresh.toggled.connect(lambda _on:
                                                self.save_settings())
        self.spin_refresh.valueChanged.connect(lambda _v:
                                               self.save_settings())

    def apply_shared_settings(self):
        """The output base and the local Python of all the tabs."""
        rutil.set_settings(output_base=self.edit_output.text().strip(),
                           local_python=self.edit_local_python.text().strip())

    def save_settings(self):
        self.apply_shared_settings()
        util.update_config(
            job_output=self.edit_output.text().strip(),
            job_python=self.edit_python.text().strip(),
            job_local_python=self.edit_local_python.text().strip(),
            job_auto_refresh=self.check_auto_refresh.isChecked(),
            job_refresh_s=self.spin_refresh.value(),
            job_slurm={"host": self.edit_host.text().strip(),
                       "user": self.edit_user.text().strip(),
                       "device": self.combo_device.currentData(),
                       "cpus": self.combo_cores.currentData(),
                       "memory_gb": self.combo_memory.currentData(),
                       "hours": self.combo_hours.currentData(),
                       "minutes": self.combo_minutes.currentData()})

    def on_python_entered(self):
        self.save_settings()
        self.set_status(f"Python of the Slurm jobs (on the cluster): "
                        f"{self.edit_python.text().strip() or '-'}")

    def on_local_python_entered(self):
        self.save_settings()
        try:
            self.set_status(f"Python of the local runs: "
                            f"{rutil.local_python()}")
        except ValueError as error:
            self.set_status(f"Error: {error}")

    def browse_local_python(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select the Python interpreter of the local runs",
            os.path.dirname(self.edit_local_python.text().strip() or
                            sys.executable))
        if path:
            self.edit_local_python.setText(path)
            self.on_local_python_entered()

    def ask_output_base(self):
        """No output base yet (e.g. a first run from a tab): it is asked
        for (the Data browser shows it)."""
        if QMessageBox.question(
                self, "Output base",
                "The output base folder isn't set yet: all the runs and "
                "jobs save their outputs in it (and the job lists in "
                "<output base>/job_manager).\n\nSelect it now?",
                QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return ""
        self.browse_output()
        return self.edit_output.text().strip()

    def browse_output(self):
        # The dialog starts in the Data browser's input base (set by the
        # application), else in the current output base
        start = self.output_start_func() if self.output_start_func \
            else ""
        path = QFileDialog.getExistingDirectory(
            self, "Select the base output folder of the jobs",
            start or self.edit_output.text().strip() or
            self.last_folder("output"))
        if path:
            self.edit_output.setText(path)
            self.remember_folder("output", path)
            self.on_output_entered()

    def on_output_entered(self):
        folder = self.edit_output.text().strip()
        folder = os.path.abspath(folder) if folder else ""
        if folder == self.output_folder:
            return
        if self.output_folder and self.active_jobs(local_only=True):
            self.edit_output.setText(self.output_folder)
            QMessageBox.warning(
                self, "Output base", "Local jobs of this job list are "
                "running or queued: cancel them, or wait for them to end, "
                "before changing the output base.")
            return
        self.save_settings()
        self.output_folder = folder
        if folder:
            self.switch_job_list(folder)

    def switch_job_list(self, folder):
        """A new output base (e.g. another proposal): the Workflow manager
        is reset, then the job list saved last in <folder>/job_manager
        (with its workflows) is opened, if any."""
        self.save()
        self.show_details(None)
        path = jcore.latest_job_list(folder)
        loaded = ""
        if path:
            try:
                self.open_list_file(path)
                loaded = f"; job list {path} opened ({len(self.jobs)} " \
                         f"job(s))"
            except Exception as error:
                loaded = f"; can't open the job list {path}: {error}"
                path = None
        if not path:
            self.job_list = jcore.new_job_list()
            self.local_procs = {}
            self.stop_times = {}
            self.set_list_path("")
        self.fill_workflows()
        self.fill_table()
        self.set_status(f"Output base of all the runs: {folder}" + (
            loaded or "; new job list (no job list in this folder)") + ".")

    def browse_python(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select the Python interpreter",
            os.path.dirname(self.edit_python.text().strip()))
        if path:
            self.edit_python.setText(path)
            self.on_python_entered()

    @staticmethod
    def output_base():
        return rutil.output_base()

    def run_resources(self):
        """Resources of the jobs run now: the cluster if connected, else
        this computer."""
        if self.client is None:
            return {"target": jcore.LOCAL, "python": rutil.local_python()}
        python = self.edit_python.text().strip()
        if not python:
            raise ValueError("Please give the Slurm Python (Settings): "
                             "the Python interpreter on the cluster!")
        return dict(jcore.SLURM_DEFAULTS, host=self.client_host,
                    user=self.client_user, python=python,
                    gpu=self.combo_device.currentData() == "GPU",
                    cpus=self.combo_cores.currentData(),
                    memory_gb=self.combo_memory.currentData(),
                    hours=self.combo_hours.currentData(),
                    minutes=self.combo_minutes.currentData())

    # Job list file
    @property
    def jobs(self):
        return self.job_list["jobs"]

    def save(self):
        """Save the job list (created in <output base>/job_manager/ the
        first time)."""
        if not self.list_path:
            if not self.jobs:
                return
            base = self.edit_output.text().strip() or \
                self.jobs[0]["params"]["output"].get("base_folder") or \
                util.default_folder()
            self.set_list_path(jcore.default_job_list_path(base))
        try:
            jcore.save_job_list(self.list_path, self.job_list)
        except OSError as error:
            self.set_status(f"Can't save the job list: {error}")

    def set_list_path(self, path):
        self.list_path = os.path.abspath(path) if path else ""
        self.lbl_list_path.setText(
            f"Job list: {self.list_path}" if self.list_path else
            "Job list: not saved yet")
        self.lbl_list_path.setToolTip(self.list_path)
        util.update_config(job_list=self.list_path)

    @ren.safe_call
    def new_job_list(self):
        if self.active_jobs(local_only=True):
            raise ValueError("Local jobs of this list are running: cancel "
                             "them first, or open another list later.")
        workflows = self.job_list["workflows"]
        self.job_list = jcore.new_job_list()
        # The workflows are kept for the new list
        self.job_list["workflows"] = workflows
        self.set_list_path("")
        self.local_procs = {}
        self.fill_table()
        self.set_status("New job list (saved with its first job).")

    @ren.safe_call
    def open_job_list(self):
        if self.active_jobs(local_only=True):
            raise ValueError("Local jobs of this list are running: cancel "
                             "them first.")
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a job list", os.path.dirname(self.list_path) or
            self.last_folder("job_list", "output"),
            "Job lists (*.json);;All files (*.*)")
        if path:
            self.remember_folder("job_list", path)
            self.open_list_file(path)
            self.fill_workflows()
            self.fill_table()

    def open_list_file(self, path):
        """Open a job list and check the jobs that were active: local ones
        still running are followed again, the others get the status of
        their run records; queued ones go back to draft."""
        self.job_list = jcore.load_job_list(path)
        self.local_procs = {}
        self.stop_times = {}
        self.set_list_path(path)
        notes = self.reconcile_jobs()
        self.save()
        self.set_status(f"Job list {path}: {len(self.jobs)} job(s)"
                        + (f"; {notes}" if notes else "") + ".")

    def reconcile_jobs(self):
        counts = {"re-attached": 0, "ended": 0, "back to draft": 0}
        for job in self.jobs:
            status = job["status"]
            local = (job.get("resources") or {}).get("target") == jcore.LOCAL
            if status == jcore.QUEUED:
                job["status"] = jcore.DRAFT
                job["message"] = "was queued when the list was closed"
                counts["back to draft"] += 1
            elif status in jcore.LAUNCHED and local:
                if job["host"] == self.this_host and jcore.pid_running(
                        job["pid"], job.get("script")):
                    if status == jcore.STOPPING:
                        # The stop is still pending: killed after the
                        # timeout
                        self.stop_times[job["id"]] = time.monotonic()
                    else:
                        job["status"] = jcore.RUNNING
                    job["message"] = "re-attached"
                    counts["re-attached"] += 1
                elif job["host"] == self.this_host:
                    self.finish_local(job, None)
                    counts["ended"] += 1
                else:
                    self.update_from_record(job, f"runs on {job['host']}: "
                                            f"open the list there")
            elif status in jcore.LAUNCHED:
                if self.update_from_record(
                        job, "connect to the cluster to update"):
                    counts["ended"] += 1
        return ", ".join(f"{n} {k}" for k, n in counts.items() if n)

    def update_from_record(self, job, otherwise):
        final, message = jcore.record_status(job["run_folder"])
        if final in jcore.FINAL:
            self.set_job_status(job, final, message)
            return True
        job["message"] = otherwise
        return False

    @ren.safe_call
    def save_job_list_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the job list", self.list_path or os.path.join(
                self.last_folder("job_list", "output"), "job_list.json"),
            "Job lists (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        self.remember_folder("job_list", path)
        self.set_list_path(path)
        jcore.save_job_list(self.list_path, self.job_list)
        self.set_status(f"Job list saved to {path}.")

    # Workflows: the parameters of each tab
    def workflow_entry(self, workflow):
        return self.job_list["workflows"].get(workflow)

    def current_workflow(self):
        row = self.workflow_list.currentRow()
        return WORKFLOW_KEYS[row] if 0 <= row < len(WORKFLOW_KEYS) else None

    def workflow_choices(self):
        """[(title, workflow)] of all the workflows (those without
        parameters get them from their tab when used)."""
        return [(jcore.workflow_title(w), w) for w in WORKFLOW_KEYS]

    def fill_workflows(self):
        for row, workflow in enumerate(WORKFLOW_KEYS):
            item = self.workflow_list.item(row)
            entry = self.workflow_entry(workflow)
            item.setForeground(QColor("#9a9a9a") if entry is None
                               else QColor(ren.sel_theme["TEXT"]))
            item.setToolTip(
                "No parameters yet: Get from tab." if entry is None
                else f"Parameters from {entry.get('source', '-')}, "
                     f"{entry.get('updated', '').replace('T', ' ')}.")

    def tab_params(self, workflow, with_inputs=False):
        """Current parameters of a workflow's tab: the processing ones only
        (a workflow), or with the inputs and output (a job of the tab)."""
        tab = self.template_tabs.get(workflow)
        if tab is None:
            raise ValueError("No such tab!")
        try:
            # The processing parameters only (no inputs, no output base)
            with contextlib.nullcontext() if with_inputs else \
                    rutil.workflow_only():
                if workflow == "data_reduction":
                    params = tab.collect_params(require_datasets=False)
                else:
                    params = tab.collect_params()
        except ValueError as error:
            raise ValueError(f"Configure the "
                             f"{jcore.workflow_title(workflow)} tab first "
                             f"(on one of the datasets):\n{error}")
        params["workflow"] = workflow
        return params

    def set_workflow(self, params, source):
        workflow = jcore.workflow_of(params)
        # The processing parameters only: the inputs and output are given
        # for each job
        self.job_list["workflows"][workflow] = {
            "params": jcore.workflow_params(params), "source": source,
            "updated": jcore.now()}
        self.fill_workflows()
        if self.list_path:
            self.save()

    @ren.safe_call
    def params_from_tab(self):
        workflow = self.current_workflow()
        if workflow is None:
            raise ValueError("Select a workflow!")
        title = jcore.workflow_title(workflow)
        self.set_workflow(self.tab_params(workflow), f"the {title} tab")
        self.set_status(f"{title}: parameters taken from its tab.")

    @ren.safe_call
    def edit_workflow(self):
        workflow = self.current_workflow()
        entry = self.workflow_entry(workflow) if workflow else None
        if entry is None:
            raise ValueError("No parameters for this workflow yet: Get "
                             "from tab.")
        params = copy.deepcopy(entry["params"])
        if self.edit_params_dialog(f"{jcore.workflow_title(workflow)}: "
                                   f"parameters", params):
            entry["params"] = params
            entry["updated"] = jcore.now()
            self.fill_workflows()
            if self.list_path:
                self.save()

    def edit_params_dialog(self, title, params, editable=True,
                           note="Double-click a value to edit it."):
        """Show and edit parameters (in place): True if accepted (read-only:
        shown only, False)."""
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        layout = QVBoxLayout(dialog)
        table = ParamTable()
        table.set_params(params, editable)
        errors = QLabel(note)
        errors.setWordWrap(True)
        table.failed.connect(lambda text: errors.setText(text))
        layout.addWidget(table, 1)
        layout.addWidget(errors)
        if editable:
            dialog_buttons(dialog, layout)
        else:
            buttons = QDialogButtonBox(QDialogButtonBox.Close)
            buttons.rejected.connect(dialog.reject)
            layout.addWidget(buttons)
        geometry = self.window().geometry()
        dialog.resize(round(geometry.width() * 0.45),
                      round(geometry.height() * 0.7))
        run = getattr(self, "exec_params_dialog", None) or \
            (lambda d, t: d.exec())
        return run(dialog, table) == QDialog.Accepted and editable

    @staticmethod
    def params_editable(job):
        """A job's parameters can be edited before it runs (draft), or
        before it is retried (failed, cancelled)."""
        return job["status"] in (jcore.DRAFT, jcore.FAILED,
                                 jcore.CANCELLED)

    def edit_job_params(self, row):
        """Double-click on a job, or Edit parameters...: its parameters in
        a window (read-only once it is queued, running or completed)."""
        if not 0 <= row < len(self.jobs):
            return
        job = self.jobs[row]
        editable = self.params_editable(job)
        params = copy.deepcopy(job["params"])
        title = f"{job['name']} (job {job['id']:03d}, " \
                f"{job['workflow_name']}): parameters"
        note = "Double-click a value to edit it." if editable else \
            f"Read-only: the job is {job['status']} (parameters can be " \
            f"edited for draft, failed or cancelled jobs)."
        if not self.edit_params_dialog(title, params, editable, note):
            return
        if params == job["params"]:
            return
        dataset_changed = jcore.dataset_of(params) != \
            jcore.dataset_of(job["params"])
        job["params"] = params
        # The user took over the parameters checked when the job was added
        job["problems"] = []
        if dataset_changed:
            job["name"] = jcore.job_name_of(jcore.dataset_of(params),
                                            jcore.workflow_of(params))
        self.update_row(row)
        self.save()
        if self.details_job is job:
            self.show_details(job)
        self.set_status(f"Parameters of job {job['id']:03d} "
                        f"({job['name']}) changed.")

    # Jobs: adding
    def next_id(self):
        job_id = self.job_list["next_id"]
        self.job_list["next_id"] += 1
        return job_id

    @ren.safe_call
    def add_job_of_tab(self, workflow):
        """'Add to job list' of a processing tab: a draft job of its
        parameters; they become the tab's workflow (for Batch add)."""
        return self.add_job_from_params(
            self.tab_params(workflow, with_inputs=True))

    def add_job_from_params(self, params):
        workflow = jcore.workflow_of(params)
        title = jcore.workflow_title(workflow)
        self.set_workflow(params, f"the {title} tab")
        job = jcore.make_job(self.next_id(), params, title)
        self.jobs.append(job)
        self.fill_table()
        self.save()
        self.set_status(f"Job {job['id']} ({job['name']}, {title}) added to "
                        f"the job list. Batch add applies the workflow to "
                        f"other datasets.")
        return job

    @ren.safe_call
    def add_job(self):
        self.open_add_dialog(batch=False)

    @ren.safe_call
    def batch_add(self):
        self.open_add_dialog(batch=True)

    def add_paths(self, paths):
        """Data browser -> Batch add with these datasets."""
        try:
            self.open_add_dialog(True, [{"path": p} for p in paths])
        except ValueError as error:
            QMessageBox.critical(self, "Error", str(error))

    def on_workflow_menu(self, pos):
        """Right-click on a workflow: add a job (one dataset) or jobs
        (several datasets) with it."""
        item = self.workflow_list.itemAt(pos)
        if item is None:
            return
        self.workflow_list.setCurrentItem(item)
        menu = QMenu(self)
        single = menu.addAction("Add to job list...")
        single.setToolTip("A job of this workflow on one dataset.")
        batch = menu.addAction("Batch add...")
        batch.setToolTip("Jobs of this workflow on several datasets (scan "
                         "numbers, files, folders or a scan list).")
        chosen = self.exec_menu(menu, pos)
        if chosen is single:
            self.add_job_with_workflow(False)
        elif chosen is batch:
            self.add_job_with_workflow(True)

    def exec_menu(self, menu, pos):
        return menu.exec(self.workflow_list.viewport().mapToGlobal(pos))

    @ren.safe_call
    def add_job_with_workflow(self, batch):
        self.open_add_dialog(batch)

    # Custom scripts (kept in the user configuration)
    def fill_custom_scripts(self):
        self.script_list.clear()
        for path in self.custom_scripts:
            item = QListWidgetItem(os.path.basename(path))
            item.setData(Qt.UserRole, path)
            item.setToolTip(path + ("" if os.path.isfile(path) else
                                    " (not found)"))
            if not os.path.isfile(path):
                item.setForeground(QColor("#9a9a9a"))
            self.script_list.addItem(item)

    def save_custom_scripts(self):
        util.update_config(job_custom_scripts=self.custom_scripts)
        self.fill_custom_scripts()

    @ren.safe_call
    def add_custom_script(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add Python scripts (several can be selected)",
            self.last_folder("custom_script"),
            "Python scripts (*.py);;All files (*.*)")
        if not paths:
            return
        self.remember_folder("custom_script", paths[0])
        added = [os.path.abspath(p) for p in paths
                 if os.path.abspath(p) not in self.custom_scripts]
        self.custom_scripts += added
        self.save_custom_scripts()
        self.script_list.setCurrentRow(len(self.custom_scripts) - 1)
        self.set_status(f"{len(added)} script(s) added.")

    def selected_script(self):
        item = self.script_list.currentItem()
        if item is None or not item.isSelected():
            raise ValueError("Select a script!")
        return item.data(Qt.UserRole)

    @ren.safe_call
    def remove_custom_script(self):
        path = self.selected_script()
        self.custom_scripts.remove(path)
        self.save_custom_scripts()
        self.set_status(f"{os.path.basename(path)} removed from the list "
                        f"(the file is kept).")

    def script_menu(self, position):
        item = self.script_list.itemAt(position)
        if item is None:
            return
        self.script_list.setCurrentItem(item)
        menu = QMenu(self)
        exists = os.path.isfile(item.data(Qt.UserRole))
        for text, func in (("Edit script...", self.edit_custom_script),
                           (None, None),
                           ("Add to job...",
                            lambda: self.add_script_jobs(False)),
                           ("Batch add...",
                            lambda: self.add_script_jobs(True)),
                           (None, None),
                           ("Remove script", self.remove_custom_script)):
            if text is None:
                menu.addSeparator()
                continue
            action = menu.addAction(text)
            action.triggered.connect(func)
            action.setEnabled(exists or text == "Remove script")
        menu.exec(self.script_list.viewport().mapToGlobal(position))

    @ren.safe_call
    def edit_custom_script(self):
        """Edit the selected script (Save as: the new script is added to
        the list)."""
        path = self.selected_script()
        if not os.path.isfile(path):
            raise ValueError(f"No such script: {path}")
        saved = editor.edit_script(self, path,
                                   getattr(self, "exec_editor", None))
        if saved and saved not in self.custom_scripts:
            self.custom_scripts.append(saved)
            self.save_custom_scripts()
            self.script_list.setCurrentRow(len(self.custom_scripts) - 1)
        if saved:
            self.set_status(f"{os.path.basename(saved)} saved.")
        return saved

    @ren.safe_call
    def add_script_jobs(self, batch):
        """Jobs of the selected script with the values given (the script
        itself is not changed)."""
        path = self.selected_script()
        if not os.path.isfile(path):
            raise ValueError(f"No such script: {path}")
        jobs = cscripts.ask_jobs(self, path, batch,
                                 getattr(self, "exec_script_dialog", None))
        for name, arguments in jobs:
            job = jcore.make_job(self.next_id(),
                                 cscripts.script_params(path, arguments),
                                 f"Script: {os.path.basename(path)}", name)
            self.jobs.append(job)
        if jobs:
            self.fill_table()
            self.save()
            self.set_status(f"{len(jobs)} job(s) of "
                            f"{os.path.basename(path)} added.")
        return jobs

    def ensure_workflow(self, workflow):
        """A workflow's parameters, taken from its tab if it has none."""
        if self.workflow_entry(workflow) is None:
            title = jcore.workflow_title(workflow)
            self.set_workflow(self.tab_params(workflow), f"the {title} tab")
        return self.workflow_entry(workflow)

    def open_add_dialog(self, batch, rows=()):
        dialog = AddJobsDialog(
            self, self.workflow_choices(), self.current_workflow(), batch,
            rows)
        while dialog.exec() == QDialog.Accepted:
            try:
                workflow, rows = dialog.values()
                self.ensure_workflow(workflow)
            except ValueError as error:
                QMessageBox.critical(self, "Error", str(error))
                continue
            self.add_jobs(workflow, rows)
            return

    def add_jobs(self, workflow, rows):
        """Jobs of a workflow applied to datasets."""
        entry = self.ensure_workflow(workflow)
        title = jcore.workflow_title(workflow)
        added, warnings = [], []
        for row in rows:
            params, problems = jcore.apply_dataset(
                entry["params"], row["path"], center=row.get("center"),
                crop_left=row.get("crop_left"),
                dark_flat=row.get("dark_flat"),
                metadata=row.get("metadata"), flat=row.get("flat"),
                dark=row.get("dark"))
            job = jcore.make_job(self.next_id(), params, title,
                                 problems=problems)
            self.jobs.append(job)
            added.append(job)
            if problems:
                warnings.append(f"{job['name']}: {', '.join(problems)}")
        self.fill_table()
        self.save()
        self.set_status(f"{len(added)} job(s) added ({title}).")
        if warnings:
            QMessageBox.warning(self, "Jobs to check", "Fix their "
                                "parameters (Job details) before running "
                                "them:\n" + "\n".join(warnings[:20]))
        return added

    # Jobs: table
    def job_by_id(self, job_id):
        for job in self.jobs:
            if job["id"] == job_id:
                return job
        return None

    def selected_jobs(self):
        rows = sorted({index.row() for index in self.table.selectedIndexes()})
        return [self.jobs[row] for row in rows if row < len(self.jobs)]

    def target_jobs(self):
        """The jobs the actions apply to: the selected ones."""
        return self.selected_jobs()

    def fill_table(self):
        self.updating = True
        try:
            selected = {job["id"] for job in self.selected_jobs()}
            self.table.setRowCount(len(self.jobs))
            for row in range(len(self.jobs)):
                self.update_row(row)
            # The selection follows the jobs (moved, added or removed)
            model = self.table.selectionModel()
            model.clearSelection()
            flags = QItemSelectionModel.SelectionFlag.Select | \
                QItemSelectionModel.SelectionFlag.Rows
            for row, job in enumerate(self.jobs):
                if job["id"] in selected:
                    model.select(self.table.model().index(row, 0), flags)
        finally:
            self.updating = False
        self.update_summary()
        self.on_job_selected()

    @staticmethod
    def target_text(job):
        resources = job.get("resources") or {}
        if not resources:
            return "-"
        return "Local" if resources["target"] == jcore.LOCAL else "Slurm"

    def update_row(self, row):
        job = self.jobs[row]
        updating, self.updating = self.updating, True
        try:
            params = job["params"]
            output = job["run_folder"] or \
                self.edit_output.text().strip() or \
                params["output"].get("base_folder", "")
            symbol = STATUS_SYMBOLS.get(job["status"], "")
            status = job["status"].capitalize()
            if job["status"] == jcore.DRAFT and job.get("problems"):
                status += " (check)"
            values = {COL_ID: f"{job['id']:03d}", COL_NAME: job["name"],
                      COL_WORKFLOW: job["workflow_name"],
                      COL_DATA: jcore.dataset_text(params),
                      COL_OUTPUT: output, COL_TARGET: self.target_text(job),
                      COL_STATUS: f"{symbol} {status}",
                      COL_ELAPSED: jcore.duration_text(
                          jcore.elapsed_seconds(job)),
                      COL_JOB_ID: job["slurm_id"] or "-"}
            for col, text in values.items():
                item = self.table.item(row, col)
                if item is None:
                    item = QTableWidgetItem()
                    item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                    self.table.setItem(row, col, item)
                item.setText(text)
                if col in (COL_ID, COL_TARGET, COL_ELAPSED, COL_JOB_ID):
                    item.setTextAlignment(Qt.AlignCenter)
            self.table.item(row, COL_DATA).setToolTip(
                jcore.dataset_text(params))
            self.table.item(row, COL_OUTPUT).setToolTip(output)
            self.table.item(row, COL_TARGET).setToolTip(
                jcore.resources_text(job.get("resources")) if
                job.get("resources") else "Not run yet: on the cluster if "
                "connected, else on this computer.")
            status_item = self.table.item(row, COL_STATUS)
            status_item.setForeground(QColor(STATUS_COLORS.get(
                job["status"], "#7f7f7f")))
            tip = job["status"] + (f": {job['message']}" if job["message"]
                                   else "")
            if job.get("problems") and job["status"] == jcore.DRAFT:
                tip += "\nTo check: " + ", ".join(job["problems"])
            status_item.setToolTip(tip)
            bar = self.table.cellWidget(row, COL_PROGRESS)
            if bar is None:
                bar = QProgressBar()
                bar.setRange(0, 100)
                bar.setFixedHeight(util.BTN_H - 10)
                self.table.setCellWidget(row, COL_PROGRESS, bar)
            percent = self.percent(job)
            bar.setValue(percent)
            bar.setFormat(f"{percent}%")
        finally:
            self.updating = updating

    @staticmethod
    def percent(job):
        return 100 if job["status"] == jcore.COMPLETED else \
            int(round(100 * job.get("progress", 0.0)))

    def update_job(self, job):
        if job in self.jobs:
            self.update_row(self.jobs.index(job))
        if job is self.details_job:
            self.show_details(job, keep_params=True)

    def update_summary(self):
        counts = {}
        for job in self.jobs:
            counts[job["status"]] = counts.get(job["status"], 0) + 1
        order = (jcore.COMPLETED, jcore.RUNNING, jcore.STOPPING,
                 jcore.QUEUED, jcore.PENDING, jcore.FAILED, jcore.CANCELLED,
                 jcore.DRAFT)
        parts = [f"{counts[s]} {s}" for s in order if counts.get(s)]
        self.lbl_summary.setText(
            f"{len(self.jobs)} job(s)" + (f" ({', '.join(parts)})"
                                          if parts else ""))

    # Jobs: details
    def on_job_selected(self):
        jobs = self.selected_jobs()
        self.show_details(jobs[0] if len(jobs) == 1 else None)
        # An open Preview tab shows the output of the selected job
        self.on_detail_tab(self.detail_tabs.currentIndex())

    def show_details(self, job, keep_params=False):
        changed = job is not self.details_job
        self.details_job = job
        if changed:
            self.close_preview()
        if job is None:
            self.lbl_details.setText("Job details: select a job")
            self.param_table.set_params(None, False)
            for widget in (self.text_resources, self.text_log,
                           self.text_command):
                widget.clear()
            return
        self.lbl_details.setText(f"Job details: <b>{job['name']}</b> "
                                 f"(job {job['id']:03d}, "
                                 f"{job['workflow_name']})")
        editable = job["status"] not in jcore.ACTIVE
        if changed or not keep_params:
            self.param_table.set_params(job["params"], editable)
        else:
            # The job's status changed (e.g. draft -> running)
            self.param_table.set_editable(editable)
        if job.get("resources"):
            text = "Used by the run: " + jcore.resources_text(
                job["resources"])
        else:
            try:
                now = jcore.resources_text(self.run_resources())
            except ValueError as error:
                now = str(error)
            text = f"Not run yet. With the current Settings: {now}"
        self.text_resources.setPlainText(text)
        self.text_command.setPlainText(self.command_text(job))
        self.show_log(job, force=changed)

    def command_text(self, job):
        if not job["run_folder"]:
            return "Not run yet."
        resources = job.get("resources") or {}
        command = f"cd {job['run_folder']}\n{resources.get('python', '')} " \
                  f"-u {job['script']}"
        if resources.get("target") != jcore.SLURM:
            return f"Local, on {job['host']}:\n{command}"
        sbatch = os.path.join(job["run_folder"], jcore.SBATCH_NAME)
        try:
            with open(sbatch) as file:
                text = file.read()
        except OSError:
            text = "(batch script not found)"
        return f"sbatch {sbatch}\n\n{text}"

    def show_log(self, job, force=False):
        if not job["run_folder"]:
            self.text_log.setPlainText("Not run yet.")
            return
        if not force and job["status"] not in jcore.ACTIVE:
            return
        text = jcore.read_log_tail(os.path.join(job["run_folder"],
                                                rutil.RUN_LOG))
        if text != self.text_log.toPlainText():
            self.text_log.setPlainText(text)
            bar = self.text_log.verticalScrollBar()
            bar.setValue(bar.maximum())

    def on_param_edited(self, path):
        job = self.details_job
        if job is None:
            return
        # The user took over the parameters checked when the job was added
        job["problems"] = []
        if path in (("inputs", "data", "path"), ("datasets",)):
            job["name"] = jcore.job_name_of(jcore.dataset_of(job["params"]),
                                            job["params"]["workflow"])
        self.update_row(self.jobs.index(job))
        self.save()

    # Preview of the outputs
    def close_preview(self):
        if self.preview is not None:
            self.preview.close()
        self.preview = None
        self.preview_job = None
        item = self.p_preview.image_item
        item.clear()
        item.raw_data = None
        self.set_title(self.p_preview, "")
        self.slider_preview.set_range(0)

    def on_detail_tab(self, _index):
        """The Preview tab shows the current output of the job."""
        job = self.details_job
        if self.detail_tabs.currentWidget() is self.preview_page and \
                job is not None and job["run_folder"] and \
                (self.preview is None or self.preview_job is not job):
            self.load_preview(job, auto_range=True)

    @ren.safe_call
    def show_preview(self):
        job = self.details_job
        if job is None or not job["run_folder"]:
            raise ValueError("Select a job that ran!")
        self.detail_tabs.setCurrentWidget(self.preview_page)
        self.load_preview(job, auto_range=True)

    def load_preview(self, job, auto_range=False):
        """The images of the job's output (the last one shown while it
        grows)."""
        old = len(self.preview) if self.preview is not None and \
            self.preview_job is job else 0
        index = self.slider_preview.value()
        if self.preview is not None:
            self.preview.close()
        try:
            self.preview = jcore.RunPreview(job["run_folder"], job["params"])
        except Exception as error:
            self.preview = None
            self.set_status(f"Preview: {error}")
            return
        self.preview_job = job
        count = len(self.preview)
        self.slider_preview.set_range(max(count - 1, 0))
        if not count:
            self.p_preview.image_item.clear()
            self.set_title(self.p_preview, "No output yet")
            return
        at_end = old == 0 or index >= old - 1
        self.slider_preview.set_value(count - 1 if at_end and
                                      job["status"] in jcore.ACTIVE
                                      else min(index, count - 1),
                                      notify=False)
        self.show_preview_image(auto_range)

    def show_preview_image(self, auto_range=False):
        if self.preview is None or not len(self.preview):
            return
        number = self.slider_preview.value()
        try:
            image = self.preview.image(number)
        except Exception as error:
            self.set_status(f"Preview: {error}")
            return
        old = getattr(self.p_preview.image_item, "raw_data", None)
        self.show_image(self.p_preview, image, auto_range=auto_range or
                        getattr(old, "shape", None) != image.shape)
        self.set_title(self.p_preview, f"{self.preview_job['name']} | "
                       f"{self.preview.labels[number]} | {number + 1}/"
                       f"{len(self.preview)}")

    def loaded_datasets(self):
        return [self.preview] if self.preview is not None else []

    # Jobs: removing
    @ren.safe_call
    def remove_jobs(self):
        jobs = self.target_jobs()
        if not jobs:
            return
        if any(j["status"] in jcore.ACTIVE for j in jobs):
            raise ValueError("Cancel the running or queued jobs first "
                             "(jobs that can't be followed any more: Mark "
                             "as failed, right click)!")
        answer = QMessageBox.question(
            self, "Remove jobs", f"Remove {len(jobs)} job(s) from the list? "
            f"Their run folders are kept.")
        if answer != QMessageBox.Yes:
            return
        for job in jobs:
            self.jobs.remove(job)
        self.fill_table()
        self.save()

    def job_menu(self, position):
        """Context menu of the jobs table."""
        if self.table.itemAt(position) is None:
            return
        menu = QMenu(self)
        row = self.table.rowAt(position.y())
        job = self.jobs[row] if 0 <= row < len(self.jobs) else None
        if job is not None:
            menu.addAction("Edit parameters..." if self.params_editable(job)
                           else "Show parameters...").triggered.connect(
                lambda _c=False, r=row: self.edit_job_params(r))
            menu.addSeparator()
        for text, func in (("Remove", self.remove_jobs),
                           ("Cancel", self.cancel_jobs),
                           ("Retry", self.retry_jobs),
                           (None, None),
                           ("Mark as failed...", self.mark_jobs_failed)):
            if text is None:
                menu.addSeparator()
                continue
            menu.addAction(text).triggered.connect(
                lambda _c=False, f=func: f())
        try:
            menu.exec(self.table.viewport().mapToGlobal(position))
        finally:
            menu.deleteLater()

    @ren.safe_call
    def mark_jobs_failed(self):
        """Way out for jobs that can't be followed any more (e.g. a Slurm
        job gone from sacct, a local job of a lost computer): they are
        marked as failed, nothing is stopped."""
        jobs = [j for j in self.target_jobs() if j["status"] in jcore.ACTIVE]
        if not jobs:
            raise ValueError("Select running or queued jobs!")
        alive = [j for j in jobs if
                 (j.get("resources") or {}).get("target") == jcore.LOCAL and
                 j["status"] in jcore.LAUNCHED and
                 j["host"] == self.this_host and
                 jcore.pid_running(j["pid"], j.get("script"))]
        if alive:
            raise ValueError("Job(s) " + ", ".join(
                f"{j['id']:03d}" for j in alive) + " still run on this "
                "computer: use Cancel.")
        answer = QMessageBox.question(
            self, "Mark as failed", f"Mark {len(jobs)} job(s) as failed? "
            f"They are not followed any more; processes or Slurm jobs that "
            f"may still run are not stopped.")
        if answer != QMessageBox.Yes:
            return
        for job in jobs:
            self.set_job_status(job, jcore.FAILED,
                                f"marked as failed (was {job['status']})")
            self.local_procs.pop(job["id"], None)
            self.stop_times.pop(job["id"], None)
            self.update_job(job)
        self.update_summary()
        self.save()
        self.set_status(f"{len(jobs)} job(s) marked as failed.")

    # Runs
    def active_jobs(self, local_only=False):
        return [j for j in self.jobs if j["status"] in jcore.ACTIVE and
                (not local_only or (j.get("resources") or {}).get(
                    "target") == jcore.LOCAL)]

    def set_job_status(self, job, status, message=""):
        job["status"] = status
        job["message"] = message
        if status in jcore.FINAL:
            job["ended"] = jcore.now()
            if status == jcore.COMPLETED:
                job["progress"] = 1.0

    @ren.safe_call
    def run_all(self):
        jobs = [j for j in self.jobs if j["status"] == jcore.DRAFT]
        if not jobs:
            raise ValueError("No draft jobs: add jobs, or use Retry for "
                             "ended ones.")
        self.launch(jobs)

    @ren.safe_call
    def run_selected(self):
        jobs = [j for j in self.target_jobs()
                if j["status"] not in jcore.ACTIVE]
        if not jobs:
            raise ValueError("Select jobs that are not running!")
        ended = [j for j in jobs if j["status"] in jcore.FINAL]
        if ended:
            answer = QMessageBox.question(
                self, "Run again", f"Run {len(ended)} ended job(s) again, "
                f"in new run folders?")
            if answer != QMessageBox.Yes:
                return
        self.launch(jobs)

    @ren.safe_call
    def retry_jobs(self):
        jobs = [j for j in self.target_jobs()
                if j["status"] in (jcore.FAILED, jcore.CANCELLED)]
        if not jobs:
            raise ValueError("Select failed or cancelled jobs!")
        self.launch(jobs)

    def launch(self, jobs):
        """Run jobs with the Settings: submitted to the cluster if
        connected, else queued on this computer."""
        base = self.output_base()
        resources = self.run_resources()
        ready, problems = [], []
        for job in jobs:
            issues = [p for p in jcore.check_job(job)
                      if p != "no output base folder"]
            if issues:
                problems.append(f"{job['name']}: {', '.join(issues)}")
            else:
                ready.append(job)
        if problems:
            text = "\n".join(problems[:15]) + (
                f"\n... ({len(problems)} jobs)" if len(problems) > 15
                else "")
            if not ready:
                raise ValueError(f"No job can run:\n{text}")
            answer = QMessageBox.question(
                self, "Jobs with problems", f"{text}\n\nRun the "
                f"{len(ready)} other job(s)?")
            if answer != QMessageBox.Yes:
                return
        for job in ready:
            job["params"]["output"]["base_folder"] = base
        if resources["target"] == jcore.SLURM:
            self.submit_slurm(ready, resources)
            return
        for job in ready:
            jcore.clear_run(job)
            job.update(status=jcore.QUEUED, resources=dict(resources))
            self.update_job(job)
        self.update_summary()
        self.save()
        self.start_next_local()
        other = rutil.running_workflow(self)
        if other:
            self.set_status(f"{len(ready)} job(s) queued on this computer: "
                            f"they start when the run of the {other} "
                            f"ends (one workflow at a time).")
        else:
            self.set_status(f"{len(ready)} job(s) queued on this computer, "
                            f"run one after another.")

    def local_jobs(self, *statuses):
        return [j for j in self.jobs if j["status"] in statuses and
                (j.get("resources") or {}).get("target") == jcore.LOCAL]

    def local_run_active(self):
        """Local jobs running or queued (one workflow runs at a time on
        this computer)."""
        return bool(self.local_jobs(jcore.QUEUED) or [
            j for j in self.local_jobs(jcore.RUNNING, jcore.STOPPING)
            if j.get("host") == self.this_host])

    def local_run_folders(self):
        return [j["run_folder"] for j in self.local_jobs(
            jcore.RUNNING, jcore.STOPPING)
            if j.get("host") == self.this_host and j.get("run_folder")]

    def start_next_local(self):
        """Start the first queued local job, if none is running and no tab
        runs a workflow."""
        if self.local_jobs(jcore.RUNNING, jcore.STOPPING) or \
                rutil.running_workflow(self):
            return
        for job in self.jobs:
            if job["status"] != jcore.QUEUED:
                continue
            params = copy.deepcopy(job["params"])
            try:
                run_folder, script = jcore.prepare_run(params)
                job.update(run_folder=run_folder, script=script,
                           started=jcore.now(), host=self.this_host,
                           progress=0.0)
                proc = jcore.start_local(
                    job["resources"]["python"], script,
                    os.path.join(run_folder, rutil.RUN_LOG))
            except Exception as error:
                self.set_job_status(job, jcore.FAILED, str(error))
                self.update_job(job)
                continue
            job.update(pid=proc.pid, status=jcore.RUNNING, message="")
            self.local_procs[job["id"]] = proc
            self.update_job(job)
            self.set_status(f"Running job {job['id']:03d} ({job['name']}).")
            break
        self.update_summary()
        self.save()

    def finish_local(self, job, returncode):
        """A local job's process ended: its status from its run record,
        and the temporary files of a killed run deleted."""
        status, message = jcore.finished_status(job["run_folder"],
                                                returncode)
        if status == jcore.FAILED and job["id"] in self.stop_times:
            # Stopped before the script could end cleanly
            status, message = jcore.CANCELLED, "stopped"
        if status != jcore.COMPLETED:
            record = jcore.run_record(job["run_folder"]) or {}
            if "output" in record:
                jcore.cleanup_run(job["run_folder"], record)
        self.set_job_status(job, status, message)
        self.local_procs.pop(job["id"], None)
        self.stop_times.pop(job["id"], None)

    @ren.safe_call
    def cancel_jobs(self):
        jobs = [j for j in self.target_jobs() if j["status"] in jcore.ACTIVE]
        if not jobs:
            raise ValueError("Select running or queued jobs!")
        self.stop_jobs(jobs)

    def stop_jobs(self, jobs):
        slurm_ids = []
        for job in jobs:
            resources = job.get("resources") or {}
            if job["status"] == jcore.QUEUED:
                jcore.clear_run(job)
                job["message"] = "removed from the queue"
            elif resources.get("target") == jcore.LOCAL and \
                    job["status"] == jcore.RUNNING:
                if job["host"] != self.this_host:
                    job["message"] = f"runs on {job['host']}: stop it there"
                else:
                    jcore.signal_local(job["pid"])
                    self.stop_times[job["id"]] = time.monotonic()
                    self.set_job_status(job, jcore.STOPPING,
                                        "stop requested")
            elif resources.get("target") == jcore.SLURM and \
                    job["status"] in jcore.LAUNCHED:
                if self.client is None:
                    job["message"] = "connect to the cluster to cancel it"
                else:
                    slurm_ids.append(job["slurm_id"])
                    job["message"] = "cancel requested"
            self.update_job(job)
        if slurm_ids:
            client = self.client
            self.in_thread(lambda: client.cancel(slurm_ids),
                           lambda _r: self.poll_slurm(force=True),
                           self.on_slurm_error)
        self.update_summary()
        self.save()

    @ren.safe_call
    def refresh_jobs(self):
        self.tick()
        self.poll_slurm(force=True)
        self.refresh_progress(force=True)
        if self.resource_pages.currentIndex() == 1:
            self.refresh_cluster()
        self.fill_table()

    def tick(self):
        """Follow the local jobs (end, stop timeout, next job), the
        progress, Slurm and the cluster view (auto-refresh), the details
        and the preview."""
        changed = False
        for job in self.jobs:
            if (job.get("resources") or {}).get("target") != jcore.LOCAL or \
                    job["status"] not in (jcore.RUNNING, jcore.STOPPING) or \
                    job["host"] != self.this_host:
                continue
            proc = self.local_procs.get(job["id"])
            if proc is not None:
                code = proc.poll()
                alive = code is None
            else:
                code = None
                alive = jcore.pid_running(job["pid"], job.get("script"))
            started = self.stop_times.get(job["id"])
            if alive and started is not None and \
                    time.monotonic() - started > rutil.STOP_TIMEOUT:
                jcore.signal_local(job["pid"], kill=True)
            if not alive:
                self.refresh_progress(job)
                self.finish_local(job, code)
                self.update_job(job)
                self.set_status(f"Job {job['id']:03d} ({job['name']}) "
                                f"{job['status']}" + (
                                    f": {job['message']}" if job["message"]
                                    else "."))
                changed = True
        if changed:
            self.start_next_local()
            self.update_summary()
            self.save()
        elif self.local_jobs(jcore.QUEUED) and not self.local_jobs(
                jcore.RUNNING, jcore.STOPPING) and \
                not rutil.running_workflow(self):
            # Waiting for the run of a tab to end
            self.start_next_local()
        self.refresh_progress()
        if self.check_auto_refresh.isChecked():
            self.poll_slurm()
        job = self.details_job
        if job is not None and job["status"] in jcore.ACTIVE:
            self.show_details(job, keep_params=True)
            if self.detail_tabs.currentWidget() is self.preview_page and \
                    self.preview_job is job and time.monotonic() - \
                    self.last_preview >= PROGRESS_S:
                self.last_preview = time.monotonic()
                self.load_preview(job)

    def refresh_progress(self, job=None, force=False):
        """Progress (from the logs) and elapsed time of the running jobs."""
        if job is None:
            if not force and time.monotonic() - self.last_progress < \
                    PROGRESS_S:
                return
            self.last_progress = time.monotonic()
            jobs = [j for j in self.jobs if j["status"] in
                    (jcore.RUNNING, jcore.STOPPING)]
        else:
            jobs = [job]
        for item in jobs:
            text = jcore.read_log_tail(os.path.join(item["run_folder"],
                                                    rutil.RUN_LOG), 20000)
            item["progress"] = jcore.progress_from_log(text)
            if item in self.jobs:
                self.update_row(self.jobs.index(item))

    # Slurm
    def show_prompts(self, title, instructions, prompts):
        """Questions of the cluster's login (password, Duo): the answers go
        to self.prompt_answers (None if cancelled)."""
        answers = []
        for text, echo in prompts:
            label = "\n".join(p for p in (instructions.strip(), text) if p)
            value, ok = QInputDialog.getText(
                self, title or "Cluster login", label,
                QLineEdit.Normal if echo else QLineEdit.Password)
            if not ok:
                self.prompt_answers = None
                return
            answers.append(value)
        self.prompt_answers = answers

    def ask_prompts(self, title, instructions, prompts):
        """Called in the connection thread: the questions are asked in the
        GUI thread; blocks until answered."""
        answered = threading.Event()

        def ask(_value):
            self.show_prompts(title, instructions, prompts)
            answered.set()

        self.prompt_answers = None
        self.results.put((ask, None))
        answered.wait()
        return self.prompt_answers

    def ask_host_key(self, host, kind, fingerprint):
        """Called in the connection thread for a host not in known_hosts:
        the user confirms its key in the GUI thread (default: No)."""
        answered = threading.Event()
        accepted = []

        def ask(_value):
            try:
                answer = QMessageBox.question(
                    self, "Unknown host",
                    f"The authenticity of host '{host}' can't be "
                    f"established.\n\n{kind} key fingerprint:\n"
                    f"{fingerprint}\n\nCheck it with your system "
                    f"administrator. Trust this host and save its key in "
                    f"~/.ssh/known_hosts?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                accepted.append(answer == QMessageBox.Yes)
            finally:
                answered.set()

        self.results.put((ask, None))
        answered.wait()
        return bool(accepted and accepted[0])

    def show_connection(self):
        connected = self.client is not None
        self.btn_connect.setText("Disconnect" if connected else "Connect")
        self.lbl_connection.setText("Connected" if connected
                                    else "Not connected")
        self.lbl_connection.setToolTip(
            f"Connected to {self.client_host} ({self.client_user}): jobs "
            f"are submitted to the cluster." if connected else
            "Not connected: the jobs run on this computer.")
        self.lbl_connection.setStyleSheet(
            f"color: {util.COLORS['green']};" if connected else "")
        for widget in (self.edit_host, self.edit_user):
            widget.setEnabled(not connected)
        if not connected:
            self.my_queue_table.setRowCount(0)
            self.users_table.setRowCount(0)
            self.last_cluster = None
            self.lbl_cluster.setText("Connect to the cluster (Settings).")
            self.lbl_nodes.setText("-")
            self.lbl_cluster_updated.setText("")
            for bar in (self.bar_cluster_cpus, self.bar_cluster_gpus,
                        self.bar_cluster_memory):
                self.set_bar(bar, 0.0, "")
        if self.details_job is not None:
            self.show_details(self.details_job, keep_params=True)

    @ren.safe_call
    def toggle_connection(self):
        if self.client is not None:
            self.client.connection.close()
            self.client = None
            self.show_connection()
            self.set_status("Disconnected from the cluster.")
            return
        host = self.edit_host.text().strip()
        user = self.edit_user.text().strip()
        if not host or not user:
            raise ValueError("Please give the node and the user name!")
        jcluster.paramiko_module()
        self.save_settings()
        connection = jcluster.SlurmConnection(host, user, self.ask_prompts,
                                              self.ask_host_key)
        self.btn_connect.setEnabled(False)
        self.lbl_connection.setText("Connecting...")

        def on_done(_result):
            self.set_client(jcluster.SlurmClient(connection), host, user)
            self.btn_connect.setEnabled(True)
            self.set_status(f"Connected to {host}: jobs run on the "
                            f"cluster.")

        def on_error(error):
            self.btn_connect.setEnabled(True)
            self.show_connection()
            text = f"Connection to {host} failed: {error}"
            self.set_status(f"Error: {text}")
            if isinstance(error, jcluster.HostKeyError) and \
                    error.reason == "changed":
                if self.ask_remove_host_key(error):
                    self.remove_host_key_and_reconnect(error)
                return
            QMessageBox.critical(self, "Connection failed", text)

        self.in_thread(connection.connect, on_done, on_error)

    def ask_remove_host_key(self, error):
        """The host key changed: offer to remove the old one (as
        ssh-keygen -R host) and connect again (default: Cancel)."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Host key changed")
        box.setText(str(error))
        box.setInformativeText(
            f"Only if your system administrator confirmed the new key: "
            f"remove the old key of {error.host} from known_hosts (as "
            f"'ssh-keygen -R {error.host}'; a backup is kept in "
            f"known_hosts.old) and connect again? You will be asked to "
            f"confirm the new key.")
        remove = box.addButton("Remove old key and reconnect",
                               QMessageBox.DestructiveRole)
        cancel = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        try:
            box.exec()
            return box.clickedButton() is remove
        finally:
            box.deleteLater()

    @ren.safe_call
    def remove_host_key_and_reconnect(self, error):
        count = jcluster.remove_known_host(error.path, error.host)
        self.set_status(f"Old key of {error.host} removed from "
                        f"{error.path} ({count} line(s); backup in "
                        f"{os.path.basename(error.path)}.old): connecting "
                        f"again.")
        if self.client is None:
            self.toggle_connection()

    def set_client(self, client, host, user):
        self.client = client
        self.client_host = host
        self.client_user = user
        self.show_connection()
        if self.resource_pages.currentIndex() == 1:
            self.refresh_cluster()
        self.poll_slurm(force=True)

    def on_slurm_error(self, error):
        self.polling = False
        self.cluster_busy = False
        if self.client is not None and \
                not getattr(self.client.connection, "connected", True):
            self.client = None
            self.show_connection()
            text = f"Connection to {self.client_host} lost: {error}"
            self.set_status(f"Error: {text}")
            QMessageBox.critical(self, "Connection lost", text)
            return
        self.set_status(f"Slurm: {error}")

    def submit_slurm(self, ready, resources):
        client = self.client
        items = [(job["id"], job["name"], copy.deepcopy(job["params"]))
                 for job in ready]

        def task(cancel_event):
            results, checked = [], set()
            for number, (job_id, name, params) in enumerate(items):
                if cancel_event.is_set():
                    break
                self.set_progress(f"Submitting job {number + 1}/"
                                  f"{len(items)}: {name}")
                try:
                    run_folder, script = jcore.prepare_run(params)
                    base = params["output"]["base_folder"]
                    if base not in checked:
                        if not client.folder_exists(run_folder):
                            raise ValueError(
                                f"The cluster can't see {run_folder}: the "
                                f"output base must be on a file system "
                                f"shared with the cluster (same path).")
                        checked.add(base)
                    sbatch = os.path.join(run_folder, jcore.SBATCH_NAME)
                    with open(sbatch, "w") as file:
                        file.write(jcore.sbatch_script(name, run_folder,
                                                       script, resources))
                    slurm_id = client.submit(sbatch)
                    results.append((job_id, run_folder, script, slurm_id,
                                    ""))
                except Exception as error:
                    results.append((job_id, "", "", "", str(error)))
            return results

        def on_done(results):
            failed = []
            for job_id, run_folder, script, slurm_id, error in results:
                job = self.job_by_id(job_id)
                if job is None:
                    continue
                jcore.clear_run(job)
                job.update(resources=dict(resources), run_folder=run_folder,
                           script=script, started=jcore.now())
                if slurm_id:
                    job.update(status=jcore.PENDING, slurm_id=slurm_id,
                               message="waiting in the Slurm queue")
                else:
                    self.set_job_status(job, jcore.FAILED,
                                        f"not submitted: {error}")
                    failed.append(f"{job['name']}: {error}")
                self.update_job(job)
            self.update_summary()
            self.save()
            self.set_status(f"{len(results) - len(failed)} job(s) submitted "
                            f"to the cluster.")
            if failed:
                QMessageBox.warning(self, "Jobs not submitted",
                                    "\n".join(failed[:15]))
            self.poll_slurm(force=True)

        self.run_worker(task, on_done, "Slurm", "Submitting the jobs...")

    def poll_slurm(self, force=False):
        """States of the list's Slurm jobs (sacct) and the cluster view,
        every auto-refresh interval."""
        if self.client is None or self.polling:
            return
        if not force and time.monotonic() - self.last_poll < \
                self.spin_refresh.value():
            return
        self.last_poll = time.monotonic()
        if self.resource_pages.currentIndex() == 1 and self.isVisible():
            self.refresh_cluster()
        ids = [j["slurm_id"] for j in self.jobs
               if (j.get("resources") or {}).get("target") == jcore.SLURM
               and j["status"] in jcore.LAUNCHED and j["slurm_id"]]
        if not ids:
            return
        self.polling = True
        client = self.client

        def on_done(states):
            self.polling = False
            self.apply_slurm_states(states)

        self.in_thread(lambda: client.states(ids), on_done,
                       self.on_slurm_error)

    def apply_slurm_states(self, states):
        changed = False
        for job in self.jobs:
            if job["slurm_id"] not in states or \
                    job["status"] not in jcore.LAUNCHED:
                continue
            state, elapsed, node, exit_code = states[job["slurm_id"]]
            status = jcore.slurm_status(state)
            if status is None:
                continue
            if status in jcore.FINAL:
                self.refresh_progress(job)
                final, message = jcore.record_status(job["run_folder"])
                if final in jcore.FINAL:
                    status = final
                else:
                    # Exit code "0:11": killed by SIGSEGV (a crash)
                    sig = str(exit_code).partition(":")[2]
                    crash = jcore.gpu_crash_message(
                        job["run_folder"], -int(sig)) \
                        if sig.isdigit() and int(sig) else ""
                    message = (crash or jcore.last_error(job["run_folder"])
                               or f"Slurm: {state}, exit code {exit_code}")
                self.set_job_status(job, status, message)
            else:
                job["status"] = status
                job["message"] = (f"on {node}, {elapsed}" if
                                  status == jcore.RUNNING else
                                  "waiting in the Slurm queue")
            self.update_job(job)
            changed = True
        if changed:
            self.update_summary()
            self.save()

    # Resources: this computer or the cluster
    def show_resources_page(self, index):
        pages = self.resource_pages
        pages.setCurrentIndex(index)
        for number in range(pages.count()):
            pages.widget(number).setSizePolicy(
                QSizePolicy.Preferred, QSizePolicy.Preferred
                if number == index else QSizePolicy.Ignored)
        pages.adjustSize()
        self.resource_tabs.blockSignals(True)
        self.resource_tabs.setCurrentIndex(index)
        self.resource_tabs.blockSignals(False)
        if index == 0:
            self.refresh_resources(force=True)
        else:
            self.refresh_cluster()

    def refresh_cluster(self):
        if self.client is None:
            self.lbl_cluster.setText("Connect to the cluster (Settings) to "
                                     "see its jobs.")
            return
        if self.cluster_busy:
            return
        self.cluster_busy = True
        client = self.client

        def on_done(result):
            self.cluster_busy = False
            self.show_cluster(result)

        self.in_thread(client.cluster_state, on_done, self.on_slurm_error)

    @staticmethod
    def fill_rows(table, rows, bold_rows=()):
        table.setRowCount(len(rows))
        bold = QFont(table.font())
        bold.setBold(True)
        for row, values in enumerate(rows):
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if row in bold_rows:
                    item.setFont(bold)
                if col and isinstance(value, int):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(row, col, item)

    def show_cluster(self, state):
        """Availability of the nodes a job would run on, your jobs (named
        as in this job list) and the jobs of each user."""
        self.last_cluster = state
        usage = jcore.cluster_usage(
            state["nodes"], self.combo_device.currentData() == "GPU",
            jcore.SLURM_DEFAULTS.get("partition", ""))
        counts = usage["nodes"]
        self.lbl_nodes.setText(
            f"{usage['label']}: " + ", ".join(
                f"{counts[k]} {k}" for k in jcore.NODE_STATES if counts[k])
            if sum(counts.values()) else f"{usage['label']}: none")
        for bar, key, unit in ((self.bar_cluster_cpus, "cpus", ""),
                               (self.bar_cluster_gpus, "gpus", ""),
                               (self.bar_cluster_memory, "mem_gb", " GB")):
            used, total = usage[key]
            free = total - used
            text = f"{used:.0f} / {total:.0f}{unit} used, {free:.0f} free" \
                if total else "none"
            self.set_bar(bar, used / total if total else 0.0, text)
        names = {j["slurm_id"]: j["name"] for j in self.jobs
                 if j.get("slurm_id")}
        jobs = state["jobs"]
        mine = [j for j in jobs if j["user"] == self.client_user]
        self.fill_rows(self.my_queue_table, [
            (j["id"], names.get(j["id"], j["name"]), j["state"],
             j["time"] if j["state"] == "RUNNING" else
             jcore.start_text(j["start"])) for j in mine])
        users = jcore.user_summary(jobs)
        self.fill_rows(self.users_table, users,
                       [n for n, r in enumerate(users)
                        if r[0] == self.client_user])
        running = sum(1 for j in mine if j["state"] == "RUNNING")
        self.lbl_cluster.setText(
            f"{self.client_user}@{self.client_host}: {running} running, "
            f"{len(mine) - running} waiting.")
        self.lbl_cluster_updated.setText(
            f"Updated {time.strftime('%H:%M:%S')}" + (
                " (Auto-refresh)" if self.check_auto_refresh.isChecked()
                else " (Refresh to update)"))

    def refresh_resources(self, force=False):
        if self.resources_busy or not (self.isVisible() or force) or \
                self.resource_pages.currentIndex() != 0:
            return
        self.resources_busy = True

        def on_done(resources):
            self.resources_busy = False
            self.show_resources(resources)

        def on_error(_error):
            self.resources_busy = False

        self.in_thread(jcore.local_resources, on_done, on_error)

    @staticmethod
    def set_bar(bar, fraction, text):
        bar.setValue(int(round(min(max(fraction, 0.0), 1.0) * 100)))
        bar.setFormat(text)

    def show_resources(self, resources):
        cores, load = resources["cores"], resources["load"]
        gpus = resources["gpus"]
        self.lbl_cpu_info.setText(f"{cores} cores, {len(gpus)} GPU(s)")
        if load is None:
            self.set_bar(self.bar_load, 0.0, "n/a")
        else:
            self.set_bar(self.bar_load, load / cores,
                         f"{load:.1f} / {cores} cores")
        memory = resources["memory"]
        if memory is None:
            self.set_bar(self.bar_memory, 0.0, "n/a")
        else:
            total, available = memory
            used = total - available
            self.set_bar(self.bar_memory, used / total,
                         f"{used:.0f} / {total:.0f} GB")
        grid = self.resources_grid
        while len(self.gpu_bars) < len(gpus):
            number = len(self.gpu_bars)
            bars = (self.make_bar("GPU utilization."),
                    self.make_bar("GPU memory used."))
            row = 3 + 2 * number
            grid.addWidget(self.make_label(f"GPU {number}"), row, 0)
            grid.addWidget(bars[0], row, 1)
            grid.addWidget(self.make_label("GPU memory"), row + 1, 0)
            grid.addWidget(bars[1], row + 1, 1)
            self.gpu_bars.append(bars)
        for (name, usage, used, total), (bar_use, bar_mem) in zip(
                gpus, self.gpu_bars):
            self.set_bar(bar_use, usage / 100, f"{usage:.0f} %")
            bar_use.setToolTip(f"{name}: utilization.")
            self.set_bar(bar_mem, used / total if total else 0.0,
                         f"{used:.1f} / {total:.1f} GB")

    # Application
    def is_busy(self):
        # Local jobs are separate processes: they keep running when the
        # application closes
        return self.worker is not None

    def stop_processes(self):
        """On closing: the jobs go on (the list is saved); the cluster
        connection is closed."""
        self.timer.stop()
        self.resources_timer.stop()
        self.save()
        self.close_preview()
        if self.client is not None:
            self.client.connection.close()
        self.client = None
