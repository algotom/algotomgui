"""
Set rule dialog: where the HDF/NeXus files of a beamline keep the data,
angles, flat and dark fields (separate datasets, or an image key), and
where the scan folders are (to find a scan by its number).
"""

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox,
                               QFileDialog, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QVBoxLayout)

import algotomgui.lib.utilities as util
import algotomgui.lib.recon_utilities as rutil
from algotomgui.lib.recon_rendering import LABEL_W

# (kind, label, dimensions of its dataset, tooltip)
RULE_ROWS = (
    ("data", "Tomography data", (3,),
     "HDF path of the projections (3D), e.g. entry/data/data."),
    ("angles", "Angles", (1,),
     "HDF path of the rotation angles (1D, degrees), e.g. "
     "entry/data/rotation_angle."),
    ("flat", "Flat-field", (2, 3),
     "HDF path of the flat-field images (2D/3D), e.g. entry/data/flat."),
    ("dark", "Dark-field", (2, 3),
     "HDF path of the dark-field images (2D/3D), e.g. entry/data/dark."),
    ("image_key", "Image key", (1,),
     "HDF path of the image key (1D, one value per image of the data: 0 "
     "projection, 1 flat, 2 dark), e.g. "
     "entry1/tomo_entry/instrument/detector/image_key (Diamond Light "
     "Source)."))
# Rows of each layout
LAYOUT_ROWS = {util.RULE_SEPARATE: ("data", "angles", "flat", "dark"),
               util.RULE_IMAGE_KEY: ("data", "angles", "image_key")}
LAYOUTS = ((util.RULE_SEPARATE, "Separate flat and dark datasets"),
           (util.RULE_IMAGE_KEY, "Image key (flat and dark in the data, "
                                 "e.g. Diamond Light Source)"))
FOUND_COLOR = "#2e7d32"


def check_rule(path, rule):
    """{kind: (file, key) found, or None} of a rule in an HDF file."""
    found = {}
    for kind, _label, ndims, _tip in RULE_ROWS:
        try:
            found[kind] = rutil.hdf_link_target(path, rule[kind], ndims)
        except (OSError, ValueError):
            found[kind] = None
    return found


class ReadRuleDialog(QDialog):
    """The four HDF paths of the rule; a file can be checked (its datasets
    are listed to choose from)."""

    def __init__(self, parent=None, start_folder=""):
        super().__init__(parent)
        self.setWindowTitle("Set rule")
        self.setMinimumWidth(680)
        self.start_folder = start_folder
        self.sample = ""
        # The folder of the file checked last (kept in the configuration)
        last = (util.load_config() or {}).get("read_rule_folder", "")
        if last and os.path.isdir(last):
            self.start_folder = last
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        layout.setSpacing(util.UI_SPACING_L)
        box = QGroupBox("HDF paths")
        grid = QGridLayout(box)
        grid.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_L,
                                util.UI_MARGIN_M, util.UI_MARGIN_M)
        grid.setHorizontalSpacing(util.UI_SPACING_L)
        grid.setVerticalSpacing(util.UI_SPACING_ML)
        grid.setColumnMinimumWidth(0, LABEL_W)
        grid.setColumnStretch(1, 1)
        rule = util.read_rule()
        self.combos, self.marks, self.row_labels = {}, {}, {}
        self.combo_layout = QComboBox()
        for value, text in LAYOUTS:
            self.combo_layout.addItem(text, value)
        self.combo_layout.setToolTip(
            "How your files keep the flat and dark fields: separate "
            "datasets (Flat-field, Dark-field paths), or frames of the "
            "tomography data marked by an image key (0 projection, 1 flat, "
            "2 dark; e.g. Diamond Light Source NXtomo .nxs files linking to "
            "one .hdf file with all the images).")
        self.combo_layout.setFixedHeight(util.BTN_H)
        layout_label = QLabel("Layout")
        layout_label.setToolTip(self.combo_layout.toolTip())
        grid.addWidget(layout_label, 0, 0)
        grid.addWidget(self.combo_layout, 0, 1)
        for row, (kind, label, _ndims, tip) in enumerate(RULE_ROWS, 1):
            text = QLabel(label)
            text.setToolTip(tip)
            combo = QComboBox()
            combo.setEditable(True)
            combo.setToolTip(tip + " Type it, or choose it from a checked "
                             "file.")
            combo.setCurrentText(rule[kind])
            combo.setFixedHeight(util.BTN_H)
            combo.currentTextChanged.connect(lambda _t: self.update_marks())
            mark = QLabel("")
            mark.setMinimumWidth(110)
            # Shown once a file is checked: the fields fill the frame
            mark.hide()
            self.combos[kind], self.marks[kind] = combo, mark
            self.row_labels[kind] = text
            grid.addWidget(text, row, 0)
            grid.addWidget(combo, row, 1)
            grid.addWidget(mark, row, 2)
        layout.addWidget(box)
        paths_grid = grid
        box = QGroupBox("Scan numbers")
        grid = QGridLayout(box)
        grid.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_L,
                                util.UI_MARGIN_M, util.UI_MARGIN_M)
        grid.setHorizontalSpacing(util.UI_SPACING_L)
        grid.setColumnMinimumWidth(0, LABEL_W)
        grid.setColumnStretch(1, 1)
        tip = ("Type a scan number (e.g. 55) in an input path and press "
               "Enter: the HDF/nxs file of the scan's folder (scan_00055, "
               "not scan_00155) is used. Data: it fills the tomography data, "
               "angles, flat and dark fields; Flat or Dark: the flat and "
               "dark fields. Its folder is searched in these folders "
               "(comma-separated, in order), in the input base, its parent "
               "or its sub-folders.")
        label = QLabel("Scan folders")
        label.setToolTip(tip)
        self.edit_scan_folders = QLineEdit(rule["scan_folders"])
        self.edit_scan_folders.setToolTip(tip)
        self.edit_scan_folders.setFixedHeight(util.BTN_H)
        self.edit_scan_folders.setCursorPosition(0)
        grid.addWidget(label, 0, 0)
        grid.addWidget(self.edit_scan_folders, 0, 1)
        layout.addWidget(box)
        # The fields of both frames start at one x
        width = max([LABEL_W, label.sizeHint().width()] +
                    [w.sizeHint().width() for w in self.row_labels.values()])
        for each in (paths_grid, grid):
            each.setColumnMinimumWidth(0, width)
        self.set_layout(rule["layout"])
        self.combo_layout.currentIndexChanged.connect(
            lambda _i: self.on_layout())
        check_row = QHBoxLayout()
        check_row.setSpacing(util.UI_SPACING_L)
        self.btn_check = QPushButton("Check file")
        self.btn_check.setToolTip(
            "Choose an HDF/nxs file of your beamline: its datasets are "
            "listed in the drop lists, and each path is marked as found or "
            "not in it.")
        self.btn_check.clicked.connect(lambda _c=False: self.check_file())
        self.lbl_sample = QLabel("No file checked.")
        self.lbl_sample.setStyleSheet("color: gray;")
        self.lbl_sample.setTextInteractionFlags(Qt.TextSelectableByMouse)
        check_row.addWidget(self.btn_check)
        check_row.addWidget(self.lbl_sample, 1)
        layout.addLayout(check_row)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok |
                                   QDialogButtonBox.Cancel)
        self.btn_defaults = buttons.addButton("Reset",
                                              QDialogButtonBox.ResetRole)
        self.btn_defaults.setToolTip(
            "Restore the original rule: separate datasets, " + ", ".join(
                util.READ_RULE_DEFAULT[k] for k in
                LAYOUT_ROWS[util.RULE_SEPARATE]) + "; scan folders: "
            + util.SCAN_FOLDERS_DEFAULT)
        self.btn_defaults.clicked.connect(
            lambda _c=False: self.set_values(util.READ_RULE_DEFAULT))
        for button in buttons.buttons() + [self.btn_check]:
            button.setMinimumWidth(90)
            button.setAutoDefault(False)
        # Check file and Reset: the same width
        width = max(self.btn_check.sizeHint().width(),
                    self.btn_defaults.sizeHint().width(), 90)
        for button in (self.btn_check, self.btn_defaults):
            button.setFixedWidth(width)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def layout_value(self):
        return self.combo_layout.currentData()

    def set_layout(self, value):
        """The rows of a layout shown (the others kept, hidden)."""
        index = self.combo_layout.findData(value)
        self.combo_layout.blockSignals(True)
        self.combo_layout.setCurrentIndex(max(index, 0))
        self.combo_layout.blockSignals(False)
        shown = LAYOUT_ROWS[self.layout_value()]
        for kind, combo in self.combos.items():
            for widget in (combo, self.row_labels[kind]):
                widget.setVisible(kind in shown)
            self.marks[kind].setVisible(kind in shown and bool(self.sample))
        self.adjustSize()

    def on_layout(self):
        """Image key layout chosen with the paths unchanged: the Diamond
        Light Source paths are suggested."""
        value = self.layout_value()
        if value == util.RULE_IMAGE_KEY and all(
                self.combos[k].currentText().strip() ==
                util.READ_RULE_DEFAULT[k] for k in ("data", "angles")):
            for kind in ("data", "angles", "image_key"):
                self.combos[kind].setCurrentText(util.READ_RULE_DLS[kind])
        self.set_layout(value)
        self.update_marks()

    def values(self):
        values = {kind: combo.currentText().strip().strip("/")
                  for kind, combo in self.combos.items()}
        values["layout"] = self.layout_value()
        values["scan_folders"] = ", ".join(
            util.scan_folder_list(self.edit_scan_folders.text()))
        return values

    def set_values(self, rule):
        """A rule (missing entries: the defaults)."""
        rule = dict(util.READ_RULE_DEFAULT, **rule)
        for kind, combo in self.combos.items():
            combo.setCurrentText(rule[kind])
        self.edit_scan_folders.setText(rule["scan_folders"])
        self.set_layout(rule["layout"])

    def check_file(self, path=None):
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "An HDF/nxs file of your beamline", self.start_folder,
                "HDF files (*.hdf *.h5 *.hdf5 *.nxs);;All files (*)")
        if not path:
            return
        self.sample = path
        self.start_folder = os.path.dirname(path)
        util.update_config(read_rule_folder=self.start_folder)
        self.lbl_sample.setText(path)
        for kind, _label, ndims, _tip in RULE_ROWS:
            combo = self.combos[kind]
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            try:
                items = util.hdf_array_keys(path, min(ndims), max(ndims))
            except Exception:
                items = []
            for key, shape in items:
                combo.addItem(key)
                combo.setItemData(combo.count() - 1, f"Shape: {shape}",
                                  Qt.ToolTipRole)
            combo.setCurrentText(current)
            combo.blockSignals(False)
        self.update_marks()

    def update_marks(self):
        if not self.sample:
            return
        found = check_rule(self.sample, self.values())
        shown = LAYOUT_ROWS[self.layout_value()]
        for kind, mark in self.marks.items():
            mark.setVisible(kind in shown)
            target = found[kind]
            if target is None:
                mark.setText("not in this file")
                mark.setStyleSheet("color: gray;")
                mark.setToolTip("")
            else:
                linked = os.path.abspath(target[0]) != \
                    os.path.abspath(self.sample)
                mark.setText("found (link)" if linked else "found")
                mark.setStyleSheet(f"color: {FOUND_COLOR};")
                mark.setToolTip(f"{target[0]}::{target[1]}")
