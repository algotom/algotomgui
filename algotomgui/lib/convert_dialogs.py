"""
Dialogs of the Data browser conversions: a folder of tif files to HDF, and
an HDF dataset to tif files (see convert_core).
"""

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QSpinBox, QComboBox,
                               QVBoxLayout, QWidget)

import algotomgui.lib.utilities as util
import algotomgui.lib.convert_core as conv
from algotomgui.lib.recon_rendering import LABEL_W

FIELD_MAX = 1000000


class ConvertDialog(QDialog):
    """Common layout: framed groups of label | field rows, as the frames of
    the main window, and OK / Cancel."""

    def __init__(self, parent, title, ok_text):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(620)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                        util.UI_MARGIN_M, util.UI_MARGIN_M)
        self.layout_.setSpacing(util.UI_SPACING_L)
        self.ok_text = ok_text

    def group(self, title):
        box = QGroupBox(title)
        grid = QGridLayout(box)
        grid.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_L,
                                util.UI_MARGIN_M, util.UI_MARGIN_M)
        grid.setHorizontalSpacing(util.UI_SPACING_L)
        grid.setVerticalSpacing(util.UI_SPACING_ML)
        grid.setColumnMinimumWidth(0, LABEL_W)
        grid.setColumnStretch(1, 1)
        self.layout_.addWidget(box)
        return grid

    @staticmethod
    def label(grid, row, text, tip=None):
        label = QLabel(text)
        if tip:
            label.setToolTip(tip)
        grid.addWidget(label, row, 0)
        return label

    @staticmethod
    def spin(value=0, minimum=0, tip=None, special=None):
        spin = QSpinBox()
        spin.setRange(minimum, FIELD_MAX)
        spin.setValue(value)
        if special:
            spin.setSpecialValueText(special)
        if tip:
            spin.setToolTip(tip)
        return spin

    @staticmethod
    def pair(first, label, second):
        """Two fields in equal columns with a label between them."""
        widget = QWidget()
        row = QGridLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.setHorizontalSpacing(util.UI_SPACING_L)
        row.addWidget(first, 0, 0)
        text = QLabel(label)
        text.setFixedWidth(LABEL_W // 2 + 10)
        row.addWidget(text, 0, 1)
        row.addWidget(second, 0, 2)
        row.setColumnStretch(0, 1)
        row.setColumnStretch(2, 1)
        return widget

    def crop_group(self, tip):
        grid = self.group("Crop")
        self.crop_spins = {k: self.spin(tip=tip) for k in
                           ("top", "bottom", "left", "right")}
        self.label(grid, 0, "Top", tip)
        grid.addWidget(self.pair(self.crop_spins["top"], "Bottom",
                                 self.crop_spins["bottom"]), 0, 1)
        self.label(grid, 1, "Left", tip)
        grid.addWidget(self.pair(self.crop_spins["left"], "Right",
                                 self.crop_spins["right"]), 1, 1)
        self.lbl_shape = QLabel("")
        self.lbl_shape.setStyleSheet("color: gray;")
        grid.addWidget(self.lbl_shape, 2, 1)
        for spin in self.crop_spins.values():
            spin.valueChanged.connect(lambda _v: self.update_shape())
        return grid

    def crop(self):
        return {k: s.value() for k, s in self.crop_spins.items()}

    def path_row(self, grid, row, text, edit, callback, tip):
        self.label(grid, row, text, tip)
        edit.setToolTip(tip)
        button = QPushButton("Browse...")
        button.setAutoDefault(False)
        button.clicked.connect(lambda _c=False: callback())
        line = QHBoxLayout()
        line.setSpacing(util.UI_SPACING_L)
        line.addWidget(edit, 1)
        line.addWidget(button)
        grid.addLayout(line, row, 1)

    def add_buttons(self):
        buttons = QDialogButtonBox(QDialogButtonBox.Ok |
                                   QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(self.ok_text)
        for button in buttons.buttons():
            button.setMinimumWidth(100)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.layout_.addStretch(1)
        self.layout_.addWidget(buttons)

    def update_shape(self):
        pass


class TifToHdfDialog(ConvertDialog):
    """A folder of tif files to a 3D HDF dataset."""

    def __init__(self, parent, folder):
        super().__init__(parent, "Convert to HDF", "Convert")
        self.folder = os.path.abspath(folder)
        self.files, self.shape, dtype = conv.tif_folder_info(self.folder)
        grid = self.group("Input")
        self.label(grid, 0, "Folder")
        name = QLabel(self.folder)
        name.setTextInteractionFlags(Qt.TextSelectableByMouse)
        name.setWordWrap(True)
        grid.addWidget(name, 0, 1)
        self.label(grid, 1, "Images")
        grid.addWidget(QLabel(f"{len(self.files)} tif files of "
                              f"{self.shape[0]} x {self.shape[1]} pixels, "
                              f"{dtype}"), 1, 1)
        self.crop_group("Pixels removed from the edges of each image.")
        grid = self.group("Output")
        parent_dir, base = os.path.split(self.folder)
        self.edit_output = QLineEdit(os.path.join(parent_dir, base + ".hdf"))
        self.path_row(grid, 0, "File", self.edit_output, self.browse,
                      "HDF file written (replaced if it exists).")
        self.edit_key = QLineEdit("entry/data")
        self.edit_key.setToolTip("Path of the 3D dataset in the file.")
        self.label(grid, 1, "HDF key")
        grid.addWidget(self.edit_key, 1, 1)
        self.combo_dtype = QComboBox()
        types = list(conv.HDF_DTYPES)
        if dtype not in types:
            types.insert(0, dtype)
        self.combo_dtype.addItems(types)
        self.combo_dtype.setCurrentText(dtype)
        self.combo_dtype.setToolTip(
            "Data type of the dataset: by default that of the tif files; "
            "integers are clipped to the range of the type.")
        self.label(grid, 2, "Data type")
        grid.addWidget(self.combo_dtype, 2, 1)
        self.add_buttons()
        self.update_shape()

    def update_shape(self):
        try:
            rows, cols = conv.crop_box(self.shape, self.crop())
            self.lbl_shape.setText(
                f"Output: {len(self.files)} x {rows.stop - rows.start} x "
                f"{cols.stop - cols.start}")
        except ValueError as error:
            self.lbl_shape.setText(str(error))

    def browse(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "HDF file", self.edit_output.text(),
            "HDF (*.hdf *.h5 *.nxs);;All files (*.*)")
        if path:
            self.edit_output.setText(path)

    def values(self):
        output = self.edit_output.text().strip()
        if not output:
            raise ValueError("Please give the output file!")
        if not output.lower().endswith(util.HDF_EXT):
            output += ".hdf"
        conv.crop_box(self.shape, self.crop())
        return {"folder": self.folder, "output": os.path.abspath(output),
                "key": self.edit_key.text().strip(),
                "dtype": self.combo_dtype.currentText(), "crop": self.crop()}


class HdfToTifDialog(ConvertDialog):
    """Slices of a 2D/3D HDF dataset to tif files."""

    def __init__(self, parent, path, key="", folder=""):
        """folder: the output folder used last (default: <file>_tif)."""
        super().__init__(parent, "Extract to tif", "Extract")
        self.path = os.path.abspath(path)
        self.datasets = conv.hdf_image_keys(self.path)
        if not self.datasets:
            raise ValueError(f"No 2D or 3D dataset in {self.path}")
        grid = self.group("Input")
        self.label(grid, 0, "File")
        name = QLabel(self.path)
        name.setTextInteractionFlags(Qt.TextSelectableByMouse)
        name.setWordWrap(True)
        grid.addWidget(name, 0, 1)
        self.combo_key = QComboBox()
        for item_key, shape, dtype in self.datasets:
            self.combo_key.addItem(f"{item_key}    {shape}  {dtype}",
                                   item_key)
        keys = [d[0] for d in self.datasets]
        self.combo_key.setCurrentIndex(keys.index(key) if key in keys else 0)
        self.label(grid, 1, "Dataset", "2D and 3D datasets of the file.")
        grid.addWidget(self.combo_key, 1, 1)
        self.combo_axis = QComboBox()
        self.combo_axis.addItems(["0", "1"])
        self.combo_axis.setToolTip("Axis the slices are taken along: 0 "
                                   "(images) or 1 (e.g. sinograms).")
        self.label(grid, 2, "Axis")
        grid.addWidget(self.pair(self.combo_axis, "", QWidget()), 2, 1)
        tip = ("Slices from Start to Stop (included; Last: the last one), "
               "every Step.")
        self.spin_start = self.spin(0, tip=tip)
        self.spin_stop = self.spin(-1, -1, tip, "Last")
        self.spin_step = self.spin(1, 1, tip)
        self.label(grid, 3, "Start", tip)
        grid.addWidget(self.pair(self.spin_start, "Stop", self.spin_stop),
                       3, 1)
        self.label(grid, 4, "Step", tip)
        grid.addWidget(self.pair(self.spin_step, "", QWidget()), 4, 1)
        self.crop_group("Pixels removed from the edges of each slice.")
        grid = self.group("Output")
        stem = os.path.splitext(self.path)[0]
        self.edit_output = QLineEdit(folder if folder and
                                     os.path.isdir(folder) else stem + "_tif")
        self.path_row(grid, 0, "Folder", self.edit_output, self.browse,
                      "Folder of the tif files (<prefix>_#####.tif, ##### "
                      "the slice index; a single image: <prefix>.tif; "
                      "created if needed). The folder used last is "
                      "suggested.")
        # Default prefix: 'img', or the file name for a single image (until
        # the user types one)
        self.file_stem = os.path.basename(stem)
        self.edit_prefix = QLineEdit("img")
        self.edit_prefix.setToolTip(
            "Names of the tif files: <prefix>_#####.tif; a single image: "
            "<prefix>.tif (by default the name of the HDF file).")
        self.prefix_typed = False
        self.edit_prefix.textEdited.connect(self.on_prefix_typed)
        self.label(grid, 1, "Prefix")
        grid.addWidget(self.edit_prefix, 1, 1)
        self.combo_format = QComboBox()
        self.combo_format.addItems(["16-bit", "8-bit"])
        self.combo_format.setToolTip("Data type of the tif files.")
        self.label(grid, 2, "Format")
        grid.addWidget(self.combo_format, 2, 1)
        # Rescaling (floats, or integers that don't fit)
        self.rescale_box = QGroupBox("Rescaling")
        rgrid = QGridLayout(self.rescale_box)
        rgrid.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_L,
                                 util.UI_MARGIN_M, util.UI_MARGIN_M)
        rgrid.setHorizontalSpacing(util.UI_SPACING_L)
        rgrid.setVerticalSpacing(util.UI_SPACING_ML)
        rgrid.setColumnMinimumWidth(0, LABEL_W)
        rgrid.setColumnStretch(1, 1)
        tip = ("The data are rescaled between the Min and Max percentiles "
               "of the sampled slices (every Sampling-th slice).")
        self.edit_min = QLineEdit("0.0")
        self.edit_max = QLineEdit("100.0")
        for edit in (self.edit_min, self.edit_max):
            edit.setToolTip(tip)
        self.spin_skip = self.spin(10, 1, tip)
        self.label(rgrid, 0, "Min %", tip)
        rgrid.addWidget(self.pair(self.edit_min, "Max %", self.edit_max),
                        0, 1)
        self.label(rgrid, 1, "Sampling", tip)
        rgrid.addWidget(self.pair(self.spin_skip, "", QWidget()), 1, 1)
        self.lbl_rescale = QLabel("")
        self.lbl_rescale.setStyleSheet("color: gray;")
        rgrid.addWidget(self.lbl_rescale, 2, 1)
        self.layout_.addWidget(self.rescale_box)
        self.add_buttons()
        self.combo_key.currentIndexChanged.connect(
            lambda _i: self.update_dataset())
        self.combo_axis.currentIndexChanged.connect(
            lambda _i: self.update_shape())
        # The number of images (and the default prefix) follow the range
        for spin in (self.spin_start, self.spin_stop, self.spin_step):
            spin.valueChanged.connect(lambda _v: self.update_shape())
        self.combo_format.currentIndexChanged.connect(
            lambda _i: self.update_rescale())
        self.update_dataset()

    def dataset(self):
        return self.datasets[self.combo_key.currentIndex()]

    def image_shape(self):
        _key, shape, _dtype = self.dataset()
        if len(shape) == 2 or self.combo_axis.currentIndex() == 0:
            return shape[-2:]
        return shape[0], shape[2]

    def update_dataset(self):
        _key, shape, _dtype = self.dataset()
        three_d = len(shape) == 3
        for widget in (self.combo_axis, self.spin_start, self.spin_stop,
                       self.spin_step):
            widget.setEnabled(three_d)
        self.update_shape()
        self.update_rescale()

    def on_prefix_typed(self, _text):
        self.prefix_typed = True

    def image_count(self):
        _key, shape, _dtype = self.dataset()
        if len(shape) == 2:
            return 1
        return len(conv.slice_indices(
            shape, self.combo_axis.currentIndex(), self.spin_start.value(),
            self.spin_stop.value(), self.spin_step.value()))

    def update_shape(self):
        _key, shape, _dtype = self.dataset()
        axis = self.combo_axis.currentIndex()
        if len(shape) == 3:
            self.spin_start.setMaximum(shape[axis] - 1)
            self.spin_stop.setMaximum(shape[axis] - 1)
        try:
            rows, cols = conv.crop_box(self.image_shape(), self.crop())
            count = self.image_count()
            if not self.prefix_typed:
                self.edit_prefix.setText(self.file_stem if count == 1
                                         else "img")
            self.lbl_shape.setText(
                f"Output: {count} image(s) of {rows.stop - rows.start} x "
                f"{cols.stop - cols.start}")
        except ValueError as error:
            self.lbl_shape.setText(str(error))

    def nbit(self):
        return 8 if self.combo_format.currentText() == "8-bit" else 16

    def update_rescale(self):
        _key, _shape, dtype = self.dataset()
        needed = conv.needs_rescaling(dtype, self.nbit())
        self.rescale_box.setVisible(needed)
        self.lbl_rescale.setText(f"The dataset is {dtype}: rescaled to "
                                 f"{self.nbit()}-bit.")
        self.adjustSize()

    def browse(self):
        current = self.edit_output.text().strip()
        path = QFileDialog.getExistingDirectory(
            self, "Folder of the tif files",
            current if os.path.isdir(current) else
            os.path.dirname(current or self.path))
        if path:
            self.edit_output.setText(path)

    def values(self):
        folder = self.edit_output.text().strip()
        if not folder:
            raise ValueError("Please give the output folder!")
        key, shape, _dtype = self.dataset()
        axis = self.combo_axis.currentIndex()
        conv.slice_indices(shape, axis, self.spin_start.value(),
                           self.spin_stop.value(), self.spin_step.value())
        conv.crop_box(self.image_shape(), self.crop())
        return {"path": self.path, "key": key,
                "folder": os.path.abspath(folder), "axis": axis,
                "start": self.spin_start.value(),
                "stop": self.spin_stop.value(),
                "step": self.spin_step.value(), "crop": self.crop(),
                "nbit": self.nbit(),
                "percentiles": (util.to_number(self.edit_min.text(), "Min %"),
                                util.to_number(self.edit_max.text(),
                                               "Max %")),
                "skip": self.spin_skip.value(),
                "prefix": self.edit_prefix.text().strip() or "img",
                "count": self.image_count()}
