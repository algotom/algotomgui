"""
Rendering of the Data reduction tab.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
                               QGroupBox, QLabel, QPlainTextEdit,
                               QTableWidget, QHeaderView, QAbstractItemView,
                               QGraphicsRectItem, QSizePolicy)

import algotomgui.lib.utilities as util
import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
from algotomgui.lib.rendering import (BaseTab, SliderRow, ImageHistogram,
                                            LineProfileTool,
                                            image_profile_curves)
from algotomgui.lib.recon_rendering import (
    LABEL_W, IndexSpin, NumberEdit, SampleButton, ReconTabUI, make_pair,
    make_row, algotom_tip)

REDUCTION_SCRIPT = rutil.REDUCTION_SCRIPT
NBIT_LABELS = {8: "8-bit", 16: "16-bit", 32: "32-bit (no rescaling)"}
MHD_NBIT_LABELS = {8: "8-bit", 16: "16-bit"}
RESLICE_LABELS = {0: "None", 1: "Axis 1", 2: "Axis 2"}
STAT_COLUMNS = ("Dataset", "Min", "Max", "Low %", "High %", "Mean",
                "Median", "Variance")


def equal_columns(*widgets):
    """Widgets in equal columns (fields of rows aligned with each
    other)."""
    widget = QWidget()
    layout = QGridLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setHorizontalSpacing(util.UI_SPACING_L)
    for column, item in enumerate(widgets):
        item.setSizePolicy(QSizePolicy.Ignored,
                           item.sizePolicy().verticalPolicy())
        layout.addWidget(item, 0, column)
        layout.setColumnStretch(column, 1)
    return widget


def stat_tip(name):
    return algotom_tip("post.postprocessing",
                       "get_statistical_information_dataset", name)


class DataReductionUI(BaseTab):
    """Data reduction of reconstructed volumes (algotom postprocessing):
    any number of datasets, processed one after another by a generated
    script."""

    COLUMNS = ("#", "Data", "HDF key", "Shape", "Output name", "Status", "")
    BUTTON_TEXTS = ("Add...", "Batch add...", "Clear")
    make_spin = staticmethod(ReconTabUI.make_spin)
    make_check = staticmethod(ReconTabUI.make_check)

    def make_group(self, panel, title):
        grid = super().make_group(panel, title)
        grid.setColumnMinimumWidth(0, LABEL_W)
        return grid

    def make_wide_button(self, text, callback, tip):
        button = SampleButton(text, self.BUTTON_TEXTS)
        button.clicked.connect(lambda _checked=False: callback())
        button.setToolTip(tip)
        button.setFixedHeight(util.BTN_H)
        return button

    def __init__(self):
        super().__init__()
        self.layout_main = QVBoxLayout(self)
        self.layout_main.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                            util.UI_MARGIN_M, util.UI_MARGIN_M)
        self.layout_main.setSpacing(util.UI_SPACING_M)
        self.build_datasets()
        body = QHBoxLayout()
        body.setSpacing(util.UI_SPACING_L)
        self.build_left_panel(body)
        self.build_right_panel(body)
        self.layout_main.addLayout(body, 1)
        self.unify_widget_heights()

    # Datasets
    def build_datasets(self):
        box = QGroupBox("Datasets")
        grid = self.make_grid(box)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.table.horizontalHeader()
        for col, mode in enumerate((
                QHeaderView.ResizeToContents, QHeaderView.Stretch,
                QHeaderView.Interactive, QHeaderView.ResizeToContents,
                QHeaderView.Interactive, QHeaderView.ResizeToContents,
                QHeaderView.ResizeToContents)):
            header.setSectionResizeMode(col, mode)
        self.table.setColumnWidth(2, 2 * util.MEDIUM_ENTRY_W)
        self.table.setColumnWidth(4, 3 * util.MEDIUM_ENTRY_W)
        self.table.verticalHeader().setDefaultSectionSize(util.BTN_H - 2)
        # As high as the three buttons; more datasets scroll
        self.table.setFixedHeight(3 * util.BTN_H + 2 * util.UI_SPACING_ML)
        self.table.setToolTip(
            "Reconstructed volumes processed one after another: HDF/nxs "
            "files (3D dataset, chosen in HDF key) or folders of tif files "
            "(a tif file selects its folder). Output name: the name of the "
            "output in the run folder. Click a row to view the volume; x "
            "removes it.")
        grid.addWidget(self.table, 0, 0, 3, 1)
        grid.setColumnStretch(0, 1)
        self.btn_add = self.make_wide_button(
            "Add...", self.browse_datasets,
            "Add datasets: HDF/nxs files (3D dataset) and folders of tif "
            "files, several at once and in any folders, selected in a "
            "folder tree.")
        self.btn_batch_add = self.make_wide_button(
            "Batch add...", self.batch_add,
            "Add the latest full reconstruction of several scans, by scan "
            "number (e.g. 74-80, 85), from an input base folder such as "
            "<proposal>/tomography/processed.")
        self.btn_clear = self.make_wide_button(
            "Clear", self.clear_datasets, "Remove all the datasets.")
        for row, button in enumerate((self.btn_add, self.btn_batch_add,
                                      self.btn_clear)):
            grid.addWidget(button, row, 1)
        self.layout_main.addWidget(box, 0)

    # Processing steps
    def build_left_panel(self, layout):
        column = QVBoxLayout()
        column.setSpacing(util.UI_SPACING_L)
        panel = self.make_left_panel(column)

        grid = self.make_group(panel, "Configuration")
        self.btn_load_config = self.make_button(
            "Load configuration...", self.load_config,
            "Load the parameters of an earlier run (parameters.json of a "
            "run folder, or the JSON file of a saved script): datasets, "
            "processing steps and output.")
        grid.addWidget(self.btn_load_config, 0, 0, 1, 2)

        self.build_crop_group(panel)
        self.build_statistics_group(panel)
        self.build_rescale_group(panel)

        grid = self.make_group(panel, "3. Downsampling")
        self.spin_factor = self.make_spin(
            1, 30, 1, "Downsampling factor along the three axes: each "
            "output voxel is the mean of factor x factor x factor voxels "
            "(algotom postprocessing.downsample_dataset). 1: none.")
        grid.addWidget(self.make_label("Factor", self.spin_factor.toolTip()),
                       0, 0)
        grid.addWidget(make_pair(self.spin_factor), 0, 1)

        grid = self.make_group(panel, "4. Reslicing")
        reslice_tip = (
            "Reslice the volume (algotom postprocessing.reslice_dataset): "
            "the slices of the output are along this axis of the input "
            "(after cropping and downsampling). None: slices along axis 0 "
            "(as reconstructed).")
        self.combo_reslice = self.add_combo(
            grid, 0, "Axis", tuple(RESLICE_LABELS.values()), tip=reslice_tip)
        rotate_tip = ("Rotation (degrees, counterclockwise) of the slices "
                      "before reslicing, e.g. to reslice along a feature "
                      "of the sample. 90 along axis 1: reslices along axis "
                      "2.")
        self.edit_rotate = NumberEdit("0.0", "0000.00", rotate_tip)
        self.spin_ncore = IndexSpin(0, 0, "CPU cores used to reslice. All: "
                                    "chosen by algotom.", special="All")
        self.spin_ncore.setMaximum(1024)
        grid.addWidget(self.make_label("Rotate", rotate_tip), 1, 0)
        grid.addWidget(make_pair(self.edit_rotate, "CPU cores",
                                 self.spin_ncore, self.spin_ncore.toolTip()),
                       1, 1)
        for widget in (self.edit_rotate, self.spin_ncore):
            widget.setEnabled(False)
        self.combo_reslice.currentIndexChanged.connect(
            lambda index: [w.setEnabled(index > 0) for w in
                           (self.edit_rotate, self.spin_ncore)])
        panel.addStretch(1)
        self.build_output_group(column)
        layout.addLayout(column, 0)

    def build_crop_group(self, panel):
        grid = self.make_group(panel, "1. Cropping")
        header = QWidget()
        row = QGridLayout(header)
        row.setContentsMargins(0, 0, 0, 0)
        row.setHorizontalSpacing(util.UI_SPACING_L)
        for col, text in enumerate(("Start", "End")):
            label = QLabel(text)
            label.setAlignment(Qt.AlignCenter)
            row.addWidget(label, 0, col)
            row.setColumnStretch(col, 1)
        grid.addWidget(header, 0, 1)
        self.crop_spins = []
        for axis, (label, what, ends) in enumerate((
                ("Slices", "slices (axis 0)", ("first", "last")),
                ("Rows", "rows of each slice (axis 1)", ("top", "bottom")),
                ("Columns", "columns of each slice (axis 2)",
                 ("left", "right")))):
            spins = tuple(self.make_spin(
                0, 1000000, 0, f"Number of {what} removed at the {end} "
                f"(shown on the input view).") for end in ends)
            pair = QWidget()
            pair_layout = QGridLayout(pair)
            pair_layout.setContentsMargins(0, 0, 0, 0)
            pair_layout.setHorizontalSpacing(util.UI_SPACING_L)
            for col, spin in enumerate(spins):
                pair_layout.addWidget(spin, 0, col)
                pair_layout.setColumnStretch(col, 1)
            grid.addWidget(self.make_label(
                label, f"{what.capitalize()} removed at the start and end "
                f"of the axis."), axis + 1, 0)
            grid.addWidget(pair, axis + 1, 1)
            self.crop_spins.append(spins)

    def build_statistics_group(self, panel):
        grid = self.make_group(panel, "Statistics")
        box = grid.parentWidget()
        box.setToolTip(
            "Statistics of the (cropped) datasets, to rescale them all with "
            "the same global min and max, e.g. the volumes of a time "
            "series, so their intensities can be compared (algotom "
            "postprocessing.get_statistical_information_dataset).")
        percent_tip = stat_tip("percentile")
        self.edit_low = NumberEdit("0.0", "0000.00", percent_tip)
        self.edit_high = NumberEdit("100.0", "0000.00", percent_tip)
        grid.addWidget(self.make_label("Low %", percent_tip), 0, 0)
        grid.addWidget(make_pair(self.edit_low, "High %", self.edit_high,
                                 percent_tip), 0, 1)
        self.spin_skip = self.make_spin(
            1, 10000, 20, "Every n-th slice of each dataset is read for "
            "the statistics: larger is faster (algotom's default is 5).")
        self.check_denoise = self.make_check("Denoise", False,
                                             stat_tip("denoise"))
        grid.addWidget(self.make_label("Skip", self.spin_skip.toolTip()),
                       1, 0)
        grid.addWidget(make_pair(self.spin_skip, "", self.check_denoise), 1, 1)
        self.btn_statistics, self.btn_use_stats = self.add_buttons(
            grid, 2, [("Get statistics", self.get_statistics),
                      ("Use as min/max", self.use_statistics)])
        self.btn_statistics.setToolTip(
            "Statistics of each dataset (cropped as in 1. Cropping) and of "
            "all of them (Global row): min, max, the low and high "
            "percentiles, mean, median and variance. Reading the slices "
            "may take a while for large volumes.")
        self.btn_use_stats.setToolTip(
            "Global min/max of the rescaling: the low and high percentiles "
            "of the Global row (min and max over all the datasets).")
        self.btn_use_stats.setEnabled(False)

    def build_rescale_group(self, panel):
        grid = self.make_group(panel, "2. Rescaling")
        self.combo_nbit = self.add_combo(
            grid, 0, "Data type", tuple(NBIT_LABELS.values()),
            tip="Data type of the output: 8-bit or 16-bit (rescaled "
                "between the min and max, algotom postprocessing."
                "rescale_dataset), or 32-bit (float, not rescaled).")
        self.check_global = self.make_check(
            "Global min/max", False,
            "Rescale all the datasets between the same Min and Max (set "
            "them, or get them from the statistics: Use as min/max), so "
            "their intensities can be compared, e.g. in a time series. "
            "Unticked: each dataset between its own min and max (found by "
            "algotom). Integer inputs (8/16-bit) use their full range.")
        grid.addWidget(self.check_global, 1, 0, 1, 2)
        minmax_tip = "Intensity mapped to 0 (Min) or to the maximum of the " \
                     "data type (Max); values outside are clipped."
        self.edit_min = NumberEdit("", "0000.00000", minmax_tip)
        self.edit_max = NumberEdit("", "0000.00000", minmax_tip)
        grid.addWidget(self.make_label("Min", minmax_tip), 2, 0)
        grid.addWidget(make_pair(self.edit_min, "Max", self.edit_max,
                                 minmax_tip), 2, 1)
        self.check_global.toggled.connect(lambda _on: self.update_rescale())
        self.combo_nbit.currentIndexChanged.connect(
            lambda _i: self.update_rescale())
        self.update_rescale()

    def update_rescale(self):
        # MHD output: its Scale (8/16-bit) replaces the data type
        mhd = getattr(self, "combo_format", None) is not None and \
            self.combo_format.currentText() == "mhd"
        self.combo_nbit.setEnabled(not mhd)
        rescale = mhd or self.combo_nbit.currentIndex() < 2
        self.check_global.setEnabled(rescale)
        for edit in (self.edit_min, self.edit_max):
            edit.setEnabled(rescale and self.check_global.isChecked())

    def build_output_group(self, column):
        box = QGroupBox("Output")
        box.setFixedWidth(util.LEFT_PANEL_W + 24)
        grid = self.make_grid(box)
        grid.setColumnMinimumWidth(0, LABEL_W)
        grid.setColumnStretch(1, 1)
        self.combo_format = self.add_combo(
            grid, 0, "Format", core.REDUCTION_FORMATS, current="tif",
            tip="tif: a folder <output name> of img_#####.tif files per "
                "dataset. hdf: a file <output name>.hdf per dataset (key "
                "entry/data, or the input key if resliced). mhd: "
                "<output name>.mhd and .raw per dataset (uncompressed "
                "MetaImage, e.g. for Avizo, Dragonfly, 3D Slicer), rescaled "
                "to 8 or 16-bit (Scale) with the min/max of 2. Rescaling.")
        self.build_mhd_options(grid, 1)
        self.btn_save_config, self.btn_add_job = self.add_buttons(
            grid, 4, [("Save config/script...", self.save_config),
                      ("Add to job list", self.add_to_job_list)])
        self.btn_save_config.setToolTip(
            "Save these parameters as <name>.json, to load them later "
            "(Load configuration...) or use them as a workflow in the "
            "Workflow manager, and a Python script <name>.py running them "
            "(python <name>.py).")
        self.btn_add_job.setToolTip(
            "Add a job reducing these datasets with these parameters to "
            "the Workflow manager tab, as a draft; its Data reduction workflow "
            "is updated, to apply it to other datasets (Batch add).")
        self.btn_run, self.btn_stop = self.add_buttons(
            grid, 5, [("Run", self.run_reduction), ("Stop", self.stop_run)])
        self.btn_run.setToolTip(
            f"Create a new run folder <output base>/{core.REDUCTION_PREFIX}"
            f"### with the script ({REDUCTION_SCRIPT}), parameters.json and "
            f"run.log, and run the script with the local Python (output "
            f"base and local Python: Workflow manager tab): the datasets are "
            f"processed one after another.")
        self.btn_stop.setToolTip("Stop the running script (the dataset "
                                 "being processed is left incomplete).")
        self.btn_stop.setEnabled(False)
        column.addWidget(box, 0)

    def build_mhd_options(self, grid, row):
        """Options of the MHD export (rows row to row + 2 of the Output
        grid), shown for the mhd format only."""
        tip = ("Integer type of the MHD/RAW volume: the data are rescaled "
               "between the min and max (Global min/max of 2. Rescaling, "
               "else from the statistics of the volume).")
        self.combo_mhd_nbit = self.add_combo(
            grid, row, "Scale", tuple(MHD_NBIT_LABELS.values()),
            current=MHD_NBIT_LABELS[core.MHD_DEFAULTS["nbit"]], tip=tip)
        spacing_tip = ("Voxel spacing (x, y, z) written to the MHD header, "
                       "conventionally in millimetres; of the output voxels "
                       "(multiply by the downsampling factor).")
        self.edit_spacing = [self.make_line_edit(str(float(value)),
                                                 tip=spacing_tip)
                             for value in core.MHD_DEFAULTS["spacing"]]
        grid.addWidget(self.make_label("Spacing", spacing_tip), row + 1, 0)
        grid.addWidget(equal_columns(*self.edit_spacing), row + 1, 1)
        self.spin_block = self.make_spin(
            1, 1000, core.MHD_DEFAULTS["block_size"],
            "Number of slices read and written per block (memory use).")
        self.spin_mhd_skip = self.make_spin(
            1, 1000, core.MHD_DEFAULTS["skip"],
            "Slice step of the automatic statistics giving the min/max of "
            "the conversion (1: every slice). Not used with a global "
            "min/max.")
        grid.addWidget(self.make_label("Block size",
                                       self.spin_block.toolTip()), row + 2, 0)
        grid.addWidget(equal_columns(
            self.spin_block, self.make_label(
                "Skip", self.spin_mhd_skip.toolTip()), self.spin_mhd_skip),
            row + 2, 1)
        self.mhd_widgets = [grid.itemAtPosition(r, c).widget()
                            for r in range(row, row + 3) for c in (0, 1)]
        self.combo_format.currentTextChanged.connect(
            lambda _t: self.update_format())
        self.update_format()

    def update_format(self):
        mhd = self.combo_format.currentText() == "mhd"
        for widget in self.mhd_widgets:
            widget.setVisible(mhd)
        self.update_rescale()

    # View, statistics and log
    def build_right_panel(self, layout):
        right = QVBoxLayout()
        right.setSpacing(util.UI_SPACING_M)
        glw = self.make_plot_widget()
        self.p_img = self.add_plot(glw, 0, 0, "", "X (pixel)", "Y (pixel)",
                                   image=True)
        # Part of the slice kept by the cropping (input view)
        self.crop_rect = QGraphicsRectItem()
        self.crop_rect.setZValue(10)
        self.crop_rect.hide()
        self.p_img.addItem(self.crop_rect)
        self.image_histogram = ImageHistogram(self)
        self.histogram = self.image_histogram.widget
        self.combo_view = self.make_combo(
            ("Input", "Output"),
            tip="Input: the selected dataset, with the cropped part "
                "outlined (dashed: kept; red: slice removed). Output: its "
                "output in the last run, once done.")
        self.slider_index = SliderRow("Slice", "Slice (axis 0) of the "
                                      "shown volume.")
        self.slider_index.label.setMinimumWidth(0)
        self.profile_tool = LineProfileTool(
            self, glw, self.p_img, *image_profile_curves(
                lambda: getattr(self.p_img.image_item, "raw_data", None)))
        self.btn_profile = self.make_button(
            "Line profile", self.profile_tool.show,
            "Intensity profile of a row (click the image) or a column "
            "(double-click) of the shown slice.")
        self.btn_profile.setFixedWidth(self.histogram.width())
        view = QGridLayout()
        view.setHorizontalSpacing(util.UI_SPACING_M)
        view.setVerticalSpacing(util.UI_SPACING_M)
        view.addWidget(glw, 0, 0)
        view.addWidget(self.histogram, 0, 1)
        view.addWidget(make_row(self.make_label(
            "Show", self.combo_view.toolTip()), self.combo_view,
            self.slider_index, stretch_last=True), 1, 0)
        view.addWidget(self.btn_profile, 1, 1)
        view.setColumnStretch(0, 1)
        view.setRowStretch(0, 1)
        right.addLayout(view, 1)

        box = QGroupBox("Statistics")
        grid = self.make_grid(box)
        self.stats_table = QTableWidget(0, len(STAT_COLUMNS))
        self.stats_table.setHorizontalHeaderLabels(STAT_COLUMNS)
        self.stats_table.verticalHeader().hide()
        self.stats_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        # A click selects that value only (not its row)
        self.stats_table.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.stats_table.verticalHeader().setDefaultSectionSize(
            util.BTN_H - 4)
        header = self.stats_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, len(STAT_COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
            self.stats_table.setColumnWidth(col, util.MEDIUM_ENTRY_W)
        self.stats_table.setFixedHeight(4 * (util.BTN_H - 4) + util.BTN_H)
        self.stats_table.setToolTip(
            "Statistics of the datasets (Get statistics) and of all of them "
            "(Global: min of the mins and low percentiles, max of the maxes "
            "and high percentiles). Select values and Ctrl+C to copy them.")
        grid.addWidget(self.stats_table, 0, 0)
        right.addWidget(box, 0)

        self.lbl_output = QLabel("Script output:")
        self.lbl_output.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_output.setWordWrap(True)
        right.addWidget(self.lbl_output, 0)
        self.text_log = QPlainTextEdit()
        self.text_log.setReadOnly(True)
        self.text_log.setMaximumBlockCount(5000)
        self.text_log.setFixedHeight(round(6 * util.BTN_H * 2 / 3))
        self.text_log.setToolTip("Output of the running script (also saved "
                                 "as run.log in the run folder).")
        right.addWidget(self.text_log, 0)
        layout.addLayout(right, 1)
