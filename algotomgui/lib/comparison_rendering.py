"""
Rendering of the Comparison viewer tab.
"""

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QSpinBox, QTableWidget,
                               QVBoxLayout, QWidget, QHeaderView,
                               QAbstractItemView)

import algotomgui.lib.rendering as ren
import algotomgui.lib.utilities as util
from algotomgui.lib.rendering import BaseTab, SliderRow
from algotomgui.lib.recon_rendering import SampleButton

DATASET_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd",
                  "#8c564b", "#e377c2", "#17becf")
MAX_DATASETS = len(DATASET_COLORS)


class ImagePanel(QWidget):
    """Image of one dataset (no axes) with its slider."""

    def __init__(self, tab, number):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(util.UI_SPACING_S)
        self.glw = tab.make_plot_widget()
        self.glw.ci.setContentsMargins(0, 0, 0, 0)
        self.plot = tab.add_plot(self.glw, 0, 0, image=True)
        self.plot.layout.setContentsMargins(0, 0, 0, 0)
        for axis in ("left", "bottom", "right", "top"):
            self.plot.hideAxis(axis)
        layout.addWidget(self.glw, 1)
        self.line = tab.make_line(self.plot, 0, util.COLORS["lime"])
        self.slider = SliderRow(f"Image {number + 1}")
        self.slider.label.setMinimumWidth(0)
        self.slider.lbl_max.setMinimumWidth(0)
        layout.addWidget(self.slider, 0)

    def set_number(self, number):
        self.slider.label.setText(f"Image {number + 1}")


class ComparisonViewerUI(BaseTab):
    """Datasets on top, the images in a grid below, with the controls of
    synchronization, layout and the profile and histogram windows."""

    COLUMNS = ("#", "Data", "HDF key", "")
    # Buttons of one width (the widest text)
    BUTTON_TEXTS = ("Add...", "Clear", "Line profile",
                    "Histogram")

    def make_wide_button(self, text, callback, tip):
        button = SampleButton(text, self.BUTTON_TEXTS)
        button.clicked.connect(lambda _checked=False: callback())
        button.setToolTip(tip)
        button.setFixedHeight(util.BTN_H)
        return button

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        layout.setSpacing(util.UI_SPACING_M)

        box = QGroupBox("Datasets")
        grid = self.make_grid(box)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Interactive)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.setColumnWidth(2, 3 * util.MEDIUM_ENTRY_W)
        self.table.verticalHeader().setDefaultSectionSize(util.BTN_H - 2)
        # As high as the three buttons; more datasets scroll
        self.table.setFixedHeight(3 * util.BTN_H + 2 * util.UI_SPACING_ML)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.table.setToolTip(
            "Datasets compared: an HDF/nxs file (2D or 3D dataset), a folder "
            "of tif files, or an image file (tif or other: that image "
            "alone). "
            "Choose the HDF key in its list; x removes a dataset.")
        grid.addWidget(self.table, 0, 0, 3, 1)
        grid.setColumnStretch(0, 1)
        self.btn_add = self.make_wide_button(
            "Add...", self.browse_datasets,
            f"Add datasets: HDF/nxs files (2D or 3D dataset), folders of "
            f"tif files and images, several at once and in any folders, "
            f"selected in a folder tree; up to {MAX_DATASETS} datasets.")
        self.btn_clear = self.make_wide_button(
            "Clear", self.clear_datasets, "Remove all the datasets.")
        for row, button in enumerate((self.btn_add, self.btn_clear)):
            grid.addWidget(button, row, 1)
        layout.addWidget(box, 0)

        controls = QHBoxLayout()
        controls.setSpacing(util.UI_SPACING_L)
        # Lined up with the contents of the frame above (margin + border)
        inset = util.UI_MARGIN_M + 1
        controls.setContentsMargins(inset, 0, inset, 0)
        self.check_sync = QCheckBox("Synchronizing")
        self.check_sync.setChecked(True)
        self.check_sync.setToolTip(
            "Synchronize image indices, intensity limits and zoom. The "
            "shortest dataset gives the slider range; images of different "
            "sizes turn it off.")
        controls.addWidget(self.check_sync)
        controls.addWidget(self.make_label(
            "Columns", "Images per row of the grid. 'Auto': one row up to 4 "
            "images, else two rows."))
        self.spin_columns = QSpinBox()
        self.spin_columns.setRange(0, MAX_DATASETS)
        self.spin_columns.setSpecialValueText("Auto")
        self.spin_columns.setFixedHeight(util.BTN_H)
        controls.addWidget(self.spin_columns)
        controls.addStretch(1)
        self.btn_profile = self.make_wide_button(
            "Line profile", lambda: self.show_popup(self.profile_dialog),
            "Profiles of a row (click an image) or a column (double-click) "
            "of the images.")
        self.btn_histogram = self.make_wide_button(
            "Histogram", lambda: self.show_popup(self.histogram_dialog),
            "Histograms of the images; drag the limits to set the contrast.")
        controls.addWidget(self.btn_profile)
        controls.addWidget(self.btn_histogram)
        layout.addLayout(controls, 0)

        self.grid_widget = QWidget()
        self.image_grid = QGridLayout(self.grid_widget)
        self.image_grid.setContentsMargins(0, 0, 0, 0)
        self.image_grid.setSpacing(util.UI_SPACING_M)
        self.lbl_empty = QLabel("Add datasets to compare them (Add... "
                                "selects several at once).")
        self.lbl_empty.setAlignment(Qt.AlignCenter)
        self.image_grid.addWidget(self.lbl_empty, 0, 0)
        layout.addWidget(self.grid_widget, 1)
        self.build_popups()

    def build_popups(self):
        self.profile_dialog = QDialog(self)
        self.profile_dialog.setWindowTitle("Line profile")
        self.profile_dialog.setSizeGripEnabled(False)
        layout = QVBoxLayout(self.profile_dialog)
        row = QHBoxLayout()
        self.lbl_profile = QLabel("Profile")
        row.addWidget(self.lbl_profile)
        self.combo_profile = self.make_combo(
            ("All",), tip="Image(s) whose profile is plotted: all, or one "
            "(useful when their intensity ranges differ).")
        row.addWidget(self.combo_profile)
        row.addStretch(1)
        layout.addLayout(row)
        glw = self.make_plot_widget()
        self.p_prof = self.add_plot(glw, 0, 0, xlabel="X (pixel)",
                                    ylabel="Intensity")
        self.p_prof.addLegend(labelTextSize=f"{util.PLOT_FONT_SIZE}pt",
                             labelTextColor=ren.sel_theme["PG_FG"])
        layout.addWidget(glw, 1)

        self.histogram_dialog = QDialog(self)
        self.histogram_dialog.setWindowTitle("Histogram")
        self.histogram_dialog.setSizeGripEnabled(False)
        layout = QVBoxLayout(self.histogram_dialog)
        row = QHBoxLayout()
        self.lbl_contrast = QLabel("Contrast: all images")
        row.addWidget(self.lbl_contrast)
        self.combo_contrast = self.make_combo(
            (), tip="Image whose contrast the histogram sets when not "
            "synchronizing.")
        self.combo_contrast.hide()
        row.addWidget(self.combo_contrast)
        self.lbl_histogram_show = QLabel("Show")
        row.addWidget(self.lbl_histogram_show)
        self.combo_histogram = self.make_combo(
            ("All",), tip="Image(s) whose histogram is plotted when "
            "synchronizing: all, or one; the contrast set applies to all "
            "the images.")
        row.addWidget(self.combo_histogram)
        row.addStretch(1)
        layout.addLayout(row)
        self.histogram = self.make_histogram("horizontal")
        # Fill the window height instead of pyqtgraph's 152-px cap
        self.histogram.item.vb.setMaximumHeight(16777215)
        self.histogram.setEnabled(False)
        self.histogram_image = pg.ImageItem()
        self.histogram.item.setImageItem(self.histogram_image)
        self.histogram_legend = pg.LegendItem(
            offset=(5, 5), labelTextSize=f"{util.PLOT_FONT_SIZE}pt",
            labelTextColor=ren.sel_theme["PG_FG"])
        self.histogram_legend.setParentItem(self.histogram.item.vb)
        layout.addWidget(self.histogram, 1)

    def show_popup(self, dialog):
        if not dialog.isVisible():
            geometry = self.window().geometry()
            dialog.resize(round(geometry.width() * 0.4),
                          round(geometry.height() * 0.4))
            dialog.move(geometry.center() - dialog.rect().center())
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

