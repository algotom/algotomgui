"""
Rendering of the Center finding tab.
"""

import numpy as np
import pyqtgraph as pg

from PySide6.QtCore import Qt, Signal, QRectF
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                               QGroupBox, QSlider, QSpinBox, QStackedWidget,
                               QGraphicsRectItem, QGridLayout, QSizePolicy,
                               QPlainTextEdit)

import algotomgui.lib.utilities as util
import algotomgui.lib.recon_core as core
import algotomgui.lib.rendering as ren
from algotomgui.lib.rendering import (SliderRow, ImageHistogram,
                                            LineProfileTool,
                                            image_profile_curves)
from algotomgui.lib.recon_rendering import (ReconTabUI, make_row,
                                                   make_split_row, make_pair,
                                                   LABEL_W)

CENTER_METHODS = ("Projection", "Sinogram", "Slice", "Vertical slice")
# Methods reconstructing slices at several centers (run as a script)
SLICE_METHODS = ("Slice", "Vertical slice")


class CenterAlignView(QWidget):
    """Two images on one canvas, the second shifted horizontally by a
    slider. 'side': both on the same rows, their overlap shown as Blend,
    Difference or Overlay;
    'stack': the second below the first (a 180-degree sinogram and its
    flipped copy, joined as a 360-degree sinogram)."""

    shiftChanged = Signal(int)
    MODES = ("Blend", "Difference", "Overlay")

    def __init__(self, tab):
        super().__init__()
        self.first = self.second = None
        self.layout_kind = "side"
        # Contrast limits set in the histogram (None: percentiles)
        self.levels = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(util.UI_SPACING_M)
        self.glw = tab.make_plot_widget()
        self.glw.ci.layout.setContentsMargins(0, 0, 0, 0)
        self.plot = self.glw.addPlot()
        self.plot.layout.setContentsMargins(0, 0, 0, 0)
        for axis in ("left", "bottom", "right", "top"):
            self.plot.hideAxis(axis)
        self.plot.invertY(True)
        self.plot.getViewBox().setAspectLocked(True)
        self.plot.getViewBox().setDefaultPadding(0)
        tab.set_plot_tick_font(self.plot)
        self.title = self.plot.titleLabel
        self.first_item = pg.ImageItem()
        self.second_item = pg.ImageItem()
        self.overlap_item = pg.ImageItem()
        self.overlap_item.setZValue(1)
        for item in (self.first_item, self.second_item, self.overlap_item):
            self.plot.addItem(item)
        self.marker = QGraphicsRectItem()
        self.marker.setPen(pg.mkPen(util.COLORS["green"], width=2))
        self.marker.setBrush(Qt.NoBrush)
        self.marker.setZValue(2)
        self.plot.addItem(self.marker, ignoreBounds=True)
        layout.addWidget(self.glw, 1)

        controls = QHBoxLayout()
        controls.setSpacing(util.UI_SPACING_L)
        tip = ("Shift (pixels) of the second image (flipped left-right). "
               "Center = (width - 1 + shift) / 2. Use the arrow keys for "
               "single steps.")
        controls.addWidget(tab.make_label("Shift", tip))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setToolTip(tip)
        self.slider.setPageStep(10)
        self.spin = QSpinBox()
        self.spin.setToolTip(tip)
        self.spin.setKeyboardTracking(False)
        self.spin.setFixedWidth(util.SMALL_ENTRY_W + 20)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.spin)
        self.combo_mode = tab.make_combo(
            self.MODES, tip="Display of the overlap: Blend: average; "
            "Difference: image 1 - image 2 (uniform where aligned); "
            "Overlay: image 1 in red, image 2 in cyan (gray where "
            "aligned).")
        self.combo_mode.setCurrentText("Difference")
        self.lbl_mode = tab.make_label("Mode")
        controls.addWidget(self.lbl_mode)
        controls.addWidget(self.combo_mode)
        layout.addLayout(controls)
        self.slider.valueChanged.connect(self.on_slider)
        self.spin.valueChanged.connect(self.on_spin)
        self.combo_mode.currentTextChanged.connect(
            lambda _t: self.render_overlap())
        self.setEnabled(False)

    def set_images(self, first, second, layout_kind, shift=0, title=""):
        """Show a new pair (same shapes) with the second shifted by
        'shift'."""
        self.layout_kind = layout_kind
        self.first, self.second = first, second
        self.height, self.width = first.shape
        for widget in (self.slider, self.spin):
            widget.blockSignals(True)
            widget.setRange(-(self.width - 1), self.width - 1)
            widget.blockSignals(False)
        side = layout_kind == "side"
        self.combo_mode.setEnabled(side)
        self.lbl_mode.setEnabled(side)
        self.setEnabled(True)
        ren.BaseTab.set_title(self.plot, title)
        self.normalize()
        self.set_shift(shift, notify=False)
        self.fit()

    def normalize(self):
        """Both images scaled to [0, 1] with the same contrast limits (the
        shared display percentiles)."""
        data = np.concatenate((self.first.ravel(), self.second.ravel()))
        low, high = self.levels if self.levels is not None else \
            util.get_levels(data, ren.display["pmin"], ren.display["pmax"])
        scale = max(high - low, 1e-12)
        self.images = [np.clip((np.float32(m) - low) / scale, 0, 1)
                       for m in (self.first, self.second)]
        lut = ren.get_colormap(ren.display["cmap"]).getLookupTable(nPts=256)
        self.lut = lut
        for item, image in zip((self.first_item, self.second_item),
                               self.images):
            item.setImage(image, levels=(0, 1), autoLevels=False)
            item.setLookupTable(lut)

    def refresh_display(self):
        if self.first is not None:
            self.normalize()
            self.render_overlap()

    def shift(self):
        return self.slider.value()

    def set_shift(self, shift, notify=True):
        shift = int(np.clip(round(shift), -(self.width - 1), self.width - 1))
        for widget in (self.slider, self.spin):
            widget.blockSignals(True)
            widget.setValue(shift)
            widget.blockSignals(False)
        self.place()
        if notify:
            self.shiftChanged.emit(shift)

    def on_slider(self, value):
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        self.spin.blockSignals(False)
        self.place()
        self.shiftChanged.emit(value)

    def on_spin(self, value):
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self.place()
        self.shiftChanged.emit(value)

    def place(self):
        if self.first is None:
            return
        shift, width, height = self.shift(), self.width, self.height
        self.first_item.setRect(QRectF(-0.5, -0.5, width, height))
        top = -0.5 if self.layout_kind == "side" else height - 0.5
        self.second_item.setRect(QRectF(shift - 0.5, top, width, height))
        self.start = max(0, shift)
        self.end = min(width, shift + width)
        self.render_overlap()

    def render_overlap(self):
        if self.first is None:
            return
        if self.layout_kind == "stack":
            # Joint of the two sinograms
            self.overlap_item.setVisible(False)
            self.marker.setRect(QRectF(min(0, self.shift()) - 0.5,
                                       self.height - 0.5,
                                       self.width + abs(self.shift()), 0))
            self.marker.setVisible(True)
            return
        if self.end <= self.start:
            self.overlap_item.setVisible(False)
            self.marker.setVisible(False)
            return
        shift = self.shift()
        first = self.images[0][:, self.start:self.end]
        second = self.images[1][:, self.start - shift:self.end - shift]
        mode = self.combo_mode.currentText()
        if mode == "Overlay":
            left, right = (first, second) if shift >= 0 else (second, first)
            image = np.stack((left, right, right), axis=-1)
            self.overlap_item.setLookupTable(None)
        elif mode == "Blend":
            image = 0.5 * (first + second)
            self.overlap_item.setLookupTable(self.lut)
        else:
            image = np.clip(0.5 + (first - second), 0, 1)
            self.overlap_item.setLookupTable(self.lut)
        self.overlap_item.setImage(image, levels=(0, 1), autoLevels=False)
        rect = QRectF(self.start - 0.5, -0.5, self.end - self.start,
                      self.height)
        self.overlap_item.setRect(rect)
        self.overlap_item.setVisible(True)
        self.marker.setRect(rect)
        self.marker.setVisible(True)

    def fit(self):
        self.plot.autoRange(padding=0)

    def clear(self):
        self.first = self.second = None
        for item in (self.first_item, self.second_item, self.overlap_item):
            item.clear()
        self.marker.setVisible(False)
        self.setEnabled(False)


class CenterFinderUI(ReconTabUI):
    """Find the center of rotation manually: inputs on top, preprocessing and
    the method on the left, the alignment (projection or sinogram) or the
    slices reconstructed at several centers on the right."""

    RECON_METHODS = ("FBP", "BPF", "DFI", "Gridrec")

    def build_left_panel(self, layout):
        column = QVBoxLayout()
        column.setSpacing(util.UI_SPACING_L)
        panel = self.make_left_panel(column)
        grid = self.make_group(panel, "Scan")
        self.build_scan_type(grid)
        self.build_ffc_group(panel, "1. Flat-field correction")
        self.build_distortion_group(panel, "2. Distortion correction")
        grid = self.build_crop_group(panel, "3. Cropping")
        self.spin_crop_top = self.make_spin(
            0, 100000, 0, "Rows cropped at the top of the projections "
            "(Projection and Vertical slice methods).")
        self.spin_crop_bottom = self.make_spin(
            0, 100000, 0, "Rows cropped at the bottom of the projections "
            "(Projection and Vertical slice methods).")
        # Shown for the Projection and Vertical slice methods
        self.crop_rows = (
            self.make_label("Top", self.spin_crop_top.toolTip()),
            make_pair(self.spin_crop_top, "Bottom", self.spin_crop_bottom,
                      self.spin_crop_bottom.toolTip()))
        grid.addWidget(self.crop_rows[0], 1, 0)
        grid.addWidget(self.crop_rows[1], 1, 1)
        self.build_downsampling_group(panel, "4. Binning", angle_skip=False)
        self.build_ring_group(panel, "5. Ring removal (sinograms)")

        grid = self.make_group(panel, "6. Method")
        method_step = self.step_groups[-1]
        self.combo_center_method = self.add_combo(
            grid, 0, "Using", CENTER_METHODS,
            tip="Projection: align a projection with the projection 180 "
                "degrees from it, flipped left-right. Sinogram: standard "
                "scan: join a sinogram and its flipped copy into a "
                "360-degree sinogram (the idea of find_center_vo); "
                "half-acquisition scan: align the two halves of the "
                "sinogram, the second flipped. Slice: reconstruct a slice at "
                "several centers. Vertical slice: reconstruct a vertical "
                "slice (along the rotation axis) at several centers, as "
                "algotom find_center_visual_vertical_slices; the projections "
                "are read a chunk at a time, not all in memory.")
        stack, pages = self.add_stack(grid, 1, CENTER_METHODS)
        self.method_stack = stack
        self.spin_proj_index = self.add_spin(
            pages["Projection"], 0, "Projection index", 0, 1000000, 0,
            "Projection aligned with the one 180 degrees from it.")
        self.btn_show_proj = self.make_button("Show", self.show_alignment)
        pages["Projection"].addWidget(self.btn_show_proj, 1, 0, 1, 2)
        self.spin_sino_index = self.add_spin(
            pages["Sinogram"], 0, "Sinogram index", -1, 1000000, -1,
            "Detector row of the sinogram. 'Mid': the middle row.")
        self.spin_sino_index.setSpecialValueText("Mid")
        self.btn_show_sino = self.make_button("Show", self.show_alignment)
        pages["Sinogram"].addWidget(self.btn_show_sino, 1, 0, 1, 2)
        grid_slice = pages["Slice"]
        self.spin_slice_index = self.add_spin(
            grid_slice, 0, "Slice index", -1, 1000000, -1,
            "Detector row of the slice. 'Mid': the middle row.")
        self.spin_slice_index.setSpecialValueText("Mid")
        self.combo_method = self.add_combo(
            grid_slice, 1, "Method", self.RECON_METHODS,
            tip="FBP: filtered back-projection (GPU if available, else CPU). "
                "BPF: back-projection filtering (GPU if available, else "
                "CPU). DFI: direct Fourier inversion (CPU). Gridrec: needs "
                "tomopy.")
        self.check_gpu = self.make_check("Use GPU (FBP, BPF)", True,
                                         "Use an Nvidia GPU if available.")
        self.check_slice_log = self.make_check(
            "Apply log", True, "Apply the logarithm function to the "
            "sinogram before reconstruction (algotom apply_log).")
        grid_slice.addWidget(make_split_row(None, self.check_slice_log,
                                            self.check_gpu), 2, 0, 1, 2)
        self.build_vertical_page(pages["Vertical slice"])
        # Shared by Slice and Vertical slice: the centers, format and run
        common, grid_common = self.make_sub_grid()
        self.slice_common = common
        # Projection, the first method, doesn't use them
        common.setVisible(False)
        grid.addWidget(common, 2, 0, 1, 2)
        center_tip = ("Centers in pixels of the uncropped, full-size "
                      "projection: from Start to Stop (included), every "
                      "Step.")
        self.edit_center_start = self.add_entry(grid_common, 0, "Start", "",
                                                center_tip)
        self.edit_center_stop = self.add_entry(grid_common, 1, "Stop", "",
                                               center_tip)
        self.edit_center_step = self.add_entry(grid_common, 2, "Step", "1.0",
                                               center_tip)
        self.combo_format = self.add_combo(
            grid_common, 3, "Format", ("hdf", "tif"), current="hdf",
            tip="Slices saved to <output base>/<name of the tomography data "
                "folder>/find_center_### (output base: Data browser, Output "
                "base). hdf: find_center.hdf (entry/data/data, the centers in "
                "entry/data/centers, the configuration in "
                "entry/parameters). tif: rec_####.tif, one per center. "
                "parameters.json holds the configuration and the centers.")
        self.btn_reconstruct, self.btn_stop = self.add_buttons(
            grid_common, 4, [("Reconstruct", self.reconstruct_slices),
                             ("Stop", self.stop_run)])
        self.btn_reconstruct.setToolTip(
            "Create a new run folder <output base>/<name of the data "
            "folder>/find_center_### with the script (center_finding.py), "
            "parameters.json and run.log, and run the script with the local "
            "Python (Workflow manager tab): the slice is reconstructed at "
            "each center, and each slice is shown as soon as it is saved "
            "(Vertical slice: all the centers of a pass over the "
            "projections at once). "
            "One workflow runs at a time on this computer.")
        self.btn_stop.setToolTip("Stop the running script (the slices "
                                 "already saved are kept).")
        self.btn_stop.setEnabled(False)
        self.combo_center_method.currentIndexChanged.connect(
            self.on_method_changed)
        self.finish_steps()
        # Open: its Show and Run buttons are always needed
        method_step.set_expanded(True)
        panel.addStretch(1)

        box = QGroupBox("Center of rotation")
        box.setFixedWidth(util.LEFT_PANEL_W + 24)
        grid = self.make_grid(box)
        grid.setColumnMinimumWidth(0, LABEL_W)
        grid.setColumnStretch(1, 1)
        tip = ("Center found, in pixels of the uncropped, full-size "
               "projection. Edit it and press Enter to move the alignment.")
        grid.addWidget(self.make_label("Center", tip), 0, 0)
        self.edit_center = self.make_line_edit("", tip=tip)
        self.edit_center.returnPressed.connect(self.on_center_edited)
        grid.addWidget(self.edit_center, 0, 1)
        # Two rows on a grid of four equal columns: Use | Open list |
        # Add to list | Show, then the list file (3 columns) | Save
        buttons = QWidget()
        bgrid = QGridLayout(buttons)
        bgrid.setContentsMargins(0, 0, 0, 0)
        bgrid.setHorizontalSpacing(util.UI_SPACING_ML)
        bgrid.setVerticalSpacing(util.UI_SPACING_ML)
        specs = (
            ("btn_send_center", "Use", self.send_center,
             "Set this center in the reconstruction tabs (Slice "
             "reconstruction, Parameter tuning, Full and Vertical "
             "reconstruction) and show the tab the inputs came from (Slice "
             "reconstruction by default)."),
            ("btn_open_centers", "Open list", self.open_centers,
             "Open a list of centers (CSV file) to keep adding to it."),
            ("btn_add_center", "Add to list", self.add_center,
             "Add the data path, crop left and this center to the list of "
             "centers."),
            ("btn_show_centers", "Show", self.show_centers,
             "Show the list of centers as a table (right-click a row to "
             "delete it)."))
        for col, (name, text, callback, tip) in enumerate(specs):
            button = self.make_button(text, callback, tip)
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            setattr(self, name, button)
            bgrid.addWidget(button, 0, col)
            bgrid.setColumnStretch(col, 1)
        list_tip = ("CSV file of the list of centers: the opened list, or "
                    "the file it is saved to (asked for if empty).")
        self.edit_centers_path = self.make_line_edit(tip=list_tip)
        self.edit_centers_path.setSizePolicy(QSizePolicy.Ignored,
                                             QSizePolicy.Fixed)
        bgrid.addWidget(self.edit_centers_path, 1, 0, 1, 3)
        self.btn_save_centers = self.make_button(
            "Save", self.save_centers,
            "Save the list of centers to this CSV (text) file.")
        self.btn_save_centers.setSizePolicy(QSizePolicy.Ignored,
                                            QSizePolicy.Fixed)
        bgrid.addWidget(self.btn_save_centers, 1, 3)
        grid.addWidget(buttons, 1, 0, 1, 2)
        column.addWidget(box, 0)
        layout.addLayout(column, 0)

    def reset_view(self):
        """Full view of the alignment and the slice."""
        self.align_view.fit()
        self.p_slice.enableAutoRange()

    def build_plots(self, layout):
        self.view_stack = QStackedWidget()
        self.align_view = CenterAlignView(self)
        self.view_stack.addWidget(self.align_view)
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(util.UI_SPACING_M)
        glw = self.make_plot_widget()
        self.p_slice = self.add_plot(glw, 0, 0, "", "X (pixel)", "Y (pixel)",
                                     image=True)
        page_layout.addWidget(glw, 1)
        row = QHBoxLayout()
        self.slider_center = SliderRow("Center", "Slices reconstructed at "
                                       "each center.")
        self.slider_center.valueChanged.connect(lambda _v: self.show_slice())
        row.addWidget(self.slider_center, 1)
        self.btn_use_center = self.make_button(
            "Use this center", self.use_slice_center,
            "Set the center of the shown slice as the center found, and in "
            "the reconstruction tabs (Slice reconstruction, Parameter "
            "tuning, Full and Vertical reconstruction).")
        row.addWidget(self.btn_use_center)
        page_layout.addLayout(row)
        self.lbl_output = QLabel("Script output:")
        self.lbl_output.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_output.setWordWrap(True)
        page_layout.addWidget(self.lbl_output, 0)
        self.text_log = QPlainTextEdit()
        self.text_log.setReadOnly(True)
        self.text_log.setMaximumBlockCount(5000)
        self.text_log.setFixedHeight(round(8 * util.BTN_H * 2 / 3))
        self.text_log.setToolTip("Output of the running script (also saved "
                                 "to run.log in the run folder).")
        page_layout.addWidget(self.text_log, 0)
        self.view_stack.addWidget(page)
        self.lbl_info = QLabel()
        self.lbl_info.setWordWrap(True)
        self.image_histogram = ImageHistogram(self)
        self.histogram = self.image_histogram.widget
        # Line profiles of the alignment (both images) and of the slices
        view = self.align_view
        self.profile_tools = (
            LineProfileTool(self, view.glw, view.plot, self.align_profiles,
                            self.align_bounds),
            LineProfileTool(self, glw, self.p_slice, *image_profile_curves(
                lambda: getattr(self.p_slice.image_item, "raw_data",
                                None))))
        view.shiftChanged.connect(lambda _s: self.profile_tools[0].update())
        self.btn_profile = self.make_button(
            "Line profile", self.show_profile,
            "Intensity profile of a row (click the image) or a column "
            "(double-click) of the shown view; for the alignment, of both "
            "images.")
        self.btn_profile.setFixedWidth(self.histogram.width())
        # Histogram, with Line profile beneath it (on the row of the
        # sliders)
        column = QVBoxLayout()
        column.setSpacing(util.UI_SPACING_M)
        column.addWidget(self.histogram, 1)
        column.addWidget(self.btn_profile, 0)
        view = QHBoxLayout()
        view.setSpacing(util.UI_SPACING_M)
        view.addWidget(self.view_stack, 1)
        view.addLayout(column, 0)
        right = QVBoxLayout()
        right.setSpacing(util.UI_SPACING_M)
        right.addLayout(view, 1)
        right.addWidget(self.lbl_info, 0)
        layout.addLayout(right, 1)

    def show_profile(self):
        page = self.view_stack.currentIndex()
        self.profile_tools[1 - page].close()
        self.profile_tools[page].show()

    def align_bounds(self):
        view = self.align_view
        if view.first is None:
            return None
        height, width = view.first.shape
        shift = view.shift()
        rows = 2 * height if view.layout_kind == "stack" else height
        return min(0, shift), max(width, width + shift) - 1, 0, rows - 1

    def align_profiles(self, index, vertical):
        """Profiles of image 1 and of image 2 (flipped, shifted) at a row or
        column of the alignment view."""
        view = self.align_view
        if view.first is None:
            return []
        first, second = view.first, view.second
        height, width = first.shape
        shift = view.shift()
        stack = view.layout_kind == "stack"
        names = ("Image 1", "Image 2 (flipped, shifted)")
        out = []
        if vertical:
            y = np.arange(height)
            if 0 <= index < width:
                out.append((y, first[:, index], names[0]))
            if 0 <= index - shift < width:
                out.append((y + height if stack else y,
                            second[:, index - shift], names[1]))
            return out
        x = np.arange(width)
        if 0 <= index < height:
            out.append((x, first[index], names[0]))
        row = index - height if stack else index
        if 0 <= row < height:
            out.append((x + shift, second[row], names[1]))
        return out

    def build_vertical_page(self, grid):
        """Options of the Vertical slice method (algotom vertrec)."""
        self.spin_vert_position = self.add_spin(
            grid, 0, "Position", -1, 1000000, -1,
            "Position of the vertical slice: its distance across the "
            "reconstructed area, in pixels of the uncropped, full-size "
            "projection (algotom slice_index). 'Auto': 50 pixels (of the "
            "binned image) before the middle, where ring artifacts are "
            "weaker; the middle if the image is too small.")
        self.spin_vert_position.setSpecialValueText("Auto")
        self.edit_vert_alpha = self.add_entry(
            grid, 1, "Orientation", "0.0",
            "Angle of the vertical slice, in degrees (0 to 180).")
        self.combo_vert_ramp = self.add_combo(
            grid, 2, "Ramp filter", core.VERTICAL_RAMP_FILTERS,
            current="after", tip="When the ramp filter is applied: after "
            "the back-projection (default), before (on each projection), "
            "or none.")
        self.combo_vert_filter = self.add_combo(
            grid, 3, "Filter", ("hann",) + tuple(
                f for f in core.WINDOW_FILTERS if f != "hann") + ("none",),
            current="hann", tip="Smoothing window of the ramp filter.")
        self.spin_vert_chunk = self.add_spin(
            grid, 4, "Chunk", 1, 10000, 30,
            "Projections read and back-projected at a time: memory use "
            "(the data is never loaded all at once).")
        self.check_vert_log = self.make_check(
            "Apply log", True, "Apply the logarithm function to the "
            "flat-field corrected projections.")
        self.check_vert_gpu = self.make_check(
            "Use GPU", True, "Use an Nvidia GPU (numba CUDA) if available.")
        grid.addWidget(make_split_row(None, self.check_vert_log,
                                      self.check_vert_gpu), 5, 0, 1, 2)

    def on_method_changed(self, index):
        method = CENTER_METHODS[index]
        self.method_stack.setCurrentIndex(index)
        for widget in self.crop_rows:
            widget.setVisible(method in ("Projection", "Vertical slice"))
        self.slice_common.setVisible(method in SLICE_METHODS)
        self.view_stack.setCurrentIndex(1 if method in SLICE_METHODS else 0)
        self.update_instruction()
