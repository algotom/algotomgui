"""
Interactions of the Comparison viewer tab.
"""

import math
import os
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, QSignalBlocker
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QFileDialog, QMessageBox, QComboBox,
                               QPushButton, QTableWidgetItem)

import algotomgui.lib.rendering as ren
import algotomgui.lib.utilities as util
import algotomgui.lib.job_core as jcore
import algotomgui.lib.comparison_rendering as cren
from algotomgui.lib.base_logic import BaseLogic
from algotomgui.lib.dataset_picker import (IMAGES,
                                                 pick_datasets)

class Dataset:
    """One compared dataset: its stack, shown image and panel."""

    def __init__(self, path, key, keys, stack, index, panel):
        self.path = path
        self.key = key
        self.keys = keys
        self.stack = stack
        self.index = index
        self.panel = panel
        self.image = None
        self.levels = None
        self.timer = None

    @property
    def size(self):
        return len(self.stack)

    @property
    def shape(self):
        return tuple(self.stack.shape[1:])


def open_dataset(path, key=None):
    """(stack, index, key, keys) of a path: an HDF/nxs file (2D or 3D
    dataset), a folder of tif files, or an image file (tif or other, that
    image alone)."""
    lower = path.lower()
    if os.path.isdir(path):
        return util.TomoStack(path), 0, "", []
    if lower.endswith(util.HDF_EXT):
        keys = [k for k, _ in util.hdf_array_keys(path, 2, 3)]
        if not keys:
            raise ValueError(f"No 2D or 3D dataset in {path}")
        key = key if key in keys else util.guess_data_key(keys) or keys[0]
        return util.TomoStack(path, key, allow_single_image=True), 0, key, \
            keys
    if lower.endswith(util.IMAGE_EXT):
        return util.TomoStack(path, allow_single_image=True), 0, "", []
    raise ValueError(f"Not an image, HDF/nxs file or folder: {path}")


class ComparisonViewer(BaseLogic, cren.ComparisonViewerUI):
    """Compare several datasets with optional synchronized controls."""

    def __init__(self):
        super().__init__()
        self.datasets = []
        self.zoom_guard = False
        self.shared_levels = None
        self.histogram_limits = (0.0, 1.0)
        self.settings = self.display_settings()
        self.profile_index = None
        self.profile_vertical = False
        self.profile_source = None
        self.profile_curves = []
        self.histogram_curves = []
        self.check_sync.toggled.connect(lambda _on: self.on_sync_changed())
        self.spin_columns.valueChanged.connect(lambda _v: self.relayout())
        self.combo_profile.currentIndexChanged.connect(
            lambda _i: self.update_profiles())
        self.combo_contrast.currentIndexChanged.connect(
            lambda _i: self.update_histogram())
        self.combo_histogram.currentIndexChanged.connect(
            lambda _i: self.update_histogram())
        self.levels_timer = QTimer(self)
        self.levels_timer.setSingleShot(True)
        self.levels_timer.setInterval(60)
        self.levels_timer.timeout.connect(self.apply_histogram_levels)
        self.histogram.item.sigLevelsChanged.connect(
            lambda _item: self.levels_timer.start())

    @staticmethod
    def display_settings():
        return (ren.display["scale"], ren.display["pmin"],
                ren.display["pmax"])

    # Datasets
    def browse_datasets(self):
        """Datasets selected in a folder tree (several, in any folders)."""
        paths, folder = pick_datasets(
            self, "Add datasets to compare", self.last_folder("data"),
            IMAGES, "HDF/nxs files (2D or 3D dataset), folders of tif "
            "files, tif and other image files.",
            getattr(self, "exec_picker", None))
        self.remember_folder("data", folder)
        if paths:
            self.add_paths(paths)

    def add_paths(self, paths, key=None):
        """Add datasets; errors are reported together."""
        errors, added = [], 0
        for path in paths:
            if len(self.datasets) >= cren.MAX_DATASETS:
                errors.append(f"At most {cren.MAX_DATASETS} datasets: "
                              f"{os.path.basename(path)} and the next ones "
                              f"were not added.")
                break
            try:
                self.add_dataset(path, key)
                added += 1
            except Exception as error:
                # Parent folders too: e.g. scan_#####/<run>/<file>
                name = os.path.join(*os.path.normpath(path).split(
                    os.sep)[-3:])
                errors.append(f"{name}: {error}")
        if added:
            self.after_datasets_changed()
            self.set_status(f"{added} dataset(s) added "
                            f"({len(self.datasets)} compared).")
        if errors:
            QMessageBox.warning(self, "Datasets not added", "\n".join(errors))

    def add_dataset(self, path, key=None):
        # An HDF file still being written (e.g. a running reconstruction):
        # not opened, a reader's lock can make its writer fail
        if path.lower().endswith(util.HDF_EXT) and jcore.being_written(path):
            raise ValueError("still being written by a running script, "
                             "skipped (add it when the run has ended)")
        stack, index, key, keys = open_dataset(path, key)
        panel = cren.ImagePanel(self, len(self.datasets))
        dataset = Dataset(os.path.abspath(path), key, keys, stack, index,
                          panel)
        dataset.timer = QTimer(self)
        dataset.timer.setSingleShot(True)
        dataset.timer.setInterval(util.SLICE_UPDATE_DELAY_MS)
        dataset.timer.timeout.connect(lambda d=dataset: self.show_dataset(d))
        panel.slider.valueChanged.connect(
            lambda _v, d=dataset: self.on_index_changed(d))
        panel.plot.vb.sigRangeChanged.connect(
            lambda *_args, d=dataset: self.on_range_changed(d))
        self.connect_click(panel.glw, [panel.plot],
                           lambda _plot, point, double, d=dataset:
                           self.on_image_click(d, point, double))
        self.glws.append(panel.glw)
        self.datasets.append(dataset)
        self.add_table_row(dataset)

    def add_table_row(self, dataset):
        row = self.table.rowCount()
        self.table.insertRow(row)
        number = QTableWidgetItem("")
        number.setTextAlignment(Qt.AlignCenter)
        self.table.setItem(row, 0, number)
        item = QTableWidgetItem(dataset.path)
        item.setToolTip(dataset.path)
        self.table.setItem(row, 1, item)
        combo = QComboBox()
        combo.addItems(dataset.keys)
        combo.setCurrentText(dataset.key)
        combo.setEnabled(bool(dataset.keys))
        combo.currentTextChanged.connect(
            lambda key, d=dataset: self.change_key(d, key))
        self.table.setCellWidget(row, 2, combo)
        button = QPushButton("\u2715")
        button.setToolTip("Remove this dataset.")
        button.setFixedWidth(util.BTN_H + 6)
        button.clicked.connect(lambda _c=False, d=dataset:
                               self.remove_dataset(d))
        self.table.setCellWidget(row, 3, button)

    @ren.safe_call
    def change_key(self, dataset, key):
        if not key or key == dataset.key:
            return
        stack, index, key, _keys = open_dataset(dataset.path, key)
        dataset.stack.close()
        dataset.stack, dataset.key, dataset.index = stack, key, index
        dataset.image = dataset.levels = None
        self.after_datasets_changed()

    def remove_dataset(self, dataset):
        number = self.datasets.index(dataset)
        # The timer (parented to the tab) and its slot keep the dataset
        # alive: release it and the dataset's arrays
        timer, dataset.timer = dataset.timer, None
        timer.stop()
        timer.timeout.disconnect()
        timer.deleteLater()
        # Not in loaded_datasets() any more: closed only here
        dataset.stack.close()
        dataset.stack = dataset.image = dataset.levels = None
        panel = dataset.panel
        panel.plot.image_item.clear()
        panel.plot.image_item.raw_data = None
        for items, item in ((self.plots, panel.plot),
                            (self.image_items, panel.plot.image_item),
                            (self.glws, panel.glw)):
            if item in items:
                items.remove(item)
        self.image_grid.removeWidget(panel)
        panel.deleteLater()
        self.datasets.pop(number)
        self.table.removeRow(number)
        if self.profile_source is dataset:
            self.profile_source = None
        self.after_datasets_changed()

    @ren.safe_call
    def clear_datasets(self):
        for dataset in list(self.datasets):
            self.remove_dataset(dataset)
        self.set_status("Datasets cleared.")

    def after_datasets_changed(self):
        """Numbers, colors, grid, slider ranges and synchronization after
        datasets were added, removed or changed."""
        for number, dataset in enumerate(self.datasets):
            item = self.table.item(number, 0)
            item.setText(str(number + 1))
            item.setForeground(QColor(cren.DATASET_COLORS[number]))
            dataset.panel.set_number(number)
        labels = [f"Image {n + 1}" for n in range(len(self.datasets))]
        for combo, items in ((self.combo_profile, ["All"] + labels),
                             (self.combo_histogram, ["All"] + labels),
                             (self.combo_contrast, labels)):
            current = combo.currentIndex()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            combo.setCurrentIndex(min(max(current, 0), len(items) - 1))
            combo.blockSignals(False)
        self.rebuild_curves()
        self.relayout()
        self.disable_sync_if_mismatched()
        self.update_slider_ranges()
        for dataset in self.datasets:
            self.show_dataset(dataset, refresh=False)
        self.fit_images()
        self.refresh_contrast()

    def relayout(self):
        while self.image_grid.count():
            self.image_grid.takeAt(0)
        count = len(self.datasets)
        self.lbl_empty.setVisible(count == 0)
        if not count:
            self.image_grid.addWidget(self.lbl_empty, 0, 0)
            return
        columns = self.spin_columns.value() or \
            (count if count <= 4 else math.ceil(count / 2))
        for col in range(cren.MAX_DATASETS):
            self.image_grid.setColumnStretch(col, 1 if col < columns else 0)
        for number, dataset in enumerate(self.datasets):
            row, col = divmod(number, columns)
            self.image_grid.addWidget(dataset.panel, row, col)

    def rebuild_curves(self):
        for curve in self.profile_curves:
            self.p_prof.removeItem(curve)
        for curve in self.histogram_curves:
            self.histogram.item.vb.removeItem(curve)
        self.profile_curves = [
            self.p_prof.plot(pen=pg.mkPen(cren.DATASET_COLORS[n], width=1.0))
            for n in range(len(self.datasets))]
        self.histogram_curves = []
        for number in range(len(self.datasets)):
            color = QColor(cren.DATASET_COLORS[number])
            color.setAlpha(40)
            curve = pg.PlotCurveItem(pen=pg.mkPen(cren.DATASET_COLORS[number]),
                                     fillLevel=0, brush=pg.mkBrush(color))
            self.histogram.item.vb.addItem(curve)
            self.histogram_curves.append(curve)

    # Indices
    def synchronized(self):
        return self.check_sync.isChecked()

    def update_slider_ranges(self):
        if not self.datasets:
            return
        size = min(d.size for d in self.datasets)
        for dataset in self.datasets:
            maximum = (size if self.synchronized() else dataset.size) - 1
            dataset.index = min(dataset.index, maximum)
            dataset.panel.slider.set_range(maximum)
            dataset.panel.slider.set_value(dataset.index, notify=False)
        if self.synchronized():
            index = self.datasets[0].index
            for dataset in self.datasets:
                dataset.index = index
                dataset.panel.slider.set_value(index, notify=False)

    def on_index_changed(self, dataset):
        if dataset not in self.datasets:
            return
        dataset.index = dataset.panel.slider.value()
        dataset.timer.start()
        if not self.synchronized():
            return
        for other in self.datasets:
            if other is not dataset:
                other.index = dataset.index
                other.panel.slider.set_value(dataset.index, notify=False)
                other.timer.start()

    def show_dataset(self, dataset, refresh=True):
        """Read and show the image of the dataset's index."""
        try:
            dataset.image = dataset.stack.image(dataset.index)
        except Exception as error:
            self.set_status(f"Image {self.datasets.index(dataset) + 1}: "
                            f"{error}")
            return
        name = os.path.basename(dataset.path)
        if dataset.stack.kind == "tif" and not dataset.stack.single_image:
            name = os.path.basename(dataset.stack.files[dataset.index])
        elif dataset.key:
            name += f" :: {dataset.key}"
        number = self.datasets.index(dataset) + 1
        self.set_title(dataset.panel.plot, f"{number}: {name} | "
                       f"{dataset.index}/{dataset.size - 1}")
        if refresh:
            self.refresh_contrast()

    # Synchronization
    def sizes_mismatch(self):
        return len({d.shape for d in self.datasets}) > 1

    def disable_sync_if_mismatched(self):
        if not (self.synchronized() and self.sizes_mismatch()):
            return False
        sizes = ", ".join(f"{d.shape[1]}x{d.shape[0]}" for d in self.datasets)
        self.check_sync.setChecked(False)
        self.set_status(f"Image sizes differ ({sizes}): synchronizing is "
                        f"turned off.")
        return True

    def on_sync_changed(self):
        if self.disable_sync_if_mismatched():
            return
        synchronized = self.synchronized()
        self.lbl_contrast.setText("Contrast: all images" if synchronized
                                  else "Contrast")
        self.combo_contrast.setVisible(not synchronized)
        for widget in (self.lbl_histogram_show, self.combo_histogram):
            widget.setVisible(synchronized)
        if synchronized:
            # All the profiles and histograms when synchronizing starts
            for combo in (self.combo_profile, self.combo_histogram):
                with QSignalBlocker(combo):
                    combo.setCurrentIndex(0)
            source = self.contrast_source()
            self.shared_levels = source.levels if source else None
        self.update_slider_ranges()
        for dataset in self.datasets:
            self.show_dataset(dataset, refresh=False)
        if synchronized:
            self.fit_images()
        self.refresh_contrast()

    def reset_view(self):
        """Full view of the images (Reset of the main window)."""
        self.fit_images()
        self.sync_profile_range()

    def fit_images(self):
        if not self.datasets:
            return
        self.zoom_guard = True
        try:
            for dataset in self.datasets:
                shapes = [d.shape for d in self.datasets] \
                    if self.synchronized() else [dataset.shape]
                height = max(s[0] for s in shapes)
                width = max(s[1] for s in shapes)
                dataset.panel.plot.setRange(xRange=(-0.5, width - 0.5),
                                            yRange=(-0.5, height - 0.5),
                                            padding=0)
        finally:
            self.zoom_guard = False
        self.sync_profile_range()

    def on_range_changed(self, dataset):
        if self.zoom_guard:
            return
        if self.synchronized():
            x_range, y_range = dataset.panel.plot.vb.viewRange()
            self.zoom_guard = True
            try:
                for other in self.datasets:
                    if other is not dataset:
                        other.panel.plot.setRange(xRange=x_range,
                                                  yRange=y_range, padding=0)
            finally:
                self.zoom_guard = False
        self.sync_profile_range()

    # Contrast
    @staticmethod
    def scaled(image):
        return util.log_scale(image) if ren.display["scale"] == "log" \
            else np.asarray(image, np.float32)

    def shown(self):
        return [d for d in self.datasets if d.image is not None]

    def contrast_source(self):
        if not self.datasets:
            return None
        number = min(max(self.combo_contrast.currentIndex(), 0),
                     len(self.datasets) - 1)
        return self.datasets[number]

    def refresh_contrast(self):
        """Automatic limits where none is set (percentiles of all the
        images when synchronizing), then the images and windows."""
        pmin, pmax = ren.display["pmin"], ren.display["pmax"]
        shown = self.shown()
        if self.synchronized():
            if self.shared_levels is None and shown:
                self.shared_levels = util.get_levels(np.concatenate(
                    [self.scaled(d.image).ravel() for d in shown]), pmin, pmax)
            for dataset in shown:
                dataset.levels = self.shared_levels
        else:
            for dataset in shown:
                if dataset.levels is None:
                    dataset.levels = util.get_levels(
                        self.scaled(dataset.image), pmin, pmax)
        self.render_images()
        self.update_histogram()
        self.update_profiles()

    def render_images(self):
        self.zoom_guard = True
        try:
            for dataset in self.shown():
                item = dataset.panel.plot.image_item
                item.contrast_levels = dataset.levels
                self.show_image(dataset.panel.plot, dataset.image)
        finally:
            self.zoom_guard = False

    def update_histogram(self):
        legend = self.histogram_legend
        legend.clear()
        for curve in self.histogram_curves:
            curve.setData([], [])
        shown = self.shown()
        if self.synchronized():
            choice = self.combo_histogram.currentIndex()
            sources = shown if choice <= 0 else \
                [d for d in self.datasets[choice - 1:choice] if d in shown]
            limits = self.shared_levels
        else:
            source = self.contrast_source()
            sources = [source] if source in shown else []
            limits = source.levels if sources else None
        if not sources:
            self.histogram_image.clear()
            self.histogram.item.plot.setData([], [])
            self.histogram.setEnabled(False)
            return
        arrays = [self.scaled(d.image) for d in sources]
        low = min(float(np.nanmin(a)) for a in arrays)
        high = max(float(np.nanmax(a)) for a in arrays)
        high = high if high > low else low + 1.0
        bins = np.linspace(low, high, 257)
        with QSignalBlocker(self.histogram.item):
            # The (hidden) histogram of the widget: its first image
            self.histogram_image.setImage(arrays[0], levels=limits,
                                          autoLevels=False)
            self.histogram.item.plot.setData([], [])
            for dataset, array in zip(sources, arrays):
                number = self.datasets.index(dataset)
                counts, _ = np.histogram(array[np.isfinite(array)], bins)
                curve = self.histogram_curves[number]
                curve.setData(0.5 * (bins[1:] + bins[:-1]), counts)
                legend.addItem(curve, f"Image {number + 1}")
            self.histogram.item.setHistogramRange(low, high, padding=0.02)
            self.histogram.item.vb.enableAutoRange(axis=pg.ViewBox.YAxis)
            self.histogram_limits = limits
            self.histogram.item.setLevels(*limits)
        self.histogram.setEnabled(True)

    def apply_histogram_levels(self):
        if not self.histogram.isEnabled():
            return
        low, high = self.histogram.item.getLevels()
        if not np.isfinite((low, high)).all() or high <= low:
            with QSignalBlocker(self.histogram.item):
                self.histogram.item.setLevels(*self.histogram_limits)
            return
        levels = (float(low), float(high))
        self.histogram_limits = levels
        if self.synchronized():
            self.shared_levels = levels
            for dataset in self.shown():
                dataset.levels = levels
        else:
            source = self.contrast_source()
            if source is not None:
                source.levels = levels
        self.render_images()

    def reset_histogram_contrast(self):
        """Automatic limits (Reset of the image display)."""
        self.shared_levels = None
        for dataset in self.datasets:
            dataset.levels = None
        self.refresh_contrast()

    def apply_display_settings(self, auto_range=False):
        settings = self.display_settings()
        if settings != self.settings:
            self.settings = settings
            self.shared_levels = None
            for dataset in self.datasets:
                dataset.levels = None
        self.refresh_contrast()
        if auto_range:
            self.fit_images()

    # Line profiles
    def on_image_click(self, dataset, point, double):
        if dataset.image is None:
            return
        index = int(np.floor((point.x() if double else point.y()) + 0.5))
        if not 0 <= index < dataset.image.shape[1 if double else 0]:
            return
        self.profile_source = dataset
        self.profile_index = index
        self.profile_vertical = double
        self.update_profiles()

    def profile_datasets(self):
        choice = self.combo_profile.currentIndex()
        if choice <= 0:
            return self.datasets
        return self.datasets[choice - 1:choice]

    def update_profiles(self):
        legend = self.p_prof.legend
        legend.clear()
        shown = self.profile_datasets()
        index, vertical = self.profile_index, self.profile_vertical
        missing = []
        for number, dataset in enumerate(self.datasets):
            curve = self.profile_curves[number]
            image = dataset.image
            size = 0 if image is None else image.shape[1 if vertical else 0]
            if dataset not in shown or index is None or image is None or \
                    index >= size:
                curve.setData([], [])
                dataset.panel.line.hide()
                if dataset in shown and image is not None and \
                        index is not None:
                    missing.append(f"Image {number + 1}")
                continue
            values = image[:, index] if vertical else image[index]
            curve.setData(np.arange(len(values)), values)
            legend.addItem(curve, f"Image {number + 1}")
            dataset.panel.line.setAngle(90 if vertical else 0)
            dataset.panel.line.setValue(index)
            dataset.panel.line.show()
        self.set_label(self.p_prof, "bottom",
                       "Y (pixel)" if vertical else "X (pixel)")
        title = "Click an image for a row; double-click for a column" \
            if index is None else \
            f"{'Column' if vertical else 'Row'} {index}"
        if missing:
            title += f" | out of range: {', '.join(missing)}"
        self.set_title(self.p_prof, title)
        self.sync_profile_range()

    def sync_profile_range(self):
        """Profile range: the zoom of the clicked image (or the first one
        shown) along the profile."""
        if self.profile_index is None:
            return
        shown = [d for d in self.profile_datasets() if d.image is not None]
        if not shown:
            return
        dataset = self.profile_source if self.profile_source in shown \
            else shown[0]
        low, high = dataset.panel.plot.vb.viewRange()[
            int(self.profile_vertical)]
        size = dataset.image.shape[0 if self.profile_vertical else 1]
        low, high = max(low, 0.0), min(high, size - 1.0)
        if high > low:
            self.p_prof.setXRange(low, high, padding=0)

    def loaded_datasets(self):
        return [d.stack for d in self.datasets]
