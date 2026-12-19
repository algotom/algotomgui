"""
Interactions of the Data reduction tab.
"""

import json
import os
import sys
import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QComboBox, QFileDialog, QMessageBox,
                               QPushButton, QTableWidgetItem)

import algotomgui.lib.rendering as ren
import algotomgui.lib.utilities as util
import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.job_core as jcore
from algotomgui.lib.base_logic import BaseLogic
from algotomgui.lib.reduction_batch import ReductionBatchDialog
from algotomgui.lib.dataset_picker import (VOLUMES,
                                                 pick_datasets)
from algotomgui.lib.reduction_rendering import (
    DataReductionUI, NBIT_LABELS, MHD_NBIT_LABELS, RESLICE_LABELS,
    REDUCTION_SCRIPT, STAT_COLUMNS)

STATUS_COLORS = {"done": util.COLORS["green"], "running": util.COLORS["blue"],
                 "failed": util.COLORS["red"],
                 "cancelled": util.COLORS["red"]}


class Volume:
    """A dataset of the table: its path (an HDF file or a folder of tif
    files), HDF key and stack (read lazily)."""

    def __init__(self, path, key, keys, stack):
        self.path = path
        self.key = key
        self.keys = keys
        self.stack = stack
        self.name = ""
        self.status = ""

    @property
    def shape(self):
        return tuple(self.stack.shape)


def open_volume(path, key=None):
    """(path, key, keys, stack) of a 3D dataset: an HDF/nxs file, a folder
    of tif files or a tif file (its folder)."""
    path = os.path.abspath(path)
    lower = path.lower()
    if os.path.isdir(path):
        return path, "", [], util.TomoStack(path)
    if lower.endswith(util.HDF_EXT):
        keys = [k for k, _ in util.hdf_array_keys(path, 3, 3)]
        if not keys:
            raise ValueError("no 3D dataset")
        key = key if key in keys else util.guess_data_key(keys) or keys[0]
        return path, key, keys, util.TomoStack(path, key)
    if lower.endswith(util.TIF_EXT):
        folder = os.path.dirname(path)
        return folder, "", [], util.TomoStack(folder)
    raise ValueError("not an HDF/nxs file or a folder of tif files")


def open_output(path):
    """Stack of a data reduction output (folder of tif files, HDF or MHD
    file), or None if it doesn't exist (yet)."""
    if path.lower().endswith(".mhd"):
        return util.TomoStack(path) if os.path.isfile(path) else None
    if os.path.isdir(path):
        return util.TomoStack(path) if util.find_files(path, util.TIF_EXT) \
            else None
    if os.path.isfile(path):
        keys = [k for k, _ in util.hdf_array_keys(path, 3, 3)]
        return util.TomoStack(path, keys[0]) if keys else None
    return None


class DataReduction(BaseLogic, DataReductionUI):
    """Data reduction of several reconstructed volumes: cropping, rescaling
    (with a global min/max from their statistics), downsampling and
    reslicing, by a generated script run in a new run folder."""

    def __init__(self):
        super().__init__()
        self.datasets = []
        self.statistics = None
        self.process = None
        rutil.register_runner(self, "Data reduction tab")
        self.run_folder = None
        self.run_record = None
        self.stop_requested = None
        self.outputs = {}
        self.view_key = None
        self.last_refresh = 0.0
        # Set by the controller: add_job_func() adds a job of this tab to the
        # Workflow manager
        self.add_job_func = None
        self.process_timer = QTimer(self)
        self.process_timer.setInterval(util.WORKER_POLL_MS)
        self.process_timer.timeout.connect(self.poll_process)
        self.image_histogram.levelsChanged.connect(self.on_levels_changed)
        self.table.itemSelectionChanged.connect(
            lambda: self.show_slice(auto_range=True))
        self.slider_index.valueChanged.connect(lambda _v: self.show_slice())
        self.combo_view.currentIndexChanged.connect(
            lambda _i: self.show_slice(auto_range=True))
        for spins in self.crop_spins:
            for spin in spins:
                spin.valueChanged.connect(lambda _v: self.update_crop_rect())
                # Statistics depend on the cropping
                spin.valueChanged.connect(lambda _v: self.clear_statistics())

    # Datasets
    def browse_datasets(self):
        """Datasets selected in a folder tree (several, in any folders)."""
        paths, folder = pick_datasets(
            self, "Add datasets to reduce", self.last_folder("data"),
            VOLUMES, "HDF/nxs files (3D dataset) and folders of tif files "
            "(a tif file selects its folder).",
            getattr(self, "exec_picker", None))
        self.remember_folder("data", folder)
        if paths:
            self.add_paths(paths)

    def batch_add(self):
        """Datasets by scan number: the latest full reconstruction of each
        scan (Batch add window)."""
        if self.process is not None:
            QMessageBox.warning(self, "Datasets not added",
                                "Wait for the end of the run!")
            return
        dialog = ReductionBatchDialog(self, [d.path for d in self.datasets])
        run = getattr(self, "exec_batch", None) or (lambda d: d.exec())
        if run(dialog) == ReductionBatchDialog.Accepted and dialog.paths():
            self.add_paths(dialog.paths())

    def add_paths(self, paths, keys=None):
        """Add datasets (with their HDF keys, if given); errors are
        reported together."""
        if self.process is not None:
            QMessageBox.warning(self, "Datasets not added",
                                "Wait for the end of the run!")
            return
        keys = keys or [None] * len(paths)
        errors, added = [], 0
        for path, key in zip(paths, keys):
            # A reconstruction still being written: not opened (a reader's
            # lock can make its writer fail)
            if jcore.being_written(path):
                name = os.path.join(*os.path.normpath(path).split(
                    os.sep)[-3:])
                errors.append(f"{name}: still being written, skipped")
                continue
            try:
                path, key, all_keys, stack = open_volume(path, key)
            except Exception as error:
                errors.append(f"{os.path.basename(path)}: {error}")
                continue
            if any(d.path == path and d.key == key for d in self.datasets):
                stack.close()
                errors.append(f"{os.path.basename(path)}: already added")
                continue
            self.datasets.append(Volume(path, key, all_keys, stack))
            self.add_table_row(self.datasets[-1])
            added += 1
        if added:
            self.datasets_changed()
            if not self.table.selectedItems():
                self.table.selectRow(len(self.datasets) - added)
            self.set_status(f"{added} dataset(s) added "
                            f"({len(self.datasets)} in total).")
        if errors:
            QMessageBox.warning(self, "Datasets not added", "\n".join(errors))

    def add_table_row(self, dataset):
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col in (0, 1, 3, 4, 5):
            item = QTableWidgetItem("")
            if col in (0, 3, 5):
                item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, col, item)
        self.table.item(row, 1).setText(dataset.path)
        self.table.item(row, 1).setToolTip(dataset.path)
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
        self.table.setCellWidget(row, 6, button)
        self.update_row(dataset)

    def update_row(self, dataset):
        row = self.datasets.index(dataset)
        self.table.item(row, 0).setText(str(row + 1))
        self.table.item(row, 3).setText(" x ".join(map(str, dataset.shape)))
        self.table.item(row, 4).setText(dataset.name)
        self.table.item(row, 4).setToolTip(
            f"Output in the run folder: {dataset.name}"
            + (".hdf" if self.combo_format.currentText() == "hdf" else "/"))
        status = self.table.item(row, 5)
        status.setText(dataset.status)
        color = STATUS_COLORS.get(dataset.status)
        status.setData(Qt.ForegroundRole, QColor(color) if color else None)

    def datasets_changed(self):
        """Numbers and output names; the statistics are cleared."""
        names = core.reduction_names([d.path for d in self.datasets])
        for dataset, name in zip(self.datasets, names):
            dataset.name = name
            self.update_row(dataset)
        self.clear_statistics()
        self.show_slice(auto_range=True)

    @ren.safe_call
    def change_key(self, dataset, key):
        if not key or key == dataset.key:
            return
        _path, key, _keys, stack = open_volume(dataset.path, key)
        dataset.stack.close()
        dataset.stack, dataset.key = stack, key
        self.datasets_changed()

    @ren.safe_call
    def remove_dataset(self, dataset):
        if self.process is not None:
            raise ValueError("Wait for the end of the run!")
        number = self.datasets.index(dataset)
        dataset.stack.close()
        self.datasets.pop(number)
        self.table.removeRow(number)
        self.datasets_changed()

    @ren.safe_call
    def clear_datasets(self):
        if self.process is not None:
            raise ValueError("Wait for the end of the run!")
        for dataset in self.datasets:
            dataset.stack.close()
        self.datasets = []
        self.table.setRowCount(0)
        self.close_outputs()
        self.datasets_changed()
        self.set_status("Datasets cleared.")

    def selected_dataset(self):
        rows = {index.row() for index in self.table.selectedIndexes()}
        if len(rows) != 1:
            return None
        row = rows.pop()
        return self.datasets[row] if row < len(self.datasets) else None

    # View
    def output_path_of(self, dataset):
        """Output of a dataset in the last run, if done."""
        for result in (self.run_record or {}).get("results", []):
            if result.get("path") == dataset.path and \
                    result.get("key", "") == dataset.key and \
                    result.get("status") == "done":
                return result["output"]
        return None

    def shown_stack(self, dataset):
        if self.combo_view.currentText() == "Input":
            return dataset.stack, "input"
        path = self.output_path_of(dataset)
        if path is None:
            return None, "output"
        if path not in self.outputs:
            stack = open_output(path)
            if stack is None:
                return None, "output"
            self.outputs[path] = stack
        return self.outputs[path], "output"

    def close_outputs(self):
        for stack in self.outputs.values():
            stack.close()
        self.outputs = {}

    def clear_image(self, title=""):
        item = self.p_img.image_item
        item.clear()
        item.raw_data = None
        self.image_histogram.clear()
        self.profile_tool.update()
        self.crop_rect.hide()
        self.set_title(self.p_img, title)

    def show_slice(self, auto_range=False):
        dataset = self.selected_dataset()
        if dataset is None:
            self.view_key = None
            self.slider_index.set_range(0)
            self.clear_image("Select a dataset to view it." if self.datasets
                             else "")
            return
        stack, view = self.shown_stack(dataset)
        if stack is None:
            self.view_key = None
            self.slider_index.set_range(0)
            self.clear_image(f"{dataset.name} | no output yet (shown when "
                             f"the dataset is done)")
            return
        # The stack object itself (an id() could be reused by a new stack)
        if self.view_key is None or self.view_key[0] is not stack or \
                self.view_key[1] != view:
            self.view_key = (stack, view)
            index = self.slider_index.value()
            self.slider_index.set_range(len(stack) - 1)
            self.slider_index.set_value(min(index, len(stack) - 1),
                                        notify=False)
            auto_range = True
        index = self.slider_index.value()
        try:
            image = stack.image(index)
        except Exception as error:
            self.set_status(f"Can't read slice {index}: {error}")
            return
        item = self.p_img.image_item
        old = getattr(item, "raw_data", None)
        item.contrast_levels = self.image_histogram.user_levels(view)
        self.show_image(self.p_img, image, auto_range=auto_range or
                        np.shape(old) != image.shape)
        self.image_histogram.show(view, self.image_histogram.scaled(image))
        self.profile_tool.update()
        shape = " x ".join(map(str, stack.shape))
        self.set_title(self.p_img, f"{dataset.name} | {view} | slice "
                       f"{index} | {shape}")
        self.update_crop_rect()

    def crop_values(self):
        return [(start.value(), end.value()) for start, end in
                self.crop_spins]

    def update_crop_rect(self):
        """Outline of the part kept by the cropping on the input view:
        dashed, or red if the shown slice is removed."""
        dataset = self.selected_dataset()
        image = getattr(self.p_img.image_item, "raw_data", None)
        if dataset is None or image is None or \
                self.combo_view.currentText() != "Input" or \
                not any(v for pair in self.crop_values() for v in pair):
            self.crop_rect.hide()
            return
        (s0, e0), (s1, e1), (s2, e2) = self.crop_values()
        depth = len(dataset.stack)
        height, width = image.shape
        index = self.slider_index.value()
        removed = index < s0 or index >= depth - e0
        color = util.COLORS["red"] if removed else util.COLORS["lime"]
        self.crop_rect.setPen(pg.mkPen(color, width=2, style=Qt.DashLine,
                                       cosmetic=True))
        self.crop_rect.setRect(s2 - 0.5, s1 - 0.5, max(width - s2 - e2, 0),
                               max(height - s1 - e1, 0))
        self.crop_rect.show()

    def on_levels_changed(self, levels):
        item = self.p_img.image_item
        item.contrast_levels = levels
        if getattr(item, "raw_data", None) is not None:
            self.render_image(item)
            if levels is None:
                self.image_histogram.show(
                    self.view_key[1] if self.view_key else "input",
                    self.image_histogram.scaled(item.raw_data))

    def reset_histogram(self):
        self.image_histogram.reset()

    def apply_display_settings(self, auto_range=False):
        super().apply_display_settings(auto_range)
        if getattr(self.p_img.image_item, "raw_data", None) is not None:
            self.show_slice(auto_range)

    def loaded_datasets(self):
        return [d.stack for d in self.datasets] + list(self.outputs.values())

    # Statistics
    def statistics_params(self):
        low = util.to_number(self.edit_low.text(), "Low %")
        high = util.to_number(self.edit_high.text(), "High %")
        if not 0.0 <= low < high <= 100.0:
            raise ValueError("Percentiles must satisfy 0 <= Low < High <= "
                             "100!")
        return {"percentile": [low, high], "skip": self.spin_skip.value(),
                "denoise": self.check_denoise.isChecked()}

    def cropping_params(self):
        return {f"axis{axis}": list(pair)
                for axis, pair in enumerate(self.crop_values())}

    @ren.safe_call
    def get_statistics(self):
        if self.is_busy():
            raise ValueError("A calculation is running!")
        if not self.datasets:
            raise ValueError("Please add datasets!")
        options = self.statistics_params()
        cropping = self.cropping_params()
        crop = core.reduction_crop({"cropping": cropping})
        items = [(d.name, d.path, d.key) for d in self.datasets]

        def task(cancel_event):
            rows = []
            for number, (name, path, key) in enumerate(items):
                if cancel_event.is_set():
                    raise InterruptedError("Cancelled!")
                self.set_progress(f"Dataset {number + 1}/{len(items)}: "
                                  f"{name}...")
                try:
                    stats = core.dataset_statistics(
                        path, key, options["percentile"], options["skip"],
                        options["denoise"], crop)
                except Exception as error:
                    raise ValueError(f"{name}: {error}")
                rows.append((name, stats))
            return rows

        def on_done(rows):
            if self.cropping_params() != cropping:
                self.set_status("The cropping changed during the "
                                "statistics: get them again.")
                return
            self.statistics = {"rows": rows, "options": options,
                               "global": core.global_statistics(
                                   [s for _, s in rows])}
            self.fill_statistics()
            low, high = options["percentile"]
            self.set_status(f"Statistics of {len(rows)} dataset(s) "
                            f"(percentiles {low:g}-{high:g}, every "
                            f"{options['skip']} slice(s)).")

        self.run_worker(task, on_done, "Statistics",
                        "Reading the datasets...")

    def fill_statistics(self):
        table = self.stats_table
        table.setRowCount(0)
        if self.statistics is None:
            return
        low, high = self.statistics["options"]["percentile"]
        labels = list(STAT_COLUMNS)
        labels[3], labels[4] = f"{low:g} %", f"{high:g} %"
        table.setHorizontalHeaderLabels(labels)
        names = ("min", "max", "low", "high", "mean", "median", "variance")
        rows = self.statistics["rows"] + [("Global",
                                           self.statistics["global"])]
        for row, (name, stats) in enumerate(rows):
            table.insertRow(row)
            item = QTableWidgetItem(name)
            item.setToolTip(name)
            table.setItem(row, 0, item)
            for col, key in enumerate(names, 1):
                item = QTableWidgetItem(f"{stats[key]:.6g}")
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(row, col, item)
        font = QFont(table.font())
        font.setBold(True)
        for col in range(table.columnCount()):
            table.item(len(rows) - 1, col).setFont(font)
        table.scrollToBottom()
        self.btn_use_stats.setEnabled(True)

    def clear_statistics(self):
        self.statistics = None
        self.stats_table.setRowCount(0)
        self.btn_use_stats.setEnabled(False)

    @ren.safe_call
    def use_statistics(self):
        if self.statistics is None:
            raise ValueError("Get the statistics first!")
        stats = self.statistics["global"]
        self.set_minmax(stats["low"], stats["high"])
        if self.combo_nbit.currentIndex() == 2:
            self.combo_nbit.setCurrentIndex(0)
        self.check_global.setChecked(True)
        self.set_status(f"Global min/max set to {stats['low']:.6g} / "
                        f"{stats['high']:.6g}.")

    def set_minmax(self, low, high):
        for edit, value in ((self.edit_min, low), (self.edit_max, high)):
            edit.setText(f"{float(value):.6g}")
            # The start of long numbers
            edit.setCursorPosition(0)

    # Parameters
    def collect_params(self, require_datasets=True):
        """Parameters of the data reduction: content of the JSON file of the
        generated script (without datasets: a template of the Workflow
        manager)."""
        if require_datasets and not self.datasets:
            raise ValueError("Please add datasets!")
        nbit = list(NBIT_LABELS)[self.combo_nbit.currentIndex()]
        mhd = self.combo_format.currentText() == "mhd"
        # MHD: always rescaled (its Scale), with the global min/max if set
        use_global = (nbit != 32 or mhd) and self.check_global.isChecked()
        minmax = [util.to_number(self.edit_min.text(), "Min"),
                  util.to_number(self.edit_max.text(), "Max")] \
            if use_global else None
        folder = rutil.output_base()
        params = {
            "workflow": "data_reduction",
            "datasets": [{"path": d.path, "key": d.key, "name": d.name}
                         for d in self.datasets],
            "cropping": self.cropping_params(),
            "statistics": self.statistics_params(),
            "rescaling": {"nbit": nbit, "global": use_global,
                          "minmax": minmax},
            "downsampling": {"factor": self.spin_factor.value()},
            "reslicing": {
                "axis": self.combo_reslice.currentIndex(),
                "rotate": util.to_number(self.edit_rotate.text(), "Rotate"),
                "ncore": self.spin_ncore.value() or None},
            "output": {"base_folder": os.path.abspath(folder),
                       "format": self.combo_format.currentText(),
                       "run_folder": ""},
        }
        if params["output"]["format"] == "mhd":
            params["output"]["mhd"] = {
                "nbit": list(MHD_NBIT_LABELS)[
                    self.combo_mhd_nbit.currentIndex()],
                "spacing": [util.to_number(edit.text(), f"Spacing {axis}")
                            for edit, axis in zip(self.edit_spacing, "xyz")],
                "block_size": self.spin_block.value(),
                "skip": self.spin_mhd_skip.value()}
        core.reduction_options(params)
        return params

    def apply_params(self, params):
        """Set the widgets (and datasets) from the parameters of a run."""
        if params.get("workflow") != "data_reduction" or \
                "datasets" not in params:
            raise ValueError("Not a configuration of the data reduction!")
        self.clear_datasets()
        datasets = params["datasets"]
        self.add_paths([d["path"] for d in datasets],
                       [d.get("key") or None for d in datasets])
        crop = params.get("cropping", {})
        for axis, spins in enumerate(self.crop_spins):
            for spin, value in zip(spins, crop.get(f"axis{axis}", (0, 0))):
                spin.setValue(int(value))
        stats = params.get("statistics", {})
        low, high = stats.get("percentile", (0.0, 100.0))
        self.edit_low.setText(f"{float(low):g}")
        self.edit_high.setText(f"{float(high):g}")
        self.spin_skip.setValue(int(stats.get("skip", 20)))
        self.check_denoise.setChecked(bool(stats.get("denoise", False)))
        rescaling = params.get("rescaling", {})
        nbit = int(rescaling.get("nbit", 8))
        self.combo_nbit.setCurrentIndex(list(NBIT_LABELS).index(nbit)
                                        if nbit in NBIT_LABELS else 0)
        minmax = rescaling.get("minmax")
        self.check_global.setChecked(bool(minmax))
        if minmax:
            self.set_minmax(*minmax)
        self.spin_factor.setValue(int(params.get("downsampling", {}).get(
            "factor", 1)))
        reslicing = params.get("reslicing", {})
        axis = int(reslicing.get("axis", 0))
        self.combo_reslice.setCurrentIndex(axis if axis in RESLICE_LABELS
                                           else 0)
        self.edit_rotate.setText(f"{float(reslicing.get('rotate', 0.0)):g}")
        self.spin_ncore.setValue(int(reslicing.get("ncore") or 0))
        output = params.get("output", {})
        if output.get("format") in core.REDUCTION_FORMATS:
            self.combo_format.setCurrentText(output["format"])
        mhd = dict(core.MHD_DEFAULTS, **(output.get("mhd") or {}))
        self.combo_mhd_nbit.setCurrentText(
            MHD_NBIT_LABELS.get(int(mhd["nbit"]), "16-bit"))
        for edit, value in zip(self.edit_spacing, mhd["spacing"]):
            edit.setText(str(float(value)))
        self.spin_block.setValue(int(mhd["block_size"]))
        self.spin_mhd_skip.setValue(int(mhd["skip"]))

    @ren.safe_call
    def load_config(self):
        if self.is_busy():
            raise ValueError("A calculation is running!")
        path, _ = QFileDialog.getOpenFileName(
            self, "Load a data reduction configuration",
            self.last_folder("config", "output"),
            "Parameters (*.json);;All files (*.*)")
        if not path:
            return
        self.remember_folder("config", path)
        with open(path, "r") as file:
            try:
                params = json.load(file)
            except ValueError as error:
                raise ValueError(f"Not a JSON file: {error}")
        self.apply_params(params)
        self.set_status(f"Configuration loaded from {path}.")

    @staticmethod
    def python_path():
        return rutil.local_python()

    def job_params(self):
        return self.collect_params()

    @ren.safe_call
    def save_config(self):
        return self.save_config_and_script(self.job_params())

    @ren.safe_call
    def add_to_job_list(self):
        """A draft job of these parameters in the Workflow manager (an empty
        output base: the Workflow manager's)."""
        if self.add_job_func is None:
            raise ValueError("No Workflow manager!")
        self.add_job_func()

    # Runs
    def is_busy(self):
        return self.worker is not None or self.process is not None

    def process_running(self):
        return self.process is not None and self.process.is_running()

    def local_run_active(self):
        return self.process is not None

    def local_run_folders(self):
        return [self.run_folder] if self.process is not None and \
            self.run_folder else []

    @ren.safe_call
    def run_reduction(self):
        if self.is_busy():
            raise ValueError("A calculation is running!")
        rutil.check_local_run(self)
        params = self.collect_params()
        python = self.python_path()
        output = params["output"]
        os.makedirs(output["base_folder"], exist_ok=True)
        run_folder = core.new_run_folder(output["base_folder"], "",
                                         core.REDUCTION_PREFIX)
        output["run_folder"] = run_folder
        script = os.path.join(run_folder, REDUCTION_SCRIPT)
        rutil.save_script(script, params, core.RECON_PARAMS_JSON)
        self.text_log.clear()
        self.text_log.appendPlainText(f"$ {python} -u {script}")
        self.process = rutil.ScriptProcess(
            python, script, os.path.join(run_folder, rutil.RUN_LOG))
        self.run_folder = run_folder
        self.run_params = params
        self.run_record = None
        self.stop_requested = None
        self.close_outputs()
        self.view_key = None
        for dataset in self.datasets:
            dataset.status = "pending"
            self.update_row(dataset)
        self.last_refresh = 0.0
        self.lbl_output.setText(f"Running: {run_folder}")
        self.set_running(True)
        self.process_timer.start()
        self.show_slice()
        self.set_status(f"Running the script in {run_folder}")

    def set_running(self, running):
        self.btn_run.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        for widget in (self.btn_statistics, self.btn_load_config,
                       self.btn_add, self.btn_batch_add, self.btn_clear):
            widget.setEnabled(not running)
        for row in range(self.table.rowCount()):
            for col in (2, 6):
                widget = self.table.cellWidget(row, col)
                widget.setEnabled(not running and (
                    col == 6 or widget.count() > 0))

    def stop_run(self):
        """Ask the script to stop (it deletes its temporary files)."""
        if self.process_running() and self.stop_requested is None:
            self.stop_requested = time.monotonic()
            self.btn_stop.setEnabled(False)
            self.set_status("Stopping the script...")
            self.process.request_stop()

    def stop_processes(self):
        """Stop a running script (on closing the application)."""
        self.process_timer.stop()
        if self.process_running():
            self.process.stop()

    def poll_process(self):
        if self.process is None:
            return
        lines = self.process.new_lines()
        for line in lines:
            self.text_log.appendPlainText(line)
        if lines:
            self.set_status(lines[-1])
        if self.process.is_running():
            if self.stop_requested is not None:
                if time.monotonic() - self.stop_requested > \
                        rutil.STOP_TIMEOUT:
                    self.process.kill()
                    self.set_status("The script did not stop in time: "
                                    "killed.")
                return
            if time.monotonic() - self.last_refresh >= 0.5:
                self.last_refresh = time.monotonic()
                self.refresh_statuses()
            return
        self.process_timer.stop()
        for line in self.process.new_lines():
            self.text_log.appendPlainText(line)
        code = self.process.returncode
        stopped = self.stop_requested is not None
        self.process = None
        self.stop_requested = None
        self.set_running(False)
        self.cleanup_run()
        if self.closing:
            return
        self.refresh_statuses(final=True)
        if code == 0:
            return
        if stopped:
            self.set_status(f"Stopped by the user (exit code {code}).")
            return
        text = (f"The script stopped (exit code {code}). See the log "
                f"(run.log in {self.run_folder}).")
        self.set_status(text)
        if "Ended (cancelled)" not in self.text_log.toPlainText():
            QMessageBox.critical(self, "Error", text)

    def cleanup_run(self):
        """Temporary folders of a script that was killed (the script
        deletes them itself otherwise)."""
        if self.run_folder is None:
            return
        names = [d["name"] for d in self.run_params["datasets"]]
        for folder in core.cleanup_reduction(
                self.run_folder, names, self.run_params["output"]["format"]):
            self.text_log.appendPlainText(f"Temporary files deleted: "
                                          f"{folder}")

    def refresh_statuses(self, final=False):
        """Status of the datasets from the run record (parameters.json)."""
        try:
            with open(os.path.join(self.run_folder,
                                   core.RECON_PARAMS_JSON)) as file:
                record = json.load(file)
        except (OSError, ValueError):
            return
        if "results" not in record:
            return
        self.run_record = record
        results = {(r["path"], r.get("key", "")): r["status"]
                   for r in record["results"]}
        changed = False
        for dataset in self.datasets:
            status = results.get((dataset.path, dataset.key), "")
            if final and status in ("pending", "running"):
                status = "cancelled"
            if status != dataset.status:
                dataset.status = status
                self.update_row(dataset)
                changed = True
        done = sum(1 for s in results.values() if s == "done")
        if final:
            status = record.get("status", "-")
            if status == "running":
                status = "killed"
            self.lbl_output.setText(
                f"Output: {self.run_folder} | {status} "
                f"| {done}/{len(results)} dataset(s) done")
        else:
            self.lbl_output.setText(f"Running: {self.run_folder} | {done}/"
                                    f"{len(results)} dataset(s) done")
        if changed and self.combo_view.currentText() == "Output":
            self.show_slice()
