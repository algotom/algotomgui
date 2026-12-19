"""
Interactions of the reconstruction tabs (slice reconstruction): the
parameters of the GUI are turned into a Python script, saved with a JSON
file of the parameters and run as a separate process.
"""

import os
import sys
import json
import time
import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

import algotomgui.lib.rendering as ren
import algotomgui.lib.utilities as util
import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
from algotomgui.lib.base_logic import BaseLogic
from algotomgui.lib.recon_rendering import FewSlicesReconUI


class ReconInputs:
    """Inputs of the reconstruction tabs (tomography data, metadata, flat
    and dark fields): browsing, related files, HDF keys, checks."""

    LABELS = {"data": "Tomography data", "flat": "Flat field",
              "dark": "Dark field", "metadata": "Angles"}
    PARTNERS = {"flat": "dark", "dark": "flat"}


    # Inputs
    def browse_input(self, kind, folder):
        start = self.last_folder("data")
        if folder:
            path = QFileDialog.getExistingDirectory(
                self, f"Select a folder of tif files ({self.LABELS[kind]})",
                start)
        else:
            file_filter = util.METADATA_FILE_FILTER if kind == "metadata" \
                else util.TOMO_FILE_FILTER
            path, _ = QFileDialog.getOpenFileName(
                self, f"Select a file ({self.LABELS[kind]})", start,
                file_filter)
        if path:
            self.remember_folder("data", path)
            self.set_input(kind, path)

    def set_path(self, kind, path, hdf_key=""):
        # Another file: its Start/Stop back to 0/Last (the image key, a
        # configuration, set them after)
        if path != self.edited_paths.get(kind):
            self.set_index_range(kind, {})
        self.path_edits[kind].setText(path)
        self.edited_paths[kind] = path
        self.update_keys(kind, hdf_key)

    @ren.safe_call
    def set_input(self, kind, path, hdf_key=""):
        """Set an input and fill the related ones: tomography data from a
        metadata file (external link), the dark (flat) field next to a
        selected flat (dark) field, and the references next to new data.
        New data or angles: the Start/Stop of both back to 0/Last."""
        if kind in ("data", "metadata"):
            for other in ("data", "metadata"):
                self.set_index_range(other, {})
        if kind == "data":
            if os.path.isfile(path) and path.lower().endswith(util.TIF_EXT):
                path = os.path.dirname(path)
            elif not (os.path.isdir(path) or
                      path.lower().endswith(util.HDF_EXT)):
                raise ValueError("The tomography data must be an HDF/nxs "
                                 "file or a folder of tif files!")
            linked, _key = rutil.find_linked_data(path)
            if linked and os.path.abspath(linked) != os.path.abspath(path):
                # A scan's metadata file: its links give the data, angles,
                # flat and dark fields
                self.set_input("metadata", path)
                return
        self.set_path(kind, path, hdf_key)
        notes = []
        # Datasets (or links) at the read rule's paths of an HDF file fill
        # the other inputs: angles, flat and dark of a data file; flat and
        # dark of a flat (dark) file
        refs = rutil.find_linked_references(path) \
            if kind in ("data", "flat", "dark") else {}
        if kind == "data" and rutil.has_rule_angles(path):
            angles = util.read_rule()["angles"]
            self.set_path("metadata", path, angles)
            notes.append(f"angles: {angles}")
        for ref, (ref_path, ref_key) in refs.items():
            self.set_path(ref, ref_path, ref_key)
            notes.append(f"{self.LABELS[ref].lower()}: {ref_path}::{ref_key}")
        if kind == "metadata":
            # Flat and dark fields linked by the metadata (else left as
            # they are), set before the data (which fills only empty ones)
            for ref, (ref_path, ref_key) in \
                    rutil.find_linked_references(path).items():
                self.set_path(ref, ref_path, ref_key)
                notes.append(f"{self.LABELS[ref].lower()}: "
                             f"{ref_path}::{ref_key}")
            data_path, data_key = rutil.find_linked_data(path)
            if data_path:
                self.set_input("data", data_path, data_key)
                notes.append(f"tomography data: {data_path}::{data_key}")
            angle_key = self.key_combos["metadata"].currentText()
            if angle_key:
                notes.append(f"angles: {angle_key}")
        elif kind in self.PARTNERS and self.PARTNERS[kind] not in refs:
            other = self.PARTNERS[kind]
            found = rutil.find_partner_reference(path, other)
            current = self.path_edits[other].text().strip()
            if found and (not current or os.path.dirname(current)
                          != os.path.dirname(found)):
                self.set_path(other, found)
                notes.append(f"{self.LABELS[other].lower()}: {found}")
        elif kind == "data" and rutil.find_image_key(
                path, self.path_edits["metadata"].text().strip()):
            notes += self.fill_from_image_key(path)
            self.update_data_info()
        elif kind == "data":
            for ref in ("flat", "dark"):
                if ref in refs or self.path_edits[ref].text().strip():
                    continue
                found = util.find_reference_path(path, ref)
                if found:
                    self.set_path(ref, found)
                    notes.append(f"{self.LABELS[ref].lower()}: {found}")
            self.update_data_info()
        text = f"{self.LABELS[kind]} set to {path}."
        if notes:
            text += " Found " + "; ".join(notes) + "."
        self.set_status(text)

    def fill_from_image_key(self, path):
        """Image key layout: the index ranges of the projections, and the
        flat and dark inputs (the data file and key, with the ranges of
        their images). Returns notes."""
        found = rutil.find_image_key(
            path, self.path_edits["metadata"].text().strip())
        try:
            ranges = rutil.image_key_ranges(found)
        except Exception as error:
            return [f"image key not read: {error}"]
        key = self.key_of("data")
        notes = []
        # The previous dataset's flat and dark fields replaced: images of
        # this data (or, not contiguous, left to the image key: cleared)
        for kind in ("flat", "dark"):
            if kind in ranges:
                self.set_path(kind, path, key)
                self.set_index_range(kind, dict(zip(("start", "stop"),
                                                    ranges[kind])))
                notes.append(f"{self.LABELS[kind].lower()}: images "
                             f"{ranges[kind][0]}:{ranges[kind][1]}")
            else:
                self.path_edits[kind].clear()
                self.key_combos[kind].clear()
                self.edited_paths[kind] = ""
                self.set_index_range(kind, {})
                notes.append(f"{self.LABELS[kind].lower()}: the image key's "
                             f"images")
        if "data" in ranges:
            self.set_index_range("data", dict(zip(("start", "stop"),
                                                  ranges["data"])))
            notes.append(f"projections: images {ranges['data'][0]}:"
                         f"{ranges['data'][1]} (image key)")
            # Angles: the same range as the projections (one per image)
            meta = self.path_edits["metadata"].text().strip()
            angle_key = self.key_of("metadata")
            if meta and angle_key:
                angles = rutil.angle_range(
                    ranges, rutil.dataset_length(path, key),
                    rutil.dataset_length(meta, angle_key))
                self.set_index_range("metadata", dict(zip(("start", "stop"),
                                                          angles)))
                notes.append(f"angles: {angles[0]}:{angles[1]}")
        return notes

    def projection_count(self):
        """Number of projections used: those of the data range (the image
        key's projections only, if any), or None without data."""
        shape = self.data_shape
        if shape is None:
            return None
        rng = self.index_range("data")
        stop = shape[0] if rng["stop"] < 0 else min(rng["stop"], shape[0])
        start = min(max(rng["start"], 0), stop)
        keys = getattr(self, "image_keys", None)
        if keys is not None and len(keys) == shape[0]:
            return int((keys[start:stop] == 0).sum())
        return stop - start

    def on_path_edited(self, kind):
        path = self.path_edits[kind].text().strip()
        if path == self.edited_paths[kind]:
            return
        if rutil.parse_scan_number(path) is not None:
            self.set_scan_number(kind, path)
            return
        if not path:
            self.edited_paths[kind] = ""
            self.key_combos[kind].clear()
            if kind == "data":
                self.update_data_info()
            return
        self.set_input(kind, path)

    @ren.safe_call
    def set_scan_number(self, kind, text):
        """A scan number typed in a path: the HDF/nxs file of its folder (see
        Set rule) set as the input, which fills the related inputs (data:
        angles, flat and dark; flat or dark: both)."""
        number = rutil.parse_scan_number(text)
        try:
            path = rutil.find_scan_file(
                number, util.APP_BASE_FOLDER,
                util.scan_folder_list(util.read_rule()["scan_folders"]))
            if kind == "data" and not rutil.find_linked_data(path)[0] and \
                    not util.guess_data_key([k for k, _ in
                                             util.hdf_array_keys(path, 3, 3)]):
                raise ValueError(
                    f"Scan {number} has no tomography data "
                    f"({util.read_rule()['data']}) in {path}: a dark-flat "
                    f"scan? Type its number in Flat or Dark.")
        except ValueError:
            # Back to the previous path
            self.path_edits[kind].setText(self.edited_paths.get(kind, ""))
            raise
        self.set_input(kind, path)

    def update_keys(self, kind, hdf_key=""):
        """Fill an input's key list from its file and pre-select the most
        likely key (blank if none fits)."""
        path = self.path_edits[kind].text().strip()
        combo = self.key_combos[kind]
        combo.clear()
        lower = path.lower()
        readable = os.path.isfile(path) and (
            lower.endswith(util.HDF_EXT) or
            (kind == "metadata" and lower.endswith(".json")))
        combo.setEnabled(readable)
        if not readable:
            return
        if kind == "metadata":
            items = list(util.list_metadata_arrays(path).items())
            keys = [k for k, _ in items]
            guess = rutil.guess_angle_key(keys)
        else:
            ndims = (3, 3) if kind == "data" else (2, 3)
            items = util.hdf_array_keys(path, *ndims)
            keys = [k for k, _ in items]
            if kind == "data":
                guess = util.guess_data_key(keys)
            else:
                names = util.FLAT_KEY_NAMES if kind == "flat" \
                    else util.DARK_KEY_NAMES
                rule = util.read_rule()[kind]
                guess = rule if rule in keys else \
                    util.guess_key(keys, names) or util.guess_data_key(keys)
        for key, shape in items:
            combo.addItem(key)
            combo.setItemData(combo.count() - 1, f"Shape: {shape}",
                              Qt.ToolTipRole)
        combo.setCurrentText(hdf_key or guess)
        combo.lineEdit().setCursorPosition(0)

    def update_data_info(self):
        """Shape of the tomography data (header only), which limits the
        slice range and cropping."""
        self.data_shape = None
        path = self.path_edits["data"].text().strip()
        key = self.key_of("data")
        # Image key (read rule): which images are projections
        self.image_keys = rutil.image_key_values(rutil.find_image_key(
            path, self.path_edits["metadata"].text().strip())) \
            if path else None
        try:
            if os.path.isdir(path) or (os.path.isfile(path) and key):
                stack = util.TomoStack(path, key)
                self.data_shape = stack.shape
                stack.close()
        except Exception as error:
            self.set_status(f"Can't read the data: {error}")
        self.set_data_shape(self.data_shape)

    def set_data_shape(self, shape):
        self.data_shape = shape
        if shape is not None:
            for spin in (self.spin_crop_left, self.spin_crop_right):
                spin.setMaximum(shape[2] - 2)
        self.on_data_shape(shape)

    def on_data_shape(self, shape):
        """Limits of the tab's widgets from the data shape (None: no
        data)."""

    def input_state(self):
        """Inputs (paths and keys, as typed) and scan type, to copy to
        another tab."""
        keys = {}
        for kind, combo in self.key_combos.items():
            keys[kind] = {"enabled": combo.isEnabled(), "items": [
                (combo.itemText(i), combo.itemData(i, Qt.ToolTipRole))
                for i in range(combo.count())]}
        return {"scan_type": self.scan_type(),
                "inputs": {kind: (self.path_edits[kind].text().strip(),
                                  self.key_combos[kind].currentText().strip())
                           for kind in self.path_edits},
                "ranges": {kind: self.index_range(kind)
                           for kind in self.path_edits},
                # Copied as they are: the files are not read again
                "keys": keys, "data_shape": self.data_shape}

    def index_range(self, kind):
        start, stop = self.range_spins[kind]
        return {"start": start.value(), "stop": stop.value()}

    def set_index_range(self, kind, entry):
        start, stop = self.range_spins[kind]
        start.setValue(int(entry.get("start", 0)))
        stop.setValue(int(entry.get("stop", -1)))

    def apply_input_state(self, state, scan_type=True):
        """Inputs (and scan type) of another tab (input_state), copied
        without reading the files again."""
        if scan_type:
            self.combo_scan.setCurrentText(
                self.SCAN_LABELS[state["scan_type"]])
        for kind, (path, key) in state["inputs"].items():
            self.path_edits[kind].setText(path)
            self.path_edits[kind].setCursorPosition(0)
            self.edited_paths[kind] = path
            combo = self.key_combos[kind]
            combo.clear()
            keys = state["keys"][kind]
            for text, tip in keys["items"]:
                combo.addItem(text)
                if tip:
                    combo.setItemData(combo.count() - 1, tip,
                                      Qt.ToolTipRole)
            combo.setEnabled(keys["enabled"])
            combo.setCurrentText(key)
            combo.lineEdit().setCursorPosition(0)
        for kind, entry in state["ranges"].items():
            self.set_index_range(kind, entry)
        shape = state["data_shape"]
        self.set_data_shape(tuple(shape) if shape else None)

    def scan_type(self):
        return next(k for k, v in self.SCAN_LABELS.items()
                    if v == self.combo_scan.currentText())

    def ffc_params(self):
        ffc = {"enable": self.check_ffc.isChecked(),
               "averaging": self.combo_ref_avg.currentText(),
               "ratio": self.number(self.edit_ratio, "Flat-field ratio"),
               "use_dark": self.check_use_dark.isChecked()}
        if ffc["ratio"] <= 0:
            raise ValueError("The flat-field ratio must be positive!")
        return ffc

    def distortion_params(self):
        text = self.edit_dist_coefs.text().replace(",", " ").split()
        try:
            coefficients = [float(v) for v in text]
        except ValueError:
            raise ValueError("Distortion correction: the coefficients must "
                             "be numbers!")
        return core.distortion_params({
            "enable": self.check_distortion.isChecked(),
            "xcenter": self.number(self.edit_dist_xcenter,
                                   "Distortion X center"),
            "ycenter": self.number(self.edit_dist_ycenter,
                                   "Distortion Y center"),
            "coefficients": coefficients})

    def apply_distortion_params(self, values):
        dist = core.distortion_params(values)
        self.edit_dist_xcenter.setText(f'{dist["xcenter"]:.10g}')
        self.edit_dist_ycenter.setText(f'{dist["ycenter"]:.10g}')
        self.edit_dist_coefs.setText(" ".join(
            f"{v:.10g}" for v in dist["coefficients"]))
        self.edit_dist_coefs.setCursorPosition(0)
        self.check_distortion.setChecked(dist["enable"])

    def apply_scan_type(self, scan_type):
        self.combo_scan.setCurrentText(
            self.SCAN_LABELS.get(scan_type, self.SCAN_LABELS["standard"]))

    def apply_preprocessing_params(self, params, rings=True):
        """Steps shared by the reconstruction and center finding tabs:
        flat-field and distortion correction, cropping (left, right),
        downsampling and (rings) ring removal."""

        def get(section, key, default):
            return params.get(section, {}).get(key, default)

        self.check_ffc.setChecked(bool(get("flat_field", "enable", True)))
        self.check_use_dark.setChecked(bool(get("flat_field", "use_dark",
                                                True)))
        self.edit_ratio.setText(f'{get("flat_field", "ratio", 1.0):g}')
        self.apply_distortion_params(params.get("distortion"))
        self.combo_ref_avg.setCurrentText(get("flat_field", "averaging",
                                              "mean"))
        self.spin_crop_left.setValue(int(get("cropping", "left", 0)))
        self.spin_crop_right.setValue(int(get("cropping", "right", 0)))
        self.spin_binning.setValue(int(get("downsampling", "binning", 1)))
        if hasattr(self, "spin_angle_skip"):
            self.spin_angle_skip.setValue(int(get("downsampling",
                                                  "angle_skip", 1)))
            self.combo_angle_method.setCurrentText(
                get("downsampling", "angle_method", "skip"))
        if not rings:
            return
        self.ring_list.list.clear()
        for step in params.get("ring_removal", []):
            self.ring_list.add_method(step["method"], step)
        if self.ring_list.list.count():
            self.ring_list.list.setCurrentRow(0)

    @ren.safe_call
    def load_distortion(self):
        """Fill the distortion fields from a coefficient file (algotom
        load_distortion_coefficient)."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Load distortion coefficients", self.last_folder("data"),
            "Text files (*.txt);;All files (*.*)")
        if not path:
            return
        self.load_distortion_file(path)

    def load_distortion_file(self, path):
        try:
            xcenter, ycenter, coefficients = \
                core.losa.load_distortion_coefficient(path)
        except Exception as error:
            raise ValueError(f"Can't read the distortion coefficients of "
                             f"{path}: {error}")
        self.apply_distortion_params({
            "enable": True, "xcenter": xcenter, "ycenter": ycenter,
            "coefficients": coefficients})
        self.set_status(f"Distortion coefficients loaded from {path}.")

    def angles_menu(self, edit, pos):
        menu = edit.createStandardContextMenu()
        menu.addSeparator()
        action = menu.addAction("Add manually...")
        action.setToolTip("Angles computed by a Python script (e.g. "
                          "np.linspace), saved and used as the Angles "
                          "input.")
        action.triggered.connect(lambda _c=False: self.add_angles_manually())
        menu.exec(edit.mapToGlobal(pos))
        menu.deleteLater()

    @ren.safe_call
    def add_angles_manually(self):
        """Angles set by a script: a JSON file of them becomes the Angles
        input (Start/Stop reset)."""
        import algotomgui.lib.angles_script as angles_script
        if not self.path_edits["data"].text().strip() or \
                self.data_shape is None:
            raise ValueError("Please set the tomography data first: the "
                             "number of projections is read from it.")
        count = self.projection_count() or self.data_shape[0]
        total = 360.0 if self.scan_type() == "360" else 180.0
        code = getattr(self, "last_angles_code", None) or \
            angles_script.default_script(count, total)
        dialog = angles_script.AnglesDialog(
            self, code, (count, self.data_shape[0]), rutil.local_python())
        accepted = (getattr(self, "exec_angles", None) or
                    (lambda d: d.exec()))(dialog)
        if accepted != QDialog.Accepted or dialog.angles is None:
            return None
        self.last_angles_code = dialog.code
        data = self.path_edits["data"].text().strip()
        name = os.path.splitext(os.path.basename(data.rstrip(os.sep)))[0]
        path = angles_script.save_angles(
            dialog.angles, dialog.code, rutil.output_base(), name or "angles")
        self.set_path("metadata", path, angles_script.ANGLES_KEY)
        self.set_status(f"{len(dialog.angles)} angles "
                        f"({dialog.angles[0]:g} to {dialog.angles[-1]:g}) "
                        f"saved to {path} and set as the Angles input.")
        return path

    def reset_ranges(self):
        """Start/Stop of all the inputs back to 0/Last (e.g. a new read
        rule)."""
        for kind in self.path_edits:
            self.set_index_range(kind, {})

    @ren.safe_call
    def clear_inputs(self):
        """Clear: the inputs and their Start/Stop (0/Last), in all the
        processing tabs (which share the inputs of the Data browser)."""
        if self.is_busy():
            raise ValueError("A calculation is running!")
        if getattr(self, "clear_all_func", None):
            self.clear_all_func()
        else:
            self.clear_own_inputs()
        self.set_status("Inputs cleared (Start/Stop reset).")

    def clear_own_inputs(self):
        for kind in self.path_edits:
            self.path_edits[kind].clear()
            self.key_combos[kind].clear()
            self.edited_paths[kind] = ""
            self.set_index_range(kind, {})
        self.update_data_info()

    def key_of(self, kind):
        path = self.path_edits[kind].text().strip()
        if path.lower().endswith(util.HDF_EXT) or (
                kind == "metadata" and path.lower().endswith(".json")):
            return self.key_combos[kind].currentText().strip()
        return ""

    # Parameters
    @staticmethod
    def number(edit, name, dtype=float):
        return util.to_number(edit.text(), name, dtype)

    def collect_inputs(self):
        if rutil.workflow_only_active():
            # A workflow's parameters: the inputs are given for each job
            return {}
        inputs = {}
        for kind in self.path_edits:
            path = self.path_edits[kind].text().strip()
            key = self.key_of(kind)
            if path:
                path = os.path.abspath(path)
                if not os.path.exists(path):
                    raise ValueError(f"{self.LABELS[kind]}: no such file or "
                                     f"folder: {path}")
                if kind != "metadata" and \
                        path.lower().endswith(util.HDF_EXT) and not key:
                    raise ValueError(f"Please provide the HDF key of the "
                                     f"{self.LABELS[kind].lower()}!")
            inputs[kind] = {"path": path, "angle_key" if kind == "metadata"
                            else "key": key, **self.index_range(kind)}
            if inputs[kind]["stop"] >= 0 and \
                    inputs[kind]["start"] >= inputs[kind]["stop"]:
                raise ValueError(f"{self.LABELS[kind]}: the start index "
                                 f"must be smaller than the stop index "
                                 f"(excluded)!")
        data = inputs["data"]["path"]
        if not data:
            raise ValueError("Please provide the tomography data!")
        image_key = rutil.find_image_key(data, inputs["metadata"]["path"])
        if image_key:
            # The read rule's image key: flat and dark frames of the data
            inputs["data"]["image_key"] = {"path": image_key[0],
                                           "key": image_key[1]}
        if not (data.lower().endswith(util.HDF_EXT) or os.path.isdir(data)):
            raise ValueError("The tomography data must be an HDF/nxs file "
                             "or a folder of tif files!")
        return inputs


class FewSlicesRecon(ReconInputs, BaseLogic, FewSlicesReconUI):
    """Reconstruct a few slices to assess the data and try preprocessing
    methods: each run generates a script in a new run folder and runs
    it."""

    def __init__(self):
        super().__init__()
        self.result = None
        self.data_shape = None
        self.process = None
        self.run_folder = None
        self.run_recon = True
        self.stop_requested = None
        self.image_histogram.levelsChanged.connect(self.on_levels_changed)
        self.edited_paths = dict.fromkeys(self.path_edits, "")
        self.manual_find_func = None
        # Set by the controller: add_job_func() adds a job of this tab to the
        # Workflow manager
        self.add_job_func = None
        # Set by the controller: share_params_func(params) applies the
        # processing parameters of this tab to the other tabs
        self.share_params_func = None
        if self.check_share is not None:
            self.check_share.toggled.connect(self.on_share_toggled)
        self.process_timer = QTimer(self)
        self.process_timer.setInterval(util.WORKER_POLL_MS)
        self.process_timer.timeout.connect(self.poll_process)
        rutil.register_runner(
            self, f"{rutil.WORKFLOW_TITLES[self.WORKFLOW]} tab")

    def on_data_shape(self, shape):
        rows = self.row_spins() + (self.spin_center_index,)
        if shape is None:
            for spin in rows + self.step_spins():
                spin.setMaximum(1000000)
            return
        height = shape[1]
        for spin in rows:
            spin.setMaximum(height - 1)
        for spin in self.step_spins():
            spin.setMaximum(max(height, 1))

    # Reconstruction (replaced in vertical slice reconstruction)
    def recon_params(self):
        method = self.combo_method.currentText()
        recon = {"enable": self.check_recon.isChecked(), "method": method,
                 "apply_log": self.check_recon_log.isChecked(),
                 "ratio": self.number(self.edit_recon_ratio,
                                      "Reconstruction ratio"),
                 "angle_offset": self.number(self.edit_angle_offset,
                                             "Angle offset")}
        if method in core.RECON_FILTERS:
            recon["filter_name"] = self.combo_filter.currentText()
        core.recon_options(recon)
        if method in ("FBP", "BPF"):
            recon["gpu"] = self.check_gpu.isChecked()
        elif method in core.ITERATIVE_DEFAULTS:
            recon["num_iter"] = self.iteration_spins[method].value()
        return recon

    def apply_recon_params(self, recon):
        self.check_recon.setChecked(bool(recon.get("enable", True)))
        self.combo_method.setCurrentText(recon["method"])
        self.fill_filters(recon["method"], recon.get(
            "filter_name", core.RECON_FILTER_DEFAULTS.get(recon["method"])))
        self.check_recon_log.setChecked(bool(recon.get("apply_log", True)))
        self.edit_recon_ratio.setText(f'{float(recon.get("ratio", 1.0)):g}')
        self.edit_angle_offset.setText(
            f'{float(recon.get("angle_offset", 0.0)):g}')
        self.check_gpu.setChecked(bool(recon.get("gpu", True)))
        method = recon["method"]
        if method in core.ITERATIVE_DEFAULTS:
            self.iteration_spins[method].setValue(int(recon.get(
                "num_iter", core.ITERATIVE_DEFAULTS[method])))

    def check_recon_params(self, recon):
        if recon.get("method") not in core.RECON_METHODS:
            raise ValueError(f"Unknown reconstruction method: "
                             f"{recon.get('method')}")

    def check_method_installed(self, params):
        """Before a local run: the packages of the method."""
        if core.reconstruction_enabled(params):
            rutil.check_recon_method(params["reconstruction"]["method"])

    # Slices to process (replaced in parameter tuning)
    def row_spins(self):
        """Spin boxes of detector rows."""
        return self.spin_start, self.spin_stop

    def step_spins(self):
        return (self.spin_step,)

    def selection_params(self):
        return {"slices": {"start": self.spin_start.value(),
                           "stop": self.spin_stop.value(),
                           "step": self.spin_step.value()}}

    def apply_selection_params(self, params):
        slices = params.get("slices", {})
        self.spin_start.setValue(int(slices.get("start", 0)))
        self.spin_stop.setValue(int(slices.get("stop", -1)))
        self.spin_step.setValue(int(slices.get("step", 100)))

    def output_names(self):
        return core.output_names(self.run_recon, self.WORKFLOW)

    def result_title(self, number, row):
        return f"{self.run_item().capitalize()} {row}"

    def collect_params(self):
        """Parameters of the workflow: PARAMS of the generated script and
        content of its JSON file."""
        params = self.processing_params()
        scan_type = params.pop("scan_type")
        folder = rutil.output_base()
        inputs = self.collect_inputs()
        return {
            "scan_type": scan_type,
            "inputs": inputs,
            **params,
            **self.selection_params(),
            "output": {"base_folder": os.path.abspath(folder),
                       "format": self.combo_format.currentText(),
                       "run_folder": ""},
        }

    def processing_params(self):
        """Scan type and processing steps (no inputs, slices or output)."""
        scan_type = self.scan_type()
        ffc = self.ffc_params()
        zinger = {"enable": self.check_zinger.isChecked(),
                  "threshold": self.number(self.edit_zinger_threshold,
                                           "Zinger threshold"),
                  "size": self.spin_zinger_size.value()}
        phase = core.phase_params({
            "enable": self.check_phase.isChecked(),
            "ratio": self.number(self.edit_phase_ratio,
                                 "Phase filter ratio"),
            "pad": self.number(self.edit_phase_pad, "Phase filter pad", int),
            "apply_log": self.check_phase_log.isChecked()})
        recon = self.recon_params()
        return {
            "scan_type": scan_type,
            "flat_field": ffc,
            "distortion": self.distortion_params(),
            "cropping": {"left": self.spin_crop_left.value(),
                         "right": self.spin_crop_right.value()},
            "downsampling": {"binning": self.spin_binning.value(),
                             "angle_skip": self.spin_angle_skip.value(),
                             "angle_method":
                                 self.combo_angle_method.currentText()},
            "zinger_removal": zinger,
            "ring_removal": self.ring_list.steps(),
            "phase_filter": phase,
            "center": {"value": self.number(self.edit_center, "Center"),
                       "sinogram_index": self.spin_center_index.value(),
                       "average_radius": self.spin_average_radius.value(),
                       **self.center_method_params()},
            "reconstruction": recon,
        }

    # Configuration
    @ren.safe_call
    def load_config(self):
        if self.is_busy():
            raise ValueError("A calculation is running!")
        start = self.last_folder("config", "output")
        path, _ = QFileDialog.getOpenFileName(
            self, "Load a processing configuration", start,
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

    def apply_params(self, params):
        """Set the widgets from the parameters of a run (as written by
        collect_params; a run record has extra entries, ignored)."""
        if params.get("workflow", "few_slices") not in getattr(
                self, "ACCEPTED_WORKFLOWS", (self.WORKFLOW,)) or \
                "inputs" not in params or "reconstruction" not in params:
            raise ValueError("Not a configuration of the slice "
                             "reconstruction!")
        known = set(core.RING_METHODS)
        unknown = [s.get("method") for s in params.get("ring_removal", [])
                   if s.get("method") not in known]
        if unknown:
            raise ValueError(f"Unknown ring removal method(s): {unknown}")
        self.check_recon_params(params.get("reconstruction", {}))

        self.apply_scan_type(params.get("scan_type", "standard"))
        # Inputs: as saved, without searching for related files
        for kind in self.path_edits:
            entry = params["inputs"].get(kind, {})
            path = entry.get("path", "")
            key = entry.get("angle_key" if kind == "metadata" else "key", "")
            self.set_path(kind, path, key)
            self.set_index_range(kind, entry)
        self.update_data_info()
        missing = [p for p in (e.get("path", "") for e in
                               params["inputs"].values()) if p and
                   not os.path.exists(p)]
        self.apply_processing_params(params)
        self.apply_selection_params(params)
        self.combo_format.setCurrentText(
            params.get("output", {}).get("format", "hdf"))
        if missing:
            QMessageBox.warning(self, "Missing inputs",
                                "These inputs don't exist anymore:\n"
                                + "\n".join(missing))

    def apply_processing_params(self, params, recon=True):
        """Set the processing steps (as processing_params writes them);
        recon: the reconstruction step too."""

        def get(section, key, default):
            return params.get(section, {}).get(key, default)

        self.apply_preprocessing_params(params)
        self.check_zinger.setChecked(bool(get("zinger_removal", "enable",
                                              True)))
        self.edit_zinger_threshold.setText(
            f'{get("zinger_removal", "threshold", 0.08):g}')
        self.spin_zinger_size.setValue(int(get("zinger_removal", "size", 2)))
        self.check_phase.setChecked(bool(get("phase_filter", "enable",
                                             False)))
        self.edit_phase_ratio.setText(f'{get("phase_filter", "ratio", 100):g}')
        self.edit_phase_pad.setText(f'{int(get("phase_filter", "pad", 150))}')
        self.check_phase_log.setChecked(bool(get("phase_filter", "apply_log",
                                                 True)))
        self.apply_center_params(params)
        if recon:
            self.apply_recon_params(params["reconstruction"])

    def apply_center_params(self, params):
        """8. Center of rotation."""
        center = params.get("center", {})
        value = center.get("value", 0.0)
        # The value given (0.0: found again when running), not the one used
        self.edit_center.setText(f"{float(value):.2f}" if value else "0.0")
        self.apply_center_method_params(center)
        self.spin_center_index.setValue(int(center.get("sinogram_index",
                                                       -1)))
        self.spin_average_radius.setValue(int(center.get("average_radius",
                                                         0)))

    def apply_log_gpu(self, recon):
        """'Apply log' and 'Use GPU' of a reconstruction step."""
        self.check_recon_log.setChecked(bool(recon.get("apply_log", True)))
        self.check_gpu.setChecked(bool(recon.get("gpu", True)))

    def share_params(self):
        """'Use same parameters for other tabs': this tab's parameters to
        the other tabs (set by the controller)."""
        if self.share_params_func is not None and self.check_share is not \
                None and self.check_share.isChecked():
            self.share_params_func(self.processing_params())

    @ren.safe_call
    def on_share_toggled(self, checked):
        if checked:
            self.share_params()

    @staticmethod
    def python_path():
        return rutil.local_python()

    # Center
    SIDES = {"Auto": None, "Left": 0, "Right": 1}

    def center_method_params(self):
        """Parameters of find_center_vo (standard scan) or find_center_360
        (half-acquisition scan)."""
        if self.scan_type() == "360":
            return {"win_width": self.spin_center_window.value(),
                    "side": self.SIDES[self.combo_center_side.currentText()],
                    "denoise": self.check_center_denoise.isChecked(),
                    "norm": self.check_center_norm.isChecked(),
                    "use_overlap": self.check_center_overlap.isChecked()}
        step = self.number(self.edit_center_step, "Search step")
        ratio = self.number(self.edit_center_ratio, "Ratio")
        if step <= 0:
            raise ValueError("The search step must be positive!")
        if not 0 < ratio <= 1:
            raise ValueError("The ratio must be in (0, 1]!")
        return {"search_radius": self.spin_center_radius.value(),
                "step": step, "ratio": ratio,
                "dsp": self.check_center_dsp.isChecked()}

    def apply_center_method_params(self, center):
        self.spin_center_radius.setValue(int(center.get("search_radius",
                                                        150)))
        self.edit_center_step.setText(f'{center.get("step", 0.25):g}')
        self.edit_center_ratio.setText(f'{center.get("ratio", 0.5):g}')
        self.check_center_dsp.setChecked(bool(center.get("dsp", True)))
        self.spin_center_window.setValue(int(center.get(
            "win_width", center.get("search_radius", 150))))
        side = {v: k for k, v in self.SIDES.items()}.get(center.get("side"))
        self.combo_center_side.setCurrentText(side or "Auto")
        self.check_center_denoise.setChecked(bool(center.get("denoise",
                                                             True)))
        self.check_center_norm.setChecked(bool(center.get("norm", True)))
        self.check_center_overlap.setChecked(bool(center.get("use_overlap",
                                                             False)))

    @ren.safe_call
    def manual_find_center(self):
        if not self.path_edits["data"].text().strip():
            raise ValueError("Please provide the tomography data!")
        if self.manual_find_func is not None:
            self.manual_find_func(self.input_state())

    @ren.safe_call
    def calculate_center(self):
        if self.is_busy():
            raise ValueError("A calculation is running!")
        params = self.collect_params()

        def task(cancel_event):
            try:
                return core.calculate_center(params, self.set_progress,
                                             cancel_event)
            except core.Cancelled:
                raise InterruptedError("Cancelled!")

        def on_done(result):
            center, row = result
            self.edit_center.setText(f"{center:.2f}")
            radius = params["center"]["average_radius"]
            self.set_status(f"Center of rotation: {center:.2f} (sinogram "
                            f"{row}" + (f", averaged over +/- {radius} rows"
                                        if radius else "") + ").")

        self.run_worker(task, on_done, "Calculating the center",
                        "Starting...")

    # Configuration files, jobs
    def job_params(self):
        params = self.collect_params()
        params.setdefault("workflow", self.WORKFLOW)
        return params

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

    def is_busy(self):
        # Busy until the end of a script run is handled (poll_process)
        return self.worker is not None or self.process is not None

    def process_running(self):
        return self.process is not None and self.process.is_running()

    def local_run_active(self):
        return self.process is not None

    def local_run_folders(self):
        return [self.run_folder] if self.process is not None and \
            self.run_folder else []

    @ren.safe_call
    def run_reconstruction(self):
        if self.is_busy():
            raise ValueError("A calculation is running!")
        rutil.check_local_run(self)
        params = self.collect_params()
        self.share_params()
        python = self.python_path()
        if python == sys.executable:
            self.check_method_installed(params)
        output = params["output"]
        os.makedirs(output["base_folder"], exist_ok=True)
        run_folder = core.new_run_folder(
            output["base_folder"],
            core.output_name_of(params["inputs"]["data"]["path"]),
            self.RUN_PREFIX)
        output["run_folder"] = run_folder
        script = os.path.join(run_folder, self.SCRIPT_NAME)
        rutil.save_script(script, params, core.RECON_PARAMS_JSON)
        self.text_log.clear()
        self.text_log.appendPlainText(f"$ {python} -u {script}")
        self.process = rutil.ScriptProcess(
            python, script, os.path.join(run_folder, rutil.RUN_LOG))
        self.run_folder = run_folder
        self.run_params = params
        self.run_format = output["format"]
        self.run_recon = core.reconstruction_enabled(params)
        self.result = None
        self.stop_requested = None
        self.clear_view()
        self.last_refresh = 0.0
        self.lbl_output.setText(f"Running: {run_folder}")
        self.set_running(True)
        self.process_timer.start()
        self.set_status(f"Running the script in {run_folder}")

    def set_running(self, running):
        self.btn_run.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_center.setEnabled(not running)

    def stop_run(self):
        """Ask the script to stop; the results are not read meanwhile, so
        it can close its HDF file and write its record."""
        if self.process_running() and self.stop_requested is None:
            self.stop_requested = time.monotonic()
            self.btn_stop.setEnabled(False)
            self.set_status("Stopping the script (closing the output "
                            "file)...")
            self.process.request_stop()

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
                self.refresh_results()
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
        if self.run_format == "hdf":
            hdf_name, _ = self.output_names()
            path = os.path.join(self.run_folder, hdf_name)
            if os.path.isfile(path) and not rutil.clear_hdf_flags(path):
                self.text_log.appendPlainText(
                    f"Warning: {path} is still flagged as open for write; "
                    f"run 'h5clear -s {path}' to open it in other "
                    f"programs.")
        self.refresh_results(final=True)
        if code == 0:
            return
        if stopped:
            self.set_status(f"Stopped by the user (exit code {code}).")
            return
        gpu = core.gpu_failure(self.text_log.toPlainText(), code,
                               getattr(self, "run_params", None))
        if gpu is not None:
            self.set_status(gpu.splitlines()[0])
            QMessageBox.critical(self, "GPU reconstruction failed", gpu)
            return
        text = (f"The script stopped (exit code {code}). See the log "
                f"(run.log in {self.run_folder}).")
        self.set_status(text)
        if "Ended (cancelled)" not in self.text_log.toPlainText():
            QMessageBox.critical(self, "Error", text)

    def stop_processes(self):
        """Stop a running script (on closing the application)."""
        self.process_timer.stop()
        if self.process_running():
            self.process.stop()

    # Results
    def refresh_results(self, final=False):
        """Show the latest slice saved by the running script (tif files, or
        the HDF file read in SWMR mode); the slider covers the slices
        available."""
        if self.run_folder is None:
            return
        try:
            hdf_name, prefix = self.output_names()
            rows = util.run_progress(self.run_folder, self.run_format,
                                     hdf_name, tif_prefix=prefix)
        except (OSError, KeyError, ValueError):
            # The file is being created: try again at the next poll
            return
        old = self.result["indices"] if self.result else []
        self.result = {"run_folder": self.run_folder,
                       "format": self.run_format, "indices": rows}
        if rows != old:
            self.slider_index.set_range(max(len(rows) - 1, 0))
            self.slider_index.set_value(len(rows) - 1, notify=False)
            self.show_slice(auto_range=not old)
        if final:
            status, center = "-", None
            try:
                record = core.load_run(self.run_folder)
                status, center = record["status"], record["center"]
            except (OSError, ValueError, KeyError):
                pass
            center = "-" if center is None else f"{center:.2f}"
            self.lbl_output.setText(
                f"Output: {self.run_folder} | {status} | {len(rows)} "
                f"{self.run_item()}(s) | center {center}")
        else:
            self.lbl_output.setText(f"Running: {self.run_folder} | "
                                    f"{len(rows)} {self.run_item()}(s) done")

    def run_item(self):
        return "slice" if self.run_recon else "sinogram"

    def cleanup_run(self):
        """After a script run (also stopped or killed)."""

    def clear_view(self):
        """Empty view: the results of the new run, zoomed to fit, replace
        those of the previous run."""
        item = self.p_img.image_item
        item.clear()
        item.raw_data = None
        self.image_histogram.clear()
        self.profile_tool.update()
        self.set_title(self.p_img, "")
        self.slider_index.set_range(0)
        self.slider_index.set_value(0, notify=False)
        self.p_img.enableAutoRange()

    def show_slice(self, auto_range=False):
        if self.result is None or not self.result["indices"]:
            return
        number = self.slider_index.value()
        row = self.result["indices"][number]
        try:
            hdf_name, prefix = self.output_names()
            image = util.read_run_slice(self.result["run_folder"],
                                        self.result["format"], number, row,
                                        hdf_name, tif_prefix=prefix)
        except (OSError, KeyError, ValueError) as error:
            self.set_status(f"Can't read {self.run_item()} {row}: {error}")
            return
        item = self.p_img.image_item
        old = getattr(item, "raw_data", None)
        item.contrast_levels = self.image_histogram.user_levels("slice")
        self.show_image(self.p_img, image, auto_range=auto_range or
                        np.shape(old) != image.shape)
        self.image_histogram.show("slice", self.image_histogram.scaled(image))
        self.profile_tool.update()
        self.set_title(self.p_img, f"{self.result_title(number, row)} | "
                       f"{os.path.basename(self.result['run_folder'])}")

    # Histogram (contrast of the shown slice)
    def on_levels_changed(self, levels):
        item = self.p_img.image_item
        item.contrast_levels = levels
        if getattr(item, "raw_data", None) is not None:
            self.render_image(item)
            if levels is None:
                self.image_histogram.show(
                    "slice", self.image_histogram.scaled(item.raw_data))

    def reset_histogram(self):
        self.image_histogram.reset()

    def apply_display_settings(self, auto_range=False):
        item = self.p_img.image_item
        item.contrast_levels = self.image_histogram.user_levels("slice")
        super().apply_display_settings(auto_range)
        if getattr(item, "raw_data", None) is not None:
            self.image_histogram.show(
                "slice", self.image_histogram.scaled(item.raw_data))

    def loaded_datasets(self):
        return []
