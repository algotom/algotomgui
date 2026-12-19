"""
Interactions of the Center finding tab: data reading and
preprocessing (recon_core), alignment of two images by a shift, and slices
reconstructed at several centers, run in worker threads.
"""

import csv
import json
import os
import threading
import time
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

import algotomgui.lib.rendering as ren
import algotomgui.lib.utilities as util
import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.job_core as jcore
from algotomgui.lib.base_logic import BaseLogic
from algotomgui.lib.recon_interactions import ReconInputs
from algotomgui.lib.center_rendering import CenterFinderUI

# As the Batch add jobs table: the scan (its metadata file, else the
# data), its dark-flat scan (metadata file, or empty), crop left, center
CENTER_COLUMNS = ("Data path", "Dark-flat", "Crop left", "Center")
# Width of the list window: that of the Batch add jobs dialog
CENTERS_WINDOW_W = 900
# Max number of centers of a slice series
MAX_CENTERS = 500


class CenterFinder(ReconInputs, BaseLogic, CenterFinderUI):
    """Find the center of rotation manually, from projections, sinograms or
    slices; the center can be sent to the Slice reconstruction tab."""

    def __init__(self):
        super().__init__()
        self.data_shape = None
        self.edited_paths = dict.fromkeys(self.path_edits, "")
        # Opened data (core.Source), reused while its parameters are the same
        self.source = None
        self.source_key = None
        # Guards self.source between the worker and shutdown (main thread)
        self.source_lock = threading.Lock()
        # Geometry of the shown alignment: (width, crop left, binning)
        self.align_geometry = None
        # Slices of the last run: {"row", "centers", "numbers" (written)}
        self.slices = None
        self.output_folder = None
        self.run_format = "hdf"
        self.process = None
        self.stop_requested = None
        self.last_refresh = 0.0
        self.process_timer = QTimer(self)
        self.process_timer.setInterval(util.WORKER_POLL_MS)
        self.process_timer.timeout.connect(self.poll_process)
        rutil.register_runner(self, "Center finding tab")
        # Centers found: rows of CENTER_COLUMNS
        self.centers = []
        self.centers_window = None
        # Set by the controller: send_center(value)
        self.send_center_func = None
        # Set by the controller: use_center(value) ('Use this center')
        self.use_center_func = None
        self.align_view.shiftChanged.connect(self.on_shift_changed)
        self.image_histogram.levelsChanged.connect(self.on_levels_changed)
        self.view_stack.currentChanged.connect(self.on_view_changed)
        # (method, layout kind) of the shown alignment
        self.align_shown = None
        self.combo_scan.currentTextChanged.connect(self.on_scan_changed)
        # The data range limits the projection index
        for spin in self.range_spins["data"]:
            spin.valueChanged.connect(lambda _v: self.update_proj_maximum())
        self.update_instruction()

    def update_proj_maximum(self):
        count = self.projection_count()
        self.spin_proj_index.setMaximum(1000000 if count is None
                                        else max(count - 1, 0))

    # Parameters
    def on_data_shape(self, shape):
        maximum = 1000000 if shape is None else shape[1] - 1
        for spin in (self.spin_sino_index, self.spin_slice_index):
            spin.setMaximum(maximum)
        self.spin_vert_position.setMaximum(
            1000000 if shape is None else shape[2] - 1)
        # The projections used (an image key's dark and flat images, and
        # those out of the data range, aren't)
        self.update_proj_maximum()
        for spin in (self.spin_crop_top, self.spin_crop_bottom):
            spin.setMaximum(100000 if shape is None else shape[1] - 2)
        if shape is not None:
            middle = (shape[2] - 1) / 2.0
            self.edit_center_start.setText(f"{middle - 20:g}")
            self.edit_center_stop.setText(f"{middle + 20:g}")

    def source_params(self):
        """Parameters of core.Source: inputs and preprocessing."""
        return {"scan_type": self.scan_type(),
                "inputs": self.collect_inputs(),
                "flat_field": self.ffc_params(),
                "distortion": self.distortion_params(),
                "cropping": {"left": self.spin_crop_left.value(),
                             "right": self.spin_crop_right.value()},
                "downsampling": {"binning": self.spin_binning.value(),
                                 "angle_skip": 1}}

    def is_vertical(self):
        return self.combo_center_method.currentText() == "Vertical slice"

    def vertical_params(self):
        alpha = self.number(self.edit_vert_alpha, "Orientation")
        if not 0.0 <= alpha <= 180.0:
            raise ValueError("The orientation must be between 0 and 180 "
                             "degrees!")
        return {"position": self.spin_vert_position.value(), "alpha": alpha,
                "ramp_filter": self.combo_vert_ramp.currentText(),
                "filter_name": self.combo_vert_filter.currentText(),
                "chunk": self.spin_vert_chunk.value(),
                "apply_log": self.check_vert_log.isChecked(),
                "gpu": self.check_vert_gpu.isChecked(), "masking": True}

    def collect_params(self):
        """The Slice (or Vertical slice) method as a workflow (Workflow
        manager): the slice reconstructed at a range of centers, saved to
        find_center_###."""
        auto = rutil.workflow_only_active() and not (
            self.edit_center_start.text().strip() and
            self.edit_center_stop.text().strip())
        if auto:
            # A workflow's parameters without a range yet: the middle of
            # each dataset +/- CENTER_AUTO_RADIUS (see recon_core)
            centers = {"start": None, "stop": None,
                       "step": self.number(self.edit_center_step, "Step")}
            if centers["step"] <= 0:
                raise ValueError("The step must be positive!")
        else:
            self.slice_centers()
            centers = {"start": self.number(self.edit_center_start, "Start"),
                       "stop": self.number(self.edit_center_stop, "Stop"),
                       "step": self.number(self.edit_center_step, "Step")}
        base = rutil.output_base()
        params = self.source_params()
        extra = {}
        if self.is_vertical():
            if self.scan_type() != "standard":
                raise ValueError("Vertical slices need a standard "
                                 "(180-degree) scan!")
            params["cropping"].update(top=self.spin_crop_top.value(),
                                      bottom=self.spin_crop_bottom.value())
            extra = {"method": "vertical",
                     "vertical": self.vertical_params()}
        return dict(params, workflow="center_finding",
                    ring_removal=self.ring_list.steps(),
                    reconstruction=self.recon_params(),
                    centers=centers, **extra,
                    slice_index=self.spin_slice_index.value(),
                    output={"base_folder": os.path.abspath(base) if base
                            else "",
                            "format": self.combo_format.currentText(),
                            "run_folder": ""})

    def recon_params(self):
        method = self.combo_method.currentText()
        recon = {"method": method, "gpu": self.check_gpu.isChecked(),
                 "apply_log": self.check_slice_log.isChecked()}
        rutil.check_recon_method(method)
        return recon

    def apply_log_gpu(self, recon):
        """'Apply log' and 'Use GPU' of the Slice and Vertical slice
        methods."""
        apply_log = bool(recon.get("apply_log", True))
        gpu = bool(recon.get("gpu", True))
        self.check_slice_log.setChecked(apply_log)
        self.check_gpu.setChecked(gpu)
        self.check_vert_log.setChecked(apply_log)
        self.check_vert_gpu.setChecked(gpu)

    def slice_centers(self):
        start = self.number(self.edit_center_start, "Start")
        stop = self.number(self.edit_center_stop, "Stop")
        step = self.number(self.edit_center_step, "Step")
        if step <= 0:
            raise ValueError("The step must be positive!")
        if stop < start:
            raise ValueError("Stop must be larger than Start!")
        centers = np.arange(start, stop + step / 2.0, step)
        if len(centers) > MAX_CENTERS:
            raise ValueError(f"{len(centers)} centers: at most "
                             f"{MAX_CENTERS}, increase the step!")
        return [float(c) for c in centers]

    def open_source(self, params, cancel_event):
        """The opened data for these parameters (in a worker thread)."""
        key = json.dumps(params, sort_keys=True)
        with self.source_lock:
            if self.source is not None and key == self.source_key:
                return self.source
            old, self.source, self.source_key = self.source, None, None
        if old is not None:
            old.close()
        source = core.Source(params, self.set_progress, cancel_event)
        with self.source_lock:
            # Shutdown already closed the loaded data: don't leak this one
            if not self.closing:
                self.source, self.source_key = source, key
                return source
        source.close()
        raise core.Cancelled("Cancelled!")

    @staticmethod
    def row_of(source, index):
        if index >= source.height:
            raise ValueError(f"The row must be smaller than the image "
                             f"height ({source.height})!")
        return source.height // 2 if index < 0 else index

    def remove_rings(self, sinogram, steps, cancel_event=None):
        for number, step in enumerate(steps, 1):
            core.check_cancel(cancel_event)
            self.set_progress(f"Ring removal {number}/{len(steps)}: "
                              f"{step['method']}...")
            sinogram = core.remove_rings(sinogram, step["method"], step)
        return np.float32(sinogram)

    # Geometry: shift of the alignment <-> center (full-size pixels)
    def to_full(self, center):
        width, left, binning = self.align_geometry
        return center * binning + left + (binning - 1) / 2.0

    def to_binned(self, center):
        width, left, binning = self.align_geometry
        return (center - left - (binning - 1) / 2.0) / binning

    def center_value(self):
        text = self.edit_center.text().strip()
        try:
            return float(text) if text else None
        except ValueError:
            return None

    def on_shift_changed(self, shift):
        if self.align_geometry is None:
            return
        center = self.to_full(core.center_from_shift(self.align_geometry[0],
                                                     shift))
        self.edit_center.setText(f"{center:.2f}")

    @ren.safe_call
    def on_center_edited(self):
        center = self.number(self.edit_center, "Center")
        if self.align_geometry is not None and self.align_view.first is not None:
            self.align_view.set_shift(core.shift_from_center(
                self.align_geometry[0], self.to_binned(center)))
            self.on_shift_changed(self.align_view.shift())

    # Projection and sinogram alignment
    @ren.safe_call
    def show_alignment(self):
        if self.is_busy():
            raise ValueError("A calculation is running!")
        params = self.source_params()
        method = self.combo_center_method.currentText()
        index = self.spin_proj_index.value() if method == "Projection" \
            else self.spin_sino_index.value()
        rings = self.ring_list.steps()
        scan_type = params["scan_type"]
        top, bottom = self.spin_crop_top.value(), self.spin_crop_bottom.value()

        def task(cancel_event):
            source = self.open_source(params, cancel_event)
            geometry = (source.right - source.left) // source.binning, \
                source.left, source.binning
            if method == "Projection":
                self.set_progress(
                    f"Getting projection {index} and the projection 180 "
                    f"degrees from it, and applying preprocessing "
                    f"(flat-field correction, cropping, binning)...")
                first, second, other = core.projection_pair(
                    source, index, cancel_event)
                # Rows cropped (full-size pixels -> binned rows)
                rows = slice(top // source.binning,
                             first.shape[0] - bottom // source.binning)
                if rows.stop - rows.start < 2:
                    raise ValueError(f"Crop top + bottom is too large for "
                                     f"the image height ({source.height})!")
                first, second = first[rows], second[rows]
                title = (f"Projection {index} | projection {other} "
                         f"(flipped)")
                kind = "side"
            else:
                row = self.row_of(source, index)
                self.set_progress(
                    f"Getting sinogram {row} and applying preprocessing "
                    f"(flat-field correction, cropping, binning)...")
                sinogram = source.sinogram(row, cancel_event)
                sinogram = self.remove_rings(sinogram, rings, cancel_event)
                self.set_progress("Building the sinograms to align...")
                first, second = core.sinogram_pair(sinogram, source.angles,
                                                   scan_type)
                if scan_type == "360":
                    title = (f"Sinogram {row}: first half | second half "
                             f"(flipped)")
                    kind = "side"
                else:
                    title = (f"Sinogram {row} | flipped copy below (360-"
                             f"degree sinogram)")
                    kind = "stack"
            return first, second, kind, title, geometry

        def on_done(result):
            first, second, kind, title, geometry = result
            self.align_geometry = geometry
            center = self.center_value()
            shift = 0
            if center is not None:
                shift = core.shift_from_center(geometry[0],
                                               self.to_binned(center))
            self.view_stack.setCurrentIndex(0)
            self.align_view.levels = self.image_histogram.user_levels("align")
            self.align_view.set_images(first, second, kind, shift, title)
            self.update_histogram()
            self.profile_tools[0].update()
            self.on_shift_changed(self.align_view.shift())
            self.align_shown = (method, kind)
            self.update_instruction()
            self.set_status(f"{title}: shown.")

        what = ("the projections" if method == "Projection"
                else "the sinogram")
        self.run_worker(task, on_done, method,
                        f"Getting {what} and applying preprocessing...")

    # Instruction of the selected method (below the view)
    def update_instruction(self):
        method = self.combo_center_method.currentText()
        if method in ("Slice", "Vertical slice"):
            text = self.slice_instruction()
        elif self.align_shown is not None and \
                self.align_shown[0] == method:
            text = ("Move the shift slider until the images match"
                    + (" (a smooth joint between the two sinograms)."
                       if self.align_shown[1] == "stack"
                       else " in the overlap.")
                    + " Center = (width - 1 + shift) / 2, converted to "
                      "pixels of the uncropped, full-size projection.")
        elif method == "Projection":
            text = ("Projection: click Show to overlap the projection and "
                    "the projection 180 degrees from it, flipped "
                    "left-right; then move the shift slider until they "
                    "match.")
        elif self.scan_type() == "360":
            text = ("Sinogram: click Show to overlap the first half of the "
                    "360-degree sinogram and its second half, flipped; then "
                    "move the shift slider until they match.")
        else:
            text = ("Sinogram: click Show to join the sinogram and its "
                    "flipped copy below it (a 360-degree sinogram); then "
                    "move the shift slider until the joint is smooth.")
        self.lbl_info.setText(text)

    def on_scan_changed(self, _text):
        # The shown alignment is of the other scan type: Show again
        self.align_shown = None
        self.update_instruction()

    def slice_instruction(self):
        vertical = self.is_vertical()
        if self.process is not None:
            return ("Reconstructing the vertical slice at each center: the "
                    "projections are read chunk by chunk; the slices are "
                    "shown when a pass is done." if vertical else
                    "Reconstructing the slice at each center: the slices "
                    "are shown as they are saved.")
        if self.slices is not None and self.slices["numbers"]:
            centers = self.slices["centers"]
            row = self.slices["row"]
            kind = "Vertical slice x =" if self.slices.get("vertical") \
                else "Slice"
            return (f"{kind} {'-' if row is None else row} reconstructed at "
                    f"{len(self.slices['numbers'])}/{len(centers)} centers "
                    f"({centers[0]:g} to {centers[-1]:g}). Choose the "
                    f"sharpest slice (no arc or streak artifacts) and click "
                    f"Use this center.")
        if vertical:
            return ("Vertical slice: set the position and orientation of "
                    "the slice and the centers (Start, Stop, Step), then "
                    "click Reconstruct. The sharpest slice gives the "
                    "center. Ring removal (sinograms) isn't used.")
        return ("Slice: set the slice index and the centers (Start, Stop, "
                "Step), then click Reconstruct; the slices are shown as "
                "they are saved.")

    # Slices at several centers: the Center finding script, run in a
    # separate process; the slices are shown as they are saved
    def is_busy(self):
        return self.worker is not None or self.process is not None

    def local_run_active(self):
        return self.process is not None

    def local_run_folders(self):
        return [self.output_folder] if self.process is not None and \
            self.output_folder else []

    def process_running(self):
        return self.process is not None and self.process.is_running()

    @ren.safe_call
    def reconstruct_slices(self):
        if self.is_busy():
            raise ValueError("A calculation is running!")
        rutil.check_local_run(self)
        params = self.collect_params()
        python = rutil.local_python()
        output = params["output"]
        os.makedirs(output["base_folder"], exist_ok=True)
        run_folder = core.new_run_folder(
            output["base_folder"],
            core.output_name_of(params["inputs"]["data"]["path"]),
            core.CENTER_PREFIX)
        output["run_folder"] = run_folder
        script = os.path.join(run_folder, rutil.CENTER_SCRIPT)
        rutil.save_script(script, params, core.RECON_PARAMS_JSON)
        self.text_log.clear()
        self.text_log.appendPlainText(f"$ {python} -u {script}")
        self.process = rutil.ScriptProcess(
            python, script, os.path.join(run_folder, rutil.RUN_LOG))
        self.output_folder = run_folder
        self.run_format = output["format"]
        self.run_params = params
        self.slices = {"row": None,
                       "centers": core.center_list(params["centers"]),
                       "numbers": [],
                       "vertical": params.get("method") == "vertical"}
        self.stop_requested = None
        self.last_refresh = 0.0
        self.clear_slice_view()
        self.view_stack.setCurrentIndex(1)
        self.lbl_output.setText(f"Running: {run_folder}")
        self.set_running(True)
        self.update_instruction()
        self.process_timer.start()
        self.set_status(f"Running the script in {run_folder}")

    def set_running(self, running):
        self.btn_reconstruct.setEnabled(not running)
        self.btn_stop.setEnabled(running)

    def stop_run(self):
        """Ask the script to stop (it closes its output file first)."""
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
                self.refresh_slices()
            return
        self.process_timer.stop()
        for line in self.process.new_lines():
            self.text_log.appendPlainText(line)
        code = self.process.returncode
        stopped = self.stop_requested is not None
        self.process = None
        self.stop_requested = None
        self.set_running(False)
        if self.closing:
            return
        path = os.path.join(self.output_folder, core.CENTER_HDF_NAME)
        if self.run_format == "hdf" and os.path.isfile(path) and \
                not rutil.clear_hdf_flags(path):
            self.text_log.appendPlainText(
                f"Warning: {path} is still flagged as open for write; run "
                f"'h5clear -s {path}' to open it in other programs.")
        self.refresh_slices(final=True)
        self.update_instruction()
        if code == 0:
            centers = self.slices["centers"]
            self.set_status(f"Reconstructed {len(centers)} slices, saved "
                            f"to {self.output_folder}.")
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
                f"(run.log in {self.output_folder}).")
        self.set_status(text)
        if "Ended (cancelled)" not in self.text_log.toPlainText():
            QMessageBox.critical(self, "Error", text)

    def stop_processes(self):
        """Stop a running script (on closing the application)."""
        self.process_timer.stop()
        if self.process_running():
            self.process.stop()

    def refresh_slices(self, final=False):
        """Show the latest slice saved by the running script (tif files, or
        the HDF file read in SWMR mode)."""
        if self.slices is None or self.output_folder is None:
            return
        slices = self.slices
        if slices["row"] is None:
            try:
                with open(os.path.join(self.output_folder,
                                       core.RECON_PARAMS_JSON)) as file:
                    row = json.load(file).get("slice_index", -1)
                # -1 (Mid) until the script resolves the row
                if row is not None and row >= 0:
                    slices["row"] = row
            except (OSError, ValueError):
                pass
        try:
            hdf_name, prefix = core.output_names(True, "center_finding")
            numbers = util.run_progress(self.output_folder, self.run_format,
                                        hdf_name, tif_prefix=prefix)
        except (OSError, KeyError, ValueError):
            # The file is being created: try again at the next poll
            return
        old = slices["numbers"]
        slices["numbers"] = numbers
        if numbers != old:
            self.slider_center.set_range(max(len(numbers) - 1, 0))
            self.slider_center.set_value(len(numbers) - 1, notify=False)
            self.show_slice(auto_range=not old)
        done = f"{len(numbers)}/{len(slices['centers'])} slice(s)"
        if final:
            status = "-"
            try:
                with open(os.path.join(self.output_folder,
                                       core.RECON_PARAMS_JSON)) as file:
                    status = json.load(file).get("status", "-")
            except (OSError, ValueError):
                pass
            self.lbl_output.setText(f"Output: {self.output_folder} | "
                                    f"{status} | {done}")
        else:
            self.lbl_output.setText(f"Running: {self.output_folder} | "
                                    f"{done} done")

    def clear_slice_view(self):
        item = self.p_slice.image_item
        item.clear()
        item.raw_data = None
        self.profile_tools[1].update()
        self.set_title(self.p_slice, "")
        self.slider_center.set_range(0)
        self.slider_center.set_value(0, notify=False)
        self.p_slice.enableAutoRange()

    @staticmethod
    def output_base():
        """The output base folder (Data browser, Output base)."""
        base = rutil.output_base()
        os.makedirs(base, exist_ok=True)
        return base

    def slice_number(self):
        """Index (in the centers) of the shown slice; None: none."""
        if self.slices is None or not self.slices["numbers"]:
            return None
        numbers = self.slices["numbers"]
        return numbers[min(self.slider_center.value(), len(numbers) - 1)]

    def show_slice(self, auto_range=False):
        number = self.slice_number()
        if number is None:
            return
        hdf_name, prefix = core.output_names(True, "center_finding")
        try:
            image = util.read_run_slice(self.output_folder, self.run_format,
                                        number, number, hdf_name,
                                        tif_prefix=prefix)
        except (OSError, KeyError, ValueError) as error:
            self.set_status(f"Can't read slice {number}: {error}")
            return
        item = self.p_slice.image_item
        old = getattr(item, "raw_data", None)
        item.contrast_levels = self.image_histogram.user_levels("slice")
        self.show_image(self.p_slice, image, auto_range=auto_range or
                        np.shape(old) != image.shape)
        row = self.slices["row"]
        kind = "Vertical slice x =" if self.slices.get("vertical") \
            else "Slice"
        self.set_title(self.p_slice, f"{kind} {'-' if row is None else row} "
                       f"| center {self.slices['centers'][number]:.2f}")
        self.update_histogram()
        self.profile_tools[1].update()

    def use_slice_center(self):
        number = self.slice_number()
        if number is None:
            return
        center = self.slices["centers"][number]
        self.edit_center.setText(f"{center:.2f}")
        self.set_status(f"Center of rotation: {center:.2f}")
        if self.use_center_func is not None:
            self.use_center_func(center)

    # List of centers (data path, crop left, center)
    @ren.safe_call
    def add_center(self):
        center = self.number(self.edit_center, "Center")
        data = self.path_edits["data"].text().strip()
        if not data:
            raise ValueError("Please provide the tomography data!")
        metadata = self.path_edits["metadata"].text().strip()
        path = os.path.abspath(metadata or data)
        dark_flat = jcore.dark_flat_scan_of(
            metadata, self.path_edits["flat"].text().strip()) \
            if metadata else ""
        self.centers.append((path, dark_flat, self.spin_crop_left.value(),
                             round(center, 2)))
        self.set_status(f"Center {center:.2f} added to the list "
                        f"({len(self.centers)} entries).")
        if self.centers_window is not None and \
                self.centers_window.isVisible():
            self.centers_window.set_rows(CENTER_COLUMNS, self.centers)

    @ren.safe_call
    def show_centers(self):
        if not self.centers:
            raise ValueError("The list of centers is empty: click 'Add to "
                             "list' first.")
        if self.centers_window is None:
            self.centers_window = ren.SimpleTableWindow(
                self, "Centers of rotation", self.delete_centers,
                path_columns=(0, 1), width=CENTERS_WINDOW_W)
        self.centers_window.set_rows(CENTER_COLUMNS, self.centers)
        self.centers_window.show()
        self.centers_window.raise_()

    def delete_centers(self, rows):
        for row in sorted(rows, reverse=True):
            del self.centers[row]
        self.centers_window.set_rows(CENTER_COLUMNS, self.centers)
        self.set_status(f"{len(rows)} row(s) deleted from the list of "
                        f"centers ({len(self.centers)} left; Save to keep "
                        f"the change).")

    @ren.safe_call
    def open_centers(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a list of centers", self.last_folder("centers",
                                                             "output"),
            "CSV (*.csv);;Text (*.txt);;All files (*.*)")
        if path:
            self.open_centers_file(path)

    def open_centers_file(self, path):
        """Load a list of centers (CSV: data path, dark-flat, crop left,
        center; old lists: data path, crop left, center; a header line is
        skipped)."""
        rows = []
        with open(path, newline="") as file:
            for num, values in enumerate(csv.reader(file)):
                values = [v.strip() for v in values]
                if not values or not any(values):
                    continue
                try:
                    if len(values) == 3:
                        values = [values[0], ""] + values[1:]
                    if len(values) < 4:
                        raise ValueError
                    rows.append((values[0], values[1],
                                 int(float(values[2])),
                                 round(float(values[3]), 2)))
                except ValueError:
                    if num == 0:
                        continue
                    raise ValueError(f"Line {num + 1} of {path} is not "
                                     f"'data path, dark-flat, crop left, "
                                     f"center'!")
        self.centers = rows
        self.edit_centers_path.setText(path)
        self.edit_centers_path.setCursorPosition(0)
        self.remember_folder("centers", path)
        if self.centers_window is not None and \
                self.centers_window.isVisible():
            self.centers_window.set_rows(CENTER_COLUMNS, self.centers)
        self.set_status(f"{len(rows)} centers loaded from {path}.")

    @ren.safe_call
    def save_centers(self):
        path = self.edit_centers_path.text().strip()
        # An opened list may be saved empty (all its rows deleted)
        if not self.centers and not path:
            raise ValueError("The list of centers is empty: click 'Add to "
                             "list' first.")
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save the list of centers",
                os.path.join(self.last_folder("centers", "output"),
                             "centers.csv"), "CSV (*.csv);;All files (*.*)")
            if not path:
                return
            if not os.path.splitext(path)[1]:
                path += ".csv"
        path = os.path.abspath(path)
        folder = os.path.dirname(path)
        if not os.path.isdir(folder):
            raise ValueError(f"No such folder: {folder}")
        self.save_centers_to(path)
        self.edit_centers_path.setText(path)
        self.edit_centers_path.setCursorPosition(0)
        self.remember_folder("centers", path)
        self.set_status(f"List of centers saved to {path}.")

    def save_centers_to(self, path):
        util.save_table(path, [list(CENTER_COLUMNS)] +
                        [[p, df, left, f"{c:.2f}"] for p, df, left, c in
                         self.centers])

    @ren.safe_call
    def send_center(self):
        center = self.number(self.edit_center, "Center")
        if self.send_center_func is None:
            return
        self.send_center_func(center)

    def on_view_changed(self, page):
        self.update_histogram()
        # The profile window follows the shown view
        if self.profile_tools[1 - page].dialog.isVisible():
            self.show_profile()

    # Histogram of the shown view (alignment or slice), each with its own
    # contrast limits
    def update_histogram(self):
        hist = self.image_histogram
        if self.view_stack.currentIndex() == 0:
            view = self.align_view
            if view.first is None:
                hist.clear()
                return
            hist.show("align", np.concatenate((np.float32(view.first),
                                               np.float32(view.second))))
            return
        raw = getattr(self.p_slice.image_item, "raw_data", None)
        if raw is None:
            hist.clear()
            return
        hist.show("slice", hist.scaled(raw))

    def apply_levels(self):
        hist = self.image_histogram
        self.align_view.levels = hist.user_levels("align")
        self.align_view.refresh_display()
        item = self.p_slice.image_item
        item.contrast_levels = hist.user_levels("slice")
        if getattr(item, "raw_data", None) is not None:
            self.render_image(item)

    def on_levels_changed(self, levels):
        self.apply_levels()
        if levels is None:
            self.update_histogram()

    def reset_histogram(self):
        self.image_histogram.reset()

    def apply_display_settings(self, auto_range=False):
        self.apply_levels()
        super().apply_display_settings(auto_range)
        self.update_histogram()

    def loaded_datasets(self):
        with self.source_lock:
            return [self.source] if self.source is not None else []
