"""
Interactions of the Vertical reconstruction tab (built on the Slice
reconstruction tab).
"""

import os

import algotomgui.lib.recon_core as core
from algotomgui.lib.recon_interactions import FewSlicesRecon
from algotomgui.lib.vertical_rendering import (VerticalReconUI,
                                                     READING_NOTE)


class VerticalRecon(FewSlicesRecon, VerticalReconUI):
    """Reconstruct vertical slices (algotom vertrec) of a standard scan;
    each run generates a script in a new run folder."""

    # Configurations of the other workflows load too (steps, inputs)
    ACCEPTED_WORKFLOWS = ("vertical_slices", "few_slices",
                          "parameter_tuning", "full_reconstruction")

    def __init__(self):
        super().__init__()
        self.btn_run.setToolTip(
            f"Create a new run folder with the script ({self.SCRIPT_NAME}), "
            f"parameters.json and run.log, and run the script. "
            f"{READING_NOTE}")

    # Vertical reconstruction options
    def recon_params(self):
        if self.scan_type() != "standard":
            raise ValueError("Vertical slices need a standard (180-degree) "
                             "scan!")
        recon = {"method": "Vertical", "enable": True,
                 "alpha": self.number(self.edit_alpha, "Orientation"),
                 "ramp_filter": self.combo_ramp.currentText(),
                 "filter_name": self.combo_vfilter.currentText(),
                 "apply_log": self.check_vertical_log.isChecked(),
                 "gpu": self.check_vertical_gpu.isChecked()}
        core.vertical_options(recon)
        return recon

    def apply_recon_params(self, recon):
        # Options of a slice reconstruction apply when they exist here
        self.edit_alpha.setText(f'{float(recon.get("alpha", 0.0)):g}')
        if recon.get("ramp_filter") in core.VERTICAL_RAMP_FILTERS:
            self.combo_ramp.setCurrentText(recon["ramp_filter"])
        if recon.get("filter_name") in core.WINDOW_FILTERS:
            self.combo_vfilter.setCurrentText(recon["filter_name"])
        self.check_vertical_log.setChecked(bool(recon.get("apply_log",
                                                          True)))
        self.check_vertical_gpu.setChecked(bool(recon.get("gpu", True)))

    def apply_log_gpu(self, recon):
        self.check_vertical_log.setChecked(bool(recon.get("apply_log",
                                                          True)))
        self.check_vertical_gpu.setChecked(bool(recon.get("gpu", True)))

    def check_recon_params(self, recon):
        if recon.get("method") != "Vertical":
            super().check_recon_params(recon)

    def check_method_installed(self, params):
        """Vertical reconstruction: algotom only."""

    # Cropping: also top and bottom
    def collect_params(self):
        params = super().collect_params()
        params["cropping"].update(top=self.spin_crop_top.value(),
                                  bottom=self.spin_crop_bottom.value())
        return params

    def apply_params(self, params):
        super().apply_params(params)
        crop = params.get("cropping", {})
        self.spin_crop_top.setValue(int(crop.get("top", 0)))
        self.spin_crop_bottom.setValue(int(crop.get("bottom", 0)))

    # Vertical slices (positions across the slice, not detector rows)
    def row_spins(self):
        return ()

    def step_spins(self):
        return ()

    def on_data_shape(self, shape):
        super().on_data_shape(shape)
        width = 1000000 if shape is None else shape[2]
        height = 1000000 if shape is None else shape[1]
        for spin in (self.spin_start, self.spin_stop):
            spin.setMaximum(width - 1)
        self.spin_step.setMaximum(max(width, 1))
        for spin in (self.spin_crop_top, self.spin_crop_bottom):
            spin.setMaximum(max(height - 2, 0))

    def selection_params(self):
        return {"workflow": self.WORKFLOW,
                "slices": {"start": self.spin_start.value(),
                           "stop": self.spin_stop.value(),
                           "step": self.spin_step.value()},
                "chunk": {"size": 30, "ncore": self.spin_ncore.value()}}

    def apply_selection_params(self, params):
        slices = params.get("slices", {})
        if params.get("workflow") == self.WORKFLOW:
            self.spin_start.setValue(int(slices.get("start", 0)))
            self.spin_stop.setValue(int(slices.get("stop", -1)))
            self.spin_step.setValue(int(slices.get("step", 100)))
        self.spin_ncore.setValue(int(params.get("chunk", {}).get("ncore",
                                                                 0)))

    # Results
    def run_item(self):
        return "vertical slice"

    def result_title(self, number, row):
        return f"Vertical slice {row}"

    def cleanup_run(self):
        """The temporary folder of a script that was killed (the script
        deletes it itself otherwise)."""
        if self.run_folder is None:
            return
        folder = os.path.join(self.run_folder, core.VERTICAL_TMP_FOLDER)
        if os.path.isdir(folder) and core.remove_tmp_folder(folder):
            self.text_log.appendPlainText(f"Temporary files deleted: "
                                          f"{folder}")
