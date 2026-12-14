"""
Rendering of the Parameter tuning tab: the processing steps of the slice
reconstruction, with the tuned parameter and its values at the bottom; one
result per value on the right.
"""

from PySide6.QtWidgets import QSizePolicy

import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
from algotomgui.lib.recon_rendering import FewSlicesReconUI, make_row


class ParameterTuningUI(FewSlicesReconUI):
    """Parameter tuning: a slice processed once per value of a parameter
    of the processing steps, to compare the results."""

    WORKFLOW = "parameter_tuning"
    OUTPUT_TITLE = "Tuning"
    SCRIPT_NAME = rutil.TUNING_SCRIPT
    RUN_PREFIX = core.TUNING_PREFIX
    SLIDER_LABEL = ("Result", "Results of the last run, one per value (the "
                    "title shows the value).")

    def build_selection_rows(self, grid):
        self.spin_tune_index = self.add_spin(
            grid, 0, "Slice index", -1, 1000000, -1,
            "Detector row of the slice. 'Mid': the middle row.")
        self.spin_tune_index.setSpecialValueText("Mid")
        param_tip = ("Parameter of the processing steps to tune; the other "
                     "parameters are those of the steps above (its step is "
                     "enabled for the run). The list follows the ring "
                     "removal methods set.")
        self.combo_param = self.add_combo(grid, 1, "Parameter", (),
                                          tip=param_tip)
        self.combo_param.setSizePolicy(QSizePolicy.Ignored,
                                       QSizePolicy.Fixed)
        self.edit_values = self.add_entry(
            grid, 2, "Values", "", "Values of the parameter, separated by "
            "commas: one result each.")
        options_tip = "Options of the parameter: Add appends one to Values."
        self.combo_option = self.make_combo((), tip=options_tip)
        self.combo_option.setSizePolicy(QSizePolicy.Ignored,
                                        QSizePolicy.Fixed)
        self.btn_add_option = self.make_button(
            "Add", self.add_option, "Append the option to the values.")
        grid.addWidget(self.make_label("Options", options_tip), 3, 0)
        grid.addWidget(make_row(self.combo_option, self.btn_add_option,
                                stretch_last=True), 3, 1)
        return 4
