"""
Interactions of the Parameter tuning tab: the tuned parameter and its
values; runs, display and configuration are those of the slice
reconstruction (recon_interactions.FewSlicesRecon).
"""

import json
import os

import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
from algotomgui.lib.recon_interactions import FewSlicesRecon
from algotomgui.lib.tuning_rendering import ParameterTuningUI


class ParameterTuning(FewSlicesRecon, ParameterTuningUI):
    """Process a slice once per value of a parameter (e.g. phase filter
    ratios, ring removal sizes or methods) and scroll through the results
    to choose the best one. Each run generates a script in a new run
    folder."""

    # Configurations of a slice reconstruction load too (steps, inputs)
    ACCEPTED_WORKFLOWS = ("parameter_tuning", "few_slices")
    # Parameter selected at start
    DEFAULT_TARGET = "phase_filter.ratio"

    def __init__(self):
        super().__init__()
        self.targets = {}
        # Values typed for each parameter, restored when it is selected
        # again
        self.values_of = {}
        self.current_key = None
        # {run folder: (parameter label, value labels)}
        self.run_labels = {}
        self.combo_param.currentIndexChanged.connect(
            lambda _i: self.on_target_changed())
        self.ring_list.changed.connect(self.refresh_targets)
        self.refresh_targets()

    # Tuned parameter
    def target_params(self):
        return {"ring_removal": self.ring_list.steps()}

    def refresh_targets(self):
        """Parameters of the current processing steps (the ring removal
        list changes them); the selection is kept if still available."""
        key = self.combo_param.currentData()
        self.targets = core.tuning_targets(self.target_params())
        self.combo_param.blockSignals(True)
        self.combo_param.clear()
        for target, (label, _kind, _choices) in self.targets.items():
            self.combo_param.addItem(label, target)
        index = self.combo_param.findData(key)
        if index < 0:
            index = self.combo_param.findData(self.DEFAULT_TARGET)
        self.combo_param.setCurrentIndex(max(index, 0))
        self.combo_param.blockSignals(False)
        self.on_target_changed()

    def on_target_changed(self):
        key = self.combo_param.currentData()
        if key is None:
            return
        if key != self.current_key:
            if self.current_key is not None:
                self.values_of[self.current_key] = self.edit_values.text()
            self.edit_values.setText(self.values_of.get(key, ""))
            self.current_key = key
        label, kind, choices = self.targets[key]
        self.combo_param.setToolTip(label)
        self.combo_option.clear()
        if kind == "choice":
            self.combo_option.addItems([str(c) for c in choices])
            example = ", ".join(str(c) for c in choices[:3])
        else:
            example = "11, 21, 31" if kind is int else "100, 300, 500"
        for widget in (self.combo_option, self.btn_add_option):
            widget.setEnabled(kind == "choice")
        self.edit_values.setPlaceholderText(f"e.g. {example}")

    def add_option(self):
        option = self.combo_option.currentText()
        values = self.value_texts()
        if option and option not in values:
            self.edit_values.setText(", ".join(values + [option]))

    def value_texts(self):
        return [v.strip() for v in self.edit_values.text().split(",")
                if v.strip()]

    # Slice and values (instead of the slices of the slice reconstruction)
    def row_spins(self):
        return (self.spin_tune_index,)

    def step_spins(self):
        return ()

    def selection_params(self):
        key = self.combo_param.currentData()
        if key is None:
            raise ValueError("Please select the parameter to tune!")
        texts = self.value_texts()
        if not texts and rutil.workflow_only_active():
            # A workflow's parameters: default values if none are given
            texts = [str(v) for v in core.default_tuning_values(
                self.target_params(), key)]
        values = core.tuning_values(self.target_params(), key, texts)
        index = self.spin_tune_index.value()
        # The middle of the slices (center finding with 'Mid') is the
        # tuned slice
        slices = {"start": index, "stop": index, "step": 1} if index >= 0 \
            else {"start": 0, "stop": -1, "step": 1}
        return {"workflow": self.WORKFLOW, "slices": slices,
                "tuning": {"slice_index": index, "parameter": key,
                           "values": values}}

    def apply_selection_params(self, params):
        tuning = params.get("tuning")
        if not tuning:
            return
        self.spin_tune_index.setValue(int(tuning.get("slice_index", -1)))
        self.refresh_targets()
        index = self.combo_param.findData(tuning.get("parameter"))
        if index >= 0:
            self.combo_param.setCurrentIndex(index)
            self.on_target_changed()
        self.edit_values.setText(", ".join(
            core.value_label(v) for v in tuning.get("values", [])))

    # Results: one per value
    def run_item(self):
        return "result"

    def result_title(self, number, row):
        folder = self.result["run_folder"]
        if folder not in self.run_labels:
            try:
                with open(os.path.join(folder, core.RECON_PARAMS_JSON)) as f:
                    params = json.load(f)
                key = params["tuning"]["parameter"]
                label = core.tuning_targets(params)[key][0]
                self.run_labels[folder] = (label, [
                    core.value_label(v) for v in
                    params["tuning"]["values"]])
            except (OSError, ValueError, KeyError):
                return f"Result {number}"
        label, values = self.run_labels[folder]
        value = values[number] if number < len(values) else "?"
        return f"{label} = {value}"
