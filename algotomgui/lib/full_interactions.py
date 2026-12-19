"""
Interactions of the Full reconstruction tab: the slice range and the chunk
processing; runs, display and configuration are those of the slice
reconstruction (recon_interactions.FewSlicesRecon).
"""

from algotomgui.lib.recon_interactions import FewSlicesRecon
from algotomgui.lib.full_rendering import FullReconUI


class FullRecon(FewSlicesRecon, FullReconUI):
    """Reconstruct all slices (or a range) with the parameters chosen in
    the other tabs, chunk by chunk (as the algotom full reconstruction
    scripts): each run generates a script in a new run folder, to run here
    or on a cluster."""

    # Configurations of the other workflows load too (steps, inputs)
    ACCEPTED_WORKFLOWS = ("full_reconstruction", "few_slices",
                          "parameter_tuning")

    def __init__(self):
        super().__init__()
        for widget in (self.spin_start, self.spin_stop, self.spin_chunk,
                       self.spin_binning, self.spin_angle_skip,
                       self.spin_crop_left, self.spin_crop_right):
            widget.valueChanged.connect(lambda _v: self.update_memory())
        self.combo_angle_method.currentTextChanged.connect(
            lambda _t: self.update_memory())
        self.update_memory()

    def step_spins(self):
        return ()

    def selection_params(self):
        return {"workflow": self.WORKFLOW,
                "slices": {"start": self.spin_start.value(),
                           "stop": self.spin_stop.value()},
                "chunk": {"size": self.spin_chunk.value(),
                          "ncore": self.spin_ncore.value()}}

    def apply_selection_params(self, params):
        slices = params.get("slices", {})
        self.spin_start.setValue(int(slices.get("start", 0)))
        self.spin_stop.setValue(int(slices.get("stop", -1)))
        chunk = params.get("chunk", {})
        self.spin_chunk.setValue(int(chunk.get("size", 30)))
        self.spin_ncore.setValue(int(chunk.get("ncore", 0)))

    def on_data_shape(self, shape):
        super().on_data_shape(shape)
        self.update_memory()

    def update_memory(self):
        """Memory of a chunk: projections x rows x cropped width, float32."""
        shape = self.data_shape
        if shape is None:
            self.lbl_memory.setText("-")
            return
        num, height, width = shape
        binning = self.spin_binning.value()
        rows = min(self.spin_chunk.value() * binning, height)
        width = max(width - self.spin_crop_left.value() -
                    self.spin_crop_right.value(), 1)
        # Angle binning reads all the projections (averaged after reading)
        skip = 1 if self.combo_angle_method.currentText() == "binning" \
            else self.spin_angle_skip.value()
        size = -(-num // skip) * rows * width * 4
        start, stop = self.spin_start.value(), self.spin_stop.value()
        stop = height - 1 if stop < 0 else min(stop, height - 1)
        count = max((stop - start + 1) // binning, 0)
        amount = f"{size / 1e9:.2f} GB" if size >= 1e9 else \
            f"{size / 1e6:.1f} MB"
        self.lbl_memory.setText(f"{amount} per chunk; {count} slices")
