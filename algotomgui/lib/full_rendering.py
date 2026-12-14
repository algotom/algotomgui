"""
Rendering of the Full reconstruction tab: the processing steps of the slice
reconstruction, with the slice range and the chunk processing at the
bottom; the reconstructed slices on the right.
"""

from PySide6.QtWidgets import QLabel

import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
from algotomgui.lib.recon_rendering import FewSlicesReconUI


class FullReconUI(FewSlicesReconUI):
    """Full reconstruction: all slices (or a range), chunk by chunk."""

    WORKFLOW = "full_reconstruction"
    OUTPUT_TITLE = "Slices and chunks"
    SCRIPT_NAME = rutil.FULL_SCRIPT
    RUN_PREFIX = core.FULL_PREFIX
    SLIDER_LABEL = ("Reconstructed slice", "Slices saved so far (the title "
                    "shows the detector row).")

    def build_selection_rows(self, grid):
        self.spin_start = self.add_spin(
            grid, 0, "Start slice", 0, 1000000, 0,
            "First detector row to reconstruct.")
        self.spin_stop = self.add_spin(
            grid, 1, "Stop slice", -1, 1000000, -1,
            "Last detector row to reconstruct (included). 'Last': the last "
            "row. With binning, each slice averages 'binning' rows.")
        self.spin_stop.setSpecialValueText("Last")
        self.spin_chunk = self.add_spin(
            grid, 2, "Chunk", 1, 100000, 30,
            "Number of slices (of the binned data) processed together: "
            "read in one request, preprocessed in parallel and "
            "reconstructed in one call. Larger is faster but needs more "
            "memory.")
        self.spin_ncore = self.add_spin(
            grid, 3, "CPU cores", 0, 1024, 0,
            "CPU cores used in parallel. 'All': the cores available "
            "(SLURM_CPUS_PER_TASK on a cluster, else all but one).")
        self.spin_ncore.setSpecialValueText("All")
        memory_tip = ("Estimated memory of a chunk: the projection rows "
                      "read (float32), about 3 times this while "
                      "processing.")
        grid.addWidget(self.make_label("Memory", memory_tip), 4, 0)
        self.lbl_memory = QLabel("-")
        self.lbl_memory.setToolTip(memory_tip)
        grid.addWidget(self.lbl_memory, 4, 1)
        return 5
