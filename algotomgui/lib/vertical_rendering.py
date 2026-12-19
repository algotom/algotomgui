"""
Rendering of the Vertical reconstruction tab: the processing steps of
the slice reconstruction, with top/bottom cropping, binning 2 by default and
the vertical reconstruction options; the vertical slices on the right.
"""

import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
from algotomgui.lib.recon_rendering import (
    FewSlicesReconUI, algotom_tip, make_pair, make_split_row)

READING_NOTE = ("Vertical slices need all the projections: the whole data "
                "(rows top to bottom) are read, preprocessed and written to "
                "a temporary file (deleted after the run), which is then "
                "read again. This is costly in file reading: use binning "
                "and cropping (top, bottom, left, right) to reduce it.")


class VerticalReconUI(FewSlicesReconUI):
    """Vertical reconstruction (algotom vertrec)."""

    WORKFLOW = "vertical_slices"
    OUTPUT_TITLE = "Slices"
    SCRIPT_NAME = rutil.VERTICAL_SCRIPT
    RUN_PREFIX = core.VERTICAL_PREFIX
    DEFAULT_RING_METHODS = ("Normalization",)
    SLIDER_LABEL = ("Vertical slice", "Vertical slices of the last run (the "
                    "title shows their position).")

    def build_crop_group(self, panel, title):
        grid = super().build_crop_group(panel, title)
        self.spin_crop_top = self.make_spin(
            0, 100000, 0, "Rows cropped at the top (fewer rows to read).")
        self.spin_crop_bottom = self.make_spin(
            0, 100000, 0, "Rows cropped at the bottom (fewer rows to read).")
        grid.addWidget(self.make_label("Top", self.spin_crop_top.toolTip()),
                       1, 0)
        grid.addWidget(make_pair(self.spin_crop_top, "Bottom",
                                 self.spin_crop_bottom,
                                 self.spin_crop_bottom.toolTip()), 1, 1)
        return grid

    def build_downsampling_group(self, panel, title, angle_skip):
        super().build_downsampling_group(panel, title, angle_skip)
        self.spin_binning.setValue(2)
        self.spin_binning.setToolTip(
            "Binning factor of the projections (rows and columns), 2 by "
            "default: it reduces the temporary file and the reading. "
            + READING_NOTE)

    def build_recon_group(self, panel):
        grid = self.make_group(panel, "9. Vertical reconstruction")
        grid.parentWidget().setToolTip(READING_NOTE)

        def tip(name):
            return algotom_tip("rec.vertrec", "vertical_reconstruction_"
                               "multiple", name)

        self.edit_alpha = self.add_entry(grid, 0, "Orientation", "0.0",
                                         tip("alpha"))
        self.combo_ramp = self.add_combo(grid, 1, "Ramp filter",
                                         core.VERTICAL_RAMP_FILTERS,
                                         tip=tip("ramp_filter"))
        self.combo_vfilter = self.add_combo(grid, 2, "Filter",
                                            core.WINDOW_FILTERS,
                                            current="hann",
                                            tip=tip("filter_name"))
        self.check_vertical_log = self.make_check("Apply log", True,
                                                  tip("apply_log"))
        self.check_vertical_gpu = self.make_check(
            "Use GPU", True, "Use an Nvidia GPU if available (else the CPU).")
        grid.addWidget(make_split_row(None, self.check_vertical_log,
                                      self.check_vertical_gpu), 3, 0, 1, 2)

    def build_selection_rows(self, grid):
        position = ("Position of the vertical slices across the "
                    "reconstructed slice, in pixels of the uncropped, "
                    "full-size projection (a column for orientation 0).")
        self.spin_start = self.add_spin(grid, 0, "Start", 0, 1000000, 0,
                                        "First vertical slice. " + position)
        self.spin_stop = self.add_spin(
            grid, 1, "Stop", -1, 1000000, -1,
            "Last vertical slice (included); 'Last': the last column. "
            + position)
        self.spin_stop.setSpecialValueText("Last")
        self.spin_step = self.add_spin(
            grid, 2, "Step", 1, 1000000, 100,
            "Step between the vertical slices (full-size pixels). All the "
            "slices are reconstructed from one reading of the data.")
        self.spin_ncore = self.add_spin(
            grid, 3, "CPU cores", 0, 1024, 0,
            "CPU cores used in parallel. 'All': the cores available "
            "(SLURM_CPUS_PER_TASK on a cluster, else all but one).")
        self.spin_ncore.setSpecialValueText("All")
        return 4
