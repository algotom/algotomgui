import json
import os
import sys
import tempfile
import time
import unittest

import h5py
import numpy as np
from PySide6.QtWidgets import QApplication

import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.recon_core as core
from algotomgui.lib.full_interactions import FullRecon
from test_few_slices import make_params, write_scan


class FullReconstructionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.folder = tempfile.TemporaryDirectory()
        root = cls.folder.name
        cls.standard = write_scan(root, "scan_00001", 180.0, 96, 47.5, 361)
        cls.half = write_scan(root, "scan_00002", 360.0, 120, 100.0, 721)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def params(self, paths, scan_type, axis, binning):
        params = make_params(paths, scan_type,
                             os.path.join(self.folder.name, "out"),
                             binning=binning)
        # DFI: deterministic (the CPU FBP of algotom varies between runs)
        params["reconstruction"] = {"method": "DFI"}
        params["center"]["value"] = axis
        return params

    def test_chunks_match_slice_reconstruction(self):
        for paths, scan_type, axis, binning in (
                (self.standard, "standard", 47.5, 2),
                (self.half, "360", 100.0, 1)):
            params = self.params(paths, scan_type, axis, binning)
            # 3 slices per chunk: the last chunk is smaller
            full = dict(params, workflow="full_reconstruction",
                        slices={"start": 1, "stop": -1},
                        chunk={"size": 3, "ncore": 2})
            result = core.run_workflow(full, progress=None)
            with h5py.File(result["files"][0]) as file:
                data = file[core.RECON_DATA_KEY][()]
                rows = [int(r) for r in file[core.RECON_INDEX_KEY][()]]
            # Whole groups of binning rows only
            self.assertEqual(rows, list(range(1, 8 - binning + 1, binning)))
            for number, row in enumerate(rows):
                # The slice of rows row..row + binning - 1
                middle = row + binning // 2
                single = core.run_few_slices(dict(params, slices={
                    "start": middle, "stop": middle, "step": 1}),
                    progress=None)
                np.testing.assert_allclose(
                    data[number], core.read_slice(single, 0), rtol=1e-4,
                    atol=1e-6)

    def test_missing_projection_rows_are_fixed(self):
        slab = np.ones((4, 2, 5), np.float32)
        slab[:, 0] *= np.arange(1, 5)[:, None]
        slab[2, 0] = 0
        slab[0, 1] = 0
        fixed = core.fix_zero_rows(slab.copy())
        np.testing.assert_allclose(fixed[2, 0], slab[1, 0])
        np.testing.assert_allclose(fixed[0, 1], slab[1, 1])

    def test_tab_configuration_and_run(self):
        tab = FullRecon()
        try:
            tab.set_input("metadata", self.standard["metadata"])
            tab.set_input("flat", self.standard["flat"])
            tab.check_gpu.setChecked(False)
            tab.spin_chunk.setValue(4)
            tab.spin_ncore.setValue(2)
            tab.spin_stop.setValue(5)
            self.assertIn("6 slices", tab.lbl_memory.text())
            rutil.set_settings(
                output_base=os.path.join(self.folder.name, "gui"))
            params = tab.collect_params()
            self.assertEqual(params["workflow"], "full_reconstruction")
            self.assertEqual(params["chunk"], {"size": 4, "ncore": 2})
            other = FullRecon()
            try:
                other.apply_params(json.loads(json.dumps(params)))
                self.assertEqual(other.collect_params(), params)
            finally:
                other.close()
            tab.run_reconstruction()
            while tab.is_busy():
                self.app.processEvents()
                time.sleep(0.02)
            self.assertEqual(tab.result["indices"], [0, 1, 2, 3, 4, 5])
            self.assertIn("completed", tab.lbl_output.text())
            self.assertEqual(os.path.basename(tab.run_folder),
                             "full_reconstruction_001")
            self.assertIn(core.FULL_HDF_NAME, os.listdir(tab.run_folder))
        finally:
            tab.close()


if __name__ == "__main__":
    unittest.main()
