import json
import os
import sys
import tempfile
import threading
import time
import unittest

import h5py
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.recon_core as core
from algotomgui.lib.vertical_interactions import VerticalRecon
from test_few_slices import make_params, write_scan


class VerticalSliceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.folder = tempfile.TemporaryDirectory()
        cls.standard = write_scan(cls.folder.name, "scan_00001", 180.0, 96,
                                  47.5, 361)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def dispose(self, tab):
        # Delete the tab now, not at interpreter exit (after QApplication)
        tab.close()
        tab.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def params(self, output):
        params = make_params(self.standard, "standard",
                             os.path.join(self.folder.name, output),
                             binning=2)
        params["center"]["value"] = 47.5
        params.update(workflow="vertical_slices",
                      slices={"start": 0, "stop": -1, "step": 20},
                      reconstruction={"method": "vertical", "alpha": 0.0,
                                      "ramp_filter": "after",
                                      "filter_name": "hann",
                                      "apply_log": True, "gpu": False})
        return params

    def tmp_folder(self, run_folder):
        return os.path.join(run_folder, core.VERTICAL_TMP_FOLDER)

    def test_run_writes_slices_and_deletes_tmp(self):
        result = core.run_workflow(self.params("core"), progress=None)
        # Full-size columns 0, 20, ..., 80 (96 px wide)
        self.assertEqual(result["indices"], [0, 20, 40, 60, 80])
        with h5py.File(result["files"][0]) as file:
            # 8 rows binned by 2, 48 binned columns
            self.assertEqual(file[core.RECON_DATA_KEY].shape, (5, 4, 48))
        self.assertFalse(os.path.exists(
            self.tmp_folder(result["run_folder"])))

    def test_cancel_deletes_tmp(self):
        cancel = threading.Event()

        def progress(text):
            if "preprocessed" in text:
                cancel.set()

        with self.assertRaises(core.Cancelled):
            core.run_workflow(self.params("cancel"), progress=progress,
                              cancel_event=cancel)
        base = os.path.join(self.folder.name, "cancel")
        run_folder = [os.path.join(root, name)
                      for root, dirs, _ in os.walk(base) for name in dirs
                      if name.startswith(core.VERTICAL_PREFIX)][0]
        self.assertFalse(os.path.exists(self.tmp_folder(run_folder)))
        with open(os.path.join(run_folder, "parameters.json")) as file:
            self.assertEqual(json.load(file)["status"], "cancelled")

    def test_tab_configuration_and_run(self):
        tab = VerticalRecon()
        try:
            self.assertEqual(tab.spin_binning.value(), 2)
            tab.set_input("metadata", self.standard["metadata"])
            tab.set_input("flat", self.standard["flat"])
            tab.check_vertical_gpu.setChecked(False)
            tab.spin_crop_top.setValue(2)
            tab.spin_step.setValue(30)
            rutil.set_settings(
                output_base=os.path.join(self.folder.name, "gui"))
            params = tab.collect_params()
            self.assertEqual(params["workflow"], "vertical_slices")
            self.assertEqual(params["cropping"]["top"], 2)
            other = VerticalRecon()
            try:
                other.apply_params(json.loads(json.dumps(params)))
                self.assertEqual(other.collect_params(), params)
            finally:
                self.dispose(other)
            tab.run_reconstruction()
            while tab.is_busy():
                self.app.processEvents()
                time.sleep(0.02)
            self.assertIn("completed", tab.lbl_output.text())
            self.assertEqual(tab.result["indices"], [0, 30, 60, 90])
            self.assertIn(core.VERTICAL_HDF_NAME, os.listdir(tab.run_folder))
            self.assertFalse(os.path.exists(self.tmp_folder(tab.run_folder)))
            tab.combo_scan.setCurrentIndex(1)
            with self.assertRaises(ValueError):
                tab.collect_params()
        finally:
            self.dispose(tab)


if __name__ == "__main__":
    unittest.main()
