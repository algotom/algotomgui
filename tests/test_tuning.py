import json
import os
import sys
import tempfile
import time
import unittest

import h5py
import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.recon_core as core
import algotomgui.lib.rendering as ren
from algotomgui.lib.tuning_interactions import ParameterTuning
from test_few_slices import make_params, write_scan


class ParameterTuningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.folder = tempfile.TemporaryDirectory()
        cls.paths = write_scan(cls.folder.name, "scan_00001", 180.0, 96,
                               47.5, 361)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_one_result_per_value(self):
        params = make_params(self.paths, "standard",
                             os.path.join(self.folder.name, "core"))
        # DFI: deterministic (the CPU FBP of algotom varies between runs)
        params["reconstruction"] = {"method": "DFI"}
        params.update(workflow="parameter_tuning", tuning={
            "slice_index": 3, "parameter": "phase_filter.ratio",
            "values": ["100", "300"]})
        result = core.run_workflow(params, progress=None)
        self.assertEqual(os.path.basename(result["run_folder"]),
                         "parameter_tuning_001")
        with h5py.File(result["files"][0]) as file:
            data = file[core.RECON_DATA_KEY][()]
            labels = [v.decode() for v in file[core.TUNING_VALUES_KEY][()]]
        self.assertEqual(labels, ["100", "300"])
        self.assertEqual(data.shape, (2, 96, 96))
        # Each value gives its own result, as a direct run with it
        self.assertFalse(np.allclose(data[0], data[1]))
        single = core.apply_tuning(params, "phase_filter.ratio", 300.0)
        single.pop("workflow")
        single.update(slices={"start": 3, "stop": 3, "step": 1},
                      output=dict(params["output"], format="tif"))
        expected = core.run_few_slices(single, progress=None)
        np.testing.assert_allclose(
            data[1], core.read_slice(expected, 0), rtol=1e-4, atol=1e-5)
        with open(os.path.join(result["run_folder"],
                               core.RECON_PARAMS_JSON)) as file:
            record = json.load(file)
        self.assertEqual(record["tuning"]["values"], [100.0, 300.0])
        self.assertEqual(record["tuning"]["slice_index_used"], 3)

    def test_targets_values_configuration_and_run(self):
        tab = ParameterTuning()
        try:
            self.assertEqual(tab.combo_param.currentData(),
                             "phase_filter.ratio")
            tab.set_input("metadata", self.paths["metadata"])
            tab.set_input("flat", self.paths["flat"])
            tab.check_gpu.setChecked(False)
            # The targets follow the ring removal list
            tab.ring_list.list.clear()
            tab.ring_list.add_method("Sorting")
            keys = [tab.combo_param.itemData(i)
                    for i in range(tab.combo_param.count())]
            self.assertIn("ring_removal.0.size", keys)
            self.assertNotIn("ring_removal.0.snr", keys)
            tab.combo_param.setCurrentIndex(
                tab.combo_param.findData("ring_removal.0.size"))
            self.assertFalse(tab.btn_add_option.isEnabled())
            # Values are kept per parameter
            tab.edit_values.setText("5, 9")
            tab.combo_param.setCurrentIndex(
                tab.combo_param.findData("phase_filter.ratio"))
            self.assertEqual(tab.edit_values.text(), "")
            tab.combo_param.setCurrentIndex(
                tab.combo_param.findData("ring_removal.0.size"))
            self.assertEqual(tab.edit_values.text(), "5, 9")
            # The mouse wheel doesn't change a drop list
            guard = ren.WheelGuard()
            self.app.installEventFilter(guard)
            try:
                index = tab.combo_param.currentIndex()
                event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(),
                                    QPoint(0, -120), Qt.NoButton,
                                    Qt.NoModifier, Qt.NoScrollPhase, False)
                tab.combo_param.setFocus()
                QApplication.sendEvent(tab.combo_param, event)
                self.assertEqual(tab.combo_param.currentIndex(), index)
            finally:
                self.app.removeEventFilter(guard)
            tab.edit_values.setText("11, 21, 2.5")
            rutil.set_settings(
                output_base=os.path.join(self.folder.name, "gui"))
            with self.assertRaises(ValueError):
                tab.collect_params()
            tab.edit_values.setText("11, 21, 31")
            params = tab.collect_params()
            self.assertEqual(params["tuning"]["values"], [11, 21, 31])
            other = ParameterTuning()
            try:
                other.apply_params(json.loads(json.dumps(params)))
                self.assertEqual(other.collect_params(), params)
            finally:
                other.close()
            tab.run_reconstruction()
            while tab.is_busy():
                self.app.processEvents()
                time.sleep(0.02)
            self.assertEqual(tab.result["indices"], [0, 1, 2])
            self.assertIn("completed", tab.lbl_output.text())
            tab.slider_index.set_value(1)
            self.assertIn("Ring removal 1 (Sorting): size = 21",
                          tab.p_img.titleLabel.text)
        finally:
            tab.close()


if __name__ == "__main__":
    unittest.main()
