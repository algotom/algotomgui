import gc
import json
import os
import sys
import tempfile
import time
import unittest

import h5py
import numpy as np
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QMenu

import algotom.io.loadersaver as losa
import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.recon_core as core
import algotomgui.lib.utilities as util
from algotomgui.lib.interactions import BrowserTab
from algotomgui.lib.reduction_interactions import DataReduction
# The user's configuration is not used (test_few_slices sets its path)
import test_few_slices  # noqa: F401


class DataReductionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.folder = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        cls.volumes, cls.paths = [], []
        for number in range(2):
            volume = np.float32(rng.random((12, 20, 24)) * (number + 1)
                                - 0.5)
            path = os.path.join(cls.folder.name, f"scan_{number}",
                                "full_reconstruction_001",
                                "full_reconstruction.hdf")
            os.makedirs(os.path.dirname(path))
            with h5py.File(path, "w") as file:
                file["entry/data/data"] = volume
            cls.volumes.append(volume)
            cls.paths.append(path)
        cls.tifs = os.path.join(cls.folder.name, "tifs")
        os.makedirs(cls.tifs)
        for index, image in enumerate(cls.volumes[0]):
            losa.save_image(os.path.join(cls.tifs, f"rec_{index:05d}.tif"),
                            image)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def tearDown(self):
        # Qt objects left by the test are freed now, in the GUI thread (not
        # later by a collection in a worker thread of another test)
        gc.collect()

    def params(self, output, fmt="tif", **steps):
        return {"workflow": "data_reduction",
                "datasets": [{"path": self.paths[0],
                              "key": "entry/data/data"},
                             {"path": self.tifs, "key": ""}],
                "cropping": {"axis0": [1, 1], "axis1": [2, 2],
                             "axis2": [0, 4]},
                "rescaling": steps.get("rescaling",
                                       {"nbit": 8, "minmax": [-0.5, 1.5]}),
                "downsampling": {"factor": steps.get("factor", 1)},
                "reslicing": {"axis": steps.get("axis", 0), "rotate": 0.0},
                "output": {"base_folder": os.path.join(self.folder.name,
                                                       output),
                           "format": fmt, "run_folder": ""}}

    @staticmethod
    def leftover_folders(run_folder):
        return [name for _, dirs, _ in os.walk(run_folder) for name in dirs
                if name == core.REDUCTION_TMP_FOLDER]

    def test_output_names_tell_datasets_apart(self):
        self.assertEqual(core.reduction_names(self.paths + [self.tifs]),
                         ["scan_0_full_reconstruction",
                          "scan_1_full_reconstruction", "tifs"])
        self.assertEqual(core.reduction_names(["/a/x/v.hdf", "/a/x/v.hdf"]),
                         ["x_v", "x_v_2"])
        # The scan name is always in the output name; runs of one scan are
        # told apart by their run folders
        base = "/b/scan_00001/full_reconstruction_00"
        self.assertEqual(
            core.reduction_names([base + "1/full_reconstruction.hdf"]),
            ["scan_00001_full_reconstruction"])
        self.assertEqual(
            core.reduction_names([base + "1/full_reconstruction.hdf",
                                  base + "2/full_reconstruction.hdf"]),
            ["scan_00001_full_reconstruction_001_full_reconstruction",
             "scan_00001_full_reconstruction_002_full_reconstruction"])

    def test_global_rescaling_of_hdf_and_tif_inputs(self):
        result = core.run_workflow(self.params("rescale"), progress=None)
        expected = np.clip(self.volumes[0][1:11, 2:18, 0:20], -0.5, 1.5)
        expected = np.uint8(np.clip((expected + 0.5) / 2.0 * 255, 0, 255))
        for item in result["results"]:
            self.assertEqual(item["status"], "done")
            files = sorted(os.listdir(item["output"]))
            data = np.asarray([losa.load_image(
                os.path.join(item["output"], name)) for name in files])
            np.testing.assert_array_equal(data, expected)

    def test_downsampling_and_reslicing(self):
        result = core.run_workflow(self.params("reslice", "hdf", factor=2,
                                               axis=2), progress=None)
        for item in result["results"]:
            with h5py.File(item["output"], "r") as file:
                data = file["entry/data"]
                # (10, 16, 20) cropped, (5, 8, 10) downsampled, resliced
                # along axis 2
                self.assertEqual(data.shape, (10, 5, 8))
                self.assertEqual(data.dtype, np.uint8)
        self.assertEqual(sorted(os.listdir(result["run_folder"])),
                         ["parameters.json",
                          "scan_0_full_reconstruction.hdf", "tifs.hdf"])

    def test_mhd_output(self):
        # Cropped (HDF and tif inputs) and rescaled to 8-bit with the global
        # min/max, through a temporary float32 file
        params = self.params("mhd", "mhd")
        params["output"]["mhd"] = {"nbit": 8, "spacing": [0.5, 0.5, 2.0],
                                   "block_size": 3, "skip": 1}
        result = core.run_workflow(params, progress=None)
        expected = np.clip(self.volumes[0][1:11, 2:18, 0:20], -0.5, 1.5)
        expected = np.uint8(np.clip((expected + 0.5) / 2.0 * 255, 0, 255))
        for item in result["results"]:
            self.assertEqual(item["status"], "done")
            self.assertTrue(item["output"].endswith(".mhd"))
            with open(item["output"]) as file:
                header = file.read()
            self.assertIn("DimSize = 20 16 10", header)
            self.assertIn("ElementSpacing = 0.5 0.5 2", header)
            self.assertIn("ElementType = MET_UCHAR", header)
            stack = util.TomoStack(item["output"])
            np.testing.assert_allclose(
                np.asarray([stack.image(n) for n in range(len(stack))]),
                expected, atol=1)
            stack.close()
        self.assertEqual(sorted(os.listdir(result["run_folder"])),
                         ["parameters.json",
                          "scan_0_full_reconstruction.mhd",
                          "scan_0_full_reconstruction.raw", "tifs.mhd",
                          "tifs.raw"])
        # A float32 HDF volume, no step: exported directly, to 16-bit by
        # default (whatever the data type of the rescaling), with its own
        # min/max; no 'nothing to do'
        params = self.params("mhd16", "mhd", rescaling={"nbit": 32})
        params["datasets"] = params["datasets"][:1]
        params["cropping"] = {}
        params["output"]["mhd"] = {"skip": 1}
        result = core.run_workflow(params, progress=None)
        path = result["results"][0]["output"]
        with open(path) as file:
            self.assertIn("ElementType = MET_USHORT", file.read())
        volume = self.volumes[0]
        low, high = volume.min(), volume.max()
        stack = util.TomoStack(path)
        np.testing.assert_allclose(
            stack.image(5), (volume[5] - low) / (high - low) * 65535,
            atol=1.5)
        stack.close()

    def test_nothing_to_do(self):
        params = self.params("none", rescaling={"nbit": 32})
        params["cropping"] = {}
        with self.assertRaises(ValueError):
            core.run_workflow(params, progress=None)

    def test_interrupted_reslicing_leaves_no_temporary_folder(self):
        original = core.post.reslice_dataset

        def interrupted(input_, output, **kwargs):
            # As algotom: an intermediate file next to the output
            os.makedirs(os.path.join(os.path.splitext(output)[0], "tmp_"))
            raise KeyboardInterrupt

        core.post.reslice_dataset = interrupted
        try:
            params = self.params("stop", "hdf", factor=2, axis=1)
            with self.assertRaises(KeyboardInterrupt):
                core.run_workflow(params, progress=None)
        finally:
            core.post.reslice_dataset = original
        base = params["output"]["base_folder"]
        run_folder = os.path.join(base, os.listdir(base)[0])
        self.assertEqual(sorted(os.listdir(run_folder)), ["parameters.json"])
        with open(os.path.join(run_folder, "parameters.json")) as file:
            record = json.load(file)
        self.assertEqual(record["status"], "cancelled")
        self.assertEqual([r["status"] for r in record["results"]],
                         ["cancelled", "pending"])

    def test_statistics(self):
        crop = (1, 1, 2, 2, 0, 4)
        stats = [core.dataset_statistics(path, "entry/data/data",
                                         (0, 100), 1, False, crop)
                 for path in self.paths]
        volumes = [v[1:11, 2:18, 0:20] for v in self.volumes]
        self.assertAlmostEqual(stats[1]["max"], float(volumes[1].max()),
                               places=5)
        total = core.global_statistics(stats)
        self.assertAlmostEqual(total["min"], min(float(v.min())
                                                 for v in volumes), places=5)
        self.assertAlmostEqual(total["max"], float(volumes[1].max()),
                               places=5)

    def dispose(self, widget):
        widget.close()
        widget.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def wait(self, tab):
        while tab.is_busy():
            self.app.processEvents()
            time.sleep(0.02)

    def test_tab_statistics_configuration_and_run(self):
        tab = DataReduction()
        try:
            tab.add_paths(self.paths)
            tab.crop_spins[0][0].setValue(1)
            tab.spin_skip.setValue(1)
            tab.get_statistics()
            self.wait(tab)
            # Two datasets and the Global row
            self.assertEqual(tab.stats_table.rowCount(), 3)
            # A click selects that value only
            tab.stats_table.setCurrentCell(1, 2)
            self.assertEqual(
                [(i.row(), i.column())
                 for i in tab.stats_table.selectedIndexes()], [(1, 2)])
            tab.use_statistics()
            self.assertTrue(tab.check_global.isChecked())
            # Statistics of another cropping are cleared
            tab.crop_spins[0][0].setValue(2)
            self.assertEqual(tab.stats_table.rowCount(), 0)
            self.assertIsNone(tab.statistics)
            self.assertFalse(tab.btn_use_stats.isEnabled())
            tab.crop_spins[0][0].setValue(1)
            self.assertAlmostEqual(float(tab.edit_max.text()),
                                   float(self.volumes[1][1:].max()), places=4)
            tab.spin_factor.setValue(2)
            rutil.set_settings(
                output_base=os.path.join(self.folder.name, "gui"))
            # MHD output: its options are shown for this format only, its
            # Scale (16-bit by default) replaces the data type
            self.assertTrue(tab.combo_mhd_nbit.isHidden())
            tab.combo_format.setCurrentText("mhd")
            self.assertFalse(tab.combo_mhd_nbit.isHidden())
            self.assertFalse(tab.combo_nbit.isEnabled())
            tab.edit_spacing[2].setText("2.5")
            params = tab.collect_params()
            self.assertEqual(params["output"]["mhd"],
                             {"nbit": 16, "spacing": [1.0, 1.0, 2.5],
                              "block_size": 8,
                              "skip": 10})
            other = DataReduction()
            try:
                other.apply_params(json.loads(json.dumps(params)))
                self.assertEqual(other.collect_params(), params)
            finally:
                self.dispose(other)
            tab.run_reduction()
            self.wait(tab)
            self.assertIn("completed", tab.lbl_output.text())
            self.assertEqual([tab.table.item(r, 5).text() for r in range(2)],
                             ["done", "done"])
            tab.combo_view.setCurrentText("Output")
            self.assertEqual(tab.p_img.image_item.raw_data.shape, (10, 12))
        finally:
            self.dispose(tab)

    def test_dataset_picker(self):
        from PySide6.QtWidgets import QDialog
        import algotomgui.lib.dataset_picker as picker
        root = os.path.join(self.folder.name, "picker")
        for scan in (1, 2):
            folder = os.path.join(root, f"scan_{scan:05d}",
                                  "full_reconstruction_001")
            os.makedirs(folder)
            with h5py.File(os.path.join(folder, "full_reconstruction.hdf"),
                           "w") as file:
                file["entry/data/data"] = self.volumes[0]
        empty = os.path.join(root, "empty")
        os.makedirs(empty)
        tif = os.path.join(self.tifs, "rec_00001.tif")
        # A tif file: its folder; a folder without tif files is ignored
        self.assertEqual(picker.datasets_of([tif, tif, empty],
                                            picker.VOLUMES),
                         ([self.tifs], [empty]))
        self.assertEqual(picker.datasets_of([tif], picker.IMAGES)[0], [tif])
        by_name = [os.path.join(root, f"scan_{scan:05d}",
                                "full_reconstruction_001",
                                "full_reconstruction.hdf") for scan in (1, 2)]
        tab = DataReduction()
        try:
            tab.remember_folder("data", root)

            def run(dialog):
                # Expand all: the folders and their sub-folders (files
                # shown); Collapse all
                dialog.expand_all()
                self.assertEqual(dialog.tree.topLevelItem(0).text(0),
                                 "empty")
                scan = dialog.tree.topLevelItem(1)
                self.assertTrue(scan.isExpanded())
                self.assertTrue(scan.child(0).isExpanded())
                self.assertEqual(scan.child(0).child(0).text(0),
                                 "full_reconstruction.hdf")
                dialog.collapse_all()
                self.assertFalse(scan.isExpanded())
                # Items of different folders (as Ctrl+click), expanded
                dialog.select_paths(by_name)
                self.assertIn("2 dataset(s) selected",
                              dialog.lbl_count.text())
                dialog.set_root(self.folder.name)
                dialog.select_paths(by_name + [tif])
                return QDialog.Accepted

            tab.exec_picker = run
            tab.browse_datasets()
            self.assertEqual([d.path for d in tab.datasets],
                             by_name + [self.tifs])
        finally:
            tab.clear_datasets()
            self.dispose(tab)

    def test_batch_add_by_scan_numbers(self):
        """Batch add: the latest full reconstruction of each scan (HDF,
        else its tif folder); scans without one are skipped and reported
        in the window."""
        from PySide6.QtWidgets import QDialog
        import algotomgui.lib.reduction_batch as rbatch
        base = os.path.join(self.folder.name, "tomography", "processed")
        expected = {}
        for scan, run, kind in ((75, 1, "hdf"), (75, 2, "hdf"),
                                (75, 3, "running"), (76, 1, "tif"),
                                (76, 2, None)):
            folder = os.path.join(base, f"scan_{scan:05d}",
                                  f"full_reconstruction_{run:03d}")
            os.makedirs(folder)
            if kind == "hdf":
                path = os.path.join(folder, "full_reconstruction.hdf")
                with h5py.File(path, "w") as file:
                    file["entry/data/data"] = self.volumes[0]
                expected[scan] = path
            elif kind == "running":
                # Still being written: its record says so (not usable,
                # and not to be opened)
                running = os.path.join(folder, "full_reconstruction.hdf")
                with h5py.File(running, "w") as file:
                    file["entry/data/data"] = self.volumes[0]
                with open(os.path.join(folder, "parameters.json"),
                          "w") as file:
                    json.dump({"status": "running"}, file)
            elif kind == "tif":
                for index, image in enumerate(self.volumes[1]):
                    losa.save_image(os.path.join(
                        folder, f"rec_{index:05d}.tif"), image)
                expected[scan] = folder
        # Another kind of run only
        os.makedirs(os.path.join(base, "scan_00078", "few_slices_001"))
        util.APP_BASE_FOLDER = self.folder.name
        tab = DataReduction()
        try:
            def run(dialog):
                # The Data browser's <base>/tomography/processed
                self.assertEqual(dialog.base_folder(), base)
                dialog.edit_scans.setText("75-78")
                dialog.btn_scans.click()
                self.assertEqual(dialog.paths(), [expected[75],
                                                  expected[76]])
                status = dialog.lbl_status.text()
                self.assertIn("2 scan(s) added: 75, 76.", status)
                self.assertIn("skipped: 77, 78.", status)
                self.assertIn("Still being written, skipped: 75: "
                              "full_reconstruction_003, "
                              "full_reconstruction_002 used.", status)
                dialog.edit_scans.setText("76")
                dialog.add_scans()
                self.assertIn("Already listed: 76.",
                              dialog.lbl_status.text())
                self.assertEqual(len(dialog.paths()), 2)
                dialog.edit_scans.setText("7a")
                dialog.add_scans()
                self.assertIn("not a scan number", dialog.lbl_status.text())
                return QDialog.Accepted

            tab.exec_batch = run
            tab.btn_batch_add.click()
            self.assertEqual([d.path for d in tab.datasets],
                             [expected[75], expected[76]])
            self.assertEqual(tab.datasets[0].key, "entry/data/data")
            self.assertEqual(
                (util.load_config() or {}).get(rbatch.FOLDER_KEY), base)

            def again(dialog):
                # Scans already in the tab are not added twice; Cancel
                dialog.edit_scans.setText("75")
                dialog.add_scans()
                self.assertEqual(dialog.paths(), [])
                self.assertIn("Already listed: 75.",
                              dialog.lbl_status.text())
                return QDialog.Rejected

            tab.exec_batch = again
            tab.batch_add()
            self.assertEqual(len(tab.datasets), 2)
            # Added otherwise (Add..., Data browser): refused too
            from unittest import mock
            warned = []
            with mock.patch("algotomgui.lib.reduction_interactions."
                            "QMessageBox.warning",
                            lambda *a: warned.append(a[2])):
                tab.add_paths([running])
            self.assertEqual(len(tab.datasets), 2)
            self.assertIn(os.path.join("scan_00075",
                                       "full_reconstruction_003",
                                       "full_reconstruction.hdf")
                          + ": still being written, skipped", warned[0])
        finally:
            util.APP_BASE_FOLDER = None
            tab.clear_datasets()
            self.dispose(tab)

    def test_browser_adds_the_selection(self):
        browser = BrowserTab(self.folder.name)
        tab = DataReduction()
        try:
            browser.load_in_viewer = lambda *args: None
            browser.reduce_func = tab.add_paths
            menu = QMenu()
            selection = self.paths + [self.tifs]
            loads = browser.add_load_menu(menu, self.paths[0], selection)
            action = [a for a in loads if "Data reduction" in a.text()][0]
            self.assertEqual(action.text(), "Add 3 items to Data reduction")
            browser.handle_load_action(loads[action], self.paths[0])
            self.assertEqual([d.path for d in tab.datasets], selection)
        finally:
            self.dispose(tab)
            self.dispose(browser)


if __name__ == "__main__":
    unittest.main()
