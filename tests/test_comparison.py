import gc
import os
import tempfile
import unittest
import weakref

import h5py
import numpy as np
import shiboken6
from PySide6.QtCore import QEvent, QPointF
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

import algotomgui.lib.utilities as util
from algotomgui.lib.interactions import BrowserTab
from algotomgui.lib.comparison_interactions import ComparisonViewer
# The user configuration is isolated (a temporary folder)
from test_few_slices import delete_widget


class ComparisonViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.folder = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        cls.paths = []
        for number in range(3):
            path = os.path.join(cls.folder.name, f"rec{number}.hdf")
            with h5py.File(path, "w") as file:
                file["entry/data/data"] = np.float32(
                    rng.random((5, 40, 40)) * (number + 1))
                file["entry/other"] = np.zeros((6, 40, 40), np.float32)
            cls.paths.append(path)
        cls.tifs = os.path.join(cls.folder.name, "tifs")
        os.makedirs(cls.tifs)
        for number in range(4):
            util.save_tif(os.path.join(cls.tifs, f"img_{number}.tif"),
                          np.float32(rng.random((40, 40))))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        self.tab = ComparisonViewer()
        self.tab.resize(1200, 800)
        self.tab.show()

    def tearDown(self):
        self.tab.clear_datasets()
        delete_widget(self.tab)

    def test_several_datasets_synchronized(self):
        tab = self.tab
        # Several files at once, and a folder of tif files
        tab.add_paths(self.paths + [self.tifs])
        self.assertEqual(len(tab.datasets), 4)
        self.assertEqual(tab.table.rowCount(), 4)
        # The shortest dataset gives the range
        self.assertEqual([d.panel.slider.spin.maximum()
                          for d in tab.datasets], [3, 3, 3, 3])
        tab.datasets[0].panel.slider.set_value(3)
        for dataset in tab.datasets:
            dataset.timer.stop()
            tab.show_dataset(dataset)
        self.assertEqual([d.index for d in tab.datasets], [3, 3, 3, 3])
        np.testing.assert_allclose(tab.datasets[2].image,
                                   tab.datasets[2].stack.image(3))
        self.assertEqual(len({d.levels for d in tab.datasets}), 1)
        # Profiles of all the images
        tab.on_image_click(tab.datasets[1], QPointF(5.0, 7.2), False)
        for number, dataset in enumerate(tab.datasets):
            np.testing.assert_allclose(
                tab.profile_curves[number].getData()[1], dataset.image[7])
        # One contrast for all
        tab.histogram.item.setLevels(0.1, 0.5)
        tab.levels_timer.stop()
        tab.apply_histogram_levels()
        self.assertEqual({d.levels for d in tab.datasets}, {(0.1, 0.5)})
        # One profile and one histogram shown when synchronizing (All by
        # default); the contrast still applies to all the images
        self.assertEqual(tab.combo_profile.currentText(), "All")
        self.assertEqual(tab.combo_histogram.currentText(), "All")
        self.assertFalse(tab.combo_profile.isHidden())
        self.assertFalse(tab.combo_histogram.isHidden())
        def plotted(curves):
            return [c.getData()[0] is not None and len(c.getData()[0]) > 0
                    for c in curves]

        tab.combo_profile.setCurrentIndex(2)
        tab.combo_histogram.setCurrentIndex(3)
        self.assertEqual(plotted(tab.profile_curves),
                         [False, True, False, False])
        self.assertEqual(plotted(tab.histogram_curves),
                         [False, False, True, False])
        tab.histogram.item.setLevels(0.2, 0.6)
        tab.levels_timer.stop()
        tab.apply_histogram_levels()
        self.assertEqual({d.levels for d in tab.datasets}, {(0.2, 0.6)})
        # Not synchronizing: a contrast per image, no Show list
        tab.check_sync.setChecked(False)
        self.assertTrue(tab.combo_histogram.isHidden())
        self.assertFalse(tab.combo_contrast.isHidden())
        tab.check_sync.setChecked(True)
        self.assertEqual(tab.combo_profile.currentText(), "All")

    def test_tif_file_alone(self):
        tab = self.tab
        path = os.path.join(self.tifs, "img_2.tif")
        tab.add_paths([path])
        dataset = tab.datasets[0]
        self.assertEqual(dataset.size, 1)
        self.assertEqual(dataset.path, os.path.abspath(path))
        tab.show_dataset(dataset)
        np.testing.assert_allclose(dataset.image, util.read_image(path))

    def test_independent_contrast_key_and_removal(self):
        tab = self.tab
        tab.add_paths(self.paths)
        tab.check_sync.setChecked(False)
        tab.combo_contrast.setCurrentIndex(2)
        tab.histogram.item.setLevels(0.2, 0.4)
        tab.levels_timer.stop()
        tab.apply_histogram_levels()
        self.assertEqual(tab.datasets[2].levels, (0.2, 0.4))
        self.assertNotEqual(tab.datasets[0].levels, (0.2, 0.4))
        # Another HDF dataset of the file
        tab.table.cellWidget(0, 2).setCurrentText("entry/other")
        self.assertEqual(tab.datasets[0].size, 6)
        # Removing renumbers the rest
        tab.table.cellWidget(1, 3).click()
        self.assertEqual(len(tab.datasets), 2)
        self.assertEqual([tab.table.item(r, 0).text() for r in range(2)],
                         ["1", "2"])

    def test_removed_dataset_is_freed(self):
        tab = self.tab
        tab.add_paths(self.paths[:2])
        dataset = weakref.ref(tab.datasets[1])
        timer = tab.datasets[1].timer
        tab.datasets[1].panel.slider.set_value(2)
        tab.remove_dataset(tab.datasets[1])
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        gc.collect()
        self.assertIsNone(dataset())
        self.assertFalse(shiboken6.isValid(timer))

    def test_mismatched_sizes_turn_synchronizing_off(self):
        path = os.path.join(self.folder.name, "big.hdf")
        with h5py.File(path, "w") as file:
            file["entry/data/data"] = np.zeros((3, 50, 60), np.float32)
        self.tab.add_paths([self.paths[0], path])
        self.assertFalse(self.tab.check_sync.isChecked())

    def test_file_being_written_is_skipped(self):
        """An HDF file of a running reconstruction is not opened (a
        reader's lock can make its writer fail); the user is told."""
        import json
        run = os.path.join(self.folder.name, "scan_00118",
                           "full_reconstruction_002")
        os.makedirs(run)
        path = os.path.join(run, "full_reconstruction.hdf")
        with h5py.File(path, "w") as file:
            file["entry/data/data"] = np.zeros((2, 4, 4), np.float32)
        record = os.path.join(run, "parameters.json")
        with open(record, "w") as file:
            json.dump({"status": "running"}, file)
        warnings = []
        original = QMessageBox.warning
        QMessageBox.warning = staticmethod(
            lambda *args, **kwargs: warnings.append(args[2]))
        try:
            self.tab.add_paths([path, self.paths[0]])
            self.assertEqual([d.path for d in self.tab.datasets],
                             [self.paths[0]])
            self.assertIn(os.path.join("scan_00118",
                                       "full_reconstruction_002",
                                       "full_reconstruction.hdf")
                          + ": still being written", warnings[0])
            # The run has ended: added
            with open(record, "w") as file:
                json.dump({"status": "completed"}, file)
            self.tab.add_paths([path])
            self.assertEqual(len(self.tab.datasets), 2)
        finally:
            QMessageBox.warning = original

    def test_at_most_eight_datasets(self):
        warnings = []
        original = QMessageBox.warning
        QMessageBox.warning = staticmethod(
            lambda *args, **kwargs: warnings.append(args[2]))
        try:
            self.tab.add_paths(self.paths * 3)
        finally:
            QMessageBox.warning = original
        self.assertEqual(len(self.tab.datasets), 8)
        self.assertIn("At most 8", warnings[0])

    def test_browser_adds_the_selection(self):
        browser = BrowserTab(self.folder.name)
        try:
            browser.load_in_viewer = lambda *args: None
            browser.compare_func = self.tab.add_paths
            menu = QMenu()
            selection = self.paths + [self.tifs]
            loads = browser.add_load_menu(menu, self.paths[0], selection)
            action = [a for a in loads if "Comparison" in a.text()][0]
            self.assertEqual(action.text(),
                             "Add 4 items to Comparison viewer")
            browser.handle_load_action(loads[action], self.paths[0])
            self.assertEqual([d.path for d in self.tab.datasets], selection)
        finally:
            browser.close()


if __name__ == "__main__":
    unittest.main()
