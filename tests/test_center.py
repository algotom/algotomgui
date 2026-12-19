import os
import tempfile
import time
import unittest
from unittest import mock

import csv
import h5py
import json
import numpy as np
from PySide6.QtWidgets import QApplication, QLineEdit, QMessageBox

import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.recon_core as core
import algotomgui.lib.utilities as util
from algotomgui.lib.center_interactions import CenterFinder
from algotomgui.lib.recon_interactions import FewSlicesRecon
from test_few_slices import close_gui, delete_widget, write_scan


class CenterFinderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.folder = tempfile.TemporaryDirectory()
        # Standard scan: rotation axis at 50; half-acquisition: at 100 of
        # 120 columns
        cls.standard = write_scan(cls.folder.name, "scan_std", 180.0, 96,
                                  50.0, 361)
        cls.half = write_scan(cls.folder.name, "scan_half", 360.0, 120,
                              100.0, 721)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        self.tab = CenterFinder()

    def tearDown(self):
        for data in self.tab.loaded_datasets():
            data.close()
        delete_widget(self.tab)

    def wait(self):
        while self.tab.is_busy():
            self.app.processEvents()
            time.sleep(0.02)
        for _ in range(5):
            self.app.processEvents()

    def set_inputs(self, paths, half):
        self.tab.set_input("metadata", paths["metadata"])
        self.tab.set_input("flat", paths["flat"])
        self.tab.combo_scan.setCurrentIndex(int(half))

    def align(self, method, center):
        """Show the alignment of a method, then type the true center."""
        tab = self.tab
        tab.combo_center_method.setCurrentText(method)
        tab.show_alignment()
        self.wait()
        tab.edit_center.setText(f"{center}")
        tab.on_center_edited()
        return tab.align_view

    def test_standard_projection_and_sinogram(self):
        self.set_inputs(self.standard, half=False)
        view = self.align("Projection", 50.0)
        # Shift = 2 x center - (width - 1)
        self.assertEqual(view.shift(), 5)
        self.assertEqual(view.layout_kind, "side")
        self.assertEqual(view.combo_mode.currentText(), "Difference")
        np.testing.assert_allclose(
            view.second, np.fliplr(self.tab.source.projection(360)))
        view = self.align("Sinogram", 50.0)
        self.assertEqual(view.layout_kind, "stack")
        self.assertEqual(view.first.shape, (361, 96))
        # The slider moves the center by half a pixel per step
        view.set_shift(7)
        self.assertEqual(self.tab.edit_center.text(), "51.00")

    def test_projection_rows_cropped(self):
        self.set_inputs(self.standard, half=False)
        tab = self.tab
        tab.show()
        for step in tab.step_groups:  # collapsed at start
            step.set_expanded(True)
        tab.spin_crop_top.setValue(2)
        tab.spin_crop_bottom.setValue(3)
        view = self.align("Projection", 50.0)
        self.assertTrue(tab.spin_crop_top.isVisible())
        # 8 rows - 2 - 3; the center (horizontal) is unchanged
        self.assertEqual(view.first.shape, (3, 96))
        self.assertEqual(view.shift(), 5)
        np.testing.assert_allclose(view.first,
                                   tab.source.projection(0)[2:5])
        # Rows are not cropped for sinograms: the fields are hidden
        tab.combo_center_method.setCurrentText("Sinogram")
        self.assertFalse(tab.spin_crop_top.isVisible())

    def test_line_profile_of_both_aligned_images(self):
        from PySide6.QtCore import QPointF
        self.set_inputs(self.standard, half=False)
        view = self.align("Projection", 50.0)
        tab = self.tab
        tab.show_profile()
        tool = tab.profile_tools[0]
        tool.on_click(None, QPointF(10.0, 3.2))
        first, second = (item.getData() for item in tool.items)
        np.testing.assert_allclose(first[1], view.first[3])
        # Image 2 is drawn shifted
        np.testing.assert_allclose(second[0], np.arange(96) + view.shift())
        np.testing.assert_allclose(second[1], view.second[3])
        # Its window follows the shown view
        tab.combo_center_method.setCurrentText("Slice")
        self.assertFalse(tool.dialog.isVisible())
        self.assertTrue(tab.profile_tools[1].dialog.isVisible())
        tab.profile_tools[1].close()

    def test_half_acquisition_with_binning(self):
        self.set_inputs(self.half, half=True)
        self.tab.spin_binning.setValue(2)
        view = self.align("Sinogram", 100.0)
        self.assertEqual(view.layout_kind, "side")
        # Two halves of 360 rows, 60 binned columns
        self.assertEqual(view.first.shape, (360, 60))
        self.assertEqual(view.shift(), round(core.shift_from_center(
            60, (100.0 - 0.5) / 2)))

    def test_slices_at_centers_and_send(self):
        self.set_inputs(self.standard, half=False)
        tab = self.tab
        tab.combo_center_method.setCurrentText("Slice")
        tab.edit_center_start.setText("48")
        tab.edit_center_stop.setText("52")
        tab.edit_center_step.setText("1")
        tab.check_gpu.setChecked(False)
        rutil.set_settings(output_base=os.path.join(self.folder.name, "out"))
        tab.reconstruct_slices()
        self.wait()
        slices = tab.slices
        centers = slices["centers"]
        self.assertEqual(slices["row"], 4)
        self.assertEqual(slices["centers"], [48.0, 49.0, 50.0, 51.0, 52.0])
        self.assertEqual(slices["numbers"], [0, 1, 2, 3, 4])
        self.assertEqual(tab.p_slice.image_item.raw_data.shape, (96, 96))
        # The script's output is shown, the latest slice is selected
        self.assertIn("Done 5/5", tab.text_log.toPlainText())
        self.assertEqual(tab.slider_center.value(), 4)
        self.assertTrue(tab.btn_reconstruct.isEnabled())
        self.assertFalse(tab.btn_stop.isEnabled())
        folder = tab.output_folder
        self.assertEqual(os.path.basename(folder), "find_center_001")
        with h5py.File(os.path.join(folder, core.CENTER_HDF_NAME)) as file:
            np.testing.assert_allclose(file[core.CENTER_KEY][()], centers)
            self.assertEqual(file[core.RECON_DATA_KEY].shape, (5, 96, 96))
            record = json.loads(file[core.RECON_PARAMS_KEY].attrs["json"])
        self.assertEqual(record["centers"], centers)
        self.assertEqual(record["slice_index"], 4)
        self.assertEqual(record["reconstruction"]["method"], "FBP")
        tab.combo_format.setCurrentText("tif")
        tab.reconstruct_slices()
        self.wait()
        self.assertEqual(os.path.basename(tab.output_folder),
                         "find_center_002")
        self.assertEqual(len([n for n in os.listdir(tab.output_folder)
                              if n.endswith(".tif")]), 5)
        tab.slider_center.set_value(2)
        tab.use_slice_center()
        self.assertEqual(tab.edit_center.text(), "50.00")
        sent = []
        tab.send_center_func = sent.append
        tab.send_center()
        self.assertEqual(sent, [50.0])

    def test_vertical_slices_at_centers(self):
        """Vertical slice method: the projections read a chunk at a time,
        one vertical slice per center (hdf), sharpest at the true center."""
        self.set_inputs(self.standard, half=False)
        tab = self.tab
        tab.combo_center_method.setCurrentText("Vertical slice")
        for step in tab.step_groups:
            step.set_expanded(True)
        self.assertTrue(tab.slice_common.isVisibleTo(tab))
        self.assertTrue(tab.crop_rows[0].isVisibleTo(tab))
        tab.edit_center_start.setText("46")
        tab.edit_center_stop.setText("54")
        tab.edit_center_step.setText("2")
        tab.spin_vert_chunk.setValue(50)
        tab.check_vert_gpu.setChecked(False)
        tab.spin_crop_top.setValue(1)
        # Through the off-axis disc of the test data
        tab.spin_vert_position.setValue(40)
        rutil.set_settings(output_base=os.path.join(self.folder.name,
                                                    "vert"))
        tab.reconstruct_slices()
        self.wait()
        slices = tab.slices
        self.assertTrue(slices["vertical"])
        self.assertEqual(slices["numbers"], [0, 1, 2, 3, 4])
        self.assertIn("Done 5/5", tab.text_log.toPlainText())
        with h5py.File(os.path.join(tab.output_folder,
                                    core.CENTER_HDF_NAME)) as file:
            images = file[core.RECON_DATA_KEY][()]
            record = json.loads(file[core.RECON_PARAMS_KEY].attrs["json"])
        self.assertEqual(record["method"], "vertical")
        self.assertEqual(record["status"], "completed")
        # Rows: the image height less the top row cropped; columns: width
        self.assertEqual(images.shape[0], 5)
        self.assertEqual(images.shape[2], 96)
        self.assertEqual(tab.p_slice.image_item.raw_data.shape,
                         images.shape[1:])
        # Sharpest (largest gradient of the profile) at the true center
        sharpness = [float(np.sum(np.diff(image.mean(axis=0)) ** 2))
                     for image in images]
        self.assertEqual(int(np.argmax(sharpness)), 2)
        self.assertIn("Vertical slice x =", tab.lbl_info.text())

    def test_script_killed_after_a_stop_is_not_an_error(self):
        tab = self.tab
        statuses = []
        tab.status_func = statuses.append
        tab.output_folder = self.folder.name
        tab.run_format = "tif"
        tab.process = mock.Mock(returncode=-9)
        tab.process.new_lines.return_value = []
        tab.process.is_running.return_value = False
        tab.stop_requested = time.monotonic()
        with mock.patch.object(QMessageBox, "critical") as critical:
            tab.poll_process()
        critical.assert_not_called()
        self.assertIn("Stopped by the user", statuses[-1])
        self.assertIsNone(tab.process)

    def test_instruction_follows_the_method(self):
        self.set_inputs(self.standard, half=False)
        tab = self.tab
        info = tab.lbl_info
        tab.combo_center_method.setCurrentText("Projection")
        self.assertIn("Projection: click Show", info.text())
        self.align("Sinogram", 50.0)
        self.assertIn("smooth joint", info.text())
        # The shown alignment is of the sinogram, not of the projection
        tab.combo_center_method.setCurrentText("Projection")
        self.assertIn("Projection: click Show", info.text())
        tab.combo_center_method.setCurrentText("Slice")
        self.assertIn("click Reconstruct", info.text())
        self.assertNotIn("shift slider", info.text())
        tab.combo_center_method.setCurrentText("Sinogram")
        self.assertIn("smooth joint", info.text())
        tab.combo_scan.setCurrentIndex(1)
        self.assertIn("first half", info.text())

    def test_one_workflow_at_a_time(self):
        few = FewSlicesRecon()
        errors = []
        patched = QMessageBox.critical
        QMessageBox.critical = staticmethod(
            lambda _p, _t, text, *a, **k: errors.append(text))
        try:
            self.set_inputs(self.standard, half=False)
            self.tab.combo_center_method.setCurrentText("Slice")
            self.tab.edit_center_start.setText("48")
            self.tab.edit_center_stop.setText("49")
            rutil.set_settings(
                output_base=os.path.join(self.folder.name, "one"))
            few.local_run_active = lambda: True
            self.tab.reconstruct_slices()
            self.assertIsNone(self.tab.process)
            self.assertIn("Slice reconstruction tab", errors[-1])
            del few.local_run_active
            self.tab.reconstruct_slices()
            self.assertTrue(self.tab.local_run_active())
            with self.assertRaisesRegex(ValueError, "Center finding tab"):
                rutil.check_local_run(few)
            self.tab.stop_run()
            self.wait()
        finally:
            QMessageBox.critical = patched
            few.close()

    def test_list_of_centers_shown_and_saved(self):
        tab = self.tab
        self.set_inputs(self.standard, half=False)
        tab.spin_crop_left.setValue(5)
        for center in ("50.25", "51"):
            tab.edit_center.setText(center)
            tab.add_center()
        self.assertEqual([row[2:] for row in tab.centers],
                         [(5, 50.25), (5, 51.0)])
        tab.show_centers()
        table = tab.centers_window.table
        self.assertEqual(table.horizontalHeaderItem(3).text(), "Center")
        self.assertEqual(table.rowCount(), 2)
        self.assertEqual(table.item(0, 3).text(), "50.25")
        # Sized to the table, not to a fraction of the main window
        self.assertLess(tab.centers_window.height(), 200)
        # As wide as Batch add; the full path in a tooltip, in a read-only
        # editor (click a selected cell), copied from the right-click menu
        window = tab.centers_window
        screen = window.screen().availableGeometry().width()
        self.assertEqual(window.width(), min(900, int(0.9 * screen)))
        self.assertEqual(table.item(0, 0).toolTip(), tab.centers[0][0])
        table.setCurrentCell(0, 0)
        table.editItem(table.item(0, 0))
        editor = table.findChild(QLineEdit)
        self.assertTrue(editor.isReadOnly())
        self.assertEqual(editor.text(), tab.centers[0][0])
        table.closePersistentEditor(table.item(0, 0))
        window.copy_current()
        self.assertEqual(QApplication.clipboard().text(), tab.centers[0][0])
        rect = table.visualItemRect(table.item(1, 0))
        menu = window.build_menu(rect.center())
        texts = [a.text() for a in menu.actions()]
        self.assertEqual(texts[:2], ["Copy Data path", "Copy row"])
        menu.actions()[0].trigger()
        self.assertEqual(QApplication.clipboard().text(), tab.centers[1][0])
        menu.deleteLater()
        self.assertEqual(table.item(0, 3).text(), "50.25")
        tab.centers_window.close()
        path = os.path.join(self.folder.name, "centers.csv")
        tab.save_centers_to(path)
        with open(path) as file:
            rows = list(csv.reader(file))
        self.assertEqual(rows[0], ["Data path", "Dark-flat", "Crop left",
                                   "Center"])
        self.assertEqual(rows[1][2:], ["5", "50.25"])
        self.assertEqual(rows[1][0], tab.centers[0][0])
        # Opened in a new tab, added to, a row deleted, saved to its file
        other = CenterFinder()
        try:
            other.open_centers_file(path)
            self.assertEqual(other.edit_centers_path.text(), path)
            self.assertEqual(other.centers, tab.centers)
            other.set_input("metadata", self.standard["metadata"])
            other.edit_center.setText("49.5")
            other.add_center()
            other.show_centers()
            other.centers_window.delete_rows([0], confirm=False)
            self.assertEqual(other.centers_window.table.rowCount(), 2)
            other.save_centers()
            with open(path) as file:
                rows = list(csv.reader(file))
            self.assertEqual([r[3] for r in rows], ["Center", "51.00",
                                                    "49.50"])
            other.centers_window.close()
        finally:
            other.close()

    def test_first_dialog_starts_in_the_base_folder(self):
        util.APP_BASE_FOLDER = self.folder.name
        try:
            self.assertEqual(self.tab.last_folder("never_used_purpose"),
                             self.folder.name)
        finally:
            util.APP_BASE_FOLDER = None

    def test_browser_sets_the_inputs_of_all_tabs(self):
        from algotomgui.lib.interactions import AlgotomGuiInteraction
        gui = AlgotomGuiInteraction()
        try:
            # The tabs are independent
            gui.tuning.set_input("metadata", self.half["metadata"])
            gui.full.combo_scan.setCurrentIndex(1)
            self.assertEqual(gui.few_slices.path_edits["data"].text(), "")
            self.assertEqual(gui.center.scan_type(), "standard")
            # The Data browser sets the inputs of all of them (and the
            # related inputs found)
            gui.load_in_viewer("metadata", self.standard["metadata"])
            gui.load_in_viewer("flat", self.standard["flat"])
            expected = gui.few_slices.collect_inputs()
            self.assertEqual(expected["data"]["path"],
                             os.path.normpath(self.standard["data"]))
            for tab in gui.input_tabs:
                self.assertEqual(tab.collect_inputs(), expected)
                self.assertEqual(tab.data_shape, (361, 8, 96))
            # Each tab keeps its scan type
            self.assertEqual(gui.full.scan_type(), "360")
        finally:
            close_gui(gui)

    def test_slice_parameters_and_center_shared_with_other_tabs(self):
        from algotomgui.lib.interactions import AlgotomGuiInteraction
        gui = AlgotomGuiInteraction()
        try:
            few, center = gui.few_slices, gui.center
            self.assertEqual([s["method"] for s in
                              gui.vertical.ring_list.steps()],
                             ["Normalization"])
            self.assertTrue(few.check_share.isChecked())
            for tab in (gui.full, gui.vertical, gui.tuning):
                self.assertIsNone(tab.check_share)
            center.combo_center_method.setCurrentText("Slice")
            center.combo_method.setCurrentText("DFI")
            few.spin_binning.setValue(3)
            few.spin_crop_left.setValue(5)
            few.edit_zinger_threshold.setText("0.2")
            few.ring_list.list.clear()
            few.ring_list.add_method("Sorting")
            few.combo_method.setCurrentText("BPF")
            few.check_recon_log.setChecked(False)
            few.check_gpu.setChecked(False)
            few.edit_center.setText("47.5")
            few.set_input("metadata", self.standard["metadata"])
            few.set_input("flat", self.standard["flat"])
            gui.vertical.edit_alpha.setText("30")
            gui.tuning.edit_zinger_threshold.setText("0.1")
            # Ticking the box (from unticked) applies the parameters
            few.check_share.setChecked(False)
            few.check_share.setChecked(True)
            expected = few.collect_inputs()
            for tab in (center, gui.tuning, gui.full, gui.vertical):
                self.assertEqual(tab.collect_inputs(), expected)
                self.assertEqual(tab.spin_binning.value(), 3)
                self.assertEqual(tab.spin_crop_left.value(), 5)
            for tab in (center, gui.full, gui.vertical):
                self.assertEqual([s["method"] for s in
                                  tab.ring_list.steps()], ["Sorting"])
            for tab in (gui.tuning, gui.full, gui.vertical):
                self.assertEqual(tab.edit_center.text(), "47.50")
            for tab in (gui.full, gui.vertical):
                self.assertEqual(tab.edit_zinger_threshold.text(), "0.2")
            # Parameter tuning: steps 1-4 and 8 only
            self.assertEqual(gui.tuning.edit_zinger_threshold.text(), "0.1")
            self.assertEqual([s["method"] for s in
                              gui.tuning.ring_list.steps()], ["All stripe"])
            self.assertTrue(gui.tuning.check_gpu.isChecked())
            # Reconstruction methods kept; Apply log and Use GPU applied
            self.assertEqual(gui.full.combo_method.currentText(), "FBP")
            self.assertFalse(gui.full.check_recon_log.isChecked())
            self.assertFalse(gui.full.check_gpu.isChecked())
            self.assertFalse(gui.vertical.check_vertical_log.isChecked())
            self.assertFalse(gui.vertical.check_vertical_gpu.isChecked())
            for check in (center.check_slice_log, center.check_gpu,
                          center.check_vert_log, center.check_vert_gpu):
                self.assertFalse(check.isChecked())
            self.assertEqual(center.combo_center_method.currentText(),
                             "Slice")
            self.assertEqual(center.combo_method.currentText(), "DFI")
            self.assertEqual(gui.vertical.edit_alpha.text(), "30")
            # Unticked: nothing applied
            few.check_share.setChecked(False)
            few.spin_binning.setValue(4)
            few.share_params()
            self.assertEqual(gui.full.spin_binning.value(), 3)
            # A center of the Center finding tab: in all the
            # reconstruction tabs
            center.edit_center.setText("47.25")
            center.send_center()
            for tab in (few, gui.tuning, gui.full, gui.vertical):
                self.assertEqual(tab.edit_center.text(), "47.25")
            self.assertIs(gui.main_win.tab_widget.currentWidget(), few)
            gui.apply_center(50.5)
            self.assertEqual(gui.full.edit_center.text(), "50.50")
        finally:
            close_gui(gui)

    def test_manual_find_copies_inputs(self):
        few = FewSlicesRecon()
        few.set_input("metadata", self.half["metadata"])
        few.set_input("flat", self.half["flat"])
        few.combo_scan.setCurrentIndex(1)
        self.tab.set_input("dark", self.standard["flat"])
        few.manual_find_func = self.tab.apply_input_state
        few.manual_find_center()
        tab = self.tab
        self.assertEqual(tab.scan_type(), few.scan_type())
        for kind in few.path_edits:
            self.assertEqual(tab.path_edits[kind].text(),
                             few.path_edits[kind].text())
            self.assertEqual(tab.key_of(kind), few.key_of(kind))
        self.assertEqual(tab.data_shape, few.data_shape)
        self.assertEqual(tab.collect_inputs(), few.collect_inputs())
        few.close()


if __name__ == "__main__":
    unittest.main()
