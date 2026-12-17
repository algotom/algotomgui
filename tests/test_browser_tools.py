import os
import tempfile
import time
import unittest

import h5py
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from algotomgui.lib.interactions import BrowserTab
from algotomgui.lib.rendering import HdfContentWindow
# The user configuration is isolated (a temporary folder)
from test_few_slices import delete_widget


class BrowserToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        folder = self.folder.name
        rng = np.random.default_rng(0)
        self.flat = np.float32(1000 + 100 * rng.random((6, 10)))
        self.dark = np.full((6, 10), 10.0, dtype=np.float32)
        self.proj = np.float32(rng.random((4, 6, 10)) * (self.flat - self.dark)
                               + self.dark)
        self.path = os.path.join(folder, "proj.nxs")
        with h5py.File(self.path, "w") as file:
            file.create_dataset("entry/data/data", data=self.proj)
        with h5py.File(os.path.join(folder, "flat_00000.hdf"), "w") as file:
            file.create_dataset("entry/data/data",
                                data=np.stack([self.flat] * 3))
        self.tab = BrowserTab(folder)
        self.tab.selected_folder = folder
        self.tab.preview_file = self.path
        self.tab.preview_hdf(self.path)
        self.wait()

    def tearDown(self):
        self.tab.slice_timer.stop()
        delete_widget(self.tab)
        self.folder.cleanup()

    def wait(self):
        """Wait for the flat-field loading and the slice reading."""
        while self.tab.is_busy() or self.tab.slice_thread is not None:
            self.app.processEvents()
            time.sleep(0.02)
        for _ in range(5):
            self.app.processEvents()

    def show_slice(self, axis, index):
        _, _, combo, slider = self.tab.slice_rows[0]
        combo.setCurrentIndex(axis)
        slider.set_value(index, notify=False)
        self.tab.show_hdf_slice()
        self.wait()

    def test_mhd_raw_volume_sliced(self):
        import algotomgui.lib.recon_core as core
        volume = np.float32(np.arange(5 * 6 * 7).reshape(5, 6, 7))
        source = os.path.join(self.folder.name, "volume.hdf")
        with h5py.File(source, "w") as file:
            file["entry/data"] = volume
        mhd = os.path.join(self.folder.name, "volume.mhd")
        core.export_hdf_to_mhd(source, "entry/data", mhd)
        raw = mhd[:-4] + ".raw"
        tab = self.tab
        for path in (mhd, raw):
            tab.preview_file = path
            tab.preview_mhd(path)
            self.assertEqual(tab.hdf_shapes, {"volume": (5, 6, 7)})
            self.assertTrue(tab.btn_hdf_content.isHidden())
            self.wait()
            np.testing.assert_array_equal(tab.preview_raw, volume[0])
            # XZ slice (axis 1)
            self.show_slice(1, 4)
            np.testing.assert_array_equal(tab.preview_raw, volume[:, 4, :])
        # A RAW file without its header: a clear error
        os.remove(mhd)
        with self.assertRaisesRegex(ValueError, "No MHD header"):
            tab.preview_mhd(raw)

    def test_tif_to_hdf_and_hdf_to_tif(self):
        from PIL import Image
        from PySide6.QtWidgets import QDialog
        import algotomgui.lib.convert_core as conv
        folder = os.path.join(self.folder.name, "tifs")
        os.makedirs(folder)
        volume = (np.arange(4 * 6 * 8).reshape(4, 6, 8) * 100).astype(
            np.uint16)
        for index, image in enumerate(volume):
            Image.fromarray(image).save(os.path.join(
                folder, f"rec_{index:05d}.tif"))
        tab = self.tab

        def convert(dialog):
            self.assertEqual(dialog.combo_dtype.currentText(), "uint16")
            dialog.crop_spins["top"].setValue(1)
            dialog.crop_spins["left"].setValue(2)
            return QDialog.Accepted

        tab.exec_dialog = convert
        tab.convert_to_hdf(folder)
        self.wait()
        with h5py.File(os.path.join(self.folder.name, "tifs.hdf")) as file:
            np.testing.assert_array_equal(file["entry/data"][()],
                                          volume[:, 1:, 2:])
        # Floats: rescaled (8-bit, along axis 1, every other slice, cropped)
        path = os.path.join(self.folder.name, "float.hdf")
        data = np.random.default_rng(1).random((5, 6, 7)).astype(np.float32)
        with h5py.File(path, "w") as file:
            file["entry/vol"] = data

        def extract(dialog):
            self.assertFalse(dialog.rescale_box.isHidden())
            dialog.combo_axis.setCurrentIndex(1)
            dialog.combo_format.setCurrentText("8-bit")
            dialog.spin_step.setValue(2)
            dialog.crop_spins["right"].setValue(1)
            return QDialog.Accepted

        tab.exec_dialog = extract
        tab.extract_to_tif(path)
        self.wait()
        out = os.path.join(self.folder.name, "float_tif")
        self.assertEqual(sorted(os.listdir(out)), [
            "img_00000.tif", "img_00002.tif", "img_00004.tif"])
        image = np.asarray(Image.open(os.path.join(out, "img_00002.tif")))
        self.assertEqual((image.shape, image.dtype), ((5, 6), np.uint8))
        self.assertEqual((image.min() >= 0, image.max()), (True, 255))
        # A single image: the folder used last is suggested, the file is
        # named after the HDF file (<name>.tif); only that file is checked
        from PySide6.QtWidgets import QMessageBox
        asked = []
        original = QMessageBox.question
        QMessageBox.question = staticmethod(
            lambda _p, title, text, *a, **k: asked.append(text) or
            QMessageBox.Yes)

        def single(dialog):
            self.assertEqual(dialog.edit_output.text(), out)
            dialog.spin_start.setValue(3)
            dialog.spin_stop.setValue(3)
            self.assertEqual(dialog.edit_prefix.text(), "float")
            return QDialog.Accepted
        try:
            tab.exec_dialog = single
            tab.extract_to_tif(path)
            self.wait()
            self.assertIn("float.tif", os.listdir(out))
            self.assertEqual(asked, [])
            tab.extract_to_tif(path)
            self.wait()
            self.assertEqual(len(asked), 1)
            self.assertIn("float.tif exists", asked[0])
        finally:
            QMessageBox.question = original
        # Integers that fit: saved as they are, no rescaling
        self.assertFalse(conv.needs_rescaling("uint16", 16))
        self.assertTrue(conv.needs_rescaling("uint16", 8))
        count, minmax = conv.export_hdf_to_tif(
            os.path.join(self.folder.name, "tifs.hdf"), "entry/data",
            os.path.join(self.folder.name, "back"), stop=1)
        self.assertEqual((count, minmax), (2, None))
        np.testing.assert_array_equal(np.asarray(Image.open(os.path.join(
            self.folder.name, "back", "img_00001.tif"))), volume[1, 1:, 2:])
        with self.assertRaises(ValueError):
            conv.crop_box((6, 8), {"left": 4, "right": 4})

    def test_hidden_files_and_folders(self):
        folder = self.folder.name
        os.makedirs(os.path.join(folder, ".cache", "sub"))
        os.makedirs(os.path.join(folder, "scan", ".hidden_sub"))
        open(os.path.join(folder, ".secret"), "w").close()
        tab = self.tab

        def children(item):
            return [item.child(i).text(0) for i in range(item.childCount())]

        tab.set_show_hidden(False)
        root = tab.tree.topLevelItem(0)
        tab.on_tree_expand(root)
        self.assertEqual(children(root), ["scan"])
        # 'scan' has only a hidden sub-folder: not expandable
        self.assertEqual(root.child(0).childCount(), 0)
        tab.selected_folder = ""
        tab.tree.setCurrentItem(root)
        root.setSelected(True)
        tab.on_folder_select()
        files = [tab.list_files.item(i).text()
                 for i in range(tab.list_files.count())]
        self.assertNotIn(".secret", files)
        tab.set_show_hidden(True)
        root = tab.tree.topLevelItem(0)
        tab.on_tree_expand(root)
        self.assertEqual(children(root), [".cache", "scan"])
        tab.tree.setCurrentItem(root)
        root.setSelected(True)
        tab.selected_folder = ""
        tab.on_folder_select()
        files = [tab.list_files.item(i).text()
                 for i in range(tab.list_files.count())]
        self.assertIn(".secret", files)
        tab.set_show_hidden(False)

    def test_line_profile_of_row_and_column(self):
        self.tab.on_preview_click(None, QPointF(3.2, 2.1))
        np.testing.assert_allclose(self.tab.profile_curve.getData()[1],
                                   self.proj[0, 2])
        self.tab.on_preview_click(None, QPointF(3.2, 2.1), double=True)
        np.testing.assert_allclose(self.tab.profile_curve.getData()[1],
                                   self.proj[0, :, 3])

    def test_histogram_limits_set_image_contrast(self):
        self.tab.histogram.item.setLevels(0.1, 0.5)
        self.tab.levels_timer.stop()
        self.tab.apply_histogram_levels()
        self.assertEqual(self.tab.p_preview.image_item.contrast_levels,
                         (0.1, 0.5))
        # Kept for other slices (a sinogram)
        self.show_slice(1, 2)
        self.assertEqual(self.tab.p_preview.image_item.contrast_levels,
                         (0.1, 0.5))
        self.assertEqual(self.tab.histogram_limits, (0.1, 0.5))
        self.tab.reset_histogram_contrast()
        self.assertIsNone(self.tab.p_preview.image_item.contrast_levels)
        # Not set: automatic limits of each image
        limits = self.tab.histogram_limits
        self.show_slice(0, 1)
        self.assertIsNone(self.tab.p_preview.image_item.contrast_levels)
        self.assertNotEqual(self.tab.histogram_limits, limits)

    def test_profile_follows_image_zoom(self):
        self.tab.on_preview_click(None, QPointF(3.2, 2.1))
        self.tab.p_preview.vb.setXRange(2.0, 6.0, padding=0)
        self.assertEqual(self.tab.p_profile.vb.viewRange()[0], [2.0, 6.0])
        self.tab.on_preview_click(None, QPointF(3.2, 2.1), double=True)
        self.tab.p_preview.vb.setYRange(1.0, 4.0, padding=0)
        self.assertEqual(self.tab.p_profile.vb.viewRange()[0], [1.0, 4.0])
        # Zoomed out beyond the image: the profile has no margin
        self.tab.p_preview.vb.setYRange(-20.0, 30.0, padding=0)
        self.assertEqual(self.tab.p_profile.vb.viewRange()[0], [0.0, 5.0])
        # The marker spans the image only
        np.testing.assert_allclose(self.tab.profile_line.getData()[1],
                                   [-0.5, 5.5])

    def test_slices_are_read_in_background_latest_shown(self):
        _, _, _, slider = self.tab.slice_rows[0]
        for index in (1, 2, 3):
            slider.set_value(index, notify=False)
            self.tab.show_hdf_slice()
        self.wait()
        np.testing.assert_allclose(self.tab.preview_shown, self.proj[3])

    def test_flat_field_loading_blocks_only_its_window(self):
        tab = self.tab
        tab.set_flat_path(os.path.join(self.folder.name, "flat_00000.hdf"))
        tab.apply_flat_field()
        self.assertIs(tab.dialog.parent(), tab.flat_dialog)
        self.assertEqual(tab.dialog.windowModality(), Qt.WindowModal)
        self.wait()

    def test_hdf_viewer_tree_and_table_of_1d_dataset(self):
        with h5py.File(self.path, "a") as file:
            file.create_dataset("entry/data/rotation_angle",
                                data=[10.0, 2.0, 1.5, 100.0])
        self.tab.show_hdf_content(self.path)
        window = self.tab.findChildren(HdfContentWindow)[-1]
        self.assertEqual(window.tree.headerItem().text(0),
                         "HDF File Hierarchy")
        items = {window.tree_item_path(item): item for item in
                 window.tree.findItems("", Qt.MatchContains |
                                       Qt.MatchRecursive)}
        window.tree.setCurrentItem(items["entry/data/rotation_angle"])
        self.assertTrue(window.text_info.toPlainText().startswith(
            "HDF Path: /entry/data/rotation_angle"))
        window.on_double_click(items["entry/data/rotation_angle"], 0)
        table = window.tables[-1]
        self.assertEqual(table.lbl_info.text(), "4 \u00d7 1")
        table.view.sortByColumn(0, Qt.AscendingOrder)
        self.assertEqual([table.proxy.index(r, 0).data() for r in range(4)],
                         ["1.5", "2", "10", "100"])
        activated = []
        window.datasetActivated.connect(lambda *args: activated.append(args))
        window.on_double_click(items["entry/data/data"], 0)
        self.assertEqual(activated, [(self.path, "entry/data/data")])
        window.close()

    def colors_of(self, line, words):
        """Foreground colors of words of a line of the text preview."""
        block = self.tab.text_preview.document().findBlockByNumber(line)
        text = block.text()
        out = {}
        for word in words:
            start = text.index(word)
            for fmt in block.layout().formats():
                if fmt.start <= start < fmt.start + fmt.length:
                    out[word] = fmt.format.foreground().color().name()
        return out

    def test_text_preview_colors_python_and_json(self):
        folder = self.folder.name
        with open(os.path.join(folder, "script.py"), "w") as file:
            file.write('import os\nname = "value in 1"  # comment\n')
        with open(os.path.join(folder, "params.json"), "w") as file:
            file.write('{"key": 1.5, "flag": true}')
        with open(os.path.join(folder, "notes.txt"), "w") as file:
            file.write("import os")
        self.tab.preview_text(os.path.join(folder, "script.py"))
        colors = self.colors_of(0, ["import"])
        colors.update(self.colors_of(1, ['"value', "in 1", "# comment"]))
        # Keywords and numbers inside strings keep the string color
        self.assertEqual(colors, {"import": "#0033cc", '"value': "#008000",
                                  "in 1": "#008000", "# comment": "#888888"})
        self.tab.preview_text(os.path.join(folder, "params.json"))
        self.assertEqual(self.colors_of(1, ['"key"', "1.5"]),
                         {'"key"': "#0033cc", "1.5": "#aa00aa"})
        self.tab.preview_text(os.path.join(folder, "notes.txt"))
        self.assertIsNone(self.tab.highlighter)
        self.assertEqual(self.colors_of(0, ["import"]), {})

    def test_find_in_text_preview(self):
        folder = self.folder.name
        path = os.path.join(folder, "notes.txt")
        with open(path, "w") as file:
            file.write("alpha beta\nBeta gamma\nbeta\n")
        self.tab.preview_text(path)
        bar = self.tab.text_find
        self.assertTrue(bar.isHidden())
        # Find... in the right-click menu opens the bar
        menu = bar.build_menu()
        find = [a for a in menu.actions() if a.text() == "Find..."]
        self.assertEqual(len(find), 1)
        find[0].trigger()
        menu.deleteLater()
        self.assertFalse(bar.isHidden())
        bar.edit.setText("beta")
        self.assertEqual(len(bar.matches), 3)
        self.assertEqual(bar.lbl_count.text(), "1 of 3")
        bar.find_next()
        cursor = self.tab.text_preview.textCursor()
        self.assertEqual(cursor.selectedText(), "Beta")
        bar.find_previous()
        bar.find_previous()
        self.assertEqual(bar.lbl_count.text(), "3 of 3")
        bar.chk_case.setChecked(True)
        self.assertEqual(len(bar.matches), 2)
        bar.edit.setText("delta")
        self.assertEqual(bar.lbl_count.text(), "Not found")
        self.assertFalse(bar.btn_next.isEnabled())
        bar.close_bar()
        self.assertTrue(bar.isHidden())
        self.assertEqual(self.tab.text_preview.extraSelections(), [])

    def test_edit_python_and_text_files(self):
        from PySide6.QtWidgets import QDialog, QFileDialog
        folder = self.folder.name
        script = os.path.join(folder, "script.py")
        notes = os.path.join(folder, "notes.txt")
        with open(script, "w") as file:
            file.write("x = 1\n")
        with open(notes, "w") as file:
            file.write("  first\n")
        self.tab.selected_folder = folder
        self.tab.list_files.clear()
        self.tab.list_files.addItems(sorted(os.listdir(folder)))
        self.assertTrue(self.tab.is_editable(script))
        self.assertTrue(self.tab.is_editable(notes))
        self.assertFalse(self.tab.is_editable(self.path))
        copy = os.path.join(folder, "script_2.py")

        def edit(dialog):
            self.assertTrue(dialog.editor.python)
            dialog.editor.appendPlainText("def (")
            self.assertIsNotNone(dialog.check_code())
            dialog.editor.setPlainText("y = 2")
            original = QFileDialog.getSaveFileName
            QFileDialog.getSaveFileName = staticmethod(
                lambda *a, **k: (copy, ""))
            try:
                self.assertTrue(dialog.save_as())
            finally:
                QFileDialog.getSaveFileName = original
            return QDialog.Accepted
        self.tab.exec_editor = edit
        self.assertEqual(self.tab.edit_text_file(script), copy)
        with open(copy) as file:
            self.assertEqual(file.read(), "y = 2\n")
        names = [self.tab.list_files.item(i).text()
                 for i in range(self.tab.list_files.count())]
        self.assertIn("script_2.py", names)

        def edit_text(dialog):
            # No Python rules: Enter keeps the indentation only
            self.assertFalse(dialog.editor.python)
            self.assertEqual(dialog.editor.new_line_indent("  a:"), "  ")
            self.assertEqual(dialog.lbl_syntax.text(), "")
            dialog.editor.setPlainText("second")
            self.assertTrue(dialog.save())
            return QDialog.Accepted
        self.tab.exec_editor = edit_text
        self.tab.edit_text_file(notes)
        with open(notes) as file:
            self.assertEqual(file.read(), "second\n")

    def test_read_rule_fills_the_inputs(self):
        import algotomgui.lib.utilities as util
        import algotomgui.lib.job_core as jcore
        from algotomgui.lib.recon_interactions import FewSlicesRecon
        from algotomgui.lib.read_rule import ReadRuleDialog
        from PySide6.QtWidgets import QDialog
        folder = self.folder.name
        # A beamline's layout: all in one file
        data_file = os.path.join(folder, "beamline_scan.h5")
        with h5py.File(data_file, "w") as file:
            file["exchange/proj"] = self.proj
            file["exchange/theta"] = np.linspace(0, 180, 4)
            file["exchange/white"] = np.stack([self.flat] * 2)
            file["exchange/black"] = np.stack([self.dark] * 2)
        # Metadata linking to the data and angles only; another to the
        # flat and dark fields only
        meta = os.path.join(folder, "meta.nxs")
        with h5py.File(meta, "w") as file:
            file["exchange/proj"] = h5py.ExternalLink(data_file,
                                                      "exchange/proj")
            file["exchange/theta"] = h5py.ExternalLink(data_file,
                                                       "exchange/theta")
        dark_flat = os.path.join(folder, "dark_flat.nxs")
        with h5py.File(dark_flat, "w") as file:
            file["exchange/white"] = h5py.ExternalLink(data_file,
                                                       "exchange/white")
            file["exchange/black"] = h5py.ExternalLink(data_file,
                                                       "exchange/black")
        rule = {"data": "exchange/proj", "angles": "exchange/theta",
                "flat": "exchange/white", "dark": "exchange/black"}
        self.tab.exec_rule = lambda dialog: (dialog.set_values(rule),
                                             QDialog.Accepted)[1]
        tab = FewSlicesRecon()
        try:
            rule = dict(util.READ_RULE_DEFAULT, **rule)
            self.assertEqual(self.tab.edit_read_rule(), rule)
            self.assertEqual(util.read_rule(), rule)
            # Saved for the next session
            self.assertEqual(util.load_config()["read_rule"], rule)
            util._READ_RULE.clear()
            self.assertEqual(util.read_rule(), rule)
            # The data file: its angles, flat and dark fields too
            tab.set_input("data", data_file)
            self.assertEqual(tab.path_edits["metadata"].text(), data_file)
            self.assertEqual(tab.key_of("metadata"), "exchange/theta")
            for kind, key in (("flat", "exchange/white"),
                              ("dark", "exchange/black")):
                self.assertEqual(tab.path_edits[kind].text(), data_file)
                self.assertEqual(tab.key_of(kind), key)
            # Metadata with links to data and angles; dark-flat links only
            for kind in ("data", "metadata", "flat", "dark"):
                tab.path_edits[kind].clear()
                tab.edited_paths[kind] = ""
            tab.set_input("metadata", meta)
            self.assertEqual(tab.path_edits["data"].text(), data_file)
            self.assertEqual(tab.key_of("data"), "exchange/proj")
            self.assertEqual(tab.key_of("metadata"), "exchange/theta")
            # (its data file also holds flat and dark fields: filled too)
            self.assertEqual(tab.key_of("flat"), "exchange/white")
            for kind in ("flat", "dark"):
                tab.path_edits[kind].clear()
                tab.edited_paths[kind] = ""
            tab.set_input("flat", dark_flat)
            self.assertEqual(tab.key_of("flat"), "exchange/white")
            self.assertEqual(tab.key_of("dark"), "exchange/black")
            self.assertEqual(tab.path_edits["dark"].text(), data_file)
            # Jobs (Add job, Batch add): the same rule
            self.assertTrue(jcore.is_scan_metadata(meta))
            self.assertTrue(jcore.has_dark_flat(dark_flat))
            # The dialog checks a file against the rule
            dialog = ReadRuleDialog(None)
            dialog.check_file(meta)
            self.assertEqual(dialog.marks["data"].text(), "found (link)")
            self.assertEqual(dialog.marks["flat"].text(), "not in this file")
            self.assertIn("exchange/theta", [
                dialog.combos["angles"].itemText(i)
                for i in range(dialog.combos["angles"].count())])
            dialog.close()
        finally:
            util.set_read_rule(util.READ_RULE_DEFAULT)
            tab.close()
        self.assertEqual(util.read_rule(), util.READ_RULE_DEFAULT)
        self.assertEqual((util.load_config() or {}).get("read_rule"),
                         util.READ_RULE_DEFAULT)

    def test_read_rule_image_key_layout(self):
        """Diamond Light Source: one .hdf file with dark, flat and
        projection frames; an .nxs file linking to it, with the image key
        (2 dark, 1 flat, 0 projection) and the angles."""
        import algotomgui.lib.utilities as util
        import algotomgui.lib.job_core as jcore
        import algotomgui.lib.recon_core as core
        from algotomgui.lib.recon_interactions import FewSlicesRecon
        from algotomgui.lib.read_rule import ReadRuleDialog
        folder = self.folder.name
        raw = os.path.join(folder, "k11-1234.hdf")
        frames = np.concatenate([np.stack([self.dark] * 2),
                                 np.stack([self.flat] * 3), self.proj])
        keys = np.array([2, 2, 1, 1, 1, 0, 0, 0, 0])
        with h5py.File(raw, "w") as file:
            file["entry/data/data"] = frames
        nxs = os.path.join(folder, "1234.nxs")
        with h5py.File(nxs, "w") as file:
            file["entry1/tomo_entry/data/data"] = h5py.ExternalLink(
                raw, "entry/data/data")
            file["entry1/tomo_entry/data/rotation_angle"] = np.r_[
                np.zeros(5), np.linspace(0, 180, 4)]
            file["entry1/tomo_entry/instrument/detector/image_key"] = keys
        # The dialog: Image key layout suggests the DLS paths
        dialog = ReadRuleDialog(None)
        dialog.combo_layout.setCurrentIndex(
            dialog.combo_layout.findData(util.RULE_IMAGE_KEY))
        self.assertEqual(dialog.values()["data"],
                         "entry1/tomo_entry/data/data")
        self.assertTrue(dialog.combos["flat"].isHidden())
        dialog.check_file(nxs)
        self.assertEqual(dialog.marks["image_key"].text(), "found")
        util.set_read_rule(dialog.values())
        dialog.close()
        tab = FewSlicesRecon()
        try:
            # Flat and dark of a previous dataset: replaced
            other = os.path.join(folder, "flat_00000.hdf")
            tab.set_path("flat", other)
            tab.set_path("dark", other)
            tab.set_input("metadata", nxs)
            self.assertEqual(tab.path_edits["data"].text(), raw)
            self.assertEqual(tab.key_of("metadata"),
                             "entry1/tomo_entry/data/rotation_angle")
            # Flat and dark: the data file, images 2:5 and 0:2; the
            # projections: 5 to the last
            for kind, expected in (("flat", (2, 5)), ("dark", (0, 2)),
                                   ("data", (5, -1))):
                self.assertEqual(tab.path_edits[kind].text(), raw)
                self.assertEqual(tab.key_of(kind), "entry/data/data")
                self.assertEqual(tuple(tab.index_range(kind).values()),
                                 expected)
            # Angles: one per image, the projections' range
            self.assertEqual(tuple(tab.index_range("metadata").values()),
                             (5, -1))
            self.assertEqual(tab.projection_count(), 4)
            inputs = tab.collect_inputs()
            self.assertEqual(inputs["data"]["image_key"], {
                "path": nxs,
                "key": "entry1/tomo_entry/instrument/detector/image_key"})
            # The core: flat and dark averaged from the frames of the data
            params = {"scan_type": "standard", "inputs": inputs,
                      "flat_field": {"enable": True, "averaging": "mean",
                                     "ratio": 1.0, "use_dark": True},
                      "cropping": {"left": 0, "right": 0},
                      "downsampling": {"binning": 1, "angle_skip": 1}}
            source = core.Source(params)
            try:
                self.assertEqual(list(source.proj_idx), [5, 6, 7, 8])
                # The angles and images of the projections only
                np.testing.assert_allclose(np.rad2deg(source.angles),
                                           np.linspace(0, 180, 4))
                self.assertEqual(source.sinogram(2).shape[0], 4)
                np.testing.assert_allclose(source.flat, self.flat,
                                           rtol=1e-5)
                np.testing.assert_allclose(source.dark, self.dark)
                self.assertEqual(source.sources["flat"], "k11-1234.hdf")
            finally:
                source.close()
            # Jobs: no dark-flat scan needed
            self.assertTrue(jcore.links_dark_flat(nxs))
            template = {"workflow": "few_slices", "inputs": inputs,
                        "output": {"base_folder": folder}}
            params, problems = jcore.apply_dataset(template, nxs)
            self.assertEqual(problems, [])
            self.assertEqual(params["inputs"]["data"]["image_key"]["path"],
                             nxs)
            job_inputs = params["inputs"]
            self.assertEqual((job_inputs["flat"]["path"],
                              job_inputs["flat"]["start"],
                              job_inputs["flat"]["stop"]), (raw, 2, 5))
            self.assertEqual((job_inputs["dark"]["start"],
                              job_inputs["dark"]["stop"]), (0, 2))
            self.assertEqual((job_inputs["data"]["start"],
                              job_inputs["data"]["stop"]), (5, -1))
            self.assertEqual((job_inputs["metadata"]["start"],
                              job_inputs["metadata"]["stop"]), (5, -1))
            # Flats before and after the projections: the previous flat
            # field cleared (the image key's images are used)
            self.assertEqual(tab.path_edits["flat"].text(), raw)
            with h5py.File(nxs, "a") as file:
                path_key = "entry1/tomo_entry/instrument/detector/image_key"
                saved_keys = file[path_key][()]
                del file[path_key]
                file[path_key] = np.array([2, 2, 1, 1, 0, 0, 0, 0, 1])
            tab.set_input("metadata", nxs)
            self.assertEqual(tab.path_edits["flat"].text(), "")
            self.assertEqual(tab.path_edits["dark"].text(), raw)
            with h5py.File(nxs, "a") as file:
                del file[path_key]
                file[path_key] = saved_keys
            # Center finding: the projection index up to the last projection
            from algotomgui.lib.center_interactions import CenterFinder
            center = CenterFinder()
            try:
                center.set_input("metadata", nxs)
                self.assertEqual(center.spin_proj_index.maximum(), 3)
                center.set_index_range("data", {"start": 6, "stop": -1})
                self.assertEqual(center.spin_proj_index.maximum(), 2)
            finally:
                center.close()
            # Back to the default rule, then other data: Start/Stop reset
            util.set_read_rule(util.READ_RULE_DEFAULT)
            tab.set_input("data", self.path)
            for kind in ("data", "metadata"):
                self.assertEqual(tuple(tab.index_range(kind).values()),
                                 (0, -1))
            tab.set_index_range("flat", {"start": 2, "stop": 5})
            tab.reset_ranges()
            self.assertEqual(tuple(tab.index_range("flat").values()),
                             (0, -1))
            util.set_read_rule(util.READ_RULE_DLS)
            # Flats also after the projections: not one range, left to the
            # image key
            import algotomgui.lib.recon_utilities as rutil
            with h5py.File(nxs, "a") as file:
                del file["entry1/tomo_entry/instrument/detector/image_key"]
                file["entry1/tomo_entry/instrument/detector/image_key"] = \
                    np.array([2, 2, 1, 1, 0, 0, 0, 0, 1])
            self.assertEqual(rutil.image_key_ranges(rutil.find_image_key(
                nxs)), {"data": (4, 8), "dark": (0, 2)})
        finally:
            util.set_read_rule(util.READ_RULE_DEFAULT)
            tab.close()
        self.assertFalse(util.image_key_layout())

    def test_flat_field_on_projection_and_sinogram(self):
        tab = self.tab
        tab.set_flat_path(os.path.join(self.folder.name, "flat_00000.hdf"))
        self.assertEqual(tab.combo_flat_key.currentText(), "entry/data/data")
        tab.edit_flat_ratio.setText("2.0")
        tab.apply_flat_field()
        self.wait()
        # Without dark field: image / (ratio x flat)
        np.testing.assert_allclose(tab.preview_shown,
                                   self.proj[0] / (2.0 * self.flat),
                                   rtol=1e-5)
        self.show_slice(1, 2)
        np.testing.assert_allclose(tab.preview_shown,
                                   self.proj[:, 2] / (2.0 * self.flat[2]),
                                   rtol=1e-5)
        self.assertEqual(tab.lbl_flat_info.text(), "Flat-field corrected")
        tab.remove_flat_field()
        np.testing.assert_allclose(tab.preview_shown, self.proj[:, 2])
        self.assertEqual(tab.lbl_flat_info.text(), "")


class SharedUiFixesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.folder.cleanup()

    def test_context_menus_of_unreadable_folders(self):
        from unittest import mock
        from PySide6.QtWidgets import QMenu
        import algotomgui.lib.interactions as inter
        folder = self.folder.name
        os.mkdir(os.path.join(folder, "sub"))
        with open(os.path.join(folder, "a.txt"), "w") as file:
            file.write("x")
        tab = BrowserTab(folder)

        class Menu(QMenu):
            def exec(self, *_args):
                return None
        try:
            tab.load_in_viewer = tab.compare_func = lambda *a: None
            item = tab.tree.topLevelItem(0)
            tab.list_files.addItem("a.txt")
            with mock.patch.object(inter.util, "find_files",
                                   side_effect=PermissionError("denied")), \
                    mock.patch.object(inter, "QMenu", Menu), \
                    mock.patch.object(tab.tree, "itemAt",
                                      return_value=item):
                tab.on_tree_context_menu(QPointF(0, 0).toPoint())
                tab.on_file_context_menu(QPointF(0, 0).toPoint())
                self.assertEqual(tab.loadable_as(folder), [])
            # Paths on different drives (Windows): no common path
            with mock.patch.object(inter.os.path, "commonpath",
                                   side_effect=ValueError("drives")), \
                    mock.patch.object(inter.rutil, "SETTINGS",
                                      {"output_base": folder}):
                tab.exec_output_check = lambda box: None
                self.assertTrue(tab.check_output_base())
        finally:
            delete_widget(tab)

    def test_editor_keeps_latin1_and_bom(self):
        from algotomgui.lib.script_editor import ScriptEditor
        folder = self.folder.name
        latin = os.path.join(folder, "latin.py")
        data = "# caf\xe9 \xb5m\r\nx = 1\r\n".encode("latin-1")
        with open(latin, "wb") as file:
            file.write(data)
        bom = os.path.join(folder, "bom.py")
        with open(bom, "wb") as file:
            file.write(b"\xef\xbb\xbfy = '\xc3\xa9'\n")
        for path, expected in ((latin, data),
                               (bom, b"\xef\xbb\xbfy = '\xc3\xa9'\n")):
            dialog = ScriptEditor(None, path)
            try:
                self.assertIsNone(dialog.syntax_error)
                self.assertTrue(dialog.save())
            finally:
                delete_widget(dialog)
            with open(path, "rb") as file:
                self.assertEqual(file.read(), expected)
        from algotomgui.lib.script_editor import check_syntax
        self.assertIsNone(check_syntax("\ufeffx = 1\n", "a.py"))

    def test_enter_in_picker_folder_field_doesnt_accept(self):
        from PySide6.QtTest import QTest
        from algotomgui.lib.dataset_picker import DatasetPicker
        folder = self.folder.name
        sub = os.path.join(folder, "sub")
        os.mkdir(sub)
        dialog = DatasetPicker(None, "Pick", folder)
        try:
            accepted = []
            dialog.accepted.connect(lambda: accepted.append(True))
            dialog.show()
            dialog.edit_folder.setFocus()
            dialog.edit_folder.setText(sub)
            QTest.keyClick(dialog.edit_folder, Qt.Key_Return)
            self.assertEqual(dialog.root, sub)
            self.assertEqual(accepted, [])
            self.assertTrue(dialog.isVisible())
        finally:
            delete_widget(dialog)


if __name__ == "__main__":
    unittest.main()
