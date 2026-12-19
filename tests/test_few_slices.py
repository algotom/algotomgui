import atexit
import gc
import json
import glob
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.utilities as util
from algotomgui.lib.recon_interactions import FewSlicesRecon

HEIGHT = 8

# The tests never use the user's configuration (e.g. the Workflow manager
# reopens the last job list); this module is imported by the other tests
CONFIG_FOLDER = tempfile.TemporaryDirectory()
atexit.register(CONFIG_FOLDER.cleanup)
util.get_config_path = lambda: os.path.join(CONFIG_FOLDER.name,
                                            "config.json")


def delete_widget(widget):
    """Delete a closed widget now: hidden widgets left by a test (with their
    unparented plot menus) slow down the following ones."""
    widget.close()
    widget.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()


def close_gui(gui):
    gui.shutdown()
    delete_widget(gui.main_win)


def make_projections(total, width, axis, num_angle, seed=0):
    """Projections (flat 1000, dark 10, with noise) of an off-axis disc
    rotating around column 'axis', and their angles (degrees)."""
    angles = np.linspace(0.0, total, num_angle)
    theta = np.deg2rad(angles)[:, None]
    s = np.arange(width)[None, :] - axis
    shift = 30.0 * np.cos(theta) + 10.0 * np.sin(theta)
    chord = 2 * np.sqrt(np.clip(8.0 ** 2 - (s - shift) ** 2, 0, None))
    sinogram = 990.0 * np.exp(-0.02 * chord) + 10.0
    projections = np.repeat(sinogram[:, None, :], HEIGHT, axis=1)
    noise = np.random.default_rng(seed).normal(0, 2.0, projections.shape)
    return np.float32(projections + noise), angles


def write_scan(folder, name, total, width, axis, num_angle):
    """raw/<name>/proj_00000.hdf, raw/<name>/<name>.nxs (metadata with an
    external link to the projections, and the angles) and the flat/dark
    fields in raw/<name>_refs/."""
    scan = Path(folder) / "raw" / name
    refs = Path(folder) / "raw" / f"{name}_refs"
    scan.mkdir(parents=True)
    refs.mkdir()
    projections, angles = make_projections(total, width, axis, num_angle)
    proj_file = scan / "proj_00000.hdf"
    with h5py.File(proj_file, "w") as file:
        file.create_dataset("entry/data/data", data=projections)
    meta_file = scan / f"{name}.nxs"
    with h5py.File(meta_file, "w") as file:
        file["entry/data/data"] = h5py.ExternalLink("proj_00000.hdf",
                                                    "entry/data/data")
        file.create_dataset("entry/data/rotation_angle", data=angles)
    paths = {"data": str(proj_file), "metadata": str(meta_file)}
    for kind, value in (("flat", 1000.0), ("dark", 10.0)):
        path = refs / f"{kind}_00000.hdf"
        with h5py.File(path, "w") as file:
            file.create_dataset("entry/data/data", data=np.full(
                (3, HEIGHT, width), value, dtype=np.float32))
        paths[kind] = str(path)
    return paths


def make_params(paths, scan_type, output, binning=1, angle_skip=1,
                fmt="hdf"):
    return {
        "scan_type": scan_type,
        "inputs": {"data": {"path": paths["data"], "key": "entry/data/data"},
                   "flat": {"path": paths["flat"], "key": "entry/data/data"},
                   "dark": {"path": paths["dark"], "key": "entry/data/data"},
                   "metadata": {"path": paths["metadata"],
                                "angle_key": "entry/data/rotation_angle"}},
        "flat_field": {"enable": True, "averaging": "mean", "ratio": 1.0,
                       "use_dark": True},
        "cropping": {"left": 0, "right": 0},
        "downsampling": {"binning": binning, "angle_skip": angle_skip},
        "zinger_removal": {"enable": True, "threshold": 0.08, "size": 2},
        "ring_removal": [{"method": "Sorting", "size": 21}],
        "phase_filter": {"enable": False, "ratio": 100.0},
        "center": {"value": 0.0, "search_radius": 20},
        "reconstruction": {"method": "FBP", "gpu": False},
        "slices": {"start": 0, "stop": -1, "step": 3},
        "output": {"base_folder": output, "format": fmt, "run_folder": ""},
    }


class FewSlicesCoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        root = cls.folder.name
        cls.output = os.path.join(root, "processed")
        cls.standard = write_scan(root, "scan_00001", 180.0, 96, 47.5, 361)
        cls.half = write_scan(root, "scan_00002", 360.0, 120, 100.0, 721)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_flats_projections_darks_in_one_file_by_index_ranges(self):
        with h5py.File(self.standard["data"]) as file:
            proj = file["entry/data/data"][()]
        flat = np.full((3,) + proj.shape[1:], 1000.0, np.float32)
        dark = np.full((2,) + proj.shape[1:], 10.0, np.float32)
        path = os.path.join(self.folder.name, "all_in_one.hdf")
        with h5py.File(path, "w") as file:
            file.create_dataset("entry/data/data",
                                data=np.concatenate((flat, proj, dark)))
        params = make_params(self.standard, "standard", self.output)
        expected_source = core.Source(params)
        inputs = params["inputs"]
        inputs["data"].update(path=path, start=3, stop=3 + len(proj))
        inputs["flat"].update(path=path, start=0, stop=3)
        inputs["dark"].update(path=path, start=3 + len(proj), stop=-1)
        source = core.Source(params)
        try:
            self.assertEqual(source.num_proj, len(proj))
            np.testing.assert_allclose(source.sinogram(4),
                                       expected_source.sinogram(4))
            np.testing.assert_allclose(source.angles, expected_source.angles)
            # The angles are restricted like the projections
            inputs["data"]["stop"] = 3 + 100
            inputs["metadata"].update(start=0, stop=100)
            self.assertEqual(len(core.Source(params).angles), 100)
            inputs["data"]["stop"] = 3
            with self.assertRaises(ValueError):
                core.Source(params)
        finally:
            source.close()
            expected_source.close()

    def test_binning_before_flat_field_correction(self):
        import algotom.prep.correction as corr
        params = make_params(self.standard, "standard", self.output,
                             binning=2)
        params["cropping"]["left"] = 3
        with h5py.File(self.standard["data"]) as file:
            data = file["entry/data/data"][()]
        source = core.Source(params)
        try:
            # Rows 2-3, columns cropped then binned by 2
            raw = data[:, 2:4, 3:3 + 92].mean(axis=1)
            raw = raw.reshape(len(raw), 46, 2).mean(axis=2)
            expected = corr.flat_field_correction(
                raw, np.full(46, 1000.0), np.full(46, 10.0))
            np.testing.assert_allclose(source.sinogram(3), expected,
                                       rtol=1e-5)
            np.testing.assert_allclose(source.chunk(2, 4)[:, 0], expected,
                                       rtol=1e-5)
            projection = data[5, :, 3:3 + 92].reshape(4, 2, 46, 2).mean(
                axis=(1, 3))
            np.testing.assert_allclose(
                source.projection(5), (projection - 10.0) / 990.0,
                rtol=1e-5)
        finally:
            source.close()

    def test_reconstruction_options(self):
        params = make_params(self.standard, "standard", self.output)
        source = core.Source(params)
        try:
            sinogram = core.preprocess_sinogram(source.sinogram(4), params)
        finally:
            source.close()

        def rec(sino=sinogram, **options):
            return core.reconstruct(sino, 47.5, source.angles, {
                "reconstruction": dict({"method": "DFI"}, **options)})

        base = rec()
        # The angle offset rotates the slice
        np.testing.assert_allclose(rec(angle_offset=90.0),
                                   np.rot90(base, 1), atol=1e-6)
        # apply_log off: for sinograms already in absorption
        np.testing.assert_allclose(rec(-np.log(sinogram), apply_log=False),
                                   base, rtol=1e-3, atol=2e-4)
        # Circle mask of the given ratio
        self.assertEqual(rec(ratio=0.5)[2, 2], 0.0)
        self.assertGreater(np.abs(rec(filter_name="none") - base).max(),
                           1e-6)
        # A filter of another method (e.g. a tuned method): the default
        self.assertEqual(core.recon_options(
            {"method": "DFI", "filter_name": "shepp"})["filter_name"],
            "hann")
        with self.assertRaises(ValueError):
            core.recon_options({"method": "FBP", "ratio": 1.5})

    def test_distortion_correction_matches_algotom(self):
        import algotom.prep.correction as corr
        params = make_params(self.standard, "standard", self.output)
        params["cropping"]["left"] = 3
        dist = {"enable": True, "xcenter": 45.0, "ycenter": 3.5,
                "coefficients": [1.0, 1e-4, 2e-5]}
        params["distortion"] = dist
        args = (dist["xcenter"], dist["ycenter"], dist["coefficients"])
        with h5py.File(self.standard["data"]) as file:
            data = file["entry/data/data"][()]
        flat = np.full(data.shape[1:], 1000.0, dtype=np.float32)
        dark = np.full(data.shape[1:], 10.0, dtype=np.float32)
        source = core.Source(params)
        try:
            for row in (0, 4, HEIGHT - 1):
                expected = corr.flat_field_correction(
                    corr.unwarp_sinogram(data, row, *args)[:, 3:],
                    corr.unwarp_projection(flat, *args)[row, 3:],
                    corr.unwarp_projection(dark, *args)[row, 3:])
                np.testing.assert_allclose(source.sinogram(row), expected,
                                           rtol=1e-5, atol=1e-6)
            expected = corr.flat_field_correction(
                corr.unwarp_projection(data[7], *args)[:, 3:],
                corr.unwarp_projection(flat, *args)[:, 3:],
                corr.unwarp_projection(dark, *args)[:, 3:])
            np.testing.assert_allclose(source.projection(7), expected,
                                       rtol=1e-5, atol=1e-6)
        finally:
            source.close()

    def test_stopped_run_closes_the_hdf_file(self):
        params = make_params(self.standard, "standard", self.output)
        params["slices"]["step"] = 1

        def progress(text):
            # The stop signal of the GUI raises KeyboardInterrupt
            if text.startswith("Slice 3 "):
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            core.run_few_slices(params, progress)
        run = max(glob.glob(os.path.join(self.output, "scan_00001",
                                         "few_slices_*")))
        # Opens without SWMR: the file was closed cleanly
        with h5py.File(os.path.join(run, core.RECON_HDF_NAME), "r") as file:
            self.assertEqual(list(file[core.RECON_INDEX_KEY][:3]), [0, 1, 2])
            self.assertEqual(json.loads(file[core.RECON_PARAMS_KEY]
                                        .attrs["json"])["status"],
                             "cancelled")
        with open(os.path.join(run, core.RECON_PARAMS_JSON)) as file:
            self.assertEqual(json.load(file)["slices_done"], [0, 1, 2])

    def test_hdf_left_open_by_a_killed_writer(self):
        path = os.path.join(self.folder.name, "killed.hdf")
        code = ("import h5py, numpy as np, os\n"
                f"f = h5py.File({path!r}, 'w', libver='latest')\n"
                "f.create_dataset('entry/data/data', data=np.ones((3, 8, 8),"
                " np.float32))\n"
                "f.swmr_mode = True\nf.flush()\nos._exit(0)\n")
        subprocess.run([sys.executable, "-c", code], check=True)
        if os.name != "nt":
            # HDF5 on Windows opens such a file anyway (nothing to clear)
            self.assertTrue(rutil.hdf_left_open(path))
        # The Data browser still reads it (SWMR read mode)
        self.assertEqual(util.hdf_array_keys(path, 1),
                         [("entry/data/data", (3, 8, 8))])
        if rutil.clear_hdf_flags(path):
            with h5py.File(path, "r") as file:
                self.assertEqual(file["entry/data/data"].shape, (3, 8, 8))

    def test_center_and_outputs_with_and_without_binning(self):
        cases = ((self.standard, "standard", 47.5, 96),
                 (self.half, "360", 100.0, None))
        for paths, scan_type, center, size in cases:
            for binning, skip in ((1, 1), (2, 2)):
                with self.subTest(scan=scan_type, binning=binning):
                    result = core.run_few_slices(make_params(
                        paths, scan_type, self.output, binning, skip),
                        progress=None)
                    self.assertAlmostEqual(result["center"], center,
                                           delta=1.0)
                    self.assertEqual(result["indices"], [0, 3, 6])
                    image = core.read_slice(result, 0)
                    if size is not None:
                        self.assertEqual(image.shape, (size // binning,) * 2)
                    with open(os.path.join(result["run_folder"],
                                           core.RECON_PARAMS_JSON)) as file:
                        record = json.load(file)
                    self.assertEqual(record["status"], "completed")
                    self.assertEqual(record["center"]["mode"], "auto")

    def test_binned_sinogram_and_internal_references_with_angle_skip(self):
        projections, _ = make_projections(180.0, 64, 31.5, 181)
        path = os.path.join(self.folder.name, "keys.hdf")
        stack = np.concatenate((np.full((2, HEIGHT, 64), 1000.0),
                                projections, np.full((2, HEIGHT, 64), 10.0)))
        with h5py.File(path, "w") as file:
            file.create_dataset("entry/data/data", data=np.float32(stack))
            file.create_dataset("entry/instrument/image_key",
                                data=[1, 1] + [0] * 181 + [2, 2])
        paths = {"data": path, "flat": "", "dark": "", "metadata": ""}
        params = make_params(paths, "standard", self.output, 2, 2)
        params["inputs"]["metadata"] = {"path": "", "angle_key": ""}
        params["cropping"] = {"left": 2, "right": 2}
        source = core.Source(params)
        try:
            self.assertEqual(source.num_proj, 91)
            self.assertIn("image key", source.sources["dark"])
            sinogram = source.sinogram(4)
            # Binning 2 around row 4: rows 3 and 4
            rows = projections[::2, 3:5, 2:-2]
            expected = ((rows - 10.0) / 990.0).reshape(
                91, 2, 30, 2).mean(axis=(1, 3))
            np.testing.assert_allclose(sinogram, expected, atol=1e-5)
            self.assertAlmostEqual(source.to_full(source.to_binned(40.0)),
                                   40.0)
        finally:
            source.close()

    def test_angle_binning_averages_projections_and_angles(self):
        projections, _ = make_projections(180.0, 64, 31.5, 181)
        path = os.path.join(self.folder.name, "keys.hdf")
        stack = np.concatenate((np.full((2, HEIGHT, 64), 1000.0),
                                projections, np.full((2, HEIGHT, 64), 10.0)))
        with h5py.File(path, "w") as file:
            file.create_dataset("entry/data/data", data=np.float32(stack))
            file.create_dataset("entry/instrument/image_key",
                                data=[1, 1] + [0] * 181 + [2, 2])
        paths = {"data": path, "flat": "", "dark": "", "metadata": ""}
        params = make_params(paths, "standard", self.output, 1, 4)
        params["inputs"]["metadata"] = {"path": "", "angle_key": ""}
        params["downsampling"]["angle_method"] = "binning"
        source = core.Source(params)
        try:
            # 181 projections in groups of 4: the last group has 1
            self.assertEqual(source.num_proj, 46)
            angles = np.linspace(0.0, 180.0, 181)
            expected_angles = [angles[i:i + 4].mean()
                               for i in range(0, 181, 4)]
            np.testing.assert_allclose(np.rad2deg(source.angles),
                                       expected_angles)
            rows = np.float64(projections[:, 4])
            expected = np.array([rows[i:i + 4].mean(axis=0)
                                 for i in range(0, 181, 4)])
            expected = (expected - 10.0) / 990.0
            np.testing.assert_allclose(source.sinogram(4), expected,
                                       atol=1e-5)
            np.testing.assert_allclose(source.chunk(4, 5)[:, 0], expected,
                                       atol=1e-5)
            np.testing.assert_allclose(source.projection(45)[4],
                                       expected[45], atol=1e-5)
        finally:
            source.close()

    def test_folder_of_tif_files(self):
        projections, angles = make_projections(180.0, 96, 47.5, 181)
        folder = os.path.join(self.folder.name, "raw", "scan_tif")
        os.makedirs(folder)
        for num, image in enumerate(projections):
            Image.fromarray(np.float32(image)).save(
                os.path.join(folder, f"proj_{num}.tif"))
        params = make_params(self.standard, "standard", self.output, 2, 1)
        params["inputs"]["data"] = {"path": folder, "key": ""}
        params["inputs"]["metadata"] = {"path": "", "angle_key": ""}
        source = core.Source(params)
        try:
            self.assertEqual(source.shape, (181, HEIGHT, 96))
            # Natural order: proj_2 before proj_10
            self.assertTrue(source.tif_files[2].endswith("proj_2.tif"))
            expected = ((projections[:, 3:5] - 10.0) / 990.0).reshape(
                181, 2, 48, 2).mean(axis=(1, 3))
            np.testing.assert_allclose(source.sinogram(4), expected,
                                       atol=1e-5)
        finally:
            source.close()
        result = core.run_few_slices(params, progress=None)
        self.assertAlmostEqual(result["center"], 47.5, delta=1.0)
        self.assertEqual(os.path.basename(os.path.dirname(
            result["run_folder"])), "scan_tif")

    def test_center_sinogram_index_and_averaging_radius(self):
        params = make_params(self.standard, "standard", self.output)
        params["slices"] = {"start": 2, "stop": 6, "step": 2}
        self.assertEqual(core.center_row(params, HEIGHT), 4)
        params["center"]["sinogram_index"] = 1
        self.assertEqual(core.center_row(params, HEIGHT), 1)
        params["center"]["sinogram_index"] = HEIGHT
        with self.assertRaises(ValueError):
            core.center_row(params, HEIGHT)
        params["center"]["sinogram_index"] = 1
        source = core.Source(params)
        try:
            with h5py.File(self.standard["data"], "r") as file:
                rows = file["entry/data/data"][:, 0:4]
            # Rows 0 to 3 (index 1 +/- 2, within the image), corrected
            expected = ((rows - 10.0) / 990.0).mean(axis=1)
            np.testing.assert_allclose(source.sinogram(1, radius=2),
                                       expected, atol=1e-5)
            np.testing.assert_allclose(source.sinogram(1, radius=0),
                                       (rows[:, 1] - 10.0) / 990.0,
                                       atol=1e-5)
        finally:
            source.close()
        params["center"]["average_radius"] = 2
        result = core.run_few_slices(params, progress=None)
        self.assertAlmostEqual(result["center"], 47.5, delta=1.0)
        with open(os.path.join(result["run_folder"],
                               core.RECON_PARAMS_JSON)) as file:
            self.assertEqual(json.load(file)["center"]["sinogram_used"], 1)

    def test_generated_script_runs_without_the_gui(self):
        params = make_params(self.standard, "standard", self.output,
                             fmt="tif")
        folder = os.path.join(self.folder.name, "scripts")
        os.makedirs(folder, exist_ok=True)
        script = os.path.join(folder, "my_recon.py")
        json_path = rutil.save_script(script, params)
        with open(json_path) as file:
            self.assertEqual(json.load(file), params)
        with open(script) as file:
            text = file.read()
        self.assertNotIn("import algotomgui", text)
        # The parameters are only in the JSON file
        self.assertNotIn(self.standard["data"], text)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        run = subprocess.run([sys.executable, "-W", "ignore", script],
                             cwd=folder, env=env, capture_output=True,
                             text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        # Libraries may print color codes (e.g. a reset at exit) in IDEs
        text = re.sub(r"\x1b\[[0-9;]*m", "", run.stdout)
        lines = [line for line in text.strip().splitlines() if line.strip()]
        self.assertTrue(lines[0].startswith("Started: "), run.stdout)
        self.assertTrue(lines[-1].startswith("Ended (completed): "),
                        repr(run.stdout[-500:]))
        run_folder = next(line for line in lines
                          if line.startswith("Output: "))[len("Output: "):]
        self.assertEqual(sorted(os.listdir(run_folder)),
                         ["parameters.json", "rec_00000.tif",
                          "rec_00003.tif", "rec_00006.tif"])


class LiveResultsTest(unittest.TestCase):
    """Slices read by the GUI (utilities) while the script writes them."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.folder.cleanup()

    def test_swmr_hdf_slices_read_during_writing(self):
        path = os.path.join(self.folder.name, core.RECON_HDF_NAME)
        writer = core.SwmrWriter(path, [0, 5, 10], {"status": "running"})
        images = [np.full((4, 4), i, dtype=np.float32) for i in range(3)]
        writer.write(0, images[0])
        self.assertEqual(util.run_progress(self.folder.name, "hdf"), [0])
        writer.write(1, images[1])
        rows = util.run_progress(self.folder.name, "hdf")
        self.assertEqual(rows, [0, 5])
        np.testing.assert_allclose(
            util.read_run_slice(self.folder.name, "hdf", 1, 5), images[1])
        writer.write(2, images[2])
        writer.finish({"status": "completed"})
        self.assertEqual(util.run_progress(self.folder.name, "hdf"),
                         [0, 5, 10])
        with h5py.File(path, "r") as file:
            self.assertEqual(json.loads(
                file[core.RECON_PARAMS_KEY].attrs["json"])["status"],
                "completed")

    def test_tif_slices_appear_only_when_complete(self):
        folder = self.folder.name
        self.assertEqual(util.run_progress(folder, "tif"), [])
        core.save_tif_atomic(os.path.join(folder, "rec_00004.tif"),
                             np.ones((4, 4), dtype=np.float32))
        open(os.path.join(folder, "_tmp_rec_00008.tif"), "w").close()
        self.assertEqual(util.run_progress(folder, "tif"), [4])


class FewSlicesTabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.paths = write_scan(self.folder.name, "scan_00001", 180.0, 96,
                                47.5, 361)
        self.tab = FewSlicesRecon()

    def tearDown(self):
        self.tab.stop_processes()
        delete_widget(self.tab)
        self.folder.cleanup()

    def wait(self, timeout=300):
        start = time.monotonic()
        while self.tab.is_busy() and time.monotonic() - start < timeout:
            self.app.processEvents()
            time.sleep(0.05)
        for _ in range(5):
            self.app.processEvents()

    def test_inputs_from_metadata_and_flat(self):
        self.tab.set_input("metadata", self.paths["metadata"])
        self.assertEqual(self.tab.path_edits["data"].text(),
                         os.path.normpath(self.paths["data"]))
        self.assertEqual(self.tab.key_of("metadata"),
                         "entry/data/rotation_angle")
        self.tab.set_input("flat", self.paths["flat"])
        self.assertEqual(self.tab.path_edits["dark"].text(),
                         self.paths["dark"])

    def test_inputs_from_a_scan_number(self):
        """A scan number typed in a path: the nxs file of its folder (scan
        1, not 11) fills the inputs; flat/dark from a scan's datasets."""
        from unittest import mock
        tab = self.tab
        other = write_scan(self.folder.name, "scan_00011", 180.0, 96, 47.5,
                           11)
        refs = Path(self.folder.name) / "raw" / "scan_00003"
        refs.mkdir()
        with h5py.File(refs / "scan_00003.nxs", "w") as file:
            for kind, value in (("flat", 1000.0), ("dark", 10.0)):
                file.create_dataset(f"entry/data/{kind}", data=np.full(
                    (2, HEIGHT, 96), value, dtype=np.float32))
        saved = util.APP_BASE_FOLDER
        raw = os.path.join(self.folder.name, "raw")
        try:
            # raw/ in the base; the base raw/ itself (its parent's raw/)
            for number, paths, base in (("1", self.paths, self.folder.name),
                                        ("11", other, raw)):
                util.APP_BASE_FOLDER = base
                tab.path_edits["data"].setText(number)
                tab.on_path_edited("data")
                self.assertEqual(tab.path_edits["data"].text(),
                                 os.path.normpath(paths["data"]))
                self.assertEqual(tab.path_edits["metadata"].text(),
                                 paths["metadata"])
            tab.path_edits["flat"].setText("#3")
            tab.on_path_edited("flat")
            for kind in ("flat", "dark"):
                self.assertEqual(tab.path_edits[kind].text(),
                                 str(refs / "scan_00003.nxs"))
                self.assertEqual(tab.key_of(kind), f"entry/data/{kind}")
            errors = []
            with mock.patch("algotomgui.lib.rendering.QMessageBox.critical",
                            lambda *a: errors.append(a[2])):
                tab.path_edits["data"].setText("99")
                tab.on_path_edited("data")
            self.assertIn("Can't find scan 99", errors[0])
            # A dark-flat scan in Data: refused (not its dark as the data)
            with mock.patch("algotomgui.lib.rendering.QMessageBox.critical",
                            lambda *a: errors.append(a[2])):
                tab.path_edits["data"].setText("3")
                tab.on_path_edited("data")
            self.assertIn("has no tomography data", errors[-1])
            self.assertEqual(util.guess_data_key(
                ["entry/data/dark", "entry/data/flat"]), "")
            self.assertEqual(tab.path_edits["data"].text(),
                             os.path.normpath(other["data"]))
        finally:
            util.APP_BASE_FOLDER = saved

    def test_flat_and_dark_linked_by_the_metadata(self):
        tab = self.tab
        # No link to references: the flat and dark fields are left as is
        tab.set_input("flat", self.paths["flat"])
        tab.set_input("metadata", self.paths["metadata"])
        self.assertEqual(tab.path_edits["flat"].text(), self.paths["flat"])
        self.assertEqual(tab.path_edits["dark"].text(), self.paths["dark"])
        # As at the beamline: links to the files of a dark-flat scan
        refs = os.path.join(self.folder.name, "assets", "scan_00000")
        os.makedirs(refs)
        linked = {}
        for kind in ("flat", "dark"):
            linked[kind] = os.path.join(refs, f"{kind}_det_0001.h5")
            with h5py.File(linked[kind], "w") as file:
                file["entry/data/data"] = np.ones((2, HEIGHT, 96),
                                                  np.float32)
        meta = os.path.join(self.folder.name, "scan_00002.nxs")
        with h5py.File(meta, "w") as file:
            file["entry/data/data"] = h5py.ExternalLink(
                self.paths["data"], "entry/data/data")
            file["entry/data/rotation_angle"] = np.linspace(0, 180, 361)
            for kind in ("flat", "dark"):
                file[f"entry/data/{kind}"] = h5py.ExternalLink(
                    linked[kind], "entry/data/data")
        # Set as metadata, or as tomography data (it is a scan's metadata)
        for kind in ("metadata", "data"):
            tab.set_path("flat", self.paths["flat"])
            tab.set_path("dark", self.paths["dark"])
            tab.set_input(kind, meta)
            self.assertEqual(tab.path_edits["metadata"].text(), meta)
            self.assertEqual(tab.path_edits["data"].text(),
                             os.path.normpath(self.paths["data"]))
            for ref in ("flat", "dark"):
                self.assertEqual(tab.path_edits[ref].text(), linked[ref])
                self.assertEqual(tab.key_of(ref), "entry/data/data")
        # Batch add without a dark-flat scan: the ones the metadata links
        import algotomgui.lib.job_core as jcore
        template = make_params(self.paths, "standard", self.folder.name)
        inputs, problems = jcore.scan_inputs(template, meta)
        self.assertEqual(problems, [])
        self.assertEqual(inputs["flat"]["path"], linked["flat"])
        self.assertEqual(inputs["dark"]["path"], linked["dark"])

    def test_configuration_round_trip_and_run_record(self):
        tab = self.tab
        tab.set_input("metadata", self.paths["metadata"])
        tab.set_input("flat", self.paths["flat"])
        tab.combo_scan.setCurrentIndex(1)
        tab.check_use_dark.setChecked(False)
        tab.edit_ratio.setText("2")
        tab.spin_crop_left.setValue(3)
        tab.spin_binning.setValue(2)
        tab.spin_angle_skip.setValue(3)
        tab.check_zinger.setChecked(False)
        tab.ring_list.combo_method.setCurrentText("FFT")
        tab.ring_list.add_selected()
        tab.ring_list.add_method("Wavelet-FFT", {
            "level": 3, "wavelet_name": "sym8", "window_name": "butter",
            "sort": "true"})
        coef_file = os.path.join(self.folder.name, "coefficients.txt")
        with open(coef_file, "w") as file:
            file.write("xcenter = 47.5\nycenter = 3.5\nfactor0 = 1.0\n"
                       "factor1 = 0.0\nfactor2 = 1.5e-05\n")
        tab.load_distortion_file(coef_file)
        tab.check_phase.setChecked(True)
        tab.edit_phase_ratio.setText("250")
        tab.edit_phase_pad.setText("40")
        tab.check_phase_log.setChecked(False)
        tab.edit_center.setText("45.25")
        tab.spin_center_index.setValue(3)
        tab.spin_average_radius.setValue(2)
        tab.spin_center_window.setValue(40)
        tab.combo_center_side.setCurrentText("Right")
        tab.check_center_overlap.setChecked(True)
        tab.combo_method.setCurrentText("DFI")
        tab.combo_filter.setCurrentText("hamming")
        tab.edit_recon_ratio.setText("0.8")
        tab.edit_angle_offset.setText("12.5")
        tab.check_recon_log.setChecked(False)
        tab.spin_start.setValue(1)
        tab.spin_step.setValue(2)
        tab.combo_format.setCurrentText("tif")
        rutil.set_settings(output_base=os.path.join(self.folder.name, "out"))
        params = tab.collect_params()
        self.assertEqual(params["reconstruction"], {
            "enable": True, "method": "DFI", "apply_log": False,
            "ratio": 0.8, "angle_offset": 12.5, "filter_name": "hamming"})
        self.assertEqual(params["ring_removal"][-1], {
            "level": 3, "size": 1.0, "wavelet_name": "sym8",
            "window_name": "butter", "sort": True, "method": "Wavelet-FFT"})
        self.assertEqual(params["distortion"], {
            "enable": True, "xcenter": 47.5, "ycenter": 3.5,
            "coefficients": [1.0, 0.0, 1.5e-05]})
        self.assertEqual(params["phase_filter"], {
            "enable": True, "ratio": 250.0, "pad": 40, "apply_log": False})
        with self.assertRaises(ValueError):
            core.ring_params("Interpolation", {"kind": "nearest"})
        # Parameters of find_center_360 only (half-acquisition scan)
        self.assertEqual(params["center"], {
            "value": 45.25, "sinogram_index": 3, "average_radius": 2,
            "win_width": 40, "side": 1, "denoise": True, "norm": True,
            "use_overlap": True})
        other = FewSlicesRecon()
        try:
            other.apply_params(json.loads(json.dumps(params)))
            self.assertEqual(other.collect_params(), params)
            # A run record (parameters.json of a run folder) also loads
            record = core.run_few_slices(params, progress=None)
            with open(os.path.join(record["run_folder"],
                                   core.RECON_PARAMS_JSON)) as file:
                other.apply_params(json.load(file))
            self.assertEqual(other.collect_params(), params)
        finally:
            other.close()

    def test_gpu_failure_gives_a_short_message(self):
        """A GPU reconstruction that fails (here, as a driver crash on
        Windows: OSError) ends the run with one message and suggestions,
        not numba's traceback; the tab shows it."""
        from unittest import mock
        # The script's Python: numba sees a GPU, the GPU FBP fails
        site = os.path.join(self.folder.name, "site")
        os.makedirs(site)
        with open(os.path.join(site, "sitecustomize.py"), "w") as file:
            file.write(
                "import numba.cuda\n"
                "import algotom.rec.reconstruction as rec\n"
                "numba.cuda.is_available = lambda: True\n"
                "original = rec.fbp_reconstruction\n"
                "def fbp(*args, gpu=False, **kwargs):\n"
                "    if gpu:\n"
                "        raise OSError('exception: access violation reading "
                "0xFFFFFFFFFFFFFFFF')\n"
                "    return original(*args, gpu=gpu, **kwargs)\n"
                "rec.fbp_reconstruction = fbp\n")
        tab = self.tab
        statuses = []
        tab.status_func = statuses.append
        tab.set_input("metadata", self.paths["metadata"])
        tab.set_input("flat", self.paths["flat"])
        tab.check_gpu.setChecked(True)
        tab.edit_center.setText("47.5")
        rutil.set_settings(output_base=os.path.join(self.folder.name, "out"))
        shown = []
        path = os.pathsep.join(filter(None, [site, os.environ.get(
            "PYTHONPATH", "")]))
        with mock.patch.dict(os.environ, {"PYTHONPATH": path}), \
                mock.patch("algotomgui.lib.recon_interactions.QMessageBox."
                           "critical", lambda *a: shown.append(a[1:])):
            tab.run_reconstruction()
            self.wait()
        log = tab.text_log.toPlainText()
        self.assertIn(core.GPU_ERROR_MESSAGE, log)
        self.assertIn("(Cause: OSError: exception: access violation", log)
        self.assertNotIn("Traceback", log)
        self.assertIn("Ended (failed)", log)
        self.assertEqual(shown, [("GPU reconstruction failed",
                                  core.GPU_ERROR_MESSAGE)])
        self.assertTrue(statuses[-1].startswith("GPU reconstruction failed"))
        # The run record (job status): the message on one line
        with open(os.path.join(tab.run_folder, "parameters.json")) as file:
            status = json.load(file)["status"]
        self.assertTrue(status.startswith("failed: GPU reconstruction "
                                          "failed: the NVIDIA driver"))
        self.assertNotIn("\n", status)
        # A crash (Linux: SIGSEGV) of a GPU run: the same suggestions
        params = {"reconstruction": {"method": "FBP", "gpu": True}}
        self.assertIn("probably because the NVIDIA driver",
                      core.gpu_failure("", -11, params))
        self.assertIsNone(core.gpu_failure("", -11, {"reconstruction": {
            "method": "FBP", "gpu": False}}))
        self.assertIsNone(core.gpu_failure("Ended (failed)", 1, params))
        # Terminal colour codes are not kept in the log
        self.assertNotIn("\x1b[", log)

    def test_run_creates_run_folder_with_script_and_shows_slices(self):
        tab = self.tab
        tab.set_input("metadata", self.paths["metadata"])
        tab.set_input("flat", self.paths["flat"])
        tab.ring_list.list.clear()
        tab.ring_list.combo_method.setCurrentText("Sorting")
        tab.ring_list.add_selected()
        tab.spin_step.setValue(3)
        tab.spin_binning.setValue(2)
        tab.check_gpu.setChecked(False)
        rutil.set_settings(output_base=os.path.join(self.folder.name, "out"))
        tab.run_reconstruction()
        self.assertTrue(tab.is_busy())
        self.wait()
        self.assertFalse(tab.is_busy())
        run = os.path.join(self.folder.name, "out", "scan_00001", "few_slices_001")
        self.assertEqual(sorted(os.listdir(run)),
                         ["few_slices_reconstruction.py", "parameters.json",
                          "reconstruction.hdf", "run.log"])
        self.assertEqual(tab.result["indices"], [0, 3, 6])
        # The latest slice is shown
        self.assertEqual(tab.slider_index.value(), 2)
        self.assertIn("completed", tab.lbl_output.text())
        with open(os.path.join(run, "parameters.json")) as file:
            self.assertAlmostEqual(json.load(file)["center"]["used"], 47.5,
                                   delta=1.0)
        self.assertEqual(tab.p_img.image_item.raw_data.shape, (48, 48))
        log = tab.text_log.toPlainText()
        self.assertIn("Started: ", log)
        self.assertIn("Ended (completed): ", log)
        with open(os.path.join(run, "parameters.json")) as file:
            self.assertEqual(json.load(file)["downsampling"]["binning"], 2)

    def test_reset_fits_the_view_without_clearing_it(self):
        from algotomgui.lib.interactions import AlgotomGuiInteraction
        gui = AlgotomGuiInteraction()
        try:
            tab = gui.few_slices
            gui.main_win.tab_widget.setCurrentWidget(tab)
            tab.show_image(tab.p_img, np.ones((20, 30), np.float32))
            tab.p_img.vb.setXRange(5, 8, padding=0)
            # Histogram limits set by dragging: kept for the next slice
            hist = tab.image_histogram
            hist.show("slice", np.ones((20, 30), np.float32))
            hist.widget.item.setLevels(0.2, 0.6)
            hist.timer.stop()
            hist.apply_levels()
            self.assertEqual(tab.p_img.image_item.contrast_levels,
                             (0.2, 0.6))
            gui.reset_display()
            self.assertIsNotNone(tab.p_img.image_item.raw_data)
            self.assertTrue(all(tab.p_img.vb.autoRangeEnabled()))
            # Reset restores automatic limits
            self.assertIsNone(tab.p_img.image_item.contrast_levels)
            self.assertIsNone(hist.user_levels("slice"))
        finally:
            close_gui(gui)

    def test_first_run_asks_for_the_output_base(self):
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        from algotomgui.lib.interactions import AlgotomGuiInteraction
        gui = AlgotomGuiInteraction()
        saved = (QMessageBox.question, QFileDialog.getExistingDirectory)
        try:
            tab = gui.few_slices
            tabs = gui.main_win.tab_widget
            tabs.setCurrentWidget(tab)
            tab.set_input("metadata", self.paths["metadata"])
            tab.set_input("flat", self.paths["flat"])
            gui.jobs.edit_output.setText("")
            gui.jobs.output_folder = ""
            rutil.set_settings(output_base="")
            shown = []
            # Cancelled: the Data browser (Output base) is shown, nothing
            # is run
            QMessageBox.question = staticmethod(
                lambda *a, **k: shown.append(tabs.currentWidget()) or
                QMessageBox.Cancel)
            with self.assertRaisesRegex(ValueError, "output base"):
                tab.collect_params()
            self.assertEqual(shown, [gui.browser])
            self.assertIs(tabs.currentWidget(), gui.browser)
            # Selected: kept in the Settings, back to the tab
            tabs.setCurrentWidget(tab)
            base = os.path.join(self.folder.name, "first_base")
            os.makedirs(base, exist_ok=True)
            QMessageBox.question = staticmethod(
                lambda *a, **k: QMessageBox.Ok)
            QFileDialog.getExistingDirectory = staticmethod(
                lambda *a, **k: base)
            params = tab.collect_params()
            self.assertEqual(params["output"]["base_folder"], base)
            self.assertEqual(gui.jobs.edit_output.text(), base)
            self.assertEqual(gui.browser.lbl_output_base.text(), base)
            self.assertIs(tabs.currentWidget(), tab)
        finally:
            QMessageBox.question, QFileDialog.getExistingDirectory = saved
            close_gui(gui)
        self.assertIsNone(rutil.ASK_OUTPUT_BASE)

    def test_warnings_and_errors_shown_in_the_gui(self):
        import threading
        import warnings
        from PySide6.QtCore import qWarning
        from algotomgui.lib import messages
        from algotomgui.lib.interactions import AlgotomGuiInteraction
        dialogs = []

        class Box:
            Critical = 0

            def __init__(self, _icon, _title, text, parent=None):
                dialogs.append(text)

            def setDetailedText(self, _text):
                pass

            def exec(self):
                pass
        saved = messages.QMessageBox
        messages.QMessageBox = Box
        gui = AlgotomGuiInteraction()
        try:
            status = gui.main_win.lbl_status
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                warnings.warn("values overflowed", RuntimeWarning)
            gui.app.processEvents()
            self.assertIn("values overflowed", status.text())
            qWarning("a Qt problem")
            gui.app.processEvents()
            self.assertIn("a Qt problem", status.text())

            def fail():
                raise ValueError("worker failed")
            thread = threading.Thread(target=fail)
            thread.start()
            thread.join()
            gui.app.processEvents()
            self.assertEqual(status.text(), "Error: worker failed")
            self.assertEqual(dialogs, ["worker failed"])
        finally:
            close_gui(gui)
            messages.QMessageBox = saved
        self.assertIsNot(warnings.showwarning,
                         gui.messages.on_python_warning)

    def test_steps_collapse_with_a_summary(self):
        tab = self.tab
        steps = {g.title.text(): g for g in tab.step_groups}
        ffc = steps["Flat-field correction"]
        phase = steps["Phase filter"]
        zinger = steps["Zinger removal"]
        # All collapsed at start; zinger removal on by default
        self.assertFalse(any(g.is_expanded() for g in tab.step_groups))
        self.assertTrue(tab.check_zinger.isChecked())
        self.assertEqual(zinger.summary.text(), "Threshold 0.08 · Size 2")
        # Header: number, enable check box, name
        self.assertEqual(phase.number.text(), "7.")
        self.assertIs(phase.check, tab.check_phase)
        self.assertEqual(tab.check_phase.text(), "")
        self.assertEqual(phase.summary.text(), "Off")
        tab.check_phase.setChecked(True)
        self.assertTrue(phase.is_expanded())
        # Collapsed: a summary that follows the parameters
        self.assertEqual(ffc.summary.text(), "Mean · Dark correction")
        tab.combo_ref_avg.setCurrentText("median")
        tab.check_use_dark.setChecked(False)
        self.assertEqual(ffc.summary.text(), "Median")
        ffc.toggle()
        self.assertTrue(ffc.is_expanded())
        self.assertEqual(ffc.summary.text(), "")

    def test_angles_added_manually(self):
        from PySide6.QtWidgets import QDialog, QMessageBox
        import algotomgui.lib.angles_script as angles_script
        tab = self.tab
        errors = []
        saved = QMessageBox.critical
        QMessageBox.critical = staticmethod(
            lambda _p, _t, text, *a, **k: errors.append(text))
        try:
            # No data: an error, no editor
            tab.exec_angles = lambda dialog: self.fail("editor opened")
            tab.add_angles_manually()
            self.assertIn("tomography data first", errors[0])
        finally:
            QMessageBox.critical = saved
        tab.set_input("data", self.paths["data"])
        count = tab.projection_count()
        rutil.set_settings(output_base=os.path.join(self.folder.name,
                                                    "angles_out"))
        outputs = []

        def edit(dialog):
            self.assertIn(f"num_projection = {count}",
                          dialog.editor.toPlainText())
            # A wrong number of angles: the dialog stays open
            dialog.editor.setPlainText("import numpy as np\n"
                                       "angles = np.arange(5)")
            dialog.add()
            self.assertIn("5 angles", dialog.output.toPlainText())
            self.assertIsNone(dialog.angles)
            # Custom angles (not uniform), printed
            dialog.editor.setPlainText(
                "import numpy as np\n"
                f"angles = np.linspace(0, 180, {count}) ** 1.01\n"
                "print(angles.max())")
            dialog.add()
            outputs.append(dialog.output.toPlainText())
            return dialog.result()
        tab.exec_angles = edit
        path = tab.add_angles_manually()
        expected = np.linspace(0, 180, count) ** 1.01
        self.assertIn(f"{expected.max():.4f}"[:6], outputs[0])
        self.assertEqual(tab.path_edits["metadata"].text(), path)
        self.assertEqual(tab.key_of("metadata"), angles_script.ANGLES_KEY)
        self.assertTrue(os.path.isfile(os.path.join(os.path.dirname(path),
                                                    "angles_script.py")))
        inputs = tab.collect_inputs()
        np.testing.assert_allclose(core.read_angles(
            inputs["metadata"]["path"], inputs["metadata"]["angle_key"]),
            expected)

    def test_clear_resets_inputs_and_ranges_of_all_tabs(self):
        from algotomgui.lib.interactions import AlgotomGuiInteraction
        gui = AlgotomGuiInteraction()
        try:
            for tab in gui.input_tabs:
                tab.path_edits["data"].setText(self.paths["data"])
                tab.edited_paths["data"] = self.paths["data"]
                tab.set_index_range("data", {"start": 5, "stop": 9})
                tab.set_index_range("flat", {"start": 1, "stop": 3})
            gui.full.clear_inputs()
            for tab in gui.input_tabs:
                self.assertEqual(tab.path_edits["data"].text(), "")
                for kind in tab.path_edits:
                    self.assertEqual(tab.index_range(kind),
                                     {"start": 0, "stop": -1})
        finally:
            close_gui(gui)

    def test_input_and_output_bases_kept_for_next_session(self):
        from PySide6.QtWidgets import QFileDialog
        from algotomgui.lib.interactions import AlgotomGuiInteraction
        inputs = os.path.join(self.folder.name, "inputs_base")
        outputs = os.path.join(inputs, "tomography", "processed")
        proposal = os.path.join(self.folder.name, "proposal", "tomography")
        processed = os.path.join(proposal, "processed")
        for folder in (inputs, processed):
            os.makedirs(folder, exist_ok=True)
        saved = QFileDialog.getExistingDirectory
        gui = AlgotomGuiInteraction()
        browser = gui.browser
        shown = []

        def answer(text):
            """Click the button of this text (the question), or close
            (information)."""
            def run(box):
                shown.append(box.text())
                if text:
                    [b for b in box.buttons() if b.text() == text][0].click()
            return run
        try:
            # No output base left by other tests
            gui.jobs.edit_output.setText("")
            gui.jobs.on_output_entered()
            # A new input base: <base>/tomography/processed suggested; it
            # doesn't exist: asked, Create makes it the output base
            browser.exec_output_check = answer("Create")
            QFileDialog.getExistingDirectory = staticmethod(
                lambda *a, **k: inputs)
            browser.select_base_folder()
            self.assertIn("doesn't exist", shown[-1])
            self.assertIn(outputs, shown[-1])
            self.assertTrue(os.path.isdir(outputs))
            self.assertEqual(rutil.output_base(), outputs)
            self.assertEqual(browser.lbl_output_base.text(), outputs)
            # The same suggestion again: nothing asked
            self.assertEqual(browser.suggest_output_base(), "unchanged")
            self.assertEqual(len(shown), 1)
            # A tomography folder: <base>/processed (not tomography/
            # tomography/processed); it exists: set, the user is told
            browser.exec_output_check = answer(None)
            browser.set_base_folder(proposal + os.sep)
            self.assertEqual(browser.suggested_output_base(proposal),
                             processed)
            self.assertEqual(browser.suggest_output_base(), "set")
            self.assertIn("existing folder", shown[-1])
            self.assertEqual(rutil.output_base(), processed)
            # Not created: Keep current leaves the output base
            other = os.path.join(self.folder.name, "other")
            os.makedirs(other)
            browser.set_base_folder(other)
            browser.exec_output_check = answer("Keep current")
            self.assertEqual(browser.suggest_output_base(), "kept")
            self.assertFalse(os.path.exists(os.path.join(
                other, "tomography")))
            self.assertEqual(rutil.output_base(), processed)
            # Choose another...: the output base dialog, started in the
            # input base
            starts = []
            QFileDialog.getExistingDirectory = staticmethod(
                lambda _parent, _title, start, *a, **k:
                starts.append(start) or outputs)
            browser.exec_output_check = answer("Choose another...")
            self.assertEqual(browser.suggest_output_base(), "chosen")
            self.assertEqual(starts, [other])
            self.assertEqual(rutil.output_base(), outputs)
            browser.set_base_folder(inputs)
            util.update_config(base_folder=inputs)
        finally:
            QFileDialog.getExistingDirectory = saved
            close_gui(gui)
        # The next session: both back
        gui = AlgotomGuiInteraction()
        try:
            self.assertEqual(gui.browser.lbl_base_folder.text(), inputs)
            self.assertEqual(gui.browser.lbl_output_base.text(), outputs)
            self.assertEqual(rutil.output_base(), outputs)
        finally:
            close_gui(gui)

    def test_run_without_reconstruction_saves_sinograms(self):
        tab = self.tab
        tab.set_input("metadata", self.paths["metadata"])
        tab.set_input("flat", self.paths["flat"])
        tab.check_recon.setChecked(False)
        self.assertFalse(tab.group_center.isEnabled())
        self.assertFalse(tab.combo_method.isEnabled())
        # The center is not needed: an invalid one is not used
        tab.edit_center.setText("-5")
        tab.spin_step.setValue(4)
        tab.combo_format.setCurrentText("tif")
        rutil.set_settings(output_base=os.path.join(self.folder.name, "sino"))
        # A previous result, zoomed in, is cleared when running
        tab.show_image(tab.p_img, np.ones((20, 30), np.float32))
        tab.p_img.vb.setXRange(5, 8, padding=0)
        tab.run_reconstruction()
        self.assertIsNone(tab.p_img.image_item.raw_data)
        self.assertTrue(all(tab.p_img.vb.autoRangeEnabled()))
        self.wait()
        run = tab.run_folder
        self.assertEqual(sorted(n for n in os.listdir(run)
                                if n.endswith(".tif")),
                         ["sino_00000.tif", "sino_00004.tif"])
        with open(os.path.join(run, "parameters.json")) as file:
            record = json.load(file)
        self.assertEqual(record["center"]["mode"], "none")
        self.assertIsNone(record["center"]["used"])
        self.assertEqual(record["status"], "completed")
        # A sinogram (projections x columns) is shown
        self.assertEqual(tab.p_img.image_item.raw_data.shape[1], 96)
        self.assertIn("2 sinogram(s)", tab.lbl_output.text())


class RobustnessTest(unittest.TestCase):
    """Angles with mid-scan flats, script process, config files, metadata
    and file conversions."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = self.folder.name

    def tearDown(self):
        self.folder.cleanup()

    def test_angles_of_the_data_range_with_flats_in_the_middle(self):
        keys = np.array([2] * 10 + [1] * 20 + [0] * 100 + [1] * 20 +
                        [0] * 100 + [1] * 20)
        angles = np.linspace(0.0, 180.0, len(keys))
        path = os.path.join(self.root, "scan.nxs")
        with h5py.File(path, "w") as file:
            file.create_dataset("entry/data/data",
                                data=np.ones((len(keys), 4, 16), np.float32))
            file.create_dataset("entry/image_key", data=keys)
            file.create_dataset("entry/angles", data=angles)
        paths = {"data": path, "flat": "", "dark": "", "metadata": path}
        params = make_params(paths, "standard", self.root)
        params["flat_field"]["enable"] = False
        inputs = params["inputs"]
        inputs["data"].update(image_key={"path": path,
                                         "key": "entry/image_key"})
        inputs["metadata"]["angle_key"] = "entry/angles"
        # Angles cut to the data range (first..last projection, 220 frames
        # with the 20 flats in the middle), as the GUI does
        first, last = 30, 250
        inputs["data"].update(start=first, stop=last)
        inputs["metadata"].update(start=first, stop=last)
        source = core.Source(params)
        try:
            proj = np.flatnonzero(keys == 0)
            self.assertEqual(source.num_proj, 200)
            np.testing.assert_allclose(source.angles,
                                       np.deg2rad(angles[proj]))
        finally:
            source.close()
        # All the angles, or those of the projections only, still work
        inputs["metadata"].update(start=0, stop=-1)
        source = core.Source(params)
        try:
            np.testing.assert_allclose(source.angles,
                                       np.deg2rad(angles[proj]))
        finally:
            source.close()

    @unittest.skipIf(os.name == "nt", "POSIX process groups")
    def test_kill_ends_a_child_keeping_the_output_pipe(self):
        script = os.path.join(self.root, "script.py")
        with open(script, "w", encoding="utf-8") as file:
            file.write("import subprocess\n"
                       "print('d\u00e9but', flush=True)\n"
                       "subprocess.Popen(['sleep', '30'])\n")
        log = os.path.join(self.root, "run.log")
        process = rutil.ScriptProcess(sys.executable, script, log)
        process.process.wait(10)
        # The child 'sleep' keeps the pipe open after the script exited
        time.sleep(0.2)
        self.assertTrue(process.is_running())
        start = time.monotonic()
        process.kill()
        process.reader.join(5)
        self.assertFalse(process.is_running())
        self.assertLess(time.monotonic() - start, 5)
        self.assertTrue(process.process.stdout.closed)
        with open(log, encoding="utf-8") as file:
            self.assertIn("d\u00e9but", file.read())
        self.assertEqual(process.new_lines(), ["d\u00e9but"])

    def test_script_process_with_an_unwritable_log(self):
        with self.assertRaises(OSError):
            rutil.ScriptProcess(sys.executable, os.path.join(
                self.root, "script.py"), os.path.join(
                self.root, "missing", "run.log"))

    def test_config_written_atomically_and_corrupt_file_kept(self):
        path = util.get_config_path()
        try:
            util.save_config({"a": 1})
            self.assertEqual(util.load_config(), {"a": 1})
            self.assertEqual([n for n in os.listdir(os.path.dirname(path))
                              if n.endswith(".tmp")], [])
            for text in ("[1, 2]", "{broken"):
                with open(path, "w", encoding="utf-8") as file:
                    file.write(text)
                self.assertIsNone(util.load_config())
                util.update_config(b=2)
                self.assertEqual(util.load_config(), {"b": 2})
                with open(path + ".bak", encoding="utf-8") as file:
                    self.assertEqual(file.read(), text)
            util.update_config(c="\u00e9")
            self.assertEqual(util.load_config(), {"b": 2, "c": "\u00e9"})
        finally:
            for name in (path, path + ".bak"):
                if os.path.exists(name):
                    os.remove(name)

    def test_failed_conversion_keeps_a_file_it_did_not_create(self):
        import algotomgui.lib.convert_core as convert
        tifs = os.path.join(self.root, "tifs")
        os.mkdir(tifs)
        for num in range(2):
            Image.fromarray(np.zeros((4, 5), np.uint16)).save(
                os.path.join(tifs, f"img_{num}.tif"))
        output = os.path.join(self.root, "out.hdf")
        with h5py.File(output, "w") as locked:
            locked["x"] = 1
            with self.assertRaises(OSError):
                convert.convert_tif_to_hdf(tifs, output)
        self.assertTrue(os.path.isfile(output))
        # A failure after creating the file removes it
        output = os.path.join(self.root, "out2.hdf")
        with self.assertRaises(ValueError):
            convert.convert_tif_to_hdf(tifs, output, crop={"left": 9})
        self.assertFalse(os.path.exists(output))

    def test_angles_of_a_json_root_list(self):
        path = os.path.join(self.root, "angles.json")
        with open(path, "w", encoding="utf-8") as file:
            json.dump([0.0, 1.5, 3.0], file)
        keys = util.json_number_lists(path)
        self.assertEqual(list(keys), ["list"])
        np.testing.assert_allclose(core.read_angles(path, "list"),
                                   [0.0, 1.5, 3.0])

    def test_mhd_header_size(self):
        volume = np.arange(2 * 3 * 4, dtype=np.uint16).reshape(2, 3, 4)
        header = ("ObjectType = Image\nNDims = 3\nDimSize = 4 3 2\n"
                  "ElementType = MET_USHORT\n")
        raw = os.path.join(self.root, "vol.raw")
        with open(raw, "wb") as file:
            file.write(b"\x00" * 7 + volume.tobytes())
        for size in ("7", "-1"):
            mhd = os.path.join(self.root, "vol.mhd")
            with open(mhd, "w", encoding="utf-8") as file:
                file.write(header + f"HeaderSize = {size}\n"
                           "ElementDataFile = vol.raw\n")
            np.testing.assert_array_equal(util.open_mhd(mhd), volume)
            np.testing.assert_array_equal(util.read_raw_slice(raw, 1),
                                          volume[1])
        with open(mhd, "w", encoding="utf-8") as file:
            file.write(header + "HeaderSize = 3\n"
                       "ElementDataFile = vol.raw\n")
        with self.assertRaises(ValueError):
            util.open_mhd(mhd)
        local = os.path.join(self.root, "local.mhd")
        with open(local, "wb") as file:
            file.write((header + "ElementDataFile = LOCAL\n").encode())
            file.write(volume.tobytes())
        np.testing.assert_array_equal(util.open_mhd(local), volume)


if __name__ == "__main__":
    unittest.main()
