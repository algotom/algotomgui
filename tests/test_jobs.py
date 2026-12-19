import copy
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

import h5py
import numpy as np
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog,
                               QInputDialog, QMessageBox)

import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.job_core as jcore
import algotomgui.lib.job_cluster as jcluster
import algotomgui.lib.utilities as util
from algotomgui.lib.full_interactions import FullRecon
from algotomgui.lib.job_interactions import JobManager
from test_few_slices import make_params, write_scan

# Ends cleanly on SIGTERM, as the generated scripts do
SLOW_SCRIPT = textwrap.dedent("""
    import json, signal, sys, time
    def save(status):
        with open("parameters.json", "w") as file:
            json.dump({"status": status}, file)
    def stop(_signum, _frame):
        save("cancelled")
        sys.exit(1)
    signal.signal(signal.SIGTERM, stop)
    save("running")
    time.sleep(SECONDS)
    save("completed")
""")


NODES = (
    "NodeName=node1 Arch=x86_64 CPUAlloc=48 CPUTot=64 RealMemory=512000 "
    "AllocMem=256000 State=MIXED Partitions=gpu,normal "
    "CfgTRES=cpu=64,mem=500G,billing=64,gres/gpu=4 "
    "AllocTRES=cpu=48,mem=250G,gres/gpu=3 OS=Linux 4.18\n"
    "NodeName=node2 CPUAlloc=0 CPUTot=64 RealMemory=512000 AllocMem=0 "
    "State=IDLE Partitions=gpu CfgTRES=cpu=64,mem=500G,gres/gpu=4 "
    "AllocTRES=\n"
    "NodeName=node3 CPUAlloc=0 CPUTot=64 RealMemory=512000 AllocMem=0 "
    "State=IDLE+DRAIN Partitions=gpu CfgTRES=cpu=64,gres/gpu=4\n"
    "NodeName=cpu1 CPUAlloc=32 CPUTot=32 RealMemory=256000 "
    "AllocMem=256000 State=ALLOCATED Partitions=normal "
    "CfgTRES=cpu=32,mem=250G\n")


class FakeConnection:
    """Answers of a Slurm cluster to the Workflow manager's commands."""

    def __init__(self):
        self.commands = []
        self.state = "PENDING"
        self.connected = True

    def run(self, command, timeout=60.0):
        self.commands.append(command)
        if command.startswith("test -d"):
            return "", "", 0
        if command.startswith("sbatch"):
            return f"Submitted batch job {100 + len(self.commands)}\n", "", 0
        if command.startswith("sacct"):
            ids = command.split("-j ")[1].split()[0].split(",")
            return "".join(f"{i}|{self.state}|00:00:05|node1|0:0\n"
                           for i in ids), "", 0
        if command.startswith("scancel"):
            self.state = "CANCELLED by 1"
            return "", "", 0
        if command.startswith("scontrol show node"):
            return NODES, "", 0
        if command.startswith("squeue"):
            return ("102|other|PENDING|0:00|1|8|gres/gpu:1|"
                    "2030-01-01T10:00:00|(Priority)|other job\n"
                    "101|me|RUNNING|0:10|1|16|gres/gpu:1|"
                    "2026-12-08T09:00:00|node1|scan_00001\n"
                    "103|other|RUNNING|1:10|2|64|gres:gpu:2|"
                    "2026-12-08T08:00:00|node[1-2]|big\n"), "", 0
        return "", f"unknown command {command}", 1

    def close(self):
        self.connected = False


class JobManagerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.folder = tempfile.TemporaryDirectory()
        cls.scans = [write_scan(cls.folder.name, f"scan_0000{n}", 180.0, 96,
                                47.5, 361) for n in range(1, 4)]
        cls.template = make_params(
            cls.scans[0], "standard", os.path.join(cls.folder.name, "out"))
        cls.template["workflow"] = "full_reconstruction"
        cls.template["reconstruction"] = {"method": "DFI"}

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        self.patched = [(QMessageBox, "question", QMessageBox.question),
                        (QMessageBox, "warning", QMessageBox.warning)]
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
        QMessageBox.warning = staticmethod(lambda *a, **k: None)

    def tearDown(self):
        for owner, name, value in self.patched:
            setattr(owner, name, value)
        # Qt objects left by the test are freed now, in the GUI thread (not
        # later by a collection in a worker thread of another test)
        gc.collect()

    def patch(self, owner, name, value):
        self.patched.append((owner, name, getattr(owner, name)))
        setattr(owner, name, staticmethod(value))

    def dispose(self, widget):
        if hasattr(widget, "stop_processes"):
            widget.stop_processes()
        widget.close()
        widget.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def wait(self, condition, timeout=120.0, tab=None):
        end = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > end:
                self.fail("Timeout")
            if tab is not None:
                tab.tick()
            self.app.processEvents()
            time.sleep(0.05)

    # Core
    def test_per_scan_and_shared_references(self):
        params, problems = jcore.apply_dataset(
            self.template, self.scans[2]["data"], center=47.5, crop_left=3)
        self.assertEqual(problems, [])
        # Per-scan references: the metadata next to the data, the flat and
        # dark fields of raw/scan_00003_refs
        for kind in ("metadata", "flat", "dark"):
            self.assertEqual(params["inputs"][kind]["path"],
                             self.scans[2][kind])
        self.assertEqual(params["center"]["value"], 47.5)
        self.assertEqual(params["cropping"]["left"], 3)
        job = jcore.make_job(1, params)
        self.assertEqual((job["name"], job["status"]),
                         ("scan_00003", jcore.DRAFT))
        # A shared flat field (no scan name in its path) is kept
        shared = os.path.join(self.folder.name, "flat_shared.hdf")
        if not os.path.exists(shared):
            # A copy: symbolic links need extra privileges on Windows
            shutil.copyfile(self.scans[0]["flat"], shared)
        template = json.loads(json.dumps(self.template))
        template["inputs"]["flat"]["path"] = shared
        params, _ = jcore.apply_dataset(template, self.scans[1]["data"])
        self.assertEqual(params["inputs"]["flat"]["path"], shared)
        # A missing per-scan reference is reported
        template["inputs"]["dark"]["path"] = os.path.join(
            os.path.dirname(self.scans[0]["dark"]), "scan_00001_dark.hdf")
        _params, problems = jcore.apply_dataset(template,
                                                self.scans[1]["data"])
        self.assertEqual(problems, ["no dark"])

    def test_scan_lists_progress_and_parameters(self):
        path = os.path.join(self.folder.name, "centers.csv")
        with open(path, "w") as file:
            file.write("Data path,Crop left,Center\n/a/s1.hdf,10,100.5\n\n"
                       "# comment\n/a/s2.hdf, 99.0\n/a/s3.hdf\n"
                       "/a/s4.nxs,/a/s0.nxs,5,98.25\n")
        self.assertEqual(jcore.read_scan_list(path), [
            {"path": "/a/s1.hdf", "crop_left": 10, "center": 100.5,
             "dark_flat": None},
            {"path": "/a/s2.hdf", "center": 99.0, "crop_left": None,
             "dark_flat": None},
            {"path": "/a/s3.hdf", "center": None, "crop_left": None,
             "dark_flat": None},
            {"path": "/a/s4.nxs", "dark_flat": "/a/s0.nxs", "crop_left": 5,
             "center": 98.25}])
        self.assertAlmostEqual(jcore.progress_from_log(
            "Slices 0-29: reconstructed. Done 30/120, total\nnoise"), 0.25)
        self.assertAlmostEqual(jcore.progress_from_log(
            "Dataset 2/4 done in 3 s"), 0.5)
        params = {"center": {"value": 0.0}, "ring_removal": [],
                  "gpu": True}
        rows = dict(jcore.flatten_params(params))
        self.assertEqual(set(rows), {("center", "value"),
                                     ("ring_removal",), ("gpu",)})
        jcore.set_param(params, ("center", "value"),
                        jcore.parse_param("47.5", 0.0))
        jcore.set_param(params, ("ring_removal",), jcore.parse_param(
            '[{"method": "Sorting"}]', []))
        self.assertEqual(params["center"]["value"], 47.5)
        self.assertEqual(params["ring_removal"], [{"method": "Sorting"}])
        with self.assertRaises(ValueError):
            jcore.parse_param("yes", True)

    def test_scan_numbers(self):
        self.assertEqual(jcore.parse_scan_numbers("250-252, 265 270-274:2 "
                                                  "251"),
                         [250, 251, 252, 265, 270, 272, 274])
        with self.assertRaises(ValueError):
            jcore.parse_scan_numbers("250-a")
        self.assertEqual(jcore.scan_path("/d/scan_00250/scan_00250.nxs", 7),
                         "/d/scan_00007/scan_00007.nxs")
        self.assertEqual(jcore.scan_path("/d/run_12/sample_042/p.hdf", 43),
                         "/d/run_12/sample_043/p.hdf")

    def test_scan_files_with_time_stamps(self):
        # As at the beamline: scan_#####/proj_<detector>_<date>_<time>.h5,
        # with flat and dark files of the same pattern
        root = os.path.join(self.folder.name, "stamps", "kinetix-det3",
                            "2026")
        names = {73: "20261207_165500", 74: "20261207_170605",
                 75: "20261207_171012"}
        for number, stamp in names.items():
            folder = os.path.join(root, f"scan_{number:05d}")
            os.makedirs(folder)
            for kind in ("proj", "flat", "dark"):
                open(os.path.join(folder, f"{kind}_kinetix-det3_{stamp}.h5"),
                     "w").close()

        def path(number, kind="proj"):
            return os.path.join(root, f"scan_{number:05d}",
                                f"{kind}_kinetix-det3_{names[number]}.h5")

        rows = jcore.scan_paths(path(73), [74, 75, 76])
        self.assertEqual(rows[:2], [(74, path(74), True),
                                    (75, path(75), True)])
        self.assertFalse(rows[2][2])
        # The flat and dark fields of each scan, not its projections
        template = {"inputs": {"data": {"path": path(73), "key": ""},
                               "flat": {"path": path(73, "flat"),
                                        "key": ""},
                               "dark": {"path": path(73, "dark"),
                                        "key": ""}}}
        inputs, missing = jcore.resolve_inputs(template, path(75),
                                               key="entry/data")
        self.assertEqual(missing, [])
        self.assertEqual(inputs["flat"]["path"], path(75, "flat"))
        self.assertEqual(inputs["dark"]["path"], path(75, "dark"))

    def test_tomography_and_dark_flat_scans(self):
        from algotomgui.lib.job_interactions import AddJobsDialog
        # As at the beamline: <proposal>/scan_#####/scan_#####.nxs, linking
        # to the data in assets/.../scan_#####/proj_<time stamp>.h5, or
        # holding the flat and dark fields (dark-flat scans)
        root = os.path.join(self.folder.name, "beamline")
        proposal = os.path.join(root, "proposal")
        meta, data, dark_flat, refs = {}, {}, {}, {}
        for number in (74, 75, 76):
            name = f"scan_{number:05d}"
            data[number] = os.path.join(root, "assets", name,
                                        f"proj_det3_2026120{number}.h5")
            os.makedirs(os.path.dirname(data[number]))
            with h5py.File(data[number], "w") as file:
                file["entry/data/data"] = np.zeros((4, 3, 5), np.float32)
            meta[number] = os.path.join(proposal, name, f"{name}.nxs")
            os.makedirs(os.path.dirname(meta[number]))
            with h5py.File(meta[number], "w") as file:
                file["entry/data/data"] = h5py.ExternalLink(
                    data[number], "entry/data/data")
                file["entry/data/rotation_angle"] = np.linspace(0, 180, 4)
        for number in (73, 77):
            name = f"scan_{number:05d}"
            dark_flat[number] = os.path.join(proposal, name, f"{name}.nxs")
            os.makedirs(os.path.dirname(dark_flat[number]))
            with h5py.File(dark_flat[number], "w") as file:
                if number == 73:
                    # The flat and dark fields in the metadata file
                    file["entry/data/flat"] = np.ones((2, 3, 5), np.float32)
                    file["entry/data/dark"] = np.zeros((2, 3, 5),
                                                       np.float32)
                    continue
                # As at the beamline: links to the files of the scan
                for kind in ("flat", "dark"):
                    refs[kind] = os.path.join(root, "assets", name,
                                              f"{kind}_det3_20261207.h5")
                    os.makedirs(os.path.dirname(refs[kind]), exist_ok=True)
                    with h5py.File(refs[kind], "w") as ref:
                        ref["entry/data/data"] = np.ones((2, 3, 5),
                                                         np.float32)
                    file[f"entry/data/{kind}"] = h5py.ExternalLink(
                        refs[kind], "entry/data/data")
        template = json.loads(json.dumps(self.template))
        template["inputs"].update(
            metadata={"path": meta[74], "angle_key":
                      "entry/data/rotation_angle", "start": 0, "stop": -1},
            data={"path": data[74], "key": "entry/data/data", "start": 0,
                  "stop": -1},
            flat={"path": dark_flat[73], "key": "entry/data/flat",
                  "start": 0, "stop": -1},
            dark={"path": dark_flat[73], "key": "entry/data/dark",
                  "start": 0, "stop": -1})
        # Dark-flat scans are found by their metadata files (not by the
        # workflow's flat file)
        self.assertEqual(jcore.scan_templates(template),
                         (meta[74], meta[74]))
        # One dark-flat scan for all, one each, or a mismatch
        self.assertEqual(jcore.pair_dark_flat([75, 76], [77]), [77, 77])
        self.assertEqual(jcore.pair_dark_flat([75, 76], [73, 77]), [73, 77])
        with self.assertRaises(ValueError):
            jcore.pair_dark_flat([75, 76], [73, 77, 78])
        manager = self.make_manager()
        errors = []
        self.patch(QMessageBox, "critical",
                   lambda *a, **k: errors.append(a[2]))
        try:
            dialog = AddJobsDialog(
                manager, [("Full reconstruction", "full_reconstruction")],
                "full_reconstruction", True)
            # Scans found in the scan base folder (not the workflow's)
            dialog.edit_folder.setText(proposal)
            dialog.edit_scans.setText("75-76")
            dialog.edit_dark_flat.setText("73, 77, 78")
            dialog.add_scans()
            self.assertIn("one per tomography scan", errors[-1])
            self.assertEqual(dialog.table.rowCount(), 0)
            dialog.edit_dark_flat.setText("73, 77")
            dialog.add_scans()
            _workflow, rows = dialog.values()
            self.assertEqual([(r["path"], r["dark_flat"]) for r in rows],
                             [(meta[75], dark_flat[73]),
                              (meta[76], dark_flat[77])])
        finally:
            self.dispose(manager)
        # The workflow's parameters with the inputs of the scans
        params, problems = jcore.apply_dataset(template, meta[76],
                                               dark_flat=dark_flat[77])
        self.assertEqual(problems, [])
        inputs = params["inputs"]
        self.assertEqual((inputs["data"]["path"], inputs["data"]["key"]),
                         (data[76], "entry/data/data"))
        self.assertEqual(inputs["metadata"]["path"], meta[76])
        self.assertEqual(inputs["metadata"]["angle_key"],
                         "entry/data/rotation_angle")
        # The files the dark-flat scan's metadata links to
        self.assertEqual((inputs["flat"]["path"], inputs["flat"]["key"]),
                         (refs["flat"], "entry/data/data"))
        self.assertEqual((inputs["dark"]["path"], inputs["dark"]["key"]),
                         (refs["dark"], "entry/data/data"))
        # Its datasets if not linked: each its own key
        inputs = jcore.apply_dataset(template, meta[76],
                                     dark_flat=dark_flat[73])[0]["inputs"]
        self.assertEqual([inputs[k]["key"] for k in ("flat", "dark")],
                         ["entry/data/flat", "entry/data/dark"])
        self.assertEqual(params["reconstruction"], template["reconstruction"])

    def test_latest_full_reconstruction_of_a_scan(self):
        out = os.path.join(self.folder.name, "recons")
        for scan, run in ((75, 1), (75, 2), (76, 1)):
            folder = os.path.join(out, f"scan_{scan:05d}",
                                  f"full_reconstruction_{run:03d}")
            os.makedirs(folder)
            with h5py.File(os.path.join(folder, "full_reconstruction.hdf"),
                           "w") as file:
                file["entry/data/data"] = np.zeros((2, 3, 3), np.float32)
        # Another run kind, and a run without output, are skipped
        os.makedirs(os.path.join(out, "scan_00075", "few_slices_009"))
        os.makedirs(os.path.join(out, "scan_00076",
                                 "full_reconstruction_003"))
        self.assertTrue(jcore.find_full_reconstruction(out, 75).endswith(
            os.path.join("scan_00075", "full_reconstruction_002",
                         "full_reconstruction.hdf")))
        self.assertIn("full_reconstruction_001",
                      jcore.find_full_reconstruction(out, 76))
        self.assertIsNone(jcore.find_full_reconstruction(out, 77))
        # Later runs still being written: skipped (reported), not opened;
        # a cancelled run is usable
        for run, status in ((3, "cancelled"), (4, "running")):
            folder = os.path.join(out, "scan_00075",
                                  f"full_reconstruction_{run:03d}")
            os.makedirs(folder)
            with h5py.File(os.path.join(folder, "full_reconstruction.hdf"),
                           "w") as file:
                file["entry/data/data"] = np.zeros((2, 3, 3), np.float32)
            with open(os.path.join(folder, "parameters.json"), "w") as file:
                json.dump({"status": status}, file)
        skipped = []
        self.assertIn("full_reconstruction_003",
                      jcore.find_full_reconstruction(out, 75, skipped))
        self.assertEqual([os.path.basename(f) for f in skipped],
                         ["full_reconstruction_004"])
        # Recorded as running but unchanged for long: killed, usable
        old = time.time() - rutil.STALE_RUN_S - 60
        os.utime(os.path.join(out, "scan_00075", "full_reconstruction_004",
                              "full_reconstruction.hdf"), (old, old))
        self.assertIn("full_reconstruction_004",
                      jcore.find_full_reconstruction(out, 75))

    def test_batch_add_by_scan_numbers(self):
        from algotomgui.lib.job_interactions import AddJobsDialog
        manager = self.make_manager()
        try:
            dialog = AddJobsDialog(
                manager, [("Full reconstruction", "full_reconstruction")],
                "full_reconstruction", True)
            dialog.edit_folder.setText(os.path.join(self.folder.name,
                                                    "raw"))
            dialog.edit_scans.setText("1-3, 9")
            from PySide6.QtWidgets import QMessageBox
            warned = []
            QMessageBox.warning = staticmethod(
                lambda *a, **k: warned.append(a[2]))
            dialog.add_scans()
            # The scans' metadata files; they don't link to flat and dark
            # fields: a dark-flat scan is asked for
            self.assertEqual(dialog.table_paths(),
                             [s["metadata"] for s in self.scans])
            with self.assertRaisesRegex(ValueError, "dark-flat scan"):
                dialog.values()
            rows = [{"path": p} for p in dialog.table_paths()]
            # The problems in the dialog only, not repeated below
            self.assertIn("not found in", warned[-1])
            self.assertIn(": 9.", warned[-1])
            self.assertNotIn("not found in", dialog.lbl_scans.text())
            # Without a dark-flat scan: the per-scan references as before
            params, problems = jcore.apply_dataset(self.template,
                                                   rows[1]["path"])
            self.assertEqual(problems, [])
            self.assertEqual(params["inputs"]["data"]["path"],
                             self.scans[1]["data"])
            self.assertEqual(params["inputs"]["flat"]["path"],
                             self.scans[1]["flat"])
        finally:
            self.dispose(manager)

    def test_batch_add_dialog_flow_and_cursor(self):
        """Batch add (a busy-cursor action): the dialog and the error box
        it shows work with the normal cursor; an error keeps the dialog
        and its rows, OK adds the jobs, Cancel adds none; no cursor is
        left over."""
        from PySide6.QtCore import QTimer, Qt
        from algotomgui.lib import rendering as ren
        from algotomgui.lib.job_interactions import AddJobsDialog
        guard = ren.DialogCursorGuard()
        self.app.installEventFilter(guard)
        full = FullRecon()
        manager = self.make_manager("batch_flow")
        manager.template_tabs = {"full_reconstruction": full}
        for kind in ("metadata", "flat", "dark"):
            full.set_input(kind, self.scans[0][kind])
        seen = []

        def cursor():
            shape = QApplication.overrideCursor()
            return None if shape is None else shape.shape()

        def run(steps):
            """Each step acts on the next modal widget shown."""
            steps = list(steps)

            def poll():
                widget = QApplication.activeModalWidget()
                if widget is None or not steps or not widget.isVisible() \
                        or widget is getattr(poll, "last", None):
                    return
                poll.last = widget
                seen.append((type(widget).__name__, cursor()))
                steps.pop(0)(widget)
            timer = QTimer()
            timer.timeout.connect(poll)
            timer.start(20)
            manager.batch_add()
            timer.stop()
            self.assertEqual(steps, [])

        def fill(dialog):
            self.assertIs(dialog, self.first_dialog)
            dialog.combo_workflow.setCurrentIndex(
                dialog.combo_workflow.findData("full_reconstruction"))
            for scan in self.scans[1:]:
                dialog.add_row(scan["data"], center=47.5)
            dialog.accept()

        try:
            # OK without datasets: an error, then the same dialog again
            run([lambda d: setattr(self, "first_dialog", d) or d.accept(),
                 lambda box: self.assertIsInstance(box, QMessageBox)
                 or box.accept(),
                 fill])
            self.assertEqual([j["name"] for j in manager.jobs],
                             ["scan_00002", "scan_00003"])
            self.assertEqual(
                [j["params"]["center"]["value"] for j in manager.jobs],
                [47.5, 47.5])
            # Cancel: no job added
            run([lambda d: d.reject()])
            self.assertEqual(len(manager.jobs), 2)
            # Error box and dialog: the normal cursor
            self.assertEqual([c for _n, c in seen], [Qt.ArrowCursor] * 4)
            self.assertEqual(seen[1][0], "QMessageBox")
            self.assertIsNone(QApplication.overrideCursor())
            self.assertEqual(guard.pushed, 0)
        finally:
            self.app.removeEventFilter(guard)
            self.dispose(manager)
            self.dispose(full)

    def test_site_presets_for_a_first_run(self):
        """The presets file (ALGOTOMGUI_PRESETS, e.g. set by 'module
        load') gives the settings of a first run; the values the user
        saves win the next times."""
        from unittest import mock
        presets = os.path.join(self.folder.name, "presets.json")
        with open(presets, "w") as file:
            json.dump({"cluster_host": "login.cluster.org",
                       "cluster_python": "/shared/env/bin/python",
                       "local_python": sys.executable,
                       "cluster_cpus": 32, "unknown_name": 1}, file)
        config = os.path.join(self.folder.name, "first_run",
                              "config.json")
        saved_path = util.get_config_path
        util.get_config_path = lambda: config
        try:
            with mock.patch.dict(os.environ,
                                 {util.PRESETS_ENV: presets}):
                manager = JobManager()
                try:
                    self.assertEqual(manager.edit_host.text(),
                                     "login.cluster.org")
                    self.assertEqual(manager.edit_python.text(),
                                     "/shared/env/bin/python")
                    self.assertEqual(manager.edit_local_python.text(),
                                     sys.executable)
                    self.assertEqual(rutil.local_python(), sys.executable)
                    self.assertEqual(manager.combo_cores.currentData(), 32)
                    # Not written to the user's config until saved
                    self.assertIsNone(util.read_config()[0])
                    manager.edit_host.setText("other.login")
                    manager.save_settings()
                finally:
                    self.dispose(manager)
                manager = JobManager()
                try:
                    self.assertEqual(manager.edit_host.text(),
                                     "other.login")
                    self.assertEqual(manager.edit_python.text(),
                                     "/shared/env/bin/python")
                finally:
                    self.dispose(manager)
                # Saved empty (e.g. saved before the presets existed): the
                # Slurm Python and node follow the presets; an empty Local
                # Python is kept (the application runs the scripts)
                util.update_config(job_python="", job_local_python="",
                                   job_slurm={"host": "", "cpus": 8})
                loaded = util.load_config()
                self.assertEqual(loaded["job_python"],
                                 "/shared/env/bin/python")
                self.assertEqual(loaded["job_slurm"]["host"],
                                 "login.cluster.org")
                self.assertEqual(loaded["job_slurm"]["cpus"], 8)
                self.assertEqual(loaded["job_local_python"], "")
                # Not written to the file
                self.assertEqual(util.read_config()[0]["job_python"], "")
                util.update_config(job_slurm={"host": "other.login"})
            # No presets file: the user's config only
            self.assertEqual(util.load_config()["job_slurm"]["host"],
                             "other.login")
            self.assertNotIn("unknown_name", util.load_config())
        finally:
            util.get_config_path = saved_path
            util._PRESETS_CACHE.clear()

    def test_workflows_of_fresh_tabs(self):
        # The tabs' default values are a workflow: no inputs, no output
        from algotomgui.lib.center_interactions import CenterFinder
        from algotomgui.lib.tuning_interactions import ParameterTuning
        from algotomgui.lib.vertical_interactions import VerticalRecon
        from algotomgui.lib.reduction_interactions import DataReduction
        from algotomgui.lib.recon_interactions import FewSlicesRecon
        rutil.set_settings(output_base="")
        manager = self.make_manager()
        tabs = {"few_slices": FewSlicesRecon(), "center_finding":
                CenterFinder(), "parameter_tuning": ParameterTuning(),
                "vertical_slices": VerticalRecon(), "full_reconstruction":
                FullRecon(), "data_reduction": DataReduction()}
        try:
            manager.template_tabs = tabs
            for workflow in tabs:
                manager.workflow_list.setCurrentRow(
                    list(jcore.WORKFLOWS).index(workflow))
                manager.params_from_tab()
                params = manager.workflow_entry(workflow)["params"]
                self.assertNotIn("inputs", params)
                self.assertNotIn("datasets", params)
            centers = manager.workflow_entry("center_finding")["params"][
                "centers"]
            self.assertIsNone(centers["start"])
            self.assertEqual(jcore.core.center_list(centers, 96)[0], 27.5)
        finally:
            for tab in tabs.values():
                self.dispose(tab)
            self.dispose(manager)

    def test_workflow_double_click_and_menu(self):
        manager = self.make_manager()
        try:
            manager.set_workflow(json.loads(json.dumps(self.template)),
                                 "test")
            edited, dialogs = [], []
            manager.edit_params_dialog = \
                lambda title, params: edited.append(title) or False
            manager.open_add_dialog = \
                lambda batch, rows=(): dialogs.append(
                    (manager.current_workflow(), batch))
            row = list(jcore.WORKFLOWS).index("full_reconstruction")
            item = manager.workflow_list.item(row)
            manager.workflow_list.setCurrentItem(item)
            manager.workflow_list.itemDoubleClicked.emit(item)
            self.assertEqual(edited, ["Full reconstruction: parameters"])
            # Right-click: Batch add (the second action)
            manager.exec_menu = lambda menu, _pos: menu.actions()[1]
            manager.workflow_list.setCurrentRow(0)
            pos = manager.workflow_list.visualItemRect(item).center()
            manager.on_workflow_menu(pos)
            self.assertEqual(dialogs, [("full_reconstruction", True)])
            # A workflow without parameters: the dialog opens too (its
            # parameters are taken from its tab when the jobs are added)
            manager.workflow_list.setCurrentRow(0)
            manager.add_job_with_workflow(False)
            self.assertEqual(dialogs[-1], ("few_slices", False))
            # Workflows keep the processing parameters only
            params = manager.workflow_entry("full_reconstruction")["params"]
            self.assertNotIn("inputs", params)
            self.assertNotIn("base_folder", params["output"])
        finally:
            self.dispose(manager)

    def test_slurm_script_and_states(self):
        profile = dict(jcore.SLURM_DEFAULTS, partition="gpu", hours=1,
                       minutes=30, python="/opt/py/bin/python")
        text = jcore.sbatch_script("scan 1", "/data/run", "/data/run/full.py",
                                   profile)
        for line in ("#SBATCH --job-name=scan_1", "#SBATCH --time=01:30:00",
                     '#SBATCH --output="/data/run/run.log"',
                     "#SBATCH --partition=gpu", "#SBATCH --gres=gpu:1",
                     "#SBATCH --qos=long", "#SBATCH --mem=32G",
                     "/opt/py/bin/python -u /data/run/full.py"):
            self.assertIn(line, text)
        states = jcore.parse_sacct("12|RUNNING|00:01:02|n1|0:0\n"
                                   "13|CANCELLED by 5|00:00:01|n2|0:15\n")
        self.assertEqual(jcore.slurm_status(states["12"][0]), jcore.RUNNING)
        self.assertEqual(jcore.slurm_status("PENDING"), jcore.PENDING)
        self.assertEqual(jcore.slurm_status(states["13"][0]),
                         jcore.CANCELLED)
        self.assertEqual(jcore.slurm_status("OUT_OF_MEMORY"), jcore.FAILED)
        # Cluster: nodes (usable ones counted), jobs, users, start times
        nodes = jcore.parse_nodes(NODES)
        gpu = jcore.cluster_usage(nodes, gpu=True)
        self.assertEqual(gpu["nodes"], {"idle": 1, "mixed": 1,
                                        "allocated": 0, "down": 1})
        self.assertEqual(gpu["gpus"], (3, 8))
        self.assertEqual(gpu["cpus"], (48, 128))
        self.assertAlmostEqual(gpu["mem_gb"][0], 250.0)
        self.assertEqual(jcore.cluster_usage(nodes, gpu=False)["cpus"],
                         (80, 160))
        self.assertEqual(jcore.cluster_usage(nodes, partition="normal")[
            "nodes"]["allocated"], 1)
        self.assertEqual([jcore.tres_gpus(t) for t in (
            "gres/gpu=4", "gres/gpu:a100=2", "gres:gpu:2", "gpu:a100:2",
            "N/A")], [4, 2, 2, 2, 0])
        jobs = jcore.parse_jobs(
            "7|u1|PENDING|0:00|2|8|gres:gpu:2|N/A|(Resources)|a|b\n"
            "8|u1|RUNNING|0:05|2|8|gres:gpu:2|N/A|n[1-2]|x\n")
        self.assertEqual([(j["id"], j["gpus"], j["name"]) for j in jobs],
                         [("8", 4, "x"), ("7", 4, "a|b")])
        self.assertEqual(jcore.user_summary(jobs), [("u1", 1, 1, 8, 4)])
        from datetime import date
        self.assertEqual(jcore.start_text("2026-12-08T22:10:00",
                                          date(2026, 12, 8)), "22:10")
        self.assertEqual(jcore.start_text("2026-12-09T01:00:00",
                                          date(2026, 12, 8)), "12-09 01:00")
        self.assertEqual(jcore.start_text("N/A"), "-")

    def test_sbatch_script_quoting(self):
        profile = dict(jcore.SLURM_DEFAULTS, partition="gpu-a.1",
                       python="~/envs/x/bin/python")
        run = "/data/my run/x$y"
        text = jcore.sbatch_script("s", run, run + "/full.py", profile)
        self.assertIn('#SBATCH --chdir="/data/my run/x$y"', text)
        self.assertIn('#SBATCH --output="/data/my run/x$y/run.log"', text)
        # The Python command as typed (~ expanded by bash), the script
        # quoted
        self.assertIn("~/envs/x/bin/python -u '/data/my run/x$y/full.py'",
                      text)
        bash = shutil.which("bash")
        if bash:
            subprocess.run([bash, "-n"], input=text, text=True, check=True)
        for folder in ('/data/a"b', "/data/a\nb"):
            with self.assertRaisesRegex(ValueError, "Run folder"):
                jcore.sbatch_script("s", folder, "/x.py", profile)

    def test_save_job_list_atomically(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "jobs.json")
            jcore.save_job_list(path, jcore.new_job_list())
            with self.assertRaises(TypeError):
                jcore.save_job_list(path, dict(jcore.new_job_list(),
                                               bad=object()))
            # The old list is kept, no temporary file left
            self.assertEqual(os.listdir(folder), ["jobs.json"])
            self.assertIn("jobs", jcore.load_job_list(path))
            # Its permissions are kept (not private as a temporary file)
            if os.name == "posix":
                os.chmod(path, 0o664)
                jcore.save_job_list(path, jcore.new_job_list())
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o664)

    def test_host_key_checked_against_known_hosts(self):
        import paramiko
        key, other = (paramiko.ECDSAKey.generate() for _ in range(2))
        folder = tempfile.mkdtemp(dir=self.folder.name)
        path = os.path.join(folder, ".ssh", "known_hosts")
        asked = []

        def confirm(answer):
            def func(host, kind, fingerprint):
                asked.append((host, kind, fingerprint))
                return answer
            return func

        # A new host: refused unless confirmed, then saved and known
        with self.assertRaises(jcluster.HostKeyError):
            jcluster.check_host_key(path, "node1", key, confirm(False))
        self.assertFalse(os.path.exists(path))
        jcluster.check_host_key(path, "node1", key, confirm(True))
        self.assertEqual(asked[-1], ("node1", key.get_name(),
                                     jcluster.fingerprint(key)))
        jcluster.check_host_key(path, "node1", key)
        # A changed key: refused, without asking, with both fingerprints
        # and the line of the known key
        asked.clear()
        with self.assertRaisesRegex(jcluster.HostKeyError,
                                    "has changed") as caught:
            jcluster.check_host_key(path, "node1", other, confirm(True))
        self.assertEqual(asked, [])
        self.assertIn(jcluster.fingerprint(other), str(caught.exception))
        self.assertIn("line 1", str(caught.exception))
        # Hashed names (HashKnownHosts); lines with markers or that can't
        # be read are skipped (not a reason to refuse the file)
        hashed = paramiko.HostKeys.hash_host("node2")
        with open(path, "a") as file:
            file.write(f"{hashed} {other.get_name()} {other.get_base64()}\n"
                       f"@revoked node3 {key.get_name()} {key.get_base64()}"
                       f"\nnode3 ssh-ed25519 not-base64\n")
        jcluster.check_host_key(path, "node2", other)
        with self.assertRaisesRegex(jcluster.HostKeyError, "changed"):
            jcluster.check_host_key(path, "node2", key)
        jcluster.check_host_key(path, "node3", key, confirm(True))

        # The connection checks the key before any login
        class Options:
            key_types = ("ssh-ed25519", key.get_name(), "rsa-sha2-512")

        class Transport:
            authenticated = False
            closed = False

            def __init__(self, _sock):
                self.options = Options()

            def get_security_options(self):
                return self.options

            def start_client(self, timeout=None):
                pass

            def get_remote_server_key(self):
                return other

            def close(self):
                Transport.closed = True

            def auth_publickey(self, *_args):
                Transport.authenticated = True

            auth_interactive = auth_none = auth_publickey

            def is_authenticated(self):
                return Transport.authenticated

        class Paramiko:
            pass
        Paramiko.Transport = Transport
        connection = jcluster.SlurmConnection("node1", "me",
                                              known_hosts=path)
        originals = (jcluster.paramiko_module,
                     jcluster.socket.create_connection)
        jcluster.paramiko_module = lambda: Paramiko
        jcluster.socket.create_connection = lambda *a, **k: object()
        try:
            with self.assertRaisesRegex(jcluster.HostKeyError, "changed"):
                connection.connect()
        finally:
            jcluster.paramiko_module, \
                jcluster.socket.create_connection = originals
        self.assertFalse(Transport.authenticated)
        self.assertTrue(Transport.closed)
        self.assertFalse(connection.connected)

    def test_changed_host_key_removed_as_ssh_keygen(self):
        import paramiko
        old, new = (paramiko.ECDSAKey.generate() for _ in range(2))
        folder = tempfile.mkdtemp(dir=self.folder.name)
        path = os.path.join(folder, "known_hosts")
        line = f"{old.get_name()} {old.get_base64()}"
        with open(path, "w") as file:
            file.write(f"node1,10.0.0.1 {line}\n"
                       f"{paramiko.HostKeys.hash_host('node1')} {line}\n"
                       f"other {line}\n"
                       f"@revoked node1 {line}x\n")
        os.chmod(path, 0o644)
        with open(path) as file:
            before = file.read()
        with self.assertRaises(jcluster.HostKeyError) as caught:
            jcluster.check_host_key(path, "node1", new)
        error = caught.exception
        self.assertEqual((error.reason, error.host, error.path),
                         ("changed", "node1", path))
        # As ssh-keygen -R: the whole lines naming it (plain or hashed),
        # the other hosts and markers kept, a backup in known_hosts.old
        self.assertEqual(jcluster.remove_known_host(path, "node1"), 2)
        with open(path) as file:
            self.assertEqual(file.read(), f"other {line}\n"
                                          f"@revoked node1 {line}x\n")
        with open(path + ".old") as file:
            self.assertEqual(file.read(), before)
        if os.name == "posix":
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o644)
        # Then the new key is a new host (to confirm)
        jcluster.check_host_key(path, "node1", new, lambda *a: True)
        # The Workflow manager removes it and connects again
        manager = self.make_manager()
        try:
            with open(path, "w") as file:
                file.write(f"node1 {line}\n")
            reconnected = []
            manager.toggle_connection = lambda: reconnected.append(True)
            manager.remove_host_key_and_reconnect(jcluster.HostKeyError(
                "changed", "changed", "node1", path))
            with open(path) as file:
                self.assertEqual(file.read(), "")
            self.assertEqual(reconnected, [True])
        finally:
            self.dispose(manager)

    def test_command_timeout(self):
        # A command that doesn't end: TimeoutError, its channel closed,
        # the connection kept; opening a channel has a timeout too
        class Channel:
            closed = False

            def settimeout(self, _t):
                pass

            def exec_command(self, _c):
                pass

            def exit_status_ready(self):
                return False

            def recv_ready(self):
                return False

            def recv_stderr_ready(self):
                return False

            def close(self):
                Channel.closed = True

        class Transport:
            timeouts = []

            def is_active(self):
                return True

            def open_session(self, timeout=None):
                Transport.timeouts.append(timeout)
                return Channel()

        connection = jcluster.SlurmConnection("host", "me")
        connection.transport = Transport()
        with self.assertRaises(TimeoutError):
            connection.run("sacct", timeout=0.1)
        self.assertEqual(Transport.timeouts, [0.1])
        self.assertTrue(Channel.closed)
        self.assertTrue(connection.connected)

    def test_status_of_a_killed_run(self):
        run = tempfile.mkdtemp(dir=self.folder.name)
        with open(os.path.join(run, "parameters.json"), "w") as file:
            json.dump({"status": "running"}, file)
        self.assertEqual(jcore.finished_status(run, -9)[0], jcore.FAILED)
        with open(os.path.join(run, "run.log"), "w") as file:
            file.write("Traceback\nValueError: no flat field\n")
        os.remove(os.path.join(run, "parameters.json"))
        self.assertEqual(jcore.finished_status(run, 1),
                         (jcore.FAILED, "ValueError: no flat field"))

    def test_job_list_of_the_first_version(self):
        path = os.path.join(self.folder.name, "v1.json")
        with open(path, "w") as file:
            json.dump({"version": 1, "template": self.template, "jobs": [
                {"id": 4, "name": "s2", "data": self.scans[1]["data"],
                 "key": "", "center": 47.5, "crop_left": None,
                 "inputs": None, "status": "submitted", "mode": "slurm",
                 "slurm_id": "12", "run_folder": "/r"}], "next_id": 5},
                file)
        job_list = jcore.load_job_list(path)
        job = job_list["jobs"][0]
        self.assertEqual((job["status"], job["slurm_id"],
                          job["resources"]["target"]),
                         (jcore.PENDING, "12", jcore.SLURM))
        self.assertEqual(job["params"]["center"]["value"], 47.5)
        self.assertEqual(job["params"]["inputs"]["flat"]["path"],
                         self.scans[1]["flat"])
        self.assertIsNotNone(job_list["workflows"]["full_reconstruction"])

    # GUI
    def make_manager(self, output="jobs"):
        # Not the job list of another test
        util.update_config(job_list="", job_output=os.path.join(
            self.folder.name, output), job_python=sys.executable,
            job_local_python="")
        return JobManager()

    def wait_jobs(self, manager):
        running = []
        self.wait(lambda: running.append(sum(
            j["status"] == jcore.RUNNING for j in manager.jobs)) or all(
            j["status"] in jcore.FINAL for j in manager.jobs), tab=manager)
        return max(running)

    def test_edit_parameters_of_a_job_in_the_table(self):
        """Double-click on a job (or right-click, Edit parameters...): its
        parameters in a window; editable for a draft (or failed,
        cancelled) job, read-only once it ran."""
        manager = self.make_manager("edit_job")
        try:
            params = copy.deepcopy(self.template)
            manager.jobs.append(jcore.make_job(manager.next_id(), params,
                                               "Full reconstruction"))
            manager.fill_table()
            seen = []

            def edit(value, accept=True):
                def run(dialog, table):
                    seen.append(table.editable)
                    row = [r for r, (path, _v) in enumerate(table.rows)
                           if path == ("center", "value")][0]
                    if table.editable:
                        table.item(row, 1).setText(value)
                    return QDialog.Accepted if accept else QDialog.Rejected
                return run

            # Cancel: unchanged
            manager.exec_params_dialog = edit("46.5", accept=False)
            manager.table.cellDoubleClicked.emit(0, 1)
            self.assertNotEqual(manager.jobs[0]["params"]["center"]["value"],
                                46.5)
            # OK: changed and saved
            manager.exec_params_dialog = edit("46.5")
            manager.table.cellDoubleClicked.emit(0, 1)
            self.assertEqual(manager.jobs[0]["params"]["center"]["value"],
                             46.5)
            saved = jcore.load_job_list(manager.list_path)
            self.assertEqual(saved["jobs"][0]["params"]["center"]["value"],
                             46.5)
            # Ran (completed): shown read-only, not changed
            manager.jobs[0]["status"] = jcore.COMPLETED
            manager.exec_params_dialog = edit("40.0")
            manager.edit_job_params(0)
            self.assertEqual(manager.jobs[0]["params"]["center"]["value"],
                             46.5)
            self.assertEqual(seen, [True, True, False])
        finally:
            self.dispose(manager)

    def test_tab_job_batch_add_and_local_queue(self):
        full = FullRecon()
        manager = self.make_manager("local")
        try:
            for kind in ("metadata", "flat", "dark"):
                full.set_input(kind, self.scans[0][kind])
            full.check_gpu.setChecked(False)
            manager.template_tabs = {"full_reconstruction": full}
            full.add_job_func = \
                lambda: manager.add_job_of_tab("full_reconstruction")
            # 'Add to job list' of the tab (no output base there: the
            # Settings' one): a draft job, and the tab's workflow
            full.btn_add_job.click()
            self.assertEqual([(j["name"], j["status"]) for j in manager.jobs],
                             [("scan_00001", jcore.DRAFT)])
            self.assertIsNotNone(
                manager.workflow_entry("full_reconstruction"))
            # Batch add: the workflow applied to the other scans
            manager.add_jobs("full_reconstruction",
                             [{"path": s["data"], "center": 47.5, "flat": s["flat"],
                  "dark": s["dark"]}
                              for s in self.scans[1:]])
            self.assertEqual([j["name"] for j in manager.jobs],
                             ["scan_00001", "scan_00002", "scan_00003"])
            self.assertTrue(os.path.isfile(manager.list_path))
            # An edited parameter of a job (Job details)
            manager.table.selectRow(2)
            table = manager.param_table
            row = [r for r, (path, _v) in enumerate(table.rows)
                   if path == ("center", "value")][0]
            table.item(row, 1).setText("46.5")
            self.assertEqual(manager.jobs[2]["params"]["center"]["value"],
                             46.5)
            # One workflow at a time on this computer: the jobs wait for
            # the run of a tab, then the tab can't run while they're queued
            full.local_run_active = lambda: True
            manager.run_all()
            manager.tick()
            self.assertEqual({j["status"] for j in manager.jobs},
                             {jcore.QUEUED})
            del full.local_run_active
            with self.assertRaisesRegex(ValueError, "Workflow manager"):
                rutil.check_local_run(full)
            # One job at a time, on this computer (not connected)
            self.assertEqual(self.wait_jobs(manager), 1)
            self.assertEqual([j["status"] for j in manager.jobs],
                             [jcore.COMPLETED] * 3)
            for job in manager.jobs:
                self.assertTrue(job["run_folder"].startswith(
                    os.path.join(self.folder.name, "local")))
                self.assertEqual(job["resources"]["target"], jcore.LOCAL)
            record = jcore.run_record(manager.jobs[2]["run_folder"])
            self.assertEqual(record["center"]["value"], 46.5)
            saved = jcore.load_job_list(manager.list_path)
            self.assertEqual([j["status"] for j in saved["jobs"]],
                             [jcore.COMPLETED] * 3)
            # Preview of the output
            manager.table.selectRow(1)
            manager.show_preview()
            self.assertEqual(len(manager.preview), 8)
            self.assertIsNotNone(manager.p_preview.image_item.raw_data)
        finally:
            self.dispose(manager)
            self.dispose(full)

    def test_center_finding_job(self):
        manager = self.make_manager("centers")
        try:
            template = json.loads(json.dumps(self.template))
            template.update(workflow="center_finding",
                            centers={"start": 46, "stop": 49, "step": 1},
                            slice_index=-1)
            manager.set_workflow(template, "test")
            manager.add_jobs("center_finding",
                             [{"path": self.scans[1]["data"],
                               "flat": self.scans[1]["flat"],
                               "dark": self.scans[1]["dark"]}])
            manager.run_all()
            self.wait_jobs(manager)
            job = manager.jobs[0]
            self.assertEqual(job["status"], jcore.COMPLETED)
            self.assertIn(jcore.core.CENTER_PREFIX, job["run_folder"])
            manager.table.selectRow(0)
            manager.show_preview()
            self.assertEqual(manager.preview.labels,
                             ["center 46", "center 47", "center 48",
                              "center 49"])
        finally:
            self.dispose(manager)

    def test_output_base_switches_the_job_list(self):
        manager = self.make_manager("proposal_a")
        first = os.path.join(self.folder.name, "proposal_a")
        second = os.path.join(self.folder.name, "proposal_b")
        try:
            manager.set_workflow(json.loads(json.dumps(self.template)),
                                 "test")
            manager.add_jobs("full_reconstruction",
                             [{"path": self.scans[1]["data"],
                               "flat": self.scans[1]["flat"],
                               "dark": self.scans[1]["dark"]}])
            path = manager.list_path
            self.assertTrue(path.startswith(first))
            # Another proposal: an empty Workflow manager
            manager.edit_output.setText(second)
            manager.on_output_entered()
            self.assertEqual(rutil.output_base(), second)
            self.assertEqual(manager.jobs, [])
            self.assertEqual(manager.list_path, "")
            self.assertIsNone(manager.workflow_entry("full_reconstruction"))
            # Back: its job list, with the workflow, is opened again
            manager.edit_output.setText(first)
            manager.on_output_entered()
            self.assertEqual(manager.list_path, path)
            self.assertEqual(len(manager.jobs), 1)
            self.assertIsNotNone(
                manager.workflow_entry("full_reconstruction"))
        finally:
            self.dispose(manager)

    def test_save_configuration_of_a_tab(self):
        full = FullRecon()
        other = FullRecon()
        try:
            for kind in ("metadata", "flat", "dark"):
                full.set_input(kind, self.scans[0][kind])
            rutil.set_settings(
                output_base=os.path.join(self.folder.name, "cfg"))
            path = os.path.join(self.folder.name, "full.json")
            self.assertEqual(full.btn_save_config.text(),
                             "Save config/script...")
            # A .json name typed: the script is saved next to it too
            self.patch(QFileDialog, "getSaveFileName",
                       lambda *a, **k: (path, ""))
            self.assertEqual(
                [os.path.basename(f) for f in full.save_config()],
                ["full.py", "full.json"])
            self.patch(QFileDialog, "getOpenFileName",
                       lambda *a, **k: (path, ""))
            other.load_config()
            self.assertEqual(other.collect_params(), full.collect_params())
            # No extension typed: both files, and the script runs on its own
            folder = tempfile.mkdtemp(dir=self.folder.name)
            self.patch(QFileDialog, "getSaveFileName", lambda *a, **k: (
                os.path.join(folder, "my_recon"), ""))
            files = full.save_config()
            self.assertEqual([os.path.basename(f) for f in files],
                             ["my_recon.py", "my_recon.json"])
            with open(files[1]) as stream:
                saved = json.load(stream)
            self.assertEqual(saved["output"]["run_folder"], "")
            self.assertEqual(saved["inputs"],
                             full.collect_params()["inputs"])
            result = subprocess.run(
                [sys.executable, files[0]], cwd=folder, capture_output=True,
                text=True, timeout=300)
            self.assertEqual(result.returncode, 0, result.stdout +
                             result.stderr)
            self.assertIn("Ended (completed)", result.stdout)
        finally:
            self.dispose(full)
            self.dispose(other)

    def write_list(self, jobs):
        job_list = jcore.new_job_list()
        job_list["jobs"] = jobs
        path = os.path.join(tempfile.mkdtemp(dir=self.folder.name),
                            "jobs.json")
        jcore.save_job_list(path, job_list)
        return path

    def slow_job(self, job_id, seconds):
        run = tempfile.mkdtemp(dir=self.folder.name)
        script = os.path.join(run, "slow.py")
        with open(script, "w") as file:
            file.write(SLOW_SCRIPT.replace("SECONDS", str(seconds)))
        proc = jcore.start_local(sys.executable, script,
                                 os.path.join(run, "run.log"))
        job = jcore.make_job(job_id, self.template, name="slow")
        job.update(status=jcore.RUNNING, run_folder=run, pid=proc.pid,
                   host=jcore.hostname(), script=script,
                   resources={"target": jcore.LOCAL,
                              "python": sys.executable})
        return job, proc

    def test_reopened_list_follows_running_and_queued_jobs(self):
        running, proc = self.slow_job(1, 3.0)
        queued = jcore.make_job(2, self.template, name="queued")
        queued.update(status=jcore.QUEUED,
                      resources=running["resources"])
        ended = jcore.make_job(3, self.template, name="ended")
        ended.update(status=jcore.RUNNING, pid=999999999,
                     host=jcore.hostname(), resources=running["resources"],
                     run_folder=tempfile.mkdtemp(dir=self.folder.name))
        path = self.write_list([running, queued, ended])
        manager = self.make_manager()
        try:
            manager.open_list_file(path)
            manager.fill_table()
            jobs = manager.jobs
            self.assertEqual((jobs[0]["status"], jobs[0]["message"]),
                             (jcore.RUNNING, "re-attached"))
            self.assertEqual(jobs[1]["status"], jcore.DRAFT)
            self.assertEqual(jobs[2]["status"], jcore.FAILED)
            self.wait(lambda: jobs[0]["status"] in jcore.FINAL, 30,
                      tab=manager)
            self.assertEqual(jobs[0]["status"], jcore.COMPLETED)
        finally:
            proc.wait(10)
            self.dispose(manager)

    def test_cancel_a_local_job(self):
        job, proc = self.slow_job(1, 60.0)
        path = self.write_list([job])
        manager = self.make_manager()
        try:
            manager.open_list_file(path)
            manager.fill_table()
            manager.local_procs[1] = proc
            # Started (its stop handler is set)
            self.wait(lambda: jcore.record_status(job["run_folder"])[0] ==
                      jcore.RUNNING, 20)
            manager.table.selectRow(0)
            manager.cancel_jobs()
            self.assertEqual(manager.jobs[0]["status"], jcore.STOPPING)
            self.wait(lambda: manager.jobs[0]["status"] in jcore.FINAL, 20,
                      tab=manager)
            self.assertEqual(manager.jobs[0]["status"], jcore.CANCELLED)
        finally:
            self.dispose(manager)

    def test_slurm_submission_monitoring_and_cluster_view(self):
        manager = self.make_manager("slurm")
        connection = FakeConnection()
        try:
            manager.set_workflow(json.loads(json.dumps(self.template)),
                                 "test")
            manager.add_jobs("full_reconstruction",
                             [{"path": s["data"], "flat": s["flat"],
                               "dark": s["dark"]} for s in self.scans[:2]])
            jobs = manager.jobs
            manager.combo_cores.setCurrentIndex(
                manager.combo_cores.findData(32))
            # Connected: the jobs run on the cluster
            manager.set_client(jcluster.SlurmClient(connection), "cluster",
                               "me")
            manager.run_all()
            self.wait(lambda: not manager.is_busy())
            self.assertEqual([j["status"] for j in jobs],
                             [jcore.PENDING] * 2)
            self.assertEqual(jobs[0]["resources"]["cpus"], 32)
            sbatch = os.path.join(jobs[0]["run_folder"], jcore.SBATCH_NAME)
            with open(sbatch) as file:
                text = file.read()
            self.assertIn(f"{sys.executable} -u", text)
            self.assertIn("#SBATCH --cpus-per-task=32", text)
            connection.state = "RUNNING"
            # A forced poll is skipped while one is in progress (the next
            # one would come only after the auto-refresh interval)
            self.wait(lambda: not manager.polling)
            manager.poll_slurm(force=True)
            self.wait(lambda: jobs[0]["status"] == jcore.RUNNING)
            manager.stop_jobs(jobs)
            self.wait(lambda: all(j["status"] == jcore.CANCELLED
                                  for j in jobs))
            self.assertTrue(any(c.startswith("scancel")
                                for c in connection.commands))
            # The cluster: availability (GPU nodes), your jobs, the users
            manager.show_resources_page(1)
            self.wait(lambda: manager.users_table.rowCount() == 2)
            self.assertIn("1 idle, 1 mixed", manager.lbl_nodes.text())
            self.assertEqual(manager.bar_cluster_gpus.format(),
                             "3 / 8 used, 5 free")
            # The largest user first; you in bold
            self.assertEqual(manager.users_table.item(0, 0).text(), "other")
            self.assertTrue(manager.users_table.item(1, 0).font().bold())
            self.assertEqual(manager.my_queue_table.rowCount(), 1)
            self.assertEqual(manager.my_queue_table.item(0, 0).text(), "101")
            self.assertIn("Updated", manager.lbl_cluster_updated.text())
            # CPU device: all the usable nodes
            manager.combo_device.setCurrentIndex(
                manager.combo_device.findData("CPU"))
            self.assertEqual(manager.lbl_nodes.text(),
                             "Nodes: 1 idle, 1 mixed, 1 allocated, 1 down")
        finally:
            self.dispose(manager)

    def test_mark_stuck_jobs_as_failed(self):
        slurm = dict(jcore.SLURM_DEFAULTS, host="cluster", user="me")
        purged = jcore.make_job(1, self.template, name="purged")
        purged.update(status=jcore.RUNNING, slurm_id="77", resources=slurm,
                      run_folder=tempfile.mkdtemp(dir=self.folder.name))
        lost = jcore.make_job(2, self.template, name="lost")
        lost.update(status=jcore.RUNNING, pid=999999999, host="gone-host",
                    resources={"target": jcore.LOCAL,
                               "python": sys.executable},
                    run_folder=tempfile.mkdtemp(dir=self.folder.name))
        manager = self.make_manager()
        try:
            manager.open_list_file(self.write_list([purged, lost]))
            manager.fill_table()
            jobs = manager.jobs
            manager.table.selectAll()
            with self.assertRaises(ValueError):
                manager.remove_jobs.__wrapped__(manager)
            manager.mark_jobs_failed()
            self.assertEqual([j["status"] for j in jobs],
                             [jcore.FAILED] * 2)
            self.assertIn("marked as failed", jobs[1]["message"])
            with open(manager.list_path) as file:
                saved = json.load(file)
            self.assertEqual([j["status"] for j in saved["jobs"]],
                             [jcore.FAILED] * 2)
            manager.remove_jobs()
            self.assertEqual(manager.jobs, [])
        finally:
            self.dispose(manager)

    def test_reopened_stopping_job_keeps_its_stop(self):
        job, proc = self.slow_job(1, 60.0)
        job["status"] = jcore.STOPPING
        manager = self.make_manager()
        try:
            manager.open_list_file(self.write_list([job]))
            self.assertEqual(manager.jobs[0]["status"], jcore.STOPPING)
            self.assertIn(1, manager.stop_times)
        finally:
            proc.kill()
            proc.wait(10)
            self.dispose(manager)

    def write_cli(self, folder):
        path = os.path.join(folder, "cli_tool.py")
        with open(path, "w") as stream:
            stream.write(textwrap.dedent('''\
                import argparse, json
                parser = argparse.ArgumentParser()
                parser.add_argument("label", help="Positional")
                parser.add_argument("-s", "--scan", type=int, required=True)
                parser.add_argument("--bits", type=int, default=8,
                                    choices=[8, 16])
                parser.add_argument("--fast", action="store_true")
                args = parser.parse_args()
                with open(f"result_{args.scan}.json", "w") as stream:
                    json.dump(vars(args), stream)
                '''))
        return path

    def test_custom_script_arguments_and_lists(self):
        import algotomgui.lib.custom_scripts as cscripts
        with tempfile.TemporaryDirectory() as folder:
            arguments, has_parser = cscripts.parse_arguments(
                self.write_cli(folder))
        self.assertTrue(has_parser)
        info = {a["flag"]: a for a in arguments}
        self.assertEqual(list(info), ["label", "--scan", "--bits", "--fast"])
        self.assertTrue(info["--scan"]["required"])
        self.assertEqual(info["--bits"]["choices"], [8, 16])
        self.assertTrue(info["--fast"]["flag_only"])
        jobs, _ = cscripts.expand_jobs(
            arguments, {"label": "a,b,c", "--scan": "5-7", "--bits": "16",
                        "--fast": True},
            {"label": True, "--scan": True})
        self.assertEqual([str(j["--scan"]) for j in jobs], ["5", "6", "7"])
        self.assertEqual([j["label"] for j in jobs], ["a", "b", "c"])
        self.assertEqual(jcore.custom_arguments(
            cscripts.script_params("x.py", jobs[0])),
            ["a", "--scan", "5", "--bits", "16", "--fast"])
        # Lengths checked first (before the values: "q" is not an integer)
        with self.assertRaisesRegex(ValueError, "same number.*label: 2.*"
                                                "--scan: 3"):
            cscripts.expand_jobs(arguments, {"label": "a,b",
                                             "--scan": "5, 6, q",
                                             "--bits": "8", "--fast": False},
                                 {"label": True, "--scan": True})
        # The dialog: no jobs while the lists differ in length
        with tempfile.TemporaryDirectory() as folder:
            dialog = cscripts.ScriptDialog(None, self.write_cli(folder), True)
            try:
                dialog.list_checks["label"].setChecked(True)
                dialog.list_checks["--scan"].setChecked(True)
                dialog.fields["label"].setText("a,b")
                dialog.fields["--scan"].setText("5-7")
                self.assertFalse(dialog.btn_ok.isEnabled())
                self.assertIn("same number", dialog.lbl_jobs.text())
                dialog.fields["label"].setText("a,b,c")
                self.assertTrue(dialog.btn_ok.isEnabled())
                self.assertIn("3 job(s)", dialog.lbl_jobs.text())
            finally:
                self.dispose(dialog)

    def test_custom_script_jobs_run_locally(self):
        from PySide6.QtWidgets import QDialog
        with tempfile.TemporaryDirectory() as folder:
            # A path with "\U" (as C:\Users on Windows), in the launcher
            scripts = os.path.join(folder, "x\\Users")
            os.makedirs(scripts)
            script = self.write_cli(scripts)
            manager = JobManager()
            try:
                rutil.set_settings(output_base=os.path.join(folder, "out"))
                manager.jobs.clear()
                manager.fill_table()
                manager.custom_scripts = [script]
                manager.fill_custom_scripts()
                manager.script_list.setCurrentRow(0)

                def batch(dialog):
                    dialog.fields["label"].setText("x")
                    dialog.fields["--scan"].setText("3,4")
                    dialog.list_checks["--scan"].setChecked(True)
                    return QDialog.Accepted
                manager.exec_script_dialog = batch
                self.assertEqual(len(manager.add_script_jobs(True)), 2)
                manager.show_details(manager.jobs[0])
                manager.run_all()
                self.wait(lambda: all(j["status"] in jcore.FINAL
                                      for j in manager.jobs), tab=manager)
                for job, scan in zip(manager.jobs, (3, 4)):
                    self.assertEqual(job["status"], "completed",
                                     job["message"])
                    with open(os.path.join(job["run_folder"],
                                           f"result_{scan}.json")) as stream:
                        self.assertEqual(json.load(stream)["label"], "x")
            finally:
                self.dispose(manager)

    def test_custom_script_editor(self):
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QTextCursor
        from PySide6.QtTest import QTest
        import algotomgui.lib.script_editor as editor
        with tempfile.TemporaryDirectory() as folder:
            script = self.write_cli(folder)
            copy = os.path.join(folder, "copy.py")
            manager = JobManager()
            try:
                manager.custom_scripts = [script]
                manager.fill_custom_scripts()
                manager.script_list.setCurrentRow(0)
                self.patch(QFileDialog, "getSaveFileName",
                           lambda *a, **k: (copy, ""))

                def edit(dialog):
                    code = dialog.editor
                    cursor = code.textCursor()
                    cursor.movePosition(QTextCursor.End)
                    code.setTextCursor(cursor)
                    # Auto-indent after ':' and dedent after return
                    QTest.keyClicks(code, "def f(a):")
                    QTest.keyClick(code, Qt.Key_Return)
                    QTest.keyClicks(code, "return a")
                    QTest.keyClick(code, Qt.Key_Return)
                    QTest.keyClicks(code, "f(1)")
                    self.assertIsNone(dialog.check_code())
                    self.assertTrue(dialog.save_as())
                    return QDialog.Accepted
                manager.exec_editor = edit
                self.assertEqual(manager.edit_custom_script(), copy)
                with open(copy) as stream:
                    self.assertTrue(stream.read().endswith(
                        "def f(a):\n    return a\nf(1)\n"))
                self.assertEqual(manager.custom_scripts, [script, copy])
                self.assertEqual(editor.check_syntax("def (:")[0], 1)
            finally:
                self.dispose(manager)

    def test_script_editor_close_button(self):
        from PySide6.QtCore import QTimer
        import algotomgui.lib.script_editor as editor
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "edited.py")
            with open(path, "w") as stream:
                stream.write("x = 1\n")
            dialog = editor.ScriptEditor(None, path)
            try:
                widths = {b.width() for b in dialog.findChildren(
                    editor.QPushButton)}
                self.assertEqual(len(widths), 1)
                answers = []
                self.patch(QMessageBox, "question",
                           lambda *a, **k: answers.pop(0))

                def click_close():
                    dialog.btn_close.click()
                    if dialog.isVisible():  # Cancel: still open
                        QTimer.singleShot(50, click_close)
                # Unsaved changes: Cancel keeps it open, Discard closes it
                dialog.editor.appendPlainText("y = 2")
                answers[:] = [QMessageBox.Cancel, QMessageBox.Discard]
                QTimer.singleShot(50, click_close)
                self.assertEqual(dialog.exec(), QDialog.Rejected)
                self.assertEqual(answers, [])
                with open(path) as stream:
                    self.assertEqual(stream.read(), "x = 1\n")
                # The window's close button, no changes: no question
                dialog.editor.document().setModified(False)
                QTimer.singleShot(50, dialog.close)
                self.assertEqual(dialog.exec(), QDialog.Rejected)
                self.assertFalse(dialog.isVisible())
            finally:
                self.dispose(dialog)


if __name__ == "__main__":
    unittest.main()
