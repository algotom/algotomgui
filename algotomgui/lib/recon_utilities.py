"""
GUI side of the reconstruction tabs: input helpers (metadata links,
flat/dark pairs, angle keys), generation of the processing scripts and
running them as a separate process.
"""

import functools
import inspect
import os
import re
import sys
import json
import queue
import shutil
import signal
import subprocess
import threading
import time
import weakref
import importlib.util
from datetime import datetime
from pathlib import Path
import h5py

import algotomgui
import algotomgui.lib.recon_core as core
import algotomgui.lib.utilities as util
from algotomgui.lib.recon_core import RECON_METHODS
from algotomgui.lib.utilities import (
    HDF_EXT, TIF_EXT, FLAT_KEY_NAMES, DARK_KEY_NAMES, ANGLE_KEY_NAMES,
    DEFAULT_DATA_KEYS, guess_key, natural_key, find_files)

DEFAULT_RING_METHODS = ("All stripe",)
FEW_SLICES_SCRIPT = "few_slices_reconstruction.py"
TUNING_SCRIPT = "parameter_tuning.py"
FULL_SCRIPT = "full_reconstruction.py"
VERTICAL_SCRIPT = "vertical_slice_reconstruction.py"
REDUCTION_SCRIPT = "data_reduction.py"
CENTER_SCRIPT = "center_finding.py"
# Workflows: titles of the generated scripts and run folder prefixes
WORKFLOW_TITLES = {"few_slices": "Slice reconstruction",
                   "parameter_tuning": "Parameter tuning",
                   "full_reconstruction": "Full reconstruction",
                   "vertical_slices": "Vertical reconstruction",
                   "data_reduction": "Data reduction",
                   "center_finding": "Center finding"}
WORKFLOW_PREFIXES = {"few_slices": core.FEW_SLICES_PREFIX,
                     "parameter_tuning": core.TUNING_PREFIX,
                     "full_reconstruction": core.FULL_PREFIX,
                     "vertical_slices": core.VERTICAL_PREFIX,
                     "data_reduction": core.REDUCTION_PREFIX,
                     "center_finding": core.CENTER_PREFIX}
RUN_LOG = "run.log"
# Settings shared by the tabs: output base (Data browser) and the Python of
# the local runs (Workflow manager; empty: this application's)
SETTINGS = {"output_base": "", "local_python": ""}


def set_settings(**values):
    SETTINGS.update(values)


# Workflows running on this computer, one at a time: {owner: title}
RUNNERS = weakref.WeakKeyDictionary()


def register_runner(owner, title):
    RUNNERS[owner] = title


def running_workflow(owner=None):
    """Title of the runner, other than owner, running a workflow on this
    computer (None: none)."""
    for other, title in list(RUNNERS.items()):
        if other is owner:
            continue
        try:
            active = other.local_run_active()
        except RuntimeError:
            # Its Qt object is deleted
            continue
        if active:
            return title
    return None


def check_local_run(owner=None):
    """Before starting a workflow on this computer."""
    title = running_workflow(owner)
    if title:
        raise ValueError(f"A workflow is running on this computer: "
                         f"{title}.\nOnly one workflow runs at a time: wait "
                         f"for it to end, or stop it.")


# A run recorded as running but whose output is older is taken as stopped
# (killed) by hdf_being_written
STALE_RUN_S = 600


def hdf_being_written(path):
    """Message if an HDF file (or a run folder of tif files) is written by
    a running script, else None: a run of this application, or a run
    folder whose record (parameters.json) says running and whose output was
    modified recently (STALE_RUN_S; an older one: the run was killed)."""
    path = os.path.abspath(path)
    for owner, title in list(RUNNERS.items()):
        try:
            folders = owner.local_run_folders()
        except (AttributeError, RuntimeError):
            continue
        for folder in folders:
            folder = os.path.abspath(folder)
            try:
                inside = os.path.commonpath([folder, path]) == folder
            except ValueError:
                # Different drives
                continue
            if inside:
                return (f"{path}\nis being written by a running script "
                        f"({title}).\nOpen it when the run has ended.")
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    record = os.path.join(folder, core.RECON_PARAMS_JSON)
    try:
        with open(record, "r") as file:
            status = json.load(file).get("status")
        recent = time.time() - os.path.getmtime(path) < STALE_RUN_S
    except (OSError, ValueError, AttributeError):
        return None
    if status == "running" and recent:
        return (f"{path}\nis being written by a running script (its "
                f"record, {core.RECON_PARAMS_JSON}, says 'running').\n"
                f"Open it when the run has ended.")
    return None


# Workflow parameters only (Get from tab): no inputs or output base needed
WORKFLOW_ONLY = threading.local()


class workflow_only:
    """Context in which the tabs collect their processing parameters
    without inputs nor output base."""

    def __enter__(self):
        WORKFLOW_ONLY.active = True
        return self

    def __exit__(self, *_exc):
        WORKFLOW_ONLY.active = False
        return False


def workflow_only_active():
    return bool(getattr(WORKFLOW_ONLY, "active", False))


# Set by the application: asks for the output base when none is set yet
# (returns the folder chosen, or "")
ASK_OUTPUT_BASE = None
_asking = []


def output_base():
    """The output base folder of all the runs (Data browser); none for
    a workflow's parameters."""
    if workflow_only_active():
        return ""
    folder = SETTINGS["output_base"].strip()
    if not folder and ASK_OUTPUT_BASE is not None and not _asking:
        _asking.append(True)
        try:
            ASK_OUTPUT_BASE()
        finally:
            _asking.clear()
        folder = SETTINGS["output_base"].strip()
    if not folder:
        raise ValueError("Please set the output base folder (Output base, "
                         "in the Data browser tab)!")
    return os.path.abspath(folder)


def local_python():
    """The Python interpreter of the local runs (Workflow manager; empty:
    the one of this application)."""
    python = SETTINGS["local_python"].strip() or sys.executable
    if not os.path.isfile(python):
        raise ValueError(f"No such Python interpreter: {python} (Local "
                         f"Python, Workflow manager tab)")
    return python


# A scan number typed in an input path: "55", "#55" or "scan 55"
SCAN_NUMBER_RE = re.compile(r"^\s*(?:scan[\s_-]*)?#?(\d+)\s*$", re.I)


def parse_scan_number(text):
    """The scan number of a typed input path, or None."""
    match = SCAN_NUMBER_RE.match(text or "")
    return int(match.group(1)) if match else None


def number_of_name(name):
    """The last number of a file or folder name (scan_00055.nxs: 55)."""
    numbers = re.findall(r"\d+", os.path.splitext(name)[0])
    return int(numbers[-1]) if numbers else None


def subfolders(folder):
    try:
        names = sorted(os.listdir(folder), key=natural_key)
    except OSError:
        return []
    return [os.path.join(folder, n) for n in names
            if not n.startswith(".") and os.path.isdir(
                os.path.join(folder, n))]


def scan_parent_folders(base, folders):
    """Folders that may hold the scan folders: each folder of the rule (in
    order) in the input base, its parent or its sub-folders, then the base
    itself."""
    base = os.path.abspath(base)
    roots = [base, os.path.dirname(base)] + subfolders(base)
    found = []
    for folder in folders:
        for root in roots:
            path = os.path.normpath(os.path.join(root, folder))
            if os.path.isdir(path) and path not in found:
                found.append(path)
    if base not in found:
        found.append(base)
    return found


def scan_file(folder, number):
    """The HDF/nxs file of a scan folder: a .nxs file first, then one named
    with the scan number."""
    try:
        names = sorted(os.listdir(folder), key=natural_key)
    except OSError:
        return None
    files = [n for n in names if n.lower().endswith(HDF_EXT) and
             os.path.isfile(os.path.join(folder, n))]
    if not files:
        return None
    files.sort(key=lambda n: (not n.lower().endswith(".nxs"),
                              number_of_name(n) != number))
    return os.path.join(folder, files[0])


def find_scan_file(number, base, folders):
    """The HDF/nxs file of scan number in the scan folders of the rule
    (scan 1: scan_00001, not scan_00011)."""
    if not base or not os.path.isdir(base):
        raise ValueError("Set the input base (Data browser) to find scans by "
                         "their number!")
    for parent in scan_parent_folders(base, folders):
        for folder in subfolders(parent):
            if number_of_name(os.path.basename(folder)) != number:
                continue
            path = scan_file(folder, number)
            if path:
                return path
    raise ValueError(f"Can't find scan {number}: no folder with this number "
                     f"(holding an HDF/nxs file) in "
                     f"{', '.join(folders) or 'the input base'} of the "
                     f"input base {base}, its parent or its sub-folders. "
                     f"See Set rule.")


def hdf_link_target(file_path, key, ndims=(3,)):
    """(file, key) of a dataset (of ndims dimensions, 3D by default) reached
    from 'key' of an HDF file: across an external link at the key or one of
    its parent groups, or in the file itself. None if there's no such
    dataset."""
    parts = [p for p in key.strip("/").split("/") if p]
    if not parts:
        return None
    with h5py.File(file_path, "r") as file:
        group = file
        for num, name in enumerate(parts):
            try:
                link = group.get(name, getlink=True)
            except Exception:
                return None
            if link is None:
                return None
            if isinstance(link, h5py.ExternalLink):
                target = link.filename
                if not os.path.isabs(target):
                    target = os.path.join(
                        os.path.dirname(os.path.abspath(file_path)), target)
                target = os.path.normpath(target)
                inner = "/".join([link.path.strip("/")] + parts[num + 1:])
                inner = inner.strip("/")
                if not os.path.isfile(target):
                    return None
                try:
                    with h5py.File(target, "r") as linked:
                        dataset = linked.get(inner)
                        if isinstance(dataset, h5py.Dataset) and \
                                dataset.ndim in ndims:
                            return target, inner
                except OSError:
                    return None
                return None
            if num == len(parts) - 1:
                break
            try:
                group = group[name]
            except Exception:
                return None
            if not isinstance(group, h5py.Group):
                return None
        try:
            dataset = file.get("/".join(parts))
        except Exception:
            return None
        if isinstance(dataset, h5py.Dataset) and dataset.ndim in ndims:
            return os.path.abspath(file_path), "/".join(parts)
    return None


def find_linked_data(meta_path, keys=None):
    """(file, key) of the tomography data referenced by a metadata HDF file
    (an external link, or a dataset, at the read rule's path, e.g.
    entry/data/data), or ('', '')."""
    keys = keys or util.rule_first("data", DEFAULT_DATA_KEYS)
    if not (os.path.isfile(meta_path) and
            meta_path.lower().endswith(HDF_EXT)):
        return "", ""
    for key in keys:
        try:
            found = hdf_link_target(meta_path, key)
        except OSError:
            return "", ""
        if found:
            return found
    return "", ""


# Flat and dark field paths tried after the read rule's
METADATA_REF_KEYS = {"flat": ("exchange/data_white",),
                     "dark": ("exchange/data_dark",)}


def find_image_key(*paths):
    """(file, key) of the image key (1D) at the read rule's path in the
    first of the HDF files that has it (a dataset or a link); None if the
    rule's layout isn't Image key or none has it."""
    if not util.image_key_layout():
        return None
    key = util.read_rule()["image_key"]
    for path in paths:
        if not (path and os.path.isfile(path) and
                path.lower().endswith(HDF_EXT)):
            continue
        try:
            found = hdf_link_target(path, key, ndims=(1,))
        except OSError:
            continue
        if found:
            return found
    return None


def image_key_ranges(found):
    """Index ranges {"data", "flat", "dark": (start, stop)} given by an
    image key, e.g. 10 dark, 50 flat, 1801 projections: dark (0, 10), flat
    (10, 60), data (60, -1). Non-contiguous flat or dark images are left
    out (the image key selects them)."""
    import numpy as np
    keys = image_key_values(found)
    if keys is None:
        raise ValueError(f"Can't read the image key {found[1]} of "
                         f"{found[0]}")
    ranges = {}
    for kind, value in (("data", 0), ("flat", 1), ("dark", 2)):
        indices = np.flatnonzero(keys == value)
        if not len(indices):
            continue
        first, last = int(indices[0]), int(indices[-1])
        if kind != "data" and last - first + 1 != len(indices):
            continue
        ranges[kind] = (first, -1 if last == len(keys) - 1 else last + 1)
    return ranges


def image_key_values(found):
    """The image key ((file, key)) as integers, or None."""
    import numpy as np
    if not found:
        return None
    try:
        with h5py.File(found[0], "r") as file:
            return np.round(np.asarray(file[found[1]][()]).ravel()).astype(
                int)
    except Exception:
        return None


def dataset_length(path, key):
    """Length (first dimension) of an HDF dataset, or None."""
    try:
        with h5py.File(path, "r") as file:
            return int(file[key].shape[0])
    except Exception:
        return None


def angle_range(ranges, num_images, num_angles):
    """Index range of the angles matching the projections of an image key:
    the projections' range if there is one angle per image, else all."""
    if "data" in ranges and num_angles == num_images:
        return ranges["data"]
    return (0, -1)


def find_linked_references(meta_path):
    """{"flat"/"dark": (file, key)} of the flat and dark fields referenced
    by a metadata HDF file (external links, or datasets in the file); the
    kinds it doesn't reference are left out. Image key layout: none (the
    flat and dark frames are in the data)."""
    refs = {}
    if util.image_key_layout():
        return refs
    if not (os.path.isfile(meta_path) and
            meta_path.lower().endswith(HDF_EXT)):
        return refs
    for kind, keys in METADATA_REF_KEYS.items():
        for key in util.rule_first(kind, keys):
            try:
                found = hdf_link_target(meta_path, key, ndims=(2, 3))
            except OSError:
                return refs
            if found:
                refs[kind] = found
                break
    return refs


def has_rule_angles(path):
    """True if an HDF file has the rotation angles (1D) at the read rule's
    path (a dataset or a link)."""
    if not (os.path.isfile(path) and path.lower().endswith(HDF_EXT)):
        return False
    try:
        return hdf_link_target(path, util.read_rule()["angles"],
                               ndims=(1,)) is not None
    except OSError:
        return False


def guess_angle_key(keys):
    """Key of the rotation angles (the read rule's first, e.g.
    entry/data/rotation_angle), or ''."""
    rule = util.read_rule()["angles"]
    if rule in keys:
        return rule
    return guess_key(keys, ANGLE_KEY_NAMES)


def find_partner_reference(path, kind):
    """Dark field (kind='dark') or flat field (kind='flat') next to the other
    reference: an item of the same folder whose name contains the kind and
    of the same type (folder of tif files, HDF file or tif file), or ''."""
    names = FLAT_KEY_NAMES if kind == "flat" else DARK_KEY_NAMES
    item_path = Path(path)
    if not item_path.exists():
        return ""
    if item_path.is_file():
        suffix = item_path.suffix.lower()
        exts = HDF_EXT if suffix in HDF_EXT else TIF_EXT
    try:
        siblings = sorted(item_path.parent.iterdir(),
                          key=lambda p: natural_key(p.name))
    except OSError:
        return ""
    for item in siblings:
        if item == item_path or \
                not any(n in item.name.lower() for n in names):
            continue
        if item_path.is_dir():
            if item.is_dir() and find_files(str(item), TIF_EXT):
                return str(item)
        elif item.is_file() and item.suffix.lower() in exts:
            return str(item)
    return ""


@functools.lru_cache(maxsize=None)
def algotom_param_docs(module, function):
    """{parameter: description} from the 'Parameters' section of the
    docstring of an algotom function (numpy style), e.g.
    ("prep.removal", "remove_all_stripe")."""
    try:
        import importlib
        func = getattr(importlib.import_module(f"algotom.{module}"),
                       function)
        lines = inspect.cleandoc(func.__doc__ or "").splitlines()
    except Exception:
        return {}
    docs, name, inside = {}, None, False
    for num, line in enumerate(lines):
        if line.strip() == "Parameters" and num + 1 < len(lines) and \
                lines[num + 1].strip().startswith("---"):
            inside = True
            continue
        if not inside or line.strip().startswith("---"):
            continue
        if line and not line.startswith(" "):
            if num + 1 < len(lines) and \
                    lines[num + 1].strip().startswith("---"):
                break
            name, _, kind = line.partition(":")
            name = name.strip()
            docs[name] = f"{name} ({kind.strip()}):" if kind.strip() \
                else f"{name}:"
        elif name and line.strip():
            docs[name] += " " + line.strip()
    return docs


def check_recon_method(method):
    """Raise an error if a reconstruction method or its package is missing."""
    if method not in RECON_METHODS:
        raise ValueError(f"Unknown reconstruction method: {method}")
    package = RECON_METHODS[method]
    if package and importlib.util.find_spec(package) is None:
        raise ValueError(f"The {method} method needs the '{package}' "
                         f"package, which isn't installed!")


# ---------------------------------------------------------------------------
# Scripts
# ---------------------------------------------------------------------------

def core_source():
    """Source code of recon_core, copied into the generated scripts."""
    with open(core.__file__, "r", encoding="utf-8") as file:
        return file.read()


def make_few_slices_script(json_name, workflow="few_slices"):
    """Python script of a workflow (slice reconstruction, parameter
    tuning): a copy of recon_core and the run, with the parameters read
    from the JSON file 'json_name' next to the script (or the file given on
    the command line)."""
    prefix = WORKFLOW_PREFIXES.get(workflow, core.FEW_SLICES_PREFIX)
    # Data reduction: one run folder for all the datasets
    run_parent = "<base_folder>" if workflow == "data_reduction" else \
        "<base_folder>/<name of the data folder>"
    return (
        f'#!/usr/bin/env python\n'
        f'"""\n'
        f'{WORKFLOW_TITLES.get(workflow, workflow)}, generated by Algotom GUI '
        f'{algotomgui.__version__} on '
        f'{datetime.now().isoformat(timespec="seconds")}.\n\n'
        f'Needs numpy, h5py and algotom. The parameters are read from\n'
        f'{json_name} next to this script (edit it if needed). Run:\n'
        f'    python <this script> [parameters.json]\n'
        f'Outputs go to output/run_folder of the parameters, or to a new\n'
        f'folder {run_parent}/{prefix}###\n'
        f'if it is empty.\n'
        f'"""\n\n'
        f'# {"-" * 75}\n'
        f'# Processing code (copy of algotomgui/lib/recon_core.py)\n'
        f'# {"-" * 75}\n\n'
        f'{core_source()}\n\n'
        f'PARAMS_FILE = {json_name!r}\n\n\n'
        f'def now():\n'
        f'    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")\n\n\n'
        f'if __name__ == "__main__":\n'
        f'    import signal\n'
        f'    import sys\n\n'
        f'    def stop(_signum, _frame):\n'
        f'        raise KeyboardInterrupt\n\n'
        f'    # A stop request ends the run cleanly: the output file is closed\n'
        f'    # and the record saved\n'
        f'    signal.signal(signal.SIGTERM, stop)\n'
        f'    if hasattr(signal, "SIGBREAK"):\n'
        f'        signal.signal(signal.SIGBREAK, stop)\n'
        f'    params_file = sys.argv[1] if len(sys.argv) > 1 else \\\n'
        f'        os.path.join(os.path.dirname(os.path.abspath(__file__)),\n'
        f'                     PARAMS_FILE)\n'
        f'    with open(params_file, "r", encoding="utf-8") as file:\n'
        f'        params = json.load(file)\n'
        f'    print(f"Started: {{now()}}", flush=True)\n'
        f'    print(f"Parameters: {{os.path.abspath(params_file)}}", '
        f'flush=True)\n'
        f'    status, code = "failed", 1\n'
        f'    try:\n'
        f'        run_workflow(params, progress=lambda text: '
        f'print(text, flush=True))\n'
        f'        status, code = "completed", 0\n'
        f'    except KeyboardInterrupt:\n'
        f'        status = "cancelled"\n'
        f'    except GpuError as error:\n'
        f'        # A short message, not the traceback of numba/the driver\n'
        f'        print(error.full_message(), flush=True)\n'
        f'    finally:\n'
        f'        print(f"Ended ({{status}}): {{now()}}", flush=True)\n'
        f'    sys.exit(code)\n'
    )


def save_config_and_script(script_path, params):
    """Save config/script...: a .py script of the workflow and its
    parameters in <name>.json next to it (also read by Load
    configuration...). Returns the files written: [script, json]."""
    params = dict(params, output=dict(params.get("output", {}),
                                      run_folder=""))
    return [script_path, save_script(script_path, params)]


def save_script(script_path, params, json_name=None):
    """Write a few-slices script and its parameters: json_name next to the
    script (default: the script name with .json)."""
    json_path = os.path.join(os.path.dirname(script_path), json_name) \
        if json_name else os.path.splitext(script_path)[0] + ".json"
    with open(script_path, "w", encoding="utf-8") as file:
        file.write(make_few_slices_script(
            os.path.basename(json_path),
            params.get("workflow", "few_slices")))
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(params, file, indent=2)
        file.write("\n")
    return json_path


def hdf_left_open(path):
    """True if an HDF file is still flagged as open for write (its writer
    was killed before closing it)."""
    try:
        with h5py.File(path, "r"):
            return False
    except OSError as error:
        return "open for write" in str(error)


def clear_hdf_flags(path):
    """Clear the 'open for write' flags of an HDF file left by a killed
    writer (HDF5 h5clear -s). Returns True if the file can then be opened
    normally."""
    if not hdf_left_open(path):
        return True
    tool = os.path.join(os.path.dirname(sys.executable), "h5clear")
    if not os.path.isfile(tool):
        tool = shutil.which("h5clear")
    if tool is None:
        return False
    subprocess.run([tool, "-s", path], capture_output=True)
    return not hdf_left_open(path)


# Seconds a script has to stop cleanly before it is killed
STOP_TIMEOUT = 30.0


# Terminal colour codes in a script's output (e.g. numba's), not shown
ANSI_CODES = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class ScriptProcess:
    """A generated script run with a Python interpreter in its own process
    group; output lines are queued and written to a log file."""

    def __init__(self, python, script_path, log_path):
        if not os.path.isfile(python):
            raise ValueError(f"No such Python interpreter: {python}")
        self.lines = queue.Queue()
        self.log_path = log_path
        # Opened here so that an unwritable log raises in the caller
        self.log = open(log_path, "a", encoding="utf-8")
        options = {}
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            options["start_new_session"] = True
        try:
            self.process = subprocess.Popen(
                [python, "-u", script_path],
                cwd=os.path.dirname(script_path),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                errors="replace",
                env=dict(os.environ, PYTHONIOENCODING="utf-8"), **options)
        except BaseException:
            self.log.close()
            raise
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        # Always drain the pipe (even if the log cannot be written), else
        # the script blocks on a full pipe
        log = self.log
        try:
            with self.process.stdout as stdout:
                for line in stdout:
                    line = ANSI_CODES.sub("", line)
                    if log is not None:
                        try:
                            log.write(line)
                            log.flush()
                        except (OSError, ValueError):
                            log = None
                    self.lines.put(line.rstrip("\n"))
        finally:
            try:
                self.log.close()
            except OSError:
                pass
            self.process.wait()

    def new_lines(self):
        out = []
        while True:
            try:
                out.append(self.lines.get_nowait())
            except queue.Empty:
                return out

    def is_running(self):
        return self.process.poll() is None or self.reader.is_alive()

    @property
    def returncode(self):
        return self.process.poll()

    def request_stop(self):
        """Ask the script to stop: it ends its current step, closes its
        output file and saves its record (does not wait)."""
        if os.name != "nt":
            # Also when the main process exited: its children may still
            # run in the process group and keep the output pipe open
            self.signal_group(signal.SIGTERM)
            return
        if self.process.poll() is not None:
            return
        try:
            self.process.send_signal(signal.CTRL_BREAK_EVENT)
        except (ProcessLookupError, OSError):
            pass

    def signal_group(self, signum):
        try:
            os.killpg(self.process.pid, signum)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def kill(self):
        if os.name != "nt":
            self.signal_group(signal.SIGKILL)
            return
        if self.process.poll() is not None:
            return
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID",
                            str(self.process.pid)],
                           capture_output=True)
        except (ProcessLookupError, OSError):
            pass

    def stop(self, timeout=STOP_TIMEOUT):
        """Ask the script to stop, kill it after timeout seconds."""
        self.request_stop()
        try:
            self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            self.kill()
        except OSError:
            pass
