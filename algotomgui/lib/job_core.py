"""
Workflow manager without GUI: workflows, jobs, job lists, local and Slurm
runs, progress and previews.
"""

import copy
import csv
import json
import glob
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
from datetime import datetime

import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
import algotomgui.lib.utilities as util

JOB_LIST_VERSION = 2
# workflow: (title, script name, run folder prefix)
WORKFLOWS = {
    "few_slices": ("Slice reconstruction", rutil.FEW_SLICES_SCRIPT,
                   core.FEW_SLICES_PREFIX),
    "center_finding": ("Center finding", rutil.CENTER_SCRIPT,
                       core.CENTER_PREFIX),
    "parameter_tuning": ("Parameter tuning", rutil.TUNING_SCRIPT,
                         core.TUNING_PREFIX),
    "vertical_slices": ("Vertical reconstruction", rutil.VERTICAL_SCRIPT,
                        core.VERTICAL_PREFIX),
    "full_reconstruction": ("Full reconstruction", rutil.FULL_SCRIPT,
                            core.FULL_PREFIX),
    "data_reduction": ("Data reduction", rutil.REDUCTION_SCRIPT,
                       core.REDUCTION_PREFIX),
}
RECON_WORKFLOWS = ("full_reconstruction", "vertical_slices", "few_slices")
# Jobs of a custom Python script (Custom scripts of the Workflow manager):
# the script, run with its arguments by a launcher in the run folder
CUSTOM = "custom_script"
CUSTOM_LAUNCHER = "run_custom_script.py"
CUSTOM_FOLDER = "custom_scripts"

# Status of a job: draft (not run yet), queued (local queue), pending
# (Slurm queue), running, stopping, then completed, failed or cancelled
DRAFT = "draft"
QUEUED = "queued"
PENDING = "pending"
RUNNING = "running"
STOPPING = "stopping"
COMPLETED = "completed"
FAILED = "failed"
CANCELLED = "cancelled"
ACTIVE = (QUEUED, PENDING, RUNNING, STOPPING)
LAUNCHED = (PENDING, RUNNING, STOPPING)
FINAL = (COMPLETED, FAILED, CANCELLED)

LOCAL = "local"
SLURM = "slurm"
# Resources of a Slurm job (as cluster_runner): cores, memory, GPU, time
SLURM_DEFAULTS = {"target": SLURM, "host": "", "user": "", "partition": "",
                  "qos": "long", "cpus": 16, "memory_gb": 32, "gpu": True,
                  "hours": 24, "minutes": 0, "python": ""}
SLURM_CORES = (8, 16, 32, 48)
SLURM_MEMORY_GB = (16, 32, 64, 128)
SBATCH_NAME = "job.sbatch"


def now():
    return datetime.now().isoformat(timespec="seconds")


def workflow_of(params):
    return params.get("workflow") or "few_slices"


def workflow_title(workflow):
    if workflow == CUSTOM:
        return "Custom script"
    return WORKFLOWS.get(workflow, (workflow,))[0]


# ---------------------------------------------------------------------------
# Job lists
# ---------------------------------------------------------------------------

def new_job_list():
    """The workflows (the parameters of each tab) and the jobs."""
    return {"version": JOB_LIST_VERSION,
            "workflows": {workflow: None for workflow in WORKFLOWS},
            "jobs": [], "next_id": 1}


def default_job_list_path(folder):
    """<folder>/job_manager/job_list_<date>_<time>.json."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(folder, "job_manager", f"job_list_{stamp}.json")


def latest_job_list(folder):
    """The job list of an output base saved last
    (<folder>/job_manager/job_list_*.json; None: none)."""
    paths = glob.glob(os.path.join(folder, "job_manager",
                                   "job_list_*.json"))
    return max(paths, key=os.path.getmtime) if paths else None


def save_job_list(path, job_list):
    """Write a job list (atomically: a crash never leaves a partial
    file)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    job_list = dict(job_list, saved=now())
    fd, tmp_path = tempfile.mkstemp(
        prefix=os.path.basename(path) + ".", suffix=".tmp",
        dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(fd, "w") as file:
            # mkstemp makes the file private: keep the list's permissions
            # (it is shared with the group in the proposal folder)
            try:
                mode = os.stat(path).st_mode & 0o777
            except OSError:
                umask = os.umask(0)
                os.umask(umask)
                mode = 0o666 & ~umask
            os.chmod(tmp_path, mode)
            json.dump(job_list, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def upgrade_job_list(old):
    """A job list of version 1 (a template and jobs of datasets) in the
    current format: the template becomes its tab's workflow, each job gets
    its parameters."""
    job_list = new_job_list()
    template = old.get("template")
    if template:
        job_list["workflows"][workflow_of(template)] = {
            "params": template, "source": old.get("template_source", ""),
            "updated": old.get("saved", "")}
    execution = old.get("execution") or {}
    slurm = dict(SLURM_DEFAULTS, **(old.get("slurm") or {}))
    statuses = {"pending": DRAFT, "submitted": PENDING}
    for item in old.get("jobs", []):
        if not template:
            break
        params, problems = apply_dataset(template, item["data"],
                                         item.get("key", ""),
                                         item.get("center"),
                                         item.get("crop_left"))
        if item.get("inputs"):
            params["inputs"] = item["inputs"]
        local = item.get("mode") != "slurm"
        job = make_job(item["id"], params, name=item.get("name", ""),
                       problems=problems)
        status = statuses.get(item.get("status"), item.get("status", DRAFT))
        job.update({k: item.get(k, job[k]) for k in (
            "message", "run_folder", "script", "pid", "host", "slurm_id",
            "started", "ended")}, status=status)
        if item.get("run_folder"):
            job["resources"] = {"target": LOCAL,
                                "python": execution.get("python", "")} \
                if local else slurm
        job_list["jobs"].append(job)
    job_list["next_id"] = old.get("next_id", len(job_list["jobs"]) + 1)
    return job_list


def load_job_list(path):
    with open(path, "r") as file:
        job_list = json.load(file)
    if isinstance(job_list, dict) and job_list.get("version") == 1 and \
            "jobs" in job_list:
        job_list = upgrade_job_list(job_list)
    if not isinstance(job_list, dict) or "jobs" not in job_list or \
            job_list.get("version") != JOB_LIST_VERSION:
        raise ValueError(f"Not a job list (version {JOB_LIST_VERSION}): "
                         f"{path}")
    base = new_job_list()
    base.update(job_list)
    base["workflows"] = dict(new_job_list()["workflows"],
                             **(job_list.get("workflows") or {}))
    # Workflows hold the processing parameters only (older lists: their
    # inputs and output location are dropped)
    for entry in base["workflows"].values():
        if entry and "params" in entry:
            entry["params"] = workflow_params(entry["params"])
    return base


def resources_text(resources):
    """Description of the resources of a run."""
    if not resources:
        return "-"
    if resources["target"] == LOCAL:
        return f"This computer, Python {resources.get('python', '')}"
    return (f"Slurm on {resources['host']} ({resources['user']}): "
            f"{resources['cpus']} cores, {resources['memory_gb']} GB, "
            + ("GPU" if resources.get("gpu") else "CPU") +
            f", time limit {int(resources['hours']):02d}:"
            f"{int(resources['minutes']):02d}:00, Python "
            f"{resources.get('python', '')}")


# ---------------------------------------------------------------------------
# Jobs: a workflow applied to a dataset
# ---------------------------------------------------------------------------

def workflow_params(params):
    """The processing parameters of a workflow: the parameters without the
    inputs (datasets) and output location, given for each job (Add job,
    Batch add) and by the Settings."""
    params = copy.deepcopy(params)
    params.pop("inputs", None)
    params.pop("datasets", None)
    output = params.get("output") or {}
    params["output"] = {k: v for k, v in output.items()
                        if k not in ("base_folder", "run_folder")}
    return params


def template_inputs(template):
    """The inputs of a workflow's parameters, completed with empty ones
    (workflows have none)."""
    inputs = copy.deepcopy(template.get("inputs") or {})
    for kind in ("data", "metadata", "flat", "dark"):
        empty = {"path": "", "start": 0, "stop": -1,
                 "angle_key" if kind == "metadata" else "key": ""}
        inputs[kind] = dict(empty, **(inputs.get(kind) or {}))
    return inputs


def reference_entry(path, kind):
    """Input entry of a flat (dark) field given by a path: the file a scan
    metadata file links to (entry/data/flat, entry/data/dark), a folder of
    tif files, or an HDF file and its most likely key."""
    path = os.path.abspath(path)
    entry = {"path": path, "key": "", "start": 0, "stop": -1}
    if os.path.isdir(path) or not path.lower().endswith(util.HDF_EXT):
        return entry
    linked = rutil.find_linked_references(path)
    if kind in linked:
        entry["path"], entry["key"] = linked[kind]
        return entry
    try:
        keys = [k for k, _ in util.hdf_array_keys(path, 2, 3)]
    except OSError:
        keys = []
    names = util.FLAT_KEY_NAMES if kind == "flat" else util.DARK_KEY_NAMES
    entry["key"] = util.guess_key(keys, names) or \
        util.guess_data_key(keys) or ""
    return entry


def guess_volume_key(path, preferred=""):
    """HDF key of a 3D dataset of a file: the preferred one if the file has
    it, else the most likely one ('' for a folder)."""
    if not os.path.isfile(path):
        return ""
    keys = [k for k, _ in util.hdf_array_keys(path, 3, 3)]
    if preferred in keys:
        return preferred
    return util.guess_data_key(keys) or (keys[0] if keys else "")


def job_name_of(path, workflow):
    if workflow == "data_reduction":
        return core.reduction_names([path])[0]
    return core.output_name_of(path)


def dataset_of(params):
    """Dataset of a job's parameters (the first one for a data reduction of
    several datasets)."""
    if workflow_of(params) == "data_reduction":
        datasets = params.get("datasets") or [{}]
        return datasets[0].get("path", "")
    if workflow_of(params) == CUSTOM:
        return params.get("script", "")
    return params.get("inputs", {}).get("data", {}).get("path", "")


def short_path(path, parts=2):
    """The last parts of a path (…/scan_00001/proj_00000.hdf)."""
    items = [p for p in os.path.normpath(path).split(os.sep) if p] \
        if path else []
    if len(items) <= parts:
        return path
    return "\u2026/" + "/".join(items[-parts:])


def custom_arguments(params):
    """Command-line arguments of a custom script job: its {flag: value}
    (flags starting with '-'; others are positional; booleans: the flag
    alone if true)."""
    args = []
    for flag, value in (params.get("arguments") or {}).items():
        if isinstance(value, bool):
            if value and flag.startswith("-"):
                args.append(flag)
            continue
        text = "" if value is None else str(value)
        if not text.strip():
            continue
        if flag.startswith("-"):
            args += [flag, text]
        else:
            args.append(text)
    return args


def dataset_text(params):
    if workflow_of(params) == CUSTOM:
        return " ".join([os.path.basename(params.get("script", ""))] +
                        [shlex.quote(a) for a in custom_arguments(params)])
    path = dataset_of(params)
    count = len(params.get("datasets") or []) \
        if workflow_of(params) == "data_reduction" else 1
    return path + (f" (+{count - 1} more)" if count > 1 else "")


def folder_of(path):
    """Folder holding a dataset (an HDF file or a folder of tif files) and
    its references."""
    return os.path.dirname(os.path.normpath(path))


def dataset_names(path):
    """Names identifying a dataset: its file name (without extension) and
    the name of its folder."""
    path = os.path.normpath(path)
    return (os.path.splitext(os.path.basename(path))[0],
            os.path.basename(os.path.dirname(path)))


def counterpart(ref, template_data, data):
    """Path of a dataset's reference matching a reference of the template's
    dataset: the names of the template's dataset in the reference's path
    replaced by the dataset's (e.g. scan_00001_refs/flat.hdf ->
    scan_00002_refs/flat.hdf). The same path if the reference doesn't
    depend on the dataset (shared)."""
    path = os.path.normpath(ref)
    for old, new in zip(dataset_names(template_data), dataset_names(data)):
        if old and old != new:
            path = path.replace(old, new)
    return path


def scan_counterpart(ref, template_data, data):
    """A reference of another scan found with search patterns (e.g.
    scan_00073/flat_det3_20261207_165500.h5 ->
    scan_00074/flat_det3_<its time stamp>.h5), or None."""
    try:
        old, digits = scan_number_of(template_data)
        new, _ = scan_number_of(data)
    except ValueError:
        return None
    if old == new or digits not in ref:
        return None
    return find_scan_path(ref, new, digits)


def find_metadata(data):
    """Metadata HDF file next to a dataset, linking to it (external link of
    entry/data/data), or ''."""
    folder = folder_of(data)
    try:
        names = sorted(os.listdir(folder), key=util.natural_key)
    except OSError:
        return ""
    for name in names:
        path = os.path.join(folder, name)
        if path == data or not name.lower().endswith(util.HDF_EXT):
            continue
        try:
            linked, _ = rutil.find_linked_data(path)
        except Exception:
            continue
        if linked and os.path.normpath(linked) == os.path.normpath(data):
            return path
    return ""


def resolve_inputs(template, data, key=""):
    """Inputs of a job: the template's inputs with this dataset as data.
    Per-scan references (named after the template's dataset) are replaced
    by this dataset's; shared ones are kept.
    Returns (inputs, missing references)."""
    inputs = template_inputs(template)
    template_data = inputs["data"]["path"]
    inputs["data"]["path"] = data
    inputs["data"]["key"] = key or guess_volume_key(
        data, inputs["data"].get("key", ""))
    missing = []
    for kind in ("metadata", "flat", "dark"):
        entry = inputs.get(kind)
        ref = (entry or {}).get("path", "")
        if not ref:
            continue
        found = counterpart(ref, template_data, data)
        if found == os.path.normpath(ref):
            continue
        if not os.path.exists(found):
            found = scan_counterpart(ref, template_data, data)
        if not found:
            found = find_metadata(data) if kind == "metadata" else \
                util.find_reference_path(data, kind)
        if found:
            entry["path"] = found
        else:
            entry["path"] = ""
            missing.append(kind)
    return inputs, missing


# HDF paths in the scans' metadata files: those of the read rule
def scan_key(kind):
    """HDF path of 'data', 'angles', 'flat' or 'dark' in a scan's
    metadata file (the read rule)."""
    return util.read_rule()[kind]


def hdf_keys_present(path, keys):
    """The keys (of 'keys') that an HDF file has."""
    try:
        with util.open_hdf(path) as file:
            return [k for k in keys if k and k in file]
    except (OSError, ValueError):
        return []


def is_scan_metadata(path):
    """True for the metadata file of a tomography scan: an HDF/nxs file
    linking to its data in another file."""
    if not path or not path.lower().endswith(util.HDF_EXT):
        return False
    linked, _key = rutil.find_linked_data(path)
    return bool(linked) and os.path.abspath(linked) != os.path.abspath(path)


def scan_inputs(template, metadata, dark_flat=None):
    """Inputs of a job from a scan's metadata file (data, angles, flat and
    dark through the read rule), or the dark-flat scan's flat and dark.
    Returns (inputs, problems)."""
    inputs = template_inputs(template)
    problems = []
    meta = dict(inputs.get("metadata") or {"start": 0, "stop": -1})
    old_angle = meta.get("angle_key", "")
    angle = (hdf_keys_present(metadata, [scan_key("angles"), old_angle])
             or [""])[0]
    if not angle:
        problems.append("no rotation angles")
    meta.update(path=metadata, angle_key=angle)
    inputs["metadata"] = meta
    data = dict(inputs.get("data") or {"start": 0, "stop": -1})
    # The image key of this scan only (set below)
    data.pop("image_key", None)
    linked, key = rutil.find_linked_data(metadata)
    if linked:
        data.update(path=linked, key=key)
        if not os.path.isfile(linked):
            problems.append("data not found")
    else:
        data.update(path=metadata, key=data.get("key") or scan_key("data"))
        problems.append("no data link in the metadata")
    inputs["data"] = data
    image_key = None if dark_flat else \
        rutil.find_image_key(metadata, data["path"])
    if image_key:
        # Image key layout: the flat and dark images of the data (not the
        # template's references)
        for kind in ("flat", "dark"):
            inputs[kind] = dict(inputs.get(kind) or {"start": 0, "stop": -1},
                                path="", key="", start=0, stop=-1)
        set_image_key(inputs, metadata, data["path"])
    elif not dark_flat:
        # The flat and dark fields linked by the scan's metadata, else the
        # template's (per scan or shared)
        linked_refs = rutil.find_linked_references(metadata)
        resolved, missing = resolve_inputs(template, data["path"],
                                           data.get("key", ""))
        for kind in ("flat", "dark"):
            if kind in linked_refs:
                ref_path, ref_key = linked_refs[kind]
                inputs[kind] = dict(inputs.get(kind) or
                                    {"start": 0, "stop": -1},
                                    path=ref_path, key=ref_key)
            else:
                if kind in resolved:
                    inputs[kind] = resolved[kind]
                if kind in missing:
                    problems.append(f"no {kind}")
    else:
        # The files its metadata links to, else datasets of the file
        linked_refs = rutil.find_linked_references(dark_flat)
        for kind, default in (("flat", scan_key("flat")),
                              ("dark", scan_key("dark"))):
            entry = dict(inputs.get(kind) or {"start": 0, "stop": -1})
            if kind in linked_refs:
                ref_path, ref_key = linked_refs[kind]
                entry.update(path=ref_path, key=ref_key)
                inputs[kind] = entry
                continue
            # Its own flat (dark) dataset only: never the same key for both
            key = (hdf_keys_present(dark_flat, [default]) or [""])[0]
            if not key:
                problems.append(f"no {kind} in the dark-flat scan")
            entry.update(path=dark_flat, key=key or default)
            inputs[kind] = entry
    return inputs, problems


def set_image_key(inputs, *paths):
    """The read rule's image key (Image key layout) of the data or the
    metadata into the inputs, with the index ranges it gives: the
    projections, and the flat and dark fields (the data file and key) if
    not given. True if found."""
    found = rutil.find_image_key(*paths)
    data = inputs["data"]
    if not found:
        data.pop("image_key", None)
        return False
    data["image_key"] = {"path": found[0], "key": found[1]}
    try:
        ranges = rutil.image_key_ranges(found)
    except Exception:
        return True
    if "data" in ranges:
        data["start"], data["stop"] = ranges["data"]
        # Angles: the same range as the projections (one per image)
        meta = inputs.get("metadata") or {}
        if meta.get("path") and meta.get("angle_key"):
            meta["start"], meta["stop"] = rutil.angle_range(
                ranges, rutil.dataset_length(data["path"],
                                             data.get("key", "")),
                rutil.dataset_length(meta["path"], meta["angle_key"]))
    for kind in ("flat", "dark"):
        entry = inputs.get(kind) or {}
        if kind in ranges and not entry.get("path"):
            start, stop = ranges[kind]
            inputs[kind] = dict(entry, path=data["path"],
                                key=data.get("key", ""), start=start,
                                stop=stop)
    return True


def links_dark_flat(metadata):
    """True if a scan's metadata links to (or holds) both its flat and
    dark fields, or marks them in its data by an image key (read rule)."""
    if rutil.find_image_key(metadata):
        return True
    refs = rutil.find_linked_references(metadata)
    return "flat" in refs and "dark" in refs


def has_dark_flat(path):
    """True if a dark-flat scan's metadata file gives both a flat and a
    dark field (links, or the datasets entry/data/flat and dark)."""
    if not path or not os.path.isfile(path):
        return False
    return links_dark_flat(path) or len(hdf_keys_present(
        path, [scan_key("flat"), scan_key("dark")])) == 2


def being_written(path):
    """True if a reconstruction (HDF file, or folder of tif files) is still
    being written by a running script (rutil.hdf_being_written: the record
    of its run says running, and it changed recently), or an HDF file is
    flagged as open for write: not usable as a complete dataset."""
    path = os.path.abspath(path)
    if rutil.hdf_being_written(path):
        return True
    return os.path.isfile(path) and path.lower().endswith(util.HDF_EXT) \
        and rutil.hdf_left_open(path)


def find_full_reconstruction(base, number, skipped=None):
    """The latest full reconstruction of a scan, input of a data
    reduction: <base>/<scan folder>/full_reconstruction_###/
    full_reconstruction.hdf (the highest ### not being written; its
    folder of rec_#####.tif files if it has no HDF file), the scan folder being
    named by the scan number (e.g. scan_00075). None if not found.
    skipped: a list, appended with the run folders of the later runs
    still being written."""
    try:
        names = os.listdir(base)
    except OSError:
        return None
    scans = []
    for name in names:
        match = SCAN_PATTERN.search(name)
        if match and int(match.group(2)) == int(number) and \
                os.path.isdir(os.path.join(base, name)):
            scans.append(name)
    runs = re.compile(rf"^{re.escape(core.FULL_PREFIX)}(\d+)$")
    found = []
    for scan in scans:
        folder = os.path.join(base, scan)
        for name in os.listdir(folder):
            match = runs.match(name)
            if not match:
                continue
            run = os.path.join(folder, name)
            hdf = os.path.join(run, core.FULL_HDF_NAME)
            if os.path.isfile(hdf):
                found.append((int(match.group(1)), hdf))
            elif util.find_files(run, util.TIF_EXT):
                found.append((int(match.group(1)), run))
    for _number, path in sorted(found, reverse=True):
        if not being_written(path):
            return path
        if skipped is not None:
            skipped.append(path if os.path.isdir(path)
                           else os.path.dirname(path))
    return None


def pair_dark_flat(tomo, dark_flat):
    """The dark-flat scan of each tomography scan: one for all, one each
    (in order) or none (the workflow's)."""
    if not dark_flat:
        return [None] * len(tomo)
    if len(dark_flat) == 1:
        return list(dark_flat) * len(tomo)
    if len(dark_flat) == len(tomo):
        return list(dark_flat)
    raise ValueError(f"{len(dark_flat)} dark-flat scans for {len(tomo)} "
                     f"tomography scans: give one dark-flat scan for all, "
                     f"or one per tomography scan (in the same order).")


def scan_templates(params):
    """(tomography, dark-flat) paths of a workflow's scans, the patterns of
    the other scans: the metadata file (scan_#####/scan_#####.nxs) if any,
    else the dataset. Dark-flat scans are found by their metadata files,
    named as the tomography scans' (none without a metadata file)."""
    if workflow_of(params) == "data_reduction":
        return dataset_of(params), ""
    inputs = params.get("inputs", {})
    metadata = (inputs.get("metadata") or {}).get("path", "")
    return metadata or dataset_of(params), metadata


def apply_dataset(template, path, key="", center=None, crop_left=None,
                  dark_flat=None, metadata=None, flat=None, dark=None):
    """Parameters of a job: the workflow's parameters applied to a dataset,
    with its references, center and crop left. Returns (params, problems)."""
    path = os.path.abspath(path)
    if os.path.isfile(path) and path.lower().endswith(util.TIF_EXT):
        path = os.path.dirname(path)
    params = copy.deepcopy(template)
    workflow = workflow_of(params)
    params["workflow"] = workflow
    params["output"] = dict(params["output"], run_folder="")
    problems = []
    if not os.path.exists(path):
        problems.append("data not found")
    if workflow == "data_reduction":
        preferred = (template.get("datasets") or [{}])[0].get("key", "")
        params["datasets"] = [{"path": path,
                               "key": key or guess_volume_key(path,
                                                              preferred),
                               "name": core.reduction_names([path])[0]}]
        return params, problems
    if is_scan_metadata(path):
        params["inputs"], issues = scan_inputs(template, path, dark_flat)
        problems = [p for p in problems if p != "data not found"] + issues
    else:
        params["inputs"], missing = resolve_inputs(template, path, key)
        problems += [f"no {kind}" for kind in missing]
        # The data file's own angles (read rule) when none is given
        if not metadata and rutil.has_rule_angles(path):
            metadata = path
        if metadata:
            names = list(util.list_metadata_arrays(metadata).keys()) \
                if os.path.isfile(metadata) else []
            params["inputs"]["metadata"].update(
                path=os.path.abspath(metadata),
                angle_key=rutil.guess_angle_key(names))
        if dark_flat:
            flat = flat or dark_flat
            dark = dark or dark_flat
        # Flat and dark fields in (or linked by) the data file (read rule),
        # unless given
        for kind, (ref_path, ref_key) in \
                rutil.find_linked_references(path).items():
            if not (flat if kind == "flat" else dark):
                params["inputs"][kind] = dict(params["inputs"][kind],
                                              path=ref_path, key=ref_key)
        for kind in ("flat", "dark"):
            if not params["inputs"][kind]["path"]:
                found = util.find_reference_path(path, kind)
                if found:
                    params["inputs"][kind] = reference_entry(found, kind)
    inputs = params["inputs"]
    for kind, given in (("flat", flat), ("dark", dark)):
        if given:
            inputs[kind] = reference_entry(given, kind)
    if not is_scan_metadata(path):
        set_image_key(inputs, inputs["data"]["path"],
                      inputs["metadata"].get("path", ""))
    if inputs["data"].get("image_key"):
        # Flat and dark frames of the data, unless given
        problems = [p for p in problems if p not in ("no flat", "no dark")]
        return finish_job(params, problems, center, crop_left)
    for kind in ("flat", "dark"):
        problems = [p for p in problems if not (
            p.startswith(f"no {kind}") and inputs[kind]["path"])]
        if not inputs[kind]["path"] and f"no {kind}" not in problems:
            problems.append(f"no {kind}")
    return finish_job(params, problems, center, crop_left)


def finish_job(params, problems, center, crop_left):
    if center is not None and "center" in params:
        params["center"]["value"] = float(center)
    if crop_left is not None and "cropping" in params:
        params["cropping"]["left"] = int(crop_left)
    return params, problems


def make_job(job_id, params, workflow_name="", name="", problems=()):
    """A job: a dataset with a snapshot of a workflow's parameters."""
    params = copy.deepcopy(params)
    params["workflow"] = workflow_of(params)
    params["output"] = dict(params["output"], run_folder="")
    return {"id": job_id,
            "name": name or job_name_of(dataset_of(params),
                                        params["workflow"]),
            "workflow_name": workflow_name or
            workflow_title(params["workflow"]),
            "params": params,
            "problems": list(problems), "status": DRAFT, "message": "",
            "run_folder": "", "script": "", "pid": None, "host": "",
            "slurm_id": "", "target": "", "resources": None,
            "started": "", "ended": "", "progress": 0.0}


def clear_run(job):
    """A job back to draft (its run folder is kept on disk)."""
    job.update(status=DRAFT, message="", run_folder="", script="", pid=None,
               host="", slurm_id="", target="", resources=None, started="",
               ended="", progress=0.0)


def check_job(job):
    """Problems preventing a job from running."""
    problems = list(job.get("problems") or [])
    path = dataset_of(job["params"])
    if not path or not os.path.exists(path):
        problems.append(f"no such dataset: {path}")
    if not job["params"].get("output", {}).get("base_folder"):
        problems.append("no output base folder")
    return sorted(set(problems))


CUSTOM_LAUNCHER_CODE = '''#!/usr/bin/env python
# Runs {name} (a copy of {original}) with the arguments of
# parameters.json; the status of the run is recorded there.
# (Comments, not a docstring: no escapes such as \\U in Windows paths)

import json
import os
import runpy
import signal
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "parameters.json")


def save(status):
    record["status"] = status
    record["ended" if status != "running" else "started"] = \
        datetime.now().isoformat(timespec="seconds")
    with open(RECORD, "w") as file:
        json.dump(record, file, indent=2)


def stop(_signum, _frame):
    raise KeyboardInterrupt


with open(RECORD) as file:
    record = json.load(file)
script = os.path.join(HERE, {name!r})
sys.argv = [script] + record["command_arguments"]
# The modules next to the original script can be imported
sys.path.insert(0, {folder!r})
signal.signal(signal.SIGTERM, stop)
if hasattr(signal, "SIGBREAK"):
    # Windows: the stop request is a CTRL_BREAK_EVENT
    signal.signal(signal.SIGBREAK, stop)
save("running")
print("$ python " + " ".join([{name!r}] + record["command_arguments"]),
      flush=True)
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as error:
    code = error.code
    if code in (0, None):
        save("completed")
    else:
        save(f"failed: exit code {{code}}")
    raise
except KeyboardInterrupt:
    save("cancelled")
    print("Ended (cancelled)", flush=True)
    sys.exit(1)
except BaseException as error:
    save(f"failed: {{type(error).__name__}}: {{error}}")
    raise
else:
    save("completed")
'''


def prepare_custom_run(params):
    """Run folder of a custom script job:
    <output base>/custom_scripts/<script name>_###, with a copy of the
    script, parameters.json (the arguments) and the launcher. Returns (run
    folder, launcher path)."""
    script = os.path.abspath(params["script"])
    if not os.path.isfile(script):
        raise ValueError(f"No such script: {script}")
    name = os.path.basename(script)
    stem = os.path.splitext(name)[0]
    base = params["output"]["base_folder"]
    os.makedirs(base, exist_ok=True)
    run_folder = core.new_run_folder(base, CUSTOM_FOLDER, f"{stem}_")
    params["output"]["run_folder"] = run_folder
    shutil.copy2(script, os.path.join(run_folder, name))
    record = dict(params, command_arguments=custom_arguments(params),
                  status="")
    with open(os.path.join(run_folder, core.RECON_PARAMS_JSON), "w") as file:
        json.dump(record, file, indent=2)
    launcher = os.path.join(run_folder, CUSTOM_LAUNCHER)
    with open(launcher, "w") as file:
        file.write(CUSTOM_LAUNCHER_CODE.format(
            name=name, original=script, folder=os.path.dirname(script)))
    return run_folder, launcher


def prepare_run(params):
    """Run folder (as the tabs create them) with the script and its
    parameters. Returns (run folder, script path)."""
    workflow = workflow_of(params)
    if workflow == CUSTOM:
        return prepare_custom_run(params)
    _title, script_name, prefix = WORKFLOWS[workflow]
    base = params["output"]["base_folder"]
    os.makedirs(base, exist_ok=True)
    if workflow == "data_reduction":
        run_folder = core.new_run_folder(base, "", prefix)
    else:
        run_folder = core.new_run_folder(
            base, core.output_name_of(params["inputs"]["data"]["path"]),
            prefix)
    params["output"]["run_folder"] = run_folder
    script = os.path.join(run_folder, script_name)
    rutil.save_script(script, params, core.RECON_PARAMS_JSON)
    return run_folder, script


def run_record(run_folder):
    """The record (parameters.json) of a run, or None."""
    try:
        with open(os.path.join(run_folder, core.RECON_PARAMS_JSON)) as file:
            return json.load(file)
    except (OSError, ValueError, TypeError):
        return None


def record_status(run_folder):
    """Status written by the script of a run: (status, message), status
    None if the script didn't start (or wrote no status)."""
    record = run_record(run_folder) if run_folder else None
    status = (record or {}).get("status")
    if not status:
        return None, ""
    if status.startswith("failed"):
        return FAILED, status.partition(":")[2].strip()
    if status in (COMPLETED, CANCELLED, RUNNING):
        return status, ""
    return None, ""


def last_error(run_folder):
    """Last line of a run's log that reports an error, or ''."""
    text = read_log_tail(os.path.join(run_folder or "", rutil.RUN_LOG),
                         20000)
    for line in reversed(text.splitlines()):
        line = line.strip()
        if re.match(r"^\w*(Error|Exception)\b", line) or \
                line.startswith(("srun: error", "slurmstepd: error")):
            return line
    return ""


def gpu_crash_message(run_folder, returncode):
    """One-line GPU message of a run that crashed (e.g. in the NVIDIA
    driver) while using the GPU, or ''."""
    try:
        with open(os.path.join(run_folder or "", core.RECON_PARAMS_JSON),
                  "r", encoding="utf-8") as file:
            params = json.load(file)
    except (OSError, ValueError):
        return ""
    message = core.gpu_failure("", returncode, params)
    return " ".join(line.strip() for line in message.splitlines()) \
        if message else ""


def finished_status(run_folder, returncode=None):
    """Final status of a run whose process ended."""
    status, message = record_status(run_folder)
    if status in FINAL:
        return status, message or (last_error(run_folder)
                                   if status == FAILED else "")
    if returncode == 0:
        return COMPLETED, ""
    crash = gpu_crash_message(run_folder, returncode)
    if crash:
        return FAILED, crash
    if status == RUNNING:
        return FAILED, "interrupted (the process was killed)"
    error = last_error(run_folder)
    if returncode is not None:
        return FAILED, error or f"exit code {returncode}; see run.log"
    return FAILED, error or "ended without a result; see run.log"


def cleanup_run(run_folder, params):
    """Temporary folders left by a killed run (vertical reconstruction,
    data reduction). Returns the folders deleted."""
    if not run_folder or not os.path.isdir(run_folder):
        return []
    workflow = workflow_of(params or {})
    if workflow == "data_reduction":
        names = [d.get("name") for d in params.get("datasets", [])]
        return core.cleanup_reduction(run_folder, names,
                                      params["output"].get("format", "tif"))
    folder = os.path.join(run_folder, core.VERTICAL_TMP_FOLDER)
    if workflow == "vertical_slices" and os.path.isdir(folder) and \
            core.remove_tmp_folder(folder):
        return [folder]
    return []


# ---------------------------------------------------------------------------
# Scan lists
# ---------------------------------------------------------------------------

SCAN_PATTERN = re.compile(r"(?i)(scan[_-]?)(\d+)(?!\d)")


def parse_scan_numbers(text):
    """Scan numbers of a text: numbers and ranges (start-stop, included;
    start-stop:step) separated by commas or spaces, e.g. '250-260, 265'.
    In order, without repeats."""
    numbers = []
    for part in re.split(r"[,\s]+", text.strip()):
        if not part:
            continue
        match = re.fullmatch(r"(\d+)(?:-(\d+)(?::(\d+))?)?", part)
        if not match:
            raise ValueError(f"'{part}' is not a scan number or a range "
                             f"(e.g. 250-260, 265, 270-280:2)!")
        start = int(match.group(1))
        stop = int(match.group(2)) if match.group(2) else start
        step = int(match.group(3)) if match.group(3) else 1
        if stop < start or step < 1:
            raise ValueError(f"'{part}': the range must go up, with a "
                             f"positive step!")
        for number in range(start, stop + 1, step):
            if number not in numbers:
                numbers.append(number)
    if not numbers:
        raise ValueError("Please give scan numbers (e.g. 250-260, 265)!")
    return numbers


def scan_number_of(path):
    """(scan number, its digits) of a dataset path: the last 'scan_#####'
    of the path, else the last number of the name of the dataset's
    folder."""
    matches = list(SCAN_PATTERN.finditer(path))
    if matches:
        digits = matches[-1].group(2)
        return int(digits), digits
    numbers = re.findall(r"\d+", os.path.basename(folder_of(path)))
    if numbers:
        return int(numbers[-1]), numbers[-1]
    raise ValueError(f"No scan number in {path}: add the datasets as files "
                     f"or folders.")


def scan_path(path, number):
    """The path of another scan: the scan number of a dataset's path
    replaced (with the same number of digits) everywhere it names the scan
    (e.g. scan_00250/scan_00250.nxs -> scan_00251/scan_00251.nxs)."""
    _old, digits = scan_number_of(path)
    new = f"{number:0{len(digits)}d}"
    if SCAN_PATTERN.search(path):
        return SCAN_PATTERN.sub(
            lambda m: m.group(1) + (new if m.group(2) == digits
                                    else m.group(2)), path)
    # No 'scan_' prefix: the number in the folder and file names (the
    # separators of the path kept, e.g. '/' on Windows)
    parts = re.split(r"([\\/]+)", path)
    swap = re.compile(rf"(?<!\d){digits}(?!\d)")
    names = [i for i, part in enumerate(parts) if part and
             not re.fullmatch(r"[\\/]+", part)]
    for i in names[-2:]:
        parts[i] = swap.sub(new, parts[i])
    return "".join(parts)


def name_pattern(name, digits, new):
    """Glob pattern of a file or folder name of another scan: the scan
    number replaced, the other numbers (time stamps, detector numbers...)
    free, e.g. proj_det3_20261207_165500.h5 -> proj_det*_*_*.h5; None if
    the name has no number."""
    parts = re.split(r"(\d+)", name)
    if len(parts) == 1:
        return None
    out = []
    for num, part in enumerate(parts):
        if num % 2 == 0:
            out.append(glob.escape(part))
        else:
            out.append(new if part == digits else "*")
    return "".join(out)


def find_scan_path(path, number, digits=None):
    """The dataset (or reference) of another scan: the path with the scan
    number (digits: of the path by default) replaced if it exists, else
    found folder by folder with search patterns (see name_pattern; the last
    match in natural order if several). None if not found."""
    if digits is None:
        exact = scan_path(path, number)
        _old, digits = scan_number_of(path)
    else:
        exact = re.sub(rf"(?<!\d){digits}(?!\d)",
                       f"{number:0{len(digits)}d}", path)
    if os.path.exists(exact):
        return exact
    new = f"{number:0{len(digits)}d}"
    items = os.path.normpath(os.path.abspath(path)).split(os.sep)
    found = os.sep if items[0] == "" else items[0] + os.sep
    for item in items[1:]:
        if not item:
            continue
        swapped = re.sub(rf"(?<!\d){digits}(?!\d)", new, item)
        candidate = os.path.join(found, swapped)
        if os.path.exists(candidate):
            found = candidate
            continue
        pattern = name_pattern(item, digits, new)
        matches = sorted(glob.glob(os.path.join(glob.escape(found),
                                                pattern)),
                         key=util.natural_key) if pattern else []
        if not matches:
            return None
        found = matches[-1]
    return found


def scan_paths(path, numbers):
    """[(scan number, path, exists)] of the scans of a dataset path (the
    path expected if not found)."""
    rows = []
    for number in numbers:
        other = find_scan_path(path, number)
        rows.append((number, other or scan_path(path, number),
                     other is not None))
    return rows


def dark_flat_scan_of(scan, flat):
    """Metadata file of the dark-flat scan of a flat field: the scan's
    metadata file with the scan number of the flat field's path (e.g.
    .../metadata/scan_00074/scan_00074.nxs and
    .../assets/.../scan_00073/flat_*.h5 -> .../metadata/scan_00073/
    scan_00073.nxs), if it exists and gives a flat field; else ''."""
    if not scan or not flat:
        return ""
    try:
        number, _digits = scan_number_of(flat)
        found = find_scan_path(scan, number)
    except ValueError:
        return ""
    if not found or not found.lower().endswith(util.HDF_EXT):
        return ""
    if "flat" in rutil.find_linked_references(found) or \
            hdf_keys_present(found, [scan_key("flat")]):
        return found
    return ""


def read_scan_list(path):
    """Datasets of a scan list (CSV of Center finding, or a text file, one
    dataset per line: path[, dark-flat][, crop left][, center]).
    Returns [{"path", "dark_flat", "center", "crop_left"}]."""
    rows = []
    with open(path, newline="") as file:
        for num, values in enumerate(csv.reader(file)):
            values = [v.strip() for v in values]
            if not values or not values[0] or values[0].startswith("#"):
                continue
            try:
                if len(values) == 1:
                    row = {"path": values[0], "center": None,
                           "crop_left": None}
                elif len(values) == 2:
                    row = {"path": values[0], "center": float(values[1]),
                           "crop_left": None}
                elif len(values) == 3:
                    row = {"path": values[0],
                           "crop_left": int(float(values[1])),
                           "center": float(values[2])}
                else:
                    row = {"path": values[0],
                           "dark_flat": values[1] or None,
                           "crop_left": int(float(values[2])),
                           "center": float(values[3])}
            except ValueError:
                if num == 0:
                    continue
                raise ValueError(f"Line {num + 1} of {path}: expected "
                                 f"'path', 'path, center', 'path, crop "
                                 f"left, center' or 'path, dark-flat, crop "
                                 f"left, center'!")
            row.setdefault("dark_flat", None)
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Local runs
# ---------------------------------------------------------------------------

def start_local(python, script, log_path):
    """Run a script in its own process group, writing to its log file (not
    to a pipe), so it keeps running if the GUI ends."""
    if not os.path.isfile(python):
        raise ValueError(f"No such Python interpreter: {python}")
    options = {}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    with open(log_path, "a") as log:
        log.write(f"$ {python} -u {script}\n")
        log.flush()
        return subprocess.Popen(
            [python, "-u", script], cwd=os.path.dirname(script),
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            **options)


def pid_running(pid, script=None):
    """True if a process of this machine is running (not a zombie), and is
    the script's (if given)."""
    if not pid:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) would terminate the process on Windows
        return windows_pid_running(pid)
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    proc = f"/proc/{int(pid)}"
    if os.path.isdir(proc):
        try:
            with open(f"{proc}/stat") as file:
                if file.read().rsplit(")", 1)[-1].split()[0] == "Z":
                    return False
            if script:
                with open(f"{proc}/cmdline", "rb") as file:
                    return script.encode() in file.read()
        except OSError:
            return False
        return True
    # No /proc (macOS, BSD): an ended child not yet reaped (a zombie) still
    # answers os.kill(pid, 0), its state is given by ps
    try:
        result = subprocess.run(
            ["ps", "-o", "stat=", "-o", "command=", "-p", str(int(pid))],
            capture_output=True, text=True, timeout=10)
    except (OSError, ValueError, subprocess.SubprocessError):
        return True
    line = result.stdout.strip()
    if result.returncode != 0 or not line:
        return False
    state, _, command = line.partition(" ")
    if state.startswith("Z"):
        return False
    if script:
        return script in command
    return True


def windows_pid_running(pid):
    """True if a Windows process is running (its exit code: STILL_ACTIVE)."""
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL,
                                     wintypes.DWORD)
    kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE,
                                            ctypes.POINTER(wintypes.DWORD))
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    query_limited_information, still_active = 0x1000, 259
    try:
        handle = kernel32.OpenProcess(query_limited_information, False,
                                      int(pid))
    except (OverflowError, ValueError):
        return False
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def signal_local(pid, kill=False):
    """Stop request (SIGTERM: the script ends cleanly) or kill (SIGKILL) of
    a local run's process group."""
    try:
        if os.name == "nt":
            if kill:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                               capture_output=True)
            else:
                os.kill(int(pid), signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(int(pid), signal.SIGKILL if kill else signal.SIGTERM)
    except (OSError, ValueError):
        pass


def hostname():
    return socket.gethostname()


def read_log_tail(path, max_bytes=60000):
    """End of a log file (the last max_bytes)."""
    try:
        with open(path, "rb") as file:
            file.seek(0, os.SEEK_END)
            size = file.tell()
            file.seek(max(size - max_bytes, 0))
            text = file.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    if size > max_bytes:
        text = text.split("\n", 1)[-1]
    return text


# ---------------------------------------------------------------------------
# Slurm
# ---------------------------------------------------------------------------

def sbatch_script(job_name, run_folder, script, slurm):
    """Batch script of a job (slurm: its resources): the script's
    output goes to run.log in its run folder (on a file system shared with
    the compute nodes)."""
    hours, minutes = int(slurm["hours"]), int(slurm["minutes"])
    name = re.sub(r"[^\w.-]+", "_", job_name) or "job"
    # The paths are quoted in the script (folders with spaces)
    if '"' in run_folder or "\n" in run_folder or "\r" in run_folder:
        raise ValueError(f"Run folder not usable in a batch script (a "
                         f"double quote or a line break): {run_folder!r}")
    lines = ["#!/bin/bash",
             f"#SBATCH --job-name={name}",
             "#SBATCH --nodes=1",
             "#SBATCH --ntasks=1",
             f"#SBATCH --cpus-per-task={int(slurm['cpus'])}",
             f"#SBATCH --mem={int(slurm['memory_gb'])}G",
             f"#SBATCH --time={hours:02d}:{minutes:02d}:00",
             f'#SBATCH --output="{run_folder}/{rutil.RUN_LOG}"',
             f'#SBATCH --chdir="{run_folder}"']
    if slurm.get("partition"):
        lines.append(f"#SBATCH --partition={slurm['partition']}")
    if slurm.get("qos"):
        lines.append(f"#SBATCH --qos={slurm['qos']}")
    if slurm.get("gpu"):
        lines.append("#SBATCH --gres=gpu:1")
    # The Slurm Python as typed (e.g. ~/env/bin/python); the script quoted
    lines += ["", 'echo "Slurm job $SLURM_JOB_ID on $(hostname)"',
              f"{slurm['python']} -u {shlex.quote(script)}", ""]
    return "\n".join(lines)


def parse_submitted(output):
    """Job ID of sbatch's 'Submitted batch job <id>', or ''."""
    match = re.search(r"Submitted batch job (\d+)", output)
    return match.group(1) if match else ""


def parse_sacct(output):
    """{job id: (state, elapsed, node, exit code)} of
    'sacct -X -n -P --format=JobIDRaw,State,Elapsed,NodeList,ExitCode'."""
    states = {}
    for line in output.splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 2 and parts[0].isdigit():
            parts += [""] * (5 - len(parts))
            states[parts[0]] = tuple(parts[1:5])
    return states


def slurm_status(state):
    """Job status of a Slurm state (None: no change)."""
    state = state.upper()
    if state.startswith(("PENDING", "REQUEUED", "CONFIGURING")):
        return PENDING
    if state.startswith(("RUNNING", "COMPLETING", "SUSPENDED")):
        return RUNNING
    if state.startswith("COMPLETED"):
        return COMPLETED
    if state.startswith("CANCELLED"):
        return CANCELLED
    if state.startswith(("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
                         "BOOT_FAIL", "DEADLINE", "PREEMPTED")):
        return FAILED
    return None


# Jobs of all the users: 'squeue -h -o' with these fields (the job name
# last: it may hold any character)
SQUEUE_FORMAT = "%A|%u|%T|%M|%D|%C|%b|%S|%R|%j"
NODE_STATES = ("idle", "mixed", "allocated", "down")


def size_gb(text):
    """GB of a Slurm size (500G, 512000M, 1T; a number: MB)."""
    match = re.match(r"^([\d.]+)([KMGTP]?)$", str(text).strip().upper())
    if not match:
        return 0.0
    value = float(match.group(1))
    return value * {"K": 1.0 / 1024 ** 2, "M": 1.0 / 1024, "": 1.0 / 1024,
                    "G": 1.0, "T": 1024.0, "P": 1024.0 ** 2}[match.group(2)]


def tres_gpus(text):
    """GPUs of a TRES or GRES text (gres/gpu=4, gres/gpu:a100=2,
    gres:gpu:2, gpu:a100:2; N/A: 0)."""
    total = 0
    for match in re.finditer(r"gpu(?::[A-Za-z][\w.-]*)?[=:](\d+)",
                             str(text)):
        total = max(total, int(match.group(1)))
    return total


def parse_nodes(output):
    """Nodes of 'scontrol show node -o': [{"name", "partitions", "state",
    "cpus", "cpus_alloc", "mem_gb", "mem_alloc_gb", "gpus",
    "gpus_alloc"}]."""
    nodes = []
    for line in output.splitlines():
        values = dict(re.findall(r"(\w+)=(\S*)", line))
        if "NodeName" not in values:
            continue

        def number(key):
            try:
                return float(values.get(key, 0) or 0)
            except ValueError:
                return 0.0

        nodes.append({
            "name": values["NodeName"],
            "partitions": [p for p in values.get("Partitions", "").split(",")
                           if p],
            "state": values.get("State", "").upper(),
            "cpus": int(number("CPUTot")),
            "cpus_alloc": int(number("CPUAlloc")),
            "mem_gb": number("RealMemory") / 1024,
            "mem_alloc_gb": number("AllocMem") / 1024,
            "gpus": tres_gpus(values.get("CfgTRES", "") or
                              values.get("Gres", "")),
            "gpus_alloc": tres_gpus(values.get("AllocTRES", ""))})
    return nodes


def node_class(state):
    """idle, mixed, allocated or down (also drained, failing, not
    responding, powered down) of a node state (e.g. MIXED+DRAIN)."""
    if any(word in state for word in ("DOWN", "DRAIN", "FAIL",
                                      "NOT_RESPONDING", "POWER", "MAINT")):
        return "down"
    base = re.sub(r"[^A-Z]", "", state.split("+")[0])
    if base.startswith("IDLE"):
        return "idle"
    if base.startswith("MIX") or base.startswith("COMPLETING"):
        return "mixed"
    if base.startswith("ALLOC"):
        return "allocated"
    return "down"


def cluster_usage(nodes, gpu=True, partition=""):
    """Use of the nodes a job would run on: those of the partition, else
    the GPU nodes (gpu) or all of them. {"label", "nodes": {state: count},
    "cpus", "gpus", "mem_gb": (used, total)}, over the usable nodes."""
    if partition:
        chosen = [n for n in nodes if partition in n["partitions"]]
        label = f"Partition {partition}"
    elif gpu:
        chosen = [n for n in nodes if n["gpus"]]
        label = "GPU nodes"
    else:
        chosen = list(nodes)
        label = "Nodes"
    counts = dict.fromkeys(NODE_STATES, 0)
    usage = {"cpus": [0, 0], "gpus": [0, 0], "mem_gb": [0.0, 0.0]}
    for node in chosen:
        kind = node_class(node["state"])
        counts[kind] += 1
        if kind == "down":
            continue
        for key, used, total in (("cpus", "cpus_alloc", "cpus"),
                                 ("gpus", "gpus_alloc", "gpus"),
                                 ("mem_gb", "mem_alloc_gb", "mem_gb")):
            usage[key][0] += node[used]
            usage[key][1] += node[total]
    return dict({k: tuple(v) for k, v in usage.items()}, label=label,
                nodes=counts)


def parse_jobs(output):
    """Jobs of 'squeue -h -o SQUEUE_FORMAT': [{"id", "user", "state",
    "time", "nodes", "cpus", "gpus", "start", "reason", "name"}], running
    first."""
    jobs = []
    for line in output.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 10 or not parts[0]:
            continue
        try:
            nodes, cpus = int(parts[4]), int(parts[5])
        except ValueError:
            nodes, cpus = 1, 0
        jobs.append({"id": parts[0], "user": parts[1], "state": parts[2],
                     "time": parts[3], "nodes": nodes, "cpus": cpus,
                     "gpus": tres_gpus(parts[6]) * max(nodes, 1),
                     "start": parts[7], "reason": parts[8],
                     "name": "|".join(parts[9:])})
    return sorted(jobs, key=lambda j: (j["state"] != "RUNNING", j["user"],
                                       j["id"]))


def user_summary(jobs):
    """Per user: (user, running, pending, CPUs and GPUs of the running
    jobs), the largest users first."""
    users = {}
    for job in jobs:
        row = users.setdefault(job["user"], [0, 0, 0, 0])
        if job["state"] == "RUNNING":
            row[0] += 1
            row[2] += job["cpus"]
            row[3] += job["gpus"]
        elif job["state"] == "PENDING":
            row[1] += 1
    return sorted(((u,) + tuple(v) for u, v in users.items()),
                  key=lambda r: (-r[4], -r[3], -r[1], -r[2], r[0]))


def start_text(start, today=None):
    """Estimated start of a pending job (squeue %S): hh:mm today, else
    MM-DD hh:mm; '-' if unknown."""
    try:
        when = datetime.fromisoformat(start)
    except (TypeError, ValueError):
        return "-"
    today = today or datetime.now().date()
    return when.strftime("%H:%M" if when.date() == today else
                         "%m-%d %H:%M")


# ---------------------------------------------------------------------------
# Progress, parameters
# ---------------------------------------------------------------------------

# (pattern, weight) of the progress lines of the workflows' logs
PROGRESS_PATTERNS = (
    (re.compile(r"Done (\d+)/(\d+)"), 1.0),
    (re.compile(r"Dataset (\d+)/(\d+) done"), 1.0),
    (re.compile(r"\((\d+)/(\d+) binned rows\)"), 0.9),
    (re.compile(r"\((\d+)/(\d+)\)"), 1.0),
    (re.compile(r"center (\d+)/(\d+)"), 1.0),
)


def progress_from_log(text):
    """Progress (0-1) of a run from its log: its latest progress line."""
    for line in reversed(text.splitlines()):
        for pattern, weight in PROGRESS_PATTERNS:
            match = pattern.search(line)
            if match and int(match.group(2)) > 0:
                return weight * min(int(match.group(1)) /
                                    int(match.group(2)), 1.0)
    return 0.0


def elapsed_seconds(job):
    if not job.get("started"):
        return None
    try:
        start = datetime.fromisoformat(job["started"])
        end = datetime.fromisoformat(job["ended"]) if job.get("ended") \
            else datetime.now()
    except ValueError:
        return None
    return max((end - start).total_seconds(), 0.0)


def duration_text(seconds):
    if seconds is None:
        return "-"
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def flatten_params(params, prefix=()):
    """[(path, value)] of the leaves of nested parameters (lists, e.g. the
    ring removal steps, are leaves)."""
    rows = []
    for key, value in params.items():
        path = prefix + (key,)
        if isinstance(value, dict) and value:
            rows += flatten_params(value, path)
        else:
            rows.append((path, value))
    return rows


def param_text(value):
    if isinstance(value, (list, dict, bool)) or value is None:
        return json.dumps(value)
    return str(value)


def parse_param(text, old):
    """Value of an edited parameter, of the type of its old value."""
    text = text.strip()
    if isinstance(old, bool):
        if text.lower() not in ("true", "false"):
            raise ValueError("true or false expected")
        return text.lower() == "true"
    if isinstance(old, int):
        return int(float(text))
    if isinstance(old, float):
        return float(text)
    if isinstance(old, str):
        return text
    try:
        return json.loads(text)
    except ValueError:
        raise ValueError("a JSON value is expected (e.g. null, 3, "
                         "\"text\", [1, 2])")


def set_param(params, path, value):
    target = params
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


# ---------------------------------------------------------------------------
# Preview of the outputs
# ---------------------------------------------------------------------------

class RunPreview:
    """Images of a run's output, also while the script writes them:
    slices, sinograms, tuning results, vertical slices, slices at the
    centers of center finding, or the (first done) output of a data
    reduction."""

    def __init__(self, run_folder, params):
        self.run_folder = run_folder
        self.params = params
        self.workflow = workflow_of(params)
        self.format = params.get("output", {}).get("format", "hdf")
        self.stack = None
        self.labels = []
        self.names = None
        if self.workflow in ("few_slices", "parameter_tuning",
                             "full_reconstruction", "vertical_slices"):
            self.names = core.output_names(core.reconstruction_enabled(
                params), self.workflow)
            rows = util.run_progress(run_folder, self.format, self.names[0],
                                     tif_prefix=self.names[1])
            self.labels = [f"slice {row}" for row in rows]
            self.rows = rows
        elif self.workflow == "center_finding":
            # Slices numbered by center, written one by one
            self.names = core.output_names(True, self.workflow)
            rows = util.run_progress(run_folder, self.format, self.names[0],
                                     tif_prefix=self.names[1])
            centers = (run_record(run_folder) or {}).get("centers") or []
            self.labels = [f"center {centers[n]:g}" if n < len(centers)
                           else f"image {n}" for n in rows]
            self.rows = rows
        else:
            record = run_record(run_folder) or {}
            for result in record.get("results", []):
                if result.get("status") != "done":
                    continue
                path = result["output"]
                if os.path.isdir(path) or path.lower().endswith(".mhd"):
                    self.stack = util.TomoStack(path)
                else:
                    keys = [k for k, _ in util.hdf_array_keys(path, 3, 3)]
                    self.stack = util.TomoStack(path, keys[0])
                self.labels = [f"{result['name']}: slice {n}"
                               for n in range(len(self.stack))]
                break

    def __len__(self):
        return len(self.labels)

    def image(self, number):
        if self.stack is not None:
            return self.stack.image(number)
        return util.read_run_slice(self.run_folder, self.format, number,
                                   self.rows[number], self.names[0],
                                   tif_prefix=self.names[1])

    def close(self):
        if self.stack is not None:
            self.stack.close()


# ---------------------------------------------------------------------------
# Local resources
# ---------------------------------------------------------------------------

def memory_info():
    """(total, available) memory in GB (Linux /proc/meminfo), or None."""
    values = {}
    try:
        with open("/proc/meminfo") as file:
            for line in file:
                name, _, rest = line.partition(":")
                values[name] = int(rest.split()[0]) / 1024 ** 2
    except (OSError, ValueError, IndexError):
        return None
    if "MemTotal" not in values:
        return None
    return values["MemTotal"], values.get("MemAvailable",
                                          values.get("MemFree", 0.0))


def gpu_info(timeout=3.0):
    """[(name, utilization %, memory used, memory total in GB)] of the
    Nvidia GPUs (nvidia-smi), or []."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,"
             "memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        try:
            gpus.append((parts[0], float(parts[1]), float(parts[2]) / 1024,
                         float(parts[3]) / 1024))
        except (IndexError, ValueError):
            continue
    return gpus


def local_resources():
    """CPU cores, load (1 minute), memory and GPUs of this machine."""
    try:
        load = os.getloadavg()[0]
    except (AttributeError, OSError):
        load = None
    return {"cores": os.cpu_count() or 1, "load": load,
            "memory": memory_info(), "gpus": gpu_info()}
