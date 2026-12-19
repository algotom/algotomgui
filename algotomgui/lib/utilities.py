"""
Utilities module for Algotom GUI.
Contains constants, config handling, data loading and processing methods
without GUI dependencies.
"""

import os
import re
import sys
import copy
import csv
import math
import json
import platform
import tempfile
import warnings
from pathlib import Path
import numpy as np
import h5py
from PIL import Image

import algotom.prep.correction as corr
import algotom.prep.conversion as conv
import algotom.prep.removal as rem
import algotom.prep.calculation as calc

APP_NAME = "Algotom GUI - Tomography data processing"
FONT_SIZE = 14
MAIN_WIN_RATIO = 0.9
# Size of child windows relative to the main window
CHILD_WIN_RATIO = 0.8
# HDF viewer and table windows, relative to the main window
TEXT_WIN_RATIO = 0.7
MAX_WIN_W = 1920
MAX_WIN_H = 1080
PLOT_FONT_SIZE = FONT_SIZE - 3
PLOT_TITLE_SIZE = PLOT_FONT_SIZE
# Max characters per line of tooltips
TOOLTIP_WIDTH = 100

UI_MARGIN_S = 4
UI_MARGIN_M = 6
UI_MARGIN_L = 10
UI_SPACING_S = 2
UI_SPACING_M = 4
UI_SPACING_ML = 6
UI_SPACING_L = 8
BTN_H = 28
LEFT_PANEL_W = 320
FORM_LABEL_W = 110
SMALL_ENTRY_W = 70
MEDIUM_ENTRY_W = 100
PATH_BTN_W = 90
TREE_MIN_W = 150
FILE_SELECT_DEBOUNCE_MS = 120
SLICE_UPDATE_DELAY_MS = 30
# Sinograms are read from all projections: wait a bit longer
SINO_UPDATE_DELAY_MS = 250
WORKER_POLL_MS = 200
# Max time (s) to wait for running calculations to stop when quitting
EXIT_WAIT_S = 5.0
# Data read per step when averaging references (the reading can be cancelled
# between steps)
READ_CHUNK_MB = 256
# Projections read per HDF request when reading a sinogram (one strided
# hyperslab per chunk; the reading can be cancelled between chunks)
SINO_CHUNK = 500

IMAGE_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
HDF_EXT = (".hdf", ".h5", ".hdf5", ".nxs")
TEXT_EXT = (".json", ".txt", ".csv", ".log", ".py", ".yaml", ".yml", ".md",
            ".dat", ".xml", ".ini", ".cfg")
TIF_EXT = (".tif", ".tiff")
TOMO_FILE_FILTER = ("Data (*.hdf *.h5 *.hdf5 *.nxs *.tif *.tiff);;"
                    "All files (*.*)")
STRIPE_METHODS = ("None", "Normalization", "Regularization", "Wavelet-FFT",
                  "FFT")
METADATA_FILE_FILTER = ("Metadata (*.hdf *.h5 *.hdf5 *.nxs *.json);;"
                        "All files (*.*)")

IMAGE_CMAPS = ("gray", "viridis", "inferno", "magma", "plasma")
IMAGE_SCALES = ("linear", "log", "sigmoid", "asinh")
# auto: fill the plot; equal: square image pixels (keep the image ratio)
IMAGE_ASPECTS = ("equal", "auto")
IMAGE_PERCENTILES = (0, 100)  # Default contrast: full range
COLORS = {"blue": "#1f77b4", "red": "#d62728", "green": "#2ca02c",
          "lime": "#39ff14", "yellow": "#ffd400", "cyan": "#00bcd4"}

# Tomography viewer
VIEW_MODES = ("Projection", "Sinogram")
# Image key convention (NeXus NXtomo): projection, flat field, dark field
IMAGE_KEYS = {"projection": 0, "flat": 1, "dark": 2}
# Names searched (lower case, in order) to pre-select metadata keys
IMAGE_KEY_NAMES = ("image_key", "imagekey", "image_type")
ANGLE_KEY_NAMES = ("rotation_angle", "angles", "angle", "theta", "rotation")
DEFAULT_DATA_KEYS = ("entry/data/data", "entry1/tomo_entry/data/data",
                     "entry/tomo_entry/data/data", "exchange/data")
FLAT_KEY_NAMES = ("flat", "data_white", "white")
DARK_KEY_NAMES = ("dark", "data_dark")
# Averaging of the flat-field and dark-field images
REF_AVERAGES = ("mean", "median")
NONE_KEY = "None"



# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def get_config_path():
    """Get path to save a config file depending on the OS system."""
    home = os.path.expanduser("~")
    if platform.system() == "Windows":
        return os.path.join(home, "AppData", "Roaming", "AlgotomGUI",
                            "algotomgui_config.json")
    if platform.system() == "Darwin":
        return os.path.join(home, "Library", "Application Support", "AlgotomGUI",
                            "algotomgui_config.json")
    return os.path.join(home, ".algotomgui", "algotomgui_config.json")


def save_config(data):
    """Save data (dictionary) to the config file (json format). Written to
    a temporary file of the same folder then renamed, so that the config is
    never left half-written."""
    config_path = get_config_path()
    folder = os.path.dirname(config_path)
    os.makedirs(folder, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".algotomgui_config_",
                                     suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, config_path)
    except BaseException:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise


def suppress_warnings():
    """Hide harmless warnings of plotting."""
    # pyqtgraph computes slopes of curves with repeated x-values
    warnings.filterwarnings("ignore", category=RuntimeWarning,
                            module="pyqtgraph")


def read_config():
    """(config, state) of the config file: state is "ok" (config is a
    dict), "missing", "invalid" (not a JSON dict) or "unreadable" (OSError,
    config None)."""
    try:
        with open(get_config_path(), "r", encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError:
        return None, "missing"
    except ValueError:
        return None, "invalid"
    except OSError:
        return None, "unreadable"
    if not isinstance(config, dict):
        return None, "invalid"
    return config, "ok"


def load_config():
    """Load the config file, with the site presets (load_presets) for the
    entries it doesn't have: a first run gets the presets, the user's
    values win after that. None if there is neither."""
    return with_presets(read_config()[0])


# Site presets: a JSON file of the shared installation (e.g. loaded by
# 'module load'), for the settings of a first run
PRESETS_ENV = "ALGOTOMGUI_PRESETS"
PRESETS_NAME = "algotomgui_presets.json"
# Names of the presets file -> (config entry, sub-entry)
PRESET_KEYS = {"cluster_host": ("job_slurm", "host"),
               "cluster_user": ("job_slurm", "user"),
               "cluster_python": ("job_python", None),
               "local_python": ("job_local_python", None),
               "output_base": ("job_output", None),
               "input_base": ("base_folder", None),
               "cluster_device": ("job_slurm", "device"),
               "cluster_cpus": ("job_slurm", "cpus"),
               "cluster_memory_gb": ("job_slurm", "memory_gb"),
               "cluster_hours": ("job_slurm", "hours"),
               "cluster_minutes": ("job_slurm", "minutes")}


def presets_paths():
    """Where the presets file is looked for, in order: the path in the
    ALGOTOMGUI_PRESETS environment variable; next to the executable (the
    packaged app); <Python environment>/etc/algotomgui/ (the shared
    environment of a Python installation)."""
    paths = []
    env = os.environ.get(PRESETS_ENV, "").strip()
    if env:
        paths.append(os.path.expanduser(env))
    if getattr(sys, "frozen", False):
        paths.append(os.path.join(os.path.dirname(sys.executable),
                                  PRESETS_NAME))
    paths.append(os.path.join(sys.prefix, "etc", "algotomgui", PRESETS_NAME))
    return paths


# {tuple of the paths searched: config entries of the presets}
_PRESETS_CACHE = {}


def load_presets():
    """Config entries of the first presets file found ({} if none), read
    once per process; unknown names and unreadable files are reported on
    the terminal and ignored."""
    paths = tuple(presets_paths())
    if paths not in _PRESETS_CACHE:
        _PRESETS_CACHE[paths] = read_presets(paths)
    return copy.deepcopy(_PRESETS_CACHE[paths])


def read_presets(paths):
    for path in paths:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                presets = json.load(f)
            if not isinstance(presets, dict):
                raise ValueError("not a JSON object")
        except (OSError, ValueError) as error:
            print(f"Presets file {path} ignored: {error}")
            return {}
        config = {}
        for name, value in presets.items():
            # Notes ("_about") and values left empty (a template)
            if name.startswith("_") or value in ("", None):
                continue
            if name not in PRESET_KEYS:
                print(f"Presets file {path}: unknown name '{name}' ignored "
                      f"(known: {', '.join(PRESET_KEYS)})")
                continue
            key, sub = PRESET_KEYS[name]
            if sub is None:
                config[key] = value
            else:
                config.setdefault(key, {})[sub] = value
        return config
    return {}


# Settings whose empty saved value means "not set": the preset fills it
# (an empty Local Python is a choice: the application runs the scripts)
PRESETS_IF_EMPTY = (("job_python", None), ("job_slurm", "host"))


def with_presets(config):
    """The user's config completed with the presets: entries (and Slurm
    sub-entries) the user has, are kept, except an empty Slurm node or
    Slurm Python (PRESETS_IF_EMPTY)."""
    presets = load_presets()
    if not presets:
        return config
    merged = copy.deepcopy(config or {})
    for key, value in presets.items():
        if key not in merged:
            merged[key] = value
        elif isinstance(value, dict) and isinstance(merged[key], dict):
            merged[key] = dict(value, **merged[key])
    for key, sub in PRESETS_IF_EMPTY:
        preset = presets.get(key)
        if sub is None:
            if preset and merged.get(key) in ("", None):
                merged[key] = preset
        elif isinstance(preset, dict) and preset.get(sub) and \
                isinstance(merged.get(key), dict) and \
                merged[key].get(sub) in ("", None):
            merged[key][sub] = preset[sub]
    return merged


def update_config(**kwargs):
    """Update some entries of the config file; failures are ignored.

    A config file that can't be read (OSError) is left untouched and the
    update skipped. A file that isn't a JSON dict (corrupt) is kept as
    <config>.bak, and a new config with the entries only is written."""
    config, state = read_config()
    if state == "unreadable":
        return
    try:
        if state == "invalid":
            path = get_config_path()
            os.replace(path, path + ".bak")
        save_config(dict(config or {}, **kwargs))
    except OSError:
        pass


# Read rule (Data browser, Set rule): HDF paths of the data, angles, flat and
# dark fields; the flat and dark are separate datasets, or frames of the data
# marked by an image key (0 projection, 1 flat, 2 dark; e.g. Diamond)
RULE_SEPARATE, RULE_IMAGE_KEY = "separate", "image_key"
READ_RULE_KINDS = ("data", "angles", "flat", "dark", "image_key",
                   "scan_folders")
# Folders of the scan folders (relative to the input base, its parent or
# its sub-folders), searched in order when a scan number is typed in an
# input path
SCAN_FOLDERS_DEFAULT = ("tomography/metadata, tomography/raw_data, "
                        "tomography/raw, metadata, raw_data, raw")
READ_RULE_DEFAULT = {"layout": RULE_SEPARATE, "data": "entry/data/data",
                     "angles": "entry/data/rotation_angle",
                     "flat": "entry/data/flat", "dark": "entry/data/dark",
                     "image_key":
                         "entry1/tomo_entry/instrument/detector/image_key",
                     "scan_folders": SCAN_FOLDERS_DEFAULT}
# The Diamond Light Source convention (NXtomo): Image key layout
READ_RULE_DLS = {"layout": RULE_IMAGE_KEY,
                 "data": "entry1/tomo_entry/data/data",
                 "angles": "entry1/tomo_entry/data/rotation_angle",
                 "image_key":
                     "entry1/tomo_entry/instrument/detector/image_key"}
_READ_RULE = {}


def _clean_rule(rule):
    new = {k: str(v).strip().strip("/") for k, v in rule.items()
           if k in READ_RULE_KINDS and str(v).strip()}
    if "scan_folders" in new:
        new["scan_folders"] = ", ".join(scan_folder_list(new["scan_folders"]))
    if rule.get("layout") in (RULE_SEPARATE, RULE_IMAGE_KEY):
        new["layout"] = rule["layout"]
    return new


def read_rule():
    """The read rule {layout, kind: HDF path} (the defaults where not
    set)."""
    if not _READ_RULE:
        saved = (load_config() or {}).get("read_rule") or {}
        _READ_RULE.update(READ_RULE_DEFAULT)
        _READ_RULE.update(_clean_rule(saved))
    return dict(_READ_RULE)


def image_key_layout():
    """True if the read rule marks the flat and dark frames by an image
    key."""
    return read_rule()["layout"] == RULE_IMAGE_KEY


def set_read_rule(rule):
    """Set and save the read rule (empty paths: the defaults)."""
    new = dict(READ_RULE_DEFAULT)
    new.update(_clean_rule(rule))
    _READ_RULE.clear()
    _READ_RULE.update(new)
    update_config(read_rule=new)
    return dict(new)


def scan_folder_list(text):
    """The folders of a comma-separated list (no trailing slashes)."""
    return [part.strip().strip("/\\") for part in str(text).split(",")
            if part.strip().strip("/\\")]


def rule_first(kind, keys):
    """keys with the read rule's path of a kind first (no duplicates)."""
    first = read_rule()[kind]
    return (first,) + tuple(k for k in keys if k != first)


# Base folder of the application (Data browser), set by the browser
APP_BASE_FOLDER = None


def default_folder():
    """Start folder of file dialogs used for the first time: the base
    folder of the application, else the user's home."""
    config = load_config() or {}
    for folder in (APP_BASE_FOLDER, config.get("base_folder")):
        if folder and os.path.isdir(folder):
            return folder
    return os.path.expanduser("~")


def get_last_folder(key, fallback=True):
    """Return the last folder saved under key; if there's none, the default
    folder (fallback) or ""."""
    config = load_config() or {}
    folder = config.get("last_folders", {}).get(key, "")
    if folder and os.path.isdir(folder):
        return folder
    return default_folder() if fallback else ""


def set_last_folder(key, path):
    """Save the folder of path (a file or a folder) under key."""
    if not path:
        return
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    folders = (load_config() or {}).get("last_folders")
    folders = dict(folders) if isinstance(folders, dict) else {}
    folders[key] = os.path.abspath(folder)
    update_config(last_folders=folders)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def to_number(text, name, dtype=float, allow_none=False):
    text = str(text).strip()
    if allow_none and text.lower() in ("", "none"):
        return None
    try:
        return int(float(text)) if dtype is int else dtype(text)
    except ValueError:
        raise ValueError(f"Invalid value for '{name}': '{text}'")


def parse_indices(text, num):
    """Parse e.g. '1-5, 8' into a sorted list of integers (inclusive)."""
    values = set()
    for token in text.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            if "-" in token[1:]:
                start, stop = (int(v) for v in token.split("-", 1))
            else:
                start = stop = int(token)
        except ValueError:
            raise ValueError(f"Invalid range: '{token}'. Use e.g. '1-5, 8'")
        values.update(range(min(start, stop), max(start, stop) + 1))
    values = sorted(values)
    if num is not None and values and (values[0] < 0 or values[-1] >= num):
        raise ValueError(f"Indices must be in [0, {num - 1}]")
    return values


def natural_key(text):
    """Sort key: 'img_2' before 'img_10'."""
    return [int(v) if v.isdigit() else v.lower()
            for v in re.split(r"(\d+)", str(text))]


def find_files(folder, exts=TIF_EXT):
    """Files of the given extensions in a folder, naturally sorted."""
    if not os.path.isdir(folder):
        return []
    files = [os.path.join(folder, name) for name in os.listdir(folder)
             if name.lower().endswith(exts)]
    return sorted(files, key=natural_key)


def is_text_file(file_path, num_bytes=1024):
    try:
        with open(file_path, "rb") as f:
            chunk = f.read(num_bytes)
        return b"\x00" not in chunk
    except OSError:
        return False


def format_bytes(num):
    size = float(max(num, 0))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else \
                f"{size:.1f} {unit}"
        size /= 1024.0


def walk_hdf(group, prefix="", seen=None):
    """Yield (path, obj, link) of all members of an HDF group, following
    soft and external links. obj is None for broken links."""
    if seen is None:
        seen = {(group.file.filename, hash(group.id))}
    for name in group:
        path = f"{prefix}/{name}".strip("/")
        link = group.get(name, getlink=True)
        try:
            obj = group[name]
        except (KeyError, OSError, ValueError):
            yield path, None, link
            continue
        yield path, obj, link
        if isinstance(obj, h5py.Group):
            # Linked groups may point back to a parent; the hash of an
            # object id identifies the object, whatever the path used
            key = (obj.file.filename, hash(obj.id))
            if key not in seen:
                seen.add(key)
                yield from walk_hdf(obj, path, seen)


def describe_link(link):
    """Text of a soft or external HDF link, '' for hard links."""
    if isinstance(link, h5py.ExternalLink):
        return f"{link.filename}::{link.path}"
    if isinstance(link, h5py.SoftLink):
        return link.path
    return ""


def hdf_array_keys(file_path, min_ndim=1, max_ndim=None):
    """Keys and shapes of numeric datasets with min_ndim to max_ndim
    (None: no limit) dims (external links included), sorted by number of
    dimensions (descending)."""
    out = []
    with open_hdf(file_path) as file:
        for path, obj, _ in walk_hdf(file):
            if isinstance(obj, h5py.Dataset) and obj.ndim >= min_ndim \
                    and (max_ndim is None or obj.ndim <= max_ndim) \
                    and np.issubdtype(obj.dtype, np.number):
                out.append((path, obj.shape))
    out.sort(key=lambda item: len(item[1]), reverse=True)
    return out


def viewers_for_hdf(file_path, viewer_ndims):
    """Names of the viewers ({name: (min ndim, max ndim)}) able to show at
    least one dataset of an HDF file."""
    ndims = {len(shape) for _, shape in hdf_array_keys(file_path, 2)}
    return [name for name, (low, high) in viewer_ndims.items()
            if any(low <= num <= high for num in ndims)]


class WrongDimensionError(ValueError):
    """HDF data a viewer can't show (wrong number of dimensions); other
    viewers may show the file at path."""

    def __init__(self, message, path):
        super().__init__(message)
        self.path = path


def load_hdf_slice(file_path, key, axes=(), indices=()):
    """1D/2D data of an HDF dataset: the dataset itself (1D/2D) or the
    slice at 'indices' along 'axes'. Other leading axes are fixed at 0 if
    more than 2 axes remain."""
    with open_hdf(file_path) as file:
        dataset = file[key]
        ndim = dataset.ndim
        if ndim <= 2:
            return np.asarray(dataset[()], dtype=np.float32)
        selection = [slice(None)] * ndim
        for axis, index in zip(axes, indices):
            selection[axis] = int(index)
        free = [i for i in range(ndim) if isinstance(selection[i], slice)]
        for i in free[:-2]:
            selection[i] = 0
        return np.asarray(dataset[tuple(selection)], dtype=np.float32)


def load_preview_image(file_path):
    """2D float image of an image file (color channels averaged)."""
    with Image.open(file_path) as img:
        mat = np.asarray(img, dtype=np.float32)
    if mat.ndim == 3:
        mat = np.mean(mat, axis=2)
    return mat


def get_levels(data, pmin=0, pmax=100):
    """Color limits of an image from intensity percentiles."""
    if pmin <= 0 and pmax >= 100:
        vmin, vmax = float(np.nanmin(data)), float(np.nanmax(data))
    else:
        vmin, vmax = (float(v) for v in
                      np.nanpercentile(data, (pmin, pmax)))
    if not vmax > vmin:
        vmax = vmin + 1e-6
    return vmin, vmax


def hdf_nodes(file_path):
    """[(path, kind, shape, dtype, link), ...] of all groups and datasets
    of an HDF file (soft and external links followed), parents before
    children. kind: 'group', 'dataset' or 'broken' (unresolved link)."""
    nodes = []
    with open_hdf(file_path) as file:
        for path, obj, link in walk_hdf(file):
            if isinstance(obj, h5py.Dataset):
                nodes.append((path, "dataset", obj.shape, str(obj.dtype),
                              describe_link(link)))
            elif isinstance(obj, h5py.Group):
                nodes.append((path, "group", None, "", describe_link(link)))
            else:
                nodes.append((path, "broken", None, "",
                              describe_link(link)))
    return nodes


def format_hdf_value(value):
    """Readable text of an HDF value or attribute (bytes decoded)."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("S", "O"):
            items = [v.decode("utf-8", errors="replace")
                     if isinstance(v, bytes) else str(v)
                     for v in value.ravel()[:200]]
            return "[" + ", ".join(items) + "]"
        return np.array2string(value, threshold=200, max_line_width=100)
    return str(value)


def load_hdf_table(file_path, key):
    """1D dataset of an HDF file as an array for a table (strings
    decoded)."""
    with open_hdf(file_path) as file:
        dataset = file[key]
        if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 1:
            raise ValueError(f"'{key}' is not a 1D dataset!")
        data = dataset[()]
    if data.dtype.kind in "SO":
        data = np.array([v.decode("utf-8", "replace")
                         if isinstance(v, bytes) else str(v) for v in data])
    return data


def save_table(file_path, rows):
    """Save rows (lists of values) as a CSV file."""
    with open(file_path, "w", newline="") as file:
        csv.writer(file).writerows(rows)


def hdf_item_info(file_path, path, max_values=200):
    """Text describing a group or dataset of an HDF file: shape, type,
    attributes, and the value of small datasets."""
    with open_hdf(file_path) as file:
        lines = [f"HDF Path: /{path.strip('/')}"]
        if path:
            parent, _, name = path.rpartition("/")
            link = file[parent or "/"].get(name, getlink=True)
            if isinstance(link, h5py.ExternalLink):
                lines += [f"External link: {link.filename}",
                          f"Target path: {link.path}"]
            elif isinstance(link, h5py.SoftLink):
                lines.append(f"Soft link to: {link.path}")
        try:
            obj = file[path or "/"]
        except (KeyError, OSError, ValueError) as error:
            lines.append(f"Broken link: {error}")
            return "\n".join(lines)
        if isinstance(obj, h5py.Dataset):
            lines += ["Type: Dataset", f"Shape: {obj.shape}",
                      f"Data type: {obj.dtype}"]
            try:
                lines.append(f"Size: {format_bytes(obj.nbytes)}")
                if obj.chunks:
                    lines.append(f"Chunks: {obj.chunks}")
                if obj.compression:
                    lines.append(f"Compression: {obj.compression}")
                if obj.size <= max_values:
                    lines += ["", "Value:", format_hdf_value(obj[()])]
            except (TypeError, ValueError, OSError) as error:
                lines.append(f"Can't read the value: {error}")
        else:
            lines += ["Type: Group", f"Members: {len(obj)}"]
        if len(obj.attrs):
            lines += ["", "Attributes:"]
            for name in obj.attrs:
                try:
                    value = format_hdf_value(obj.attrs[name])
                except (TypeError, ValueError, OSError) as error:
                    value = f"<unreadable: {error}>"
                lines.append(f"    {name}: {value}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tomography data
# ---------------------------------------------------------------------------

def is_cancelled(cancel_event):
    return cancel_event is not None and cancel_event.is_set()


def tif_files_of(path):
    """Tif files of a folder, or of the folder of a tif file."""
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    files = find_files(folder, TIF_EXT)
    if not files:
        raise ValueError(f"No tif file in: {folder}")
    return files


def read_image(file_path):
    """2D float32 image of an image file (color channels averaged)."""
    return load_preview_image(file_path)


def guess_key(keys, names):
    """First key whose last part (lower case) contains one of the names,
    tried in the order of the names, or ''."""
    for name in names:
        for key in keys:
            if name in key.lower().rpartition("/")[2]:
                return key
    for name in names:
        for key in keys:
            if name in key.lower():
                return key
    return ""


def is_reference_key(key):
    """True for a flat or dark dataset: the read rule's paths, or a name
    such as flat, dark, data_white."""
    rule = read_rule()
    name = key.lower().rpartition("/")[2]
    return key.strip("/") in (rule["flat"], rule["dark"]) or any(
        part in name for part in FLAT_KEY_NAMES + DARK_KEY_NAMES)


def guess_data_key(keys):
    """Most likely key of the projections among 3D datasets (the read rule's
    first); never a flat or dark dataset ('' if only those)."""
    for key in rule_first("data", DEFAULT_DATA_KEYS):
        if key in keys:
            return key
    keys = [k for k in keys if not is_reference_key(k)]
    return next((k for k in keys if k.rpartition("/")[2] == "data"),
                keys[0] if keys else "")


def chunk_size(shape, itemsize=4):
    """Number of images read per step (READ_CHUNK_MB per step)."""
    image_bytes = max(int(np.prod(shape[1:])) * itemsize, 1)
    return max(1, READ_CHUNK_MB * 1024 ** 2 // image_bytes)


def contiguous_run(indices, start, max_len):
    """Indices from 'start' that are consecutive integers (at most max_len),
    to read them as one slice."""
    stop = start + 1
    while stop < len(indices) and stop - start < max_len and \
            indices[stop] == indices[stop - 1] + 1:
        stop += 1
    return indices[start:stop]


def strided_run(indices, start, max_len):
    """Number of indices from 'start' (at most max_len) that are evenly
    spaced, and their stride, to read them as one strided slice."""
    if start + 1 >= len(indices):
        return 1, 1
    stride = int(indices[start + 1] - indices[start])
    if stride < 1:
        return 1, 1
    stop = start + 2
    while stop < len(indices) and stop - start < max_len and \
            indices[stop] - indices[stop - 1] == stride:
        stop += 1
    return stop - start, stride


MHD_TYPES = {"MET_UCHAR": "u1", "MET_CHAR": "i1", "MET_USHORT": "u2",
             "MET_SHORT": "i2", "MET_UINT": "u4", "MET_INT": "i4",
             "MET_FLOAT": "f4", "MET_DOUBLE": "f8"}


# MetaImage volumes: a text header (.mhd) and the binary data (.raw)
MHD_EXT = (".mhd", ".raw")


def read_mhd_header(path):
    """{name: value} of an MHD header."""
    header = {}
    with open(path, "r", encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                header[name.strip()] = value.strip()
    return header


def mhd_volume_info(path):
    """(RAW path, shape (z, y, x)) of an .mhd file or of a .raw file with
    its .mhd header beside it."""
    if path.lower().endswith(".raw"):
        raw = path
        mhd = os.path.splitext(path)[0] + ".mhd"
        if not os.path.isfile(mhd):
            raise ValueError(f"No MHD header beside the RAW file: "
                             f"{os.path.basename(mhd)} is needed.")
    else:
        mhd = path
        raw = None
    header = read_mhd_header(mhd)
    if raw is None:
        name = header.get("ElementDataFile", "")
        if not name:
            raise ValueError("Missing ElementDataFile in the MHD header.")
        raw = os.path.join(os.path.dirname(mhd), name)
    dims = [int(v) for v in header.get("DimSize", "").split()]
    if len(dims) != 3:
        raise ValueError("Only 3D MHD volumes can be previewed.")
    return raw, tuple(dims[::-1])


def mhd_data_offset(metadata, raw_path, data_bytes, local=False):
    """Byte offset of the data in the RAW file (HeaderSize: -1 = the data
    ends the file; local: data in the .mhd file itself, after its
    header); error if the file size doesn't match."""
    file_bytes = os.path.getsize(raw_path)
    offset = int(metadata.get("HeaderSize", -1 if local else 0))

    if offset == -1:
        offset = file_bytes - data_bytes
    elif offset < 0:
        raise ValueError("HeaderSize must be nonnegative or -1.")

    if offset < 0 or file_bytes != offset + data_bytes:
        raise ValueError("RAW file size does not match the MHD metadata.")
    return offset


def read_raw_slice(file_path, index, axis=0):
    """Read an XY or XZ slice using metadata from the matching MHD file.

    Parameters
    ----------
    file_path : str or Path
        RAW file path. A matching .mhd file must exist beside it.
    index : int
        Slice index. Negative indices are supported.
    axis : {0, 1}
        0 returns an XY slice; 1 returns an XZ slice.

    Returns
    -------
    numpy.ndarray
        Independent 2D array containing the selected slice.
    """
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1.")
    if not isinstance(index, (int, np.integer)):
        raise TypeError("index must be an integer.")

    raw_path = Path(file_path)
    mhd_path = raw_path.with_suffix(".mhd")

    metadata = {}
    with mhd_path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                metadata[key.strip()] = value.strip()

    def get_bool(key, default=False):
        value = metadata.get(key, str(default)).lower()
        if value not in ("true", "false"):
            raise ValueError(f"Invalid boolean value for {key}: {value}")
        return value == "true"

    if int(metadata.get("NDims", 0)) != 3:
        raise ValueError("Only 3D volumes are supported.")
    if not get_bool("BinaryData", True):
        raise ValueError("Only binary RAW data are supported.")
    if get_bool("CompressedData"):
        raise ValueError("Compressed RAW data cannot be memory-mapped.")
    if int(metadata.get("ElementNumberOfChannels", 1)) != 1:
        raise ValueError("Only single-channel volumes are supported.")

    # Verify that the header references the supplied RAW file.
    data_file = metadata.get("ElementDataFile")
    if not data_file:
        raise ValueError("Missing ElementDataFile in the MHD header.")
    referenced_path = mhd_path.parent / data_file
    if referenced_path.resolve() != raw_path.resolve():
        raise ValueError(
            f"The MHD header references a different file: {data_file}"
        )

    dtype_map = {
        "MET_CHAR": "i1",
        "MET_UCHAR": "u1",
        "MET_SHORT": "i2",
        "MET_USHORT": "u2",
        "MET_INT": "i4",
        "MET_UINT": "u4",
        "MET_LONG_LONG": "i8",
        "MET_ULONG_LONG": "u8",
        "MET_FLOAT": "f4",
        "MET_DOUBLE": "f8",
    }
    element_type = metadata.get("ElementType")
    if element_type not in dtype_map:
        raise ValueError(f"Unsupported ElementType: {element_type}")

    if "BinaryDataByteOrderMSB" in metadata:
        big_endian = get_bool("BinaryDataByteOrderMSB")
    else:
        big_endian = get_bool("ElementByteOrderMSB")

    dtype = np.dtype(dtype_map[element_type]).newbyteorder(
        ">" if big_endian else "<"
    )

    # MHD dimensions are (x, y, z); NumPy uses (z, y, x).
    dimensions = tuple(
        int(value) for value in metadata.get("DimSize", "").split()
    )
    if len(dimensions) != 3 or any(n <= 0 for n in dimensions):
        raise ValueError("DimSize must contain three positive integers.")
    shape = dimensions[::-1]

    if not -shape[axis] <= index < shape[axis]:
        raise IndexError(
            f"index {index} is out of bounds for axis {axis} "
            f"with size {shape[axis]}."
        )

    offset = mhd_data_offset(metadata, raw_path,
                             math.prod(shape) * dtype.itemsize)

    volume = np.memmap(
        raw_path,
        dtype=dtype,
        mode="r",
        offset=offset,
        shape=shape,
        order="C",
    )

    try:
        if axis == 0:
            return volume[index, :, :].copy()
        return volume[:, index, :].copy()
    finally:
        del volume


def open_mhd(path):
    """3D volume (z, y, x) of an uncompressed MHD file and its RAW file, as
    a read-only memory map."""
    header = read_mhd_header(path)
    if header.get("CompressedData", "False").lower() == "true":
        raise ValueError(f"Compressed MHD files are not supported: {path}")
    dims = [int(v) for v in header.get("DimSize", "").split()]
    if len(dims) != 3:
        raise ValueError(f"Not a 3D MHD file: {path}")
    kind = MHD_TYPES.get(header.get("ElementType", ""))
    if kind is None:
        raise ValueError(f"Unsupported MHD element type: "
                         f"{header.get('ElementType')}")
    order = ">" if header.get("BinaryDataByteOrderMSB", header.get(
        "ElementByteOrderMSB", "False")).lower() == "true" else "<"
    data_file = header.get("ElementDataFile", "")
    local = data_file.upper() == "LOCAL"
    raw = path if local else os.path.join(os.path.dirname(path), data_file)
    dtype = np.dtype(order + kind)
    nx, ny, nz = dims
    offset = mhd_data_offset(header, raw, nx * ny * nz * dtype.itemsize,
                             local)
    return np.memmap(raw, dtype=dtype, mode="r", offset=offset,
                     shape=(nz, ny, nx))


class TomoStack:
    """3D stack (images, height, width) of an HDF dataset or a folder of
    tif files, read on demand as float32. HDF files stay open until
    close(). Optional single-image inputs expose a one-frame stack."""

    def __init__(self, path, hdf_key="", allow_single_image=False):
        self.path = path
        self.file = None
        self.single_image = False
        if path.lower().endswith(".mhd") and os.path.isfile(path):
            self.dataset = open_mhd(path)
            self.files = None
            self.shape = tuple(self.dataset.shape)
            self.kind = "mhd"
            self.name = os.path.basename(path)
        elif path.lower().endswith(HDF_EXT) and os.path.isfile(path):
            if not hdf_key:
                raise ValueError("Please provide the HDF key of the data!")
            self.file = open_hdf(path)
            try:
                dataset = self.file[hdf_key]
            except KeyError:
                self.close()
                raise ValueError(f"No dataset '{hdf_key}' in {path}")
            ndims = (2, 3) if allow_single_image else (3,)
            if not isinstance(dataset, h5py.Dataset) or dataset.ndim not in ndims:
                shape = getattr(dataset, "shape", None)
                self.close()
                expected = "2D or 3D" if allow_single_image else "3D"
                raise ValueError(f"'{hdf_key}' must be a {expected} dataset, "
                                 f"shape: {shape}")
            self.dataset = dataset
            self.files = None
            self.single_image = dataset.ndim == 2
            self.shape = (1,) + tuple(dataset.shape) if self.single_image else \
                tuple(dataset.shape)
            self.kind = "hdf"
            self.name = f"{os.path.basename(path)}::{hdf_key}"
        else:
            self.single_image = allow_single_image and os.path.isfile(path)
            self.files = [path] if self.single_image else tif_files_of(path)
            first = read_image(self.files[0])
            self.dataset = None
            self.shape = (len(self.files),) + first.shape
            self.kind = "tif"
            folder = os.path.dirname(self.files[0])
            self.name = os.path.basename(path) if self.single_image else \
                f"{os.path.basename(folder)} (tif folder)"

    def __len__(self):
        return self.shape[0]

    def image(self, index):
        if self.single_image and int(index) != 0:
            raise IndexError("A single image only has index 0!")
        if self.kind == "hdf":
            return np.asarray(self.dataset[()] if self.single_image else
                              self.dataset[int(index)], dtype=np.float32)
        if self.kind == "mhd":
            return np.asarray(self.dataset[int(index)], dtype=np.float32)
        mat = read_image(self.files[int(index)])
        if mat.shape != self.shape[1:]:
            raise ValueError(f"Image {self.files[int(index)]} has shape "
                             f"{mat.shape}, expected {self.shape[1:]}")
        return mat

    def rows(self, indices, row, cancel_event=None, progress=None):
        """Row 'row' of the images at 'indices' (sorted): a sinogram."""
        indices = np.asarray(indices, dtype=int)
        out = np.zeros((len(indices), self.shape[2]), dtype=np.float32)
        if self.single_image:
            for num, index in enumerate(indices):
                out[num] = self.image(index)[int(row)]
            return out
        if self.kind == "hdf":
            start = 0
            while start < len(indices):
                if is_cancelled(cancel_event):
                    raise InterruptedError("Cancelled!")
                # Up to SINO_CHUNK evenly spaced projections in one request,
                # written directly into the output (with type conversion)
                count, stride = strided_run(indices, start, SINO_CHUNK)
                first = int(indices[start])
                last = first + (count - 1) * stride
                self.dataset.read_direct(
                    out, np.s_[first:last + 1:stride, int(row), :],
                    np.s_[start:start + count, :])
                start += count
                if progress is not None:
                    progress(f"Reading sinogram {row}: {start}/"
                             f"{len(indices)} images")
            return out
        if self.kind == "mhd":
            out[:] = self.dataset[indices, int(row), :]
            return out
        for num, index in enumerate(indices):
            if is_cancelled(cancel_event):
                raise InterruptedError("Cancelled!")
            with Image.open(self.files[index]) as img:
                width = img.size[0]
                line = img.crop((0, int(row), width, int(row) + 1))
                line = np.asarray(line, dtype=np.float32)
            out[num] = line.mean(axis=-1)[0] if line.ndim == 3 else line[0]
            if progress is not None and num % 20 == 0:
                progress(f"Reading sinogram {row}: {num + 1}/"
                         f"{len(indices)} images")
        return out

    def average(self, indices, method="mean", cancel_event=None,
                progress=None, label="images"):
        """Mean or median of the images at 'indices' (sorted)."""
        indices = np.asarray(indices, dtype=int)
        if len(indices) == 0:
            raise ValueError(f"No {label} to average!")
        if self.single_image:
            return self.image(0)
        if method == "median":
            images = []
            for num, index in enumerate(indices):
                if is_cancelled(cancel_event):
                    raise InterruptedError("Cancelled!")
                images.append(self.image(index))
                if progress is not None:
                    progress(f"Reading {label}: {num + 1}/{len(indices)}")
            return np.median(np.asarray(images), axis=0).astype(np.float32)
        total = np.zeros(self.shape[1:], dtype=np.float64)
        step = chunk_size(self.shape) if self.kind == "hdf" else 1
        done = 0
        while done < len(indices):
            if is_cancelled(cancel_event):
                raise InterruptedError("Cancelled!")
            sub = contiguous_run(indices, done, step)
            if self.kind == "hdf":
                total += np.sum(self.dataset[sub[0]:sub[-1] + 1], axis=0,
                                dtype=np.float64)
            else:
                total += self.image(sub[0])
            done += len(sub)
            if progress is not None:
                progress(f"Averaging {label}: {done}/{len(indices)}")
        return (total / len(indices)).astype(np.float32)

    def close(self):
        if self.file is not None:
            try:
                self.file.close()
            except Exception:
                pass
            self.file = None
        if self.kind == "mhd":
            # Release the memory map (the RAW file)
            self.dataset = None


def load_reference(path, hdf_key="", method="mean", shape=None,
                   cancel_event=None, progress=None, label="flat field"):
    """Averaged flat-field or dark-field image from an HDF dataset (2D or
    3D), a tif file, or a folder of tif files."""
    lower = path.lower()
    if os.path.isfile(path) and lower.endswith(HDF_EXT):
        if not hdf_key:
            raise ValueError(f"Please provide the HDF key of the {label}!")
        with open_hdf(path) as file:
            if hdf_key not in file:
                raise ValueError(f"No dataset '{hdf_key}' in {path}")
            ndim = file[hdf_key].ndim
        if ndim == 2:
            mat = load_hdf_slice(path, hdf_key)
        elif ndim == 3:
            stack = TomoStack(path, hdf_key)
            try:
                mat = stack.average(np.arange(len(stack)), method,
                                    cancel_event, progress, label)
            finally:
                stack.close()
        else:
            raise ValueError(f"The {label} '{hdf_key}' must be a 2D or 3D "
                             f"dataset!")
    elif os.path.isfile(path) and lower.endswith(IMAGE_EXT):
        mat = read_image(path)
    elif os.path.isdir(path):
        stack = TomoStack(path)
        mat = stack.average(np.arange(len(stack)), method, cancel_event,
                            progress, label)
    else:
        raise ValueError(f"Can't read the {label}: {path}")
    if shape is not None and mat.shape != tuple(shape):
        raise ValueError(f"The {label} has shape {mat.shape}, the "
                         f"projections have shape {tuple(shape)}!")
    return mat


# Metadata: 1D arrays (image keys, angles) of an HDF/nxs or JSON file
def json_number_lists(file_path):
    """{path: list of numbers} of the lists of numbers of a JSON file (a
    root list is named "list", as read by recon_core.read_angles)."""
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    found = {}

    def search(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                search(value, f"{path}/{key}".strip("/"))
        elif isinstance(node, list) and node:
            try:
                found[path or "list"] = [float(v) for v in node]
            except (TypeError, ValueError):
                for num, value in enumerate(node):
                    if isinstance(value, (dict, list)):
                        search(value, f"{path}/{num}")

    search(data, "")
    return found


def list_metadata_arrays(file_path):
    """{key: size} of numeric 1D/2D HDF datasets or JSON arrays."""
    if file_path.lower().endswith(".json"):
        return {k: len(v) for k, v in json_number_lists(file_path).items()}
    out = {}
    for key, shape in hdf_array_keys(file_path, 1, 2):
        size = int(np.prod(shape))
        out[key] = size
    return out


def read_metadata_array(file_path, key):
    """Flattened 1D float array of a numeric 1D/2D HDF dataset or JSON list."""
    if file_path.lower().endswith(".json"):
        values = json_number_lists(file_path).get(key)
        if values is None:
            raise ValueError(f"No list '{key}' in {file_path}")
        return np.asarray(values, dtype=np.float64)
    with open_hdf(file_path) as file:
        if key not in file:
            raise ValueError(f"No dataset '{key}' in {file_path}")
        dataset = file[key]
        if not isinstance(dataset, h5py.Dataset) or dataset.ndim not in (1, 2) \
                or not np.issubdtype(dataset.dtype, np.number):
            raise ValueError(f"'{key}' must be a numeric 1D or 2D dataset!")
        return np.ravel(np.asarray(dataset[()], dtype=np.float64))


class TomoData:
    """Projections of a tomography scan: a stack, its image keys (flat,
    dark and projection images in the same stack) and rotation angles."""

    def __init__(self, stack, image_keys=None, angles=None):
        self.stack = stack
        self.notes = []
        num = len(stack)
        self.flat_idx = self.dark_idx = np.zeros(0, dtype=int)
        self.proj_idx = np.arange(num)
        if image_keys is not None:
            image_keys = np.round(np.asarray(image_keys)).astype(int)
            if len(image_keys) != num:
                self.notes.append(f"Image keys ignored: {len(image_keys)} "
                                  f"values for {num} images.")
            else:
                self.proj_idx = np.flatnonzero(
                    image_keys == IMAGE_KEYS["projection"])
                self.flat_idx = np.flatnonzero(
                    image_keys == IMAGE_KEYS["flat"])
                self.dark_idx = np.flatnonzero(
                    image_keys == IMAGE_KEYS["dark"])
                if len(self.proj_idx) == 0:
                    raise ValueError("No projection (image key 0) in the "
                                     "data!")
        self.angles = None
        if angles is not None:
            angles = np.asarray(angles, dtype=np.float64)
            if len(angles) == num:
                self.angles = angles[self.proj_idx]
            elif len(angles) == len(self.proj_idx):
                self.angles = angles
            else:
                self.notes.append(f"Angles ignored: {len(angles)} values "
                                  f"for {len(self.proj_idx)} projections.")

    @property
    def num_proj(self):
        return len(self.proj_idx)

    @property
    def height(self):
        return self.stack.shape[1]

    @property
    def width(self):
        return self.stack.shape[2]

    def projection(self, index):
        return self.stack.image(self.proj_idx[int(index)])

    def sinogram(self, row, cancel_event=None, progress=None):
        return self.stack.rows(self.proj_idx, row, cancel_event, progress)

    def has_internal(self, kind):
        return len(self.flat_idx if kind == "flat" else self.dark_idx) > 0

    def internal_reference(self, kind, method="mean", cancel_event=None,
                           progress=None):
        """Averaged flat or dark images of the stack (image keys)."""
        indices = self.flat_idx if kind == "flat" else self.dark_idx
        return self.stack.average(indices, method, cancel_event, progress,
                                  f"{kind}-field images")

    def angle_text(self, index):
        if self.angles is None:
            return ""
        return f"{self.angles[int(index)]:.3f}\u00b0"

    def info(self):
        lines = [f"Source: {self.stack.name}",
                 f"Stack (images, height, width): {self.stack.shape}",
                 f"Projections: {self.num_proj}"]
        if len(self.flat_idx) or len(self.dark_idx):
            lines.append(f"Flat / dark images in the stack: "
                         f"{len(self.flat_idx)} / {len(self.dark_idx)}")
        if self.angles is not None and len(self.angles):
            lines.append(f"Angles: {self.angles[0]:.3f} to "
                         f"{self.angles[-1]:.3f} degrees")
        return "\n".join(lines + self.notes)

    def close(self):
        self.stack.close()


def find_reference_path(data_path, kind):
    """Folder or file of flat-field (kind='flat') or dark-field images next
    to the data: a sibling item whose name contains the kind, or ''."""
    names = FLAT_KEY_NAMES if kind == "flat" else DARK_KEY_NAMES
    path = Path(data_path)
    parent = path.parent
    try:
        siblings = sorted(parent.iterdir(), key=lambda p: natural_key(p.name))
    except OSError:
        return ""
    for item in siblings:
        if item == path or not any(n in item.name.lower() for n in names):
            continue
        if item.is_dir() and find_files(str(item), TIF_EXT):
            return str(item)
        if item.is_file() and item.suffix.lower() in TIF_EXT + HDF_EXT \
                and path.is_dir() == (item.suffix.lower() in TIF_EXT):
            return str(item)
    return ""


def flat_field_correct(mat, flat, dark=None, ratio=1.0):
    """Flat-field correction (algotom) of a projection (2D flat, dark) or a
    sinogram (1D rows of the flat and dark images). Without dark, the dark
    field isn't subtracted."""
    use_dark = dark is not None
    if dark is None:
        dark = np.zeros_like(flat)
    return corr.flat_field_correction(mat, np.copy(flat), dark, ratio=ratio,
                                      use_dark=use_dark)


def remove_stripes(mat, method):
    """Stripe artifacts removed from a 2D image (e.g. a sinogram) with an
    algotom prep.removal method of STRIPE_METHODS, default parameters."""
    mat = np.asarray(mat, dtype=np.float32)
    if method == "None":
        return mat
    if method == "Normalization":
        out = rem.remove_stripe_based_normalization(mat)
    elif method == "Regularization":
        # The log needs positive intensities
        out = rem.remove_stripe_based_regularization(
            mat, apply_log=bool(np.min(mat) > 0))
    elif method == "Wavelet-FFT":
        out = rem.remove_stripe_based_wavelet_fft(mat)
    elif method == "FFT":
        out = rem.remove_stripe_based_fft(mat)
    else:
        raise ValueError(f"Unknown stripe removal method: {method}")
    return np.asarray(out, dtype=np.float32)


def stitch_pair(first, second, overlap, side):
    """Stitch an already aligned image pair; side refers to the first image."""
    if first.ndim != 2 or second.ndim != 2 or first.shape != second.shape:
        raise ValueError("The stitching pair must have matching 2D shapes!")
    if side not in (0, 1):
        raise ValueError("The overlap side must be left (0) or right (1)!")
    if not 0 <= overlap <= first.shape[1] or int(overlap) != overlap:
        raise ValueError("Overlap must be a whole number of pixels between "
                         "zero and the image width!")
    if overlap == 0:
        return np.hstack((first, second) if side == 1 else (second, first))
    return conv.stitch_image(first, second, int(overlap), side, norm=False)


def split_paths(text):
    """Paths of a ';'-separated list, empty entries removed."""
    return [p.strip() for p in str(text).split(";") if p.strip()]


def flat_assignment(num_scans, num_flats):
    """Flat index of each scan: consecutive scans share a flat equally,
    e.g. 12 scans and 3 flats -> scans 0-3 use flat 0, 4-7 flat 1, ..."""
    if num_flats < 1 or num_scans < 1:
        raise ValueError("At least one scan and one flat are required!")
    if num_scans % num_flats:
        raise ValueError(f"{num_scans} scans can't be shared equally by "
                         f"{num_flats} flats: the number of scans must be "
                         f"a multiple of the number of flats!")
    group = num_scans // num_flats
    return [scan // group for scan in range(num_scans)]


def fill_unaligned(info):
    """Copy of grid stitching info (rows, cols, 2) where unaligned pairs,
    still (overlap, side) = (0, 0), get overlap 0 and the side of the pairs
    already aligned: the majority side of their row, else of their column,
    else of all aligned pairs, else 1 (image 2 right of, or below, image 1)."""
    info = np.array(info, dtype=float)
    sides = info[..., 1]
    aligned = (info[..., 0] != 0) | (sides != 0)

    def majority(values):
        return None if values.size == 0 else int(2 * values.sum() >= values.size)

    default = majority(sides[aligned])
    for row, col in zip(*np.nonzero(~aligned)):
        side = majority(sides[row][aligned[row]])
        if side is None:
            side = majority(sides[:, col][aligned[:, col]])
        if side is None:
            side = 1 if default is None else default
        info[row, col] = (0, side)
    return info


def find_overlap(mat1, mat2, win_width, side=None, denoise=True, norm=False,
                 use_overlap=False):
    """Overlap (pixels, 2 decimals) and side between two images, side
    relative to mat1 (0: left, 1: right), with algotom
    prep.calculation.find_overlap."""
    mat1 = np.asarray(mat1, dtype=np.float32)
    mat2 = np.asarray(mat2, dtype=np.float32)
    if mat1.shape != mat2.shape:
        raise ValueError("The two images must have the same shape!")
    if not 2 <= win_width < mat1.shape[1]:
        raise ValueError(f"The window width must be between 2 and "
                         f"{mat1.shape[1] - 1} pixels!")
    overlap, side, position = calc.find_overlap(
        mat1, mat2, int(win_width), side=side, denoise=denoise, norm=norm,
        use_overlap=use_overlap)
    return round(float(overlap), 2), int(side), float(position)


def format_overlap(overlap):
    """Overlap with at most 2 decimals: 12, 12.5, 12.34."""
    return f"{float(overlap):.2f}".rstrip("0").rstrip(".")


def stitch_chain(mats, overlaps):
    """Stitch images one after another (algotom stitch_image_multiple without
    normalization); overlaps[i] = (overlap, side) between the result so far
    and mats[i + 1]. Overlap 0 joins without blending."""
    if len(overlaps) != len(mats) - 1:
        raise ValueError("One (overlap, side) is needed per pair of images!")
    result = np.asarray(mats[0], dtype=np.float32)
    for mat, (overlap, side) in zip(mats[1:], overlaps):
        mat = np.asarray(mat, dtype=np.float32)
        overlap, side = float(overlap), int(side)
        if side not in (0, 1):
            raise ValueError("The overlap side must be left (0) or right (1)!")
        if result.shape[0] != mat.shape[0]:
            raise ValueError("Images stitched side by side must have the same "
                             "height!")
        if not 0 <= overlap <= min(result.shape[1], mat.shape[1]):
            raise ValueError(f"Overlap {overlap} is larger than an image!")
        if overlap < 1:
            # Below one pixel: joined without blending
            result = np.hstack((result, mat) if side == 1 else (mat, result))
        else:
            result = conv.stitch_image(result, mat, overlap, side, norm=False)
    return np.asarray(result, dtype=np.float32)


def pad_to_width(mats):
    """Pad images on the right (edge values) to the largest width."""
    width = max(mat.shape[1] for mat in mats)
    return [np.pad(mat, ((0, 0), (0, width - mat.shape[1])), mode="edge")
            for mat in mats]


def stitch_grid_rows(images, ncols, h_info, rows):
    """Stitched images of the given grid rows (cells stitched left to right
    with h_info[row] = [(overlap, side), ...])."""
    out = []
    for row in rows:
        cells = images[row * ncols:(row + 1) * ncols]
        out.append(np.asarray(cells[0], np.float32) if ncols == 1 else
                   stitch_chain(cells, h_info[row]))
    return out


def rows_as_columns(rows):
    """Stitched rows padded to a common width and rotated 90 degrees
    counterclockwise, so they can be stitched left to right (top row on the
    left)."""
    return [np.ascontiguousarray(np.rot90(row)) for row in pad_to_width(rows)]


def stitch_grid(images, nrows, ncols, h_info, v_info):
    """Mosaic of a grid scan: the cells of each row are stitched first
    (h_info, shape (nrows, ncols - 1, 2)), then the stitched rows, top to
    bottom (v_info, shape (nrows - 1, 2), in the view rotated by 90 degrees);
    each (overlap, side) with side 0 = left, 1 = right."""
    rows = stitch_grid_rows(images, ncols, h_info, range(nrows))
    if nrows == 1:
        return rows[0]
    mat = stitch_chain(rows_as_columns(rows), v_info)
    return np.ascontiguousarray(np.rot90(mat, -1))


def save_tif(file_path, mat):
    """Save a 2D array as a 32-bit tif."""
    folder = os.path.dirname(file_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    Image.fromarray(np.asarray(mat, dtype=np.float32)).save(file_path)


def log_scale(mat):
    """Log of an image, non-positive values clipped to the smallest positive
    value."""
    mat = np.asarray(mat, dtype=np.float32)
    positive = mat[mat > 0]
    floor = float(positive.min()) if positive.size else 1.0
    return np.log(np.clip(mat, floor, None))


def contrast_scale(mat, low, high, scale="linear"):
    """Normalize contrast limits to [0, 1], then apply a display-only curve.

    Sigmoid uses gain 10 and midpoint 0.5, with normalized endpoints.
    Asinh uses a softening factor of 0.1.
    """
    if scale not in ("linear", "sigmoid", "asinh"):
        raise ValueError(f"Unsupported contrast scale: {scale}")
    if not np.isfinite((low, high)).all() or high <= low:
        raise ValueError("Contrast limits must be finite and Min < Max!")
    data = np.clip((np.asarray(mat, dtype=np.float64) - low) / (high - low),
                   0, 1)
    if scale == "sigmoid":
        lower = 1.0 / (1.0 + np.exp(5.0))
        upper = 1.0 / (1.0 + np.exp(-5.0))
        data = (1.0 / (1.0 + np.exp(10.0 * (0.5 - data))) - lower) / \
            (upper - lower)
    elif scale == "asinh":
        data = np.arcsinh(10.0 * data) / np.arcsinh(10.0)
    return np.asarray(data, dtype=np.float32)


def read_references(data, inputs, method="mean", cancel_event=None,
                    progress=None, kinds=("flat", "dark")):
    """Requested averaged references: {kind: (image, source)}.
    inputs = {kind: (path, hdf_key)}; an empty path uses the images of the
    data given by the image key. A missing flat raises an error; a missing
    dark defaults to projection-sized zeros."""
    out = {}
    for kind in kinds:
        path, key = inputs.get(kind, ("", ""))
        label = f"{kind} field"
        if path:
            mat = load_reference(path, key, method, data.stack.shape[1:],
                                 cancel_event, progress, label)
            source = os.path.basename(path) + (f"::{key}" if key and
                                               path.lower().endswith(HDF_EXT)
                                               else "")
        elif data.has_internal(kind):
            mat = data.internal_reference(kind, method, cancel_event,
                                          progress)
            num = len(data.flat_idx if kind == "flat" else data.dark_idx)
            source = f"{num} images of the data (image key)"
        else:
            if kind == "flat":
                raise ValueError("Please provide a flat field to load!")
            shape = data.stack.shape[1:]
            mat = np.zeros(shape, dtype=np.float32)
            source = "default: zeros"
        out[kind] = (mat, source)
    return out


# ---------------------------------------------------------------------------
# Results of running scripts (read while they are written)
# ---------------------------------------------------------------------------



def open_hdf(file_path):
    """HDF file opened for reading; a file left flagged as open for write
    (its writer was killed, or still writes it in SWMR mode) is opened in
    SWMR read mode."""
    try:
        return h5py.File(file_path, "r")
    except OSError as error:
        if "open for write" not in str(error):
            raise
    return h5py.File(file_path, "r", swmr=True)


def open_hdf_swmr(file_path):
    """HDF file opened for reading while another process writes it in SWMR
    mode (plain read mode for files not written in SWMR mode); not locked
    on Windows (see recon_core.HDF_LOCKING): keep it open briefly."""
    from algotomgui.lib.recon_core import open_hdf_unlocked
    try:
        return open_hdf_unlocked(file_path, "r", swmr=True)
    except (OSError, ValueError):
        return open_hdf_unlocked(file_path, "r")


def run_progress(run_folder, fmt, hdf_name="reconstruction.hdf",
                 index_key="entry/data/slice_index", tif_prefix="rec_"):
    """Detector rows of the slices already saved in a run folder, in the
    order of processing: <tif_prefix>#####.tif files (tif), or the written
    rows of the slice index of the HDF file, read in SWMR mode (hdf)."""
    if fmt == "tif":
        try:
            names = os.listdir(run_folder)
        except OSError:
            return []
        pattern = re.compile(rf"^{re.escape(tif_prefix)}(\d+)\.tif$")
        rows = [int(m.group(1)) for m in map(pattern.match, names) if m]
        return sorted(rows)
    path = os.path.join(run_folder, hdf_name)
    if not os.path.isfile(path):
        return []
    with open_hdf_swmr(path) as file:
        if index_key not in file:
            return []
        dataset = file[index_key]
        dataset.refresh()
        rows = np.asarray(dataset[()])
    # Slices are written in order: the written ones come first
    written = rows >= 0
    count = len(rows) if written.all() else int(np.argmin(written))
    return [int(v) for v in rows[:count]]


def read_run_slice(run_folder, fmt, number, row, hdf_name="reconstruction.hdf",
                   data_key="entry/data/data", tif_prefix="rec_"):
    """Slice 'number' (detector row 'row') of a run folder, also while the
    script writes it."""
    if fmt == "tif":
        return read_image(os.path.join(run_folder,
                                       f"{tif_prefix}{row:05d}.tif"))
    with open_hdf_swmr(os.path.join(run_folder, hdf_name)) as file:
        dataset = file[data_key]
        dataset.refresh()
        return np.asarray(dataset[number], dtype=np.float32)
