"""
Processing core of the workflows (reconstruction, center finding, tuning,
vertical slices, data reduction).

Only the standard library, numpy, h5py and algotom: generated scripts include
a copy of it. Keep it free of GUI imports.
"""

import os
import re
import json
import time
import warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import scipy.ndimage as ndimage
import h5py
from PIL import Image
import algotom.io.loadersaver as losa
import algotom.prep.correction as corr
import algotom.prep.removal as remo
import algotom.prep.calculation as calc
import algotom.prep.filtering as filt
import algotom.prep.conversion as conv
import algotom.rec.reconstruction as rec
import algotom.rec.vertrec as vrec
import algotom.post.postprocessing as post
import algotom.util.utility as util

HDF_EXT = (".hdf", ".h5", ".hdf5", ".nxs")
TIF_EXT = (".tif", ".tiff")
IMAGE_KEY_NAMES = ("image_key", "imagekey", "image_type")
# NeXus NXtomo image keys
PROJECTION_KEY, FLAT_KEY, DARK_KEY = 0, 1, 2
# standard: 180-degree scan; 360: half-acquisition scan (360 degrees, offset
# rotation axis)
SCAN_TYPES = ("standard", "360")
# Angle downsampling: every n-th projection, or the mean of n
ANGLE_METHODS = ("skip", "binning")
# Ring removal methods: algotom prep.removal function and its parameters with
# their defaults (whose types are the parameters' types)
RING_METHODS = {
    "All stripe": ("remove_all_stripe",
                   {"snr": 3.0, "la_size": 51, "sm_size": 21,
                    "drop_ratio": 0.1, "dim": 1}),
    "Sorting": ("remove_stripe_based_sorting", {"size": 21, "dim": 1}),
    "Filtering": ("remove_stripe_based_filtering",
                  {"sigma": 3.0, "size": 21, "dim": 1, "sort": True}),
    "Fitting": ("remove_stripe_based_fitting",
                {"order": 2, "sigma": 10.0, "sort": False, "num_chunk": 1}),
    "Normalization": ("remove_stripe_based_normalization",
                      {"sigma": 15.0, "num_chunk": 1, "sort": True}),
    "Regularization": ("remove_stripe_based_regularization",
                       {"alpha": 0.0005, "num_chunk": 1, "apply_log": True,
                        "sort": True}),
    "Wavelet-FFT": ("remove_stripe_based_wavelet_fft",
                    {"level": 5, "size": 1.0, "wavelet_name": "db9",
                     "window_name": "gaussian", "sort": False}),
    "FFT": ("remove_stripe_based_fft",
            {"u": 20, "n": 8, "v": 1, "sort": False}),
    "Large stripe": ("remove_large_stripe",
                     {"snr": 3.0, "size": 51, "drop_ratio": 0.1,
                      "norm": True}),
    "Dead stripe": ("remove_dead_stripe",
                    {"snr": 3.0, "size": 51, "residual": True,
                     "smooth_strength": 10}),
    "Interpolation": ("remove_stripe_based_interpolation",
                      {"snr": 3.0, "size": 51, "drop_ratio": 0.1,
                       "norm": True, "kind": "linear"}),
    "2D filtering-sorting": ("remove_stripe_based_2d_filtering_sorting",
                             {"sigma": 3.0, "size": 21, "dim": 1}),
}
# Allowed values of parameters with a fixed set of options
RING_CHOICES = {"dim": (1, 2), "window_name": ("gaussian", "butter"),
                "kind": ("linear", "cubic", "quintic")}
# Phase filter (algotom prep.filtering.fresnel_filter on sinograms, dim=1)
PHASE_DEFAULTS = {"enable": False, "ratio": 100.0, "pad": 150,
                  "apply_log": True}
# Reconstruction methods and the package they need (None: algotom only)
RECON_METHODS = {"FBP": None, "BPF": None, "DFI": None, "Gridrec": "tomopy",
                 "SIRT": "astra", "CGLS": "astra"}
# Iterative methods (astra-toolbox through algotom astra_reconstruction):
# number of iterations by default
ITERATIVE_DEFAULTS = {"SIRT": 100, "CGLS": 20}
RECON_FORMATS = ("hdf", "tif")
# Smoothing filters of the reconstruction methods (algotom; Gridrec: tomopy)
WINDOW_FILTERS = ("hann", "bartlett", "blackman", "hamming", "nuttall",
                  "parzen", "triang", "none")
RECON_FILTERS = {"FBP": WINDOW_FILTERS, "BPF": WINDOW_FILTERS,
                 "DFI": WINDOW_FILTERS,
                 "Gridrec": ("shepp", "cosine", "hann", "hamming", "ramlak",
                             "parzen", "butterworth", "none")}
# Defaults of algotom (fbp/dfi_reconstruction) and tomopy (gridrec)
RECON_FILTER_DEFAULTS = {"FBP": "hann", "BPF": "hann", "DFI": "hann",
                         "Gridrec": "shepp"}
FEW_SLICES_PREFIX = "few_slices_"
TUNING_PREFIX = "parameter_tuning_"
FULL_PREFIX = "full_reconstruction_"
FULL_HDF_NAME = "full_reconstruction.hdf"
VERTICAL_PREFIX = "vertical_slices_"
VERTICAL_HDF_NAME = "vertical_slices.hdf"
# Temporary folder (in the run folder) of the preprocessed projections of
# the vertical slice reconstruction; deleted after the run
VERTICAL_TMP_FOLDER = "tmp_"
VERTICAL_TMP_NAME = "preprocessed.hdf"
VERTICAL_RAMP_FILTERS = ("after", "before", "none")
REDUCTION_PREFIX = "data_reduction_"
# Temporary folder (in the run folder) of the downsampled data to reslice;
# deleted after each dataset
REDUCTION_TMP_FOLDER = "tmp_"
REDUCTION_FORMATS = ("tif", "hdf", "mhd")
# Options of the MHD output (export_hdf_to_mhd)
MHD_DEFAULTS = {"nbit": 16, "spacing": [1.0, 1.0, 1.0], "block_size": 8,
                "skip": 10}
REDUCTION_NBITS = (8, 16, 32)
TUNING_HDF_NAME = "tuning.hdf"
TUNING_VALUES_KEY = "entry/data/values"
CENTER_PREFIX = "find_center_"
CENTER_HDF_NAME = "find_center.hdf"
CENTER_KEY = "entry/data/centers"
RECON_HDF_NAME = "reconstruction.hdf"
SINO_HDF_NAME = "sinograms.hdf"
RECON_DATA_KEY = "entry/data/data"
RECON_INDEX_KEY = "entry/data/slice_index"
RECON_PARAMS_KEY = "entry/parameters"
RECON_PARAMS_JSON = "parameters.json"
# Windows file locks are mandatory: a reader's lock makes the SWMR writer of
# another process fail. Used only for the SWMR outputs and their live reads.
HDF_LOCKING = False if os.name == "nt" else None


def open_hdf_unlocked(path, mode, **kwargs):
    """h5py.File without file locking on Windows. HDF5 refuses to open a
    file already open in this process with another locking setting: the
    default one is then used."""
    if HDF_LOCKING is not None:
        try:
            return h5py.File(path, mode, locking=HDF_LOCKING, **kwargs)
        except OSError as error:
            if "locking flag" not in str(error):
                raise
    return h5py.File(path, mode, **kwargs)


class Cancelled(Exception):
    """Raised when a run is cancelled."""


GPU_ERROR_MESSAGE = (
    "GPU reconstruction failed: the NVIDIA driver could not be used by "
    "numba.\n"
    "To fix:\n"
    " - uncheck \"Use GPU\" in the reconstruction step to run on the CPU, "
    "or\n"
    " - update the NVIDIA driver, or the CUDA version used by numba, so "
    "that they are compatible.")
# Exit codes of a crash in native code (e.g. in the NVIDIA driver): Linux
# SIGSEGV; Windows access violation (0xC0000005, unsigned and signed)
CRASH_CODES = (-11, 139, 3221225477, -1073741819)


class GpuError(RuntimeError):
    """A GPU reconstruction failed (e.g. a driver not compatible with
    numba): str() is the message on one line (run records, job status),
    full_message() the message to print."""

    def __init__(self, cause):
        self.cause = f"{type(cause).__name__}: {cause}".strip()
        super().__init__(" ".join(line.strip() for line in
                                  GPU_ERROR_MESSAGE.splitlines()))

    def full_message(self):
        return f"{GPU_ERROR_MESSAGE}\n(Cause: {self.cause})"


def run_on_gpu(func, *args, **kwargs):
    """func(*args, **kwargs) on the GPU: any error becomes a GpuError (a
    short message instead of the traceback of numba/the driver)."""
    try:
        from numba.core.errors import NumbaPerformanceWarning
        warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)
    except Exception:
        pass
    try:
        return func(*args, **kwargs)
    except (Cancelled, KeyboardInterrupt, MemoryError):
        raise
    except Exception as error:
        raise GpuError(error) from None


def gpu_requested(params):
    """True if a run of these parameters uses the GPU (FBP, BPF or the
    vertical back-projection with Use GPU)."""
    if params.get("method") == "vertical":
        return bool((params.get("vertical") or {}).get("gpu"))
    recon = params.get("reconstruction") or {}
    return bool(recon.get("gpu")) and recon.get("enable", True) and \
        recon.get("method") in ("FBP", "BPF", "Vertical")


def gpu_failure(log_text, returncode=None, params=None):
    """The GPU message of a failed run, or None: the run reported a
    GpuError, or crashed (CRASH_CODES) while using the GPU."""
    if GPU_ERROR_MESSAGE.splitlines()[0] in (log_text or ""):
        return GPU_ERROR_MESSAGE
    if returncode in CRASH_CODES and params and gpu_requested(params):
        first, rest = GPU_ERROR_MESSAGE.split("\n", 1)
        return ("The script crashed, probably because the NVIDIA driver "
                "could not be used by numba.\n" + rest)
    return None


def check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise Cancelled("Cancelled!")


def report(progress, text):
    if progress is not None:
        progress(text)


def algotom_version():
    try:
        from importlib.metadata import version
        return version("algotom")
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def ring_params(method, values):
    """Parameters of a ring removal method, cast to the types of the
    defaults."""
    if method not in RING_METHODS:
        raise ValueError(f"Unknown ring removal method: {method}")
    out = {}
    for name, default in RING_METHODS[method][1].items():
        value = values.get(name, default)
        if isinstance(default, bool):
            if isinstance(value, str):
                value = value.strip().lower() in ("true", "1", "yes")
            out[name] = bool(value)
            continue
        if isinstance(default, str):
            value = str(value).strip()
            if not value:
                raise ValueError(f"{method}: '{name}' is empty!")
        else:
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{method}: '{name}' must be a number!")
            if isinstance(default, int):
                if value != int(value):
                    raise ValueError(f"{method}: '{name}' must be an "
                                     f"integer!")
                value = int(value)
        if name == "wavelet_name":
            import pywt
            if value not in pywt.wavelist(kind="discrete"):
                raise ValueError(f"{method}: unknown wavelet '{value}' "
                                 f"(see pywt.wavelist(kind='discrete'))!")
        if name in RING_CHOICES and value not in RING_CHOICES[name]:
            raise ValueError(f"{method}: '{name}' must be one of "
                             f"{', '.join(map(str, RING_CHOICES[name]))}!")
        out[name] = value
    return out


def distortion_params(values):
    """Distortion correction parameters (algotom polynomial backward
    model): enable, xcenter, ycenter and the coefficients."""
    values = values or {}
    out = {"enable": bool(values.get("enable", False))}
    try:
        out["xcenter"] = float(values.get("xcenter", 0.0))
        out["ycenter"] = float(values.get("ycenter", 0.0))
        out["coefficients"] = [float(v) for v in
                               values.get("coefficients", [])]
    except (TypeError, ValueError):
        raise ValueError("Distortion correction: the centers and the "
                         "coefficients must be numbers!")
    if out["enable"] and not out["coefficients"]:
        raise ValueError("Distortion correction: please give the "
                         "polynomial coefficients!")
    return out


def fix_zero_rows(slab):
    """Projections with an all-zero row (missing data) take the row of the
    previous projection (the next one for the first), as the algotom full
    reconstruction scripts do (fix_sinogram)."""
    zero = ~np.any(slab, axis=2)
    for proj, row in zip(*np.nonzero(zero)):
        other = proj - 1 if proj > 0 else min(proj + 1, slab.shape[0] - 1)
        slab[proj, row] = slab[other, row]
    return slab


class RowBlock:
    """Rows b0:b1 (full width) of the projections used, seen as the 3D
    dataset (projections, height, width) by algotom unwarp_sinogram, which
    reads data[index, y0:y1, :] with y0:y1 within b0:b1."""

    def __init__(self, block, b0, height):
        self.block = block
        self.b0 = b0
        self.shape = (block.shape[0], height, block.shape[2])
        self.ndim = 3

    def __getitem__(self, key):
        index, rows, cols = key
        return self.block[index, rows.start - self.b0:rows.stop - self.b0,
                          cols]


def distorted_rows(rows, height, width, xcenter, ycenter, coefficients):
    """Range (start, stop) of the raw rows read by unwarp_sinogram for the
    corrected rows given (same formula as algotom)."""
    xu = np.arange(0, width) - xcenter
    low, high = height, 0
    for row in rows:
        yu = row - ycenter
        ru = np.sqrt(xu ** 2 + yu ** 2)
        factor = np.sum(np.asarray([c * ru ** i for i, c in
                                    enumerate(coefficients)]), axis=0)
        yd = np.clip(ycenter + factor * yu, 0, height - 1)
        low = min(low, int(np.floor(np.amin(yd))))
        high = max(high, int(np.ceil(np.amax(yd))) + 1)
    return max(low, 0), min(high, height)


def phase_params(values):
    """Phase filter parameters, cast and checked."""
    out = dict(PHASE_DEFAULTS)
    out.update({k: v for k, v in values.items() if k in PHASE_DEFAULTS})
    out["enable"] = bool(out["enable"])
    out["apply_log"] = bool(out["apply_log"])
    try:
        out["ratio"] = float(out["ratio"])
        out["pad"] = int(out["pad"])
    except (TypeError, ValueError):
        raise ValueError("Phase filter: the ratio and the padding must be "
                         "numbers!")
    if out["enable"] and out["ratio"] <= 0:
        raise ValueError("The phase filter ratio must be positive!")
    if out["pad"] < 0:
        raise ValueError("The phase filter padding must be positive or "
                         "zero!")
    return out


def slice_indices(start, stop, step, height):
    """Detector rows to reconstruct: start to stop (included, -1 = last
    row), every step rows."""
    if height < 1:
        raise ValueError("The data has no rows!")
    if step < 1:
        raise ValueError("The slice step must be at least 1!")
    stop = height - 1 if stop < 0 or stop > height - 1 else stop
    if not 0 <= start <= stop:
        raise ValueError(f"The start slice must be between 0 and {stop}!")
    return list(range(start, stop + 1, step))


def center_row(params, height):
    """Row used to find the center: center/sinogram_index, or the middle of
    the slice range if it is -1 (or missing)."""
    index = int(params["center"].get("sinogram_index", -1))
    if index >= 0:
        if index >= height:
            raise ValueError(f"The sinogram index of the center must be "
                             f"smaller than the image height ({height})!")
        return index
    slices = params["slices"]
    indices = slice_indices(int(slices["start"]), int(slices["stop"]),
                            int(slices.get("step", 1)), height)
    return (indices[-1] - indices[0]) // 2 + indices[0]


def output_name_of(data_path):
    """Output folder name of a tomography input: the name of its folder."""
    path = os.path.abspath(data_path)
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    return os.path.basename(os.path.normpath(folder)) or "reconstruction"


def new_run_folder(base_folder, name, prefix=FEW_SLICES_PREFIX):
    """Create and return base_folder/name/<prefix>###, numbered after the
    existing runs, so earlier results are never overwritten."""
    parent = os.path.join(base_folder, name)
    os.makedirs(parent, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    numbers = [int(m.group(1)) for m in
               (pattern.match(n) for n in os.listdir(parent)) if m]
    number = max(numbers, default=0) + 1
    while True:
        folder = os.path.join(parent, f"{prefix}{number:03d}")
        try:
            os.makedirs(folder)
            return folder
        except FileExistsError:
            number += 1


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def read_image_keys(entry, num_images):
    """Image keys given by the inputs ({"path", "key"}: the read rule's
    image key, e.g. in a Diamond Light Source .nxs file), or None."""
    if not entry or not entry.get("path") or not entry.get("key"):
        return None
    with h5py.File(entry["path"], "r") as file:
        keys = np.asarray(file[entry["key"]][()]).ravel()
    if len(keys) != num_images:
        raise ValueError(f"The image key has {len(keys)} values for "
                         f"{num_images} images!")
    return np.round(keys).astype(int)


def find_image_keys(file_path, num_images):
    """Image keys (0: projection, 1: flat, 2: dark) of an HDF file with
    projections, flats and darks in one dataset, or None."""
    found = []

    def visit(name, obj):
        last = name.rpartition("/")[2].lower()
        if isinstance(obj, h5py.Dataset) and obj.ndim == 1 and \
                any(k in last for k in IMAGE_KEY_NAMES):
            found.append(name)

    with h5py.File(file_path, "r") as file:
        file.visititems(visit)
        for name in found:
            keys = np.asarray(file[name][()])
            if len(keys) == num_images and \
                    np.issubdtype(keys.dtype, np.number):
                return np.round(keys).astype(int)
    return None


def index_range(entry, size, label):
    """Indices start:stop (stop excluded, as in Python and HDF slicing;
    -1: to the end) of an input with 'size' frames (images, tif files or
    angles)."""
    start = int(entry.get("start", 0))
    stop = int(entry.get("stop", -1))
    stop = size if stop < 0 else stop
    if not 0 <= start < stop <= size:
        raise ValueError(f"{label}: start {start} and stop {stop} must "
                         f"satisfy 0 <= start < stop <= {size}!")
    return np.arange(start, stop)


def average_frames(dataset, indices, method, label, cancel_event=None):
    """Mean or median of frames of a 3D dataset (read in chunks for the
    mean)."""
    indices = np.asarray(indices, dtype=int)
    if len(indices) == 0:
        raise ValueError(f"No {label} images to average!")
    if method == "median":
        return np.median(np.asarray(dataset[indices.tolist()],
                                    dtype=np.float32), axis=0)
    total = 0.0
    for start in range(0, len(indices), 20):
        check_cancel(cancel_event)
        sub = indices[start:start + 20].tolist()
        total = total + np.sum(np.asarray(dataset[sub], dtype=np.float64),
                               axis=0)
    return np.float32(total / len(indices))


def load_reference(path, key, method="mean", label="flat field",
                   cancel_event=None, entry=None):
    """Averaged flat or dark field from an HDF dataset (2D or 3D), a tif
    file or a folder of tif files; entry: the input, with the start and
    stop indices of the images to average (e.g. the flat images of a file
    holding projections, flats and darks)."""
    entry = entry or {}
    lower = path.lower()
    if os.path.isfile(path) and lower.endswith(HDF_EXT):
        if not key:
            raise ValueError(f"Please provide the HDF key of the {label}!")
        with h5py.File(path, "r") as file:
            if key not in file:
                raise ValueError(f"No dataset '{key}' in {path}")
            dataset = file[key]
            if dataset.ndim == 2:
                return np.asarray(dataset[()], dtype=np.float32)
            if dataset.ndim != 3:
                raise ValueError(f"The {label} must be a 2D or 3D dataset!")
            indices = index_range(entry, dataset.shape[0], label)
            return average_frames(dataset, indices, method, label,
                                  cancel_event)
    if os.path.isfile(path) and lower.endswith(TIF_EXT):
        return np.asarray(losa.load_image(path), dtype=np.float32)
    if os.path.isdir(path):
        files = tif_files_of(path)
        if not files:
            raise ValueError(f"No tif file in: {path}")
        files = [files[i] for i in index_range(entry, len(files), label)]
        stack = np.asarray([losa.load_image(f) for f in files],
                           dtype=np.float32)
        return np.median(stack, axis=0) if method == "median" \
            else np.mean(stack, axis=0)
    raise ValueError(f"Can't read the {label}: {path}")


def read_angles(path, key):
    """Rotation angles (degrees, 1D) of a metadata HDF/nxs or JSON file."""
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as file:
            node = json.load(file)
        parts = [p for p in key.strip("/").split("/") if p]
        # "list": the root list (name given by utilities.json_number_lists)
        if isinstance(node, list) and parts == ["list"]:
            parts = []
        for part in parts:
            node = node[int(part)] if isinstance(node, list) else node[part]
        return np.asarray(node, dtype=np.float64).ravel()
    with h5py.File(path, "r") as file:
        if key not in file:
            raise ValueError(f"No dataset '{key}' in {path}")
        return np.asarray(file[key][()], dtype=np.float64).ravel()


def tif_files_of(folder):
    """Tif files of a folder, in natural order (img_2 before img_10)."""
    def key(name):
        return [int(t) if t.isdigit() else t.lower()
                for t in re.split(r"(\d+)", name)]

    names = sorted((n for n in os.listdir(folder)
                    if n.lower().endswith(TIF_EXT)), key=key)
    if not names:
        raise ValueError(f"No tif file in: {folder}")
    return [os.path.join(folder, n) for n in names]


def bin_image(mat, size):
    """Mean of size x size blocks of a 2D image (edges not filling a block
    are dropped)."""
    if size == 1:
        return mat
    height = (mat.shape[0] // size) * size
    width = (mat.shape[1] // size) * size
    return np.float32(mat[:height, :width].reshape(
        height // size, size, width // size, size).mean(axis=(1, 3)))


class Source:
    """Opened inputs of a reconstruction: the projections (an HDF dataset
    opened as a stream: only the requested rows are read), their angles,
    the averaged flat and dark fields, the cropped columns and the binning
    (downsampling factor and angle skip)."""

    def __init__(self, params, progress=None, cancel_event=None):
        inputs = params["inputs"]
        path = inputs["data"]["path"]
        self.file = self.dataset = self.tif_files = None
        if os.path.isfile(path) and path.lower().endswith(TIF_EXT):
            path = os.path.dirname(path)
        if os.path.isdir(path):
            report(progress, f"Opening the tif files of {path}")
            self.tif_files = tif_files_of(path)
            if not self.tif_files:
                raise ValueError(f"No tif file in: {path}")
        elif os.path.isfile(path) and path.lower().endswith(HDF_EXT):
            report(progress, f"Opening {path}")
            self.file = h5py.File(path, "r")
        else:
            raise ValueError(f"The tomography data must be an HDF/nxs file "
                             f"or a folder of tif files: {path}")
        try:
            self.open(params, progress, cancel_event)
        except BaseException:
            self.close()
            raise

    def open(self, params, progress, cancel_event):
        inputs = params["inputs"]
        if self.tif_files is not None:
            with Image.open(self.tif_files[0]) as image:
                width, height = image.size
            self.shape = (len(self.tif_files), height, width)
            image_keys = None
        else:
            key = inputs["data"]["key"]
            if key not in self.file or self.file[key].ndim != 3:
                raise ValueError(f"'{key}' must be a 3D dataset of the "
                                 f"projections!")
            self.dataset = self.file[key]
            self.shape = tuple(self.dataset.shape)
            image_keys = read_image_keys(
                inputs["data"].get("image_key"), self.shape[0])
            if image_keys is None:
                image_keys = find_image_keys(self.file.filename,
                                             self.shape[0])
        num, self.height, self.width = self.shape
        self.scan_type = params.get("scan_type", "standard")
        if self.scan_type not in SCAN_TYPES:
            raise ValueError(f"Unknown scan type: {self.scan_type}")
        if image_keys is None:
            all_proj = np.arange(num)
            flat_idx = dark_idx = np.zeros(0, dtype=int)
        else:
            all_proj = np.flatnonzero(image_keys == PROJECTION_KEY)
            flat_idx = np.flatnonzero(image_keys == FLAT_KEY)
            dark_idx = np.flatnonzero(image_keys == DARK_KEY)
        # Projections: those within the start..stop range of the data
        selected = index_range(inputs["data"], num, "Tomography data")
        in_range = np.isin(all_proj, selected)
        proj_idx = all_proj[in_range]
        if len(proj_idx) == 0:
            raise ValueError("No projection between the start and stop "
                             "indices of the tomography data!")
        meta = inputs.get("metadata", {})
        angles = None
        if meta.get("path") and meta.get("angle_key"):
            angles = read_angles(meta["path"], meta["angle_key"])
            angles = angles[index_range(meta, len(angles), "Angles")]
            # Angles of all the frames, of all the projections, of the
            # frames of the data range (cut to the same start..stop, which
            # may include flat/dark frames), or of the projections used
            if len(angles) == num:
                angles = angles[proj_idx]
            elif len(angles) == len(all_proj) != len(proj_idx):
                angles = angles[in_range]
            elif len(angles) == len(selected) != len(proj_idx):
                angles = angles[proj_idx - selected[0]]
            elif len(angles) != len(proj_idx):
                raise ValueError(f"{len(angles)} angles for "
                                 f"{len(proj_idx)} projections!")
        if angles is None:
            total = 360.0 if self.scan_type == "360" else 180.0
            angles = np.linspace(0.0, total, len(proj_idx))
            self.angle_source = f"uniform 0-{total:g} degrees"
        else:
            self.angle_source = "metadata"
        down = params["downsampling"]
        self.binning = int(down["binning"])
        self.angle_skip = int(down["angle_skip"])
        # Angle downsampling: "skip" (every n-th projection) or "binning"
        # (mean of n consecutive projections and their angles)
        self.angle_method = down.get("angle_method", "skip")
        if self.angle_method not in ANGLE_METHODS:
            raise ValueError(f"Unknown angle downsampling method: "
                             f"{self.angle_method}")
        if self.binning < 1 or self.angle_skip < 1:
            raise ValueError("Binning and angle factor must be at least 1!")
        if self.binning > self.height:
            raise ValueError("The binning is larger than the image height!")
        # Start of each group of projections averaged (angle binning)
        self.angle_groups = None
        if self.angle_method == "binning" and self.angle_skip > 1:
            self.proj_idx = proj_idx
            self.angle_groups = np.arange(0, len(proj_idx), self.angle_skip)
            self.angles = np.deg2rad(self.bin_angles(
                np.asarray(angles, dtype=np.float64)))
        else:
            self.proj_idx = proj_idx[::self.angle_skip]
            self.angles = np.deg2rad(angles[::self.angle_skip])
        crop = params["cropping"]
        left, right = int(crop["left"]), int(crop["right"])
        if left < 0 or right < 0 or \
                self.width - left - right < 2 * self.binning + 2:
            raise ValueError(f"Crop left + right is too large for the image "
                             f"width ({self.width})!")
        self.left, self.right = left, self.width - right
        self.distortion = distortion_params(params.get("distortion"))
        self.ffc = params["flat_field"]
        self.flat = self.dark = None
        self.sources = {"flat": "not used", "dark": "not used"}
        if not self.ffc["enable"]:
            return
        method = self.ffc["averaging"]
        for kind, indices in (("flat", flat_idx), ("dark", dark_idx)):
            ref = inputs.get(kind, {})
            if ref.get("path"):
                report(progress, f"Averaging the {kind} field...")
                mat = load_reference(ref["path"], ref.get("key", ""), method,
                                     f"{kind} field", cancel_event, ref)
                source = os.path.basename(ref["path"])
            elif len(indices):
                report(progress, f"Averaging the {kind} images of the "
                                 f"data...")
                mat = average_frames(self.dataset, indices, method, kind,
                                     cancel_event)
                source = f"{len(indices)} images of the data (image key)"
            elif kind == "flat":
                raise ValueError("Please provide a flat field (or disable "
                                 "flat-field correction)!")
            else:
                mat = np.zeros((self.height, self.width), dtype=np.float32)
                source = "zeros"
            if mat.shape != (self.height, self.width):
                raise ValueError(f"The {kind} field has shape {mat.shape}, "
                                 f"the projections "
                                 f"{(self.height, self.width)}!")
            self.sources[kind] = source
            mat = self.unwarp_image(np.float32(mat))
            setattr(self, kind, mat[:, self.left:self.right])

    @property
    def num_proj(self):
        """Projections of the sinograms (after angle downsampling)."""
        return len(self.angles)

    def bin_angles(self, data):
        """Mean of each group of angle_skip consecutive projections (the
        last group may be smaller) along axis 0; unchanged without angle
        binning."""
        if self.angle_groups is None:
            return data
        sizes = np.diff(np.append(self.angle_groups, len(data)))
        sums = np.add.reduceat(data, self.angle_groups, axis=0)
        shape = (len(sizes),) + (1,) * (np.ndim(data) - 1)
        return (sums / sizes.reshape(shape)).astype(data.dtype, copy=False)

    @property
    def unwarp(self):
        return self.distortion["enable"]

    def unwarp_image(self, mat):
        """Distortion-corrected full-size image (algotom
        unwarp_projection), or the image if the correction is off."""
        if not self.unwarp:
            return mat
        dist = self.distortion
        return np.float32(corr.unwarp_projection(
            mat, dist["xcenter"], dist["ycenter"], dist["coefficients"]))

    def rows_of(self, row):
        """Detector rows binned into the slice of a row."""
        start = int(np.clip(row - self.binning // 2, 0,
                            self.height - self.binning))
        return start, start + self.binning

    def sinogram(self, row, cancel_event=None, radius=0):
        """Flat-field corrected, cropped and binned sinogram of a detector
        row, read in one request. With radius > 0, the mean of the
        sinograms of rows row - radius to row + radius (within the
        image)."""
        check_cancel(cancel_event)
        r0, r1 = self.rows_of(row)
        if radius > 0:
            r0 = min(r0, max(row - int(radius), 0))
            r1 = max(r1, min(row + int(radius) + 1, self.height))
        sinogram = self.bin_rows(self.read_slab(r0, r1, cancel_event))
        return self.flat_correct(sinogram, r0, r1)

    def read_slab(self, r0, r1, cancel_event=None):
        """Rows r0:r1 (cropped columns) of the projections used,
        distortion-corrected if enabled, read in one request; with angle
        binning, groups of projections averaged."""
        return self.bin_angles(self.read_raw_slab(r0, r1, cancel_event))

    def read_raw_slab(self, r0, r1, cancel_event=None):
        """read_slab, without angle binning."""
        if not self.unwarp:
            return self.read_rows(r0, r1, self.left, self.right, cancel_event)
        # Distortion correction (algotom unwarp_sinogram) of each row, from
        # the raw rows it needs, read in one request
        dist = self.distortion
        args = (dist["xcenter"], dist["ycenter"], dist["coefficients"])
        b0, b1 = distorted_rows(range(r0, r1), self.height, self.width, *args)
        block = RowBlock(self.read_rows(b0, b1, 0, self.width, cancel_event),
                         b0, self.height)
        slab = np.empty((len(self.proj_idx), r1 - r0,
                         self.right - self.left),
                        dtype=np.float32)
        for num, row in enumerate(range(r0, r1)):
            check_cancel(cancel_event)
            slab[:, num] = corr.unwarp_sinogram(
                block, row, *args)[:, self.left:self.right]
        return slab

    def chunk(self, r0, r1, cancel_event=None):
        """Sinograms of rows r0:r1 (a multiple of the binning) read in one
        request, as in algotom full reconstruction: projections with
        missing (all-zero) rows fixed, binned (rows and columns), then
        flat-field corrected: (projections, (r1 - r0) / binning, width)."""
        # Missing rows fixed before the angle binning
        slab = self.bin_angles(fix_zero_rows(np.asarray(
            self.read_raw_slab(r0, r1, cancel_event), dtype=np.float32)))
        size = self.binning
        # Each slice as a single sinogram (same rounding)
        return np.stack([self.flat_correct(
            self.bin_rows(slab[:, i:i + size]), r0 + i, r0 + i + size)
            for i in range(0, slab.shape[1], size)], axis=1)

    def read_rows(self, r0, r1, left, right, cancel_event=None):
        """Rows r0:r1, columns left:right of the projections used, read in
        one request (HDF) or decoded row by row (tif)."""
        idx = self.proj_idx
        if self.tif_files is not None:
            return self.tif_rows(r0, r1, left, right, cancel_event)
        first, last = int(idx[0]), int(idx[-1])
        steps = np.unique(np.diff(idx)) if len(idx) > 1 else [1]
        if len(steps) == 1:
            return self.dataset[first:last + 1:int(steps[0]), r0:r1,
                                left:right]
        return self.dataset[first:last + 1, r0:r1, left:right][idx - first]

    def tif_rows(self, r0, r1, left, right, cancel_event=None):
        """Rows r0:r1, columns left:right of the projections of a folder of
        tif files: only these rows are decoded from each file."""
        box = (left, r0, right, r1)
        slab = np.empty((len(self.proj_idx), r1 - r0, right - left),
                        dtype=np.float32)
        for num, index in enumerate(self.proj_idx):
            if num % 50 == 0:
                check_cancel(cancel_event)
            with Image.open(self.tif_files[index]) as image:
                rows = np.asarray(image.crop(box), dtype=np.float32)
            slab[num] = rows.mean(axis=-1) if rows.ndim == 3 else rows
        return slab

    # Binning comes before the flat-field correction (after distortion
    # correction and cropping): the flat and dark fields are binned like
    # the data
    def flat_correct(self, sinogram, r0, r1):
        """Flat-field correction of a sinogram binned from rows r0:r1
        (bin_rows), with the flat and dark fields binned the same way."""
        if self.flat is None:
            return np.float32(sinogram)
        flat, dark = (self.bin_rows(ref[np.newaxis, r0:r1])[0]
                      for ref in (self.flat, self.dark))
        return np.float32(corr.flat_field_correction(
            sinogram, flat, dark, ratio=float(self.ffc["ratio"]),
            use_dark=bool(self.ffc["use_dark"])))

    def bin_rows(self, slab):
        """Mean of the rows of a slab (projections, rows, columns), binned
        along the columns: one sinogram."""
        sinogram = slab[:, 0, :] if slab.shape[1] == 1 else \
            np.mean(slab, axis=1)
        if self.binning == 1:
            return np.float32(sinogram)
        size = self.binning
        width = (sinogram.shape[1] // size) * size
        binned = sinogram[:, :width].reshape(sinogram.shape[0],
                                             width // size, size)
        return np.float32(np.mean(binned, axis=2))

    def projection(self, index, cancel_event=None):
        """Projection 'index' (of the projections used): distortion
        corrected, cropped, binned, then flat-field corrected with the flat
        and dark fields binned the same way."""
        check_cancel(cancel_event)
        if not 0 <= index < self.num_proj:
            raise ValueError(f"The projection index must be between 0 and "
                             f"{self.num_proj - 1}!")
        if self.angle_groups is None:
            numbers = [int(self.proj_idx[index])]
        else:
            start = int(self.angle_groups[index])
            numbers = self.proj_idx[start:start + self.angle_skip]
        mat = np.mean([self.raw_projection(int(n)) for n in numbers],
                      axis=0, dtype=np.float32)
        mat = bin_image(np.float32(
            self.unwarp_image(mat)[:, self.left:self.right]), self.binning)
        if self.flat is None:
            return mat
        flat, dark = (bin_image(ref, self.binning)
                      for ref in (self.flat, self.dark))
        return np.float32(corr.flat_field_correction(
            mat, flat, dark, ratio=float(self.ffc["ratio"]),
            use_dark=bool(self.ffc["use_dark"])))

    def raw_projection(self, number):
        """Frame 'number' of the data, as float32."""
        if self.tif_files is not None:
            with Image.open(self.tif_files[number]) as image:
                mat = np.asarray(image, dtype=np.float32)
            return mat.mean(axis=-1) if mat.ndim == 3 else mat
        return np.asarray(self.dataset[number], dtype=np.float32)

    def to_binned(self, center):
        """Center in pixels of the uncropped projection -> pixels of the
        cropped, binned sinogram."""
        return (center - self.left - (self.binning - 1) / 2.0) / self.binning

    def to_full(self, center):
        """Inverse of to_binned."""
        return center * self.binning + self.left + (self.binning - 1) / 2.0

    def close(self):
        if self.file is not None:
            try:
                self.file.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def remove_rings(sinogram, method, values):
    """Ring artifacts removed with an algotom prep.removal method."""
    function = getattr(remo, RING_METHODS[method][0])
    params = ring_params(method, values)
    if method == "Regularization" and params["apply_log"]:
        # The log needs positive intensities
        params["apply_log"] = bool(np.min(sinogram) > 0)
    return function(sinogram, **params)


def preprocess_sinogram(sinogram, params, phase=True):
    """Zinger removal, ring removal (methods applied in order) and phase
    filter of a flat-field corrected sinogram."""
    zinger = params["zinger_removal"]
    if zinger["enable"]:
        sinogram = remo.remove_zinger(sinogram, float(zinger["threshold"]),
                                      int(zinger["size"]))
    for step in params["ring_removal"]:
        sinogram = remove_rings(sinogram, step["method"], step)
    phase_filter = phase_params(params["phase_filter"])
    if phase and phase_filter["enable"]:
        sinogram = filt.fresnel_filter(
            sinogram, phase_filter["ratio"], dim=1, pad=phase_filter["pad"],
            apply_log=phase_filter["apply_log"])
    return np.float32(sinogram)


def center_sinogram(source, row, params, cancel_event=None):
    """Sinogram used to find the center, as in the algotom scripts: flat-
    field corrected (standard scan), plus zinger and ring removal
    (half-acquisition scan). It is the mean of the sinograms within
    center/average_radius rows of the row (0: the row only)."""
    radius = int(params["center"].get("average_radius", 0))
    if radius < 0:
        raise ValueError("The averaging radius must be positive or zero!")
    sinogram = source.sinogram(row, cancel_event, radius)
    if source.scan_type == "360":
        sinogram = preprocess_sinogram(sinogram, params, phase=False)
    return sinogram


def find_center(source, sinogram, params):
    """Center of rotation (pixels of the binned, cropped sinogram):
    find_center_vo on the 180-degree part of a standard scan, or
    find_center_360 for a half-acquisition scan."""
    center = params["center"]
    width = sinogram.shape[1]
    if source.scan_type == "360":
        window = int(center.get("win_width", center.get("search_radius",
                                                         150)))
        win_width = int(np.clip(window // source.binning, 4, width // 2 - 1))
        side = center.get("side")
        return float(calc.find_center_360(
            sinogram, win_width, side=None if side is None else int(side),
            denoise=bool(center.get("denoise", True)),
            norm=bool(center.get("norm", True)),
            use_overlap=bool(center.get("use_overlap", False)))[0])
    radius = max(int(center.get("search_radius", 150)) // source.binning, 4)
    span = np.abs(source.angles - source.angles[0])
    num = int(np.searchsorted(span, np.pi + 1e-6)) if span[-1] > np.pi \
        else len(span)
    # A search close to the edges gives spurious centers
    radius = min(radius, width // 4)
    start = max(width // 2 - radius, 1)
    stop = min(width // 2 + radius, width - 2)
    return float(calc.find_center_vo(
        sinogram[:num], start=start, stop=stop,
        step=float(center.get("step", 0.25)),
        ratio=float(center.get("ratio", 0.5)),
        dsp=bool(center.get("dsp", True))))


# ---------------------------------------------------------------------------
# Manual finding of the center of rotation
# ---------------------------------------------------------------------------
# A projection (or sinogram row) at angle a + 180 degrees, flipped left-right
# and shifted by 'shift' pixels, matches the one at angle a when
# center = (width - 1 + shift) / 2, in pixels of the (cropped, binned) image.

def center_from_shift(width, shift):
    return (width - 1 + shift) / 2.0


def shift_from_center(width, center):
    return 2.0 * center - (width - 1)


def opposite_index(angles, index):
    """Index of the projection 180 degrees from projection 'index' (the
    closest angle, either direction); an error if there's none."""
    angles = np.asarray(angles, dtype=np.float64)
    if len(angles) < 2:
        raise ValueError("At least two projections are needed!")
    step = float(np.median(np.abs(np.diff(angles))))
    best = None
    for target in (angles[index] + np.pi, angles[index] - np.pi):
        number = int(np.argmin(np.abs(angles - target)))
        error = abs(angles[number] - target)
        if best is None or error < best[1]:
            best = (number, error)
    if best[1] > max(1.5 * step, np.deg2rad(0.5)):
        raise ValueError(f"No projection 180 degrees from projection "
                         f"{index} (angle {np.rad2deg(angles[index]):.2f}"
                         f" degrees)!")
    return best[0]


def projection_pair(source, index, cancel_event=None):
    """Projection 'index' and the projection 180 degrees from it, flipped
    left-right: aligned (side by side) at the center of rotation."""
    other = opposite_index(source.angles, index)
    first = source.projection(index, cancel_event)
    second = np.fliplr(source.projection(other, cancel_event))
    return first, np.ascontiguousarray(second), other


def sinogram_pair(sinogram, angles, scan_type):
    """Images aligned at the center of rotation: a standard (180-degree)
    sinogram and its left-right flipped copy, to stack below it (a 360-degree
    sinogram); or the two halves of a half-acquisition (360-degree)
    sinogram, the second flipped, side by side."""
    if scan_type == "360":
        start = opposite_index(angles, 0)
        count = min(start, len(angles) - start)
        first = sinogram[:count]
        second = np.fliplr(sinogram[start:start + count])
    else:
        first, second = sinogram, np.fliplr(sinogram)
    return np.ascontiguousarray(first), np.ascontiguousarray(second)


# Centers of a workflow without a range: the middle of the projection +/-
CENTER_AUTO_RADIUS = 20.0
# Center finding with vertical slices: the default slice is this many pixels
# (of the binned image) from the middle, away from the ring artifacts
VERTICAL_CENTER_OFFSET = 50
# Memory of the slices accumulated in
# one pass over the projections (more centers: more passes)
VERTICAL_CENTER_MEMORY = 2 * 1024 ** 3


def vertical_center_options(params, source):
    """Options of center finding with vertical slices: the slice position
    (pixels of the uncropped, full-size projection; -1: the middle minus
    VERTICAL_CENTER_OFFSET, or the middle if that is out of the image), its
    orientation, the ramp filter, apply_log, GPU, the chunk of projections
    read at a time, masking, and the rows (crop top and bottom)."""
    vert = params.get("vertical", {})
    options = vertical_options(dict(vert, gpu=vert.get("gpu", True)))
    width = (source.right - source.left) // source.binning
    position = int(vert.get("position", -1))
    if position < 0:
        # Away from the middle, where ring artifacts are strongest
        index = width // 2 - VERTICAL_CENTER_OFFSET
        if not 0 <= index < width:
            index = width // 2
    else:
        index = int(round(source.to_binned(position)))
    if not 0 <= index < width:
        raise ValueError("Vertical slice: the position must be within the "
                         "cropped image!")
    crop = params.get("cropping", {})
    height = source.height // source.binning
    top = int(crop.get("top", 0)) // source.binning
    bottom = height - int(crop.get("bottom", 0)) // source.binning
    if bottom - top < 2:
        raise ValueError(f"Crop top + bottom is too large for the image "
                         f"height ({source.height})!")
    options.update(index=index, rows=(top, bottom), width=width,
                   chunk=max(int(vert.get("chunk", 30)), 1),
                   masking=bool(vert.get("masking", True)),
                   position=int(round(source.to_full(index))))
    return options


def vertical_center_slices(source, centers, options, save, progress=None,
                           cancel_event=None):
    """Vertical slices at several centers (pixels of the cropped, binned
    image), as algotom find_center_visual_vertical_slices, without loading
    the data: the projections are read one at a time (HDF dataset or tif
    files), a chunk is preprocessed (log, ramp filter before) once and
    back-projected for all the centers of a pass. save(number, image) is
    called for each slice when its pass is done."""
    top, bottom = options["rows"]
    height, width = bottom - top, options["width"]
    num_proj = source.num_proj
    angles = source.angles
    xlist, ylist = vrec._get_points_single_line(options["index"],
                                                options["alpha"], width)
    ramp = options["ramp_filter"]
    name = options["filter_name"]
    pad = min(int(0.15 * width), 150)
    ramp_before = rec.make_2d_ramp_window(height, width + 2 * pad,
                                          filter_name=name) \
        if ramp == "before" else None
    ramp_after = np.abs(rec.make_2d_ramp_window(
        height, width + 2 * pad, filter_name=name)) \
        if ramp == "after" else None
    gpu = options["gpu"]
    per_pass = max(1, int(VERTICAL_CENTER_MEMORY // (height * width * 4)))
    passes = [list(range(i, min(i + per_pass, len(centers))))
              for i in range(0, len(centers), per_pass)]
    if len(passes) > 1:
        report(progress, f"{len(centers)} centers in {len(passes)} passes "
                         f"over the projections (memory)")
    for number, group in enumerate(passes, 1):
        slices = np.zeros((len(group), height, width), dtype=np.float32)
        t0 = time.monotonic()
        for first in range(0, num_proj, options["chunk"]):
            last = min(first + options["chunk"], num_proj)
            chunk = np.empty((last - first, height, width), dtype=np.float32)
            for i in range(first, last):
                chunk[i - first] = source.projection(
                    i, cancel_event)[top:bottom, :width]
            if options["apply_log"]:
                chunk[chunk <= 0.0] = np.float32(1.0)
                chunk = -np.log(chunk)
            if ramp_before is not None:
                chunk = np.float32(util.parallel_process_slices(
                    chunk, rec.apply_ramp_filter,
                    [ramp_before, name, pad, "edge"], axis=0))
            sub_angles = angles[first:last]
            for k, index in enumerate(group):
                check_cancel(cancel_event)
                args = (chunk, sub_angles, xlist, ylist, centers[index])
                slices[k] += run_on_gpu(
                    vrec.vertical_back_projection_gpu,
                    *args, edge_pad=ramp_before is None) if gpu else \
                    vrec.vertical_back_projection_cpu(
                        *args, edge_pad=ramp_before is None)
            # About 10 messages per pass
            if last == num_proj or (first // options["chunk"]) % max(
                    1, num_proj // options["chunk"] // 10) == 0:
                report(progress, f"Pass {number}/{len(passes)}: projections "
                                 f"{last}/{num_proj} back-projected "
                                 f"({time.monotonic() - t0:.1f} s)")
        for k, index in enumerate(group):
            image = slices[k]
            if ramp_after is not None:
                padded = np.pad(image, ((0, 0), (pad, pad)), mode="edge")
                spectrum = np.fft.fftshift(np.fft.fft(padded), axes=1)
                image = np.real(np.fft.ifft(np.fft.ifftshift(
                    spectrum * ramp_after, axes=1)))[:, pad:pad + width]
            if options["masking"]:
                center = centers[index]
                radius = int(min(center, width - center))
                left = (width - 2 * radius) // 2
                mask = np.pad(np.ones(2 * radius, dtype=np.float32),
                              (left, width - 2 * radius - left))
                image = image * mask[np.newaxis]
            save(index, np.float32(image * np.pi / max(num_proj - 1, 1)))


def center_list(centers, width=None):
    """Centers (pixels of the uncropped projection) of {"start", "stop",
    "step"} (stop included); start/stop None: the middle of the projection
    (width) +/- CENTER_AUTO_RADIUS."""
    if centers.get("start") is None or centers.get("stop") is None:
        if width is None:
            raise ValueError("Centers: give the start and stop!")
        middle = (width - 1) / 2.0
        centers = dict(centers, start=middle - CENTER_AUTO_RADIUS,
                       stop=middle + CENTER_AUTO_RADIUS)
    start, stop = float(centers["start"]), float(centers["stop"])
    step = float(centers["step"])
    if step <= 0 or stop < start:
        raise ValueError("Centers: the step must be positive and stop "
                         "larger than start!")
    values = np.arange(start, stop + step / 2.0, step)
    if len(values) > 500:
        raise ValueError(f"{len(values)} centers: at most 500, increase the "
                         f"step!")
    return [float(c) for c in values]


def run_center_finding(params, progress=print, cancel_event=None):
    """Center finding: a slice (Slice method: a row, reconstructed from its
    sinogram; vertical: a vertical slice) at a range of centers, each saved
    as soon as it is done (find_center.hdf in SWMR mode, or
    rec_#####.tif)."""
    output = params["output"]
    fmt = output.get("format", "hdf")
    if fmt not in RECON_FORMATS:
        raise ValueError(f"Unknown output format: {fmt}")
    run_folder = output.get("run_folder") or new_run_folder(
        output["base_folder"], output_name_of(
            params["inputs"]["data"]["path"]), CENTER_PREFIX)
    os.makedirs(run_folder, exist_ok=True)
    auto = params["centers"].get("start") is None or \
        params["centers"].get("stop") is None
    # Automatic range: known with the width of the data
    centers = [] if auto else center_list(params["centers"])
    record = dict(params, workflow="center_finding", status="running",
                  time=datetime.now().isoformat(timespec="seconds"),
                  centers=centers, format=fmt,
                  output=dict(output, run_folder=run_folder))
    save_record(record, run_folder)
    t_start = time.monotonic()
    source = writer = None
    done = []
    try:
        source = Source(params, progress, cancel_event)
        if auto:
            centers = center_list(params["centers"], source.width)
            record["centers"] = centers
            report(progress, f"Centers {centers[0]:g} to {centers[-1]:g} "
                             f"(the middle of the projections +/- "
                             f"{CENTER_AUTO_RADIUS:g})")
        recon = params["reconstruction"]
        if params.get("method") == "vertical":
            if params.get("scan_type", "standard") != "standard":
                raise ValueError("Vertical slices need a standard "
                                 "(180-degree) scan!")
            options = vertical_center_options(params, source)
            record["slice_index"] = options["position"]
            record["vertical"] = dict(params.get("vertical", {}),
                                      position=options["position"])
            save_record(record, run_folder)
            if fmt == "hdf":
                writer = SwmrWriter(
                    os.path.join(run_folder, CENTER_HDF_NAME),
                    np.arange(len(centers)), record,
                    extra={CENTER_KEY: np.asarray(centers,
                                                  dtype=np.float64)})

            def save(number, image):
                if writer is not None:
                    writer.write(number, image)
                else:
                    save_tif_atomic(os.path.join(
                        run_folder, f"rec_{number:05d}.tif"), image)
                done.append(number)
                report(progress, f"Center {centers[number]:g}: vertical "
                                 f"slice saved. Done {len(done)}/"
                                 f"{len(centers)}")
            report(progress, f"Vertical slice at x = {options['position']} "
                             f"(orientation {options['alpha']:g} degrees), "
                             f"{len(centers)} centers, projections read "
                             f"{options['chunk']} at a time"
                             f"{', GPU' if options['gpu'] else ''}")
            vertical_center_slices(
                source, [source.to_binned(c) for c in centers], options,
                save, progress, cancel_event)
        else:
            index = int(params.get("slice_index", -1))
            if index >= source.height:
                raise ValueError(f"The row must be smaller than the image "
                                 f"height ({source.height})!")
            row = source.height // 2 if index < 0 else index
            record["slice_index"] = int(row)
            save_record(record, run_folder)
            report(progress, f"Sinogram of row {row}, preprocessing...")
            sinogram = source.sinogram(row, cancel_event)
            for step in params.get("ring_removal", []):
                check_cancel(cancel_event)
                sinogram = remove_rings(sinogram, step["method"], step)
            sinogram = np.float32(sinogram)
            if fmt == "hdf":
                writer = SwmrWriter(
                    os.path.join(run_folder, CENTER_HDF_NAME),
                    np.arange(len(centers)), record,
                    extra={CENTER_KEY: np.asarray(centers,
                                                  dtype=np.float64)})
            for number, center in enumerate(centers):
                check_cancel(cancel_event)
                t0 = time.monotonic()
                image = np.float32(reconstruct(
                    sinogram, source.to_binned(center), source.angles,
                    {"reconstruction": recon}, params["scan_type"]))
                if writer is not None:
                    writer.write(number, image)
                else:
                    save_tif_atomic(os.path.join(
                        run_folder, f"rec_{number:05d}.tif"), image)
                done.append(number)
                report(progress, f"Center {center:g}: reconstructed "
                                 f"({recon['method']}) and saved in "
                                 f"{time.monotonic() - t0:.2f} s. Done "
                                 f"{number + 1}/{len(centers)}")
        record["status"] = "completed"
    except (Cancelled, KeyboardInterrupt):
        record["status"] = "cancelled"
        raise
    except Exception as error:
        record["status"] = f"failed: {error}"
        raise
    finally:
        try:
            record["slices_done"] = done
            record["time_cost_s"] = round(time.monotonic() - t_start, 2)
            save_record(record, run_folder)
            if writer is not None:
                writer.finish(record)
        finally:
            if source is not None:
                source.close()
    report(progress, f"Done: {len(centers)} slice(s) in "
                     f"{time.monotonic() - t_start:.1f} s.")
    report(progress, f"Output: {run_folder}")
    return {"run_folder": run_folder, "centers": centers}


def gpu_available():
    """True if an Nvidia GPU can be used by numba (algotom FBP)."""
    try:
        from numba import cuda
        return bool(cuda.is_available())
    except Exception:
        return False


def astra_cuda_available():
    """True if astra-toolbox can use a GPU (built with CUDA, GPU found)."""
    try:
        import astra
        return bool(astra.use_cuda())
    except Exception:
        return False


def recon_options(recon):
    """Options of the reconstruction (algotom): apply_log, ratio (circle
    mask, fraction of the width), the smoothing filter of the method and
    the angle offset (degrees, added to the angles: rotates the slices)."""
    method = recon["method"]
    apply_log = bool(recon.get("apply_log", True))
    try:
        ratio = float(recon.get("ratio", 1.0))
        offset = float(recon.get("angle_offset", 0.0))
    except (TypeError, ValueError):
        raise ValueError("Reconstruction: the ratio and the angle offset "
                         "must be numbers!")
    if not 0.0 < ratio <= 1.0:
        raise ValueError("Reconstruction: the ratio (circle mask) must be "
                         "in (0, 1]!")
    filters = RECON_FILTERS.get(method, ())
    default = RECON_FILTER_DEFAULTS.get(method)
    name = recon.get("filter_name", default)
    # A filter of another method (e.g. a tuned method): the default one
    if name not in filters:
        name = default
    # algotom filters: None for no filter; tomopy (Gridrec): 'none'
    if name == "none" and method != "Gridrec":
        name = None
    return {"apply_log": apply_log, "ratio": ratio, "filter_name": name,
            "angle_offset": offset}


def reconstruct(sinogram, center, angles, params, scan_type="standard"):
    """Slice reconstructed from a preprocessed sinogram (transmission);
    a 360-degree sinogram is extended (algotom extend_sinogram) first."""
    return reconstruct_sinograms(sinogram, center, angles, params,
                                 scan_type)


def reconstruct_sinograms(sinograms, center, angles, params, scan_type,
                          ncore=None):
    """Reconstruction of one sinogram (projections, width) or of a chunk
    (projections, slices, width) in one call; 360-degree sinograms are
    extended first (extend_sinogram)."""
    recon = params["reconstruction"]
    method = recon["method"]
    options = recon_options(recon)
    apply_log = options["apply_log"]
    offset = options["angle_offset"]
    # DFI regrids on a fixed 0-180 degree range: the slices are rotated
    # instead (same result)
    rotate = method == "DFI" and offset != 0.0
    angles = np.asarray(angles) + (0.0 if rotate else np.deg2rad(offset))
    if scan_type == "360":
        if sinograms.ndim == 2:
            sinograms, center = conv.extend_sinogram(sinograms, center,
                                                     apply_log=apply_log)
        else:
            extended = []
            for num in range(sinograms.shape[1]):
                sino, center2 = conv.extend_sinogram(
                    sinograms[:, num], center, apply_log=apply_log)
                extended.append(sino)
            sinograms = np.copy(np.moveaxis(np.asarray(extended), 0, 1))
            center = center2
        # extend_sinogram applies the log (if asked)
        apply_log = False
    common = {"angles": angles, "apply_log": apply_log,
              "ratio": options["ratio"]}
    if method in ("FBP", "BPF"):
        func = rec.fbp_reconstruction if method == "FBP" else \
            rec.bpf_reconstruction
        gpu = bool(recon.get("gpu")) and gpu_available()
        out = (run_on_gpu if gpu else lambda f, *a, **k: f(*a, **k))(
            func, sinograms, center, filter_name=options["filter_name"],
            gpu=gpu, ncore=ncore, **common)
    elif method == "DFI":
        out = rec.dfi_reconstruction(sinograms, center,
                                     filter_name=options["filter_name"],
                                     ncore=ncore, **common)
    elif method == "Gridrec":
        out = rec.gridrec_reconstruction(sinograms, center,
                                         filter_name=options["filter_name"],
                                         ncore=ncore or 1, **common)
    elif method in ITERATIVE_DEFAULTS:
        num_iter = int(recon.get("num_iter", ITERATIVE_DEFAULTS[method]))
        if num_iter < 1:
            raise ValueError(f"{method}: the number of iterations must be at "
                             f"least 1!")
        # The GPU version if astra was built with CUDA and finds a GPU
        name = f"{method}_CUDA" if astra_cuda_available() else method
        out = rec.astra_reconstruction(
            sinograms, center, method=name, num_iter=num_iter,
            ncore=ncore or 1, **common)
    else:
        raise ValueError(f"Unknown reconstruction method: {method}")
    if rotate:
        # Slices: (N, N) or (N, slices, N); same direction as the offset
        out = ndimage.rotate(np.asarray(out), offset, axes=(0, out.ndim - 1),
                             reshape=False, order=1)
    return np.float32(out)


def calculate_center(params, progress=None, cancel_event=None):
    """(center in pixels of the uncropped projection, row) found on the
    preprocessed sinogram in the middle of the slice range."""
    source = Source(params, progress, cancel_event)
    try:
        row = center_row(params, source.height)
        report(progress, f"Finding the center of rotation (sinogram "
                         f"{row})...")
        sinogram = center_sinogram(source, row, params, cancel_event)
        return source.to_full(find_center(source, sinogram, params)), row
    finally:
        source.close()


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def hdf_write_dict(group, values):
    """Nested dict as HDF groups and datasets (None -> 'None'; lists of
    dicts as numbered groups 01, 02, ...)."""
    for key, value in values.items():
        key = str(key)
        if isinstance(value, dict):
            hdf_write_dict(group.create_group(key), value)
            continue
        if isinstance(value, (list, tuple)) and value and \
                all(isinstance(v, dict) for v in value):
            sub = group.create_group(key)
            for num, item in enumerate(value, 1):
                hdf_write_dict(sub.create_group(f"{num:02d}"), item)
            continue
        if value is None:
            value = "None"
        if isinstance(value, (list, tuple)):
            value = np.asarray(value)
            if value.dtype.kind in "OU":
                value = value.astype(h5py.string_dtype())
        elif isinstance(value, str):
            value = np.asarray(value, dtype=h5py.string_dtype())
        group.create_dataset(key, data=value)


def save_record(record, run_folder, hdf_file=None):
    """parameters.json in the run folder (if given), and entry/parameters in
    the HDF output (with a JSON copy in its 'json' attribute)."""
    text = json.dumps(record, indent=2)
    if run_folder is not None:
        with open(os.path.join(run_folder, RECON_PARAMS_JSON), "w",
                  encoding="utf-8") as file:
            file.write(text + "\n")
    if hdf_file is not None:
        if RECON_PARAMS_KEY in hdf_file:
            del hdf_file[RECON_PARAMS_KEY]
        group = hdf_file.create_group(RECON_PARAMS_KEY)
        hdf_write_dict(group, record)
        group.attrs["json"] = text


class SwmrWriter:
    """HDF output readable while the reconstruction runs: the file is
    created with the first slice, then opened for each slice (in SWMR mode,
    so readers may have it open) and closed again. A run stopped or killed
    between two slices leaves a closed, consistent file.
    entry/data/slice_index holds the detector row of each written slice
    (-1: not written yet)."""

    def __init__(self, path, indices, record, attempts=50, extra=None):
        self.path = path
        self.indices = indices
        self.record = record
        # {key: data}: datasets written with the file (e.g. tuned values)
        self.extra = extra or {}
        self.attempts = attempts
        self.created = False

    def open(self):
        """The file opened for writing, retried while a reader holds it."""
        for attempt in range(self.attempts):
            try:
                # libver="latest" is required by SWMR
                return open_hdf_unlocked(self.path, "r+", libver="latest")
            except (OSError, BlockingIOError):
                if attempt == self.attempts - 1:
                    raise
                time.sleep(0.1)

    def write(self, number, image):
        self.write_block(number, image[np.newaxis])

    def write_block(self, number, images):
        """Write images (a stack) from position 'number'."""
        image = images[0]
        count = len(images)
        if not self.created:
            with open_hdf_unlocked(self.path, "w", libver="latest") as file:
                file.create_dataset(
                    RECON_DATA_KEY, (len(self.indices),) + image.shape,
                    dtype=np.float32, chunks=(1,) + image.shape)
                file.create_dataset(RECON_INDEX_KEY, data=np.full(
                    len(self.indices), -1, dtype=np.int64))
                for key, data in self.extra.items():
                    file.create_dataset(key, data=data)
                save_record(self.record, None, file)
            self.created = True
        file = self.open()
        try:
            file.swmr_mode = True
            file[RECON_DATA_KEY][number:number + count] = images
            file[RECON_INDEX_KEY][number:number + count] = \
                self.indices[number:number + count]
        finally:
            file.close()

    def finish(self, record):
        """Write the final record into the file."""
        if not self.created:
            return
        with self.open() as file:
            save_record(record, None, file)


def save_tif_atomic(path, image):
    """Save a tif under a temporary name, then rename it: a reader never
    sees a partly written file."""
    folder, name = os.path.split(path)
    temp = os.path.join(folder, f"_tmp_{name}")
    losa.save_image(temp, image)
    os.replace(temp, path)


def reconstruction_enabled(params):
    return bool(params["reconstruction"].get("enable", True))


def output_names(reconstruct=True, workflow="few_slices"):
    """(HDF file name, tif file prefix) of the outputs: slices, or the
    preprocessed sinograms if the reconstruction is disabled; one result
    per value for parameter tuning."""
    if workflow == "parameter_tuning":
        return TUNING_HDF_NAME, "tune_"
    if workflow == "full_reconstruction" and reconstruct:
        return FULL_HDF_NAME, "rec_"
    if workflow == "vertical_slices":
        return VERTICAL_HDF_NAME, "slice_"
    if workflow == "center_finding":
        return CENTER_HDF_NAME, "rec_"
    return (RECON_HDF_NAME, "rec_") if reconstruct else (SINO_HDF_NAME,
                                                          "sino_")


# ---------------------------------------------------------------------------
# Parameter tuning
# ---------------------------------------------------------------------------
# Tuned parameters ("targets"): key -> (label, type, choices). Types: float,
# int, bool, str or "choice" (one of the choices).
NO_RING_REMOVAL = "None"


def tuning_targets(params):
    """Parameters that can be tuned with the processing steps of params:
    {key: (label, type, choices)}."""
    targets = {
        "zinger_removal.threshold": ("Zinger removal: threshold", float,
                                     None),
        "zinger_removal.size": ("Zinger removal: size", int, None),
        "ring_removal.method": (
            "Ring removal: method (alone)", "choice",
            (NO_RING_REMOVAL,) + tuple(RING_METHODS)),
    }
    for num, step in enumerate(params.get("ring_removal", [])):
        method = step["method"]
        for name, default in RING_METHODS[method][1].items():
            choices = (True, False) if isinstance(default, bool) else \
                RING_CHOICES.get(name)
            kind = "choice" if choices else type(default)
            targets[f"ring_removal.{num}.{name}"] = (
                f"Ring removal {num + 1} ({method}): {name}", kind, choices)
    targets.update({
        "phase_filter.ratio": ("Phase filter: ratio", float, None),
        "phase_filter.pad": ("Phase filter: pad", int, None),
        "reconstruction.method": ("Reconstruction: method", "choice",
                                  tuple(RECON_METHODS)),
    })
    return targets


def value_label(value):
    return f"{value:g}" if isinstance(value, float) else str(value)


# Values tuned by default (a workflow's parameters without values given)
TUNING_DEFAULTS = {"zinger_removal.threshold": [0.04, 0.08, 0.16],
                   "zinger_removal.size": [1, 2, 3],
                   "phase_filter.ratio": [100.0, 300.0, 500.0],
                   "phase_filter.pad": [50, 100, 150]}


def default_tuning_values(params, key):
    """Default values of a tuned parameter: all the choices, the defaults
    above, or half, once and twice the default value of a ring removal
    parameter."""
    targets = tuning_targets(params)
    if key not in targets:
        raise ValueError(f"Unknown tuned parameter: {key}")
    _label, kind, choices = targets[key]
    if kind == "choice":
        return list(choices)
    if key in TUNING_DEFAULTS:
        return list(TUNING_DEFAULTS[key])
    parts = key.split(".")
    if parts[0] == "ring_removal" and len(parts) == 3:
        method = params["ring_removal"][int(parts[1])]["method"]
        value = RING_METHODS[method][1][parts[2]]
        values = [value / 2, value, value * 2]
        if kind is int:
            values = sorted({max(int(round(v)), 1) for v in values})
        return values
    return []


def tuning_values(params, key, values):
    """The values (numbers, or texts from the GUI) of a tuned parameter,
    cast to its type and checked."""
    targets = tuning_targets(params)
    if key not in targets:
        raise ValueError(f"Unknown tuned parameter: {key} (are its "
                         f"processing steps still set?)")
    label, kind, choices = targets[key]
    if not values:
        raise ValueError(f"Please give the values of '{label}'!")
    out = []
    for value in values:
        text = str(value).strip()
        try:
            if kind == "choice":
                match = [c for c in choices if str(c).lower() == text.lower()]
                if not match:
                    raise ValueError
                value = match[0]
            elif kind is int:
                value = float(text)
                if value != int(value):
                    raise ValueError
                value = int(value)
            elif kind is float:
                value = float(text)
            else:
                value = text
        except ValueError:
            expected = ", ".join(map(str, choices)) if kind == "choice" \
                else "an integer" if kind is int else "a number"
            raise ValueError(f"{label}: '{text}' is not valid (expected "
                             f"{expected})!")
        out.append(value)
    return out


def apply_tuning(params, key, value):
    """Copy of the parameters with the tuned parameter set to value (its
    step enabled), checked."""
    params = json.loads(json.dumps(params))
    if key == "ring_removal.method":
        params["ring_removal"] = [] if value == NO_RING_REMOVAL else \
            [dict(ring_params(value, {}), method=value)]
    elif key.startswith("ring_removal."):
        _, num, name = key.split(".")
        step = params["ring_removal"][int(num)]
        step.update(ring_params(step["method"], dict(step, **{name: value})))
    else:
        section, name = key.split(".")
        params[section][name] = value
        if section in ("zinger_removal", "phase_filter"):
            params[section]["enable"] = True
        if section == "zinger_removal" and (
                params[section]["threshold"] <= 0 or
                params[section]["size"] < 1):
            raise ValueError("Zinger removal: the threshold must be "
                             "positive and the size at least 1!")
        if section == "phase_filter":
            params[section] = phase_params(params[section])
    return params


def run_workflow(params, progress=print, cancel_event=None):
    """Run the workflow of the parameters (params['workflow'])."""
    workflow = params.get("workflow")
    if workflow == "parameter_tuning":
        return run_parameter_tuning(params, progress, cancel_event)
    if workflow == "full_reconstruction":
        return run_full_reconstruction(params, progress, cancel_event)
    if workflow == "vertical_slices":
        return run_vertical_slices(params, progress, cancel_event)
    if workflow == "data_reduction":
        return run_data_reduction(params, progress, cancel_event)
    if workflow == "center_finding":
        return run_center_finding(params, progress, cancel_event)
    return run_few_slices(params, progress, cancel_event)


def resolve_center(source, params, do_recon, progress=None,
                   cancel_event=None):
    """(center in full-size pixels, center in binned pixels, record): the
    given center, or found automatically if it is 0.0; None without
    reconstruction."""
    center = float(params["center"]["value"])
    if not do_recon:
        return None, None, dict(params["center"], mode="none", used=None)
    info = {"mode": "manual"}
    if center == 0.0:
        row = center_row(params, source.height)
        report(progress, f"Finding the center of rotation (sinogram "
                         f"{row})...")
        sinogram = center_sinogram(source, row, params, cancel_event)
        center_binned = find_center(source, sinogram, params)
        center = source.to_full(center_binned)
        info = {"mode": "auto", "sinogram_used": row}
    else:
        center_binned = source.to_binned(center)
    report(progress, f"Center of rotation: {center:.2f}")
    return center, center_binned, dict(params["center"], used=round(
        center, 4), **info)


def available_cores(ncore=0):
    """CPU cores to use: ncore (0: all available, from SLURM_CPUS_PER_TASK
    on a cluster, else the CPU count minus one)."""
    try:
        avail = int(os.environ.get("SLURM_CPUS_PER_TASK", ""))
    except ValueError:
        avail = 0
    if avail < 1:
        avail = max((os.cpu_count() or 2) - 1, 1)
    ncore = int(ncore or 0)
    return avail if ncore <= 0 else min(ncore, avail)


def preprocess_chunk(sinograms, params, ncore):
    """Zinger removal, ring removal and phase filter of each sinogram of a
    chunk (projections, slices, width), in parallel (threads)."""
    if not (params["zinger_removal"]["enable"] or params["ring_removal"] or
            phase_params(params["phase_filter"])["enable"]):
        return sinograms
    return np.float32(util.parallel_process_slices(
        sinograms, preprocess_sinogram, [params], axis=1, ncore=ncore,
        prefer="threads"))


def reconstruct_chunk(sinograms, center, angles, params, scan_type, ncore):
    """Slices (slices, N, N) of a chunk of preprocessed sinograms
    (projections, slices, width), reconstructed in one call as in the
    algotom full reconstruction scripts."""
    out = reconstruct_sinograms(sinograms, center, angles, params,
                                scan_type, ncore)
    if out.ndim == 2:
        out = out[:, np.newaxis]
    return np.moveaxis(out, 1, 0)


def full_rows(params, height, binning):
    """Detector rows of the slices of a full reconstruction: start to stop
    (included, -1: last), each slice binning rows (from its row)."""
    slices = params["slices"]
    start = int(slices.get("start", 0))
    stop = int(slices.get("stop", -1))
    stop = height - 1 if stop < 0 or stop > height - 1 else stop
    if not 0 <= start <= stop:
        raise ValueError(f"The slice range {start}-{stop} is not valid for "
                         f"{height} rows!")
    rows = list(range(start, stop - binning + 2, binning))
    if not rows:
        raise ValueError("The slice range is smaller than the binning!")
    return rows


def run_full_reconstruction(params, progress=print, cancel_event=None):
    """Full reconstruction of the slices start to stop, chunk by chunk;
    without reconstruction, the preprocessed sinograms are saved."""
    output = params["output"]
    do_recon = reconstruction_enabled(params)
    hdf_name, tif_prefix = output_names(do_recon, "full_reconstruction")
    fmt = output["format"]
    if fmt not in RECON_FORMATS:
        raise ValueError(f"Unknown output format: {fmt}")
    chunk = params.get("chunk", {})
    size = int(chunk.get("size", 30))
    if size < 1:
        raise ValueError("The chunk size must be at least 1 slice!")
    ncore = available_cores(chunk.get("ncore", 0))
    t_start = time.monotonic()
    source = Source(params, progress, cancel_event)
    writer = None
    record = None
    run_folder = None
    done, files = [], []
    times = {"load_flat_field_s": 0.0, "preprocess_s": 0.0,
             "reconstruct_s": 0.0, "save_s": 0.0}
    try:
        binning = source.binning
        rows = full_rows(params, source.height, binning)
        center, center_binned, center_record = resolve_center(
            source, params, do_recon, progress, cancel_event)
        run_folder = output.get("run_folder") or new_run_folder(
            output["base_folder"], output_name_of(params["inputs"]["data"]
                                                  ["path"]), FULL_PREFIX)
        os.makedirs(run_folder, exist_ok=True)
        record = dict(params)
        record.update({
            "workflow": "full_reconstruction",
            "time": datetime.now().isoformat(timespec="seconds"),
            "status": "running",
            "algotom_version": algotom_version(),
            "data_info": {"shape": list(source.shape),
                          "num_projections_used": int(source.num_proj),
                          "angles": source.angle_source,
                          "flat_field": source.sources["flat"],
                          "dark_field": source.sources["dark"]},
            "center": center_record,
            "chunk": {"size": size, "ncore": ncore},
            "output": dict(output, run_folder=run_folder),
            "slice_indices": [rows[0], rows[-1], binning],
        })
        if fmt == "hdf":
            hdf_path = os.path.join(run_folder, hdf_name)
            writer = SwmrWriter(hdf_path, rows, record)
            files = [hdf_path]
        report(progress, f"{len(rows)} slices in chunks of {size}, "
                         f"{ncore} CPU core(s)")
        for first in range(0, len(rows), size):
            check_cancel(cancel_event)
            group = rows[first:first + size]
            r0, r1 = group[0], group[-1] + binning
            label = f"Slices {r0}-{r1 - 1}"
            t0 = time.monotonic()
            sinograms = source.chunk(r0, r1, cancel_event)
            t_load = time.monotonic()
            report(progress, f"{label}: loaded and flat-field corrected in "
                             f"{t_load - t0:.2f} s")
            check_cancel(cancel_event)
            sinograms = preprocess_chunk(sinograms, params, ncore)
            t1 = time.monotonic()
            report(progress, f"{label}: preprocessed in {t1 - t_load:.2f} s")
            check_cancel(cancel_event)
            if do_recon:
                images = reconstruct_chunk(sinograms, center_binned,
                                           source.angles, params,
                                           source.scan_type, ncore)
            else:
                images = np.moveaxis(sinograms, 1, 0)
            t2 = time.monotonic()
            if fmt == "hdf":
                writer.write_block(first, images)
            else:
                for row, image in zip(group, images):
                    path = os.path.join(run_folder,
                                        f"{tif_prefix}{row:05d}.tif")
                    save_tif_atomic(path, image)
                    files.append(path)
            t3 = time.monotonic()
            times["load_flat_field_s"] += t_load - t0
            times["preprocess_s"] += t1 - t_load
            times["reconstruct_s"] += t2 - t1
            times["save_s"] += t3 - t2
            done.extend(group)
            what = "reconstructed" if do_recon else "sinograms kept"
            report(progress, f"{label}: {what} in {t2 - t1:.2f} s, saved in "
                             f"{t3 - t2:.2f} s. Done {len(done)}/"
                             f"{len(rows)}, total time {t3 - t_start:.1f} s")
        record["status"] = "completed"
    except (Cancelled, KeyboardInterrupt):
        if record is not None:
            record["status"] = "cancelled"
        raise
    except Exception as error:
        if record is not None:
            record["status"] = f"failed: {error}"
        raise
    finally:
        try:
            if record is not None:
                record["slices_done"] = done
                record["times"] = {k: round(v, 2) for k, v in times.items()}
                record["time_cost_s"] = round(time.monotonic() - t_start, 2)
                save_record(record, run_folder)
                if writer is not None:
                    writer.finish(record)
        finally:
            source.close()
    report(progress, f"Time to load and flat-field correct: "
                     f"{times['load_flat_field_s']:.1f} s, to preprocess: "
                     f"{times['preprocess_s']:.1f} s, to reconstruct: "
                     f"{times['reconstruct_s']:.1f} s, to save: "
                     f"{times['save_s']:.1f} s")
    report(progress, f"Done: {len(done)} slice(s) in "
                     f"{time.monotonic() - t_start:.1f} s.")
    report(progress, f"Output: {run_folder}")
    return {"run_folder": run_folder, "format": fmt, "files": files,
            "indices": done, "center": center}


def run_few_slices(params, progress=print, cancel_event=None):
    """Reconstruct a few slices (without reconstruction: their sinograms).
    Returns a dict: run folder, format, files, slices done, center."""
    return run_jobs(params, "few_slices", progress, cancel_event)


def run_parameter_tuning(params, progress=print, cancel_event=None):
    """Parameter tuning: one slice processed once per value of the tuned
    parameter (its sinogram read once)."""
    return run_jobs(params, "parameter_tuning", progress, cancel_event)


def run_jobs(params, workflow, progress=print, cancel_event=None):
    output = params["output"]
    do_recon = reconstruction_enabled(params)
    hdf_name, tif_prefix = output_names(do_recon, workflow)
    fmt = output["format"]
    if fmt not in RECON_FORMATS:
        raise ValueError(f"Unknown output format: {fmt}")
    tuning = workflow == "parameter_tuning"
    if tuning:
        key = params["tuning"]["parameter"]
        values = tuning_values(params, key, params["tuning"]["values"])
        # Checked before the run: every value gives valid parameters
        jobs_params = [apply_tuning(params, key, v) for v in values]
        if any(reconstruction_enabled(p) for p in jobs_params):
            do_recon = True
    t_start = time.monotonic()
    source = Source(params, progress, cancel_event)
    writer = None
    record = None
    run_folder = None
    done, files = [], []
    try:
        if tuning:
            row = int(params["tuning"].get("slice_index", -1))
            if row >= source.height:
                raise ValueError(f"The slice index must be smaller than "
                                 f"the image height ({source.height})!")
            row = source.height // 2 if row < 0 else row
            # The center is found on the tuned slice (unless an index is
            # given for it)
            params = dict(params, slices={"start": row, "stop": row,
                                          "step": 1})
            indices = list(range(len(values)))
        else:
            indices = slice_indices(
                int(params["slices"]["start"]),
                int(params["slices"]["stop"]),
                int(params["slices"]["step"]), source.height)
        center, center_binned, center_record = resolve_center(
            source, params, do_recon, progress, cancel_event)
        run_folder = output.get("run_folder") or new_run_folder(
            output["base_folder"], output_name_of(params["inputs"]["data"]
                                                  ["path"]),
            TUNING_PREFIX if tuning else FEW_SLICES_PREFIX)
        os.makedirs(run_folder, exist_ok=True)
        record = dict(params)
        record.update({
            "workflow": workflow,
            "time": datetime.now().isoformat(timespec="seconds"),
            "status": "running",
            "algotom_version": algotom_version(),
            "data_info": {"shape": list(source.shape),
                          "num_projections_used": int(source.num_proj),
                          "angles": source.angle_source,
                          "flat_field": source.sources["flat"],
                          "dark_field": source.sources["dark"]},
            "center": center_record,
            "output": dict(output, run_folder=run_folder),
            "slice_indices": [row] if tuning else indices,
        })
        extra = None
        if tuning:
            labels = [value_label(v) for v in values]
            record["tuning"] = dict(params["tuning"], slice_index_used=row,
                                    values=values, labels=labels)
            extra = {TUNING_VALUES_KEY: np.asarray(
                labels, dtype=h5py.string_dtype())}
            report(progress, f"Reading sinogram {row}...")
            raw = source.sinogram(row, cancel_event)
        if fmt == "hdf":
            hdf_path = os.path.join(run_folder, hdf_name)
            writer = SwmrWriter(hdf_path, indices, record, extra=extra)
            files = [hdf_path]
        for num, index in enumerate(indices):
            check_cancel(cancel_event)
            if tuning:
                job = jobs_params[num]
                report(progress, f"{key} = {labels[num]} ({num + 1}/"
                                 f"{len(indices)})")
                sinogram = preprocess_sinogram(np.copy(raw), job)
            else:
                job = params
                report(progress, f"{'Slice' if do_recon else 'Sinogram'} "
                                 f"{index} ({num + 1}/{len(indices)})")
                sinogram = preprocess_sinogram(
                    source.sinogram(index, cancel_event), params)
            image = reconstruct(sinogram, center_binned, source.angles,
                                job, source.scan_type) \
                if reconstruction_enabled(job) else sinogram
            if fmt == "hdf":
                writer.write(num, image)
            else:
                path = os.path.join(run_folder,
                                    f"{tif_prefix}{index:05d}.tif")
                save_tif_atomic(path, image)
                files.append(path)
            done.append(index)
        record["status"] = "completed"
    except (Cancelled, KeyboardInterrupt):
        if record is not None:
            record["status"] = "cancelled"
        raise
    except Exception as error:
        if record is not None:
            record["status"] = f"failed: {error}"
        raise
    finally:
        try:
            if record is not None:
                record["slices_done"] = done
                record["time_cost_s"] = round(time.monotonic() - t_start, 2)
                save_record(record, run_folder)
                if writer is not None:
                    writer.finish(record)
        finally:
            source.close()
    item = "result" if tuning else "slice" if do_recon else "sinogram"
    report(progress, f"Done: {len(done)} {item}(s) in "
                     f"{time.monotonic() - t_start:.1f} s.")
    report(progress, f"Output: {run_folder}")
    return {"run_folder": run_folder, "format": fmt, "files": files,
            "indices": done, "center": center}


def load_run(run_folder):
    """Description of a run folder (from its parameters.json), as returned
    by run_few_slices."""
    with open(os.path.join(run_folder, RECON_PARAMS_JSON), "r",
              encoding="utf-8") as file:
        record = json.load(file)
    fmt = record["output"]["format"]
    hdf_name, tif_prefix = output_names(reconstruction_enabled(record),
                                        record.get("workflow", "few_slices"))
    done = record.get("slices_done", [])
    if fmt == "hdf":
        files = [os.path.join(run_folder, hdf_name)]
    else:
        files = [os.path.join(run_folder, f"{tif_prefix}{row:05d}.tif")
                 for row in done]
    return {"run_folder": run_folder, "format": fmt, "files": files,
            "indices": done, "center": record["center"].get("used"),
            "status": record.get("status", "")}


def read_slice(result, number):
    """Reconstructed slice 'number' of a run (load_run/run_few_slices)."""
    if result["format"] == "hdf":
        with h5py.File(result["files"][0], "r") as file:
            return np.asarray(file[RECON_DATA_KEY][number], dtype=np.float32)
    return np.asarray(losa.load_image(result["files"][number]),
                      dtype=np.float32)


# ---------------------------------------------------------------------------
# Vertical reconstruction
# ---------------------------------------------------------------------------

def vertical_options(recon):
    """Options of algotom vertrec.vertical_reconstruction_multiple:
    orientation alpha (degrees, 0-180), ramp filter (after, before, none),
    smoothing filter, apply_log and GPU."""
    try:
        alpha = float(recon.get("alpha", 0.0))
    except (TypeError, ValueError):
        raise ValueError("Vertical slices: the orientation must be a "
                         "number!")
    if not 0.0 <= alpha <= 180.0:
        raise ValueError("Vertical slices: the orientation must be between "
                         "0 and 180 degrees!")
    ramp = recon.get("ramp_filter", "after")
    if ramp not in VERTICAL_RAMP_FILTERS:
        raise ValueError(f"Vertical slices: unknown ramp filter '{ramp}'!")
    name = recon.get("filter_name", "hann")
    if name not in WINDOW_FILTERS:
        raise ValueError(f"Vertical slices: unknown filter '{name}'!")
    return {"alpha": alpha, "ramp_filter": None if ramp == "none" else ramp,
            "filter_name": None if name == "none" else name,
            "apply_log": bool(recon.get("apply_log", True)),
            "gpu": bool(recon.get("gpu", True)) and gpu_available()}


def vertical_indices(params, source):
    """(indices in the cropped, binned image, their positions in pixels of
    the uncropped, full-size projection) of the vertical slices: start to
    stop (included, -1: last) every step, given in full-size pixels."""
    slices = params["slices"]
    start = int(slices.get("start", 0))
    stop = int(slices.get("stop", -1))
    step = int(slices.get("step", 100))
    if step < 1:
        raise ValueError("The slice step must be at least 1!")
    stop = source.width - 1 if stop < 0 else stop
    width = (source.right - source.left) // source.binning
    first = int(np.ceil(source.to_binned(max(start, source.left))))
    last = int(np.floor(source.to_binned(min(stop, source.right - 1))))
    first, last = max(first, 0), min(last, width - 1)
    if last < first:
        raise ValueError("No vertical slice between the start and stop "
                         "(within the cropped image)!")
    step = max(int(round(step / source.binning)), 1)
    indices = np.arange(first, last + 1, step)
    return indices, [int(round(source.to_full(i))) for i in indices]


def run_vertical_slices(params, progress=print, cancel_event=None):
    """Vertical slices (algotom vertrec): the projections are preprocessed
    chunk by chunk into a temporary file (deleted at the end), from which
    the slices are reconstructed."""
    output = params["output"]
    hdf_name, tif_prefix = output_names(True, "vertical_slices")
    fmt = output["format"]
    if fmt not in RECON_FORMATS:
        raise ValueError(f"Unknown output format: {fmt}")
    if params.get("scan_type", "standard") != "standard":
        raise ValueError("Vertical slices need a standard (180-degree) "
                         "scan!")
    options = vertical_options(params["reconstruction"])
    chunk = params.get("chunk", {})
    size = max(int(chunk.get("size", 30)), 1)
    ncore = available_cores(chunk.get("ncore", 0))
    crop = params["cropping"]
    t_start = time.monotonic()
    source = Source(params, progress, cancel_event)
    writer = None
    record = None
    run_folder = None
    tmp_folder = None
    tmp_file = None
    done, files = [], []
    times = {"preprocess_s": 0.0, "reconstruct_s": 0.0, "save_s": 0.0}
    try:
        binning = source.binning
        top = int(crop.get("top", 0))
        bottom = source.height - int(crop.get("bottom", 0))
        if top < 0 or bottom - top < binning * 2:
            raise ValueError(f"Crop top + bottom is too large for the image "
                             f"height ({source.height})!")
        rows = list(range(top, bottom - binning + 1, binning))
        indices, labels = vertical_indices(params, source)
        # The center is found in the middle of the rows used (or given)
        center_params = dict(params, slices={"start": top,
                                             "stop": bottom - 1, "step": 1})
        center, center_binned, center_record = resolve_center(
            source, center_params, True, progress, cancel_event)
        run_folder = output.get("run_folder") or new_run_folder(
            output["base_folder"], output_name_of(params["inputs"]["data"]
                                                  ["path"]),
            VERTICAL_PREFIX)
        os.makedirs(run_folder, exist_ok=True)
        record = dict(params)
        record.update({
            "workflow": "vertical_slices",
            "time": datetime.now().isoformat(timespec="seconds"),
            "status": "running",
            "algotom_version": algotom_version(),
            "data_info": {"shape": list(source.shape),
                          "num_projections_used": int(source.num_proj),
                          "angles": source.angle_source,
                          "flat_field": source.sources["flat"],
                          "dark_field": source.sources["dark"]},
            "center": center_record,
            "chunk": {"size": size, "ncore": ncore},
            "output": dict(output, run_folder=run_folder),
            "slice_indices": labels,
        })
        # 1. Preprocessed projections -> temporary file
        tmp_folder = os.path.join(run_folder, VERTICAL_TMP_FOLDER)
        os.makedirs(tmp_folder, exist_ok=True)
        tmp_path = os.path.join(tmp_folder, VERTICAL_TMP_NAME)
        width = (source.right - source.left) // binning
        shape = (source.num_proj, len(rows), width)
        report(progress, f"Preprocessing {len(rows) * binning} rows of "
                         f"{source.num_proj} projections to the temporary "
                         f"file {tmp_path} {shape}, {ncore} CPU core(s)")
        tmp_file = h5py.File(tmp_path, "w")
        dataset = tmp_file.create_dataset(
            "entry/data/data", shape, dtype=np.float32,
            chunks=(1, min(len(rows), 32), width))
        for first in range(0, len(rows), size):
            check_cancel(cancel_event)
            group = rows[first:first + size]
            r0, r1 = group[0], group[-1] + binning
            t0 = time.monotonic()
            sinograms = preprocess_chunk(source.chunk(r0, r1, cancel_event),
                                         params, ncore)
            dataset[:, first:first + len(group)] = sinograms
            elapsed = time.monotonic() - t0
            times["preprocess_s"] += elapsed
            report(progress, f"Rows {r0}-{r1 - 1} preprocessed in "
                             f"{elapsed:.2f} s ({first + len(group)}/"
                             f"{len(rows)} binned rows)")
        tmp_file.flush()
        check_cancel(cancel_event)
        # 2. Vertical slices from the temporary file
        report(progress, f"Reconstructing {len(indices)} vertical slice(s) "
                         f"(orientation {options['alpha']:g} degrees, center "
                         f"{center:.2f})...")
        t0 = time.monotonic()
        images = (run_on_gpu if options["gpu"] else
                  lambda f, *a, **k: f(*a, **k))(
            vrec.vertical_reconstruction_multiple, dataset, int(indices[0]), int(indices[-1]), center_binned,
            alpha=options["alpha"], step_index=int(indices[1] - indices[0])
            if len(indices) > 1 else 1, angles=source.angles,
            chunk_size=size, ramp_filter=options["ramp_filter"],
            filter_name=options["filter_name"],
            apply_log=options["apply_log"], gpu=options["gpu"],
            ncore=ncore, show_progress=progress is not None)
        images = np.float32(images).reshape((len(indices),) +
                                            np.shape(images)[-2:])
        times["reconstruct_s"] = time.monotonic() - t0
        check_cancel(cancel_event)
        # 3. Outputs
        t0 = time.monotonic()
        if fmt == "hdf":
            hdf_path = os.path.join(run_folder, hdf_name)
            writer = SwmrWriter(hdf_path, labels, record)
            writer.write_block(0, images)
            files = [hdf_path]
        else:
            for label, image in zip(labels, images):
                path = os.path.join(run_folder, f"{tif_prefix}{label:05d}.tif")
                save_tif_atomic(path, image)
                files.append(path)
        times["save_s"] = time.monotonic() - t0
        done = list(labels)
        record["status"] = "completed"
    except (Cancelled, KeyboardInterrupt):
        if record is not None:
            record["status"] = "cancelled"
        raise
    except Exception as error:
        if record is not None:
            record["status"] = f"failed: {error}"
        raise
    finally:
        try:
            if tmp_file is not None:
                tmp_file.close()
            if tmp_folder is not None:
                remove_tmp_folder(tmp_folder, progress)
            if record is not None:
                record["slices_done"] = done
                record["times"] = {k: round(v, 2) for k, v in times.items()}
                record["time_cost_s"] = round(time.monotonic() - t_start, 2)
                save_record(record, run_folder)
                if writer is not None:
                    writer.finish(record)
        finally:
            source.close()
    report(progress, f"Time to preprocess: {times['preprocess_s']:.1f} s, "
                     f"to reconstruct: {times['reconstruct_s']:.1f} s, to "
                     f"save: {times['save_s']:.1f} s")
    report(progress, f"Done: {len(done)} vertical slice(s) in "
                     f"{time.monotonic() - t_start:.1f} s.")
    report(progress, f"Output: {run_folder}")
    return {"run_folder": run_folder, "format": fmt, "files": files,
            "indices": done, "center": center}


def remove_tmp_folder(folder, progress=None):
    """Delete the temporary folder of a run (retried while a file of it is
    still in use)."""
    import shutil
    for attempt in range(20):
        try:
            shutil.rmtree(folder)
            report(progress, f"Temporary files deleted: {folder}")
            return True
        except FileNotFoundError:
            return True
        except OSError:
            time.sleep(0.2)
    report(progress, f"Warning: can't delete the temporary folder {folder}")
    return False


# ---------------------------------------------------------------------------
# Data reduction (of reconstructed volumes)
# ---------------------------------------------------------------------------

def run_folder_pattern():
    """Names of the run folders of the workflows (<prefix>###)."""
    prefixes = (FEW_SLICES_PREFIX, TUNING_PREFIX, FULL_PREFIX,
                VERTICAL_PREFIX, REDUCTION_PREFIX, CENTER_PREFIX)
    return re.compile(r"^(" + "|".join(map(re.escape, prefixes))
                      + r")\d+$")


def reduction_names(paths):
    """Unique, readable output names of datasets: the scan name, then the
    file or folder name (e.g. scan_00001_full_reconstruction)."""
    run_folder = run_folder_pattern()
    stems, scans, parents = [], [], []
    for path in paths:
        items = [p for p in os.path.normpath(os.path.abspath(path)).split(
            os.sep) if p] or ["data"]
        stem = items[-1]
        if os.path.splitext(stem)[1].lower() in (".hdf", ".h5", ".hdf5",
                                                 ".nxs"):
            stem = os.path.splitext(stem)[0]
        # Folders holding the dataset, nearest first; the scan: the first
        # one that is not a run folder (a folder of tif files: itself)
        holders = items[::-1] if os.path.isdir(path) else items[-2::-1]
        scan = next((p for p in holders if not run_folder.match(p)), "")
        if scan == stem or scan in stem.split("_"):
            scan = ""
        # Parent folders below the scan folder (nearest first)
        below = []
        for item in items[-2::-1]:
            if item == scan:
                break
            below.append(item)
        stems.append(stem)
        scans.append(scan)
        parents.append(below if scan else items[-2::-1])
    names = [f"{scan}_{stem}" if scan else stem
             for scan, stem in zip(scans, stems)]
    for name in set(names):
        group = [n for n, other in enumerate(names) if other == name]
        if len(group) < 2:
            continue

        def parent(num, level):
            return parents[num][level] if level < len(parents[num]) else ""

        levels, level = [], 0
        depth = max(len(parents[n]) for n in group)
        while level < depth and len({tuple(parent(n, lv) for lv in levels)
                                     for n in group}) < len(group):
            if len({parent(n, level) for n in group}) > 1:
                levels.append(level)
            level += 1
        for num in group:
            names[num] = "_".join(
                ([scans[num]] if scans[num] else [])
                + [parent(num, lv) for lv in reversed(levels)
                   if parent(num, lv)] + [stems[num]])
    # Still equal (same path twice): numbered
    seen, unique = {}, []
    for name in names:
        name = re.sub(r"[^\w.-]+", "_", name).strip("_") or "data"
        seen[name] = seen.get(name, 0) + 1
        unique.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return unique


def reduction_crop(params):
    """(start, end) of axis 0, 1 and 2 cropped from the edges of the
    volumes, as algotom's crop tuple."""
    crop = params.get("cropping", {})
    values = []
    for axis in range(3):
        pair = crop.get(f"axis{axis}", (0, 0))
        values.extend(int(v) for v in pair)
    if any(v < 0 for v in values):
        raise ValueError("Cropping values must not be negative!")
    return tuple(values)


def dataset_statistics(path, key, percentile=(0.0, 100.0), skip=20,
                       denoise=False, crop=(0, 0, 0, 0, 0, 0)):
    """Statistics of a volume (algotom
    postprocessing.get_statistical_information_dataset): every 'skip'-th
    slice of the cropped volume."""
    low, high = (float(v) for v in percentile)
    if not 0.0 <= low < high <= 100.0:
        raise ValueError("Percentiles must satisfy 0 <= low < high <= 100!")
    values = post.get_statistical_information_dataset(
        path, percentile=(low, high), skip=max(int(skip), 1),
        denoise=bool(denoise), key_path=key or None, crop=tuple(crop))
    names = ("min", "max", "low", "high", "mean", "median", "variance")
    return {name: float(value) for name, value in zip(names, values)}


def global_statistics(stats):
    """Statistics over several datasets, combined as algotom combines those
    of the slices."""
    if not stats:
        return None
    return {"min": min(s["min"] for s in stats),
            "max": max(s["max"] for s in stats),
            "low": min(s["low"] for s in stats),
            "high": max(s["high"] for s in stats),
            "mean": float(np.mean([s["mean"] for s in stats])),
            "median": float(np.median([s["median"] for s in stats])),
            "variance": float(np.mean([s["variance"] for s in stats]))}


def reduction_options(params):
    """Checked options of the data reduction."""
    rescaling = params.get("rescaling", {})
    nbit = int(rescaling.get("nbit", 8))
    if nbit not in REDUCTION_NBITS:
        raise ValueError(f"Data type: {nbit}-bit (8, 16 or 32 only)!")
    minmax = rescaling.get("minmax")
    if minmax is not None:
        if len(minmax) != 2 or minmax[0] is None or minmax[1] is None:
            raise ValueError("Please give both the global min and max!")
        minmax = (float(minmax[0]), float(minmax[1]))
        if not minmax[0] < minmax[1]:
            raise ValueError("The global min must be smaller than the "
                             "global max!")
    factor = int(params.get("downsampling", {}).get("factor", 1))
    if not 1 <= factor <= 30:
        raise ValueError("The downsampling factor must be in 1-30!")
    reslicing = params.get("reslicing", {})
    axis = int(reslicing.get("axis", 0))
    if axis not in (0, 1, 2):
        raise ValueError("Reslicing axis: 0 (none), 1 or 2 only!")
    rotate = float(reslicing.get("rotate", 0.0))
    ncore = reslicing.get("ncore")
    ncore = int(ncore) if ncore else None
    crop = reduction_crop(params)
    output = params.get("output", {})
    mhd = None
    if output.get("format") == "mhd":
        mhd = dict(MHD_DEFAULTS, **(output.get("mhd") or {}))
        spacing = [float(v) for v in mhd["spacing"]]
        if len(spacing) != 3 or not all(v > 0 for v in spacing):
            raise ValueError("MHD spacing: three positive values (x, y, z)!")
        mhd = {"nbit": int(mhd["nbit"]), "spacing": spacing,
               "block_size": int(mhd["block_size"]),
               "skip": int(mhd["skip"])}
        if mhd["nbit"] not in (8, 16):
            raise ValueError("MHD scale: 8 or 16-bit only!")
        if mhd["block_size"] < 1 or mhd["skip"] < 1:
            raise ValueError("MHD block size and skip must be at least 1!")
    elif nbit == 32 and factor == 1 and axis == 0 and not any(crop):
        raise ValueError("Nothing to do: choose a 8/16-bit data type, "
                         "cropping, downsampling or reslicing!")
    # MHD: the min/max of its 8/16-bit scale
    return {"nbit": nbit,
            "minmax": minmax if nbit != 32 or mhd else None,
            "factor": factor, "axis": axis, "rotate": rotate,
            "ncore": ncore, "crop": crop, "mhd": mhd}


def reduction_steps(options):
    """Text of the steps applied to each dataset."""
    steps = []
    if any(options["crop"]):
        steps.append(f"crop {options['crop']}")
    limits = "auto" if options["minmax"] is None else \
        f"{options['minmax'][0]:g} to {options['minmax'][1]:g}"
    if options["nbit"] != 32 and not options.get("mhd"):
        steps.append(f"rescale to {options['nbit']}-bit ({limits})")
    if options["factor"] > 1:
        steps.append(f"downsample x{options['factor']}")
    if options["axis"]:
        steps.append(f"reslice along axis {options['axis']}" + (
            f", rotated {options['rotate']:g} degrees"
            if options["rotate"] else ""))
    if options.get("mhd"):
        mhd = options["mhd"]
        spacing = " x ".join(f"{v:g}" for v in mhd["spacing"])
        steps.append(f"export to {mhd['nbit']}-bit MHD/RAW ({limits}, "
                     f"spacing {spacing})")
    return ", ".join(steps)


def export_hdf_to_mhd(
    hdf_path,
    dataset_key,
    output_path,
    spacing=(1.0, 1.0, 1.0),
    block_size=8,
    nbit=32,
    minmax=None,
    skip=10,
):
    """Stream a float32 HDF5 volume to uncompressed MHD + RAW.

    Parameters
    ----------
    hdf_path : str or Path
        Input HDF5 file.
    dataset_key : str
        Dataset path. Data must have shape (z, y, x).
    output_path : str or Path
        Output MHD path. Existing outputs are not overwritten.
    spacing : tuple of float
        Voxel spacing (x, y, z), conventionally in millimetres.
    block_size : int
        Number of slices read per export block.
    nbit : {8, 16, 32}
        Output type. 32 preserves float32 values.
    minmax : tuple of float or None
        Intensity range for integer conversion. If None, estimate using
        Algotom. Values outside the range are clipped.
    skip : int
        Slice sampling step for automatic statistics. Default is 10.
        Set to 1 to examine every slice. Ignored when minmax is supplied
        or nbit is 32.

    Returns
    -------
    tuple of Path
        Paths to the MHD and RAW files.
    """
    if nbit not in (8, 16, 32):
        raise ValueError("nbit must be 8, 16, or 32.")
    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("block_size must be a positive integer.")
    if not isinstance(skip, (int, np.integer)) or skip < 1:
        raise ValueError("skip must be a positive integer.")

    spacing = np.asarray(spacing, dtype=float)
    if (
        spacing.shape != (3,)
        or not np.all(np.isfinite(spacing))
        or np.any(spacing <= 0)
    ):
        raise ValueError("spacing must contain three positive finite values.")

    mhd_path = Path(output_path).with_suffix(".mhd")
    raw_path = mhd_path.with_suffix(".raw")
    if mhd_path.exists() or raw_path.exists():
        raise FileExistsError("Output MHD or RAW file already exists.")

    output_dtype, element_type = {
        8: (np.dtype("u1"), "MET_UCHAR"),
        16: (np.dtype("<u2"), "MET_USHORT"),
        32: (np.dtype("<f4"), "MET_FLOAT"),
    }[nbit]

    raw_created = False
    mhd_created = False

    try:
        with h5py.File(hdf_path, "r") as hdf:
            dataset = hdf[dataset_key]

            if not isinstance(dataset, h5py.Dataset):
                raise ValueError("dataset_key must point to an HDF5 dataset.")
            if dataset.ndim != 3 or any(n == 0 for n in dataset.shape):
                raise ValueError(
                    "Expected a nonempty dataset with shape (z, y, x)."
                )
            if dataset.dtype.kind != "f" or dataset.dtype.itemsize != 4:
                raise ValueError("Expected a float32 dataset.")

            nz, ny, nx = dataset.shape
            rescale_range = None

            if nbit in (8, 16):
                if minmax is None:
                    # Handle one-slice volumes separately because some Algotom
                    # versions require depth > 1 for dataset statistics.
                    if nz == 1:
                        statistics = post.get_statistical_information(
                            dataset[0],
                            percentile=(0, 100),
                            denoise=False,
                        )
                    else:
                        statistics = post.get_statistical_information_dataset(
                            str(hdf_path),
                            key_path=dataset_key,
                            percentile=(0, 100),
                            skip=int(skip),
                            denoise=False,
                        )
                    rescale_range = np.asarray(statistics[:2], dtype=float)
                else:
                    rescale_range = np.asarray(minmax, dtype=float)

                if (
                    rescale_range.shape != (2,)
                    or not np.all(np.isfinite(rescale_range))
                    or rescale_range[0] >= rescale_range[1]
                ):
                    raise ValueError(
                        "Invalid intensity range. Supply finite "
                        "minmax=(min, max) with min < max."
                    )

                rescale_range = tuple(rescale_range)

            block_size = min(int(block_size), nz)
            buffer = np.empty((block_size, ny, nx), dtype="<f4")

            mhd_path.parent.mkdir(parents=True, exist_ok=True)

            with raw_path.open("xb") as stream:
                raw_created = True

                for start in range(0, nz, block_size):
                    stop = min(start + block_size, nz)
                    block = buffer[:stop - start]

                    dataset.read_direct(
                        block,
                        source_sel=np.s_[start:stop, :, :],
                    )

                    if nbit == 32:
                        output = block
                    else:
                        if not np.isfinite(block).all():
                            raise ValueError(
                                "Integer export requires finite data; "
                                "found NaN or Inf."
                            )
                        output = post.rescale(
                            block,
                            nbit=nbit,
                            minmax=rescale_range,
                        )

                    # C order: x changes fastest. Explicit little-endian dtype.
                    np.asarray(output, dtype=output_dtype).tofile(stream)

        expected_bytes = int(nz) * int(ny) * int(nx) * output_dtype.itemsize
        if raw_path.stat().st_size != expected_bytes:
            raise IOError("RAW file size does not match volume dimensions.")

        sx, sy, sz = spacing
        header = (
            "ObjectType = Image\n"
            "NDims = 3\n"
            "BinaryData = True\n"
            "BinaryDataByteOrderMSB = False\n"
            "CompressedData = False\n"
            "TransformMatrix = 1 0 0 0 1 0 0 0 1\n"
            "Offset = 0 0 0\n"
            f"ElementSpacing = {sx:.12g} {sy:.12g} {sz:.12g}\n"
            f"DimSize = {nx} {ny} {nz}\n"
            f"ElementType = {element_type}\n"
            f"ElementDataFile = {raw_path.name}\n"
        )

        with mhd_path.open("x", encoding="utf-8") as stream:
            mhd_created = True
            stream.write(header)

    except BaseException:
        # Remove only files created by this export if it fails or is cancelled.
        for path, created in (
            (mhd_path, mhd_created),
            (raw_path, raw_created),
        ):
            if created:
                try:
                    path.unlink()
                except OSError:
                    pass
        raise

    return mhd_path, raw_path


def reduction_output(run_folder, name, fmt):
    """Output of a dataset: a folder of tif files, an HDF file or an MHD
    file (with its RAW file)."""
    return os.path.join(run_folder, name + {"hdf": ".hdf", "mhd": ".mhd"}.get(
        fmt, ""))


def hdf_volume_key(path):
    """Key of the first 3D dataset of an HDF file."""
    keys = []

    def visit(name, item):
        if isinstance(item, h5py.Dataset) and item.ndim == 3:
            keys.append(name)

    with h5py.File(path, "r") as file:
        file.visititems(visit)
    if not keys:
        raise ValueError(f"No 3D dataset in {path}")
    return keys[0]


def reduce_to_mhd(path, key, output, options, tmp_folder):
    """MHD output: the cropping, downsampling and reslicing applied in
    float32 to a temporary HDF file (unless there is none and the input is
    a float32 HDF dataset), then exported (export_hdf_to_mhd) with the
    data type and min/max of the rescaling."""
    mhd = options["mhd"]
    steps = any(options["crop"]) or options["factor"] > 1 or options["axis"]
    source, source_key = path, key
    direct = False
    if not steps and os.path.isfile(path) and key:
        with h5py.File(path, "r") as file:
            dataset = file[key]
            direct = dataset.dtype.kind == "f" and dataset.dtype.itemsize == 4
    try:
        if not direct:
            os.makedirs(tmp_folder, exist_ok=True)
            source = os.path.join(tmp_folder, "reduced.hdf")
            reduce_dataset(path, key, source, dict(options, nbit=32,
                                                    minmax=None, mhd=None),
                           os.path.join(tmp_folder, "tmp_steps"))
            source_key = hdf_volume_key(source)
        export_hdf_to_mhd(source, source_key, output,
                          spacing=mhd["spacing"],
                          block_size=mhd["block_size"],
                          nbit=mhd["nbit"], minmax=options["minmax"],
                          skip=mhd["skip"])
    finally:
        if not direct:
            remove_tmp_folder(tmp_folder)


def reduce_dataset(path, key, output, options, tmp_folder):
    """Crop, rescale, downsample and reslice a volume with algotom
    postprocessing, as the algotom data reduction script does."""
    if options.get("mhd"):
        reduce_to_mhd(path, key, output, options, tmp_folder)
        return
    key = key or None
    nbit, minmax, crop = options["nbit"], options["minmax"], options["crop"]
    factor, axis, rotate = options["factor"], options["axis"], \
        options["rotate"]
    rescaling = nbit != 32
    bits = nbit if rescaling else 16
    if axis == 1 and rotate == 90.0:
        axis, rotate = 2, 0.0
    if axis == 0:
        if factor > 1:
            post.downsample_dataset(path, output, factor, method="mean",
                                    key_path=key, rescaling=rescaling,
                                    nbit=bits, minmax=minmax, crop=crop)
        else:
            # 32-bit: cropping only (no statistics needed)
            post.rescale_dataset(path, output, nbit=nbit,
                                 minmax=minmax if rescaling else (0.0, 1.0),
                                 key_path=key, crop=crop)
        return
    reslice = dict(axis=axis, rescaling=rescaling, nbit=bits, minmax=minmax,
                   rotate=rotate, chunk=40, ncore=options["ncore"],
                   show_progress=False)
    if factor == 1:
        post.reslice_dataset(path, output, key_path=key, crop=crop,
                             **reslice)
        return
    os.makedirs(tmp_folder, exist_ok=True)
    tmp_path = os.path.join(tmp_folder, "downsampled.hdf")
    try:
        post.downsample_dataset(path, tmp_path, factor, method="mean",
                                key_path=key, rescaling=rescaling,
                                nbit=bits, minmax=minmax, crop=crop)
        post.reslice_dataset(tmp_path, output, key_path="entry/data",
                             **reslice)
    finally:
        remove_tmp_folder(tmp_folder)


def cleanup_reduction(run_folder, names, fmt, progress=None):
    """Temporary folders left in a run folder (also by algotom's reslicing
    of a run that was stopped): tmp_, <name>/tmp_ and, for HDF outputs,
    <name>/. Returns the folders deleted."""
    folders = [os.path.join(run_folder, REDUCTION_TMP_FOLDER)]
    for name in names:
        folders.append(os.path.join(run_folder, name, "tmp_"))
        if fmt == "hdf":
            folders.append(os.path.join(run_folder, name))
    removed = []
    for folder in folders:
        if os.path.isdir(folder) and remove_tmp_folder(folder, progress):
            removed.append(folder)
    return removed


def run_data_reduction(params, progress=print, cancel_event=None):
    """Data reduction of reconstructed volumes (algotom postprocessing, as
    in the algotom data reduction script), one after another: cropping,
    rescaling to 8/16-bit (with a global min/max shared by all, e.g. for
    time series, or each its own), downsampling and reslicing.
    Outputs: <run folder>/<name> (tif files) or <name>.hdf."""
    t_start = time.monotonic()
    datasets = params.get("datasets", [])
    if not datasets:
        raise ValueError("Please add datasets!")
    options = reduction_options(params)
    output = params["output"]
    fmt = output.get("format", "tif")
    if fmt not in REDUCTION_FORMATS:
        raise ValueError(f"Unknown output format: {fmt}")
    names = [d.get("name") for d in datasets]
    if not all(names) or len(set(names)) != len(names):
        names = reduction_names([d["path"] for d in datasets])
    for dataset in datasets:
        if not os.path.exists(dataset["path"]):
            raise ValueError(f"No such file or folder: {dataset['path']}")
    run_folder = output.get("run_folder") or new_run_folder(
        output["base_folder"], "", REDUCTION_PREFIX)
    os.makedirs(run_folder, exist_ok=True)
    tmp_folder = os.path.join(run_folder, REDUCTION_TMP_FOLDER)
    results = [{"name": name, "path": d["path"], "key": d.get("key", ""),
                "output": reduction_output(run_folder, name, fmt),
                "status": "pending"} for name, d in zip(names, datasets)]
    record = dict(params, workflow="data_reduction", status="running",
                  started=datetime.now().isoformat(timespec="seconds"),
                  output=dict(output, run_folder=run_folder),
                  results=results)
    save_record(record, run_folder)
    report(progress, f"Steps: {reduction_steps(options)}")
    current = None
    try:
        for number, result in enumerate(results):
            check_cancel(cancel_event)
            current = result
            result["status"] = "running"
            save_record(record, run_folder)
            report(progress, f"Dataset {number + 1}/{len(results)}: "
                             f"{result['path']}"
                             + (f" ({result['key']})" if result["key"]
                                else "") + "...")
            t0 = time.monotonic()
            reduce_dataset(result["path"], result["key"], result["output"],
                           options, tmp_folder)
            result["status"] = "done"
            result["time_s"] = round(time.monotonic() - t0, 2)
            current = None
            save_record(record, run_folder)
            report(progress, f"Dataset {number + 1}/{len(results)} done in "
                             f"{result['time_s']:.1f} s: {result['output']}")
        record["status"] = "completed"
    except (Cancelled, KeyboardInterrupt):
        record["status"] = "cancelled"
        if current is not None:
            current["status"] = "cancelled"
        raise
    except Exception as error:
        record["status"] = f"failed: {error}"
        if current is not None:
            current["status"] = "failed"
        raise
    finally:
        cleanup_reduction(run_folder, names, fmt, progress)
        record["time_cost_s"] = round(time.monotonic() - t_start, 2)
        save_record(record, run_folder)
    done = [r for r in results if r["status"] == "done"]
    report(progress, f"Done: {len(done)} dataset(s) in "
                     f"{time.monotonic() - t_start:.1f} s.")
    report(progress, f"Output: {run_folder}")
    return {"run_folder": run_folder, "format": fmt, "results": results}
