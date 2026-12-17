"""
Data browser conversions without GUI: tif files to HDF, and HDF slices to
tif (rescaled between percentiles if needed).
"""

import os

import h5py
import numpy as np
from PIL import Image

import algotomgui.lib.utilities as util

# Output data types of a tif to HDF conversion
HDF_DTYPES = ("uint8", "uint16", "float32")
TIF_NBITS = (8, 16)


class Cancelled(Exception):
    pass


def check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise Cancelled("Cancelled!")


def read_tif(path):
    """A tif image with its own data type (color channels averaged)."""
    with Image.open(path) as img:
        mat = np.asarray(img)
    if mat.ndim == 3:
        mat = mat.mean(axis=-1).astype(np.float32)
    return mat


def tif_folder_info(folder):
    """(tif files in natural order, (height, width), data type name) of a
    folder of tif files."""
    files = util.find_files(folder, util.TIF_EXT)
    if not files:
        raise ValueError(f"No tif files in {folder}")
    first = read_tif(files[0])
    return files, first.shape, first.dtype.name


def crop_box(shape, crop):
    """(row slice, column slice) of a 2D image of shape cropped by
    {"top", "bottom", "left", "right"} (pixels removed)."""
    height, width = shape[-2:]
    top, bottom = int(crop.get("top", 0)), int(crop.get("bottom", 0))
    left, right = int(crop.get("left", 0)), int(crop.get("right", 0))
    if min(top, bottom, left, right) < 0:
        raise ValueError("Crop values must not be negative!")
    if top + bottom >= height or left + right >= width:
        raise ValueError(f"The crop leaves no image ({height} x {width})!")
    return slice(top, height - bottom), slice(left, width - right)


def cast(mat, dtype):
    """Image in a data type, clipped to its range for integers."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        mat = np.clip(np.rint(mat) if np.issubdtype(mat.dtype, np.floating)
                      else mat, info.min, info.max)
    return mat.astype(dtype)


def convert_tif_to_hdf(folder, output, key="entry/data", dtype=None,
                       crop=None, progress=None, cancel_event=None):
    """Stack the tif files of a folder (natural order) into a 3D dataset
    of an HDF file, one image at a time, cropped and cast to dtype (the
    tif files' by default). A failed or cancelled conversion deletes the
    file. Returns (output, shape)."""
    files, shape, tif_dtype = tif_folder_info(folder)
    rows, cols = crop_box(shape, crop or {})
    dtype = np.dtype(dtype or tif_dtype)
    key = key.strip("/")
    if not key:
        raise ValueError("Please give the HDF key!")
    out_shape = (len(files), rows.stop - rows.start, cols.stop - cols.start)
    folder_out = os.path.dirname(os.path.abspath(output))
    os.makedirs(folder_out, exist_ok=True)
    # Only a file this function created is removed on failure (not e.g. an
    # existing file that couldn't be opened)
    created = False
    try:
        file = h5py.File(output, "w")
        created = True
        with file:
            data = file.create_dataset(key, out_shape, dtype=dtype,
                                       chunks=(1,) + out_shape[1:])
            for number, path in enumerate(files):
                check_cancel(cancel_event)
                mat = read_tif(path)
                if mat.shape != shape:
                    raise ValueError(f"{os.path.basename(path)} has shape "
                                     f"{mat.shape}, expected {shape}")
                data[number] = cast(mat[rows, cols], dtype)
                if progress is not None and (number % 20 == 0 or
                                             number == len(files) - 1):
                    progress(f"Converting image {number + 1}/{len(files)}")
    except BaseException:
        if created:
            try:
                os.remove(output)
            except OSError:
                pass
        raise
    return output, out_shape


def hdf_image_keys(path):
    """[(key, shape, dtype name)] of the numeric 2D and 3D datasets of an
    HDF file."""
    out = []
    for key, shape in util.hdf_array_keys(path, 2, 3):
        with util.open_hdf(path) as file:
            out.append((key, tuple(shape), file[key].dtype.name))
    return out


def needs_rescaling(dtype, nbit):
    """True if a dataset must be rescaled to nbit-bit tif files: floats,
    or integers larger than nbit bits."""
    dtype = np.dtype(dtype)
    if not np.issubdtype(dtype, np.integer):
        return True
    return dtype.itemsize * 8 > nbit or dtype.kind == "i"


def slice_indices(shape, axis, start=0, stop=-1, step=1):
    """Indices of the slices along axis (stop -1: the last, included)."""
    if len(shape) == 2:
        return [0]
    size = shape[axis]
    stop = size if stop < 0 else min(stop + 1, size)
    if step < 1 or start < 0 or start >= stop:
        raise ValueError(f"No slice from {start} to {stop - 1} (step "
                         f"{step}) along axis {axis} of size {size}!")
    return list(range(start, stop, step))


def read_slice(dataset, axis, index):
    if dataset.ndim == 2:
        return dataset[()]
    return dataset[index] if axis == 0 else dataset[:, index, :]


def export_hdf_to_tif(path, key, folder, axis=0, start=0, stop=-1, step=1,
                      crop=None, nbit=16, percentiles=(0.0, 100.0), skip=10,
                      prefix="img", progress=None, cancel_event=None):
    """Slices of a 2D/3D HDF dataset saved as <prefix>_#####.tif (one image:
    <prefix>.tif), cropped and rescaled between percentiles if needed.
    Returns (number of files, (min, max) or None)."""
    if nbit not in TIF_NBITS:
        raise ValueError("Tif format: 8-bit or 16-bit only!")
    low, high = (float(v) for v in percentiles)
    if not 0.0 <= low < high <= 100.0:
        raise ValueError("Percentiles must satisfy 0 <= min < max <= 100!")
    os.makedirs(folder, exist_ok=True)
    out_dtype = np.uint8 if nbit == 8 else np.uint16
    written = 0
    with util.open_hdf(path) as file:
        dataset = file[key]
        if dataset.ndim not in (2, 3):
            raise ValueError(f"'{key}' is not a 2D or 3D dataset!")
        if dataset.ndim == 3 and axis not in (0, 1):
            raise ValueError("Axis 0 or 1 only!")
        indices = slice_indices(dataset.shape, axis, start, stop, step)
        image_shape = dataset.shape[-2:] if dataset.ndim == 2 or axis == 0 \
            else (dataset.shape[0], dataset.shape[2])
        rows, cols = crop_box(image_shape, crop or {})
        minmax = None
        if needs_rescaling(dataset.dtype, nbit):
            samples = indices[::max(int(skip) // max(step, 1), 1)] \
                if skip > step else indices
            lows, highs = [], []
            for number, index in enumerate(samples):
                check_cancel(cancel_event)
                mat = np.asarray(read_slice(dataset, axis, index)[rows, cols],
                                 dtype=np.float32)
                finite = mat[np.isfinite(mat)]
                if finite.size:
                    lows.append(np.percentile(finite, low))
                    highs.append(np.percentile(finite, high))
                if progress is not None and number % 10 == 0:
                    progress(f"Sampling slice {number + 1}/{len(samples)} "
                             f"for the rescaling")
            if not lows:
                raise ValueError("No finite values to rescale!")
            minmax = (float(min(lows)), float(max(highs)))
        for number, index in enumerate(indices):
            check_cancel(cancel_event)
            mat = read_slice(dataset, axis, index)[rows, cols]
            if minmax is not None:
                gmin, gmax = minmax
                mat = np.clip(np.nan_to_num(np.asarray(mat, np.float32),
                                            nan=gmin), gmin, gmax)
                scale = (2 ** nbit - 1) / (gmax - gmin) if gmax > gmin else 0
                mat = (mat - gmin) * scale
            name = f"{prefix}.tif" if len(indices) == 1 else \
                f"{prefix}_{index:05d}.tif"
            Image.fromarray(cast(mat, out_dtype)).save(
                os.path.join(folder, name))
            written += 1
            if progress is not None and (number % 20 == 0 or
                                         number == len(indices) - 1):
                progress(f"Saving image {number + 1}/{len(indices)}")
    return written, minmax
