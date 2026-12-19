# Algotom GUI

[![Tests](https://github.com/algotom/algotomgui/actions/workflows/tests.yml/badge.svg)](https://github.com/algotom/algotomgui/actions/workflows/tests.yml)

**Algotom GUI** (`algotomgui`) is a graphical interface for processing
parallel-beam tomography data with [Algotom](https://github.com/algotom/algotom),
from browsing raw data and tuning parameters to full reconstruction, data
reduction and batch processing on a local computer or on a Slurm cluster. It also makes distortion correction, vertical reconstruction, and half-acquisition reconstruction accessible with just a few clicks.


Design principles
=================
There are many GUIs for processing tomographic data, some of which also support workflow design. However, AlgotomGUI has 
several distinctive features:
- Simple yet flexible. It supports HDF/NXS files with different naming conventions, provides built-in workflows, and allows users 
  to add custom Python workflows. Users can run workflows locally or on a Slurm cluster through the same GUI.
- Reproducible workflows. Workflows and parameters are saved as Python scripts and JSON files, allowing users to rerun them outside 
  the GUI, locally or on a cluster.
- Flexible ring removal. Users can combine multiple ring removal methods in different orders to tackle challenging ring artifacts.
- Easy access to vertical slice reconstruction. This is useful for limited-angle tomography and samples with surfaces parallel to 
  the beam (e.g., battery layers).
- Easy access to well-known but less commonly used methods. Distortion correction and half-acquisition reconstruction can be 
  performed with just a few clicks.
- Preview results as soon as they are available using TIFF output or HDF5's SWMR feature.
- Easy batch processing. Processing multiple datasets, managing workflows, and handling checkpoints are straightforward.
- "Drinking your own champagne." The developer is also an active user of the software, helping to keep it practical and close to 
  users' needs.

Features
========

- **Data browser**: browse folders; preview images, HDF/NeXus, MetaImage (`.mhd`/`.raw`) and text files (right-click
  **Find...** or Ctrl+F to search the text); inspect HDF trees;
  convert tif stacks to HDF and HDF slices to tif; edit Python scripts.

  ![data_browser](https://github.com/algotom/algotomgui/raw/main/figs/data_browser.png)

- **Read rules for tomography beamline**: tell the GUI where your HDF/NeXus files
  keep the projections, angles, flat and dark fields (separate datasets, or
  one dataset with an *image key*, as at Diamond Light Source). Inputs are
  then filled automatically.

  ![rule](https://github.com/algotom/algotomgui/raw/main/figs/read_rule.png)

- **Reconstruction**: flat-field and distortion correction, cropping,
  downsampling, zinger and ring removal, phase filter, automatic or manual
  center finding, and FBP/DFI/Gridrec and other Algotom methods, on CPU or
  GPU. Standard (180°) and half-acquisition (360°) scans are supported.

  ![slice](https://github.com/algotom/algotomgui/raw/main/figs/slice_reconstruction.png)

- **Flexible selection** and combination of ring removal methods.

  ![ring](https://github.com/algotom/algotomgui/raw/main/figs/ring_method.png)

- **Manual center finding**: Tools for visually determining the center of rotation 
  using sinograms, projections, reconstructed slices, or vertical slices when 
  automated methods are unreliable due to motion artifacts, uncorrected distortions, 
  blurry images, or missing angles. Supports both standard and half-acquisition scans.

  ![center_finding](https://github.com/algotom/algotomgui/raw/main/figs/center_finding.png)

- **Vertical reconstruction**, a distinctive Algotom feature: reconstruct
  vertical slices, along the rotation axis, directly from the projections,
  without reconstructing the full volume first (Algotom's `vertrec`
  module). It is a fast way to view a sample along its height, or extract just the vertical
  sections of interest from large datasets or thin samples, saving time and storage. This feature also 
  simplifies the processing of limited-angle tomography data.

  ![ver_rec](https://github.com/algotom/algotomgui/raw/main/figs/vertical_reconstruction.png)

- **Parameter tuning and comparison**: reconstruct one slice with a range of
  values of a parameter, and compare up to 8 datasets side by side.
 
  ![tuning](https://github.com/algotom/algotomgui/raw/main/figs/tuning.png)

- **Data reduction**: crop, rescale (8/16-bit), downsample and reslice
  volumes; output to HDF, tif or MetaImage (`.mhd`, e.g. for Avizo,
  Dragonfly). Global min/max rescaling across datasets, useful for time-series tomography.

  ![reduction](https://github.com/algotom/algotomgui/raw/main/figs/data_reduction.png)

- **Workflow manager**: apply a workflow to many scans (e.g. scan numbers
  `74-80, 85`), and run the jobs on this computer or submit them to a Slurm
  cluster over SSH. Your own Python scripts (with or without `argparse`)
  can be run as jobs too.

  ![workflow](https://github.com/algotom/algotomgui/raw/main/figs/workflow.png)

## Installation

Python 3.10 or newer is required.

Using pip:

```bash
pip install algotomgui
```

Using conda:

```bash
conda install -c algotom algotomgui
```

From source:

```bash
git clone https://github.com/algotom/algotomgui.git
cd algotomgui
pip install .
```

Optional packages, used if installed:

- `tomopy` and `astra-toolbox` for their reconstruction methods (e.g.
  Gridrec), and `numba` with CUDA for GPU reconstruction. They are easiest to
  install with conda: `conda install -c conda-forge tomopy astra-toolbox`.
  Methods whose package is missing are reported when selected.

### Standalone app

To build a standalone app (a folder with an executable that runs without
Python), install PyInstaller in the environment of the GUI and run from the
repository root:

```bash
pip install pyinstaller
python build_exe_app.py
```

The app is written to `build_app/algotomgui/`; move the whole folder to
relocate it. Optional packages installed in the environment (tomopy, astra)
are bundled.

### Site presets (shared installations)

On a shared installation (e.g. `module load algotomgui`), a presets file
gives the settings of a user's **first run**: the Slurm node, the Python
of the Slurm jobs and of the local runs, and the Slurm resources. Once
users save their settings (Workflow manager), their values are used the
next times; an empty saved Slurm node or Slurm Python still takes the
preset (an empty Local Python is kept: the application runs the scripts).
A filled-in example of the template `cluster_default.json`:

```json
{
  "cluster_host": "login.cluster.org",
  "cluster_python": "/shared/envs/algotom/bin/python",
  "local_python": "/shared/envs/algotom/bin/python",
  "cluster_device": "GPU",
  "cluster_cpus": 16,
  "cluster_memory_gb": 64,
  "cluster_hours": 24,
  "cluster_minutes": 0
}
```

`cluster_device`: "CPU" or "GPU"; cores: 8, 16, 32 or 48; memory (GB): 16,
32, 64 or 128; hours: 0 to 24; minutes: a multiple of 5. Other names:
`cluster_user`, `output_base`, `input_base`. Entries starting with `_`
(notes) and empty values are ignored. The file is looked for, in order:

1. the path in the environment variable `ALGOTOMGUI_PRESETS` (e.g. set by
   the module file: `setenv ALGOTOMGUI_PRESETS /shared/algotomgui/presets.json`);
2. `algotomgui_presets.json` next to the executable of the standalone app:
   fill in `cluster_default.json` (repository root, empty template) before
   `python build_exe_app.py`, which copies it there (or give another file
   with `--presets`);
3. `<Python environment>/etc/algotomgui/algotomgui_presets.json`.

## Usage

```bash
algotomgui                    # or: algotomgui -b /path/to/data
```

`-b` sets the base folder of the Data browser.

A typical session:

1. **Data browser**: click **Select base** for your data and **Output base**
   for the results. If your files don't follow the default layout
   (`entry/data/data`, `entry/data/rotation_angle`, `entry/data/flat`,
   `entry/data/dark`), click **Set rule** first.
2. Right-click a scan file and choose **Use in other tabs as** → *Tomography
   data* (or *Angles*, for a metadata file). The inputs of all the
   processing tabs are filled. Shortcut: type a scan number (e.g. `55`) in
   the Data path and press Enter to fill the data, angles, flat and dark
   from the scan's folder (`scan_00055`), or in the Flat/Dark path for the
   flat and dark fields of another scan. The folders searched (in the
   input base, its parent or sub-folders) are set in **Set rule**
   (default: `tomography/metadata`, `tomography/raw_data`, `metadata`,
   `raw_data`, ...).
3. **Slice reconstruction**: enable the processing steps you need, find the
   center (**Auto**, or **Manual** in Center finding), and **Run** to check a
   few slices. Use **Parameter tuning** to compare values of a parameter.
4. **Full reconstruction** for the whole volume, **Vertical
   reconstruction** for vertical slices only, or **Add to job list** to
   apply the same parameters to many scans in the **Workflow manager**.

Hover a tab's name for a short summary of what it does; every field has a
tooltip.

Angles not stored in the data? Right-click the **Angles** field and choose
**Add manually...**: a short Python script (preset with
`np.linspace(0, 180, <number of projections>)`) computes `angles`, which are
saved under the output base (`custom_angles/`) and used as the Angles input.

## Tabs

| Tab | Purpose |
|---|---|
| Data browser | Browse, preview and convert data; set the input/output bases and the read rule. |
| Slice reconstruction | Reconstruct a few slices quickly to choose the processing parameters. |
| Center finding | Find the center of rotation by eye (projection, sinogram, slice or vertical-slice methods). |
| Parameter tuning | Reconstruct one slice for several values of a parameter. |
| Comparison viewer | Compare up to 8 datasets side by side, with line profiles and histograms. |
| Full reconstruction | Reconstruct all (or a range of) slices, chunk by chunk. |
| Vertical reconstruction | Reconstruct vertical slices along the rotation axis directly from the projections, without a full reconstruction. |
| Data reduction | Crop, rescale, downsample and reslice reconstructed volumes. |
| Workflow manager | Run workflows and custom scripts on many datasets, locally or on Slurm. |

## Outputs

Each run creates a new folder under the output base, e.g.
`<output base>/<scan>/full_reconstruction_001/`, containing:

- the generated script (a copy of the processing code, needing only numpy,
  h5py and Algotom), which can be rerun with `python <script>.py`;
- `parameters.json`, recording the parameters and the run status;
- the results (HDF or tif) and `run.log`.

**Save config/script...** in a tab saves both the parameters as JSON (to
reload later or use as a workflow) and a standalone Python script running
them (`<name>.json` and `<name>.py`).

Settings (bases, read rule, theme, Slurm resources, ...) are kept in
`~/.algotomgui/algotomgui_config.json`.
