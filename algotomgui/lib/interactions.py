"""
Interactions module for Algotom GUI.
Contains the user actions and calculations of the tabs, and the application
controller.
"""

import os
import sys
import json
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
import numpy as np

from PySide6.QtCore import (Qt, QTimer, QObject, QSignalBlocker,
                            QEventLoop)
from PySide6.QtGui import QIcon, QCursor
from PySide6.QtWidgets import (QApplication, QMessageBox, QFileDialog,
                               QTreeWidgetItem, QMenu, QInputDialog,
                               QLineEdit, QDialog)

import algotomgui.lib.rendering as ren
import algotomgui.lib.script_editor as editor
import algotomgui.lib.utilities as util
import algotomgui.lib.recon_utilities as rutil
from algotomgui.lib.base_logic import BaseLogic
from algotomgui.lib.recon_interactions import FewSlicesRecon
from algotomgui.lib.center_interactions import CenterFinder
from algotomgui.lib.tuning_interactions import ParameterTuning
from algotomgui.lib.full_interactions import FullRecon
from algotomgui.lib.vertical_interactions import VerticalRecon
from algotomgui.lib.reduction_interactions import DataReduction
from algotomgui.lib.job_interactions import JobManager
from algotomgui.lib.comparison_interactions import ComparisonViewer
import algotomgui.lib.convert_core as conv
from algotomgui.lib.convert_dialogs import (TifToHdfDialog,
                                                  HdfToTifDialog)

LOAD_LABELS = {"data": "Tomography data", "metadata": "Angles",
               "flat": "Flat field", "dark": "Dark field"}
# Tooltips of the tab headers: what each tab is for, in a few points (for
# users new to the GUI)
TAB_TIPS = {
    "Data browser": [
        "Start here: <b>Select base</b> (your data) and <b>Output base</b> "
        "(where all results go).",
        "Click a file to preview it (images, HDF slices, text); "
        "<b>Content...</b> shows an HDF file's tree.",
        "Right-click a file: <b>Use in other tabs as</b> data, angles, "
        "flat or dark field.",
        "Right-click also: Add to Workflow manager / Comparison viewer / "
        "Data reduction, Convert to HDF, Extract to tif, Edit script.",
        "<b>Line profile</b>, <b>Histogram</b>, <b>Flat-field...</b>: "
        "check the shown image.",
    ],
    "Slice reconstruction": [
        "Try parameters on a few slices, fast, before a full "
        "reconstruction.",
        "Inputs (top): from the Data browser (right-click), or File / "
        "Folder.",
        "Left: the processing steps 1-9, applied in order; tick "
        "<b>Enable</b> for the ones you need.",
        "8. Center of rotation: <b>Auto</b> to calculate it, "
        "<b>Manual</b> to pick it in Center finding.",
        "<b>Run</b>: a new run folder each time, so results can be "
        "compared; the slider browses the slices.",
        "<b>Use same parameters for other tabs</b>: Run (or ticking it) "
        "copies the inputs and steps to Center finding, Parameter tuning, "
        "Full and Vertical reconstruction.",
        "Good result: <b>Add to job list</b> (apply to other scans) or "
        "<b>Save config/script...</b>.",
    ],
    "Center finding": [
        "Find the center of rotation by eye; opened by <b>Manual</b> in "
        "the reconstruction tabs.",
        "6. Method <b>Using</b>: Projection or Sinogram (match two images "
        "with the shift slider), Slice, or Vertical slice.",
        "Slice: <b>Reconstruct</b> at a range of centers, browse them, "
        "<b>Use this center</b> (set in the reconstruction tabs too).",
        "<b>Use</b>: sets the center in the reconstruction tabs and goes "
        "back to the tab that opened it.",
        "<b>Add to list</b> / <b>Save</b>: a CSV of centers for many "
        "scans (Batch add).",
    ],
    "Parameter tuning": [
        "Compare values of one parameter on one slice (<b>Slice "
        "index</b>).",
        "Set the steps as in Slice reconstruction, then choose the "
        "<b>Parameter</b> and its <b>Values</b> (e.g. 100, 300, 500).",
        "<b>Run</b>, then scroll through the results: the title shows the "
        "value.",
        "Keep the best value in Slice reconstruction or the job list.",
    ],
    "Comparison viewer": [
        "View up to 8 datasets side by side: HDF files, tif folders, "
        "images (a tif file: that image alone).",
        "<b>Add...</b> (several at once), or Data browser right-click "
        "<b>Add to Comparison viewer</b>.",
        "<b>Synchronizing</b>: same slice, zoom and contrast for all; "
        "untick to browse each alone.",
        "<b>Line profile</b> and <b>Histogram</b> compare the images.",
    ],
    "Full reconstruction": [
        "Reconstruct all the slices (or <b>Start slice</b> to <b>Stop "
        "slice</b>) of a scan.",
        "Same steps as Slice reconstruction: tune there first, then "
        "<b>Load configuration...</b> or set them here.",
        "<b>Chunk</b>: slices processed together (lower it if memory "
        "runs out).",
        "<b>Run</b> here, or <b>Add to job list</b> to run many scans "
        "(e.g. on the cluster).",
    ],
    "Vertical reconstruction": [
        "Reconstruct vertical slices (along the rotation axis) of a "
        "standard 180-degree scan.",
        "9. Vertical reconstruction: detector columns <b>Start</b> to "
        "<b>Stop</b>, every <b>Step</b>.",
        "Same steps 1-8 as Slice reconstruction (inputs, flat-field, "
        "center...).",
        "<b>Run</b>, then browse the slices with the slider.",
    ],
    "Data reduction": [
        "Make reconstructed volumes smaller: crop, rescale to 8/16-bit, "
        "downsample, reslice.",
        "<b>Add...</b> HDF files or tif folders (several datasets, done "
        "one after another), or <b>Batch add...</b> by scan number (the "
        "latest full reconstruction of each scan).",
        "<b>Statistics</b>: <b>Get statistics</b>, then <b>Use as "
        "min/max</b> to rescale all with the same range.",
        "Output format: hdf, tif or mhd (e.g. for Avizo, Dragonfly).",
        "<b>Run</b>, or <b>Add to job list</b>.",
    ],
    "Workflow manager": [
        "Run the same processing on many scans, here or on the Slurm "
        "cluster.",
        "Workflow: the parameters of a tab (<b>Get from tab</b>, or "
        "<b>Add to job list</b> in the tab).",
        "<b>Add job...</b> (one scan) or <b>Batch add...</b> (scan "
        "numbers, e.g. 74-80, 85), then <b>Run all</b>.",
        "<b>Connect</b> (Settings) to submit to the cluster; not "
        "connected: jobs run here, one at a time.",
        "Select a job for its parameters, log and preview; "
        "<b>Cancel</b> / <b>Retry</b>. A job stuck as running (e.g. gone "
        "from the cluster): right-click <b>Mark as failed...</b>.",
        "Custom scripts: run your own Python scripts as jobs.",
    ],
}


def has_tifs(folder):
    """A folder with tif files; an unreadable folder has none."""
    try:
        return bool(util.find_files(folder, util.TIF_EXT))
    except OSError:
        return False


def tab_tip(title):
    """Rich-text tooltip of a tab header: its title and its points."""
    points = TAB_TIPS.get(title)
    if not points:
        return ""
    items = "".join(f"<li>{point}</li>" for point in points)
    return (f"<b>{title}</b><ul style='margin-left: 12px; "
            f"-qt-list-indent: 0;'>{items}</ul>")


# Key shown for the volume of an MHD/RAW file (Data browser preview)
MHD_KEY = "volume"


# ---------------------------------------------------------------------------
# Data browser
# ---------------------------------------------------------------------------

class BrowserTab(BaseLogic, ren.BrowserTabUI):
    """Browse folders, preview files and send them to the other tabs."""

    def __init__(self, base_folder=None):
        super().__init__()
        self.selected_folder = ""
        self.preview_file = ""
        # "images": slider over the images of the folder; "hdf": over the
        # slices of a dataset
        self.preview_mode = None
        self.folder_images = []
        self.hdf_shapes = {}
        # Shown 2D image: raw, as shown (flat-field corrected or not), its
        # title, and (axes, indices) of the slice of an HDF dataset
        self.preview_raw = None
        self.preview_shown = None
        self.preview_title = ""
        self.preview_slice = None
        # Line profile: (index, vertical) of the row or column
        self.profile = (None, False)
        self.histogram_levels = None
        self.histogram_settings = None
        # Loaded flat field: {"input", "method", "ratio", "flat"}
        self.flat_field = None
        self.flat_applied = False
        # HDF slices are read in a thread (a sinogram of a large dataset can
        # take long): the latest request is shown when its reading ends
        self.slice_request = None
        self.slice_thread = None
        self.slice_poll = QTimer(self)
        self.slice_poll.setInterval(30)
        self.slice_poll.timeout.connect(self.poll_slice_read)
        # Contrast changes from the histogram, applied at most every 60 ms
        self.levels_timer = QTimer(self)
        self.levels_timer.setSingleShot(True)
        self.levels_timer.setInterval(60)
        self.levels_timer.timeout.connect(self.apply_histogram_levels)
        self.p_preview.vb.sigRangeChanged.connect(
            lambda _view, _range, _changed: self.sync_profile_range())
        # Set by the controller: load_in_viewer(kind, path, hdf_key, viewer)
        # sets an input of the selected viewer and switches to it.
        self.load_in_viewer = None
        # Set by the controller: reduce_func(paths) adds datasets to the
        # Data reduction tab
        self.reduce_func = None
        # Set by the controller: compare_func(paths) adds datasets to the
        # Comparison viewer
        self.compare_func = None
        # Set by the controller: jobs_func(paths) adds jobs to the Workflow
        # manager
        self.jobs_func = None
        # Selects the output base (Workflow manager)
        self.output_base_func = None
        # Set by the controller: set_output_base_func(folder) sets the
        # output base, True if changed
        self.set_output_base_func = None
        self.show_output_base("")
        config = util.load_config() or {}
        # Hidden files and folders (names starting with '.') listed
        self.show_hidden = bool(config.get("show_hidden_files", False))
        base_folder = base_folder or config.get("base_folder") or \
            os.path.expanduser("~")
        if not os.path.isdir(base_folder):
            base_folder = os.path.expanduser("~")
        self.set_base_folder(base_folder)

    @ren.safe_call
    def edit_read_rule(self):
        """Set rule: the HDF paths of the data, angles, flat and dark fields
        used to fill the inputs from a file (kept for the next sessions)."""
        from algotomgui.lib.read_rule import ReadRuleDialog
        dialog = ReadRuleDialog(self, self.selected_folder or
                                self.base_folder)
        try:
            if (getattr(self, "exec_rule", None) or (lambda d: d.exec()))(
                    dialog) != QDialog.Accepted:
                return None
            values = dialog.values()
        finally:
            dialog.deleteLater()
        rule = util.set_read_rule(values)
        # The ranges of the inputs set with the old rule: reset
        if getattr(self, "rule_changed_func", None):
            self.rule_changed_func()
        kinds = ("data", "angles", "image_key") if \
            rule["layout"] == util.RULE_IMAGE_KEY else \
            ("data", "angles", "flat", "dark")
        self.set_status("Read rule: " + ", ".join(
            f"{k} = {rule[k]}" for k in kinds) + ".")
        return rule

    @ren.safe_call
    def select_output_base(self):
        """Output base of all the runs: kept by the Workflow manager."""
        if self.output_base_func is None:
            raise ValueError("No Workflow manager!")
        self.output_base_func()

    def show_output_base(self, folder):
        folder = (folder or "").strip()
        self.lbl_output_base.setText(folder or "not set")
        self.lbl_output_base.setToolTip(
            folder or "Not set yet: select it (Output base) before the "
            "first run.")

    def set_base_folder(self, folder):
        self.base_folder = os.path.abspath(folder)
        util.APP_BASE_FOLDER = self.base_folder
        self.lbl_base_folder.setText(self.base_folder)
        self.lbl_base_folder.setToolTip(self.base_folder)
        self.selected_folder = self.base_folder
        self.refresh_tree()

    def reveal_folder(self, path):
        """Select a folder in the tree (expanded down to it); a folder out of
        the base folder: its parent becomes the base folder (not saved)."""
        path = os.path.abspath(path)
        if not os.path.isdir(path):
            self.set_status(f"No such folder: {path}")
            return
        try:
            inside = os.path.commonpath([self.base_folder, path]) == \
                self.base_folder
        except ValueError:
            # Another drive
            inside = False
        if not inside:
            self.set_base_folder(os.path.dirname(path))
        item = self.tree.topLevelItem(0)
        rel = os.path.relpath(path, self.base_folder)
        for part in ([] if rel == "." else rel.split(os.sep)):
            # Children read again: the folder may be new
            self.on_tree_expand(item)
            item.setExpanded(True)
            children = [item.child(i) for i in range(item.childCount())]
            match = [c for c in children if c.text(0) == part]
            if not match:
                break
            item = match[0]
        self.tree.clearSelection()
        self.tree.setCurrentItem(item)
        item.setSelected(True)
        self.tree.scrollToItem(item)
        self.on_folder_select()

    def select_base_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select base folder",
                                                  self.base_folder)
        if folder:
            self.set_base_folder(folder)
            util.update_config(base_folder=self.base_folder)
            self.suggest_output_base()

    @staticmethod
    def suggested_output_base(base):
        """Output base suggested for an input base: <base>/tomography/
        processed, or <base>/processed if the base is a tomography
        folder."""
        base = os.path.abspath(base)
        if os.path.basename(base).lower() == "tomography":
            return os.path.join(base, "processed")
        return os.path.join(base, "tomography", "processed")

    def suggest_output_base(self):
        """After a new input base: its suggested output base is set if the
        folder exists (the user is told); else the user is asked to create
        it, choose another folder or keep the current output base.
        Returns "unchanged", "set", "created", "chosen" or "kept"."""
        suggested = self.suggested_output_base(self.base_folder)
        current = rutil.SETTINGS.get("output_base", "").strip()
        current = os.path.abspath(current) if current else ""
        if current == suggested:
            return "unchanged"
        run = getattr(self, "exec_output_check", None) or \
            (lambda b: b.exec())
        if os.path.isdir(suggested):
            if not self.set_output_base(suggested):
                return "kept"
            box = QMessageBox(
                QMessageBox.Information, "Output base",
                f"Output base set to the existing folder:\n{suggested}"
                + (f"\n\n(It was:\n{current})" if current else "")
                + "\n\nChange it with Output base if needed.", parent=self)
            run(box)
            self.set_status(f"Output base set to {suggested}.")
            return "set"
        box = QMessageBox(
            QMessageBox.Question, "Output base",
            f"Suggested output base for this input base:\n{suggested}\n\n"
            f"This folder doesn't exist. Create it and use it as the output "
            f"base?\n\nCurrent output base:\n{current or 'not set'}",
            parent=self)
        create = box.addButton("Create", QMessageBox.AcceptRole)
        choose = box.addButton("Choose another...", QMessageBox.ActionRole)
        box.addButton("Keep current", QMessageBox.RejectRole)
        box.setDefaultButton(create)
        run(box)
        clicked = box.clickedButton()
        if clicked is create:
            try:
                os.makedirs(suggested, exist_ok=True)
            except OSError as error:
                QMessageBox.critical(self, "Output base",
                                     f"Cannot create {suggested}:\n{error}")
                return "kept"
            if not self.set_output_base(suggested):
                return "kept"
            self.set_status(f"Output base created and set: {suggested}.")
            return "created"
        if clicked is choose:
            self.select_output_base()
            return "chosen"
        return "kept"

    def set_output_base(self, folder):
        """Set the output base (kept by the Workflow manager); False if it
        couldn't change (e.g. its local jobs are running)."""
        if self.set_output_base_func is None:
            return False
        return self.set_output_base_func(folder)

    def listed(self, name):
        return self.show_hidden or not name.startswith(".")

    def set_show_hidden(self, show):
        """List hidden files and folders, or not; the tree is read again,
        down to the selected folder (if still listed)."""
        self.show_hidden = bool(show)
        util.update_config(show_hidden_files=self.show_hidden)
        selected = self.selected_folder
        self.refresh_tree()
        self.selected_folder = self.base_folder
        if selected and os.path.abspath(selected) != self.base_folder:
            self.reveal_folder(selected)
        self.set_status("Hidden files and folders shown." if show else
                        "Hidden files and folders not shown.")

    def refresh_tree(self):
        self.tree.clear()
        item = QTreeWidgetItem(self.tree)
        item.setText(0, self.base_folder)
        item.setData(0, Qt.UserRole, self.base_folder)
        QTreeWidgetItem(item).setText(0, "")
        item.setExpanded(True)
        self.list_files.clear()
        self.show_preview_page("info")

    def on_tree_expand(self, item):
        path = item.data(0, Qt.UserRole)
        if not path or not os.path.isdir(path):
            return
        item.takeChildren()
        try:
            subfolders = sorted((d for d in os.listdir(path)
                                 if self.listed(d) and
                                 os.path.isdir(os.path.join(path, d))),
                                key=util.natural_key)
        except OSError as error:
            self.set_status(f"Error reading folder: {error}")
            return
        for sub in subfolders:
            child = QTreeWidgetItem(item)
            child.setText(0, sub)
            child_path = os.path.join(path, sub)
            child.setData(0, Qt.UserRole, child_path)
            try:
                with os.scandir(child_path) as entries:
                    has_kids = any(e.is_dir() and self.listed(e.name)
                                   for e in entries)
            except OSError:
                has_kids = False
            if has_kids:
                QTreeWidgetItem(child).setText(0, "")

    @staticmethod
    def current_selected(view):
        """The current (last clicked) item if selected, else the first
        selected item, or None."""
        item = view.currentItem()
        if item is not None and item.isSelected():
            return item
        items = view.selectedItems()
        return items[0] if items else None

    def on_folder_select(self):
        item = self.current_selected(self.tree)
        if item is None:
            return
        path = item.data(0, Qt.UserRole)
        if not path or not os.path.isdir(path) or \
                path == self.selected_folder and self.list_files.count():
            return
        self.selected_folder = path
        self.preview_file = ""
        self.preview_mode = None
        self.set_status(path)
        self.list_files.clear()
        try:
            with os.scandir(path) as it:
                files = sorted((f.name for f in it
                                if f.is_file() and self.listed(f.name)),
                               key=util.natural_key)
        except OSError as error:
            self.set_status(f"Error reading folder: {error}")
            return
        self.list_files.addItems(files)
        self.show_preview_page("info")
        self.lbl_preview_info.setText(f"{len(files)} file(s) in\n{path}")

    def selected_file(self):
        item = self.current_selected(self.list_files)
        if item is None:
            return ""
        return os.path.join(self.selected_folder, item.text())

    def on_file_select_change(self):
        QTimer.singleShot(util.FILE_SELECT_DEBOUNCE_MS, self,
                          self.preview_selected)

    def preview_selected(self):
        path = self.selected_file()
        if not path or path == self.preview_file:
            return
        self.preview_file = path
        self.set_status(path)
        ext = Path(path).suffix.lower()
        try:
            if ext in util.IMAGE_EXT:
                self.preview_image(path)
            elif ext in util.HDF_EXT:
                message = rutil.hdf_being_written(path)
                if message:
                    # Selected again later: checked again
                    self.preview_file = None
                    self.preview_mode = None
                    self.show_preview_page("info")
                    self.lbl_preview_info.setText(message)
                    self.set_status("File being written by a running "
                                    "script: not opened.")
                    return
                self.preview_hdf(path)
            elif ext in util.MHD_EXT:
                self.preview_mhd(path)
            elif ext in util.TEXT_EXT or util.is_text_file(path):
                self.preview_text(path)
            else:
                self.show_preview_page("info")
                size = util.format_bytes(os.path.getsize(path))
                self.lbl_preview_info.setText(f"No preview for this file "
                                              f"type.\n{path}\n{size}")
        except Exception as error:
            self.preview_mode = None
            self.show_preview_page("info")
            self.lbl_preview_info.setText(f"Can't preview the file:\n"
                                          f"{error}")

    def show_preview(self, mat, title):
        """Show a 2D image (zoom out only if its shape changed) or a 1D
        line."""
        if mat.ndim == 1:
            self.preview_raw = self.preview_shown = None
            self.profile_line.hide()
            self.show_plot_page(True)
            plot = self.p_preview_line
            plot.clear()
            plot.plot(np.arange(len(mat)), mat,
                      pen=ren.pg.mkPen(util.COLORS["blue"], width=1.2))
            plot.enableAutoRange()
            self.set_title(plot, title)
            return
        self.show_plot_page(False)
        # Contrast limits set in the histogram are kept for the next images
        # (folder images, HDF slices, other files) until reset; otherwise
        # each image gets automatic limits
        self.preview_raw = mat
        self.preview_title = title
        self.redisplay()

    def redisplay(self):
        """Show the current image, flat-field corrected if applied."""
        mat = self.preview_raw
        if mat is None:
            return
        title = self.preview_title
        shown = self.corrected(mat)
        if shown is not mat:
            title += " | flat-field corrected"
        self.preview_shown = shown
        old = getattr(self.p_preview.image_item, "raw_data", None)
        auto_range = old is None or np.shape(old) != shown.shape
        self.prepare_histogram()
        self.show_image(self.p_preview, shown, auto_range=auto_range)
        self.set_title(self.p_preview, title)
        self.update_histogram()
        self.update_profile()

    def preview_image(self, path):
        """Show an image file, with a slider over the images of its
        folder."""
        self.folder_images = [
            (row, os.path.join(self.selected_folder,
                               self.list_files.item(row).text()))
            for row in range(self.list_files.count())
            if self.list_files.item(row).text().lower().endswith(
                util.IMAGE_EXT)]
        paths = [p for _, p in self.folder_images]
        index = paths.index(path) if path in paths else 0
        self.preview_mode = "images"
        self.set_hdf_controls_visible(False)
        self.show_preview_page("image")
        self.setup_slice_row(0, "Image in folder", len(paths), index)
        self.hide_slice_rows(1)
        self.show_folder_image(index)

    def show_folder_image(self, index):
        self.preview_slice = None
        path = self.folder_images[index][1]
        mat = util.load_preview_image(path)
        self.show_preview(mat, f"{Path(path).name} | Image {index + 1}/"
                               f"{len(self.folder_images)} | (height, "
                               f"width) = {mat.shape}")

    def update_preview_slice(self):
        try:
            if self.preview_mode == "images":
                index = self.slice_rows[0][3].value()
                row, path = self.folder_images[index]
                # Select the file in the list without previewing it again
                self.preview_file = path
                self.list_files.blockSignals(True)
                self.list_files.setCurrentRow(row)
                self.list_files.blockSignals(False)
                self.list_files.scrollToItem(self.list_files.item(row))
                self.set_status(path)
                self.show_folder_image(index)
            elif self.preview_mode == "hdf":
                self.show_hdf_slice()
        except Exception as error:
            self.set_status(f"Can't preview: {error}")

    # Line profile, histogram and flat-field correction of the shown image
    def on_preview_click(self, _plot, point, double=False):
        mat = self.preview_shown
        if mat is None:
            return
        index = int(np.floor((point.x() if double else point.y()) + 0.5))
        if not 0 <= index < mat.shape[1 if double else 0]:
            return
        self.profile = (index, double)
        self.update_profile()

    def update_profile(self):
        mat = self.preview_shown
        index, vertical = self.profile
        if mat is not None and index is not None and \
                index >= mat.shape[1 if vertical else 0]:
            index = None
        if mat is None or index is None:
            self.profile_line.hide()
            self.profile_curve.setData([], [])
            self.lbl_profile.setText("Click the image for a row; "
                                     "double-click for a column.")
            return
        height, width = mat.shape
        if vertical:
            self.profile_line.setData([index, index], [-0.5, height - 0.5])
        else:
            self.profile_line.setData([-0.5, width - 0.5], [index, index])
        self.profile_line.show()
        line = mat[:, index] if vertical else mat[index]
        self.profile_curve.setData(np.arange(len(line)), line)
        self.sync_profile_range()
        self.set_label(self.p_profile, "bottom",
                       "Y (pixel)" if vertical else "X (pixel)")
        self.lbl_profile.setText(f"{'Column' if vertical else 'Row'} "
                                 f"{index} | {self.preview_title}")

    def sync_profile_range(self):
        """Profile range = range of the image shown along the profile
        (x for a row, y for a column), following zoom and pan, within the
        image (no margin)."""
        mat = self.preview_shown
        if mat is None or self.profile[0] is None:
            return
        vertical = self.profile[1]
        size = mat.shape[0 if vertical else 1]
        low, high = self.p_preview.vb.viewRange()[int(vertical)]
        low, high = max(low, 0.0), min(high, size - 1.0)
        if high <= low:
            low, high = 0.0, size - 1.0
        self.p_profile.setXRange(low, high, padding=0)

    def prepare_histogram(self):
        settings = (ren.display["scale"], ren.display["pmin"],
                    ren.display["pmax"], self.flat_applied)
        if settings != self.histogram_settings:
            self.histogram_levels = None
        self.histogram_settings = settings
        self.p_preview.image_item.contrast_levels = self.histogram_levels

    def update_histogram(self):
        mat = self.preview_shown
        if mat is None:
            self.histogram.setEnabled(False)
            return
        data = util.log_scale(mat) if ren.display["scale"] == "log" else \
            np.asarray(mat, np.float32)
        limits = self.histogram_levels
        if limits is None:
            limits = util.get_levels(data, ren.display["pmin"],
                                     ren.display["pmax"])
        self.histogram_limits = limits
        with QSignalBlocker(self.histogram.item):
            self.histogram_image.setImage(data, levels=limits,
                                          autoLevels=False)
            self.histogram.item.setLevels(*limits)
            self.histogram.item.setHistogramRange(
                *util.get_levels(data, 0, 100), padding=0.02)
        self.histogram.setEnabled(True)

    def on_histogram_levels_changed(self):
        if self.preview_shown is not None and not self.levels_timer.isActive():
            self.levels_timer.start()

    @ren.safe_call
    def apply_histogram_levels(self):
        if self.preview_shown is None:
            return
        low, high = self.histogram.item.getLevels()
        if not np.isfinite((low, high)).all() or high <= low:
            with QSignalBlocker(self.histogram.item):
                self.histogram.item.setLevels(*self.histogram_limits)
            raise ValueError("Contrast limits must be finite and Min < Max!")
        self.histogram_levels = self.histogram_limits = (low, high)
        self.p_preview.image_item.contrast_levels = self.histogram_levels
        self.render_image(self.p_preview.image_item)

    def apply_display_settings(self, auto_range=False):
        self.prepare_histogram()
        super().apply_display_settings(auto_range)
        self.update_histogram()

    def reset_histogram_contrast(self):
        self.histogram_levels = None
        self.apply_display_settings()

    def corrected(self, mat):
        """Flat-field corrected image if correction is applied and
        possible: a projection (same shape as the flat) or a sinogram (a 3D
        HDF dataset sliced along axis 1: the row of the flat)."""
        flat = self.flat_field
        if not self.flat_applied or flat is None:
            return mat
        ratio = flat["ratio"]
        if mat.shape == flat["flat"].shape:
            return util.flat_field_correct(mat, flat["flat"], None, ratio)
        context = self.preview_slice
        if context is not None and context[0] == 3 and \
                context[1] == [1] and mat.shape[1] == flat["flat"].shape[1] \
                and context[2][0] < flat["flat"].shape[0]:
            row = context[2][0]
            return util.flat_field_correct(mat, flat["flat"][row], None,
                                           ratio)
        self.set_status(f"Flat-field correction not applied: the image "
                        f"{mat.shape} doesn't match the flat field "
                        f"{flat['flat'].shape}.")
        return mat

    def browse_flat(self, folder):
        start = self.edit_flat_path.text().strip() or self.selected_folder
        if os.path.isfile(start):
            start = os.path.dirname(start)
        if folder:
            path = QFileDialog.getExistingDirectory(
                self.flat_dialog, "Select a folder of tif files (flat field)",
                start)
        else:
            path, _ = QFileDialog.getOpenFileName(
                self.flat_dialog, "Select a file (flat field)", start,
                util.TOMO_FILE_FILTER)
        if path:
            self.set_flat_path(path)

    def on_flat_path_edited(self):
        path = self.edit_flat_path.text().strip()
        if path != getattr(self.edit_flat_path, "last_path", ""):
            self.set_flat_path(path)

    @ren.safe_call
    def set_flat_path(self, path):
        """Set the flat-field path and its HDF keys."""
        self.edit_flat_path.setText(path)
        self.edit_flat_path.last_path = path
        combo = self.combo_flat_key
        combo.clear()
        if os.path.isfile(path) and path.lower().endswith(util.HDF_EXT):
            items = util.hdf_array_keys(path, 2, 3)
            keys = [k for k, _ in items]
            for key, shape in items:
                combo.addItem(key)
                combo.setItemData(combo.count() - 1, f"Shape: {shape}",
                                  Qt.ToolTipRole)
            combo.setCurrentText(util.guess_key(keys, util.FLAT_KEY_NAMES)
                                 or util.guess_data_key(keys))
            combo.lineEdit().setCursorPosition(0)
            combo.setEnabled(True)
        else:
            combo.setEnabled(False)

    def flat_input(self):
        path = self.edit_flat_path.text().strip()
        if not path:
            raise ValueError("Please select a flat field!")
        if not os.path.exists(path):
            raise ValueError(f"No such file or folder: {path}")
        key = self.combo_flat_key.currentText().strip() \
            if path.lower().endswith(util.HDF_EXT) else ""
        return path, key

    @ren.safe_call
    def apply_flat_field(self):
        if self.is_busy():
            raise ValueError("A calculation is running!")
        path, key = self.flat_input()
        ratio = util.to_number(self.edit_flat_ratio.text(), "Ratio")
        if ratio <= 0:
            raise ValueError("The ratio must be positive!")
        method = self.combo_flat_avg.currentText()
        loaded = self.flat_field
        if loaded is not None and loaded["input"] == (path, key) and \
                loaded["method"] == method:
            # Same flat field: only the ratio may have changed
            loaded["ratio"] = ratio
            self.on_flat_loaded(loaded)
            return

        def task(cancel_event):
            self.set_progress("Averaging the flat field...")
            flat = util.load_reference(path, key, method, None, cancel_event,
                                       self.set_progress, "flat field")
            return {"input": (path, key), "method": method, "ratio": ratio,
                    "flat": flat}

        # Blocks the Flat-field window only: the image, line profile and
        # histogram windows stay usable while loading
        self.run_worker(task, self.on_flat_loaded, "Flat-field correction",
                        "Loading the flat field...",
                        dialog_parent=self.flat_dialog)

    def on_flat_loaded(self, flat_field):
        self.flat_field = flat_field
        self.flat_applied = True
        self.set_flat_info("Flat-field corrected")
        self.redisplay()
        self.set_status("Flat-field correction applied to the shown images.")

    def remove_flat_field(self):
        if not self.flat_applied:
            return
        self.flat_applied = False
        self.set_flat_info("")
        self.redisplay()
        self.set_status("Showing raw images.")

    def preview_text(self, path):
        max_bytes = 5 * 1024 * 1024
        if os.path.getsize(path) > max_bytes:
            raise ValueError("The file is larger than 5 MB.")
        with open(path, "r", encoding="utf-8", errors="replace") as file:
            text = file.read()
        if path.lower().endswith(".json"):
            try:
                text = json.dumps(json.loads(text), indent=4)
            except ValueError:
                pass
        self.preview_mode = None
        self.text_preview.setPlainText(text)
        self.highlight_text(path)
        self.show_preview_page("text")

    def highlight_text(self, path=None):
        """Colors of Python, JSON, YAML and log files."""
        if path is not None:
            self.text_mode = ren.highlight_mode(path)
        if getattr(self, "highlighter", None) is not None:
            self.highlighter.setDocument(None)
            self.highlighter = None
        if getattr(self, "text_mode", None):
            self.highlighter = ren.MiniHighlighter(
                self.text_preview.document(), self.text_mode,
                ren.theme_is_dark())
            self.highlighter.rehighlight()

    def refresh_plot_theme(self):
        super().refresh_plot_theme()
        # Colors for the background of the new theme
        self.highlight_text()

    def preview_hdf(self, path):
        self.hdf_shapes = dict(util.hdf_array_keys(path, 1))
        self.preview_mode = "hdf"
        self.combo_preview_key.blockSignals(True)
        self.combo_preview_key.clear()
        for key, shape in self.hdf_shapes.items():
            self.combo_preview_key.addItem(f"{key}    {shape}", key)
        self.combo_preview_key.blockSignals(False)
        self.set_hdf_controls_visible(True)
        self.show_preview_page("image")
        if not self.hdf_shapes:
            self.hide_slice_rows()
            self.show_preview_page("info")
            self.lbl_preview_info.setText(
                f"No numeric array in\n{path}\nDouble-click the file to "
                f"show its content.")
            return
        self.on_preview_key_changed()

    def preview_mhd(self, path):
        """A MetaImage volume (.mhd header and .raw data): sliced as a 3D
        HDF dataset, one slice read at a time (read_raw_slice)."""
        _raw, shape = util.mhd_volume_info(path)
        self.hdf_shapes = {MHD_KEY: shape}
        self.preview_mode = "hdf"
        self.combo_preview_key.blockSignals(True)
        self.combo_preview_key.clear()
        self.combo_preview_key.addItem(f"{MHD_KEY}    {shape}", MHD_KEY)
        self.combo_preview_key.blockSignals(False)
        self.set_hdf_controls_visible(True)
        # No HDF content to show
        self.btn_hdf_content.setVisible(False)
        self.show_preview_page("image")
        self.on_preview_key_changed()

    def preview_key(self):
        return self.combo_preview_key.currentData() or ""

    def num_slice_axes(self):
        """Number of sliced axes: 1 for 3D datasets, 2 for 4D or more."""
        shape = self.hdf_shapes.get(self.preview_key(), ())
        return min(max(len(shape) - 2, 0), len(self.slice_rows))

    def on_preview_key_changed(self):
        shape = self.hdf_shapes.get(self.preview_key())
        if self.preview_mode != "hdf" or shape is None:
            return
        num_axes = self.num_slice_axes()
        for num, (_, _, combo, _) in enumerate(self.slice_rows):
            combo.blockSignals(True)
            combo.clear()
            if num < num_axes:
                axes = range(2 if len(shape) == 3 else len(shape))
                combo.addItems([str(i) for i in axes])
                combo.setCurrentIndex(num)
            combo.blockSignals(False)
        for num in range(num_axes):
            self.setup_axis_slider(num)
        self.hide_slice_rows(num_axes)
        self.try_show_hdf_slice()

    def on_preview_axis_changed(self, num):
        if self.preview_mode != "hdf" or num >= self.num_slice_axes():
            return
        combos = [row[2] for row in self.slice_rows]
        axis = combos[num].currentIndex()
        if self.num_slice_axes() == 2:
            other = combos[1 - num]
            if other.currentIndex() == axis:
                # The two sliced axes must differ
                free = next(i for i in range(other.count()) if i != axis)
                other.blockSignals(True)
                other.setCurrentIndex(free)
                other.blockSignals(False)
                self.setup_axis_slider(1 - num)
        self.setup_axis_slider(num)
        self.try_show_hdf_slice()

    def setup_axis_slider(self, num):
        shape = self.hdf_shapes[self.preview_key()]
        axis = self.slice_rows[num][2].currentIndex()
        self.setup_slice_row(num, "Index", shape[axis], show_axis=True)

    def try_show_hdf_slice(self):
        try:
            self.show_hdf_slice()
        except Exception as error:
            self.set_status(f"Can't preview '{self.preview_key()}': "
                            f"{error}")

    def show_hdf_slice(self):
        """Read the selected slice in a thread; the GUI stays responsive and
        only the latest request is shown."""
        key = self.preview_key()
        shape = self.hdf_shapes[key]
        rows = self.slice_rows[:self.num_slice_axes()]
        axes = [combo.currentIndex() for _, _, combo, _ in rows]
        indices = [slider.value() for _, _, _, slider in rows]
        self.slice_request = (self.preview_file, key, shape, axes, indices)
        if self.slice_thread is None:
            self.start_slice_read()

    def start_slice_read(self):
        request = self.slice_request
        path, key, _, axes, indices = request
        result = {}

        def target():
            try:
                if path.lower().endswith(util.MHD_EXT):
                    raw, _shape = util.mhd_volume_info(path)
                    result["mat"] = np.asarray(util.read_raw_slice(
                        raw, int(indices[0]), int(axes[0])),
                        dtype=np.float32)
                else:
                    result["mat"] = util.load_hdf_slice(path, key, axes,
                                                        indices)
            except Exception as error:
                result["error"] = error

        self.slice_thread = threading.Thread(target=target, daemon=True)
        self.slice_reading = (request, result, time.monotonic())
        self.slice_thread.start()
        self.slice_poll.start()

    def poll_slice_read(self):
        request, result, started = self.slice_reading
        if self.slice_thread.is_alive():
            if time.monotonic() - started > 0.5:
                self.set_status(f"Reading {request[1]}, axis "
                                f"{request[3]} index {request[4]}...")
            return
        self.slice_poll.stop()
        self.slice_thread = None
        if self.closing or self.preview_mode != "hdf":
            return
        if self.slice_request != request:
            # The selection changed while reading: read the latest one
            self.start_slice_read()
            return
        if "error" in result:
            self.set_status(f"Can't preview '{request[1]}': "
                            f"{result['error']}")
            return
        self.show_hdf_result(request, result["mat"])

    def show_hdf_result(self, request, mat):
        _, key, shape, axes, indices = request
        self.preview_slice = (len(shape), axes, indices)
        self.set_status(f"{self.preview_file} :: {key}")
        title = f"{key}: {shape}"
        for axis, index in zip(axes, indices):
            title += f" | Axis {axis}: {index}/{shape[axis] - 1}"
        if len(shape) > 4:
            title += " (other leading axes at 0)"
        self.show_preview(mat, title)

    def on_file_double_click(self, item):
        path = os.path.join(self.selected_folder, item.text())
        if path.lower().endswith(util.HDF_EXT):
            self.show_hdf_content(path)

    @ren.safe_call
    def show_hdf_content(self, path=None):
        """Window with the groups, datasets and attributes of an HDF
        file."""
        path = path or self.preview_file
        if not path or not path.lower().endswith(util.HDF_EXT):
            return
        self.check_not_written([path])
        # One window per file: shown again if already open
        windows = self.__dict__.setdefault("hdf_windows", {})
        key = os.path.abspath(path)
        window = windows.get(key)
        if window is None:
            window = ren.HdfContentWindow(self, path, util.hdf_nodes(path))
            window.datasetActivated.connect(self.preview_hdf_dataset)
            window.destroyed.connect(lambda _o=None, k=key:
                                     windows.pop(k, None))
            windows[key] = window
        window.showNormal()
        window.raise_()
        window.activateWindow()

    def preview_hdf_dataset(self, path, key):
        """Preview a dataset double-clicked in an HDF content window."""
        try:
            if path != self.preview_file or self.preview_mode != "hdf":
                self.preview_file = path
                self.preview_hdf(path)
            index = self.combo_preview_key.findData(key)
            if index < 0:
                self.set_status(f"'{key}' is not a numeric array: no "
                                f"preview.")
                return
            self.combo_preview_key.setCurrentIndex(index)
            self.set_status(f"{path} :: {key}")
        except Exception as error:
            self.set_status(f"Can't preview '{key}': {error}")

    def loadable_as(self, path):
        """Inputs of the Slice reconstruction tab a folder or file can
        be."""
        if self.load_in_viewer is None:
            return []
        lower = path.lower()
        if os.path.isdir(path):
            return ["flat", "dark"] if has_tifs(path) else []
        if lower.endswith(util.HDF_EXT):
            return ["data", "metadata", "flat", "dark"]
        if lower.endswith(".json"):
            return ["metadata"]
        if lower.endswith(util.TIF_EXT):
            return ["flat", "dark"]
        return []

    def add_load_menu(self, menu, path, selected=()):
        """Viewer input actions; {action: (kind, target)}."""
        loads = {}
        kinds = self.loadable_as(path)
        if kinds:
            sub = menu.addMenu("Use in other tabs as")
            for kind in kinds:
                loads[sub.addAction(LOAD_LABELS[kind])] = (kind, "few-slices")
        # The right-clicked item alone, or the selection it belongs to
        items = selected if path in selected else [path]
        compared = [p for p in items if self.comparable(p)]
        if compared and self.compare_func is not None:
            text = "Add to Comparison viewer" if len(compared) == 1 else \
                f"Add {len(compared)} items to Comparison viewer"
            loads[menu.addAction(text)] = ("compare", tuple(compared))
        # The selected HDF files and tif folders as volumes to reduce
        paths = [p for p in items if self.reducible(p)]
        if paths and self.reduce_func is not None:
            text = "Add to Data reduction" if len(paths) == 1 else \
                f"Add {len(paths)} items to Data reduction"
            loads[menu.addAction(text)] = ("reduce", tuple(paths))
        if paths and self.jobs_func is not None:
            text = "Add to Workflow manager" if len(paths) == 1 else \
                f"Add {len(paths)} items to Workflow manager"
            loads[menu.addAction(text)] = ("jobs", tuple(paths))
        return loads

    @staticmethod
    def comparable(path):
        """An image, an HDF file or a folder of tif files."""
        if os.path.isdir(path):
            return has_tifs(path)
        return path.lower().endswith(util.HDF_EXT + util.IMAGE_EXT)

    @staticmethod
    def reducible(path):
        """An HDF file or a folder of tif files (a volume)."""
        if os.path.isdir(path):
            return has_tifs(path)
        return path.lower().endswith(util.HDF_EXT)

    @staticmethod
    def check_not_written(paths):
        """Error if an HDF file is being written by a running script."""
        for path in paths:
            if path.lower().endswith(util.HDF_EXT):
                message = rutil.hdf_being_written(path)
                if message:
                    raise ValueError(message)

    @ren.safe_call
    def handle_load_action(self, load, path):
        kind, target = load
        self.check_not_written(list(target) if kind in (
            "compare", "reduce", "jobs") else [path])
        if kind == "compare":
            self.compare_func(list(target))
            return
        if kind == "reduce":
            self.reduce_func(list(target))
            return
        if kind == "jobs":
            self.jobs_func(list(target))
            return
        self.send_to_viewer(kind, path, target)

    def send_to_viewer(self, kind, path, viewer="few-slices"):
        key = ""
        if kind in ("data", "flat", "dark") and \
                path == self.preview_file and self.preview_mode == "hdf":
            key = self.preview_key()
        self.load_in_viewer(kind, path, key, viewer)

    def on_tree_context_menu(self, pos):
        item = self.tree.itemAt(pos)
        path = item.data(0, Qt.UserRole) if item else None
        if not path or not os.path.isdir(path):
            return
        menu = QMenu(self)
        try:
            self.tree_menu(menu, item, path)
        finally:
            menu.deleteLater()

    def tree_menu(self, menu, item, path):
        selected = sorted((i.data(0, Qt.UserRole) for i in
                           self.tree.selectedItems()
                           if i.data(0, Qt.UserRole)), key=util.natural_key)
        loads = self.add_load_menu(menu, path, selected)
        if loads:
            menu.addSeparator()
        act_convert = menu.addAction("Convert to HDF...") \
            if has_tifs(path) else None
        if act_convert is not None:
            menu.addSeparator()
        act_mkdir = menu.addAction("Make sub-folder")
        act_copy = menu.addAction("Copy folder path")
        menu.addSeparator()
        act_hidden = menu.addAction("Show hidden files")
        act_hidden.setCheckable(True)
        act_hidden.setChecked(self.show_hidden)
        act_delete = None
        if os.path.abspath(path) != self.base_folder:
            menu.addSeparator()
            act_delete = menu.addAction("Delete folder")
        chosen = menu.exec(QCursor.pos())
        if chosen is None:
            return
        if chosen in loads:
            self.handle_load_action(loads[chosen], path)
        elif chosen == act_mkdir:
            self.make_subfolder(path, item)
        elif chosen == act_copy:
            QApplication.clipboard().setText(os.path.normpath(path))
        elif chosen == act_hidden:
            self.set_show_hidden(act_hidden.isChecked())
        elif chosen is not None and chosen == act_convert:
            self.convert_to_hdf(path)
        elif chosen == act_delete:
            self.delete_folder(item, path)

    # Conversions (convert_core, convert_dialogs)
    @staticmethod
    def exec_dialog(dialog):
        return dialog.exec()

    def ask_values(self, dialog):
        """The values of a conversion dialog (None if cancelled)."""
        while self.exec_dialog(dialog) == QDialog.Accepted:
            try:
                return dialog.values()
            except ValueError as error:
                QMessageBox.critical(self, "Error", str(error))
        return None

    @ren.safe_call
    def convert_to_hdf(self, folder):
        """A folder of tif files to a 3D HDF dataset."""
        if self.is_busy():
            raise ValueError("A calculation is running!")
        dialog = TifToHdfDialog(self, folder)
        try:
            values = self.ask_values(dialog)
        finally:
            dialog.deleteLater()
        if values is None:
            return
        output = values["output"]
        if os.path.exists(output) and QMessageBox.question(
                self, "Replace", f"Replace {output}?") != QMessageBox.Yes:
            return

        def task(cancel_event):
            return conv.convert_tif_to_hdf(
                values["folder"], output, values["key"], values["dtype"],
                values["crop"], self.set_progress, cancel_event)

        def on_done(result):
            path, shape = result
            self.show_new_output(path)
            self.set_status(f"Converted to {path} ({values['key']}, "
                            f"{shape}, {values['dtype']}).")

        self.run_worker(task, on_done, "Convert to HDF",
                        f"Converting the tif files of {folder}...")

    @ren.safe_call
    def extract_to_tif(self, path):
        """Slices of an HDF dataset to tif files."""
        if self.is_busy():
            raise ValueError("A calculation is running!")
        key = self.preview_key() if path == self.preview_file else ""
        dialog = HdfToTifDialog(self, path, key, util.get_last_folder(
            self.folder_key("extract_tif"), fallback=False) or "")
        try:
            values = self.ask_values(dialog)
        finally:
            dialog.deleteLater()
        if values is None:
            return
        folder = values["folder"]
        if values["count"] == 1:
            # A single image: <prefix>.tif, replaced only if confirmed
            single = os.path.join(folder, f"{values['prefix']}.tif")
            if os.path.exists(single) and QMessageBox.question(
                    self, "File exists", f"{single} exists. Replace it?") \
                    != QMessageBox.Yes:
                return
        elif os.path.isdir(folder) and util.find_files(
                folder, util.TIF_EXT) and QMessageBox.question(
                    self, "Folder not empty", f"{folder} has tif files: "
                    f"files of the same names are replaced. Continue?") \
                != QMessageBox.Yes:
            return

        def task(cancel_event):
            return conv.export_hdf_to_tif(
                values["path"], values["key"], folder, values["axis"],
                values["start"], values["stop"], values["step"],
                values["crop"], values["nbit"], values["percentiles"],
                values["skip"], values["prefix"], self.set_progress,
                cancel_event)

        def on_done(result):
            count, minmax = result
            # Suggested next time
            self.remember_folder("extract_tif", folder)
            self.show_new_output(folder)
            rescale = "" if minmax is None else \
                f", rescaled from {minmax[0]:.6g} to {minmax[1]:.6g}"
            self.set_status(f"{count} {values['nbit']}-bit tif file(s) "
                            f"saved to {folder}{rescale}.")

        self.run_worker(task, on_done, "Extract to tif",
                        f"Extracting {values['key']} to tif files...")

    def show_new_output(self, path):
        """The folder of a new output read again (tree and file list)."""
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        parent = os.path.dirname(folder) if os.path.isdir(path) else folder
        item = self.find_tree_item(parent)
        if item is not None and item.isExpanded():
            self.on_tree_expand(item)
        if os.path.abspath(self.selected_folder) == os.path.abspath(
                parent):
            self.selected_folder = ""
            current = self.find_tree_item(parent)
            if current is not None:
                self.tree.setCurrentItem(current)
                current.setSelected(True)
            self.on_folder_select()

    def make_subfolder(self, folder, item=None):
        """Create a sub-folder, then refresh the tree item
        and the file list."""
        name, ok = QInputDialog.getText(self, "Make sub-folder",
                                        "Folder name:", QLineEdit.Normal, "")
        name = (name or "").strip()
        if not ok or not name:
            return
        if os.sep in name or (os.altsep and os.altsep in name):
            QMessageBox.warning(self, "Invalid name", "The folder name must "
                                "not contain path separators.")
            return
        new_dir = os.path.join(folder, name)
        if os.path.exists(new_dir):
            QMessageBox.warning(self, "Already exists",
                                f"The folder already exists:\n{new_dir}")
            return
        try:
            os.makedirs(new_dir)
        except OSError as error:
            QMessageBox.critical(self, "Error", f"Can't create the folder:"
                                                f"\n{error}")
            return
        if item is None:
            item = self.find_tree_item(folder)
        if item is not None:
            if item.isExpanded():
                self.on_tree_expand(item)
            elif item.childCount() == 0:
                QTreeWidgetItem(item).setText(0, "")
        self.set_status(f"Created: {new_dir}")

    def find_tree_item(self, path):
        """Loaded tree item of a folder, or None."""
        path = os.path.abspath(path)
        stack = [self.tree.topLevelItem(i)
                 for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            item_path = item.data(0, Qt.UserRole)
            if item_path and os.path.abspath(item_path) == path:
                return item
            stack.extend(item.child(i) for i in range(item.childCount()))
        return None

    @staticmethod
    def is_editable(path):
        """Python scripts and text files (as previewed as text)."""
        ext = Path(path).suffix.lower()
        if ext in util.TEXT_EXT:
            return True
        if ext in util.IMAGE_EXT or ext in util.HDF_EXT or \
                ext in util.MHD_EXT:
            return False
        return util.is_text_file(path)

    def edit_text_file(self, path):
        """Edit a script or text file; the list and the preview show the
        saved files."""
        saved = editor.edit_script(self, path,
                                   getattr(self, "exec_editor", None))
        if not saved:
            return None
        folder = os.path.dirname(saved)
        if os.path.normpath(folder) == os.path.normpath(
                self.selected_folder or ""):
            names = [self.list_files.item(i).text()
                     for i in range(self.list_files.count())]
            name = os.path.basename(saved)
            if name not in names:
                keys = [util.natural_key(n) for n in names]
                row = sum(k < util.natural_key(name) for k in keys)
                self.list_files.insertItem(row, name)
        if path == self.preview_file or saved == self.preview_file:
            self.preview_file = ""
            self.preview_selected()
        self.set_status(f"Saved: {saved}")
        return saved

    def rename_file(self, item, path):
        """Rename a file of the list."""
        old_name = os.path.basename(path)
        new_name, ok = QInputDialog.getText(self, "Rename file", "New name:",
                                            QLineEdit.Normal, old_name)
        new_name = (new_name or "").strip()
        if not ok or not new_name or new_name == old_name:
            return
        if os.sep in new_name or (os.altsep and os.altsep in new_name):
            QMessageBox.warning(self, "Invalid name", "The name must not "
                                "contain path separators.")
            return
        new_path = os.path.join(os.path.dirname(path), new_name)
        if os.path.exists(new_path):
            QMessageBox.warning(self, "Already exists",
                                f"The target already exists:\n{new_path}")
            return
        try:
            os.rename(path, new_path)
        except OSError as error:
            QMessageBox.critical(self, "Error", f"Can't rename the file:"
                                                f"\n{error}")
            return
        item.setText(new_name)
        if path == self.preview_file:
            self.preview_file = new_path
        self.set_status(f"Renamed to: {new_path}")

    def delete_folder(self, item, path):
        try:
            num = sum(len(files) for _, _, files in os.walk(path))
        except OSError:
            num = 0
        answer = QMessageBox.warning(
            self, "Delete folder",
            f"Permanently delete this folder and its content ({num} "
            f"file(s))?\n{path}\n\nThis can't be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        try:
            shutil.rmtree(path)
        except OSError as error:
            QMessageBox.critical(self, "Error", f"Can't delete the folder:"
                                                f"\n{error}")
            return
        deleted = os.path.abspath(path)
        parent = item.parent()
        if parent is not None:
            parent.removeChild(item)
        selected = os.path.abspath(self.selected_folder)
        if selected == deleted or selected.startswith(deleted + os.sep):
            self.list_files.clear()
            self.preview_file = ""
            self.preview_mode = None
            self.show_preview_page("info")
            self.lbl_preview_info.setText("Folder deleted.")
            if parent is not None:
                self.tree.setCurrentItem(parent)
        self.set_status(f"Deleted: {path}")

    def delete_file(self, item, path):
        answer = QMessageBox.warning(
            self, "Delete file",
            f"Permanently delete this file?\n{path}\n\nThis can't be "
            f"undone.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        try:
            os.remove(path)
        except OSError as error:
            QMessageBox.critical(self, "Error", f"Can't delete the file:"
                                                f"\n{error}")
            return
        self.list_files.takeItem(self.list_files.row(item))
        if path == self.preview_file:
            self.preview_file = ""
            self.preview_mode = None
            self.show_preview_page("info")
            self.lbl_preview_info.setText("File deleted.")
        self.set_status(f"Deleted: {path}")

    def on_file_context_menu(self, pos):
        if not self.selected_folder or not os.path.isdir(
                self.selected_folder):
            return
        item = self.list_files.itemAt(pos)
        menu = QMenu(self)
        try:
            self.file_menu(menu, item)
        finally:
            menu.deleteLater()

    def file_menu(self, menu, item):
        path = os.path.join(self.selected_folder, item.text()) if item \
            else self.selected_folder
        if item:
            try:
                stat = os.stat(path)
                # Creation time where the OS records it, else modification
                created = getattr(stat, "st_birthtime", None)
                label = "Created" if created else "Modified"
                date = datetime.fromtimestamp(created or stat.st_mtime)
                info = [f"Size: {util.format_bytes(stat.st_size)}",
                        f"{label}: {date:%Y-%m-%d %H:%M:%S}"]
            except OSError as error:
                info = [f"Can't read file info: {error}"]
            for text in info:
                menu.addAction(text).setEnabled(False)
            menu.addSeparator()
        selected = [os.path.join(self.selected_folder, i.text()) for i in
                    sorted(self.list_files.selectedItems(),
                           key=self.list_files.row)]
        loads = self.add_load_menu(menu, path, selected)
        if loads:
            menu.addSeparator()
        act_convert = act_extract = act_edit = None
        if item and self.is_editable(path):
            act_edit = menu.addAction(
                "Edit script..." if editor.is_python(path) else
                "Edit file...")
            menu.addSeparator()
        if item and path.lower().endswith(util.TIF_EXT):
            act_convert = menu.addAction("Convert to HDF...")
        elif item and path.lower().endswith(util.HDF_EXT):
            act_extract = menu.addAction("Extract to tif...")
        if act_convert or act_extract:
            menu.addSeparator()
        act_copy = menu.addAction("Copy full path") if item else None
        act_folder = menu.addAction("Copy folder path")
        act_mkdir = menu.addAction("Make sub-folder")
        act_rename = act_delete = None
        if item:
            act_rename = menu.addAction("Rename file")
            menu.addSeparator()
            act_delete = menu.addAction("Delete file")
        chosen = menu.exec(QCursor.pos())
        if chosen is None:
            return
        if chosen in loads:
            self.handle_load_action(loads[chosen], path)
        elif chosen == act_copy:
            QApplication.clipboard().setText(os.path.normpath(path))
        elif chosen == act_folder:
            QApplication.clipboard().setText(
                os.path.normpath(self.selected_folder))
        elif chosen == act_mkdir:
            self.make_subfolder(self.selected_folder)
        elif act_convert is not None and chosen == act_convert:
            self.convert_to_hdf(self.selected_folder)
        elif act_extract is not None and chosen == act_extract:
            self.extract_to_tif(path)
        elif act_edit is not None and chosen == act_edit:
            self.edit_text_file(path)
        elif chosen == act_rename:
            self.rename_file(item, path)
        elif chosen == act_delete:
            self.delete_file(item, path)


class AlgotomGuiInteraction(QObject):
    """Primary controller of the Algotom GUI application."""

    def __init__(self, base_folder=None):
        super().__init__()
        self.shut_down = False
        self.app = QApplication.instance() or QApplication(sys.argv)
        self.app.setApplicationName(util.APP_NAME)
        if os.path.exists(ren.ICON_PATH):
            self.app.setWindowIcon(QIcon(ren.ICON_PATH))
        self.app.aboutToQuit.connect(self.shutdown)
        self.app.setFont(ren.select_ui_font(point_size=util.FONT_SIZE))
        self.tooltip_wrapper = ren.ToolTipWrapper()
        self.app.installEventFilter(self.tooltip_wrapper)
        self.wheel_guard = ren.WheelGuard()
        self.app.installEventFilter(self.wheel_guard)
        self.dialog_cursor_guard = ren.DialogCursorGuard()
        self.app.installEventFilter(self.dialog_cursor_guard)
        config = util.load_config() or {}
        theme = config.get("theme", ren.DEFAULT_THEME)
        if theme not in ren.THEMES:
            theme = ren.DEFAULT_THEME
        ren.apply_theme(self.app, theme)
        self.browser = BrowserTab(base_folder)
        self.few_slices = FewSlicesRecon()
        self.tuning = ParameterTuning()
        self.comparison = ComparisonViewer()
        self.center = CenterFinder()
        self.full = FullRecon()
        self.vertical = VerticalRecon()
        self.reduction = DataReduction()
        self.jobs = JobManager()
        self.jobs.template_tabs = {"few_slices": self.few_slices,
                                   "center_finding": self.center,
                                   "parameter_tuning": self.tuning,
                                   "vertical_slices": self.vertical,
                                   "full_reconstruction": self.full,
                                   "data_reduction": self.reduction}
        # 'Add to job list' of the processing tabs
        for workflow, tab in self.jobs.template_tabs.items():
            tab.add_job_func = lambda w=workflow: self.jobs.add_job_of_tab(w)
        self.center.send_center_func = self.send_center
        self.center.use_center_func = self.apply_center
        # 'Use same parameters for other tabs' of the Slice reconstruction
        self.few_slices.share_params_func = self.share_params
        # Tab whose inputs went to the Center finding tab (Manual): it
        # receives the center (Use)
        self.center_target = self.few_slices
        for tab in (self.few_slices, self.tuning, self.full, self.vertical):
            tab.manual_find_func = \
                lambda state, t=tab: self.manual_find_center(state, t)
        rutil.ASK_OUTPUT_BASE = self.ask_output_base
        self.browser.rule_changed_func = self.reset_input_ranges
        # The output base: selected and shown in the Data browser
        self.browser.output_base_func = self.jobs.browse_output
        self.browser.set_output_base_func = self.set_output_base
        # Its folder dialog starts in the input base
        self.jobs.output_start_func = lambda: self.browser.base_folder
        self.jobs.edit_output.textChanged.connect(
            self.browser.show_output_base)
        self.browser.show_output_base(self.jobs.edit_output.text())
        self.tabs = [self.browser, self.few_slices, self.center,
                     self.tuning, self.comparison, self.full, self.vertical,
                     self.reduction, self.jobs]
        # Processing tabs: independent, but the Data browser sets the
        # inputs of all of them
        self.input_tabs = (self.few_slices, self.tuning, self.center,
                           self.full, self.vertical)
        for tab in self.input_tabs:
            tab.clear_all_func = self.clear_all_inputs
        self.worker_tabs = list(self.tabs)
        self.main_win = ren.MainWindow([(self.browser, "Data browser"),
                                        (self.few_slices,
                                         "Slice reconstruction"),
                                        (self.center, "Center finding"),
                                        (self.tuning, "Parameter tuning"),
                                        (self.comparison,
                                         "Comparison viewer"),
                                        (self.full, "Full reconstruction"),
                                        (self.vertical,
                                         "Vertical reconstruction"),
                                        (self.reduction, "Data reduction"),
                                        (self.jobs, "Workflow manager")])
        tab_widget = self.main_win.tab_widget
        for index in range(tab_widget.count()):
            tip = tab_tip(tab_widget.tabText(index))
            if tip:
                tab_widget.setTabToolTip(index, tip)
        # Warnings and errors: in the status bar and dialogs, not the
        # terminal
        from algotomgui.lib.messages import MessageRelay
        self.messages = MessageRelay(self.main_win.lbl_status.setText,
                                     lambda: self.main_win)
        self.messages.install()
        self.browser.load_in_viewer = self.load_in_viewer
        self.browser.reduce_func = self.reduce_paths
        self.browser.compare_func = self.compare_paths
        self.browser.jobs_func = self.job_paths
        self.main_win.combo_theme.blockSignals(True)
        self.main_win.combo_theme.setCurrentText(theme)
        self.main_win.combo_theme.blockSignals(False)
        self.main_win.combo_theme.currentTextChanged.connect(
            self.on_theme_changed)
        self.main_win.close_handler = self.on_close_requested
        win = self.main_win
        for combo in (win.combo_cmap, win.combo_scale, win.combo_aspect):
            combo.currentTextChanged.connect(
                lambda _t: self.on_display_changed())
        for edit in (win.edit_pmin, win.edit_pmax):
            edit.editingFinished.connect(self.on_contrast_entered)
        win.btn_reset.clicked.connect(self.reset_display)

    def load_in_viewer(self, kind, path, hdf_key="", viewer="few-slices"):
        """Set an input of all the processing tabs (the related inputs found
        are set too); the Data browser stays shown, to select the other
        inputs."""
        target = self.few_slices
        target.set_input(kind, path, hdf_key)
        self.copy_inputs(target)
        self.browser.set_status(f"{target.LABELS[kind]} of the processing "
                                f"tabs set to {path}.")

    def reduce_paths(self, paths):
        """Data browser -> datasets of the Data reduction tab (shown)."""
        self.main_win.tab_widget.setCurrentWidget(self.reduction)
        self.reduction.add_paths(paths)

    def job_paths(self, paths):
        """Data browser -> jobs of the Workflow manager (shown)."""
        self.main_win.tab_widget.setCurrentWidget(self.jobs)
        self.jobs.add_paths(paths)

    def copy_inputs(self, source):
        """Inputs of a tab -> the other processing tabs (each keeps its
        scan type)."""
        state = source.input_state()
        for tab in self.input_tabs:
            if tab is not source:
                tab.apply_input_state(state, scan_type=False)

    def manual_find_center(self, state, source=None):
        """Inputs and scan type of a reconstruction tab -> Center finding
        tab."""
        source = source or self.few_slices
        self.center.apply_input_state(state)
        self.center_target = source
        self.main_win.tab_widget.setCurrentWidget(self.center)
        name = self.main_win.tab_widget.tabText(
            self.main_win.tab_widget.indexOf(source))
        self.center.set_status(f"Inputs and scan type copied from the "
                               f"{name} tab.")

    def send_center(self, center):
        """Center found in the Center finding tab -> the reconstruction
        tabs; the tab its inputs came from (Slice reconstruction by
        default) is shown."""
        self.apply_center(center)
        target = self.center_target
        self.main_win.tab_widget.setCurrentWidget(target)

    def apply_center(self, center):
        """Center found in the Center finding tab -> the reconstruction
        tabs."""
        for tab in (self.few_slices, self.tuning, self.full, self.vertical):
            tab.edit_center.setText(f"{center:.2f}")
            tab.set_status(f"Center of rotation set to {center:.2f} "
                           f"(Center finding tab).")
        self.center.set_status(f"Center of rotation {center:.2f} set in "
                               f"the reconstruction tabs.")

    def share_params(self, params):
        """Inputs, scan type and processing steps of the Slice
        reconstruction -> the other processing tabs: Center finding
        (steps 1-5, not its method), Parameter tuning (steps 1-4 and 8),
        Full and Vertical reconstruction (steps 1-8); 'Apply log' and 'Use
        GPU' to the tabs with reconstruction options."""
        source = self.few_slices
        state = source.input_state()
        # Empty inputs (none selected yet) don't clear the other tabs'
        if not state["inputs"]["data"][0]:
            state = None
        log_gpu = {"apply_log": source.check_recon_log.isChecked(),
                   "gpu": source.check_gpu.isChecked()}
        for tab in self.input_tabs:
            if tab is source:
                continue
            if state is not None:
                tab.apply_input_state(state)
            else:
                tab.apply_scan_type(params["scan_type"])
        self.center.apply_preprocessing_params(params)
        self.center.apply_log_gpu(log_gpu)
        self.tuning.apply_preprocessing_params(params, rings=False)
        self.tuning.apply_center_params(params)
        for tab in (self.full, self.vertical):
            tab.apply_processing_params(params, recon=False)
            tab.apply_log_gpu(log_gpu)
        source.set_status("Inputs and parameters applied to the Center "
                          "finding, Parameter tuning, Full reconstruction "
                          "and Vertical reconstruction tabs.")

    def on_display_changed(self):
        """Apply the colormap, scale and aspect to the images of all tabs."""
        win = self.main_win
        aspect = win.combo_aspect.currentText()
        aspect_changed = aspect != ren.display["aspect"]
        ren.display.update(cmap=win.combo_cmap.currentText(),
                           scale=win.combo_scale.currentText(),
                           aspect=aspect)
        self.redraw_images(auto_range=aspect_changed)

    def on_contrast_entered(self):
        win = self.main_win
        try:
            pmin = util.to_number(win.edit_pmin.text(), "Min %")
            pmax = util.to_number(win.edit_pmax.text(), "Max %")
            if not 0 <= pmin < pmax <= 100:
                raise ValueError("Percentiles must satisfy 0 <= Min < Max "
                                 "<= 100!")
        except ValueError as error:
            QMessageBox.critical(win, "Error", str(error))
            win.edit_pmin.setText(f"{ren.display['pmin']:g}")
            win.edit_pmax.setText(f"{ren.display['pmax']:g}")
            return
        if (pmin, pmax) == (ren.display["pmin"], ren.display["pmax"]):
            return
        ren.display.update(pmin=pmin, pmax=pmax)
        self.redraw_images()

    def redraw_images(self, auto_range=False):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for tab in self.tabs:
                try:
                    tab.apply_display_settings(auto_range)
                except Exception as error:
                    tab.set_status(f"Error: {error}")
        finally:
            QApplication.restoreOverrideCursor()

    def compare_paths(self, paths):
        """Data browser -> datasets of the Comparison viewer (shown)."""
        self.main_win.tab_widget.setCurrentWidget(self.comparison)
        self.comparison.add_paths(paths)

    def reset_display(self):
        """Default contrast, and full view of the plots of the current
        tab."""
        win = self.main_win
        pmin, pmax = (float(v) for v in util.IMAGE_PERCENTILES)
        win.edit_pmin.setText(f"{pmin:g}")
        win.edit_pmax.setText(f"{pmax:g}")
        if (pmin, pmax) != (ren.display["pmin"], ren.display["pmax"]):
            ren.display.update(pmin=pmin, pmax=pmax)
            self.redraw_images()
        tab = win.tab_widget.currentWidget()
        if isinstance(tab, (BrowserTab, ComparisonViewer)):
            tab.reset_histogram_contrast()
        elif hasattr(tab, "reset_histogram"):
            tab.reset_histogram()
        if hasattr(tab, "reset_view"):
            tab.reset_view()
        else:
            for plot in getattr(tab, "plots", []):
                plot.enableAutoRange()

    def on_theme_changed(self, theme):
        self.main_win.setUpdatesEnabled(False)
        try:
            ren.apply_theme(self.app, theme)
            for tab in self.tabs:
                tab.refresh_plot_theme()
        finally:
            self.main_win.setUpdatesEnabled(True)
        util.update_config(theme=theme)

    def on_close_requested(self):
        """Stop running calculations. Return False to cancel closing."""
        busy = [tab for tab in self.tabs if tab.is_busy()]
        if busy:
            answer = QMessageBox.question(self.main_win, "Quit",
                                          "A calculation is running. Quit "
                                          "anyway?")
            if answer != QMessageBox.Yes:
                return False
        self.shutdown()
        return True

    def clear_all_inputs(self):
        """Clear of a processing tab: the inputs and their Start/Stop of
        all the processing tabs not running."""
        for tab in self.input_tabs:
            if not tab.is_busy():
                tab.clear_own_inputs()

    def reset_input_ranges(self):
        """Start/Stop of the inputs of all the processing tabs back to
        0/Last (a new read rule)."""
        for tab in self.input_tabs:
            tab.reset_ranges()

    def set_output_base(self, folder):
        """Output base of the Workflow manager (all the runs); True if it is
        now this folder."""
        folder = os.path.abspath(folder)
        self.jobs.edit_output.setText(folder)
        self.jobs.on_output_entered()
        return self.jobs.output_folder == folder

    def ask_output_base(self):
        """First run without an output base: the Data browser (where it is
        set) is shown and it is asked for, then the tab is shown again."""
        tabs = self.main_win.tab_widget
        current = tabs.currentWidget()
        tabs.setCurrentWidget(self.browser)
        folder = self.jobs.ask_output_base()
        if folder:
            tabs.setCurrentWidget(current)
        return folder

    def shutdown(self):
        """Cancel the running calculations, wait for them to stop (each
        step must finish first) and close the open HDF files. Called on
        closing the window and on quitting (e.g. Ctrl+C)."""
        if self.shut_down:
            return
        self.shut_down = True
        if rutil.ASK_OUTPUT_BASE == self.ask_output_base:
            rutil.ASK_OUTPUT_BASE = None
        busy = [tab for tab in self.worker_tabs if tab.worker is not None]
        # Stopping may take a while: shown (busy cursor and status)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.main_win.lbl_status.setText("Closing: stopping the running "
                                         "calculations...")
        QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)
        try:
            for tab in self.tabs:
                tab.closing = True
                # Scripts run as separate processes (slice reconstruction)
                if hasattr(tab, "stop_processes"):
                    tab.stop_processes()
            for tab in busy:
                tab.cancel_event.set()
            for tab in busy:
                tab.worker.join(util.EXIT_WAIT_S / len(busy))
                if tab.worker.is_alive():
                    self.main_win.lbl_status.setText(
                        f"Warning: a calculation of the "
                        f"{type(tab).__name__} didn't stop in time.")
            # Slice preview of the Data browser
            self.browser.slice_poll.stop()
            if self.browser.slice_thread is not None:
                self.browser.slice_thread.join(1.0)
        finally:
            QApplication.restoreOverrideCursor()
        for viewer in (self.few_slices, self.tuning, self.comparison,
                       self.center, self.full, self.vertical,
                       self.reduction):
            for data in viewer.loaded_datasets():
                try:
                    data.close()
                except Exception:
                    pass
        self.messages.uninstall()

    def run(self):
        self.main_win.show()
        self.main_win.center_on_screen()
        return self.app.exec()
