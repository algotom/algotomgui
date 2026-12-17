"""
Dataset picker: a folder tree (as in the Data browser) to select several
files and folders at once, in different folders. Used by the Data
reduction and Comparison viewer tabs.
"""

import os

from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog,
                               QDialogButtonBox, QFileDialog, QGridLayout,
                               QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QMessageBox, QPushButton,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout)

import algotomgui.lib.utilities as util
from algotomgui.lib.recon_rendering import LABEL_W

# Items a tab accepts: HDF/nxs files, folders of tif files (a tif file:
# its folder), other images
VOLUMES = ("hdf", "tif")
IMAGES = ("hdf", "tif", "image")
SIDE_W = 92
# Levels of folders opened by Expand all (read when expanded: the full
# depth could take long on large trees)
EXPAND_DEPTH = 2


def name_filters(kinds):
    exts = []
    if "hdf" in kinds:
        exts += util.HDF_EXT
    if "tif" in kinds:
        exts += util.TIF_EXT
    if "image" in kinds:
        exts += util.IMAGE_EXT
    return sorted({f"*{e}" for e in exts})


def accepted(path, kinds):
    """The dataset of a selected path (a tif file: its folder), or None if
    the tab doesn't accept it."""
    lower = path.lower()
    if os.path.isdir(path):
        return path if "tif" in kinds and \
            util.find_files(path, util.TIF_EXT) else None
    if "hdf" in kinds and lower.endswith(util.HDF_EXT):
        return path
    if lower.endswith(util.TIF_EXT):
        if "image" in kinds:
            return path
        if "tif" in kinds:
            return os.path.dirname(path)
    if "image" in kinds and lower.endswith(util.IMAGE_EXT):
        return path
    return None


def datasets_of(paths, kinds):
    """The datasets of selected paths, in order, without duplicates;
    (datasets, ignored paths)."""
    out, ignored = [], []
    for path in paths:
        dataset = accepted(os.path.abspath(path), kinds)
        if dataset is None:
            ignored.append(path)
        elif dataset not in out:
            out.append(dataset)
    return out, ignored


class DatasetPicker(QDialog):
    """Select datasets in a folder tree: Ctrl/Shift+click for several (in
    any folders)."""

    def __init__(self, parent, title, folder, kinds=VOLUMES, tip=""):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.kinds = kinds
        self.setMinimumSize(760, 560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        layout.setSpacing(util.UI_SPACING_L)
        grid = QGridLayout()
        grid.setHorizontalSpacing(util.UI_SPACING_L)
        grid.setVerticalSpacing(util.UI_SPACING_ML)
        grid.setColumnMinimumWidth(0, LABEL_W)
        grid.setColumnStretch(1, 1)
        grid.addWidget(QLabel("Folder"), 0, 0)
        self.edit_folder = QLineEdit()
        self.edit_folder.setToolTip("Folder shown in the tree: type a "
                                    "folder and press Enter.")
        self.edit_folder.returnPressed.connect(
            lambda: self.set_root(self.edit_folder.text().strip()))
        grid.addWidget(self.edit_folder, 0, 1)
        grid.addWidget(self.side_button("Up", "The parent folder.",
                                        self.go_up), 0, 2)
        grid.addWidget(self.side_button("Browse...", "Select the folder "
                                        "shown.", self.browse), 0, 3)
        layout.addLayout(grid)

        # Filled when a folder is expanded (as the tree of the Data
        # browser): no thread, fast on network file systems
        self.exts = tuple(f[1:] for f in name_filters(kinds))
        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(("Name", "Size", "Modified"))
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        header = self.tree.header()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setStretchLastSection(False)
        self.tree.setToolTip(
            (tip + "\n" if tip else "") + "Expand folders and select several "
            "items with Ctrl+click (one by one) or Shift+click (a range), in "
            "any folders. Double-click a folder to show it alone.")
        self.tree.itemExpanded.connect(self.fill_item)
        self.tree.itemSelectionChanged.connect(lambda: self.update_count())
        self.tree.itemDoubleClicked.connect(self.on_double_click)
        layout.addWidget(self.tree, 1)

        self.lbl_count = QLabel("")
        self.lbl_count.setStyleSheet("color: gray;")
        self.lbl_count.setWordWrap(True)
        layout.addWidget(self.lbl_count)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok |
                                   QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Add")
        for button in buttons.buttons():
            button.setMinimumWidth(100)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bottom = QHBoxLayout()
        bottom.setSpacing(util.UI_SPACING_L)
        self.btn_expand = self.side_button(
            "Expand all", f"Expand the folders shown and their sub-folders "
            f"({EXPAND_DEPTH} levels) to see their files.", self.expand_all)
        self.btn_collapse = self.side_button(
            "Collapse all", "Collapse all the folders.", self.collapse_all)
        for button in (self.btn_expand, self.btn_collapse):
            button.setFixedWidth(max(SIDE_W, button.sizeHint().width()))
            bottom.addWidget(button)
        bottom.addStretch(1)
        bottom.addWidget(buttons)
        layout.addLayout(bottom)
        self.resize(900, 640)
        self.set_root(folder if folder and os.path.isdir(folder)
                      else util.default_folder())
        self.update_count()

    def keyPressEvent(self, event):
        # Enter in the Folder field shows the folder (returnPressed), it
        # doesn't also press the default Add button
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and \
                self.focusWidget() is self.edit_folder:
            event.accept()
            return
        super().keyPressEvent(event)

    @staticmethod
    def side_button(text, tip, callback):
        button = QPushButton(text)
        button.setToolTip(tip)
        button.setFixedWidth(SIDE_W)
        button.setAutoDefault(False)
        button.clicked.connect(lambda _c=False: callback())
        return button

    # Folder shown
    def set_root(self, folder):
        folder = os.path.abspath(os.path.expanduser(folder or ""))
        if not os.path.isdir(folder):
            QMessageBox.warning(self, "Folder", f"No such folder: {folder}")
            self.edit_folder.setText(self.root)
            return
        self.root = folder
        self.tree.clear()
        self.fill_children(self.tree.invisibleRootItem(), folder)
        self.edit_folder.setText(folder)
        self.edit_folder.setCursorPosition(0)
        self.update_count()

    def go_up(self):
        parent = os.path.dirname(self.root)
        if parent and parent != self.root:
            self.set_root(parent)

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder shown",
                                                  self.root)
        if folder:
            self.set_root(folder)

    # Tree
    def entries(self, folder):
        """(folders, files) of a folder shown in the tree (no hidden ones;
        the files of the tab's kinds), in natural order."""
        try:
            with os.scandir(folder) as it:
                items = list(it)
        except OSError:
            return [], []
        dirs, files = [], []
        for entry in items:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    dirs.append(entry)
                elif entry.name.lower().endswith(self.exts):
                    files.append(entry)
            except OSError:
                continue
        key = lambda e: util.natural_key(e.name)
        return sorted(dirs, key=key), sorted(files, key=key)

    def fill_children(self, parent, folder):
        dirs, files = self.entries(folder)
        for entry in dirs + files:
            item = QTreeWidgetItem(parent)
            item.setText(0, entry.name)
            item.setData(0, Qt.UserRole, entry.path)
            try:
                stat = entry.stat()
                item.setText(2, datetime.fromtimestamp(
                    stat.st_mtime).strftime("%Y-%m-%d %H:%M"))
                if not entry.is_dir():
                    item.setText(1, util.format_bytes(stat.st_size))
                    item.setTextAlignment(1, Qt.AlignRight |
                                          Qt.AlignVCenter)
            except OSError:
                pass
            if entry.is_dir():
                # Expandable; filled when expanded
                QTreeWidgetItem(item)

    def fill_item(self, item):
        path = item.data(0, Qt.UserRole)
        if item.childCount() == 1 and item.child(0).data(
                0, Qt.UserRole) is None:
            item.takeChildren()
            self.fill_children(item, path)

    def item_of(self, path):
        """The tree item of a path under the folder shown (its folders
        expanded), or None."""
        try:
            rel = os.path.relpath(os.path.abspath(path), self.root)
        except ValueError:
            # Another drive
            return None
        if rel.startswith(".."):
            return None
        parent = self.tree.invisibleRootItem()
        item = None
        for part in rel.split(os.sep):
            children = [parent.child(i) for i in range(parent.childCount())]
            match = [c for c in children if c.text(0) == part]
            if not match:
                return None
            item = match[0]
            if os.path.isdir(item.data(0, Qt.UserRole)):
                self.fill_item(item)
            parent = item
        return item

    def on_double_click(self, item, _column):
        path = item.data(0, Qt.UserRole)
        if path and os.path.isdir(path):
            # Expanding is done by the tree; a folder without sub-folders
            # is shown alone (its files)
            QTimer.singleShot(0, self, lambda: self.set_root(path))

    def expand_all(self):
        """Expand the folders shown, EXPAND_DEPTH levels deep."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.tree.setUpdatesEnabled(False)
        try:
            items = [self.tree.topLevelItem(i)
                     for i in range(self.tree.topLevelItemCount())]
            for _level in range(EXPAND_DEPTH):
                # Folders: their children (or placeholder) make them
                # expandable; expanding reads them
                folders = [i for i in items if i.childCount()]
                for item in folders:
                    item.setExpanded(True)
                items = [item.child(i) for item in folders
                         for i in range(item.childCount())]
        finally:
            self.tree.setUpdatesEnabled(True)
            QApplication.restoreOverrideCursor()

    def collapse_all(self):
        self.tree.collapseAll()

    # Selection
    def selected_paths(self):
        paths = [i.data(0, Qt.UserRole) for i in self.tree.selectedItems()]
        return sorted({p for p in paths if p}, key=util.natural_key)

    def select_paths(self, paths):
        """Add items to the selection (their folders expanded)."""
        last = None
        self.tree.blockSignals(True)
        try:
            for path in paths:
                item = self.item_of(path)
                if item is None:
                    continue
                parent = item.parent()
                while parent is not None:
                    parent.setExpanded(True)
                    parent = parent.parent()
                item.setSelected(True)
                last = item
        finally:
            self.tree.blockSignals(False)
        if last is not None:
            self.tree.scrollToItem(last)
        self.update_count()

    def update_count(self, prefix=""):
        datasets, ignored = datasets_of(self.selected_paths(), self.kinds)
        text = f"{prefix}{len(datasets)} dataset(s) selected"
        if ignored:
            text += f"; {len(ignored)} item(s) not usable (folders without " \
                    f"tif files)"
        self.lbl_count.setText(text + ".")
        self.lbl_count.setToolTip("\n".join(datasets[:50]) + (
            f"\n... ({len(datasets)})" if len(datasets) > 50 else ""))

    def values(self):
        datasets, _ignored = datasets_of(self.selected_paths(), self.kinds)
        if not datasets:
            raise ValueError("Please select datasets!")
        return datasets


def pick_datasets(parent, title, folder, kinds=VOLUMES, tip="",
                  exec_func=None):
    """The datasets selected in a DatasetPicker ([] if cancelled)."""
    dialog = DatasetPicker(parent, title, folder, kinds, tip)
    run = exec_func or (lambda d: d.exec())
    result = []
    try:
        while run(dialog) == QDialog.Accepted:
            try:
                result = dialog.values()
                break
            except ValueError as error:
                QMessageBox.warning(dialog, "Select datasets", str(error))
        return result, dialog.root
    finally:
        dialog.deleteLater()
