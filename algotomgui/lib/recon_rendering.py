"""
Rendering of the reconstruction tabs (slice reconstruction): layouts
and widgets, built with the helpers of the rendering module.
"""

import json

from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QPlainTextEdit, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
                               QFrame, QToolButton, QComboBox,
                               QLabel, QGroupBox, QSpinBox, QStackedWidget,
                               QSizePolicy, QListWidget, QListWidgetItem,
                               QMessageBox, QAbstractItemView, QCheckBox,
                               QPushButton,
                               QLineEdit)

import algotomgui.lib.utilities as util
import algotomgui.lib.recon_core as core
import algotomgui.lib.recon_utilities as rutil
from algotomgui.lib.rendering import (BaseTab, SliderRow, ImageHistogram,
                                            LineProfileTool,
                                            image_profile_curves)

RING_FUNCTIONS = {name: f"algotom prep.removal.{func}"
                  for name, (func, _) in core.RING_METHODS.items()}
RING_LABELS = {"snr": "SNR", "la_size": "Large size", "sm_size": "Small size",
               "drop_ratio": "Drop ratio", "num_chunk": "Chunks",
               "apply_log": "Apply log", "wavelet_name": "Wavelet",
               "window_name": "Window", "smooth_strength": "Smoothing",
               "dim": "Dim"}
WAVELETS = ("db9", "db5", "db7", "db10", "sym8", "sym16", "coif5", "haar")


def format_value(value):
    if isinstance(value, bool) or isinstance(value, str):
        return str(value)
    return f"{value:g}"


def algotom_tip(module, function, name):
    """Tooltip of a parameter from the algotom docstring."""
    doc = rutil.algotom_param_docs(module, function).get(name)
    return f"algotom {module}.{function}: {doc}" if doc else \
        f"Parameter '{name}' of algotom {module}.{function}."


class NumberEdit(QLineEdit):
    """Line edit sized (with its current font) for a sample text."""

    def __init__(self, text, sample, tip=None):
        super().__init__(text)
        self.sample = sample
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        if tip:
            self.setToolTip(tip)

    def sizeHint(self):
        hint = super().sizeHint()
        hint.setWidth(self.fontMetrics().horizontalAdvance(self.sample) + 18)
        return hint

    def minimumSizeHint(self):
        return self.sizeHint()


class IndexSpin(QSpinBox):
    """Compact spin box of an index (sized for 5 digits, not for its
    maximum)."""

    def __init__(self, minimum, value, tip=None, special=None):
        super().__init__()
        self.setRange(minimum, 10000000)
        self.setValue(value)
        self.setKeyboardTracking(False)
        if special:
            self.setSpecialValueText(special)
        if tip:
            self.setToolTip(tip)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def sizeHint(self):
        hint = super().sizeHint()
        hint.setWidth(self.fontMetrics().horizontalAdvance("00000") + 34)
        return hint

    def minimumSizeHint(self):
        return self.sizeHint()


class SampleButton(QPushButton):
    """Button as wide (with its current font) as a button showing the
    widest of sample texts."""

    def __init__(self, text, samples):
        super().__init__(text)
        self.samples = samples
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def sizeHint(self):
        hint = super().sizeHint()
        probe = QPushButton()
        probe.setFont(self.font())
        widths = []
        for text in (self.text(),) + self.samples:
            probe.setText(text)
            widths.append(probe.sizeHint().width())
        hint.setWidth(max(widths))
        return hint

    def minimumSizeHint(self):
        return self.sizeHint()


class SampleLabel(QLabel):
    """Label as wide (with its current font) as a sample text, so the
    second fields of paired rows line up."""

    def __init__(self, text, sample, tip=None):
        super().__init__(text)
        self.sample = sample
        if tip:
            self.setToolTip(tip)

    def sizeHint(self):
        hint = super().sizeHint()
        hint.setWidth(max(hint.width(), self.fontMetrics().horizontalAdvance(
            self.sample)))
        return hint

    def minimumSizeHint(self):
        return self.sizeHint()


class ElidedLabel(QLabel):
    """One-line label shortened with '...' to its width (it never widens
    its parent)."""

    def __init__(self, text=""):
        super().__init__(text)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def minimumSizeHint(self):
        return QSize(0, super().sizeHint().height())

    def paintEvent(self, _event):
        painter = QPainter(self)
        text = self.fontMetrics().elidedText(self.text(), Qt.ElideRight,
                                             self.width())
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(self.rect(), Qt.AlignVCenter | Qt.AlignLeft, text)


# Width of the check box column of the step headers
STEP_CHECK_W = 18
# Space between the arrow, the number and check box, the name and summary
STEP_GAP = 6


class StepGroup(QFrame):
    """A step of the processing pipeline: a header (expand arrow, enable
    check box if the step can be turned off, title, and a summary of the
    settings when collapsed) above its parameters. A step turned off is
    collapsed."""

    def __init__(self, title):
        super().__init__()
        self.setObjectName("StepGroup")
        # As high as its content (a collapsed step: the header only)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.summary_func = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header = QWidget()
        self.header.setObjectName("StepHeader")
        self.header.setCursor(Qt.PointingHandCursor)
        # One height for all the headers (with or without a check box)
        self.header.setFixedHeight(util.BTN_H + 4)
        self.header.mousePressEvent = lambda _e: self.toggle()
        row = QHBoxLayout(self.header)
        row.setContentsMargins(2, 2, util.UI_MARGIN_M, 2)
        row.setSpacing(0)
        self.arrow = QToolButton()
        self.arrow.setObjectName("StepArrow")
        self.arrow.setAutoRaise(True)
        self.arrow.setFixedSize(18, 18)
        self.arrow.setToolTip("Show or hide the parameters.")
        self.arrow.clicked.connect(lambda _c=False: self.toggle())
        self.check = None
        # Number, check box and name in columns lined up across the steps
        number, _, name = title.partition(". ")
        if not (name and number.isdigit()):
            number, name = "", title
        self.number = QLabel(f"{number}." if number else "")
        self.number.setObjectName("StepTitle")
        self.number.setFixedWidth(
            self.number.fontMetrics().horizontalAdvance("9.") + 2)
        self.check_slot = QWidget()
        self.check_slot.setObjectName("StepCheckSlot")
        self.check_slot.setFixedWidth(STEP_CHECK_W)
        slot = QHBoxLayout(self.check_slot)
        slot.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel(name)
        self.title.setObjectName("StepTitle")
        self.summary = ElidedLabel("")
        self.summary.setObjectName("StepSummary")
        row.addWidget(self.arrow)
        row.addSpacing(STEP_GAP)
        row.addWidget(self.number)
        row.addWidget(self.check_slot)
        row.addSpacing(STEP_GAP)
        row.addWidget(self.title)
        row.addSpacing(STEP_GAP)
        row.addWidget(self.summary, 1)
        # Unnumbered (Scan): the name next to the arrow
        self.number.setVisible(bool(number))
        self.check_slot.setVisible(bool(number))
        layout.addWidget(self.header)
        self.body = QWidget()
        self.body.setObjectName("StepBody")
        layout.addWidget(self.body)
        self.set_expanded(True)

    def set_check(self, check):
        """The step's enable check box, in the header (before the name);
        ticking it expands the step, unticking it collapses it."""
        self.check = check
        check.setText("")
        check.setToolTip(check.toolTip() or "Enable this step.")
        self.check_slot.layout().addWidget(check)
        check.toggled.connect(self.set_expanded)
        check.toggled.connect(lambda _on: self.update_summary())
        self.set_expanded(check.isChecked())

    def toggle(self):
        self.set_expanded(not self.body.isVisibleTo(self))

    def set_expanded(self, expanded):
        self.body.setVisible(bool(expanded))
        self.arrow.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.update_summary()

    def is_expanded(self):
        return self.body.isVisibleTo(self)

    def update_summary(self):
        """The settings in one line, shown when collapsed."""
        if self.is_expanded():
            self.summary.setText("")
            return
        if self.check is not None and not self.check.isChecked():
            text = "Off"
        else:
            try:
                text = self.summary_func() if self.summary_func else \
                    self.default_summary()
            except Exception:
                text = ""
        self.summary.setText(text)
        self.summary.setToolTip(text)
        self.summary.update()

    def default_summary(self):
        """Choices and ticked options of the visible parameters."""
        parts = []
        for widget in self.body.findChildren(QWidget):
            if not widget.isVisibleTo(self.body):
                continue
            if isinstance(widget, QComboBox) and widget.currentText():
                parts.append(widget.currentText())
            elif isinstance(widget, QCheckBox) and widget.isChecked() and \
                    widget.text():
                parts.append(widget.text())
        return " · ".join(parts[:4])

    def watch(self):
        """Refresh the summary when a parameter changes."""
        for widget in self.body.findChildren(QWidget):
            for name in ("textChanged", "currentTextChanged", "valueChanged",
                         "toggled", "changed"):
                signal = getattr(widget, name, None)
                if signal is not None and hasattr(signal, "connect"):
                    try:
                        signal.connect(lambda *_a: self.update_summary())
                    except (TypeError, RuntimeError):
                        pass
                    break


def step_of(grid):
    """The StepGroup of a grid made by ReconTabUI.make_group."""
    widget = grid.parentWidget()
    while widget is not None and not isinstance(widget, StepGroup):
        widget = widget.parentWidget()
    return widget


PAIR_LABEL_SAMPLE = "Angle skip"
# Label column of the left panels (narrower than util.FORM_LABEL_W)
LABEL_W = 80


def make_pair(first, label=None, second=None, tip=None, middle=None):
    """Field, label and field with the same widths in all frames (a single
    field keeps the width of a first field). middle: a widget (e.g. a
    button) in place of the label, as wide."""
    widget = QWidget()
    layout = QGridLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setHorizontalSpacing(util.UI_SPACING_L)
    layout.addWidget(first, 0, 0)
    sample = SampleLabel(label or "", PAIR_LABEL_SAMPLE, tip)
    if middle is not None:
        middle.setFixedWidth(sample.sizeHint().width())
        sample = middle
    layout.addWidget(sample, 0, 1)
    if second is not None:
        layout.addWidget(second, 0, 2)
    else:
        layout.addWidget(QWidget(), 0, 2)
    for col in (0, 2):
        layout.setColumnStretch(col, 1)
    for item in (first, second):
        if item is not None:
            # Room for 4 digits, not for the largest value of a spin box
            extra = 22 if isinstance(item, QSpinBox) else 14
            item.setMinimumWidth(
                item.fontMetrics().horizontalAdvance("0000") + extra)
            item.setMaximumWidth(16777215)
            item.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return widget


def make_split_row(left, *right):
    """Row with a widget on the left (e.g. Enable, or None) and widgets
    aligned to the right (e.g. bool parameters)."""
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(util.UI_SPACING_L)
    if left is not None:
        layout.addWidget(left)
    layout.addStretch(1)
    for item in right:
        layout.addWidget(item)
    return widget


def make_row(*widgets, stretch_last=False):
    """Widget with the given widgets (or strings, as labels) in one row."""
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(util.UI_SPACING_L)
    for item in widgets:
        layout.addWidget(QLabel(item) if isinstance(item, str) else item)
    if not stretch_last:
        layout.addStretch(1)
    return widget


class RingRemovalList(QWidget):
    """Ordered list of ring removal methods (applied from top to bottom),
    with the parameters of the selected one below."""

    changed = Signal()

    def __init__(self, methods=rutil.DEFAULT_RING_METHODS):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(util.UI_SPACING_ML)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.setFixedHeight(3 * util.BTN_H)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setToolTip("Ring removal methods, applied in this order "
                             "(algotom prep.removal). Empty: none.")
        layout.addWidget(self.list)
        self.combo_method = BaseTab.make_combo(
            tuple(core.RING_METHODS), tip="Method added by Add.")
        btn_add = BaseTab.make_button("Add", self.add_selected,
                                      "Add the method at the end.")
        self.combo_method.setSizePolicy(QSizePolicy.Expanding,
                                        QSizePolicy.Fixed)
        buttons = [BaseTab.make_button(text, callback, tip) for text, callback,
                   tip in (("Up", lambda: self.move(-1), "Apply earlier."),
                           ("Down", lambda: self.move(1), "Apply later."),
                           ("Remove", self.remove, "Remove the method."))]
        # Three equal columns: Add as wide as Remove, below it
        rows = QWidget()
        grid = QGridLayout(rows)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(util.UI_SPACING_L)
        grid.setVerticalSpacing(util.UI_SPACING_ML)
        grid.addWidget(self.combo_method, 0, 0, 1, 2)
        grid.addWidget(btn_add, 0, 2)
        for col, button in enumerate(buttons):
            grid.addWidget(button, 1, col)
            grid.setColumnStretch(col, 1)
        for button in buttons + [btn_add]:
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        layout.addWidget(rows)
        self.editor = QWidget()
        self.editor_grid = QGridLayout(self.editor)
        self.editor_grid.setContentsMargins(0, 0, 0, 0)
        self.editor_grid.setHorizontalSpacing(util.UI_SPACING_L)
        self.editor_grid.setVerticalSpacing(util.UI_SPACING_ML)
        layout.addWidget(self.editor)
        self.list.currentRowChanged.connect(lambda _r: self.show_editor())
        for method in methods:
            self.add_method(method)

    def add_method(self, method, params=None):
        step = dict(core.ring_params(method, params or {}), method=method)
        item = QListWidgetItem()
        self.set_step(item, step)
        self.list.addItem(item)
        self.list.setCurrentItem(item)
        self.changed.emit()

    def add_selected(self):
        self.add_method(self.combo_method.currentText())

    @staticmethod
    def step_of(item):
        # Stored as JSON: Qt would reorder the keys of a dict
        return json.loads(item.data(Qt.UserRole))

    @staticmethod
    def set_step(item, step):
        item.setData(Qt.UserRole, json.dumps(step))
        item.setText(step["method"])
        values = ", ".join(f"{k}={format_value(v)}"
                           for k, v in step.items() if k != "method")
        item.setToolTip(f"{RING_FUNCTIONS[step['method']]}({values})")

    def move(self, offset):
        row = self.list.currentRow()
        target = row + offset
        if row < 0 or not 0 <= target < self.list.count():
            return
        item = self.list.takeItem(row)
        self.list.insertItem(target, item)
        self.list.setCurrentRow(target)
        self.changed.emit()

    def remove(self):
        row = self.list.currentRow()
        if row >= 0:
            self.list.takeItem(row)
            self.show_editor()
            self.changed.emit()

    def show_editor(self):
        """Entries of the selected method's parameters, two per row."""
        while self.editor_grid.count():
            widget = self.editor_grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        item = self.list.currentItem()
        if item is None:
            return
        step = self.step_of(item)
        function = core.RING_METHODS[step["method"]][0]
        names = [k for k in step if k != "method"]
        checks = []
        values = [n for n in names if not isinstance(step[n], bool)]
        for name in names:
            if isinstance(step[name], bool):
                check = QCheckBox(RING_LABELS.get(name, name.capitalize()))
                check.setToolTip(algotom_tip("prep.removal", function, name))
                check.setChecked(step[name])
                check.toggled.connect(
                    lambda on, n=name, i=item: self.set_param(i, n, on))
                checks.append(check)
        if checks:
            # Bool parameters on the right, below the values
            self.editor_grid.addWidget(make_split_row(None, *checks),
                                       (len(values) + 1) // 2, 0, 1, 4)
        for num, name in enumerate(values):
            tip = algotom_tip("prep.removal", function, name)
            value = step[name]
            label = RING_LABELS.get(name, name.capitalize())
            row, col = divmod(num, 2)
            if name in core.RING_CHOICES or name == "wavelet_name":
                items = WAVELETS if name == "wavelet_name" else \
                    core.RING_CHOICES[name]
                widget = BaseTab.make_combo(
                    items, tip=tip, editable=name == "wavelet_name")
                widget.setCurrentText(format_value(value))
                if widget.isEditable():
                    # Checked when typed in (not at each key) or picked
                    widget.lineEdit().editingFinished.connect(
                        lambda n=name, i=item, w=widget:
                        self.set_param(i, n, w.currentText(), w))
                    signal = widget.textActivated
                else:
                    signal = widget.currentTextChanged
                signal.connect(lambda text, n=name, i=item, w=widget:
                               self.set_param(i, n, text, w))
            else:
                widget = BaseTab.make_line_edit(format_value(value), tip=tip)
                widget.editingFinished.connect(
                    lambda n=name, w=widget, i=item:
                    self.set_param(i, n, w.text(), w))
            widget.setFixedHeight(util.BTN_H)
            self.editor_grid.addWidget(BaseTab.make_label(label, tip), row,
                                       2 * col)
            self.editor_grid.addWidget(widget, row, 2 * col + 1)

    def set_param(self, item, name, value, widget=None):
        step = self.step_of(item)
        if value == format_value(step[name]):
            return
        try:
            values = dict(step, **{name: value})
            step.update(core.ring_params(step["method"], values))
        except ValueError as error:
            QMessageBox.critical(self, "Error", str(error))
            if widget is not None:
                widget.blockSignals(True)
                if hasattr(widget, "setCurrentText"):
                    widget.setCurrentText(format_value(step[name]))
                else:
                    widget.setText(format_value(step[name]))
                widget.blockSignals(False)
            return
        self.set_step(item, step)
        self.changed.emit()

    def steps(self):
        """[{'method': name, parameter: value, ...}, ...] in order."""
        return [self.step_of(self.list.item(row))
                for row in range(self.list.count())]


class ReconTabUI(BaseTab):
    """Base of the reconstruction tabs: inputs on top (tomography data with
    its metadata, flat and dark fields), a left panel of processing steps
    and a view on the right; builders of the shared preprocessing groups."""

    def make_group(self, panel, title):
        """A collapsible step of the left panel; returns its grid."""
        group = StepGroup(title)
        grid = self.make_grid(group.body)
        # The fields end at the right edge of the header
        grid.setContentsMargins(util.UI_MARGIN_M, util.UI_SPACING_ML,
                                0, util.UI_MARGIN_M)
        grid.setColumnMinimumWidth(0, LABEL_W)
        grid.setColumnStretch(1, 1)
        panel.addWidget(group)
        self.step_groups = getattr(self, "step_groups", [])
        self.step_groups.append(group)
        return grid

    def set_step_check(self, grid, check, summary=None):
        """The enable check box of a step, moved to its header."""
        group = step_of(grid)
        group.set_check(check)
        if summary is not None:
            group.summary_func = summary
        return group

    def set_step_summary(self, grid, summary):
        step_of(grid).summary_func = summary

    def finish_steps(self):
        """Once built: the steps collapsed, their summaries following the
        parameters."""
        for group in getattr(self, "step_groups", []):
            group.watch()
            group.set_expanded(False)
            # Combo boxes narrower than their longest item (full list in
            # the popup), to fit the panel
            for combo in group.body.findChildren(
                    QComboBox, options=Qt.FindDirectChildrenOnly):
                combo.setSizeAdjustPolicy(
                    QComboBox.AdjustToMinimumContentsLengthWithIcon)
                combo.setMinimumContentsLength(8)

    # frame title, [(kind, row label, path tip, key label, key tip), ...]
    FRAMES = (
        ("Tomography data", (
            ("data", "Data",
             "Projections: an HDF/nxs file or a folder of tif files. Or "
             "type a scan number and press Enter (see Set rule).",
             "HDF key", "3D dataset of the projections."),
            ("metadata", "Angles",
             "Rotation angles: a metadata HDF/nxs (or JSON) file. Selecting "
             "it fills the data, angle key, flat and dark fields from the "
             "datasets or links at the read rule's paths (Data browser, Set "
             "rule; e.g. entry/data/data, entry/data/rotation_angle), if "
             "found.",
             "Angle key", "1D dataset of the rotation angles (degrees). "
             "Empty: angles uniformly spaced over 180 degrees."))),
        ("Flat and dark fields", (
            ("flat", "Flat",
             "Flat-field images: an HDF file (2D or 3D dataset), a tif file "
             "or a folder of tif files (averaged). Selecting it also fills "
             "the dark field with a '*dark*' item of the same folder, if "
             "found.",
             "HDF key", "2D or 3D dataset of the flat-field images."),
            ("dark", "Dark",
             "Dark-field images: an HDF file (2D or 3D dataset), a tif file "
             "or a folder of tif files (averaged). Selecting it also fills "
             "the flat field with a '*flat*' item of the same folder, if "
             "found. Empty: zeros (unless the data has dark images).",
             "HDF key", "2D or 3D dataset of the dark-field images."))),
    )

    SCAN_LABELS = {"standard": "Standard (180\u00b0)",
                   "360": "Half-acquisition (360\u00b0)"}
    DEFAULT_RING_METHODS = rutil.DEFAULT_RING_METHODS

    def __init__(self):
        super().__init__()
        self.layout_main = QVBoxLayout(self)
        self.layout_main.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                            util.UI_MARGIN_M, util.UI_MARGIN_M)
        self.layout_main.setSpacing(util.UI_SPACING_M)
        self.build_input_group()
        body = QHBoxLayout()
        body.setSpacing(util.UI_SPACING_L)
        self.build_left_panel(body)
        self.build_plots(body)
        self.layout_main.addLayout(body, 1)
        self.unify_widget_heights()

    def build_input_group(self):
        """Two frames side by side, two inputs each, one row per input:
        label, path, buttons, key, start and stop indices."""
        inputs = QHBoxLayout()
        inputs.setSpacing(util.UI_SPACING_L)
        self.path_edits = {}
        self.key_combos = {}
        self.range_spins = {}
        for title, rows in self.FRAMES:
            box = QGroupBox(title)
            grid = self.make_grid(box)
            grid.setColumnStretch(1, 3)
            grid.setColumnStretch(5, 2)
            for row, (kind, label, tip, key_label, key_tip) in enumerate(rows):
                grid.addWidget(self.make_label(label, tip), row, 0)
                edit = self.make_line_edit(tip=tip)
                edit.editingFinished.connect(
                    lambda k=kind: self.on_path_edited(k))
                grid.addWidget(edit, row, 1)
                # Path | File... | Folder... (Clear on the metadata row)
                grid.addWidget(self.make_compact_button(
                    "File", lambda k=kind: self.browse_input(k, False),
                    "Select a file."), row, 2)
                if kind == "metadata":
                    self.btn_clear = self.make_compact_button(
                        "Clear", self.clear_inputs, "Clear the inputs.")
                    grid.addWidget(self.btn_clear, row, 3)
                else:
                    grid.addWidget(self.make_compact_button(
                        "Folder", lambda k=kind: self.browse_input(k, True),
                        "Select a folder of tif files."), row, 3)
                grid.addWidget(self.make_label(key_label, key_tip), row, 4)
                combo = self.make_combo([], tip=key_tip, editable=True)
                combo.setMinimumWidth(util.SMALL_ENTRY_W)
                combo.view().setMinimumWidth(2 * util.MEDIUM_ENTRY_W)
                combo.currentTextChanged.connect(
                    lambda _t, c=combo: c.lineEdit().setCursorPosition(0))
                grid.addWidget(combo, row, 5)
                what = "angles" if kind == "metadata" else \
                    "tif files" if kind == "data" else "images"
                start_tip = (f"First index of the {what} used (axis 0 of "
                             f"the dataset or file order of a tif folder), "
                             f"e.g. to select the flat images of a file "
                             f"holding projections, flats and darks.")
                stop_tip = (f"Stop index (excluded, as in Python and HDF "
                            f"slicing: data[start:stop]) of the {what} "
                            f"used. 'Last': to the end.")
                spins = (IndexSpin(0, 0, start_tip),
                         IndexSpin(-1, -1, stop_tip, special="Last"))
                for col, (label, spin) in enumerate(
                        zip(("Start", "Stop"), spins)):
                    grid.addWidget(self.make_label(label, spin.toolTip()),
                                   row, 6 + 2 * col)
                    grid.addWidget(spin, row, 7 + 2 * col)
                self.range_spins[kind] = spins
                if kind == "metadata":
                    # Right-click: Add manually... (angles of a script)
                    edit.setContextMenuPolicy(Qt.CustomContextMenu)
                    edit.customContextMenuRequested.connect(
                        lambda pos, e=edit: self.angles_menu(e, pos))
                self.path_edits[kind] = edit
                self.key_combos[kind] = combo
            inputs.addWidget(box, 1)
        self.layout_main.addLayout(inputs, 0)

    @staticmethod
    def make_compact_button(text, callback, tip=None):
        """Input button, as wide as the widest input button, so the
        buttons line up in rows and columns."""
        button = SampleButton(text, ("File", "Folder", "Clear"))
        button.clicked.connect(lambda _checked=False: callback())
        if tip:
            button.setToolTip(tip)
        button.setFixedHeight(util.BTN_H)
        return button

    @staticmethod
    def make_spin(minimum, maximum, value, tip=None):
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        if tip:
            spin.setToolTip(tip)
        return spin

    def add_spin(self, grid, row, label, minimum, maximum, value, tip=None):
        grid.addWidget(self.make_label(label, tip), row, 0)
        spin = self.make_spin(minimum, maximum, value, tip)
        grid.addWidget(spin, row, 1)
        return spin

    def add_stack(self, grid, row, pages):
        """Stacked parameter pages under a method selector: {name: grid}.
        The stack takes the height of the current page only."""
        stack = QStackedWidget()
        grid.addWidget(stack, row, 0, 1, 2)
        grids = {name: self.make_page(stack) for name in pages}

        def fit_current(index):
            for num in range(stack.count()):
                stack.widget(num).setSizePolicy(
                    QSizePolicy.Preferred, QSizePolicy.Preferred
                    if num == index else QSizePolicy.Ignored)
            stack.adjustSize()

        stack.currentChanged.connect(fit_current)
        fit_current(0)
        return stack, grids

    @staticmethod
    def make_check(label, default, tip=None):
        check = QCheckBox(label)
        check.setChecked(bool(default))
        if tip:
            check.setToolTip(tip)
        return check

    def build_scan_type(self, grid, row=0):
        self.combo_scan = self.add_combo(
            grid, row, "Type", tuple(self.SCAN_LABELS.values()),
            tip="Standard: 180-degree scan. Half-acquisition: 360-degree scan "
                "with the rotation axis near one side of the field of view; "
                "the sinogram is extended (algotom extend_sinogram) before "
                "reconstruction.")

    def build_center_method(self, grid, row):
        """Parameters of the automatic center finding, depending on the scan
        type: find_center_vo (standard) or find_center_360."""
        stack, pages = self.add_stack(grid, row, tuple(self.SCAN_LABELS))
        page = pages["standard"]
        self.spin_center_radius = self.add_spin(
            page, 0, "Search radius", 1, 100000, 150,
            "find_center_vo: search range (pixels of the full-size image) "
            "around the middle of the cropped image (at most a quarter of "
            "its width).")
        self.edit_center_step = self.add_entry(
            page, 1, "Search step", "0.25",
            "find_center_vo: sub-pixel step of the fine search (pixels).")
        self.edit_center_ratio = self.add_entry(
            page, 2, "Ratio", "0.5",
            "find_center_vo: ratio between the sample size and the field of "
            "view (0 to 1), size of the mask of the metric.")
        self.check_center_dsp = self.make_check(
            "Downsample", True,
            "find_center_vo: downsample the sinogram for the coarse search "
            "(faster).")
        page.addWidget(make_split_row(None, self.check_center_dsp), 3, 0,
                       1, 2)
        page = pages["360"]
        self.spin_center_window = self.add_spin(
            page, 0, "Window width", 4, 100000, 150,
            "find_center_360: width (pixels of the full-size image) of the "
            "window used to find the overlap of the two halves.")
        self.combo_center_side = self.add_combo(
            page, 1, "Overlap side", ("Auto", "Left", "Right"),
            tip="find_center_360: side of the rotation axis (overlap). "
                "Auto: found automatically.")
        self.check_center_denoise = self.make_check(
            "Denoise", True,
            "find_center_360: apply a Gaussian filter before matching.")
        self.check_center_norm = self.make_check(
            "Normalize", True,
            "find_center_360: normalize the intensity of the two halves.")
        self.check_center_overlap = self.make_check(
            "Use overlap", False,
            "find_center_360: use the combination of the overlapping areas "
            "for the metric.")
        page.addWidget(make_split_row(
            None, self.check_center_denoise, self.check_center_norm,
            self.check_center_overlap), 2, 0, 1, 2)
        keys = tuple(self.SCAN_LABELS)
        self.combo_scan.currentTextChanged.connect(
            lambda text: stack.setCurrentIndex(keys.index(next(
                k for k, v in self.SCAN_LABELS.items() if v == text))))

    def build_ffc_group(self, panel, title):
        grid = self.make_group(panel, title)
        self.check_ffc = self.make_check(
            "Enable", True, "algotom prep.correction.flat_field_correction: "
            "(sinogram - dark) / (flat - dark).")
        self.check_use_dark = self.make_check(
            "Use dark", True, "Subtract the dark field (use_dark).")
        grid.addWidget(make_split_row(None, self.check_use_dark), 0, 0, 1, 2)
        self.edit_ratio = self.add_entry(
            grid, 1, "Ratio", "1.0",
            "Ratio between the exposure times of the projections and the "
            "flat field (ratio).")
        self.combo_ref_avg = self.add_combo(
            grid, 2, "Averaging", util.REF_AVERAGES,
            tip="Averaging of the flat-field and dark-field images. Median "
                "removes zingers but is slower.")
        self.check_ffc.toggled.connect(
            lambda on: [w.setEnabled(on) for w in (
                self.check_use_dark, self.edit_ratio, self.combo_ref_avg)])

        def summary():
            parts = [self.combo_ref_avg.currentText().capitalize()]
            if self.check_use_dark.isChecked():
                parts.append("Dark correction")
            if self.edit_ratio.text().strip() not in ("1", "1.0"):
                parts.append(f"Ratio {self.edit_ratio.text().strip()}")
            return " · ".join(parts)
        self.set_step_check(grid, self.check_ffc, summary)

    def build_distortion_group(self, panel, title):
        """Distortion correction (algotom polynomial backward model):
        centers and coefficients, typed or loaded from a text file."""
        grid = self.make_group(panel, title)

        def tip(name):
            return algotom_tip("prep.correction", "unwarp_projection", name)

        self.check_distortion = self.make_check(
            "Enable", False, "Correct the radial lens distortion: algotom "
            "unwarp_sinogram for sinograms, unwarp_projection for "
            "projections (and the flat and dark fields).")
        self.btn_load_distortion = self.make_button(
            "Load...", self.load_distortion,
            "Load the coefficients from a text file (algotom "
            "load_distortion_coefficient format: xcenter, ycenter, then "
            "factor0, factor1, ...; one 'name = value' per line).")
        # Load... under the Y center field
        grid.addWidget(make_pair(QWidget(), None, self.btn_load_distortion),
                       0, 1)
        self.edit_dist_xcenter = self.make_line_edit("0.0", tip=tip("xcenter"))
        self.edit_dist_ycenter = self.make_line_edit("0.0", tip=tip("ycenter"))
        grid.addWidget(self.make_label("X center", tip("xcenter")), 1, 0)
        grid.addWidget(make_pair(self.edit_dist_xcenter, "Y center",
                                 self.edit_dist_ycenter, tip("ycenter")),
                       1, 1)
        self.edit_dist_coefs = self.add_entry(
            grid, 2, "Coefficients", "", tip("list_fact") +
            " Separated by spaces or commas.")
        widgets = (self.edit_dist_xcenter, self.edit_dist_ycenter,
                   self.edit_dist_coefs)
        for widget in widgets:
            widget.setEnabled(False)
        self.check_distortion.toggled.connect(
            lambda on: [w.setEnabled(on) for w in widgets])

        def summary():
            coefs = [c for c in self.edit_dist_coefs.text().replace(
                ",", " ").split() if c]
            return (f"Center ({self.edit_dist_xcenter.text()}, "
                    f"{self.edit_dist_ycenter.text()}) · {len(coefs)} "
                    f"coefficient(s)")
        self.set_step_check(grid, self.check_distortion, summary)

    def build_crop_group(self, panel, title):
        grid = self.make_group(panel, title)
        self.spin_crop_left = self.make_spin(0, 100000, 0,
                                             "Pixels cropped on the left.")
        self.spin_crop_right = self.make_spin(0, 100000, 0,
                                              "Pixels cropped on the right.")
        grid.addWidget(self.make_label("Left", self.spin_crop_left.toolTip()),
                       0, 0)
        grid.addWidget(make_pair(self.spin_crop_left, "Right",
                                 self.spin_crop_right,
                                 self.spin_crop_right.toolTip()), 0, 1)

        def summary():
            parts = [(name, getattr(self, f"spin_crop_{name}", None))
                     for name in ("left", "right", "top", "bottom")]
            parts = [f"{name.capitalize()} {spin.value()}"
                     for name, spin in parts
                     if spin is not None and spin.value()]
            return " · ".join(parts) or "None"
        self.set_step_summary(grid, summary)
        return grid

    def build_downsampling_group(self, panel, title, angle_skip):
        grid = self.make_group(panel, title)
        self.spin_binning = self.make_spin(
            1, 30, 1, "Binning factor: each slice averages this many "
            "detector rows (around the slice) and columns. 1: full size.")
        grid.addWidget(self.make_label("Binning", self.spin_binning.toolTip()),
                       0, 0)
        grid.addWidget(make_pair(self.spin_binning), 0, 1)
        if angle_skip:
            self.spin_angle_skip = self.make_spin(
                1, 100, 1, "Angle downsampling factor n. 1: all "
                "projections.")
            method_tip = ("Angle downsampling. skip: use every n-th "
                          "projection. binning: average each n consecutive "
                          "projections and their angles (less noisy than "
                          "skip).")
            self.combo_angle_method = self.make_combo(core.ANGLE_METHODS,
                                                      tip=method_tip)
            grid.addWidget(self.make_label("Angles", method_tip), 1, 0)
            grid.addWidget(make_pair(self.combo_angle_method, "Factor",
                                     self.spin_angle_skip,
                                     self.spin_angle_skip.toolTip()), 1, 1)

        def summary():
            parts = [f"Binning {self.spin_binning.value()}"]
            if angle_skip:
                parts.append(f"Angle {self.combo_angle_method.currentText()}"
                             f" {self.spin_angle_skip.value()}")
            return " · ".join(parts)
        self.set_step_summary(grid, summary)

    def build_ring_group(self, panel, title):
        grid = self.make_group(panel, title)
        self.ring_list = RingRemovalList(self.DEFAULT_RING_METHODS)
        self.set_step_summary(grid, lambda: " → ".join(
            step["method"] for step in self.ring_list.steps()) or "None")
        grid.addWidget(self.ring_list, 0, 0, 1, 2)


class FewSlicesReconUI(ReconTabUI):
    """Slice reconstruction: the processing steps on the left, with
    the slices at the bottom; the reconstructed slices on the
    right."""

    WORKFLOW = "few_slices"
    OUTPUT_TITLE = "Slices"
    SCRIPT_NAME = rutil.FEW_SLICES_SCRIPT
    RUN_PREFIX = core.FEW_SLICES_PREFIX
    SLIDER_LABEL = ("Reconstructed slice", "Slices of the last run (the "
                    "title shows the detector row).")

    def build_recon_group(self, panel):
        """9. Reconstruction: method and its options."""
        grid = self.make_group(panel, "9. Reconstruction")
        self.check_recon = self.make_check(
            "Enable", True,
            "Reconstruct the slices. Unticked: the preprocessed sinograms "
            "(flat-field correction, cropping, binning, zinger and ring "
            "removal, phase filter) are saved instead, without finding the "
            "center of rotation.")
        self.combo_method = self.add_combo(
            grid, 1, "Method", tuple(core.RECON_METHODS),
            tip="FBP: filtered back-projection (GPU if available, else CPU). "
                "BPF: back-projection filtering (GPU if available, else CPU). "
                "DFI: direct Fourier inversion (CPU). Gridrec: needs tomopy. "
                "SIRT, CGLS: iterative methods, need astra-toolbox (GPU if "
                "available, else CPU, slower).")
        stack, pages = self.add_stack(grid, 2, tuple(core.RECON_METHODS))
        self.check_gpu = self.make_check(
            "Use GPU", True, "Use an Nvidia GPU if available (else the CPU).")
        pages["FBP"].addWidget(make_split_row(None, self.check_gpu), 0, 0,
                               1, 2)
        # BPF: its own GPU option (same setting as FBP)
        self.check_gpu_bpf = self.make_check(
            "Use GPU", True, "Use an Nvidia GPU if available (else the CPU).")
        pages["BPF"].addWidget(make_split_row(None, self.check_gpu_bpf), 0,
                               0, 1, 2)
        self.check_gpu.toggled.connect(self.check_gpu_bpf.setChecked)
        self.check_gpu_bpf.toggled.connect(self.check_gpu.setChecked)
        # Iterations of the iterative methods (one setting each)
        self.iteration_spins = {}
        for method, default in core.ITERATIVE_DEFAULTS.items():
            self.iteration_spins[method] = self.add_spin(
                pages[method], 0, "Iterations", 1, 100000, default,
                f"Number of iterations of {method} (astra-toolbox).")
        self.combo_method.currentIndexChanged.connect(stack.setCurrentIndex)

        def recon_tip(name):
            return algotom_tip("rec.reconstruction", "fbp_reconstruction",
                               name)

        self.combo_filter = self.add_combo(
            grid, 3, "Filter", (),
            tip="Smoothing filter of the method: algotom fbp/dfi_"
                "reconstruction (window functions), tomopy gridrec (through "
                "algotom gridrec_reconstruction). 'none': no filter.")
        self.edit_recon_ratio = self.add_entry(
            grid, 4, "Ratio", "1.0", recon_tip("ratio"))
        self.edit_angle_offset = self.add_entry(
            grid, 5, "Angle offset", "0.0",
            "Angle (degrees) added to the rotation angles: rotates the "
            "reconstructed slices.")
        self.check_recon_log = self.make_check(
            "Apply log", True, recon_tip("apply_log"))
        grid.addWidget(make_split_row(None, self.check_recon_log), 6, 0,
                       1, 2)
        self.combo_method.currentTextChanged.connect(self.fill_filters)
        self.fill_filters(self.combo_method.currentText())
        recon_widgets = (self.combo_method, stack, self.group_center,
                         self.check_recon_log) + tuple(
            grid.itemAtPosition(row, col).widget()
            for row in (1, 3, 4, 5) for col in (0, 1))
        self.check_recon.toggled.connect(
            lambda on: [w.setEnabled(on) for w in recon_widgets])
        self.check_recon.toggled.connect(
            lambda _on: self.fill_filters(self.combo_method.currentText()))

        def summary():
            method = self.combo_method.currentText()
            parts = [method]
            if self.combo_filter.isEnabled() and \
                    self.combo_filter.currentText():
                parts.append(self.combo_filter.currentText())
            if method in core.ITERATIVE_DEFAULTS:
                parts.append(f"{self.iteration_spins[method].value()} "
                             f"iterations")
            elif method in ("FBP", "BPF") and self.check_gpu.isChecked():
                parts.append("GPU")
            return " · ".join(parts)
        self.set_step_check(grid, self.check_recon, summary)

    def fill_filters(self, method, current=None):
        """Filters of a reconstruction method (none for SIRT, CGLS)."""
        combo = self.combo_filter
        current = current or combo.currentText()
        filters = core.RECON_FILTERS.get(method, ())
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(filters)
        if filters:
            combo.setCurrentText(current if current in filters else
                                 core.RECON_FILTER_DEFAULTS[method])
        combo.blockSignals(False)
        combo.setEnabled(bool(filters) and self.check_recon.isChecked())

    def build_selection_rows(self, grid):
        """Rows of the slices to process; returns the next row."""
        self.spin_start = self.add_spin(
            grid, 0, "Start slice", 0, 1000000, 0,
            "First detector row to reconstruct.")
        self.spin_stop = self.add_spin(
            grid, 1, "Stop slice", -1, 1000000, -1,
            "Last detector row to reconstruct (included). 'Last': the last "
            "row.")
        self.spin_stop.setSpecialValueText("Last")
        self.spin_step = self.add_spin(
            grid, 2, "Step", 1, 1000000, 100, "Step between the slices.")
        return 3

    def build_left_panel(self, layout):
        column = QVBoxLayout()
        column.setSpacing(util.UI_SPACING_L)
        panel = self.make_left_panel(column)

        grid = self.make_group(panel, "Scan")
        self.build_scan_type(grid)
        self.btn_load_config = self.make_button(
            "Load configuration...", self.load_config,
            "Load the parameters of an earlier run (parameters.json of a "
            "run folder, or the JSON file of a saved script) to repeat or "
            "adjust it: inputs, processing steps, slices and output.")
        grid.addWidget(self.btn_load_config, 1, 0, 1, 2)
        self.build_ffc_group(panel, "1. Flat-field correction")
        self.build_distortion_group(panel, "2. Distortion correction")
        self.build_crop_group(panel, "3. Cropping")
        self.build_downsampling_group(panel, "4. Downsampling",
                                      angle_skip=True)

        grid = self.make_group(panel, "5. Zinger removal")
        self.check_zinger = self.make_check(
            "Enable", True, "algotom prep.removal.remove_zinger.")
        self.edit_zinger_threshold = self.make_line_edit(
            "0.08", tip="Threshold to detect zingers, relative to the "
            "intensity of the flat-field corrected sinogram.")
        self.spin_zinger_size = self.make_spin(1, 50, 2,
                                               "Size of the median filter.")
        grid.addWidget(self.make_label(
            "Threshold", self.edit_zinger_threshold.toolTip()), 1, 0)
        grid.addWidget(make_pair(self.edit_zinger_threshold, "Size",
                                 self.spin_zinger_size,
                                 self.spin_zinger_size.toolTip()), 1, 1)
        self.check_zinger.toggled.connect(
            lambda on: [w.setEnabled(on) for w in
                        (self.edit_zinger_threshold, self.spin_zinger_size)])
        self.set_step_check(grid, self.check_zinger, lambda: (
            f"Threshold {self.edit_zinger_threshold.text()} · Size "
            f"{self.spin_zinger_size.value()}"))

        self.build_ring_group(panel, "6. Ring removal")

        grid = self.make_group(panel, "7. Phase filter")
        def phase_tip(name):
            return algotom_tip("prep.filtering", "fresnel_filter", name)

        self.check_phase = self.make_check(
            "Enable", False, "Fresnel filter (algotom "
            "prep.filtering.fresnel_filter, dim=1: applied to sinograms) "
            "for contrast enhancement.")
        self.edit_phase_ratio = self.make_line_edit(
            "100", tip=phase_tip("ratio"))
        self.edit_phase_pad = self.make_line_edit(
            "150", tip=phase_tip("pad"))
        self.check_phase_log = self.make_check(
            "Apply log", True, phase_tip("apply_log"))
        grid.addWidget(make_split_row(None, self.check_phase_log), 0, 0, 1, 2)
        grid.addWidget(self.make_label("Ratio", phase_tip("ratio")), 1, 0)
        grid.addWidget(make_pair(self.edit_phase_ratio, "Pad",
                                 self.edit_phase_pad, phase_tip("pad")),
                       1, 1)
        phase_widgets = (self.edit_phase_ratio, self.edit_phase_pad,
                         self.check_phase_log)
        for widget in phase_widgets:
            widget.setEnabled(False)
        self.check_phase.toggled.connect(
            lambda on: [w.setEnabled(on) for w in phase_widgets])
        self.set_step_check(grid, self.check_phase, lambda: (
            f"Ratio {self.edit_phase_ratio.text()} · Pad "
            f"{self.edit_phase_pad.text()}"
            + (" · Apply log" if self.check_phase_log.isChecked() else "")))

        grid = self.make_group(panel, "8. Center of rotation")
        self.group_center = grid.parentWidget()
        center_tip = ("Center of rotation in pixels of the uncropped "
                      "projection. 0.0: calculated automatically when "
                      "reconstructing.")
        grid.addWidget(self.make_label("Center", center_tip), 0, 0)
        self.edit_center = NumberEdit("0.0", "0000.00", center_tip)
        self.btn_center = self.make_button(
            "Auto", self.calculate_center,
            "Find the center on the sinogram of 'Sinogram index' (averaged "
            "over 'Averaging radius'): algotom find_center_vo (standard "
            "scan) or find_center_360 (half-acquisition scan).")
        self.btn_manual_center = self.make_button(
            "Manual", self.manual_find_center,
            "Open the Center finding tab with the inputs and scan "
            "type of this tab.")
        # As a pair: Auto under the pair labels, Manual under the second
        # fields
        grid.addWidget(make_pair(self.edit_center, None,
                                 self.btn_manual_center,
                                 middle=self.btn_center), 0, 1)
        self.spin_center_index = self.add_spin(
            grid, 1, "Sinogram index", -1, 1000000, -1,
            "Detector row whose sinogram is used to find the center. "
            "'Mid': the middle of the start and stop slices.")
        self.spin_center_index.setSpecialValueText("Mid")
        self.spin_average_radius = self.add_spin(
            grid, 2, "Averaging radius", 0, 1000000, 0,
            "Average the sinograms of rows index - radius to index + "
            "radius (one read) to find the center on a less noisy "
            "sinogram. 0: the sinogram of the index only.")
        self.build_center_method(grid, 3)

        def center_summary():
            value = self.edit_center.text().strip()
            return "Auto (when reconstructing)" if value in ("", "0", "0.0") \
                else f"Center {value}"
        self.set_step_summary(grid, center_summary)

        self.build_recon_group(panel)
        self.set_step_summary(self.step_groups[0].body.layout(),
                              lambda: self.combo_scan.currentText())
        self.finish_steps()
        panel.addStretch(1)

        box = QGroupBox(self.OUTPUT_TITLE)
        box.setFixedWidth(util.LEFT_PANEL_W + 24)
        grid = self.make_grid(box)
        grid.setColumnMinimumWidth(0, LABEL_W)
        grid.setColumnStretch(1, 1)
        row = self.build_selection_rows(grid)
        self.combo_format = self.add_combo(
            grid, row, "Format", core.RECON_FORMATS, current="hdf",
            tip="hdf: one reconstruction.hdf file (sinograms.hdf without "
                "reconstruction): entry/data/data, with the parameters in "
                "entry/parameters. tif: rec_#####.tif (sino_#####.tif) "
                "files and parameters.json.")
        # Slice reconstruction only: its parameters to the other tabs
        self.check_share = None
        if self.WORKFLOW == "few_slices":
            self.check_share = self.make_check(
                "Use same parameters for other tabs", True,
                "Apply the inputs, scan type and processing steps of this "
                "tab to the other tabs, when clicking Run or ticking this "
                "box: Center finding (steps 1-5; of 6. Method, only Apply "
                "log and Use GPU), Parameter tuning (steps 1-4 and 8), Full "
                "and Vertical reconstruction (steps 1-8; of 9., only Apply "
                "log and Use GPU). The slices and output are not changed.")
            row += 1
            grid.addWidget(self.check_share, row, 0, 1, 2)
        self.btn_save_config, self.btn_add_job = self.add_buttons(
            grid, row + 1, [("Save config/script...", self.save_config),
                            ("Add to job list", self.add_to_job_list)])
        self.btn_save_config.setToolTip(
            "Save these parameters as <name>.json, to load them later "
            "(Load configuration...) or use them as a workflow in the "
            "Workflow manager, and a Python script <name>.py running them "
            "(python <name>.py).")
        self.btn_add_job.setToolTip(
            "Add a job with these parameters (and this dataset) to the Workflow manager tab, as a draft; its workflow (in the Workflow manager) is updated, to apply it to other datasets (Batch add).")

        self.btn_run, self.btn_stop = self.add_buttons(
            grid, row + 2, [("Run", self.run_reconstruction),
                            ("Stop", self.stop_run)])
        self.btn_run.setToolTip(
            f"Create a new run folder <output base>/<name of the tomography "
            f"data folder>/{self.RUN_PREFIX}### with the script "
            f"({self.SCRIPT_NAME}), parameters.json and run.log, and run the "
            f"script with the local Python (output base and local Python: "
            f"Workflow manager tab).")
        self.btn_stop.setToolTip("Stop the running script.")
        self.btn_stop.setEnabled(False)
        column.addWidget(box, 0)
        layout.addLayout(column, 0)

    def build_plots(self, layout):
        right = QVBoxLayout()
        right.setSpacing(util.UI_SPACING_M)
        glw = self.make_plot_widget()
        self.p_img = self.add_plot(glw, 0, 0, "", "X (pixel)", "Y (pixel)",
                                   image=True)
        self.image_histogram = ImageHistogram(self)
        self.histogram = self.image_histogram.widget
        self.slider_index = SliderRow(*self.SLIDER_LABEL)
        self.slider_index.valueChanged.connect(lambda _v: self.show_slice())
        self.profile_tool = LineProfileTool(
            self, glw, self.p_img, *image_profile_curves(
                lambda: getattr(self.p_img.image_item, "raw_data", None)))
        self.btn_profile = self.make_button(
            "Line profile", self.profile_tool.show,
            "Intensity profile of a row (click the image) or a column "
            "(double-click) of the shown slice.")
        self.btn_profile.setFixedWidth(self.histogram.width())
        # Image | histogram, then slider | Line profile (under the
        # histogram)
        view = QGridLayout()
        view.setHorizontalSpacing(util.UI_SPACING_M)
        view.setVerticalSpacing(util.UI_SPACING_M)
        view.addWidget(glw, 0, 0)
        view.addWidget(self.histogram, 0, 1)
        view.addWidget(self.slider_index, 1, 0)
        view.addWidget(self.btn_profile, 1, 1)
        view.setColumnStretch(0, 1)
        view.setRowStretch(0, 1)
        right.addLayout(view, 1)
        self.lbl_output = QLabel("Script output:")
        self.lbl_output.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_output.setWordWrap(True)
        right.addWidget(self.lbl_output, 0)
        self.text_log = QPlainTextEdit()
        self.text_log.setReadOnly(True)
        self.text_log.setMaximumBlockCount(5000)
        self.text_log.setFixedHeight(round(8 * util.BTN_H * 2 / 3))
        self.text_log.setToolTip("Output of the running script (also saved "
                                 "as run.log in the run folder).")
        right.addWidget(self.text_log, 0)
        layout.addLayout(right, 1)
