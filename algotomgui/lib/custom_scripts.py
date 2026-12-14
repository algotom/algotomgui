"""
Custom Python scripts of the Workflow manager: their argparse arguments and
the dialogs adding jobs with chosen values (the scripts are not changed).
"""

import ast
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox,
                               QGridLayout, QGroupBox, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QScrollArea,
                               QVBoxLayout, QWidget, QComboBox)

import algotomgui.lib.rendering as ren
import algotomgui.lib.utilities as util
import algotomgui.lib.job_core as jcore

TYPE_MAP = {"int": int, "float": float, "str": str, "bool": bool}
# Most jobs of a Batch add without confirmation
CONFIRM_JOBS = 100


# ---------------------------------------------------------------------------
# Arguments of a script (no GUI)
# ---------------------------------------------------------------------------

def parse_arguments(path):
    """The argparse arguments of a script, read from its source (as
    script_runner): ([{"flag", "name", "help", "type", "required",
    "default", "choices", "flag_only"}], has_argparse). flag_only: a
    store_true/store_false option (given or not)."""
    try:
        with open(path, "r", encoding="utf-8") as file:
            tree = ast.parse(file.read(), filename=path)
    except (OSError, SyntaxError, ValueError):
        return [], False
    arguments, has_argparse = [], False
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and
                isinstance(node.func, ast.Attribute) and
                node.func.attr == "add_argument"):
            continue
        has_argparse = True
        flags = [a.value for a in node.args if isinstance(a, ast.Constant)
                 and isinstance(a.value, str)]
        if not flags:
            continue
        # The long option if any (e.g. --rescale of -r, --rescale)
        flag = next((f for f in flags if f.startswith("--")), flags[0])
        kw = {k.arg: k.value for k in node.keywords if k.arg}

        def literal(key, default=None):
            try:
                return ast.literal_eval(kw[key]) if key in kw else default
            except (ValueError, SyntaxError, TypeError):
                return default

        action = literal("action", "")
        arg_type = str
        if isinstance(kw.get("type"), ast.Name):
            arg_type = TYPE_MAP.get(kw["type"].id, str)
        flag_only = action in ("store_true", "store_false")
        default = literal("default")
        if flag_only:
            arg_type = bool
            default = False
        help_text = literal("help", "") or ""
        if not isinstance(help_text, str):
            help_text = ""
        choices = literal("choices")
        arguments.append({
            "flag": flag, "name": flag.lstrip("-"),
            "help": help_text.replace("%(default)s", str(default)),
            "type": arg_type,
            "required": bool(literal("required", False)) or
            not flag.startswith("-"),
            "default": default,
            "choices": list(choices) if isinstance(choices, (list, tuple))
            else None,
            "flag_only": flag_only})
    return arguments, has_argparse


def check_value(argument, text):
    """A value of an argument (text) cast to its type, as text (booleans:
    True/False)."""
    text = text.strip()
    if argument["type"] in (int, float):
        try:
            value = float(text)
            if argument["type"] is int:
                if value != int(value):
                    raise ValueError
                value = int(value)
        except ValueError:
            raise ValueError(f"{argument['flag']}: '{text}' is not "
                             f"{'an integer' if argument['type'] is int else 'a number'}!")
        text = str(value)
    if argument["choices"] and text not in [str(c) for c in
                                            argument["choices"]]:
        raise ValueError(f"{argument['flag']}: '{text}' is not one of "
                         f"{', '.join(map(str, argument['choices']))}!")
    return text


def split_list(argument, text):
    """Items of a list argument, not checked yet: comma-separated (as
    cluster_runner); integers also as ranges (74-80, 90-100:2)."""
    text = str(text).strip()
    if not text:
        return []
    if argument["type"] is int:
        try:
            return [str(v) for v in jcore.parse_scan_numbers(text)]
        except ValueError:
            pass
    return [part.strip() for part in text.split(",") if part.strip()]


def parse_list(argument, text):
    """Values of a list argument (checked against its type and choices)."""
    return [check_value(argument, item)
            for item in split_list(argument, text)]


def list_lengths(arguments, values, lists):
    """{flag: number of values} of the arguments ticked as lists; raises
    an error if a list is empty or the lists differ in length."""
    lengths = {}
    for argument in arguments:
        flag = argument["flag"]
        if lists.get(flag) and not argument["flag_only"]:
            lengths[flag] = len(split_list(argument, values.get(flag, "")))
            if not lengths[flag]:
                raise ValueError(f"{flag}: please give the list of values!")
    if len(set(lengths.values())) > 1:
        raise ValueError("The lists must have the same number of values ("
                         + ", ".join(f"{f}: {n}" for f, n in lengths.items())
                         + ").")
    return lengths


def expand_jobs(arguments, values, lists):
    """Arguments of the jobs of a Batch add: {flag: text} values, {flag:
    True} for those given as lists (equal lengths). Returns [{flag:
    value}] (one per job) and the flag naming the jobs (the first list)."""
    # Lengths of the lists first, before checking each value
    list_lengths(arguments, values, lists)
    scalars, iterables = {}, {}
    for argument in arguments:
        flag = argument["flag"]
        value = values.get(flag, "")
        if argument["flag_only"]:
            scalars[flag] = bool(value)
            continue
        if lists.get(flag):
            iterables[flag] = parse_list(argument, value)
        elif str(value).strip():
            scalars[flag] = check_value(argument, str(value))
        elif argument["required"]:
            raise ValueError(f"{flag} is required!")
    if not iterables:
        raise ValueError("Tick 'List' for at least one argument, and give "
                         "its values (comma-separated, e.g. 74, 75, 80; "
                         "integers also as ranges, e.g. 74-80).")
    count = len(next(iter(iterables.values())))
    jobs = [dict(scalars, **{f: v[i] for f, v in iterables.items()})
            for i in range(count)]
    # In the order of the script
    order = [a["flag"] for a in arguments]
    jobs = [{f: job[f] for f in order if f in job} for job in jobs]
    return jobs, next(iter(iterables))


def job_name(script, arguments=None, flag=None):
    """Name of a custom script job: the script's name, and the value of
    the list naming the batch."""
    stem = os.path.splitext(os.path.basename(script))[0]
    if flag and arguments and flag in arguments:
        value = str(arguments[flag]).strip()
        return f"{stem}_{value}" if value else stem
    return stem


def script_params(script, arguments):
    """Parameters of a custom script job (the output base: the
    Settings')."""
    return {"workflow": jcore.CUSTOM, "script": os.path.abspath(script),
            "arguments": dict(arguments),
            "output": {"base_folder": "", "run_folder": ""}}


# ---------------------------------------------------------------------------
# Dialogs
# ---------------------------------------------------------------------------

class ScriptDialog(QDialog):
    """Arguments of a script (as script_runner, with the 'List' option of
    cluster_runner for Batch add): flag | value | [type] | (List) | help;
    a script without argparse arguments: its code."""

    def __init__(self, parent, script, batch=False):
        super().__init__(parent)
        self.script = os.path.abspath(script)
        self.batch = batch
        self.arguments, has_argparse = parse_arguments(self.script)
        name = os.path.basename(self.script)
        self.setWindowTitle(f"{'Batch add' if batch else 'Add to job'}: "
                            f"{name}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        layout.setSpacing(util.UI_SPACING_L)
        title = QLabel(f"<b>{name}</b>")
        title.setToolTip(self.script)
        layout.addWidget(title)
        path = QLabel(self.script)
        path.setStyleSheet("color: gray;")
        path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(path)
        self.fields = {}
        self.list_checks = {}
        self.has_arguments = bool(self.arguments)
        if self.has_arguments:
            layout.addWidget(self.build_arguments(), 1)
            self.lbl_jobs = QLabel("")
            self.lbl_jobs.setStyleSheet("color: gray;")
            layout.addWidget(self.lbl_jobs)
            if batch:
                self.update_count()
            else:
                self.lbl_jobs.setText(
                    "The job runs the script with these values (the script "
                    "is not changed); empty: the script's default.")
        else:
            note = QLabel(
                "This script has no argparse arguments" +
                (" (it can't be given lists of values: use Add to job)."
                 if batch else ": it runs as it is.") +
                ("" if has_argparse else ""))
            note.setWordWrap(True)
            layout.addWidget(note)
            code = QPlainTextEdit()
            code.setReadOnly(True)
            code.setLineWrapMode(QPlainTextEdit.NoWrap)
            try:
                with open(self.script, encoding="utf-8",
                          errors="replace") as file:
                    code.setPlainText(file.read())
            except OSError as error:
                code.setPlainText(str(error))
            font = code.font()
            font.setFamily("monospace")
            code.setFont(font)
            self.highlighter = ren.MiniHighlighter(
                code.document(), "python", ren.theme_is_dark())
            layout.addWidget(code, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok |
                                   QDialogButtonBox.Cancel)
        ok = self.btn_ok = buttons.button(QDialogButtonBox.Ok)
        ok.setText("Add jobs" if batch else "Add to job")
        ok.setEnabled(self.has_arguments or not batch)
        for button in buttons.buttons():
            button.setMinimumWidth(100)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if batch and self.has_arguments:
            self.update_count()
        self.resize(900, 620 if self.has_arguments or not batch else 300)

    def build_arguments(self):
        box = QGroupBox("Arguments")
        outer = QVBoxLayout(box)
        outer.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_L,
                                 util.UI_MARGIN_M, util.UI_MARGIN_M)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.NoFrame)
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(util.UI_SPACING_L)
        grid.setVerticalSpacing(util.UI_SPACING_ML)
        help_col = 4 if self.batch else 3
        grid.setColumnStretch(help_col, 1)
        dark = ren.theme_is_dark()
        type_color = "#6cb6ff" if dark else "#0055aa"
        for row, argument in enumerate(self.arguments):
            flag = argument["flag"]
            label = QLabel(flag + (" *" if argument["required"] else ""))
            label.setToolTip("Required." if argument["required"] else
                             "Optional.")
            grid.addWidget(label, row, 0, Qt.AlignVCenter)
            if argument["flag_only"]:
                field = QCheckBox()
                field.setChecked(bool(argument["default"]))
                field.setToolTip("Given (ticked) or not.")
            elif argument["choices"] and not self.batch:
                field = QComboBox()
                field.addItems([str(c) for c in argument["choices"]])
                if argument["default"] is not None:
                    field.setCurrentText(str(argument["default"]))
            else:
                field = QLineEdit("" if argument["default"] is None
                                  else str(argument["default"]))
                field.setMinimumWidth(180)
                if argument["choices"]:
                    field.setToolTip("One of: " + ", ".join(
                        map(str, argument["choices"])))
                if self.batch:
                    field.textChanged.connect(lambda _t: self.update_count())
            self.fields[flag] = field
            grid.addWidget(field, row, 1, Qt.AlignVCenter)
            kind = QLabel(f"[{argument['type'].__name__}]")
            kind.setStyleSheet(f"color: {type_color};")
            grid.addWidget(kind, row, 2, Qt.AlignVCenter)
            if self.batch:
                check = QCheckBox("List")
                check.setToolTip(
                    "Values for several jobs: comma-separated (e.g. 74, 75, "
                    "80; integers also as ranges, e.g. 74-80, 90-100:2), "
                    "one job each; the lists ticked must have the same "
                    "length.")
                check.setEnabled(not argument["flag_only"])
                check.toggled.connect(lambda _on: self.update_count())
                self.list_checks[flag] = check
                grid.addWidget(check, row, 3, Qt.AlignVCenter)
            text = QLabel(argument["help"])
            text.setWordWrap(True)
            text.setStyleSheet("color: gray;")
            grid.addWidget(text, row, help_col, Qt.AlignVCenter)
        grid.setRowStretch(len(self.arguments), 1)
        area.setWidget(page)
        outer.addWidget(area)
        return box

    def raw_values(self):
        values = {}
        for flag, field in self.fields.items():
            if isinstance(field, QCheckBox):
                values[flag] = field.isChecked()
            elif isinstance(field, QComboBox):
                values[flag] = field.currentText()
            else:
                values[flag] = field.text()
        return values

    def update_count(self):
        if not self.batch:
            return
        lists = {f: c.isChecked() for f, c in self.list_checks.items()}
        values = self.raw_values()
        try:
            list_lengths(self.arguments, values, lists)
        except ValueError as error:
            # Lists of different lengths: no jobs until they match
            self.show_count(str(error), False)
            return
        try:
            jobs, _flag = expand_jobs(self.arguments, values, lists)
            self.show_count(f"{len(jobs)} job(s) will be added.", True)
        except ValueError as error:
            self.show_count(str(error).split("\n")[0], True, "gray")

    def show_count(self, text, valid, color=None):
        self.lbl_jobs.setText(text)
        self.lbl_jobs.setStyleSheet(
            f"color: {color or ('gray' if valid else '#c0392b')};")
        if hasattr(self, "btn_ok"):
            self.btn_ok.setEnabled(valid)

    def values(self):
        """[(name, {flag: value})]: one job (Add to job) or several."""
        if not self.has_arguments:
            if self.batch:
                raise ValueError("This script has no argparse arguments: "
                                 "use Add to job.")
            return [(job_name(self.script), {})]
        values = self.raw_values()
        if self.batch:
            jobs, flag = expand_jobs(
                self.arguments, values,
                {f: c.isChecked() for f, c in self.list_checks.items()})
            return [(job_name(self.script, job, flag), job) for job in jobs]
        job = {}
        for argument in self.arguments:
            value = values[argument["flag"]]
            if argument["flag_only"]:
                job[argument["flag"]] = bool(value)
            elif str(value).strip():
                job[argument["flag"]] = check_value(argument, str(value))
            elif argument["required"]:
                raise ValueError(f"{argument['flag']} is required!")
        return [(job_name(self.script), job)]


def ask_jobs(parent, script, batch, exec_func=None):
    """[(name, {flag: value})] of the jobs of a script ([] if
    cancelled)."""
    dialog = ScriptDialog(parent, script, batch)
    run = exec_func or (lambda d: d.exec())
    try:
        while run(dialog) == QDialog.Accepted:
            try:
                jobs = dialog.values()
            except ValueError as error:
                QMessageBox.critical(dialog, "Error", str(error))
                continue
            if len(jobs) > CONFIRM_JOBS and QMessageBox.question(
                    dialog, "Batch add", f"Add {len(jobs)} jobs?") != \
                    QMessageBox.Yes:
                continue
            return jobs
        return []
    finally:
        dialog.deleteLater()
