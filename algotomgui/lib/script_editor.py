"""
Editor of Python scripts and text files, with Python highlighting,
indentation, find/replace and a syntax check.
"""

import ast
import builtins
import codecs
import json
import keyword
import os
import re

from PySide6.QtCore import QRect, QSize, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QKeySequence,
                           QPainter, QShortcut, QSyntaxHighlighter,
                           QTextCharFormat, QTextCursor, QTextDocument,
                           QTextFormat)
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QPushButton, QTextEdit,
                               QVBoxLayout, QWidget)

import algotomgui.lib.rendering as ren
import algotomgui.lib.utilities as util

INDENT = 4
# Files commented with '#' (Ctrl+/)
HASH_COMMENTS = (".py", ".yaml", ".yml", ".ini", ".cfg", ".sh", ".txt",
                 ".conf", ".toml", ".r", ".pl", ".mk")
# Files larger than this are opened after a confirmation
LARGE_FILE = 20 * 1024 ** 2


def is_python(path):
    return os.path.splitext(path)[1].lower() in (".py", ".pyw")
BRACKETS = {"(": ")", "[": "]", "{": "}"}
CLOSING = {v: k for k, v in BRACKETS.items()}
# Statements after which the next line is dedented
DEDENT_WORDS = ("return", "pass", "break", "continue", "raise")


def check_syntax(code, name="<script>"):
    """None if the code compiles (or a .json file is valid; other text
    files: not checked), else (line, column, message)."""
    extension = os.path.splitext(name)[1].lower()
    if extension == ".json":
        try:
            json.loads(code)
        except ValueError as error:
            return (getattr(error, "lineno", 1), getattr(error, "colno", 1),
                    getattr(error, "msg", str(error)))
        return None
    if not is_python(name) and name != "<script>":
        return None
    try:
        ast.parse(code.removeprefix("\ufeff"), filename=name)
    except SyntaxError as error:
        return (error.lineno or 1, error.offset or 1, error.msg)
    except ValueError as error:  # e.g. null bytes
        return (1, 1, str(error))
    return None


# ---------------------------------------------------------------------------
# Highlighting
# ---------------------------------------------------------------------------
def _fmt(color, bold=False, italic=False):
    fmt = QTextCharFormat()
    fmt.setForeground(QColor(color))
    if bold:
        fmt.setFontWeight(QFont.Bold)
    fmt.setFontItalic(italic)
    return fmt


class PythonHighlighter(QSyntaxHighlighter):
    """One pass over each line (a '#' in a string is not a comment),
    triple-quoted strings over several lines, f/r/b string prefixes,
    keywords and soft keywords (keyword), builtins (builtins), decorators,
    the names defined by def and class, and self/cls."""

    COLORS = {
        "light": {"keyword": "#0033cc", "builtin": "#7a3e9d",
                  "string": "#008000", "comment": "#888888",
                  "number": "#aa00aa", "decorator": "#aa5500",
                  "defname": "#00627a", "self": "#94558d",
                  "constant": "#aa5500"},
        "dark": {"keyword": "#6cb6ff", "builtin": "#c792ea",
                 "string": "#98c379", "comment": "#8b93a7",
                 "number": "#d19aff", "decorator": "#e5a35c",
                 "defname": "#56d4dd", "self": "#e06c9f",
                 "constant": "#e5a35c"},
    }
    TOKENS = re.compile(
        r"(?P<comment>#.*)"
        r"|(?P<string>(?i:[rbuf]{0,2})(?:'''|\"\"\"|'|\"))"
        r"|(?P<decorator>^\s*@[\w.]+)"
        r"|(?P<number>\b(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|"
        r"(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?j?)\b)"
        r"|(?P<name>[A-Za-z_]\w*)")
    KEYWORDS = set(keyword.kwlist) - {"True", "False", "None"}
    SOFT_KEYWORDS = set(getattr(keyword, "softkwlist", [])) - {"_"}
    BUILTINS = {name for name in dir(builtins) if not name.startswith("_")}

    def __init__(self, document, dark=False):
        super().__init__(document)
        c = self.COLORS["dark" if dark else "light"]
        self.formats = {
            "keyword": _fmt(c["keyword"], bold=True),
            "builtin": _fmt(c["builtin"]),
            "string": _fmt(c["string"]),
            "comment": _fmt(c["comment"], italic=True),
            "number": _fmt(c["number"]),
            "decorator": _fmt(c["decorator"]),
            "defname": _fmt(c["defname"], bold=True),
            "self": _fmt(c["self"], italic=True),
            "constant": _fmt(c["constant"], bold=True)}

    @staticmethod
    def string_end(text, start, quote):
        """Index after the closing quote, or -1 (escapes skipped)."""
        i = start
        while i < len(text):
            if text[i] == "\\":
                i += 2
                continue
            if text.startswith(quote, i):
                return i + len(quote)
            i += 1
        return -1

    def highlightBlock(self, text):
        fmt = self.formats
        self.setCurrentBlockState(0)
        pos = 0
        # Inside a triple-quoted string of the previous lines
        state = self.previousBlockState()
        if state in (1, 2):
            quote = "'''" if state == 1 else '"""'
            end = self.string_end(text, 0, quote)
            if end < 0:
                self.setFormat(0, len(text), fmt["string"])
                self.setCurrentBlockState(state)
                return
            self.setFormat(0, end, fmt["string"])
            pos = end
        first_word = re.match(r"\s*(\w+)", text)
        previous = None
        while pos < len(text):
            match = self.TOKENS.search(text, pos)
            if match is None:
                break
            kind, start = match.lastgroup, match.start()
            pos = match.end()
            if kind == "comment":
                self.setFormat(start, len(text) - start, fmt["comment"])
                break
            if kind == "string":
                quote = match.group().lstrip("rRbBuUfF")
                end = self.string_end(text, pos, quote)
                if end < 0:
                    self.setFormat(start, len(text) - start, fmt["string"])
                    if len(quote) == 3:
                        self.setCurrentBlockState(1 if quote == "'''" else 2)
                    break
                self.setFormat(start, end - start, fmt["string"])
                pos = end
                previous = None
                continue
            word = match.group()
            style = None
            if kind == "decorator":
                start = text.index("@")
                style = "decorator"
            elif kind == "number":
                style = "number"
            elif previous in ("def", "class"):
                style = "defname"
            elif word in self.KEYWORDS:
                style = "keyword"
            elif word in ("True", "False", "None"):
                style = "constant"
            elif word in ("self", "cls"):
                style = "self"
            elif word in self.SOFT_KEYWORDS:
                # match/case/type as statements, not as names
                if first_word and first_word.start(1) == start and \
                        re.match(r"\s+[^=\s.,)\]]", text[pos:]):
                    style = "keyword"
            elif word in self.BUILTINS and not text[:start].rstrip()\
                    .endswith("."):
                style = "builtin"
            if style:
                self.setFormat(start, pos - start, fmt[style])
            previous = word if kind == "name" else None


# ---------------------------------------------------------------------------
# Editor widget
# ---------------------------------------------------------------------------
class LineNumbers(QWidget):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor

    def sizeHint(self):
        return QSize(self.editor.number_width(), 0)

    def paintEvent(self, event):
        self.editor.paint_numbers(event)


class CodeEditor(QPlainTextEdit):
    """Plain text editor for Python code (python=False: other text, with
    the indentation kept, no Python rules)."""

    def __init__(self, parent=None, python=True, highlight=None,
                 comment="#"):
        super().__init__(parent)
        self.python = python
        self.comment = comment
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setPointSize(max(font.pointSize(), 10))
        self.setFont(font)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setTabStopDistance(
            self.fontMetrics().horizontalAdvance(" ") * INDENT)
        self.error_line = None
        self.numbers = LineNumbers(self)
        dark = ren.theme_is_dark()
        theme = ren.sel_theme
        self.colors = {
            "numbers_bg": QColor(theme.get("STATUS_BG", "#eeeeee")),
            "numbers_fg": QColor(theme.get("TEXT_DIM", "#5d5d5d")),
            "current_fg": QColor(theme.get("TEXT", "#1a1a1a")),
            "line": QColor("#2a2f3a" if dark else "#f2f6fc"),
            "bracket": QColor("#3a7fd4" if dark else "#c8e1ff"),
            "error": QColor("#5c2b2b" if dark else "#fde2e2")}
        if python:
            self.highlighter = PythonHighlighter(self.document(), dark)
        elif highlight:
            self.highlighter = ren.MiniHighlighter(self.document(),
                                                   highlight, dark)
        else:
            self.highlighter = None
        self.blockCountChanged.connect(self.update_number_width)
        self.updateRequest.connect(self.update_numbers)
        self.cursorPositionChanged.connect(self.update_selections)
        self.update_number_width()
        self.update_selections()

    # Line numbers
    def number_width(self):
        digits = max(3, len(str(self.blockCount())))
        return 14 + self.fontMetrics().horizontalAdvance("9") * digits

    def update_number_width(self, *_args):
        self.setViewportMargins(self.number_width(), 0, 0, 0)

    def update_numbers(self, rect, dy):
        if dy:
            self.numbers.scroll(0, dy)
        else:
            self.numbers.update(0, rect.y(), self.numbers.width(),
                                rect.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        rect = self.contentsRect()
        self.numbers.setGeometry(QRect(rect.left(), rect.top(),
                                       self.number_width(), rect.height()))

    def paint_numbers(self, event):
        painter = QPainter(self.numbers)
        painter.fillRect(event.rect(), self.colors["numbers_bg"])
        block = self.firstVisibleBlock()
        number = block.blockNumber()
        top = round(self.blockBoundingGeometry(block)
                    .translated(self.contentOffset()).top())
        bottom = top + round(self.blockBoundingRect(block).height())
        current = self.textCursor().blockNumber()
        height = self.fontMetrics().height()
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                painter.setPen(self.colors["current_fg"] if number == current
                               else self.colors["numbers_fg"])
                painter.drawText(0, top, self.numbers.width() - 6, height,
                                 Qt.AlignRight, str(number + 1))
            block = block.next()
            top = bottom
            bottom = top + round(self.blockBoundingRect(block).height())
            number += 1
        painter.end()

    # Current line, error line and matching brackets
    def set_error_line(self, line):
        self.error_line = line
        self.update_selections()

    def line_selection(self, block_number, color):
        selection = QTextEdit.ExtraSelection()
        selection.format.setBackground(color)
        selection.format.setProperty(QTextFormat.FullWidthSelection, True)
        cursor = QTextCursor(self.document().findBlockByNumber(block_number))
        selection.cursor = cursor
        return selection

    def update_selections(self):
        selections = [self.line_selection(self.textCursor().blockNumber(),
                                          self.colors["line"])]
        if self.error_line is not None:
            selections.append(self.line_selection(self.error_line - 1,
                                                  self.colors["error"]))
        for position in self.matching_brackets():
            selection = QTextEdit.ExtraSelection()
            selection.format.setBackground(self.colors["bracket"])
            cursor = QTextCursor(self.document())
            cursor.setPosition(position)
            cursor.movePosition(QTextCursor.NextCharacter,
                                QTextCursor.KeepAnchor)
            selection.cursor = cursor
            selections.append(selection)
        self.setExtraSelections(selections)
        self.numbers.update()

    def matching_brackets(self):
        """Positions of the bracket at (or before) the cursor and of its
        match (strings and comments are not skipped: a simple scan)."""
        text = self.toPlainText()
        position = self.textCursor().position()
        for at in (position, position - 1):
            if 0 <= at < len(text) and (text[at] in BRACKETS or
                                        text[at] in CLOSING):
                break
        else:
            return []
        char = text[at]
        if char in BRACKETS:
            other, step, stop = BRACKETS[char], 1, min(len(text),
                                                       at + 50000)
        else:
            other, step, stop = CLOSING[char], -1, max(-1, at - 50000)
        depth = 0
        for i in range(at, stop, step):
            if text[i] == char:
                depth += 1
            elif text[i] == other:
                depth -= 1
                if depth == 0:
                    return [at, i]
        return [at]

    # Editing
    def selected_blocks(self):
        cursor = self.textCursor()
        doc = self.document()
        first = doc.findBlock(cursor.selectionStart()).blockNumber()
        end = cursor.selectionEnd()
        last_block = doc.findBlock(end)
        last = last_block.blockNumber()
        # A selection ending at the start of a line doesn't include it
        if cursor.hasSelection() and end == last_block.position() and \
                last > first:
            last -= 1
        return first, last

    def edit_lines(self, func):
        """Apply func(text) -> text to each selected line (one undo step),
        keeping the lines selected."""
        first, last = self.selected_blocks()
        doc = self.document()
        cursor = QTextCursor(doc)
        cursor.beginEditBlock()
        for number in range(first, last + 1):
            block = doc.findBlockByNumber(number)
            new = func(block.text())
            if new != block.text():
                cursor.setPosition(block.position())
                cursor.setPosition(block.position() + len(block.text()),
                                   QTextCursor.KeepAnchor)
                cursor.insertText(new)
        cursor.endEditBlock()
        start = doc.findBlockByNumber(first)
        end = doc.findBlockByNumber(last)
        selection = QTextCursor(doc)
        selection.setPosition(start.position())
        selection.setPosition(end.position() + len(end.text()),
                              QTextCursor.KeepAnchor)
        self.setTextCursor(selection)

    def indent_lines(self):
        self.edit_lines(lambda line: " " * INDENT + line if line.strip()
                        else line)

    def dedent_lines(self):
        def dedent(line):
            spaces = len(line) - len(line.lstrip(" "))
            if line.startswith("\t"):
                return line[1:]
            return line[min(spaces, INDENT):]
        self.edit_lines(dedent)

    def toggle_comment(self):
        if not self.comment:
            return
        mark = self.comment
        first, last = self.selected_blocks()
        doc = self.document()
        lines = [doc.findBlockByNumber(n).text()
                 for n in range(first, last + 1)]
        code = [line for line in lines if line.strip()]
        if not code:
            return
        uncomment = all(line.lstrip().startswith(mark) for line in code)
        column = min(len(line) - len(line.lstrip()) for line in code)

        def toggle(line):
            if not line.strip():
                return line
            if uncomment:
                i = line.index(mark)
                rest = line[i + len(mark):]
                return line[:i] + (rest[1:] if rest.startswith(" ")
                                   else rest)
            return line[:column] + mark + " " + line[column:]
        self.edit_lines(toggle)

    def duplicate_line(self):
        cursor = self.textCursor()
        block = cursor.block()
        column = cursor.positionInBlock()
        cursor.beginEditBlock()
        cursor.movePosition(QTextCursor.EndOfBlock)
        cursor.insertText("\n" + block.text())
        cursor.endEditBlock()
        cursor.movePosition(QTextCursor.StartOfBlock)
        cursor.movePosition(QTextCursor.Right, n=column)
        self.setTextCursor(cursor)

    def new_line_indent(self, before):
        """Indentation of a new line after the text before the cursor."""
        indent = before[:len(before) - len(before.lstrip())]
        if not self.python:
            return indent
        code = before.split("#")[0].rstrip() if "#" in before and \
            "'" not in before and '"' not in before else before.rstrip()
        stripped = code.strip()
        opened = sum(code.count(b) for b in BRACKETS) - \
            sum(code.count(b) for b in CLOSING)
        if code.endswith(":") or opened > 0:
            return indent + " " * INDENT
        word = stripped.split(" ")[0].split("(")[0] if stripped else ""
        if word in DEDENT_WORDS:
            return indent[:max(0, len(indent) - INDENT)]
        return indent

    def keyPressEvent(self, event):
        key, mods = event.key(), event.modifiers()
        cursor = self.textCursor()
        ctrl = bool(mods & Qt.ControlModifier)
        if key == Qt.Key_Tab and not ctrl:
            if cursor.hasSelection() and self.selected_blocks()[0] != \
                    self.selected_blocks()[1]:
                self.indent_lines()
            else:
                column = cursor.positionInBlock()
                cursor.insertText(" " * (INDENT - column % INDENT))
            return
        if key == Qt.Key_Backtab:
            self.dedent_lines()
            return
        if key in (Qt.Key_Return, Qt.Key_Enter) and not ctrl:
            before = cursor.block().text()[:cursor.positionInBlock()]
            indent = self.new_line_indent(before)
            cursor.beginEditBlock()
            # No trailing spaces left on the line ended
            while cursor.positionInBlock() > 0 and \
                    cursor.block().text()[cursor.positionInBlock() - 1] \
                    == " " and before.strip():
                cursor.deletePreviousChar()
            cursor.insertText("\n" + indent)
            cursor.endEditBlock()
            self.ensureCursorVisible()
            return
        if key == Qt.Key_Backspace and not cursor.hasSelection() and \
                not ctrl:
            before = cursor.block().text()[:cursor.positionInBlock()]
            if before and not before.strip(" "):
                remove = (len(before) - 1) % INDENT + 1
                cursor.movePosition(QTextCursor.Left,
                                    QTextCursor.KeepAnchor, remove)
                cursor.removeSelectedText()
                return
        if key == Qt.Key_Home and not ctrl:
            # First character of the code, then the start of the line
            text = cursor.block().text()
            first = len(text) - len(text.lstrip())
            column = 0 if cursor.positionInBlock() == first else first
            move = QTextCursor.KeepAnchor if mods & Qt.ShiftModifier \
                else QTextCursor.MoveAnchor
            cursor.setPosition(cursor.block().position() + column, move)
            self.setTextCursor(cursor)
            return
        if ctrl and key in (Qt.Key_Slash, Qt.Key_Question):
            self.toggle_comment()
            return
        if ctrl and key == Qt.Key_D:
            self.duplicate_line()
            return
        super().keyPressEvent(event)


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------
class ScriptEditor(QDialog):
    """Edit a Python script or a text file. path: the file saved (Save as:
    the new one)."""

    def __init__(self, parent, path):
        super().__init__(parent)
        self.path = path
        self.python = is_python(path)
        self.kind = "Edit script" if self.python else "Edit file"
        self.newline = "\n"
        # Of the file read, kept when saving (UTF-8 with or without BOM,
        # else Latin-1: any bytes, saved unchanged)
        self.encoding = "utf-8"
        self.mtime = None
        self.saved_paths = []
        self.setWindowTitle(f"{self.kind}: {os.path.basename(path)}")
        self.resize(1000, 760)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        layout.setSpacing(util.UI_SPACING_ML)
        self.lbl_path = QLabel(path)
        self.lbl_path.setStyleSheet("color: gray;")
        self.lbl_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.lbl_path)
        layout.addLayout(self.build_find_bar())
        extension = os.path.splitext(path)[1].lower()
        self.editor = CodeEditor(
            python=self.python, highlight=ren.highlight_mode(path),
            comment="#" if extension in HASH_COMMENTS else None)
        layout.addWidget(self.editor, 1)
        layout.addLayout(self.build_bottom())
        self.check_timer = QTimer(self)
        self.check_timer.setSingleShot(True)
        self.check_timer.setInterval(600)
        self.check_timer.timeout.connect(self.check_code)
        self.load()
        self.editor.textChanged.connect(self.check_timer.start)
        self.editor.cursorPositionChanged.connect(self.show_position)
        self.editor.document().modificationChanged.connect(
            self.show_modified)
        for keys, func in ((QKeySequence.Save, self.save),
                           (QKeySequence.Find, self.focus_find),
                           (QKeySequence.FindNext, self.find_next),
                           (QKeySequence.FindPrevious, self.find_previous),
                           (QKeySequence("Ctrl+H"), self.focus_replace),
                           (QKeySequence("Ctrl+G"), self.go_to_line)):
            QShortcut(keys, self, activated=func)
        # Enter belongs to the editor and the Find field, not to a button;
        # the buttons side by side have the same width
        buttons = self.findChildren(QPushButton)
        width = max([100] + [b.sizeHint().width() for b in buttons])
        for button in buttons:
            button.setAutoDefault(False)
            button.setDefault(False)
            button.setFixedWidth(width)
        self.editor.setFocus()

    def build_find_bar(self):
        row = QHBoxLayout()
        row.setSpacing(util.UI_SPACING_ML)
        self.find_edit = QLineEdit()
        self.find_edit.setPlaceholderText("Find (Ctrl+F)")
        self.find_edit.returnPressed.connect(self.find_next)
        self.replace_edit = QLineEdit()
        self.replace_edit.setPlaceholderText("Replace with (Ctrl+H)")
        self.chk_case = QCheckBox("Match case")
        self.chk_word = QCheckBox("Whole word")
        row.addWidget(self.find_edit, 2)
        for text, func, tip in (
                ("Previous", self.find_previous, "Shift+F3"),
                ("Next", self.find_next, "F3 or Enter")):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(func)
            row.addWidget(button)
        row.addWidget(self.chk_case)
        row.addWidget(self.chk_word)
        row.addSpacing(util.UI_SPACING_L)
        row.addWidget(self.replace_edit, 2)
        for text, func in (("Replace", self.replace),
                           ("Replace all", self.replace_all)):
            button = QPushButton(text)
            button.clicked.connect(func)
            row.addWidget(button)
        return row

    def build_bottom(self):
        row = QHBoxLayout()
        row.setSpacing(util.UI_SPACING_ML)
        self.lbl_position = QLabel("")
        self.lbl_position.setStyleSheet("color: gray;")
        self.lbl_syntax = QLabel("")
        self.lbl_syntax.setToolTip("Syntax check (Python ast; JSON for "
                                   ".json files) while you type; click to "
                                   "go to the error.")
        self.lbl_syntax.mousePressEvent = lambda _e: self.go_to_error()
        row.addWidget(self.lbl_position)
        row.addSpacing(util.UI_SPACING_L)
        row.addWidget(self.lbl_syntax, 1)
        self.btn_goto = QPushButton("Go to line")
        self.btn_goto.setToolTip("Ctrl+G")
        self.btn_goto.clicked.connect(self.go_to_line)
        self.btn_save = QPushButton("Save")
        self.btn_save.setToolTip("Save the file (Ctrl+S); the jobs of a "
                                 "custom script not run yet will use it.")
        self.btn_save.clicked.connect(self.save)
        self.btn_save_as = QPushButton("Save as...")
        self.btn_save_as.setToolTip("Save to a new file (from the "
                                    "Workflow manager: a script added to "
                                    "the list of custom scripts).")
        self.btn_save_as.clicked.connect(self.save_as)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.reject)
        for button in (self.btn_goto, self.btn_save, self.btn_save_as,
                       self.btn_close):
            row.addWidget(button)
        self.editor.setToolTip(
            "Tab / Shift+Tab: indent / dedent (the selected lines), Enter: "
            "auto-indent, Ctrl+/: comment / uncomment ('#' files), Ctrl+D: "
            "duplicate the line, Home: start of the code / of the line, "
            "Ctrl+Z / Ctrl+Shift+Z: undo / redo.")
        return row

    # File
    def load(self):
        with open(self.path, "rb") as stream:
            raw = stream.read()
        self.encoding = "utf-8-sig" if raw.startswith(codecs.BOM_UTF8) \
            else "utf-8"
        try:
            text = raw.decode(self.encoding)
        except UnicodeDecodeError:
            self.encoding = "latin-1"
            text = raw.decode(self.encoding)
        self.newline = "\r\n" if "\r\n" in text else "\n"
        self.editor.setPlainText(text.replace("\r\n", "\n"))
        self.editor.document().setModified(False)
        self.mtime = os.path.getmtime(self.path)
        self.check_code()
        self.show_position()
        self.show_modified(False)

    def write(self, path):
        text = self.editor.toPlainText()
        if text and not text.endswith("\n"):
            text += "\n"
        # Encoded first: a character the encoding can't save doesn't
        # truncate the file
        data = text.replace("\n", self.newline).encode(self.encoding)
        with open(path, "wb") as stream:
            stream.write(data)

    def confirm_syntax(self):
        error = self.check_code()
        if error is None:
            return True
        return QMessageBox.question(
            self, "Syntax error",
            f"Line {error[0]}: {error[2]}\n\nSave anyway?") == \
            QMessageBox.Yes

    def save(self):
        if not self.confirm_syntax():
            return False
        if os.path.exists(self.path) and self.mtime is not None and \
                os.path.getmtime(self.path) != self.mtime and \
                QMessageBox.question(
                    self, "Save", "The script was changed by another "
                    "program since it was opened. Overwrite it?") != \
                QMessageBox.Yes:
            return False
        try:
            self.write(self.path)
        except (OSError, UnicodeError) as error:
            QMessageBox.critical(self, "Save", str(error))
            return False
        self.mtime = os.path.getmtime(self.path)
        self.editor.document().setModified(False)
        self.saved_paths.append(self.path)
        return True

    def save_as(self):
        extension = os.path.splitext(self.path)[1]
        path, _ = QFileDialog.getSaveFileName(
            self, "Save as", self.path,
            "Python scripts (*.py)" if self.python else
            f"Files (*{extension});;All files (*)" if extension else
            "All files (*)")
        if not path:
            return False
        if self.python and not path.lower().endswith(".py"):
            path += ".py"
            # Not checked by the dialog (the name had no extension)
            if os.path.exists(path) and QMessageBox.question(
                    self, "Save as", f"{os.path.basename(path)} already "
                    f"exists. Replace it?") != QMessageBox.Yes:
                return False
        if not self.confirm_syntax():
            return False
        try:
            self.write(path)
        except (OSError, UnicodeError) as error:
            QMessageBox.critical(self, "Save as", str(error))
            return False
        self.path = os.path.abspath(path)
        self.mtime = os.path.getmtime(self.path)
        self.lbl_path.setText(self.path)
        self.editor.document().setModified(False)
        self.show_modified(False)
        self.saved_paths.append(self.path)
        return True

    def may_close(self):
        """True if there are no unsaved changes, or they are saved or
        discarded."""
        if not self.editor.document().isModified():
            return True
        answer = QMessageBox.question(
            self, self.kind,
            f"Save the changes to {os.path.basename(self.path)}?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if answer == QMessageBox.Save:
            return self.save()
        return answer == QMessageBox.Discard

    def reject(self):
        """Close, the window's close button and Esc."""
        if self.may_close():
            super().reject()

    def closeEvent(self, event):
        # Through reject (QDialog's closeEvent calls it too)
        event.ignore()
        self.reject()

    # Status
    def check_code(self):
        error = check_syntax(self.editor.toPlainText(),
                             os.path.basename(self.path))
        self.syntax_error = error
        checked = self.python or self.path.lower().endswith(".json")
        if error is None:
            self.lbl_syntax.setText("Syntax OK" if checked else "")
            self.lbl_syntax.setStyleSheet("color: #2e7d32;")
            self.editor.set_error_line(None)
        else:
            self.lbl_syntax.setText(f"Syntax error, line {error[0]}: "
                                    f"{error[2]}")
            self.lbl_syntax.setStyleSheet("color: #c0392b;")
            self.editor.set_error_line(error[0])
        return error

    def show_position(self):
        cursor = self.editor.textCursor()
        self.lbl_position.setText(f"Ln {cursor.blockNumber() + 1}, "
                                  f"Col {cursor.positionInBlock() + 1}")

    def show_modified(self, modified):
        name = os.path.basename(self.path)
        self.setWindowTitle(f"{self.kind}: {name}{' *' if modified else ''}")

    # Navigation
    def go_to(self, line, column=1):
        doc = self.editor.document()
        block = doc.findBlockByNumber(max(0, min(line - 1,
                                                 doc.blockCount() - 1)))
        cursor = QTextCursor(block)
        cursor.setPosition(block.position() +
                           max(0, min(column - 1, len(block.text()))))
        self.editor.setTextCursor(cursor)
        self.editor.centerCursor()
        self.editor.setFocus()

    def go_to_error(self):
        if getattr(self, "syntax_error", None):
            self.go_to(self.syntax_error[0], self.syntax_error[1])

    def go_to_line(self):
        line, ok = QInputDialog.getInt(
            self, "Go to line", f"Line (1-{self.editor.blockCount()}):",
            self.editor.textCursor().blockNumber() + 1, 1,
            self.editor.blockCount())
        if ok:
            self.go_to(line)

    # Find and replace
    def focus_find(self):
        selected = self.editor.textCursor().selectedText()
        if selected and "\u2029" not in selected:
            self.find_edit.setText(selected)
        self.find_edit.setFocus()
        self.find_edit.selectAll()

    def focus_replace(self):
        self.focus_find()
        self.replace_edit.setFocus()
        self.replace_edit.selectAll()

    def find_flags(self, backward=False):
        flags = QTextDocument.FindFlag(0)
        if backward:
            flags |= QTextDocument.FindBackward
        if self.chk_case.isChecked():
            flags |= QTextDocument.FindCaseSensitively
        if self.chk_word.isChecked():
            flags |= QTextDocument.FindWholeWords
        return flags

    def find(self, backward=False):
        text = self.find_edit.text()
        if not text:
            return False
        flags = self.find_flags(backward)
        if self.editor.find(text, flags):
            return True
        # Wrap around
        cursor = self.editor.textCursor()
        cursor.movePosition(QTextCursor.End if backward
                            else QTextCursor.Start)
        self.editor.setTextCursor(cursor)
        found = self.editor.find(text, flags)
        self.lbl_position.setText("Wrapped around" if found
                                  else f"'{text}' not found")
        return found

    def find_next(self):
        return self.find(False)

    def find_previous(self):
        return self.find(True)

    def selection_matches(self):
        selected = self.editor.textCursor().selectedText()
        text = self.find_edit.text()
        if self.chk_case.isChecked():
            return selected == text
        return selected.lower() == text.lower()

    def replace(self):
        if not self.find_edit.text():
            return
        if self.selection_matches():
            self.editor.textCursor().insertText(self.replace_edit.text())
        self.find_next()

    def replace_all(self):
        text = self.find_edit.text()
        if not text:
            return 0
        doc = self.editor.document()
        flags = self.find_flags()
        cursor = QTextCursor(doc)
        edit = QTextCursor(doc)
        edit.beginEditBlock()
        count = 0
        while True:
            cursor = doc.find(text, cursor, flags)
            if cursor.isNull():
                break
            cursor.insertText(self.replace_edit.text())
            count += 1
        edit.endEditBlock()
        self.lbl_position.setText(f"{count} replaced")
        return count


def edit_script(parent, path, exec_func=None):
    """Open the editor (modal); returns the path saved last (Save as: the
    new script), or None if nothing was saved (or not opened)."""
    try:
        size = os.path.getsize(path)
    except OSError as error:
        QMessageBox.critical(parent, "Edit", str(error))
        return None
    if size > LARGE_FILE and QMessageBox.question(
            parent, "Edit", f"{os.path.basename(path)} is large "
            f"({size / 1024 ** 2:.0f} MB). Open it in the editor?") != \
            QMessageBox.Yes:
        return None
    try:
        dialog = ScriptEditor(parent, path)
    except OSError as error:
        QMessageBox.critical(parent, "Edit", str(error))
        return None
    try:
        (exec_func or (lambda d: d.exec()))(dialog)
        return dialog.saved_paths[-1] if dialog.saved_paths else None
    finally:
        dialog.deleteLater()
