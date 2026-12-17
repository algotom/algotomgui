"""
Warnings and errors shown in the status bar and error dialogs instead of
the terminal (thread-safe).
"""

import sys
import threading
import traceback
import warnings

from PySide6.QtCore import (QObject, Qt, QtMsgType, Signal,
                            qInstallMessageHandler)
from PySide6.QtWidgets import QApplication, QMessageBox

# Qt messages that are not useful to users (e.g. of the offscreen platform)
QT_IGNORED = ("propagateSizeHints", "QBasicTimer", "QObject::startTimer")


class MessageRelay(QObject):
    """Shows messages of any thread in the GUI thread."""

    warning = Signal(str)
    error = Signal(str, str)

    def __init__(self, status_func, parent_func):
        super().__init__()
        self.status_func = status_func
        self.parent_func = parent_func
        self.warning.connect(self.show_warning)
        # Queued: the dialog's event loop doesn't run inside the failing
        # handler (e.g. sys.excepthook)
        self.error.connect(self.show_error, Qt.QueuedConnection)
        self.saved = None
        self.dialog_open = False

    def show_warning(self, text):
        self.status_func(f"Warning: {text}")

    def show_error(self, text, details):
        self.status_func(f"Error: {text}")
        # One dialog at a time (a repeated error doesn't stack dialogs)
        if self.dialog_open:
            return
        self.dialog_open = True
        try:
            box = QMessageBox(QMessageBox.Critical, "Error", text,
                              parent=self.parent_func())
            if details:
                box.setDetailedText(details)
            box.exec()
        finally:
            self.dialog_open = False

    # Hooks
    def on_python_warning(self, message, category, filename, lineno,
                          file=None, line=None):
        self.warning.emit(f"{category.__name__}: {message}")

    def on_qt_message(self, mode, _context, message):
        if mode in (QtMsgType.QtDebugMsg, QtMsgType.QtInfoMsg) or \
                any(text in message for text in QT_IGNORED):
            return
        self.warning.emit(message)

    def on_exception(self, kind, value, trace):
        if issubclass(kind, KeyboardInterrupt):
            QApplication.quit()
            return
        self.error.emit(str(value) or kind.__name__, "".join(
            traceback.format_exception(kind, value, trace)))

    def on_thread_exception(self, args):
        if args.exc_type is SystemExit:
            return
        self.on_exception(args.exc_type, args.exc_value, args.exc_traceback)

    def install(self):
        self.saved = (warnings.showwarning, sys.excepthook,
                      threading.excepthook)
        warnings.showwarning = self.on_python_warning
        sys.excepthook = self.on_exception
        threading.excepthook = self.on_thread_exception
        qInstallMessageHandler(self.on_qt_message)

    def uninstall(self):
        if self.saved is None:
            return
        (warnings.showwarning, sys.excepthook,
         threading.excepthook) = self.saved
        qInstallMessageHandler(None)
        self.saved = None
