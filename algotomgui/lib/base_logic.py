"""
Worker threads and remembered folders shared by the tabs.
"""

import os
import time
import threading

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

import algotomgui.lib.rendering as ren
import algotomgui.lib.utilities as util
import algotomgui.lib.recon_utilities as rutil

CONFIG_FILTER = "Parameters (*.json)"
SCRIPT_FILTER = "Python script with its parameters (*.py)"


class BaseLogic:
    """Worker threads and remembered folders, shared by the tabs."""

    def folder_key(self, purpose):
        return f"{type(self).__name__}.{purpose}"

    def last_folder(self, *purposes):
        """Last folder used for the first of the purposes that has one;
        otherwise the base folder of the application (then home)."""
        for purpose in purposes:
            folder = util.get_last_folder(self.folder_key(purpose),
                                          fallback=False)
            if folder:
                return folder
        return util.default_folder()

    def remember_folder(self, purpose, path):
        util.set_last_folder(self.folder_key(purpose), path)

    def save_config_or_script(self, params):
        """Save config/script...: the parameters (JSON, read by Load
        configuration... and the Workflow manager) or a Python script
        running them (with <name>.json next to it)."""
        start = os.path.join(self.last_folder("config", "output"),
                             f"{params['workflow']}.json")
        path, chosen = QFileDialog.getSaveFileName(
            self, "Save the configuration or a script", start,
            f"{CONFIG_FILTER};;{SCRIPT_FILTER}")
        if not path:
            return None
        if not path.lower().endswith((".json", ".py")):
            path += ".py" if chosen == SCRIPT_FILTER else ".json"
        if path.lower().endswith(".py"):
            json_path = os.path.splitext(path)[0] + ".json"
            if os.path.exists(json_path) and QMessageBox.question(
                    self, "Save script", f"The parameters of the script "
                    f"go to {os.path.basename(json_path)}, which exists. "
                    f"Replace it?") != QMessageBox.Yes:
                return None
        self.remember_folder("config", path)
        files = rutil.save_config_or_script(path, params)
        if len(files) > 1:
            self.set_status(f"Script saved to {files[0]} with its "
                            f"parameters in {os.path.basename(files[1])} "
                            f"(run: python {os.path.basename(files[0])}).")
        else:
            self.set_status(f"Configuration saved to {path} (Load "
                            f"configuration... reads it).")
        return files

    def is_busy(self):
        return self.worker is not None

    def run_worker(self, task, on_done, title, message, dialog_delay=0,
                   dialog_parent=None):
        """Run task(cancel_event), optionally delaying the modal dialog.
        With dialog_parent (a window), the dialog blocks that window only,
        and the other windows stay usable."""
        if self.is_busy():
            raise ValueError("A calculation is running!")
        self.worker_result = None
        self.worker_error = None
        self.progress = message
        self.cancel_event = threading.Event()
        self.dialog = ren.WorkerDialog(dialog_parent or self, title, message,
                                       self.cancel_worker)
        if dialog_parent is not None:
            self.dialog.setWindowModality(Qt.WindowModal)
        self.worker_started = time.monotonic()
        self.dialog_delay = dialog_delay
        if not dialog_delay:
            self.dialog.show()

        def target():
            try:
                self.worker_result = task(self.cancel_event)
            except Exception as error:
                self.worker_error = error

        self.worker = threading.Thread(target=target, daemon=True)
        self.worker.start()
        QTimer.singleShot(util.WORKER_POLL_MS,
                          lambda: self.poll_worker(on_done))

    def set_progress(self, text):
        self.progress = text

    def cancel_worker(self):
        if not self.is_busy():
            return
        self.cancel_event.set()
        if self.dialog is not None:
            self.dialog.btn_cancel.setEnabled(False)
        self.progress = "Cancelling... The current step must finish first."

    def poll_worker(self, on_done):
        if self.worker.is_alive():
            if self.dialog is not None:
                self.dialog.set_message(self.progress)
                if not self.dialog.isVisible() and \
                        time.monotonic() - self.worker_started >= \
                        self.dialog_delay:
                    self.dialog.show()
            self.set_status(self.progress)
            QTimer.singleShot(util.WORKER_POLL_MS,
                              lambda: self.poll_worker(on_done))
            return
        if self.dialog is not None:
            self.dialog.finished_task = True
            self.dialog.accept()
            self.dialog.deleteLater()
            self.dialog = None
        self.worker = None
        if self.closing:
            return
        if isinstance(self.worker_error, InterruptedError):
            self.set_status("Cancelled.")
            return
        if self.worker_error is not None:
            self.set_status(f"Error: {self.worker_error}")
            QMessageBox.critical(self, "Error", str(self.worker_error))
            return
        try:
            on_done(self.worker_result)
        except Exception as error:
            self.set_status(f"Error: {error}")
            QMessageBox.critical(self, "Error", str(error))
