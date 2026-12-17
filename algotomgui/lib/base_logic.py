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

SAVE_FILTER = "Parameters and Python script (*.json *.py)"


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

    def save_config_and_script(self, params):
        """Save config/script...: both <name>.json (the parameters, read by
        Load configuration... and the Workflow manager) and <name>.py (a
        Python script running them)."""
        start = os.path.join(self.last_folder("config", "output"),
                             params["workflow"])
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the configuration and its script", start,
            SAVE_FILTER)
        if not path:
            return None
        stem, ext = os.path.splitext(path)
        if ext.lower() not in (".json", ".py"):
            stem = path
        script_path, json_path = stem + ".py", stem + ".json"
        # The dialog only confirms replacing the file typed
        existing = [os.path.basename(p) for p in (script_path, json_path)
                    if p != path and os.path.exists(p)]
        if existing and QMessageBox.question(
                self, "Save config/script", f"{', '.join(existing)} "
                f"exists. Replace it?") != QMessageBox.Yes:
            return None
        self.remember_folder("config", script_path)
        files = rutil.save_config_and_script(script_path, params)
        self.set_status(f"Configuration saved to {json_path} (Load "
                        f"configuration... reads it) and script to "
                        f"{os.path.basename(script_path)} (run: python "
                        f"{os.path.basename(script_path)}).")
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
        QTimer.singleShot(util.WORKER_POLL_MS, self,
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
            QTimer.singleShot(util.WORKER_POLL_MS, self,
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
