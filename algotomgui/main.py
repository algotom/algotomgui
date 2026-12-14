import sys
from pathlib import Path

# Allow running this file directly without installing the package.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import signal
import argparse
import platform
import multiprocessing
from PySide6.QtCore import QTimer
from algotomgui.lib.interactions import AlgotomGuiInteraction
import algotomgui.lib.utilities as util
import algotomgui.lib.bundled_imports as bundled_imports


exit_printed = False


def print_exit_message(*_args):
    global exit_printed
    if exit_printed:
        return
    exit_printed = True
    print("\n===========================")
    print(" Exit the Algotom GUI app! ")
    print("===========================\n", flush=True)


def run_script_if_requested(argv):
    """In a frozen (PyInstaller) app, processing scripts launched as 
    '<sys.executable> -u script.py' land here.
    Run the script with the bundled modules, as a Python interpreter would.
    Return False if argv is not such a call."""
    if not getattr(sys, "frozen", False):
        return False
    args = list(argv)
    unbuffered = False
    while args and args[0] in ("-u", "-B", "-E", "-s", "-W"):
        option = args.pop(0)
        if option == "-u":
            unbuffered = True
        elif option == "-W" and args:
            args.pop(0)
    if not args or not args[0].endswith(".py"):
        return False
    import os
    import runpy
    if unbuffered:
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:
                stream.reconfigure(line_buffering=True, write_through=True)
    script = os.path.abspath(args[0])
    sys.argv = [script] + args[1:]
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name="__main__")
    return True


def main():
    multiprocessing.freeze_support()
    bundled_imports.patch_find_library()
    if run_script_if_requested(sys.argv[1:]):
        return
    parser = argparse.ArgumentParser(description="Algotom GUI: GUI software "
                                                 "for tomography data "
                                                 "processing with Algotom")
    parser.add_argument("-b", dest="base_folder", default=None,
                        help="Base folder of the data browser")
    args = parser.parse_args()
    if platform.system() == "Windows":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "algotom.algotomgui")
    util.suppress_warnings()
    controller = AlgotomGuiInteraction(args.base_folder)
    controller.app.aboutToQuit.connect(print_exit_message)

    def _handle_signal(_signum=None, _frame=None):
        print_exit_message()
        controller.app.quit()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, _handle_signal)
    # Let Python handle Ctrl+C while the Qt event loop runs
    timer = QTimer()
    timer.start(250)
    timer.timeout.connect(lambda: None)
    try:
        sys.exit(controller.run())
    except KeyboardInterrupt:
        controller.shutdown()
        print_exit_message()
        sys.exit(0)


if __name__ == "__main__":
    main()
