"""
Modules algotom imports inside functions, listed so that PyInstaller
bundles them; never imported at runtime.
"""
import os
import sys
import glob
import ctypes.util


def _bundle_hints():
    # Never called: PyInstaller only reads these imports. Missing optional
    # packages (tomopy, astra) are skipped by the build.
    import tomopy  # noqa: F401
    import astra  # noqa: F401
    import paramiko  # noqa: F401


def patch_find_library():
    """TomoPy loads its C libraries (libtomo-*) with
    ctypes.util.find_library, which does not search the folder of a frozen
    app. Make it fall back to the bundled libraries."""
    if not getattr(sys, "frozen", False):
        return
    original = ctypes.util.find_library
    if getattr(original, "_bundled", False):
        return
    base = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))

    def find_library(name):
        found = original(name)
        if found is not None:
            return found
        for pattern in (f"lib{name}.so*", f"lib{name}.dylib",
                        f"{name}.dll", f"lib{name}.dll"):
            matches = sorted(glob.glob(os.path.join(base, pattern)))
            if matches:
                return matches[0]
        return None

    find_library._bundled = True
    ctypes.util.find_library = find_library
