"""
Build a standalone Algotom GUI app with PyInstaller, for local use.

Install PyInstaller (and, optionally, tomopy and astra-toolbox: they are
bundled only if installed), then run from the repository root:
    python build_exe_app.py
"""

import glob
import importlib.util
import os
import platform
import shutil
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_NAME = os.path.join(ROOT_DIR, "algotomgui", "main.py")
EXE_NAME = "algotomgui"
# Copied (as source) into the generated processing scripts at runtime
CORE_FILE = os.path.join(ROOT_DIR, "algotomgui", "lib", "recon_core.py")
ICON_DIR = os.path.join(ROOT_DIR, "algotomgui", "assets")
OUTPUT_DIR = "build_app"


def env_libraries(names):
    """Shared libraries of the build environment that PyInstaller does not
    find by itself: TomoPy C libraries (libtomo-*, loaded with
    ctypes.util.find_library) and libsodium (PyNaCl, used by paramiko, has a
    wrong RPATH in conda builds)."""
    if platform.system() == "Windows":
        folders = [os.path.join(sys.prefix, "Library", "bin"),
                   os.path.join(sys.prefix, "Library", "lib")]
        patterns = [f"*{name}*.dll" for name in names]
    else:
        folders = [os.path.join(sys.prefix, "lib")]
        patterns = ([f"lib{name}*.so*" for name in names]
                    + [f"lib{name}*.dylib" for name in names])
    files = []
    for folder in folders:
        for pattern in patterns:
            files.extend(glob.glob(os.path.join(folder, pattern)))
    return sorted(set(files))


def main():
    if not os.path.exists(SCRIPT_NAME):
        print(f"Error: Main script '{SCRIPT_NAME}' not found.")
        print("Please make sure this build script is in the repository root.")
        sys.exit(1)

    dist_path = os.path.join(OUTPUT_DIR, 'dist')
    build_path = os.path.join(OUTPUT_DIR, 'build')
    spec_path = OUTPUT_DIR
    spec_file = os.path.join(spec_path, f"{EXE_NAME}.spec")

    source_app_path = os.path.join(dist_path, EXE_NAME)
    final_app_path = os.path.join(OUTPUT_DIR, EXE_NAME)

    if os.path.isdir(OUTPUT_DIR):
        print(f"Cleaning previous build folder: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    print(f"Creating output directory: {OUTPUT_DIR}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    command = [
        sys.executable, "-m", "PyInstaller",
        "--name", EXE_NAME,
        "--noconsole",
        "--onedir",
        # The entry script imports the package from the repository root
        f"--paths={ROOT_DIR}",
        "--collect-submodules=algotom",
        "--collect-submodules=algotomgui",
        # Window icon
        f"--add-data={ICON_DIR}{os.pathsep}algotomgui/assets",
        # Slurm jobs of the Workflow manager (SSH)
        "--hidden-import=paramiko",
        "--collect-submodules=paramiko",
        # The source of recon_core is read to write the processing scripts
        f"--add-data={CORE_FILE}{os.pathsep}algotomgui/lib",
        f"--distpath={dist_path}",
        f"--workpath={build_path}",
        f"--specpath={spec_path}",
        # Reconstruction backends imported inside algotom functions (see
        # lib/bundled_imports.py)
        "--hidden-import=algotomgui.lib.bundled_imports",
    ]
    # Optional reconstruction backends: bundled if installed
    for package in ("tomopy", "astra"):
        if importlib.util.find_spec(package) is not None:
            command.append(f"--collect-submodules={package}")
        else:
            print(f"Note: {package} is not installed; the app is built "
                  f"without its reconstruction methods.")
    tomo_libs = env_libraries(["tomo-"])
    if not tomo_libs and importlib.util.find_spec("tomopy") is not None:
        print("Warning: TomoPy C libraries (libtomo-*) not found; gridrec "
              "and other TomoPy methods will not work in the app.")
    sodium_libs = env_libraries(["sodium"])
    if not sodium_libs:
        print("Warning: libsodium not found; paramiko (Slurm jobs) may not "
              "work in the app.")
    for lib in tomo_libs + sodium_libs:
        command.append(f"--add-binary={lib}{os.pathsep}.")

    command.append(SCRIPT_NAME)

    print("--- Running PyInstaller Command ---")
    print(" ".join(command))
    print("-----------------------------------")
    print("This may take a few minutes...")

    try:
        subprocess.check_call(command)
        print("\n--- Build Successful! ---")
        # Post-build cleanup and move
        shutil.move(source_app_path, final_app_path)
        print("Cleaning up byproducts (build, dist, spec)...")
        shutil.rmtree(dist_path)
        shutil.rmtree(build_path)
        os.remove(spec_file)
        # Final output
        exe_path = os.path.join(final_app_path, f"{EXE_NAME}.exe")
        if platform.system() == "Darwin":
            exe_path = os.path.join(final_app_path, f"{EXE_NAME}.app")
        print(f"Your application is ready in: '{final_app_path}'")
        print(f"To run it, double-click: {exe_path}")
        print("\nTo move your app to different place, move the entire folder.")
        print("By default, the processing scripts are run by the app itself "
              "with its bundled libraries. For Slurm jobs, set a Python "
              "interpreter in the Workflow manager.")
        print("--------------------------------------------------------------")

    except subprocess.CalledProcessError as e:
        print(f"\n--- Build FAILED! ---")
        print(f"Error: {e}")
        print("--------------------------------------------------------------")
    except FileNotFoundError:
        print(f"\n--- Build FAILED! ---")
        print("Error: Python executable not found.")
        print("--------------------------------------------------------------")
        sys.exit(1)


if __name__ == "__main__":
    main()
