#!/usr/bin/env python3
"""Admin-free dependency installer for the EnMAP-Box *base* plugin on Windows.

Author: HAWK Forest Monitoring Lab (Hans Fuchs) <hajo.fuchs@web.de>

This is a reduced variant of ``install_qgis_dependencies.py`` that installs
ONLY the ``enmap-box-base`` preset (GUI + classical ML, no deep learning, no
torch/CUDA). All multi-plugin / requirements-file / explicit-package-list /
CPU-torch / CUDA-index selection code has been removed on purpose to keep
this script small and easy to audit.

Problem
-------
When QGIS is installed as a *standalone* build under ``C:\\Program Files`` the
OSGeo4W Shell / bundled Python can only ``pip install`` into the read-only
program folder, which requires **administrator rights**. That is fragile and
often impossible on managed machines.

Solution (universal, no admin)
------------------------------
This script installs packages with ``pip install --target`` into a **writable
folder inside the active QGIS user profile** and makes that folder importable
for *every* plugin by writing a small ``startup.py`` into QGIS's *Python home*
directory (the ``QGIS3`` root, e.g. ``%APPDATA%/QGIS/QGIS3`` on Windows). QGIS
executes that ``startup.py`` on every launch, so the packages stay importable
across restarts.
Because it only writes into the user profile it never needs administrator
rights, and because it works purely through ``sys.path`` it requires **no
changes to the target plugin's source code**.

The target folder is ``<profile>/python/dependencies/<pyversion>`` (e.g.
``.../dependencies/3.10``) — the *versioned* folder the QPIP plugin uses and
preserves. QPIP deletes anything in the flat ``dependencies/`` root on startup
(it treats it as a legacy layout), so installing into the versioned subfolder is
what lets our packages survive QGIS restarts; QPIP also adds this folder to
``sys.path`` automatically.

Usage
-----
Run it with the **same Python that runs QGIS**. Two easy ways:

1. From the QGIS *Python Console* (Plugins -> Python Console). Paste the
   single line below and edit only the path so it points at the script you
   downloaded, then press Enter::

       script=r"C:/Users/you/Downloads/install_qgis_dependencies_base.py"; exec(open(script,encoding="utf-8").read()); main([])

   (When run inside QGIS the active profile is detected automatically, and the
   packages become importable in the running session right away. Restart QGIS
   once so every plugin also picks them up.)

2. From the **OSGeo4W Shell** (Windows) or a terminal, as a *normal user*::

       python install_qgis_dependencies_base.py

Common options::

    --profile NAME         Target a named profile (default: "default").
    --profiles-path DIR    Override the profiles root (advanced).
    --no-startup           Do not write/update the profile startup.py.
    --dry-run              Print what would happen without installing.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess  # nosec B404 - only ever runs the local python/pip, no shell
import sys
import tempfile
from pathlib import Path
from typing import List, Optional


# --------------------------------------------------------------------------- #
# enmap-box-base requirements
# --------------------------------------------------------------------------- #
# Core EnMAP-Box runtime dependencies (no deep learning).
# Everything QGIS already ships (numpy, scipy, matplotlib, GDAL, ...) is left
# out on purpose. The transitive numpy resolution is capped to the host's numpy
# MAJOR (see _constraints_file) so the numpy 1.x QGIS 3.40.x line and the
# numpy 2.x QGIS 3.44+ line both stay consistent with their bundled GDAL.
#   colorama       - required by pyqtgraph
#   defusedxml     - required for secure XML reading
#   netCDF4        - required by the hzg_onns EnMAP-Box application. QGIS
#                    (including 3.40.x) does not bundle netCDF4 itself, so it
#                    must be installed here. See the CAVEAT below.
#   pyqtgraph      - required by the EnMAP-Box GUI
#   scikit-learn   - required to run several EnMAP-Box algorithms
#   skops          - required to serialize scikit-learn models
#
# netCDF4 CAVEAT (Linux): its wheel bundles its own
# ``netcdf4.libs/libnetcdf-<hash>.so.22`` (netCDF-c >= 4.9), which can collide
# with an *older system* ``libnetcdf.so.19`` (netCDF-c 4.8.1, e.g. Ubuntu 22)
# that QGIS/GDAL already loaded at Qt startup. The two share function names
# but have different internal data layouts; ``NC_rcfile_insert()`` ends up
# calling ``strdup(NULL)`` and SIGSEGVs the entire QGIS process during
# EnMAP-Box init. ``install()`` calls :func:`check_system_netcdf4_conflict`
# before installing and prints an error telling the user to remove the
# conflicting system package (e.g. ``sudo apt remove python3-netcdf4`` on
# Debian/Ubuntu) when one is detected.
BASE_PACKAGES: List[str] = [
    "colorama",
    "defusedxml",
    "netCDF4",
    "pyqtgraph",
    "scikit-image",
    "scikit-learn",
    "skops",
]

# Packages that QGIS provides itself. pip may still pull these in transitively
# (e.g. numpy as a scikit-learn/scipy dependency), but a copy shipped into the
# profile is never used — QGIS imports its own numpy during core init, before
# the profile folder is on sys.path — and only risks version/ABI confusion.
# They are stripped from the target after install so QGIS's own copy stays
# authoritative.
HOST_PROVIDED_PACKAGES = {"numpy"}


# --------------------------------------------------------------------------- #
# Interpreter discovery (QGIS-for-Windows uses qgis-bin.exe as sys.executable)
# --------------------------------------------------------------------------- #
def python_executable() -> str:
    """Return the path to the real Python interpreter that runs QGIS."""
    exe = sys.executable or ""
    if exe and os.path.basename(exe).lower().startswith("python"):
        return exe

    candidates: List[str] = []
    if sys.platform == "win32":
        candidates += [
            os.path.join(sys.exec_prefix, "python3.exe"),
            os.path.join(sys.exec_prefix, "python.exe"),
            os.path.join(os.path.dirname(exe), "python3.exe"),
            os.path.join(os.path.dirname(exe), "python.exe"),
        ]
    else:
        candidates += [
            os.path.join(sys.exec_prefix, "bin", "python3"),
            os.path.join(sys.exec_prefix, "bin", "python"),
        ]

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return exe  # last resort (works on Linux/macOS)


def _no_window_kwargs() -> dict:
    """subprocess kwargs that suppress a flashing console window on Windows."""
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


# --------------------------------------------------------------------------- #
# netCDF4 / system libnetcdf conflict detection (Linux)
# --------------------------------------------------------------------------- #
def _dpkg_package_installed(pkg_name: str) -> bool:
    """Return True if a Debian/Ubuntu package is installed via dpkg.

    Never raises; returns False when dpkg is unavailable (non-Debian distros,
    Windows, macOS) or on any error.
    """
    exe = shutil.which("dpkg-query")
    if not exe:
        return False
    try:
        result = subprocess.run(  # nosec B603 - fixed exe, fixed args, no shell
            [exe, "-W", "-f=${Status}", pkg_name],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and "install ok installed" in (result.stdout or "")


def check_system_netcdf4_conflict() -> Optional[str]:
    """Return a human warning message if a conflicting system netCDF4 is present.

    On Debian/Ubuntu, the ``python3-netcdf4`` apt package links against the
    *system* ``libnetcdf`` (e.g. ``libnetcdf.so.19`` on Ubuntu 22) - the very
    library QGIS/GDAL already loads. Installing our own netCDF4 wheel
    alongside it (its bundled ``libnetcdf.so.22`` sitting first on
    ``sys.path`` thanks to the profile-deps ``startup.py``) has caused a
    reproducible SIGSEGV of the whole QGIS process. Only checked on Linux;
    returns None on Windows/macOS or when no conflict is detected.
    """
    if not sys.platform.startswith("linux"):
        return None
    if _dpkg_package_installed("python3-netcdf4"):
        return (
            "System package 'python3-netcdf4' is installed and can conflict "
            "with the netCDF4 wheel this installer manages (its bundled "
            "libnetcdf vs. the system libnetcdf QGIS/GDAL already loaded - "
            "this has caused QGIS to crash). Remove it first: "
            "'sudo apt remove python3-netcdf4' (or 'sudo apt purge "
            "python3-netcdf4'), then re-run this installer."
        )
    return None


# --------------------------------------------------------------------------- #
# Profile / target-folder discovery
# --------------------------------------------------------------------------- #
def default_profiles_root() -> Path:
    """Return the per-OS QGIS profiles root when QGIS itself is not running."""
    home = Path(os.path.expanduser("~"))
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
        return base / "QGIS" / "QGIS3" / "profiles"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "QGIS" / "QGIS3" / "profiles"
    return home / ".local" / "share" / "QGIS" / "QGIS3" / "profiles"


def profile_dir(profile: str, profiles_path: Optional[str]) -> Path:
    """Resolve the active QGIS profile directory.

    When executed inside a running QGIS the profile is read from QGIS itself so
    the packages land in the profile the user is actually using. Otherwise it is
    derived from the standard per-OS location (overridable via CLI options).
    """
    if profiles_path:
        return Path(profiles_path) / profile

    # Prefer the live QGIS profile when available (script run from the console).
    # Without a running QGIS, qgisSettingsDirPath() returns a path derived from
    # the Python executable, not the real profile, so it is only used in QGIS.
    if running_inside_qgis():
        from qgis.core import QgsApplication  # type: ignore

        settings_dir = QgsApplication.qgisSettingsDirPath()
        if settings_dir:
            return Path(settings_dir)

    return default_profiles_root() / profile


def deps_dir(profile: str, profiles_path: Optional[str]) -> Path:
    """Return the versioned dependencies folder QPIP uses and preserves.

    QPIP installs into ``python/dependencies/<major.minor>`` and, on startup,
    DELETES anything in the flat ``python/dependencies/`` root (it treats that as
    a legacy layout). Installing into the versioned subfolder means our packages
    survive QGIS restarts and are placed on sys.path by QPIP automatically.
    """
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    return profile_dir(profile, profiles_path) / "python" / "dependencies" / py_ver


def target_dir(profile: str, profiles_path: Optional[str]) -> Path:
    """Writable pip ``--target`` folder inside the profile (QPIP-compatible)."""
    path = deps_dir(profile, profiles_path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- #
# startup.py that keeps the target folder on sys.path for all plugins
# --------------------------------------------------------------------------- #
STARTUP_MARKER = "# >>> qgis-universal-deps (managed) >>>"
STARTUP_END = "# <<< qgis-universal-deps (managed) <<<"


def startup_snippet(deps_path: str) -> str:
    """Return the managed startup block that puts the active profile's deps on sys.path.

    The block resolves the deps path dynamically at runtime via QgsApplication so
    it works correctly for *every* profile without needing to be regenerated.
    ``deps_path`` is embedded as a fallback for environments where qgis.core is
    not importable (e.g. unit-test runners that source startup.py outside QGIS).
    """
    return f"""{STARTUP_MARKER}
# Added by install_qgis_dependencies_base.py so packages installed into each
# profile's "python/dependencies" folder are importable by every plugin,
# without admin rights and without editing any plugin source. Safe to remove
# this block.
import os as _os
import sys as _sys
import warnings as _warnings

# Resolve the active profile's dependencies folder at runtime so this block
# works for every profile without being regenerated per-profile.
try:
    from qgis.core import QgsApplication as _QgsApp
    _profile_dir = _QgsApp.qgisSettingsDirPath()
except Exception:
    _profile_dir = ""

if _profile_dir:
    _py_ver = f"{{_sys.version_info.major}}.{{_sys.version_info.minor}}"
    _deps = _os.path.join(_profile_dir, "python", "dependencies", _py_ver)
else:
    # Fallback: path that was current when install_qgis_dependencies_base.py was run.
    _deps = {deps_path!r}

# Appended, so packages that QGIS ships (numpy, scipy, pandas, ...) keep priority
# over copies pip installed here as dependencies.
if _os.path.isdir(_deps) and _deps not in _sys.path:
    _sys.path.append(_deps)

# netCDF4 >= 1.7 (the first release with Python 3.12/Windows wheels) is compiled
# with numpy 2.x Cython headers. QGIS 3.40.x ships numpy 1.26.4 (1.x), so the
# Cython ABI struct-size check emits a RuntimeWarning on every import of netCDF4
# ("numpy.ndarray size changed, Expected 16 from C header, got 96 from PyObject").
# The extension loads and functions correctly despite this; the filter silences
# the cosmetic noise. Remove when QGIS ships numpy 2.x.
_warnings.filterwarnings(
    "ignore",
    message="numpy.ndarray size changed",
    category=RuntimeWarning,
)
{STARTUP_END}
"""


def write_startup(profile: str, profiles_path: Optional[str], dry_run: bool) -> Path:
    """Create/refresh the QGIS ``startup.py`` with the managed block.

    IMPORTANT: QGIS searches its *Python home directory* (the QGIS3 root, e.g.
    ``%APPDATA%/QGIS/QGIS3`` on Windows) for ``startup.py`` at launch — NOT the
    active profile folder. ``profile_dir`` points at ``.../QGIS3/profiles/<name>``
    so the root is two levels up. A ``startup.py`` written into the profile's
    ``python`` folder is silently never executed.
    """
    root = profile_dir(profile, profiles_path).parent.parent
    startup = root / "startup.py"
    startup.parent.mkdir(parents=True, exist_ok=True)

    deps_path = str(deps_dir(profile, profiles_path))
    snippet = startup_snippet(deps_path)

    existing = startup.read_text(encoding="utf-8") if startup.exists() else ""

    if STARTUP_MARKER in existing:
        # Replace the previously managed block, leave any user code intact.
        head, _, rest = existing.partition(STARTUP_MARKER)
        _, _, tail = rest.partition(STARTUP_END)
        new_content = head.rstrip() + "\n\n" + snippet + tail.lstrip("\n")
    elif existing.strip():
        new_content = existing.rstrip() + "\n\n" + snippet
    else:
        new_content = snippet

    if dry_run:
        print(f"[dry-run] would update startup file: {startup}")
        return startup

    startup.write_text(new_content, encoding="utf-8")
    print(f"Updated startup file: {startup}")
    return startup


# --------------------------------------------------------------------------- #
# pip invocation
# --------------------------------------------------------------------------- #
def run_pip(args: List[str], dry_run: bool) -> int:
    """Run ``python -m pip <args>``; stream output; return the exit code."""
    cmd = [python_executable(), "-m", "pip", *args]
    print("$ " + " ".join(cmd))
    if dry_run:
        return 0
    process = subprocess.Popen(  # nosec B603 - fixed interpreter + pip, no shell
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        **_no_window_kwargs(),
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line.rstrip())
    process.wait()
    print(f"[pip exit code {process.returncode}]")
    return process.returncode


def _host_numpy_major() -> Optional[int]:
    """Return the numpy MAJOR version bundled with the host interpreter.

    Detects numpy in the interpreter that will run pip (:func:`python_executable`)
    so the answer reflects QGIS's own numpy — not any leftover copy already
    dropped into the target folder. Returns None when numpy is not importable.
    """
    exe = python_executable()
    try:
        result = subprocess.run(  # nosec B603 - fixed interpreter, no shell
            [exe, "-c", "import numpy,sys;sys.stdout.write(numpy.__version__)"],
            capture_output=True,
            text=True,
            timeout=15,
            **_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    ver = (result.stdout or "").strip().split(".")
    if not ver or not ver[0].isdigit():
        return None
    return int(ver[0])


def _constraints_file(numpy_major: Optional[int]) -> Optional[str]:
    """Write a pip constraints file scoped to the host's ABI floor.

    The QGIS-managed ``startup.py`` puts the target folder first on
    ``sys.path``, so letting pip drop a *different major* of numpy into that
    folder would shadow (and crash) QGIS's own numpy and its C-extensions such
    as GDAL bindings.

    Constraints applied:

    * ``numpy`` is capped to the host's major line
      (QGIS 3.40.x -> ``numpy<2``; QGIS 3.44.x -> ``numpy>=2,<3``).

    Returns the temp file path or ``None`` if numpy could not be detected
    (in which case no ``--constraint`` is passed and a warning is printed).
    """
    if numpy_major is None:
        print(
            "[warning] Host numpy version could not be detected; installing "
            "without a numpy constraint. If QGIS breaks after this run, "
            "reinstall with matching pins."
        )
        return None

    lines = [f"numpy>={numpy_major},<{numpy_major + 1}"]

    fd, path = tempfile.mkstemp(prefix="qgis-deps-constraint-", suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(
        f"[info] Host numpy major = {numpy_major}; pip constraints: "
        + "; ".join(lines)
    )
    return path


def install(packages: List[str], target: Path, dry_run: bool) -> bool:
    """Install ``packages`` into ``target``. Returns True on full success."""
    if not packages:
        print("Nothing to install.")
        return True

    if any(p.lower() == "netcdf4" for p in packages):
        conflict_msg = check_system_netcdf4_conflict()
        if conflict_msg:
            print(f"[error] {conflict_msg}")

    numpy_major = _host_numpy_major()
    constraint_path = _constraints_file(numpy_major)
    args = [
        "install",
        "--target", str(target),
        "--upgrade",
        "--no-cache-dir",
        "--only-binary=:all:",
        "--disable-pip-version-check",
    ]
    if constraint_path:
        args += ["--constraint", constraint_path]
    args += packages

    try:
        ok = run_pip(args, dry_run) == 0
    finally:
        if constraint_path:
            try:
                os.remove(constraint_path)
            except OSError:
                pass

    return ok


def strip_host_provided(target: Path, dry_run: bool) -> None:
    """Remove host-provided packages (e.g. numpy) pulled in transitively.

    QGIS imports its bundled numpy during core init, before the profile folder is
    on sys.path, so a numpy shipped here is never used and only risks version/ABI
    confusion. Removing it keeps QGIS's own numpy authoritative.
    """
    for name in HOST_PROVIDED_PACKAGES:
        removed: List[str] = []
        for item in target.glob(f"{name}*"):
            if (
                item.name == name
                or item.name.startswith(f"{name}-")
                or item.name == f"{name}.libs"
            ):
                removed.append(item.name)
                if not dry_run:
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink()
        if removed:
            verb = "[dry-run] would remove" if dry_run else "Removed host-provided"
            print(f"{verb} {name} from target: {', '.join(sorted(removed))}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install the enmap-box-base dependencies into the QGIS "
        "user profile (no admin rights, no plugin code changes).",
    )
    parser.add_argument(
        "--profile",
        default="default",
        help='QGIS profile name to target (default: "default").',
    )
    parser.add_argument(
        "--profiles-path",
        default=None,
        help="Override the QGIS profiles root directory (advanced).",
    )
    parser.add_argument(
        "--no-startup",
        action="store_true",
        help="Do not write/update the profile startup.py.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without installing anything.",
    )
    return parser.parse_args(argv)


def running_inside_qgis() -> bool:
    """True when executed inside a running QGIS (e.g. from the QGIS Python Console).

    Being able to import ``qgis.core`` is not enough: ``python-qgis-ltr.bat`` and
    similar launchers make it importable without a running QGIS application.
    """
    try:
        from qgis.core import QgsApplication  # type: ignore

        return QgsApplication.instance() is not None
    except Exception:  # pragma: no cover - qgis not importable outside QGIS
        return False


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    packages = list(BASE_PACKAGES)
    target = target_dir(args.profile, args.profiles_path)

    print("QGIS enmap-box-base dependency installer")
    print(f"  interpreter : {python_executable()}")
    print(f"  profile     : {profile_dir(args.profile, args.profiles_path)}")
    print(f"  target      : {target}")
    print(f"  packages    : {', '.join(packages)}")
    print()

    ok = install(packages, target, args.dry_run)

    strip_host_provided(target, args.dry_run)

    if not args.no_startup:
        write_startup(args.profile, args.profiles_path, args.dry_run)

    # Make the freshly installed packages importable in the current session too
    # (useful when the script is run from the QGIS Python Console).
    target_str = str(target)
    if target_str not in sys.path:
        sys.path.append(target_str)

    if ok:
        print("\nDone. Restart QGIS so every plugin picks up the new packages.")
        return 0
    print("\nSome packages failed to install — see the pip output above.")
    return 1


# --------------------------------------------------------------------------- #
# Quick start from the QGIS Python Console (Plugins -> Python Console).
# Paste the ONE line below, edit only the path to the script you downloaded,
# then press Enter:
#
#     script=r"C:/Users/you/Downloads/install_qgis_dependencies_base.py"; exec(open(script,encoding="utf-8").read()); main([])
#
# The active profile is detected automatically and the packages become
# importable in the running session right away. Restart QGIS once so every
# plugin also picks them up.
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    if running_inside_qgis():
        # exec()'d in the QGIS Python Console: installing is started by calling main().
        print("Installer loaded. Start the installation with e.g. main([])")
    else:
        raise SystemExit(main())
