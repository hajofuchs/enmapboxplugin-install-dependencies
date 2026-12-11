#!/usr/bin/env python3
"""Admin-free dependency installer for QGIS plugins on Windows.

Author: HAWK Forest Monitoring Lab (Hans Fuchs) <hajo.fuchs@web.de>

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

1. From the QGIS *Python Console* (Plugins -> Python Console). Paste the single
   line below and edit only the path so it points at the script you downloaded,
   then press Enter::

       # base (GUI + classical ML, no deep learning)
       script=r"C:/Users/you/Downloads/install_qgis_dependencies.py"; exec(open(script,encoding="utf-8").read()); main(["--plugin","enmap-box-base"])

       # full CPU (adds torch + lightning etc., CPU-only wheels)
       script=r"C:/Users/you/Downloads/install_qgis_dependencies.py"; exec(open(script,encoding="utf-8").read()); main(["--plugin","enmap-box-full-cpu"])

       # full CUDA (adds torch + lightning etc., GPU-enabled wheels)
       script=r"C:/Users/you/Downloads/install_qgis_dependencies.py"; exec(open(script,encoding="utf-8").read()); main(["--plugin","enmap-box-full-cuda"])

   (When run inside QGIS the active profile is detected automatically, and the
   packages become importable in the running session right away. Restart QGIS
   once so every plugin also picks them up.)

2. From the **OSGeo4W Shell** (Windows) or a terminal, as a *normal user*::

       python install_qgis_dependencies.py --plugin enmap-box-base
       python install_qgis_dependencies.py --plugin enmap-box-full-cpu
       python install_qgis_dependencies.py --plugin enmap-box-full-cuda
       python install_qgis_dependencies.py --requirements path/to/requirements.txt
       python install_qgis_dependencies.py --packages scikit-learn pyqtgraph

Common options::

    --plugin NAME          Install the preset requirements for a known plugin
                           (enmap-box-base, enmap-box-full-cpu, enmap-box-full-cuda).
    --requirements FILE    Install every package listed in a requirements.txt.
    --packages A B C       Install an explicit list of packages.
    --cpu-torch            Pull torch/torchvision from the CPU-only wheel index
                           (no CUDA). Set automatically for enmap-box-full-cpu.
    --auto-cuda            Probe nvidia-smi and pick the matching PyTorch cuXYZ
                           index automatically (falls back to CPU if no NVIDIA
                           driver is found). Set automatically for
                           enmap-box-full-cuda unless --cuda-version is given.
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
# Preset requirements for the plugins in this workspace
# --------------------------------------------------------------------------- #
# numpy / GDAL / matplotlib ship with QGIS and are intentionally omitted.
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
# CUDA index for torch; cu124 = CUDA 12.4, the newest index that still ships
# torch 2.5.x wheels (see the torch<2.6 pin below).
# Override by setting TORCH_CUDA_INDEX in the environment or editing this line.
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu124"

# Ordered newest -> oldest. First entry whose (major, minor) is <= the CUDA
# version reported by ``nvidia-smi`` wins.
#
# Only indexes that publish torch 2.5.x wheels are listed. cu126 / cu128 were
# created together with torch 2.6+ and have NO 2.5.x wheel, so listing them
# would make the pinned ``torch<2.6`` install fail to resolve. torch is capped
# below 2.6 because torch 2.6.0 crashes QGIS's embedded CPython when loading
# TorchScript models (munmap_chunk in std::regex inside
# SourceImporterImpl::attributeAssignmentSpecialHandlingHack) — see
# _ENMAP_BOX_DL and repo memory tcd-torch-jit-qgis-task-crash.md.
_TORCH_CUDA_INDEXES = [
    (12, 4, "cu124", "CUDA 12.4"),
    (12, 1, "cu121", "CUDA 12.1"),
    (11, 8, "cu118", "CUDA 11.8"),
]

# --------------------------------------------------------------------------- #
# Shared package lists referenced by multiple presets
# --------------------------------------------------------------------------- #
# Core EnMAP-Box runtime dependencies (no deep learning).
# Everything QGIS already ships (numpy, scipy, matplotlib, GDAL, ...) is left
# out on purpose. The transitive numpy resolution is capped to the host's numpy
# MAJOR (see _numpy_constraint_file) so the numpy 1.x QGIS 3.40.x line and the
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
# EnMAP-Box init. Verified via apport coredump 2026-09-07 on Ubuntu 22 + QGIS
# 3.44. ``install()`` calls :func:`check_system_netcdf4_conflict` before
# installing and prints an error telling the user to remove the conflicting
# system package (e.g. ``sudo apt remove python3-netcdf4`` on Debian/Ubuntu)
# when one is detected.
_ENMAP_BOX_BASE: List[str] = [
    "colorama",
    "defusedxml",
    "netCDF4",
    "pyqtgraph",
    "scikit-image",
    "scikit-learn",
    "skops",
]

# Deep-learning packages for the full EnMAP-Box variants.
# torch / torchvision are routed through the appropriate wheel index
# (CPU-only or CUDA) by the --cpu-torch / --cuda-version / --auto-cuda flags.
#
# torch is pinned to the 2.5.x/2.6.x line (``>=2.5.1,<2.7``).
# NOTE: the previous ``<2.6`` cap was based on a DISPROVEN theory — it does
# NOT avoid the QGIS munmap_chunk() heap-corruption abort in
# ``SourceImporterImpl::attributeAssignmentSpecialHandlingHack``: that
# function (and the crash) exists in 2.5.1 too (verified via `nm -C` and a
# reproduced coredump), so capping below 2.6 provided no real protection.
# EnMAP-Box's own code never calls torch.jit.load/jit.script, so it was never
# actually exposed to this crash path anyway. The TreeCrownDelineation plugin
# (which shares this dependencies folder and DOES load TorchScript models)
# now runs torch.jit.load + inference in an isolated python3 subprocess
# instead, which is immune to this bug regardless of torch version — see its
# core/_inference_worker.py.
# The ``<2.7`` cap IS still load-bearing for a SEPARATE, real reason: torch
# >= 2.7 is built against numpy 2.x, and its wheels only exist on cu126/cu128+
# (see auto_cuda_tag() below) — installing that on a numpy-1.x QGIS host
# (Ubuntu 22 / QGIS 3.40.x) segfaults at import time. 2.5.x/2.6.x wheels are
# numpy-1-ABI and only published up to cu124, matching _TORCH_CUDA_INDEXES.
# torchvision 0.20.x/0.21.x is the matching pair for torch 2.5.x/2.6.x.
# Keep in sync with the TCD plugin's core/dependencies.py TORCH_VERSION.
# See repo memory tcd-torch-jit-qgis-crash.md.
_ENMAP_BOX_DL: List[str] = [
    "lightning>=2.5.0.post0",
    "segmentation-models-pytorch>=0.5.0",
    "tensorboard>=2.19.0",
    "torch>=2.5.1,<2.7",
    "torchvision>=0.20.1,<0.22",
    "pandas>=2.2.3",
]

PLUGIN_PRESETS: dict = {
    # Base install: GUI + classical ML only, no deep learning.
    "enmap-box-base": _ENMAP_BOX_BASE,
    # Full install — CPU-only torch (no CUDA, smaller download).
    # --cpu-torch is set automatically when this preset is selected.
    "enmap-box-full-cpu": _ENMAP_BOX_BASE + _ENMAP_BOX_DL,
    # Full install — CUDA-enabled torch (requires a compatible NVIDIA GPU/driver).
    # CUDA 12.4 wheels are used by default (TORCH_CUDA_INDEX); override with
    # --cuda-version if your driver requires a different CUDA toolkit version.
    "enmap-box-full-cuda": _ENMAP_BOX_BASE + _ENMAP_BOX_DL,
}

# Presets for which --cpu-torch is implied automatically (no flag needed).
CPU_TORCH_PRESETS = {"enmap-box-full-cpu"}

# Presets for which --auto-cuda is implied automatically unless the user pins
# --cuda-version or forces --cpu-torch.
AUTO_CUDA_PRESETS = {"enmap-box-full-cuda"}

# Packages that must come from the CPU-only PyTorch wheel index when --cpu-torch
# is requested.
TORCH_PACKAGES = {"torch", "torchvision", "torchaudio"}

# Packages that QGIS provides itself. pip may still pull these in transitively
# (e.g. numpy as a scikit-learn/scipy dependency), but a copy shipped into the
# profile is never used — QGIS imports its own numpy during core init, before the
# profile folder is on sys.path — and only risks version/ABI confusion. They are
# stripped from the target after install so QGIS's own copy stays authoritative.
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
    reproducible SIGSEGV of the whole QGIS process (see the caveat next to
    ``_ENMAP_BOX_BASE``). Only checked on Linux; returns None on
    Windows/macOS or when no conflict is detected.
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
# CUDA auto-detection (uses nvidia-smi; no CUDA toolkit or torch required)
# --------------------------------------------------------------------------- #
def _parse_nvidia_smi_cuda_version(text: str) -> Optional[tuple]:
    """Return (major, minor) parsed from an ``nvidia-smi`` header, or None."""
    import re

    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", text or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _detect_driver_cuda() -> Optional[tuple]:
    """Return (major, minor) of the driver-supported CUDA version, or None.

    Uses ``nvidia-smi`` which is installed with every NVIDIA driver on both
    Windows and Linux; no CUDA toolkit or torch is required.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        result = subprocess.run(  # nosec B603 - fixed exe from PATH, no shell
            [exe],
            capture_output=True,
            text=True,
            timeout=10,
            **_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return _parse_nvidia_smi_cuda_version(result.stdout or "")


def auto_cuda_tag(numpy_major: Optional[int] = None) -> Optional[tuple]:
    """Return (cu_tag, human_label) for the best PyTorch CUDA index, or None.

    * ``numpy_major`` – host numpy MAJOR. When 1, the caller is on a numpy-1.x
      host (Ubuntu 22 with system-provided QGIS, older enterprise images) and
      MUST NOT install a torch built against numpy-2 Cython headers, or the
      QGIS process will segfault at import time. torch >= 2.7 is built against
      numpy 2.x; its wheels only exist on cu126/cu128 (and later). torch 2.6.x
      wheels were only published up to cu124, so we cap the CUDA index at
      cu124 in that case.
    * ``None`` result -> no NVIDIA driver detected at all (caller falls back
      to CPU).
    * ``(None, label)`` result -> an NVIDIA driver WAS detected, but its
      reported CUDA version is older than the oldest supported PyTorch CUDA
      index (currently cu118 / CUDA 11.8). Installing a cu118 wheel onto such
      a driver would either fail to initialize CUDA or behave unpredictably
      at runtime, so the caller falls back to CPU wheels instead.
    * Otherwise returns ``(tag, label)`` for the newest allowed entry from
      :data:`_TORCH_CUDA_INDEXES` whose (major, minor) is <= the
      driver-reported CUDA version and (when capped) whose tag is not newer
      than the numpy-major cap.
    """
    cuda = _detect_driver_cuda()
    if cuda is None:
        return None

    # numpy-1.x hosts: don't pick indexes that only publish torch >= 2.7
    # (their wheels are numpy-2-ABI and segfault against a cached numpy 1.x).
    banned_by_numpy: set = set()
    numpy_cap_note = ""
    if numpy_major == 1:
        banned_by_numpy = {"cu126", "cu128"}
        numpy_cap_note = (
            " [capped at cu124 because host numpy is 1.x; newer torch/CUDA "
            "wheels are numpy-2-ABI and would crash QGIS]"
        )

    for maj, minr, tag, label in _TORCH_CUDA_INDEXES:
        if tag in banned_by_numpy:
            continue
        if (cuda[0], cuda[1]) >= (maj, minr):
            return tag, (
                f"{label} (driver reports CUDA {cuda[0]}.{cuda[1]}){numpy_cap_note}"
            )
    # Driver too old for the oldest supported CUDA index (or the numpy-1 cap
    # banned every remaining candidate) — fall back to CPU wheels rather than
    # installing a CUDA build the driver cannot actually run.
    oldest_label = _TORCH_CUDA_INDEXES[-1][3]
    return None, (
        f"driver reports CUDA {cuda[0]}.{cuda[1]}, older than the oldest "
        f"supported PyTorch CUDA index ({oldest_label}){numpy_cap_note}"
    )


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
# Added by install_qgis_dependencies.py so packages installed into each profile's
# "python/dependencies" folder are importable by every plugin, without admin
# rights and without editing any plugin source. Safe to remove this block.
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
    # Fallback: path that was current when install_qgis_dependencies.py was run.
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
# Requirement gathering
# --------------------------------------------------------------------------- #
def read_requirements_file(path: str) -> List[str]:
    """Return non-comment, non-empty package specifiers from a requirements.txt."""
    packages: List[str] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        packages.append(line.split(";", 1)[0].strip())
    return [p for p in packages if p]


def base_name(spec: str) -> str:
    """Extract the bare package name from a requirement specifier."""
    for sep in ("==", ">=", "<=", "~=", ">", "<", "!=", "["):
        if sep in spec:
            return spec.split(sep, 1)[0].strip()
    return spec.strip()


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
    ``sys.path``, so letting pip drop a *different major* of numpy — or a
    torch wheel built against the wrong numpy ABI — into that folder would
    shadow (and crash) QGIS's own numpy and its C-extensions such as GDAL
    bindings or torch itself.

    Constraints applied:

    * ``numpy`` is capped to the host's major line
      (QGIS 3.40.x -> ``numpy<2``; QGIS 3.44.x -> ``numpy>=2,<3``).
    * On numpy-1.x hosts, ``torch<2.7`` and ``torchvision<0.22`` are also
      capped: torch >= 2.7 is compiled against numpy 2 Cython headers and its
      C-extensions segfault when imported against a cached numpy 1.x.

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

    lines: List[str] = []
    if numpy_major == 1:
        lines.append("numpy<2")
        # torch 2.7+ ships numpy-2-ABI wheels -> segfaults on numpy-1 hosts.
        lines.append("torch<2.7")
        lines.append("torchvision<0.22")
    else:
        lines.append(f"numpy>={numpy_major},<{numpy_major + 1}")

    fd, path = tempfile.mkstemp(prefix="qgis-deps-constraint-", suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(
        f"[info] Host numpy major = {numpy_major}; pip constraints: "
        + "; ".join(lines)
    )
    return path


# Backwards-compat alias for callers/tests that used the old name.
_numpy_constraint_file = lambda: _constraints_file(_host_numpy_major())  # noqa: E731


def _resolve_torch_index(
    cpu_torch: bool,
    cuda_version: Optional[str],
    auto_cuda: bool,
    numpy_major: Optional[int] = None,
) -> tuple:
    """Return (index_url, human_label) for the PyTorch wheel index to use.

    Precedence:

    1. ``cpu_torch`` -> CPU wheel index.
    2. ``cuda_version`` explicit CLI value (e.g. ``cu126``) -> that index.
       Explicit user choice always wins, even on numpy-1 hosts (the caller
       still applies the numpy-1 pip constraint, so an incompatible torch
       version simply fails resolution rather than installing broken code).
    3. ``auto_cuda`` -> probe ``nvidia-smi``; on success use the matching
       cuXYZ index (capped by ``numpy_major`` when 1); falls back to CPU when
       no NVIDIA driver is found OR the driver's CUDA version is older than
       the oldest supported PyTorch CUDA index.
    4. Fallback -> :data:`TORCH_CUDA_INDEX` default (currently cu124).
    """
    if cpu_torch:
        return TORCH_CPU_INDEX, "CPU (--cpu-torch)"
    if cuda_version:
        return (
            f"https://download.pytorch.org/whl/{cuda_version}",
            f"{cuda_version} (--cuda-version)",
        )
    if auto_cuda:
        detected = auto_cuda_tag(numpy_major)
        if detected is None:
            return (
                TORCH_CPU_INDEX,
                "CPU (auto: no NVIDIA driver detected via nvidia-smi)",
            )
        tag, label = detected
        if tag is None:
            return TORCH_CPU_INDEX, f"CPU (auto: {label})"
        return f"https://download.pytorch.org/whl/{tag}", f"auto -> {label}"
    return TORCH_CUDA_INDEX, f"default ({TORCH_CUDA_INDEX.rsplit('/', 1)[-1]})"


def install(
    packages: List[str],
    target: Path,
    cpu_torch: bool,
    dry_run: bool,
    cuda_version: Optional[str] = None,
    auto_cuda: bool = False,
) -> bool:
    """Install ``packages`` into ``target``. Returns True on full success.

    ``cpu_torch``    – route torch-family packages through the CPU-only index.
    ``cuda_version`` – CUDA toolkit tag for the PyTorch wheel index, e.g.
                       ``"cu124"`` or ``"cu126"``; ignored when ``cpu_torch``
                       is True. Defaults to the ``TORCH_CUDA_INDEX`` constant.
    ``auto_cuda``    – probe ``nvidia-smi`` and pick the matching cuXYZ index
                       automatically; ignored when ``cpu_torch`` or an explicit
                       ``cuda_version`` is set. Falls back to CPU if no NVIDIA
                       driver is found.
    """
    if not packages:
        print("Nothing to install.")
        return True

    if any(base_name(p).lower() == "netcdf4" for p in packages):
        conflict_msg = check_system_netcdf4_conflict()
        if conflict_msg:
            print(f"[error] {conflict_msg}")

    torch_pkgs_present = any(
        base_name(p).lower() in TORCH_PACKAGES for p in packages
    )

    # Detect the host numpy major ONCE so the CUDA index picker and the
    # constraint file agree (e.g. numpy 1 -> cap cu124 + torch<2.7).
    numpy_major = _host_numpy_major()
    torch_index, torch_label = _resolve_torch_index(
        cpu_torch, cuda_version, auto_cuda, numpy_major=numpy_major
    )
    if torch_pkgs_present:
        print(f"[info] PyTorch wheel index: {torch_label} -> {torch_index}")

    constraint_path = _constraints_file(numpy_major)
    common = [
        "install",
        "--target", str(target),
        "--upgrade",
        "--no-cache-dir",
        "--only-binary=:all:",
        "--disable-pip-version-check",
    ]
    if constraint_path:
        common += ["--constraint", constraint_path]

    # SINGLE pip call. Previously we split into two calls (non-torch first,
    # then torch with --index-url <cuXYZ>). That was a bug: non-torch packages
    # like ``lightning``, ``segmentation-models-pytorch``, ``torchmetrics``,
    # ``timm`` list ``torch`` in their Requires-Dist, so pip transitively
    # pulled PyPI's plain torch (766 MB) + the whole NVIDIA runtime, then the
    # second call re-downloaded and overwrote everything as torch+cuXYZ.
    # Using ``--index-url <torch_index> --extra-index-url pypi`` lets pip
    # resolve the entire graph once: torch/torchvision are only on the torch
    # index (so they get the +cuXYZ wheel), everything else falls back to
    # PyPI, and each package is downloaded and installed exactly once.
    args = [
        *common,
        "--index-url", torch_index,
        "--extra-index-url", "https://pypi.org/simple",
        *packages,
    ]

    try:
        # Sweep any stale torch/torchvision dist-info folders before the
        # install so PEP 440 local-version drift (torch-2.6.0 alongside
        # torch-2.6.0+cu124) doesn't leave orphaned metadata.
        if torch_pkgs_present:
            _clean_previous_dist_info(
                target,
                [name for name in TORCH_PACKAGES],
                dry_run,
            )
        ok = run_pip(args, dry_run) == 0
    finally:
        if constraint_path:
            try:
                os.remove(constraint_path)
            except OSError:
                pass

    return ok


def _clean_previous_dist_info(
    target: Path, pkg_names: List[str], dry_run: bool
) -> None:
    """Remove any pre-existing ``<pkg>-*.dist-info`` folders in ``target``.

    ``pip install --upgrade --target`` does NOT uninstall previous copies; it
    just overwrites files. Combined with PEP 440 local version segments (e.g.
    ``torch 2.6.0`` from PyPI vs. ``torch 2.6.0+cu124`` from pytorch.org),
    this leaves orphan ``*.dist-info`` folders next to the fresh one. Different
    tools (``importlib.metadata``, ``pip show``, ``pkg_resources``, downstream
    libs that gate on ``importlib.metadata.version('torch')``) then pick an
    arbitrary version string.

    Called before installing torch/torchvision (the only families in this
    installer that use local version segments) to guarantee exactly one
    dist-info per package after the install.
    """
    if not target.is_dir():
        return
    removed: List[str] = []
    for pkg in pkg_names:
        # Both underscore and hyphen forms are valid pip-normalised names; the
        # dist-info folder always uses the *distribution* name with hyphens
        # replaced by underscores.
        prefixes = {
            pkg.lower().replace("_", "-"),
            pkg.lower().replace("-", "_"),
        }
        for entry in target.iterdir():
            if not entry.is_dir() or not entry.name.endswith(".dist-info"):
                continue
            stem = entry.name[: -len(".dist-info")]
            # dist-info name format: <name>-<version>[-<py>-<plat>].dist-info
            # Split at first "-" and compare canonical names.
            head = stem.split("-", 1)[0].lower()
            if head in prefixes:
                removed.append(entry.name)
                if not dry_run:
                    shutil.rmtree(entry, ignore_errors=True)
    if removed:
        verb = "[dry-run] would remove" if dry_run else "Removed stale dist-info"
        print(f"{verb} before torch install: {', '.join(sorted(removed))}")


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
        description="Install QGIS plugin dependencies into the user profile "
        "(no admin rights, no plugin code changes).",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--plugin",
        choices=sorted(PLUGIN_PRESETS),
        help="Install the preset requirements for a known plugin.",
    )
    source.add_argument(
        "--requirements",
        metavar="FILE",
        help="Install every package listed in a requirements.txt file.",
    )
    source.add_argument(
        "--packages",
        nargs="+",
        metavar="PKG",
        help="Install an explicit list of packages.",
    )
    parser.add_argument(
        "--cpu-torch",
        action="store_true",
        help="Fetch torch/torchvision from the CPU-only wheel index (no CUDA). "
             "Set automatically for enmap-box-full-cpu.",
    )
    parser.add_argument(
        "--cuda-version",
        default=None,
        metavar="CU_TAG",
        help="CUDA toolkit tag for the PyTorch wheel index, e.g. cu124 or cu126. "
             f"Defaults to the tag in TORCH_CUDA_INDEX ({TORCH_CUDA_INDEX.rsplit('/', 1)[-1]}) "
             "unless --auto-cuda is used. Use with enmap-box-full-cuda.",
    )
    parser.add_argument(
        "--auto-cuda",
        action="store_true",
        help="Probe nvidia-smi and pick the matching PyTorch cuXYZ index "
             "automatically (falls back to CPU if no NVIDIA driver is found). "
             "Enabled implicitly by the enmap-box-full-cuda preset unless "
             "--cuda-version is given.",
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


def resolve_packages(args: argparse.Namespace) -> List[str]:
    if args.plugin:
        return list(PLUGIN_PRESETS[args.plugin])
    if args.requirements:
        return read_requirements_file(args.requirements)
    if args.packages:
        return list(args.packages)
    return []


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

    # Implicitly enable CPU-only torch for presets that require it.
    if getattr(args, "plugin", None) in CPU_TORCH_PRESETS:
        args.cpu_torch = True

    # Implicitly enable auto-CUDA for the CUDA preset unless the user has
    # forced a specific CUDA tag or CPU wheels.
    if (
        getattr(args, "plugin", None) in AUTO_CUDA_PRESETS
        and not args.cuda_version
        and not args.cpu_torch
    ):
        args.auto_cuda = True

    packages = resolve_packages(args)

    if not packages:
        print(
            "No packages specified. Use one of --plugin / --requirements / "
            "--packages. See --help for details."
        )
        return 2

    target = target_dir(args.profile, args.profiles_path)

    torch_needed = any(base_name(p).lower() in TORCH_PACKAGES for p in packages)
    header_numpy_major = _host_numpy_major()
    torch_index_url, torch_index_label = _resolve_torch_index(
        args.cpu_torch, args.cuda_version, args.auto_cuda,
        numpy_major=header_numpy_major,
    )

    print("QGIS universal dependency installer")
    print(f"  interpreter : {python_executable()}")
    print(f"  profile     : {profile_dir(args.profile, args.profiles_path)}")
    print(f"  target      : {target}")
    print(f"  packages    : {', '.join(packages)}")
    print(f"  cpu-torch   : {args.cpu_torch}")
    print(f"  auto-cuda   : {args.auto_cuda}")
    if torch_needed:
        print(f"  torch-index : {torch_index_label} -> {torch_index_url}")
    print()

    ok = install(
        packages,
        target,
        args.cpu_torch,
        args.dry_run,
        args.cuda_version,
        args.auto_cuda,
    )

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
#     # base
#     script=r"C:/Users/you/Downloads/install_qgis_dependencies.py"; exec(open(script,encoding="utf-8").read()); main(["--plugin","enmap-box-base"])
#     # full CPU
#     script=r"C:/Users/you/Downloads/install_qgis_dependencies.py"; exec(open(script,encoding="utf-8").read()); main(["--plugin","enmap-box-full-cpu"])
#     # full GPU
#     script=r"C:/Users/you/Downloads/install_qgis_dependencies.py"; exec(open(script,encoding="utf-8").read()); main(["--plugin","enmap-box-full-cuda"]) 
# 
# The active profile is detected automatically and the packages become
# importable in the running session right away. Restart QGIS once so every
# plugin also picks them up.
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    if running_inside_qgis():
        # exec()'d in the QGIS Python Console: installing is started by calling main().
        print("Installer loaded. Start the installation with e.g. main(['--plugin', 'enmap-box-base'])")
    else:
        raise SystemExit(main())
