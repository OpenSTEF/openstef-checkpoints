# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Resident memory logging for long export runs: peak and current RSS, and a heap release."""

import ctypes
import logging
import os
import resource
import subprocess  # noqa: S404 - only used with a fixed argument list to read RSS on macOS
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024
_KIB = 1024
_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def peak_rss_mib() -> float:
    """Return the highest resident set size this process has reached, in MiB.

    This is a high-water mark: it never decreases, so it cannot show memory being freed.
    `ru_maxrss` is in bytes on macOS and in kilobytes on Linux.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / _MIB if sys.platform == "darwin" else peak / _KIB


def current_rss_mib() -> float:
    """Return the resident set size right now, in MiB, or 0.0 if the platform gives no reading.

    Unlike the peak, this drops when memory is freed, which is what shows whether a release worked.
    Linux reads `/proc/self/statm`; macOS asks `ps`.
    """
    if sys.platform == "darwin":
        completed = subprocess.run(  # noqa: S603 - fixed argument list; no shell
            ["ps", "-o", "rss=", "-p", str(os.getpid())],  # noqa: S607 - fixed system tool
            capture_output=True,
            text=True,
            check=False,
        )
        return int(completed.stdout.strip()) * _KIB / _MIB if completed.stdout.strip() else 0.0
    try:
        resident_pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
    except (OSError, IndexError, ValueError):
        return 0.0
    return resident_pages * _PAGE_SIZE / _MIB


def release_heap_to_os() -> None:
    """Ask glibc to hand freed heap pages back to the OS.

    Python and torch free large tensors into the C heap, which keeps the pages mapped to the process
    even after `gc.collect()`. `malloc_trim` returns them, so a child process started afterwards does
    not compete with memory the parent no longer uses. A no-op where glibc is not present.
    """
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
    except OSError:
        return
    libc.malloc_trim(0)


def log_peak_memory(stage: str) -> None:
    """Log the peak and current resident set size, tagged with the export stage.

    Args:
        stage: Short label for the step that just finished, e.g. `static base export`.
    """
    logger.info("Peak RSS %.0f MiB, current RSS %.0f MiB after %s", peak_rss_mib(), current_rss_mib(), stage)
