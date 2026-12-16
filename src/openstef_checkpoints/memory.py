# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Peak resident memory logging for long export runs."""

import logging
import resource
import sys

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024
_KIB = 1024


def peak_rss_mib() -> float:
    """Return the highest resident set size this process has reached, in MiB.

    This is a high-water mark: it never decreases, so it cannot show memory being freed.
    `ru_maxrss` is in bytes on macOS and in kilobytes on Linux.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / _MIB if sys.platform == "darwin" else peak / _KIB


def log_peak_memory(stage: str) -> None:
    """Log the peak resident set size reached so far, tagged with the export stage.

    Args:
        stage: Short label for the step that just finished, e.g. `static base export`.
    """
    logger.info("Peak RSS %.0f MiB after %s", peak_rss_mib(), stage)
