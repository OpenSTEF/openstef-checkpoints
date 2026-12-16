# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Stall detection for long export stages."""

import faulthandler
import logging
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger(__name__)


@contextmanager
def stage_watchdog(stage: str, timeout_s: float) -> Iterator[None]:
    """Dump every thread's stack and exit the process if the stage runs longer than `timeout_s`.

    A native call that stalls (such as an ONNX Runtime session) never raises, so the CI job would
    otherwise sit until its own timeout with no trace of where it stopped. `faulthandler` dumps from
    a C-level timer thread, so the dump still appears when the Python interpreter itself is blocked.

    Args:
        stage: Label logged when the watchdog is armed, so the stack dump that follows can be matched to a stage.
        timeout_s: Seconds the stage may run before the process is killed with exit code 1.

    Yields:
        Nothing; wraps the body of the stage.
    """
    logger.info("Watchdog armed for %s (%.0f s)", stage, timeout_s)
    faulthandler.dump_traceback_later(timeout_s, repeat=False, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()
