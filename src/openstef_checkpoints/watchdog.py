# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Stall detection for long export runs."""

import faulthandler
from collections.abc import Callable, Iterator
from contextlib import contextmanager


@contextmanager
def stall_watchdog(stall_s: float) -> Iterator[Callable[[], None]]:
    """Dump every thread's stack and exit the process if no progress is reported for `stall_s` seconds.

    A native call that stalls (such as an ONNX Runtime session) never raises, so the CI job would
    otherwise sit until its own timeout with no trace of where it stopped. The check is a silence
    timer, not a budget: a long run stays alive as long as it keeps calling `beat`. `faulthandler`
    dumps from a C-level timer thread, so the dump still appears when the interpreter is blocked.

    Args:
        stall_s: Longest silent stretch, in seconds, allowed between two calls to `beat`.

    Yields:
        The `beat` callable. Call it at each point where work visibly advances.
    """

    def beat() -> None:
        faulthandler.dump_traceback_later(stall_s, repeat=False, exit=True)

    beat()
    try:
        yield beat
    finally:
        faulthandler.cancel_dump_traceback_later()
