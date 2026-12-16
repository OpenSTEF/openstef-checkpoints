# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for the export stall watchdog."""

import subprocess  # noqa: S404 - test runs a fixed script, no untrusted input
import sys

# The watchdog exits the whole process, so each case runs in a fresh interpreter. The stall window is 1 s.
_SCRIPT = """
import time
from openstef_checkpoints.watchdog import stall_watchdog

with stall_watchdog(1) as beat:
{body}
{tail}
"""


def _run_body(body: str, tail: str = "") -> subprocess.CompletedProcess[str]:
    # Arrange
    script = _SCRIPT.format(body=body, tail=tail)

    # Act
    return subprocess.run(  # noqa: S603 - fixed script, no untrusted input
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False
    )


def test_stall_watchdog_exits_with_stack_dump_when_no_beat_within_window() -> None:
    # Act
    result = _run_body("    time.sleep(30)")

    # Assert
    assert result.returncode == 1, result.stderr
    assert "Timeout" in result.stderr


def test_stall_watchdog_stays_alive_while_beats_arrive() -> None:
    # Arrange: the run lasts 3 s, longer than the 1 s window, but a beat lands every 0.5 s
    body = "    for _ in range(6):\n        time.sleep(0.5)\n        beat()"

    # Act
    result = _run_body(body)

    # Assert
    assert result.returncode == 0, result.stderr


def test_stall_watchdog_does_not_fire_after_exit() -> None:
    # Act: the process keeps running 2 s after the block exits, past the 1 s window
    result = _run_body("    pass", tail="time.sleep(2)")

    # Assert: the timer is cancelled on exit, so nothing fires
    assert result.returncode == 0, result.stderr
