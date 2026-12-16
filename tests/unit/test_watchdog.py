# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for the export stage watchdog."""

import subprocess  # noqa: S404 - test runs a fixed script, no untrusted input
import sys

# The watchdog exits the whole process, so each case runs in a fresh interpreter.
_SCRIPT = """
import time
from openstef_checkpoints.watchdog import stage_watchdog

with stage_watchdog("test stage", 1):
    {body}
time.sleep(2)
"""


def _run_stage(body: str) -> subprocess.CompletedProcess[str]:
    # Arrange
    script = _SCRIPT.format(body=body)

    # Act
    return subprocess.run(  # noqa: S603 - fixed script, no untrusted input
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False
    )


def test_stage_watchdog_exits_with_stack_dump_when_stage_stalls() -> None:
    # Act
    result = _run_stage("time.sleep(30)")

    # Assert
    assert result.returncode == 1, result.stderr
    assert "Timeout" in result.stderr


def test_stage_watchdog_does_not_fire_after_fast_stage() -> None:
    # Act
    result = _run_stage("pass")

    # Assert: the timer is cancelled on exit, so the process survives past the timeout.
    assert result.returncode == 0, result.stderr
