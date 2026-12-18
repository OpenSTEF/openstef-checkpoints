# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for the resident-memory readings used to show export memory being released."""

import sys

import numpy as np
import pytest

from openstef_checkpoints.memory import current_rss_mib, peak_rss_mib, release_heap_to_os


@pytest.mark.skipif(sys.platform != "linux", reason="macOS keeps freed pages mapped, so RSS does not drop")
def test_current_rss_mib_drops_when_large_array_is_freed() -> None:
    """Current RSS must fall after a 256 MiB array is freed; the peak must keep its high-water mark."""
    # Arrange
    before = current_rss_mib()
    array = np.ones(256 * 1024 * 1024 // 8, dtype=np.float64)  # touch every page so it is resident
    loaded = current_rss_mib()

    # Act
    del array
    release_heap_to_os()
    after = current_rss_mib()

    # Assert
    assert loaded - before > 200, "allocation did not show up in current RSS"
    assert loaded - after > 200, "freed memory did not drop out of current RSS"
    # ru_maxrss and /proc/self/statm are sampled differently, so allow slack; a reset peak would drop ~256 MiB.
    assert peak_rss_mib() >= loaded - 16, "peak RSS must keep the high-water mark"
