# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Check an exported graph against a reference, and build inputs to check it on.

Model-agnostic: the numeric comparison (`DeviationReport.compare`), a CPU run of the
graph (`run_onnx`), and helpers that build realistic test series with missing-value gaps.
A model assembles its own inputs from these so the comparison covers its special paths
(missing values, covariates), where reduced precision is most likely to drift.
"""

import signal
import subprocess  # noqa: S404 - only runs this package's own child process, with a fixed argument list
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Self

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

_REL_EPS = 1e-9  # guards the relative-error denominator

#: Longest an isolated ONNX run may take before it is killed. A CPU run of a Chronos-2 graph takes seconds.
ISOLATED_RUN_TIMEOUT_S = 10 * 60


class DeviationReport(BaseModel):
    """How far a candidate graph's output deviates from the reference."""

    model_config = ConfigDict(frozen=True)

    max_abs: float = Field(description="Maximum absolute difference over all elements.")
    mean_abs: float = Field(description="Mean absolute difference over all elements.")
    rel_mean: float = Field(description="Mean absolute difference relative to the reference's mean magnitude.")
    rmse: float = Field(description="Root-mean-square difference over all elements.")
    within_tolerance: bool = Field(description="Whether the candidate is within the configured (atol, rtol).")

    @classmethod
    def compare(
        cls,
        reference: NDArray[np.floating],
        candidate: NDArray[np.floating],
        *,
        atol: float,
        rtol: float,
    ) -> Self:
        """Compare a candidate's output against the reference, elementwise.

        Args:
            reference: Output of the trusted reference on some inputs.
            candidate: Output of the exported graph on the same inputs.
            atol: Absolute tolerance for the verdict.
            rtol: Relative tolerance for the verdict.

        Returns:
            The differences and pass/fail verdict.

        Raises:
            ValueError: If the outputs do not share a shape.
        """
        if reference.shape != candidate.shape:
            msg = f"output shape mismatch: reference={reference.shape} candidate={candidate.shape}"
            raise ValueError(msg)
        ref, cand = reference.astype(np.float64), candidate.astype(np.float64)
        abs_diff = np.abs(ref - cand)
        return cls(
            max_abs=float(abs_diff.max()),
            mean_abs=float(abs_diff.mean()),
            rel_mean=float(abs_diff.mean() / (np.abs(ref).mean() + _REL_EPS)),
            rmse=float(np.sqrt((abs_diff**2).mean())),
            within_tolerance=bool(np.allclose(ref, cand, atol=atol, rtol=rtol)),
        )


def run_onnx(onnx_path: Path, inputs: Mapping[str, NDArray[np.generic]]) -> NDArray[np.floating]:
    """Run an ONNX graph on CPU and return its first output.

    CPU-only so the only difference from the reference is the graph's own precision.

    Args:
        onnx_path: Path to the ONNX weights file.
        inputs: Named input tensors matching the graph's input names.

    Returns:
        The graph's first output tensor.
    """
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return np.asarray(session.run(None, dict(inputs))[0])


def run_onnx_isolated(
    onnx_path: Path,
    inputs: Mapping[str, NDArray[np.generic]],
    *,
    timeout_s: float = ISOLATED_RUN_TIMEOUT_S,
) -> NDArray[np.floating]:
    """Run an ONNX graph in a fresh interpreter, so its runtime never shares a process with torch.

    Torch and ONNX Runtime each bring their own thread pools and allocator. Running the graph in the
    process that just traced it hung silently on a hosted runner. A child process also gives a clear
    failure when the run is killed (for example by the out-of-memory killer) instead of a vanished job.

    Args:
        onnx_path: Path to the ONNX weights file.
        inputs: Named input tensors matching the graph's input names.
        timeout_s: Seconds the child may run before it is killed.

    Returns:
        The graph's first output tensor.

    Raises:
        RuntimeError: If the child exits non-zero. A negative exit code names the signal that killed it.

    The child is killed and the `subprocess.TimeoutExpired` error propagates if it runs longer than `timeout_s`.
    """
    with tempfile.TemporaryDirectory() as tmp:
        inputs_dir = Path(tmp) / "inputs"
        inputs_dir.mkdir()
        for name, array in inputs.items():
            np.save(inputs_dir / f"{name}.npy", array, allow_pickle=False)
        output_path = Path(tmp) / "output.npy"
        completed = subprocess.run(  # noqa: S603 - fixed argument list; no shell, no untrusted input
            [sys.executable, "-m", __name__, str(onnx_path), str(inputs_dir), str(output_path)],
            check=False,
            timeout=timeout_s,
        )
        if completed.returncode != 0:
            if completed.returncode < 0:
                cause = f"killed by {signal.Signals(-completed.returncode).name} (SIGKILL usually means out of memory)"
            else:
                cause = f"exited with code {completed.returncode}"
            msg = f"Isolated ONNX run of {onnx_path.name} {cause}"
            raise RuntimeError(msg)
        return np.load(output_path)


def _child_main(argv: list[str]) -> None:
    """Run one graph from `run_onnx_isolated`'s child process and save its output as `.npy`."""
    onnx_path, inputs_dir, output_path = argv
    inputs = {path.stem: np.load(path) for path in Path(inputs_dir).glob("*.npy")}
    np.save(output_path, run_onnx(Path(onnx_path), inputs))


def synthetic_series(length: int, *, seed: int) -> NDArray[np.float32]:
    """Generate one realistic series (trend + seasonal sine + noise).

    Real load-like structure exercises activation ranges and normalisation far better
    than white noise.

    Args:
        length: Number of timesteps.
        seed: Seed for reproducibility; vary it for distinct series.

    Returns:
        A 1-D `float32` array of shape `(length,)`.
    """
    rng = np.random.default_rng(seed)
    trend = np.linspace(0.0, rng.uniform(-2.0, 2.0), length)
    season = np.sin(np.linspace(0.0, rng.uniform(4.0, 12.0) * np.pi, length))
    return (trend + season + rng.standard_normal(length) * 0.1).astype(np.float32)


def inject_nan_gaps(series: NDArray[np.float32], *, gaps: int, gap_length: int, seed: int) -> NDArray[np.float32]:
    """Return a copy of series with gaps runs of NaN (the NaN-aware path's input).

    Args:
        series: The 1-D series to copy and punch gaps into.
        gaps: Number of NaN runs.
        gap_length: Length of each run.
        seed: Seed for gap placement.

    Returns:
        A copy with NaN gaps; the original is untouched.
    """
    out = series.copy()
    if gaps <= 0 or gap_length <= 0:
        return out
    rng = np.random.default_rng(seed)
    for start in rng.integers(0, max(len(out) - gap_length, 1), size=gaps):
        out[start : start + gap_length] = np.nan
    return out


if __name__ == "__main__":
    _child_main(sys.argv[1:])
