# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for the Chronos-3 export path: trace-safe ops and an end-to-end export.

These need torch, chronos, and onnxruntime, so they skip when any is absent. Models use random
weights, so the tests run offline and never download a checkpoint.
"""

from pathlib import Path
from typing import override

import numpy as np
import onnx
import pytest

pytest.importorskip("torch")
pytest.importorskip("chronos")
pytest.importorskip("onnxruntime")

import onnxruntime as ort
import torch
from chronos import Chronos3Config
from chronos import Chronos3Model as UpstreamChronos3
from chronos.chronos3 import text_layers
from torch import nn

from openstef_checkpoints.graph.transforms import export_module
from openstef_checkpoints.models.chronos2.config import Variant
from openstef_checkpoints.models.chronos3.config import Chronos3Model as Chronos3Spec
from openstef_checkpoints.models.chronos3.export import Chronos3Exporter
from openstef_checkpoints.models.chronos3.trace import context_scale_features_dynamic, trace_scope, visible_text_dynamic

OPSET = 17
# The Chronos-3 quantile grid has 103 points (not a power of two), so the last Hillis-Steele step is partial.
_SPEC = Chronos3Spec(slug="chronos-3-test", source_model_id="random/tiny", context_days=1, horizon_days=14)
_SPEC_TEXT_EMBED_DIM = 32  # Must match the text_config embed_dim in _tiny_upstream.


def _tiny_upstream() -> UpstreamChronos3:
    """A random-weight Chronos-3 small enough to trace in milliseconds."""
    config = Chronos3Config(
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_layers=2,
        num_heads=4,
        chronos_config={
            "context_length": 512,
            "input_patch_size": 16,
            "input_patch_stride": 16,
            "output_patch_size": 16,
            "quantiles": [0.1, 0.5, 0.9],
            "max_output_patches": 64,
        },
        text_config={"embed_dim": 32},
    )
    torch.manual_seed(0)
    return UpstreamChronos3(config).eval()


class _Cummax(nn.Module):
    """Returns the running max over the quantile axis, the only cummax call the export keeps."""

    def __init__(self) -> None:
        super().__init__()
        self.axis = 1

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.cummax(dim=self.axis).values


class _SortValues(nn.Module):
    """Sorts along the last axis, the in-window quantile path of the frame token."""

    def __init__(self) -> None:
        super().__init__()
        self.axis = -1

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.sort(dim=self.axis).values


def _shrink(inputs: dict[str, np.ndarray], *, context_steps: int, horizon_steps: int) -> dict[str, np.ndarray]:
    """Trim the trailing context and leading future so the graph runs at a new length."""
    return {
        "context": np.ascontiguousarray(inputs["context"][:, -context_steps:]),
        "group_ids": np.array([0, 0, 1, 2], dtype=np.int64),
        "attention_mask": np.ascontiguousarray(inputs["attention_mask"][:, -context_steps:]),
        "future_covariates": np.ascontiguousarray(inputs["future_covariates"][:, :horizon_steps]),
        "future_covariates_mask": np.ascontiguousarray(inputs["future_covariates_mask"][:, :horizon_steps]),
        "text_embeds": inputs["text_embeds"],
        "text_mask": inputs["text_mask"],
    }


def test_context_scale_features_dynamic_matches_upstream_when_length_varies() -> None:
    """The dynamic scale features equal upstream's windowed version, including NaN gaps."""
    # Arrange
    generator = torch.Generator().manual_seed(0)
    scale = torch.tensor([1.0, 2.0, 0.5])

    for length in (96, 1000):
        # Arrange
        context = torch.randn(3, length, generator=generator)
        context[1, : length // 3] = torch.nan  # later first observation
        context[2, -2:] = torch.nan  # trailing gap

        # Act
        expected = text_layers.context_scale_features(context, scale)
        actual = context_scale_features_dynamic(context, scale)

        # Assert
        torch.testing.assert_close(actual, expected)


def test_visible_traceable_matches_upstream_when_rows_are_empty() -> None:
    """The elementwise visibility mask equals upstream's, including rows with no filled slot."""
    # Arrange
    mask = torch.tensor([[0, 0, 0], [0, 1, 0], [1, 1, 1], [0, 0, 1]], dtype=torch.float32)

    # Act
    expected = text_layers._visible(mask)
    actual = visible_text_dynamic(mask)

    # Assert
    torch.testing.assert_close(actual, expected)


def test_exported_base_graph_has_no_nonzero_when_text_visibility_is_traced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exported graph has no NonZero, the data-dependent op ORT's CUDA partitioner cannot place."""
    # Arrange
    model = _tiny_upstream()
    monkeypatch.setattr(Chronos3Exporter, "_inner", property(lambda _self: model))
    exporter = Chronos3Exporter(model=_SPEC, out_dir=tmp_path, device="cpu")

    # Act
    graph = onnx.load(str(exporter._export_base(static=False)), load_external_data=False).graph

    # Assert
    op_types = {node.op_type for node in graph.node}
    assert "NonZero" not in op_types, "boolean-index visibility is back in the traced graph"


@pytest.mark.parametrize("num_quantiles", [pytest.param(9, id="nine"), pytest.param(103, id="chronos3_grid")])
def test_cummax_symbolic_matches_torch_when_quantile_count_varies(tmp_path: Path, num_quantiles: int) -> None:
    """The Hillis-Steele symbolic reproduces `torch.cummax` exactly for any quantile count."""
    # Arrange
    torch.manual_seed(0)
    x = torch.randn(2, num_quantiles, 5)

    # Act
    with trace_scope(_tiny_upstream(), opset=OPSET, num_quantiles=num_quantiles):
        path = export_module(
            _Cummax(),
            (x,),
            input_names=["x"],
            output_names=["y"],
            dynamic_axes={},
            opset=OPSET,
            dst=tmp_path / "cummax.onnx",
        )
    (onnx_out,) = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})

    # Assert
    np.testing.assert_array_equal(onnx_out, x.cummax(dim=1).values.numpy())


@pytest.mark.parametrize(
    ("dynamic_length", "lengths"),
    [
        pytest.param(True, (6, 11), id="dynamic_length"),
        # Static shapes are the case ORT's full graph optimization mis-folds, so it must load with defaults.
        pytest.param(False, (6,), id="static_length"),
    ],
)
def test_sort_symbolic_matches_torch_and_loads_in_ort_when_length_varies_or_is_static(
    tmp_path: Path, *, dynamic_length: bool, lengths: tuple[int, ...]
) -> None:
    """The sort symbolic yields `torch.sort` values and loads under ORT's default optimization."""
    # Arrange
    torch.manual_seed(0)
    x = torch.randn(2, 4, 6)
    dynamic_axes = {"x": {2: "length"}, "y": {2: "length"}} if dynamic_length else {}
    with trace_scope(_tiny_upstream(), opset=OPSET, num_quantiles=3):
        path = export_module(
            _SortValues(),
            (x,),
            input_names=["x"],
            output_names=["y"],
            dynamic_axes=dynamic_axes,
            opset=OPSET,
            dst=tmp_path / "sort.onnx",
        )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    for length in lengths:
        # Act
        sample = torch.randn(2, 4, length)
        (onnx_out,) = session.run(None, {"x": sample.numpy()})

        # Assert
        np.testing.assert_array_equal(onnx_out, sample.sort(dim=-1).values.numpy())


def test_exported_graph_matches_torch_when_batch_context_and_horizon_vary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The traced graph tracks torch at the 84-patch maximum and at shorter, grouped inputs."""
    # Arrange
    model = _tiny_upstream()
    monkeypatch.setattr(Chronos3Exporter, "_inner", property(lambda _self: model))
    exporter = Chronos3Exporter(model=_SPEC, out_dir=tmp_path, device="cpu")
    base = exporter._export_base(static=False)
    session = ort.InferenceSession(str(base), providers=["CPUExecutionProvider"])
    representative = exporter._representative_inputs(covariate_rows=3, seed=0)
    shorter = _shrink(representative, context_steps=64, horizon_steps=6 * 16)

    # Act
    checks = []
    for inputs in (representative, shorter):
        reference = np.asarray(exporter._reference(inputs))
        (onnx_out,) = session.run(None, {name: inputs[name] for name in exporter.INPUT_NAMES})
        checks.append((reference, np.asarray(onnx_out)))

    # Assert
    for reference, onnx_out in checks:
        assert onnx_out.shape == reference.shape
        relative_error = float(np.max(np.abs(onnx_out - reference)) / np.max(np.abs(reference)))
        assert relative_error < 1e-4, f"ONNX deviates from torch by {relative_error:.2e} relative"
    # The variant tags its metadata with the family so the loader can tell Chronos-3 from Chronos-2,
    # and records the text-slot width the forecaster needs to send empty slots.
    metadata = exporter._metadata(Variant(precision="fp32", static=False))
    assert metadata.model_family == "chronos3"
    assert metadata.text_embed_dim == _SPEC_TEXT_EMBED_DIM


@pytest.mark.parametrize("slots", [pytest.param(1, id="one_slot"), pytest.param(3, id="three_slots")])
def test_text_graph_matches_torch_and_moves_forecast_only_when_a_slot_is_filled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slots: int
) -> None:
    """Filled text slots reach the ONNX graph at any slot count, and empty slots leave the forecast alone."""
    # Arrange
    model = _tiny_upstream()
    monkeypatch.setattr(Chronos3Exporter, "_inner", property(lambda _self: model))
    exporter = Chronos3Exporter(model=_SPEC, out_dir=tmp_path, device="cpu")
    session = ort.InferenceSession(str(exporter._export_base(static=False)), providers=["CPUExecutionProvider"])
    empty = exporter._representative_inputs(covariate_rows=1, seed=0)
    batch = empty["context"].shape[0]
    rng = np.random.default_rng(0)
    filled = {
        **empty,
        "text_embeds": rng.standard_normal((batch, slots, _SPEC_TEXT_EMBED_DIM)).astype(np.float32),
        "text_mask": np.ones((batch, slots), dtype=np.float32),
    }

    # Act
    reference_empty = np.asarray(exporter._reference(empty))
    reference_filled = np.asarray(exporter._reference(filled))
    onnx_filled = np.asarray(session.run(None, {name: filled[name] for name in exporter.INPUT_NAMES})[0])

    # Assert
    relative_error = float(np.max(np.abs(onnx_filled - reference_filled)) / np.max(np.abs(reference_filled)))
    assert relative_error < 1e-4, f"ONNX deviates from torch by {relative_error:.2e} relative"
    # A filled slot must move the forecast, or the text path is not reaching the graph.
    text_effect = float(np.max(np.abs(reference_filled - reference_empty)) / np.max(np.abs(reference_empty)))
    assert text_effect > 1e-3, f"filled text barely changed the forecast ({text_effect:.2e})"
