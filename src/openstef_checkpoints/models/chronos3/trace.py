# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Trace-safe replacements for the Chronos-3 code the ONNX tracer would freeze to the example shape.

The legacy tracer bakes any size read off a tensor into a constant. Two upstream spots do that: the
context time encoding in `_prepare_patched_context` (an `arange` sized from the example length) and the
frame token's scale features in `context_scale_features` (a window sized from the example length). The
replacements here derive every length from the input at run time. Their eager output matches upstream
within float noise, so the export still verifies ONNX against unmodified upstream code.

`torch.cummax` has no ONNX symbolic at opset 17. Chronos-3 uses it to make quantiles monotone, so it is
lowered to an exact Hillis-Steele prefix max.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Final, Protocol
from unittest.mock import patch

import torch
from chronos.chronos3 import model as upstream_model
from chronos.chronos3 import text_layers
from chronos.chronos3.layers import LocScale
from chronos.chronos3.model import Chronos3Model
from chronos.chronos3.text_layers import SCALE_FRACTIONS
from torch.onnx import register_custom_op_symbolic, symbolic_helper, unregister_custom_op_symbolic

_CUMMAX_OP: Final = "aten::cummax"
_SORT_OP: Final = "aten::sort"
# Upstream treats a window with fewer values as having no spread.
_MIN_WINDOW_VALUES: Final = 2
# Sentinel for "no observed position". Upstream uses `iinfo(int64).max`, but the exporter reads that fill value as
# a float (2**63), and converting it back to int64 overflows differently on each CPU. 2**62 is exact in float64 and
# above every position id, so the comparisons behave the same.
_NO_POSITION: Final = 2**62


def _prepare_patched_context_dynamic(
    self: Chronos3Model,
    context: torch.Tensor,
    context_mask: torch.Tensor | None,
    adjust_loc_scale: Callable[[LocScale], LocScale] | None = None,
    norm_skip: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, LocScale]:
    """Build the patched context like upstream, with the time encoding sized from the input.

    The steps run -L..-1 over the padded context, so they come from a cumsum over a tensor template
    instead of an `arange` sized from the example length.

    Returns:
        The patched context, the attention mask, and the instance-norm location and scale.
    """
    if context_mask is not None:
        context = torch.where(context_mask > 0, context, torch.nan)
    context_mask = (
        context_mask.to(context.dtype) if context_mask is not None else (~torch.isnan(context)).to(context.dtype)
    )
    length = self.chronos_config.context_length
    context, context_mask = context[..., -length:], context_mask[..., -length:]
    context, loc_scale = self.instance_norm(context, adjust_loc_scale=adjust_loc_scale, skip=norm_skip)
    context, context_mask = context.to(self.dtype), context_mask.to(self.dtype)

    patched_context = self.patch(context)
    patched_mask = torch.nan_to_num(self.patch(context_mask), nan=0.0)
    patched_context = torch.where(patched_mask > 0.0, patched_context, 0.0)
    attention_mask = patched_mask.sum(dim=-1) > 0

    patch_size = self.chronos_config.input_patch_size
    template = patched_mask.flatten(-2)
    index = torch.ones_like(template).cumsum(-1)
    steps = index - index[..., -1:] - 1
    scale = self.chronos_config.time_encoding_scale or self.chronos_config.context_length
    time = steps.div(scale).unflatten(-1, (-1, patch_size)).to(self.dtype)
    return torch.cat([time, patched_context, patched_mask], dim=-1), attention_mask, loc_scale


def _masked_quantile(ordered: torch.Tensor, last: torch.Tensor, p: float) -> torch.Tensor:
    """Linearly interpolate the quantile of each row's first `last + 1` sorted values.

    Returns:
        One interpolated quantile per row.
    """
    pos = p * last.to(ordered.dtype)
    lo = pos.floor().long()
    hi = torch.minimum(lo + 1, last)
    v_lo = ordered.gather(1, lo.unsqueeze(1)).squeeze(1)
    v_hi = ordered.gather(1, hi.unsqueeze(1)).squeeze(1)
    return v_lo + (v_hi - v_lo) * (pos - lo.to(ordered.dtype))


def _window_spread(x: torch.Tensor, in_window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard deviation and interquartile range of the in-window values of each row.

    Returns:
        The std and IQR per row, both zero where the window holds fewer than two values.
    """
    count = in_window.sum(-1)
    c = count.clamp_min(1).to(x.dtype)
    mean = torch.where(in_window, x, 0.0).sum(-1) / c
    var = torch.where(in_window, x - mean.unsqueeze(1), 0.0).square().sum(-1) / c
    ok = count >= _MIN_WINDOW_VALUES
    ordered = torch.sort(torch.where(in_window, x, torch.inf), dim=-1).values
    last = (count - 1).clamp_min(0)
    iqr = torch.where(ok, _masked_quantile(ordered, last, 0.75) - _masked_quantile(ordered, last, 0.25), 0.0)
    return torch.where(ok, var.sqrt(), 0.0), iqr


def _first_observed_position_traceable(
    patched_context_mask: torch.Tensor,
    position_ids: torch.Tensor,
    group_ids: torch.Tensor,
    skip_unobserved: bool = False,  # noqa: FBT001, FBT002 - positional, to match the upstream call
) -> torch.Tensor:
    """Upstream `_first_observed_position` with `_NO_POSITION` as its sentinel.

    Returns:
        The position of the first observed context patch of each row's group.
    """
    first = patched_context_mask.to(torch.uint8).argmax(dim=-1, keepdim=True)
    position = position_ids.gather(1, first).squeeze(1)
    none = _NO_POSITION
    position = torch.where(patched_context_mask.any(dim=-1), position, none if skip_unobserved else position_ids[:, 0])
    inverse = (group_ids[:, None] == group_ids[None, :]).to(torch.uint8).argmax(dim=-1)
    per_group = torch.full_like(position, none)
    per_group = per_group.scatter_reduce(0, inverse, position, reduce="amin", include_self=True)[inverse]
    if not skip_unobserved:
        return per_group
    return torch.where(per_group == none, position_ids[:, patched_context_mask.shape[1] - 1], per_group)


def context_scale_features_dynamic(context: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Scale features of the trailing windows of each context, without a window sized from the example.

    Upstream keeps the last `ceil(f * L)` steps. Within the valid `floor(n * f)` steps the in-window mask
    already selects the same values, so the full context with that mask gives the same result and keeps
    the length dynamic.

    Returns:
        Log of the per-window spread divided by `scale`, one feature per window statistic.
    """
    x = context.float()
    length = x.shape[1]
    finite = torch.isfinite(x)
    first = torch.where(finite.any(-1), finite.int().argmax(-1), torch.full((x.shape[0],), length, device=x.device))
    observed = (length - first).to(torch.float64)
    denom = scale.float().view(x.shape[0], 1).clamp_min(1e-12)
    from_end = torch.arange(length - 1, -1, -1, device=x.device)

    features: list[torch.Tensor] = []
    for fraction in SCALE_FRACTIONS:
        k = torch.floor(observed * fraction).long()
        in_window = (from_end.unsqueeze(0) < k.unsqueeze(1)) & finite
        std, iqr = _window_spread(x, in_window)
        if fraction < 1.0:
            features.append(std)
        features.append(iqr)
    return torch.log((torch.stack(features, dim=-1) / denom).clamp_min(1e-3))


def visible_text_dynamic(mask: torch.Tensor) -> torch.Tensor:
    """Upstream `_visible` as elementwise ops, so the traced graph has no data-dependent shape math.

    Upstream assigns `visible[~visible.any(dim=1), 0] = True`, which traces to `NonZero` feeding a
    `Where` with a shape-derived condition. ORT's CUDA partitioner cannot place that `Where` (see the
    `transformer_memcpy` failure on base). Here the same slot is set through a broadcast mask.

    Returns:
        Boolean (B, L) mask of visible text slots; rows with none keep slot 0 visible.
    """
    visible = mask.to(torch.bool)
    row_empty = ~visible.any(dim=1, keepdim=True)
    first_slot = torch.arange(visible.shape[1], device=visible.device) == 0
    return visible | (row_empty & first_slot)


class _Graph(Protocol):
    """The slice of the TorchScript graph builder the symbolics use."""

    def op(self, opname: str, *args: object, **kwargs: object) -> object:
        """Append an ONNX node and return its output value."""
        ...


def _constant(g: _Graph, value: torch.Tensor) -> object:
    return g.op("Constant", value_t=value)


def _cummax_symbolic(num_quantiles: int) -> Callable[[_Graph, object, torch._C.Value], tuple[object, object]]:
    """Build the ONNX symbolic for `aten::cummax` over the quantile axis of a `(batch, quantiles, horizon)` tensor.

    Hillis-Steele: each pass takes the max with the value `step` places earlier, doubling `step` until
    it covers all quantiles. Returns values and a dummy int64 index, which is safe because Chronos-3 reads
    only the values from `cummax`.

    Returns:
        The symbolic function to register for `aten::cummax`.
    """

    def cummax(g: _Graph, x: object, dim: torch._C.Value) -> tuple[object, object]:
        # `dim` arrives as a graph value, so read the constant it holds before checking the axis.
        axis = symbolic_helper._maybe_get_const(dim, "i")  # noqa: SLF001
        if axis != 1:
            msg = f"cummax symbolic only supports the quantile axis (dim=1), got dim={axis}"
            raise NotImplementedError(msg)
        starts = _constant(g, torch.tensor([0], dtype=torch.int64))
        ends = _constant(g, torch.tensor([num_quantiles], dtype=torch.int64))
        axes = _constant(g, torch.tensor([1], dtype=torch.int64))
        neg_inf = _constant(g, torch.tensor(float("-inf"), dtype=torch.float32))
        step = 1
        while step < num_quantiles:
            pads = _constant(g, torch.tensor([0, step, 0, 0, 0, 0], dtype=torch.int64))
            padded = g.op("Pad", x, pads, neg_inf, mode_s="constant")
            shifted = g.op("Slice", padded, starts, ends, axes)
            x = g.op("Max", x, shifted)
            step *= 2
        return x, _constant(g, torch.tensor(0, dtype=torch.int64))

    return cummax


def _sort_symbolic(g: _Graph, x: object, dim: torch._C.Value, descending: torch._C.Value) -> object:
    """Lower `aten::sort` to `TopK`, building `K` from a scalar `Gather` plus `Unsqueeze`.

    A `Gather` with a 1-D index on a statically shaped tensor is mis-folded by ONNX Runtime's full graph
    optimization, which then rejects `K` at load time. The scalar index avoids that fold.

    Returns:
        The `TopK` node's (values, indices) outputs, which the TorchScript builder expects.
    """
    axis = symbolic_helper._maybe_get_const(dim, "i")  # noqa: SLF001
    largest = bool(symbolic_helper._maybe_get_const(descending, "b"))  # noqa: SLF001
    length = g.op("Gather", g.op("Shape", x), _constant(g, torch.tensor(axis, dtype=torch.int64)), axis_i=0)
    k = g.op("Unsqueeze", length, _constant(g, torch.tensor([0], dtype=torch.int64)))
    return g.op("TopK", x, k, axis_i=axis, largest_i=int(largest), sorted_i=1, outputs=2)


@contextmanager
def trace_scope(model: Chronos3Model, *, opset: int, num_quantiles: int) -> Iterator[None]:
    """Swap in the trace-safe code and register the custom symbolics for the duration of an export.

    Restores the upstream functions and removes the symbolics on exit, even when the export fails, so the
    patches never leak into other uses of the same process.

    Args:
        model: The inner Chronos-3 model being traced; its class receives the context override.
        opset: ONNX opset the symbolics are registered for.
        num_quantiles: Length of the quantile axis the Hillis-Steele pass covers.

    Yields:
        Nothing; the patched state is active inside the `with` block.
    """
    model_cls = type(model)
    with (
        patch.object(model_cls, "_prepare_patched_context", _prepare_patched_context_dynamic),
        patch.object(text_layers, "context_scale_features", context_scale_features_dynamic),
        patch.object(text_layers, "_visible", visible_text_dynamic),
        patch.object(upstream_model, "_first_observed_position", _first_observed_position_traceable),
    ):
        register_custom_op_symbolic(_CUMMAX_OP, _cummax_symbolic(num_quantiles), opset)
        register_custom_op_symbolic(_SORT_OP, _sort_symbolic, opset)
        try:
            yield
        finally:
            unregister_custom_op_symbolic(_CUMMAX_OP, opset)
            unregister_custom_op_symbolic(_SORT_OP, opset)
