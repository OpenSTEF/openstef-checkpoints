# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""The Chronos-3 side of the export: the pipeline loader and the trace scope around the base export.

Chronos-3 reuses the Chronos-2 exporter, wrapper, verification, and variant handling. This module
changes three seams: the pipeline it loads, the trace-safe patches active while the base graph is
traced, and the model-family tag. Needs torch and chronos, so it is imported only when an export runs.
"""

from functools import cached_property
from pathlib import Path
from typing import ClassVar, override

import numpy as np
import torch
from chronos import Chronos3Model as UpstreamChronos3
from chronos import Chronos3Pipeline
from chronos.chronos3 import Chronos3TextInputs
from numpy.typing import NDArray
from torch import nn

from openstef_checkpoints.checkpoint import CheckpointMetadata
from openstef_checkpoints.models.chronos2.config import Variant
from openstef_checkpoints.models.chronos2.export import Chronos2Exporter, _register_symbolic_ops
from openstef_checkpoints.models.chronos3.trace import trace_scope


class Chronos3OnnxModule(nn.Module):
    """Wrap Chronos-3 so it takes plain tensors in, including the text inputs, and returns one tensor out.

    The text inputs are a fixed-width embedding per slot plus a float slot mask (1 filled, 0 empty).
    An empty slot becomes the model's learned sentinel and is invisible to attention, so an all-zero
    mask gives the same forecast as a model without text.
    """

    def __init__(self, model: nn.Module, output_patch_size: int) -> None:
        """Wrap model so the output horizon follows the future-covariate width.

        Args:
            model: The inner Chronos-3 model (`pipeline.model`).
            output_patch_size: Steps per output patch, used to convert the future width to patches.
        """
        super().__init__()
        self.model = model
        self.output_patch_size = output_patch_size

    @override
    def forward(
        self,
        context: torch.Tensor,
        group_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        future_covariates: torch.Tensor,
        future_covariates_mask: torch.Tensor,
        text_embeds: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run the model with text and return only its quantile predictions.

        Args:
            context: Per-series history `(batch, context_length)`.
            group_ids: Group id per row (covariates share their target's id).
            attention_mask: Validity mask over the context.
            future_covariates: Known-future values per row `(batch, horizon)`.
            future_covariates_mask: Which future values are known (1) vs ignored (0).
            text_embeds: Pooled text vector per slot `(batch, slots, embed_dim)`.
            text_mask: Filled (1) vs empty (0) slot `(batch, slots)`.

        Returns:
            The quantile-prediction tensor.
        """
        # Traced as a symbolic shape op, so the ONNX graph keeps the future length dynamic.
        num_output_patches = future_covariates.shape[-1] // self.output_patch_size
        return self.model(
            context=context,
            group_ids=group_ids,
            context_mask=attention_mask,
            future_covariates=future_covariates,
            future_covariates_mask=future_covariates_mask,
            num_output_patches=num_output_patches,
            text=Chronos3TextInputs(embeds=text_embeds, mask=text_mask.bool()),
        ).quantile_preds


class Chronos3Exporter(Chronos2Exporter):
    """Export and verify the ONNX variants of one Chronos-3 model.

    Inherits the whole Chronos-2 flow (`run`, variant materialisation, verification, metadata) and
    overrides how the model is loaded, how the base graph is traced, and the text inputs.
    """

    #: Model family recorded in each variant's metadata.
    MODEL_FAMILY: ClassVar[str] = "chronos3"
    INPUT_NAMES: ClassVar[tuple[str, ...]] = (*Chronos2Exporter.INPUT_NAMES, "text_embeds", "text_mask")

    @cached_property
    def _inner(self) -> UpstreamChronos3:
        """Load the Chronos-3 pipeline in fp32 and return its eval-mode inner model.

        fp32 is forced because upstream loads the checkpoint's own dtype on CUDA, and the export
        must not depend on that.
        """
        return Chronos3Pipeline.from_pretrained(
            self.model.source_model_id, device_map=str(self._device), dtype=torch.float32
        ).model.eval()

    @cached_property
    def _wrapper(self) -> Chronos3OnnxModule:
        """The text-aware wrapper traced into ONNX, with the tracer's symbolic ops registered."""
        _register_symbolic_ops(self.OPSET)
        return Chronos3OnnxModule(self._inner, output_patch_size=self._output_patch_size).eval()

    @cached_property
    def _text_embed_dim(self) -> int:
        """Width of one text-embedding slot, from the checkpoint's text config.

        Raises:
            RuntimeError: If the checkpoint has no text config to size the text inputs from.
        """
        text_config = self._inner.text_config
        if text_config is None:
            msg = "Chronos-3 checkpoint has no text_config; cannot size the text inputs"
            raise RuntimeError(msg)
        return text_config.embed_dim

    @override
    def _metadata(self, variant: Variant) -> CheckpointMetadata:
        """Add the text-slot width to the Chronos-2 metadata so the forecaster can size empty slots.

        Returns:
            The metadata with `text_embed_dim` set.
        """
        return super()._metadata(variant).model_copy(update={"text_embed_dim": self._text_embed_dim})

    @override
    def _representative_inputs(self, *, covariate_rows: int, seed: int) -> dict[str, NDArray[np.generic]]:
        """Build the Chronos-2 representative batch and add one empty text slot per row.

        Returns:
            Named arrays matching `INPUT_NAMES`, with every text slot masked off.
        """
        inputs = super()._representative_inputs(covariate_rows=covariate_rows, seed=seed)
        batch = inputs["context"].shape[0]
        inputs["text_embeds"] = np.zeros((batch, 1, self._text_embed_dim), dtype=np.float32)
        inputs["text_mask"] = np.zeros((batch, 1), dtype=np.float32)
        return inputs

    @override
    def _dynamic_axes(self) -> dict[str, dict[int, str]]:
        """Add the text-slot axis to the Chronos-2 dynamic axes.

        Returns:
            Map from ONNX tensor name to its dynamic axis indices and names.
        """
        return {
            **super()._dynamic_axes(),
            "text_embeds": {0: "batch", 1: "text_slots"},
            "text_mask": {0: "batch", 1: "text_slots"},
        }

    @override
    def _export_base(self, *, static: bool) -> Path:
        """Trace the base graph with the trace-safe Chronos-3 patches active.

        The patches are scoped to the trace, so the reference and verification run on unmodified
        upstream code.

        Returns:
            The path to the exported base `.onnx`.
        """
        with trace_scope(self._inner, opset=self.OPSET, num_quantiles=len(self._native_quantiles)):
            return super()._export_base(static=static)
