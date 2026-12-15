# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Configuration for exporting a Chronos-3 model to ONNX.

`Chronos3Model` shares Chronos-2's sizing and variant matrix, so it extends `Chronos2Model` and
changes only what differs: the source checkpoint, the model card, and the per-size defaults. The
preconfigured sizes live in `openstef_checkpoints.models.registry`.

No torch import here, so the CLI can list and size variants without the source-model stack.
"""

from pathlib import Path
from typing import ClassVar, override

from openstef_checkpoints.models.chronos2.config import Chronos2Model, Variant


class Chronos3Model(Chronos2Model):
    """A published Chronos-3 size and how to export it.

    Text steering is not part of the exported graph: the text-embedding inputs need a separate
    embedding model, so the graph runs the numeric path only.
    """

    #: Model-card template for Chronos-3 checkpoints, one per size.
    CARD_TEMPLATE: ClassVar[Path] = Path(__file__).parent / "card.md.jinja"

    #: Family-level index template for the shared repo.
    INDEX_TEMPLATE: ClassVar[Path] = Path(__file__).parent / "index.md.jinja"

    #: The one repo every Chronos-3 size publishes into, each size in its own folder.
    FAMILY_REPO: ClassVar[str] = "chronos-3-onnx"

    #: fp32 only: int8 drifts too far per element on Chronos-3 to publish.
    DEFAULT_VARIANTS: ClassVar[tuple[Variant, ...]] = (
        Variant(precision="fp32", static=True),
        Variant(precision="fp32", static=False),
    )

    @override
    def repo_name(self) -> str:
        """The shared family repo, so every size sits in one repo.

        Returns:
            `chronos-3-onnx`, regardless of size.
        """
        return self.FAMILY_REPO

    @override
    def folder(self) -> str | None:
        """The size's own folder inside the family repo.

        Returns:
            The model slug, e.g. `chronos-3-tiny`.
        """
        return self.slug
