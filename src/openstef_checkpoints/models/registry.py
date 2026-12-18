# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""The preconfigured models this tool exports, in one place.

Each entry is a ready-to-export configuration, registered in `MODELS` by slug. Adding
a model (a new size, or a different family) means adding it here, not editing the CLI.
"""

from openstef_checkpoints.models.chronos2.config import Chronos2Model
from openstef_checkpoints.models.chronos3.config import Chronos3Model

CHRONOS2 = Chronos2Model(slug="chronos-2", source_model_id="amazon/chronos-2")
# The small size is published under the autogluon org, not amazon.
CHRONOS2_SMALL = Chronos2Model(slug="chronos-2-small", source_model_id="autogluon/chronos-2-small")

# Chronos-3 sizes are all listed; `chronos-3-tiny` is the default for serving (smallest, fastest).
# `chronos-3-large` is exported only on manual request: its weights are several GB, so whether a
# hosted runner can build it is still unverified.
CHRONOS3_TINY = Chronos3Model(slug="chronos-3-tiny", source_model_id="amazon/chronos-3-tiny")
CHRONOS3_MINI = Chronos3Model(slug="chronos-3-mini", source_model_id="amazon/chronos-3-mini")
# Small, base, and large ship dynamic only. Their static graphs cost far more memory in ONNX Runtime's
# graph optimizer (~12 GB for base, against ~2 GB for the dynamic graph), and the static variant is only
# a performance option.
CHRONOS3_SMALL = Chronos3Model(slug="chronos-3-small", source_model_id="amazon/chronos-3-small", static_export=False)
CHRONOS3_BASE = Chronos3Model(slug="chronos-3-base", source_model_id="amazon/chronos-3-base", static_export=False)
CHRONOS3_LARGE = Chronos3Model(slug="chronos-3-large", source_model_id="amazon/chronos-3-large", static_export=False)

MODELS: dict[str, Chronos2Model] = {
    model.slug: model
    for model in (
        CHRONOS2,
        CHRONOS2_SMALL,
        CHRONOS3_TINY,
        CHRONOS3_MINI,
        CHRONOS3_SMALL,
        CHRONOS3_BASE,
        CHRONOS3_LARGE,
    )
}
