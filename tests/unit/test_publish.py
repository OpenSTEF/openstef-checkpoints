# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for the publish manifest and card rendering (no network)."""

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper

from openstef_checkpoints import publish
from openstef_checkpoints.models.chronos2.config import Chronos2Model
from openstef_checkpoints.models.chronos3.config import Chronos3Model
from openstef_checkpoints.publish import (
    ExportProvenance,
    ExportWindow,
    IndexEntry,
    Manifest,
    VariantRecord,
    publish_repo,
    render_index,
)


def _manifest() -> Manifest:
    return Manifest(
        slug="chronos-2",
        repo_id="OpenSTEF/chronos-2-onnx",
        provenance=ExportProvenance(
            source_model_id="amazon/chronos-2",
            source_revision="abc123",
            exporter_revision="def456",
            tooling="onnx=1.17 onnxruntime=1.20 torch=2.4",
            exported_at="2026-06-17T00:00:00+00:00",
        ),
        window=ExportWindow(
            context_length=5760,
            horizon_length=672,
            resolution_minutes=15,
            static_batch=4,
        ),
        variants=[
            VariantRecord(
                filename="chronos-2_static.onnx",
                precision="fp32",
                static_shapes=True,
                max_abs=1e-5,
                within_tolerance=True,
                publish=True,
            ),
            VariantRecord(
                filename="chronos-2.onnx",
                precision="fp32",
                static_shapes=False,
                max_abs=2e-5,
                within_tolerance=True,
                publish=True,
            ),
            VariantRecord(
                filename="chronos-2_fp16.onnx",
                precision="fp16",
                static_shapes=False,
                max_abs=0.3,
                within_tolerance=False,
                publish=False,
            ),
        ],
    )


def test_manifest_round_trips_through_directory(tmp_path: Path) -> None:
    """A manifest writes to and reads back from a directory unchanged."""
    manifest = _manifest()
    manifest.write(tmp_path)
    assert Manifest.read(tmp_path) == manifest


def test_card_advertises_only_published_variants_with_license_and_provenance() -> None:
    """The card lists published variants, the upstream license, and provenance, never build-only ones."""
    card = _manifest().render_card(Chronos2Model.CARD_TEMPLATE, source_license="apache-2.0", folder=None)
    assert "chronos-2_static.onnx" in card
    assert "chronos-2_fp16.onnx" not in card  # build-only (publish=False) is withheld
    assert "amazon/chronos-2" in card
    assert "apache-2.0" in card  # upstream weights license
    assert "def456" in card  # exporter revision stamped


def test_card_describes_the_static_shape() -> None:
    """The card spells out the fixed batch, context, and horizon a static graph bakes in."""
    card = _manifest().render_card(Chronos2Model.CARD_TEMPLATE, source_license="apache-2.0", folder=None)
    assert "`context` | (4, 5760)" in card  # batch from static_batch, context from the window
    assert "`future_covariates` | (4, 672)" in card  # horizon from the window
    assert "60 days at 15-minute resolution" in card  # 5760 steps * 15 min


def test_card_for_dynamic_only_size_omits_static_claims() -> None:
    """A size that publishes only the dynamic variant says so and drops the static-only wording."""
    # Arrange
    manifest = Manifest(
        slug="chronos-3-base",
        repo_id="OpenSTEF/chronos-3-onnx",
        provenance=_manifest().provenance,
        window=ExportWindow(context_length=5760, horizon_length=672, resolution_minutes=15),
        variants=[
            VariantRecord(
                filename="chronos-3-base_dynamic.onnx",
                precision="fp32",
                static_shapes=False,
                max_abs=1e-5,
                within_tolerance=True,
                publish=True,
            )
        ],
    )

    # Act
    card = manifest.render_card(Chronos3Model.CARD_TEMPLATE, source_license="apache-2.0", folder=None)

    # Assert
    assert "ships **dynamic fp32** only" in card
    assert "static fp32" not in card  # the deployment-target guidance would point at a file that does not exist
    assert "Static and dynamic variants" not in card
    assert "a dynamic shape variant at fp32 precision" in card


def test_card_names_the_folder_of_a_shared_repo() -> None:
    """A size in a shared repo says which folder it lives in, so its relative file paths make sense."""
    card = _manifest().render_card(Chronos3Model.CARD_TEMPLATE, source_license="apache-2.0", folder="chronos-2")
    assert "Its files live at `chronos-2/` in that repo" in card


def test_index_lists_each_size_under_its_folder(tmp_path: Path) -> None:
    """The family index links every size's folder and names its weights by folder-prefixed path."""
    entries = [
        IndexEntry(
            slug="chronos-3-tiny",
            folder="chronos-3-tiny",
            source_model_id="amazon/chronos-3-tiny",
            filenames=["chronos-3-tiny_static.onnx", "chronos-3-tiny.onnx"],
        ),
    ]
    index = render_index(
        Chronos3Model.INDEX_TEMPLATE,
        repo_id="OpenSTEF/chronos-3-onnx",
        source_license="apache-2.0",
        entries=entries,
    )
    assert "https://huggingface.co/OpenSTEF/chronos-3-onnx/tree/main/chronos-3-tiny" in index
    assert "`chronos-3-tiny/chronos-3-tiny_static.onnx`" in index
    # The usage snippet points at the first listed file, the static graph, with its metadata beside it.
    assert 'filename="chronos-3-tiny/chronos-3-tiny_static.onnx"' in index
    assert 'metadata_filename="chronos-3-tiny/chronos-3-tiny_static.metadata.json"' in index


def test_publish_repo_uploads_into_path_in_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Files go under the given folder of the repo, so sizes can share one repo."""

    class _FakeApi:
        def __init__(self) -> None:
            self.uploads: list[dict[str, object]] = []

        def upload_folder(self, **kwargs: object) -> None:
            """Record the upload arguments for assertion."""
            self.uploads.append(kwargs)

    fake = _FakeApi()
    monkeypatch.setattr(publish, "HfApi", lambda token=None: fake)  # publish_repo passes token= by keyword
    url = publish_repo(
        "OpenSTEF/chronos-3-onnx",
        tmp_path,
        allow_patterns=["chronos-3-tiny.onnx"],
        path_in_repo="chronos-3-tiny",
        create=False,
    )
    assert url == "https://huggingface.co/OpenSTEF/chronos-3-onnx"
    # The folder prefix is applied by the Hub upload, not by renaming files locally.
    assert fake.uploads == [
        {
            "repo_id": "OpenSTEF/chronos-3-onnx",
            "folder_path": str(tmp_path),
            "path_in_repo": "chronos-3-tiny",
            "allow_patterns": ["chronos-3-tiny.onnx"],
        }
    ]


def _write_graph(path: Path, *, external: bool) -> None:
    """Save a one-initializer ONNX graph, with its weights in a sidecar when `external` is set."""
    weights = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), name="w")
    graph = helper.make_graph([], "g", [], [], initializer=[weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    if external:
        onnx.save(
            model,
            str(path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="weights.onnx.data",
            size_threshold=0,
        )
    else:
        onnx.save(model, str(path))


def test_external_data_files_names_the_sidecar_only_when_weights_are_external(tmp_path: Path) -> None:
    """A graph with external weights reports its sidecar; an embedded graph reports none."""
    external_path = tmp_path / "external.onnx"
    embedded_path = tmp_path / "embedded.onnx"
    _write_graph(external_path, external=True)
    _write_graph(embedded_path, external=False)

    # Upload needs the sidecar; an embedded graph must not pull in an unrelated file.
    assert publish.external_data_files(external_path) == ["weights.onnx.data"]
    assert publish.external_data_files(embedded_path) == []


def test_selection_splits_held_back_failing_and_uploadable() -> None:
    """The fixture's passing/failing/build-only mix sorts into the right buckets."""
    manifest = _manifest()
    assert [record.filename for record in manifest.held_back] == ["chronos-2_fp16.onnx"]
    assert manifest.failing == []  # the only failing variant is build-only, so not publishable
    assert {record.filename for record in manifest.selected_for_upload(force=False)} == {
        "chronos-2_static.onnx",
        "chronos-2.onnx",
    }
