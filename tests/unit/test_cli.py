# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for the CLI context and dependency injection."""

import os
from pathlib import Path

import onnx
import pytest
import typer
from onnx import helper
from typer.testing import CliRunner

from openstef_checkpoints import cli as cli_module
from openstef_checkpoints.cli import CliContext, app
from openstef_checkpoints.models.registry import MODELS
from openstef_checkpoints.publish import ExportProvenance, ExportWindow, Manifest, VariantRecord
from openstef_checkpoints.settings import Settings

runner = CliRunner()


def _context(**overrides: object) -> CliContext:
    return CliContext(settings=Settings(), models=MODELS, **overrides)


def _write_manifest(model_dir: Path) -> None:
    """Write a manifest with one publishable fp32 variant, and its ONNX file, into <model_dir>."""
    model_dir.mkdir(parents=True, exist_ok=True)
    # Publish reads the graph to find sidecar files, so the variant needs a real (tiny) ONNX on disk.
    graph = helper.make_graph([], "g", [], [])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(model_dir / "chronos-2.onnx"))
    Manifest(
        slug="chronos-2",
        repo_id="OpenSTEF/chronos-2-onnx",
        provenance=ExportProvenance(
            source_model_id="amazon/chronos-2",
            source_revision="abc",
            exporter_revision="def",
            tooling="onnx=1.17",
            exported_at="2026-06-17T00:00:00+00:00",
        ),
        window=ExportWindow(context_length=5760, horizon_length=672, resolution_minutes=15, static_batch=4),
        variants=[
            VariantRecord(
                filename="chronos-2.onnx",
                precision="fp32",
                static_shapes=False,
                max_abs=2e-5,
                within_tolerance=True,
                publish=True,
            )
        ],
    ).write(model_dir)


def test_model_resolves_a_known_slug() -> None:
    """A known slug resolves to its model config."""
    assert _context().model("chronos-2").source_model_id == "amazon/chronos-2"


def test_model_exits_on_unknown_slug() -> None:
    """An unknown slug exits rather than returning None."""
    with pytest.raises(typer.Exit):
        _context().model("does-not-exist")


def test_select_variants_rejects_int8_for_chronos3() -> None:
    """Chronos-3 publishes fp32 only, so an int8 request exits instead of exporting a variant that drifts."""
    # Arrange
    chronos3 = MODELS["chronos-3-tiny"]

    # Act / Assert
    with pytest.raises(typer.Exit):
        cli_module._select_variants(chronos3, ["int8-dynamic"])


@pytest.mark.parametrize("slug", ["chronos-3-small", "chronos-3-base"])
def test_select_variants_omits_static_for_dynamic_only_sizes(slug: str) -> None:
    """Small and base ship dynamic only, so their default matrix and a static request exclude static."""
    # Arrange
    size = MODELS[slug]

    # Act
    default = [variant.name for variant in cli_module._select_variants(size, None)]

    # Assert
    assert default == ["fp32-dynamic"]  # the static variant is not part of this size's matrix
    with pytest.raises(typer.Exit):
        cli_module._select_variants(size, ["fp32-static"])


def test_select_variants_keeps_static_for_tiny() -> None:
    """Tiny still publishes the static variant, so its default matrix includes it."""
    # Arrange
    tiny = MODELS["chronos-3-tiny"]

    # Act
    default = [variant.name for variant in cli_module._select_variants(tiny, None)]

    # Assert
    assert "fp32-static" in default


def test_commands_use_the_injected_context() -> None:
    """A command resolves models from the injected context, not a module global."""
    empty = CliContext(settings=Settings(), models={})
    result = runner.invoke(app, ["publish", "chronos-2"], obj=empty)
    assert result.exit_code == 1
    assert "Unknown model" in result.output


def test_list_runs_with_an_injected_namespace() -> None:
    """`list` renders using the injected settings without touching the network."""
    ctx = CliContext(settings=Settings(hf_namespace="acme"), models=MODELS)
    result = runner.invoke(app, ["list"], obj=ctx)
    assert result.exit_code == 0
    assert "chronos-2" in result.output


def test_publish_dry_run_validates_without_uploading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--dry-run runs the gate and reports the intended uploads, but never calls publish_repo."""

    def _fail_if_called(*_args: object, **_kwargs: object) -> str:
        msg = "publish_repo must not be called during a dry run"
        raise AssertionError(msg)

    monkeypatch.setattr(cli_module, "publish_repo", _fail_if_called)
    _write_manifest(tmp_path / "chronos-2")

    result = runner.invoke(app, ["publish", "chronos-2", "--out", str(tmp_path), "--dry-run"], obj=_context())

    assert result.exit_code == 0
    assert "dry-run" in result.output
    assert "chronos-2.onnx" in result.output


def test_publish_index_lists_only_sizes_on_the_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--only-published indexes sizes whose weights are in the repo and leaves out the rest."""
    # Arrange
    monkeypatch.setattr(
        cli_module,
        "files_on_hub",
        lambda _repo_id, paths: all(path.startswith("chronos-3-tiny/") for path in paths),
    )
    args = ["publish-index", "--model", "chronos-3-tiny", "--model", "chronos-3-mini", "--only-published"]

    # Act
    result = runner.invoke(app, [*args, "--dry-run", "--out", str(tmp_path)], obj=_context())

    # Assert
    assert result.exit_code == 0
    index = (tmp_path / MODELS["chronos-3-tiny"].repo_name() / "README.md").read_text(encoding="utf-8")
    assert "chronos-3-tiny" in index
    assert "chronos-3-mini" not in index


def test_publish_index_sets_the_oidc_resource_before_checking_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--only-published reads a private repo, so the OIDC resource must be set before files_on_hub runs."""
    # Arrange
    monkeypatch.setenv("HF_OIDC_RESOURCE", "unset")
    monkeypatch.delenv("HF_OIDC_RESOURCE")
    seen: list[str | None] = []

    def _record_resource(_repo_id: str, _paths: list[str]) -> bool:
        seen.append(os.environ.get("HF_OIDC_RESOURCE"))
        return True

    monkeypatch.setattr(cli_module, "files_on_hub", _record_resource)
    context = _context()
    expected = context.settings.repo_id(MODELS["chronos-3-tiny"].repo_name())

    # Act
    result = runner.invoke(
        app,
        ["publish-index", "--model", "chronos-3-tiny", "--only-published", "--dry-run", "--out", str(tmp_path)],
        obj=context,
    )

    # Assert
    assert result.exit_code == 0
    assert seen == [expected]


def test_publish_index_exits_when_no_listed_size_is_on_the_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--only-published exits non-zero rather than writing an empty index, e.g. after a failed login."""
    # Arrange
    monkeypatch.setattr(cli_module, "files_on_hub", lambda _repo_id, _paths: False)

    # Act
    result = runner.invoke(
        app,
        ["publish-index", "--model", "chronos-3-tiny", "--only-published", "--dry-run", "--out", str(tmp_path)],
        obj=_context(),
    )

    # Assert
    assert result.exit_code == 1
    assert "nothing to index" in result.output
