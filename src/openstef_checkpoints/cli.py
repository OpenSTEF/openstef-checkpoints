# SPDX-FileCopyrightText: 2026 Contributors to the OpenSTEF project <openstef@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

"""The `openstef-checkpoints` command line: list, export, publish.

`list` and `publish` are light; `export` imports the Chronos exporter only when it
runs, so the CLI and its `--help` work without the torch stack installed.

Commands read their dependencies (settings, the model registry) from a `CliContext`
on the Typer context, built in the callback. Tests inject their own with
`CliRunner().invoke(app, ..., obj=CliContext(...))`.
"""

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.table import Table

from openstef_checkpoints.models.chronos2.config import Chronos2Model, Variant
from openstef_checkpoints.models.chronos3.config import Chronos3Model
from openstef_checkpoints.models.registry import MODELS
from openstef_checkpoints.publish import (
    CARD_NAME,
    ExportProvenance,
    ExportWindow,
    IndexEntry,
    Manifest,
    VariantRecord,
    external_data_files,
    files_on_hub,
    publish_repo,
    render_index,
)
from openstef_checkpoints.settings import Settings

if TYPE_CHECKING:
    from openstef_checkpoints.models.chronos2.export import Chronos2Exporter

app = typer.Typer(help="Export, verify, and publish foundation-model ONNX checkpoints.", no_args_is_help=True)
console = Console()


class CliContext(BaseModel):
    """The dependencies a command needs: publishing settings and the model registry."""

    model_config = ConfigDict(frozen=True)

    settings: Settings = Field(description="Publishing settings.")
    models: dict[str, Chronos2Model] = Field(description="Exportable models, keyed by slug.")

    def model(self, slug: str) -> Chronos2Model:
        """Resolve a model by slug, or exit listing the known slugs.

        Returns:
            The matching model.

        Raises:
            Exit: If the slug is not a known model.
        """
        if slug not in self.models:
            console.print(f"[red]Unknown model {slug!r}[/]. Known: {', '.join(self.models)}")
            raise typer.Exit(code=1)
        return self.models[slug]


@app.callback()
def main(ctx: typer.Context) -> None:
    """Configure logging and provide the command dependencies."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if ctx.obj is None:
        ctx.obj = CliContext(settings=Settings(), models=MODELS)


def _select_variants(model: Chronos2Model, names: list[str] | None) -> list[Variant]:
    """Resolve variant names (e.g. `fp32-static`) to the model's matrix, or all if none given.

    Returns:
        The selected variants.

    Raises:
        Exit: If any name is not in the model's matrix.
    """
    by_name = {variant.name: variant for variant in model.DEFAULT_VARIANTS}
    if not names:
        return list(model.DEFAULT_VARIANTS)
    unknown = [name for name in names if name not in by_name]
    if unknown:
        console.print(f"[red]Unknown variant(s)[/]: {', '.join(unknown)}. Known: {', '.join(by_name)}")
        raise typer.Exit(code=1)
    return [by_name[name] for name in names]


def _build_exporter(config: Chronos2Model, out_dir: Path, *, atol: float, rtol: float) -> "Chronos2Exporter":
    """Pick the exporter for a model family. Imports are lazy so the CLI stays importable without torch.

    Returns:
        The exporter for the model's family.
    """
    if isinstance(config, Chronos3Model):
        from openstef_checkpoints.models.chronos3 import export as chronos3_export  # noqa: PLC0415

        return chronos3_export.Chronos3Exporter(model=config, out_dir=out_dir, atol=atol, rtol=rtol)
    from openstef_checkpoints.models.chronos2 import export as chronos2_export  # noqa: PLC0415

    return chronos2_export.Chronos2Exporter(model=config, out_dir=out_dir, atol=atol, rtol=rtol)


@app.command("list")
def list_variants(ctx: typer.Context) -> None:
    """List the published models and their variant matrix."""
    cli: CliContext = ctx.obj
    table = Table(title="Published checkpoints")
    for column in ("Model", "Repo", "Variant file", "Precision", "Static"):
        table.add_column(column)
    for model in cli.models.values():
        for variant in model.DEFAULT_VARIANTS:
            table.add_row(
                model.slug,
                cli.settings.repo_id(model.repo_name()),
                model.weights_name(variant),
                variant.precision,
                "yes" if variant.static else "no",
            )
    console.print(table)


@app.command()
def export(
    ctx: typer.Context,
    model: Annotated[str, typer.Argument(help="Model slug, e.g. 'chronos-2'.")],
    out: Annotated[Path, typer.Option(help="Base output directory; each model writes to <out>/<slug>.")] = Path(
        "checkpoints"
    ),
    variant: Annotated[
        list[str] | None, typer.Option(help="Variant(s) to build, e.g. fp32-static. Default: all.")
    ] = None,
    atol: Annotated[float, typer.Option(help="Absolute deviation tolerance.")] = 5e-2,
    rtol: Annotated[float, typer.Option(help="Relative deviation tolerance.")] = 1e-3,
) -> None:
    """Export the selected variants and verify each against the torch reference."""
    cli: CliContext = ctx.obj
    config = cli.model(model)
    # Per-model subdirectory so exporting several models never clashes on filenames.
    model_dir = out / config.slug
    model_dir.mkdir(parents=True, exist_ok=True)
    exporter = _build_exporter(config, model_dir, atol=atol, rtol=rtol)
    results = exporter.run(variants=_select_variants(config, variant))

    records = [result.to_record() for result in results]
    provenance = ExportProvenance.capture(
        source_model_id=config.source_model_id,
        exporter_revision=os.environ.get("GITHUB_SHA", "unknown"),
    )
    # The window is model-level, so read it off any variant; the static batch comes from a
    # published static variant (one target plus its frozen covariates), or None if none is shipped.
    metadata = results[0].checkpoint.metadata
    static = next((r.checkpoint.metadata for r in results if r.variant.publish and r.variant.static), None)
    dynamic = next((r.checkpoint.metadata for r in results if not r.variant.static), None)
    window = ExportWindow(
        context_length=metadata.context_length,
        horizon_length=metadata.horizon_length,
        max_horizon_length=dynamic.max_horizon_length if dynamic else None,
        resolution_minutes=metadata.resolution_minutes,
        static_batch=static.max_covariates + 1 if static and static.max_covariates else None,
    )
    repo_id = cli.settings.repo_id(config.repo_name())
    Manifest(slug=config.slug, repo_id=repo_id, provenance=provenance, window=window, variants=records).write(model_dir)
    _print_results(records)


@app.command()
# Keyword-only (the `*`) keeps typer's boolean flags off the positional list (FBT/PLR0917).
# Only the raw argument count trips PLR0913, expected for a CLI command whose options are its
# parameters; a targeted ignore here, not a file-wide carve-out.
def publish(  # noqa: PLR0913
    ctx: typer.Context,
    *,
    model: Annotated[str, typer.Argument(help="Model slug, e.g. 'chronos-2'.")],
    out: Annotated[Path, typer.Option(help="Base directory holding the exports; reads from <out>/<slug>.")] = Path(
        "checkpoints"
    ),
    repo_id: Annotated[
        str | None, typer.Option(help="Override the target repo (e.g. your personal repo for testing).")
    ] = None,
    private: Annotated[bool, typer.Option(help="Create the repo private.")] = True,
    create_repo: Annotated[
        bool,
        typer.Option(
            help="Create the repo if missing (token auth). Use --no-create-repo for OIDC "
            "trusted publishing, where the repo must already exist.",
        ),
    ] = True,
    force: Annotated[bool, typer.Option(help="Publish even if some variants failed the deviation check.")] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            help="Run every check and render the card, but stop before uploading. Prints exactly what would be "
            "published so a manual run can be validated without touching HuggingFace.",
        ),
    ] = False,
) -> None:
    """Render the model card and upload the exported variants to HuggingFace.

    With ``--dry-run`` the deviation gate, card rendering, and file selection all run and the
    intended uploads are printed, but nothing is sent to the Hub and no OIDC exchange happens.

    Raises:
        Exit: If some variants failed the deviation check and `--force` was not given.
    """
    cli: CliContext = ctx.obj
    config = cli.model(model)
    model_dir = out / config.slug
    manifest = Manifest.read(model_dir)

    if manifest.held_back:
        held = ", ".join(record.filename for record in manifest.held_back)
        console.print(f"[yellow]Holding back build-only variant(s)[/]: {held}")
    if manifest.failing and not force:
        failing = ", ".join(record.filename for record in manifest.failing)
        console.print(f"[red]Refusing to publish: {len(manifest.failing)} variant(s) failed the check[/]: {failing}")
        console.print("Re-run with --force to publish anyway.")
        raise typer.Exit(code=1)
    selected = manifest.selected_for_upload(force=force)
    if not selected:
        console.print("[red]Nothing to publish.[/]")
        raise typer.Exit(code=1)

    folder = config.folder()
    card = manifest.render_card(config.CARD_TEMPLATE, source_license=config.source_license, folder=folder)
    (model_dir / CARD_NAME).write_text(card, encoding="utf-8")
    allow_patterns = [name for record in selected for name in (record.filename, record.metadata_filename)] + [CARD_NAME]
    # Graphs over 2 GB keep their weights in sidecar files; each one must be uploaded beside its `.onnx`.
    allow_patterns += [name for record in selected for name in external_data_files(model_dir / record.filename)]
    target = repo_id or manifest.repo_id
    if dry_run:
        console.print(f"[cyan]\\[dry-run][/] would publish {len(selected)} variant(s) to [bold]{target}[/]:")
        for name in allow_patterns:
            console.print(f"  - {folder + '/' if folder else ''}{name}")
        console.print("[cyan]\\[dry-run][/] all checks passed; no upload performed.")
        return
    # Scope the OIDC trusted-publishing exchange to the repo we upload to (a no-op when an
    # HF token is present, e.g. local `hf auth`). The resource is always the target repo,
    # so derive it here and keep the manifest the single source of truth, overridable via env.
    os.environ.setdefault("HF_OIDC_RESOURCE", target)
    console.print(f"Publishing {len(selected)} variant(s) to [bold]{target}[/] (private={private}) ...")
    url = publish_repo(
        target,
        model_dir,
        allow_patterns=allow_patterns,
        path_in_repo=folder,
        private=private,
        create=create_repo,
    )
    console.print(f"[green]Published[/] {url}")


@app.command("publish-index")
def publish_index(
    ctx: typer.Context,
    *,
    models: Annotated[
        list[str] | None,
        typer.Option("--model", help="Size to list, e.g. 'chronos-3-tiny'. Repeat per size."),
    ] = None,
    only_published: Annotated[
        bool,
        typer.Option(
            help="List only sizes whose weights are already in the repo; drop the rest. Lets the index "
            "follow what is on the Hub after a partial export run.",
        ),
    ] = False,
    out: Annotated[Path, typer.Option(help="Base directory; the index is written to <out>/<repo_name>/.")] = Path(
        "checkpoints"
    ),
    private: Annotated[bool, typer.Option(help="Create the repo private.")] = True,
    create_repo: Annotated[
        bool,
        typer.Option(help="Create the repo if missing. Use --no-create-repo for OIDC trusted publishing."),
    ] = True,
    dry_run: Annotated[bool, typer.Option(help="Render the index and stop before uploading.")] = False,
) -> None:
    """Render and upload the family README for a repo that holds several sizes.

    Only the README is uploaded, to the repo root. Each size's own files are published by `publish`.

    Raises:
        Exit: If no models are given, a model is unknown or not Chronos-3, the models do not share one repo,
            or `only_published` leaves no size to list.
    """
    cli: CliContext = ctx.obj
    if not models:
        console.print("[red]Pass at least one --model[/] to list in the index.")
        raise typer.Exit(code=1)
    configs = [cli.model(slug) for slug in models]
    if not all(isinstance(config, Chronos3Model) for config in configs):
        console.print("[red]publish-index only lists Chronos-3 sizes.[/]")
        raise typer.Exit(code=1)
    repo_names = {config.repo_name() for config in configs}
    if len(repo_names) != 1:
        console.print(f"[red]Models span several repos[/]: {', '.join(sorted(repo_names))}")
        raise typer.Exit(code=1)
    repo_name = repo_names.pop()
    target = cli.settings.repo_id(repo_name)
    # Set before the --only-published reads: a private repo answers 401 without the OIDC token.
    os.environ.setdefault("HF_OIDC_RESOURCE", target)

    entries = [
        IndexEntry(
            slug=config.slug,
            folder=config.folder() or config.slug,
            source_model_id=config.source_model_id,
            filenames=[config.weights_name(variant) for variant in config.DEFAULT_VARIANTS if variant.publish],
        )
        for config in configs
    ]
    if only_published:
        on_hub = {
            entry.slug: files_on_hub(target, [f"{entry.folder}/{name}" for name in entry.filenames])
            for entry in entries
        }
        listed = [entry for entry in entries if on_hub[entry.slug]]
        skipped = [slug for slug, present in on_hub.items() if not present]
        if skipped:
            console.print(f"[yellow]Missing or no access, left out of the index[/]: {', '.join(skipped)}")
        if not listed:
            console.print(f"[red]No listed size is in {target}; nothing to index. Check your HF login.[/]")
            raise typer.Exit(code=1)
        entries = listed
    index_dir = out / repo_name
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / CARD_NAME).write_text(
        render_index(
            Chronos3Model.INDEX_TEMPLATE,
            repo_id=target,
            source_license=configs[0].source_license,
            entries=entries,
        ),
        encoding="utf-8",
    )
    if dry_run:
        console.print(f"[cyan]\\[dry-run][/] would publish the index README to [bold]{target}[/] (root). No upload.")
        return
    console.print(f"Publishing the index README to [bold]{target}[/] ...")
    url = publish_repo(target, index_dir, allow_patterns=[CARD_NAME], private=private, create=create_repo)
    console.print(f"[green]Published[/] {url}")


def _print_results(records: list[VariantRecord]) -> None:
    """Print the export results, flagging variants that failed the deviation check."""
    table = Table(title="Export results")
    for column in ("Variant file", "Precision", "Static", "Max abs dev", "Check"):
        table.add_column(column)
    for record in records:
        table.add_row(
            record.filename,
            record.precision,
            "yes" if record.static_shapes else "no",
            f"{record.max_abs:.4g}",
            "[green]pass[/]" if record.within_tolerance else "[red]FAIL[/]",
        )
    console.print(table)
