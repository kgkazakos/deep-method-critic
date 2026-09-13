"""Click CLI for deep-method-critic (`dmc`)."""

from __future__ import annotations

import json
import sys

import click

from . import __version__
from .engine import critique as run_critique
from .engine import verify_deliberation
from .io import load_design, render_report
from .llm import DEFAULT_MODEL, backend_available, deliberate
from .models import AI_PARADIGM, AI_PARADIGM_RATIONALE, CritiqueReport


def _build_report(path, no_llm, verify, model):
    design = load_design(path)
    items = run_critique(design)
    steps = []
    llm_used = False
    if not no_llm:
        steps = deliberate(design, items, model=model)
        llm_used = bool(steps)
        if verify:
            steps = verify_deliberation(steps, items)
    return CritiqueReport(
        design=design,
        items=items,
        deliberation=steps,
        llm_used=llm_used,
        verify_mode=verify and not no_llm,
    )


_llm_opts = [
    click.option("--no-llm", is_flag=True, help="Rule-based core only; no reasoning layer."),
    click.option("--verify", is_flag=True, help="Verification-chain mode: engine grades each reasoning step against the findings."),
    click.option("--model", default=None, help=f"litellm model (default: {DEFAULT_MODEL})."),
]


def _add_opts(fn):
    for opt in reversed(_llm_opts):
        fn = opt(fn)
    return fn


@click.group()
@click.version_option(__version__, prog_name="dmc")
def cli():
    """deep-method-critic — test-time deliberation over a study design.

    The deliberation trace is the product: the tool surfaces reasoning for a
    researcher to weigh, it does not issue verdicts.
    """


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@_add_opts
@click.option("--format", "fmt", type=click.Choice(["text", "json"]), default="text")
def critique(path, no_llm, verify, model, fmt):
    """Critique a study DESIGN file (json/yaml)."""
    report = _build_report(path, no_llm, verify, model)
    if fmt == "json":
        click.echo(json.dumps(report.to_export(), indent=2))
    else:
        click.echo(render_report(report))


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@_add_opts
def deliberate_cmd(path, no_llm, verify, model):
    """Show the deliberation trace, foregrounded (reasoning layer)."""
    if no_llm:
        click.echo("--no-llm: the deliberation trace requires a reasoning backend.", err=True)
        click.echo("Showing deterministic findings only.\n", err=True)
    elif not backend_available():
        click.echo("No reasoning backend available (litellm not installed / no key).", err=True)
        click.echo("Showing deterministic findings only.\n", err=True)
    report = _build_report(path, no_llm, verify, model)
    click.echo(render_report(report))


# register with the natural name `deliberate`
cli.add_command(deliberate_cmd, name="deliberate")


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@_add_opts
def report(path, no_llm, verify, model):
    """Full human-readable critique report."""
    rep = _build_report(path, no_llm, verify, model)
    click.echo(render_report(rep))


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@_add_opts
@click.option("-o", "--out", type=click.Path(dir_okay=False), default=None, help="Write JSON to this path.")
def export(path, no_llm, verify, model, out):
    """Export the critique as versioned JSON (cpr.dmc.export/1)."""
    rep = _build_report(path, no_llm, verify, model)
    payload = json.dumps(rep.to_export(), indent=2)
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(payload)
        click.echo(f"wrote {out}")
    else:
        click.echo(payload)


@cli.command()
def paradigm():
    """Print the AI paradigm and why it fits this research task."""
    click.echo(AI_PARADIGM)
    click.echo("")
    click.echo(AI_PARADIGM_RATIONALE)


def main():  # console-script entry
    cli()


if __name__ == "__main__":
    sys.exit(main())
