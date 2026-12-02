"""Click CLI for deep-method-critic (`dmc`)."""

from __future__ import annotations

import json
import sys

import click

from . import __version__
from .engine import critique as run_critique
from .engine import verify_deliberation
from .io import load_design, render_report
from .llm import DEFAULT_EFFORT, DEFAULT_MODEL, EFFORTS, backend_available, deliberate
from .models import AI_PARADIGM, AI_PARADIGM_RATIONALE, CritiqueReport


def _build_report(path, no_llm, verify, model, effort=None, timeout=None):
    design = load_design(path)
    items = run_critique(design)
    report = CritiqueReport(design=design, items=items, verify_mode=verify and not no_llm)
    if no_llm:
        return report
    res = deliberate(design, items, model=model, effort=effort, timeout=timeout)
    steps = verify_deliberation(res.steps, items) if verify else res.steps
    report.deliberation = steps
    report.llm_used = bool(steps)
    report.model, report.effort, report.usage, report.model_note = res.model, res.effort, res.usage, res.note
    if res.note:
        click.echo(f"Note: {res.note}", err=True)
    return report


_llm_opts = [
    click.option("--no-llm", is_flag=True, help="Rule-based core only; no model layer."),
    click.option("--verify", is_flag=True, help="Verification-chain mode: engine grades each critique step against the findings."),
    click.option("--model", default=None,
                 help=f"litellm model id. Precedence: --model, CPR_LLM_MODEL, {DEFAULT_MODEL}."),
    click.option("--effort", type=click.Choice(EFFORTS), default=None,
                 help=f"Reasoning effort, sent only to reasoning-capable models. "
                      f"Precedence: --effort, CPR_LLM_EFFORT, {DEFAULT_EFFORT}."),
    click.option("--timeout", type=click.FloatRange(min=0, min_open=True), default=None,
                 help="Seconds of wall-clock time per model call (or set CPR_LLM_TIMEOUT; default 300)."),
]


def _add_opts(fn):
    for opt in reversed(_llm_opts):
        fn = opt(fn)
    return fn


@click.group()
@click.version_option(__version__, prog_name="dmc")
def cli():
    """deep-method-critic — test-time deliberation over a study design.

    The model's written critique is the product: the tool surfaces it for a
    researcher to weigh, it does not issue verdicts.
    """


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@_add_opts
@click.option("--format", "fmt", type=click.Choice(["text", "json"]), default="text")
def critique(path, no_llm, verify, model, effort, timeout, fmt):
    """Critique a study DESIGN file (json/yaml)."""
    report = _build_report(path, no_llm, verify, model, effort, timeout)
    if fmt == "json":
        click.echo(json.dumps(report.to_export(), indent=2))
    else:
        click.echo(render_report(report))


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@_add_opts
def deliberate_cmd(path, no_llm, verify, model, effort, timeout):
    """Show the model's critique, foregrounded (model layer)."""
    if no_llm:
        click.echo("--no-llm: the model critique requires a model backend.", err=True)
        click.echo("Showing deterministic findings only.\n", err=True)
    elif not backend_available():
        click.echo("No model backend available (litellm not installed / no key).", err=True)
        click.echo("Showing deterministic findings only.\n", err=True)
    report = _build_report(path, no_llm, verify, model, effort, timeout)
    click.echo(render_report(report))


# register with the natural name `deliberate`
cli.add_command(deliberate_cmd, name="deliberate")


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@_add_opts
def report(path, no_llm, verify, model, effort, timeout):
    """Full human-readable critique report."""
    rep = _build_report(path, no_llm, verify, model, effort, timeout)
    click.echo(render_report(rep))


@cli.command()
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@_add_opts
@click.option("-o", "--out", type=click.Path(dir_okay=False), default=None, help="Write JSON to this path.")
def export(path, no_llm, verify, model, effort, timeout, out):
    """Export the critique as versioned JSON (cpr.dmc.export/1)."""
    rep = _build_report(path, no_llm, verify, model, effort, timeout)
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
