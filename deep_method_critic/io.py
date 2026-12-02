"""Loaders and renderers for deep-method-critic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import CritiqueReport, Severity, StudyDesign


def load_design(path: str | Path) -> StudyDesign:
    """Load a study design from a .json / .yaml / .yml file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    return parse_design(text, suffix=p.suffix.lower())


def parse_design(text: str, suffix: str = ".json") -> StudyDesign:
    data: Any
    if suffix in (".yaml", ".yml"):
        try:
            import yaml
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("PyYAML is required to read YAML designs") from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("study design file must contain a single mapping/object")
    return StudyDesign.from_dict(data)


def _model_line(report: CritiqueReport) -> str:
    if not report.model:
        return "off"
    parts = [report.model, f"effort {report.effort or 'not sent'}"]
    if report.usage:
        u = report.usage
        parts.append(f"{u.get('output_tokens', 0)} output tokens, {u.get('reasoning_tokens', 0)} reasoning")
    return ("on" if report.llm_used else "no critique") + " (" + ", ".join(parts) + ")"


# --- text rendering --------------------------------------------------------

_CHIP = {
    Severity.CRITICAL: "CRIT",
    Severity.MAJOR: "MAJR",
    Severity.MINOR: "MINR",
    Severity.INFO: "INFO",
}


def render_report(report: CritiqueReport, width: int = 78) -> str:
    d = report.design
    s = report.summary()
    out: list[str] = []
    bar = "=" * width
    out.append(bar)
    out.append(f"deep-method-critic  ·  {d.title}")
    out.append(bar)
    bs = s["by_severity"]
    out.append(
        f"{s['total_items']} finding(s)  "
        f"[crit {bs['critical']} · major {bs['major']} · minor {bs['minor']} · info {bs['info']}]"
    )
    out.append("model layer: " + _model_line(report) + (" · verification-chain: on" if report.verify_mode else ""))
    if report.model_note:
        out.append(f"Note: {report.model_note}")
    out.append("")

    if not report.items:
        out.append("No deterministic issues flagged. Review the model's critique below.")
    else:
        out.append("DETERMINISTIC FINDINGS")
        out.append("-" * width)
        for it in report.items:
            out.append(f"[{_CHIP[it.severity]}] {it.rule_id} · {it.dimension}")
            out.append(f"  {it.title}")
            for line in _wrap(it.detail, width - 2):
                out.append(f"  {line}")
            if it.evidence:
                out.append(f"  evidence: {it.evidence}")
            if it.recommendation:
                for line in _wrap("fix: " + it.recommendation, width - 2):
                    out.append(f"  {line}")
            out.append("")

    if report.deliberation:
        out.append("MODEL CRITIQUE  (the product — a written rationale, not the model's internal reasoning)")
        out.append("-" * width)
        for step in report.deliberation:
            tag = ""
            if report.verify_mode:
                tag = f"  <{step.verification}"
                if step.anchored_to:
                    tag += f":{step.anchored_to}"
                tag += ">"
            head = f"{step.index}." + (f" [{step.concern}]" if step.concern else "")
            out.append(head + tag)
            for line in _wrap(step.thought, width - 3):
                out.append(f"   {line}")
            out.append("")

    out.append("-" * width)
    out.append(
        "These are surfaced concerns for the researcher to weigh, not a verdict. "
        "The human is the epistemic ground."
    )
    return "\n".join(out)


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines or [""]
