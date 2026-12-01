"""Model layer for deep-method-critic.

This produces the model's written critique: a sequence of steps, each arguing
one concern about the design. Each step is a justification the model writes as
part of its answer, not a record of its internal reasoning. It is strictly additive. If no
backend is configured or a call fails, this module returns an empty list and
the rule-based report stands unchanged. It never reads or mutates any value the
engine computed.

The engine, not this module, verifies the steps (see engine.verify_deliberation).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
from typing import Optional

from .models import CritiqueItem, DeliberationStep, StudyDesign

DEFAULT_MODEL = os.environ.get("CPR_LLM_MODEL", "gpt-4o-mini")

# A reasoning-capable model is recommended (the written critique is the
# product); any litellm-routable model works. Override with --model or
# CPR_LLM_MODEL.

_SYSTEM = (
    "You are a rigorous research-methodology critic. You critique a study "
    "DESIGN, not results. You are shown the design and a set of deterministic "
    "findings already produced by a linter (each with a rule id). Deliberate "
    "step by step: reason through the most consequential methodological risks, "
    "in priority order. Each step is one distinct concern. Where a step "
    "corresponds to one of the linter's findings, cite its rule id in "
    "anchored_to; where you raise a concern the linter did not, set anchored_to "
    "to null. Do not invent rule ids. You inform a human researcher who remains "
    "the decision-maker; write a critique for them to weigh, never a verdict.\n\n"
    "Return ONLY a JSON array, no prose, no markdown fences. Each element: "
    '{"thought": str, "concern": str, "anchored_to": str|null}. '
    "Order steps from most to least consequential. Aim for 4-8 steps."
)


@contextlib.contextmanager
def _silence():
    """litellm prints provider banners / errors to stdout+stderr that corrupt
    clean JSON. Swallow them around the call (learned on V1)."""
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        yield


def _build_prompt(design: StudyDesign, items: list[CritiqueItem]) -> str:
    lines = ["STUDY DESIGN", json.dumps(design.to_dict(), indent=2), "", "LINTER FINDINGS"]
    if items:
        for it in items:
            lines.append(f"- [{it.rule_id}] ({it.severity.value}) {it.title}: {it.detail}")
    else:
        lines.append("- (none)")
    lines.append("")
    lines.append("Produce your step-by-step critique now as a JSON array.")
    return "\n".join(lines)


def _parse_steps(raw: str) -> list[DeliberationStep]:
    """Parse the model's JSON array defensively. Returns [] on any failure so
    the report degrades gracefully."""
    if not raw:
        return []
    text = raw.strip()
    # strip accidental markdown fences
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    # find the outermost array if the model added stray text
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    steps: list[DeliberationStep] = []
    for i, el in enumerate(data, start=1):
        if not isinstance(el, dict):
            continue
        anchor = el.get("anchored_to")
        if anchor is not None:
            anchor = str(anchor).strip().upper() or None
            if anchor and not re.fullmatch(r"R\d+", anchor):
                anchor = None
        steps.append(
            DeliberationStep(
                index=i,
                thought=str(el.get("thought", "")).strip(),
                concern=str(el.get("concern", "")).strip(),
                anchored_to=anchor,
            )
        )
    return steps


def deliberate(
    design: StudyDesign,
    items: list[CritiqueItem],
    model: Optional[str] = None,
) -> list[DeliberationStep]:
    """Return the model's critique steps, or [] if no backend / on any error.

    Graceful degradation is the contract: callers treat [] as "model layer
    unavailable" and keep the deterministic report intact."""
    try:
        import litellm  # noqa: F401
    except Exception:
        return []

    model = model or DEFAULT_MODEL
    prompt = _build_prompt(design, items)
    try:
        with _silence():
            import litellm

            resp = litellm.completion(
                model=model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
        content = resp["choices"][0]["message"]["content"]
    except Exception:
        return []

    return _parse_steps(content or "")


def backend_available() -> bool:
    try:
        import litellm  # noqa: F401
    except Exception:
        return False
    return True
