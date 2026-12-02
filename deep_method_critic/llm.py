"""Model layer for deep-method-critic.

This produces the model's written critique: a sequence of steps, each arguing
one concern about the design. Each step is a justification the model writes as
part of its answer, not a record of its internal reasoning. It is strictly additive. If no
backend is configured or a call fails, this module returns no steps and a note that
names the failure, and the rule-based report stands unchanged. It never reads or
mutates any value the engine computed.

Every model call has a hard wall-clock limit (default 300 s, --timeout or
CPR_LLM_TIMEOUT); on timeout the rule-based report stands and the note says so.

The engine, not this module, verifies the steps (see engine.verify_deliberation).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from .models import CritiqueItem, DeliberationStep, StudyDesign

DEFAULT_MODEL = "anthropic/claude-opus-5-5"  # reasoning is the product: default to the strongest reasoner
MODEL_ENV = "CPR_LLM_MODEL"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "medium"
EFFORT_ENV = "CPR_LLM_EFFORT"
DEFAULT_TIMEOUT = 300.0  # seconds of wall-clock time per model call
TIMEOUT_ENV = "CPR_LLM_TIMEOUT"

_SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,})")


def resolve_model(model: Optional[str] = None) -> str:
    """Any litellm-routable id. Precedence: --model, then CPR_LLM_MODEL, then the default."""
    return model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL


def resolve_effort(effort: Optional[str] = None) -> str:
    """Reasoning effort. Precedence: --effort, then CPR_LLM_EFFORT, then medium."""
    if effort:
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}; got {effort!r}")
        return effort
    env = os.environ.get(EFFORT_ENV)
    if env:
        if env not in EFFORTS:
            raise ValueError(f"{EFFORT_ENV} must be one of {', '.join(EFFORTS)}; got {env!r}")
        return env
    return DEFAULT_EFFORT


def resolve_timeout(timeout: Optional[float] = None) -> float:
    """Wall-clock seconds per model call. Precedence: --timeout, then CPR_LLM_TIMEOUT, then 300."""
    raw: Any = timeout if timeout is not None else os.environ.get(TIMEOUT_ENV)
    if raw is None or raw == "":
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"timeout must be a number of seconds; got {raw!r} (from {TIMEOUT_ENV} or --timeout)")
    if value <= 0:
        raise ValueError(f"timeout must be more than 0 seconds; got {raw!r} (from {TIMEOUT_ENV} or --timeout)")
    return value


class CallTimeout(TimeoutError):
    """The model call did not finish within the wall-clock limit."""


def _with_deadline(fn, seconds: float):
    """Run fn() and wait at most `seconds` of wall-clock time for it.

    litellm's own `timeout` bounds each network read, so a connection that stalls while
    still open can run far past it. This is a real limit: fn runs in a daemon thread and is
    abandoned when time is up. It works off the main thread too (Streamlit), so no signals.
    """
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # handed to the caller below
            box["error"] = exc

    worker = threading.Thread(target=run, name="cpr-model-call", daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise CallTimeout(f"no reply within {seconds:g} s (the time limit; raise it with --timeout "
                          f"or {TIMEOUT_ENV})")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _reasoning_kwargs(model: str, effort: str) -> dict[str, Any]:
    """Send the effort only to reasoning-capable models; litellm maps it per provider."""
    try:
        import litellm

        with _silence():  # litellm prints a provider banner for ids it does not know

            ok = bool(litellm.supports_reasoning(model=model))
    except Exception:
        ok = False
    return {"reasoning_effort": effort} if ok else {}


def _clean(text: Any, limit: int = 1000) -> str:
    """One line, no key-like strings, at most `limit` characters."""
    one = " ".join(str(text).split())
    return _SECRET.sub("[redacted]", one)[:limit]


def _usage(resp: Any) -> dict[str, int]:
    u = _get(resp, "usage") or {}
    details = _get(u, "completion_tokens_details") or {}
    return {
        "input_tokens": int(_get(u, "prompt_tokens") or 0),
        "output_tokens": int(_get(u, "completion_tokens") or 0),
        "reasoning_tokens": int(_get(details, "reasoning_tokens") or 0),
    }


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


@dataclass
class ModelResult:
    """What the model layer returns: steps (possibly none) and how the call went."""

    steps: list[DeliberationStep] = field(default_factory=list)
    model: Optional[str] = None
    effort: Optional[str] = None  # the effort actually sent, or None when not sent
    usage: Optional[dict[str, int]] = None
    note: Optional[str] = None  # set whenever no usable critique came back

_SYSTEM = (
    "You are a rigorous research-methodology critic. You critique a study "
    "DESIGN, not results. You are shown the design and a set of deterministic "
    "findings already produced by a linter (each with a rule id). Write a "
    "critique of the most consequential methodological risks, in priority "
    "order. Each step is one distinct concern with a short written reason the "
    "researcher can check against the design. Where a step "
    "corresponds to one of the linter's findings, cite its rule id in "
    "anchored_to; where you raise a concern the linter did not, set anchored_to "
    "to null. Do not invent rule ids. You inform a human researcher who remains "
    "the decision-maker; write a critique for them to weigh, never a verdict.\n\n"
    "Return ONLY a JSON array, no prose, no markdown fences. Each element: "
    '{"reason": str, "concern": str, "anchored_to": str|null}. '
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
    lines.append("Write the critique now as a JSON array.")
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
                thought=str(el.get("reason") or el.get("thought") or "").strip(),
                concern=str(el.get("concern", "")).strip(),
                anchored_to=anchor,
            )
        )
    return steps


def deliberate(
    design: StudyDesign,
    items: list[CritiqueItem],
    model: Optional[str] = None,
    effort: Optional[str] = None,
    timeout: Optional[float] = None,
) -> ModelResult:
    """Return the model's critique steps and how the call went.

    The deterministic report always stands. When the call fails, or the reply is
    unusable or empty, the result has no steps and a note that names the reason;
    callers show it. Errors are never swallowed silently. Each call is cut after
    `timeout` seconds of wall-clock time (see resolve_timeout); a timeout is a
    model error like any other."""
    model = resolve_model(model)
    effort = resolve_effort(effort)
    timeout = resolve_timeout(timeout)
    try:
        import litellm  # noqa: F401
    except Exception as exc:
        return ModelResult(model=model, note=f"model call failed ({model}): litellm is not importable: {_clean(exc)}")

    prompt = _build_prompt(design, items)
    extra = _reasoning_kwargs(model, effort)
    sent = extra.get("reasoning_effort")
    try:
        with _silence():
            import litellm

            resp = _with_deadline(lambda: litellm.completion(
                model=model,
                messages=[
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                timeout=timeout,
                **extra,
            ), timeout)
    except Exception as exc:
        return ModelResult(model=model, effort=sent,
                           note=f"model call failed ({model}): {type(exc).__name__}: {_clean(exc)}")

    usage = {"calls": 1, **_usage(resp)}
    try:
        msg = resp["choices"][0]["message"]
    except Exception as exc:
        return ModelResult(model=model, effort=sent, usage=usage,
                           note=f"model reply unusable ({model}): {type(exc).__name__}: {_clean(exc)}")
    content = _get(msg, "content")
    if not content:
        refusal = _get(msg, "refusal")
        return ModelResult(model=model, effort=sent, usage=usage,
                           note=f"model returned no content ({model}): {_clean(refusal or 'empty reply')}")
    steps = _parse_steps(content)
    if not steps:
        return ModelResult(model=model, effort=sent, usage=usage,
                           note=f"model reply unusable ({model}): no JSON array of critique steps in the reply")
    return ModelResult(steps=steps, model=model, effort=sent, usage=usage)


def backend_available() -> bool:
    try:
        import litellm  # noqa: F401
    except Exception:
        return False
    return True
