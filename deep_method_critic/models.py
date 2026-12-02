"""Data models for deep-method-critic.

The tool critiques a study *design*. The rule-based core produces
`CritiqueItem`s (a deterministic methodological linter); the model
layer produces `DeliberationStep`s (a written critique) that the engine then verifies
against the deterministic findings. Nothing here holds synthetic data,
so there is no Synthetic Provenance Hash (see README).
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

__all__ = [
    "AI_PARADIGM",
    "AI_PARADIGM_RATIONALE",
    "EXPORT_SCHEMA",
    "Severity",
    "StudyDesign",
    "CritiqueItem",
    "DeliberationStep",
    "CritiqueReport",
]

# --- Paradigm annotation (surfaced by the `paradigm` CLI command) ----------

AI_PARADIGM = "LLM (reasoning / test-time deliberation)"

AI_PARADIGM_RATIONALE = (
    "Critiquing a study design is open-ended work, not a lookup: weighing "
    "competing methodological concerns, following their consequences, and "
    "arguing why a design might mislead. A reasoning model spending deliberate "
    "test-time compute is the right fit, and its written critique, step by step, "
    "not a verdict, is the product the researcher reviews. The critique is the "
    "model's justification, written as part of its answer, not a record of how "
    "it reached it. This keeps the human as the epistemic ground: the tool "
    "surfaces a critique for a person to weigh rather than deciding a design is "
    "sound. A deterministic linter runs first and always (--no-llm), and in "
    "verification-chain mode the engine checks each step against those "
    "deterministic findings, so the critique stays anchored to known facts "
    "instead of drifting into confident invention."
)

# Versioned export contract. Bump the trailing integer on breaking changes.
EXPORT_SCHEMA = "cpr.dmc.export/1"


# --- Severity --------------------------------------------------------------


class Severity(str, Enum):
    INFO = "info"
    MINOR = "minor"
    MAJOR = "major"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"info": 0, "minor": 1, "major": 2, "critical": 3}[self.value]

    @property
    def chip(self) -> str:
        return {
            "info": "INFO",
            "minor": "MINOR",
            "major": "MAJOR",
            "critical": "CRITICAL",
        }[self.value]


# --- Study design (the input) ---------------------------------------------


@dataclass
class StudyDesign:
    """A study design description. All text fields are free-form; the linter
    reads them heuristically. Only `title` is required in practice."""

    title: str = "Untitled study"
    research_questions: list[str] = field(default_factory=list)
    method: str = ""
    sample_size: Optional[int] = None
    sampling_strategy: str = ""
    recruitment: str = ""
    data_collection: str = ""
    analysis_approach: str = ""
    claims: list[str] = field(default_factory=list)
    instruments: list[str] = field(default_factory=list)
    notes: str = ""

    # --- serialization ---

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StudyDesign":
        if not isinstance(d, dict):
            raise TypeError("study design must be a mapping")

        def _as_list(v: Any) -> list[str]:
            if v is None:
                return []
            if isinstance(v, str):
                return [v] if v.strip() else []
            return [str(x) for x in v]

        size = d.get("sample_size")
        if isinstance(size, str):
            size = int(size) if size.strip().isdigit() else None

        return cls(
            title=str(d.get("title", "Untitled study")),
            research_questions=_as_list(d.get("research_questions")),
            method=str(d.get("method", "") or ""),
            sample_size=size if isinstance(size, int) else None,
            sampling_strategy=str(d.get("sampling_strategy", "") or ""),
            recruitment=str(d.get("recruitment", "") or ""),
            data_collection=str(d.get("data_collection", "") or ""),
            analysis_approach=str(d.get("analysis_approach", "") or ""),
            claims=_as_list(d.get("claims")),
            instruments=_as_list(d.get("instruments")),
            notes=str(d.get("notes", "") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "research_questions": list(self.research_questions),
            "method": self.method,
            "sample_size": self.sample_size,
            "sampling_strategy": self.sampling_strategy,
            "recruitment": self.recruitment,
            "data_collection": self.data_collection,
            "analysis_approach": self.analysis_approach,
            "claims": list(self.claims),
            "instruments": list(self.instruments),
            "notes": self.notes,
        }

    def corpus(self) -> str:
        """All searchable text, lowercased, for the linter heuristics."""
        parts = [
            self.title,
            " ".join(self.research_questions),
            self.method,
            self.sampling_strategy,
            self.recruitment,
            self.data_collection,
            self.analysis_approach,
            " ".join(self.claims),
            " ".join(self.instruments),
            self.notes,
        ]
        return " \n ".join(parts).lower()


# --- Critique items (deterministic output) --------------------------------


@dataclass
class CritiqueItem:
    rule_id: str
    dimension: str
    severity: Severity
    title: str
    detail: str
    evidence: str = ""
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "dimension": self.dimension,
            "severity": self.severity.value,
            "title": self.title,
            "detail": self.detail,
            "evidence": self.evidence,
            "recommendation": self.recommendation,
        }


# --- Model critique steps (model layer, verified by the engine) ----------


@dataclass
class DeliberationStep:
    index: int
    thought: str
    concern: str = ""
    # rule_id the model claims this step relates to (or None)
    anchored_to: Optional[str] = None
    # engine-assigned after verification against the deterministic findings.
    # "verified"  -> anchored to a rule that actually fired
    # "extends"   -> a substantive concern with no matching deterministic rule
    # "unverified"-> claims an anchor that did not fire (treat with caution)
    # "n/a"       -> verification chain not run
    verification: str = "n/a"

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "thought": self.thought,
            "concern": self.concern,
            "anchored_to": self.anchored_to,
            "verification": self.verification,
        }


# --- Report ---------------------------------------------------------------


@dataclass
class CritiqueReport:
    design: StudyDesign
    items: list[CritiqueItem] = field(default_factory=list)
    deliberation: list[DeliberationStep] = field(default_factory=list)
    llm_used: bool = False
    verify_mode: bool = False
    model: Optional[str] = None  # litellm id that produced the critique, if a model was called
    effort: Optional[str] = None  # reasoning effort actually sent, or None when not sent
    usage: Optional[dict[str, int]] = None  # calls, input/output/reasoning token totals
    model_note: Optional[str] = None  # why there is no model critique, when a call was made and failed
    generated_at: str = field(
        default_factory=lambda: _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
    )

    def summary(self) -> dict[str, Any]:
        counts = {s.value: 0 for s in Severity}
        for it in self.items:
            counts[it.severity.value] += 1
        dims = sorted({it.dimension for it in self.items})
        return {
            "total_items": len(self.items),
            "by_severity": counts,
            "dimensions_flagged": dims,
            "deliberation_steps": len(self.deliberation),
            "llm_used": self.llm_used,
            "verify_mode": self.verify_mode,
        }

    def to_export(self) -> dict[str, Any]:
        return {
            "schema": EXPORT_SCHEMA,
            "generated_at": self.generated_at,
            "paradigm": AI_PARADIGM,
            "design": self.design.to_dict(),
            "summary": self.summary(),
            "items": [it.to_dict() for it in self.items],
            "deliberation": [d.to_dict() for d in self.deliberation],
            "model": self.model,
            "effort": self.effort,
            "usage": self.usage,
            "model_note": self.model_note,
        }
