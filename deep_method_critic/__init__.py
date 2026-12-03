"""deep-method-critic — CPR Phase II, Frame A (Test-Time Deliberation), tool 1.

A reasoning model's step-by-step written critique of a study design is the
product. A deterministic methodological linter runs always (--no-llm); the
model layer is additive; verification-chain mode anchors each critique step
to the linter's findings.
"""

from __future__ import annotations

__version__ = "0.2.0"

from .engine import critique, verify_deliberation
from .llm import deliberate
from .models import (
    AI_PARADIGM,
    AI_PARADIGM_RATIONALE,
    EXPORT_SCHEMA,
    CritiqueItem,
    CritiqueReport,
    DeliberationStep,
    Severity,
    StudyDesign,
)

__all__ = [
    "__version__",
    "AI_PARADIGM",
    "AI_PARADIGM_RATIONALE",
    "EXPORT_SCHEMA",
    "Severity",
    "StudyDesign",
    "CritiqueItem",
    "DeliberationStep",
    "CritiqueReport",
    "critique",
    "verify_deliberation",
    "deliberate",
]
