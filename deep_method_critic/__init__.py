"""deep-method-critic — CPR Phase II, Frame A (Test-Time Deliberation), tool 1.

Reasoning compute critiquing a study design; the deliberation trace is the
product. A deterministic methodological linter runs always (--no-llm); the
reasoning layer is additive; verification-chain mode anchors each reasoning
step to the linter's findings.
"""

from __future__ import annotations

__version__ = "0.1.0"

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
