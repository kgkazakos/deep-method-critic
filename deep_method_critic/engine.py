"""Deterministic core for deep-method-critic.

This is a *methodological linter*: a library of encoded study-design pitfalls,
each a pure predicate over a `StudyDesign`. It runs with no model (`--no-llm`)
and is fully reproducible: identical input -> identical, identically-ordered
output. The model layer (llm.py) is additive and never mutates anything
computed here.

`verify_deliberation` is the other half of verification-chain mode: given the
critique steps a model produced, the engine decides, deterministically,
whether each step is anchored to a finding that actually fired. The model does
not get to grade its own critique.
"""

from __future__ import annotations

import re
from typing import Callable, Optional

from .models import CritiqueItem, DeliberationStep, Severity, StudyDesign

# --- Heuristic vocabularies ------------------------------------------------

DEPTH_RQ = (
    "why",
    "how do",
    "how does",
    "how did",
    "experience",
    "meaning",
    "perceiv",
    "motivat",
    "feel",
    "understand",
    "sense-making",
    "lived",
)
PROPORTION_RQ = (
    "how many",
    "how much",
    "what proportion",
    "what percentage",
    "what % ",
    "how often",
    "how frequently",
    "prevalence",
    "what share",
)
QUANT_METHODS = (
    "survey",
    "questionnaire",
    "a/b",
    "ab test",
    "analytics",
    "log data",
    "clickstream",
    "poll",
    "metric",
)
QUAL_METHODS = (
    "interview",
    "usability",
    "diary",
    "ethnograph",
    "focus group",
    "contextual inquiry",
    "think-aloud",
    "think aloud",
    "observation",
    "field",
)
EXPERIMENTAL = ("experiment", "randomi", "rct", "a/b", "ab test", "control group", "controlled")
CAUSAL_TERMS = (
    "causes",
    "cause ",
    "caused",
    "leads to",
    "lead to",
    "results in",
    "drives",
    "driven by",
    "because of",
    "due to",
    "improves",
    "reduces",
    "increases engagement",
    "makes users",
    "the effect of",
    "impact of",
)
GENERALIZATION_TERMS = (
    "most users",
    "users generally",
    "all users",
    "the population",
    "generaliz",
    "representative",
    "% of users",
    "percent of users",
    "the majority",
    "typical user",
    "users prefer",
    "people want",
)
COMPARATIVE_TERMS = (
    "better than",
    "worse than",
    "more than",
    "less than",
    "outperform",
    "compared to",
    "preferred over",
    "faster than",
)
CONVENIENCE_TERMS = ("convenience", "self-select", "self select", "snowball", "whoever", "volunteer")
LEADING_PATTERNS = (
    "don't you",
    "dont you",
    "wouldn't you agree",
    "wouldnt you agree",
    "isn't it",
    "isnt it",
    "how much do you love",
    "how great",
    "how amazing",
    "you probably",
    "obviously",
    "of course you",
)
SATURATION_TERMS = ("saturation", "theoretical sampling", "until no new", "data adequacy")
PILOT_TERMS = ("pilot", "pretest", "pre-test", "dry run", "dry-run")
SELF_REPORT_ONLY = ("survey", "interview", "questionnaire", "self-report", "self report")
BEHAVIORAL_TERMS = (
    "observ",
    "analytics",
    "log",
    "clickstream",
    "task success",
    "behavioral",
    "behaviour",
    "eye-track",
    "eye track",
    "usability",
)

# Generalization is a concern below this participant count.
SMALL_SAMPLE_THRESHOLD = 12


def _has(text: str, needles) -> bool:
    return any(n in text for n in needles)


def _has_word(text: str, needles) -> bool:
    """Whole-word match: "moderated" must not match inside "unmoderated"."""
    return any(re.search(rf"\b{re.escape(n)}\b", text) for n in needles)


def _first_hit(text: str, needles) -> str:
    for n in needles:
        if n in text:
            return n.strip()
    return ""


def _method_text(d: StudyDesign) -> str:
    return f"{d.method} {d.data_collection}".lower()


# --- Rules -----------------------------------------------------------------
# Each rule is a pure function StudyDesign -> Optional[CritiqueItem].

Rule = Callable[[StudyDesign], Optional[CritiqueItem]]
_REGISTRY: list[Rule] = []


def rule(fn: Rule) -> Rule:
    _REGISTRY.append(fn)
    return fn


@rule
def r01_depth_question_breadth_method(d: StudyDesign) -> Optional[CritiqueItem]:
    rq = " ".join(d.research_questions).lower()
    m = _method_text(d)
    if _has(rq, DEPTH_RQ) and _has(m, QUANT_METHODS) and not _has(m, QUAL_METHODS):
        return CritiqueItem(
            "R01",
            "method-question fit",
            Severity.MAJOR,
            "Depth question answered by a breadth method",
            "The research questions ask about experience, meaning or motivation "
            "(a 'why/how' inquiry) but the method is a breadth instrument that "
            "captures what people report, not why. The design cannot reach the "
            "question it poses.",
            evidence=f"depth cue '{_first_hit(rq, DEPTH_RQ)}' vs method '{_first_hit(m, QUANT_METHODS)}'",
            recommendation="Add a qualitative strand (interviews / contextual inquiry) or reframe the question to what a survey can answer.",
        )
    return None


@rule
def r02_prevalence_question_depth_method(d: StudyDesign) -> Optional[CritiqueItem]:
    rq = " ".join(d.research_questions).lower()
    m = _method_text(d)
    small = d.sample_size is not None and d.sample_size < SMALL_SAMPLE_THRESHOLD
    if _has(rq, PROPORTION_RQ) and _has(m, QUAL_METHODS) and not _has(m, QUANT_METHODS) and (small or d.sample_size is None):
        return CritiqueItem(
            "R02",
            "method-question fit",
            Severity.MAJOR,
            "Prevalence question answered by a depth method",
            "The research questions ask how many / how often (a prevalence "
            "inquiry) but the method is a small-n depth method that cannot "
            "estimate proportions in any population.",
            evidence=f"prevalence cue '{_first_hit(rq, PROPORTION_RQ)}' with depth method",
            recommendation="Use a survey / analytics strand sized for estimation, or reframe as a question about mechanisms rather than magnitudes.",
        )
    return None


@rule
def r03_small_sample_generalization(d: StudyDesign) -> Optional[CritiqueItem]:
    claims = " ".join(d.claims).lower()
    if d.sample_size is not None and d.sample_size < SMALL_SAMPLE_THRESHOLD and _has(claims, GENERALIZATION_TERMS):
        sev = Severity.CRITICAL if d.sample_size <= 6 else Severity.MAJOR
        return CritiqueItem(
            "R03",
            "claim strength",
            sev,
            "Population claim from a small sample",
            f"With n={d.sample_size}, claims that reach for 'most users' or the "
            "population outrun the evidence. Small-n work supports existence and "
            "mechanism claims, not proportion or generalization claims.",
            evidence=f"n={d.sample_size} with generalization cue '{_first_hit(claims, GENERALIZATION_TERMS)}'",
            recommendation="Rephrase findings as existence/mechanism ('some users experienced X because Y'), or scale the sample for generalization.",
        )
    return None


@rule
def r04_sample_size_missing(d: StudyDesign) -> Optional[CritiqueItem]:
    if d.sample_size is None:
        return CritiqueItem(
            "R04",
            "sampling",
            Severity.MINOR,
            "Sample size not specified",
            "No sample size is stated, so the reader cannot judge whether the "
            "evidence supports the intended claims.",
            recommendation="State the intended n and the reasoning for it (saturation target for qual, power for quant).",
        )
    return None


@rule
def r05_convenience_population_claim(d: StudyDesign) -> Optional[CritiqueItem]:
    sampling = f"{d.sampling_strategy} {d.recruitment}".lower()
    claims = " ".join(d.claims).lower()
    if _has(sampling, CONVENIENCE_TERMS) and _has(claims, GENERALIZATION_TERMS):
        return CritiqueItem(
            "R05",
            "sampling",
            Severity.MAJOR,
            "Population claim from a non-probability sample",
            "The sample is drawn by convenience / self-selection / snowball, "
            "which is fine for exploration but cannot support claims about a "
            "population or a 'representative' picture.",
            evidence=f"sampling cue '{_first_hit(sampling, CONVENIENCE_TERMS)}' with generalization claim",
            recommendation="Bound the claims to the sample frame, or use a probability sample if population inference is the goal.",
        )
    return None


@rule
def r06_causal_from_nonexperimental(d: StudyDesign) -> Optional[CritiqueItem]:
    claims = " ".join(d.claims).lower()
    m = _method_text(d)
    if _has(claims, CAUSAL_TERMS) and not _has(m, EXPERIMENTAL):
        return CritiqueItem(
            "R06",
            "claim strength",
            Severity.MAJOR,
            "Causal claim from a non-experimental design",
            "The claims use causal language ('causes', 'leads to', 'improves') "
            "but the design has no manipulation or control condition, so it can "
            "show association at most.",
            evidence=f"causal cue '{_first_hit(claims, CAUSAL_TERMS)}' without experimental design",
            recommendation="Downgrade to associational language, or add a comparison/control condition (or a causal-inference design) to license the causal claim.",
        )
    return None


@rule
def r07_comparative_claim_no_comparison(d: StudyDesign) -> Optional[CritiqueItem]:
    claims = " ".join(d.claims).lower()
    m = f"{_method_text(d)} {d.notes}".lower()
    if _has(claims, COMPARATIVE_TERMS) and not _has(m, ("control", "comparison", "baseline", "versus", " vs ", "between-subject", "within-subject", "condition")):
        return CritiqueItem(
            "R07",
            "design structure",
            Severity.MINOR,
            "Comparative claim without a comparison",
            "The claims compare ('better than', 'faster than', 'preferred over') "
            "but the design describes no comparison group, baseline or condition "
            "against which to make that comparison.",
            evidence=f"comparative cue '{_first_hit(claims, COMPARATIVE_TERMS)}'",
            recommendation="Add the missing comparison condition/baseline, or reframe the claim as a single-condition observation.",
        )
    return None


@rule
def r08_self_report_only(d: StudyDesign) -> Optional[CritiqueItem]:
    m = _method_text(d)
    if _has(m, SELF_REPORT_ONLY) and not _has(m, BEHAVIORAL_TERMS):
        return CritiqueItem(
            "R08",
            "validity & bias",
            Severity.MINOR,
            "Self-report only: say/do gap risk",
            "The design collects only what people say. Self-report carries "
            "social-desirability and acquiescence risk and can diverge from what "
            "people actually do.",
            evidence="no behavioral / observational measure detected",
            recommendation="Triangulate at least some claims against a behavioral signal (task success, observation, analytics).",
        )
    return None


@rule
def r09_single_method_no_triangulation(d: StudyDesign) -> Optional[CritiqueItem]:
    m = _method_text(d)
    has_qual = _has(m, QUAL_METHODS)
    has_quant = _has(m, QUANT_METHODS)
    strong = bool(d.claims)
    if strong and (has_qual ^ has_quant):  # exactly one family present
        return CritiqueItem(
            "R09",
            "validity & bias",
            Severity.INFO,
            "Single method carrying actionable claims",
            "One method underpins the stated claims. Not a flaw by itself, but "
            "single-method findings are more fragile; a second lens raises "
            "confidence where the claims will drive decisions.",
            recommendation="Consider a lightweight second method to triangulate the load-bearing claims.",
        )
    return None


@rule
def r10_leading_instruments(d: StudyDesign) -> Optional[CritiqueItem]:
    instr = " ".join(d.instruments).lower()
    if _has(instr, LEADING_PATTERNS):
        return CritiqueItem(
            "R10",
            "validity & bias",
            Severity.MAJOR,
            "Leading or loaded instrument wording",
            "One or more instrument items presuppose an answer or push the "
            "participant toward agreement. This manufactures the finding rather "
            "than measuring it.",
            evidence=f"pattern '{_first_hit(instr, LEADING_PATTERNS)}'",
            recommendation="Rewrite items as neutral, open, non-presupposing prompts; pilot for acquiescence.",
        )
    return None


@rule
def r11_no_saturation_qual(d: StudyDesign) -> Optional[CritiqueItem]:
    m = _method_text(d)
    body = f"{d.analysis_approach} {d.notes} {d.sampling_strategy}".lower()
    if _has(m, QUAL_METHODS) and not _has(body, SATURATION_TERMS):
        return CritiqueItem(
            "R11",
            "sampling",
            Severity.INFO,
            "No saturation / adequacy rationale for qualitative n",
            "A qualitative design is described without a stated rationale for "
            "when data collection stops (saturation, information power, "
            "theoretical sampling).",
            recommendation="State how sample adequacy will be judged rather than fixing n arbitrarily.",
        )
    return None


@rule
def r12_no_pilot(d: StudyDesign) -> Optional[CritiqueItem]:
    if not _has(d.corpus(), PILOT_TERMS):
        return CritiqueItem(
            "R12",
            "procedure",
            Severity.INFO,
            "No pilot / pretest mentioned",
            "Nothing in the design mentions piloting the instrument or protocol. "
            "A short pilot catches wording, timing and flow problems cheaply.",
            recommendation="Add a 1-2 participant pilot before the main run.",
        )
    return None


@rule
def r13_analysis_missing(d: StudyDesign) -> Optional[CritiqueItem]:
    if not d.analysis_approach.strip():
        return CritiqueItem(
            "R13",
            "analysis",
            Severity.MINOR,
            "Analysis approach not stated",
            "How the data becomes findings is unspecified, so the path from "
            "evidence to claim can't be evaluated in advance.",
            recommendation="Name the analysis method (thematic analysis, framework, statistical test) and how it answers the RQ.",
        )
    return None


@rule
def r14_analysis_method_mismatch(d: StudyDesign) -> Optional[CritiqueItem]:
    m = _method_text(d)
    analysis = d.analysis_approach.lower()
    if not analysis.strip():
        return None
    qual_method = _has(m, QUAL_METHODS) and not _has(m, QUANT_METHODS)
    quant_analysis = _has(analysis, ("regression", "t-test", "anova", "chi-square", "significance", "statistical")) and not _has(
        analysis, ("thematic", "coding", "qualitative", "narrative", "grounded")
    )
    if qual_method and quant_analysis:
        return CritiqueItem(
            "R14",
            "analysis",
            Severity.MINOR,
            "Analysis strategy mismatched to method",
            "A depth (qualitative) method is paired with a purely statistical "
            "analysis plan. The analysis will discard the very material the "
            "method was chosen to gather.",
            recommendation="Align the analysis to the data type (qualitative analysis for qualitative data) or add the matching collection strand.",
        )
    return None


@rule
def r15_overgeneralized_frame(d: StudyDesign) -> Optional[CritiqueItem]:
    recruit = d.recruitment.lower()
    claims = " ".join(d.claims).lower()
    narrow = _has(recruit, ("only", "existing customers", "power users", "employees", "one team", "single", "students", "our users"))
    broad = _has(claims, ("users", "people", "customers")) and _has(claims, GENERALIZATION_TERMS)
    if narrow and broad:
        return CritiqueItem(
            "R15",
            "claim strength",
            Severity.MINOR,
            "Claims exceed the recruitment frame",
            "The sample is drawn from a narrow, specific frame, but the claims "
            "generalize to 'users' or 'people' at large.",
            evidence="narrow recruitment with broad generalization",
            recommendation="Scope the claims to the frame you actually sampled, or broaden recruitment.",
        )
    return None


@rule
def r16_demand_characteristics(d: StudyDesign) -> Optional[CritiqueItem]:
    m = _method_text(d)
    moderated = _has_word(m, ("usability", "moderated", "lab", "interview", "interviews", "think-aloud", "think aloud"))
    evaluative = _has_word(f"{d.notes} {' '.join(d.claims)}".lower(), (
        "our product", "our design", "our feature", "prototype", "prototypes", "satisfaction",
        "prefer", "prefers", "preferred", "preference", "preferences"))
    if moderated and evaluative:
        return CritiqueItem(
            "R16",
            "validity & bias",
            Severity.INFO,
            "Demand characteristics in a moderated, evaluative session",
            "Participants in a moderated session evaluating your own product tend "
            "to be more positive than they'd be unobserved (demand "
            "characteristics, moderator effects).",
            recommendation="Use neutral framing, an unaffiliated moderator, or an unmoderated/behavioral check on the key evaluative claims.",
        )
    return None


def critique(design: StudyDesign) -> list[CritiqueItem]:
    """Run every rule. Deterministic and stably ordered:
    severity (desc) -> dimension (asc) -> rule_id (asc)."""
    items: list[CritiqueItem] = []
    for fn in _REGISTRY:
        try:
            it = fn(design)
        except Exception:
            it = None  # a rule must never take the linter down
        if it is not None:
            items.append(it)
    items.sort(key=lambda i: (-i.severity.rank, i.dimension, i.rule_id))
    return items


def registered_rule_ids() -> list[str]:
    """Rule ids in registry order (for docs / tests)."""
    ids: list[str] = []
    for fn in _REGISTRY:
        m = re.match(r"(r\d+)", fn.__name__)
        if m:
            ids.append(m.group(1).upper())
    return ids


# --- Verification chain ----------------------------------------------------


def verify_deliberation(
    steps: list[DeliberationStep], items: list[CritiqueItem]
) -> list[DeliberationStep]:
    """Deterministically grade each critique step against the findings that
    actually fired. The model's own `anchored_to` claim is treated as an
    assertion to be checked, not trusted."""
    fired = {it.rule_id for it in items}
    for s in steps:
        if s.anchored_to:
            s.verification = "verified" if s.anchored_to in fired else "unverified"
        else:
            s.verification = "extends"
    return steps
