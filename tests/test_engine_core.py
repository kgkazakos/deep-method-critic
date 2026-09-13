from deep_method_critic.engine import critique, verify_deliberation
from deep_method_critic.models import (
    CritiqueItem,
    DeliberationStep,
    Severity,
    StudyDesign,
)


def test_determinism_same_input_same_output(flawed):
    a = [it.to_dict() for it in critique(flawed)]
    b = [it.to_dict() for it in critique(flawed)]
    assert a == b


def test_items_sorted_severity_desc(flawed):
    items = critique(flawed)
    ranks = [it.severity.rank for it in items]
    assert ranks == sorted(ranks, reverse=True)


def test_stable_tiebreak_by_dimension_then_rule():
    # two majors; ensure deterministic secondary/tertiary ordering
    d = StudyDesign(
        title="x",
        research_questions=["Why do users churn?"],
        method="survey",
        claims=["the feature causes retention; most users prefer this"],
        sample_size=5,
    )
    items = critique(d)
    keys = [(-it.severity.rank, it.dimension, it.rule_id) for it in items]
    assert keys == sorted(keys)


def test_no_input_still_returns_items():
    # minimal design still yields at least the "missing" info/minor items
    items = critique(StudyDesign(title="bare"))
    ids = {it.rule_id for it in items}
    assert "R04" in ids  # sample size missing
    assert "R13" in ids  # analysis missing


def test_verify_marks_matching_anchor_verified():
    items = [CritiqueItem("R03", "claim strength", Severity.MAJOR, "t", "d")]
    steps = [DeliberationStep(index=1, thought="small sample", anchored_to="R03")]
    verify_deliberation(steps, items)
    assert steps[0].verification == "verified"


def test_verify_marks_absent_anchor_unverified():
    items = [CritiqueItem("R03", "claim strength", Severity.MAJOR, "t", "d")]
    steps = [DeliberationStep(index=1, thought="claims a finding", anchored_to="R99")]
    verify_deliberation(steps, items)
    assert steps[0].verification == "unverified"


def test_verify_marks_unanchored_as_extends():
    steps = [DeliberationStep(index=1, thought="a new concern", anchored_to=None)]
    verify_deliberation(steps, [])
    assert steps[0].verification == "extends"


def test_verify_is_deterministic_not_model_trusted():
    # model claims R01 but R01 did not fire -> engine overrides to unverified
    items = [CritiqueItem("R03", "claim strength", Severity.MAJOR, "t", "d")]
    steps = [DeliberationStep(index=1, thought="x", anchored_to="R01", verification="verified")]
    verify_deliberation(steps, items)
    assert steps[0].verification == "unverified"
