from deep_method_critic.models import (
    AI_PARADIGM,
    AI_PARADIGM_RATIONALE,
    EXPORT_SCHEMA,
    CritiqueItem,
    CritiqueReport,
    DeliberationStep,
    Severity,
    StudyDesign,
)


def test_severity_rank_ordering():
    assert Severity.INFO.rank < Severity.MINOR.rank < Severity.MAJOR.rank < Severity.CRITICAL.rank


def test_severity_chip_labels():
    assert Severity.CRITICAL.chip == "CRITICAL"
    assert Severity.INFO.chip == "INFO"


def test_paradigm_constants_present():
    assert "reasoning" in AI_PARADIGM.lower()
    assert len(AI_PARADIGM_RATIONALE) > 100
    assert "epistemic ground" in AI_PARADIGM_RATIONALE


def test_export_schema_is_versioned():
    assert EXPORT_SCHEMA == "cpr.dmc.export/1"


def test_studydesign_from_dict_coerces_lists():
    d = StudyDesign.from_dict({"title": "X", "research_questions": "just one"})
    assert d.research_questions == ["just one"]
    assert d.claims == []


def test_studydesign_from_dict_string_sample_size():
    assert StudyDesign.from_dict({"sample_size": "12"}).sample_size == 12
    assert StudyDesign.from_dict({"sample_size": "n/a"}).sample_size is None
    assert StudyDesign.from_dict({"sample_size": 5}).sample_size == 5


def test_studydesign_from_dict_rejects_non_mapping():
    import pytest

    with pytest.raises(TypeError):
        StudyDesign.from_dict(["not", "a", "dict"])


def test_studydesign_roundtrip():
    d = StudyDesign(title="T", research_questions=["a"], sample_size=9, claims=["c"])
    assert StudyDesign.from_dict(d.to_dict()).to_dict() == d.to_dict()


def test_corpus_is_lowercased_and_joined():
    d = StudyDesign(title="Hello", claims=["World"])
    c = d.corpus()
    assert "hello" in c and "world" in c
    assert "Hello" not in c


def test_critique_item_to_dict():
    it = CritiqueItem("R01", "sampling", Severity.MAJOR, "t", "detail")
    out = it.to_dict()
    assert out["rule_id"] == "R01"
    assert out["severity"] == "major"


def test_report_summary_counts():
    items = [
        CritiqueItem("R01", "a", Severity.MAJOR, "t", "d"),
        CritiqueItem("R02", "b", Severity.MAJOR, "t", "d"),
        CritiqueItem("R03", "a", Severity.INFO, "t", "d"),
    ]
    rep = CritiqueReport(design=StudyDesign(), items=items)
    s = rep.summary()
    assert s["total_items"] == 3
    assert s["by_severity"]["major"] == 2
    assert s["by_severity"]["info"] == 1
    assert s["dimensions_flagged"] == ["a", "b"]


def test_report_export_shape():
    rep = CritiqueReport(design=StudyDesign(title="Z"))
    exp = rep.to_export()
    assert exp["schema"] == EXPORT_SCHEMA
    assert exp["paradigm"] == AI_PARADIGM
    assert exp["design"]["title"] == "Z"
    assert "summary" in exp and "items" in exp and "deliberation" in exp


def test_deliberation_step_default_verification():
    s = DeliberationStep(index=1, thought="t")
    assert s.verification == "n/a"
    assert s.to_dict()["index"] == 1


def test_report_generated_at_isoformat():
    rep = CritiqueReport(design=StudyDesign())
    assert "T" in rep.generated_at
