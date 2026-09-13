import json

import pytest

from deep_method_critic.engine import critique
from deep_method_critic.io import load_design, parse_design, render_report
from deep_method_critic.models import CritiqueReport, StudyDesign


def test_parse_design_json():
    d = parse_design('{"title":"T","sample_size":9}')
    assert d.title == "T"
    assert d.sample_size == 9


def test_parse_design_yaml():
    pytest.importorskip("yaml")
    d = parse_design("title: Y\nsample_size: 4\n", suffix=".yaml")
    assert d.title == "Y"
    assert d.sample_size == 4


def test_parse_design_rejects_non_mapping():
    with pytest.raises(ValueError):
        parse_design("[1,2,3]")


def test_load_design_from_example_file(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps({"title": "File study", "sample_size": 10}))
    d = load_design(p)
    assert d.title == "File study"


def test_render_report_contains_title_and_findings(flawed):
    items = critique(flawed)
    rep = CritiqueReport(design=flawed, items=items)
    text = render_report(rep)
    assert flawed.title in text
    assert "DETERMINISTIC FINDINGS" in text
    assert "epistemic ground" in text


def test_render_report_no_findings_message():
    rep = CritiqueReport(design=StudyDesign(title="Empty", sample_size=10, analysis_approach="x", method="survey and analytics", notes="piloted"))
    # give it enough to fire nothing serious; may still fire info items,
    # but the header/footer must always render
    text = render_report(rep)
    assert "deep-method-critic" in text


def test_render_report_shows_verification_tags():
    from deep_method_critic.models import DeliberationStep

    steps = [DeliberationStep(index=1, thought="t", concern="sampling", anchored_to="R03", verification="verified")]
    rep = CritiqueReport(design=StudyDesign(title="T"), deliberation=steps, verify_mode=True, llm_used=True)
    text = render_report(rep)
    assert "DELIBERATION TRACE" in text
    assert "verified" in text
