from deep_method_critic import llm
from deep_method_critic.models import StudyDesign


def test_deliberate_degrades_gracefully_without_backend(monkeypatch):
    # simulate no litellm at all
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "litellm":
            raise ImportError("no litellm")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    out = llm.deliberate(StudyDesign(title="x"), [])
    assert out == []


def test_deliberate_returns_empty_on_call_error(monkeypatch):
    class Boom:
        def completion(self, *a, **k):
            raise RuntimeError("api down")

    import sys

    monkeypatch.setitem(sys.modules, "litellm", Boom())
    out = llm.deliberate(StudyDesign(title="x"), [])
    assert out == []


def test_parse_steps_valid_json():
    raw = '[{"thought":"a","concern":"sampling","anchored_to":"R03"}]'
    steps = llm._parse_steps(raw)
    assert len(steps) == 1
    assert steps[0].thought == "a"
    assert steps[0].anchored_to == "R03"
    assert steps[0].index == 1


def test_parse_steps_strips_fences():
    raw = "```json\n[{\"thought\":\"x\",\"anchored_to\":null}]\n```"
    steps = llm._parse_steps(raw)
    assert len(steps) == 1
    assert steps[0].anchored_to is None


def test_parse_steps_extracts_array_from_noise():
    raw = "Here is my trace: [{\"thought\":\"x\"}] hope that helps"
    steps = llm._parse_steps(raw)
    assert len(steps) == 1


def test_parse_steps_rejects_bad_anchor():
    raw = '[{"thought":"x","anchored_to":"not-a-rule"}]'
    steps = llm._parse_steps(raw)
    assert steps[0].anchored_to is None


def test_parse_steps_normalises_anchor_case():
    raw = '[{"thought":"x","anchored_to":"r03"}]'
    assert llm._parse_steps(raw)[0].anchored_to == "R03"


def test_parse_steps_empty_and_garbage():
    assert llm._parse_steps("") == []
    assert llm._parse_steps("not json at all") == []
    assert llm._parse_steps("{}") == []  # object, not array


def test_silence_context_manager_swallows_output(capsys):
    with llm._silence():
        print("this should be swallowed")
    captured = capsys.readouterr()
    assert "swallowed" not in captured.out


def test_build_prompt_includes_findings():
    from deep_method_critic.models import CritiqueItem, Severity

    items = [CritiqueItem("R03", "claim strength", Severity.MAJOR, "Population claim", "detail")]
    prompt = llm._build_prompt(StudyDesign(title="T"), items)
    assert "R03" in prompt
    assert "STUDY DESIGN" in prompt
