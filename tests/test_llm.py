import sys

import pytest

from deep_method_critic import llm
from deep_method_critic.models import StudyDesign


def test_deliberate_names_missing_backend(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "litellm":
            raise ImportError("no litellm")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    res = llm.deliberate(StudyDesign(title="x"), [])
    assert res.steps == []
    assert "litellm is not importable" in res.note


def test_deliberate_reports_call_error(monkeypatch):
    fake = FakeLitellm(raise_exc=RuntimeError("api down"))
    monkeypatch.setitem(sys.modules, "litellm", fake)
    res = llm.deliberate(StudyDesign(title="x"), [], model="m")
    assert res.steps == []
    assert res.note == "model call failed (m): RuntimeError: api down"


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


# --- effort, usage, errors (mocked litellm; never a real call) -------------


class FakeLitellm:
    def __init__(self, content='[{"thought":"t","concern":"c","anchored_to":"R03"}]', reasoning=True,
                 raise_exc=None, usage=None, refusal=None):
        self.content, self.reasoning, self.raise_exc, self.refusal = content, reasoning, raise_exc, refusal
        self.usage = usage if usage is not None else {
            "prompt_tokens": 100, "completion_tokens": 50, "completion_tokens_details": {"reasoning_tokens": 30}}
        self.calls = []

    def supports_reasoning(self, model):
        return self.reasoning

    def completion(self, **kwargs):
        self.calls.append(kwargs)
        if self.raise_exc:
            raise self.raise_exc
        return {"choices": [{"message": {"content": self.content, "refusal": self.refusal}}], "usage": self.usage}


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.delenv("CPR_LLM_EFFORT", raising=False)
    monkeypatch.delenv("CPR_LLM_MODEL", raising=False)
    f = FakeLitellm()
    monkeypatch.setitem(sys.modules, "litellm", f)
    return f


def test_default_model_is_opus(fake):
    res = llm.deliberate(StudyDesign(title="x"), [])
    assert fake.calls[0]["model"] == "anthropic/claude-opus-5-5"
    assert res.model == "anthropic/claude-opus-5-5"


def test_effort_sent_to_reasoning_model(fake):
    res = llm.deliberate(StudyDesign(title="x"), [], model="m")
    assert fake.calls[0]["reasoning_effort"] == "medium"
    assert res.effort == "medium"


def test_effort_omitted_for_non_reasoning_model(fake):
    fake.reasoning = False
    res = llm.deliberate(StudyDesign(title="x"), [], model="ollama/llama3.1", effort="low")
    assert "reasoning_effort" not in fake.calls[0]
    assert res.effort is None


def test_supports_reasoning_error_means_not_sent(fake):
    def boom(model):
        raise KeyError(model)

    fake.supports_reasoning = boom
    llm.deliberate(StudyDesign(title="x"), [], model="unknown/model")
    assert "reasoning_effort" not in fake.calls[0]


def test_no_sampling_params_sent(fake):
    llm.deliberate(StudyDesign(title="x"), [], model="m")
    assert not {"temperature", "top_p", "top_k"} & set(fake.calls[0])


def test_effort_precedence(monkeypatch):
    monkeypatch.delenv("CPR_LLM_EFFORT", raising=False)
    assert llm.resolve_effort(None) == "medium"
    monkeypatch.setenv("CPR_LLM_EFFORT", "low")
    assert llm.resolve_effort(None) == "low"
    assert llm.resolve_effort("medium") == "medium"
    monkeypatch.setenv("CPR_LLM_EFFORT", "extreme")
    with pytest.raises(ValueError, match="CPR_LLM_EFFORT"):
        llm.resolve_effort(None)


def test_model_precedence(monkeypatch):
    monkeypatch.delenv("CPR_LLM_MODEL", raising=False)
    assert llm.resolve_model(None) == "anthropic/claude-opus-5-5"
    monkeypatch.setenv("CPR_LLM_MODEL", "gemini/gemini-4-carbon")
    assert llm.resolve_model(None) == "gemini/gemini-4-carbon"
    assert llm.resolve_model("openai/gpt-6.2-astra") == "openai/gpt-6.2-astra"


def test_usage_recorded(fake):
    res = llm.deliberate(StudyDesign(title="x"), [], model="m")
    assert res.usage == {"calls": 1, "input_tokens": 100, "output_tokens": 50, "reasoning_tokens": 30}


def test_missing_reasoning_tokens_count_as_zero(fake):
    fake.usage = {"prompt_tokens": 5, "completion_tokens": 7, "completion_tokens_details": None}
    assert llm.deliberate(StudyDesign(title="x"), [], model="m").usage["reasoning_tokens"] == 0


def test_key_like_strings_redacted(fake):
    fake.raise_exc = RuntimeError("bad key sk-ant-abcdefghijklmnop and AIzaSyABCDEFGHIJKLMNOPQRSTUV\nsecond line")
    note = llm.deliberate(StudyDesign(title="x"), [], model="m").note
    assert "sk-ant" not in note and "AIza" not in note
    assert note.count("[redacted]") == 2
    assert "\n" not in note


def test_note_truncated(fake):
    fake.raise_exc = RuntimeError("x" * 3000)
    note = llm.deliberate(StudyDesign(title="x"), [], model="m").note
    assert len(note) < 1100


def test_refusal_named(fake):
    fake.content, fake.refusal = None, "declined"
    res = llm.deliberate(StudyDesign(title="x"), [], model="m")
    assert res.note == "model returned no content (m): declined"
    assert res.usage["calls"] == 1


def test_unusable_reply_named(fake):
    fake.content = "no json here"
    res = llm.deliberate(StudyDesign(title="x"), [], model="m")
    assert res.note.startswith("model reply unusable (m):")
    assert res.steps == []


def test_prompt_asks_for_written_reasons_not_deliberation():
    from deep_method_critic.llm import _SYSTEM
    text = _SYSTEM.lower()
    assert "reason" in text
    for banned in ("deliberat", "step by step", "step-by-step", '"thought"', "think"):
        assert banned not in text


def test_parse_reads_reason_field():
    steps = llm._parse_steps('[{"reason":"why","concern":"sampling","anchored_to":"R03"}]')
    assert steps[0].thought == "why" and steps[0].anchored_to == "R03"


def test_long_refusal_shown_whole(fake):
    text = "This request was blocked " + "y" * 400 + " see https://example.com/refusals-and-fallback"
    fake.content, fake.refusal = None, text
    assert llm.deliberate(StudyDesign(title="x"), [], model="m").note.endswith("refusals-and-fallback")


# --- hard wall-clock limit per model call (mocked litellm; never a real call) ---


class SlowLitellm(FakeLitellm):
    """A completion that stalls, like a provider connection that stays open."""

    def __init__(self, seconds=5.0):
        super().__init__()
        self.seconds = seconds

    def completion(self, **kwargs):
        import time

        self.calls.append(kwargs)
        time.sleep(self.seconds)
        return super().completion(**kwargs)


@pytest.fixture
def slow(monkeypatch):
    monkeypatch.delenv("CPR_LLM_EFFORT", raising=False)
    monkeypatch.delenv("CPR_LLM_TIMEOUT", raising=False)
    f = SlowLitellm()
    monkeypatch.setitem(sys.modules, "litellm", f)
    return f


def test_timeout_precedence_and_validation(monkeypatch):
    monkeypatch.delenv("CPR_LLM_TIMEOUT", raising=False)
    assert llm.resolve_timeout(None) == llm.DEFAULT_TIMEOUT == 300
    monkeypatch.setenv("CPR_LLM_TIMEOUT", "45")
    assert llm.resolve_timeout(None) == 45 and llm.resolve_timeout(10) == 10
    for bad in ("soon", "0", "-3"):
        monkeypatch.setenv("CPR_LLM_TIMEOUT", bad)
        with pytest.raises(ValueError, match="CPR_LLM_TIMEOUT"):
            llm.resolve_timeout(None)
    monkeypatch.delenv("CPR_LLM_TIMEOUT")
    with pytest.raises(ValueError):
        llm.resolve_timeout(0)


def test_bad_timeout_env_fails_before_any_call(slow, monkeypatch):
    monkeypatch.setenv("CPR_LLM_TIMEOUT", "soon")
    with pytest.raises(ValueError, match="CPR_LLM_TIMEOUT"):
        llm.deliberate(StudyDesign(title="x"), [], model="m")
    assert slow.calls == []


def test_stalled_call_is_cut_at_the_wall_clock(slow):
    import time

    t0 = time.monotonic()
    res = llm.deliberate(StudyDesign(title="x"), [], model="m", timeout=0.3)
    assert time.monotonic() - t0 < 2
    assert res.note.startswith("model call failed (m): CallTimeout: no reply within 0.3 s (the time limit; "
                               "raise it with --timeout or CPR_LLM_TIMEOUT)")
    assert res.steps == [] and res.usage is None
    assert slow.calls[0]["timeout"] == 0.3  # litellm's own read timeout is set too


def test_litellm_receives_the_default_timeout(fake, monkeypatch):
    monkeypatch.delenv("CPR_LLM_TIMEOUT", raising=False)
    llm.deliberate(StudyDesign(title="x"), [], model="m")
    assert fake.calls[0]["timeout"] == 300


def test_time_limit_works_off_the_main_thread(slow):
    # Streamlit runs the script in a worker thread, where signal-based limits cannot work.
    import threading

    box = {}
    t = threading.Thread(target=lambda: box.update(
        res=llm.deliberate(StudyDesign(title="x"), [], model="m", timeout=0.3)))
    t.start()
    t.join(3)
    assert not t.is_alive() and "CallTimeout" in box["res"].note
