import json
from pathlib import Path

from click.testing import CliRunner

from deep_method_critic.cli import cli

EX = Path(__file__).resolve().parent.parent / "examples"
DESIGN = str(EX / "checkout_survey.json")


def test_paradigm_command():
    r = CliRunner().invoke(cli, ["paradigm"])
    assert r.exit_code == 0
    assert "reasoning" in r.output.lower()
    assert "epistemic ground" in r.output


def test_version():
    r = CliRunner().invoke(cli, ["--version"])
    assert r.exit_code == 0
    assert "dmc" in r.output


def test_critique_no_llm_text():
    r = CliRunner().invoke(cli, ["critique", DESIGN, "--no-llm"])
    assert r.exit_code == 0
    assert "DETERMINISTIC FINDINGS" in r.output
    assert "deep-method-critic" in r.output


def test_critique_json_format_schema():
    r = CliRunner().invoke(cli, ["critique", DESIGN, "--no-llm", "--format", "json"])
    assert r.exit_code == 0
    data = json.loads(r.output)
    assert data["schema"] == "cpr.dmc.export/1"
    assert data["summary"]["total_items"] > 0
    # no reasoning backend in CI -> deliberation empty, report intact
    assert data["deliberation"] == []


def test_report_command():
    r = CliRunner().invoke(cli, ["report", DESIGN, "--no-llm"])
    assert r.exit_code == 0
    assert "epistemic ground" in r.output


def test_export_to_stdout():
    r = CliRunner().invoke(cli, ["export", DESIGN, "--no-llm"])
    assert r.exit_code == 0
    assert json.loads(r.output)["schema"] == "cpr.dmc.export/1"


def test_export_to_file(tmp_path):
    out = tmp_path / "out.json"
    r = CliRunner().invoke(cli, ["export", DESIGN, "--no-llm", "-o", str(out)])
    assert r.exit_code == 0
    assert out.exists()
    assert json.loads(out.read_text())["schema"] == "cpr.dmc.export/1"


def test_deliberate_no_llm_warns_but_runs():
    r = CliRunner().invoke(cli, ["deliberate", DESIGN, "--no-llm"])
    assert r.exit_code == 0
    # warning goes to stderr; mixed into output by runner
    assert "deep-method-critic" in r.output


def test_critique_bad_path():
    r = CliRunner().invoke(cli, ["critique", "does_not_exist.json", "--no-llm"])
    assert r.exit_code != 0


# --- model layer through the CLI (mocked litellm) ---------------------------


class _Boom:
    def supports_reasoning(self, model):
        return True

    def completion(self, **kwargs):
        raise RuntimeError("UnsupportedParamsError: temperature")


class _Ok:
    def __init__(self):
        self.calls = []

    def supports_reasoning(self, model):
        return True

    def completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": '[{"thought":"t","concern":"c","anchored_to":"R03"}]'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20,
                          "completion_tokens_details": {"reasoning_tokens": 15}}}


def _strip_volatile(export):
    export = dict(export)
    export.pop("generated_at")
    return export


def test_model_failure_keeps_no_llm_report_and_prints_note(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "litellm", _Boom())
    runner = CliRunner(mix_stderr=False) if "mix_stderr" in CliRunner.__init__.__code__.co_varnames else CliRunner()
    r = runner.invoke(cli, ["critique", DESIGN, "--format", "json", "--model", "m"])
    assert r.exit_code == 0
    assert "model call failed (m): RuntimeError: UnsupportedParamsError: temperature" in r.stderr
    got = json.loads(r.stdout)
    base = json.loads(CliRunner().invoke(cli, ["critique", DESIGN, "--no-llm", "--format", "json"]).output)
    assert got["model_note"].startswith("model call failed (m): RuntimeError")
    for k in ("model", "effort", "usage", "model_note"):
        got.pop(k), base.pop(k)
    got["summary"].pop("verify_mode"), base["summary"].pop("verify_mode")
    assert _strip_volatile(got) == _strip_volatile(base)


def test_effort_and_reasoning_tokens_reach_export(monkeypatch):
    import sys

    fake = _Ok()
    monkeypatch.setitem(sys.modules, "litellm", fake)
    r = CliRunner().invoke(cli, ["critique", DESIGN, "--format", "json", "--model", "m", "--effort", "low"])
    assert r.exit_code == 0
    out = json.loads(r.output)
    assert fake.calls[0]["reasoning_effort"] == "low"
    assert out["effort"] == "low"
    assert out["usage"] == {"calls": 1, "input_tokens": 10, "output_tokens": 20, "reasoning_tokens": 15}
    assert out["model"] == "m"
    assert out["model_note"] is None
    assert out["schema"] == "cpr.dmc.export/1"


def test_text_report_shows_effort_and_note(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "litellm", _Ok())
    r = CliRunner().invoke(cli, ["critique", DESIGN, "--model", "m", "--effort", "medium"])
    assert "effort medium" in r.output
    monkeypatch.setitem(sys.modules, "litellm", _Boom())
    r = CliRunner().invoke(cli, ["critique", DESIGN, "--model", "m"])
    assert "Note: model call failed (m)" in r.output


def test_effort_rejects_unknown_value():
    r = CliRunner().invoke(cli, ["critique", DESIGN, "--effort", "extreme"])
    assert r.exit_code != 0


class _Slow(_Ok):
    def completion(self, **kwargs):
        import time

        self.calls.append(kwargs)
        time.sleep(5)
        return super().completion(**kwargs)


def test_timeout_flag_cuts_the_call_and_rule_report_stands(monkeypatch):
    import sys
    import time

    monkeypatch.delenv("CPR_LLM_TIMEOUT", raising=False)
    fake = _Slow()
    monkeypatch.setitem(sys.modules, "litellm", fake)
    runner = CliRunner(mix_stderr=False) if "mix_stderr" in CliRunner.__init__.__code__.co_varnames else CliRunner()
    t0 = time.monotonic()
    r = runner.invoke(cli, ["critique", DESIGN, "--format", "json", "--model", "m", "--timeout", "0.3"])
    assert time.monotonic() - t0 < 2
    assert r.exit_code == 0
    assert fake.calls[0]["timeout"] == 0.3
    assert "model call failed (m): CallTimeout: no reply within 0.3 s" in r.stderr
    got = json.loads(r.stdout)
    assert got["model_note"].startswith("model call failed (m): CallTimeout: no reply within 0.3 s")
    base = json.loads(CliRunner().invoke(cli, ["critique", DESIGN, "--no-llm", "--format", "json"]).output)
    for k in ("model", "effort", "usage", "model_note"):
        got.pop(k), base.pop(k)
    got["summary"].pop("verify_mode"), base["summary"].pop("verify_mode")
    assert _strip_volatile(got) == _strip_volatile(base)


def test_timeout_flag_on_every_model_command(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "litellm", _Ok())
    for cmd in ("critique", "deliberate", "report", "export"):
        r = CliRunner().invoke(cli, [cmd, DESIGN, "--model", "m", "--timeout", "30"])
        assert r.exit_code == 0, (cmd, r.output)


def test_timeout_flag_rejects_zero_and_negatives():
    for bad in ("0", "-1", "soon"):
        r = CliRunner().invoke(cli, ["critique", DESIGN, "--no-llm", "--timeout", bad])
        assert r.exit_code != 0
