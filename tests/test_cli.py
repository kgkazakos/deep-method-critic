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
