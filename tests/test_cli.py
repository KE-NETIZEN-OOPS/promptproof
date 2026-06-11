import json
from pathlib import Path

from promptproof.cli import main

FIXTURES = Path(__file__).parent / "fixtures"


def _write_spec(tmp_path) -> Path:
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        """
name: cli-spec
cases:
  - name: greet
    prompt: hi
    assertions:
      - {type: contains, value: hello, ignore_case: true}
""",
        encoding="utf-8",
    )
    return spec


def test_cli_exit_zero_on_pass(tmp_path, capsys):
    spec = _write_spec(tmp_path)
    responses = tmp_path / "r.json"
    responses.write_text(json.dumps({"hi": "Hello there"}), encoding="utf-8")
    code = main(["run", str(spec), "--responses", str(responses)])
    assert code == 0


def test_cli_exit_one_on_fail(tmp_path):
    spec = _write_spec(tmp_path)
    responses = tmp_path / "r.json"
    responses.write_text(json.dumps({"hi": "goodbye"}), encoding="utf-8")
    code = main(["run", str(spec), "--responses", str(responses)])
    assert code == 1


def test_cli_writes_html_report(tmp_path):
    spec = _write_spec(tmp_path)
    out = tmp_path / "report.html"
    code = main(["run", str(spec), "--fake-default", "Hello!", "--report", str(out)])
    assert code == 0
    assert out.exists()
    assert "cli-spec" in out.read_text(encoding="utf-8")


def test_cli_runs_bundled_example(tmp_path):
    # End-to-end against the shipped example + scripted responses (no network).
    spec = Path(__file__).parents[1] / "examples" / "support_bot.yaml"
    responses = Path(__file__).parents[1] / "examples" / "responses.json"
    out = tmp_path / "ex.html"
    code = main(["run", str(spec), "--responses", str(responses), "--report", str(out)])
    assert code == 0
    assert out.exists()
