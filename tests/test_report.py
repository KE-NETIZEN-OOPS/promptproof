from html.parser import HTMLParser

from promptproof.model import FakeModel
from promptproof.report import render_html, run_report_to_html
from promptproof.runner import run_spec
from promptproof.spec import load_spec

SPEC = """
name: report-spec
cases:
  - name: alpha-case
    prompt: greet
    assertions:
      - {type: contains, value: Hello}
  - name: beta-case
    prompt: refund
    assertions:
      - {type: contains, value: "30 days"}
"""


def _report():
    spec = load_spec(SPEC, is_text=True)
    model = FakeModel(responses={"greet": "Hello!", "refund": "no refunds"})
    return run_spec(spec, model)


class _Validator(HTMLParser):
    """Minimal well-formedness check: tags balance (ignoring void elements)."""

    VOID = {"meta", "br", "hr", "img", "input", "link"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.ok = True

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.ok = False
        else:
            self.stack.pop()


def test_render_html_contains_case_names_and_results():
    html = render_html(_report(), generated_at="2026-06-11 00:00:00 UTC")
    assert "<!DOCTYPE html>" in html
    assert "report-spec" in html
    assert "alpha-case" in html
    assert "beta-case" in html
    assert "PASS" in html and "FAIL" in html
    # Summary counts present.
    assert "1 passed" in html
    assert "1 failed" in html


def test_render_html_is_well_formed():
    html = render_html(_report())
    v = _Validator()
    v.feed(html)
    assert v.ok, f"unbalanced tags, leftover stack: {v.stack}"
    assert v.stack == []


def test_render_html_escapes_output():
    spec = load_spec(
        "name: x\ncases:\n  - {name: c, prompt: p, assertions: [{type: contains, value: a}]}",
        is_text=True,
    )
    model = FakeModel(responses={"p": "<script>alert(1)</script> a"})
    html = render_html(run_spec(spec, model))
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_run_report_to_html_writes_file(tmp_path):
    out = tmp_path / "out.html"
    html = run_report_to_html(_report(), str(out))
    assert out.exists()
    assert out.read_text(encoding="utf-8") == html
    assert "report-spec" in out.read_text(encoding="utf-8")
