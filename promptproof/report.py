"""Self-contained HTML report rendering.

No template engine and no external assets — the output is a single, fully inline
HTML document that can be attached to a CI artifact or opened directly.
"""

from __future__ import annotations

import html
from datetime import datetime, timezone

from .runner import CaseResult, RunReport

# Re-export under a friendlier name in the public API.
Report = RunReport

_STYLE = """
:root { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
body { margin: 0; background: #0f1117; color: #e6e8ee; }
.wrap { max-width: 920px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 22px; margin: 0 0 4px; }
.sub { color: #8a90a2; font-size: 13px; margin-bottom: 24px; }
.summary { display: flex; gap: 12px; margin-bottom: 28px; }
.pill { padding: 10px 16px; border-radius: 10px; font-size: 14px; font-weight: 600; }
.pill.total { background: #1b1f2a; }
.pill.pass { background: #14361f; color: #5fe08a; }
.pill.fail { background: #3a1820; color: #ff7a8a; }
.case { border: 1px solid #232838; border-radius: 12px; margin-bottom: 14px; overflow: hidden; }
.case > .head { display: flex; align-items: center; gap: 10px; padding: 12px 16px;
                background: #161a24; }
.badge { font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 6px;
         letter-spacing: .04em; }
.badge.pass { background: #14361f; color: #5fe08a; }
.badge.fail { background: #3a1820; color: #ff7a8a; }
.case .name { font-weight: 600; }
.body { padding: 0 16px 14px; }
.output { background: #0b0d13; border: 1px solid #1c2130; border-radius: 8px; padding: 10px 12px;
          white-space: pre-wrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
          font-size: 12.5px; color: #c7ccda; margin: 12px 0; max-height: 240px; overflow: auto; }
ul.asserts { list-style: none; padding: 0; margin: 0; }
ul.asserts li { display: flex; gap: 8px; align-items: baseline; padding: 5px 0; font-size: 13px;
                border-top: 1px solid #1c2130; }
.mark.ok { color: #5fe08a; } .mark.no { color: #ff7a8a; }
.type { color: #8a90a2; font-family: ui-monospace, monospace; font-size: 12px; min-width: 150px; }
.err { color: #ff7a8a; font-family: ui-monospace, monospace; font-size: 12.5px; }
""".strip()


def _case_html(case: CaseResult) -> str:
    badge = "pass" if case.passed else "fail"
    badge_text = "PASS" if case.passed else "FAIL"
    rows = []
    for a in case.assertions:
        mark = "ok" if a.passed else "no"
        glyph = "&#10003;" if a.passed else "&#10007;"
        rows.append(
            f'<li><span class="mark {mark}">{glyph}</span>'
            f'<span class="type">{html.escape(a.type)}</span>'
            f"<span>{html.escape(a.detail)}</span></li>"
        )
    err = ""
    if case.error:
        err = f'<div class="err">model error: {html.escape(case.error)}</div>'
    asserts = f'<ul class="asserts">{"".join(rows)}</ul>' if rows else ""
    return (
        '<div class="case">'
        f'<div class="head"><span class="badge {badge}">{badge_text}</span>'
        f'<span class="name">{html.escape(case.name)}</span></div>'
        f'<div class="body"><div class="output">{html.escape(case.output) or "(empty)"}</div>'
        f"{err}{asserts}</div></div>"
    )


def render_html(report: RunReport, *, generated_at: str | None = None) -> str:
    """Render a :class:`RunReport` to a complete, self-contained HTML document."""
    ts = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cases = "".join(_case_html(c) for c in report.cases)
    overall = "pass" if report.passed else "fail"
    overall_text = "ALL PASSED" if report.passed else "FAILURES"
    sub = (
        f"model: {html.escape(report.model_name)} &middot; generated {html.escape(ts)} "
        f"&middot; <strong>{overall_text}</strong>"
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>promptproof report — {html.escape(report.spec_name)}</title>
<style>{_STYLE}</style>
</head>
<body>
<div class="wrap">
<h1>promptproof — {html.escape(report.spec_name)}</h1>
<div class="sub">{sub}</div>
<div class="summary">
<span class="pill total">{report.total} cases</span>
<span class="pill pass">{report.passed_count} passed</span>
<span class="pill fail">{report.failed_count} failed</span>
</div>
<div data-overall="{overall}">
{cases}
</div>
</div>
</body>
</html>
"""


def run_report_to_html(report: RunReport, path: str, *, generated_at: str | None = None) -> str:
    """Render ``report`` and write it to ``path``; return the HTML string."""
    doc = render_html(report, generated_at=generated_at)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return doc
