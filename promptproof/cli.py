"""Command-line entry point.

``promptproof run specs.yaml --report out.html``

Uses :class:`FakeModel` by default (offline, deterministic). A real provider is
selected with ``--model anthropic`` and requires the ``anthropic`` extra plus an
``ANTHROPIC_API_KEY`` env var. The FakeModel can be scripted from a JSON file via
``--responses`` so the CLI is demonstrable end-to-end with no network.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .model import FakeModel, Model
from .report import run_report_to_html
from .runner import RunReport, run_spec
from .spec import load_spec


def _build_model(args: argparse.Namespace) -> Model:
    if args.model == "fake":
        responses: dict[str, str] = {}
        if args.responses:
            with open(args.responses, encoding="utf-8") as fh:
                responses = json.load(fh)
        return FakeModel(responses=responses, default=args.fake_default)
    if args.model == "anthropic":  # pragma: no cover - requires network + key
        from .model import AnthropicModel

        return AnthropicModel()
    raise ValueError(f"unknown model: {args.model}")  # pragma: no cover


def _print_summary(report: RunReport, stream) -> None:
    for case in report.cases:
        mark = "PASS" if case.passed else "FAIL"
        print(f"[{mark}] {case.name}", file=stream)
        if not case.passed:
            if case.error:
                print(f"       model error: {case.error}", file=stream)
            for a in case.assertions:
                if not a.passed:
                    print(f"       - {a.detail}", file=stream)
    print(
        f"\n{report.passed_count}/{report.total} cases passed "
        f"({report.failed_count} failed) — model={report.model_name}",
        file=stream,
    )


def run_command(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    model = _build_model(args)
    report = run_spec(spec, model)

    if args.report:
        run_report_to_html(report, args.report)
        print(f"HTML report written to {args.report}", file=sys.stderr)

    _print_summary(report, sys.stderr)
    return report.exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="promptproof",
        description="Run YAML-defined LLM regression tests with CI-friendly exit codes.",
    )
    parser.add_argument("--version", action="version", version=f"promptproof {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run a spec file")
    run_p.add_argument("spec", help="path to a YAML spec file")
    run_p.add_argument("--report", help="write a self-contained HTML report to this path")
    run_p.add_argument(
        "--model",
        choices=["fake", "anthropic"],
        default="fake",
        help="model backend (default: fake, offline/deterministic)",
    )
    run_p.add_argument(
        "--responses",
        help="JSON file mapping last-user-message -> reply, for the fake model",
    )
    run_p.add_argument(
        "--fake-default",
        help="default reply for the fake model when no scripted response matches",
    )
    run_p.set_defaults(func=run_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
