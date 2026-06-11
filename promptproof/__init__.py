"""promptproof — an LLM regression-testing CLI.

Run YAML-defined test specs against an LLM and assert on the output, with
CI-friendly exit codes and a self-contained HTML report.

The LLM call sits behind a small :class:`Model` protocol so the whole pipeline
is offline-testable with a deterministic :class:`FakeModel` (no network, no keys).
"""

from .model import FakeModel, Message, Model, ModelResponse
from .report import Report, run_report_to_html
from .runner import AssertionResult, CaseResult, RunReport, run_spec
from .spec import Assertion, Case, Spec, load_spec

__version__ = "0.1.0"

__all__ = [
    "Model",
    "FakeModel",
    "Message",
    "ModelResponse",
    "Spec",
    "Case",
    "Assertion",
    "load_spec",
    "run_spec",
    "RunReport",
    "CaseResult",
    "AssertionResult",
    "Report",
    "run_report_to_html",
    "__version__",
]
